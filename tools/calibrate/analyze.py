#!/usr/bin/env python3
"""Emit candidate COCCL profiles and turn calibrate CSV into a calibrated one.

Two modes:

  emit-candidate  write a TOML that turns one compressor on everywhere
                  (threshold 0), for one mpirun of calibrate.

  analyze         read the CSV produced by every variant, pick a compressor and
                  threshold per primitive, and write configs/calibrated-*.toml.
                  `fill_grid` models sizes between measured probe points
                  (piecewise linear in bytes), so a run measures a few points
                  per variant instead of the whole ladder.

The emitted profile follows the deployment shape: AllGather/A2A compress on all
scopes, ReduceScatter compresses only the inter leg (intra native), AllReduce
compresses on all scopes. Algorithms are the deployment defaults unless passed
in, so this tool calibrates the same graph the library will run.

Threshold convention matches the library: the gate is `bytes <= threshold ->
native`, so each value is the total bytes of the largest size that did NOT beat
native by the required margin, i.e. the last losing size, never the first
winning one. AllGather/ReduceScatter/AllToAll scale the per-rank size by the
rank count; AllReduce does not.
"""

import argparse
import csv
import datetime
import math
import os
import statistics
import sys

PRIM_ORDER = ["all_gather", "reduce_scatter", "all_to_all", "all_reduce"]
CSV_TO_PRIM = {
    "allgather": "all_gather",
    "reducescatter": "reduce_scatter",
    "alltoall": "all_to_all",
    "allreduce": "all_reduce",
}
# Scope layout per primitive, mirroring configs/2n8r-lossless.toml.
SCOPES = {
    "all_gather": ["default", "intra", "inter"],
    "reduce_scatter": ["default", "intra", "inter"],
    "all_to_all": ["default", "intra"],
    "all_reduce": ["default", "intra", "inter"],
}
RS_INTRA_NATIVE = True
PROB_BITS = {"dietgpu": 10}
AR = "all_reduce"


def toml_escape(s):
    return str(s).replace('"', '\\"')


def parse_sizes(text):
    """'8M,64M,512M' -> bytes. Matches calibrate.cc: binary K/M/G, floats ok."""
    out = []
    for tok in str(text).replace(",", " ").split():
        mul = 1
        body = tok
        if body and body[-1] in "kKmMgG":
            mul = {"k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}[body[-1].lower()]
            body = body[:-1]
        try:
            out.append(int(float(body) * mul))
        except ValueError:
            raise SystemExit("bad size in %r" % text)
    if not out:
        raise SystemExit("empty size list %r" % text)
    return out


def probes_for(grid):
    """Default probe set: smallest, middle and largest of the evaluation grid.

    The NV autotuner measures codec cost on a few points and computes the rest
    from a cost model; the same idea applies here (the measured cost curves are
    linear in bytes once bandwidth-bound), so two endpoints and a midpoint
    bound the interpolation error without measuring the whole ladder.
    """
    if len(grid) <= 3:
        return list(grid)
    return [grid[0], grid[len(grid) // 2], grid[-1]]


def fill_grid(agg, grid):
    """Interpolate measured points onto the evaluation grid.

    agg: (variant, primitive, size) -> (median_us, ok). For every
    (variant, primitive) with at least two successful measured points, add
    entries for the grid sizes that sit between probes, using piecewise linear
    interpolation and constant clamping outside the measured span. Measured
    values are never overwritten. Sizes returned to the analyzer are therefore
    "measured where probed, modelled elsewhere".
    """
    measured = {}
    for (v, p, s), (us, ok) in agg.items():
        if ok and us > 0:
            measured.setdefault((v, p), {})[s] = us
    filled = dict(agg)
    added = 0
    for (v, p), pts in measured.items():
        if len(pts) < 2:
            continue
        xs = sorted(pts)
        for s in grid:
            if s in pts:
                continue
            if s <= xs[0]:
                us = pts[xs[0]]
            elif s >= xs[-1]:
                us = pts[xs[-1]]
            else:
                lo = max(x for x in xs if x <= s)
                hi = min(x for x in xs if x >= s)
                span = hi - lo
                t = 0.0 if span == 0 else (s - lo) / float(span)
                us = pts[lo] + t * (pts[hi] - pts[lo])
            filled[(v, p, s)] = (us, True)
            added += 1
    return filled, added


def write_profile(path, comps, thresholds, library_path, provenance,
                  algorithms, comment_extra=""):
    """comps: prim -> compressor or None (native). thresholds: prim -> bytes."""
    used = sorted({c for c in comps.values() if c})
    lines = []
    lines.append("# COCCL calibrated profile (generated - do not hand-edit).")
    lines.append("#")
    for line in provenance:
        lines.append("# " + line)
    lines.append("#")
    lines.append("# threshold_bytes is the last size that did not beat native by")
    lines.append("# the configured margin; `bytes <= threshold` stays native.")
    for line in comment_extra.splitlines():
        lines.append("# " + line)
    lines.append("")
    lines.append("[runtime]")
    lines.append('mode = "normal"')
    lines.append("compression_threshold_bytes = 0")
    lines.append("")
    lines.append("[autotune]")
    lines.append("enabled = false")
    lines.append('all_gather_algorithm = "%s"' % algorithms["all_gather"])
    lines.append('reduce_scatter_algorithm = "%s"' % algorithms["reduce_scatter"])
    lines.append('all_reduce_algorithm = "%s"' % algorithms["all_reduce"])
    lines.append("")
    lines.append("[pipeline]")
    lines.append("depth = %d" % algorithms.get("depth", 1))
    lines.append("")
    lines.append("[compressor_plugins]")
    if used:
        lines.append("compressors = [%s]" % ", ".join('"%s"' % c for c in used))
    else:
        lines.append('compressors = ["p2p"]')
    lines.append('library_path = "%s"' % toml_escape(library_path))
    lines.append("")

    for prim in PRIM_ORDER:
        comp = comps.get(prim)
        lines.append("# ---- %s ----" % prim)
        lines.append("[normal.%s]" % prim)
        lines.append("threshold_bytes = %d" % thresholds.get(prim, 0))
        for scope in SCOPES[prim]:
            lines.append("[normal.%s.%s]" % (prim, scope))
            if comp is None:
                lines.append("enabled = false")
            elif prim == "reduce_scatter" and scope == "intra" and RS_INTRA_NATIVE:
                lines.append("enabled = false")
            else:
                lines.append('compressor = "%s"' % comp)
                if comp in PROB_BITS:
                    lines.append("")
                    lines.append("[normal.%s.%s.config]" % (prim, scope))
                    lines.append("probBits = %d" % PROB_BITS[comp])
        lines.append("")

    lines.append("# ---- SendRecv: native ----")
    lines.append("[normal.sendrecv.default]")
    lines.append("enabled = false")
    lines.append("")

    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("\n".join(lines))
    os.replace(tmp, path)


def cmd_emit_candidate(args):
    comp = args.compressor
    comps = {p: comp for p in PRIM_ORDER}
    algorithms = {
        "all_gather": args.all_gather_algorithm,
        "reduce_scatter": args.reduce_scatter_algorithm,
        "all_reduce": args.all_reduce_algorithm,
        "depth": args.depth,
    }
    prov = [
        "Generated by tools/calibrate/analyze.py emit-candidate",
        "variant: %s" % comp,
        "This file is an input to calibration, not a usable profile: every",
        "threshold is 0 so the whole size ladder is measured compressed.",
    ]
    write_profile(args.out, comps, {p: 0 for p in PRIM_ORDER},
                  args.library_path, prov, algorithms)
    return 0


def read_csv(path):
    """(depth, variant, primitive, size) -> (median us, ok); variant -> compressor."""
    rows = {}
    comp = {}
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        need = {"depth", "variant", "primitive", "size_bytes", "med_us", "ok"}
        if not need.issubset(r.fieldnames or []):
            raise SystemExit("bad CSV header: %s" % r.fieldnames)
        for row in r:
            try:
                depth = int(row["depth"])
                prim = CSV_TO_PRIM[row["primitive"]]
                size = int(row["size_bytes"])
                med = float(row["med_us"])
            except (KeyError, ValueError):
                continue
            v = row["variant"]
            comp.setdefault(v, (row.get("compressor") or v).strip())
            ok = str(row.get("ok", "1")).strip() == "1"
            rows.setdefault((depth, v, prim, size), []).append((med, ok))
    agg = {}
    for key, vals in rows.items():
        agg[key] = (statistics.median([m for m, _ in vals]),
                    all(o for _, o in vals))
    return agg, comp


def effective_score(agg, chosen):
    """Geometric mean of the time ratio the profile would actually deliver.

    For each primitive x size: native time over the chosen variant's time when
    the size clears that primitive's threshold, otherwise 1.0 (native). This
    scores a whole depth's profile, not its best cell.
    """
    logs = []
    cells = sorted({(k[1], k[2]) for k in agg})
    for prim, size in cells:
        nat = agg.get(("native", prim, size))
        if not nat or not nat[1] or nat[0] <= 0:
            continue
        ratio = 1.0
        best = chosen.get(prim)
        if best is not None and size > best["threshold_size"]:
            v = agg.get((best["variant"], prim, size))
            if v and v[1] and v[0] > 0:
                ratio = nat[0] / v[0]
        logs.append(math.log(ratio))
    return math.exp(sum(logs) / len(logs)) if logs else 1.0


def read_meta(path):
    """variant -> {compressor, ag, rs, ar} from the runner's metadata file."""
    meta = {}
    if not path:
        return meta
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            v = row.get("variant")
            if v:
                meta[v] = {k: (row.get(k) or "").strip()
                           for k in ("compressor", "ag", "rs", "ar")}
    return meta


def analyze(agg, margin, nranks, comp_of, meta, default_algorithms):
    variants = sorted({k[0] for k in agg})
    prims = {}
    for prim in PRIM_ORDER:
        sizes = sorted({k[2] for k in agg if k[1] == prim})
        if not sizes:
            continue
        prims[prim] = {"sizes": sizes, "variants": {}, "invalid": []}
        for v in variants:
            per = {}
            for s in sizes:
                if (v, prim, s) in agg:
                    us, ok = agg[(v, prim, s)]
                    if ok:
                        per[s] = us
            missing = [s for s in sizes if s not in per]
            if v != "native" and missing:
                # A combination must be complete to be eligible: a variant
                # that failed or crashed at one size is not "the best".
                prims[prim]["invalid"].append(
                    "%s (failed/incomplete at %s)"
                    % (v, ", ".join(human(s) for s in missing)))
                per = {}
            prims[prim]["variants"][v] = per

    chosen = {}
    for prim, info in prims.items():
        sizes = info["sizes"]
        nat = info["variants"].get("native", {})
        best = None
        for v, per in info["variants"].items():
            if v == "native":
                continue
            wins = []
            for s in sizes:
                if s not in nat or s not in per or nat[s] <= 0 or per[s] <= 0:
                    continue
                wins.append((s, nat[s] / per[s]))
            if not wins:
                continue
            win_map = {s: sp for s, sp in wins}
            # Last losing size below the contiguous winning top block.
            threshold_idx = -1
            for i, s in enumerate(sizes):
                if s in win_map and win_map[s] >= margin:
                    continue
                threshold_idx = i
            top = [s for s in sizes[threshold_idx + 1:] if s in win_map]
            if not top:
                continue
            top_speedups = [win_map[s] for s in top]
            if any(sp < margin for sp in top_speedups):
                # A hole inside the compressed region; be conservative.
                continue
            score = statistics.median(top_speedups)
            threshold = sizes[threshold_idx] if threshold_idx >= 0 else 0
            cand = {
                "variant": v,
                "score": score,
                "threshold_size": threshold,
                "min_speedup": min(top_speedups),
                "max_speedup": max(top_speedups),
                "sizes": top,
                "nonmonotonic": any(
                    s in win_map and win_map[s] >= margin
                    for s in sizes[:threshold_idx + 1]),
            }
            if best is None or cand["score"] > best["score"]:
                best = cand
        chosen[prim] = best

    comps, thresholds, notes = {}, {}, []
    algorithms = dict(default_algorithms)
    algo_key = {"all_gather": "ag", "reduce_scatter": "rs",
                "all_reduce": "ar"}
    for prim in PRIM_ORDER:
        info = prims.get(prim)
        if info is None:
            comps[prim] = None
            thresholds[prim] = 0
            notes.append("%s: not measured" % prim)
            continue
        nat_bad = [s for s in info["sizes"]
                   if ("native", prim, s) in agg and not agg[("native", prim, s)][1]]
        if nat_bad:
            notes.append("  WARNING %s: native failed its own check at %s"
                         % (prim, ", ".join(human(s) for s in nat_bad)))
        if info["invalid"]:
            notes.append("  WARNING %s: excluded %s"
                         % (prim, "; ".join(sorted(set(info["invalid"])))))
        best = chosen[prim]
        if best is None:
            comps[prim] = None
            thresholds[prim] = 0
            notes.append("%s: native throughout (no variant beat x%.3f)"
                         % (prim, margin))
            continue
        comps[prim] = comp_of.get(best["variant"], best["variant"])
        m = meta.get(best["variant"], {})
        k = algo_key.get(prim)
        if k and m.get(k):
            algorithms[prim] = m[k]
        scale = 1 if prim == AR else nranks
        thresholds[prim] = best["threshold_size"] * scale
        notes.append(
            "%s: %s, x%.2f-x%.2f above %s, threshold %d"
            % (prim, best["variant"], best["min_speedup"],
               best["max_speedup"], human(best["threshold_size"]),
               thresholds[prim]))
        if best["nonmonotonic"]:
            notes.append("  WARNING %s: a smaller size won but a larger losing "
                         "size sits below the chosen threshold" % prim)
    return prims, chosen, comps, thresholds, notes, algorithms


def human(n):
    for unit in ["B", "KiB", "MiB", "GiB"]:
        if n < 1024 or unit == "GiB":
            return ("%d %s" % (n, unit)) if unit == "B" else ("%.1f %s" % (n, unit))
        n /= 1024.0
    return str(n)


def print_summary(chosen, comps, thresholds):
    print("%-14s %-28s %10s %10s %10s %10s" %
          ("primitive", "variant(compressor)", "thresh", "med x", "min x",
           "max x"))
    for prim in PRIM_ORDER:
        b = chosen.get(prim)
        if b is None:
            print("%-14s %-28s %10s" % (prim, "native", "-"))
            continue
        label = b["variant"]
        if comps[prim] != b["variant"]:
            label = "%s(%s)" % (b["variant"], comps[prim])
        print("%-14s %-28s %10s %10.2f %10.2f %10.2f" %
              (prim, label, human(thresholds[prim]), b["score"],
               b["min_speedup"], b["max_speedup"]))


def cmd_analyze(args):
    agg_all, comp_of = read_csv(args.csv)
    agg = {(v, p, s): val for (d, v, p, s), val in agg_all.items()
           if d == args.depth}
    meta = read_meta(args.variants_meta)
    for v, m in meta.items():
        if m.get("compressor"):
            comp_of[v] = m["compressor"]
    defaults = {
        "all_gather": args.all_gather_algorithm,
        "reduce_scatter": args.reduce_scatter_algorithm,
        "all_reduce": args.all_reduce_algorithm,
        "depth": args.depth,
    }
    prims, chosen, comps, thresholds, notes, algorithms = analyze(
        agg, args.margin, args.nranks, comp_of, meta, defaults)
    prov = [
        "Generated by tools/calibrate/analyze.py analyze on %s" %
        datetime.datetime.now().isoformat(timespec="seconds"),
        "host: %s   topology: %s   nranks: %d" %
        (args.host or os.uname().nodename, args.topology, args.nranks),
        "margin: x%.3f   sizes(per rank): %s" %
        (args.margin, args.sizes_label or "see CSV"),
        "library md5: %s   plugins md5: %s" %
        (args.lib_md5 or "unknown", args.plugin_md5 or "unknown"),
        "Machine-specific: re-run calibrate after changing nodes, ranks,",
        "HCA/firmware, codec build, or after a large RCCL upgrade.",
    ]
    extra = "\n".join(notes)
    write_profile(args.out, comps, thresholds, args.library_path, prov,
                  algorithms, extra)

    print("calibrated profile: %s" % args.out)
    for n in notes:
        print("  " + n)
    print("")
    print_summary(chosen, comps, thresholds)
    if args.strict and any(v is None for v in comps.values()):
        return 2
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("emit-candidate")
    e.add_argument("--compressor", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--library-path", default="../plugins")
    e.add_argument("--all-gather-algorithm", default="twoshot")
    e.add_argument("--reduce-scatter-algorithm", default="twoshot")
    e.add_argument("--all-reduce-algorithm", default="tripleshot")
    e.add_argument("--depth", type=int, default=1)
    e.set_defaults(func=cmd_emit_candidate)

    a = sub.add_parser("analyze")
    a.add_argument("--csv", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--variants-meta", default=None,
                   help="TSV from the runner: variant, compressor, ag, rs, ar")
    a.add_argument("--topology", required=True)
    a.add_argument("--nranks", type=int, required=True)
    a.add_argument("--host", default=None)
    a.add_argument("--library-path", default="../plugins")
    a.add_argument("--margin", type=float, default=1.02)
    a.add_argument("--lib-md5", default=None)
    a.add_argument("--plugin-md5", default=None)
    a.add_argument("--sizes-label", default=None)
    a.add_argument("--strict", action="store_true",
                   help="exit 2 if any primitive stays native")
    a.add_argument("--all-gather-algorithm", default="twoshot")
    a.add_argument("--reduce-scatter-algorithm", default="twoshot")
    a.add_argument("--all-reduce-algorithm", default="tripleshot")
    a.add_argument("--depth", type=int, default=1)
    a.set_defaults(func=cmd_analyze)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
