#!/usr/bin/env python3
"""Run a calibration plan and emit one COCCL profile per case.

    tools/calibrate/run.py tools/calibrate/sweep.toml

The plan (TOML, see sweep.toml.example) lists cases; a case is a topology
(nodes x ranks_per_node), a set of compressors, optional algorithms and a list
of pipeline depths. For every case this script:

  1. builds the variant list: native + each compressor x paired algorithms
     (the AG/RS shot and the AllReduce shot are independent settings, so the
     two axes are paired: 2 x 3 shots means 3 launches, not a 6-way product);
  2. for every depth, launches one mpirun per variant (COCCL configuration is
     process-local and immutable, so variants cannot share a process);
  3. inside each mpirun, measures every primitive at the probe sizes (by
     default 3 points of the size ladder) with correctness checks;
  4. per depth, fills the remaining ladder sizes per variant with a linear
     cost model (measured cost is linear in bytes once bandwidth-bound; the
     choice loses <2% versus measuring every size), drops failed/incomplete
     variants, picks the best remaining variant per primitive by speedup over
     native and derives the threshold;
  5. scores each depth's whole profile (geometric mean of the delivered
     speedup), picks the winner (ties within 0.5% go to the shallower depth)
     and writes one configs/calibrated-<host>-<case>.toml with that depth.

Set `probe_sizes` equal to `sizes` for an exhaustive scan (measure every size).

Exit status: 0 when every case produced a profile; 1 if a depth had no usable
data; 2 on a bad plan.
"""

import argparse
import contextlib
import datetime
import io
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time

try:
    import tomllib
except ImportError:  # pragma: no cover - environment guard
    sys.stderr.write("calibrate: Python >= 3.11 is required (tomllib)\n")
    sys.exit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402


def die(msg, code=2):
    print("calibrate: " + msg, file=sys.stderr)
    sys.exit(code)


def sanitize(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "case"


def load_plan(path):
    if not os.path.isfile(path):
        die("missing plan %s (copy sweep.toml.example)" % path)
    with open(path, "rb") as f:
        try:
            cfg = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            die("bad TOML in %s: %s" % (path, exc))
    sw = cfg.get("sweep", {})
    cases = cfg.get("case") or cfg.get("cases") or []
    if not isinstance(cases, list) or not cases:
        die("%s has no [[case]] entries" % path)
    if sw.get("depth") is not None:
        for case in cases:
            case.setdefault("depth", sw["depth"])
    return sw, cases


COLL_ALGOS = {"oneshot", "twoshot"}
AR_ALGOS = {"oneshot", "twoshot", "tripleshot"}

DEFAULTS = {
    "sizes": "8M,16M,32M,64M,128M,256M,512M",
    "primitives": "allgather,reducescatter,alltoall,allreduce",
    "warmup": 3,
    "iters": 10,
    "repeats": 1,
    "margin": 1.02,
    "library_path": "build/plugins",
    "depth": [1],
    "bitwise_variants": ["native", "dietgpu", "p2p"],
    "lossy_tol": 0.5,
    "algorithms": ["oneshot", "twoshot"],
    "ar_algorithm": ["oneshot", "twoshot", "tripleshot"],
    "run_timeout": 900,
    "mpi": "mpirun",
    "mpi_flags": [],
    "forward_env": ["LD_LIBRARY_PATH", "NCCL_NCHANNELS_PER_PEER",
                    "NCCL_DEBUG", "NCCL_IB_HCA", "NCCL_SOCKET_IFNAME",
                    "NCCL_IB_GID_INDEX", "HIP_VISIBLE_DEVICES"],
}


def resolve_library(rel):
    path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        die("library_path does not exist: %s (resolved from %r)"
            % (path, rel))
    return path


def library_for_profile(path):
    """Prefer a path relative to configs/ when the codecs live in the repo."""
    try:
        if os.path.commonpath([path, ROOT]) == ROOT:
            return os.path.relpath(path, os.path.join(ROOT, "configs"))
    except ValueError:
        pass
    return path


def as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def parse_depths(value, name):
    depths = []
    for v in as_list(value) or [1]:
        if isinstance(v, str):
            die("case %r: depth %r is not supported; give an integer in "
                "[1,16] (\"auto\" depth is experimental and not calibrated "
                "here)" % (name, v))
        try:
            d = int(v)
        except (TypeError, ValueError):
            die("case %r: depth %r is not an integer" % (name, v))
        if d < 1 or d > 16:
            die("case %r: depth %d outside the library range [1,16] "
                "(out-of-range depths silently fall back to 1 there)"
                % (name, d))
        depths.append(d)
    return depths


def expand_cases(cases):
    """Apply defaults; a depth list stays one case and is swept internally."""
    out = []
    seen = set()
    for case in cases:
        nodes = int(case.get("nodes", 1))
        ranks = int(case.get("ranks_per_node", 4))
        name = str(case.get("name") or "%dn%dr" % (nodes, ranks))
        base, i = name, 0
        while name in seen:
            i += 1
            name = "%s_%d" % (base, i)
        seen.add(name)
        item = dict(case)
        item["name"] = name
        item["nodes"] = nodes
        item["ranks_per_node"] = ranks
        item["depths"] = parse_depths(case.get("depth"), name)
        out.append(item)
    return out


def resolve_probe_sizes(case, sw):
    """Evaluation grid (the full ladder) and the sizes actually measured.

    Measured points are a small subset of the grid; the analyzer fits a piece
    wise linear model per variant and evaluates the full grid from it. Set
    probe_sizes = sizes (or a longer list) for an exhaustive scan.
    """
    sizes_str = case.get("sizes") or sw.get("sizes", DEFAULTS["sizes"])
    grid = A.parse_sizes(sizes_str)
    raw = case.get("probe_sizes", sw.get("probe_sizes"))
    probe = A.probes_for(grid) if raw in (None, "") else A.parse_sizes(raw)
    if any(p < grid[0] or p > grid[-1] for p in probe):
        die("case %r: probe_sizes must lie inside the evaluation sizes"
            % case["name"])
    if len(probe) < 2 and len(grid) > 1:
        die("case %r: at least 2 probe_sizes are needed; the model "
            "interpolates between them" % case["name"])
    return grid, sorted(set(probe)), sizes_str


def size_label(n):
    if n >= 1024 ** 3:
        return "%gG" % (n / float(1024 ** 3))
    if n >= 1024 ** 2:
        return "%gM" % (n / float(1024 ** 2))
    if n >= 1024:
        return "%gK" % (n / float(1024))
    return str(n)


def check_algo(value, allowed, what):
    if value not in allowed:
        die("%s must be one of %s, got %r"
            % (what, ", ".join(sorted(allowed)), value))


LOSSY = {"sdp4bit"}


def discover_compressors(lib_dir):
    names = []
    for fn in sorted(os.listdir(lib_dir)):
        if fn.startswith("lib") and fn.endswith(".so"):
            names.append(fn[3:-3])
    return names


def build_variants(case, sw):
    comps = as_list(case.get("compressors"))
    if not comps:
        lib_dir = resolve_library(sw.get("library_path",
                                         DEFAULTS["library_path"]))
        found = discover_compressors(lib_dir)
        comps = [n for n in found if n not in LOSSY] or found
        if not comps:
            die("case %r: no compressor plugins in %s; list compressors "
                "explicitly or install a codec" % (case["name"], lib_dir))
        print("   compressors not listed; detected: %s" % ", ".join(comps))
    algos = as_list(case.get("algorithms")) or as_list(
        sw.get("algorithms")) or DEFAULTS["algorithms"]
    for algo in algos:
        check_algo(algo, COLL_ALGOS, "algorithms entry")
    ars = as_list(case.get("ar_algorithm")) or as_list(
        sw.get("ar_algorithm")) or DEFAULTS["ar_algorithm"]
    for ar in ars:
        check_algo(ar, AR_ALGOS, "ar_algorithm entry")
    variants = [{"name": "native", "compressor": "native", "ag": algos[0],
                 "rs": algos[0], "ar": ars[0]}]
    seen = {"native"}
    # The AG/RS shot and the AllReduce shot are independent settings: one
    # process measures all four primitives, so pairing the two axes covers
    # every shot of both with max(len, len) launches instead of the full
    # cross-product (2 x 3 -> 3 launches, not 6). No measured cell is lost.
    runs = max(len(algos), len(ars))
    for comp in comps:
        for i in range(runs):
            algo = algos[i % len(algos)]
            ar = ars[i % len(ars)]
            parts = [comp]
            if len(algos) > 1:
                parts.append(algo)
            if len(ars) > 1:
                parts.append("ar-" + ar)
            label = "-".join(parts)
            if label in seen:
                die("duplicate variant label %r" % label)
            seen.add(label)
            variants.append({"name": label, "compressor": comp,
                             "ag": algo, "rs": algo, "ar": ar})
    return variants


def run_command(variants, case, sw, args, results):
    """Execute every variant x repeat; return successful variants and rows."""
    nodes = int(case.get("nodes", 1))
    ranks = int(case.get("ranks_per_node", 4))
    np = nodes * ranks
    hostfile = case.get("hostfile") or ""
    mpi = sw.get("mpi", DEFAULTS["mpi"])
    slurm = os.path.basename(mpi) == "srun"
    if nodes > 1 and hostfile in ("", "localhost", "local") and not slurm:
        die("case %r spans %d nodes but has no hostfile"
            % (case["name"], nodes))
    depths = case.get("depths") or [1]
    grid, probe, _ = resolve_probe_sizes(case, sw)
    sizes = ",".join(str(p) for p in probe)
    prims = case.get("primitives") or sw.get("primitives",
                                            DEFAULTS["primitives"])
    if len(probe) < len(grid):
        print("   measuring %d of %d sizes (%s); the rest is modelled"
              % (len(probe), len(grid), sizes))
    warmup = int(sw.get("warmup", DEFAULTS["warmup"]))
    iters = int(sw.get("iters", DEFAULTS["iters"]))
    repeats = int(sw.get("repeats", DEFAULTS["repeats"]))
    timeout = float(sw.get("run_timeout", DEFAULTS["run_timeout"]))
    bitwise = set(sw.get("bitwise_variants", DEFAULTS["bitwise_variants"]))
    lossy_tol = float(sw.get("lossy_tol", DEFAULTS["lossy_tol"]))
    mpi_flags = list(sw.get("mpi_flags", DEFAULTS["mpi_flags"]))
    forward = list(sw.get("forward_env", DEFAULTS["forward_env"]))
    lib_abs = resolve_library(sw.get("library_path",
                                     DEFAULTS["library_path"]))
    bin_path = sw.get("calibrate_binary") or os.path.join(HERE, "calibrate")
    if not os.path.isabs(bin_path):
        bin_path = os.path.join(ROOT, bin_path)
    if not os.access(bin_path, os.X_OK):
        die("%s not built; run 'make calibrate'" % bin_path)
    sync_cmd = sw.get("sync_cmd", "")

    case_dir = os.path.join(results, sanitize(case["name"]))
    os.makedirs(case_dir, exist_ok=True)
    rows = []
    checks = []
    ok_by_depth = {d: [] for d in depths}
    failures = []
    dead = set()

    for rep in range(1, repeats + 1):
        for depth in depths:
            for var in variants:
                if depth in dead:
                    continue
                name = var["name"]
                log = os.path.join(case_dir, "%s-d%d-r%d.log"
                                   % (name, depth, rep))
                cfg = ""
                enable = 0
                if name != "native":
                    cfg = os.path.join(case_dir, "%s-d%d.toml"
                                       % (sanitize(name), depth))
                    A.write_profile(
                        cfg,
                        {p: var["compressor"] for p in A.PRIM_ORDER},
                        {p: 0 for p in A.PRIM_ORDER},
                        lib_abs,
                        ["Calibration candidate for variant %r, depth %d; "
                         "threshold 0." % (name, depth),
                         "Not a deployment profile."],
                        {"all_gather": var["ag"],
                         "reduce_scatter": var["rs"],
                         "all_reduce": var["ar"], "depth": depth})
                    enable = 1

                if sync_cmd and not args.dry_run:
                    subprocess.run(sync_cmd, shell=True, check=True)

                env = None
                if slurm:
                    # srun inherits the caller's environment; Slurm places the
                    # tasks in the allocation, so no hostfile is needed.
                    cmd = [mpi] + mpi_flags + ["-n", str(np)]
                    if nodes > 1:
                        cmd += ["--nodes", str(nodes),
                                "--ntasks-per-node", str(ranks)]
                    env = dict(os.environ)
                    env.update({"CALIBRATE_LOCAL_SIZE": str(ranks),
                                "COCCL_ENABLE": str(enable),
                                "COCCL_CONFIG_FILE": cfg})
                else:
                    cmd = [mpi] + mpi_flags + ["-np", str(np)]
                    if hostfile and hostfile not in ("localhost", "local"):
                        cmd += ["--hostfile", hostfile]
                    for env_name in forward:
                        if os.environ.get(env_name):
                            cmd += ["-x", env_name]
                    cmd += ["-x", "CALIBRATE_LOCAL_SIZE=%d" % ranks,
                            "-x", "COCCL_ENABLE=%d" % enable,
                            "-x", "COCCL_CONFIG_FILE=%s" % cfg]
                cmd += [bin_path, "--variant", name,
                        "--compressor", var["compressor"],
                        "--sizes", sizes,
                        "--check-sizes", ",".join(str(p) for p in grid),
                        "--primitives", prims,
                        "--warmup", str(warmup), "--iters", str(iters)]
                if name in bitwise:
                    cmd += ["--bitwise"]
                else:
                    cmd += ["--tol", str(lossy_tol)]

                place = "slurm" if slurm else (
                    "hostfile=%s" % (hostfile or "local"))
                print("== [%s] d%d %s rep%d np=%d %s" %
                      (case["name"], depth, name, rep, np, place))
                if args.dry_run:
                    print("   " + " ".join(cmd))
                    continue

                rc = 0
                t0 = time.time()
                with open(log, "w") as lf:
                    proc = subprocess.Popen(cmd, stdout=lf,
                                            stderr=subprocess.STDOUT,
                                            env=env,
                                            start_new_session=True)
                    try:
                        rc = proc.wait(timeout=timeout)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        rc = -9
                dur = time.time() - t0
                if rc != 0:
                    failures.append("d%d %s rc=%d" % (depth, name, rc))
                    print("   FAILED rc=%d after %.0fs (log %s); excluded"
                          % (rc, dur, log))
                    if name == "native":
                        dead.add(depth)
                    continue
                parsed = parse_log(log)
                if not parsed:
                    failures.append("d%d %s no rows" % (depth, name))
                    print("   FAILED no CSV rows (log %s); excluded" % log)
                    if name == "native":
                        dead.add(depth)
                    continue
                parsed_checks = parse_checks(log)
                # parse_checks drops the "check" tag: [variant, compressor,
                # primitive, size, ok, err, bit_errs].
                bad_checks = [c for c in parsed_checks if c[4] != "1"]
                if bad_checks:
                    failures.append(
                        "d%d %s correctness failed at %s" %
                        (depth, name,
                         ", ".join("%s/%s" % (c[2], size_label(int(c[3])))
                                   for c in bad_checks)))
                    print("   FAILED correctness check at %s; excluded"
                          % ", ".join("%s/%s" % (c[2], size_label(int(c[3])))
                                      for c in bad_checks))
                    if name == "native":
                        dead.add(depth)
                    continue
                for c in parsed_checks:
                    checks.append("%d,%s" % (depth, ",".join(c)))
                rows.extend("%d,%s" % (depth, row) for row in parsed)
                ok_by_depth[depth].append(var)
                print("   ok %.0fs, %d rows" % (dur, len(parsed)))

    if args.dry_run:
        return None, {}, []

    csv_path = os.path.join(case_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        f.write("depth,variant,compressor,primitive,size_bytes,nranks,iters,"
                "min_us,med_us,gbps,ok,err,bit_errs\n")
        for row in rows:
            f.write(row + "\n")
    if checks:
        with open(os.path.join(case_dir, "checks.csv"), "w", newline="") as f:
            f.write("depth,variant,compressor,primitive,size_bytes,ok,err,"
                    "bit_errs\n")
            for row in checks:
                f.write(row + "\n")
    if not any(ok_by_depth[d] for d in depths):
        die("case %r: no depth produced data" % case["name"], 1)
    return csv_path, ok_by_depth, failures


def parse_log(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            parts = line.split(",")
            if len(parts) != 12:
                continue
            if parts[2] not in A.CSV_TO_PRIM:
                continue
            if parts[0] == "variant":
                continue
            rows.append(line)
    return rows


def parse_checks(path):
    """Correctness-only rows: check,variant,compressor,primitive,size,ok,err,bits."""
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("check,"):
                continue
            parts = line.split(",")
            if len(parts) != 8 or parts[3] not in A.CSV_TO_PRIM:
                continue
            rows.append(parts[1:])
    return rows


def analyze_case(case, sw, csv_path, ok_by_depth, failures, args, results):
    name = case["name"]
    nodes = int(case.get("nodes", 1))
    ranks = int(case.get("ranks_per_node", 4))
    nranks = nodes * ranks
    depths = case.get("depths") or [1]
    grid, probe, sizes_label = resolve_probe_sizes(case, sw)
    margin = float(sw.get("margin", DEFAULTS["margin"]))
    lib_rel = library_for_profile(
        resolve_library(sw.get("library_path", DEFAULTS["library_path"])))
    host = platform.node().split(".")[0]
    algos0 = as_list(sw.get("algorithms")) or DEFAULTS["algorithms"]
    ars0 = as_list(case.get("ar_algorithm") or sw.get("ar_algorithm")) or \
        DEFAULTS["ar_algorithm"]

    agg_all, comp_of = A.read_csv(csv_path)
    per_depth = {}
    for depth in sorted({k[0] for k in agg_all}):
        agg = {(v, p, s): val
               for (d, v, p, s), val in agg_all.items() if d == depth}
        if not any(k[0] == "native" for k in agg):
            failures.append("d%d native missing" % depth)
            continue
        if len(probe) < len(grid):
            agg, _ = A.fill_grid(agg, grid)
        variants = ok_by_depth.get(depth, [])
        meta = {v["name"]: {"compressor": v["compressor"], "ag": v["ag"],
                            "rs": v["rs"], "ar": v["ar"]}
                for v in variants}
        for v, m in meta.items():
            comp_of[v] = m["compressor"]
        defaults = {
            "all_gather": algos0[0],
            "reduce_scatter": algos0[0],
            "all_reduce": ars0[0],
            "depth": depth,
        }
        prims, chosen, comps, thresholds, notes, algorithms = A.analyze(
            agg, margin, nranks, comp_of, meta, defaults)
        per_depth[depth] = {
            "score": A.effective_score(agg, chosen),
            "chosen": chosen, "comps": comps, "thresholds": thresholds,
            "notes": notes, "algorithms": algorithms, "agg": agg,
        }
    if not per_depth:
        die("case %r: no depth produced usable data" % name, 1)

    best = max(r["score"] for r in per_depth.values())
    # A <=0.5% "gain" is noise; prefer the shallower depth (less memory).
    depth = min(d for d, r in per_depth.items()
                if r["score"] >= best * 0.995)
    win = per_depth[depth]
    compared = ", ".join("d%d x%.3f" % (d, r["score"])
                         for d, r in sorted(per_depth.items()))

    os.makedirs(os.path.join(ROOT, "configs"), exist_ok=True)
    out = os.path.join(ROOT, "configs",
                       "calibrated-%s-%s.toml" % (host, sanitize(name)))
    prov = [
        "Generated by tools/calibrate/run.py on %s" %
        datetime.datetime.now().isoformat(timespec="seconds"),
        "case: %s   topology: %dx%d = %d ranks" % (name, nodes, ranks, nranks),
        "sizes(per rank) measured: %s   evaluated: %s   margin: x%.3f"
        % (",".join(size_label(p) for p in probe), sizes_label, margin),
        "depth compared: %s -> chose depth %d" % (compared, depth),
        "variants kept: %s" % ", ".join(
            v["name"] for v in ok_by_depth.get(depth, [])),
    ]
    if len(probe) < len(grid):
        prov.append(
            "model mode: %d of %d sizes measured (%s); the remaining "
            "evaluation sizes are interpolated per variant (linear in bytes)"
            % (len(probe), len(grid),
               ",".join(size_label(p) for p in probe)))
    prov.append("correctness: every evaluated size passed the oracle "
                "(%s; see checks.csv)" % sizes_label)
    if failures:
        prov.append("variants excluded: %s" % ", ".join(failures))
    prov += [
        "Machine-specific: re-run calibrate after changing nodes, ranks,",
        "HCA/firmware, codec build, or after a large RCCL upgrade.",
    ]
    A.write_profile(out, win["comps"], win["thresholds"], lib_rel, prov,
                    win["algorithms"], "\n".join(win["notes"]))

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        print("calibrated profile: %s" % out)
        print("depth compared: %s -> chose depth %d" % (compared, depth))
        if len(probe) < len(grid):
            print("sizes: measured %s, evaluated %s (per-variant linear "
                  "interpolation for the rest)"
                  % (",".join(size_label(p) for p in probe), sizes_label))
        print("")
        for n in win["notes"]:
            print("  " + n)
        print("")
        A.print_summary(win["chosen"], win["comps"], win["thresholds"])
    text = buf.getvalue()
    summary = os.path.join(os.path.dirname(csv_path), "summary.txt")
    with open(summary, "w") as f:
        f.write(text)
    print(text, end="")
    print("wrote %s (summary %s)\n" % (out, summary))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", nargs="?",
                    default=os.path.join(HERE, "sweep.toml"),
                    help="plan TOML (default tools/calibrate/sweep.toml)")
    ap.add_argument("--case", action="append", default=None,
                    help="only run this case name (repeatable)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the mpirun commands, run nothing")
    ap.add_argument("--results-dir", default=None,
                    help="run tree root (default <repo>/calibrate-results); "
                         "must be visible on every node")
    args = ap.parse_args()

    sw, cases = load_plan(args.plan)
    cases = expand_cases(cases)
    if args.case:
        wanted = set(args.case)
        names = {c["name"] for c in cases}
        missing = wanted - names
        if missing:
            die("unknown case(s): %s" % ", ".join(sorted(missing)))
        cases = [c for c in cases if c["name"] in wanted]

    results_root = args.results_dir or os.path.join(ROOT, "calibrate-results")
    results_root = os.path.abspath(results_root)
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results = os.path.join(results_root, ts)
    os.makedirs(results, exist_ok=True)
    latest = os.path.join(results_root, "latest")
    with contextlib.suppress(FileExistsError):
        os.symlink(results, latest)
    if os.path.islink(latest) and os.readlink(latest) != results:
        os.unlink(latest)
        os.symlink(results, latest)

    with open(os.path.join(results, "plan.toml"), "wb") as f:
        with open(args.plan, "rb") as src:
            f.write(src.read())
    with open(os.path.join(results, "README.txt"), "w") as f:
        f.write("plan: %s\n" % os.path.abspath(args.plan))
        f.write("date: %s\nhost: %s\n" % (
            datetime.datetime.now().isoformat(timespec="seconds"),
            socket.gethostname()))
        f.write("cases: %s\n" % ", ".join(c["name"] for c in cases))

    produced = []
    for case in cases:
        variants = build_variants(case, sw)
        csv_path, ok_by_depth, failures = run_command(
            variants, case, sw, args, results)
        if args.dry_run:
            continue
        if not csv_path:
            continue
        produced.append(analyze_case(case, sw, csv_path, ok_by_depth,
                                     failures, args, results))

    if args.dry_run:
        print("dry run: nothing executed")
        return 0
    print("profiles written: %d" % len(produced))
    print("results: %s" % results)
    return 0 if produced else 1


if __name__ == "__main__":
    sys.exit(main())
