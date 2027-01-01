#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""M5.2-2 TOML exporter for tuned COCCL compressor policies (stdlib only).

Maps the ClosedLoopSearcher piecewise decision table to a TOML file that is
accepted by src/coccl-extend/core/config/coccl_config.cc:

  [runtime]               mode = "normal", compression_threshold_bytes
  [compressor_plugins]    compressors = [...], library_path
  [pipeline]              depth, ring_slots, ag_varlen_transport, ...
  [autotune]              enabled = false (explicit tuned policies)
  [normal.<primitive>]    threshold_bytes, inter/intra compressor scopes

Scope semantics verified against coccl_config.cc:
  * cross-leg mixed AG (inter=dietgpu, intra=none) writes BOTH
    [normal.all_gather.inter] compressor="dietgpu" and
    [normal.all_gather.intra] compressor="none" (configured+disabled; the
    primitive layer recognises it as the explicit raw intra leg and it never
    falls back to the default scope);
  * primitives that never win the 5% gate are emitted as
    threshold_bytes = 1 TiB with NO compressor scope subtables, guaranteeing
    zero compression (and zero regression) at every size.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

MIB = 1 << 20
# 1 TiB: larger than any collective payload; threshold check bytes <= T stays
# native for every realistic size.
NATIVE_FALLBACK_THRESHOLD_BYTES = 1 << 40
DEFAULT_DEPTH = 1
DEFAULT_RING_SLOTS = 2
DEFAULT_RATIO = 0.98

OP_TO_SECTION = {
    "ag": "all_gather",
    "all_gather": "all_gather",
    "rs": "reduce_scatter",
    "reduce_scatter": "reduce_scatter",
    "ar": "all_reduce",
    "all_reduce": "all_reduce",
    "a2a": "all_to_all",
    "all_to_all": "all_to_all",
    "sendrecv": "sendrecv",
    "send_recv": "sendrecv",
}
OP_ORDER = ("all_gather", "reduce_scatter", "all_reduce", "all_to_all", "sendrecv")
VALID_TRANSPORTS = ("framed_p2p", "lmax_pad_ring")
# Runtime totalBytes() compares bytes <= thresholdBytes
# (src/coccl-extend/core/runtime/coccl_runtime.cc) with
#   bytes = info.count * typeSize * (nRanks if ScaleBytesByRanks else 1).
# Tuner plans record per-rank input bytes (probe "per_rank_input_bytes"). The
# NCCL count argument conventions map those back differently:
#   all_gather     count = per-rank send chunk -> bytes = per_rank * nRanks
#   reduce_scatter count = per-rank output    -> bytes = per_rank (trait restores it)
#   all_to_all     count = per-peer count     -> bytes = per_rank (trait restores it)
#   all_reduce     count = per-rank elements  -> bytes = per_rank (no trait)
# Only all_gather needs the per-rank -> runtime-total conversion.
OP_SCALES_BY_RANKS = frozenset(("all_gather",))


def _resolve_n_ranks(meta: Dict[str, Any], n_ranks: Optional[int]) -> int:
    if n_ranks is not None:
        try:
            return max(1, int(n_ranks))
        except (TypeError, ValueError):
            pass
    try:
        nodes = int(meta.get("nodes", 1) or 1)
        local_ranks = int(meta.get("local_ranks", 1) or 1)
        return max(1, nodes * local_ranks)
    except (TypeError, ValueError):
        return 1


def _to_total_bytes(threshold_bytes: int, sec: str, n_ranks: int) -> int:
    """Convert a per-rank plan threshold into runtime totalBytes units."""
    value = max(0, int(threshold_bytes))
    if sec in OP_SCALES_BY_RANKS:
        return value * max(1, int(n_ranks))
    return value


def _g(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _toml_str(value: Any) -> str:
    return json.dumps(str(value))


def _section_for(op: Any) -> Optional[str]:
    return OP_TO_SECTION.get(str(op or "").strip().lower())


def _comp_name(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in ("", "none", "raw", "native", "off", "0", "false"):
        return "none"
    return text


def _leg_export_name(comp: Any, transport: Any) -> str:
    """Map a winning plan leg to its exported TOML compressor name.

    Tuner-space comp=="none" + transport=="explicit_p2p" rides the raw
    passthrough channel -> exported as the historical ``"raw"`` compressor
    plugin (no probBits config). comp=="none" with ring/tree/auto stays
    ``"none"`` (explicit raw native-algorithm leg).
    """
    name = _comp_name(comp)
    if name != "none":
        return name
    tp = str(transport or "").strip().lower()
    if tp == "explicit_p2p":
        return "raw"
    return "none"


def _is_compressed(plan: Any) -> bool:
    mode = str(_g(plan, "mode", "native") or "native").strip().lower()
    if mode in ("", "native"):
        return False
    if bool(_g(plan, "gate_fallback", False)):
        return False
    return (_comp_name(_g(plan, "inter_comp", "none")) != "none" or
            _comp_name(_g(plan, "intra_comp", "none")) != "none")


def _speedup(plan: Any) -> float:
    val = _g(plan, "speedup_vs_native", None)
    if val is not None:
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    pct = _g(plan, "speedup_pct", None)
    try:
        return 1.0 + float(pct) / 100.0
    except (TypeError, ValueError):
        return 1.0


def _clamp_int(value: Any, lo: int, hi: int, default: int) -> int:
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, iv))


def _decide_op(entries: List[Any], default_compressor: str) -> Dict[str, Any]:
    """Pick the exported policy for one primitive from its piecewise plans."""
    measured = [p for p in entries
                if str(_g(p, "source", "") or "") != "native_small"]
    compressed = [p for p in measured if _is_compressed(p)]
    if not compressed:
        return {
            "native_only": True,
            "threshold_bytes": NATIVE_FALLBACK_THRESHOLD_BYTES,
            "inter_comp": "none",
            "intra_comp": "none",
            "champion": None,
            "speedup": 1.0,
            "pieces": len(measured),
        }
    champion = max(compressed, key=lambda p: (
        _speedup(p),
        float(_g(p, "measured_bytes", 0) or 0),
        int(_g(p, "size_min_bytes", 0) or 0),
    ))
    inter = _leg_export_name(_g(champion, "inter_comp", "none"),
                             _g(champion, "inter_transport", "auto"))
    intra = _leg_export_name(_g(champion, "intra_comp", "none"),
                             _g(champion, "intra_transport", "auto"))
    if inter == "none" and intra == "none":
        # Defensive: mode says compressed but no leg carries a compressor.
        inter = _comp_name(default_compressor) or "none"
    if inter == "none" and intra == "none":
        return {
            "native_only": True,
            "threshold_bytes": NATIVE_FALLBACK_THRESHOLD_BYTES,
            "inter_comp": "none",
            "intra_comp": "none",
            "champion": champion,
            "speedup": _speedup(champion),
            "pieces": len(measured),
        }
    thresholds = []
    for p in compressed:
        lo = _g(p, "size_min_bytes", None)
        if lo is None:
            continue
        try:
            thresholds.append(max(0, int(lo)))
        except (TypeError, ValueError):
            continue
    threshold = min(thresholds) if thresholds else 0
    return {
        "native_only": False,
        "threshold_bytes": threshold,
        "inter_comp": inter,
        "intra_comp": intra,
        "champion": champion,
        "speedup": _speedup(champion),
        "pieces": len(measured),
    }


def _op_transport(entries: List[Any]) -> Optional[str]:
    ordered = sorted(entries, key=lambda p: (0 if _is_compressed(p) else 1, -_speedup(p)))
    for p in ordered:
        for field in ("inter_transport", "intra_transport"):
            value = str(_g(p, field, "") or "").strip()
            if value in VALID_TRANSPORTS:
                return value
    return None


def _plan_prefers_native_ring(plan: Any) -> bool:
    """True when a winning plan asks an uncompressed/native leg for ring."""
    for field in ("inter_transport", "intra_transport",
                  "inter_algo", "intra_algo"):
        if str(_g(plan, field, "") or "").strip().lower() == "ring":
            return True
    return False


def _native_algo_for(by_op: Dict[str, List[Any]],
                     decisions: Dict[str, Dict[str, Any]]) -> str:
    """Choose [pipeline].native_algo from winning uncompressed/native plans.

    ``native_algo = "ring"`` is only consumed by the native/uncompressed leg
    path (cocclResolveCollectiveConfig -> cocclBackend*), so emit it whenever
    a champion carries an explicit uncompressed ring leg or a measured native
    piece wins with ring. Otherwise keep ``"auto"``.
    """
    for sec, entries in by_op.items():
        d = decisions.get(sec) or {}
        winners: List[Any] = []
        champ = d.get("champion")
        if champ is not None:
            winners.append(champ)
        winners.extend(
            p for p in entries
            if str(_g(p, "source", "") or "") != "native_small"
            and str(_g(p, "mode", "native") or "") == "native")
        if any(_plan_prefers_native_ring(p) for p in winners):
            return "ring"
    return "auto"


def _op_algorithm(sec: str, decision: Dict[str, Any]) -> str:
    """Map the tuned champion's main algorithm to [autotune].*_algorithm."""
    if decision.get("native_only"):
        return "auto"
    champ = decision.get("champion") or {}
    mode = str(_g(champ, "mode", "") or "").strip().lower()
    if mode in ("oneshot", "twoshot"):
        return mode
    if mode == "tripleshot" and sec == "all_reduce":
        return "tripleshot"
    return "auto"


def _plugin_library_dir(path: Any) -> str:
    """compressor_plugins.library_path must be a directory, not a .so file."""
    text = str(path or "").strip()
    if not text:
        return ""
    expanded = Path(text).expanduser()
    name = expanded.name
    if (name.endswith(".so") or ".so." in name or expanded.is_file()):
        parent = expanded.parent
        return str(parent) if str(parent) not in ("", ".") else "."
    return str(expanded)


def summarize_plans(plans: List[Any]) -> Dict[str, Any]:
    """Compact per-primitive summary (also used for cache-hit results)."""
    by_op: Dict[str, List[Any]] = {}
    for p in plans or []:
        sec = _section_for(_g(p, "op"))
        if sec is not None:
            by_op.setdefault(sec, []).append(p)
    summary: Dict[str, Any] = {"ops": {}, "compressed_ops": [], "native_only_ops": []}
    for sec in OP_ORDER:
        if sec not in by_op:
            continue
        d = _decide_op(by_op[sec], "dietgpu")
        champ = d["champion"] or {}
        info = {
            "native_only": bool(d["native_only"]),
            "threshold_bytes": int(d["threshold_bytes"]),
            "inter_comp": d["inter_comp"],
            "intra_comp": d["intra_comp"],
            "speedup_vs_native": round(float(d["speedup"]), 6),
            "mode": _g(champ, "mode", "native") if champ else "native",
            "depth": _clamp_int(_g(champ, "depth", DEFAULT_DEPTH), 1, 16, DEFAULT_DEPTH),
            "ring_slots": _clamp_int(_g(champ, "ring_slots", DEFAULT_RING_SLOTS),
                                     1, 16, DEFAULT_RING_SLOTS),
            "pieces": int(d["pieces"]),
            "algorithm": _op_algorithm(sec, d),
        }
        summary["ops"][sec] = info
        if d["native_only"]:
            summary["native_only_ops"].append(sec)
        else:
            summary["compressed_ops"].append(sec)
    return summary


def render_toml(
    plans: List[Dict[str, Any]],
    plugin_lib_path: str,
    compressor: str = "dietgpu",
    prob_bits: int = 10,
    meta: Optional[Dict[str, Any]] = None,
    n_ranks: Optional[int] = None,
) -> str:
    meta = dict(meta or {})
    n_ranks_resolved = _resolve_n_ranks(meta, n_ranks)
    by_op: Dict[str, List[Any]] = {}
    for p in plans or []:
        sec = _section_for(_g(p, "op"))
        if sec is not None:
            by_op.setdefault(sec, []).append(p)
    default_comp = _comp_name(compressor) or "dietgpu"
    decisions = {sec: _decide_op(entries, default_comp)
                 for sec, entries in by_op.items()}
    thresholds_total = {
        sec: int(d["threshold_bytes"]) if d["native_only"]
        else _to_total_bytes(int(d["threshold_bytes"]), sec, n_ranks_resolved)
        for sec, d in decisions.items()
    }

    active_names = {
        name
        for d in decisions.values() if not d["native_only"]
        for name in (d["inter_comp"], d["intra_comp"]) if name != "none"
    }
    # Historical frozen coccl-2n8r.toml lists raw first: ["raw", "dietgpu"].
    compressors_used = (["raw"] if "raw" in active_names else []) + sorted(
        name for name in active_names if name != "raw")
    if compressors_used and not str(plugin_lib_path or "").strip():
        raise ValueError("plugin_lib_path is required when compressor scopes are enabled")
    plugin_library_dir = _plugin_library_dir(plugin_lib_path)

    # Pipeline globals: take the strongest compressed champion, else defaults.
    comp_champs = [d for d in decisions.values() if not d["native_only"] and d["champion"]]
    champ = max(comp_champs, key=lambda d: (float(d["speedup"]),
                                            int(d["threshold_bytes"]))) if comp_champs else None
    depth = _clamp_int(_g(champ["champion"], "depth", DEFAULT_DEPTH) if champ else DEFAULT_DEPTH,
                       1, 16, DEFAULT_DEPTH)
    ring_slots = _clamp_int(
        _g(champ["champion"], "ring_slots", DEFAULT_RING_SLOTS) if champ else DEFAULT_RING_SLOTS,
        1, 16, DEFAULT_RING_SLOTS)
    ag_entries = by_op.get("all_gather", [])
    ag_transport = _op_transport(ag_entries) or VALID_TRANSPORTS[0]

    native_ops = [sec for sec in OP_ORDER if sec in decisions and decisions[sec]["native_only"]]
    comp_ops = [sec for sec in OP_ORDER if sec in decisions and not decisions[sec]["native_only"]]
    runtime_threshold = (min(thresholds_total[s] for s in comp_ops)
                         if comp_ops else NATIVE_FALLBACK_THRESHOLD_BYTES)

    generated_at = meta.get("generated_at") or (
        _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat())
    lines: List[str] = [
        "# COCCL tuned configuration generated by tools/tuner/export_toml.py",
        f"# hw_key: {meta.get('hw_key') or 'unknown'}",
        f"# plugin_key: {meta.get('plugin_key') or 'unknown'}",
        f"# generated_at: {generated_at}",
    ]
    for sec in OP_ORDER:
        if sec not in decisions:
            continue
        d = decisions[sec]
        if d["native_only"]:
            lines.append(f"# {sec}: native fallback at all sizes (below 5% gate)")
        else:
            ch = d["champion"] or {}
            lines.append(
                f"# {sec}: threshold_bytes={thresholds_total[sec]} "
                f"(per_rank={d['threshold_bytes']}, n_ranks={n_ranks_resolved}) "
                f"mode={_g(ch, 'mode', 'compressed')} inter={d['inter_comp']} "
                f"intra={d['intra_comp']} speedup={float(d['speedup']):.4f}x")

    lines += [
        "",
        "[runtime]",
        'mode = "normal"',
        f"compression_threshold_bytes = {runtime_threshold}",
        "",
        "[compressor_plugins]",
        "compressors = [" + ", ".join(_toml_str(c) for c in compressors_used) + "]",
    ]
    if plugin_library_dir:
        lines.append(f"library_path = {_toml_str(plugin_library_dir)}")
    algo_ag = _op_algorithm("all_gather", decisions["all_gather"]) if "all_gather" in decisions else "auto"
    algo_rs = _op_algorithm("reduce_scatter", decisions["reduce_scatter"]) if "reduce_scatter" in decisions else "auto"
    algo_ar = _op_algorithm("all_reduce", decisions["all_reduce"]) if "all_reduce" in decisions else "auto"
    lines += [
        "",
        "[pipeline]",
        f"depth = {depth}",
        f"ring_slots = {ring_slots}",
        "batch_enabled = false",
        f"ag_varlen_transport = {_toml_str(ag_transport)}",
        f"native_algo = {_toml_str(_native_algo_for(by_op, decisions))}",
        "raw_p2p = false",
        f"lmax_breaker_ratio = {float(meta.get('lmax_breaker_ratio', DEFAULT_RATIO))}",
        "",
        "[autotune]",
        "enabled = false",
        f"all_gather_algorithm = {_toml_str(algo_ag)}",
        f"reduce_scatter_algorithm = {_toml_str(algo_rs)}",
        f"all_reduce_algorithm = {_toml_str(algo_ar)}",
        f"warmup = {_clamp_int(meta.get('warmup', 2), 0, 100000, 2)}",
        f"iterations = {_clamp_int(meta.get('iters', 6), 1, 100000, 6)}",
    ]

    for sec in OP_ORDER:
        if sec not in decisions:
            continue
        d = decisions[sec]
        lines += ["", f"[normal.{sec}]",
                  f"threshold_bytes = {int(thresholds_total[sec])}"]
        if d["native_only"]:
            continue  # no scope subtables: guaranteed native at every size
        ch = d["champion"] or {}
        champ_mode = str(_g(ch, "mode", "") or "").strip().lower()
        if champ_mode == "oneshot":
            # Flat/oneshot flows read the primitive's `default` scope, not the
            # inter/intra leg scopes. Emit a single [normal.<op>.default].
            name = d["inter_comp"] if d["inter_comp"] != "none" else d["intra_comp"]
            lines += ["", f"[normal.{sec}.default]"]
            if name in ("none", "raw"):
                lines.append(f"compressor = {_toml_str(name)}")
                continue
            lines.append("enabled = true")
            lines.append(f"compressor = {_toml_str(name)}")
            if name == default_comp and prob_bits is not None:
                lines += ["", f"[normal.{sec}.default.config]",
                          f"probBits = {int(prob_bits)}"]
            continue
        for scope, name in (("inter", d["inter_comp"]), ("intra", d["intra_comp"])):
            lines += ["", f"[normal.{sec}.{scope}]"]
            if name == "none":
                lines.append('compressor = "none"')
                continue
            if name == "raw":
                # Explicit raw leg: matches frozen coccl-2n8r.toml (no probBits).
                lines.append('compressor = "raw"')
                continue
            lines.append("enabled = true")
            lines.append(f"compressor = {_toml_str(name)}")
            if name == default_comp and prob_bits is not None:
                lines += ["", f"[normal.{sec}.{scope}.config]",
                          f"probBits = {int(prob_bits)}"]
    return "\n".join(lines) + "\n"


def export_toml(
    plans: List[Dict[str, Any]],
    out_path: str,
    plugin_lib_path: str,
    compressor: str = "dietgpu",
    prob_bits: int = 10,
    meta: Optional[Dict[str, Any]] = None,
    n_ranks: Optional[int] = None,
) -> str:
    text = render_toml(plans, plugin_lib_path, compressor=compressor,
                       prob_bits=prob_bits, meta=meta, n_ranks=n_ranks)
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)
    return str(out)


def _resolve_plugin_lib_path(db: Any, hw_key: Optional[str], plugin_key: Optional[str],
                             compressor: str, explicit: Optional[str],
                             probe_toml: Optional[str]) -> str:
    if explicit:
        return str(Path(explicit).expanduser())
    if hw_key and plugin_key:
        pb = db.load_plugin_basis(hw_key, plugin_key) or {}
        path = (pb.get("plugin_fp") or {}).get("path")
        if path:
            return str(path)
    env_dir = os.environ.get("COCCL_PLUGIN_PATH")
    if env_dir:
        cand = Path(env_dir.split(os.pathsep)[0]) / f"lib{compressor}.so"
        if cand.is_file():
            return str(cand)
    try:
        import fingerprint as tuner_fp
        found = tuner_fp.find_plugin_so(compressor, probe_toml)
        if found:
            return str(found)
    except Exception:  # noqa: BLE001
        pass
    return ""


def _main(argv: Optional[List[str]] = None) -> int:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Export tuned COCCL TOML config")
    parser.add_argument("--db-dir", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--hw-key", default=None)
    parser.add_argument("--plugin-key", default=None)
    parser.add_argument("--plans-json", default=None,
                        help="Read plans from a JSON file (DB plans doc or list)")
    parser.add_argument("--plugin-lib-path", default=None)
    parser.add_argument("--compressor", default="dietgpu")
    parser.add_argument("--prob-bits", type=int, default=10)
    parser.add_argument("--probe-toml", default=os.environ.get("COCCL_CONFIG_FILE"))
    parser.add_argument("--n-ranks", type=int, default=None,
                        help="World size for totalBytes threshold scaling")
    args = parser.parse_args(argv)

    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import db as tuner_db  # noqa: E402

    db = tuner_db.TunerDB(args.db_dir)
    hw_key, plugin_key = args.hw_key, args.plugin_key
    meta: Dict[str, Any] = {"probe_bin": str(repo / "tools" / "probe" / "coccl_probe")}
    if args.plans_json:
        doc = json.loads(Path(args.plans_json).expanduser().read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            plans = doc.get("plans", [])
            hw_key = hw_key or doc.get("hw_key")
            plugin_key = plugin_key or doc.get("plugin_key")
        else:
            plans = doc
    else:
        if not (hw_key and plugin_key):
            files = sorted(db.plans_dir.glob("*.json"))
            if len(files) != 1:
                print(json.dumps({
                    "error": "specify --hw-key/--plugin-key (or --plans-json); "
                             f"found {len(files)} plans in {db.plans_dir}",
                    "plans_keys": [f.stem for f in files],
                }), file=sys.stderr)
                return 2
            hw_key, plugin_key = files[0].stem.split("__", 1)
        doc = db.load_plans(hw_key, plugin_key)
        if doc is None:
            print(json.dumps({"error": "no plans found for key pair",
                              "hw_key": hw_key, "plugin_key": plugin_key}),
                  file=sys.stderr)
            return 2
        plans = doc.get("plans", [])
    meta.update({"hw_key": hw_key, "plugin_key": plugin_key})
    lib_path = _resolve_plugin_lib_path(db, hw_key, plugin_key, args.compressor,
                                        args.plugin_lib_path, args.probe_toml)
    try:
        out_path = export_toml(plans, args.out, lib_path, compressor=args.compressor,
                               prob_bits=args.prob_bits, meta=meta,
                               n_ranks=args.n_ranks)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps({
        "out": out_path, "hw_key": hw_key, "plugin_key": plugin_key,
        "plan_count": len(plans), "plugin_lib_path": lib_path,
        "summary": summarize_plans(plans),
    }, sort_keys=True))
    return 0


__all__ = [
    "render_toml", "export_toml", "summarize_plans",
    "NATIVE_FALLBACK_THRESHOLD_BYTES", "OP_ORDER",
]


if __name__ == "__main__":
    sys.exit(_main())
