#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI entry point for the COCCL local incremental basis tuner.

Flow:
  1. Scan local fingerprints (<5 ms) and derive hw_key/plugin_key.
  2. Query the two-layer JSON DB for an exact incremental status.
  3. HIT / NEED_PLANS (basis ready): 0 mpirun, return merged M4 basis.
     NEED_PLUGIN_ONLY: with COCCL_TUNER_AUTO=1 run probe --basis-scope plugin
       (codec + rho only) and reuse hardware_basis untouched.
     NEED_FULL_BASIS: with COCCL_TUNER_AUTO=1 run probe --basis-scope all.
  4. With COCCL_TUNER_AUTO=0 any needed probe is skipped: 0 mpirun, safe
     fallback=native, and a one-line hint command is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import db as tuner_db  # noqa: E402
import fingerprint as tuner_fp  # noqa: E402

SCHEMA = "coccl.tuner.incremental_result.v1"

PROBE_EXPORT_VARS = (
    "PATH",
    "LD_LIBRARY_PATH",
    "ROCM_PATH",
    "HIP_PATH",
    "COCCL_ENABLE",
    "COCCL_CONFIG_FILE",
    "COCCL_BUFFER_BACKEND",
    "COCCL_PLUGIN_PATH",
    "COCCL_LOG_LEVEL",
    "COCCL_STAGE_GPU_TIME",
    "COCCL_PIPELINE_TRACE",
    "COCCL_PIPELINE_PLAN",
    "COCCL_TUNER_SAMPLE_FILE",
    "NCCL_DEBUG",
    "NCCL_DEBUG_SUBSYS",
    "NCCL_DEBUG_FILE",
    "NCCL_IB_HCA",
    "NCCL_SOCKET_IFNAME",
    "NCCL_NET_PLUGIN",
    "NCCL_PLUGIN_P2P",
    "NCCL_NCHANNELS_PER_PEER",
    "NCCL_PROTO",
    "NCCL_IB_QPS_PER_CONNECTION",
    "NCCL_P2P_DISABLE",
    "NCCL_P2P_DIRECT_DISABLE",
    "NCCL_LOCAL_REGISTER",
    "NCCL_ENABLE_CHECK",
    "NCCL_CHECKS_DISABLE",
    "NCCL_DMABUF_ENABLE",
    "NCCL_PXN_DISABLE",
    "NCCL_NET_GDR_LEVEL",
    "NCCL_NET_GDR_READ",
    "NCCL_IB_PCI_RELAXED_ORDERING",
    "NCCL_IB_DISABLE",
    "NCCL_NET",
    "HSA_FORCE_FINE_GRAIN_PCIE",
    "RCCL_PXN_GPU_BALANCE",
    "RCCL_SDMA_COPY_ENABLE",
    "SHCA_DEBUG_MASK",
    "SHCA_CMR_LOG_LEVEL",
    "UCX_IB_NUM_PATHS",
    "IBV_DRIVERS",
    "UCX_WARN_UNUSED_ENV_VARS",
    "C10D_USE_IPV6",
    "C10D_SOCKET_IFNAME",
)


def _auto_enabled() -> bool:
    raw = os.environ.get("COCCL_TUNER_AUTO", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "")


def _find_mpirun() -> str:
    explicit = os.environ.get("COCCL_TUNER_MPIRUN")
    if explicit:
        return explicit
    for cand in ("/opt/mpi/bin/mpirun",):
        if Path(cand).is_file():
            return cand
    found = shutil.which("mpirun")
    if found:
        return found
    return "mpirun"


def build_probe_command(
    args: argparse.Namespace,
    scope: str,
) -> List[str]:
    total_ranks = args.nodes * args.local_ranks
    cmd: List[str] = [
        args.mpirun,
        "--allow-run-as-root",
        "-np",
        str(total_ranks),
        "--bind-to",
        "none",
    ]
    if args.hostfile:
        cmd += ["--hostfile", args.hostfile]
    if args.rsh:
        cmd += ["--mca", "plm_rsh_agent", args.rsh]
    for var in PROBE_EXPORT_VARS:
        if var in os.environ:
            cmd += ["-x", var]
    cmd += [
        str(Path(args.probe_bin).expanduser()),
        "--mode",
        "basis",
        "--basis-scope",
        scope,
    ]
    if args.grad_file is not None:
        cmd += ["--grad-file", args.grad_file]
    return cmd


def _hint_command(args: argparse.Namespace) -> str:
    parts = ["COCCL_TUNER_AUTO=1"]
    parts.append(shlex.quote(sys.executable))
    parts.append(shlex.quote(str(Path(__file__).resolve())))
    parts.append("--nodes")
    parts.append(str(args.nodes))
    parts.append("--local-ranks")
    parts.append(str(args.local_ranks))
    if args.db_dir:
        parts += ["--db-dir", shlex.quote(args.db_dir)]
    if args.hostfile:
        parts += ["--hostfile", shlex.quote(args.hostfile)]
    if args.rsh:
        parts += ["--rsh", shlex.quote(args.rsh)]
    if args.probe_bin:
        parts += ["--probe-bin", shlex.quote(str(args.probe_bin))]
    if args.probe_toml:
        parts += ["--probe-toml", shlex.quote(args.probe_toml)]
    if args.grad_file is not None:
        parts += ["--grad-file", shlex.quote(args.grad_file)]
    parts += ["--compressor", shlex.quote(args.compressor)]
    return " ".join(parts)


def _run_probe(
    args: argparse.Namespace,
    scope: str,
    db: tuner_db.TunerDB,
    hw_key: str,
    plugin_key: str,
) -> Tuple[List[str], Optional[float], str, str]:
    cmd = build_probe_command(args, scope)
    log_dir = db.root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    jsonl_path = log_dir / f"probe_{stamp}_{scope}.jsonl"
    err_path = log_dir / f"probe_{stamp}_{scope}.err.log"
    timeout = args.probe_timeout
    with jsonl_path.open("w", encoding="utf-8") as out_f, err_path.open("w", encoding="utf-8") as err_f:
        proc = subprocess.run(
            cmd,
            stdout=out_f,
            stderr=err_f,
            timeout=timeout,
            check=False,
        )
        stdout_text = jsonl_path.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = err_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(
            f"probe failed rc={proc.returncode} (log: {jsonl_path}, err: {err_path}): {tail}"
        )
    lines = [line for line in stdout_text.splitlines() if line.strip().startswith("{")]
    return lines, None, str(jsonl_path), str(err_path)


def _parse_dtypes(raw: Any) -> Tuple[str, ...]:
    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw]
    else:
        items = [x.strip() for x in str(raw or "bf16").split(",")]
    out = tuple(x for x in items if x)
    return out or ("bf16",)


def _parse_sizes(raw: Any) -> Optional[Tuple[int, ...]]:
    """Parse anchor sizes; None/empty means use searcher's per-op defaults."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        text = str(raw).strip()
        if not text:
            return None
        items = [x.strip() for x in text.split(",")]
    units = {"": 1, "B": 1, "K": 1 << 10, "KB": 1 << 10, "KIB": 1 << 10,
             "M": 1 << 20, "MB": 1 << 20, "MIB": 1 << 20,
             "G": 1 << 30, "GB": 1 << 30, "GIB": 1 << 30}
    sizes: List[int] = []
    for item in items:
        if item is None or str(item).strip() == "":
            continue
        if isinstance(item, (int, float)):
            sizes.append(int(item))
            continue
        text = str(item).strip().upper()
        num, unit = text, ""
        i = 0
        while i < len(text) and (text[i].isdigit() or text[i] in ".eE+-"):
            i += 1
        if i > 0:
            num, unit = text[:i], text[i:]
        sizes.append(int(float(num) * units.get(unit, 1)))
    if not sizes:
        return None
    return tuple(sorted(set(sizes)))


def _probe_namespace(
    *,
    nodes: int,
    local_ranks: int,
    probe_bin: Optional[str],
    hostfile: Optional[str],
    rsh: Optional[str],
    probe_toml: Optional[str],
    grad_file: Optional[str],
    compressor: str,
    mpirun: Optional[str],
    probe_timeout: float,
    db_dir: Optional[str] = None,
) -> argparse.Namespace:
    repo = Path(__file__).resolve().parents[2]
    return argparse.Namespace(
        db_dir=db_dir,
        nodes=int(nodes),
        local_ranks=int(local_ranks),
        hostfile=hostfile,
        rsh=rsh,
        probe_bin=probe_bin or str(repo / "tools" / "probe" / "coccl_probe"),
        probe_toml=probe_toml,
        grad_file=grad_file,
        compressor=compressor,
        mpirun=mpirun or _find_mpirun(),
        probe_timeout=float(probe_timeout),
    )


def ensure_basis(
    db: Optional[tuner_db.TunerDB] = None,
    fp: Optional[Dict[str, Any]] = None,
    *,
    db_dir: Optional[str] = None,
    nodes: int = 1,
    local_ranks: int = 1,
    compressor: str = "dietgpu",
    grad_file: Optional[str] = None,
    probe_toml: Optional[str] = None,
    probe_bin: Optional[str] = None,
    hostfile: Optional[str] = None,
    rsh: Optional[str] = None,
    mpirun: Optional[str] = None,
    probe_timeout: float = 600.0,
    auto: Optional[bool] = None,
) -> Dict[str, Any]:
    """Ensure hardware/plugin basis exists; 0 mpirun when already cached."""
    t0 = time.perf_counter()
    tdb = db if db is not None else tuner_db.TunerDB(db_dir)
    if fp is None:
        fp = tuner_fp.scan_fingerprint(
            nodes=nodes, local_ranks=local_ranks, compressor=compressor,
            grad_file=grad_file, probe_toml=probe_toml, db_dir=str(tdb.root),
        )
    hw_key = fp["hw_key"]
    plugin_key = fp["plugin_key"]
    status_before = tdb.check_status(hw_key, plugin_key)
    detail_before = tdb.status_detail(hw_key, plugin_key)
    auto_on = _auto_enabled() if auto is None else bool(auto)
    out: Dict[str, Any] = {
        "hw_key": hw_key,
        "plugin_key": plugin_key,
        "status_before": status_before,
        "basis_hit_before": detail_before["basis_hit"],
        "status_after": status_before,
        "basis_hit_after": detail_before["basis_hit"],
        "action": "cache_hit",
        "scope": None,
        "mpirun_runs": 0,
        "saved": None,
        "merged_basis": None,
        "hint": None,
        "error": None,
    }
    if status_before in (tuner_db.STATUS_HIT, tuner_db.STATUS_NEED_PLANS):
        out["merged_basis"] = tdb.load_merged_basis(hw_key, plugin_key)
    elif not auto_on:
        ns = _probe_namespace(
            nodes=nodes, local_ranks=local_ranks, probe_bin=probe_bin,
            hostfile=hostfile, rsh=rsh, probe_toml=probe_toml,
            grad_file=grad_file, compressor=compressor, mpirun=mpirun,
            probe_timeout=probe_timeout, db_dir=str(tdb.root),
        )
        out["action"] = "fallback_native"
        out["hint"] = _hint_command(ns)
    else:
        scope = "all" if status_before == tuner_db.STATUS_NEED_FULL_BASIS else "plugin"
        out["scope"] = scope
        out["action"] = f"probe_{scope}"
        out["mpirun_runs"] = 1
        try:
            ns = _probe_namespace(
                nodes=nodes, local_ranks=local_ranks, probe_bin=probe_bin,
                hostfile=hostfile, rsh=rsh, probe_toml=probe_toml,
                grad_file=grad_file, compressor=compressor, mpirun=mpirun,
                probe_timeout=probe_timeout, db_dir=str(tdb.root),
            )
            lines, _, _, _ = _run_probe(ns, scope, tdb, hw_key, plugin_key)
            saved = tdb.save_basis_from_jsonl(hw_key, plugin_key, fp, lines, scope=scope)
            out["saved"] = saved
            out["status_after"] = tdb.check_status(hw_key, plugin_key)
            out["basis_hit_after"] = tdb.status_detail(hw_key, plugin_key)["basis_hit"]
            out["merged_basis"] = tdb.load_merged_basis(hw_key, plugin_key)
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {exc}"
            out["status_after"] = tdb.check_status(hw_key, plugin_key)
            out["basis_hit_after"] = tdb.status_detail(hw_key, plugin_key)["basis_hit"]
    out["basis_wall_s"] = round(time.perf_counter() - t0, 6)
    return out


def ensure_tuned_plans(
    db: Optional[tuner_db.TunerDB] = None,
    *,
    db_dir: Optional[str] = None,
    fp: Optional[Dict[str, Any]] = None,
    nodes: int = 1,
    local_ranks: int = 1,
    compressor: str = "dietgpu",
    grad_file: Optional[str] = None,
    probe_toml: Optional[str] = None,
    ops: Tuple[str, ...] = ("ag", "rs", "ar", "a2a"),
    dtypes: Tuple[str, ...] = ("bf16",),
    anchor_sizes: Optional[Tuple[int, ...]] = None,
    top_k: int = 3,
    safety_margin: float = 0.05,
    bisect_rounds: int = 1,
    warmup: int = 2,
    iters: int = 6,
    timeout_s: float = 600.0,
    probe_timeout: float = 600.0,
    export_toml_path: Optional[str] = None,
    plugin_lib_path: Optional[str] = None,
    prob_bits: int = 10,
    runner: Any = None,
    probe_bin: Optional[str] = None,
    hostfile: Optional[str] = None,
    rsh: Optional[str] = None,
    mpirun: Optional[str] = None,
    search_mode: str = "envelope",
) -> Dict[str, Any]:
    """M5.2-2 tune/load closed-loop plans with a cache-first DB lookup.

    * HIT: return cached plans with 0 mpirun, optionally exporting TOML.
    * MISS + COCCL_TUNER_AUTO=0: return status="fallback_native", 0 mpirun.
    * MISS + COCCL_TUNER_AUTO=1: ensure_basis -> ClosedLoopSearcher (R1+R2)
      -> db.save_plans -> optional TOML export.
    """
    t0 = time.perf_counter()
    tdb = db if db is not None else tuner_db.TunerDB(db_dir)
    if fp is None:
        fp = tuner_fp.scan_fingerprint(
            nodes=nodes, local_ranks=local_ranks, compressor=compressor,
            grad_file=grad_file, probe_toml=probe_toml, db_dir=str(tdb.root),
        )
    hw_key = fp["hw_key"]
    plugin_key = fp["plugin_key"]
    dtypes = _parse_dtypes(dtypes)
    if isinstance(anchor_sizes, dict):
        anchor_sizes = {str(k): tuple(sorted(int(s) for s in v))
                        for k, v in anchor_sizes.items()}
    else:
        anchor_sizes = _parse_sizes(anchor_sizes)
    ops = tuple(str(x).strip() for x in ops if str(x).strip()) or ("ag", "rs", "ar", "a2a")

    def finish(status: str, *, basis_wall_s: float, search_wall_s: float,
               plans: List[dict], toml_path: Optional[str],
               summary: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
        out = {
            "schema": "coccl.tuner.ensure_plans_result.v1",
            "status": status,
            "hw_key": hw_key,
            "plugin_key": plugin_key,
            "nodes": int(nodes),
            "local_ranks": int(local_ranks),
            "compressor": compressor,
            "basis_wall_s": round(float(basis_wall_s), 6),
            "search_wall_s": round(float(search_wall_s), 6),
            "plan_count": len(plans),
            "plans": plans,
            "toml_path": toml_path,
            "summary": summary,
            "mpirun_runs": 0,
        }
        out.update(extra)
        out["total_wall_s"] = round(time.perf_counter() - t0, 6)
        return out

    def resolve_plugin_lib() -> str:
        if plugin_lib_path:
            return str(Path(plugin_lib_path).expanduser())
        p_fp = fp.get("plugin_fp") or {}
        if p_fp.get("path"):
            return str(p_fp["path"])
        found = tuner_fp.find_plugin_so(compressor, probe_toml)
        if found:
            return str(found)
        env_dir = os.environ.get("COCCL_PLUGIN_PATH", "").split(os.pathsep)[0]
        return str(Path(env_dir) / f"lib{compressor}.so") if env_dir else ""

    def maybe_export(plans: List[dict], status: str) -> Optional[str]:
        if not export_toml_path:
            return None
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import export_toml as tuner_export  # noqa: PLC0415
        meta = {
            "hw_key": hw_key, "plugin_key": plugin_key, "status": status,
            "nodes": int(nodes), "local_ranks": int(local_ranks),
            "compressor": compressor, "warmup": int(warmup), "iters": int(iters),
            "anchor_sizes": (list(anchor_sizes) if isinstance(anchor_sizes, (list, tuple))
                             else anchor_sizes),
            "dtypes": list(dtypes),
        }
        return tuner_export.export_toml(
            plans, export_toml_path, resolve_plugin_lib(),
            compressor=compressor, prob_bits=prob_bits, meta=meta,
            n_ranks=int(nodes) * int(local_ranks),
        )

    cached = tdb.load_plans(hw_key, plugin_key)
    if cached is not None:
        plans = list(cached.get("plans") or [])
        toml_path = maybe_export(plans, "cache_hit")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import export_toml as tuner_export  # noqa: PLC0415
        summary = tuner_export.summarize_plans(plans)
        summary["cache_hit"] = True
        return finish("cache_hit", basis_wall_s=0.0, search_wall_s=0.0,
                      plans=plans, toml_path=toml_path, summary=summary,
                      cache_hit=True)

    if not _auto_enabled():
        ns = _probe_namespace(
            nodes=nodes, local_ranks=local_ranks, probe_bin=probe_bin,
            hostfile=hostfile, rsh=rsh, probe_toml=probe_toml,
            grad_file=grad_file, compressor=compressor, mpirun=mpirun,
            probe_timeout=probe_timeout, db_dir=str(tdb.root),
        )
        return finish(
            "fallback_native", basis_wall_s=0.0, search_wall_s=0.0,
            plans=[], toml_path=None, cache_hit=False,
            summary={
                "reason": "COCCL_TUNER_AUTO=0",
                "fallback": "native",
                "hint": _hint_command(ns),
                "cache_hit": False,
            },
            fallback="native", hint=_hint_command(ns),
        )

    t_basis0 = time.perf_counter()
    basis_res = ensure_basis(
        tdb, fp, nodes=nodes, local_ranks=local_ranks, compressor=compressor,
        grad_file=grad_file, probe_toml=probe_toml, probe_bin=probe_bin,
        hostfile=hostfile, rsh=rsh, mpirun=mpirun, probe_timeout=probe_timeout,
        auto=True,
    )
    basis_wall_s = time.perf_counter() - t_basis0
    merged = basis_res.get("merged_basis") or {}
    if basis_res.get("error") or basis_res.get("action") == "fallback_native" or not merged.get("complete", False):
        return finish(
            "fallback_native", basis_wall_s=basis_wall_s, search_wall_s=0.0,
            plans=[], toml_path=None,
            summary={
                "reason": basis_res.get("error") or "basis_incomplete",
                "missing": merged.get("missing", []),
                "fallback": "native",
                "cache_hit": False,
            },
            fallback="native", basis=basis_res,
            mpirun_runs=int(basis_res.get("mpirun_runs", 0)),
        )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import searcher as tuner_searcher  # noqa: PLC0415

    t_search0 = time.perf_counter()
    search_obj = tuner_searcher.ClosedLoopSearcher(
        merged, nodes, local_ranks, compressor=compressor, ops=ops,
        dtypes=dtypes, anchor_sizes=anchor_sizes, top_k=top_k,
        safety_margin=safety_margin, bisect_rounds=bisect_rounds,
        search_mode=search_mode,
    )
    owned_runner = runner is None
    if owned_runner:
        runner = tuner_searcher.StreamingProbeRunner(
            nodes, local_ranks, probe_bin=probe_bin, hostfile=hostfile, rsh=rsh,
            grad_file=grad_file, warmup=warmup, iters=iters, mpirun=mpirun,
            max_bytes=search_obj.max_plan_bytes(),
        )
    try:
        search_res = search_obj.search(runner=runner, timeout_s=timeout_s)
    finally:
        if owned_runner and hasattr(runner, "close"):
            runner.close()
    search_wall_s = time.perf_counter() - t_search0
    plans = list(search_res.get("plans") or [])
    tdb.save_plans(hw_key, plugin_key, plans)
    toml_path = maybe_export(plans, "searched")
    summary = dict(search_res.get("summary") or {})
    import export_toml as tuner_export  # noqa: PLC0415
    plan_summary = tuner_export.summarize_plans(plans)
    summary.update({
        "cache_hit": False,
        "ops": plan_summary["ops"],
        "compressed_ops": plan_summary["compressed_ops"],
        "native_only_ops": plan_summary["native_only_ops"],
    })
    return finish(
        "searched", basis_wall_s=basis_wall_s, search_wall_s=search_wall_s,
        plans=plans, toml_path=toml_path, summary=summary, cache_hit=False,
        basis_action=basis_res.get("action"),
        mpirun_runs=int(basis_res.get("mpirun_runs", 0)) + (1 if owned_runner else 0),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="COCCL incremental local basis tuner")
    parser.add_argument("--db-dir", default=None,
                        help="DB dir (default $COCCL_TUNER_DB_DIR or <repo>/.coccl_tuner_db)")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--local-ranks", type=int, default=1)
    parser.add_argument("--hostfile", default=None)
    parser.add_argument("--rsh", default=None)
    parser.add_argument("--probe-bin", default=str(repo / "tools" / "probe" / "coccl_probe"))
    parser.add_argument("--probe-toml", default=os.environ.get("COCCL_CONFIG_FILE"))
    parser.add_argument("--grad-file", default=None)
    parser.add_argument("--compressor", default="dietgpu")
    parser.add_argument("--status-only", action="store_true",
                        help="Scan fingerprints and print status without probing")
    parser.add_argument("--probe-timeout", type=float, default=600.0)
    parser.add_argument("--tune", action="store_true",
                        help="Run M5.2 cache-first closed-loop tuned-plan search")
    parser.add_argument("--export-toml", default=None, metavar="PATH",
                        help="Export tuned plans as COCCL TOML when --tune runs")
    parser.add_argument("--plugin-lib-path", default=None,
                        help="Compressor plugin library path for TOML export")
    parser.add_argument("--dtypes", default="bf16")
    parser.add_argument("--anchor-sizes", default=None,
                        help="Override anchor sizes (default: per-op whole-fabric anchors)")
    parser.add_argument("--ops", default="ag,rs,ar,a2a")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--safety-margin", type=float, default=0.05)
    parser.add_argument("--search-mode", choices=("envelope", "grid"),
                        default="envelope",
                        help="Search strategy: envelope (adaptive) or grid (legacy)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.mpirun = _find_mpirun()
    if args.tune:
        tuned = ensure_tuned_plans(
            db_dir=args.db_dir, nodes=args.nodes, local_ranks=args.local_ranks,
            compressor=args.compressor, grad_file=args.grad_file,
            probe_toml=args.probe_toml, ops=tuple(args.ops.split(",")),
            dtypes=_parse_dtypes(args.dtypes),
            anchor_sizes=_parse_sizes(args.anchor_sizes) if args.anchor_sizes else None,
            top_k=args.top_k, safety_margin=args.safety_margin,
            warmup=args.warmup, iters=args.iters,
            timeout_s=args.probe_timeout, probe_timeout=args.probe_timeout,
            export_toml_path=args.export_toml,
            plugin_lib_path=args.plugin_lib_path,
            probe_bin=args.probe_bin, hostfile=args.hostfile, rsh=args.rsh,
            mpirun=args.mpirun, search_mode=args.search_mode,
        )
        print(json.dumps(tuned, sort_keys=True))
        return 0
    t_total0 = time.perf_counter()

    db = tuner_db.TunerDB(args.db_dir)
    fp = tuner_fp.scan_fingerprint(
        nodes=args.nodes,
        local_ranks=args.local_ranks,
        compressor=args.compressor,
        grad_file=args.grad_file,
        probe_toml=args.probe_toml,
        db_dir=str(db.root),
    )
    hw_key = fp["hw_key"]
    plugin_key = fp["plugin_key"]
    status_before = db.check_status(hw_key, plugin_key)
    status_detail_before = db.status_detail(hw_key, plugin_key)
    auto = _auto_enabled()

    result: Dict[str, Any] = {
        "schema": SCHEMA,
        "auto": auto,
        "status_before": status_before,
        "basis_hit_before": status_detail_before["basis_hit"],
        "status_after": status_before,
        "basis_hit_after": status_detail_before["basis_hit"],
        "action": "status_only",
        "scope": None,
        "mpirun_runs": 0,
        "fallback": None,
        "scan_ms": fp["scan_ms"],
        "probe_run_wall_ms": None,
        "total_ms": 0.0,
        "hw_key": hw_key,
        "plugin_key": plugin_key,
        "db_dir": str(db.root),
        "fingerprint": {
            "hardware_fp": fp["hardware_fp"],
            "transport_fp": fp["transport_fp"],
            "plugin_fp": fp["plugin_fp"],
            "sample_fp": fp["sample_fp"],
        },
        "db_counts_before": db.index_summary()["counts"],
        "db_counts_after": db.index_summary()["counts"],
        "hint": None,
        "probe_log": None,
        "probe_err_log": None,
        "merged_basis": None,
    }

    if args.status_only:
        result["status_detail"] = status_detail_before
        result["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
        print(json.dumps(result, sort_keys=True))
        return 0

    if status_before in (tuner_db.STATUS_HIT, tuner_db.STATUS_NEED_PLANS):
        result["action"] = "cache_hit"
        result["merged_basis"] = db.load_merged_basis(hw_key, plugin_key)
    elif not auto:
        result["action"] = "fallback_native"
        result["fallback"] = "native"
        result["hint"] = _hint_command(args)
        result["status_detail"] = status_detail_before
    else:
        scope = "all" if status_before == tuner_db.STATUS_NEED_FULL_BASIS else "plugin"
        result["scope"] = scope
        result["action"] = f"probe_{scope}"
        result["mpirun_runs"] = 1
        try:
            t_probe0 = time.perf_counter()
            lines, _, jsonl_path, err_path = _run_probe(args, scope, db, hw_key, plugin_key)
            probe_wall = (time.perf_counter() - t_probe0) * 1000.0
            run_wall_ms = None
            for line in lines:
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if obj.get("section") == "run_wall":
                    run_wall_ms = obj.get("ms")
            if run_wall_ms is None:
                run_wall_ms = probe_wall
            result["probe_run_wall_ms"] = run_wall_ms
            result["probe_wall_ms"] = round(probe_wall, 3)
            result["probe_log"] = jsonl_path
            result["probe_err_log"] = err_path
            saved = db.save_basis_from_jsonl(
                hw_key, plugin_key, fp, lines, scope=scope,
            )
            result["saved"] = saved
            if scope == "plugin" and saved.get("hardware_written"):
                raise RuntimeError("plugin-only probe must not rewrite hardware_basis")
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["fallback"] = "native"
            result["status_after"] = db.check_status(hw_key, plugin_key)
            result["basis_hit_after"] = db.status_detail(hw_key, plugin_key)["basis_hit"]
            result["db_counts_after"] = db.index_summary()["counts"]
            result["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
            print(json.dumps(result, sort_keys=True))
            return 2

        result["status_after"] = db.check_status(hw_key, plugin_key)
        result["basis_hit_after"] = db.status_detail(hw_key, plugin_key)["basis_hit"]
        result["db_counts_after"] = db.index_summary()["counts"]
        result["merged_basis"] = db.load_merged_basis(hw_key, plugin_key)

    result["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
