#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""M5.2 closed-loop probe searcher (pure stdlib).

* StreamingProbeRunner runs ONE resident `coccl_probe --mode batch --plan-file -`
  process; Round 1 and Round 2 reuse the same MPI + RCCL startup via JSONL
  stdin/stdout streaming. Any runner exposing run_batch(plan_dicts) works.
* ClosedLoopSearcher: anchor Top-K + all native baselines (R1) -> median
  log-ratio calibration -> 5% zero-regression gate -> champion-switch geometric
  midpoint bisection (R2) -> piecewise [lo, hi) decision table with reserved
  schedule_id / env fields for TunerDB.
"""
from __future__ import annotations

import argparse
import collections
import inspect
import json
import math
import os
import queue
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_TUNER_DIR = Path(__file__).resolve().parent
if str(_TUNER_DIR) not in sys.path:
    sys.path.insert(0, str(_TUNER_DIR))
import candidates as cand_mod  # noqa: E402
import dag_simulator  # noqa: E402
import incremental_engine as ie  # noqa: E402

MIB = 1 << 20
DTYPE_BYTES = {"bf16": 2, "fp32": 4}
# Whole-fabric traffic-aligned default anchors (per-rank input bytes):
#   ag:  per-rank 128 MiB == 8 ranks x 128 MiB = 1024 MiB fabric total
#   rs/ar/a2a: up to 512 MiB fabric total (per-rank == fabric bytes for these)
DEFAULT_ANCHORS_BY_OP = {
    "ag": (4 << 20, 16 << 20, 64 << 20, 128 << 20),
    "rs": (4 << 20, 16 << 20, 64 << 20, 256 << 20, 512 << 20),
    "ar": (4 << 20, 16 << 20, 64 << 20, 256 << 20, 512 << 20),
    "a2a": (4 << 20, 16 << 20, 64 << 20, 256 << 20, 512 << 20),
}
DEFAULT_ANCHORS = (4 << 20, 16 << 20, 64 << 20, 128 << 20)
# coccl_probe defaults --max-bytes to 128 MiB; always request at least 512 MiB
# so RS/AR/A2A 512M anchors are accepted.
MIN_PROBE_MAX_BYTES = 512 << 20
# Large-message probe timing: a single >= 256 MiB iteration costs ~20 ms with
# negligible run-to-run variance, so one warmup and four measured iterations
# are already very stable and cut 256M/512M probe wall time substantially.
LARGE_MESSAGE_BYTES = 256 << 20
LARGE_MESSAGE_WARMUP_CAP = 1
LARGE_MESSAGE_ITERS_CAP = 4
_EOF = object()
_DEFAULT_PROBE = str(_TUNER_DIR.parent / "probe" / "coccl_probe")


def _g(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _strategy_sig(c: Any) -> Tuple:
    return (_g(c, "mode", "native"), _g(c, "inter_comp", "none"),
            _g(c, "intra_comp", "none"), _g(c, "inter_algo", "auto"),
            _g(c, "inter_transport", "auto"), _g(c, "intra_transport", "auto"),
            int(_g(c, "depth", 1)), int(_g(c, "ring_slots", 1)))


def _cal_sig(op: str, c: Any) -> Tuple:
    """Full strategy signature for M2b calibration grouping.

    Never mixes native_auto with native_ring or different transports; ring_slots
    is deliberately excluded because it changes residency, not steady-state
    throughput per slice.
    """
    return (str(op), str(_g(c, "mode", "native")),
            str(_g(c, "inter_comp", "none")), str(_g(c, "intra_comp", "none")),
            str(_g(c, "inter_algo", "auto")), str(_g(c, "intra_algo", "auto")),
            str(_g(c, "inter_transport", "auto")),
            str(_g(c, "intra_transport", "auto")),
            int(_g(c, "depth", 1)))


def _strategy_fields(c: Any) -> Dict[str, Any]:
    return {k: _g(c, k, d) for k, d in (
        ("mode", "native"), ("inter_comp", "none"), ("intra_comp", "none"),
        ("inter_algo", "auto"), ("intra_algo", "auto"), ("inter_transport", "auto"),
        ("intra_transport", "auto"), ("depth", 1), ("ring_slots", 1))}


def _probe_id(op: str, dtype: str, nbytes: int, cid: str) -> str:
    return f"{op}|{dtype}|{int(nbytes)}|{cid}"


def _call_runner(runner: Any, plans: List[dict], timeout_s: float) -> Dict[str, dict]:
    fn = getattr(runner, "run_batch")
    try:
        params = inspect.signature(fn).parameters
        accepts = "timeout_s" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        accepts = False
    return fn(plans, timeout_s=timeout_s) if accepts else fn(plans)


class StreamingProbeRunner:
    """One resident `coccl_probe --mode batch --plan-file -` process."""

    def __init__(self, nodes: int = 1, local_ranks: int = 1, *, probe_bin=None,
                 hostfile=None, rsh=None, grad_file=None, warmup: int = 2,
                 iters: int = 8, mpirun=None, verify: int = 0, env=None,
                 mpirun_stdin: bool = True, max_bytes: Optional[int] = None):
        self._spawn_kwargs = dict(
            nodes=nodes, local_ranks=local_ranks, probe_bin=probe_bin,
            hostfile=hostfile, rsh=rsh, grad_file=grad_file, mpirun=mpirun,
            verify=verify, env=env, mpirun_stdin=mpirun_stdin,
            max_bytes=max_bytes)
        self._large_runner: Optional["StreamingProbeRunner"] = None
        self.warmup, self.iters, self.verify = int(warmup), max(1, int(iters)), int(verify)
        self._env = env
        self.max_bytes = max(MIN_PROBE_MAX_BYTES, int(max_bytes or 0))
        self.cmd = self._build_command(
            nodes, local_ranks, probe_bin or _DEFAULT_PROBE, hostfile, rsh, grad_file,
            mpirun or os.environ.get("COCCL_TUNER_MPIRUN") or ie._find_mpirun(),
            self.warmup, self.iters, self.verify, mpirun_stdin, env, self.max_bytes)
        self.proc: Optional[subprocess.Popen] = None
        self.returncode: Optional[int] = None
        self._q: "queue.Queue[Any]" = queue.Queue()
        self._err: "collections.deque[str]" = collections.deque(maxlen=200)
        self._write_error: Optional[BaseException] = None
        self._t0 = time.monotonic()
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        threading.Thread(target=self._pump_stdout, daemon=True).start()
        threading.Thread(target=self._pump_stderr, daemon=True).start()

    @staticmethod
    def _build_command(nodes, local_ranks, probe_bin, hostfile, rsh, grad_file,
                       mpirun, warmup, iters, verify, mpirun_stdin, env,
                       max_bytes: Optional[int] = None) -> List[str]:
        ns = argparse.Namespace(nodes=nodes, local_ranks=local_ranks, hostfile=hostfile,
                                rsh=rsh, probe_bin=probe_bin, grad_file=grad_file,
                                mpirun=mpirun)
        saved: Dict[str, Optional[str]] = {}
        if env:
            for var in ie.PROBE_EXPORT_VARS:
                if var in env:
                    saved[var] = os.environ.get(var)
                    os.environ[var] = env[var]
        try:
            cmd = ie.build_probe_command(ns, "all")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        i = cmd.index("--mode")
        del cmd[i:i + 4]
        if mpirun_stdin and "--bind-to" in cmd:
            j = cmd.index("--bind-to")
            cmd[j + 2:j + 2] = ["--stdin", "0"]
        resolved_max = max(MIN_PROBE_MAX_BYTES, int(max_bytes or 0))
        return cmd + ["--mode", "batch", "--plan-file", "-", "--warmup", str(warmup),
                      "--iters", str(iters), "--verify", str(verify),
                      "--max-bytes", str(resolved_max)]

    def _pump_stdout(self) -> None:
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        finally:
            self._q.put(_EOF)

    def _pump_stderr(self) -> None:
        try:
            for line in self.proc.stderr:
                self._err.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    def _tail(self) -> str:
        return " | ".join(list(self._err)[-8:])

    @staticmethod
    def _plan_total_bytes(plan: dict) -> int:
        for key in ("total_bytes", "bytes"):
            try:
                value = int(plan.get(key, 0) or 0)
            except (TypeError, ValueError):
                value = 0
            if value > 0:
                return value
        return 0

    @classmethod
    def _is_large_plan(cls, plan: dict) -> bool:
        return cls._plan_total_bytes(plan) >= LARGE_MESSAGE_BYTES

    def run_batch(self, plan_dicts: List[dict], timeout_s: float = 120.0) -> Dict[str, dict]:
        if not plan_dicts:
            return {}
        expected = {p["id"] for p in plan_dicts}
        if len(expected) != len(plan_dicts):
            raise ValueError("run_batch expects unique plan ids")
        small = [p for p in plan_dicts if not self._is_large_plan(p)]
        large = [p for p in plan_dicts if self._is_large_plan(p)]
        if not large:
            return self._run_batch_local(plan_dicts, timeout_s)
        results: Dict[str, dict] = {}
        if small:
            results.update(self._run_batch_local(small, timeout_s))
        if self._large_runner is None:
            spawn = dict(self._spawn_kwargs)
            spawn["warmup"] = min(self.warmup, LARGE_MESSAGE_WARMUP_CAP)
            spawn["iters"] = min(self.iters, LARGE_MESSAGE_ITERS_CAP)
            self._large_runner = StreamingProbeRunner(**spawn)
        results.update(self._large_runner._run_batch_local(large, timeout_s))
        return results

    def _run_batch_local(self, plan_dicts: List[dict],
                         timeout_s: float = 120.0) -> Dict[str, dict]:
        if not plan_dicts:
            return {}
        expected = {p["id"] for p in plan_dicts}

        def writer() -> None:
            try:
                for p in plan_dicts:
                    self.proc.stdin.write(json.dumps(p, separators=(",", ":")) + "\n")
                    self.proc.stdin.flush()
            except BaseException as exc:  # noqa: BLE001
                self._write_error = exc
                self._q.put(_EOF)

        threading.Thread(target=writer, daemon=True).start()
        results: Dict[str, dict] = {}
        deadline = time.monotonic() + float(timeout_s)
        while len(results) < len(expected):
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            try:
                line = self._q.get(timeout=rem)
            except queue.Empty:
                break
            if line is _EOF:
                if self._write_error is not None:
                    raise RuntimeError(f"probe stdin write failed: {self._write_error}")
                if len(results) < len(expected):
                    self.proc.poll()
                    raise RuntimeError(
                        f"probe closed early ({len(results)}/{len(expected)}, "
                        f"rc={self.proc.returncode}): {self._tail()}")
                break
            text = line.strip()
            if not text.startswith("{"):
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("id") in expected:
                results.setdefault(obj["id"], obj)
        if len(results) < len(expected):
            raise TimeoutError(
                f"probe batch timeout {timeout_s}s ({len(results)}/{len(expected)}): {self._tail()}")
        return results

    def close(self) -> float:
        if self._large_runner is not None:
            try:
                self._large_runner.close()
            except Exception:  # noqa: BLE001
                pass
            self._large_runner = None
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            self.returncode = self.proc.wait(timeout=30.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.returncode = self.proc.wait()
        self._wall_ms = (time.monotonic() - self._t0) * 1000.0
        return round(self._wall_ms, 3)

    def __enter__(self) -> "StreamingProbeRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class ClosedLoopSearcher:
    def __init__(self, basis: dict, nodes: int, local_ranks: int,
                 compressor: str = "dietgpu", ops=("ag", "rs", "ar", "a2a"),
                 dtypes=("bf16",), anchor_sizes=None,
                 top_k: int = 3, safety_margin: float = 0.05, bisect_rounds: int = 1,
                 schedule_provider=None, hw_fp=None,
                 extrap_safety_margin: float = 0.10,
                 search_mode: str = "envelope"):
        self.basis, self.nodes, self.local_ranks = basis, int(nodes), int(local_ranks)
        self.search_mode = str(search_mode)
        self.nranks = max(1, self.nodes * self.local_ranks)
        self.compressor = compressor
        self.ops, self.dtypes = tuple(ops), tuple(dtypes)
        # anchor_sizes=None -> per-op whole-fabric default anchors;
        # a tuple/list forces that explicit list for every op (legacy API);
        # a dict maps op -> explicit anchor tuple.
        self._anchor_override: Optional[Dict[str, Tuple[int, ...]]] = None
        if isinstance(anchor_sizes, dict):
            self._anchor_override = {
                str(k): tuple(sorted(int(s) for s in v))
                for k, v in anchor_sizes.items()}
            self.anchor_sizes: Optional[Tuple[int, ...]] = None
        elif anchor_sizes is not None:
            self.anchor_sizes = tuple(sorted(int(s) for s in anchor_sizes))
        else:
            self.anchor_sizes = None
        self.top_k = max(1, int(top_k))
        self.safety_margin = float(safety_margin)
        self.bisect_rounds = max(0, int(bisect_rounds))
        self.extrap_safety_margin = float(extrap_safety_margin)
        self.schedule_provider, self.hw_fp = schedule_provider, hw_fp
        self.sim = dag_simulator.DAGSimulator(basis)
        self._cache: Dict[Tuple[str, str, int], List[Any]] = {}
        self._results: Dict[str, dict] = {}

    def anchors_for(self, op: str) -> Tuple[int, ...]:
        if self._anchor_override is not None and op in self._anchor_override:
            return self._anchor_override[op]
        if self.anchor_sizes is not None:
            return self.anchor_sizes
        return DEFAULT_ANCHORS_BY_OP.get(op, DEFAULT_ANCHORS)

    def max_plan_bytes(self) -> int:
        vals = [MIN_PROBE_MAX_BYTES]
        for op in self.ops:
            anchors = self.anchors_for(op)
            if anchors:
                vals.append(int(anchors[-1]))
        return max(vals)

    def _gen(self, op: str, dtype: str, nbytes: int) -> List[Any]:
        key = (op, dtype, int(nbytes))
        if key not in self._cache:
            self._cache[key] = cand_mod.generate_candidates(
                op, dtype, int(nbytes), self.nodes, self.local_ranks,
                compressor=self.compressor, schedule_provider=self.schedule_provider,
                hw_fp=self.hw_fp)
        return self._cache[key]

    def _ranked(self, op: str, dtype: str, nbytes: int, cands: List[Any]):
        by_id = {c.id: c for c in cands}
        out = []
        for r in self.sim.rank_candidates(cands, int(nbytes), dtype):
            c = by_id.get(r.get("plan_id"))
            if c is not None:
                out.append((c, float(r["pred_ms"])))
        return out

    @staticmethod
    def _cal_key(op: str, mode: str) -> str:
        return f"{op}:{'native' if mode == 'native' else 'comp'}"

    @staticmethod
    def _apply_cal_model(cal: Dict[Tuple, Tuple[float, float]], op: str,
                         cand: Any, pred: float) -> Tuple[float, float]:
        """Apply M2b intercept+slope model (M0 identity when no fit exists)."""
        model = cal.get(_cal_sig(op, cand))
        p = float(pred)
        if model is None:
            return p, 1.0
        alpha, beta = model
        cal_pred = max(0.1 * p, alpha + beta * p)
        if cal_pred <= 0.0:
            cal_pred = 0.1 * p if p > 0.0 else 0.0
        factor = cal_pred / p if p > 0.0 else 1.0
        return float(cal_pred), float(factor)

    def _align_mid(self, lo: int, hi: int, dtype: str) -> Optional[int]:
        if hi <= lo:
            return None
        raw = math.sqrt(float(lo) * float(hi))
        align = DTYPE_BYTES.get(dtype, 2) * self.nranks
        step = math.lcm(MIB, align)
        mid = int(math.floor(raw / step + 0.5)) * step
        if lo < mid < hi:
            return mid
        for cand in (int(math.ceil(raw / MIB)) * MIB, int(math.floor(raw / MIB)) * MIB,
                     int(math.ceil(raw / step)) * step, int(math.floor(raw / step)) * step):
            if lo < cand < hi and cand % align == 0:
                return cand
        return None

    def _plan_dicts(self, op: str, dtype: str, nbytes: int, cands: List[Any],
                    meta: Dict[str, dict]) -> List[dict]:
        out = []
        for c in cands:
            pid = _probe_id(op, dtype, nbytes, c.id)
            if pid in meta:
                continue
            pred = float(self.sim.simulate(c, int(nbytes), dtype)["pred_ms"])
            pd = c.to_probe_dict(verify=0)
            pd["id"] = pid
            meta[pid] = {"op": op, "dtype": dtype, "bytes": int(nbytes), "cand": c,
                         "pred_ms": pred}
            out.append(pd)
        return out

    def _records(self, plans: List[dict], meta: Dict[str, dict], rnd: str) -> List[dict]:
        recs = []
        for pid, m in meta.items():
            c = m["cand"]
            rec = {"probe_id": pid, "round": rnd, "op": m["op"], "dtype": m["dtype"],
                   "bytes": int(m["bytes"]), "plan_id": c.id, "mode": _g(c, "mode", "native"),
                   "sig": _strategy_sig(c), "pred_ms": float(m["pred_ms"]),
                   "cal_pred_ms": float(m["pred_ms"]), "cal_factor": 1.0, "rc": None,
                   "real_ms": None, "error": None, "cand": c}
            res = self._results.get(pid)
            if res is None:
                rec["error"] = "missing_result"
            else:
                rc = int(res.get("rc", -1))
                rec["rc"] = rc
                if rc == 0 and res.get("med_ms") is not None:
                    rec["real_ms"] = float(res["med_ms"])
                else:
                    rec["error"] = f"rc={rc}"
            recs.append(rec)
        return recs

    def _select_winner(self, recs: List[dict]) -> Optional[dict]:
        valid = [r for r in recs if r.get("rc") == 0 and r.get("real_ms") is not None]
        if not valid:
            return None
        natives = [r for r in valid if r["mode"] == "native"]
        comps = [r for r in valid if r["mode"] != "native"]
        best_n = min(natives, key=lambda r: r["real_ms"]) if natives else None
        best_c = min(comps, key=lambda r: r["real_ms"]) if comps else None
        if best_c is None:
            winner, fb = best_n, False
        elif best_n is None:
            winner, fb = best_c, False
        elif best_c["real_ms"] <= best_n["real_ms"] * (1.0 - self.safety_margin):
            winner, fb = best_c, False
        else:
            winner, fb = best_n, True
        speedup = 1.0
        if winner is not best_n and best_n is not None and winner["real_ms"] > 0:
            speedup = best_n["real_ms"] / winner["real_ms"]
        return {"winner": winner, "best_native": best_n, "best_comp": best_c,
                "speedup_vs_native": speedup, "gate_fallback": fb}

    def _fit_calibration(self, records: List[dict]) -> Dict[Tuple, Tuple[float, float]]:
        """M2b guarded per-strategy intercept+slope calibration (Round 1 only).

        Groups by the full strategy signature so native_auto and native_ring
        never share a fit. A group needs >= 3 distinct measured sizes with
        rc == 0; otherwise it falls back to the original model M0
        (delta_alpha = 0, k_beta = 1). k_beta is clamped to [0.4, 2.5].
        """
        groups: Dict[Tuple, List[Tuple[int, float, float]]] = {}
        for r in records:
            if r.get("rc") == 0 and r.get("real_ms") and r["real_ms"] > 0 and r.get("pred_ms", 0) > 0:
                key = _cal_sig(r["op"], r["cand"])
                groups.setdefault(key, []).append(
                    (int(r["bytes"]), float(r["pred_ms"]), float(r["real_ms"])))
        models: Dict[Tuple, Tuple[float, float]] = {}
        for key, pts in groups.items():
            if len({b for b, _p, _y in pts}) < 3:
                continue  # safe M0 fallback: never overfit 1-2 points
            n = float(len(pts))
            mx = sum(p for _b, p, _y in pts) / n
            my = sum(y for _b, _p, y in pts) / n
            var = sum((p - mx) ** 2 for _b, p, _y in pts)
            if var <= 1e-18:
                continue
            beta = sum((p - mx) * (y - my) for _b, p, y in pts) / var
            beta = min(2.5, max(0.4, beta))
            alpha = my - beta * mx
            models[key] = (round(alpha, 9), round(beta, 9))
        for r in records:
            cp, fac = self._apply_cal_model(models, r["op"], r["cand"], r["pred_ms"])
            r["cal_factor"], r["cal_pred_ms"] = round(fac, 6), cp
        return models

    def _bisect_candidates(self, op: str, dtype: str, nbytes: int,
                           boundary_recs: List[dict], cal: Dict[Tuple, Tuple[float, float]]) -> List[Any]:
        cands = self._gen(op, dtype, nbytes)
        selected: List[Any] = []
        seen = set()

        def add(c: Any) -> None:
            if c is not None and c.id not in seen:
                seen.add(c.id)
                selected.append(c)

        for br in boundary_recs:
            sig = _strategy_sig(br["cand"])
            add(next((c for c in cands if _strategy_sig(c) == sig), None))
        scored = sorted(((self._apply_cal_model(cal, op, c, pred)[0], c)
                         for c, pred in self._ranked(op, dtype, nbytes, cands)),
                        key=lambda x: (x[0], x[1].id))
        for _cp, c in scored[:2]:
            add(c)
        for c in cands:
            if c.mode == "native":
                add(c)
        return selected

    @staticmethod
    def _same_algo_comp_transport(wl: dict, wh: dict) -> bool:
        """True when two winners differ only in pipeline depth/ring slots.

        Compares the full algorithm/compressor/transport signature; if these
        all match, any remaining difference is depth (and its coupled
        ring_slots), which is a tuning knob rather than an algorithm switch.
        """
        c1, c2 = wl["winner"]["cand"], wh["winner"]["cand"]
        for field in ("mode", "inter_comp", "intra_comp", "inter_algo",
                      "intra_algo", "inter_transport", "intra_transport"):
            if _g(c1, field, "auto") != _g(c2, field, "auto"):
                return False
        return True

    @staticmethod
    def _perf_within(wl: dict, wh: dict, tol: float = 0.03) -> bool:
        r1 = wl["winner"].get("real_ms")
        r2 = wh["winner"].get("real_ms")
        if r1 is None or r2 is None:
            return False
        try:
            a, b = float(r1), float(r2)
        except (TypeError, ValueError):
            return False
        if a <= 0.0 or b <= 0.0:
            return False
        return abs(a - b) / min(a, b) < tol

    def _run_round2(self, runner, anchors, records, cal, timeout_s, bisect_points) -> int:
        winners_by = {k: dict(v) for k, v in anchors.items()}
        done, r2_count = set(), 0
        for br in range(self.bisect_rounds):
            meta: Dict[str, dict] = {}
            plans: List[dict] = []
            seen_mid: set = set()
            for op in self.ops:
                for dtype in self.dtypes:
                    winners = winners_by.get((op, dtype), {})
                    if not winners:
                        continue
                    sizes = sorted(winners)
                    bnds = []
                    if br == 0 and sizes[0] > MIB and winners[sizes[0]]["winner"]["mode"] != "native":
                        bnds.append((MIB, sizes[0], None, winners[sizes[0]], "below_1mib_boundary"))
                    for lo, hi in zip(sizes, sizes[1:]):
                        wl, wh = winners.get(lo), winners.get(hi)
                        if wl and wh and wl["winner"]["sig"] != wh["winner"]["sig"]:
                            # Depth-only switch with <3% perf delta: no measured
                            # bisection point needed (algo/comp/transport equal).
                            if (self._same_algo_comp_transport(wl, wh)
                                    and self._perf_within(wl, wh, 0.03)):
                                continue
                            bnds.append((lo, hi, wl, wh, "champion_switch"))
                    for lo, hi, wl, wh, reason in bnds:
                        key = (op, dtype, lo, hi)
                        if key in done:
                            continue
                        mid = self._align_mid(lo, hi, dtype)
                        if mid is None or mid in winners or (op, dtype, mid) in seen_mid:
                            continue
                        done.add(key)
                        b_recs = [w["winner"] for w in (wl, wh) if w is not None]
                        cands = self._bisect_candidates(op, dtype, mid, b_recs, cal)
                        plans.extend(self._plan_dicts(op, dtype, mid, cands, meta))
                        seen_mid.add((op, dtype, mid))
                        bisect_points.append({"op": op, "dtype": dtype, "bytes": int(mid),
                                              "interval": [int(lo), int(hi)],
                                              "reason": reason, "n_plans": len(cands)})
            if not plans:
                break
            self._results = _call_runner(runner, plans, timeout_s)
            new_recs = self._records(plans, meta, f"round{br + 2}")
            for r in new_recs:
                cp, fac = self._apply_cal_model(cal, r["op"], r["cand"], r["pred_ms"])
                r["cal_factor"], r["cal_pred_ms"] = round(fac, 6), cp
            records.extend(new_recs)
            r2_count += len(plans)
            by_pt: Dict[Tuple[str, str, int], List[dict]] = {}
            for r in new_recs:
                by_pt.setdefault((r["op"], r["dtype"], r["bytes"]), []).append(r)
            for pkey, precs in by_pt.items():
                w = self._select_winner(precs)
                if w is not None:
                    winners_by.setdefault(pkey[:2], {})[pkey[2]] = w
        return r2_count

    def _ext_best_pair(self, op: str, dtype: str, nbytes: int,
                       cal: Dict[Tuple, Tuple[float, float]]):
        cands = self._gen(op, dtype, int(nbytes))
        best_n = best_c = None
        for c in cands:
            pred = float(self.sim.simulate(c, int(nbytes), dtype)["pred_ms"])
            cp, _ = self._apply_cal_model(cal, op, c, pred)
            item = (cp, c)
            if c.mode == "native":
                if best_n is None or (cp, c.id) < (best_n[0], best_n[1].id):
                    best_n = item
            else:
                if best_c is None or (cp, c.id) < (best_c[0], best_c[1].id):
                    best_c = item
        return best_n, best_c

    def _extrapolate_tail(self, all_winners, cal) -> Dict[Tuple[str, str], dict]:
        """M2b lower-envelope extrapolation beyond the largest measured anchor.

        Uses calibrated predictions (M2b, or M0 when unfitted) on a log grid
        (2x, 4x, 8x max anchor). If the largest measured anchor chose a
        non-native plan, the tail simply extends to infinity. If it chose
        native but a non-native plan is predicted >= extrap_safety_margin
        faster at some extrapolated size, bisect the exact crossing m*
        (aligned to 1 MiB) and append an extrapolated [m*, inf) interval.
        """
        out: Dict[Tuple[str, str], dict] = {}
        margin = self.extrap_safety_margin
        for op in self.ops:
            for dtype in self.dtypes:
                winners = {int(s): w for s, w in all_winners.get((op, dtype), {}).items()
                           if int(s) >= MIB and w and w.get("winner")}
                if not winners:
                    continue
                max_s = max(winners)
                if winners[max_s]["winner"]["mode"] != "native":
                    continue  # compressed/P2P winner at max anchor -> extend to inf
                chosen_s = chosen_c = chosen_n = None
                grid = [int(max_s) * k for k in (2, 4, 8)]
                for s_ext in grid:
                    bn, bc = self._ext_best_pair(op, dtype, s_ext, cal)
                    if bn is None or bc is None:
                        continue
                    if bc[0] <= bn[0] * (1.0 - margin):
                        chosen_s, chosen_c, chosen_n = s_ext, bc, bn
                        break
                if chosen_s is None:
                    continue

                def g(x: float):
                    bn, bc = self._ext_best_pair(op, dtype, int(x), cal)
                    if bn is None or bc is None:
                        return None
                    return bn[0] * (1.0 - margin) - bc[0]

                lo, hi = float(max_s), float(chosen_s)
                g_lo = g(lo)
                if g_lo is not None and g_lo < 0.0:
                    for _ in range(24):
                        mid = math.sqrt(lo * hi)
                        gm = g(mid)
                        if gm is None:
                            break
                        if gm >= 0.0:
                            hi = mid
                        else:
                            lo = mid
                elif g_lo is not None and g_lo >= 0.0:
                    hi = lo
                m_star = int(math.ceil(hi / MIB)) * MIB
                if m_star <= max_s:
                    m_star = (max_s // MIB + 1) * MIB
                comp_pred, comp_cand = chosen_c
                nat_pred, _ = chosen_n
                speedup = nat_pred / comp_pred if comp_pred > 0 else 1.0
                out[(op, dtype)] = {
                    "min_bytes": int(m_star),
                    "at_bytes": int(chosen_s),
                    "cand": comp_cand,
                    "pred_ms": float(comp_pred),
                    "cal_pred_ms": float(comp_pred),
                    "native_cal_pred_ms": float(nat_pred),
                    "speedup": float(speedup),
                    "grid": grid,
                }
        return out

    def _small_entry(self, op: str, dtype: str) -> dict:
        cand, source, pbytes = None, "native_small", MIB // 2
        if self.schedule_provider is not None:
            prov = [c for c in self._gen(op, dtype, pbytes)
                    if c.mode != "native" and c.schedule_id is not None]
            if prov:
                cand, source = prov[0], "schedule_provider"
        if cand is None:
            native = [c for c in cand_mod.generate_candidates(
                op, dtype, pbytes, self.nodes, self.local_ranks,
                compressor=self.compressor, schedule_provider=None, hw_fp=self.hw_fp)
                if c.mode == "native"]
            if op == "ar":
                tree = [c for c in native if _g(c, "inter_algo") == "tree"]
                cand = tree[0] if tree else (native[0] if native else None)
            else:
                cand = native[0] if native else None
        if cand is None:
            fields = {"mode": "native", "inter_comp": "none", "intra_comp": "none",
                      "inter_algo": "auto", "intra_algo": "auto",
                      "inter_transport": "auto", "intra_transport": "auto",
                      "depth": 1, "ring_slots": 1}
            pid, sid = f"{op}-{dtype}-native-small", None
        else:
            fields, pid, sid = _strategy_fields(cand), cand.id, _g(cand, "schedule_id", None)
        return {"op": op, "dtype": dtype, "size_min_bytes": 0, "size_max_bytes": MIB,
                **fields, "plan_id": pid, "schedule_id": sid, "env": {},
                "source": source, "measured_bytes": None, "real_ms": None,
                "native_ms": None, "pred_ms": None, "cal_pred_ms": None,
                "speedup_vs_native": 1.0, "speedup_pct": 0.0,
                "gate_fallback": False, "extrapolated": False, "points": []}

    def _build_piecewise_plans(self, all_winners, extrap=None) -> List[dict]:
        extrap = extrap or {}
        plans: List[dict] = []
        for op in self.ops:
            for dtype in self.dtypes:
                plans.append(self._small_entry(op, dtype))
                winners = all_winners.get((op, dtype), {})
                sizes = [s for s in sorted(winners) if s >= MIB and winners[s]]
                groups: List[List[int]] = []
                for s in sizes:
                    if groups and winners[groups[-1][-1]]["winner"]["sig"] == winners[s]["winner"]["sig"]:
                        groups[-1].append(s)
                    else:
                        groups.append([s])
                prev_hi: Optional[int] = MIB
                for gi, grp in enumerate(groups):
                    hi = None
                    if gi + 1 < len(groups):
                        hi = self._align_mid(grp[-1], groups[gi + 1][0], dtype) or groups[gi + 1][0]
                    ext = extrap.get((op, dtype)) if gi == len(groups) - 1 else None
                    if ext is not None:
                        hi = int(ext["min_bytes"])
                    w, win = winners[grp[0]], winners[grp[0]]["winner"]
                    pts = [{"bytes": int(s), "real_ms": round(winners[s]["winner"]["real_ms"], 6),
                            "native_ms": round(winners[s]["best_native"]["real_ms"], 6)
                            if winners[s]["best_native"] else None,
                            "speedup_pct": round((winners[s]["speedup_vs_native"] - 1.0) * 100.0, 3),
                            "cal_pred_ms": round(winners[s]["winner"]["cal_pred_ms"], 6),
                            "gate_fallback": bool(winners[s]["gate_fallback"])} for s in grp]
                    plans.append({
                        "op": op, "dtype": dtype, "size_min_bytes": int(prev_hi),
                        "size_max_bytes": None if hi is None else int(hi),
                        **_strategy_fields(win["cand"]), "plan_id": win["plan_id"],
                        "schedule_id": None, "env": {}, "source": "measured",
                        "measured_bytes": int(grp[0]),
                        "real_ms": round(win["real_ms"], 6),
                        "native_ms": round(w["best_native"]["real_ms"], 6) if w["best_native"] else None,
                        "pred_ms": round(win["pred_ms"], 6),
                        "cal_pred_ms": round(win["cal_pred_ms"], 6),
                        "speedup_vs_native": round(w["speedup_vs_native"], 6),
                        "speedup_pct": round((w["speedup_vs_native"] - 1.0) * 100.0, 3),
                        "gate_fallback": bool(w["gate_fallback"]),
                        "extrapolated": False, "points": pts})
                    prev_hi = hi
                ext = extrap.get((op, dtype))
                if ext is not None:
                    c = ext["cand"]
                    plans.append({
                        "op": op, "dtype": dtype,
                        "size_min_bytes": int(ext["min_bytes"]),
                        "size_max_bytes": None,
                        **_strategy_fields(c), "plan_id": c.id,
                        "schedule_id": None, "env": {}, "source": "extrapolated",
                        "measured_bytes": None,
                        "real_ms": None, "native_ms": None,
                        "pred_ms": round(ext["pred_ms"], 6),
                        "cal_pred_ms": round(ext["cal_pred_ms"], 6),
                        "speedup_vs_native": round(ext["speedup"], 6),
                        "speedup_pct": round((ext["speedup"] - 1.0) * 100.0, 3),
                        "gate_fallback": False, "extrapolated": True,
                        "extrap_at_bytes": int(ext["at_bytes"]),
                        "points": []})
        return plans

    def _public_measurement(self, r: dict, point_winners: Dict[Tuple[str, str, int], dict]) -> dict:
        pw = point_winners.get((r["op"], r["dtype"], r["bytes"]))
        selected = bool(pw and pw["winner"] is r)
        return {"probe_id": r["probe_id"], "round": r["round"], "op": r["op"],
                "dtype": r["dtype"], "bytes": int(r["bytes"]), "plan_id": r["plan_id"],
                "mode": r["mode"], "strategy": _strategy_fields(r["cand"]),
                "pred_ms": round(r["pred_ms"], 6), "cal_pred_ms": round(r["cal_pred_ms"], 6),
                "cal_factor": r["cal_factor"], "rc": r["rc"],
                "real_ms": None if r["real_ms"] is None else round(r["real_ms"], 6),
                "error": r["error"], "selected": selected,
                "gate_fallback": bool(pw["gate_fallback"]) if selected else False,
                "speedup_vs_native": round(pw["speedup_vs_native"], 6) if selected else None}

    def search(self, runner: Any = None, timeout_s: float = 120.0) -> dict:
        if self.search_mode == "envelope":
            import envelope_searcher  # noqa: PLC0415
            anchors = (dict(self._anchor_override)
                       if self._anchor_override is not None else self.anchor_sizes)
            env = envelope_searcher.EnvelopeSearcher(
                self.basis, self.nodes, self.local_ranks,
                compressor=self.compressor, ops=self.ops, dtypes=self.dtypes,
                anchor_sizes=anchors, top_k=self.top_k,
                safety_margin=self.safety_margin, bisect_rounds=self.bisect_rounds,
                schedule_provider=self.schedule_provider, hw_fp=self.hw_fp,
                extrap_safety_margin=self.extrap_safety_margin,
                search_mode="envelope")
            return env.search(runner=runner, timeout_s=timeout_s)
        t0 = time.perf_counter()
        owns = runner is None
        if owns:
            runner = StreamingProbeRunner(self.nodes, self.local_ranks,
                                          max_bytes=self.max_plan_bytes())
        records: List[dict] = []
        try:
            meta: Dict[str, dict] = {}
            r1_plans: List[dict] = []
            for op in self.ops:
                for dtype in self.dtypes:
                    for nbytes in self.anchors_for(op):
                        cands = self._gen(op, dtype, nbytes)
                        ranked = self._ranked(op, dtype, nbytes, cands)
                        chosen, seen = [], set()

                        def add(c):
                            if c is not None and c.id not in seen:
                                seen.add(c.id)
                                chosen.append(c)

                        for c, _p in ranked[:self.top_k]:
                            add(c)
                        for c in cands:
                            if c.mode == "native":
                                add(c)
                        r1_plans.extend(self._plan_dicts(op, dtype, nbytes, chosen, meta))
            self._results = _call_runner(runner, r1_plans, timeout_s)
            r1_recs = self._records(r1_plans, meta, "round1")
            records.extend(r1_recs)
            cal = self._fit_calibration(records)
            anchors: Dict[Tuple[str, str], Dict[int, dict]] = {}
            by_pt: Dict[Tuple[str, str, int], List[dict]] = {}
            for r in r1_recs:
                by_pt.setdefault((r["op"], r["dtype"], r["bytes"]), []).append(r)
            for key, precs in by_pt.items():
                w = self._select_winner(precs)
                if w is not None:
                    anchors.setdefault(key[:2], {})[int(key[2])] = w
            bisect_points: List[dict] = []
            r2_count = self._run_round2(runner, anchors, records, cal, timeout_s, bisect_points)
            all_winners = {k: dict(v) for k, v in anchors.items()}
            point_winners: Dict[Tuple[str, str, int], dict] = {}
            by_all: Dict[Tuple[str, str, int], List[dict]] = {}
            for r in records:
                by_all.setdefault((r["op"], r["dtype"], r["bytes"]), []).append(r)
            for (op, dtype, nbytes), precs in by_all.items():
                w = self._select_winner(precs)
                if w is not None:
                    point_winners[(op, dtype, nbytes)] = w
                    all_winners.setdefault((op, dtype), {})[int(nbytes)] = w
            extrap = self._extrapolate_tail(all_winners, cal)
            plans = self._build_piecewise_plans(all_winners, extrap)
        finally:
            if owns:
                runner.close()
        cal_models = {str(k): {"delta_alpha": float(v[0]), "k_beta": float(v[1])}
                      for k, v in cal.items()}
        extrap_summary = {
            f"{op}:{dtype}": {
                "min_bytes": int(e["min_bytes"]), "at_bytes": int(e["at_bytes"]),
                "plan_id": e["cand"].id, "speedup": round(float(e["speedup"]), 6)}
            for (op, dtype), e in extrap.items()}
        return {
            "plans": plans,
            "summary": {
                "round1_plans": int(len(r1_plans)), "round2_plans": int(r2_count),
                "total_plans": int(len(r1_plans) + r2_count),
                "bisect_points": bisect_points,
                "cal_factors": {str(k): float(v[1]) for k, v in cal.items()},
                "cal_models": cal_models,
                "extrapolations": extrap_summary,
                "max_bytes": int(self.max_plan_bytes()),
                "search_wall_s": round(time.perf_counter() - t0, 3)},
            "measurements": [self._public_measurement(r, point_winners) for r in records],
        }


__all__ = ["StreamingProbeRunner", "ClosedLoopSearcher", "MIB",
           "DEFAULT_ANCHORS_BY_OP", "DEFAULT_ANCHORS"]
