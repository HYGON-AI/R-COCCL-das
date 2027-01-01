#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Envelope-based adaptive probe searcher (pure stdlib).

Replaces the fixed-anchor grid of ClosedLoopSearcher with a four-phase
lower-envelope search:

  Phase 0  CPU-only model lower-envelope scan on 32 log-spaced points in
           [1 MiB, 4 GiB] -> theoretical knees d' and champion families.
  Phase 1  Probe Top-K + native at one representative point per theoretical
           interval; measure per-strategy residual ratio r(S)=t_real/t_model.
  Phase 2  Residual-shifted knees d''; probe {S_left,S_right,S_alt} at d''
           (fission when S_alt wins) + <=2-step geometric bisection; sentinel
           fission on any measured gap > 8x (max 2 per op).
  Phase 3  [M_cap, inf) analytic ray intersection when native still wins at
           the largest measured point (10% safety gate).

Returns the exact plans/summary/measurements schema produced by
ClosedLoopSearcher.search() so export_toml.py and db.py consume it unchanged.
"""
from __future__ import annotations

import copy
import math
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import searcher

MIB = searcher.MIB
GIB = 1 << 30
SCAN_MIN = MIB
SCAN_MAX = 4 * GIB
SCAN_POINTS = 32
M_CAP_BY_OP = {
    "ag": 128 * MIB,
    "rs": 512 * MIB,
    "ar": 512 * MIB,
    "a2a": 512 * MIB,
}
FAMILY_FIELDS = ("mode", "inter_comp", "intra_comp", "inter_algo",
                 "intra_algo", "inter_transport", "intra_transport")


def _g(obj: Any, name: str, default: Any = None) -> Any:
    return searcher._g(obj, name, default)


def _family(c: Any) -> Tuple:
    return tuple(str(_g(c, f, "auto")) for f in FAMILY_FIELDS)


def _align_1m(x: float) -> int:
    return max(MIB, int(round(float(x) / MIB)) * MIB)


def _log_ratio(a: int, b: int) -> float:
    return math.log(float(b) / float(a))


def _same_family(a: Any, b: Any) -> bool:
    return _family(a) == _family(b)


def _same_strategy(a: Any, b: Any) -> bool:
    return searcher._strategy_sig(a) == searcher._strategy_sig(b)


class EnvelopeSearcher(searcher.ClosedLoopSearcher):
    """Adaptive lower-envelope searcher; see module docstring."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.pop("search_mode", None)
        kwargs.setdefault("top_k", 2)
        super().__init__(*args, **kwargs)
        self.search_mode = "envelope"
        self._pred_cache: Dict[Tuple, float] = {}
        self._all_results: Dict[str, dict] = {}
        self._recorded_pids: set = set()
        self._records_all: List[dict] = []
        self._residuals: Dict[Tuple, List[float]] = {}
        self._family_residuals: Dict[Tuple, List[float]] = {}
        self._real_by_plan: Dict[Tuple, Dict[int, float]] = {}
        self._plan_cands: Dict[Tuple, Any] = {}
        self._points: Dict[Tuple[str, str], Dict[int, dict]] = {}
        self._probes_total = 0
        self._probe_log: List[dict] = []

    # ------------------------------------------------------------------ model
    @staticmethod
    def _cand_at(cand: Any, nbytes: int) -> Any:
        """Clone cand with size-dependent bytes/slice_bytes for probing."""
        cc = copy.copy(cand)
        cc.bytes = int(nbytes)
        depth = max(1, int(_g(cand, "depth", 1)))
        cc.slice_bytes = int(math.ceil(float(nbytes) / depth))
        return cc

    def _sim_pred(self, op: str, dtype: str, cand: Any, nbytes: int) -> float:
        key = (op, dtype, getattr(cand, "id", ""), int(nbytes))
        if key not in self._pred_cache:
            cc = self._cand_at(cand, nbytes)
            self._pred_cache[key] = float(
                self.sim.simulate(cc, int(nbytes), dtype)["pred_ms"])
        return self._pred_cache[key]

    def _rank_at(self, op: str, dtype: str, nbytes: int,
                 restrict_ids: Optional[set] = None) -> List[Tuple[Any, float]]:
        cands = self._gen(op, dtype, int(nbytes))
        if restrict_ids is not None:
            sub = [c for c in cands if c.id in restrict_ids]
            if sub:
                cands = sub
        scored = [(c, self._sim_pred(op, dtype, c, int(nbytes))) for c in cands]
        scored.sort(key=lambda x: (x[1], x[0].id))
        return scored

    @staticmethod
    def _split_best(ranked: List[Tuple[Any, float]]):
        best_n = next((x for x in ranked if x[0].mode == "native"), None)
        best_c = next((x for x in ranked if x[0].mode != "native"), None)
        return best_n, best_c

    def _model_winner(self, op: str, dtype: str, nbytes: int,
                      restrict_ids: Optional[set] = None) -> Optional[dict]:
        ranked = self._rank_at(op, dtype, nbytes, restrict_ids)
        best_n, best_c = self._split_best(ranked)
        if best_n is None and best_c is None:
            return None
        if best_c is None:
            cand, pred = best_n
            return {"cand": cand, "pred": pred, "native": cand, "native_pred": pred,
                    "comp": None, "comp_pred": None}
        if best_n is None:
            cand, pred = best_c
            return {"cand": cand, "pred": pred, "native": None, "native_pred": None,
                    "comp": cand, "comp_pred": pred}
        (nc, npred), (cc, cpred) = best_n, best_c
        if cpred <= npred * (1.0 - self.safety_margin):
            cand, pred = cc, cpred
        else:
            cand, pred = nc, npred
        return {"cand": cand, "pred": pred, "native": nc, "native_pred": npred,
                "comp": cc, "comp_pred": cpred}

    def _wins_right(self, op: str, dtype: str, left: Any, right: Any,
                    nbytes: int, scale_left: float = 1.0,
                    scale_right: float = 1.0) -> bool:
        """True when `right` beats `left` at nbytes under the 5% native gate."""
        pl = scale_left * self._sim_pred(op, dtype, left, nbytes)
        pr = scale_right * self._sim_pred(op, dtype, right, nbytes)
        if left.mode == "native" and right.mode != "native":
            return pr <= pl * (1.0 - self.safety_margin)
        if right.mode == "native" and left.mode != "native":
            return not (pl <= pr * (1.0 - self.safety_margin))
        return pr <= pl

    def _crossing(self, op: str, dtype: str, left: Any, right: Any,
                  lo: int, hi: int, scale_left: float = 1.0,
                  scale_right: float = 1.0, iters: int = 14) -> int:
        """First m in (lo, hi) where `right` takes over from `left`."""
        if hi <= lo:
            return int(lo)
        if self._wins_right(op, dtype, left, right, lo, scale_left, scale_right):
            return _align_1m(lo)
        if not self._wins_right(op, dtype, left, right, hi, scale_left, scale_right):
            return _align_1m(math.sqrt(float(lo) * float(hi)))
        l, r = float(lo), float(hi)
        for _ in range(iters):
            mid = math.sqrt(l * r)
            if self._wins_right(op, dtype, left, right, int(mid),
                                scale_left, scale_right):
                r = mid
            else:
                l = mid
        return _align_1m(r)

    # ----------------------------------------------------------- residuals
    def _res_key(self, op: str, cand: Any) -> Tuple:
        return ("sig", op) + searcher._cal_sig(op, cand)

    def _residual(self, op: str, cand: Any) -> float:
        vals = self._residuals.get(self._res_key(op, cand))
        if vals:
            return float(statistics.median(vals))
        vals = self._family_residuals.get(("fam", op) + _family(cand))
        if vals:
            return float(statistics.median(vals))
        return 1.0

    def _update_residuals(self, recs: List[dict]) -> None:
        for r in recs:
            if r.get("rc") != 0 or not r.get("real_ms") or not r.get("pred_ms"):
                continue
            ratio = float(r["real_ms"]) / float(r["pred_ms"])
            if ratio <= 0 or not math.isfinite(ratio):
                continue
            c = r["cand"]
            op = r["op"]
            self._residuals.setdefault(self._res_key(op, c), []).append(ratio)
            self._family_residuals.setdefault(("fam", op) + _family(c), []).append(ratio)
            self._real_by_plan.setdefault(
                (op, r["dtype"], r["plan_id"]), {})[int(r["bytes"])] = float(r["real_ms"])
            self._plan_cands[(op, r["dtype"], r["plan_id"])] = c

    # ------------------------------------------------------------- probing
    def _measure(self, op: str, dtype: str, nbytes: int, cands: List[Any],
                 round_name: str, timeout_s: float, runner: Any) -> List[dict]:
        nbytes = int(nbytes)
        meta: Dict[str, dict] = {}
        plans: List[dict] = []
        # dedupe candidates
        uniq: Dict[str, Any] = {}
        for c in cands:
            if c is not None and c.id not in uniq:
                uniq[c.id] = c
        for c in uniq.values():
            pid = searcher._probe_id(op, dtype, nbytes, c.id)
            if pid in self._recorded_pids:
                continue
            cc = self._cand_at(c, nbytes)
            pred = self._sim_pred(op, dtype, cc, nbytes)
            pd = cc.to_probe_dict(verify=0)
            pd["id"] = pid
            meta[pid] = {"op": op, "dtype": dtype, "bytes": nbytes, "cand": cc,
                         "pred_ms": pred}
            plans.append(pd)
        if plans:
            self._probes_total += len(plans)
            self._results = searcher._call_runner(runner, plans, timeout_s)
            self._all_results.update(self._results)
            recs_new = self._records(plans, meta, round_name)
            for r in recs_new:
                self._recorded_pids.add(r["probe_id"])
            self._records_all.extend(recs_new)
            self._update_residuals(recs_new)
            self._probe_log.append({"op": op, "dtype": dtype, "bytes": nbytes,
                                    "round": round_name, "n_plans": len(plans),
                                    "cands": [c.id for c in uniq.values()]})
        # Return records (cached + new) for every requested candidate
        self._results = self._all_results
        full_meta: Dict[str, dict] = {}
        for c in uniq.values():
            pid = searcher._probe_id(op, dtype, nbytes, c.id)
            cc = self._cand_at(c, nbytes)
            full_meta[pid] = {"op": op, "dtype": dtype, "bytes": nbytes, "cand": cc,
                              "pred_ms": self._sim_pred(op, dtype, cc, nbytes)}
        recs = self._records([], full_meta, round_name)
        return recs

    def _point(self, op: str, dtype: str, nbytes: int, cands: List[Any],
               round_name: str, timeout_s: float, runner: Any) -> Optional[dict]:
        recs = self._measure(op, dtype, nbytes, cands, round_name, timeout_s, runner)
        w = self._select_winner(recs)
        if w is not None:
            self._points.setdefault((op, dtype), {})[int(nbytes)] = {
                "winner": w, "cand": w["winner"]["cand"]}
        return w

    def _native_cand(self, op: str, dtype: str, nbytes: int) -> Optional[Any]:
        ranked = self._rank_at(op, dtype, nbytes)
        best_n, _ = self._split_best(ranked)
        return best_n[0] if best_n else None

    def _probe_set_native(self, op: str, dtype: str, nbytes: int,
                          cands: List[Any]) -> List[Any]:
        out = list(cands)
        if not any(c.mode == "native" for c in out):
            nc = self._native_cand(op, dtype, nbytes)
            if nc is not None:
                out.append(nc)
        return out

    # ------------------------------------------------------------- phase 0
    def _scan_points(self) -> List[int]:
        raw = []
        for i in range(SCAN_POINTS):
            m = SCAN_MIN * ((float(SCAN_MAX) / float(SCAN_MIN)) ** (i / (SCAN_POINTS - 1)))
            raw.append(_align_1m(m))
        out: List[int] = []
        for m in raw:
            m = max(SCAN_MIN, min(SCAN_MAX, m))
            if not out or m > out[-1]:
                out.append(m)
        return out

    def _phase0(self, op: str, dtype: str) -> dict:
        t0 = time.perf_counter()
        pts = self._scan_points()
        coarse = [MIB, 128 * MIB, SCAN_MAX]
        pool: Dict[str, Any] = {}
        for m in coarse:
            ranked = self._rank_at(op, dtype, m)
            for c, _p in ranked[:6]:
                pool.setdefault(c.id, c)
            nat = next((c for c, _p in ranked if c.mode == "native"), None)
            if nat is not None:
                pool.setdefault(nat.id, nat)
        short_ids = set(pool)
        # Simulate only the pooled strategy families at each scan point by
        # cloning them to that size (avoids regenerating/simulating all
        # candidates 32x).
        winners: List[Tuple[int, Optional[dict]]] = []
        for m in pts:
            scored = []
            for c in pool.values():
                cc = self._cand_at(c, m)
                scored.append((cc, self._sim_pred(op, dtype, cc, m)))
            scored.sort(key=lambda x: (x[1], x[0].id))
            best_n, best_c = self._split_best(scored)
            if best_n is None and best_c is None:
                winners.append((m, None))
                continue
            if best_c is None:
                (nc, npred) = best_n
                w = {"cand": nc, "pred": npred, "native": nc, "native_pred": npred,
                     "comp": None, "comp_pred": None}
            elif best_n is None:
                (cc_, cpred) = best_c
                w = {"cand": cc_, "pred": cpred, "native": None, "native_pred": None,
                     "comp": cc_, "comp_pred": cpred}
            else:
                (nc, npred), (cc_, cpred) = best_n, best_c
                if cpred <= npred * (1.0 - self.safety_margin):
                    w = {"cand": cc_, "pred": cpred, "native": nc, "native_pred": npred,
                         "comp": cc_, "comp_pred": cpred}
                else:
                    w = {"cand": nc, "pred": npred, "native": nc, "native_pred": npred,
                         "comp": cc_, "comp_pred": cpred}
            winners.append((m, w))
        # Merge adjacent scan points with same family (depth-only <3% merged)
        segs: List[dict] = []
        for m, w in winners:
            if w is None:
                continue
            cand: Any = w["cand"]
            if segs and _same_family(segs[-1]["cand"], cand):
                prev = segs[-1]
                if _same_strategy(prev["cand"], cand):
                    merge = True
                else:
                    p1 = self._sim_pred(op, dtype, prev["cand"], m)
                    p2 = self._sim_pred(op, dtype, cand, m)
                    merge = (abs(p1 - p2) / max(min(p1, p2), 1e-12)) < 0.03
                if merge:
                    prev["pts"].append((m, w))
                    continue
            segs.append({"pts": [(m, w)], "cand": cand,
                         "winner": w})
        # Refine theoretical knees between adjacent segments with model bisection
        boundaries: List[int] = []
        for i in range(len(segs) - 1):
            left_c = segs[i]["pts"][-1][1]["cand"]
            right_c = segs[i + 1]["pts"][0][1]["cand"]
            lo = segs[i]["pts"][-1][0]
            hi = segs[i + 1]["pts"][0][0]
            k = self._crossing(op, dtype, left_c, right_c, lo, hi)
            if k <= lo:
                k = _align_1m(math.sqrt(float(lo) * float(hi)))
            boundaries.append(int(k))
        # Pick a representative champion for each segment (middle scan point)
        for seg in segs:
            mid_idx = len(seg["pts"]) // 2
            seg["rep_m"], seg["winner"] = seg["pts"][mid_idx]
            seg["cand"] = seg["winner"]["cand"]
        return {"eligible": True, "pts": pts, "segments": segs,
                "knees": boundaries,
                "shortlist": len(short_ids),
                "scan_s": time.perf_counter() - t0}

    # ------------------------------------------------------------- phase 1
    def _rep_points(self, info: dict, m_cap: int) -> List[int]:
        """At most two representatives: low-segment mid + m_cap."""
        knees = info["knees"]
        segs = info["segments"]
        if not segs:
            return []
        rep_lo = MIB
        if segs:
            lo = MIB
            hi = knees[0] if len(knees) > 0 else m_cap
            hi = min(hi, m_cap)
            if hi > lo:
                rep_lo = _align_1m(math.sqrt(float(lo) * float(hi)))
            else:
                rep_lo = MIB
        reps = [max(MIB, min(int(rep_lo), int(m_cap)))]
        if int(m_cap) not in reps:
            reps.append(int(m_cap))
        return sorted(reps)

    def _top_cands(self, op: str, dtype: str, nbytes: int, k: int,
                   include_native: bool = True) -> List[Any]:
        ranked = self._rank_at(op, dtype, nbytes)
        out: List[Any] = []
        seen: set = set()
        for c, _p in ranked[:k]:
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
        if include_native:
            nat = next((c for c, _p in ranked if c.mode == "native"), None)
            if nat is not None and nat.id not in seen:
                seen.add(nat.id)
                out.append(nat)
        return out

    # ------------------------------------------------------------- phase 2
    def _alt_candidate(self, op: str, dtype: str, nbytes: int,
                       left: Any, right: Any) -> Optional[Any]:
        ranked = self._rank_at(op, dtype, nbytes)
        lf, rf = _family(left), _family(right)
        scored = sorted(
            ((self._residual(op, c) * pred, c) for c, pred in ranked
             if _family(c) not in (lf, rf)),
            key=lambda x: (x[0], x[1].id))
        return scored[0][1] if scored else None

    def _real_crossing(self, op: str, dtype: str, left: Any, right: Any,
                       lo: int, hi: int) -> int:
        """Interpolate the real-time crossing between left/right in (lo, hi)."""
        pl = self._real_by_plan.get((op, dtype, left.id), {})
        pr = self._real_by_plan.get((op, dtype, right.id), {})
        common = sorted(set(pl) & set(pr))
        pts = []
        margin = self.safety_margin
        for m in common:
            tl, tr = pl[m], pr[m]
            if left.mode == "native" and right.mode != "native":
                delta = tl * (1.0 - margin) - tr
            elif right.mode == "native" and left.mode != "native":
                delta = tl - tr * (1.0 - margin)
            else:
                delta = tl - tr
            pts.append((m, delta))
        # Find adjacent common points bracketing a sign change (prefer within bracket)
        cands = []
        for (m1, d1), (m2, d2) in zip(pts, pts[1:]):
            if d1 == 0:
                cands.append(int(m1))
            elif d1 * d2 < 0:
                frac = d1 / (d1 - d2)
                m = m1 + frac * (m2 - m1)
                cands.append(_align_1m(m))
        in_br = [c for c in cands if lo <= c <= hi]
        if in_br:
            return int(in_br[0])
        if cands:
            return int(min(cands, key=lambda c: abs(c - hi)))
        return _align_1m(math.sqrt(float(lo) * float(hi)))

    def _bisect_bracket(self, op: str, dtype: str, L: int, R: int,
                        cL: Any, cR: Any, timeout_s: float, runner: Any,
                        iters: int = 1) -> int:
        """<=iters geometric midpoint probes with only {cL, cR}; returns boundary."""
        for _ in range(iters):
            if float(R) / float(max(L, 1)) <= 1.5:
                break
            mid = _align_1m(math.sqrt(float(L) * float(R)))
            if mid <= L or mid >= R:
                break
            w = self._point(op, dtype, mid, [cL, cR], "round2",
                            timeout_s, runner)
            if w is None:
                break
            win_c = w["winner"]["cand"]
            if _same_family(win_c, cR) or win_c.id == cR.id:
                R = mid
                cR = win_c
            else:
                L = mid
                cL = win_c
        return self._real_crossing(op, dtype, cL, cR, L, R)

    def _fission_bisect(self, op: str, dtype: str, L: int, R: int,
                        cL: Any, cR: Any, timeout_s: float, runner: Any) -> None:
        """Resolve champions cL at L and cR at R via one midpoint + bisections."""
        if R <= L or _same_family(cL, cR):
            return
        if float(R) / float(max(L, 1)) <= 1.5:
            return
        mid = _align_1m(math.sqrt(float(L) * float(R)))
        if mid <= L or mid >= R:
            return
        w = self._point(op, dtype, mid, [cL, cR], "round2", timeout_s, runner)
        if w is not None:
            wc = w["winner"]["cand"]
            if _same_family(wc, cL):
                L, cL = mid, wc
            elif _same_family(wc, cR):
                R, cR = mid, wc
        if R > L and not _same_family(cL, cR):
            self._bisect_bracket(op, dtype, L, R, cL, cR, timeout_s, runner)

    def _resolve_boundary(self, op: str, dtype: str, m_left: int, m_right: int,
                          timeout_s: float, runner: Any,
                          sentinel: bool = False) -> None:
        pts = self._points.get((op, dtype), {})
        wl, wr = pts.get(m_left), pts.get(m_right)
        if not wl or not wr:
            return
        cL, cR = wl["cand"], wr["cand"]
        if _same_family(cL, cR) and not sentinel:
            # still probe S_alt at midpoint to catch hidden strategies
            pass
        if m_right <= m_left:
            return
        rL, rR = self._residual(op, cL), self._residual(op, cR)
        d = self._crossing(op, dtype, cL, cR, m_left, m_right,
                           scale_left=rL, scale_right=rR)
        if not (m_left < d < m_right):
            d = _align_1m(math.sqrt(float(m_left) * float(m_right)))
        if d <= m_left or d >= m_right:
            return
        cset = [cL, cR]
        alt = self._alt_candidate(op, dtype, d, cL, cR)
        if not any(c.mode == "native" for c in cset):
            alt = self._native_cand(op, dtype, d) or alt
        if alt is not None and alt.id not in {cL.id, cR.id}:
            cset.append(alt)
        round_name = "round2_sentinel" if sentinel else "round2_knee"
        wd = self._point(op, dtype, d, cset, round_name, timeout_s, runner)
        if wd is None:
            return
        win = wd["winner"]["cand"]
        self._probe_log.append({"op": op, "dtype": dtype, "bytes": int(d),
                                "round": round_name, "role": "knee",
                                "winner": win.id,
                                "fission": bool(alt is not None and win.id == alt.id)})
        if alt is not None and win.id == alt.id and alt.id not in {cL.id, cR.id}:
            # Hidden strategy won at d: fission into two sub-intervals.
            self._fission_bisect(op, dtype, m_left, d, cL, alt, timeout_s, runner)
            self._fission_bisect(op, dtype, d, m_right, alt, cR, timeout_s, runner)
        elif not _same_family(win, cL) and not _same_family(win, cR):
            self._fission_bisect(op, dtype, m_left, d, cL, win, timeout_s, runner)
            self._fission_bisect(op, dtype, d, m_right, win, cR, timeout_s, runner)
        else:
            # Bracket from the measured point that still has each champion.
            self._bisect_bracket(op, dtype, m_left, m_right, cL, cR,
                                 timeout_s, runner)
            self._real_crossing(op, dtype, cL, cR, m_left, m_right)

    def _phase2(self, op: str, dtype: str, m_cap: int,
                timeout_s: float, runner: Any) -> None:
        pts = self._points.get((op, dtype), {})
        sizes = sorted(pts)
        for a, b in zip(sizes, sizes[1:]):
            wa, wb = pts.get(a), pts.get(b)
            if not wa or not wb:
                continue
            if _same_family(wa["cand"], wb["cand"]):
                continue
            self._resolve_boundary(op, dtype, a, b, timeout_s, runner)
        # Sentinel pass: gap > 8x, max 2 sentinels per op
        used = 0
        snap = sorted(self._points.get((op, dtype), {}))
        for a, b in zip(snap, snap[1:]):
            if used >= 2:
                break
            if b <= m_cap and a >= MIB and float(b) / float(max(a, 1)) > 8.0:
                used += 1
                self._resolve_boundary(op, dtype, a, b, timeout_s, runner,
                                       sentinel=True)

    # ------------------------------------------------------------- phase 3
    @staticmethod
    def _fit_line(points: List[Tuple[int, float]]) -> Optional[Tuple[float, float]]:
        if len(points) < 2 or len({m for m, _ in points}) < 2:
            return None
        n = float(len(points))
        mx = sum(float(m) for m, _ in points) / n
        my = sum(y for _, y in points) / n
        var = sum((float(m) - mx) ** 2 for m, _ in points)
        if var <= 1e-18:
            return None
        beta = sum((float(m) - mx) * (y - my) for m, y in points) / var
        alpha = my - beta * mx
        return float(alpha), float(beta)

    def _phase3(self, op: str, dtype: str, timeout_s: float, runner: Any) -> Optional[dict]:
        pts = self._points.get((op, dtype), {})
        if not pts:
            return None
        m_max = max(pts)
        w_max = pts[m_max]
        if w_max["cand"].mode != "native" and not w_max["winner"]["gate_fallback"]:
            return None  # Case A: compressed winner at max measured -> extend to inf
        # Case B: native wins at the largest measured point.
        margin = self.extrap_safety_margin
        # Reference point probe when native still wins at M_cap (slope fit)
        m_cap = M_CAP_BY_OP.get(op, 512 * MIB)
        if m_max >= m_cap and w_max["cand"].mode == "native":
            ref = max(MIB, _align_1m(m_cap // 4))
            if ref not in pts:
                cands = self._top_cands(op, dtype, ref, k=2, include_native=True)
                self._point(op, dtype, ref, cands, "round3_ref", timeout_s, runner)
        # Fit lines from measured plan times (all sizes where plan was probed)
        lines: Dict[str, Tuple[float, float, Any, int]] = {}
        native_lines: List[Tuple[float, float, Any, int]] = []
        for (o, dt, pid), real_map in list(self._real_by_plan.items()):
            if o != op or dt != dtype or len(real_map) < 2:
                continue
            cand = self._plan_cands.get((o, dt, pid))
            if cand is None:
                continue
            fit = self._fit_line(sorted(real_map.items()))
            if fit is None:
                continue
            alpha, beta = fit
            if cand.mode == "native":
                native_lines.append((alpha, beta, cand, len(real_map)))
            else:
                # keep best-fitting / most-sampled line per plan
                prev = lines.get(pid)
                if prev is None or len(real_map) >= prev[3]:
                    lines[pid] = (alpha, beta, cand, len(real_map))
        if not native_lines:
            return None
        # Choose native line with lowest value at m_max
        native_lines.sort(key=lambda t: t[0] + t[1] * m_max)
        a_n, b_n, nat_c, _ = native_lines[0]
        best = None
        for pid, (a_c, b_c, cand, npts) in lines.items():
            if b_c >= b_n:
                continue  # slope condition beta_comp < beta_native
            denom = b_c - (1.0 - margin) * b_n
            numer = (1.0 - margin) * a_n - a_c
            if denom >= 0:
                continue
            m_star = numer / denom
            if not math.isfinite(m_star) or m_star <= 0:
                continue
            m_star_i = _align_1m(m_star)
            if m_star_i <= m_max:
                m_star_i = _align_1m(m_max * 1.05)
            comp_val = a_c + b_c * m_star_i
            nat_val = a_n + b_n * m_star_i
            if comp_val <= 0 or comp_val > nat_val * (1.0 - 0.5 * margin):
                # numerical guard: ensure 10% gate holds at crossing
                if comp_val > nat_val * (1.0 - margin):
                    continue
            if best is None or m_star_i < best["min_bytes"]:
                at_bytes = max(m_star_i, 2 * m_max)
                cp = max(1e-9, a_c + b_c * at_bytes)
                np_ = max(1e-9, a_n + b_n * at_bytes)
                best = {
                    "min_bytes": int(m_star_i),
                    "at_bytes": int(at_bytes),
                    "cand": cand,
                    "pred_ms": float(cp),
                    "cal_pred_ms": float(cp),
                    "native_cal_pred_ms": float(np_),
                    "speedup": float(np_ / cp),
                    "grid": [m_max * 2, m_max * 4],
                    "line_fit": {"alpha": a_c, "beta": b_c,
                                 "native_alpha": a_n, "native_beta": b_n,
                                 "n_points": npts},
                }
        return best

    # ------------------------------------------------------------- plans
    def _build_plans(self, all_points: Dict[Tuple[str, str], Dict[int, dict]],
                     extrap: Dict[Tuple[str, str], dict],
                     m_cap_by_op: Dict[str, int]) -> List[dict]:
        plans: List[dict] = []
        for op in self.ops:
            for dtype in self.dtypes:
                plans.append(self._small_entry(op, dtype))
                pts = all_points.get((op, dtype), {})
                sizes = sorted(s for s in pts if s >= MIB and pts[s])
                if not sizes:
                    continue
                # group consecutive measured points by champion strategy family
                groups: List[List[int]] = []
                for s in sizes:
                    cand = pts[s]["cand"]
                    if groups and _same_family(
                            pts[groups[-1][-1]]["cand"], cand):
                        groups[-1].append(s)
                    else:
                        groups.append([s])
                ext = extrap.get((op, dtype))
                prev_lo: int = MIB
                for gi, grp in enumerate(groups):
                    if gi + 1 < len(groups):
                        ml, mr = grp[-1], groups[gi + 1][0]
                        cl = pts[ml]["cand"]
                        cr = pts[mr]["cand"]
                        hi = self._real_crossing(op, dtype, cl, cr, ml, mr)
                        if not (ml < hi < mr):
                            hi = self._align_mid(ml, mr, dtype) or mr
                    else:
                        hi = int(ext["min_bytes"]) if ext is not None else None
                    # pick representative winner within group (best speedup point)
                    rep_s = max(grp, key=lambda s: (
                        pts[s]["winner"]["speedup_vs_native"],
                        -abs(s - int(math.sqrt(float(grp[0]) * float(grp[-1]))))))
                    w = pts[rep_s]
                    win = w["winner"]["winner"]
                    points_list = []
                    for s in grp:
                        pw = pts[s]["winner"]
                        ww = pw["winner"]
                        points_list.append({
                            "bytes": int(s),
                            "real_ms": round(float(ww["real_ms"]), 6),
                            "native_ms": round(float(pw["best_native"]["real_ms"]), 6)
                            if pw["best_native"] else None,
                            "speedup_pct": round((pw["speedup_vs_native"] - 1.0) * 100.0, 3),
                            "cal_pred_ms": round(float(ww["cal_pred_ms"]), 6),
                            "gate_fallback": bool(pw["gate_fallback"])})
                    ww_full = w["winner"]
                    plans.append({
                        "op": op, "dtype": dtype,
                        "size_min_bytes": int(prev_lo),
                        "size_max_bytes": None if hi is None else int(hi),
                        **searcher._strategy_fields(win["cand"]),
                        "plan_id": win["plan_id"], "schedule_id": None,
                        "env": {}, "source": "measured",
                        "measured_bytes": int(rep_s),
                        "real_ms": round(float(win["real_ms"]), 6),
                        "native_ms": round(float(ww_full["best_native"]["real_ms"]), 6)
                        if ww_full["best_native"] else None,
                        "pred_ms": round(float(win["pred_ms"]), 6),
                        "cal_pred_ms": round(float(win["cal_pred_ms"]), 6),
                        "speedup_vs_native": round(float(ww_full["speedup_vs_native"]), 6),
                        "speedup_pct": round((ww_full["speedup_vs_native"] - 1.0) * 100.0, 3),
                        "gate_fallback": bool(ww_full["gate_fallback"]),
                        "extrapolated": False, "points": points_list})
                    prev_lo = int(hi) if hi is not None else prev_lo
                if ext is not None:
                    c = ext["cand"]
                    plans.append({
                        "op": op, "dtype": dtype,
                        "size_min_bytes": int(ext["min_bytes"]),
                        "size_max_bytes": None,
                        **searcher._strategy_fields(c), "plan_id": c.id,
                        "schedule_id": None, "env": {},
                        "source": "extrapolated", "measured_bytes": None,
                        "real_ms": None, "native_ms": None,
                        "pred_ms": round(float(ext["pred_ms"]), 6),
                        "cal_pred_ms": round(float(ext["cal_pred_ms"]), 6),
                        "speedup_vs_native": round(float(ext["speedup"]), 6),
                        "speedup_pct": round((ext["speedup"] - 1.0) * 100.0, 3),
                        "gate_fallback": False, "extrapolated": True,
                        "extrap_at_bytes": int(ext["at_bytes"]), "points": []})
        return plans

    # -------------------------------------------------------------- search
    def search(self, runner: Any = None, timeout_s: float = 120.0) -> dict:
        t0 = time.perf_counter()
        owns = runner is None
        if owns:
            runner = searcher.StreamingProbeRunner(
                self.nodes, self.local_ranks, max_bytes=self.max_plan_bytes())
        self._pred_cache.clear()
        self._all_results.clear()
        self._recorded_pids.clear()
        self._records_all.clear()
        self._residuals.clear()
        self._family_residuals.clear()
        self._real_by_plan.clear()
        self._plan_cands.clear()
        self._points.clear()
        self._probes_total = 0
        self._probe_log = []

        scan_info: Dict[str, dict] = {}
        scan_start = time.perf_counter()
        phase0: Dict[Tuple[str, str], dict] = {}
        for op in self.ops:
            for dtype in self.dtypes:
                info = self._phase0(op, dtype)
                phase0[(op, dtype)] = info
                scan_info[f"{op}:{dtype}"] = {
                    "knees": [int(k) for k in info["knees"]],
                    "champions": [seg["cand"].id for seg in info["segments"]],
                    "shortlist": int(info["shortlist"]),
                    "scan_s": round(info["scan_s"], 6)}
        scan_s = time.perf_counter() - scan_start

        r1_plans = 0
        try:
            # Phase 1: representative probes Top-3 + native
            for (op, dtype), info in phase0.items():
                m_cap = M_CAP_BY_OP.get(op, 512 * MIB)
                reps = self._rep_points(info, m_cap)
                for a in reps:
                    before = self._probes_total
                    cands = self._top_cands(op, dtype, a, k=self.top_k,
                                            include_native=True)
                    w = self._point(op, dtype, a, cands, "round1",
                                    timeout_s, runner)
                    r1_plans += self._probes_total - before
                    if w is not None:
                        self._probe_log.append({
                            "op": op, "dtype": dtype, "bytes": int(a),
                            "round": "round1", "role": "representative",
                            "winner": w["winner"]["cand"].id,
                            "n_plans": self._probes_total - before})
                # Reference point when native still wins at M_cap
                pts = self._points.get((op, dtype), {})
                if m_cap in pts:
                    wc = pts[m_cap]["winner"]["winner"]["cand"]
                    if wc.mode == "native":
                        ref = max(MIB, _align_1m(m_cap // 4))
                        if ref not in pts:
                            before = self._probes_total
                            cands = self._top_cands(op, dtype, ref, k=2,
                                                    include_native=True)
                            self._point(op, dtype, ref, cands, "round1_ref",
                                        timeout_s, runner)
                            r1_plans += self._probes_total - before

            # Phase 2: corrected knees + fission + sentinels
            for op in self.ops:
                for dtype in self.dtypes:
                    m_cap = M_CAP_BY_OP.get(op, 512 * MIB)
                    self._phase2(op, dtype, m_cap, timeout_s, runner)

            # Phase 3: analytic tail ray
            extrap: Dict[Tuple[str, str], dict] = {}
            for op in self.ops:
                for dtype in self.dtypes:
                    ext = self._phase3(op, dtype, timeout_s, runner)
                    if ext is not None:
                        extrap[(op, dtype)] = ext

            all_points = {k: dict(v) for k, v in self._points.items()}
            plans = self._build_plans(all_points, extrap,
                                      M_CAP_BY_OP)
        finally:
            if owns:
                runner.close()

        # Calibration model summary (for schema compatibility)
        cal = self._fit_calibration(self._records_all)
        cal_factors = {}
        for r in self._records_all:
            if r.get("rc") == 0 and r.get("real_ms") and r.get("pred_ms"):
                cal_factors[r["plan_id"]] = round(
                    float(r["real_ms"]) / float(r["pred_ms"]), 6)
        cal_models = {str(k): {"delta_alpha": float(v[0]), "k_beta": float(v[1])}
                      for k, v in cal.items()}
        extrap_summary = {
            f"{op}:{dtype}": {
                "min_bytes": int(e["min_bytes"]), "at_bytes": int(e["at_bytes"]),
                "plan_id": e["cand"].id, "speedup": round(float(e["speedup"]), 6)}
            for (op, dtype), e in extrap.items()}

        point_winners: Dict[Tuple[str, str, int], dict] = {}
        for (op, dtype), pts in self._points.items():
            for m, p in pts.items():
                point_winners[(op, dtype, int(m))] = p["winner"]

        total_probes = int(self._probes_total)
        final_segments: Dict[str, List[dict]] = {}
        for op in self.ops:
            for dtype in self.dtypes:
                segs = []
                for p in plans:
                    if p["op"] == op and p["dtype"] == dtype:
                        segs.append({
                            "min": int(p["size_min_bytes"]),
                            "max": p["size_max_bytes"],
                            "plan_id": p["plan_id"],
                            "source": p["source"],
                            "speedup_pct": p["speedup_pct"]})
                final_segments[f"{op}:{dtype}"] = segs

        return {
            "plans": plans,
            "summary": {
                "search_mode": "envelope",
                "round1_plans": int(r1_plans),
                "round2_plans": int(total_probes - r1_plans),
                "total_plans": total_probes,
                "envelope_scan_s": round(scan_s, 6),
                "envelope_scan_s_per_op": {
                    k: round(v["scan_s"], 6) for k, v in scan_info.items()},
                "model_knees": {k: v["knees"] for k, v in scan_info.items()},
                "model_champions": {k: v["champions"] for k, v in scan_info.items()},
                "final_segments": final_segments,
                "bisect_points": [p for p in self._probe_log
                                  if p.get("role") == "knee"],
                "cal_factors": cal_factors,
                "cal_models": cal_models,
                "extrapolations": extrap_summary,
                "max_bytes": int(self.max_plan_bytes()),
                "search_wall_s": round(time.perf_counter() - t0, 3)},
            "measurements": [
                self._public_measurement(r, point_winners)
                for r in self._records_all],
        }


__all__ = ["EnvelopeSearcher", "M_CAP_BY_OP"]
