"""4-layer dual-track discrete-event DAG simulator (M5.1-A2, stdlib only).

Layer 1 BasisInterpolator : log2 piecewise-linear basis curves + HBM/codec math
Layer 2 _build_steps      : candidate -> per-slice DAG steps on codec/comm tracks
Layer 3 _simulate_steps   : event-driven dual-track sim with bidirectional rho
Layer 4 DAGSimulator      : simulate() / rank_candidates() facade
"""
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

from math import ceil, isfinite, log2
from typing import Any

MIB = 1 << 20

_FALLBACK = {
    "ag_ring": ("ag_ring", "ag", "ag_p2p"),
    "ag_p2p": ("ag_p2p", "ag", "ag_ring"),
    "ag": ("ag", "ag_ring", "ag_p2p"),
    "rs_ring": ("rs_ring", "rs", "rs_p2p"),
    "rs_p2p": ("rs_p2p", "rs", "rs_ring"),
    "rs": ("rs", "rs_ring", "rs_p2p"),
    "ar_ring": ("ar_ring", "ar_tree"),
    "ar_tree": ("ar_tree", "ar_ring"),
    "a2a": ("a2a",),
}


def _g(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _safe(x: float) -> float:
    x = float(x)
    return x if isfinite(x) and x > 0.0 else 0.0


def _interp_linear_bytes(points: list[tuple[float, float]], x: float) -> float:
    """Piecewise-linear interpolation/extrapolation in RAW bytes.

    points are (raw_bytes, y) pairs.  Above b_max the slope of the last
    segment (if > 0) is used to extrapolate; below b_min the first segment's
    non-negative slope is extrapolated from an alpha intercept clamped >= 0.
    """
    if not points or x <= 0.0:
        return 0.0
    pts = sorted(points)
    if len(pts) == 1:
        return max(0.0, pts[0][1])
    if x <= pts[0][0]:
        (b0, y0), (b1, y1) = pts[0], pts[1]
        slope = max(0.0, (y1 - y0) / (b1 - b0)) if b1 > b0 else 0.0
        alpha = max(0.0, y0 - slope * b0)
        return max(0.0, alpha + slope * x)
    if x >= pts[-1][0]:
        (b0, y0), (b1, y1) = pts[-2], pts[-1]
        slope = max(0.0, (y1 - y0) / (b1 - b0)) if b1 > b0 else 0.0
        return max(0.0, y1 + slope * (x - b1))
    for i in range(len(pts) - 1):
        (b0, y0), (b1, y1) = pts[i], pts[i + 1]
        if b0 <= x <= b1:
            if b1 == b0:
                return max(0.0, y0)
            return max(0.0, y0 + (y1 - y0) * (x - b0) / (b1 - b0))
    return max(0.0, pts[-1][1])


def _interp_log2_clamp(points: list[tuple[float, float]], x: float) -> float:
    """Piecewise-linear interpolation in log2(raw bytes), clamped at bounds.

    Used only for dimensionless ratio/imbalance curves: no extrapolation.
    """
    if not points or x <= 0.0:
        return 0.0
    pts = sorted(points)
    if len(pts) == 1:
        return max(0.0, pts[0][1])
    lx = log2(x)
    lb = [(log2(max(1.0, b)), y) for b, y in pts]
    if lx <= lb[0][0]:
        return max(0.0, lb[0][1])
    if lx >= lb[-1][0]:
        return max(0.0, lb[-1][1])
    for i in range(len(lb) - 1):
        (x0, y0), (x1, y1) = lb[i], lb[i + 1]
        if x0 <= lx <= x1:
            if x1 == x0:
                return max(0.0, y0)
            return max(0.0, y0 + (y1 - y0) * (lx - x0) / (x1 - x0))
    return max(0.0, lb[-1][1])


class BasisInterpolator:
    """Layer 1: query hardware/plugin basis tables by byte count."""

    def __init__(self, basis: dict):
        self.basis = basis or {}
        self._tables: dict[str, dict[tuple[str, str], list]] = {
            "intra": {}, "inter": {}, "native_world": {}}
        for scope, rows in (("intra", self.basis.get("intra", [])),
                            ("inter", self.basis.get("inter", [])),
                            ("native_world", self.basis.get("native_world", []))):
            for r in rows or []:
                nb = r.get("per_rank_input_bytes") or r.get("count") or 1
                key = (r.get("name", ""), r.get("dtype", "bf16"))
                self._tables[scope].setdefault(key, []).append(
                    (float(max(1, int(nb))), float(r.get("t_ms", 0.0))))
        self._codec: dict[str, dict[str, list]] = {}
        for r in self.basis.get("codec", []) or []:
            dt = r.get("dtype", "bf16")
            nb = float(max(1, int(r.get("raw_bytes", 1) or 1)))
            cd = self._codec.setdefault(dt, {k: [] for k in
                                             ("t_enc_ms", "t_dec_ms", "ratio", "imbalance")})
            for k in cd:
                cd[k].append((nb, float(r.get(k, 1.0))))
        hbm = self.basis.get("hbm_d2d_gbps") or {}
        self.gbps = float(hbm.get("gbps", 0.0) or 0.0)
        self.delta_lmax = _safe(self.basis.get("delta_lmax_ms", 0.22))
        self.delta_meta = _safe(self.basis.get("delta_meta_ms", 1.06))
        self.local_ranks = self._scope_ranks("intra")
        self.n_nodes = self._scope_ranks("inter")

    def _scope_ranks(self, scope: str) -> int:
        rows = self.basis.get(scope, []) or []
        ranks = [int(r.get("comm_ranks", 0)) for r in rows if r.get("comm_ranks")]
        return max(ranks) if ranks else 1

    def hbm_ms(self, nbytes: float) -> float:
        return max(0.0, float(nbytes)) / (self.gbps * 1e6) if self.gbps > 0 else 0.0

    def _lookup(self, scope: str, name: str, dtype: str, nbytes: float) -> float:
        tbl = self._tables[scope]
        for nm in _FALLBACK.get(name, (name,)):
            for dt in (dtype, "bf16", "fp32"):
                if (nm, dt) in tbl:
                    return _interp_linear_bytes(tbl[(nm, dt)], nbytes)
            for (nm2, _), pts in tbl.items():
                if nm2 == nm:
                    return _interp_linear_bytes(pts, nbytes)
        for pts in tbl.values():
            return _interp_linear_bytes(pts, nbytes)
        return 0.0

    def _p2p_factor(self, nbytes: float, dtype: str) -> float:
        for scope in ("intra", "inter"):
            tbl = self._tables[scope]
            for a, b in (("ag_p2p", "ag_ring"), ("rs_p2p", "rs_ring")):
                for dt in (dtype, "bf16", "fp32"):
                    if (a, dt) in tbl and (b, dt) in tbl:
                        t_p = _interp_linear_bytes(tbl[(a, dt)], nbytes)
                        t_r = _interp_linear_bytes(tbl[(b, dt)], nbytes)
                        if t_r > 1e-9:
                            return min(5.0, max(0.2, t_p / t_r))
        return 1.0

    def comm_ms(self, scope: str, name: str, nbytes: float, dtype: str,
                transport: str | None = None) -> float:
        nbytes = max(1.0, float(nbytes))
        if scope == "local":
            return 0.0
        p2p = transport in ("framed_p2p", "explicit_p2p")
        if p2p and name.endswith("_ring"):
            name = name[:-5] + "_p2p"
        if scope == "world":
            # Fix A: flat framed/explicit P2P legs fan out to every local rank
            # on each peer node; cross-node traffic is local_ranks times the
            # hierarchical path (C++ frame exchange uses per-rank pairs).
            lr = max(1, self.local_ranks)
            if p2p and name.startswith("ag") and self.n_nodes > 1:
                return _safe(max(
                    self._lookup("inter", "ag_p2p", dtype, lr * nbytes),
                    self._lookup("intra", "ag_p2p", dtype, nbytes)))
            if p2p and name.startswith("rs"):
                t_intra = self._lookup("intra", "rs_p2p", dtype, nbytes)
                t_inter = (self._lookup("inter", "rs_p2p", dtype, lr * nbytes)
                           if self.n_nodes > 1 else 0.0)
                if t_intra > 0.0 or t_inter > 0.0:
                    return _safe(max(t_intra, t_inter))
            base = ("ag" if name.startswith("ag") else
                    "rs" if name.startswith("rs") else
                    "ar_ring" if name.startswith("ar_ring") else
                    "ar_tree" if name.startswith("ar_tree") else "a2a")
            t = self._lookup("native_world", base, dtype, nbytes)
            if p2p:
                t *= self._p2p_factor(nbytes, dtype)
            return _safe(t)
        return _safe(self._lookup("intra" if scope == "intra" else "inter",
                                  name, dtype, nbytes))

    def codec_lookup(self, dtype: str, raw_bytes: float) -> dict:
        cd = self._codec.get(dtype) or next(iter(self._codec.values()), None)
        if not cd:
            return {"t_enc_ms": 0.0, "t_dec_ms": 0.0, "ratio": 1.0, "imbalance": 1.0}
        x = max(1.0, float(raw_bytes))
        return {
            "t_enc_ms": _safe(_interp_linear_bytes(cd["t_enc_ms"], x)),
            "t_dec_ms": _safe(_interp_linear_bytes(cd["t_dec_ms"], x)),
            "ratio": max(1e-6, _interp_log2_clamp(cd["ratio"], x)),
            "imbalance": max(1.0, _interp_log2_clamp(cd["imbalance"], x)),
        }


def _simulate_steps(steps: list[dict], rho: dict[str, tuple[float, float]]) -> dict:
    """Layer 3: event-driven dual-track simulation with rho contention."""
    n = len(steps)
    if n == 0:
        return {"makespan": 0.0, "codec_ms": 0.0, "comm_ms": 0.0, "sync_ms": 0.0}
    # Precompute dependency indegrees / successor lists so each DAG node is
    # visited once instead of rescanning pending lists (identical scheduling:
    # ready sets are consumed in ascending slice-step index order).
    succ: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for i, st in enumerate(steps):
        for d in st["deps"]:
            succ[d].append(i)
            indeg[i] += 1
    ready: dict[str, list[int]] = {"codec": [], "comm": []}
    for i, st in enumerate(steps):
        if indeg[i] == 0:
            ready[st["track"]].append(i)
    # Index order is already ascending from the enumeration above.
    done = [False] * n
    cur: dict[str, int | None] = {"codec": None, "comm": None}
    rem = {"codec": 0.0, "comm": 0.0}
    busy = {"codec": 0.0, "comm": 0.0}
    t = 0.0

    def start_next(tr: str) -> bool:
        rq = ready[tr]
        if not rq:
            cur[tr] = None
            rem[tr] = 0.0
            return False
        idx = rq.pop(0)
        cur[tr] = idx
        rem[tr] = steps[idx]["dur_ms"]
        return True

    for tr in ("codec", "comm"):
        start_next(tr)
    while True:
        changed = True
        while changed:
            changed = False
            for tr in ("codec", "comm"):
                if cur[tr] is not None and rem[tr] <= 1e-12:
                    finished = cur[tr]
                    done[finished] = True
                    cur[tr] = None
                    changed = True
                    for nx in succ[finished]:
                        indeg[nx] -= 1
                        if indeg[nx] == 0:
                            rq = ready[steps[nx]["track"]]
                            # Insert in ascending index order (almost always append).
                            if not rq or rq[-1] < nx:
                                rq.append(nx)
                            else:
                                pos = len(rq)
                                while pos > 0 and rq[pos - 1] > nx:
                                    pos -= 1
                                rq.insert(pos, nx)
            for tr in ("codec", "comm"):
                if cur[tr] is None and ready[tr] and start_next(tr):
                    changed = True
        c_busy, m_busy = cur["codec"] is not None, cur["comm"] is not None
        if not c_busy and not m_busy:
            break
        r_c, r_m = 1.0, 1.0
        if (c_busy and m_busy
                and steps[cur["comm"]]["kind"] == "comm"):
            scope = steps[cur["comm"]]["scope"]
            r_c, r_m = rho.get(scope, rho["inter"])
            r_c = r_c if r_c > 0 else 1.0
            r_m = r_m if r_m > 0 else 1.0
        dt_c = rem["codec"] / r_c if c_busy else float("inf")
        dt_m = rem["comm"] / r_m if m_busy else float("inf")
        dt = min(dt_c, dt_m)
        if not isfinite(dt):
            break
        t += dt
        if c_busy:
            rem["codec"] = max(0.0, rem["codec"] - r_c * dt)
            busy["codec"] += dt
        if m_busy:
            rem["comm"] = max(0.0, rem["comm"] - r_m * dt)
            busy["comm"] += dt
    return {"makespan": t, "codec_ms": busy["codec"], "comm_ms": busy["comm"],
            "sync_ms": sum(s["dur_ms"] for s in steps if s["kind"] == "sync")}


class DAGSimulator:
    """Layer 4: public facade for candidate simulation and ranking."""

    def __init__(self, basis: dict, hw_meta: dict | None = None):
        self.basis = basis or {}
        self.hw_meta = hw_meta or {}
        self.interp = BasisInterpolator(self.basis)
        self.delta_lmax = self.interp.delta_lmax
        self.delta_meta = self.interp.delta_meta
        ri = self.basis.get("rho_intra") or {}
        re = self.basis.get("rho_inter") or {}
        self.rho = {
            "intra": (float(ri.get("rho_codec", 1.0)), float(ri.get("rho_comm", 1.0))),
            "inter": (float(re.get("rho_codec", 1.0)), float(re.get("rho_comm", 1.0))),
            "world": (float(re.get("rho_codec", 1.0)), float(re.get("rho_comm", 1.0))),
        }
        self.local_ranks = self._max_ranks("intra", 1)
        self.n_nodes = self._max_ranks("inter", 1)
        self.n_ranks = self._max_ranks("native_world", self.local_ranks * self.n_nodes)

    def _max_ranks(self, scope: str, default: int) -> int:
        rows = self.basis.get(scope, []) or []
        ranks = [int(r.get("comm_ranks", 0)) for r in rows if r.get("comm_ranks")]
        return max(ranks) if ranks else default

    def _meta_sync_ms(self, scope: str) -> float:
        """Metadata-exchange host sync cost aligned with C++ comm scope."""
        if scope == "world":
            return self.delta_meta
        lr = max(1, self.local_ranks)
        nn = max(1, self.n_nodes)
        nr = max(1, self.n_ranks)
        comm_ranks = lr if scope == "intra" else nn if scope == "inter" else nr
        return max(self.delta_lmax,
                   self.delta_meta * (comm_ranks / float(nr)))

    def _build_steps(self, cand: Any, per_rank_bytes: int, dtype: str) -> tuple[list[dict], bool]:
        """Layer 2: expand candidate into per-slice DAG steps."""
        op = _g(cand, "op", "ag")
        mode = _g(cand, "mode", "native")
        depth = max(1, int(_g(cand, "depth", 1) or 1))
        ring_slots = max(1, int(_g(cand, "ring_slots", 1) or 1))
        slice_bytes = int(_g(cand, "slice_bytes", 0) or 0) or ceil(per_rank_bytes / depth)
        breaker = float(_g(cand, "breaker", 0.98) or 0.98)
        inter_comp = _g(cand, "inter_comp", "none") != "none"
        intra_comp = _g(cand, "intra_comp", "none") != "none"
        inter_rtp = _g(cand, "inter_transport", "auto") or "auto"
        intra_rtp = _g(cand, "intra_transport", "auto") or "auto"
        inter_tp = "framed_p2p" if inter_rtp == "framed_p2p" else "lmax_pad_ring"
        intra_tp = "framed_p2p" if intra_rtp == "framed_p2p" else "lmax_pad_ring"
        inter_algo = _g(cand, "inter_algo", "auto") or "auto"
        schedule_id = _g(cand, "schedule_id", None)
        lr, nn, nr = self.local_ranks, self.n_nodes, self.n_ranks
        ag_n = lambda tp: "ag_p2p" if tp == "framed_p2p" else "ag_ring"
        rs_n = lambda tp: "rs_p2p" if tp == "framed_p2p" else "rs_ring"

        def raw_name(kind: str, rtp: str) -> str:
            return kind + ("_p2p" if rtp == "explicit_p2p" else "_ring")

        def ar_name(rtp: str) -> str:
            if rtp in ("ring", "tree"):
                return "ar_" + rtp
            return "ar_tree" if inter_algo == "tree" else "ar_ring"

        ar_n = ar_name(inter_rtp)

        def meta_sync_ms(scope: str) -> float:
            # C++ metadata host-sync cost aligned with the comm scope:
            # world = full metadata sync; inter/intra scale by comm rank share.
            if scope == "world":
                return self.delta_meta
            if scope == "inter":
                return max(self.delta_lmax,
                           self.delta_meta * (nn / float(max(1, nr))))
            if scope == "intra":
                return max(self.delta_lmax,
                           self.delta_meta * (lr / float(max(1, nr))))
            return self.delta_meta

        steps: list[dict] = []
        last_of_slice: dict[int, int] = {}
        last_sync_of_slice: dict[int, int] = {}
        breaker_hit = False

        def add(s: int, track: str, scope: str, kind: str, dur: float,
                deps: list[int]) -> int:
            idx = len(steps)
            steps.append({"slice": s, "track": track, "scope": scope, "kind": kind,
                          "dur_ms": _safe(dur), "deps": list(deps)})
            if kind == "sync":
                last_sync_of_slice[s] = idx
            return idx

        def codec_plan(raw_bytes: float, tp: str) -> tuple[dict, float, bool]:
            c = self.interp.codec_lookup(dtype, raw_bytes)
            ratio, imb = c["ratio"], c["imbalance"]
            if tp == "framed_p2p":
                hit = ratio <= 1.0
                comp = raw_bytes / ratio
            else:
                pad = imb / ratio
                hit = ratio <= 1.0 or pad >= breaker
                comp = raw_bytes * pad if not hit else raw_bytes
            return c, (raw_bytes if hit else max(1.0, comp)), hit

        def dec_dur(raw_bytes: float, out_bytes: float, reduce_k: int = 0) -> float:
            # Lookup key is always the UNCOMPRESSED byte count.
            c = self.interp.codec_lookup(dtype, raw_bytes)
            dur = c["t_dec_ms"] + self.interp.hbm_ms(2.0 * out_bytes)
            if reduce_k:
                dur += self.interp.hbm_ms((reduce_k + 1) * out_bytes)
            return dur

        def raw_plugin_comm(s: int, deps: list[int], scope: str, name: str,
                            raw_bytes: float, out_bytes: float, reduce_k: int = 0) -> int:
            # Raw plugin pipeline (not zero-copy native ring/p2p):
            # RS: Pack (read+write raw) -> framing metadata sync ->
            #     a2a -> LocalReduce/Unpack.
            # AG: lightweight raw explicit_p2p path; only one read/write HBM
            #     pass (no separate pack/sync/LocalReduce overhead).
            if name.startswith("rs"):
                pack = add(s, "codec", "local", "pack",
                           self.interp.hbm_ms(2.0 * float(raw_bytes)), deps)
                sync = add(s, "comm", scope, "sync", meta_sync_ms(scope), [pack])
                if scope == "world":
                    lr_w = max(1, self.local_ranks)
                    comm_dur = max(
                        self.interp.comm_ms("intra", "a2a", raw_bytes, dtype, "explicit_p2p"),
                        self.interp.comm_ms("inter", "a2a", lr_w * raw_bytes, dtype, "explicit_p2p")
                        if self.n_nodes > 1 else 0.0)
                else:
                    comm_dur = self.interp.comm_ms(scope, "a2a", raw_bytes, dtype, "explicit_p2p")
                idx = add(s, "comm", scope, "comm", comm_dur, [sync])
                # LocalReduce/Unpack: (reduce_k + 1) reduction passes plus one
                # read+write unpack pass over out_bytes.
                hbm = self.interp.hbm_ms((max(0, reduce_k) + 3) * float(out_bytes))
                return add(s, "codec", "local", "hbm", hbm, [idx])
            hbm = add(s, "codec", "local", "hbm",
                      self.interp.hbm_ms(1.0 * float(raw_bytes)), deps)
            idx = add(s, "comm", scope, "comm",
                      self.interp.comm_ms(scope, name, raw_bytes, dtype, "explicit_p2p"),
                      [hbm])
            return idx

        def add_leg(s: int, deps: list[int], raw_bytes: float, out_bytes: float,
                    scope: str, name: str, tp: str, compressed: bool,
                    reduce_k: int = 0, encoded_mult: float = 1.0,
                    sync_dur: float | None = None,
                    expand_bytes: float = 0.0) -> tuple[int, bool]:
            if not compressed:
                if tp == "explicit_p2p":
                    idx = raw_plugin_comm(s, deps, scope, name, raw_bytes,
                                          out_bytes, reduce_k)
                    return idx, False
                idx = add(s, "comm", scope, "comm",
                          self.interp.comm_ms(scope, name, raw_bytes, dtype, tp), deps)
                return idx, False
            c, comp, hit = codec_plan(raw_bytes, tp)
            enc = add(s, "codec", "local", "enc",
                      c["t_enc_ms"] + self.interp.hbm_ms(2.0 * raw_bytes), deps)
            if sync_dur is None:
                # Fix B: A2A and compressed RS run through
                # cocclPreparePipelineFrameExchange; framed AG also syncs its
                # metadata on the stage comm scope.  lmax_pad_ring AG legs pass
                # their exact readAgOutputMetadata/globalLmaxPayload cost in.
                if tp == "framed_p2p" or name.startswith(("rs", "a2a")):
                    sync_dur = meta_sync_ms(scope)
                else:
                    sync_dur = self.delta_lmax
            sync = add(s, "comm", scope, "sync", sync_dur, [enc])
            # Compressed RS cannot use the hardware ReduceScatter primitive;
            # it is transported as an all-to-all over compressed bytes.
            comm_name = "a2a" if name.startswith("rs") else name
            comm = add(s, "comm", scope, "comm",
                       self.interp.comm_ms(scope, comm_name, comp, dtype, tp), [sync])
            if hit:
                return comm, True
            dec_ms = dec_dur(raw_bytes * encoded_mult, out_bytes, reduce_k)
            if expand_bytes > 0.0:
                # cocclLaunchExpandFrames read+write pass before decompress.
                dec_ms += self.interp.hbm_ms(2.0 * float(expand_bytes))
            dec = add(s, "codec", "local", "dec", dec_ms, [comm])
            return dec, False

        for s in range(depth):
            deps = [last_of_slice[s - ring_slots]] if s >= ring_slots else []
            # Fix D: hipStreamSynchronize in the metadata host sync blocks the
            # CPU launch thread, so slice s cannot launch until slice s-1's
            # last host sync completes.  AG twoshot framed_p2p with >=2 ring
            # slots keeps its pure lookahead (slot s - ring_slots) behavior.
            if s >= 1:
                ag_framed_lookahead = (
                    op == "ag" and mode == "twoshot"
                    and inter_tp == "framed_p2p" and ring_slots >= 2)
                prev_sync = last_sync_of_slice.get(s - 1)
                if not ag_framed_lookahead and prev_sync is not None:
                    deps.append(prev_sync)
            last: int | None = None
            if schedule_id is not None and mode not in ("native", "oneshot", "twoshot"):
                last, _ = add_leg(s, deps, slice_bytes, slice_bytes, "world", "ag",
                                  "lmax_pad_ring", False)
            elif op == "ag":
                if mode == "native":
                    last, _ = add_leg(s, deps, slice_bytes, slice_bytes, "world", "ag",
                                      "lmax_pad_ring", False)
                elif mode == "oneshot":
                    if not inter_comp:
                        last, h = add_leg(
                            s, deps, slice_bytes, nr * slice_bytes, "world",
                            raw_name("ag", inter_rtp), inter_rtp, False,
                            encoded_mult=nr)
                    elif inter_tp == "lmax_pad_ring":
                        last, h = add_leg(
                            s, deps, slice_bytes, nr * slice_bytes, "world", "ag",
                            inter_tp, inter_comp, encoded_mult=nr,
                            sync_dur=self.delta_meta,
                            expand_bytes=nr * slice_bytes)
                    else:
                        last, h = add_leg(
                            s, deps, slice_bytes, nr * slice_bytes, "world", "ag",
                            inter_tp, inter_comp, encoded_mult=nr)
                    breaker_hit |= h
                else:  # twoshot
                    if inter_comp:
                        c1, comp1, h1 = codec_plan(slice_bytes, inter_tp)
                        enc = add(s, "codec", "local", "enc",
                                  c1["t_enc_ms"] + self.interp.hbm_ms(2.0 * slice_bytes), deps)
                        if inter_tp == "framed_p2p":
                            # One metadata exchange in the inter subdomain only.
                            leg1_sync = meta_sync_ms("inter")
                        else:
                            # readAgOutputMetadata + globalLmaxPayload.
                            leg1_sync = meta_sync_ms("inter") + self.delta_lmax
                        sync = add(s, "comm", "inter", "sync", leg1_sync, [enc])
                        last = add(s, "comm", "inter", "comm",
                                   self.interp.comm_ms("inter", ag_n(inter_tp), comp1, dtype, inter_tp),
                                   [sync])
                        breaker_hit |= h1
                    else:
                        comp1, h1 = float(slice_bytes), False
                        # Raw explicit_p2p/ring inter AllGather: no codec.
                        if inter_rtp == "explicit_p2p":
                            last = raw_plugin_comm(s, deps, "inter",
                                                   raw_name("ag", inter_rtp),
                                                   slice_bytes, slice_bytes)
                        else:
                            last = add(s, "comm", "inter", "comm",
                                       self.interp.comm_ms("inter",
                                                           raw_name("ag", inter_rtp),
                                                           slice_bytes, dtype, inter_rtp),
                                       deps)
                    leg1_comp = inter_comp and not h1
                    raw2 = nn * slice_bytes
                    if leg1_comp and intra_comp:
                        # both_comp: Leg 2 reuses wireSlotBytes (no second sync),
                        # but final decompress runs ExpandFrames over nr*slice.
                        last = add(s, "comm", "intra", "comm",
                                   self.interp.comm_ms("intra", ag_n(intra_tp), nn * comp1, dtype, intra_tp),
                                   [last])
                        dec_ms = dec_dur(nr * slice_bytes, nr * slice_bytes)
                        if inter_tp == "lmax_pad_ring":
                            dec_ms += self.interp.hbm_ms(2.0 * nr * slice_bytes)
                        last = add(s, "codec", "local", "dec", dec_ms, [last])
                    elif leg1_comp and not intra_comp:
                        # mixed: MidDec runs ExpandFrames over nn*slice before
                        # the raw intra AllGather.
                        dec_ms = dec_dur(raw2, raw2)
                        if inter_tp == "lmax_pad_ring":
                            dec_ms += self.interp.hbm_ms(2.0 * raw2)
                        last = add(s, "codec", "local", "dec", dec_ms, [last])
                        if intra_rtp == "explicit_p2p":
                            last = raw_plugin_comm(s, [last], "intra",
                                                   raw_name("ag", intra_rtp),
                                                   raw2, raw2)
                        else:
                            last = add(s, "comm", "intra", "comm",
                                       self.interp.comm_ms("intra", raw_name("ag", intra_rtp),
                                                           raw2, dtype, intra_rtp),
                                       [last])
                        # Mixed compression: MidDec only unpacked nn*slice; the final
                        # [localRanks, nNodes] -> [worldRank] layout permute still
                        # needs one nr*slice read+write HBM pass.
                        last = add(s, "codec", "local", "perm",
                                   self.interp.hbm_ms(2.0 * nr * slice_bytes), [last])
                    elif not leg1_comp and intra_comp:
                        c2, comp2, h2 = codec_plan(raw2, intra_tp)
                        enc2 = add(s, "codec", "local", "enc",
                                   c2["t_enc_ms"] + self.interp.hbm_ms(2.0 * raw2), [last])
                        if intra_tp == "framed_p2p":
                            sync2_ms = meta_sync_ms("intra")
                        else:
                            sync2_ms = meta_sync_ms("intra") + self.delta_lmax
                        sync2 = add(s, "comm", "intra", "sync", sync2_ms, [enc2])
                        last = add(s, "comm", "intra", "comm",
                                   self.interp.comm_ms("intra", ag_n(intra_tp), comp2, dtype, intra_tp),
                                   [sync2])
                        if not h2:
                            dec_ms = dec_dur(nr * slice_bytes, nr * slice_bytes)
                            if intra_tp == "lmax_pad_ring":
                                dec_ms += self.interp.hbm_ms(2.0 * nr * slice_bytes)
                            last = add(s, "codec", "local", "dec", dec_ms, [last])
                        # Final [localRanks, nNodes] -> [worldRank] layout permute.
                        last = add(s, "codec", "local", "perm",
                                   self.interp.hbm_ms(2.0 * nr * slice_bytes), [last])
                        breaker_hit |= h2
                    else:
                        if intra_rtp == "explicit_p2p":
                            last = raw_plugin_comm(s, [last], "intra",
                                                   raw_name("ag", intra_rtp),
                                                   raw2, raw2)
                        else:
                            last = add(s, "comm", "intra", "comm",
                                       self.interp.comm_ms("intra", raw_name("ag", intra_rtp),
                                                           raw2, dtype, intra_rtp),
                                       [last])
            elif op == "rs":
                if mode == "native":
                    last, _ = add_leg(s, deps, slice_bytes, slice_bytes / nr, "world", "rs",
                                      "lmax_pad_ring", False)
                elif mode == "oneshot":
                    if inter_comp:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes / nr, "world", "rs",
                                          inter_tp, inter_comp, reduce_k=nr)
                    else:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes / nr, "world",
                                          raw_name("rs", inter_rtp), inter_rtp, False,
                                          reduce_k=nr)
                    breaker_hit |= h
                else:  # twoshot
                    if intra_comp:
                        nm_i, tp_i = rs_n(intra_tp), intra_tp
                    else:
                        nm_i, tp_i = raw_name("rs", intra_rtp), intra_rtp
                    if inter_comp:
                        nm_o, tp_o = rs_n(inter_tp), inter_tp
                    else:
                        nm_o, tp_o = raw_name("rs", inter_rtp), inter_rtp
                    last, h1 = add_leg(s, deps, slice_bytes, slice_bytes / lr, "intra",
                                       nm_i, tp_i, intra_comp, reduce_k=lr)
                    last, h2 = add_leg(s, [last], slice_bytes / lr, slice_bytes / nr, "inter",
                                       nm_o, tp_o, inter_comp, reduce_k=nn)
                    breaker_hit |= h1 or h2
            elif op == "ar":
                if mode == "native":
                    last, _ = add_leg(s, deps, slice_bytes, slice_bytes, "world", ar_n,
                                      "lmax_pad_ring", False)
                elif mode == "oneshot":
                    # 1-leg world-flattened framed_p2p AllGather of compressed
                    # slices + DecompressReduce(nr * slice_bytes), matching
                    # coccl_allreduce.cc::runOneShot (not 2-leg RS+AG).
                    if inter_comp:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes, "world",
                                          "ag", "framed_p2p", inter_comp, reduce_k=nr,
                                          encoded_mult=nr)
                    else:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes, "world",
                                          raw_name("ag", inter_rtp), inter_rtp, False,
                                          reduce_k=nr, encoded_mult=nr)
                    breaker_hit |= h
                else:  # twoshot: intra RS -> inter AR -> intra AG
                    # Orthogonal legs: intra_transport drives both intra legs
                    # (Leg 1 intra RS, Leg 3 intra AG); inter_transport drives
                    # the inter leg.
                    if intra_comp:
                        nm_i_rs, tp_i = rs_n(intra_tp), intra_tp
                        nm_i_ag = ag_n(intra_tp)
                    else:
                        nm_i_rs, tp_i = raw_name("rs", intra_rtp), intra_rtp
                        nm_i_ag = raw_name("ag", intra_rtp)
                    last, h1 = add_leg(s, deps, slice_bytes, slice_bytes / lr, "intra",
                                       nm_i_rs, tp_i, intra_comp, reduce_k=lr)
                    if inter_comp:
                        last, h2a = add_leg(s, [last], slice_bytes / lr, slice_bytes / nr,
                                            "inter", rs_n(inter_tp), inter_tp, True,
                                            reduce_k=nn)
                        last, h2b = add_leg(s, [last], slice_bytes / nr, slice_bytes / lr,
                                            "inter", ag_n(inter_tp), inter_tp, True,
                                            encoded_mult=nn)
                        h2 = h2a or h2b
                    else:
                        last, h2 = add_leg(s, [last], slice_bytes / lr, slice_bytes / lr,
                                           "inter", ar_name(inter_rtp), "lmax_pad_ring", False)
                    last, h3 = add_leg(s, [last], slice_bytes / lr, slice_bytes, "intra",
                                       nm_i_ag, tp_i, intra_comp, encoded_mult=lr)
                    breaker_hit |= h1 or h2 or h3
            else:  # a2a
                if mode == "native":
                    last, _ = add_leg(s, deps, slice_bytes, slice_bytes, "world", "a2a",
                                      "lmax_pad_ring", False)
                else:
                    if inter_comp:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes, "world", "a2a",
                                          inter_tp, inter_comp)
                    else:
                        last, h = add_leg(s, deps, slice_bytes, slice_bytes, "world",
                                          "a2a", inter_rtp, False)
                    breaker_hit |= h
            last_of_slice[s] = last if last is not None else add(
                s, "comm", "world", "comm", 0.0, deps)
        return steps, breaker_hit

    def simulate(self, candidate: Any, per_rank_bytes: int,
                 dtype: str = "bf16") -> dict:
        steps, breaker_hit = self._build_steps(candidate, int(per_rank_bytes), dtype)
        res = _simulate_steps(steps, self.rho)
        total = sum(s["dur_ms"] for s in steps)
        pred = _safe(res["makespan"])
        return {
            "pred_ms": pred,
            "codec_ms": _safe(res["codec_ms"]),
            "comm_ms": _safe(res["comm_ms"]),
            "sync_ms": _safe(res["sync_ms"]),
            "overlap_saved_ms": max(0.0, total - pred),
            "breaker_hit": bool(breaker_hit),
            "plan_id": _g(candidate, "id", ""),
        }

    def rank_candidates(self, candidates: list[Any], per_rank_bytes: int,
                        dtype: str = "bf16") -> list[dict]:
        out = [self.simulate(c, per_rank_bytes, dtype) for c in candidates]
        out.sort(key=lambda r: r["pred_ms"])
        return out
