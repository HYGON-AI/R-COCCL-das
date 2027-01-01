"""Candidate plan generation for M5.1-A1 (zero third-party deps).

Generates probe --mode batch JSON plans per primitive (ag/rs/ar/a2a), size tier,
and topology. FW-4 hook: < 1 MiB delegates to optional SmallMessageScheduleProvider.

Orthogonal 5-axis decoupling: each leg carries independent
(comp, transport) where comp is always "none" or the compressor name (never
"raw").  Only CandidatePlan.to_probe_dict() translates uncompressed
explicit_p2p legs into the probe wire protocol ("raw" passthrough over
libraw.so) and uncompressed ring/tree legs into inter/intra_algo.
"""
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import re
from dataclasses import dataclass
from math import ceil
from typing import Optional

MIB = 1 << 20
DEPTHS_124 = (1, 2, 4)
DEPTHS_12 = (1, 2)


@dataclass
class CandidatePlan:
    id: str
    op: str
    dtype: str
    bytes: int
    mode: str
    inter_comp: str = "none"
    intra_comp: str = "none"
    inter_algo: str = "auto"
    intra_algo: str = "auto"
    inter_transport: str = "auto"
    intra_transport: str = "auto"
    inter_raw_p2p: int = 0
    intra_raw_p2p: int = 0
    depth: int = 1
    ring_slots: int = 1
    slice_bytes: int = 0
    breaker: float = 0.98
    schedule_id: Optional[str] = None
    schedule_est_ms: Optional[float] = None
    est_vram_bytes: int = 0
    tags: tuple = ()

    def to_probe_dict(self, verify: int = 0) -> dict:
        ic, ia, it, ir = _translate_leg(
            self.inter_comp, self.inter_algo, self.inter_transport)
        iac, iaa, iat, iar = _translate_leg(
            self.intra_comp, self.intra_algo, self.intra_transport)
        return {
            "id": self.id,
            "op": self.op,
            "dtype": self.dtype,
            "bytes": self.bytes,
            "mode": self.mode,
            "inter_comp": ic,
            "intra_comp": iac,
            "inter_algo": ia,
            "intra_algo": iaa,
            "inter_transport": it,
            "intra_transport": iat,
            "inter_raw_p2p": ir,
            "intra_raw_p2p": iar,
            "depth": self.depth,
            "ring_slots": self.ring_slots,
            "slice_bytes": self.slice_bytes,
            "breaker": self.breaker,
            "verify": verify,
        }


def _translate_leg(comp: str, algo: str, tp: str) -> tuple[str, str, str, int]:
    """Tuner-space leg -> probe wire fields (comp, algo, transport, raw_flag).

    comp == "none" + transport == "explicit_p2p" rides the probe's existing
    raw passthrough channel (libraw.so): comp="raw", transport="auto".
    comp == "none" + transport in {ring, tree} is a native-algorithm leg:
    algo=ring/tree, comp stays "none", transport="auto".
    """
    if comp == "none":
        if tp == "explicit_p2p":
            return "raw", algo if algo != "auto" else "auto", "auto", 1
        if tp in ("ring", "tree"):
            return "none", tp, "auto", 0
        return "none", algo, tp, 0
    return comp, algo, tp, 0


class SmallMessageScheduleProvider:
    """FW-4 extension point: supplies scheduled candidates for < 1 MiB messages."""

    def get_candidates(self, op: str, dtype: str, per_rank_bytes: int,
                       hw_fp=None) -> list[CandidatePlan]:
        return []


def _plan_id(op, dtype, mode, inter_comp, intra_comp, inter_algo, intra_algo,
             inter_tp, intra_tp, depth, ring_slots) -> str:
    return (f"{op}-{dtype}-{mode}-ic{inter_comp}-iac{intra_comp}"
            f"-ia{inter_algo}-iat{intra_algo}-it{inter_tp}-iatp{intra_tp}"
            f"-d{depth}-r{ring_slots}")


def _make_plan(op, dtype, nbytes, mode, inter_comp="none", intra_comp="none",
               inter_algo="auto", intra_algo="auto", inter_transport="auto",
               intra_transport="auto", depth=1, ring_slots=1, breaker=0.98,
               schedule_id=None, schedule_est_ms=None, tags=()) -> CandidatePlan:
    slice_bytes = ceil(nbytes / depth) if depth > 0 else nbytes
    pid = _plan_id(op, dtype, mode, inter_comp, intra_comp, inter_algo,
                   intra_algo, inter_transport, intra_transport, depth, ring_slots)
    if schedule_id:
        pid = f"{pid}-{schedule_id}"
    return CandidatePlan(
        id=pid, op=op, dtype=dtype, bytes=nbytes, mode=mode,
        inter_comp=inter_comp, intra_comp=intra_comp, inter_algo=inter_algo,
        intra_algo=intra_algo, inter_transport=inter_transport,
        intra_transport=intra_transport, depth=depth, ring_slots=ring_slots,
        slice_bytes=slice_bytes, breaker=breaker, schedule_id=schedule_id,
        schedule_est_ms=schedule_est_ms, est_vram_bytes=0, tags=tuple(tags),
    )


def _estimate_vram(plan: CandidatePlan, nodes: int, local_ranks: int) -> int:
    """Per-rank workspace estimate (bytes) for M2.3 slot-decoupled plans.

    Applies to every non-native plan, including uncompressed explicit_p2p
    legs (which still allocate raw send/recv work buffers).
    """
    if plan.mode == "native":
        return 0
    nranks = max(1, nodes * local_ranks)
    slots = max(1, plan.ring_slots)
    if plan.op == "ag":
        # AllGather output expands per-node across eff_ranks; workspace scales
        # with the gathered buffer.
        eff_ranks = max(nodes, local_ranks) if plan.mode == "twoshot" else nranks
        return int(1.35 * plan.slice_bytes * eff_ranks * slots)
    # RS/AR/A2A: input and output are not rank-expanded; only the codec /
    # raw-p2p workspace of the current slice (x ring slots) is resident.
    return int(1.35 * plan.slice_bytes * slots)


def _apply_vram_prune(plan: CandidatePlan, nodes: int, local_ranks: int,
                      max_vram_bytes: int) -> Optional[CandidatePlan]:
    plan.ring_slots = min(2, plan.depth)
    if plan.mode == "native":
        # Native plans allocate no codec workspace: never VRAM-pruned.
        plan.est_vram_bytes = 0
        plan.id = _sync_id_ring_slots(plan.id, plan.ring_slots)
        return plan
    est = _estimate_vram(plan, nodes, local_ranks)
    if est <= max_vram_bytes:
        plan.est_vram_bytes = est
        plan.id = _sync_id_ring_slots(plan.id, plan.ring_slots)
        return plan
    plan.ring_slots = 1
    est = _estimate_vram(plan, nodes, local_ranks)
    if est <= max_vram_bytes:
        plan.est_vram_bytes = est
        plan.id = _sync_id_ring_slots(plan.id, plan.ring_slots)
        return plan
    return None


def _sync_id_ring_slots(plan_id: str, ring_slots: int) -> str:
    """Keep the -r<N> suffix of plan.id consistent with final ring_slots."""
    return re.sub(r"-r\d+(?=-|$)", f"-r{ring_slots}", plan_id, count=1)


def generate_candidates(op: str, dtype: str, per_rank_bytes: int, nodes: int,
                        local_ranks: int, compressor: str = "dietgpu",
                        max_vram_bytes: int = int(2.5 * (1 << 30)),
                        schedule_provider=None, hw_fp=None) -> list[CandidatePlan]:
    """Generate legal candidate plans for one primitive/size/topology."""
    if op not in ("ag", "rs", "ar", "a2a"):
        raise ValueError(f"unsupported op: {op}")
    if dtype not in ("bf16", "fp32"):
        raise ValueError(f"unsupported dtype: {dtype}")

    # FW-4: tiny messages use native + optional schedule provider extension.
    if per_rank_bytes < MIB:
        if op == "ar":
            plans = [
                _make_plan(op, dtype, per_rank_bytes, "native",
                           inter_algo="ring", tags=("small", "native_ring")),
                _make_plan(op, dtype, per_rank_bytes, "native",
                           inter_algo="tree", tags=("small", "native_tree")),
            ]
        else:
            plans = [_make_plan(op, dtype, per_rank_bytes, "native",
                                inter_algo="auto", tags=("small",))]
        provider = schedule_provider
        if provider is not None:
            for cand in provider.get_candidates(op, dtype, per_rank_bytes, hw_fp):
                if cand.schedule_id is None:
                    cand.schedule_id = "provider"
                plans.append(cand)
        return plans

    raw: list[CandidatePlan] = []

    def add(mode, inter_comp="none", intra_comp="none", inter_algo="auto",
            intra_algo="auto", inter_transport="auto", intra_transport="auto",
            depth=1, tags=()):
        raw.append(_make_plan(
            op, dtype, per_rank_bytes, mode, inter_comp=inter_comp,
            intra_comp=intra_comp, inter_algo=inter_algo, intra_algo=intra_algo,
            inter_transport=inter_transport, intra_transport=intra_transport,
            depth=depth, tags=tags))

    two_node = nodes > 1 and local_ranks > 1
    none = "none"

    if op == "ag":
        add("native", inter_algo="auto", tags=("native",))
        add("native", inter_algo="ring", tags=("native", "native_ring"))
        # oneshot: compressed world AG with lmax_pad_ring / framed_p2p.
        for tp in ("lmax_pad_ring", "framed_p2p"):
            for d in DEPTHS_124:
                add("oneshot", inter_comp=compressor, inter_transport=tp,
                    depth=d, tags=("oneshot", "compressed"))
        if two_node:
            ag_legs = ((none, "ring"), (none, "explicit_p2p"),
                       (compressor, "lmax_pad_ring"),
                       (compressor, "framed_p2p"))
            for ic, it in ag_legs:
                for iac, iat in ag_legs:
                    if (ic, it) == (none, "ring") and (iac, iat) == (none, "ring"):
                        continue  # redundant raw-native ring duplicate
                    if (ic != none and iac != none and it != iat):
                        continue  # both-compressed legs must share wire framing
                    for d in DEPTHS_124:
                        add("twoshot", inter_comp=ic, intra_comp=iac,
                            inter_transport=it, intra_transport=iat, depth=d,
                            tags=("twoshot",))
    elif op == "rs":
        add("native", inter_algo="auto", tags=("native",))
        add("native", inter_algo="ring", tags=("native", "native_ring"))
        for d in DEPTHS_124:
            add("oneshot", inter_comp=compressor,
                inter_transport="framed_p2p", depth=d,
                tags=("oneshot", "compressed"))
        for d in DEPTHS_12:
            add("oneshot", inter_comp=none, inter_transport="explicit_p2p",
                depth=d, tags=("oneshot", "explicit_p2p"))
        if two_node:
            rs_legs = ((none, "ring"), (none, "explicit_p2p"),
                       (compressor, "framed_p2p"))
            for ic, it in rs_legs:
                for iac, iat in rs_legs:
                    if (ic, it) == (none, "ring") and (iac, iat) == (none, "ring"):
                        continue  # redundant raw-native ring duplicate
                    for d in DEPTHS_124:
                        add("twoshot", inter_comp=ic, intra_comp=iac,
                            inter_transport=it, intra_transport=iat, depth=d,
                            tags=("twoshot",))
    elif op == "ar":
        add("native", inter_algo="ring", tags=("native",))
        add("native", inter_algo="tree", tags=("native",))
        # oneshot AR = 1-leg world framed_p2p AllGather + DecompressReduce
        # (matches coccl_allreduce.cc::runOneShot).
        for d in DEPTHS_12:
            add("oneshot", inter_comp=compressor,
                inter_transport="framed_p2p", depth=d,
                tags=("oneshot", "compressed"))
        if two_node:
            ar_intra_legs = ((none, "ring"), (none, "explicit_p2p"),
                             (compressor, "lmax_pad_ring"),
                             (compressor, "framed_p2p"))
            ar_inter_legs = ((none, "ring"), (none, "tree"),
                             (compressor, "framed_p2p"))
            for ic, it in ar_inter_legs:
                for iac, iat in ar_intra_legs:
                    if (ic, it) == (none, "ring") and (iac, iat) == (none, "ring"):
                        continue  # redundant raw-native ring duplicate
                    for d in DEPTHS_124:
                        add("twoshot", inter_comp=ic, intra_comp=iac,
                            inter_transport=it, intra_transport=iat, depth=d,
                            tags=("twoshot",))
    elif op == "a2a":
        add("native", tags=("native",))
        for d in DEPTHS_124:
            add("oneshot", inter_comp=compressor,
                inter_transport="framed_p2p", depth=d,
                tags=("oneshot", "compressed"))

    pruned: list[CandidatePlan] = []
    for plan in raw:
        kept = _apply_vram_prune(plan, nodes, local_ranks, max_vram_bytes)
        if kept is not None:
            pruned.append(kept)
    return pruned
