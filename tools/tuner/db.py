#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Local two-layer incremental JSON database for the COCCL tuner.

Layout (default `<repo>/.coccl_tuner_db/` or `$COCCL_TUNER_DB_DIR`):
  hardware_basis/<hw_key>.json                 hardware + transport basis
  plugin_basis/<hw_key>__<plugin_key>.json     plugin + sample basis
  plans/<hw_key>__<plugin_key>.json            reserved for M5 plans (+ env)
  index.json                                   lightweight cumulative index

Everything is pure Python stdlib and written atomically so an interrupted probe
never leaves a half-written basis entry.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

SCHEMA_HW = "coccl.tuner.hardware_basis.v1"
SCHEMA_PLUGIN = "coccl.tuner.plugin_basis.v1"
SCHEMA_PLANS = "coccl.tuner.plans.v1"
SCHEMA_INDEX = "coccl.tuner.index.v1"

STATUS_HIT = "HIT"
STATUS_NEED_PLANS = "NEED_PLANS"
STATUS_NEED_PLUGIN_ONLY = "NEED_PLUGIN_ONLY"
STATUS_NEED_FULL_BASIS = "NEED_FULL_BASIS"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_db_dir() -> Path:
    env = os.environ.get("COCCL_TUNER_DB_DIR")
    return Path(env).expanduser() if env else _repo_root() / ".coccl_tuner_db"


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _strip_section(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "section"}


def _parse_jsonl(jsonl_lines: Iterable[Any]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for raw in jsonl_lines:
        if isinstance(raw, dict):
            entries.append(raw)
            continue
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def _cumulative_index_entry(previous: Dict[str, Any], key: str, now: str) -> Dict[str, Any]:
    out = dict(previous.get(key, {}))
    out["updated_at"] = now
    return out


class TunerDB:
    def __init__(self, db_dir: Optional[str] = None):
        self.root = Path(db_dir).expanduser().resolve() if db_dir else default_db_dir().resolve()
        self.hardware_dir = self.root / "hardware_basis"
        self.plugin_dir = self.root / "plugin_basis"
        self.plans_dir = self.root / "plans"
        self.index_path = self.root / "index.json"
        for d in (self.root, self.hardware_dir, self.plugin_dir, self.plans_dir):
            d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ paths
    def hardware_path(self, hw_key: str) -> Path:
        return self.hardware_dir / f"{hw_key}.json"

    def plugin_path(self, hw_key: str, plugin_key: str) -> Path:
        return self.plugin_dir / f"{hw_key}__{plugin_key}.json"

    def plan_path(self, hw_key: str, plugin_key: str) -> Path:
        return self.plans_dir / f"{hw_key}__{plugin_key}.json"

    # ---------------------------------------------------------------- queries
    def load_hardware_basis(self, hw_key: str) -> Optional[Dict[str, Any]]:
        return _read_json(self.hardware_path(hw_key))

    def load_plugin_basis(self, hw_key: str, plugin_key: str) -> Optional[Dict[str, Any]]:
        return _read_json(self.plugin_path(hw_key, plugin_key))

    def load_plan(self, hw_key: str, plugin_key: str) -> Optional[Dict[str, Any]]:
        return _read_json(self.plan_path(hw_key, plugin_key))

    def save_plans(
        self,
        hw_key: str,
        plugin_key: str,
        plans: Any,
        *,
        schedule_id: Optional[str] = None,
        env: Optional[Dict[str, Any]] = None,
        transport_fp: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return save_plans(self, hw_key, plugin_key, plans, schedule_id=schedule_id,
                          env=env, transport_fp=transport_fp)

    def load_plans(self, hw_key: str, plugin_key: str) -> Optional[Dict[str, Any]]:
        return load_plans(self, hw_key, plugin_key)

    def check_status(self, hw_key: str, plugin_key: str) -> str:
        """Exact incremental status for the (hw_key, plugin_key) tuple.

        HIT             hardware + plugin + M5 plans all present
        NEED_PLANS      full basis present, only plans/<...>.json missing
        NEED_PLUGIN_ONLY hardware basis present; plugin/sample basis missing
        NEED_FULL_BASIS no hardware basis (fresh DB or changed hw/transport)
        """
        has_hw = self.hardware_path(hw_key).is_file()
        has_plugin = has_hw and self.plugin_path(hw_key, plugin_key).is_file()
        has_plans = has_plugin and self.plan_path(hw_key, plugin_key).is_file()
        if has_hw and has_plugin and has_plans:
            return STATUS_HIT
        if has_hw and has_plugin:
            return STATUS_NEED_PLANS
        if has_hw:
            return STATUS_NEED_PLUGIN_ONLY
        return STATUS_NEED_FULL_BASIS

    def status_detail(self, hw_key: str, plugin_key: str) -> Dict[str, Any]:
        status = self.check_status(hw_key, plugin_key)
        return {
            "status": status,
            "basis_hit": status in (STATUS_HIT, STATUS_NEED_PLANS),
            "hardware": self.hardware_path(hw_key).is_file(),
            "plugin": self.plugin_path(hw_key, plugin_key).is_file(),
            "plans": self.plan_path(hw_key, plugin_key).is_file(),
        }

    # ---------------------------------------------------------------- writing
    def _update_index(self, hw_key: str, plugin_key: Optional[str],
                      fp: Dict[str, Any], scope: str, now: str,
                      extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        index = _read_json(self.index_path) or {}
        index.setdefault("schema", SCHEMA_INDEX)
        index.setdefault("hardware_basis", {})
        index.setdefault("plugin_basis", {})
        index.setdefault("plans", {})

        # A plugin-only increment (scope == "plugin") writes only the plugin
        # layer; never overwrite hardware_basis metadata already recorded by
        # an earlier "all"/"hw" run.
        try:
            hw_entry = dict(index["hardware_basis"][hw_key])
            has_hw_entry = True
        except KeyError:
            hw_entry = {}
            has_hw_entry = False
        if not (scope == "plugin" and has_hw_entry):
            hw_entry.setdefault("created_at", now)
            hw_entry.update({"measured_at": now, "scope": scope})
            hw_fp = fp.get("hardware_fp") or {}
            if hw_fp:
                hw_entry["gpu_arch"] = hw_fp.get("gpu_arch")
                hw_entry["nodes"] = hw_fp.get("nodes")
                hw_entry["local_ranks"] = hw_fp.get("local_ranks")
            index["hardware_basis"][hw_key] = hw_entry

        if plugin_key:
            pk = f"{hw_key}__{plugin_key}"
            p_entry = dict(index["plugin_basis"].get(pk, {}))
            p_entry.setdefault("created_at", now)
            p_entry.update({
                "measured_at": now,
                "hw_key": hw_key,
                "plugin_key": plugin_key,
                "scope": scope,
                "compressor": (fp.get("plugin_fp") or {}).get("compressor"),
                "sample_source": (fp.get("sample_fp") or {}).get("source"),
                "sample_path": (fp.get("sample_fp") or {}).get("path"),
                "sample_bytes": (fp.get("sample_fp") or {}).get("file_bytes"),
            })
            if extra:
                p_entry.update(extra)
            index["plugin_basis"][pk] = p_entry

        index["counts"] = {
            "hardware_basis": len(index["hardware_basis"]),
            "plugin_basis": len(index["plugin_basis"]),
            "plans": len(index["plans"]),
        }
        index["updated_at"] = now
        _atomic_write_json(self.index_path, index)
        return index

    def save_basis_from_jsonl(
        self,
        hw_key: str,
        plugin_key: str,
        fp: Dict[str, Any],
        jsonl_lines: Iterable[Any],
        scope: str = "all",
    ) -> Dict[str, Any]:
        """Split probe JSONL by `section` and incrementally write the two layers."""
        entries = _parse_jsonl(jsonl_lines)
        now = _now_iso()

        hbm: Optional[Dict[str, Any]] = None
        intra: List[Dict[str, Any]] = []
        inter: List[Dict[str, Any]] = []
        native_world: List[Dict[str, Any]] = []
        deltas: Dict[str, float] = {}
        codec: List[Dict[str, Any]] = []
        rho_intra: Optional[Dict[str, Any]] = None
        rho_inter: Optional[Dict[str, Any]] = None
        sample_info: Optional[Dict[str, Any]] = None
        run_wall_ms: Optional[float] = None

        for entry in entries:
            section = entry.get("section")
            body = _strip_section(entry)
            if section == "hbm_d2d_gbps":
                hbm = body
            elif section == "intra":
                intra.append(body)
            elif section == "inter":
                inter.append(body)
            elif section == "native_world":
                native_world.append(body)
            elif section == "sync_and_contention":
                name = body.get("name")
                if name in ("delta_lmax_ms", "delta_meta_ms") and "value" in body:
                    deltas[name] = body["value"]
            elif section == "codec":
                codec.append(body)
            elif section == "rho_intra":
                rho_intra = body
            elif section == "rho_inter":
                rho_inter = body
            elif section == "sample_info":
                sample_info = body
            elif section == "run_wall":
                val = body.get("ms")
                if val is not None:
                    run_wall_ms = val

        hw_has_payload = any([
            hbm is not None, intra, inter, native_world, deltas,
        ])
        plugin_has_payload = any([codec, rho_intra is not None, rho_inter is not None])
        written: Dict[str, Any] = {"scope": scope, "hardware_written": False,
                                   "plugin_written": False, "entries": len(entries)}

        if scope in ("all", "hw") and hw_has_payload:
            existing = self.load_hardware_basis(hw_key) or {}
            hw_doc = dict(existing)
            hw_doc.update({
                "schema": SCHEMA_HW,
                "hw_key": hw_key,
                "hardware_fp": fp.get("hardware_fp", hw_doc.get("hardware_fp")),
                "transport_fp": fp.get("transport_fp", hw_doc.get("transport_fp")),
                "measured_at": now,
                "scope": scope,
                "run_wall_ms": run_wall_ms if run_wall_ms is not None else hw_doc.get("run_wall_ms"),
            })
            if hbm is not None:
                hw_doc["hbm_d2d_gbps"] = hbm
            if intra:
                hw_doc["intra"] = intra
            if inter:
                hw_doc["inter"] = inter
            if native_world:
                hw_doc["native_world"] = native_world
            if deltas:
                if "delta_lmax_ms" in deltas:
                    hw_doc["delta_lmax_ms"] = deltas["delta_lmax_ms"]
                if "delta_meta_ms" in deltas:
                    hw_doc["delta_meta_ms"] = deltas["delta_meta_ms"]
                hw_doc["sync_and_contention"] = dict(deltas)
            _atomic_write_json(self.hardware_path(hw_key), hw_doc)
            written["hardware_written"] = True

        if scope in ("all", "plugin") and plugin_has_payload:
            existing = self.load_plugin_basis(hw_key, plugin_key) or {}
            plugin_doc = dict(existing)
            plugin_doc.update({
                "schema": SCHEMA_PLUGIN,
                "hw_key": hw_key,
                "plugin_key": plugin_key,
                "plugin_fp": fp.get("plugin_fp", plugin_doc.get("plugin_fp")),
                "sample_fp": fp.get("sample_fp", plugin_doc.get("sample_fp")),
                "measured_at": now,
                "scope": scope,
                "run_wall_ms": run_wall_ms if run_wall_ms is not None else plugin_doc.get("run_wall_ms"),
            })
            if codec:
                plugin_doc["codec"] = codec
            if rho_intra is not None:
                plugin_doc["rho_intra"] = rho_intra
            if rho_inter is not None:
                plugin_doc["rho_inter"] = rho_inter
            if sample_info is not None:
                plugin_doc["sample_info"] = sample_info
            _atomic_write_json(self.plugin_path(hw_key, plugin_key), plugin_doc)
            written["plugin_written"] = True

        extra = {}
        if run_wall_ms is not None:
            extra["last_run_wall_ms"] = run_wall_ms
        if sample_info is not None:
            extra["sample_source"] = sample_info.get("source")
            extra["sample_path"] = sample_info.get("path")
            extra["sample_bytes"] = sample_info.get("file_bytes")
        index = self._update_index(hw_key, plugin_key, fp, scope, now, extra=extra)
        written["index_counts"] = index.get("counts", {})
        written["written_paths"] = {
            "hardware": str(self.hardware_path(hw_key)) if written["hardware_written"] else None,
            "plugin": str(self.plugin_path(hw_key, plugin_key)) if written["plugin_written"] else None,
        }
        return written

    # ------------------------------------------------------------- merged view
    def load_merged_basis(self, hw_key: str, plugin_key: str) -> Dict[str, Any]:
        """Merge the two increments into one M4 basis dictionary for M5."""
        hw = self.load_hardware_basis(hw_key) or {}
        plugin = self.load_plugin_basis(hw_key, plugin_key) or {}
        status = self.check_status(hw_key, plugin_key)

        hbm = hw.get("hbm_d2d_gbps")
        intra = hw.get("intra", [])
        inter = hw.get("inter", [])
        native_world = hw.get("native_world", [])
        delta_lmax = hw.get("delta_lmax_ms")
        delta_meta = hw.get("delta_meta_ms")
        codec = plugin.get("codec", [])
        rho_intra = plugin.get("rho_intra")
        rho_inter = plugin.get("rho_inter")

        blocks = {
            "hbm_d2d_gbps": {"hbm_d2d_gbps": hbm},
            "intra_inter": {"intra": intra, "inter": inter},
            "native_world": {"native_world": native_world},
            "sync_contention": {
                "delta_lmax_ms": delta_lmax,
                "delta_meta_ms": delta_meta,
                "rho_intra": rho_intra,
                "rho_inter": rho_inter,
            },
            "codec": {"codec": codec},
        }
        checks = {
            "hbm_d2d_gbps": hbm is not None,
            "intra_inter": bool(intra) and bool(inter),
            "native_world": bool(native_world),
            "sync_contention": (
                delta_lmax is not None and delta_meta is not None and
                rho_intra is not None and rho_inter is not None
            ),
            "codec": bool(codec),
        }
        missing = [name for name, ok in checks.items() if not ok]
        return {
            "schema": "coccl.tuner.merged_basis.v1",
            "hw_key": hw_key,
            "plugin_key": plugin_key,
            "status": status,
            "hardware_fp": hw.get("hardware_fp"),
            "transport_fp": hw.get("transport_fp"),
            "plugin_fp": plugin.get("plugin_fp"),
            "sample_fp": plugin.get("sample_fp"),
            "sample_info": plugin.get("sample_info"),
            "hbm_d2d_gbps": hbm,
            "intra": intra,
            "inter": inter,
            "native_world": native_world,
            "delta_lmax_ms": delta_lmax,
            "delta_meta_ms": delta_meta,
            "codec": codec,
            "rho_intra": rho_intra,
            "rho_inter": rho_inter,
            "blocks": blocks,
            "block_present": checks,
            "missing": missing,
            "complete": not missing,
            "measured_at": {
                "hardware": hw.get("measured_at"),
                "plugin": plugin.get("measured_at"),
            },
            "run_wall_ms": {
                "hardware": hw.get("run_wall_ms"),
                "plugin": plugin.get("run_wall_ms"),
            },
        }

    # ------------------------------------------------------------------- index
    def index_summary(self) -> Dict[str, Any]:
        index = _read_json(self.index_path) or {}
        hw_count = len(list(self.hardware_dir.glob("*.json")))
        pl_count = len(list(self.plugin_dir.glob("*.json")))
        plan_count = len(list(self.plans_dir.glob("*.json")))
        return {
            "db_dir": str(self.root),
            "counts": {
                "hardware_basis": hw_count,
                "plugin_basis": pl_count,
                "plans": plan_count,
            },
            "index_counts": index.get("counts", {}),
            "hardware_keys": sorted(p.stem for p in self.hardware_dir.glob("*.json")),
            "plugin_keys": sorted(p.stem for p in self.plugin_dir.glob("*.json")),
            "plans_keys": sorted(p.stem for p in self.plans_dir.glob("*.json")),
            "updated_at": index.get("updated_at"),
        }


def _coerce_db(db: Any) -> TunerDB:
    if isinstance(db, TunerDB):
        return db
    return TunerDB(None if db is None else str(db))


def _env_from_transport_fp(transport_fp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract the RDMA env-var snapshot from transport_fp (FW-7 hook)."""
    if not isinstance(transport_fp, dict):
        return {}
    snap = transport_fp.get("snapshot")
    if isinstance(snap, dict):
        return dict(snap)
    env = transport_fp.get("env")
    if isinstance(env, dict):
        return dict(env)
    return {}


def make_plan_entry(
    hw_key: str,
    plugin_key: str,
    plans: Any = None,
    *,
    schedule_id: Optional[str] = None,
    env: Optional[Dict[str, Any]] = None,
    transport_fp: Optional[Dict[str, Any]] = None,
    now: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a plans/ document with reserved FW-4 and FW-7 fields.

    schedule_id: reserved for FW-4 Gurobi/MSCCL (< 1 MiB) custom schedules;
                 v1 always writes None.
    env:         top-level recommended env-var snapshot derived from
                 transport_fp (v1/v2 RDMA).
    """
    if env is None:
        env = _env_from_transport_fp(transport_fp)
    elif not isinstance(env, dict):
        env = dict(env)
    return {
        "schema": SCHEMA_PLANS,
        "hw_key": hw_key,
        "plugin_key": plugin_key,
        "schedule_id": schedule_id,
        "env": env,
        "plans": [] if plans is None else plans,
        "updated_at": now or _now_iso(),
    }


def save_plans(
    db: Any,
    hw_key: str,
    plugin_key: str,
    plans: Any = None,
    *,
    schedule_id: Optional[str] = None,
    env: Optional[Dict[str, Any]] = None,
    transport_fp: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Atomically write plans/<hw_key>__<plugin_key>.json and update index."""
    tdb = _coerce_db(db)
    if transport_fp is None:
        hw_doc = tdb.load_hardware_basis(hw_key) or {}
        transport_fp = hw_doc.get("transport_fp")
    now = _now_iso()
    entry = make_plan_entry(
        hw_key, plugin_key, plans,
        schedule_id=schedule_id, env=env, transport_fp=transport_fp, now=now,
    )
    _atomic_write_json(tdb.plan_path(hw_key, plugin_key), entry)

    index = _read_json(tdb.index_path) or {}
    index.setdefault("schema", SCHEMA_INDEX)
    index.setdefault("hardware_basis", {})
    index.setdefault("plugin_basis", {})
    index.setdefault("plans", {})
    pk = f"{hw_key}__{plugin_key}"
    p_entry = dict(index["plans"].get(pk, {}))
    p_entry.setdefault("created_at", now)
    p_entry.update({
        "updated_at": now,
        "hw_key": hw_key,
        "plugin_key": plugin_key,
        "schedule_id": entry["schedule_id"],
        "env": entry["env"],
    })
    index["plans"][pk] = p_entry
    index["counts"] = {
        "hardware_basis": len(index["hardware_basis"]),
        "plugin_basis": len(index["plugin_basis"]),
        "plans": len(index["plans"]),
    }
    index["updated_at"] = now
    _atomic_write_json(tdb.index_path, index)
    return entry


def load_plans(db: Any, hw_key: str, plugin_key: str) -> Optional[Dict[str, Any]]:
    """Read plans/<hw_key>__<plugin_key>.json, normalizing reserved fields."""
    tdb = _coerce_db(db)
    doc = _read_json(tdb.plan_path(hw_key, plugin_key))
    if doc is None:
        return None
    doc.setdefault("schedule_id", None)
    if not isinstance(doc.get("env"), dict):
        doc["env"] = {}
    return doc


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="COCCL tuner incremental JSON DB inspector")
    parser.add_argument("--db-dir", default=None)
    parser.add_argument("--hw-key", default=None)
    parser.add_argument("--plugin-key", default=None)
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--dump-merged", action="store_true")
    args = parser.parse_args(argv)
    db = TunerDB(args.db_dir)
    if args.hw_key and args.plugin_key:
        if args.dump_merged:
            print(json.dumps(db.load_merged_basis(args.hw_key, args.plugin_key), sort_keys=True))
        else:
            print(json.dumps(db.status_detail(args.hw_key, args.plugin_key), sort_keys=True))
        return 0
    print(json.dumps(db.index_summary(), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
