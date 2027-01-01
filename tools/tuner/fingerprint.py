#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""Fast (<5 ms) local environment fingerprint for the incremental COCCL tuner.

Collects four independent fingerprints:
  * hardware_fp  - GPU arch/model, nodes x local_ranks, IB HCA, librccl.so.1.0
  * transport_fp - v2 RDMA transport snapshot (env vars that change the wire path)
  * plugin_fp    - compressor name + plugin .so path/size/mtime
  * sample_fp    - probe sample source/path/size + quick head/tail digest

and derives stable incremental cache keys:
  hw_key     = hash(hardware_fp + transport_fp)
  plugin_key = hash(plugin_fp + sample_fp)

The scan intentionally avoids full-file hashing (a 512 MiB sample must cost
< 1 ms), slow subprocesses (sysfs is preferred over rocm-smi), and any third
party dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA = "coccl.tuner.fingerprint.v1"
QUICK_IO_BYTES = 64 * 1024
TRANSPORT_ENV_KEYS = (
    "COCCL_BUFFER_BACKEND",
    "NCCL_IB_QPS_PER_CONNECTION",
    "NCCL_NCHANNELS_PER_PEER",
    "NCCL_PROTO",
    "HSA_FORCE_FINE_GRAIN_PCIE",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value: Any) -> str:
    """Stable 128-bit hex key (collision-free enough for local cache keys)."""
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()[:32]


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(min(QUICK_IO_BYTES, size))
        h.update(head)
        if size > len(head):
            # Tail read: 64 KiB max, never a full-file hash.
            remain = min(QUICK_IO_BYTES, size - len(head))
            f.seek(size - remain)
            h.update(f.read(remain))
    h.update(str(size).encode("ascii"))
    return h.hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_db_dir() -> Path:
    env = os.environ.get("COCCL_TUNER_DB_DIR")
    return Path(env).expanduser() if env else _repo_root() / ".coccl_tuner_db"


# --------------------------------------------------------------------------
# hardware_fp
# --------------------------------------------------------------------------

def _gfx_arch(gfx_target_version: int, fallback_name: str = "") -> str:
    if gfx_target_version <= 0:
        return fallback_name or "unknown"
    major = gfx_target_version // 10000
    minor = (gfx_target_version // 100) % 100
    stepping = gfx_target_version % 100
    return f"gfx{major}{minor}{stepping}"


def _scan_gpus_sysfs() -> Optional[List[Dict[str, Any]]]:
    base = Path("/sys/class/kfd/kfd/topology/nodes")
    if not base.is_dir():
        return None
    gpus: List[Dict[str, Any]] = []
    try:
        nodes = sorted(base.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 1 << 30)
    except OSError:
        return None
    for node in nodes:
        props_path = node / "properties"
        if not props_path.is_file():
            continue
        props: Dict[str, int] = {}
        try:
            with props_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        try:
                            props[parts[0]] = int(parts[1])
                        except ValueError:
                            pass
        except OSError:
            continue
        gfx = props.get("gfx_target_version", 0)
        if gfx <= 0:
            continue  # CPU-only KFD node
        try:
            name = (node / "name").read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            name = ""
        gpus.append({
            "arch": _gfx_arch(gfx, name),
            "name": name,
            "gfx_target_version": gfx,
            "vendor_id": props.get("vendor_id", 0),
            "device_id": props.get("device_id", 0),
            "domain": props.get("domain", 0),
            "location_id": props.get("location_id", 0),
            "drm_render_minor": props.get("drm_render_minor", 0),
        })
    return gpus


def _scan_gpus_rocm_smi_fallback() -> List[Dict[str, Any]]:
    """Slow fallback (only used when KFD sysfs is unavailable)."""
    for cand in ("/opt/hyhal/bin/hy-smi", "/opt/dtk/bin/rocm-smi", "rocm-smi"):
        try:
            proc = subprocess.run(
                [cand, "--showproductname"],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0:
            continue
        series = re.findall(r"Card Series:\s*([^\s]+)", proc.stdout)
        if series:
            return [{"arch": s, "name": s} for s in series]
    return [{"arch": "unknown", "name": "unknown"}]


def _scan_gpus() -> List[Dict[str, Any]]:
    gpus = _scan_gpus_sysfs()
    if gpus:
        return gpus
    # A machine with GPUs but no KFD sysfs still needs a deterministic fp.
    if os.environ.get("COCCL_TUNER_ALLOW_SLOW_FP", "1") != "0":
        return _scan_gpus_rocm_smi_fallback()
    return [{"arch": "unknown", "name": "unknown"}]


def _scan_ib_hca() -> Dict[str, Any]:
    env_hca = os.environ.get("NCCL_IB_HCA")
    sysfs: List[str] = []
    ib_root = Path("/sys/class/infiniband")
    try:
        if ib_root.is_dir():
            sysfs = sorted(p.name for p in ib_root.iterdir())
    except OSError:
        pass
    stripped: List[str] = []
    if env_hca:
        for token in env_hca.split(","):
            token = token.strip()
            if token:
                stripped.append(token.split(":")[0])
    return {
        "NCCL_IB_HCA": env_hca,
        "env_devices": stripped,
        "sysfs_devices": sysfs,
    }


def _find_librccl(explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        p = Path(explicit).expanduser()
        return p if p.exists() else None
    env_explicit = os.environ.get("COCCL_TUNER_RCCL_LIB")
    if env_explicit:
        p = Path(env_explicit).expanduser()
        if p.exists():
            return p
    dirs: List[Path] = []
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if entry:
            dirs.append(Path(entry))
    root = _repo_root()
    dirs.append(root / "build" / "lib")
    dirs.append(root / "build-extend")
    for d in dirs:
        for name in ("librccl.so.1.0", "librccl.so.1", "librccl.so"):
            p = d / name
            try:
                if p.exists():
                    return p.resolve()
            except OSError:
                continue
    return None


def _file_stat(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    return {
        "path": str(path),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def _quick_head_hash(path: Optional[Path], limit: int = QUICK_IO_BYTES) -> Optional[str]:
    if path is None:
        return None
    try:
        with path.open("rb") as f:
            return hashlib.sha256(f.read(limit)).hexdigest()
    except OSError:
        return None


def _scan_librccl(explicit: Optional[str], db_dir: Optional[str]) -> Dict[str, Any]:
    path = _find_librccl(explicit)
    stat = _file_stat(path) or {"path": None, "size": None, "mtime_ns": None}
    # Fast content fingerprint of the first 64 KiB; full md5 is only consulted
    # from a cache (if a previous run or --with-md5 computed it) to stay <5 ms.
    head_hash = _quick_head_hash(path)
    md5 = None
    md5_cached = False
    if path is not None and path.is_file():
        cache_root = Path(db_dir).expanduser() if db_dir else _default_db_dir()
        cache_key = hashlib.sha1(
            f"{path}:{stat['size']}:{stat['mtime_ns']}".encode("utf-8")
        ).hexdigest()
        cache_path = cache_root / "cache" / f"librccl_md5_{cache_key}.json"
        try:
            if cache_path.is_file():
                md5 = json.loads(cache_path.read_text(encoding="utf-8")).get("md5")
                md5_cached = bool(md5)
        except (OSError, ValueError):
            md5 = None
        if md5 is None and os.environ.get("COCCL_TUNER_HASH_LIB", "0") == "1":
            try:
                h = hashlib.md5()
                with path.open("rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                md5 = h.hexdigest()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps({"md5": md5, "size": stat["size"],
                                "mtime_ns": stat["mtime_ns"]}, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            except OSError:
                md5 = None
    return {
        "path": stat["path"],
        "size": stat["size"],
        "mtime_ns": stat["mtime_ns"],
        "head_sha256": head_hash,
        "md5": md5,
        "md5_cached": md5_cached,
    }


def scan_hardware_fp(
    nodes: int = 1,
    local_ranks: int = 1,
    librccl_lib: Optional[str] = None,
    db_dir: Optional[str] = None,
) -> Dict[str, Any]:
    gpus = _scan_gpus()
    archs = sorted({str(g.get("arch", "unknown")) for g in gpus})
    return {
        "gpu_count": len(gpus),
        "gpu_arch": archs[0] if len(archs) == 1 else ",".join(archs),
        "gpus": gpus,
        "nodes": int(nodes),
        "local_ranks": int(local_ranks),
        "total_ranks": int(nodes) * int(local_ranks),
        "ib_hca": _scan_ib_hca(),
        "librccl": _scan_librccl(librccl_lib, db_dir),
    }


# --------------------------------------------------------------------------
# transport_fp (v2 RDMA reserved)
# --------------------------------------------------------------------------

def scan_transport_fp() -> Dict[str, Any]:
    snapshot = {key: os.environ.get(key) for key in TRANSPORT_ENV_KEYS}
    # Normalize unset backend the same way the runtime defaults it, so an
    # implicit legacy env and an explicit COCCL_BUFFER_BACKEND=legacy agree.
    if snapshot.get("COCCL_BUFFER_BACKEND") in (None, ""):
        snapshot["COCCL_BUFFER_BACKEND"] = "legacy"
    return {
        "schema": "coccl.tuner.transport_fp.v1",
        "snapshot": snapshot,
    }


# --------------------------------------------------------------------------
# plugin_fp
# --------------------------------------------------------------------------

def _toml_library_paths(probe_toml: Optional[str]) -> List[Path]:
    paths: List[Path] = []
    if probe_toml:
        p = Path(probe_toml).expanduser()
        try:
            if p.is_file():
                text = p.read_text(encoding="utf-8", errors="replace")
                for m in re.finditer(r'^\s*library_path\s*=\s*"([^"]+)"', text, re.MULTILINE):
                    paths.append(Path(m.group(1)).expanduser())
        except OSError:
            pass
    return paths


def find_plugin_so(compressor: str = "dietgpu",
                   probe_toml: Optional[str] = None) -> Optional[Path]:
    explicit = os.environ.get("COCCL_TUNER_PLUGIN_SO")
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return p.resolve()
    libname = f"lib{compressor}.so"
    candidates: List[Path] = []
    for d in _toml_library_paths(probe_toml):
        candidates.append(d / libname)
    for env_key in ("COCCL_PLUGIN_PATH", "COCCL_COMPRESSORS_LIB_PATH", "NCCL_COMPRESSORS_LIB_PATH"):
        val = os.environ.get(env_key)
        if val:
            for d in val.split(os.pathsep):
                if d:
                    candidates.append(Path(d) / libname)
    for entry in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if entry:
            candidates.append(Path(entry) / libname)
    root = _repo_root()
    candidates.append(root / "build" / "plugins" / libname)
    candidates.append(root / "build" / "lib" / libname)
    candidates.append(root / "build-extend" / "coccl_plugins" / libname)
    candidates.append(
        root / "build-extend" / "obj" / "coccl-extend" / "compressor_plugin" / "libcompress" / libname
    )
    seen = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def scan_plugin_fp(compressor: str = "dietgpu",
                   probe_toml: Optional[str] = None) -> Dict[str, Any]:
    path = find_plugin_so(compressor, probe_toml)
    stat = _file_stat(path) or {"path": None, "size": None, "mtime_ns": None}
    return {
        "compressor": compressor,
        "path": stat["path"],
        "size": stat["size"],
        "mtime_ns": stat["mtime_ns"],
        "head_sha256": _quick_head_hash(path),
    }


# --------------------------------------------------------------------------
# sample_fp
# --------------------------------------------------------------------------

def _is_valid_sample(path: Path) -> bool:
    try:
        st = path.stat()
        return path.is_file() and st.st_size >= 4 and os.access(path, os.R_OK)
    except OSError:
        return False


def _find_default_sample() -> Optional[Path]:
    sample_dir = _repo_root() / "tools" / "tuner" / "data_sample"
    try:
        names = sorted(
            p.name for p in sample_dir.iterdir()
            if p.name.endswith(".f32") and len(p.name) > 4
        )
    except OSError:
        return None
    for name in names:
        cand = sample_dir / name
        if _is_valid_sample(cand):
            return cand.resolve()
    return None


def _sample_file_fp(source: str, path: Path) -> Dict[str, Any]:
    st = path.stat()
    return {
        "source": source,
        "path": str(path.resolve()),
        "file_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "head_tail_sha256": _file_digest(path),
        "quick_hash_bytes": QUICK_IO_BYTES,
    }


def _synthetic_sample_fp() -> Dict[str, Any]:
    return {
        "source": "synthetic",
        "path": None,
        "file_bytes": 0,
        "mtime_ns": 0,
        "head_tail_sha256": hashlib.sha256(b"coccl-synthetic-calibrated-v1").hexdigest(),
        "quick_hash_bytes": 0,
        "synthetic_version": "coccl-synthetic-calibrated-v1",
    }


def scan_sample_fp(grad_file: Optional[str] = None) -> Dict[str, Any]:
    # Tier 1: CLI --grad-file. "none"/"synthetic" force synthetic exactly like
    # probe_common.h resolveProbeSample(); stale paths fall back to synthetic.
    if grad_file is not None and grad_file != "":
        if grad_file in ("none", "synthetic"):
            return _synthetic_sample_fp()
        p = Path(grad_file).expanduser()
        if _is_valid_sample(p):
            return _sample_file_fp("cli", p)
        fp = _synthetic_sample_fp()
        fp["requested"] = grad_file
        return fp
    # Tier 2: COCCL_TUNER_SAMPLE_FILE
    env_sample = os.environ.get("COCCL_TUNER_SAMPLE_FILE")
    if env_sample:
        p = Path(env_sample).expanduser()
        if _is_valid_sample(p):
            return _sample_file_fp("env", p)
    # Tier 3: bundled tools/tuner/data_sample/*.f32
    default = _find_default_sample()
    if default is not None:
        return _sample_file_fp("sample_dir", default)
    # Tier 4: synthetic
    return _synthetic_sample_fp()


# --------------------------------------------------------------------------
# key derivation + top-level API
# --------------------------------------------------------------------------

def derive_keys(hardware_fp: Dict[str, Any], transport_fp: Dict[str, Any],
                plugin_fp: Dict[str, Any], sample_fp: Dict[str, Any]) -> Tuple[str, str]:
    # Canonical key material: hash only real content identity. Volatile
    # fields (path, mtime_ns, cached md5 flags) stay as human-readable
    # metadata so copying a library or sample elsewhere never invalidates.
    hw_hardware = dict(hardware_fp)
    librccl = dict(hw_hardware.get("librccl") or {})
    hw_hardware["librccl"] = {
        "size": librccl.get("size"),
        "head_sha256": librccl.get("head_sha256"),
    }
    plugin_key_fp = {
        "compressor": plugin_fp.get("compressor"),
        "size": plugin_fp.get("size"),
        "head_sha256": plugin_fp.get("head_sha256"),
    }
    sample_key = {
        "source": sample_fp.get("source"),
        "file_bytes": sample_fp.get("file_bytes"),
        "head_tail_sha256": sample_fp.get("head_tail_sha256"),
    }
    hw_key = _digest({"hardware_fp": hw_hardware, "transport_fp": transport_fp})
    plugin_key = _digest({"plugin_fp": plugin_key_fp, "sample_fp": sample_key})
    return hw_key, plugin_key


def scan_fingerprint(
    nodes: int = 1,
    local_ranks: int = 1,
    compressor: str = "dietgpu",
    grad_file: Optional[str] = None,
    probe_toml: Optional[str] = None,
    librccl_lib: Optional[str] = None,
    db_dir: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hardware_fp = scan_hardware_fp(
        nodes=nodes,
        local_ranks=local_ranks,
        librccl_lib=librccl_lib,
        db_dir=db_dir,
    )
    transport_fp = scan_transport_fp()
    plugin_fp = scan_plugin_fp(compressor=compressor, probe_toml=probe_toml)
    sample_fp = scan_sample_fp(grad_file=grad_file)
    hw_key, plugin_key = derive_keys(hardware_fp, transport_fp, plugin_fp, sample_fp)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": SCHEMA,
        "hardware_fp": hardware_fp,
        "transport_fp": transport_fp,
        "plugin_fp": plugin_fp,
        "sample_fp": sample_fp,
        "hw_key": hw_key,
        "plugin_key": plugin_key,
        "scan_ms": round(scan_ms, 4),
    }


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Scan COCCL tuner environment fingerprint")
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--local-ranks", type=int, default=1)
    parser.add_argument("--compressor", default="dietgpu")
    parser.add_argument("--grad-file", default=None)
    parser.add_argument("--probe-toml", default=None)
    parser.add_argument("--librccl-lib", default=None)
    parser.add_argument("--db-dir", default=None)
    args = parser.parse_args(argv)
    result = scan_fingerprint(
        nodes=args.nodes,
        local_ranks=args.local_ranks,
        compressor=args.compressor,
        grad_file=args.grad_file,
        probe_toml=args.probe_toml,
        librccl_lib=args.librccl_lib,
        db_dir=args.db_dir,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
