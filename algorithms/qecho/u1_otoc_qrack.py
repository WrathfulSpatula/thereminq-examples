#!/usr/bin/env python3
"""u1_otoc_qrack.py: Trapped-ion U(1) charge-conserving OTOC suite on PyQrack.

Extends ``algorithms/qecho/`` with circuits, exact analytical bounds, diagonal vs.
coherent off-diagonal echo diagnostics, causal light-cone pruning, error-mitigation
calibrations, and multi-engine PyQrack feasibility benchmarks for random d-regular
charge-conserving circuits studied in:

    H. Gharibyan, S. Hariprakash, N. E. Sherman, C.-J. Lin, H. Karapetyan,
    M. Z. Mullath, L. Broers, S. Yunoki, and H. Tepanyan,
    "Heuristic Quantum Advantage from the Butterfly Effect:
     OTOCs of Charge-Conserving Circuits on a Trapped-Ion Processor,"
    arXiv:2612.10163v1 (2026); companion Zenodo dataset doi:10.5281/zenodo.24906483.

Reuses the ancilla-free single-circuit nested echo readout ``1 - 2 * sim.prob(qm)``
established in ``algorithms/qecho/Prototyping/quecho-pyqrack.py``, PyQrack OpenCL /
no-tensor-network conventions from ``algorithms/qos/qos_qrack.py`` and
``devices/virtual/timemachine/timemachine_qrack.py``, and compares expander (d = 5
random regular) graphs against 1D nearest-neighbor chains across:

  * ``qrack``  : Full-Hilbert-space PyQrack QrackSimulator (OpenCL GPU / CPU + QPager)
  * ``qbdd``   : PyQrack Quantum Binary Decision Diagram (``is_binary_decision_tree``)
  * ``sdrp``   : PyQrack Schmidt-Decomposition Rounding Parameter approximate engine
  * ``bridge`` : PyQrack ``QrackBridge`` seam-truncated two-patch engine
  * ``sector`` : Exact sparse U(1) charge-sector statevector solver (with QASM
                 symmetry-gauge recovery for BlueQubit ``{u3, rzz}`` circuits)

Subcommands
-----------
  theory       Print exact rational (Theorem A.2.1 / A.2.3 / Prop. B.2.1) curves
  run          Run a trapped-ion U(1) OTOC charge sweep on a chosen engine
  decomp       Measure diagonal (Z_4 phase-mask) vs. coherent off-diagonal OTOC
  mitigate     Simulate trapped-ion pseudo-twirling, charge postselection & LOO shift
  zenodo       Validate against BlueQubit's Zenodo N34 / N64 OpenQASM 2 dataset
  feasibility  Run structured multi-engine PyQrack benchmark -> JSONL log
  selftest     Deterministic self-test suite (~10 s on CPU)
"""

from __future__ import annotations

import argparse
import cmath
import collections
import concurrent.futures
import contextlib
from fractions import Fraction
import inspect
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

QRACK_LIB_PATH = os.environ.get("QRACK_LIB_PATH", "/usr/local/lib/qrack/libqrack_pinvoke.so")
if os.path.exists(QRACK_LIB_PATH):
    os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
if "--gpu" in sys.argv:
    os.environ.setdefault("QRACK_OCL_SYNC", "1")

import numpy as np

try:
    from pyqrack import Pauli, QrackBridge, QrackSimulator
    from pyqrack.qrack_system import Qrack

    try:
        from pyqrack import QrackAceBackend

        HAVE_ACE = True
    except Exception:  # noqa: BLE001
        QrackAceBackend = None  # type: ignore[assignment]
        HAVE_ACE = False

    HAVE_QRACK = True
    _QRACK_ERR: Optional[Exception] = None
except Exception as exc:  # noqa: BLE001
    QrackAceBackend = None  # type: ignore[assignment]
    HAVE_ACE = False
    HAVE_QRACK = False
    _QRACK_ERR = exc


HERE = Path(__file__).resolve().parent
DEFAULT_ZENODO_URL = "https://zenodo.org/records/24906483/files/bq_u1_otoc_circuits.zip?download=1"
TOPOLOGIES = ("rrg", "ring1d", "grid2d", "nighthawk61", "nighthawk78", "nighthawk_dual")
ENGINES = ("qrack", "qbdd", "sdrp", "ace", "bridge", "loom", "sector")

GIB = 2 ** 30
GTT_RESERVE_GB = 0.5          # driver, kernels, and Qrack small buffers on an OpenCL die
OPENCL_CONTEXT_GIB = 0.11     # PyQrack OpenCL context + JIT baseline (~0.10-0.11 GiB on GPU)
HOST_OVERHEAD_GIB = 1.0       # Python / OS / Qrack host runtime headroom
SECTOR_BYTES_PER_STATE = 192  # 24B steady state (uint64+complex128) * 8x peak transient during _coalesce_sorted


def amp_bytes(override: Optional[int] = None) -> int:
    """Return complex statevector amplitude size in bytes (from Qrack.fppow or override)."""
    if override is not None:
        return int(override)
    if HAVE_QRACK:
        try:
            return 2 ** (int(Qrack.fppow) - 2)
        except Exception:  # noqa: BLE001
            pass
    return 8


def patch_gib(width: int, ab: Optional[int] = None) -> float:
    """Dense statevector size in GiB for a single simulator of `width` qubits."""
    return (2.0 ** int(width)) * amp_bytes(ab) / GIB


def dense_gb(widths: Sequence[int], ab: Optional[int] = None) -> float:
    """Total dense statevector memory in GiB across simulator widths."""
    b = amp_bytes(ab)
    return sum(2.0 ** int(w) for w in widths) * b / GIB


def die_split(
    widths: Sequence[int],
    vram_gb: float = 8.0,
    gtt_gb: float = 0.0,
    reserve_gb: float = GTT_RESERVE_GB,
    ab: Optional[int] = None,
    max_alloc_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Place fully entangled simulator widths + one compose buffer on an OpenCL die (QEngineOCL rule)."""
    b = amp_bytes(ab)
    states = [patch_gib(w, b) for w in widths] + ([patch_gib(max(widths), b)] if widths else [])
    vram = sum(x for x in states if 3.0 * x <= vram_gb)
    gtt = sum(x for x in states if 3.0 * x > vram_gb)
    single_ok = True if (max_alloc_gb is None or not widths) else (patch_gib(max(widths), b) <= max_alloc_gb)
    fits = (vram <= vram_gb - reserve_gb) and (gtt <= gtt_gb) and single_ok
    return {
        "vram": round(vram, 4),
        "gtt": round(gtt, 4),
        "total": round(vram + gtt, 4),
        "fits": bool(fits),
        "single_ok": bool(single_ok),
        "limit_mb": int((vram_gb + gtt_gb) * 1024),
    }


def gtt_env(vram_gb: float, gtt_gb: float) -> None:
    """Configure Qrack host-pointer GTT spill ceilings when gtt_gb > 0."""
    if gtt_gb > 0:
        os.environ.setdefault("QRACK_MAX_ALLOC_MB", str(int((vram_gb + gtt_gb) * 1024)))
        os.environ.setdefault("QRACK_QPAGER_DEVICES_HOST_POINTER", "1")


def parse_gpus(spec: Optional[str]) -> List[int]:
    """Parse a comma/space/range GPU device list (e.g. '0,1', '0-3', '0 1') into ordered unique ints."""
    if not spec:
        return []
    out: List[int] = []
    seen: set[int] = set()
    for tok in re.split(r"[\s,]+", str(spec).strip()):
        if not tok:
            continue
        if "-" in tok and not tok.startswith("-"):
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            step = 1 if a <= b else -1
            for val in range(a, b + step, step):
                if val < 0:
                    raise ValueError(f"Invalid negative GPU index: {val}")
                if val not in seen:
                    seen.add(val)
                    out.append(val)
        else:
            val = int(tok)
            if val < 0:
                raise ValueError(f"Invalid negative GPU index: {val}")
            if val not in seen:
                seen.add(val)
                out.append(val)
    return out


def parse_vram_gbs(spec: Optional[str]) -> List[float]:
    """Parse a comma/space-separated list of per-GPU VRAM budgets (GiB)."""
    if not spec:
        return []
    out: List[float] = []
    for tok in re.split(r"[\s,]+", str(spec).strip()):
        if not tok:
            continue
        val = float(tok)
        if val <= 0.0:
            raise ValueError(f"Invalid non-positive VRAM GiB entry: {tok}")
        out.append(val)
    return out


def _assign_sims_to_gpus(
    widths: Sequence[int],
    gpu_ids: Sequence[int],
    vram_gbs: Optional[Sequence[float]] = None,
    ab: Optional[int] = None,
) -> List[int]:
    """Deterministic largest-first bin-packing of simulator widths onto gpu_ids by VRAM headroom."""
    if not widths:
        return []
    if not gpu_ids:
        return [0] * len(widths)
    if len(gpu_ids) == 1:
        g0 = int(gpu_ids[0])
        return [g0] * len(widths)
    b = amp_bytes(ab)
    caps: List[float] = []
    for i in range(len(gpu_ids)):
        if vram_gbs and i < len(vram_gbs):
            caps.append(float(vram_gbs[i]))
        elif vram_gbs:
            caps.append(float(vram_gbs[-1]))
        else:
            caps.append(1e9)
    used = [0.0] * len(gpu_ids)
    assigned = [0] * len(widths)
    order = sorted(range(len(widths)), key=lambda idx: (-int(widths[idx]), idx))
    for idx in order:
        sz = patch_gib(int(widths[idx]), b)
        best_slot = max(
            range(len(gpu_ids)),
            key=lambda j: (caps[j] - used[j], -used[j], -j),
        )
        used[best_slot] += sz
        assigned[idx] = int(gpu_ids[best_slot])
    return assigned


def die_split_multi(
    widths: Sequence[int],
    vram_gb: float = 8.0,
    gtt_gb: float = 0.0,
    n_gpus: int = 1,
    reserve_gb: float = GTT_RESERVE_GB,
    ab: Optional[int] = None,
    max_alloc_gb: Optional[float] = None,
    vram_gbs: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Place simulator widths across 1 or more OpenCL dies using largest-first bin-packing."""
    if not vram_gbs and int(n_gpus) <= 1:
        res = die_split(
            widths,
            vram_gb=vram_gb,
            gtt_gb=gtt_gb,
            reserve_gb=reserve_gb,
            ab=ab,
            max_alloc_gb=max_alloc_gb,
        )
        return {
            **res,
            "n_gpus": 1,
            "active_gpus": 1 if widths else 0,
            "per_gpu_vram": [res["vram"]] if widths else [0.0],
            "per_gpu_fits": [res["fits"]],
            "slot_of": [0] * len(widths),
        }

    caps = [float(x) for x in vram_gbs] if vram_gbs else [float(vram_gb)] * max(1, int(n_gpus))
    ng = len(caps)
    slot_of = _assign_sims_to_gpus(widths, list(range(ng)), vram_gbs=caps, ab=ab)
    by_slot: List[List[int]] = [[] for _ in range(ng)]
    for w, sl in zip(widths, slot_of):
        by_slot[sl].append(int(w))

    slot_splits: List[Dict[str, Any]] = []
    for j in range(ng):
        if by_slot[j]:
            slot_splits.append(
                die_split(
                    by_slot[j],
                    vram_gb=caps[j],
                    gtt_gb=gtt_gb,
                    reserve_gb=reserve_gb,
                    ab=ab,
                    max_alloc_gb=max_alloc_gb,
                )
            )
        else:
            slot_splits.append(
                {
                    "vram": 0.0,
                    "gtt": 0.0,
                    "total": 0.0,
                    "fits": True,
                    "single_ok": True,
                    "limit_mb": int((caps[j] + gtt_gb) * 1024),
                }
            )

    vram = round(sum(float(sp["vram"]) for sp in slot_splits), 4)
    gtt = round(sum(float(sp["gtt"]) for sp in slot_splits), 4)
    total = round(vram + gtt, 4)
    per_gpu_vram = [float(sp["vram"]) for sp in slot_splits]
    per_gpu_fits = [bool(sp["fits"]) for sp in slot_splits]
    single_ok = all(bool(sp["single_ok"]) for sp in slot_splits)
    fits = all(per_gpu_fits) and (gtt <= gtt_gb)
    occupied = sum(1 for ws in by_slot if ws)
    active_gpus = max(1, occupied) if widths else 0
    return {
        "vram": vram,
        "gtt": gtt,
        "total": total,
        "fits": bool(fits),
        "single_ok": bool(single_ok),
        "limit_mb": max((int(sp["limit_mb"]) for sp in slot_splits), default=int((vram_gb + gtt_gb) * 1024)),
        "n_gpus": ng,
        "active_gpus": active_gpus,
        "per_gpu_vram": per_gpu_vram,
        "per_gpu_fits": per_gpu_fits,
        "slot_of": slot_of,
    }


_ISO_OCL_KEYS = (
    "OCL_ICD_VENDORS",
    "DRI_PRIME",
    "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE",
    "QRACK_OCL_DEFAULT_DEVICE",
    "QRACK_QUNITMULTI_DEVICES",
    "QRACK_QPAGER_DEVICES",
)
_OCL_ISO_PLAN: Dict[str, Any] = {}
_OCL_ISO_PROBE = r'''
import ctypes, json, sys
cl = None
for libname in (
    "libOpenCL.so.1",
    "libOpenCL.so",
    "/System/Library/Frameworks/OpenCL.framework/OpenCL",
):
    try:
        cl = ctypes.CDLL(libname)
        break
    except OSError:
        continue
if cl is None:
    print("[]")
    sys.exit(0)
vp, u32, u64, sz = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t
cl.clGetPlatformIDs.argtypes = [u32, ctypes.POINTER(vp), ctypes.POINTER(u32)]
cl.clGetPlatformInfo.argtypes = [vp, u32, sz, vp, ctypes.POINTER(sz)]
cl.clGetDeviceIDs.argtypes = [vp, u64, u32, ctypes.POINTER(vp), ctypes.POINTER(u32)]
cl.clGetDeviceInfo.argtypes = [vp, u32, sz, vp, ctypes.POINTER(sz)]

def info_str(fn, obj, param):
    n = sz()
    if fn(obj, param, 0, None, ctypes.byref(n)) or not n.value:
        return ""
    b = ctypes.create_string_buffer(n.value)
    fn(obj, param, n, b, None)
    return b.value.decode(errors="replace").strip()

def info_u32(d, param):
    v = u32()
    return int(v.value) if cl.clGetDeviceInfo(d, param, ctypes.sizeof(v), ctypes.byref(v), None) == 0 else 0

def pci_address(d):
    bus = (u32 * 4)()
    if cl.clGetDeviceInfo(d, 0x410F, ctypes.sizeof(bus), bus, None) == 0:
        if any(bus):
            return list(bus)
    topo = (ctypes.c_uint8 * 24)()
    if cl.clGetDeviceInfo(d, 0x4037, ctypes.sizeof(topo), topo, None) == 0:
        if int.from_bytes(bytes(topo[0:4]), "little") == 1:
            if topo[21] or topo[22] or topo[23]:
                return [0, topo[21], topo[22], topo[23]]
    nv_bus, nv_slot, nv_dom = info_u32(d, 0x4008), info_u32(d, 0x4009), info_u32(d, 0x400A)
    if nv_bus or nv_slot:
        return [nv_dom, nv_bus, nv_slot >> 3, nv_slot & 7]
    return None

np_ = u32()
if cl.clGetPlatformIDs(0, None, ctypes.byref(np_)) or not np_.value:
    print("[]")
    sys.exit(0)
plats = (vp * np_.value)()
cl.clGetPlatformIDs(np_.value, plats, None)
out = []
for p in plats:
    pname = info_str(cl.clGetPlatformInfo, p, 0x0902)
    nd = u32()
    if cl.clGetDeviceIDs(p, 0xFFFFFFFF, 0, None, ctypes.byref(nd)) or not nd.value:
        continue
    devs = (vp * nd.value)()
    cl.clGetDeviceIDs(p, 0xFFFFFFFF, nd.value, devs, None)
    for d in devs:
        out.append({"platform": pname, "device": info_str(cl.clGetDeviceInfo, d, 0x102B), "pci": pci_address(d)})
print(json.dumps(out))
'''


def _base_ocl_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return environment restored to pre-isolation OpenCL settings."""
    env = dict(os.environ if base is None else base)
    orig = env.pop("_U1_OTOC_ORIG_ENV", None)
    if orig:
        for k in _ISO_OCL_KEYS:
            env.pop(k, None)
        try:
            loaded = json.loads(orig)
            if isinstance(loaded, dict):
                env.update({k: str(v) for k, v in loaded.items() if v is not None})
        except ValueError:
            pass
    return env


def _icd_files(base: Optional[Dict[str, str]] = None) -> List[Path]:
    src = _base_ocl_env(base=base).get("OCL_ICD_VENDORS") or "/etc/OpenCL/vendors"
    p = Path(src)
    if p.is_file():
        return [p]
    return sorted(p.glob("*.icd")) if p.is_dir() else []


def _is_clvk_icd(f: Path) -> bool:
    try:
        return "clvk" in f.name.lower() or "clvk" in f.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False


def _icd_dir(name: str, files: Sequence[Path]) -> str:
    d = Path(tempfile.gettempdir()) / f"u1_otoc_icd_{os.getuid()}" / name
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("*.icd"):
        old.unlink()
    for f in files:
        (d / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    return str(d)


def _opencl_isolation_plan() -> Dict[str, Any]:
    """Probe global OpenCL devices in a clean child process and prepare clvk/non-clvk ICD dirs."""
    if "plan" in _OCL_ISO_PLAN:
        return _OCL_ISO_PLAN["plan"]
    icds = _icd_files()
    clvk_icds = [f for f in icds if _is_clvk_icd(f)]
    plan: Dict[str, Any] = {"devices": None, "clvk": bool(clvk_icds), "clvk_dir": "", "other_dir": ""}
    if clvk_icds:
        try:
            res = subprocess.run(
                [sys.executable, "-c", _OCL_ISO_PROBE],
                capture_output=True,
                text=True,
                timeout=30,
                env=_base_ocl_env(),
            )
            if res.returncode == 0 and res.stdout.strip():
                for ln in reversed(res.stdout.splitlines()):
                    s = ln.strip()
                    if s.startswith("["):
                        plan["devices"] = json.loads(s)
                        break
        except (subprocess.SubprocessError, ValueError, OSError):
            plan["devices"] = None
        plan["clvk_dir"] = _icd_dir("clvk", clvk_icds)
        plan["other_dir"] = _icd_dir("noclvk", [f for f in icds if f not in clvk_icds])
    _OCL_ISO_PLAN["plan"] = plan
    return plan


def build_gpu_worker_env(
    dev_idx: int,
    gpu_isolation: str = "auto",
    vram_gb: float = 0.0,
    gtt_gb: float = 0.0,
    base: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Build subprocess environment isolating a worker to global OpenCL device dev_idx."""
    env = _base_ocl_env(base=base)
    env["_U1_OTOC_ORIG_ENV"] = json.dumps({k: env.get(k) for k in _ISO_OCL_KEYS})
    if vram_gb > 0 and gtt_gb > 0:
        env.setdefault("QRACK_MAX_ALLOC_MB", str(int((float(vram_gb) + float(gtt_gb)) * 1024)))
        env.setdefault("QRACK_QPAGER_DEVICES_HOST_POINTER", "1")
    g = int(dev_idx)
    if gpu_isolation != "off":
        plan = _opencl_isolation_plan()
        devs = plan.get("devices")
        if plan.get("clvk") and devs and 0 <= g < len(devs):
            d = devs[g]
            if "clvk" in str(d.get("platform", "")).lower():
                pci = d.get("pci")
                if pci and len(pci) == 4 and any(pci):
                    dom, bus, dev_n, fn = (int(x) for x in pci)
                    env["DRI_PRIME"] = f"pci-{dom:04x}_{bus:02x}_{dev_n:02x}_{fn:x}"
                    env["MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE"] = "1"
                if plan.get("clvk_dir"):
                    env["OCL_ICD_VENDORS"] = plan["clvk_dir"]
                env["QRACK_OCL_DEFAULT_DEVICE"] = "0"
                env["QRACK_QPAGER_DEVICES"] = "0"
                env["QRACK_QUNITMULTI_DEVICES"] = "0"
                return env
            local = sum(1 for x in devs[:g] if "clvk" not in str(x.get("platform", "")).lower())
            if plan.get("other_dir"):
                env["OCL_ICD_VENDORS"] = plan["other_dir"]
            env["QRACK_OCL_DEFAULT_DEVICE"] = str(local)
            env["QRACK_QPAGER_DEVICES"] = str(local)
            env["QRACK_QUNITMULTI_DEVICES"] = str(local)
            return env
    env["QRACK_OCL_DEFAULT_DEVICE"] = str(g)
    env["QRACK_QPAGER_DEVICES"] = str(g)
    env["QRACK_QUNITMULTI_DEVICES"] = str(g)
    return env


def build_multi_gpu_env(
    gpu_ids: Sequence[int],
    gpu_isolation: str = "auto",
    vram_gb: float = 0.0,
    gtt_gb: float = 0.0,
    base: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, str], List[int]]:
    """Build environment & local OpenCL device indices for in-process multi-GPU split execution."""
    gids = [int(g) for g in gpu_ids]
    env = _base_ocl_env(base=base)
    env["_U1_OTOC_ORIG_ENV"] = json.dumps({k: env.get(k) for k in _ISO_OCL_KEYS})
    if vram_gb > 0 and gtt_gb > 0:
        env.setdefault("QRACK_MAX_ALLOC_MB", str(int((float(vram_gb) + float(gtt_gb)) * 1024)))
        env.setdefault("QRACK_QPAGER_DEVICES_HOST_POINTER", "1")
    if not gids:
        return env, []
    local_ids = list(gids)
    if gpu_isolation != "off":
        plan = _opencl_isolation_plan()
        devs = plan.get("devices")
        if plan.get("clvk") and devs and all(0 <= g < len(devs) for g in gids):
            if all("clvk" not in str(devs[g].get("platform", "")).lower() for g in gids):
                if plan.get("other_dir"):
                    env["OCL_ICD_VENDORS"] = plan["other_dir"]
                local_ids = [
                    sum(1 for x in devs[:g] if "clvk" not in str(x.get("platform", "")).lower())
                    for g in gids
                ]
            elif all("clvk" in str(devs[g].get("platform", "")).lower() for g in gids):
                if plan.get("clvk_dir"):
                    env["OCL_ICD_VENDORS"] = plan["clvk_dir"]
                local_ids = [
                    sum(1 for x in devs[:g] if "clvk" in str(x.get("platform", "")).lower())
                    for g in gids
                ]
    dev_csv = ",".join(str(x) for x in local_ids)
    env["QRACK_OCL_DEFAULT_DEVICE"] = str(local_ids[0])
    env["QRACK_QPAGER_DEVICES"] = dev_csv
    env["QRACK_QUNITMULTI_DEVICES"] = dev_csv
    return env, local_ids


def sector_peak_states_bound(n_qubits: int, q: int, k_order: int = 2) -> int:
    """Upper bound on active U(1) basis states during a k=1 or k=2 folded echo."""
    s0 = _bin(n_qubits, q)
    s1 = _bin(n_qubits, q - 1) + _bin(n_qubits, q + 1)
    if int(k_order) == 1:
        return max(s0, s1)
    s2 = _bin(n_qubits, q - 2) + _bin(n_qubits, q) + _bin(n_qubits, q + 2)
    return max(s0, s1, s2)


def sector_peak_gib(n_qubits: int, q: int, k_order: int = 2) -> float:
    """Conservative peak host RAM (GiB) for sparse U(1) sector simulation at charge q."""
    return sector_peak_states_bound(n_qubits, q, k_order) * SECTOR_BYTES_PER_STATE / GIB


def _read_proc_rss_gib() -> Optional[float]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        pass
    return None


def _start_rss_watchdog(limit_gb: float) -> Optional[threading.Event]:
    """Start a background resident-memory watchdog thread that exits(3) above limit_gb."""
    if not limit_gb or limit_gb <= 0:
        return None
    stop_ev = threading.Event()

    def _watch() -> None:
        while not stop_ev.wait(0.5):
            rss = _read_proc_rss_gib()
            if rss is not None and rss > float(limit_gb):
                sys.stderr.write(
                    f"[watchdog] resident memory {rss:.2f} GiB exceeded --max-rss-gb {float(limit_gb):g}; exiting\n"
                )
                sys.stderr.flush()
                os._exit(3)

    th = threading.Thread(target=_watch, daemon=True)
    th.start()
    return stop_ev


I2 = np.eye(2, dtype=np.complex128)
PX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
PY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
ZZ = np.kron(PZ, PZ)
ZTOT = np.diag([2.0, 0.0, 0.0, -2.0]).astype(np.complex128)


# ==============================================================================
# Exact Closed-Form U(1) Haar-Averaged OTOC Theory (Appendices A & B)
# ==============================================================================

def _bin(n: int, k: int) -> int:
    if k < 0 or k > n:
        return 0
    return math.comb(n, k)


def exact_u1_otoc_theory(n_qubits: int, q: int, z_psi: int = 1) -> Dict[str, Any]:
    """Return exact rational late-time Haar averages for (N, q, z_psi).

    Implements Theorem A.2.1 (C^(2)), Theorem A.2.3 (C^(4) = g + f * z_psi),
    and Proposition B.2.1 (diagonal random walk C^(4)_diag vs. coherent
    off-diagonal interference C^(4)_off) using ``fractions.Fraction`` to avoid
    64-bit float cancellation at large N (e.g., N = 64 where D_32^2 ~ 3.4e36).
    """
    N = int(n_qubits)
    if N < 2:
        raise ValueError("n_qubits must be >= 2")
    if q < 0 or q > N:
        raise ValueError(f"charge q={q} out of bounds [0, {N}]")
    if z_psi not in (-1, 1):
        raise ValueError("z_psi must be +1 or -1")
    if q == 0 and z_psi != 1:
        raise ValueError("q = 0 only supports z_psi = +1")
    if q == N and z_psi != -1:
        raise ValueError("q = N only supports z_psi = -1")

    def rho(s: int) -> Fraction:
        return Fraction(s, N)

    def mu(s: int) -> Fraction:
        return 1 - 2 * rho(s)

    D_q = _bin(N, q)
    D_p1 = _bin(N, q + 1)
    D_m1 = _bin(N, q - 1)
    rho_q = rho(q)
    mu_q = mu(q)

    # Theorem A.2.1: E[C^(2)]
    c2_inf = mu_q * (1 - Fraction(2, N))
    e_c2 = z_psi * c2_inf

    # Theorem A.2.3: E[pi_+], E[pi_-], weights w_{q+-2}, w_q
    if q <= N - 2 and D_p1 >= 2:
        rho_p1 = rho(q + 1)
        mu_p1 = mu(q + 1)
        e_pi_p = (D_p1 * D_p1 * (mu_p1 * mu_p1 * (1 - rho_p1) + rho_p1) - 1) / (D_p1 * D_p1 - 1)
        w_p2 = (1 - rho_q) * (1 - e_pi_p)
    else:
        e_pi_p = Fraction(1)
        w_p2 = Fraction(0)

    if q >= 2 and D_m1 >= 2:
        rho_m1 = rho(q - 1)
        mu_m1 = mu(q - 1)
        e_pi_m = (rho_m1 * D_m1 * D_m1 * (1 - mu_m1 * mu_m1)) / (D_m1 * D_m1 - 1)
        w_m2 = rho_q * e_pi_m
    else:
        e_pi_m = Fraction(0)
        w_m2 = Fraction(0)

    w_q = (1 - rho_q) * e_pi_p + rho_q * (1 - e_pi_m)
    assert w_p2 + w_q + w_m2 == 1

    # Sector-resolved moments M_+-, S_+- and S
    if q < N:
        rho_p1 = rho(q + 1)
        mu_p1 = mu(q + 1)
        M_p = rho_p1 * mu_p1 * D_p1
        if D_p1 >= 2:
            S_p = (
                rho_p1
                * D_p1
                * D_p1
                * (rho_p1 * mu_p1 * mu_p1 * D_p1 * D_p1 + 1 - rho_p1 - mu_p1 * mu_p1)
                / (D_p1 * D_p1 - 1)
            )
        else:
            S_p = M_p * M_p
    else:
        M_p = Fraction(0)
        S_p = Fraction(0)

    if q > 0:
        rho_m1 = rho(q - 1)
        mu_m1 = mu(q - 1)
        M_m = (1 - rho_m1) * mu_m1 * D_m1
        if D_m1 >= 2:
            S_m = (
                (1 - rho_m1)
                * D_m1
                * D_m1
                * ((1 - rho_m1) * mu_m1 * mu_m1 * D_m1 * D_m1 + rho_m1 - mu_m1 * mu_m1)
                / (D_m1 * D_m1 - 1)
            )
        else:
            S_m = M_m * M_m
    else:
        M_m = Fraction(0)
        S_m = Fraction(0)

    S_tot = S_p + S_m + 2 * M_p * M_m
    term_p2 = w_p2 * mu(q + 2) if w_p2 != 0 else Fraction(0)
    term_m2 = w_m2 * mu(q - 2) if w_m2 != 0 else Fraction(0)

    if D_q > 1:
        g = (S_tot - w_q) / (D_q * D_q - 1)
        f = term_p2 + term_m2 + mu_q * (w_q * D_q * D_q - S_tot) / (D_q * D_q - 1)
    else:
        g = Fraction(0)
        f = term_p2 + term_m2 + mu_q * w_q

    e_c4 = g + f * z_psi

    # Proposition B.2.1: Diagonal (incoherent walk) vs Off-diagonal (coherent)
    zeta_q = (mu_q * D_q + z_psi) / (D_q + 1)
    branch_p = Fraction(0)
    if q < N:
        kappa_p = (rho(q + 1) * D_p1 + 1) / (D_p1 + 1)
        t_p2_diag = (1 - kappa_p) * mu(q + 2) if (1 - kappa_p) != 0 else Fraction(0)
        branch_p = (1 - rho_q) * (t_p2_diag + kappa_p * zeta_q)

    branch_m = Fraction(0)
    if q > 0:
        kappa_m = ((1 - rho(q - 1)) * D_m1 + 1) / (D_m1 + 1)
        t_m2_diag = (1 - kappa_m) * mu(q - 2) if (1 - kappa_m) != 0 else Fraction(0)
        branch_m = rho_q * (t_m2_diag + kappa_m * zeta_q)

    e_c4_diag = z_psi * (branch_p + branch_m)
    e_c4_off = e_c4 - e_c4_diag

    return {
        "N": N,
        "q": q,
        "z_psi": z_psi,
        "nu": float(rho_q),
        "D_q": D_q,
        "c2": float(e_c2),
        "c4": float(e_c4),
        "c4_diag": float(e_c4_diag),
        "c4_off": float(e_c4_off),
        "g": float(g),
        "f": float(f),
        "w_pm": [float(w_m2), float(w_q), float(w_p2)],
        "exact": {
            "c2": e_c2,
            "c4": e_c4,
            "c4_diag": e_c4_diag,
            "c4_off": e_c4_off,
            "g": g,
            "f": f,
            "w_m2": w_m2,
            "w_q": w_q,
            "w_p2": w_p2,
        },
    }


def thermo_u1_limits(nu: float, z_psi: int = 1) -> Dict[str, float]:
    """Large-N thermodynamic limits (Eq. 168) at filling fraction nu = q/N."""
    mu = 1.0 - 2.0 * float(nu)
    c2 = z_psi * mu
    c4 = mu * mu + z_psi * mu * (1.0 - mu * mu)
    c4_diag = z_psi * mu
    c4_off = mu * mu * (1.0 - z_psi * mu)
    return {"nu": nu, "mu": mu, "c2": c2, "c4": c4, "c4_diag": c4_diag, "c4_off": c4_off}


# ==============================================================================
# Interaction Topologies & Native Trapped-Ion {U3, RZZ} Gate Synthesis
# ==============================================================================

def _bfs_distances(n_qubits: int, edges: Sequence[Tuple[int, int]], source: int) -> List[int]:
    adj: List[List[int]] = [[] for _ in range(n_qubits)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    dist = [-1] * n_qubits
    dist[source] = 0
    dq = collections.deque([source])
    while dq:
        cur = dq.popleft()
        for nxt in adj[cur]:
            if dist[nxt] < 0:
                dist[nxt] = dist[cur] + 1
                dq.append(nxt)
    return dist


def _build_2d_abcd_matchings(cells: Sequence[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
    """Build planar 4-color edge matchings (A, B horizontal; C, D vertical) on 2D coordinates."""
    idx_of = {(int(r), int(c)): i for i, (r, c) in enumerate(cells)}
    mA, mB, mC, mD = [], [], [], []
    for r, c in cells:
        u = idx_of[(r, c)]
        if (r, c + 1) in idx_of:
            v = idx_of[(r, c + 1)]
            e = (u, v) if u < v else (v, u)
            (mA if c % 2 == 0 else mB).append(e)
        if (r + 1, c) in idx_of:
            v = idx_of[(r + 1, c)]
            e = (u, v) if u < v else (v, u)
            (mC if r % 2 == 0 else mD).append(e)
    return [m for m in (mA, mB, mC, mD) if m]


def _factor_rect(n: int, prefer_tall: bool = False) -> Tuple[int, int]:
    """Return (rows, cols) >= (2, 2) with rows * cols >= n minimizing slack then aspect ratio."""
    best: Optional[Tuple[int, int, int, int]] = None
    for r in range(2, n + 1):
        c = math.ceil(n / r)
        if c < 2 and n >= 4:
            continue
        slack = r * c - n
        asp = abs(r - c)
        pref = 0 if ((r >= c) == prefer_tall) else 1
        key = (slack, asp, pref, r)
        if best is None or key < best:
            best = key
    if best is None:
        return (2, max(2, math.ceil(n / 2)))
    return best[3], math.ceil(n / best[3])


def _select_otoc_pair(
    n_qubits: int,
    edges: Sequence[Tuple[int, int]],
    otoc_dist: int,
    chip_of: Optional[Sequence[int]] = None,
    cells: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[int, int, int]:
    """Select (qm, qb) at BFS distance otoc_dist (or graph diameter when <= 0), returning (qm, qb, full_diam)."""
    all_dists = [_bfs_distances(n_qubits, edges, src) for src in range(n_qubits)]
    full_diam = max(max(row) for row in all_dists)
    if otoc_dist <= 0:
        best_key = (-1, -1, 0, 0)
        best_pair = (0, 1)
        for s in range(n_qubits):
            for t in range(s + 1, n_qubits):
                d = all_dists[s][t]
                if d < best_key[0]:
                    continue
                cross = 1 if (chip_of is not None and chip_of[s] != chip_of[t]) else 0
                key = (d, cross, -s, -t)
                if key > best_key:
                    best_key = key
                    best_pair = (s, t)
        return best_pair[0], best_pair[1], full_diam

    target_d = min(int(otoc_dist), full_diam)
    if cells:
        mid_r = sum(r for r, _ in cells) / len(cells)
        mid_c = sum(c for _, c in cells) / len(cells)
    else:
        mid_r = mid_c = 0.0

    best_score: Optional[Tuple[Any, ...]] = None
    best_st = (0, 1)
    for s in range(n_qubits):
        for t in range(s + 1, n_qubits):
            if all_dists[s][t] != target_d:
                continue
            cross = 1 if (chip_of is not None and chip_of[s] != chip_of[t]) else 0
            if cells:
                rs, cs = cells[s]
                rt, ct = cells[t]
                straddle_c = 1 if ((cs - mid_c) * (ct - mid_c) <= 0.0) else 0
                center_dist = abs(0.5 * (rs + rt) - mid_r) + abs(0.5 * (cs + ct) - mid_c)
                sc = (cross, straddle_c, -round(center_dist, 4), -s, -t)
            else:
                sc = (cross, -s, -t)
            if best_score is None or sc > best_score:
                best_score = sc
                best_st = (s, t)
    return best_st[0], best_st[1], full_diam


def build_matching_graph(
    n_qubits: int,
    degree: int = 5,
    topology: str = "rrg",
    graph_seed: int = 265284248,
    l_couplers: int = 4,
    otoc_dist: int = 0,
) -> Dict[str, Any]:
    """Construct edge-colored interaction matchings plus probe sites (qm, qb).

    Supports:
      * ``rrg``: edge-colored random d-regular expander (Helios architecture).
      * ``ring1d``: 1D nearest-neighbor ring (2 brickwork matchings).
      * ``grid2d``: 2D square/rectangular lattice with planar ABCD CZ matchings.
      * ``nighthawk61``: IBM Nighthawk r2 (ibm_phoenix) 61-qubit 8x8 window minus [17, 55, 62] (arXiv:2609.28657, b9dd86b).
      * ``nighthawk78``: IBM Nighthawk r2 (ibm_phoenix) 78-qubit 9x9 window minus [34, 62, 107] (arXiv:2609.28657, 33fbdd0).
      * ``nighthawk_dual``: Dual-chiplet Nighthawk lattice joined by facing-border l-couplers (arXiv:2610.29986).
    """
    N = int(n_qubits)
    if N < 4:
        raise ValueError("n_qubits must be >= 4")

    extra: Dict[str, Any] = {}
    full_diam = 0

    if topology == "ring1d":
        even_m = [(2 * k, (2 * k + 1) % N) for k in range(N // 2)]
        odd_m = [(2 * k + 1, (2 * k + 2) % N) for k in range(N // 2)]
        if N % 2 == 1:
            odd_m = [(2 * k + 1, (2 * k + 2) % N) for k in range((N - 1) // 2)]
        matchings = [
            [(min(u, v), max(u, v)) for u, v in even_m],
            [(min(u, v), max(u, v)) for u, v in odd_m],
        ]
        all_edges = sorted({e for m in matchings for e in m})
        if otoc_dist > 0:
            qm, qb, full_diam = _select_otoc_pair(N, all_edges, otoc_dist)
        else:
            qm = 0
            qb = N // 2
            full_diam = max(_bfs_distances(N, all_edges, 0))
    elif topology == "rrg":
        d_eff = min(degree, N - 1)
        rng = np.random.default_rng(graph_seed)
        matchings = []
        used_edges = set()
        for _color in range(d_eff):
            best_m = None
            for _attempt in range(500):
                perm = rng.permutation(N).tolist()
                cand = []
                conflict = False
                for k in range(0, N - 1, 2):
                    u, v = perm[k], perm[k + 1]
                    e = (u, v) if u < v else (v, u)
                    if e in used_edges:
                        conflict = True
                        break
                    cand.append(e)
                if not conflict:
                    best_m = cand
                    break
            if best_m is None:
                avail = set(range(N))
                cand = []
                verts = rng.permutation(N).tolist()
                for u in verts:
                    if u not in avail:
                        continue
                    for v in verts:
                        if v in avail and v != u:
                            e = (u, v) if u < v else (v, u)
                            if e not in used_edges:
                                cand.append(e)
                                avail.remove(u)
                                avail.remove(v)
                                break
                best_m = cand
            for e in best_m:
                used_edges.add(e)
            matchings.append(best_m)
        all_edges = sorted(used_edges)

        if otoc_dist > 0:
            qm, qb, full_diam = _select_otoc_pair(N, all_edges, otoc_dist)
        else:
            best_pair = (0, 1)
            best_d = -1
            for src in range(N):
                dists = _bfs_distances(N, all_edges, src)
                far = max(range(N), key=lambda v: dists[v])
                if dists[far] > best_d:
                    best_d = dists[far]
                    best_pair = (src, far)
            qm, qb = best_pair
            full_diam = best_d
    elif topology == "grid2d":
        rows, cols = _factor_rect(N)
        cells = [(i // cols, i % cols) for i in range(N)]
        matchings = _build_2d_abcd_matchings(cells)
        all_edges = sorted({e for m in matchings for e in m})
        qm, qb, full_diam = _select_otoc_pair(N, all_edges, otoc_dist, cells=cells)
        extra = {"cells": cells, "grid": [rows, cols], "l_couplers": []}
    elif topology in ("nighthawk61", "nighthawk78"):
        if topology == "nighthawk61":
            max_n = 61
            rows_rng, cols_rng = range(1, 9), range(2, 10)
            drop = {17, 55, 62}
        else:
            max_n = 78
            rows_rng, cols_rng = range(3, 12), range(0, 9)
            drop = {34, 62, 107}
        if N > max_n:
            raise ValueError(f"{topology} supports N <= {max_n}, got N={N}")
        dev_cols = 10
        full_cells = [(r, c) for r in rows_rng for c in cols_rng if (dev_cols * r + c) not in drop]
        cells = full_cells[:N]
        phys_ids = [dev_cols * r + c for r, c in cells]
        matchings = _build_2d_abcd_matchings(cells)
        all_edges = sorted({e for m in matchings for e in m})
        qm, qb, full_diam = _select_otoc_pair(N, all_edges, otoc_dist, cells=cells)
        extra = {
            "cells": cells,
            "physical_ids": phys_ids,
            "dropped_physical": sorted(drop),
            "grid": [len(rows_rng), len(cols_rng)],
            "l_couplers": [],
        }
    elif topology == "nighthawk_dual":
        nA = N // 2
        nB = N - nA
        rA, cA = _factor_rect(nA, prefer_tall=(l_couplers >= 3))
        rB, cB = _factor_rect(nB, prefer_tall=(l_couplers >= 3))
        cellsA = [(i // cA, i % cA) for i in range(nA)]
        cellsB = [(i // cB, cA + 1 + (i % cB)) for i in range(nB)]
        cells = cellsA + cellsB
        chip_of = [0] * nA + [1] * nB
        matchings = _build_2d_abcd_matchings(cells)
        # Facing border candidates: rightmost cell per row in A paired with leftmost cell in same row in B
        idx_map = {rc: i for i, rc in enumerate(cells)}
        facing = []
        for r in range(min(rA, rB)):
            u_cand = max((c for rr, c in cellsA if rr == r), default=-1)
            v_cand = min((c for rr, c in cellsB if rr == r), default=-1)
            if u_cand >= 0 and v_cand >= 0:
                facing.append((idx_map[(r, u_cand)], idx_map[(r, v_cand)]))
        n_links = max(1, min(int(l_couplers), len(facing)))
        if n_links == len(facing):
            l_edges = list(facing)
        elif n_links == 1:
            l_edges = [facing[len(facing) // 2]]
        else:
            idxs = sorted({round(k * (len(facing) - 1) / (n_links - 1)) for k in range(n_links)})
            l_edges = [facing[idx] for idx in idxs]
        if l_edges:
            matchings.append([(min(u, v), max(u, v)) for u, v in l_edges])
        all_edges = sorted({e for m in matchings for e in m})
        qm, qb, full_diam = _select_otoc_pair(N, all_edges, otoc_dist, chip_of=chip_of, cells=cells)
        extra = {
            "cells": cells,
            "chip_of": chip_of,
            "l_couplers": [[int(u), int(v)] for u, v in l_edges],
        }
    else:
        raise ValueError(f"Unsupported topology '{topology}' (use {TOPOLOGIES})")

    dists_from_m = _bfs_distances(N, all_edges, qm)
    furthest_order = sorted(
        [q for q in range(N) if q != qm],
        key=lambda q: (-dists_from_m[q], q),
    )
    nearest_order = [qm] + list(reversed(furthest_order))
    return {
        "n_qubits": N,
        "topology": topology,
        "degree": len(matchings),
        "matchings": matchings,
        "edges": all_edges,
        "qm": qm,
        "qb": qb,
        "diameter": dists_from_m[qb],
        "otoc_dist": dists_from_m[qb],
        "graph_diameter": full_diam,
        "furthest_order": furthest_order,
        "nearest_order": nearest_order,
        **extra,
    }


def charge_qubits_for_q(graph: Dict[str, Any], q: int, z_psi: int = 1) -> List[int]:
    """Return q excitation wires implementing z_psi = +1 (furthest) or -1 (nearest)."""
    if q == 0:
        return []
    if z_psi == 1:
        if q >= graph["n_qubits"]:
            raise ValueError("z_psi=+1 is invalid when q == n_qubits")
        return list(graph["furthest_order"][:q])
    return list(graph["nearest_order"][:q])


def su2_zyz(V: np.ndarray) -> Tuple[float, float, float]:
    """Return (a, b, c) with Rz(a) Ry(b) Rz(c) == +-V/sqrt(det V)."""
    det = np.linalg.det(V)
    U = V / np.sqrt(det)
    b = 2.0 * math.atan2(abs(U[1, 0]), abs(U[0, 0]))
    if abs(U[0, 0]) > 1e-12 and abs(U[1, 0]) > 1e-12:
        sum_ac = -2.0 * cmath.phase(U[0, 0])
        diff_ac = 2.0 * cmath.phase(U[1, 0])
    elif abs(U[0, 0]) <= 1e-12:
        sum_ac = 0.0
        diff_ac = 2.0 * cmath.phase(U[1, 0])
    else:
        sum_ac = -2.0 * cmath.phase(U[0, 0])
        diff_ac = 0.0
    return 0.5 * (sum_ac + diff_ac), b, 0.5 * (sum_ac - diff_ac)


def rz_mat(th: float) -> np.ndarray:
    return np.diag([cmath.exp(-0.5j * th), cmath.exp(0.5j * th)]).astype(np.complex128)


def rx_mat(th: float) -> np.ndarray:
    c, s = math.cos(th / 2.0), math.sin(th / 2.0)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)


def ry_mat(th: float) -> np.ndarray:
    c, s = math.cos(th / 2.0), math.sin(th / 2.0)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def u3_mat(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return np.array(
        [[c, -cmath.exp(1.0j * lam) * s], [cmath.exp(1.0j * phi) * s, cmath.exp(1.0j * (phi + lam)) * c]],
        dtype=np.complex128,
    )


def rzz_mat(th: float) -> np.ndarray:
    e0, e1 = cmath.exp(-0.5j * th), cmath.exp(0.5j * th)
    return np.diag([e0, e1, e1, e0]).astype(np.complex128)


def matrix_to_u3(U: np.ndarray) -> Tuple[float, float, float]:
    """Decompose an arbitrary 2x2 unitary matrix into OpenQASM u3(theta, phi, lambda)."""
    det = np.linalg.det(U)
    V = U / np.sqrt(det)
    a, b, c = su2_zyz(V)
    # Check relative global sign between U/sqrt(det) and Rz(a) Ry(b) Rz(c)
    check = rz_mat(a) @ ry_mat(b) @ rz_mat(c)
    if np.vdot(check.ravel(), V.ravel()).real < 0:
        a += 2.0 * math.pi
    # u3(th, ph, la) = e^{i(ph+la)/2} Rz(ph) Ry(th) Rz(la)
    return b, a, c


def random_u1_gate(rng: np.random.Generator) -> Dict[str, Any]:
    """Sample Haar-random U(1) 2-qubit unitary diag(e^{i alpha}, e^{i beta} V, e^{i gamma})."""
    alpha, beta, gamma = rng.uniform(-math.pi, math.pi, 3).tolist()
    Z_g = rng.normal(size=(2, 2)) + 1.0j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z_g)
    d = np.diag(R)
    Q = Q @ np.diag(np.where(np.abs(d) > 0, d / np.abs(d), 1.0))
    V_su2 = Q / np.sqrt(np.linalg.det(Q))
    G = np.zeros((4, 4), dtype=np.complex128)
    G[0, 0] = cmath.exp(1.0j * alpha)
    G[1:3, 1:3] = cmath.exp(1.0j * beta) * V_su2
    G[3, 3] = cmath.exp(1.0j * gamma)
    return {"alpha": alpha, "beta": beta, "gamma": gamma, "V": V_su2, "G": G}


def u1_to_native_trapped_ion(
    alpha: float,
    beta: float,
    gamma: float,
    V_su2: np.ndarray,
    wires: Tuple[int, int],
) -> List[Tuple[str, Tuple[int, ...], Any]]:
    """Synthesize a U(1) 2-qubit gate into native trapped-ion {u3, rzz} ops (3 RZZs)."""
    i, j = wires
    a, b, c = su2_zyz(V_su2)
    dL, dR = a + math.pi / 2.0, c - math.pi / 2.0
    sign_block = 1 if np.linalg.norm(rz_mat(dL) @ rx_mat(b) @ rz_mat(dR) - V_su2) < 1e-6 else -1
    beta_eff = beta + (math.pi if sign_block < 0 else 0.0)
    S = gamma - alpha
    p0, p1 = 0.5 * (S / 2.0 + dL), 0.5 * (S / 2.0 - dL)
    q0, q1 = 0.5 * (S / 2.0 + dR), 0.5 * (S / 2.0 - dR)
    cxx = b / 4.0
    czz = 0.5 * (beta_eff - 0.5 * (alpha + gamma))

    # G = (Rz(p0)xRz(p1)) rzz(2 czz) (Hy^dag x Hy^dag) rzz(2 cxx) (Hy Hx^dag x ..) rzz(2 cxx) (Hx x Hx)(Rz(q0)xRz(q1))
    Hx = rx_mat(math.pi / 2.0)
    Hy = ry_mat(-math.pi / 2.0)
    u_pre_i = matrix_to_u3(Hx @ rz_mat(q0))
    u_pre_j = matrix_to_u3(Hx @ rz_mat(q1))
    u_mid1 = matrix_to_u3(Hy @ Hx.conj().T)
    u_post_i = matrix_to_u3(rz_mat(p0) @ Hy.conj().T)
    u_post_j = matrix_to_u3(rz_mat(p1) @ Hy.conj().T)

    return [
        ("u3", (i,), u_pre_i),
        ("u3", (j,), u_pre_j),
        ("rzz", (i, j), 2.0 * cxx),
        ("u3", (i,), u_mid1),
        ("u3", (j,), u_mid1),
        ("rzz", (i, j), 2.0 * cxx),
        ("u3", (i,), u_post_i),
        ("u3", (j,), u_post_j),
        ("rzz", (i, j), 2.0 * czz),
    ]


# ==============================================================================
# Circuit Builder & Causal Light-Cone Reduction (Appendix D.1)
# ==============================================================================

def sample_forward_cycle_ops(
    n_qubits: int,
    t_cycles: int,
    graph: Dict[str, Any],
    gate_seed: int = 11685,
) -> List[Tuple[str, Tuple[int, ...], np.ndarray]]:
    """Build forward U(t) as a chronological list of U(1) 1Q Rz and 2Q gates."""
    rng = np.random.default_rng(gate_seed)
    matchings = graph["matchings"]
    d = len(matchings)
    ops: List[Tuple[str, Tuple[int, ...], np.ndarray]] = []
    for cyc in range(t_cycles):
        phases = rng.uniform(-math.pi, math.pi, n_qubits)
        for q in range(n_qubits):
            ops.append(("rz", (q,), float(phases[q])))
        for u, v in matchings[cyc % d]:
            ginfo = random_u1_gate(rng)
            ops.append(("u1", (u, v), ginfo["G"]))
    return ops


def _invert_forward_op(op: Tuple[str, Tuple[int, ...], Any]) -> Tuple[str, Tuple[int, ...], Any]:
    kind, qs, payload = op
    if kind == "rz":
        return ("rz", qs, -float(payload))
    if kind == "u1":
        return ("u1", qs, payload.conj().T)
    if kind == "rzz":
        return ("rzz", qs, -float(payload))
    if kind == "u3":
        th, ph, la = payload
        return ("u3", qs, (-th, -la, -ph))
    if kind == "x":
        return ("x", qs, None)
    if kind == "z":
        return ("z", qs, None)
    raise ValueError(f"Cannot invert op kind={kind}")


def build_echo_ops(
    forward_ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    qb: int,
    qm: int,
    k_order: int = 2,
    light_cone: bool = True,
    phase_mask_s: Optional[Sequence[int]] = None,
) -> List[Tuple[str, Tuple[int, ...], Any]]:
    """Build U(1) folded echo circuit (k=1 -> C^(2), k=2 -> C^(4)) with light cone.

    When ``phase_mask_s`` is given (length N array of integers mod 4), applies
    Appendix B.4's diagonal S^{k_j} conjugation around the final W = U^dag X_B U
    echo to suppress computational-basis coherences and isolate C^(4)_diag.
    """
    if k_order not in (1, 2):
        raise ValueError("k_order must be 1 (C2) or 2 (C4)")

    def _reduced_w(mid_ops: List[Tuple[str, Tuple[int, ...], Any]]) -> List[Tuple[str, Tuple[int, ...], Any]]:
        if not light_cone:
            kept = list(forward_ops)
        else:
            # Backward sweep from B along U^dag ... U: keep gates inside causal cone of B
            cone = {qb}
            kept_rev = []
            for op in reversed(forward_ops):
                if cone.intersection(op[1]):
                    kept_rev.append(op)
                    cone.update(op[1])
            kept = list(reversed(kept_rev))
        inv = [_invert_forward_op(op) for op in reversed(kept)]
        return kept + mid_ops + inv

    w_plain = _reduced_w([("x", (qb,), None)])
    if k_order == 1:
        seq = list(w_plain)
    else:
        if phase_mask_s is not None:
            pre_phi = [("rz", (j,), 0.5 * math.pi * (int(s) % 4)) for j, s in enumerate(phase_mask_s) if int(s) % 4 != 0]
            post_phi = [("rz", (j,), -0.5 * math.pi * (int(s) % 4)) for j, s in enumerate(phase_mask_s) if int(s) % 4 != 0]
            w_second = pre_phi + w_plain + post_phi
        else:
            w_second = list(w_plain)
        seq = w_plain + [("z", (qm,), None)] + w_second

    if not light_cone:
        return seq

    # Final backward causal cone of measurement Z_qm
    cone_m = {qm}
    pruned_rev = []
    for op in reversed(seq):
        if cone_m.intersection(op[1]):
            pruned_rev.append(op)
            cone_m.update(op[1])
    return list(reversed(pruned_rev))


def _su2_from_u1(G: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
    alpha = cmath.phase(G[0, 0])
    gamma = cmath.phase(G[3, 3])
    sub = G[1:3, 1:3]
    det = np.linalg.det(sub)
    beta = 0.5 * cmath.phase(det)
    V_su2 = sub / np.sqrt(det)
    return alpha, beta, gamma, V_su2


def compile_ops_to_trapped_ion(
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    n_qubits: int,
    fuse_1q: bool = True,
) -> List[Tuple[str, Tuple[int, ...], Any]]:
    """Transpile U(1) echo ops to native trapped-ion {x, z, u3, rzz} instructions."""
    native: List[Tuple[str, Tuple[int, ...], Any]] = []
    pending_1q: List[Optional[np.ndarray]] = [None] * n_qubits

    def flush(w: int) -> None:
        if pending_1q[w] is not None:
            mat = pending_1q[w]
            pending_1q[w] = None
            if np.linalg.norm(mat - np.exp(1j * cmath.phase(mat[0, 0])) * I2) > 1e-11:
                native.append(("u3", (w,), matrix_to_u3(mat)))

    def push_1q(w: int, U: np.ndarray) -> None:
        if not fuse_1q:
            native.append(("u3", (w,), matrix_to_u3(U)))
        else:
            pending_1q[w] = U if pending_1q[w] is None else (U @ pending_1q[w])

    for kind, qs, payload in ops:
        if kind == "rz":
            push_1q(qs[0], rz_mat(float(payload)))
        elif kind == "x":
            push_1q(qs[0], PX)
        elif kind == "z":
            push_1q(qs[0], PZ)
        elif kind == "u3":
            push_1q(qs[0], u3_mat(*payload))
        elif kind == "u1":
            alpha, beta, gamma, V_su2 = _su2_from_u1(payload)
            for nk, nqs, npay in u1_to_native_trapped_ion(alpha, beta, gamma, V_su2, (qs[0], qs[1])):
                if nk == "u3":
                    push_1q(nqs[0], u3_mat(*npay))
                elif nk == "rzz":
                    flush(nqs[0])
                    flush(nqs[1])
                    native.append(("rzz", nqs, npay))
        elif kind == "rzz":
            flush(qs[0])
            flush(qs[1])
            native.append(("rzz", qs, float(payload)))
        else:
            raise ValueError(f"Unsupported op kind={kind}")

    for w in range(n_qubits):
        flush(w)
    return native


# ==============================================================================
# OpenQASM 2 I/O & Exact U(1) Symmetry-Gauge Recovery for {u3, rzz} Circuits
# ==============================================================================

_QASM_CONSTS = {"pi": math.pi}


def _eval_angle(expr: str) -> float:
    return float(eval(expr.strip(), {"__builtins__": {}}, _QASM_CONSTS))  # noqa: S307


def export_split_qasm(
    native_ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    graph: Dict[str, Any],
    out_dir: Path,
    k_order: int = 2,
    t_cycles: int = 0,
    z_psi: int = 1,
    qs: Optional[Sequence[int]] = None,
) -> Path:
    """Export split OpenQASM 2 circuit matching Zenodo ``10.5281/zenodo.24906483``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    N = graph["n_qubits"]
    q_list = list(qs) if qs is not None else list(range(N if z_psi == 1 else N + 1))

    body_lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{N}];"]
    for kind, wires, payload in native_ops:
        if kind == "u3":
            th, ph, la = payload
            body_lines.append(f"u3({th:.16g},{ph:.16g},{la:.16g}) q[{wires[0]}];")
        elif kind == "rzz":
            body_lines.append(f"rzz({float(payload):.16g}) q[{wires[0]}],q[{wires[1]}];")
        elif kind == "rz":
            body_lines.append(f"rz({float(payload):.16g}) q[{wires[0]}];")
        elif kind == "x":
            body_lines.append(f"x q[{wires[0]}];")
        elif kind == "z":
            body_lines.append(f"z q[{wires[0]}];")
    (out_dir / "body.qasm").write_text("\n".join(body_lines) + "\n", encoding="utf-8")

    meta_charges = {}
    for q in q_list:
        if q == N and z_psi == 1:
            continue
        cq = charge_qubits_for_q(graph, q, z_psi=z_psi)
        meta_charges[str(q)] = {"charge_qubits": cq}
        l1 = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{N}];"]
        for w in cq:
            l1.append(f"x q[{w}];")
        (out_dir / f"layer1_q{q:02d}.qasm").write_text("\n".join(l1) + "\n", encoding="utf-8")

    meta = {
        "n_qubits": N,
        "qm": graph["qm"],
        "qb": graph["qb"],
        "k": k_order,
        "t": t_cycles,
        "degree": graph["degree"],
        "topology": graph["topology"],
        "z_psi": z_psi,
        "rzz_count": sum(1 for k, _, _ in native_ops if k == "rzz"),
        "u3_count": sum(1 for k, _, _ in native_ops if k == "u3"),
        "charges": meta_charges,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def parse_qasm_ops(qasm_text: str) -> Tuple[int, List[Tuple[str, Tuple[int, ...], Any]]]:
    """Parse OpenQASM 2 body/layer text into (n_qubits, op list)."""
    n_qubits = 0
    ops: List[Tuple[str, Tuple[int, ...], Any]] = []
    for raw in qasm_text.splitlines():
        ln = raw.split("//", 1)[0].strip()
        if not ln or ln.startswith(("OPENQASM", "include", "creg", "barrier")):
            continue
        m_qreg = re.match(r"qreg\s+q\[(\d+)\]\s*;", ln)
        if m_qreg:
            n_qubits = max(n_qubits, int(m_qreg.group(1)))
            continue
        m_u3 = re.match(r"u(?:3)?\(([^)]+)\)\s+q\[(\d+)\]\s*;", ln)
        if m_u3:
            args = tuple(_eval_angle(x) for x in m_u3.group(1).split(","))
            if len(args) != 3:
                raise ValueError(f"Expected 3 args in {ln}")
            ops.append(("u3", (int(m_u3.group(2)),), args))
            continue
        m_1q = re.match(r"(rz|rx|ry)\(([^)]+)\)\s+q\[(\d+)\]\s*;", ln)
        if m_1q:
            gname, ang, w = m_1q.group(1), _eval_angle(m_1q.group(2)), int(m_1q.group(3))
            if gname == "rz":
                ops.append(("u3", (w,), (0.0, 0.0, ang)))
            elif gname == "rx":
                ops.append(("u3", (w,), (ang, -math.pi / 2.0, math.pi / 2.0)))
            else:
                ops.append(("u3", (w,), (ang, 0.0, 0.0)))
            continue
        m_p1 = re.match(r"(x|y|z|h|s|sdg|t|tdg)\s+q\[(\d+)\]\s*;", ln)
        if m_p1:
            gname, w = m_p1.group(1), int(m_p1.group(2))
            if gname == "x":
                ops.append(("x", (w,), None))
            elif gname == "z":
                ops.append(("z", (w,), None))
            elif gname == "y":
                ops.append(("u3", (w,), (math.pi, math.pi / 2.0, math.pi / 2.0)))
            elif gname == "h":
                ops.append(("u3", (w,), (math.pi / 2.0, 0.0, math.pi)))
            elif gname == "s":
                ops.append(("u3", (w,), (0.0, 0.0, math.pi / 2.0)))
            elif gname == "sdg":
                ops.append(("u3", (w,), (0.0, 0.0, -math.pi / 2.0)))
            elif gname == "t":
                ops.append(("u3", (w,), (0.0, 0.0, math.pi / 4.0)))
            elif gname == "tdg":
                ops.append(("u3", (w,), (0.0, 0.0, -math.pi / 4.0)))
            continue
        m_rzz = re.match(r"rzz\(([^)]+)\)\s+q\[(\d+)\]\s*,\s*q\[(\d+)\]\s*;", ln)
        if m_rzz:
            th = _eval_angle(m_rzz.group(1))
            i, j = int(m_rzz.group(2)), int(m_rzz.group(3))
            ops.append(("rzz", (min(i, j), max(i, j)), th))
            continue
        raise ValueError(f"Unsupported OpenQASM 2 instruction: {ln}")
    return n_qubits, ops


def _diag_to_z(H: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vals, vecs = np.linalg.eigh(H)
    L = np.column_stack([vecs[:, 1], vecs[:, 0]])
    return L, vals


def _try_u1_block(K: np.ndarray, Pi: np.ndarray, Pj: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    Gtilde = K @ np.kron(Pi, Pj)
    M = Gtilde @ ZTOT @ Gtilde.conj().T
    M4 = M.reshape(2, 2, 2, 2)
    Hi = 0.5 * np.trace(M4, axis1=1, axis2=3)
    Hj = 0.5 * np.trace(M4, axis1=0, axis2=2)
    Li, vi = _diag_to_z(Hi)
    Lj, vj = _diag_to_z(Hj)
    if (
        abs(vi[1] - 1.0) < 1e-6
        and abs(vi[0] + 1.0) < 1e-6
        and abs(vj[1] - 1.0) < 1e-6
        and abs(vj[0] + 1.0) < 1e-6
    ):
        Gsym = np.kron(Li.conj().T, Lj.conj().T) @ Gtilde
        if np.linalg.norm(Gsym @ ZTOT - ZTOT @ Gsym) < 1e-6:
            return Li, Lj, Gsym
    return None


def recover_u1_blocks_from_ops(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
) -> Tuple[List[Tuple[str, Tuple[int, int], np.ndarray]], List[np.ndarray]]:
    """Recover U(1)-conserving 2Q blocks and <= 2 dQ=+-1 butterfly blocks from transpiled ops.

    Follows wire gauge frames P_w in U(2) through consecutive DAG pairs (i, j) so that
    arbitrary Qiskit-compiled ``{u3, rzz}`` OTOC circuits (like BlueQubit's Zenodo N34/N64
    circuits) execute identically in strict Hamming-weight sectors without ever populating
    off-sector states.
    """
    N = int(n_qubits)
    pending = [I2.copy() for _ in range(N)]
    active: List[Optional[Tuple[int, int]]] = [None] * N
    pair_U: Dict[Tuple[int, int], np.ndarray] = {}
    blocks: List[Tuple[Tuple[int, int], np.ndarray]] = []

    def close_w(w: int) -> None:
        p = active[w]
        if p is not None:
            blocks.append((p, pair_U.pop(p)))
            active[p[0]] = None
            active[p[1]] = None

    for kind, qs, payload in ops:
        if kind in ("u3", "rz", "x", "z"):
            w = qs[0]
            if kind == "u3":
                mat = u3_mat(*payload)
            elif kind == "rz":
                mat = rz_mat(float(payload))
            elif kind == "x":
                mat = PX
            else:
                mat = PZ
            pending[w] = mat @ pending[w]
        elif kind == "rzz":
            i, j = min(qs[0], qs[1]), max(qs[0], qs[1])
            p = (i, j)
            if active[i] != p:
                close_w(i)
            if active[j] != p:
                close_w(j)
            Uloc = np.kron(pending[i], pending[j])
            pending[i] = I2.copy()
            pending[j] = I2.copy()
            if p not in pair_U:
                active[i] = active[j] = p
                pair_U[p] = rzz_mat(float(payload)) @ Uloc
            else:
                pair_U[p] = rzz_mat(float(payload)) @ Uloc @ pair_U[p]
        elif kind == "u1":
            i, j = qs[0], qs[1]
            # Order preserved relative to G = payload on (i, j)
            close_w(i)
            close_w(j)
            Uloc = np.kron(pending[i], pending[j])
            pending[i] = I2.copy()
            pending[j] = I2.copy()
            Gmat = payload if qs[0] < qs[1] else np.kron(I2, I2)  # swap if needed
            if qs[0] > qs[1]:
                perm = [0, 2, 1, 3]
                Gmat = payload[np.ix_(perm, perm)]
            blocks.append(((min(i, j), max(i, j)), Gmat @ Uloc))
        else:
            raise ValueError(f"Unsupported op kind={kind}")

    for w in range(N):
        close_w(w)

    P = [I2.copy() for _ in range(N)]
    sym_blocks: List[Tuple[str, Tuple[int, int], np.ndarray]] = []
    for idx, ((i, j), K) in enumerate(blocks):
        res = _try_u1_block(K, P[i], P[j])
        if res is not None:
            Li, Lj, Gsym = res
            P[i], P[j] = Li, Lj
            sym_blocks.append(("u1", (i, j), Gsym))
            continue

        # Butterfly dQ = +-1 block: Gtilde (Z x Z) Gtilde^dag = -(Li Z Li^dag) x (Lj Z Lj^dag)
        Gtilde = K @ np.kron(P[i], P[j])
        negW4 = (-(Gtilde @ ZZ @ Gtilde.conj().T)).reshape(2, 2, 2, 2)
        best_Hi, best_norm = None, 0.0
        for pj in (I2, PX, PY, PZ):
            sl = 0.5 * np.einsum("aubv,vu->ab", negW4, pj)
            for ph in (1.0, 1.0j):
                cand = 0.5 * (sl / ph + (sl / ph).conj().T)
                nm = float(np.linalg.norm(cand))
                if nm > best_norm:
                    best_norm = nm
                    best_Hi = cand
        assert best_Hi is not None
        Li0, _ = _diag_to_z(best_Hi)
        Hi_u = Li0 @ PZ @ Li0.conj().T
        Hj_u = 0.5 * np.einsum("ba,aubv->uv", Hi_u, negW4)
        Lj0, _ = _diag_to_z(Hj_u)

        chosen = None
        for fi, fj in ((I2, I2), (PX, PX), (I2, PX), (PX, I2)):
            Li = Li0 @ fi
            Lj = Lj0 @ fj
            Gsym = np.kron(Li.conj().T, Lj.conj().T) @ Gtilde
            if (
                np.max(np.abs(Gsym[np.ix_([0, 3], [0, 3])])) > 1e-6
                or np.max(np.abs(Gsym[np.ix_([1, 2], [1, 2])])) > 1e-6
            ):
                continue
            Ptest = list(P)
            Ptest[i] = Li
            Ptest[j] = Lj
            valid = True
            for w in (i, j):
                for idx2 in range(idx + 1, len(blocks)):
                    (i2, j2), K2 = blocks[idx2]
                    if w in (i2, j2):
                        if _try_u1_block(K2, Ptest[i2], Ptest[j2]) is None:
                            valid = False
                        break
            if valid:
                chosen = (Li, Lj, Gsym)
                break
        if chosen is None:
            raise RuntimeError(f"Failed U(1)+butterfly gauge recovery at block {idx} {(i, j)}")
        Li, Lj, Gsym = chosen
        P[i], P[j] = Li, Lj
        sym_blocks.append(("dq1", (i, j), Gsym))

    U_final = [pending[w] @ P[w] for w in range(N)]
    return sym_blocks, U_final


# ==============================================================================
# Simulation Backends
# ==============================================================================

def _need_qrack() -> None:
    if not HAVE_QRACK:
        sys.exit(f"PyQrack not importable: {_QRACK_ERR}")


def _bind_qrack_devices(sim: Any, gpu_devices: Optional[Sequence[int]], gpu: bool = False) -> None:
    """Pin a PyQrack simulator instance to 1 OpenCL device (set_device) or >=2 devices (set_device_list)."""
    if not gpu or not gpu_devices:
        return
    devs = [int(d) for d in gpu_devices]
    try:
        if len(devs) == 1 and hasattr(sim, "set_device"):
            sim.set_device(devs[0])
        elif len(devs) >= 2 and hasattr(sim, "set_device_list"):
            sim.set_device_list(devs)
    except Exception:  # noqa: BLE001
        pass


def _make_qrack_sim(
    n_qubits: int,
    gpu: bool = False,
    bdd: bool = False,
    sdrp: float = 0.0,
    gpu_devices: Optional[Sequence[int]] = None,
) -> "QrackSimulator":
    """Construct QrackSimulator matching timemachine_qrack (no TensorNetwork on folds)."""
    _need_qrack()
    sim = QrackSimulator.__new__(QrackSimulator)
    sim.is_pure_stabilizer = False
    sd = not bdd
    is_sd_multi = bool(sd and gpu and gpu_devices and len(gpu_devices) >= 2)
    sim.sid = Qrack.qrack_lib.init_count_type(
        int(n_qubits),
        False,       # is_tensor_network (explicitly disabled on deep folded circuits)
        is_sd_multi, # is_schmidt_decompose_multi
        bool(sd),    # is_schmidt_decompose
        False,       # is_stabilizer_hybrid
        bool(bdd),   # is_binary_decision_tree
        True,        # is_paged
        False,       # noise > 0
        True,        # is_cpu_gpu_hybrid
        bool(gpu),   # is_gpu
        False,       # is_host_pointer
        False,       # is_sparse
    )
    sim._throw_if_error()
    _bind_qrack_devices(sim, gpu_devices, gpu=bool(gpu))
    if sdrp > 0.0:
        sim.set_sdrp(float(sdrp))
    return sim


def _apply_op_qrack(sim: Any, kind: str, qs: Tuple[int, ...], payload: Any) -> None:
    if kind == "x":
        sim.x(qs[0])
    elif kind == "z":
        sim.z(qs[0])
    elif kind == "rz":
        sim.r(Pauli.PauliZ, float(payload), qs[0])
    elif kind == "u3":
        th, ph, la = payload
        sim.u(qs[0], float(th), float(ph), float(la))
    elif kind == "rzz":
        i, j = qs
        th = float(payload)
        if hasattr(sim, "phase_parity"):
            sim.phase_parity(th, [i, j])
        else:
            sim.mcx([i], j)
            sim.mtrx([cmath.exp(-0.5j * th), 0.0, 0.0, cmath.exp(0.5j * th)], j)
            sim.mcx([i], j)
    elif kind == "u1":
        # Execute via native {u3, rzz} or decomposed gate
        alpha, beta, gamma, V_su2 = _su2_from_u1(payload)
        for nk, nqs, npay in u1_to_native_trapped_ion(alpha, beta, gamma, V_su2, (qs[0], qs[1])):
            _apply_op_qrack(sim, nk, nqs, npay)
    else:
        raise ValueError(f"Unsupported gate op {kind} for PyQrack")


_ACE_LINEAGE: Dict[str, Any] = {}
_ACE_GEOM_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
_ACE_GEOM_ENUM_CACHE: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}


def _colocate_ace_authority(self: Any, lq1: Any, hq1: Any, lq2: Any, hq2: Any) -> None:
    """Co-located boundary authority update (ported from nighthawk_qrack.py)."""
    peers = self.__dict__.setdefault("_seam_partners", collections.defaultdict(set))
    if len(hq1) > 1 and len(hq2) > 1 and lq1 is not None and lq2 is not None:
        peers[lq1].add(lq2)
        peers[lq2].add(lq1)
    for lq, hq in ((lq1, hq1), (lq2, hq2)):
        if lq is None or len(hq) < 2 or lq not in getattr(self, "_authority", {}):
            continue
        sims = {hq[i][0] for i in self._authority[lq]}
        for peer in sorted(peers.get(lq, ())):
            hp = self._unpack(peer)
            new = {j for j, b in enumerate(hp) if b[0] in sims}
            if new and new != set(self._authority.get(peer, range(len(hp)))):
                self._authority[peer] = new


def _install_ace_authority_rule(rule: str) -> None:
    """Select ACE boundary repetition-code authority rule ('colocated' or 'lineage')."""
    try:
        from pyqrack import qrack_ace_backend as qab
    except Exception:
        return
    cls = qab.QrackAceBackend
    if "orig" not in _ACE_LINEAGE:
        if not hasattr(cls, "_update_lineage"):
            return
        _ACE_LINEAGE["orig"] = cls._update_lineage
    orig = _ACE_LINEAGE["orig"]
    if rule == "lineage":
        cls._update_lineage = orig
        return
    if rule != "colocated":
        raise ValueError(f"Unknown ACE authority rule '{rule}'")

    def colocated(self: Any, lq1: Any, hq1: Any, lq2: Any, hq2: Any) -> None:
        orig(self, lq1, hq1, lq2, hq2)
        if getattr(self, "is_boundary_repetition_code", False) and not getattr(self, "_in_gadget_capture", False):
            _colocate_ace_authority(self, lq1, hq1, lq2, hq2)

    cls._update_lineage = colocated


_ACE_INIT_PARAMS: Optional[set] = None


def _make_ace_sim(n_qubits: int, **kwargs: Any) -> Any:
    """Construct QrackAceBackend passing only parameters supported by the installed PyQrack version."""
    global _ACE_INIT_PARAMS
    _need_qrack()
    if QrackAceBackend is None:
        raise RuntimeError("QrackAceBackend is unavailable in the installed PyQrack build")
    if _ACE_INIT_PARAMS is None:
        _ACE_INIT_PARAMS = set(inspect.signature(QrackAceBackend.__init__).parameters)
    filtered = {k: v for k, v in kwargs.items() if k in _ACE_INIT_PARAMS}
    return QrackAceBackend(int(n_qubits), **filtered)


def _ace_register_sites(n_qubits: int, topology: str = "rrg", ace_max_width: int = 0) -> int:
    """Pad hole-punched Nighthawk subgrids to their 2D 8x8 / 9x9 ACE registers when the width cap allows."""
    nq = int(n_qubits)
    cap = int(ace_max_width or 0)
    if topology == "nighthawk61" and 49 < nq <= 64 and (cap <= 0 or cap >= 22):
        return 64
    if topology == "nighthawk78" and 64 < nq <= 81 and (cap <= 0 or cap >= 25):
        return 81
    return nq


def _inspect_ace_layout(
    n_sites: int,
    lrc: int,
    lrr: int,
    eff_torus: bool,
    is_1d: bool,
    ace_error_detection: bool,
    ace_boundary_rep: bool,
    ace_crossbars: bool,
) -> Tuple[Tuple[Tuple[Tuple[int, int], ...], ...], Dict[str, Any]]:
    sim = _make_ace_sim(
        int(n_sites),
        long_range_columns=int(lrc),
        long_range_rows=int(lrr),
        is_torus=bool(eff_torus),
        is_1d_chain=bool(is_1d),
        is_gpu=False,
        is_error_detection=bool(ace_error_detection),
        is_boundary_repetition_code=bool(ace_boundary_rep),
        use_crossbars=bool(ace_crossbars),
    )
    unpack = [tuple(tuple(int(x) for x in e) for e in sim._unpack(lq)) for lq in range(int(n_sites))]
    sims_list = getattr(sim, "sim", None)
    if sims_list:
        widths = sorted((int(x.num_qubits()) for x in sims_list), reverse=True)
    else:
        cnts = collections.Counter(sid for u in unpack for sid, _ in u)
        widths = sorted(cnts.values(), reverse=True)
    bnd_sites = frozenset(lq for lq, u in enumerate(unpack) if len(u) > 1)
    bnd = len(bnd_sites)
    patch_map = collections.Counter(sid for u in unpack for sid, _ in u)
    if bnd > 0 and len(patch_map) > 1:
        patches = len(patch_map) - (1 if ace_crossbars else 0)
    else:
        patches = len(patch_map)
    widest = max(widths) if widths else int(n_sites)
    ratio = (int(n_sites) - bnd) / bnd if bnd > 0 else 0.0
    cmap = frozenset(sim.get_logical_coupling_map())
    info = {
        "ace_sites": int(n_sites),
        "lrc": int(lrc),
        "lrr": int(lrr),
        "is_torus": bool(eff_torus),
        "is_1d_chain": bool(is_1d),
        "patches": max(1, int(patches)),
        "widths": list(widths),
        "widest_patch": int(widest),
        "boundary_qubits": int(bnd),
        "bulk_to_boundary": float(ratio),
        "bnd_sites": bnd_sites,
        "site_sims": [frozenset(sid for sid, _ in u) for u in unpack],
        "cmap": cmap,
    }
    return tuple(unpack), info


def enumerate_ace_geometries(
    n_qubits: int,
    topology: str = "rrg",
    ace_lrc: int = 0,
    ace_lrr: int = 0,
    ace_torus: bool = False,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    ace_crossbars: bool = True,
    ace_max_width: int = 0,
) -> List[Dict[str, Any]]:
    """Enumerate distinct QrackAceBackend layouts across the register's (lrc, lrr) space."""
    _need_qrack()
    is_1d = topology == "ring1d"
    eff_torus = True if (is_1d and not ace_torus and ace_lrc == 0) else bool(ace_torus)
    n_sites = _ace_register_sites(n_qubits, topology=topology, ace_max_width=ace_max_width)
    if ace_lrc > 0 and ace_lrr > 0:
        _, info = _inspect_ace_layout(
            n_sites, ace_lrc, ace_lrr, eff_torus, is_1d, ace_error_detection, ace_boundary_rep, ace_crossbars
        )
        return [info]

    ekey = (int(n_sites), is_1d, eff_torus, bool(ace_error_detection), bool(ace_boundary_rep), bool(ace_crossbars))
    if ekey in _ACE_GEOM_ENUM_CACHE:
        return _ACE_GEOM_ENUM_CACHE[ekey]

    if is_1d:
        cand_pairs = [(c, 1) for c in range(2, min(n_sites, 16) + 1)] + [(2, 2)]
    else:
        try:
            probe = _make_ace_sim(
                int(n_sites),
                is_torus=bool(eff_torus),
                is_1d_chain=False,
                is_gpu=False,
                is_error_detection=bool(ace_error_detection),
                is_boundary_repetition_code=bool(ace_boundary_rep),
                use_crossbars=bool(ace_crossbars),
            )
            C = max(2, int(probe.get_row_length()))
            R = max(1, int(probe.get_column_length()))
            del probe
        except Exception:  # noqa: BLE001
            C = R = min(10, max(2, n_sites))
        cs = range(1, min(C, 36) + 1) if R == 1 else range(1, min(C, 14) + 1)
        rs = range(1, min(R, 14) + 1)
        cand_pairs = sorted(((c, r) for r in rs for c in cs), key=lambda cr: (cr[0] + cr[1], cr[0], cr[1]))

    rows: List[Dict[str, Any]] = []
    seen: set = set()
    for lrc, lrr in cand_pairs:
        try:
            sig, info = _inspect_ace_layout(
                n_sites, lrc, lrr, eff_torus, is_1d, ace_error_detection, ace_boundary_rep, ace_crossbars
            )
            if sig not in seen:
                seen.add(sig)
                rows.append(info)
        except Exception:  # noqa: BLE001
            continue

    _ACE_GEOM_ENUM_CACHE[ekey] = rows
    return rows


def select_ace_geometry(
    n_qubits: int,
    topology: str = "rrg",
    ace_lrc: int = 0,
    ace_lrr: int = 0,
    ace_torus: bool = False,
    ace_max_width: int = 28,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    ace_crossbars: bool = True,
) -> Dict[str, Any]:
    """Select an ACE multi-patch (lrc, lrr) layout minimizing seam couplers within ace_max_width."""
    _need_qrack()
    is_1d = topology == "ring1d"
    eff_torus = True if (is_1d and not ace_torus and ace_lrc == 0) else bool(ace_torus)
    n_sites = _ace_register_sites(n_qubits, topology=topology, ace_max_width=ace_max_width)
    key = (
        int(n_qubits),
        int(n_sites),
        is_1d,
        ace_lrc,
        ace_lrr,
        eff_torus,
        ace_max_width,
        ace_error_detection,
        ace_boundary_rep,
        ace_crossbars,
    )
    if key in _ACE_GEOM_CACHE:
        return _ACE_GEOM_CACHE[key]

    rows = enumerate_ace_geometries(
        n_qubits,
        topology=topology,
        ace_lrc=ace_lrc,
        ace_lrr=ace_lrr,
        ace_torus=ace_torus,
        ace_error_detection=ace_error_detection,
        ace_boundary_rep=ace_boundary_rep,
        ace_crossbars=ace_crossbars,
        ace_max_width=ace_max_width,
    )

    best: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    fallback: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    for info in rows:
        patches = info["patches"]
        bnd = info["boundary_qubits"]
        widest = info["widest_patch"]
        ratio = info["bulk_to_boundary"]
        lrc, lrr = info["lrc"], info["lrr"]
        is_multi = 1 if (patches >= 2 and bnd > 0) else 0
        fb_score = (is_multi, -abs(widest - ace_max_width), -widest, ratio, -lrc, -lrr)
        if fallback is None or fb_score > fallback[0]:
            fallback = (fb_score, info)
        if ace_lrc > 0 and ace_lrr > 0:
            best = ((1,), info)
            break
        if is_multi and (ace_max_width <= 0 or widest <= ace_max_width):
            sc = (ratio, -abs(patches - 2), -widest, -lrc, -lrr)
            if best is None or sc > best[0]:
                best = (sc, info)

    chosen = best[1] if best is not None else (fallback[1] if fallback is not None else None)
    if chosen is None:
        raise RuntimeError(f"Failed to configure QrackAceBackend for n_qubits={n_qubits}")
    _ACE_GEOM_CACHE[key] = chosen
    return chosen


def plan_otoc_ace(
    n_qubits: int,
    topology: str = "rrg",
    ace_max_width: int = 28,
    ace_lrc: int = 0,
    ace_lrr: int = 0,
    ace_torus: bool = False,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    vram_gb: Optional[float] = None,
    n_gpus: int = 1,
    vram_gbs: Optional[Sequence[float]] = None,
    gtt_gb: float = 0.0,
    host_gb: Optional[float] = None,
    max_alloc_gb: Optional[float] = None,
    ab: Optional[int] = None,
) -> Dict[str, Any]:
    """Plan QrackAceBackend multi-patch layouts against VRAM/GTT or host RAM budgets without allocating dense statevectors."""
    n_sites = _ace_register_sites(n_qubits, topology=topology, ace_max_width=ace_max_width)
    raw_rows = enumerate_ace_geometries(
        n_qubits,
        topology=topology,
        ace_lrc=ace_lrc,
        ace_lrr=ace_lrr,
        ace_torus=ace_torus,
        ace_error_detection=ace_error_detection,
        ace_boundary_rep=ace_boundary_rep,
        ace_crossbars=True,
        ace_max_width=ace_max_width,
    )
    cap_w = int(ace_max_width) if ace_max_width and ace_max_width > 0 else int(n_sites)
    vlist = [float(v) for v in vram_gbs] if vram_gbs else []
    has_gpu_budget = (vram_gb is not None) or bool(vlist)
    eff_vram_gb = float(vram_gb) if vram_gb is not None else (min(vlist) if vlist else None)
    eff_n_gpus = len(vlist) if vlist else max(1, int(n_gpus))
    candidates: List[Dict[str, Any]] = []
    best_fit: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    best_any: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None

    for info in raw_rows:
        widths = list(info["widths"])
        widest = int(info["widest_patch"])
        patches = int(info["patches"])
        bnd = int(info["boundary_qubits"])
        is_multi = patches >= 2 and bnd > 0
        dense_gib = round(dense_gb(widths, ab), 4)
        compose_gib = (0.5 * patch_gib(max(widths), ab)) if widths else 0.0
        host_gib = round(dense_gib + compose_gib + HOST_OVERHEAD_GIB, 4)
        gpu_split = (
            die_split_multi(
                widths,
                float(eff_vram_gb),
                float(gtt_gb),
                n_gpus=eff_n_gpus,
                max_alloc_gb=max_alloc_gb,
                ab=ab,
                vram_gbs=vlist or None,
            )
            if has_gpu_budget and eff_vram_gb is not None
            else None
        )
        ctx_gib = round(OPENCL_CONTEXT_GIB * max(1, int(gpu_split["active_gpus"])), 4) if gpu_split is not None else 0.0
        mem_ok = bool(gpu_split["fits"]) if gpu_split is not None else (host_gb is None or host_gib <= float(host_gb))
        width_ok = widest <= cap_w
        fits = bool(is_multi and mem_ok and width_ok)
        row = {
            "ace_sites": int(info.get("ace_sites", n_sites)),
            "lrc": int(info["lrc"]),
            "lrr": int(info["lrr"]),
            "is_torus": bool(info["is_torus"]),
            "patches": patches,
            "widths": widths,
            "widest_patch": widest,
            "boundary_qubits": bnd,
            "bulk_to_boundary": round(float(info["bulk_to_boundary"]), 4),
            "dense_gib": dense_gib,
            "context_gib": ctx_gib,
            "host_gib": host_gib,
            "gpu_split": gpu_split,
            "mem_gib": round(gpu_split["total"] + ctx_gib, 4) if gpu_split is not None else host_gib,
            "fits": fits,
        }
        candidates.append(row)
        rank = (1 if is_multi else 0, float(info["bulk_to_boundary"]), -abs(patches - 2), -widest, -row["lrc"], -row["lrr"])
        if fits and (best_fit is None or rank > best_fit[0]):
            best_fit = (rank, row)
        fb_rank = (1 if is_multi else 0, -abs(widest - cap_w), -widest, float(info["bulk_to_boundary"]), -row["lrc"], -row["lrr"])
        if best_any is None or fb_rank > best_any[0]:
            best_any = (fb_rank, row)

    chosen = best_fit[1] if best_fit is not None else (best_any[1] if best_any is not None else None)
    if chosen is None:
        raise RuntimeError(f"No ACE layouts found for n_qubits={n_qubits}")
    return {
        "engine": "ace",
        "n_qubits": int(n_qubits),
        "ace_sites": int(chosen["ace_sites"]),
        "topology": topology,
        "ace_max_width": cap_w,
        "ace_error_detection": bool(ace_error_detection),
        "ace_boundary_rep": bool(ace_boundary_rep),
        "n_gpus": eff_n_gpus if has_gpu_budget else 0,
        "active_gpus": int(chosen["gpu_split"]["active_gpus"]) if chosen["gpu_split"] is not None else 0,
        "fits": bool(best_fit is not None),
        "lrc": chosen["lrc"],
        "lrr": chosen["lrr"],
        "patches": chosen["patches"],
        "widths": chosen["widths"],
        "widest_patch": chosen["widest_patch"],
        "boundary_qubits": chosen["boundary_qubits"],
        "bulk_to_boundary": chosen["bulk_to_boundary"],
        "dense_gib": chosen["dense_gib"],
        "context_gib": chosen["context_gib"],
        "host_gib": chosen["host_gib"],
        "gpu_split": chosen["gpu_split"],
        "mem_gib": chosen["mem_gib"],
        "selected": chosen,
        "candidates": sorted(candidates, key=lambda c: (c["widest_patch"], -c["bulk_to_boundary"], c["lrc"], c["lrr"])),
    }


def place_qubits_on_ace(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    cmap: frozenset,
    bnd_sites: frozenset,
    mode: str = "anneal",
    seed: int = 42,
    n_sites: Optional[int] = None,
) -> List[int]:
    """Map logical qubits to ACE sites, optionally via 2-opt annealing over all register sites (incl. dummy holes)."""
    if mode == "natural":
        return list(range(n_qubits))
    coup_w: Dict[Tuple[int, int], int] = collections.Counter()
    for kind, qs, _ in ops:
        if kind in ("rzz", "u1") and len(qs) == 2 and qs[0] != qs[1]:
            u, v = (qs[0], qs[1]) if qs[0] < qs[1] else (qs[1], qs[0])
            coup_w[(u, v)] += 1
    if not coup_w:
        return list(range(n_qubits))

    total_sites = max(int(n_qubits), int(n_sites or n_qubits))
    adj_w: List[List[Tuple[int, int]]] = [[] for _ in range(total_sites)]
    for (u, v), w in coup_w.items():
        adj_w[u].append((v, w))
        adj_w[v].append((u, w))

    q_to_s = list(range(total_sites))

    def _edge_cost(sa: int, sb: int) -> int:
        c = 0 if (sa, sb) in cmap else 1000
        if sa in bnd_sites:
            c += 12
        if sb in bnd_sites:
            c += 12
        return c

    def _node_cost(q: int, sq: int, override_q: int = -1, override_sq: int = -1) -> int:
        tot = 0
        for nb, w in adj_w[q]:
            s_nb = override_sq if nb == override_q else q_to_s[nb]
            tot += w * _edge_cost(sq, s_nb)
        return tot

    rng = np.random.default_rng(seed)
    nodes = [q for q in range(n_qubits) if adj_w[q]]
    if len(nodes) < 2 and total_sites <= n_qubits:
        return q_to_s[:n_qubits]

    for _ in range(max(1200, 40 * total_sites)):
        u = int(nodes[int(rng.integers(len(nodes)))])
        v = int(rng.integers(total_sites))
        if u == v:
            continue
        su, sv = q_to_s[u], q_to_s[v]
        before = _node_cost(u, su) + _node_cost(v, sv, u, su)
        after = _node_cost(u, sv, v, su) + _node_cost(v, su, u, sv)
        if after < before:
            q_to_s[u], q_to_s[v] = sv, su
    return q_to_s[:n_qubits]


def _shortest_cmap_path(cmap: frozenset, n_sites: int, src: int, dst: int) -> Optional[List[int]]:
    if src == dst:
        return [src]
    adj: List[List[int]] = [[] for _ in range(n_sites)]
    for a, b in cmap:
        if 0 <= a < n_sites and 0 <= b < n_sites and a != b:
            adj[a].append(b)
    prev = [-1] * n_sites
    prev[src] = src
    dq: collections.deque[int] = collections.deque([src])
    while dq:
        cur = dq.popleft()
        if cur == dst:
            path = []
            while True:
                path.append(cur)
                if cur == src:
                    break
                cur = prev[cur]
            path.reverse()
            return path
        for nxt in adj[cur]:
            if prev[nxt] == -1:
                prev[nxt] = cur
                dq.append(nxt)
    return None


def run_otoc_ace(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    init_qubits: Sequence[int],
    qm: int,
    z_psi: int = 1,
    gpu: bool = False,
    ace_max_width: int = 28,
    ace_lrc: int = 0,
    ace_lrr: int = 0,
    ace_torus: bool = False,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    ace_authority: str = "colocated",
    ace_layout: str = "anneal",
    topology: str = "rrg",
    seed: int = 42,
    gpu_devices: Optional[Sequence[int]] = None,
    vram_gbs: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run OTOC circuit on PyQrack QrackAceBackend with annealed site placement & seam cut-load stats."""
    _need_qrack()
    t0 = time.perf_counter()
    if ace_boundary_rep:
        _install_ace_authority_rule(ace_authority)
    else:
        _install_ace_authority_rule("lineage")

    # Compile any uncompiled u1 blocks into native {u3, rzz}
    nat_ops = compile_ops_to_trapped_ion(ops, n_qubits) if any(k == "u1" for k, _, _ in ops) else ops
    geom = select_ace_geometry(
        n_qubits,
        topology=topology,
        ace_lrc=ace_lrc,
        ace_lrr=ace_lrr,
        ace_torus=ace_torus,
        ace_max_width=ace_max_width,
        ace_error_detection=ace_error_detection,
        ace_boundary_rep=ace_boundary_rep,
        ace_crossbars=True,
    )
    n_sites = int(geom.get("ace_sites", n_qubits))
    q_to_s = place_qubits_on_ace(
        n_qubits,
        nat_ops,
        geom["cmap"],
        geom["bnd_sites"],
        mode=ace_layout,
        seed=seed,
        n_sites=n_sites,
    )

    sim = _make_ace_sim(
        int(n_sites),
        long_range_columns=int(geom["lrc"]),
        long_range_rows=int(geom["lrr"]),
        is_torus=bool(geom["is_torus"]),
        is_1d_chain=bool(geom["is_1d_chain"]),
        is_gpu=bool(gpu),
        is_error_detection=bool(ace_error_detection),
        is_boundary_repetition_code=bool(ace_boundary_rep),
        use_crossbars=True,
    )
    patch_gpu_map: List[int] = []
    if gpu and gpu_devices and hasattr(sim, "sim") and getattr(sim, "sim", None):
        patch_sims = list(sim.sim)
        patch_widths = list(geom.get("widths", []))
        if len(patch_widths) == len(patch_sims):
            patch_gpu_map = _assign_sims_to_gpus(patch_widths, list(gpu_devices), vram_gbs=vram_gbs)
        else:
            devs_list = [int(d) for d in gpu_devices]
            patch_gpu_map = [devs_list[i % len(devs_list)] for i in range(len(patch_sims))]
        for ps, dev_id in zip(patch_sims, patch_gpu_map):
            _bind_qrack_devices(ps, [dev_id], gpu=True)
    cmap = geom["cmap"]
    bnd_sites = geom["bnd_sites"]
    site_sims = geom["site_sims"]
    route_cache: Dict[Tuple[int, int], Optional[List[int]]] = {}

    def _is_seam_pair(sa: int, sb: int) -> bool:
        return (sa in bnd_sites) or (sb in bnd_sites) or not bool(site_sims[sa] & site_sims[sb])

    for q in init_qubits:
        sim.x(q_to_s[q])

    seam_rzz = 0
    routed_swaps = 0
    for kind, qs, payload in nat_ops:
        if kind == "x":
            sim.x(q_to_s[qs[0]])
        elif kind == "z":
            sim.z(q_to_s[qs[0]])
        elif kind == "rz":
            sim.u(q_to_s[qs[0]], 0.0, 0.0, float(payload))
        elif kind == "u3":
            th, ph, la = payload
            sim.u(q_to_s[qs[0]], float(th), float(ph), float(la))
        elif kind == "rzz":
            sa, sb = q_to_s[qs[0]], q_to_s[qs[1]]
            th = float(payload)
            if (sa, sb) in cmap:
                if _is_seam_pair(sa, sb):
                    seam_rzz += 1
                sim.mcx([sa], sb)
                sim.u(sb, 0.0, 0.0, th)
                sim.mcx([sa], sb)
            else:
                pk = (sa, sb)
                if pk not in route_cache:
                    route_cache[pk] = _shortest_cmap_path(cmap, n_sites, sa, sb)
                path = route_cache[pk]
                if path is None or len(path) < 2:
                    seam_rzz += 1
                    sim.mcx([sa], sb)
                    sim.u(sb, 0.0, 0.0, th)
                    sim.mcx([sa], sb)
                else:
                    for idx in range(len(path) - 2):
                        u_s, v_s = path[idx], path[idx + 1]
                        if _is_seam_pair(u_s, v_s):
                            routed_swaps += 2
                        sim.swap(u_s, v_s)
                    u_l, v_l = path[-2], path[-1]
                    if _is_seam_pair(u_l, v_l):
                        seam_rzz += 1
                    sim.mcx([u_l], v_l)
                    sim.u(v_l, 0.0, 0.0, th)
                    sim.mcx([u_l], v_l)
                    for idx in range(len(path) - 3, -1, -1):
                        sim.swap(path[idx], path[idx + 1])
        else:
            raise ValueError(f"Unsupported ACE gate op {kind}")

    p1 = float(sim.prob(q_to_s[qm]))
    if not math.isfinite(p1):
        raise RuntimeError("QrackAceBackend returned non-finite prob (re-run with --no-ace-error-detection)")
    exp_z = 1.0 - 2.0 * p1
    dt = time.perf_counter() - t0
    cut_load_x = (seam_rzz + routed_swaps) / max(1, n_qubits)
    return {
        "engine": "ace",
        "val": float(z_psi) * exp_z,
        "exp_z": float(exp_z),
        "seconds": round(dt, 4),
        "ace_sites": n_sites,
        "patches": geom["patches"],
        "widest_patch": geom["widest_patch"],
        "boundary_qubits": geom["boundary_qubits"],
        "bulk_to_boundary": round(geom["bulk_to_boundary"], 4),
        "lrc": geom["lrc"],
        "lrr": geom["lrr"],
        "ace_layout": ace_layout,
        "seam_rzz": seam_rzz,
        "routed_swaps": routed_swaps,
        "cut_load_x": round(cut_load_x, 4),
        "cut_fit_f": round(math.exp(-0.108 * (cut_load_x ** 2)), 4),
        **({"gpu_devices": [int(d) for d in gpu_devices], "patch_gpu_map": patch_gpu_map} if gpu_devices else {}),
    }


def _bfs_bridge_order(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    qm: int,
    graph: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], List[int]]:
    """Return (perm, inv_perm) ordering qubits to keep cuts minimal for QrackBridge patches."""
    edges: set[Tuple[int, int]] = set()
    if graph is not None and graph.get("edges"):
        for u, v in graph["edges"]:
            edges.add((min(int(u), int(v)), max(int(u), int(v))))
    for kind, qs, _ in ops:
        if kind in ("rzz", "u1") and len(qs) == 2 and qs[0] != qs[1]:
            u, v = qs[0], qs[1]
            edges.add((min(u, v), max(u, v)))
    dists = _bfs_distances(n_qubits, sorted(edges), qm) if edges else list(range(n_qubits))
    if graph is not None and "chip_of" in graph and len(graph["chip_of"]) == n_qubits:
        chip_of = graph["chip_of"]
        order = sorted(range(n_qubits), key=lambda q: (chip_of[q], dists[q], q))
    else:
        order = sorted(range(n_qubits), key=lambda q: (dists[q], q))
    wire_of = [0] * n_qubits
    for wire_idx, orig_q in enumerate(order):
        wire_of[orig_q] = wire_idx
    return order, wire_of


def partition_loom_chips(
    n_qubits: int,
    n_chips: int,
    graph: Optional[Dict[str, Any]] = None,
    qm: int = 0,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]] = (),
) -> List[int]:
    """Assign each qubit to one of n_chips balanced spatial or graph-contiguous chiplets."""
    if n_chips <= 1:
        return [0] * n_qubits
    if graph is not None and "chip_of" in graph and len(graph["chip_of"]) == n_qubits:
        uniq = sorted(set(graph["chip_of"]))
        if len(uniq) == n_chips and uniq == list(range(n_chips)):
            return list(graph["chip_of"])
    if graph is not None and "cells" in graph and len(graph["cells"]) == n_qubits:
        cells = graph["cells"]
        rb = max(d for d in range(1, int(math.isqrt(n_chips)) + 1) if n_chips % d == 0)
        cb = n_chips // rb

        def _tile_cells(
            r_bands: int,
            c_bands: int,
            transpose: bool = False,
            sh1: int = 0,
            sh2: int = 0,
        ) -> Optional[List[int]]:
            def _split_bounds(n: int, k: int, shift: int) -> List[int]:
                q_div, rem = divmod(n, k)
                sizes = [q_div + (1 if i < rem else 0) for i in range(k)]
                if shift != 0:
                    if k != 2:
                        return []
                    s0 = sizes[0] + shift
                    s1 = sizes[1] - shift
                    if s0 <= 0 or s1 <= 0:
                        return []
                    sizes = [s0, s1]
                bounds = [0]
                acc = 0
                for sz in sizes:
                    acc += sz
                    bounds.append(acc)
                return bounds

            b1 = c_bands if transpose else r_bands
            b2 = r_bands if transpose else c_bands
            bounds1 = _split_bounds(n_qubits, b1, sh1)
            if not bounds1:
                return None
            order1 = sorted(
                range(n_qubits),
                key=lambda q: (cells[q][1], cells[q][0], q) if transpose else (cells[q][0], cells[q][1], q),
            )
            co = [0] * n_qubits
            cid = 0
            for i1 in range(b1):
                band = order1[bounds1[i1]:bounds1[i1 + 1]]
                bounds2 = _split_bounds(len(band), b2, sh2 if b2 == 2 else 0)
                if not bounds2:
                    return None
                order2 = sorted(
                    band,
                    key=lambda q: (cells[q][0], cells[q][1], q) if transpose else (cells[q][1], cells[q][0], q),
                )
                for i2 in range(b2):
                    for q in order2[bounds2[i2]:bounds2[i2 + 1]]:
                        co[q] = cid
                    cid += 1
            return co

        chip_of = _tile_cells(rb, cb, transpose=False, sh1=0, sh2=0)
        assert chip_of is not None

        if n_chips >= 4 and graph.get("edges") and graph.get("qb") is not None:
            src = int(graph["qm"]) if "qm" in graph and graph["qm"] is not None else int(qm)
            dst = int(graph["qb"])
            edge_pairs: List[Tuple[int, int]] = []
            adj: List[List[int]] = [[] for _ in range(n_qubits)]
            for e in graph["edges"]:
                u, v = int(e[0]), int(e[1])
                if 0 <= u < n_qubits and 0 <= v < n_qubits and u != v:
                    edge_pairs.append((u, v))
                    adj[u].append(v)
                    adj[v].append(u)

            def _bfs_dists(start: int) -> List[int]:
                dists = [-1] * n_qubits
                if 0 <= start < n_qubits:
                    dists[start] = 0
                    queue = [start]
                    head = 0
                    while head < len(queue):
                        cur = queue[head]
                        head += 1
                        d_next = dists[cur] + 1
                        for nxt in adj[cur]:
                            if dists[nxt] < 0:
                                dists[nxt] = d_next
                                queue.append(nxt)
                return dists

            dist_src = _bfs_dists(src)
            if 0 <= dst < n_qubits and dist_src[dst] >= 0:
                dist_dst = _bfs_dists(dst)
                d_short = dist_src[dst]
                corridor = {
                    q for q in range(n_qubits)
                    if dist_src[q] >= 0 and dist_dst[q] >= 0 and dist_src[q] + dist_dst[q] == d_short
                }
                if corridor and len({chip_of[q] for q in corridor}) >= 3:
                    max_allowed = math.ceil(n_qubits / n_chips) + 2

                    def _score(co: List[int]) -> Tuple[int, int, int, int]:
                        counts = [0] * n_chips
                        for c in co:
                            counts[c] += 1
                        corr_chips = len({co[q] for q in corridor})
                        corr_cuts = 0
                        tot_cuts = 0
                        for u, v in edge_pairs:
                            if co[u] != co[v]:
                                tot_cuts += 1
                                if u in corridor and v in corridor:
                                    corr_cuts += 1
                        return (corr_chips, corr_cuts, tot_cuts, max(counts))

                    best_co = chip_of
                    best_key = _score(chip_of)
                    factor_pairs = [
                        (d, n_chips // d)
                        for d in range(2, int(math.isqrt(n_chips)) + 1)
                        if n_chips % d == 0
                    ] or [(1, n_chips)]
                    for rb_c, cb_c in factor_pairs:
                        for trans in (False, True):
                            b1 = cb_c if trans else rb_c
                            b2 = rb_c if trans else cb_c
                            sh1_opts = (0, -2, 2, -4, 4) if b1 == 2 else (0,)
                            sh2_opts = (0, -2, 2) if b2 == 2 else (0,)
                            for sh1 in sh1_opts:
                                for sh2 in sh2_opts:
                                    cand = _tile_cells(rb_c, cb_c, transpose=trans, sh1=sh1, sh2=sh2)
                                    if cand is None:
                                        continue
                                    counts = [0] * n_chips
                                    for c in cand:
                                        counts[c] += 1
                                    if any(c <= 0 for c in counts) or max(counts) > max_allowed:
                                        continue
                                    key = _score(cand)
                                    if key < best_key:
                                        best_key = key
                                        best_co = cand
                    return best_co

        return chip_of

    order, _ = _bfs_bridge_order(n_qubits, ops, qm, graph=graph)
    chip_of = [0] * n_qubits
    for cid, sl in enumerate(np.array_split(np.asarray(order, dtype=int), n_chips)):
        for q in sl.tolist():
            chip_of[q] = cid
    return chip_of


def plan_otoc_loom(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]] = (),
    qm: int = 0,
    loom_mode: str = "ghost",
    loom_chips: int = 2,
    loom_inside: str = "qrack",
    ghost_hops: int = 1,
    ghost_max_width: int = 26,
    ace_max_width: int = 16,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    graph: Optional[Dict[str, Any]] = None,
    vram_gb: Optional[float] = None,
    n_gpus: int = 1,
    vram_gbs: Optional[Sequence[float]] = None,
    gtt_gb: float = 0.0,
    host_gb: Optional[float] = None,
    max_alloc_gb: Optional[float] = None,
    ab: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute exact Loom chip partitioning, ghost halo assignment, gate coverage, and memory plan without allocating dense SV."""
    n_q = int(n_qubits)
    n_chips = max(1, min(int(loom_chips), n_q))
    chip_of = partition_loom_chips(n_q, n_chips, graph=graph, qm=qm, ops=ops)

    chip_members: List[List[int]] = [[] for _ in range(n_chips)]
    local_of = [0] * n_q
    for q in range(n_q):
        c = chip_of[q]
        local_of[q] = len(chip_members[c])
        chip_members[c].append(q)
    base_widths = [len(m) for m in chip_members]
    chip_widths = list(base_widths)

    adj_w: List[collections.Counter] = [collections.Counter() for _ in range(n_q)]
    two_q_weights: List[Tuple[int, int, int]] = []
    for kind, qs, _ in ops:
        if kind in ("rzz", "u1") and len(qs) == 2 and qs[0] != qs[1]:
            w_op = 3 if kind == "u1" else 1
            u, v = int(qs[0]), int(qs[1])
            adj_w[u][v] += w_op
            adj_w[v][u] += w_op
            two_q_weights.append((u, v, w_op))
    if graph is not None and graph.get("edges"):
        for u, v in graph["edges"]:
            u_i, v_i = int(u), int(v)
            if adj_w[u_i][v_i] == 0:
                adj_w[u_i][v_i] = 1
                adj_w[v_i][u_i] = 1
            if not two_q_weights:
                two_q_weights.append((u_i, v_i, 1))

    ghost_of: Dict[int, List[Tuple[int, int]]] = {}
    if loom_mode == "ghost" and int(ghost_hops) >= 1:
        for c in range(n_chips):
            held = set(chip_members[c])
            for _hop in range(int(ghost_hops)):
                cand_scores: Dict[int, int] = collections.Counter()
                for q in held:
                    for nb, w in adj_w[q].items():
                        if nb not in held:
                            cand_scores[nb] += w
                for nb, _ in sorted(cand_scores.items(), key=lambda kv: (-kv[1], kv[0])):
                    if chip_widths[c] >= int(ghost_max_width):
                        break
                    ghost_of.setdefault(nb, []).append((c, chip_widths[c]))
                    chip_widths[c] += 1
                    held.add(nb)

    # Exact gate/edge coverage metrics matching run_otoc_loom's execution loop
    reps_chips: List[set] = [{chip_of[q]} | {gc for gc, _ in ghost_of.get(q, ())} for q in range(n_q)]
    cross_chip_rzz = 0
    exact_home_cross_rzz = 0
    any_ghost_cross_rzz = 0
    ghosted_rzz_est = 0
    meanfield_rzz_est = 0
    covered_endpoints = 0
    for u, v, w_op in two_q_weights:
        cu, cv = chip_of[u], chip_of[v]
        if cu == cv:
            continue
        cross_chip_rzz += w_op
        if loom_mode == "cut":
            continue
        u_in_cv = cv in reps_chips[u]
        v_in_cu = cu in reps_chips[v]
        if u_in_cv:
            covered_endpoints += w_op
        if v_in_cu:
            covered_endpoints += w_op
        if u_in_cv and v_in_cu:
            exact_home_cross_rzz += w_op
        if u_in_cv or v_in_cu:
            any_ghost_cross_rzz += w_op
        for c in (reps_chips[u] | reps_chips[v]):
            if c in reps_chips[u] and c in reps_chips[v]:
                ghosted_rzz_est += w_op
            else:
                meanfield_rzz_est += w_op

    ghost_coverage = (
        1.0
        if cross_chip_rzz == 0
        else (round(exact_home_cross_rzz / cross_chip_rzz, 4) if loom_mode == "ghost" else 0.0)
    )
    endpoint_coverage = (
        1.0
        if cross_chip_rzz == 0
        else (round(covered_endpoints / (2 * cross_chip_rzz), 4) if loom_mode != "cut" else 0.0)
    )

    sim_widths: List[int] = []
    if loom_inside == "ace" and HAVE_QRACK:
        for w in chip_widths:
            g_c = select_ace_geometry(
                max(4, int(w)),
                topology="grid2d",
                ace_max_width=ace_max_width,
                ace_error_detection=ace_error_detection,
                ace_boundary_rep=ace_boundary_rep,
            )
            sim_widths.extend(int(x) for x in g_c["widths"])
    else:
        sim_widths = list(chip_widths)

    dense_gib = round(dense_gb(sim_widths, ab), 4)
    compose_gib = (0.5 * patch_gib(max(sim_widths), ab)) if sim_widths else 0.0
    host_gib = round(dense_gib + compose_gib + HOST_OVERHEAD_GIB, 4)
    vlist = [float(v) for v in vram_gbs] if vram_gbs else []
    has_gpu_budget = (vram_gb is not None) or bool(vlist)
    eff_vram_gb = float(vram_gb) if vram_gb is not None else (min(vlist) if vlist else None)
    eff_n_gpus = len(vlist) if vlist else max(1, int(n_gpus))
    gpu_split = (
        die_split_multi(
            sim_widths,
            float(eff_vram_gb),
            float(gtt_gb),
            n_gpus=eff_n_gpus,
            max_alloc_gb=max_alloc_gb,
            ab=ab,
            vram_gbs=vlist or None,
        )
        if has_gpu_budget and eff_vram_gb is not None
        else None
    )
    fits = bool(gpu_split["fits"]) if gpu_split is not None else (host_gb is None or host_gib <= float(host_gb))
    active_gpus = int(gpu_split["active_gpus"]) if gpu_split is not None else 0
    ctx_gib = round(OPENCL_CONTEXT_GIB * max(1, active_gpus), 4) if gpu_split is not None else 0.0
    ghosts_per_chip = [w - b for w, b in zip(chip_widths, base_widths)]

    return {
        "engine": "loom",
        "n_qubits": n_q,
        "loom_mode": loom_mode,
        "loom_chips": n_chips,
        "loom_inside": loom_inside,
        "ace_boundary_rep": bool(ace_boundary_rep),
        "n_gpus": eff_n_gpus if has_gpu_budget else 0,
        "active_gpus": active_gpus,
        "ghost_hops": int(ghost_hops) if loom_mode == "ghost" else 0,
        "ghost_max_width": int(ghost_max_width),
        "chip_of": chip_of,
        "chip_members": chip_members,
        "local_of": local_of,
        "base_widths": base_widths,
        "chip_widths": chip_widths,
        "widest_chip": max(chip_widths) if chip_widths else 0,
        "sim_widths": sim_widths,
        "widest_sim": max(sim_widths) if sim_widths else 0,
        "ghost_of": ghost_of,
        "ghosts_per_chip": ghosts_per_chip,
        "total_ghosts": sum(ghosts_per_chip),
        "cross_chip_rzz": cross_chip_rzz,
        "exact_home_cross_rzz": exact_home_cross_rzz,
        "any_ghost_cross_rzz": any_ghost_cross_rzz,
        "ghosted_rzz_est": ghosted_rzz_est,
        "meanfield_rzz_est": meanfield_rzz_est,
        "ghost_coverage": ghost_coverage,
        "endpoint_coverage": endpoint_coverage,
        "dense_gib": dense_gib,
        "context_gib": ctx_gib,
        "host_gib": host_gib,
        "gpu_split": gpu_split,
        "mem_gib": round(gpu_split["total"] + ctx_gib, 4) if gpu_split is not None else host_gib,
        "fits": fits,
    }


def plan_otoc_bridge(
    n_qubits: int,
    bonds: int = 4,
    bridge_patches: int = 2,
    bridge_wrap: bool = False,
    vram_gb: Optional[float] = None,
    n_gpus: int = 1,
    vram_gbs: Optional[Sequence[float]] = None,
    gtt_gb: float = 0.0,
    host_gb: Optional[float] = None,
    max_alloc_gb: Optional[float] = None,
    ab: Optional[int] = None,
) -> Dict[str, Any]:
    """Plan QrackBridge seam-truncated patch widths and memory against VRAM/host budgets."""
    n_q = int(n_qubits)
    p_cnt = max(1, min(int(bridge_patches), n_q))
    use_wrap = bool(bridge_wrap and p_cnt >= 3)
    b = max(0, int(bonds))
    base_sizes = [len(sl) for sl in np.array_split(np.arange(n_q), p_cnt)]
    widths: List[int] = []
    for idx, sz in enumerate(base_sizes):
        if p_cnt <= 1:
            seam_b = 0
        elif use_wrap or (0 < idx < p_cnt - 1):
            seam_b = 2 * b
        else:
            seam_b = b
        widths.append(int(sz + seam_b))
    dense_gib = round(dense_gb(widths, ab), 4)
    compose_gib = (0.5 * patch_gib(max(widths), ab)) if widths else 0.0
    host_gib = round(dense_gib + compose_gib + HOST_OVERHEAD_GIB, 4)
    vlist = [float(v) for v in vram_gbs] if vram_gbs else []
    has_gpu_budget = (vram_gb is not None) or bool(vlist)
    eff_vram_gb = float(vram_gb) if vram_gb is not None else (min(vlist) if vlist else None)
    eff_n_gpus = len(vlist) if vlist else max(1, int(n_gpus))
    gpu_split = (
        die_split_multi(
            widths,
            float(eff_vram_gb),
            float(gtt_gb),
            n_gpus=eff_n_gpus,
            max_alloc_gb=max_alloc_gb,
            ab=ab,
            vram_gbs=vlist or None,
        )
        if has_gpu_budget and eff_vram_gb is not None
        else None
    )
    fits = bool(gpu_split["fits"]) if gpu_split is not None else (host_gb is None or host_gib <= float(host_gb))
    active_gpus = int(gpu_split["active_gpus"]) if gpu_split is not None else 0
    ctx_gib = round(OPENCL_CONTEXT_GIB * max(1, active_gpus), 4) if gpu_split is not None else 0.0
    return {
        "engine": "bridge",
        "n_qubits": n_q,
        "bonds": b,
        "bridge_patches": p_cnt,
        "bridge_wrap": use_wrap,
        "n_gpus": eff_n_gpus if has_gpu_budget else 0,
        "active_gpus": active_gpus,
        "base_sizes": base_sizes,
        "widths": widths,
        "widest_patch": max(widths) if widths else 0,
        "dense_gib": dense_gib,
        "context_gib": ctx_gib,
        "host_gib": host_gib,
        "gpu_split": gpu_split,
        "mem_gib": round(gpu_split["total"] + ctx_gib, 4) if gpu_split is not None else host_gib,
        "fits": fits,
    }


def plan_otoc_qrack(
    n_qubits: int,
    vram_gb: Optional[float] = None,
    n_gpus: int = 1,
    vram_gbs: Optional[Sequence[float]] = None,
    gtt_gb: float = 0.0,
    host_gb: Optional[float] = None,
    max_alloc_gb: Optional[float] = None,
    ab: Optional[int] = None,
) -> Dict[str, Any]:
    """Plan full-Hilbert-space QrackSimulator / QPager memory footprint and GPU/CPU fit."""
    n_q = int(n_qubits)
    state_gib = patch_gib(n_q, ab)
    single_ok = (max_alloc_gb is None) or (state_gib <= float(max_alloc_gb))
    vlist = [float(v) for v in vram_gbs] if vram_gbs else []
    has_gpu_budget = (vram_gb is not None) or bool(vlist)
    eff_n_gpus = len(vlist) if vlist else max(1, int(n_gpus))
    eff_min_vram = min(vlist) if vlist else (float(vram_gb) if vram_gb is not None else None)
    eff_max_vram = max(vlist) if vlist else (float(vram_gb) if vram_gb is not None else None)
    resident_gpu = bool(
        has_gpu_budget
        and eff_max_vram is not None
        and (3.0 * state_gib <= eff_max_vram)
        and (2.0 * state_gib <= eff_max_vram - GTT_RESERVE_GB)
        and single_ok
    )
    total_usable = (
        sum(max(0.0, float(v) - GTT_RESERVE_GB) for v in vlist)
        if vlist
        else (eff_n_gpus * max(0.0, float(eff_min_vram) - GTT_RESERVE_GB) if eff_min_vram is not None else 0.0)
    )
    paged_gpu = bool(has_gpu_budget and (2.0 * state_gib <= total_usable))
    host_gib = round(1.5 * state_gib + HOST_OVERHEAD_GIB, 4)
    host_fits = (host_gb is None) or (host_gib <= float(host_gb))
    if has_gpu_budget:
        gtt_ok = (not resident_gpu and not paged_gpu and gtt_gb > 0 and state_gib <= float(gtt_gb))
        fits = bool(resident_gpu or paged_gpu or gtt_ok)
        mode = "resident_gpu" if resident_gpu else ("paged_gpu" if paged_gpu else ("gtt_gpu" if gtt_ok else "overflow"))
        if resident_gpu or eff_n_gpus == 1:
            active_gpus = 1
        else:
            denom = max(0.5, float(eff_min_vram or 1.0) - GTT_RESERVE_GB)
            active_gpus = min(eff_n_gpus, max(2, int(math.ceil(2.0 * state_gib / denom))))
    else:
        fits = bool(host_fits)
        mode = "host_cpu" if host_fits else "overflow"
        active_gpus = 0
    ctx_gib = round(OPENCL_CONTEXT_GIB * max(1, active_gpus), 4) if has_gpu_budget else 0.0
    return {
        "engine": "qrack",
        "n_qubits": n_q,
        "state_gib": round(state_gib, 4),
        "dense_gib": round(state_gib, 4),
        "context_gib": ctx_gib,
        "host_gib": host_gib,
        "mem_gib": round(state_gib + ctx_gib, 4) if has_gpu_budget else host_gib,
        "n_gpus": eff_n_gpus if has_gpu_budget else 0,
        "active_gpus": active_gpus,
        "resident_gpu": resident_gpu,
        "paged_gpu": paged_gpu,
        "host_fits": host_fits,
        "fits": fits,
        "mode": mode,
    }


def plan_otoc_sector(
    n_qubits: int,
    charges: Optional[Sequence[int]] = None,
    k_order: int = 2,
    host_gb: Optional[float] = None,
) -> Dict[str, Any]:
    """Plan exact sparse U(1) sector solver memory across charge sectors."""
    n_q = int(n_qubits)
    q_list = list(charges) if charges else list(range(n_q))
    per_charge: List[Dict[str, Any]] = []
    fitting: List[int] = []
    max_peak = 0.0
    for q in q_list:
        if q < 0 or q > n_q:
            continue
        bound = sector_peak_states_bound(n_q, q, k_order=k_order)
        peak_gib = round(sector_peak_gib(n_q, q, k_order=k_order), 6)
        tot_gib = round(peak_gib + HOST_OVERHEAD_GIB, 4)
        ok = (host_gb is None) or (tot_gib <= float(host_gb))
        if ok:
            fitting.append(int(q))
        max_peak = max(max_peak, tot_gib)
        per_charge.append(
            {
                "q": int(q),
                "peak_states_bound": int(bound),
                "peak_gib": peak_gib,
                "host_gib": tot_gib,
                "fits": bool(ok),
            }
        )
    all_fit = bool(per_charge) and len(fitting) == len(per_charge)
    return {
        "engine": "sector",
        "n_qubits": n_q,
        "k": int(k_order),
        "charges": per_charge,
        "fitting_charges": fitting,
        "max_peak_gib": round(max_peak, 4),
        "mem_gib": round(max_peak, 4),
        "fits": bool(all_fit if charges else bool(fitting)),
    }


def run_otoc_loom(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    init_qubits: Sequence[int],
    qm: int,
    z_psi: int = 1,
    loom_mode: str = "ghost",
    loom_chips: int = 2,
    loom_inside: str = "qrack",
    ghost_hops: int = 1,
    ghost_max_width: int = 26,
    loom_readout: str = "home",
    ace_max_width: int = 16,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    gpu: bool = False,
    seed: int = 42,
    graph: Optional[Dict[str, Any]] = None,
    gpu_devices: Optional[Sequence[int]] = None,
    vram_gbs: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run U(1) OTOC on the multi-chip Ghost/Mean-Field/Sample/Cut Loom coordinator."""
    _need_qrack()
    t0 = time.perf_counter()
    nat_ops = compile_ops_to_trapped_ion(ops, n_qubits) if any(k == "u1" for k, _, _ in ops) else ops
    plan_info = plan_otoc_loom(
        n_qubits,
        ops=nat_ops,
        qm=qm,
        loom_mode=loom_mode,
        loom_chips=loom_chips,
        loom_inside=loom_inside,
        ghost_hops=ghost_hops,
        ghost_max_width=ghost_max_width,
        ace_max_width=ace_max_width,
        ace_error_detection=ace_error_detection,
        ace_boundary_rep=ace_boundary_rep,
        graph=graph,
    )
    n_chips = plan_info["loom_chips"]
    chip_of = plan_info["chip_of"]
    chip_members = plan_info["chip_members"]
    local_of = plan_info["local_of"]
    chip_widths = list(plan_info["chip_widths"])
    ghost_of = plan_info["ghost_of"]

    chip_gpu_map = _assign_sims_to_gpus(chip_widths, list(gpu_devices), vram_gbs=vram_gbs) if (gpu and gpu_devices) else []

    if loom_inside == "ace":
        sims = []
        for c, w in enumerate(chip_widths):
            g_c = select_ace_geometry(
                max(4, w),
                topology="grid2d",
                ace_max_width=ace_max_width,
                ace_error_detection=ace_error_detection,
                ace_boundary_rep=ace_boundary_rep,
            )
            s_c = _make_ace_sim(
                int(w),
                long_range_columns=int(g_c["lrc"]),
                long_range_rows=int(g_c["lrr"]),
                is_torus=False,
                is_gpu=bool(gpu),
                is_error_detection=bool(ace_error_detection),
                is_boundary_repetition_code=bool(ace_boundary_rep),
                use_crossbars=True,
            )
            if chip_gpu_map and hasattr(s_c, "sim") and getattr(s_c, "sim", None):
                for ps in s_c.sim:
                    _bind_qrack_devices(ps, [chip_gpu_map[c]], gpu=True)
            sims.append(s_c)
    else:
        sims = [
            _make_qrack_sim(
                w,
                gpu=gpu,
                bdd=False,
                sdrp=0.0,
                gpu_devices=[chip_gpu_map[c]] if chip_gpu_map else None,
            )
            for c, w in enumerate(chip_widths)
        ]

    def _reps(q: int) -> List[Tuple[int, int]]:
        return [(chip_of[q], local_of[q])] + ghost_of.get(q, [])

    def _apply_1q_all(fn_name: str, q: int, *fargs: float) -> None:
        for c, lq in _reps(q):
            getattr(sims[c], fn_name)(lq, *fargs)

    for q in init_qubits:
        _apply_1q_all("x", q)

    srng = np.random.default_rng(int(seed))
    cross_chip_rzz = 0
    ghosted_rzz = 0
    meanfield_rzz = 0
    drifts: List[float] = []

    for kind, qs, payload in nat_ops:
        if kind == "x":
            _apply_1q_all("x", qs[0])
        elif kind == "z":
            _apply_1q_all("z", qs[0])
        elif kind == "rz":
            th = float(payload)
            for c, lq in _reps(qs[0]):
                if loom_inside == "ace":
                    sims[c].u(lq, 0.0, 0.0, th)
                else:
                    sims[c].r(Pauli.PauliZ, th, lq)
        elif kind == "u3":
            th, ph, la = payload
            _apply_1q_all("u", qs[0], float(th), float(ph), float(la))
        elif kind == "rzz":
            u, v = qs
            th = float(payload)
            is_cross = chip_of[u] != chip_of[v]
            if is_cross:
                cross_chip_rzz += 1
            if loom_mode == "cut" and is_cross:
                continue
            ra = dict(_reps(u))
            rb = dict(_reps(v))
            for c in sorted(set(ra) | set(rb)):
                if c in ra and c in rb:
                    if is_cross:
                        ghosted_rzz += 1
                    sa, sb = ra[c], rb[c]
                    if loom_inside != "ace" and hasattr(sims[c], "phase_parity"):
                        sims[c].phase_parity(th, [sa, sb])
                    else:
                        sims[c].mcx([sa], sb)
                        sims[c].u(sb, 0.0, 0.0, th)
                        sims[c].mcx([sa], sb)
                else:
                    here, other = (ra[c], v) if c in ra else (rb[c], u)
                    p1 = float(sims[chip_of[other]].prob(local_of[other]))
                    for gc, glq in ghost_of.get(other, []):
                        drifts.append(abs(float(sims[gc].prob(glq)) - p1))
                    meanfield_rzz += 1
                    if loom_mode == "sample":
                        ang = -th if srng.random() < p1 else th
                    else:
                        ang = th * (1.0 - 2.0 * p1)
                    if loom_inside == "ace":
                        sims[c].u(here, 0.0, 0.0, ang)
                    else:
                        sims[c].r(Pauli.PauliZ, ang, here)
        else:
            raise ValueError(f"Unsupported loom op {kind}")

    p_home = float(sims[chip_of[qm]].prob(local_of[qm]))
    p_used = p_home
    if loom_readout == "ghost" and qm in ghost_of:
        gc, glq = ghost_of[qm][0]
        p_used = float(sims[gc].prob(glq))
    exp_z = 1.0 - 2.0 * p_used
    dt = time.perf_counter() - t0
    ghosts_per_chip = [w - len(m) for w, m in zip(chip_widths, chip_members)]
    cut_load_x = cross_chip_rzz / max(1, n_qubits)
    return {
        "engine": "loom",
        "val": float(z_psi) * exp_z,
        "exp_z": float(exp_z),
        "seconds": round(dt, 4),
        "loom_mode": loom_mode,
        "loom_chips": n_chips,
        "loom_inside": loom_inside,
        "ghost_hops": int(ghost_hops) if loom_mode == "ghost" else 0,
        "chip_widths": chip_widths,
        "widest_chip": max(chip_widths),
        "ghosts_per_chip": ghosts_per_chip,
        "total_ghosts": sum(ghosts_per_chip),
        "cross_chip_rzz": cross_chip_rzz,
        "ghosted_rzz": ghosted_rzz,
        "meanfield_rzz": meanfield_rzz,
        "mean_ghost_drift": round(float(np.mean(drifts)) if drifts else 0.0, 6),
        "cut_load_x": round(cut_load_x, 4),
        **({"gpu_devices": [int(d) for d in gpu_devices], "chip_gpu_map": chip_gpu_map} if gpu_devices else {}),
    }


def run_otoc_qrack(
    n_qubits: int,
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    init_qubits: Sequence[int],
    qm: int,
    z_psi: int = 1,
    engine: str = "qrack",
    gpu: bool = False,
    sdrp: float = 0.0,
    bonds: int = 4,
    seed: int = 42,
    graph: Optional[Dict[str, Any]] = None,
    bridge_patches: int = 2,
    bridge_wrap: bool = False,
    bridge_truncation: str = "greedy",
    bridge_lazy_bonds: int = 0,
    bridge_rzz: str = "cp1",
    bridge_order: str = "bfs",
    ace_max_width: int = 28,
    ace_lrc: int = 0,
    ace_lrr: int = 0,
    ace_torus: bool = False,
    ace_error_detection: bool = False,
    ace_boundary_rep: bool = True,
    ace_authority: str = "colocated",
    ace_layout: str = "anneal",
    loom_mode: str = "ghost",
    loom_chips: int = 2,
    loom_inside: str = "qrack",
    ghost_hops: int = 1,
    ghost_max_width: int = 26,
    loom_readout: str = "home",
    gpu_devices: Optional[Sequence[int]] = None,
    vram_gbs: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run OTOC circuit on PyQrack (qrack / qbdd / sdrp / ace / bridge / loom)."""
    _need_qrack()
    topo = graph.get("topology", "rrg") if graph else "rrg"
    if engine == "ace":
        return run_otoc_ace(
            n_qubits,
            ops,
            init_qubits,
            qm,
            z_psi=z_psi,
            gpu=gpu,
            ace_max_width=ace_max_width,
            ace_lrc=ace_lrc,
            ace_lrr=ace_lrr,
            ace_torus=ace_torus,
            ace_error_detection=ace_error_detection,
            ace_boundary_rep=ace_boundary_rep,
            ace_authority=ace_authority,
            ace_layout=ace_layout,
            topology=topo,
            seed=seed,
            gpu_devices=gpu_devices,
            vram_gbs=vram_gbs,
        )
    if engine == "loom":
        return run_otoc_loom(
            n_qubits,
            ops,
            init_qubits,
            qm,
            z_psi=z_psi,
            loom_mode=loom_mode,
            loom_chips=loom_chips,
            loom_inside=loom_inside,
            ghost_hops=ghost_hops,
            ghost_max_width=ghost_max_width,
            loom_readout=loom_readout,
            ace_max_width=ace_max_width,
            ace_error_detection=ace_error_detection,
            ace_boundary_rep=ace_boundary_rep,
            gpu=gpu,
            seed=seed,
            graph=graph,
            gpu_devices=gpu_devices,
            vram_gbs=vram_gbs,
        )

    t0 = time.perf_counter()
    meta_extra: Dict[str, Any] = {}

    if engine == "bridge":
        p_cnt = max(1, min(int(bridge_patches), n_qubits))
        use_wrap = bool(bridge_wrap and p_cnt >= 3)
        if bridge_order == "bfs":
            _, wire_of = _bfs_bridge_order(n_qubits, ops, qm, graph=graph)
        else:
            wire_of = list(range(n_qubits))
        seed64 = int(seed) & ((1 << 63) - 1)
        sim: Any = _make_bridge_sim(
            int(n_qubits),
            max_bonds=int(bonds),
            patches=p_cnt,
            wrap=use_wrap,
            truncation=str(bridge_truncation),
            lazy_bonds=int(bridge_lazy_bonds),
            seed=seed64,
            is_tensor_network=False,
            is_schmidt_decompose=True,
            is_schmidt_decompose_multi=bool(gpu and gpu_devices and len(gpu_devices) >= 2),
            is_gpu=bool(gpu),
        )
        for q in init_qubits:
            sim.x(wire_of[q])
        for kind, qs, payload in ops:
            if kind == "u1":
                alpha, beta, gamma, V_su2 = _su2_from_u1(payload)
                for nk, nqs, npay in u1_to_native_trapped_ion(alpha, beta, gamma, V_su2, (qs[0], qs[1])):
                    _apply_bridge_op(sim, nk, nqs, npay, rzz_mode=bridge_rzz, wire_map=wire_of)
            else:
                _apply_bridge_op(sim, kind, qs, payload, rzz_mode=bridge_rzz, wire_map=wire_of)
        exp_z = 1.0 - 2.0 * _bridge_prob(sim, wire_of[qm])
        meta_extra = {
            "bonds": int(bonds),
            "bridge_patches": p_cnt,
            "bridge_wrap": use_wrap,
            "bridge_rzz": bridge_rzz,
            "bridge_order": bridge_order,
            "bridge_truncation": bridge_truncation,
            "truncations": int(getattr(sim, "truncations", 0)),
            "peak_bonds": int(getattr(sim, "peak_bonds", 0)),
            "fidelity_estimate": float(getattr(sim, "fidelity_estimate", 1.0)),
            **({"gpu_devices": [int(d) for d in gpu_devices]} if (gpu and gpu_devices) else {}),
        }
    else:
        bdd = engine == "qbdd"
        eff_sdrp = float(sdrp) if engine == "sdrp" else 0.0
        sim = _make_qrack_sim(n_qubits, gpu=gpu, bdd=bdd, sdrp=eff_sdrp, gpu_devices=gpu_devices)
        for q in init_qubits:
            sim.x(q)
        for kind, qs, payload in ops:
            _apply_op_qrack(sim, kind, qs, payload)
        exp_z = 1.0 - 2.0 * float(sim.prob(qm))
        if engine == "sdrp" and hasattr(sim, "get_unitary_fidelity"):
            meta_extra["unitary_fidelity"] = float(sim.get_unitary_fidelity())
        if gpu and gpu_devices:
            meta_extra["gpu_devices"] = [int(d) for d in gpu_devices]

    dt = time.perf_counter() - t0
    return {
        "engine": engine,
        "val": float(z_psi) * exp_z,
        "exp_z": float(exp_z),
        "seconds": round(dt, 4),
        **meta_extra,
    }


_BRIDGE_INIT_PARAMS: Optional[set] = None


def _make_bridge_sim(n_qubits: int, **kwargs: Any) -> Any:
    """Construct QrackBridge passing only parameters supported by the installed PyQrack version."""
    global _BRIDGE_INIT_PARAMS
    _need_qrack()
    if _BRIDGE_INIT_PARAMS is None:
        _BRIDGE_INIT_PARAMS = set(inspect.signature(QrackBridge.__init__).parameters)
    filtered = {k: v for k, v in kwargs.items() if k in _BRIDGE_INIT_PARAMS}
    return QrackBridge(int(n_qubits), **filtered)


def _bridge_patch_of(sim: Any, q: int) -> int:
    if hasattr(sim, "patch_of"):
        return int(sim.patch_of(q))
    side = getattr(sim, "side", None)
    if side is not None and q in side:
        return int(side[q][0])
    n_q = int(getattr(sim, "n", sim.num_qubits() if hasattr(sim, "num_qubits") else 0))
    p_cnt = max(1, int(getattr(sim, "P", 2)))
    base, rem = divmod(n_q, p_cnt)
    sizes = [base + (1 if p >= p_cnt - rem else 0) for p in range(p_cnt)]
    pos = 0
    for p, sz in enumerate(sizes):
        if q < pos + sz:
            return p
        pos += sz
    return p_cnt - 1


def _bridge_z(sim: Any, q: int) -> None:
    if hasattr(sim, "z"):
        sim.z(q)
    else:
        sim.u(q, 0.0, 0.0, math.pi)


def _bridge_rz(sim: Any, q: int, th: float) -> None:
    if hasattr(sim, "mtrx"):
        sim.mtrx([cmath.exp(-0.5j * th), 0.0, 0.0, cmath.exp(0.5j * th)], q)
    else:
        sim.u(q, 0.0, 0.0, th)


def _bridge_prob(sim: Any, q: int) -> float:
    if hasattr(sim, "prob"):
        return float(sim.prob(q))
    if hasattr(sim, "pauli_expectation"):
        return 0.5 * (1.0 - float(sim.pauli_expectation([q], [Pauli.PauliZ])))
    ket = sim.out_ket()
    return float(sum(abs(a) ** 2 for k, a in enumerate(ket) if (k >> q) & 1))


def _apply_bridge_op(
    sim: "QrackBridge",
    kind: str,
    qs: Tuple[int, ...],
    payload: Any,
    rzz_mode: str = "cp1",
    wire_map: Optional[Sequence[int]] = None,
) -> None:
    def _w(q: int) -> int:
        return int(wire_map[q]) if wire_map is not None else int(q)

    if kind == "x":
        sim.x(_w(qs[0]))
    elif kind == "z":
        _bridge_z(sim, _w(qs[0]))
    elif kind == "rz":
        _bridge_rz(sim, _w(qs[0]), float(payload))
    elif kind == "u3":
        th, ph, la = payload
        sim.u(_w(qs[0]), float(th), float(ph), float(la))
    elif kind == "rzz":
        i, j = _w(qs[0]), _w(qs[1])
        th = float(payload)
        if _bridge_patch_of(sim, i) != _bridge_patch_of(sim, j):
            if rzz_mode == "cp1" and hasattr(sim, "mcmtrx"):
                _bridge_rz(sim, i, th)
                _bridge_rz(sim, j, th)
                sim.mcmtrx([i], [1.0, 0.0, 0.0, cmath.exp(-2.0j * th)], j)
            else:
                ctx = sim.deferred() if hasattr(sim, "deferred") else contextlib.nullcontext()
                with ctx:
                    sim.mcx([i], j)
                    _bridge_rz(sim, j, th)
                    sim.mcx([i], j)
        else:
            sim.mcx([i], j)
            _bridge_rz(sim, j, th)
            sim.mcx([i], j)
    else:
        raise ValueError(f"Unsupported bridge op {kind}")


def run_otoc_sector_native(
    ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    init_qubits: Sequence[int],
    qm: int,
    z_psi: int = 1,
    n_qubits: int = 0,
    amp_tol: float = 1e-13,
) -> Dict[str, Any]:
    """Run exact U(1) + X_B sparse sector statevector natively on native ops."""
    t0 = time.perf_counter()
    if n_qubits > 64 or qm >= 64 or max(init_qubits, default=-1) >= 64:
        raise ValueError("sector uint64 solver supports N <= 64; use --engine ace or --engine loom for N > 64")
    init_mask = 0
    for q in init_qubits:
        init_mask |= 1 << int(q)
    masks = np.array([init_mask], dtype=np.uint64)
    amps = np.array([1.0 + 0.0j], dtype=np.complex128)
    peak = 1

    # Convert to canonical sorted 2Q blocks + Z/X updates when only rz, x, z, u1 occur
    for kind, qs, payload in ops:
        if kind == "rz":
            bit = (masks & np.uint64(1 << qs[0])) != 0
            th = float(payload)
            amps = amps * np.where(bit, cmath.exp(0.5j * th), cmath.exp(-0.5j * th))
        elif kind == "z":
            bit = (masks & np.uint64(1 << qs[0])) != 0
            amps = np.where(bit, -amps, amps)
        elif kind == "x":
            masks = masks ^ np.uint64(1 << qs[0])
            order = np.argsort(masks, kind="mergesort")
            masks = masks[order]
            amps = amps[order]
        elif kind == "u1":
            i, j = qs
            G = payload
            bi = np.uint64(1 << i)
            bj = np.uint64(1 << j)
            vi = (masks & bi) != 0
            vj = (masks & bj) != 0
            m00 = (~vi) & (~vj)
            m11 = vi & vj
            m01 = (~vi) & vj
            m10 = vi & (~vj)
            ms = [masks[m00], masks[m11]]
            as_ = [G[0, 0] * amps[m00], G[3, 3] * amps[m11]]
            base_mid = masks & ~(bi | bj)
            if np.any(m01):
                b01 = base_mid[m01]
                a01 = amps[m01]
                ms.extend([b01 | bj, b01 | bi])
                as_.extend([G[1, 1] * a01, G[2, 1] * a01])
            if np.any(m10):
                b10 = base_mid[m10]
                a10 = amps[m10]
                ms.extend([b10 | bj, b10 | bi])
                as_.extend([G[1, 2] * a10, G[2, 2] * a10])
            masks, amps = _coalesce_sorted(ms, as_, amp_tol)
            if masks.size > peak:
                peak = int(masks.size)
        else:
            # Fallback to recovered {u3, rzz} path if mixed gates supplied
            if n_qubits <= 0:
                raise ValueError("n_qubits required for mixed {u3, rzz} ops")
            sym, u_final = recover_u1_blocks_from_ops(n_qubits, ops)
            return run_otoc_sector_sym(sym, u_final, init_qubits, qm, z_psi=z_psi, amp_tol=amp_tol)

    dt = time.perf_counter() - t0
    bit_qm = (masks & np.uint64(1 << qm)) != 0
    prob_sq = amps.real ** 2 + amps.imag ** 2
    exp_z = float(np.sum(np.where(bit_qm, -1.0, 1.0) * prob_sq))
    norm = float(np.sum(prob_sq))
    return {
        "engine": "sector",
        "val": float(z_psi) * exp_z,
        "exp_z": float(exp_z),
        "peak_states": peak,
        "final_states": int(masks.size),
        "norm": norm,
        "seconds": round(dt, 4),
    }


def _coalesce_sorted(
    ms: Sequence[np.ndarray],
    as_: Sequence[np.ndarray],
    amp_tol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if not ms:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.complex128)
    cat_m = np.concatenate(ms)
    if cat_m.size == 0:
        return cat_m, np.empty(0, dtype=np.complex128)
    cat_a = np.concatenate(as_)
    order = np.argsort(cat_m, kind="mergesort")
    cat_m = cat_m[order]
    cat_a = cat_a[order]
    change = np.empty(cat_m.size, dtype=bool)
    change[0] = True
    change[1:] = cat_m[1:] != cat_m[:-1]
    starts = np.flatnonzero(change)
    masks = cat_m[starts]
    amps = np.add.reduceat(cat_a, starts)
    nz = (amps.real ** 2 + amps.imag ** 2) > (amp_tol * amp_tol)
    return masks[nz], amps[nz]


def run_otoc_sector_sym(
    sym_blocks: Sequence[Tuple[str, Tuple[int, int], np.ndarray]],
    u_final: Sequence[np.ndarray],
    init_qubits: Sequence[int],
    qm: int,
    z_psi: int = 1,
    amp_tol: float = 1e-13,
) -> Dict[str, Any]:
    """Execute recovered (u1, dq1) block sequence in sparse sorted uint64 basis."""
    t0 = time.perf_counter()
    init_mask = 0
    for q in init_qubits:
        init_mask |= 1 << int(q)
    masks = np.array([init_mask], dtype=np.uint64)
    amps = np.array([1.0 + 0.0j], dtype=np.complex128)
    peak = 1

    for kind, (i, j), G in sym_blocks:
        bi = np.uint64(1 << i)
        bj = np.uint64(1 << j)
        col = (((masks & bi) != 0).astype(np.int64) << 1) | ((masks & bj) != 0).astype(np.int64)
        base = masks & ~(bi | bj)
        ms: List[np.ndarray] = []
        as_: List[np.ndarray] = []
        if kind == "u1":
            m00, m11, m01, m10 = col == 0, col == 3, col == 1, col == 2
            ms.extend([masks[m00], masks[m11]])
            as_.extend([G[0, 0] * amps[m00], G[3, 3] * amps[m11]])
            if np.any(m01):
                b01, a01 = base[m01], amps[m01]
                ms.extend([b01 | bj, b01 | bi])
                as_.extend([G[1, 1] * a01, G[2, 1] * a01])
            if np.any(m10):
                b10, a10 = base[m10], amps[m10]
                ms.extend([b10 | bj, b10 | bi])
                as_.extend([G[1, 2] * a10, G[2, 2] * a10])
        else:
            for c_val, rows in ((0, (1, 2)), (1, (0, 3)), (2, (0, 3)), (3, (1, 2))):
                sel = col == c_val
                if not np.any(sel):
                    continue
                bsel, asel = base[sel], amps[sel]
                for r in rows:
                    g = G[r, c_val]
                    if abs(g) > 1e-13:
                        off = (bi if (r >> 1) else np.uint64(0)) | (bj if (r & 1) else np.uint64(0))
                        ms.append(bsel | off)
                        as_.append(g * asel)
        masks, amps = _coalesce_sorted(ms, as_, amp_tol)
        if masks.size > peak:
            peak = int(masks.size)

    Obs = u_final[qm].conj().T @ PZ @ u_final[qm]
    if abs(Obs[0, 1]) > 1e-5:
        raise RuntimeError(f"Recovered final frame on qm={qm} is not diagonal in Z basis: {Obs}")
    z_sign = float(Obs[0, 0].real)
    bit_qm = (masks & np.uint64(1 << qm)) != 0
    prob_sq = amps.real ** 2 + amps.imag ** 2
    exp_z = float(np.sum(np.where(bit_qm, -z_sign, z_sign) * prob_sq))
    norm = float(np.sum(prob_sq))
    dt = time.perf_counter() - t0
    return {
        "engine": "sector",
        "val": float(z_psi) * exp_z,
        "exp_z": float(exp_z),
        "peak_states": peak,
        "final_states": int(masks.size),
        "norm": norm,
        "seconds": round(dt, 4),
    }


def _exact_diag_c4_small(
    n_qubits: int,
    forward_ops: Sequence[Tuple[str, Tuple[int, ...], Any]],
    init_qubits: Sequence[int],
    qb: int,
    qm: int,
    z_psi: int = 1,
) -> float:
    """Exact computational-basis dephasing Eq. (160) for C^(4)_diag (batched, N <= 14)."""
    if n_qubits > 14:
        raise ValueError("Exact sum-over-all-intermediate-bitstrings helper is limited to N <= 14")
    # Note: Do not prune W by final Z_M cone when evaluating all basis states |x>,
    # use B-cone reduction only so W itself is exact.
    w_ops = build_echo_ops(forward_ops, qb=qb, qm=qm, k_order=1, light_cone=True)
    # Wait: k_order=1 prunes trailing gates outside cone_M which preserves W^dag Z_M W,
    # Wait: for W|psi> we also need W itself before Z_M, wait - trailing gates disjoint from qm commute with Z_M!
    # Keep k=1 B-cone-only W when preparing probs p(x) to match unpruned |W|psi>|!
    # Build cone_B-reduced W manually so p(x) = |<x|W|psi>|^2 across ALL x is exact:
    cone_b = {qb}
    kept_rev = []
    for op in reversed(forward_ops):
        if cone_b.intersection(op[1]):
            kept_rev.append(op)
            cone_b.update(op[1])
    kept = list(reversed(kept_rev))
    w_exact_ops = kept + [("x", (qb,), None)] + [_invert_forward_op(op) for op in reversed(kept)]

    init_mask = 0
    for q in init_qubits:
        init_mask |= 1 << int(q)

    dim = 1 << n_qubits
    idx_all = np.arange(dim)

    def _apply_batch(mat: np.ndarray, ops_list: Sequence[Tuple[str, Tuple[int, ...], Any]]) -> np.ndarray:
        psi = mat.copy()
        K = psi.shape[1]
        for kind, qs, payload in ops_list:
            if kind == "rz":
                th = float(payload)
                bit = ((idx_all >> qs[0]) & 1) != 0
                ph = np.where(bit, cmath.exp(0.5j * th), cmath.exp(-0.5j * th))
                psi *= ph[:, None]
            elif kind == "x":
                psi = psi[idx_all ^ (1 << qs[0]), :]
            elif kind == "z":
                bit = ((idx_all >> qs[0]) & 1) != 0
                sgn = np.where(bit, -1.0, 1.0)
                psi *= sgn[:, None]
            elif kind == "u1":
                i, j = qs
                G = payload
                ten = psi.reshape([2] * n_qubits + [K])
                ai, aj = n_qubits - 1 - i, n_qubits - 1 - j
                other = [k for k in range(n_qubits) if k not in (ai, aj)]
                axes = other + [ai, aj, n_qubits]
                inv_axes = np.argsort(axes)
                blk = np.transpose(ten, axes).reshape(-1, 4, K)
                out_blk = np.einsum("ab,mbk->mak", G, blk, optimize=False)
                psi = np.transpose(out_blk.reshape([2] * len(other) + [2, 2, K]), inv_axes).reshape(dim, K)
        return psi

    psi0 = np.zeros((dim, 1), dtype=np.complex128)
    psi0[init_mask, 0] = 1.0
    phi1 = _apply_batch(psi0, w_exact_ops)[:, 0]
    probs = phi1.real ** 2 + phi1.imag ** 2
    support = np.flatnonzero(probs > 1e-13)
    if support.size == 0:
        return 0.0

    E_sup = np.zeros((dim, support.size), dtype=np.complex128)
    E_sup[support, np.arange(support.size)] = 1.0
    W_sup = _apply_batch(E_sup, w_ops)
    z_vec = np.where(((idx_all >> qm) & 1) != 0, -1.0, 1.0)
    m_xx = z_vec @ (W_sup.real ** 2 + W_sup.imag ** 2)
    diag_sum = float(np.sum(probs[support] * m_xx))
    return float(z_psi) * diag_sum


# ==============================================================================
# Subcommands
# ==============================================================================

def cmd_theory(args: argparse.Namespace) -> None:
    N = int(args.qubits)
    rows = []
    print(f"{'q':>3s} {'nu':>7s} {'C2_inf':>10s} {'C4_inf':>10s} {'C4_diag':>10s} {'C4_off':>10s} {'log10_Dq':>9s}")
    for q in range(0, N if args.z_psi == 1 else N + 1):
        if q == 0 and args.z_psi == -1:
            continue
        th = exact_u1_otoc_theory(N, q, z_psi=args.z_psi)
        rows.append(th)
        if q % max(1, args.step) == 0 or q in (0, 1, 2, N // 2, 50 if N == 64 else -1, N - 2, N - 1):
            lgd = math.log10(max(1, th["D_q"]))
            print(
                f"{q:3d} {th['nu']:7.4f} {th['c2']:10.6f} {th['c4']:10.6f} "
                f"{th['c4_diag']:10.6f} {th['c4_off']:10.6f} {lgd:9.2f}"
            )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for r in rows:
                r_ser = {k: v for k, v in r.items() if k != "exact"}
                fh.write(json.dumps({"cmd": "theory", **r_ser}) + "\n")
        print(f"Wrote {len(rows)} theory records to {out_p}")


def _write_jsonl(records: Sequence[Dict[str, Any]], out_path: Optional[str]) -> None:
    if not out_path:
        return
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} records to {p}")


def cmd_run(args: argparse.Namespace) -> None:
    if args.gpu and getattr(args, "vram_gb", 0.0) > 0 and getattr(args, "gtt", 0.0) > 0:
        gtt_env(float(args.vram_gb), float(args.gtt))

    wd_stop = _start_rss_watchdog(getattr(args, "max_rss_gb", 0.0))
    try:
        graph = build_matching_graph(
            args.qubits,
            degree=args.degree,
            topology=args.topology,
            graph_seed=args.graph_seed,
            l_couplers=getattr(args, "l_couplers", 4),
            otoc_dist=getattr(args, "otoc_dist", 0),
        )
        fwd = sample_forward_cycle_ops(args.qubits, args.depth, graph, gate_seed=args.gate_seed)
        echo_ops = build_echo_ops(fwd, qb=graph["qb"], qm=graph["qm"], k_order=args.k, light_cone=not args.no_light_cone)

        q_list = args.charges if args.charges else list(range(args.qubits if args.z_psi == 1 else args.qubits + 1))
        use_ops: Any = echo_ops
        if args.transpile or args.engine in ("qrack", "qbdd", "sdrp", "ace", "bridge", "loom"):
            use_ops = compile_ops_to_trapped_ion(echo_ops, args.qubits)

        def _format_run_rec(q_val: int, res_d: Dict[str, Any], th_d: Dict[str, Any]) -> Dict[str, Any]:
            th_v = th_d["c2"] if args.k == 1 else th_d["c4"]
            extra = {k: v for k, v in res_d.items() if k not in ("engine", "val", "seconds")}
            if args.engine == "loom":
                extra.setdefault("ghost_max_width", int(args.ghost_max_width))
            elif args.engine == "ace":
                extra.setdefault("ace_max_width", int(args.ace_max_width))
            return {
                "cmd": "run",
                "section": "run_scan",
                "N": args.qubits,
                "t": args.depth,
                "k": args.k,
                "topology": args.topology,
                "degree": graph["degree"],
                "engine": args.engine,
                "q": q_val,
                "nu": q_val / args.qubits,
                "z_psi": args.z_psi,
                "val": res_d["val"],
                "theory": th_v,
                "diff": res_d["val"] - th_v,
                "seconds": res_d["seconds"],
                **extra,
            }

        vram_gbs = parse_vram_gbs(getattr(args, "vram_gbs", None))

        if getattr(args, "_worker_loop", False):
            worker_gpu = int(getattr(args, "_worker_gpu", -1))
            split_env_str = os.environ.get("_U1_OTOC_SPLIT_DEVICES")
            w_gpu_devices: Optional[List[int]] = None
            if args.gpu:
                if split_env_str:
                    w_gpu_devices = parse_gpus(split_env_str)
                elif worker_gpu >= 0:
                    w_dev = os.environ.get("QRACK_OCL_DEFAULT_DEVICE")
                    w_gpu_devices = [int(w_dev)] if (w_dev is not None and w_dev.lstrip("-").isdigit()) else [worker_gpu]
            while True:
                raw_ln = sys.stdin.readline()
                if not raw_ln:
                    break
                s_ln = raw_ln.strip()
                if not s_ln:
                    continue
                q_val = int(s_ln)
                if (q_val == args.qubits and args.z_psi == 1) or (q_val == 0 and args.z_psi == -1):
                    print(f"@SKIP {q_val}", flush=True)
                    continue
                init_qs = charge_qubits_for_q(graph, q_val, z_psi=args.z_psi)
                th = exact_u1_otoc_theory(args.qubits, q_val, z_psi=args.z_psi)
                if args.engine == "sector":
                    res = run_otoc_sector_native(echo_ops, init_qs, graph["qm"], z_psi=args.z_psi, n_qubits=args.qubits)
                else:
                    res = run_otoc_qrack(
                        args.qubits,
                        use_ops,
                        init_qs,
                        graph["qm"],
                        z_psi=args.z_psi,
                        engine=args.engine,
                        gpu=args.gpu,
                        sdrp=args.sdrp,
                        bonds=args.bonds,
                        seed=args.gate_seed,
                        graph=graph,
                        bridge_patches=args.bridge_patches,
                        bridge_wrap=args.bridge_wrap,
                        bridge_truncation=args.bridge_truncation,
                        bridge_lazy_bonds=args.bridge_lazy_bonds,
                        bridge_rzz=args.bridge_rzz,
                        bridge_order=args.bridge_order,
                        ace_max_width=args.ace_max_width,
                        ace_lrc=args.ace_lrc,
                        ace_lrr=args.ace_lrr,
                        ace_torus=args.ace_torus,
                        ace_error_detection=args.ace_error_detection,
                        ace_boundary_rep=args.ace_boundary_rep,
                        ace_authority=args.ace_authority,
                        ace_layout=args.ace_layout,
                        loom_mode=args.loom_mode,
                        loom_chips=args.loom_chips,
                        loom_inside=args.loom_inside,
                        ghost_hops=args.ghost_hops,
                        ghost_max_width=args.ghost_max_width,
                        loom_readout=args.loom_readout,
                        gpu_devices=w_gpu_devices,
                        vram_gbs=vram_gbs or None,
                    )
                rec = _format_run_rec(q_val, res, th)
                if worker_gpu >= 0:
                    rec["gpu_device"] = worker_gpu
                print(f"@REC {json.dumps(rec)}", flush=True)
            return

        if args.export_qasm:
            nat = compile_ops_to_trapped_ion(echo_ops, args.qubits)
            export_split_qasm(
                nat,
                graph,
                Path(args.export_qasm),
                k_order=args.k,
                t_cycles=args.depth,
                z_psi=args.z_psi,
                qs=q_list,
            )
            print(f"Exported split OpenQASM 2 to {args.export_qasm} ({sum(1 for x in nat if x[0]=='rzz')} RZZ, {sum(1 for x in nat if x[0]=='u3')} U3)")

        eff_chips = max(1, min(int(args.loom_chips), args.qubits))
        eff_patches = max(1, min(int(args.bridge_patches), args.qubits))

        def _matches_run_cfg(rec: Dict[str, Any], q_val: int) -> bool:
            if (
                rec.get("cmd") != "run"
                or rec.get("N") != args.qubits
                or rec.get("t") != args.depth
                or rec.get("k") != args.k
                or rec.get("topology") != args.topology
                or rec.get("engine") != args.engine
                or rec.get("z_psi") != args.z_psi
                or rec.get("q") != q_val
            ):
                return False
            if args.engine == "loom":
                exp_hops = int(args.ghost_hops) if args.loom_mode == "ghost" else 0
                if (
                    rec.get("loom_mode") != args.loom_mode
                    or rec.get("loom_chips") != eff_chips
                    or rec.get("loom_inside") != args.loom_inside
                    or rec.get("ghost_hops") != exp_hops
                ):
                    return False
                if args.loom_mode == "ghost" and "ghost_max_width" in rec:
                    return rec.get("ghost_max_width") == int(args.ghost_max_width)
                return True
            if args.engine == "bridge":
                return rec.get("bonds") == int(args.bonds) and rec.get("bridge_patches") == eff_patches
            if args.engine == "ace":
                if rec.get("ace_layout") != args.ace_layout:
                    return False
                if "ace_max_width" in rec:
                    return rec.get("ace_max_width") == int(args.ace_max_width)
                return True
            return True

        resume = bool(getattr(args, "resume", False) and args.out)
        cached_by_q: Dict[int, Dict[str, Any]] = {}
        out_fh = None
        if resume:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.exists():
                with out_p.open("r", encoding="utf-8") as rfh:
                    for ln in rfh:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rec = json.loads(ln)
                        except ValueError:
                            continue
                        qv = rec.get("q")
                        if isinstance(qv, int) and _matches_run_cfg(rec, qv):
                            cached_by_q[qv] = rec
            out_fh = out_p.open("a", encoding="utf-8")

        run_qs = [
            q for q in q_list
            if not ((q == args.qubits and args.z_psi == 1) or (q == 0 and args.z_psi == -1))
        ]
        pending_qs = [q for q in run_qs if q not in cached_by_q]

        gpu_ids = parse_gpus(getattr(args, "gpus", None))
        gpu_iso = str(getattr(args, "gpu_isolation", "auto") or "auto")
        multi_mode = str(getattr(args, "multi_gpu_mode", "auto") or "auto")
        per_gpu = max(1, int(getattr(args, "per_gpu", 1) or 1))
        req_workers = int(getattr(args, "workers", 0) or 0)
        eff_vram_1 = min(vram_gbs) if vram_gbs else float(getattr(args, "vram_gb", 0.0) or 0.0)
        eff_gtt = float(getattr(args, "gtt", 0.0) or 0.0)

        single_fits = True
        if args.gpu and len(gpu_ids) >= 2 and eff_vram_1 > 0.0 and multi_mode == "auto" and args.engine != "sector":
            if args.engine == "loom":
                single_fits = bool(
                    plan_otoc_loom(
                        args.qubits,
                        ops=use_ops,
                        qm=graph["qm"],
                        loom_mode=args.loom_mode,
                        loom_chips=args.loom_chips,
                        loom_inside=args.loom_inside,
                        ghost_hops=args.ghost_hops,
                        ghost_max_width=args.ghost_max_width,
                        ace_max_width=args.ace_max_width,
                        ace_error_detection=args.ace_error_detection,
                        ace_boundary_rep=args.ace_boundary_rep,
                        graph=graph,
                        vram_gb=eff_vram_1,
                        n_gpus=1,
                        gtt_gb=eff_gtt,
                    )["fits"]
                )
            elif args.engine == "ace":
                single_fits = bool(
                    plan_otoc_ace(
                        args.qubits,
                        topology=args.topology,
                        ace_max_width=args.ace_max_width,
                        ace_lrc=args.ace_lrc,
                        ace_lrr=args.ace_lrr,
                        ace_torus=args.ace_torus,
                        ace_error_detection=args.ace_error_detection,
                        ace_boundary_rep=args.ace_boundary_rep,
                        vram_gb=eff_vram_1,
                        n_gpus=1,
                        gtt_gb=eff_gtt,
                    )["fits"]
                )
            elif args.engine == "bridge":
                single_fits = bool(
                    plan_otoc_bridge(
                        args.qubits,
                        bonds=args.bonds,
                        bridge_patches=args.bridge_patches,
                        bridge_wrap=args.bridge_wrap,
                        vram_gb=eff_vram_1,
                        n_gpus=1,
                        gtt_gb=eff_gtt,
                    )["fits"]
                )
            else:
                p_q1 = plan_otoc_qrack(args.qubits, vram_gb=eff_vram_1, n_gpus=1, gtt_gb=eff_gtt)
                single_fits = bool(p_q1["resident_gpu"])

        if args.gpu and len(gpu_ids) >= 2 and args.engine != "sector" and (
            multi_mode == "split"
            or (multi_mode == "auto" and (not single_fits or (len(pending_qs) == 1 and args.engine in ("loom", "ace"))))
        ):
            eff_mode = "split"
        elif multi_mode != "split" and len(pending_qs) >= 2 and (
            (args.gpu and gpu_ids and (len(gpu_ids) * per_gpu >= 2 or req_workers >= 2))
            or ((not args.gpu or not gpu_ids) and req_workers >= 2)
        ):
            eff_mode = "parallel"
        else:
            eff_mode = "single"

        def _build_child_cmd() -> List[str]:
            cmd_c = [
                sys.executable,
                os.path.abspath(__file__),
                *(["--gpu"] if args.gpu else []),
                "run",
                "--qubits", str(args.qubits),
                "--depth", str(args.depth),
                "--k", str(args.k),
                "--degree", str(args.degree),
                "--topology", str(args.topology),
                "--l-couplers", str(getattr(args, "l_couplers", 4)),
                "--otoc-dist", str(getattr(args, "otoc_dist", 0)),
                "--graph-seed", str(args.graph_seed),
                "--gate-seed", str(args.gate_seed),
                "--z-psi", str(args.z_psi),
                "--engine", str(args.engine),
                "--sdrp", str(args.sdrp),
                "--bonds", str(args.bonds),
                "--bridge-patches", str(args.bridge_patches),
                *(["--bridge-wrap"] if args.bridge_wrap else []),
                "--bridge-truncation", str(args.bridge_truncation),
                "--bridge-lazy-bonds", str(args.bridge_lazy_bonds),
                "--bridge-rzz", str(args.bridge_rzz),
                "--bridge-order", str(args.bridge_order),
                "--ace-max-width", str(args.ace_max_width),
                "--ace-lrc", str(args.ace_lrc),
                "--ace-lrr", str(args.ace_lrr),
                *(["--ace-torus"] if args.ace_torus else []),
                ("--ace-error-detection" if args.ace_error_detection else "--no-ace-error-detection"),
                ("--ace-boundary-rep" if args.ace_boundary_rep else "--no-ace-boundary-rep"),
                "--ace-authority", str(args.ace_authority),
                "--ace-layout", str(args.ace_layout),
                "--loom", str(args.loom_mode),
                "--loom-chips", str(args.loom_chips),
                "--loom-inside", str(args.loom_inside),
                "--ghost-hops", str(args.ghost_hops),
                "--ghost-max-width", str(args.ghost_max_width),
                "--loom-readout", str(args.loom_readout),
                *(["--no-light-cone"] if args.no_light_cone else []),
                *(["--transpile"] if args.transpile else []),
                "--vram-gb", str(getattr(args, "vram_gb", 0.0) or 0.0),
                "--gtt", str(eff_gtt),
                *(["--vram-gbs", str(args.vram_gbs)] if getattr(args, "vram_gbs", None) else []),
                "--_worker-loop",
            ]
            return cmd_c

        print(
            f"Circuit N={args.qubits}, t={args.depth}, k={args.k}, topo={args.topology}(d={graph['degree']}), "
            f"qm={graph['qm']}, qb={graph['qb']}, diam={graph['diameter']}, engine={args.engine}, ops={len(use_ops)}"
        )
        print(f"{'q':>3s} {'val':>11s} {'theory':>11s} {'diff':>10s} {'sec':>8s}")
        rows: List[Dict[str, Any]] = []
        new_count = 0
        try:
            for q in run_qs:
                if q in cached_by_q:
                    rec = cached_by_q[q]
                    print(
                        f"{q:3d} {float(rec['val']):11.6f} {float(rec['theory']):11.6f} "
                        f"{float(rec['diff']):+10.6f} {float(rec['seconds']):8.3f}"
                    )
                    rows.append(rec)

            if pending_qs and eff_mode == "parallel":
                if args.gpu and gpu_ids:
                    if req_workers >= 2:
                        slots: List[Tuple[Optional[int], int]] = [
                            (gpu_ids[i % len(gpu_ids)], i // len(gpu_ids))
                            for i in range(req_workers)
                        ]
                    else:
                        slots = [(g, k) for k in range(per_gpu) for g in gpu_ids]
                    slots = slots[:len(pending_qs)]
                    print(
                        f"# multi-device parallel: {len(slots)} worker(s) across GPUs {gpu_ids} "
                        f"(mode=parallel, isolation={gpu_iso})",
                        flush=True,
                    )
                else:
                    n_w = min(len(pending_qs), max(2, req_workers))
                    slots = [(None, k) for k in range(n_w)]
                    print(f"# multi-worker parallel: {len(slots)} CPU worker(s) across {len(pending_qs)} charges", flush=True)

                q_work: queue.Queue[int] = queue.Queue()
                for q in pending_qs:
                    q_work.put(q)
                child_base = _build_child_cmd()
                io_lock = threading.Lock()
                rec_by_q: Dict[int, Dict[str, Any]] = {}
                procs: List[subprocess.Popen] = []

                try:
                    for g_slot, _k_slot in slots:
                        c_cmd = list(child_base)
                        if g_slot is not None:
                            c_cmd += ["--_worker-gpu", str(g_slot)]
                            c_env = build_gpu_worker_env(
                                g_slot,
                                gpu_isolation=gpu_iso,
                                vram_gb=float(getattr(args, "vram_gb", 0.0) or 0.0),
                                gtt_gb=eff_gtt,
                            )
                        else:
                            c_env = os.environ.copy()
                        proc = subprocess.Popen(
                            c_cmd,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            bufsize=1,
                            env=c_env,
                        )
                        procs.append(proc)

                    def _worker_thread(slot_idx: int) -> None:
                        nonlocal new_count
                        g_slot, _ = slots[slot_idx]
                        proc = procs[slot_idx]
                        assert proc.stdin is not None and proc.stdout is not None
                        while True:
                            try:
                                q_val = q_work.get_nowait()
                            except queue.Empty:
                                break
                            try:
                                proc.stdin.write(f"{q_val}\n")
                                proc.stdin.flush()
                                rec: Optional[Dict[str, Any]] = None
                                while True:
                                    ln = proc.stdout.readline()
                                    if not ln:
                                        rc = proc.wait()
                                        raise RuntimeError(
                                            f"Worker slot {slot_idx} (gpu={g_slot}) exited (rc={rc}) while running q={q_val}"
                                        )
                                    if ln.startswith("@REC "):
                                        rec = json.loads(ln[5:])
                                        break
                                    if ln.startswith("@SKIP "):
                                        break
                                    s_out = ln.strip()
                                    if s_out and not s_out.startswith("Circuit N="):
                                        with io_lock:
                                            print(s_out, flush=True)
                                if rec is not None:
                                    tag = f"  [gpu{g_slot}]" if g_slot is not None else f"  [w{slot_idx}]"
                                    with io_lock:
                                        print(
                                            f"{q_val:3d} {float(rec['val']):11.6f} {float(rec['theory']):11.6f} "
                                            f"{float(rec['diff']):+10.6f} {float(rec['seconds']):8.3f}{tag}",
                                            flush=True,
                                        )
                                        rec_by_q[q_val] = rec
                                        if out_fh is not None:
                                            out_fh.write(json.dumps(rec) + "\n")
                                            out_fh.flush()
                                            new_count += 1
                            finally:
                                q_work.task_done()

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slots)) as ex:
                        futs = [ex.submit(_worker_thread, i) for i in range(len(slots))]
                        for fut in futs:
                            fut.result()
                finally:
                    for proc in procs:
                        try:
                            if proc.stdin and not proc.stdin.closed:
                                proc.stdin.close()
                        except OSError:
                            pass
                    for proc in procs:
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()

                for q_val in pending_qs:
                    if q_val in rec_by_q:
                        rows.append(rec_by_q[q_val])

            elif pending_qs:
                single_gpu_devices: Optional[List[int]] = None
                use_isolated_child = False
                child_env = os.environ.copy()

                if eff_mode == "split":
                    print(
                        f"# multi-device split: distributing {args.engine} across GPUs {gpu_ids} (isolation={gpu_iso})",
                        flush=True,
                    )
                    split_env, local_gpu_ids = build_multi_gpu_env(
                        gpu_ids,
                        gpu_isolation=gpu_iso,
                        vram_gb=float(getattr(args, "vram_gb", 0.0) or 0.0),
                        gtt_gb=eff_gtt,
                    )
                    single_gpu_devices = local_gpu_ids
                    if split_env.get("OCL_ICD_VENDORS") != os.environ.get("OCL_ICD_VENDORS"):
                        use_isolated_child = True
                        child_env = {
                            **split_env,
                            "_U1_OTOC_SPLIT_DEVICES": ",".join(str(x) for x in local_gpu_ids),
                        }
                    else:
                        for k in ("QRACK_OCL_DEFAULT_DEVICE", "QRACK_QPAGER_DEVICES", "QRACK_QUNITMULTI_DEVICES"):
                            if k in split_env:
                                os.environ[k] = split_env[k]
                elif args.gpu and len(gpu_ids) == 1:
                    w_env = build_gpu_worker_env(
                        gpu_ids[0],
                        gpu_isolation=gpu_iso,
                        vram_gb=float(getattr(args, "vram_gb", 0.0) or 0.0),
                        gtt_gb=eff_gtt,
                    )
                    local_d = int(w_env.get("QRACK_OCL_DEFAULT_DEVICE", str(gpu_ids[0])))
                    single_gpu_devices = [local_d]
                    if w_env.get("OCL_ICD_VENDORS") != os.environ.get("OCL_ICD_VENDORS"):
                        use_isolated_child = True
                        child_env = w_env
                    else:
                        for k in ("QRACK_OCL_DEFAULT_DEVICE", "QRACK_QPAGER_DEVICES", "QRACK_QUNITMULTI_DEVICES"):
                            if k in w_env:
                                os.environ[k] = w_env[k]

                if use_isolated_child:
                    c_cmd = _build_child_cmd() + (["--_worker-gpu", str(gpu_ids[0])] if len(gpu_ids) == 1 else [])
                    proc = subprocess.Popen(
                        c_cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        env=child_env,
                    )
                    try:
                        assert proc.stdin is not None and proc.stdout is not None
                        for q_val in pending_qs:
                            proc.stdin.write(f"{q_val}\n")
                            proc.stdin.flush()
                            rec = None
                            while True:
                                ln = proc.stdout.readline()
                                if not ln:
                                    rc = proc.wait()
                                    raise RuntimeError(f"Isolated GPU worker exited (rc={rc}) at q={q_val}")
                                if ln.startswith("@REC "):
                                    rec = json.loads(ln[5:])
                                    break
                                if ln.startswith("@SKIP "):
                                    break
                                s_out = ln.strip()
                                if s_out and not s_out.startswith("Circuit N="):
                                    print(s_out, flush=True)
                            if rec is not None:
                                print(
                                    f"{q_val:3d} {float(rec['val']):11.6f} {float(rec['theory']):11.6f} "
                                    f"{float(rec['diff']):+10.6f} {float(rec['seconds']):8.3f}",
                                    flush=True,
                                )
                                rows.append(rec)
                                if out_fh is not None:
                                    out_fh.write(json.dumps(rec) + "\n")
                                    out_fh.flush()
                                    new_count += 1
                    finally:
                        try:
                            if proc.stdin and not proc.stdin.closed:
                                proc.stdin.close()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                else:
                    for q_val in pending_qs:
                        init_qs = charge_qubits_for_q(graph, q_val, z_psi=args.z_psi)
                        th = exact_u1_otoc_theory(args.qubits, q_val, z_psi=args.z_psi)
                        if args.engine == "sector":
                            res = run_otoc_sector_native(echo_ops, init_qs, graph["qm"], z_psi=args.z_psi, n_qubits=args.qubits)
                        else:
                            res = run_otoc_qrack(
                                args.qubits,
                                use_ops,
                                init_qs,
                                graph["qm"],
                                z_psi=args.z_psi,
                                engine=args.engine,
                                gpu=args.gpu,
                                sdrp=args.sdrp,
                                bonds=args.bonds,
                                seed=args.gate_seed,
                                graph=graph,
                                bridge_patches=args.bridge_patches,
                                bridge_wrap=args.bridge_wrap,
                                bridge_truncation=args.bridge_truncation,
                                bridge_lazy_bonds=args.bridge_lazy_bonds,
                                bridge_rzz=args.bridge_rzz,
                                bridge_order=args.bridge_order,
                                ace_max_width=args.ace_max_width,
                                ace_lrc=args.ace_lrc,
                                ace_lrr=args.ace_lrr,
                                ace_torus=args.ace_torus,
                                ace_error_detection=args.ace_error_detection,
                                ace_boundary_rep=args.ace_boundary_rep,
                                ace_authority=args.ace_authority,
                                ace_layout=args.ace_layout,
                                loom_mode=args.loom_mode,
                                loom_chips=args.loom_chips,
                                loom_inside=args.loom_inside,
                                ghost_hops=args.ghost_hops,
                                ghost_max_width=args.ghost_max_width,
                                loom_readout=args.loom_readout,
                                gpu_devices=single_gpu_devices,
                                vram_gbs=vram_gbs or None,
                            )
                        th_v = th["c2"] if args.k == 1 else th["c4"]
                        print(f"{q_val:3d} {res['val']:11.6f} {th_v:11.6f} {res['val'] - th_v:+10.6f} {res['seconds']:8.3f}")
                        rec = _format_run_rec(q_val, res, th)
                        rows.append(rec)
                        if out_fh is not None:
                            out_fh.write(json.dumps(rec) + "\n")
                            out_fh.flush()
                            new_count += 1
        finally:
            if out_fh is not None:
                out_fh.close()
        if resume:
            print(f"# resume: {len(cached_by_q)} cached, wrote {new_count} new records to {args.out}")
        else:
            _write_jsonl(rows, args.out)
    finally:
        if wd_stop is not None:
            wd_stop.set()


def cmd_decomp(args: argparse.Namespace) -> None:
    """Measure Z_4 random phase-mask diagonal OTOC and compare vs Eq. (160) & Prop B.2.1."""
    graph = build_matching_graph(
        args.qubits,
        degree=args.degree,
        topology=args.topology,
        graph_seed=args.graph_seed,
        l_couplers=getattr(args, "l_couplers", 4),
        otoc_dist=getattr(args, "otoc_dist", 0),
    )
    fwd = sample_forward_cycle_ops(args.qubits, args.depth, graph, gate_seed=args.gate_seed)
    q = args.q
    init_qs = charge_qubits_for_q(graph, q, z_psi=args.z_psi)
    qm, qb = graph["qm"], graph["qb"]

    echo_full = build_echo_ops(fwd, qb=qb, qm=qm, k_order=2, light_cone=True)
    res_c4 = run_otoc_qrack(args.qubits, echo_full, init_qs, qm, z_psi=args.z_psi, engine="qrack", gpu=args.gpu)
    c4_tot = res_c4["val"]

    rng = np.random.default_rng(args.mask_seed)
    est_vals = []
    for _ in range(args.masks):
        mask_s = rng.integers(0, 4, size=args.qubits).tolist()
        masked_ops = build_echo_ops(fwd, qb=qb, qm=qm, k_order=2, light_cone=True, phase_mask_s=mask_s)
        est_vals.append(run_otoc_qrack(args.qubits, masked_ops, init_qs, qm, z_psi=args.z_psi, engine="qrack", gpu=args.gpu)["val"])

    diag_mc = float(np.mean(est_vals))
    diag_se = float(np.std(est_vals, ddof=1) / math.sqrt(len(est_vals))) if len(est_vals) > 1 else 0.0
    diag_exact = _exact_diag_c4_small(args.qubits, fwd, init_qs, qb=qb, qm=qm, z_psi=args.z_psi)
    off_exact = c4_tot - diag_exact
    th = exact_u1_otoc_theory(args.qubits, q, z_psi=args.z_psi)

    print(
        f"N={args.qubits}, t={args.depth}, q={q}: C4={c4_tot:.6f} (th={th['c4']:.6f}), "
        f"C4_diag(Z4 MC, M={args.masks})={diag_mc:.6f}+-{diag_se:.6f}, "
        f"C4_diag(exact Eq.160)={diag_exact:.6f} (th={th['c4_diag']:.6f}), "
        f"C4_off={off_exact:.6f} (th={th['c4_off']:.6f})"
    )
    if args.out:
        conv_m = []
        m_pts = sorted({m for m in (2, 4, 8, 16, 32, 64, args.masks) if m <= len(est_vals)})
        arr = np.asarray(est_vals, dtype=float)
        for m in m_pts:
            sub = arr[:m]
            mu = float(np.mean(sub))
            se = float(np.std(sub, ddof=1) / math.sqrt(m)) if m > 1 else 0.0
            conv_m.append({"m": m, "mean": mu, "se": se, "abs_err": abs(mu - diag_exact)})
        rec = {
            "cmd": "decomp",
            "section": "decomp_single",
            "N": args.qubits,
            "t": args.depth,
            "q": q,
            "masks": args.masks,
            "c4": c4_tot,
            "c4_th": th["c4"],
            "c4_diag_mc": diag_mc,
            "c4_diag_se": diag_se,
            "c4_diag_exact": diag_exact,
            "c4_diag_th": th["c4_diag"],
            "c4_off_exact": off_exact,
            "c4_off_th": th["c4_off"],
            "convergence": conv_m,
        }
        _write_jsonl([rec], args.out)


def _postselect_charge_shots(
    sim: "QrackSimulator",
    shots: int,
    q: int,
    qm: int,
    z_psi: int,
    p_leak_1: float,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    """Sample shots non-destructively from PyQrack statevector, apply trapped-ion
    charge-changing + dark-state |1> leakage channel, and post-select |y| in {q-2, q, q+2}."""
    allowed = {q - 2, q, q + 2}
    nq = sim.num_qubits()
    sampled_masks = sim.measure_shots(list(range(nq)), int(shots))
    raw_z = []
    kept_z = []
    for mask in sampled_masks:
        mask = int(mask)
        noisy_mask = 0
        for w in range(nq):
            b = (mask >> w) & 1
            if rng.random() < p_leak_1:
                # Out-of-manifold leakage reads dark as |1> in Helios fluorescence detection
                b = 1 if (rng.random() < 0.72) else 0
            if b:
                noisy_mask |= 1 << w
        # Weight-preserving pair swap / dark readout on qm (models in-band depolarizing + dark state)
        if p_leak_1 > 0.0 and rng.random() < min(0.5, 1.4 * p_leak_1):
            noisy_mask |= 1 << qm
        mz = 1.0 if ((noisy_mask >> qm) & 1) == 0 else -1.0
        raw_z.append(float(z_psi) * mz)
        if noisy_mask.bit_count() in allowed:
            kept_z.append(float(z_psi) * mz)
    return {
        "raw_mean": float(np.mean(raw_z)),
        "ps_mean": float(np.mean(kept_z)) if kept_z else float(np.mean(raw_z)),
        "ps_se": float(np.std(kept_z, ddof=1) / math.sqrt(len(kept_z))) if len(kept_z) > 1 else 0.05,
        "survival_rate": len(kept_z) / max(1, shots),
    }


def cmd_mitigate(args: argparse.Namespace) -> None:
    """Simulate Helios charge postselection & 1-parameter tail-anchored LOO shift."""
    graph = build_matching_graph(
        args.qubits,
        degree=args.degree,
        topology=args.topology,
        graph_seed=args.graph_seed,
        l_couplers=getattr(args, "l_couplers", 4),
        otoc_dist=getattr(args, "otoc_dist", 0),
    )
    fwd = sample_forward_cycle_ops(args.qubits, args.depth, graph, gate_seed=args.gate_seed)
    echo_ops = compile_ops_to_trapped_ion(
        build_echo_ops(fwd, qb=graph["qb"], qm=graph["qm"], k_order=2, light_cone=True),
        args.qubits,
    )
    qm = graph["qm"]
    rng = np.random.default_rng(args.seed)
    tail_qs = [0, 1, args.qubits - 2, args.qubits - 1]
    all_qs = list(range(args.qubits))

    exact_vals, raw_unps, ps_vals, ps_ses, survs = {}, {}, {}, {}, {}
    for q in all_qs:
        init_qs = charge_qubits_for_q(graph, q, z_psi=1)
        sim = _make_qrack_sim(args.qubits, gpu=args.gpu)
        for wire in init_qs:
            sim.x(wire)
        for kind, qs_op, payload in echo_ops:
            _apply_op_qrack(sim, kind, qs_op, payload)
        exact_vals[q] = 1.0 - 2.0 * float(sim.prob(qm))
        shots_res = _postselect_charge_shots(sim, args.shots, q=q, qm=qm, z_psi=1, p_leak_1=args.leakage, rng=rng)
        raw_unps[q] = shots_res["raw_mean"]
        ps_vals[q] = shots_res["ps_mean"]
        ps_ses[q] = shots_res["ps_se"]
        survs[q] = shots_res["survival_rate"]

    # 1-parameter LOO-calibrated shift using tail calibration sectors
    residuals = [exact_vals[q] - ps_vals[q] for q in tail_qs]
    weights = [1.0 / max(1e-6, ps_ses[q] ** 2) for q in tail_qs]
    b_shift = sum(w * r for w, r in zip(weights, residuals)) / sum(weights)
    print(f"Helios mitigation simulation (N={args.qubits}, t={args.depth}, p_leak={args.leakage}, shots={args.shots}, tail={tail_qs}):")
    print(f"Calibrated additive shift b = {b_shift:+.4f}")
    print(f"{'q':>3s} {'exact':>9s} {'ps_raw':>9s} {'mitigated':>9s} {'surv%':>7s}")
    rows: List[Dict[str, Any]] = []
    for q in all_qs:
        mit = max(-1.0, min(1.0, ps_vals[q] + b_shift))
        print(f"{q:3d} {exact_vals[q]:9.5f} {ps_vals[q]:9.5f} {mit:9.5f} {100*survs[q]:7.1f}")
        rows.append(
            {
                "cmd": "mitigate",
                "section": "mitigate_scan",
                "N": args.qubits,
                "t": args.depth,
                "q": q,
                "c4_exact": exact_vals[q],
                "raw_unps": raw_unps[q],
                "ps_raw": ps_vals[q],
                "ps_se": ps_ses[q],
                "b_shift": b_shift,
                "mitigated": mit,
                "survival_rate": survs[q],
            }
        )
    _write_jsonl(rows, args.out)


def _open_zenodo_source(args: argparse.Namespace):
    if args.dir:
        base = Path(args.dir)
        return None, base
    zip_path = Path(args.zip) if args.zip else Path("/tmp/bq_u1_otoc_circuits.zip")
    if args.download and not zip_path.exists():
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DEFAULT_ZENODO_URL} -> {zip_path} ...")
        urllib.request.urlretrieve(DEFAULT_ZENODO_URL, zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Zenodo archive not found at {zip_path}. Pass --zip PATH, --dir DIR, or --download."
        )
    zf = zipfile.ZipFile(zip_path, "r")
    return zf, None


def _read_zenodo_text(zf: Optional[zipfile.ZipFile], base: Optional[Path], rel_path: str) -> str:
    if zf is not None:
        return zf.read(f"u1_otoc_circuits/{rel_path}").decode("utf-8")
    assert base is not None
    return (base / rel_path).read_text(encoding="utf-8")


def cmd_zenodo(args: argparse.Namespace) -> None:
    """Validate against official BlueQubit Zenodo dataset (10.5281/zenodo.24906483)."""
    wd_stop = _start_rss_watchdog(getattr(args, "max_rss_gb", 0.0))
    zf, base = _open_zenodo_source(args)
    try:
        vals_csv = _read_zenodo_text(zf, base, "N34_seed11685/values.csv").splitlines()
        ref_map: Dict[Tuple[str, int, int], Tuple[float, str]] = {}
        for ln in vals_csv[1:]:
            parts = ln.strip().split(",")
            if len(parts) == 5:
                ref_map[(parts[0], int(parts[1]), int(parts[2]))] = (float(parts[3]), parts[4])

        n34_meta = json.loads(_read_zenodo_text(zf, base, "N34_seed11685/meta.json"))
        n64_meta = json.loads(_read_zenodo_text(zf, base, "N64_t14_seed11685/meta.json"))

        resume = bool(getattr(args, "resume", False) and args.out)
        cached: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        out_fh = None
        if resume:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.exists():
                with out_p.open("r", encoding="utf-8") as rfh:
                    for ln in rfh:
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            rec = json.loads(ln)
                        except ValueError:
                            continue
                        if rec.get("cmd") == "zenodo":
                            k = (rec.get("dataset"), rec.get("order"), rec.get("t"), rec.get("q"))
                            cached[k] = rec
            out_fh = out_p.open("a", encoding="utf-8")

        out_rows = []
        new_count = 0
        try:
            n34_qs = args.n34_charges if args.n34_charges else [0, 1, 2, 32, 33]
            print("=== Zenodo N34_seed11685 Validation vs values.csv ===")
            print(f"{'order':>5s} {'t':>3s} {'q':>3s} {'engine':>8s} {'computed':>11s} {'ref_csv':>11s} {'abs_err':>10s} {'ref_backend'}")
            for order, t_val in (("C2", 10), ("C4", 10), ("C4", 12), ("C4", 50)):
                folder = f"{order}_t{t_val}"
                c_meta = n34_meta["circuits"][folder] if "circuits" in n34_meta and folder in n34_meta["circuits"] else n34_meta
                qm34 = int(c_meta.get("qm", 0))
                need_load = any(
                    not (order == "C4" and t_val == 50 and q not in (0, 33))
                    and ("N34_seed11685", order, t_val, q) not in cached
                    for q in n34_qs
                )
                sym_blocks: Any = None
                u_final: Any = None
                if need_load:
                    body_text = _read_zenodo_text(zf, base, f"N34_seed11685/{folder}/body.qasm")
                    n_q, ops = parse_qasm_ops(body_text)
                    sym_blocks, u_final = recover_u1_blocks_from_ops(n_q, ops)
                for q in n34_qs:
                    if order == "C4" and t_val == 50 and q not in (0, 33):
                        continue
                    ck = ("N34_seed11685", order, t_val, q)
                    if ck in cached:
                        row = cached[ck]
                        rv = row.get("ref")
                        ae = row.get("abs_err")
                        rv_s = f"{float(rv):11.8f}" if rv is not None and math.isfinite(float(rv)) else f"{'n/a':>11s}"
                        ae_s = f"{float(ae):10.2e}" if ae is not None and math.isfinite(float(ae)) else f"{'n/a':>10s}"
                        print(
                            f"{order:>5s} {t_val:3d} {q:3d} {'sector':>8s} {float(row['val']):11.8f} {rv_s} "
                            f"{ae_s} {row.get('ref_backend', 'n/a')}"
                        )
                        out_rows.append(row)
                        continue
                    try:
                        l1_text = _read_zenodo_text(zf, base, f"N34_seed11685/{folder}/layer1_q{q:02d}.qasm")
                    except (KeyError, FileNotFoundError) as exc:
                        print(f"# skip {folder} q={q}: missing layer1 QASM ({exc})", file=sys.stderr)
                        continue
                    init_qs = [int(x) for x in re.findall(r"x\s+q\[(\d+)\]\s*;", l1_text)]
                    res = run_otoc_sector_sym(sym_blocks, u_final, init_qs, qm34, z_psi=1)
                    ref_pair = ref_map.get((order, t_val, q))
                    if ref_pair is not None:
                        ref_val: Optional[float] = ref_pair[0]
                        ref_eng = ref_pair[1]
                        err: Optional[float] = abs(res["val"] - ref_pair[0])
                        rv_s = f"{ref_val:11.8f}"
                        ae_s = f"{err:10.2e}"
                    else:
                        ref_val = None
                        ref_eng = "n/a"
                        err = None
                        rv_s = f"{'n/a':>11s}"
                        ae_s = f"{'n/a':>10s}"
                    print(
                        f"{order:>5s} {t_val:3d} {q:3d} {'sector':>8s} {res['val']:11.8f} {rv_s} "
                        f"{ae_s} {ref_eng}"
                    )
                    row = {
                        "cmd": "zenodo",
                        "dataset": "N34_seed11685",
                        "order": order,
                        "t": t_val,
                        "q": q,
                        "val": res["val"],
                        "ref": ref_val,
                        "abs_err": err,
                        "ref_backend": ref_eng,
                        "peak_states": res["peak_states"],
                        "seconds": res["seconds"],
                    }
                    out_rows.append(row)
                    if out_fh is not None:
                        out_fh.write(json.dumps(row) + "\n")
                        out_fh.flush()
                        new_count += 1

            print("\n=== Zenodo N64_t14_seed11685 Exact Calibration Tails (Helios circuit) ===")
            n64_qs = args.n64_charges if args.n64_charges else [0, 1, 2, 62, 63]
            need_n64 = any(("N64_t14_seed11685", "C4", 14, q) not in cached for q in n64_qs)
            sym64: Any = None
            uf64: Any = None
            if need_n64:
                n64_body = _read_zenodo_text(zf, base, "N64_t14_seed11685/body.qasm")
                n64_q, ops64 = parse_qasm_ops(n64_body)
                sym64, uf64 = recover_u1_blocks_from_ops(n64_q, ops64)
            print(f"{'q':>3s} {'exact_C4':>11s} {'C4_inf(th)':>11s} {'peak_states':>12s} {'sec':>8s}")
            for q in n64_qs:
                ck = ("N64_t14_seed11685", "C4", 14, q)
                if ck in cached:
                    row = cached[ck]
                    print(
                        f"{q:3d} {float(row['val']):11.8f} {float(row['c4_inf']):11.8f} "
                        f"{int(row['peak_states']):12d} {float(row['seconds']):8.3f}"
                    )
                    out_rows.append(row)
                    continue
                try:
                    l1_text = _read_zenodo_text(zf, base, f"N64_t14_seed11685/layer1_q{q:02d}.qasm")
                except (KeyError, FileNotFoundError) as exc:
                    print(f"# skip N64_t14 q={q}: missing layer1 QASM ({exc})", file=sys.stderr)
                    continue
                init_qs = [int(x) for x in re.findall(r"x\s+q\[(\d+)\]\s*;", l1_text)]
                res = run_otoc_sector_sym(sym64, uf64, init_qs, n64_meta["qm"], z_psi=1)
                th = exact_u1_otoc_theory(64, q, z_psi=1)
                print(f"{q:3d} {res['val']:11.8f} {th['c4']:11.8f} {res['peak_states']:12d} {res['seconds']:8.3f}")
                row = {
                    "cmd": "zenodo",
                    "dataset": "N64_t14_seed11685",
                    "order": "C4",
                    "t": 14,
                    "q": q,
                    "val": res["val"],
                    "c4_inf": th["c4"],
                    "peak_states": res["peak_states"],
                    "seconds": res["seconds"],
                }
                out_rows.append(row)
                if out_fh is not None:
                    out_fh.write(json.dumps(row) + "\n")
                    out_fh.flush()
                    new_count += 1
        finally:
            if out_fh is not None:
                out_fh.close()
        if resume:
            print(f"# resume: {len(cached)} cached, wrote {new_count} new records to {args.out}")
        elif args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with out_p.open("w", encoding="utf-8") as fh:
                for row in out_rows:
                    fh.write(json.dumps(row) + "\n")
    finally:
        if zf is not None:
            zf.close()
        if wd_stop is not None:
            wd_stop.set()


def _render_plan_map_png(
    plan_info: Dict[str, Any],
    graph: Dict[str, Any],
    out_path: Path,
    echo_ops: Sequence[Tuple[str, Tuple[int, ...], Any]] = (),
    ace_layout: str = "anneal",
) -> None:
    """Render a topology & memory-partition plan map PNG (Loom chips/ghosts, ACE patches/seams, or Bridge/Qrack)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.lines as mlines

    n_q = int(graph["n_qubits"])
    topo = str(graph.get("topology", "rrg"))
    engine = str(plan_info.get("engine", "qrack"))
    edges = [(int(u), int(v)) for u, v in graph.get("edges", ())]
    qm, qb = int(graph["qm"]), int(graph["qb"])

    if "cells" in graph and len(graph["cells"]) == n_q:
        pos = {q: (float(c), -float(r)) for q, (r, c) in enumerate(graph["cells"])}
    else:
        pos = {q: (math.cos(2.0 * math.pi * q / n_q), math.sin(2.0 * math.pi * q / n_q)) for q in range(n_q)}

    palette = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#db2777", "#ca8a04", "#4f46e5"]
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=160)
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    node_colors = ["#2563eb"] * n_q
    halo_colors: Dict[int, List[str]] = {}
    legend_handles: List[Any] = []

    if engine == "loom":
        chip_of = plan_info["chip_of"]
        ghost_of = plan_info.get("ghost_of", {})
        reps_chips = [{chip_of[q]} | {gc for gc, _ in ghost_of.get(q, ())} for q in range(n_q)]
        for q in range(n_q):
            node_colors[q] = palette[chip_of[q] % len(palette)]
            for gc, _ in ghost_of.get(q, ()):
                halo_colors.setdefault(q, []).append(palette[gc % len(palette)])
        for u, v in edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            cu, cv = chip_of[u], chip_of[v]
            if cu == cv:
                ax.plot([x0, x1], [y0, y1], color="#d4d3cd", lw=1.0, zorder=1)
            elif plan_info.get("loom_mode") == "cut":
                ax.plot([x0, x1], [y0, y1], color="#dc2626", lw=1.8, ls="--", zorder=2)
            elif (cv in reps_chips[u]) and (cu in reps_chips[v]):
                ax.plot([x0, x1], [y0, y1], color="#0f766e", lw=2.3, ls="-", zorder=2)
            else:
                ax.plot([x0, x1], [y0, y1], color="#d97706", lw=1.8, ls="--", zorder=2)
        for c in range(int(plan_info["loom_chips"])):
            legend_handles.append(
                mlines.Line2D([], [], color=palette[c % len(palette)], marker="o", ls="None", ms=8,
                              label=f"chip {c} (w={plan_info['chip_widths'][c]})")
            )
        legend_handles.extend([
            mlines.Line2D([], [], color="#0f766e", lw=2.2, label="cross-chip (ghosted)"),
            mlines.Line2D([], [], color="#d97706", lw=1.8, ls="--", label="cross-chip (mean-field)"),
            mlines.Line2D([], [], color="#dc2626", lw=1.8, ls="--", label="cross-chip (cut)"),
        ])
    elif engine == "ace" and HAVE_QRACK:
        geom = select_ace_geometry(
            n_q,
            topology=topo,
            ace_lrc=int(plan_info.get("lrc", 0)),
            ace_lrr=int(plan_info.get("lrr", 0)),
            ace_max_width=int(plan_info.get("ace_max_width", 28)),
            ace_error_detection=bool(plan_info.get("ace_error_detection", False)),
            ace_boundary_rep=bool(plan_info.get("ace_boundary_rep", True)),
        )
        nat = compile_ops_to_trapped_ion(echo_ops, n_q) if echo_ops else []
        q_to_s = place_qubits_on_ace(
            n_q,
            nat,
            geom["cmap"],
            geom["bnd_sites"],
            mode=ace_layout,
            n_sites=int(geom.get("ace_sites", n_q)),
        )
        bnd_sites = geom["bnd_sites"]
        site_sims = geom["site_sims"]
        for q in range(n_q):
            sq = q_to_s[q]
            sids = sorted(site_sims[sq])
            node_colors[q] = palette[(sids[0] if sids else 0) % len(palette)]
            if sq in bnd_sites:
                halo_colors[q] = ["#d97706"]
        for u, v in edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            su, sv = q_to_s[u], q_to_s[v]
            seam = (su in bnd_sites) or (sv in bnd_sites) or not bool(site_sims[su] & site_sims[sv])
            if seam:
                ax.plot([x0, x1], [y0, y1], color="#dc2626", lw=2.0, ls="--", zorder=2)
            else:
                ax.plot([x0, x1], [y0, y1], color="#d4d3cd", lw=1.0, zorder=1)
        legend_handles.extend([
            mlines.Line2D([], [], color="#2563eb", marker="o", ls="None", ms=8, label=f"{geom['patches']} ACE patches (w<={geom['widest_patch']})"),
            mlines.Line2D([], [], color="#d97706", marker="o", mfc="none", mew=2.0, ls="None", ms=10, label=f"seam sites ({geom['boundary_qubits']})"),
            mlines.Line2D([], [], color="#dc2626", lw=2.0, ls="--", label="cross-seam edge"),
        ])
    elif engine == "bridge":
        p_cnt = int(plan_info.get("bridge_patches", 2))
        order, _ = _bfs_bridge_order(n_q, echo_ops, qm, graph=graph)
        patch_of = [0] * n_q
        for pid, sl in enumerate(np.array_split(np.asarray(order, dtype=int), p_cnt)):
            for q in sl.tolist():
                patch_of[q] = pid
        for q in range(n_q):
            node_colors[q] = palette[patch_of[q] % len(palette)]
        for u, v in edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            if patch_of[u] != patch_of[v]:
                ax.plot([x0, x1], [y0, y1], color="#d97706", lw=2.0, ls="--", zorder=2)
            else:
                ax.plot([x0, x1], [y0, y1], color="#d4d3cd", lw=1.0, zorder=1)
        for pid in range(p_cnt):
            legend_handles.append(
                mlines.Line2D([], [], color=palette[pid % len(palette)], marker="o", ls="None", ms=8,
                              label=f"patch {pid} (w={plan_info['widths'][pid]})")
            )
    else:
        for u, v in edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1], color="#d4d3cd", lw=1.0, zorder=1)

    if graph.get("dropped_physical") and topo in ("nighthawk61", "nighthawk78"):
        dev_cols = 10
        for phys in graph["dropped_physical"]:
            r_h, c_h = divmod(int(phys), dev_cols)
            ax.scatter([float(c_h)], [-float(r_h)], marker="x", s=90, color="#6b7280", linewidths=2.0, zorder=3)
        legend_handles.append(mlines.Line2D([], [], color="#6b7280", marker="x", ls="None", ms=8, label="dropped site"))

    for q, cols in halo_colors.items():
        x, y = pos[q]
        for idx, hc in enumerate(cols[:2]):
            ax.scatter([x], [y], s=260 + idx * 90, facecolors="none", edgecolors=hc, linewidths=2.0, zorder=3)

    xs = [pos[q][0] for q in range(n_q)]
    ys = [pos[q][1] for q in range(n_q)]
    ax.scatter(xs, ys, s=135, c=node_colors, edgecolors="#111827", linewidths=0.8, zorder=4)
    ax.scatter([pos[qm][0]], [pos[qm][1]], s=240, facecolors="none", edgecolors="#111827", marker="s", linewidths=2.2, zorder=5)
    ax.scatter([pos[qb][0]], [pos[qb][1]], s=240, facecolors="none", edgecolors="#b91c1c", marker="D", linewidths=2.2, zorder=5)
    legend_handles.extend([
        mlines.Line2D([], [], color="#111827", marker="s", mfc="none", mew=2.0, ls="None", ms=9, label=f"M (qm={qm})"),
        mlines.Line2D([], [], color="#b91c1c", marker="D", mfc="none", mew=2.0, ls="None", ms=9, label=f"B (qb={qb})"),
    ])
    if n_q <= 80:
        for q in range(n_q):
            ax.text(pos[q][0], pos[q][1], str(q), ha="center", va="center", fontsize=6.5, color="#ffffff", fontweight="bold", zorder=6)

    ax.set_aspect("equal")
    fit_txt = "FITS" if plan_info.get("fits") else "EXCEEDS BUDGET"
    title_extra = ""
    if engine == "loom":
        title_extra = (
            f" | {plan_info['loom_mode']} ({plan_info['loom_chips']} chips, widest={plan_info['widest_chip']}, "
            f"ghost cov={100.0 * plan_info['ghost_coverage']:.0f}%)"
        )
    elif engine == "ace":
        title_extra = f" | lrc={plan_info['lrc']}, lrr={plan_info['lrr']}, widest={plan_info['widest_patch']}"
    elif engine == "bridge":
        title_extra = f" | {plan_info['bridge_patches']} patches, b={plan_info['bonds']}, widest={plan_info['widest_patch']}"
    ax.set_title(
        f"{topo} (N={n_q}) — {engine}{title_extra} | {plan_info.get('mem_gib', 0.0):.2f} GiB [{fit_txt}]",
        loc="left",
        fontsize=10.5,
        pad=12,
    )
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5, frameon=False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


@contextlib.contextmanager
def _redirect_c_stdout_to_stderr():
    """Send C/C++ libqrack OCLEngine stdout banners to stderr so --json stdout stays pure JSON."""
    sys.stdout.flush()
    saved_fd = None
    try:
        saved_fd = os.dup(1)
        os.dup2(2, 1)
    except OSError:
        if saved_fd is not None:
            try:
                os.close(saved_fd)
            except OSError:
                pass
        yield
        return
    try:
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass
        try:
            import ctypes

            ctypes.CDLL(None).fflush(None)
        except Exception:  # noqa: BLE001
            pass
        try:
            os.dup2(saved_fd, 1)
        finally:
            os.close(saved_fd)


def cmd_plan(args: argparse.Namespace) -> None:
    """Estimate memory, partitioning, ghost coverage, and hardware fit without allocating statevectors."""
    with (_redirect_c_stdout_to_stderr() if args.json else contextlib.nullcontext()):
        need_graph = (args.engine == "loom") or bool(args.png)
        graph = (
            build_matching_graph(
                args.qubits,
                degree=args.degree,
                topology=args.topology,
                graph_seed=args.graph_seed,
                l_couplers=getattr(args, "l_couplers", 4),
                otoc_dist=getattr(args, "otoc_dist", 0),
            )
            if need_graph
            else None
        )
        need_ops = (args.engine == "loom") or (bool(args.png) and args.engine in ("ace", "bridge"))
        echo_ops: List[Tuple[str, Tuple[int, ...], Any]] = []
        if need_ops and graph is not None:
            fwd = sample_forward_cycle_ops(args.qubits, args.depth, graph, gate_seed=args.gate_seed)
            echo_ops = build_echo_ops(fwd, qb=graph["qb"], qm=graph["qm"], k_order=args.k, light_cone=not args.no_light_cone)

        vram_gbs = parse_vram_gbs(getattr(args, "vram_gbs", None))
        vram_gb = float(args.vram_gb) if (args.vram_gb is not None and args.vram_gb > 0) else (min(vram_gbs) if vram_gbs else None)
        eff_n_gpus = max(int(getattr(args, "n_gpus", 1) or 1), len(vram_gbs))
        host_gb = float(args.host_gb) if (args.host_gb is not None and args.host_gb > 0) else None
        max_alloc_gb = float(args.max_alloc_gb) if (args.max_alloc_gb is not None and args.max_alloc_gb > 0) else None
        ab = int(args.amp_bytes) if (args.amp_bytes is not None and args.amp_bytes > 0) else None
        gtt_gb = float(getattr(args, "gtt", 0.0) or 0.0)

        if args.engine == "loom":
            assert graph is not None
            plan_info = plan_otoc_loom(
                args.qubits,
                ops=echo_ops,
                qm=graph["qm"],
                loom_mode=args.loom_mode,
                loom_chips=args.loom_chips,
                loom_inside=args.loom_inside,
                ghost_hops=args.ghost_hops,
                ghost_max_width=args.ghost_max_width,
                ace_max_width=args.ace_max_width,
                ace_error_detection=args.ace_error_detection,
                ace_boundary_rep=args.ace_boundary_rep,
                graph=graph,
                vram_gb=vram_gb,
                n_gpus=eff_n_gpus,
                vram_gbs=vram_gbs or None,
                gtt_gb=gtt_gb,
                host_gb=host_gb,
                max_alloc_gb=max_alloc_gb,
                ab=ab,
            )
        elif args.engine == "ace":
            plan_info = plan_otoc_ace(
                args.qubits,
                topology=args.topology,
                ace_max_width=args.ace_max_width,
                ace_lrc=args.ace_lrc,
                ace_lrr=args.ace_lrr,
                ace_torus=args.ace_torus,
                ace_error_detection=args.ace_error_detection,
                ace_boundary_rep=args.ace_boundary_rep,
                vram_gb=vram_gb,
                n_gpus=eff_n_gpus,
                vram_gbs=vram_gbs or None,
                gtt_gb=gtt_gb,
                host_gb=host_gb,
                max_alloc_gb=max_alloc_gb,
                ab=ab,
            )
        elif args.engine == "bridge":
            plan_info = plan_otoc_bridge(
                args.qubits,
                bonds=args.bonds,
                bridge_patches=args.bridge_patches,
                bridge_wrap=args.bridge_wrap,
                vram_gb=vram_gb,
                n_gpus=eff_n_gpus,
                vram_gbs=vram_gbs or None,
                gtt_gb=gtt_gb,
                host_gb=host_gb,
                max_alloc_gb=max_alloc_gb,
                ab=ab,
            )
        elif args.engine == "sector":
            plan_info = plan_otoc_sector(
                args.qubits,
                charges=args.charges,
                k_order=args.k,
                host_gb=host_gb,
            )
        else:
            plan_info = plan_otoc_qrack(
                args.qubits,
                vram_gb=vram_gb,
                n_gpus=eff_n_gpus,
                vram_gbs=vram_gbs or None,
                gtt_gb=gtt_gb,
                host_gb=host_gb,
                max_alloc_gb=max_alloc_gb,
                ab=ab,
            )
            plan_info["engine"] = args.engine

        if args.png:
            assert graph is not None
            _render_plan_map_png(plan_info, graph, Path(args.png), echo_ops=echo_ops, ace_layout=args.ace_layout)

    payload = {
        k: v
        for k, v in plan_info.items()
        if k not in ("chip_members", "ghost_of")
    }
    if "ghost_of" in plan_info:
        payload["ghost_of"] = {str(q): locs for q, locs in plan_info["ghost_of"].items()}
    payload.update(
        {
            "topology": args.topology,
            "depth": int(args.depth),
            "k": int(args.k),
            "qm": int(graph["qm"]) if graph is not None else None,
            "qb": int(graph["qb"]) if graph is not None else None,
            "diameter": int(graph["diameter"]) if graph is not None else None,
            "graph_diameter": int(graph["graph_diameter"]) if graph is not None else None,
            "vram_gb": vram_gb,
            "n_gpus": int(eff_n_gpus if (vram_gb is not None or vram_gbs) else 0),
            **({"vram_gbs": vram_gbs} if vram_gbs else {}),
            "gtt_gb": gtt_gb,
            "host_gb": host_gb,
            "amp_bytes": amp_bytes(ab),
        }
    )

    if args.json:
        print(json.dumps(payload, indent=2), flush=True)
        return

    fit_str = "FITS" if payload["fits"] else "DOES NOT FIT"
    gpu_note = f", gpus={payload.get('active_gpus', 0)}/{payload['n_gpus']}" if payload.get("n_gpus", 0) > 1 else ""
    print(f"Plan: N={args.qubits} topo={args.topology} depth={args.depth} k={args.k} engine={args.engine} -> {fit_str}{gpu_note}")
    if args.engine == "loom":
        print(
            f"  loom={payload['loom_mode']} ({payload['loom_chips']} chips, inside={payload['loom_inside']}), "
            f"ghost_hops={payload['ghost_hops']}, ghost_max_width={payload['ghost_max_width']}"
        )
        print(
            f"  chip_widths={payload['chip_widths']} (widest={payload['widest_chip']}, "
            f"total_ghosts={payload['total_ghosts']})"
        )
        print(
            f"  cross_rzz={payload['cross_chip_rzz']}, exact_home={payload['exact_home_cross_rzz']} "
            f"({100.0 * payload['ghost_coverage']:.1f}%), endpoint_cov={100.0 * payload['endpoint_coverage']:.1f}%, "
            f"meanfield_est={payload['meanfield_rzz_est']}"
        )
        print(f"  dense={payload['dense_gib']:.3f} GiB, mem={payload['mem_gib']:.3f} GiB")
    elif args.engine == "ace":
        print(
            f"  lrc={payload['lrc']}, lrr={payload['lrr']}, patches={payload['patches']}, "
            f"widest={payload['widest_patch']}, boundary_q={payload['boundary_qubits']}, b2b={payload['bulk_to_boundary']}"
        )
        print(f"  widths={payload['widths']}, dense={payload['dense_gib']:.3f} GiB, mem={payload['mem_gib']:.3f} GiB")
    elif args.engine == "bridge":
        print(
            f"  patches={payload['bridge_patches']}, bonds={payload['bonds']}, wrap={payload['bridge_wrap']}, "
            f"widths={payload['widths']}, mem={payload['mem_gib']:.3f} GiB"
        )
    elif args.engine == "sector":
        print(f"  fitting_charges={payload['fitting_charges']}, max_peak_gib={payload['max_peak_gib']:.4f} GiB")
        for c in payload["charges"]:
            mark = "ok" if c["fits"] else "OVER"
            print(f"    q={c['q']:2d}: <= {c['peak_states_bound']:,} states (~{c['host_gib']:.4f} GiB host) [{mark}]")
    else:
        print(
            f"  mode={payload['mode']}, state={payload['state_gib']:.4f} GiB, "
            f"host={payload['host_gib']:.4f} GiB, resident_gpu={payload['resident_gpu']}, paged_gpu={payload['paged_gpu']}"
        )
    if args.png:
        print(f"  plan_png={args.png}")


def cmd_feasibility(args: argparse.Namespace) -> None:
    """Run multi-engine PyQrack trapped-ion OTOC feasibility campaign -> JSONL."""
    _need_qrack()
    t_start = time.perf_counter()
    records: List[Dict[str, Any]] = []

    # 1. Exact closed-form rational curves for N=64 (Panel A)
    for q in range(64):
        th = exact_u1_otoc_theory(64, q, z_psi=1)
        th_clean = {k: v for k, v in th.items() if k != "exact"}
        records.append({"section": "theory_N64", **th_clean})

    # 2. Approach to Haar plateau across cycle depths on PyQrack (Panel B: N=10, rrg d=5, 4-seed mean)
    g10 = build_matching_graph(10, degree=5, topology="rrg", graph_seed=265284248)
    depth_seeds = (11685, 11686, 11687, 11688)
    for t_c in (1, 2, 4, 6, 10, 16, 24):
        vals_by_q: Dict[int, List[float]] = {1: [], 5: [], 8: []}
        sec_by_q: Dict[int, float] = {1: 0.0, 5: 0.0, 8: 0.0}
        for sd in depth_seeds:
            fwd = sample_forward_cycle_ops(10, t_c, g10, gate_seed=sd)
            ops_red = compile_ops_to_trapped_ion(
                build_echo_ops(fwd, qb=g10["qb"], qm=g10["qm"], k_order=2, light_cone=True),
                10,
            )
            for q in (1, 5, 8):
                init_qs = charge_qubits_for_q(g10, q, z_psi=1)
                res = run_otoc_qrack(10, ops_red, init_qs, g10["qm"], z_psi=1, engine="qrack", gpu=args.gpu)
                vals_by_q[q].append(res["val"])
                sec_by_q[q] += res["seconds"]
        for q in (1, 5, 8):
            th10 = exact_u1_otoc_theory(10, q, z_psi=1)
            arr = np.asarray(vals_by_q[q], dtype=float)
            records.append(
                {
                    "section": "depth_convergence",
                    "N": 10,
                    "t": t_c,
                    "q": q,
                    "seeds": len(depth_seeds),
                    "c4": float(np.mean(arr)),
                    "c4_se": float(np.std(arr, ddof=1) / math.sqrt(len(depth_seeds))),
                    "c4_inf": th10["c4"],
                    "c4_diag_inf": th10["c4_diag"],
                    "seconds": round(sec_by_q[q], 4),
                }
            )

    # 3. Multi-engine comparison at N=10, t=6: rrg (d=5 expander) vs ring1d (d=2 planar/1D)
    for topo, deg in (("rrg", 5), ("ring1d", 2)):
        g_cmp = build_matching_graph(10, degree=deg, topology=topo, graph_seed=265284248)
        fwd_cmp = sample_forward_cycle_ops(10, 6, g_cmp, gate_seed=11685)
        ops_raw = build_echo_ops(fwd_cmp, qb=g_cmp["qb"], qm=g_cmp["qm"], k_order=2, light_cone=True)
        ops_ti = compile_ops_to_trapped_ion(ops_raw, 10)
        for q in range(10):
            init_qs = charge_qubits_for_q(g_cmp, q, z_psi=1)
            ref = run_otoc_qrack(10, ops_ti, init_qs, g_cmp["qm"], engine="qrack", gpu=args.gpu)
            sec = run_otoc_sector_native(ops_raw, init_qs, g_cmp["qm"], n_qubits=10)
            qbdd = run_otoc_qrack(10, ops_ti, init_qs, g_cmp["qm"], engine="qbdd", gpu=False)
            records.append(
                {
                    "section": "engine_compare",
                    "topology": topo,
                    "N": 10,
                    "t": 6,
                    "q": q,
                    "engine": "sector",
                    "val": sec["val"],
                    "ref": ref["val"],
                    "abs_err": abs(sec["val"] - ref["val"]),
                    "seconds": sec["seconds"],
                    "peak_states": sec["peak_states"],
                }
            )
            records.append(
                {
                    "section": "engine_compare",
                    "topology": topo,
                    "N": 10,
                    "t": 6,
                    "q": q,
                    "engine": "qbdd",
                    "val": qbdd["val"],
                    "ref": ref["val"],
                    "abs_err": abs(qbdd["val"] - ref["val"]),
                    "seconds": qbdd["seconds"],
                }
            )
            for p_s in (0.05, 0.15):
                rs = run_otoc_qrack(10, ops_ti, init_qs, g_cmp["qm"], engine="sdrp", sdrp=p_s, gpu=args.gpu)
                records.append(
                    {
                        "section": "engine_compare",
                        "topology": topo,
                        "N": 10,
                        "t": 6,
                        "q": q,
                        "engine": f"sdrp_{p_s:.2f}",
                        "val": rs["val"],
                        "ref": ref["val"],
                        "abs_err": abs(rs["val"] - ref["val"]),
                        "seconds": rs["seconds"],
                    }
                )
            for b_cnt in (1, 2, 3):
                rb = run_otoc_qrack(10, ops_ti, init_qs, g_cmp["qm"], engine="bridge", bonds=b_cnt, gpu=args.gpu)
                records.append(
                    {
                        "section": "engine_compare",
                        "topology": topo,
                        "N": 10,
                        "t": 6,
                        "q": q,
                        "engine": f"bridge_b{b_cnt}",
                        "val": rb["val"],
                        "ref": ref["val"],
                        "abs_err": abs(rb["val"] - ref["val"]),
                        "seconds": rb["seconds"],
                        "truncations": rb["truncations"],
                        "fidelity_estimate": rb["fidelity_estimate"],
                    }
                )

    # 4. Z_4 Phase-Mask diagonal decomposition & Helios tail-anchored error mitigation (N=10, t=8)
    fwd_m = sample_forward_cycle_ops(10, 8, g10, gate_seed=11685)
    ops_m = compile_ops_to_trapped_ion(
        build_echo_ops(fwd_m, qb=g10["qb"], qm=g10["qm"], k_order=2, light_cone=True),
        10,
    )
    rng_mask = np.random.default_rng(777)
    rng_noise = np.random.default_rng(888)
    tail_qs = [0, 1, 8, 9]
    ps_store, se_store, ex_store = {}, {}, {}
    for q in range(10):
        init_qs = charge_qubits_for_q(g10, q, z_psi=1)
        sim = _make_qrack_sim(10, gpu=args.gpu)
        for wire in init_qs:
            sim.x(wire)
        for kind, qs_op, payload in ops_m:
            _apply_op_qrack(sim, kind, qs_op, payload)
        ex = 1.0 - 2.0 * float(sim.prob(g10["qm"]))
        d_ex = _exact_diag_c4_small(10, fwd_m, init_qs, qb=g10["qb"], qm=g10["qm"], z_psi=1)
        z4_vals = []
        for _ in range(8):
            ms = rng_mask.integers(0, 4, size=10).tolist()
            m_ops = compile_ops_to_trapped_ion(
                build_echo_ops(fwd_m, qb=g10["qb"], qm=g10["qm"], k_order=2, light_cone=True, phase_mask_s=ms),
                10,
            )
            z4_vals.append(run_otoc_qrack(10, m_ops, init_qs, g10["qm"], engine="qrack", gpu=args.gpu)["val"])
        sres = _postselect_charge_shots(sim, 400, q=q, qm=g10["qm"], z_psi=1, p_leak_1=0.06, rng=rng_noise)
        ex_store[q] = ex
        ps_store[q] = sres["ps_mean"]
        se_store[q] = sres["ps_se"]
        records.append(
            {
                "section": "decomp_mitigate",
                "N": 10,
                "t": 8,
                "q": q,
                "c4_exact": ex,
                "c4_diag_exact": d_ex,
                "c4_off_exact": ex - d_ex,
                "c4_diag_z4": float(np.mean(z4_vals)),
                "c4_diag_z4_se": float(np.std(z4_vals, ddof=1) / math.sqrt(len(z4_vals))),
                "raw_unps": sres["raw_mean"],
                "ps_raw": sres["ps_mean"],
                "ps_se": sres["ps_se"],
                "survival_rate": sres["survival_rate"],
            }
        )
    w_t = [1.0 / max(1e-6, se_store[q] ** 2) for q in tail_qs]
    b_shift = sum(w * (ex_store[q] - ps_store[q]) for w, q in zip(w_t, tail_qs)) / sum(w_t)
    for rec in records:
        if rec.get("section") == "decomp_mitigate":
            rec["b_shift"] = b_shift
            rec["mitigated"] = max(-1.0, min(1.0, rec["ps_raw"] + b_shift))

    # 5. Optional Zenodo N34 / N64 anchors if archive available locally
    zen_zip = Path(args.zip) if args.zip else Path("/tmp/bq_u1_otoc_circuits.zip")
    if zen_zip.exists():
        with zipfile.ZipFile(zen_zip, "r") as zf:
            n34_meta = json.loads(zf.read("u1_otoc_circuits/N34_seed11685/meta.json").decode("utf-8"))
            n64_meta = json.loads(zf.read("u1_otoc_circuits/N64_t14_seed11685/meta.json").decode("utf-8"))
            vals_lines = zf.read("u1_otoc_circuits/N34_seed11685/values.csv").decode("utf-8").splitlines()
            ref_csv = {}
            for ln in vals_lines[1:]:
                ps = ln.strip().split(",")
                if len(ps) == 5:
                    ref_csv[(ps[0], int(ps[1]), int(ps[2]))] = (float(ps[3]), ps[4])
            # N34 C4 vs t at q=0,1,32,33 (fast subset)
            for t_val in (10, 12):
                folder = f"C4_t{t_val}"
                qm34 = int(n34_meta["circuits"][folder]["qm"]) if "circuits" in n34_meta else int(n34_meta.get("qm", 0))
                n_q, ops34 = parse_qasm_ops(zf.read(f"u1_otoc_circuits/N34_seed11685/{folder}/body.qasm").decode("utf-8"))
                sym34, uf34 = recover_u1_blocks_from_ops(n_q, ops34)
                for q in (0, 1, 32, 33):
                    l1 = zf.read(f"u1_otoc_circuits/N34_seed11685/{folder}/layer1_q{q:02d}.qasm").decode("utf-8")
                    init_qs = [int(x) for x in re.findall(r"x\s+q\[(\d+)\]\s*;", l1)]
                    res = run_otoc_sector_sym(sym34, uf34, init_qs, qm34, z_psi=1)
                    rv, rb = ref_csv[("C4", t_val, q)]
                    records.append(
                        {
                            "section": "zenodo_n34",
                            "order": "C4",
                            "t": t_val,
                            "q": q,
                            "val": res["val"],
                            "ref_csv": rv,
                            "ref_backend": rb,
                            "abs_err": abs(res["val"] - rv),
                            "seconds": res["seconds"],
                            "peak_states": res["peak_states"],
                        }
                    )
            for (ord_k, t_k, q_k), (rv_k, rb_k) in sorted(ref_csv.items()):
                records.append(
                    {
                        "section": "zenodo_n34_csv",
                        "N": 34,
                        "order": ord_k,
                        "t": t_k,
                        "q": q_k,
                        "nu": q_k / 34.0,
                        "val": rv_k,
                        "ref_backend": rb_k,
                    }
                )
            # N64 Helios tails q=0,1,2,62,63
            n64_q, ops64 = parse_qasm_ops(zf.read("u1_otoc_circuits/N64_t14_seed11685/body.qasm").decode("utf-8"))
            sym64, uf64 = recover_u1_blocks_from_ops(n64_q, ops64)
            for q in (0, 1, 2, 62, 63):
                l1 = zf.read(f"u1_otoc_circuits/N64_t14_seed11685/layer1_q{q:02d}.qasm").decode("utf-8")
                init_qs = [int(x) for x in re.findall(r"x\s+q\[(\d+)\]\s*;", l1)]
                res = run_otoc_sector_sym(sym64, uf64, init_qs, n64_meta["qm"], z_psi=1)
                records.append(
                    {
                        "section": "zenodo_n64",
                        "N": 64,
                        "t": 14,
                        "q": q,
                        "nu": q / 64.0,
                        "val": res["val"],
                        "peak_states": res["peak_states"],
                        "seconds": res["seconds"],
                    }
                )

    # Also capture raw_unps inside decomp_mitigate rows by regenerating mit raw_unps? Already covered if we set mit_raw above,
    # and add sections 6-10 for full multi-figure graph suite:

    # 6. Full 2D charge x depth scrambling landscape at N=10 (d=5 RRG, gate_seed=11685)
    for t_c in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        fwd_l = sample_forward_cycle_ops(10, t_c, g10, gate_seed=11685)
        ops_l = compile_ops_to_trapped_ion(
            build_echo_ops(fwd_l, qb=g10["qb"], qm=g10["qm"], k_order=2, light_cone=True),
            10,
        )
        for q in range(10):
            iq = charge_qubits_for_q(g10, q, z_psi=1)
            r_l = run_otoc_qrack(10, ops_l, iq, g10["qm"], engine="qrack", gpu=args.gpu)
            th_l = exact_u1_otoc_theory(10, q, z_psi=1)
            records.append(
                {
                    "section": "landscape_2d",
                    "N": 10,
                    "t": t_c,
                    "q": q,
                    "nu": q / 10.0,
                    "c4": r_l["val"],
                    "c4_inf": th_l["c4"],
                }
            )

    # 7. Width scaling across qrack (2^N SV), qbdd, and U(1) sparse sector at t=5
    for n_w in (6, 8, 10, 12, 14):
        g_w = build_matching_graph(n_w, degree=5, topology="rrg", graph_seed=265284248)
        fwd_w = sample_forward_cycle_ops(n_w, 5, g_w, gate_seed=11685)
        ops_w_raw = build_echo_ops(fwd_w, qb=g_w["qb"], qm=g_w["qm"], k_order=2, light_cone=True)
        ops_w_ti = compile_ops_to_trapped_ion(ops_w_raw, n_w)
        targets = [("dilute", 1), ("three_quarter", max(2, (3 * n_w) // 4))]
        for ftag, qw in targets:
            iq_w = charge_qubits_for_q(g_w, qw, z_psi=1)
            rq = run_otoc_qrack(n_w, ops_w_ti, iq_w, g_w["qm"], engine="qrack", gpu=args.gpu)
            records.append(
                {
                    "section": "width_scaling",
                    "N": n_w,
                    "t": 5,
                    "q": qw,
                    "filling_tag": ftag,
                    "engine": "qrack",
                    "val": rq["val"],
                    "seconds": rq["seconds"],
                    "bytes_est": 8 * (1 << n_w),
                }
            )
            rs_w = run_otoc_sector_native(ops_w_raw, iq_w, g_w["qm"], n_qubits=n_w)
            records.append(
                {
                    "section": "width_scaling",
                    "N": n_w,
                    "t": 5,
                    "q": qw,
                    "filling_tag": ftag,
                    "engine": "sector",
                    "val": rs_w["val"],
                    "seconds": rs_w["seconds"],
                    "peak_states": rs_w["peak_states"],
                    "bytes_est": 24 * rs_w["peak_states"],
                }
            )
            if n_w <= 12 or ftag == "dilute":
                rbdd_w = run_otoc_qrack(n_w, ops_w_ti, iq_w, g_w["qm"], engine="qbdd", gpu=False)
                records.append(
                    {
                        "section": "width_scaling",
                        "N": n_w,
                        "t": 5,
                        "q": qw,
                        "filling_tag": ftag,
                        "engine": "qbdd",
                        "val": rbdd_w["val"],
                        "seconds": rbdd_w["seconds"],
                    }
                )

    # 8. Representative N=12 d=5 RRG topology & causal light-cone gate reduction across N and t
    g12 = build_matching_graph(12, degree=5, topology="rrg", graph_seed=265284248)
    dists12 = _bfs_distances(12, g12["edges"], g12["qm"])
    records.append(
        {
            "section": "graph_topology",
            "N": 12,
            "degree": g12["degree"],
            "qm": g12["qm"],
            "qb": g12["qb"],
            "diameter": g12["diameter"],
            "matchings": g12["matchings"],
            "dists_from_qm": dists12,
            "furthest_order": g12["furthest_order"],
        }
    )
    for n_lc in (10, 20, 34, 64):
        g_lc = build_matching_graph(n_lc, degree=5, topology="rrg", graph_seed=265284248)
        for t_lc in (2, 4, 6, 8, 10, 12, 14, 16):
            fwd_lc = sample_forward_cycle_ops(n_lc, t_lc, g_lc, gate_seed=11685)
            e_full = build_echo_ops(fwd_lc, qb=g_lc["qb"], qm=g_lc["qm"], k_order=2, light_cone=False)
            e_lc = build_echo_ops(fwd_lc, qb=g_lc["qb"], qm=g_lc["qm"], k_order=2, light_cone=True)
            u1_f = sum(1 for k, _, _ in e_full if k == "u1")
            u1_l = sum(1 for k, _, _ in e_lc if k == "u1")
            records.append(
                {
                    "section": "lightcone_pruning",
                    "N": n_lc,
                    "t": t_lc,
                    "u1_2q_full": u1_f,
                    "u1_2q_lc": u1_l,
                    "rzz_full": 3 * u1_f,
                    "rzz_lc": 3 * u1_l,
                    "reduction_ratio": (u1_l / u1_f) if u1_f else 0.0,
                }
            )

    # 9. Z_4 Phase-mask Monte Carlo convergence curve vs 1/sqrt(M) (N=10, t=8, q=8)
    iq8_m = charge_qubits_for_q(g10, 8, z_psi=1)
    d_ex8 = _exact_diag_c4_small(10, fwd_m, iq8_m, qb=g10["qb"], qm=g10["qm"], z_psi=1)
    rng_zconv = np.random.default_rng(2026)
    z4_64 = []
    for _ in range(64):
        ms = rng_zconv.integers(0, 4, size=10).tolist()
        m_ops = build_echo_ops(fwd_m, qb=g10["qb"], qm=g10["qm"], k_order=2, light_cone=True, phase_mask_s=ms)
        z4_64.append(run_otoc_qrack(10, m_ops, iq8_m, g10["qm"], engine="qrack", gpu=args.gpu)["val"])
    arr64 = np.asarray(z4_64, dtype=float)
    for m_cnt in (2, 4, 8, 16, 32, 64):
        sub = arr64[:m_cnt]
        mu = float(np.mean(sub))
        se = float(np.std(sub, ddof=1) / math.sqrt(m_cnt))
        records.append(
            {
                "section": "z4_convergence",
                "N": 10,
                "t": 8,
                "q": 8,
                "M": m_cnt,
                "mean": mu,
                "se": se,
                "exact": d_ex8,
                "abs_err": abs(mu - d_ex8),
            }
        )

    # 10. Nighthawk Dual-Chip l-Coupler Seam Engines Comparison (N=12, t=8, l_couplers=2, otoc_dist=1)
    g_nd = build_matching_graph(12, topology="nighthawk_dual", l_couplers=2, otoc_dist=1, graph_seed=265284248)
    fwd_nd = sample_forward_cycle_ops(12, 8, g_nd, gate_seed=11685)
    ops_nd = compile_ops_to_trapped_ion(
        build_echo_ops(fwd_nd, qb=g_nd["qb"], qm=g_nd["qm"], k_order=2, light_cone=True),
        12,
    )
    for q_nd in range(12):
        iq_nd = charge_qubits_for_q(g_nd, q_nd, z_psi=1)
        ref_nd = run_otoc_qrack(12, ops_nd, iq_nd, g_nd["qm"], z_psi=1, engine="qrack", gpu=args.gpu, graph=g_nd)
        seam_configs: List[Tuple[str, Dict[str, Any]]] = [
            ("ace_natural", dict(engine="ace", ace_layout="natural", ace_error_detection=False, ace_max_width=10)),
            ("ace_anneal", dict(engine="ace", ace_layout="anneal", ace_error_detection=False, ace_max_width=10)),
            ("bridge_cx2_b2", dict(engine="bridge", bonds=2, bridge_rzz="cx2", bridge_order="natural")),
            ("bridge_cp1_b2", dict(engine="bridge", bonds=2, bridge_rzz="cp1", bridge_order="bfs")),
            ("loom_cut", dict(engine="loom", loom_mode="cut", loom_chips=2, ghost_hops=0)),
            ("loom_mean", dict(engine="loom", loom_mode="mean", loom_chips=2, ghost_hops=0)),
            ("loom_ghost_h1", dict(engine="loom", loom_mode="ghost", loom_chips=2, ghost_hops=1, ghost_max_width=12)),
            ("loom_ghost_h2", dict(engine="loom", loom_mode="ghost", loom_chips=2, ghost_hops=2, ghost_max_width=12)),
        ]
        for eng_lbl, kw_e in seam_configs:
            res_nd = run_otoc_qrack(
                12,
                ops_nd,
                iq_nd,
                g_nd["qm"],
                z_psi=1,
                gpu=args.gpu,
                graph=g_nd,
                seed=11685,
                **kw_e,
            )
            records.append(
                {
                    "section": "nighthawk_seam_engines",
                    "topology": "nighthawk_dual",
                    "N": 12,
                    "t": 8,
                    "q": q_nd,
                    "engine": eng_lbl,
                    "val": res_nd["val"],
                    "ref": ref_nd["val"],
                    "abs_err": abs(res_nd["val"] - ref_nd["val"]),
                    "seconds": res_nd["seconds"],
                    "widest_sim": res_nd.get("widest_chip", res_nd.get("widest_patch", res_nd.get("n_qubits", 0))),
                    "mean_ghost_drift": res_nd.get("mean_ghost_drift", 0.0),
                    "cut_load_x": res_nd.get("cut_load_x", 0.0),
                    "peak_bonds": res_nd.get("peak_bonds", 0),
                }
            )

    # 11. 61-qubit IBM Nighthawk r2 (ibm_phoenix, b9dd86b) topology & U(1) OTOC sweep across engines (t=12)
    g61 = build_matching_graph(61, topology="nighthawk61", otoc_dist=4, graph_seed=265284248)
    chip61_map = partition_loom_chips(61, 6, graph=g61, qm=g61["qm"])
    records.append(
        {
            "section": "nighthawk61_topology",
            "N": 61,
            "cells": g61["cells"],
            "dropped_physical": g61["dropped_physical"],
            "physical_ids": g61["physical_ids"],
            "matchings": g61["matchings"],
            "chip_of": chip61_map,
            "qm": g61["qm"],
            "qb": g61["qb"],
            "diameter": g61["diameter"],
            "graph_diameter": g61["graph_diameter"],
        }
    )
    fwd61 = sample_forward_cycle_ops(61, 12, g61, gate_seed=11685)
    ops61_raw = build_echo_ops(fwd61, qb=g61["qb"], qm=g61["qm"], k_order=2, light_cone=True)
    ops61_ti = compile_ops_to_trapped_ion(ops61_raw, 61)
    tail61_qs = (0, 1, 2, 58, 59, 60)
    exact61_tails: Dict[int, float] = {}
    for q61 in tail61_qs:
        iq61 = charge_qubits_for_q(g61, q61, z_psi=1)
        rs61 = run_otoc_sector_native(ops61_raw, iq61, g61["qm"], z_psi=1, n_qubits=61)
        exact61_tails[q61] = rs61["val"]
        th61 = exact_u1_otoc_theory(61, q61, z_psi=1)
        records.append(
            {
                "section": "nighthawk61_otoc",
                "N": 61,
                "t": 12,
                "q": q61,
                "nu": q61 / 61.0,
                "engine": "sector_exact",
                "val": rs61["val"],
                "c4_inf": th61["c4"],
                "exact_tail": rs61["val"],
                "abs_err_tail": 0.0,
                "seconds": rs61["seconds"],
                "peak_states": rs61["peak_states"],
                "widest_sim": 61,
                "mean_ghost_drift": 0.0,
            }
        )
    sweep61_qs = (0, 1, 2, 8, 16, 24, 30, 38, 46, 52, 58, 59, 60)
    eng61_specs: List[Tuple[str, Dict[str, Any]]] = [
        ("loom_cut", dict(engine="loom", loom_mode="cut", loom_chips=6, ghost_hops=0, ghost_max_width=14)),
        ("loom_mean", dict(engine="loom", loom_mode="mean", loom_chips=6, ghost_hops=0, ghost_max_width=14)),
        ("loom_ghost", dict(engine="loom", loom_mode="ghost", loom_chips=6, ghost_hops=1, ghost_max_width=14)),
        ("ace_patches", dict(engine="ace", ace_layout="anneal", ace_error_detection=False, ace_max_width=12)),
    ]
    for q61 in sweep61_qs:
        iq61 = charge_qubits_for_q(g61, q61, z_psi=1)
        th61 = exact_u1_otoc_theory(61, q61, z_psi=1)
        ex_t = exact61_tails.get(q61)
        for elbl, kw61 in eng61_specs:
            r61 = run_otoc_qrack(
                61,
                ops61_ti,
                iq61,
                g61["qm"],
                z_psi=1,
                gpu=args.gpu,
                graph=g61,
                seed=11685,
                **kw61,
            )
            records.append(
                {
                    "section": "nighthawk61_otoc",
                    "N": 61,
                    "t": 12,
                    "q": q61,
                    "nu": q61 / 61.0,
                    "engine": elbl,
                    "val": r61["val"],
                    "c4_inf": th61["c4"],
                    "exact_tail": ex_t,
                    "abs_err_tail": abs(r61["val"] - ex_t) if ex_t is not None else None,
                    "seconds": r61["seconds"],
                    "widest_sim": r61.get("widest_chip", r61.get("widest_patch", 0)),
                    "mean_ghost_drift": r61.get("mean_ghost_drift", 0.0),
                    "cut_load_x": r61.get("cut_load_x", 0.0),
                }
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    print(f"Wrote {len(records)} feasibility benchmark records to {out_p} in {time.perf_counter() - t_start:.2f}s")


def _selftest_qrack_tol(ab: Optional[int] = None) -> float:
    """Tolerance scaled by PyQrack amplitude precision (fp16=4B, fp32=8B, fp64=16B)."""
    b = amp_bytes(ab)
    if b <= 4:
        return 5e-3
    if b <= 8:
        return 2e-4
    return 1e-5


def cmd_selftest(args: argparse.Namespace) -> None:
    """Run 12 deterministic verification checks covering theory, QASM, light cones, and Nighthawk seam engines."""
    _need_qrack()
    t0 = time.perf_counter()
    ab = amp_bytes()
    qrack_tol = _selftest_qrack_tol(ab)
    prec = {4: "fp16", 8: "fp32", 16: "fp64"}.get(ab, f"{ab}B/amp")
    print(f"[selftest] Starting 12-point trapped-ion & Nighthawk U(1) OTOC verification ({prec}, gpu={bool(args.gpu)}, tol={qrack_tol:.0e})...")

    # 1. Exact rational theory invariants & particle-hole symmetry
    for q in range(64):
        th_p = exact_u1_otoc_theory(64, q, z_psi=1)
        if q > 0:
            th_ph = exact_u1_otoc_theory(64, 64 - q, z_psi=-1)
            assert th_p["exact"]["c2"] == th_ph["exact"]["c2"], "C2 particle-hole failed"
            assert th_p["exact"]["c4"] == th_ph["exact"]["c4"], "C4 particle-hole failed"
            assert th_p["exact"]["c4_diag"] == th_ph["exact"]["c4_diag"], "Diag particle-hole failed"
    t50 = exact_u1_otoc_theory(64, 50, z_psi=1)
    assert t50["c4_diag"] < -0.5 and t50["c4_off"] > 0.45 and -0.10 < t50["c4"] < -0.04, f"N=64,q=50 mismatch: {t50}"
    print("  [1/12] Exact Fraction closed forms (N=64 Theorem A.2.1/A.2.3/Prop B.2.1): PASS")

    # 2. U(1) 2Q gate -> native {u3, rzz} unitary equivalence
    rng = np.random.default_rng(123)
    for _ in range(12):
        g = random_u1_gate(rng)
        a, b, c, V = _su2_from_u1(g["G"])
        ops = u1_to_native_trapped_ion(a, b, c, V, (0, 1))
        U = np.eye(4, dtype=np.complex128)
        for kind, qs, pl in ops:
            if kind == "u3":
                M = u3_mat(*pl)
                U = (np.kron(M, I2) if qs[0] == 0 else np.kron(I2, M)) @ U
            else:
                U = rzz_mat(pl) @ U
        ph = np.vdot(U.ravel(), g["G"].ravel())
        ph /= abs(ph)
        assert np.linalg.norm(U * ph - g["G"]) < 1e-11
    print("  [2/12] U(1) -> native {u3, rzz} 3-RZZ synthesis (<1e-11): PASS")

    # 3. Full vs causal light-cone reduced OTOC circuits (k=1 and k=2)
    g8 = build_matching_graph(8, degree=5, topology="rrg", graph_seed=265284248)
    fwd8 = sample_forward_cycle_ops(8, 3, g8, gate_seed=11685)
    max_lc_err = 0.0
    for k_ord in (1, 2):
        full_ops = build_echo_ops(fwd8, qb=g8["qb"], qm=g8["qm"], k_order=k_ord, light_cone=False)
        red_ops = build_echo_ops(fwd8, qb=g8["qb"], qm=g8["qm"], k_order=k_ord, light_cone=True)
        for q in (0, 2, 5):
            iq = charge_qubits_for_q(g8, q, z_psi=1)
            r_full = run_otoc_qrack(8, full_ops, iq, g8["qm"], engine="qrack", gpu=args.gpu)
            r_red = run_otoc_qrack(8, red_ops, iq, g8["qm"], engine="qrack", gpu=args.gpu)
            diff = abs(r_full["val"] - r_red["val"])
            max_lc_err = max(max_lc_err, diff)
            assert diff < qrack_tol, (
                f"Light cone mismatch k={k_ord}, q={q}: full={r_full['val']:.8f}, "
                f"red={r_red['val']:.8f}, diff={diff:.2e} >= {qrack_tol:.0e} (ab={ab}, gpu={args.gpu})"
            )
    print(f"  [3/12] Causal light-cone equivalence (full == pruned <{qrack_tol:.0e}, max={max_lc_err:.2e}): PASS")

    # 4. Cross-backend exactness: PyQrack (QrackSimulator) == vectorized U(1) sector solver
    max_sec_err = 0.0
    for k_ord in (1, 2):
        echo_red = build_echo_ops(fwd8, qb=g8["qb"], qm=g8["qm"], k_order=k_ord, light_cone=True)
        echo_ti = compile_ops_to_trapped_ion(echo_red, 8)
        for q in (0, 1, 3, 6):
            iq = charge_qubits_for_q(g8, q, z_psi=1)
            rq = run_otoc_qrack(8, echo_ti, iq, g8["qm"], engine="qrack", gpu=args.gpu)
            rs = run_otoc_sector_native(echo_red, iq, g8["qm"], n_qubits=8)
            diff = abs(rq["val"] - rs["val"])
            max_sec_err = max(max_sec_err, diff)
            assert diff < qrack_tol, (
                f"qrack vs sector mismatch k={k_ord}, q={q}: qrack={rq['val']:.8f}, "
                f"sector={rs['val']:.8f}, diff={diff:.2e} >= {qrack_tol:.0e} (ab={ab}, gpu={args.gpu})"
            )
    print(f"  [4/12] PyQrack QrackSimulator == U(1) sector solver (<{qrack_tol:.0e}, max={max_sec_err:.2e}): PASS")

    # 5. Deep Haar convergence to Theorem A.2.1 & A.2.3 (20-seed ensemble)
    for k_ord, key in ((1, "c2"), (2, "c4")):
        q_list = (2, 4, 6)
        sums = {q: 0.0 for q in q_list}
        n_seeds = 20
        for sd in range(100, 100 + n_seeds):
            fwd_deep = sample_forward_cycle_ops(8, 28, g8, gate_seed=sd)
            e_deep = build_echo_ops(fwd_deep, qb=g8["qb"], qm=g8["qm"], k_order=k_ord, light_cone=True)
            for q in q_list:
                sums[q] += run_otoc_sector_native(e_deep, charge_qubits_for_q(g8, q), g8["qm"], n_qubits=8)["val"]
        vals = [sums[q] / n_seeds for q in q_list]
        ths = [exact_u1_otoc_theory(8, q)[key] for q in q_list]
        assert max(abs(v - t) for v, t in zip(vals, ths)) < 0.05, f"Haar convergence miss k={k_ord}: {vals} vs {ths}"
    print("  [5/12] Deep U(1) circuit ensemble convergence to Theorems A.2.1/A.2.3: PASS")

    # 6. Z_4 random phase-mask decomposition vs exact Eq. (160) & opposite-sign cancellation (q > N/2)
    fwd6 = sample_forward_cycle_ops(6, 12, build_matching_graph(6, degree=5, topology="rrg"), gate_seed=42)
    g6 = build_matching_graph(6, degree=5, topology="rrg")
    iq6 = charge_qubits_for_q(g6, 5, z_psi=1)
    d_exact = _exact_diag_c4_small(6, fwd6, iq6, qb=g6["qb"], qm=g6["qm"], z_psi=1)
    e_tot = run_otoc_sector_native(build_echo_ops(fwd6, g6["qb"], g6["qm"], k_order=2), iq6, g6["qm"], n_qubits=6)["val"]
    rng_z4 = np.random.default_rng(17)
    z4_s = [
        run_otoc_qrack(
            6,
            build_echo_ops(fwd6, g6["qb"], g6["qm"], k_order=2, phase_mask_s=rng_z4.integers(0, 4, 6).tolist()),
            iq6,
            g6["qm"],
            engine="qrack",
            gpu=args.gpu,
        )["val"]
        for _ in range(64)
    ]
    assert abs(float(np.mean(z4_s)) - d_exact) < 0.08, f"Z4 diag mean {np.mean(z4_s)} vs {d_exact}"
    assert d_exact < 0.0 and (e_tot - d_exact) > 0.0, "Expected opposite-sign cancellation at q=5/6"
    print("  [6/12] Z_4 phase-mask diagonal extraction & coherent cancellation: PASS")

    # 7. Charge conservation postselection & Helios noise rejection check
    sim_clean = _make_qrack_sim(8, gpu=False)
    for w in charge_qubits_for_q(g8, 3, z_psi=1):
        sim_clean.x(w)
    for kind, qs, pl in compile_ops_to_trapped_ion(build_echo_ops(fwd8, g8["qb"], g8["qm"], k_order=2), 8):
        _apply_op_qrack(sim_clean, kind, qs, pl)
    clean_ps = _postselect_charge_shots(sim_clean, 40, q=3, qm=g8["qm"], z_psi=1, p_leak_1=0.0, rng=np.random.default_rng(1))
    assert clean_ps["survival_rate"] == 1.0, f"Noiseless circuit leaked charge: {clean_ps}"
    noisy_ps = _postselect_charge_shots(sim_clean, 200, q=3, qm=g8["qm"], z_psi=1, p_leak_1=0.15, rng=np.random.default_rng(1))
    assert noisy_ps["survival_rate"] < 0.98, "Noisy leakage did not trigger charge postselection"
    print("  [7/12] U(1) charge postselection (100% noiseless vs certified noisy rejection): PASS")

    # 8. OpenQASM 2 export + recovered sector round-trip vs PyQrack
    ti8 = compile_ops_to_trapped_ion(build_echo_ops(fwd8, g8["qb"], g8["qm"], k_order=2), 8)
    with tempfile.TemporaryDirectory() as td:
        tmp_qasm = Path(td)
        export_split_qasm(ti8, g8, tmp_qasm, k_order=2, t_cycles=3, qs=[0, 2, 5])
        nq_p, ops_p = parse_qasm_ops((tmp_qasm / "body.qasm").read_text(encoding="utf-8"))
        sym_p, uf_p = recover_u1_blocks_from_ops(nq_p, ops_p)
        l1_q5 = (tmp_qasm / "layer1_q05.qasm").read_text(encoding="utf-8")
    iq5 = [int(x) for x in re.findall(r"x\s+q\[(\d+)\]\s*;", l1_q5)]
    r_qasm_sec = run_otoc_sector_sym(sym_p, uf_p, iq5, g8["qm"], z_psi=1)
    r_qasm_qr = run_otoc_qrack(nq_p, ops_p, iq5, g8["qm"], engine="qrack", gpu=args.gpu)
    qasm_err = abs(r_qasm_sec["val"] - r_qasm_qr["val"])
    assert qasm_err < qrack_tol, (
        f"OpenQASM sector vs qrack mismatch: sector={r_qasm_sec['val']:.8f}, "
        f"qrack={r_qasm_qr['val']:.8f}, diff={qasm_err:.2e} >= {qrack_tol:.0e} (ab={ab}, gpu={args.gpu})"
    )
    print(f"  [8/12] Split OpenQASM 2 export + U(1) gauge recovery vs PyQrack (<{qrack_tol:.0e}, diff={qasm_err:.2e}): PASS")

    # 9. Nighthawk 61q & 78q ibm_phoenix topologies + dual l-coupler lattice + sector exact tail check
    g61_st = build_matching_graph(61, topology="nighthawk61", otoc_dist=4, graph_seed=265284248)
    assert len(g61_st["cells"]) == 61 and len(g61_st["edges"]) == 102 and g61_st["graph_diameter"] == 14
    fwd61_st = sample_forward_cycle_ops(61, 12, g61_st, gate_seed=11685)
    e61_st = build_echo_ops(fwd61_st, qb=g61_st["qb"], qm=g61_st["qm"], k_order=2, light_cone=True)
    r61_q1 = run_otoc_sector_native(e61_st, charge_qubits_for_q(g61_st, 1), g61_st["qm"], n_qubits=61)
    assert math.isfinite(r61_q1["val"]) and abs(r61_q1["norm"] - 1.0) < 1e-10
    g78_st = build_matching_graph(78, topology="nighthawk78", otoc_dist=4)
    assert len(g78_st["cells"]) == 78 and len(g78_st["l_couplers"]) == 0
    assert set(g78_st["physical_ids"]).isdisjoint({34, 62, 107}) and (11, 8) in g78_st["cells"]
    g_nd_st = build_matching_graph(12, topology="nighthawk_dual", l_couplers=2, otoc_dist=1)
    assert len(g_nd_st["l_couplers"]) == 2 and g_nd_st["chip_of"][g_nd_st["qm"]] != g_nd_st["chip_of"][g_nd_st["qb"]]
    print("  [9/12] Nighthawk 61q/78q ibm_phoenix & dual l-coupler registers: PASS")

    # 10. 1-bond CP QrackBridge vs 2-bond CX2 QrackBridge + odd-N multi-patch ring wrap
    ops_1rzz = [("u3", (0,), (1.1, 0.3, 0.7)), ("u3", (4,), (0.9, -0.4, 0.2)), ("rzz", (0, 4), 0.83), ("u3", (0,), (0.5, 0.1, 0.2)), ("u3", (4,), (0.6, 0.4, -0.3))]
    r_ref1 = run_otoc_qrack(8, ops_1rzz, [1], 0, engine="qrack", gpu=args.gpu)
    r_cx2 = run_otoc_qrack(8, ops_1rzz, [1], 0, engine="bridge", bonds=4, bridge_rzz="cx2", bridge_order="natural", gpu=args.gpu)
    r_cp1 = run_otoc_qrack(8, ops_1rzz, [1], 0, engine="bridge", bonds=4, bridge_rzz="cp1", bridge_order="natural", gpu=args.gpu)
    cx2_err = abs(r_cx2["val"] - r_ref1["val"])
    cp1_err = abs(r_cp1["val"] - r_ref1["val"])
    assert cx2_err < qrack_tol and cp1_err < qrack_tol, (
        f"QrackBridge mismatch: ref={r_ref1['val']:.8f}, cx2={r_cx2['val']:.8f} (diff={cx2_err:.2e}), "
        f"cp1={r_cp1['val']:.8f} (diff={cp1_err:.2e}), tol={qrack_tol:.0e}"
    )
    assert r_cp1["peak_bonds"] == 1, f"Expected cp1 peak_bonds==1, got {r_cp1['peak_bonds']} (cx2={r_cx2['peak_bonds']})"
    if hasattr(QrackBridge, "deferred"):
        assert r_cx2["peak_bonds"] == 2, f"Expected cx2 peak_bonds==2, got {r_cx2['peak_bonds']} (cp1={r_cp1['peak_bonds']})"
    else:
        assert r_cx2["peak_bonds"] >= 1, f"Expected cx2 peak_bonds>=1, got {r_cx2['peak_bonds']} (cp1={r_cp1['peak_bonds']})"
    g9_st = build_matching_graph(9, degree=4, topology="rrg", graph_seed=11)
    r9_br = run_otoc_qrack(9, [("u3", (0,), (0.7, 0.1, 0.2)), ("rzz", (0, 8), 0.5), ("u3", (0,), (0.4, 0.2, 0.1))], [], 0, engine="bridge", bonds=2, bridge_patches=3, bridge_wrap=True, graph=g9_st, gpu=args.gpu)
    assert math.isfinite(r9_br["val"]) and r9_br["bridge_patches"] == 3 and r9_br["bridge_wrap"] is True
    print(f"  [10/12] QrackBridge 1-bond CP RZZ (cp1={r_cp1['peak_bonds']}, cx2={r_cx2['peak_bonds']} peak bonds) & odd-N 3-patch ring: PASS")

    # 11. QrackAceBackend patch elision (2-opt annealed placement + cut_load_x)
    g12_grid = build_matching_graph(12, topology="grid2d", otoc_dist=2)
    fwd12_g = sample_forward_cycle_ops(12, 6, g12_grid, gate_seed=11685)
    ops12_g = compile_ops_to_trapped_ion(build_echo_ops(fwd12_g, g12_grid["qb"], g12_grid["qm"], k_order=2), 12)
    r12_ace = run_otoc_qrack(12, ops12_g, charge_qubits_for_q(g12_grid, 4), g12_grid["qm"], engine="ace", ace_layout="anneal", ace_error_detection=False, ace_max_width=10, gpu=args.gpu)
    assert math.isfinite(r12_ace["val"]) and abs(r12_ace["val"]) <= 1.0 + qrack_tol and r12_ace["patches"] >= 2 and r12_ace["boundary_qubits"] > 0
    print("  [11/12] QrackAceBackend multi-patch elision (2-opt anneal & cut_load_x): PASS")

    # 12. Multi-chip Ghost Loom vs Mean-Field Loom vs Cut + multi-hop exact convergence
    fwd_nd_st = sample_forward_cycle_ops(12, 8, g_nd_st, gate_seed=11685)
    ops_nd_st = compile_ops_to_trapped_ion(build_echo_ops(fwd_nd_st, g_nd_st["qb"], g_nd_st["qm"], k_order=2), 12)
    iq_nd_st = charge_qubits_for_q(g_nd_st, 8)
    r_exact_nd = run_otoc_qrack(12, ops_nd_st, iq_nd_st, g_nd_st["qm"], engine="qrack", gpu=args.gpu, graph=g_nd_st)
    r_cut_nd = run_otoc_qrack(12, ops_nd_st, iq_nd_st, g_nd_st["qm"], engine="loom", loom_mode="cut", loom_chips=2, ghost_hops=0, graph=g_nd_st, gpu=args.gpu)
    r_mean_nd = run_otoc_qrack(12, ops_nd_st, iq_nd_st, g_nd_st["qm"], engine="loom", loom_mode="mean", loom_chips=2, ghost_hops=0, graph=g_nd_st, gpu=args.gpu)
    r_ghost_h1 = run_otoc_qrack(12, ops_nd_st, iq_nd_st, g_nd_st["qm"], engine="loom", loom_mode="ghost", loom_chips=2, ghost_hops=1, ghost_max_width=12, graph=g_nd_st, gpu=args.gpu)
    r_ghost_h3 = run_otoc_qrack(12, ops_nd_st, iq_nd_st, g_nd_st["qm"], engine="loom", loom_mode="ghost", loom_chips=2, ghost_hops=3, ghost_max_width=16, graph=g_nd_st, gpu=args.gpu)
    e_h1, e_mn, e_ct = abs(r_ghost_h1["val"] - r_exact_nd["val"]), abs(r_mean_nd["val"] - r_exact_nd["val"]), abs(r_cut_nd["val"] - r_exact_nd["val"])
    assert e_h1 < e_mn < e_ct, f"Expected ghost_h1 < mean < cut errors, got {e_h1}, {e_mn}, {e_ct}"
    halo_tol = max(1e-4, qrack_tol)
    assert abs(r_ghost_h3["val"] - r_exact_nd["val"]) < halo_tol, (
        f"3-hop full halo mismatch: {r_ghost_h3} vs {r_exact_nd} (tol={halo_tol:.0e})"
    )
    print("  [12/12] Ghost Loom hierarchy (ghost < mean < cut) & full-halo exactness: PASS")

    print(f"ALL SELFTESTS PASSED in {time.perf_counter() - t0:.2f}s")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Trapped-ion U(1) & Nighthawk charge-conserving OTOC suite on PyQrack.")
    p.add_argument("--gpu", action="store_true", help="Enable PyQrack OpenCL GPU backend")
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("theory", help="Exact rational Haar-averaged OTOC curves")
    pt.add_argument("--qubits", type=int, default=64)
    pt.add_argument("--z-psi", type=int, default=1, choices=[-1, 1])
    pt.add_argument("--step", type=int, default=1)
    pt.add_argument("--out", type=str, default=None)

    pr = sub.add_parser("run", help="Run U(1) OTOC scan on PyQrack / QBDD / SDRP / ACE / Bridge / Loom / Sector")
    pr.add_argument("--qubits", type=int, default=10)
    pr.add_argument("--depth", type=int, default=8)
    pr.add_argument("--k", type=int, default=2, choices=[1, 2])
    pr.add_argument("--degree", type=int, default=5)
    pr.add_argument("--topology", type=str, default="rrg", choices=list(TOPOLOGIES))
    pr.add_argument("--l-couplers", type=int, default=4, help="Inter-chip l-couplers for nighthawk_dual")
    pr.add_argument("--otoc-dist", type=int, default=0, help="Target BFS distance between (qm, qb); 0 = graph diameter")
    pr.add_argument("--graph-seed", type=int, default=265284248)
    pr.add_argument("--gate-seed", type=int, default=11685)
    pr.add_argument("--z-psi", type=int, default=1, choices=[-1, 1])
    pr.add_argument("--charges", type=int, nargs="*", default=None)
    pr.add_argument("--engine", type=str, default="qrack", choices=list(ENGINES))
    pr.add_argument("--sdrp", type=float, default=0.1)
    pr.add_argument("--bonds", type=int, default=4)
    pr.add_argument("--bridge-patches", type=int, default=2)
    pr.add_argument("--bridge-wrap", action="store_true")
    pr.add_argument("--bridge-truncation", type=str, default="greedy", choices=["greedy", "born"])
    pr.add_argument("--bridge-lazy-bonds", type=int, default=0)
    pr.add_argument("--bridge-rzz", type=str, default="cp1", choices=["cp1", "cx2"])
    pr.add_argument("--bridge-order", type=str, default="bfs", choices=["bfs", "natural"])
    pr.add_argument("--ace-max-width", type=int, default=28)
    pr.add_argument("--ace-lrc", type=int, default=0)
    pr.add_argument("--ace-lrr", type=int, default=0)
    pr.add_argument("--ace-torus", action="store_true")
    pr.add_argument("--ace-error-detection", action="store_true", help="Enable ACE patch error-detection ancilla (off by default to avoid cycle-5 NaN)")
    pr.add_argument("--no-ace-error-detection", dest="ace_error_detection", action="store_false")
    pr.add_argument("--ace-boundary-rep", dest="ace_boundary_rep", action="store_true", default=True, help="Encode ACE patch boundary qubits via repetition code (default on)")
    pr.add_argument("--no-ace-boundary-rep", dest="ace_boundary_rep", action="store_false")
    pr.add_argument("--ace-authority", type=str, default="colocated", choices=["colocated", "lineage"])
    pr.add_argument("--ace-layout", type=str, default="anneal", choices=["anneal", "natural"])
    pr.add_argument("--loom", dest="loom_mode", type=str, default="ghost", choices=["ghost", "mean", "sample", "cut"])
    pr.add_argument("--loom-chips", type=int, default=2)
    pr.add_argument("--loom-inside", type=str, default="qrack", choices=["qrack", "ace"])
    pr.add_argument("--ghost-hops", type=int, default=1)
    pr.add_argument("--ghost-max-width", type=int, default=26)
    pr.add_argument("--loom-readout", type=str, default="home", choices=["home", "ghost"])
    pr.add_argument("--no-light-cone", action="store_true")
    pr.add_argument("--transpile", action="store_true")
    pr.add_argument("--export-qasm", type=str, default=None)
    pr.add_argument("--vram-gb", type=float, default=0.0, help="Device VRAM ceiling (GiB) for optional GTT spill configuration")
    pr.add_argument("--gtt", type=float, default=0.0, help="Host-mapped GTT spill ceiling (GiB) above VRAM")
    pr.add_argument("--max-rss-gb", type=float, default=0.0, help="Resident host memory watchdog limit (GiB); 0 disables")
    pr.add_argument("--gpus", type=str, default=None, help="Comma/range list of global OpenCL GPU indices (e.g. '0,1')")
    pr.add_argument("--per-gpu", type=int, default=1, help="Parallel charge workers per GPU")
    pr.add_argument("--workers", type=int, default=0, help="Explicit parallel worker count (0 = auto from --gpus x --per-gpu, else 1)")
    pr.add_argument("--gpu-isolation", type=str, default="auto", choices=["auto", "off"], help="Isolate clvk OpenCL ICD per worker")
    pr.add_argument("--multi-gpu-mode", type=str, default="auto", choices=["auto", "parallel", "split"], help="Multi-GPU strategy across charges vs split circuit")
    pr.add_argument("--vram-gbs", type=str, default=None, help="Comma-separated per-GPU VRAM budgets (GiB) for heterogeneous bin-packing")
    pr.add_argument("--_worker-loop", action="store_true", help=argparse.SUPPRESS)
    pr.add_argument("--_worker-gpu", type=int, default=-1, help=argparse.SUPPRESS)
    pr.add_argument("--resume", action="store_true", help="Resume incrementally from existing --out JSONL")
    pr.add_argument("--out", type=str, default=None)

    pd = sub.add_parser("decomp", help="Z_4 random phase-mask diagonal vs coherent OTOC check")
    pd.add_argument("--qubits", type=int, default=10)
    pd.add_argument("--depth", type=int, default=8)
    pd.add_argument("--q", type=int, default=8)
    pd.add_argument("--degree", type=int, default=5)
    pd.add_argument("--topology", type=str, default="rrg", choices=list(TOPOLOGIES))
    pd.add_argument("--l-couplers", type=int, default=4)
    pd.add_argument("--otoc-dist", type=int, default=0)
    pd.add_argument("--graph-seed", type=int, default=265284248)
    pd.add_argument("--gate-seed", type=int, default=11685)
    pd.add_argument("--z-psi", type=int, default=1, choices=[-1, 1])
    pd.add_argument("--masks", type=int, default=16)
    pd.add_argument("--mask-seed", type=int, default=777)
    pd.add_argument("--out", type=str, default=None)

    pm = sub.add_parser("mitigate", help="Helios leakage simulation, charge postselection & tail shift")
    pm.add_argument("--qubits", type=int, default=10)
    pm.add_argument("--depth", type=int, default=8)
    pm.add_argument("--degree", type=int, default=5)
    pm.add_argument("--topology", type=str, default="rrg", choices=list(TOPOLOGIES))
    pm.add_argument("--l-couplers", type=int, default=4)
    pm.add_argument("--otoc-dist", type=int, default=0)
    pm.add_argument("--graph-seed", type=int, default=265284248)
    pm.add_argument("--gate-seed", type=int, default=11685)
    pm.add_argument("--shots", type=int, default=600)
    pm.add_argument("--leakage", type=float, default=0.06)
    pm.add_argument("--seed", type=int, default=42)
    pm.add_argument("--out", type=str, default=None)

    pz = sub.add_parser("zenodo", help="Validate against BlueQubit Zenodo 24906483 circuits")
    pz.add_argument("--zip", type=str, default="/tmp/bq_u1_otoc_circuits.zip")
    pz.add_argument("--dir", type=str, default=None)
    pz.add_argument("--download", action="store_true")
    pz.add_argument("--n34-charges", type=int, nargs="*", default=None)
    pz.add_argument("--n64-charges", type=int, nargs="*", default=None)
    pz.add_argument("--max-rss-gb", type=float, default=0.0, help="Resident host memory watchdog limit (GiB); 0 disables")
    pz.add_argument("--resume", action="store_true", help="Resume incrementally from existing --out JSONL")
    pz.add_argument("--out", type=str, default=None)

    pp = sub.add_parser("plan", help="Plan memory, chip/patch widths, ghost coverage, and hardware fit")
    pp.add_argument("--engine", type=str, default="loom", choices=list(ENGINES))
    pp.add_argument("--topology", type=str, default="rrg", choices=list(TOPOLOGIES))
    pp.add_argument("--qubits", type=int, default=61)
    pp.add_argument("--depth", type=int, default=12)
    pp.add_argument("--k", type=int, default=2, choices=[1, 2])
    pp.add_argument("--degree", type=int, default=5)
    pp.add_argument("--l-couplers", type=int, default=4)
    pp.add_argument("--otoc-dist", type=int, default=0)
    pp.add_argument("--graph-seed", type=int, default=265284248)
    pp.add_argument("--gate-seed", type=int, default=11685)
    pp.add_argument("--no-light-cone", action="store_true")
    pp.add_argument("--vram-gb", type=float, default=None)
    pp.add_argument("--n-gpus", type=int, default=1)
    pp.add_argument("--vram-gbs", type=str, default=None, help="Comma-separated per-GPU VRAM budgets (GiB)")
    pp.add_argument("--max-alloc-gb", type=float, default=None)
    pp.add_argument("--gtt", type=float, default=0.0)
    pp.add_argument("--host-gb", type=float, default=None)
    pp.add_argument("--amp-bytes", type=int, default=None)
    pp.add_argument("--ace-max-width", type=int, default=28)
    pp.add_argument("--ace-lrc", type=int, default=0)
    pp.add_argument("--ace-lrr", type=int, default=0)
    pp.add_argument("--ace-torus", action="store_true")
    pp.add_argument("--ace-error-detection", action="store_true")
    pp.add_argument("--no-ace-error-detection", dest="ace_error_detection", action="store_false")
    pp.add_argument("--ace-boundary-rep", dest="ace_boundary_rep", action="store_true", default=True, help="Encode ACE patch boundary qubits via repetition code (default on)")
    pp.add_argument("--no-ace-boundary-rep", dest="ace_boundary_rep", action="store_false")
    pp.add_argument("--ace-layout", type=str, default="anneal", choices=["anneal", "natural"])
    pp.add_argument("--loom", dest="loom_mode", type=str, default="ghost", choices=["ghost", "mean", "sample", "cut"])
    pp.add_argument("--loom-chips", type=int, default=6)
    pp.add_argument("--loom-inside", type=str, default="qrack", choices=["qrack", "ace"])
    pp.add_argument("--ghost-hops", type=int, default=1)
    pp.add_argument("--ghost-max-width", type=int, default=26)
    pp.add_argument("--bonds", type=int, default=4)
    pp.add_argument("--bridge-patches", type=int, default=2)
    pp.add_argument("--bridge-wrap", action="store_true")
    pp.add_argument("--charges", type=int, nargs="*", default=None)
    pp.add_argument("--json", action="store_true")
    pp.add_argument("--png", type=str, default=None)

    pf = sub.add_parser("feasibility", help="Run multi-engine PyQrack feasibility benchmark -> JSONL")
    pf.add_argument("--zip", type=str, default="/tmp/bq_u1_otoc_circuits.zip")
    pf.add_argument("--out", type=str, default=str(HERE / "data" / "u1_otoc_benchmark.jsonl"))

    sub.add_parser("selftest", help="Run deterministic 12-check self-test suite")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.cmd == "theory":
        cmd_theory(args)
    elif args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "decomp":
        cmd_decomp(args)
    elif args.cmd == "mitigate":
        cmd_mitigate(args)
    elif args.cmd == "zenodo":
        cmd_zenodo(args)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "feasibility":
        cmd_feasibility(args)
    elif args.cmd == "selftest":
        cmd_selftest(args)


if __name__ == "__main__":
    main()
