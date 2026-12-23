#!/usr/bin/env python3
"""PyQrack ACE block-wise Approximate Quantum Fourier Transform (AQFT) engine.

Implements the block-wise AQFT from Mele, Eisert, and Bittel (Dec 22, 2026),
"Optimal Approximate Quantum Fourier Transform" (hexagon:2612.05861v1), mapped
onto PyQrack v2.33.0+ (QrackSimulator, QrackAceBackend, QStabilizerHybrid) and
an exact fp64 NumPy reference backend for small-register validation.

Key architectural rules enforced here:
  1. Strict lazy import of ``pyqrack`` so pre-import ``QRACK_*`` environment
     variables are always audited before ``libqrack_pinvoke.so`` loads.
  2. Runtime API introspection via ``inspect.signature`` covering both PyQrack
     v1.x camelCase and v2.33.0+ snake_case signatures.
  3. Explicit MSB/LSB convention: ``x = sum(2**j * x[j] for j in range(n))``,
     with qubit ``0`` as LSB and qubit ``n - 1`` as MSB. Blocks ``A_1..A_L``
     are ordered MSB-to-LSB with internal qubits listed LSB-to-MSB.
  4. ``out_ket()`` / ``in_ket()`` are restricted strictly to ``n <= 18``.
     Wide registers (n = 20..64+) use only ``measure_shots()``, ``prob()``,
     and ``prob_perm()``.
  5. Dark-mode, ASCII-only matplotlib telemetry figures.
"""

from __future__ import annotations

import argparse
import cmath
import concurrent.futures
import csv
import datetime
import gc
import inspect
import json
import math
import multiprocessing
import os
import platform
import re
import resource
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Lazy PyQrack bootstrap & pre-import environment audit
# ---------------------------------------------------------------------------

QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"
REQUIRED_QRACK_ENV = (
    "QRACK_MAX_PAGING_QB",
    "QRACK_MAX_CPU_QB",
    "QRACK_MAX_ALLOC_MB",
)
MAX_STATEVECTOR_NQ = 18


def _get_rss_mb() -> float:
    """Return current process resident set size (RSS) in MiB."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 3)
    except OSError:
        pass
    # Fallback via getrusage (ru_maxrss is KiB on Linux)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)


def _parse_nvidia_smi_compute_apps(text: str, pid: int) -> Optional[float]:
    """Parse ``nvidia-smi --query-compute-apps=pid,used_gpu_memory`` for a PID (MiB)."""
    total = 0.0
    matched = False
    target = int(pid)
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            row_pid = int(parts[0])
        except ValueError:
            continue
        if row_pid != target:
            continue
        mem_tok = parts[1]
        if mem_tok.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
            continue
        try:
            total += float(mem_tok)
            matched = True
        except ValueError:
            continue
    return round(total, 3) if matched else None


def _parse_nvidia_smi_mem_used(text: str, device_idx: int = 0) -> Optional[float]:
    """Parse ``nvidia-smi --query-gpu=memory.used`` CSV output for a GPU index (MiB)."""
    vals: List[float] = []
    for raw_line in text.splitlines():
        tok = raw_line.strip()
        if not tok or tok.upper() in ("[N/A]", "N/A", "[NOT SUPPORTED]"):
            continue
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    if not vals:
        return None
    idx = int(device_idx) if 0 <= int(device_idx) < len(vals) else 0
    return round(vals[idx], 3)


def _get_vram_mb(use_gpu: bool = True, pid: Optional[int] = None) -> Tuple[float, str]:
    """Return ``(used_vram_mb, scope)`` where scope is ``pid``, ``device``, ``amd_sysfs``, or ``none``."""
    if not use_gpu:
        return 0.0, "none"
    target_pid = os.getpid() if pid is None else int(pid)
    raw_dev = os.environ.get("QRACK_DEFAULT_DEVICE", os.environ.get("QRACK_OCL_DEFAULT_DEVICE", "0"))
    try:
        device_idx = max(0, int(raw_dev))
    except ValueError:
        device_idx = 0

    if shutil.which("nvidia-smi"):
        try:
            proc_apps = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc_apps.returncode == 0:
                pid_mb = _parse_nvidia_smi_compute_apps(proc_apps.stdout, target_pid)
                if pid_mb is not None:
                    return pid_mb, "pid"
        except (OSError, subprocess.SubprocessError):
            pass

        try:
            proc_gpu = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if proc_gpu.returncode == 0:
                dev_mb = _parse_nvidia_smi_mem_used(proc_gpu.stdout, device_idx=device_idx)
                if dev_mb is not None:
                    return dev_mb, "device"
        except (OSError, subprocess.SubprocessError):
            pass

    for used_file in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            raw_bytes = int(used_file.read_text(encoding="utf-8").strip())
            return round(raw_bytes / (1024.0 * 1024.0), 3), "amd_sysfs"
        except (OSError, ValueError):
            continue

    return 0.0, "none"


def _parse_clinfo_mem_mb(text: str) -> Optional[float]:
    """Parse a clinfo 'Global memory size' value into MiB."""
    # Example: "Global memory size                              16106127360 (15GiB)"
    m = re.search(r"Global memory size\s+(\d+)", text, flags=re.IGNORECASE)
    if m:
        return round(int(m.group(1)) / (1024.0 * 1024.0), 2)
    m2 = re.search(r"Global memory size\s+([0-9.]+)\s*(KiB|MiB|GiB|TiB|KB|MB|GB|TB)", text, flags=re.IGNORECASE)
    if m2:
        val = float(m2.group(1))
        unit = m2.group(2).lower()
        scale = {
            "kib": 1.0 / 1024.0,
            "kb": 1.0 / 1000.0,
            "mib": 1.0,
            "mb": 1000.0 * 1000.0 / (1024.0 * 1024.0),
            "gib": 1024.0,
            "gb": 1000.0**3 / (1024.0 * 1024.0),
            "tib": 1024.0 * 1024.0,
            "tb": 1000.0**4 / (1024.0 * 1024.0),
        }[unit]
        return round(val * scale, 2)
    return None


def probe_hardware_resources() -> Dict[str, Any]:
    """Probe host RAM, CPU cores, and GPU VRAM without initializing OpenCL or PyQrack."""
    cpu_cores = os.cpu_count() or 1
    ram_total_mb: Optional[float] = None
    ram_avail_mb: Optional[float] = None
    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        ram_total_mb = round(int(line.split()[1]) / 1024.0, 2)
                    elif line.startswith("MemAvailable:"):
                        ram_avail_mb = round(int(line.split()[1]) / 1024.0, 2)
        except OSError:
            pass
    if ram_total_mb is None:
        try:
            page_sz = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            ram_total_mb = round((page_sz * phys_pages) / (1024.0 * 1024.0), 2)
        except (OSError, ValueError, AttributeError):
            ram_total_mb = None
    if ram_avail_mb is None:
        ram_avail_mb = ram_total_mb

    gpus: List[Dict[str, Any]] = []

    # 1. NVIDIA via nvidia-smi (does not create an OpenCL context)
    if shutil.which("nvidia-smi"):
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                for ln in res.stdout.splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) < 4:
                        continue
                    try:
                        idx = int(parts[0])
                        tot_mb = round(float(parts[2]), 2)
                        free_mb = round(float(parts[3]), 2)
                    except ValueError:
                        continue
                    gpus.append(
                        {
                            "index": idx,
                            "name": parts[1],
                            "vram_total_mb": tot_mb,
                            "vram_available_mb": free_mb,
                            "source": "nvidia-smi",
                        }
                    )
        except (OSError, subprocess.SubprocessError):
            pass

    # 2. Fallback: AMD sysfs DRM VRAM counters
    if not gpus:
        drm_dir = Path("/sys/class/drm")
        if drm_dir.is_dir():
            idx = 0
            for card in sorted(drm_dir.glob("card[0-9]*")):
                dev_dir = card / "device"
                tot_file = dev_dir / "mem_info_vram_total"
                if not tot_file.is_file():
                    continue
                try:
                    tot_bytes = int(tot_file.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    continue
                used_bytes = 0
                used_file = dev_dir / "mem_info_vram_used"
                if used_file.is_file():
                    try:
                        used_bytes = int(used_file.read_text(encoding="utf-8").strip())
                    except (OSError, ValueError):
                        used_bytes = 0
                name = card.name
                prod_file = dev_dir / "product_name"
                if prod_file.is_file():
                    try:
                        pname = prod_file.read_text(encoding="utf-8").strip()
                        if pname:
                            name = pname
                    except OSError:
                        pass
                tot_mb = round(tot_bytes / (1024.0 * 1024.0), 2)
                avail_mb = round(max(0, tot_bytes - used_bytes) / (1024.0 * 1024.0), 2)
                gpus.append(
                    {
                        "index": idx,
                        "name": name,
                        "vram_total_mb": tot_mb,
                        "vram_available_mb": avail_mb,
                        "source": "sysfs",
                    }
                )
                idx += 1

    # 3. Fallback: clinfo global memory size for non-CPU OpenCL devices
    if not gpus and shutil.which("clinfo"):
        try:
            res = subprocess.run(
                ["clinfo"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if res.returncode == 0 and res.stdout:
                blocks = re.split(r"(?m)^\s*Device Name\s+", res.stdout)
                idx = 0
                for blk in blocks[1:]:
                    first_line = blk.splitlines()[0].strip() if blk.splitlines() else ""
                    low = first_line.lower()
                    if any(tok in low for tok in ("cpu", "pthread", "pocl")):
                        continue
                    # Also verify Device Type is not purely CPU
                    m_type = re.search(r"Device Type\s+([^\n]+)", blk, flags=re.IGNORECASE)
                    if m_type and "cpu" in m_type.group(1).lower() and "gpu" not in m_type.group(1).lower():
                        continue
                    mem_mb = _parse_clinfo_mem_mb(blk)
                    if mem_mb is None or mem_mb <= 0:
                        continue
                    gpus.append(
                        {
                            "index": idx,
                            "name": first_line,
                            "vram_total_mb": mem_mb,
                            "vram_available_mb": mem_mb,
                            "source": "clinfo",
                        }
                    )
                    idx += 1
        except (OSError, subprocess.SubprocessError):
            pass

    primary = gpus[0] if gpus else None
    return {
        "cpu_logical_cores": int(cpu_cores),
        "ram_total_mb": ram_total_mb,
        "ram_available_mb": ram_avail_mb,
        "gpus": gpus,
        "gpu_count": len(gpus),
        "has_gpu": bool(gpus),
        "primary_gpu_name": primary["name"] if primary else None,
        "vram_total_mb": primary["vram_total_mb"] if primary else None,
        "vram_available_mb": primary["vram_available_mb"] if primary else None,
    }


def compute_dense_statevector_capacity(mem_mb: float, amp_bytes: int = 8) -> Dict[str, Any]:
    """Compute theoretical max dense statevector qubits and qubits/GiB for ``mem_mb``."""
    mem_val = max(0.0, float(mem_mb))
    mem_gib = mem_val / 1024.0
    if mem_val <= 0.0:
        dense_max_qb = 0
        dense_q_per_gib = 0.0
    else:
        dense_max_qb = max(
            0,
            int(math.floor(math.log2(max(1.0, (mem_val * 1024.0 * 1024.0) / float(amp_bytes))))),
        )
        dense_q_per_gib = round(float(dense_max_qb) / max(mem_gib, 1e-9), 3)
    return {
        "mem_mb": round(mem_val, 2),
        "mem_gib": round(mem_gib, 3),
        "amp_bytes": int(amp_bytes),
        "dense_max_qubits": int(dense_max_qb),
        "dense_qubits_per_gib": float(dense_q_per_gib),
    }


def estimate_aqft_pair_memory_mb(
    n: int,
    b: int,
    ghost_max_mult: int = 2,
    max_paging_qb: int = 24,
    amp_bytes: int = 8,
    bridge_max_bonds: int = 4,
) -> Dict[str, Any]:
    """Estimate peak working memory (MiB) for an ``(n, b)`` ACE + Ghost Loom + QrackBridge tuple."""
    n_i = int(n)
    b_i = int(b)
    L = math.ceil(n_i / max(1, b_i))
    w_ghost = min(int(ghost_max_mult) * b_i, n_i, int(max_paging_qb))
    w_bridge = (
        n_i
        if L == 1
        else min(
            math.ceil(n_i / L) + (int(bridge_max_bonds) if L == 2 else 2 * int(bridge_max_bonds)),
            n_i,
            int(max_paging_qb),
        )
    )
    mib = float(1024 * 1024)
    # 2.5x safety factor covers clone / scratch / OpenCL transfer buffers
    ghost_mb = 2.5 * L * (1 << w_ghost) * int(amp_bytes) / mib
    ace_mb = 2.5 * (L * (1 << b_i) + (1 << min(2 * b_i, n_i))) * int(amp_bytes) / mib
    bridge_mb = 2.5 * L * (1 << w_bridge) * int(amp_bytes) / mib
    peak_mb = max(ghost_mb, ace_mb, bridge_mb)
    return {
        "n": n_i,
        "b": b_i,
        "L": int(L),
        "w_ghost": int(w_ghost),
        "w_bridge": int(w_bridge),
        "ghost_mb": round(float(ghost_mb), 4),
        "ace_mb": round(float(ace_mb), 4),
        "bridge_mb": round(float(bridge_mb), 4),
        "peak_mb": round(float(peak_mb), 4),
    }


def plan_resource_profile(
    hw: Optional[Dict[str, Any]] = None,
    *,
    force_cpu: bool = False,
    quick_demo: bool = False,
    ghost_max_mult: int = 2,
    amp_bytes: int = 8,
    max_paging_qb_override: Optional[int] = None,
    max_cpu_qb_override: Optional[int] = None,
    max_alloc_mb_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute RAM- and VRAM-aware ``QRACK_*`` ceilings and AQFT benchmark sweeps.

    Pure with respect to ``os.environ`` when ``hw`` is supplied so tests are
    fully deterministic across hosts.
    """
    if hw is None:
        hw = probe_hardware_resources()

    cpu_cores = int(hw.get("cpu_logical_cores") or 1)
    ram_total_mb = float(hw.get("ram_total_mb") or 4096.0)
    ram_avail_mb = float(hw.get("ram_available_mb") or ram_total_mb)
    ram_budget_mb = max(512.0, min(ram_avail_mb * 0.80, ram_total_mb * 0.75) - 512.0)

    raw_vram = hw.get("vram_available_mb") or hw.get("vram_total_mb") or 0.0
    use_gpu = (not force_cpu) and bool(hw.get("has_gpu")) and float(raw_vram) > 0.0
    vram_eff_mb = float(raw_vram) if use_gpu else 0.0
    vram_budget_mb = max(512.0, vram_eff_mb * 0.80 - 512.0) if use_gpu else 0.0

    primary_budget_mb = vram_budget_mb if use_gpu else ram_budget_mb
    effective_budget_mb = min(vram_budget_mb, ram_budget_mb) if use_gpu else ram_budget_mb

    def _qb_cap(budget_mb: float, lo: int, hi: int) -> int:
        raw_q = math.floor(
            math.log2(max(1.0, (budget_mb * 1024.0 * 1024.0) / (4.0 * float(amp_bytes))))
        )
        return max(lo, min(hi, int(raw_q)))

    if max_alloc_mb_override is not None and int(max_alloc_mb_override) > 0:
        qrack_max_alloc_mb = int(max_alloc_mb_override)
    else:
        qrack_max_alloc_mb = int(max(1024, min(int(primary_budget_mb // 256) * 256, 131072)))

    if max_paging_qb_override is not None and int(max_paging_qb_override) > 0:
        qrack_max_paging_qb = int(max_paging_qb_override)
    else:
        qrack_max_paging_qb = _qb_cap(primary_budget_mb, 18, 30 if use_gpu else 26)

    if max_cpu_qb_override is not None and int(max_cpu_qb_override) > 0:
        qrack_max_cpu_qb = int(max_cpu_qb_override)
    else:
        qrack_max_cpu_qb = _qb_cap(ram_budget_mb, 18, 28 if use_gpu else 26)

    full_val_b_map: Dict[int, List[int]] = {
        8: [2, 4, 8],
        12: [4, 6, 12],
        16: [4, 6, 8, 10],
        18: [6, 9, 12],
    }

    if quick_demo:
        tier = "quick_demo"
        val_ns = (8, 12)
        scale_ns = (16, 20)
        cand_bs = (4, 6)
        scale_shots = 512
        cand_density_ns = (32, 64, 128)
        density_bs = (4,)
        density_ace_max_n = 128
        density_shots = 128
    elif use_gpu and vram_eff_mb >= 60000 and ram_avail_mb >= 48000:
        tier = "gpu_ultra_80g"
        val_ns = (8, 12, 16, 18)
        scale_ns = (20, 24, 32, 48, 64, 96, 128, 192)
        cand_bs = (4, 6, 8, 10, 12)
        scale_shots = 4096
        cand_density_ns = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
        density_bs = (4, 8)
        density_ace_max_n = 512
        density_shots = 256
    elif use_gpu and vram_eff_mb >= 36000:
        tier = "gpu_ultra"
        val_ns = (8, 12, 16, 18) if ram_avail_mb >= 12000 else (8, 12, 16)
        scale_ns = (20, 24, 32, 48, 64, 96, 128)
        cand_bs = (4, 6, 8, 10, 12)
        scale_shots = 4096
        cand_density_ns = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
        density_bs = (4, 8)
        density_ace_max_n = 512
        density_shots = 256
    elif use_gpu and vram_eff_mb >= 18000:
        tier = "gpu_high"
        val_ns = (8, 12, 16)
        scale_ns = (20, 24, 32, 48, 64, 96, 128)
        cand_bs = (4, 6, 8, 10, 12)
        scale_shots = 4096
        cand_density_ns = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
        density_bs = (4, 8)
        density_ace_max_n = 512
        density_shots = 256
    elif use_gpu and vram_eff_mb >= 10000:
        tier = "gpu_mid"
        val_ns = (8, 12, 16)
        scale_ns = (20, 24, 32, 48, 64, 96)
        cand_bs = (4, 6, 8, 10)
        scale_shots = 4096
        cand_density_ns = (64, 128, 256, 512, 1024, 2048)
        density_bs = (4, 8)
        density_ace_max_n = 256
        density_shots = 256
    elif use_gpu:
        tier = "gpu_entry"
        val_ns = (8, 12, 16)
        scale_ns = (20, 24, 32, 48, 64)
        cand_bs = (4, 6, 8)
        scale_shots = 2048
        cand_density_ns = (64, 128, 256, 512, 1024)
        density_bs = (4,)
        density_ace_max_n = 256
        density_shots = 256
    elif ram_avail_mb >= 24000 and cpu_cores >= 8:
        tier = "cpu_high"
        val_ns = (8, 12, 16)
        scale_ns = (20, 24, 32, 48, 64)
        cand_bs = (4, 6, 8)
        scale_shots = 2048
        cand_density_ns = (64, 128, 256, 512, 1024)
        density_bs = (4,)
        density_ace_max_n = 256
        density_shots = 128
    elif ram_avail_mb >= 8000:
        tier = "cpu_mid"
        val_ns = (8, 12, 16) if ram_avail_mb >= 10000 else (8, 12)
        scale_ns = (16, 20, 24, 32, 48)
        cand_bs = (4, 6)
        scale_shots = 1024
        cand_density_ns = (64, 128, 256, 512)
        density_bs = (4,)
        density_ace_max_n = 128
        density_shots = 128
    else:
        tier = "cpu_low"
        val_ns = (8, 12)
        scale_ns = (16, 20, 24, 32)
        cand_bs = (4,)
        scale_shots = 512
        cand_density_ns = (32, 64, 128, 256)
        density_bs = (4,)
        density_ace_max_n = 128
        density_shots = 128

    val_b_map: Dict[int, List[int]] = {
        int(n): [int(bv) for bv in full_val_b_map[n] if bv <= n]
        for n in val_ns
    }

    # Filter candidate b values by paging guard and estimated memory budget
    feasible_bs: List[int] = []
    peak_est_mb = 0.0
    for b in cand_bs:
        if 2 * b > qrack_max_paging_qb:
            continue
        any_fit = False
        for n in scale_ns:
            est = estimate_aqft_pair_memory_mb(
                n,
                b,
                ghost_max_mult=ghost_max_mult,
                max_paging_qb=qrack_max_paging_qb,
                amp_bytes=amp_bytes,
            )
            if est["peak_mb"] <= effective_budget_mb:
                any_fit = True
                if est["peak_mb"] > peak_est_mb:
                    peak_est_mb = est["peak_mb"]
        if any_fit:
            feasible_bs.append(int(b))
    if not feasible_bs and 2 * 4 <= qrack_max_paging_qb:
        feasible_bs = [4]
        est_fb = estimate_aqft_pair_memory_mb(
            scale_ns[0],
            4,
            ghost_max_mult=ghost_max_mult,
            max_paging_qb=qrack_max_paging_qb,
            amp_bytes=amp_bytes,
        )
        peak_est_mb = est_fb["peak_mb"]

    # Filter density_ns so at least the smallest density_bs fits within effective_budget_mb
    min_db = density_bs[0]
    feasible_density_ns: List[int] = []
    for dn in cand_density_ns:
        est_d = estimate_aqft_pair_memory_mb(
            dn,
            min_db,
            ghost_max_mult=ghost_max_mult,
            max_paging_qb=qrack_max_paging_qb,
            amp_bytes=amp_bytes,
        )
        if min(est_d["ace_mb"], est_d["ghost_mb"], est_d["bridge_mb"]) <= effective_budget_mb:
            feasible_density_ns.append(int(dn))
    if not feasible_density_ns:
        feasible_density_ns = [int(cand_density_ns[0])]

    dense_sv_baseline = compute_dense_statevector_capacity(
        vram_eff_mb if use_gpu else ram_avail_mb,
        amp_bytes=amp_bytes,
    )

    cpu_limit = min(12, max(1, cpu_cores - 1) if cpu_cores >= 4 else max(1, cpu_cores))
    if quick_demo:
        recommended_workers = min(cpu_limit, 2)
    elif use_gpu:
        recommended_workers = max(
            1,
            min(
                cpu_limit,
                max(1, int(vram_budget_mb // 768.0)),
                max(1, int(ram_budget_mb // 768.0)),
            ),
        )
    else:
        recommended_workers = max(
            1,
            min(cpu_limit, max(1, int(ram_budget_mb // 512.0))),
        )

    return {
        "tier": tier,
        "use_gpu": bool(use_gpu),
        "hardware": hw,
        "ram_budget_mb": round(ram_budget_mb, 2),
        "vram_budget_mb": round(vram_budget_mb, 2),
        "effective_budget_mb": round(effective_budget_mb, 2),
        "qrack_max_paging_qb": int(qrack_max_paging_qb),
        "qrack_max_cpu_qb": int(qrack_max_cpu_qb),
        "qrack_max_alloc_mb": int(qrack_max_alloc_mb),
        "val_ns": [int(n) for n in val_ns],
        "val_b_map": val_b_map,
        "scale_ns": [int(n) for n in scale_ns],
        "scale_bs": feasible_bs,
        "scale_shots": int(scale_shots),
        "density_ns": feasible_density_ns,
        "density_bs": [int(bv) for bv in density_bs if 2 * bv <= qrack_max_paging_qb] or [4],
        "density_ace_max_n": int(density_ace_max_n),
        "density_shots": int(density_shots),
        "dense_sv_baseline": dense_sv_baseline,
        "ghost_max_mult": int(ghost_max_mult),
        "estimated_peak_mb": round(float(peak_est_mb), 4),
        "recommended_workers": int(recommended_workers),
    }


def bootstrap_colab_env(
    use_cpu: Optional[bool] = None,
    max_paging_qb: Optional[int] = 24,
    max_cpu_qb: Optional[int] = 24,
    max_alloc_mb: Optional[int] = 4096,
    auto_scale: bool = False,
) -> Dict[str, str]:
    """Set required pre-import ``QRACK_*`` variables inside a fresh kernel.

    Call ONLY before ``import pyqrack`` (e.g. in Colab or in-kernel bootstrap).
    When ``auto_scale=True``, any argument passed as ``None`` or ``<= 0`` is
    sized automatically from available host RAM and GPU VRAM.
    """
    if "pyqrack" in sys.modules:
        raise RuntimeError(
            "Cannot bootstrap QRACK_* env vars after pyqrack has already been imported."
        )
    if os.path.exists(QRACK_LIB_PATH):
        os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
    if use_cpu is None:
        use_cpu = os.environ.get("AQFT_USE_CPU", "0") == "1"

    if auto_scale:
        prof = plan_resource_profile(
            force_cpu=bool(use_cpu),
            max_paging_qb_override=max_paging_qb if (max_paging_qb and max_paging_qb > 0) else None,
            max_cpu_qb_override=max_cpu_qb if (max_cpu_qb and max_cpu_qb > 0) else None,
            max_alloc_mb_override=max_alloc_mb if (max_alloc_mb and max_alloc_mb > 0) else None,
        )
        max_paging_qb = prof["qrack_max_paging_qb"]
        max_cpu_qb = prof["qrack_max_cpu_qb"]
        max_alloc_mb = prof["qrack_max_alloc_mb"]
    else:
        max_paging_qb = 24 if (max_paging_qb is None or max_paging_qb <= 0) else int(max_paging_qb)
        max_cpu_qb = 24 if (max_cpu_qb is None or max_cpu_qb <= 0) else int(max_cpu_qb)
        max_alloc_mb = 4096 if (max_alloc_mb is None or max_alloc_mb <= 0) else int(max_alloc_mb)

    dev = "-1" if use_cpu else os.environ.get("QRACK_DEFAULT_DEVICE", "0")
    os.environ.setdefault("QRACK_DEFAULT_DEVICE", dev)
    os.environ.setdefault("QRACK_OCL_DEFAULT_DEVICE", dev)
    os.environ.setdefault("QRACK_MAX_PAGING_QB", str(max_paging_qb))
    os.environ.setdefault("QRACK_MAX_CPU_QB", str(max_cpu_qb))
    os.environ.setdefault("QRACK_MAX_ALLOC_MB", str(max_alloc_mb))
    os.environ.setdefault("QRACK_DISABLE_QUNIT_FIDELITY_GUARD", "1")
    os.environ.setdefault("AQFT_USE_CPU", "1" if use_cpu else "0")
    return {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("QRACK_") or k in ("PYQRACK_SHARED_LIB_PATH", "AQFT_USE_CPU")
    }


def audit_pre_import_env(
    env_json_path: Optional[Union[str, Path]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Verify pre-import ``QRACK_*`` configuration and read host metadata.

    Raises ``AssertionError`` when ``strict=True`` and required variables are
    missing or ``pyqrack`` was already imported before the audit.
    """
    already_imported = "pyqrack" in sys.modules
    if strict:
        assert not already_imported, (
            "pyqrack was already imported before pre-flight env audit!"
        )

    missing = [k for k in REQUIRED_QRACK_ENV if not os.environ.get(k)]
    has_device = bool(
        os.environ.get("QRACK_DEFAULT_DEVICE")
        or os.environ.get("QRACK_OCL_DEFAULT_DEVICE")
    )
    if not has_device:
        missing.append("QRACK_DEFAULT_DEVICE (or QRACK_OCL_DEFAULT_DEVICE)")
    if strict:
        assert not missing, (
            "Missing mandatory pre-import QRACK_* environment variables: "
            + ", ".join(missing)
            + ". Launch via ./launch_aqft_jupyter.sh or call bootstrap_colab_env() first."
        )

    json_data: Optional[Dict[str, Any]] = None
    candidate = env_json_path or os.environ.get("AQFT_ENV_JSON")
    if candidate and Path(candidate).exists():
        with open(candidate, "r", encoding="utf-8") as fh:
            json_data = json.load(fh)

    hw = probe_hardware_resources()

    qrack_env = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith("QRACK_")
        or k in ("PYQRACK_SHARED_LIB_PATH", "AQFT_USE_CPU", "AQFT_ENV_JSON")
    }
    audit = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "python_version": sys.version.split()[0],
        "cpu_logical_cores": hw["cpu_logical_cores"],
        "ram_total_mb": hw["ram_total_mb"],
        "ram_available_mb": hw["ram_available_mb"],
        "vram_total_mb": hw["vram_total_mb"],
        "vram_available_mb": hw["vram_available_mb"],
        "primary_gpu_name": hw["primary_gpu_name"],
        "gpus": hw["gpus"],
        "pyqrack_already_imported": already_imported,
        "missing_env": missing,
        "qrack_env": qrack_env,
        "shell_audit_json": json_data,
        "rss_mb": _get_rss_mb(),
    }
    return audit


def import_pyqrack() -> Any:
    """Lazily import ``pyqrack`` (setting shared lib path if present)."""
    if os.path.exists(QRACK_LIB_PATH):
        os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
    import pyqrack  # noqa: PLC0415

    return pyqrack


def introspect_pyqrack_api() -> Dict[str, Any]:
    """Inspect ``QrackSimulator`` and ``QrackAceBackend`` signatures at runtime."""
    pq = import_pyqrack()
    sim_cls = getattr(pq, "QrackSimulator")
    ace_cls = getattr(pq, "QrackAceBackend", None)
    bridge_cls = getattr(pq, "QrackBridge", None)
    pauli_cls = getattr(pq, "Pauli", None)

    def _sig(obj: Any) -> Optional[str]:
        if obj is None:
            return None
        try:
            return str(inspect.signature(obj))
        except (TypeError, ValueError):
            return "<unavailable>"

    sim_methods = {}
    for name in (
        "__init__",
        "h",
        "x",
        "z",
        "s",
        "adjs",
        "t",
        "adjt",
        "r",
        "u",
        "mcx",
        "swap",
        "qft",
        "iqft",
        "out_ket",
        "in_ket",
        "prob",
        "prob_perm",
        "measure_shots",
        "m",
        "out_to_file",
        "file_to_qiskit_circuit",
    ):
        sim_methods[name] = _sig(getattr(sim_cls, name, None))

    ace_methods = {}
    if ace_cls is not None:
        for name in (
            "__init__",
            "clone",
            "set_sdrp",
            "h",
            "x",
            "z",
            "s",
            "adjs",
            "t",
            "adjt",
            "r",
            "u",
            "mcx",
            "cx",
            "cz",
            "swap",
            "prob",
            "m",
            "measure_shots",
            "num_qubits",
            "_unpack",
        ):
            ace_methods[name] = _sig(getattr(ace_cls, name, None))

    bridge_methods = {}
    if bridge_cls is not None:
        for name in (
            "__init__",
            "clone",
            "h",
            "x",
            "z",
            "s",
            "adjs",
            "t",
            "adjt",
            "u",
            "mtrx",
            "mcmtrx",
            "mcx",
            "cx",
            "cz",
            "swap",
            "prob",
            "m",
            "measure_shots",
            "num_qubits",
            "patch_of",
            "deferred",
            "flush",
        ):
            bridge_methods[name] = _sig(getattr(bridge_cls, name, None))

    sim_init_params = list(inspect.signature(sim_cls.__init__).parameters.keys())
    convention = "camelCase" if "qubitCount" in sim_init_params else "snake_case"

    version = getattr(pq, "__version__", None)
    if version is None:
        try:
            import importlib.metadata  # noqa: PLC0415

            version = importlib.metadata.version("pyqrack")
        except Exception:
            try:
                import importlib.metadata  # noqa: PLC0415

                version = importlib.metadata.version("pyqrack-cpu")
            except Exception:
                version = "unknown"

    return {
        "pyqrack_version": version,
        "pyqrack_file": getattr(pq, "__file__", None),
        "param_convention": convention,
        "has_QrackAceBackend": ace_cls is not None,
        "has_QrackBridge": bridge_cls is not None,
        "has_Pauli": pauli_cls is not None,
        "QrackSimulator_methods": sim_methods,
        "QrackAceBackend_methods": ace_methods,
        "QrackBridge_methods": bridge_methods,
    }


def _filter_kwargs_for_callable(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only keyword arguments accepted by ``fn``."""
    params = inspect.signature(fn).parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def make_qrack_simulator(
    qubit_count: int = -1,
    clone_sid: int = -1,
    is_gpu: Optional[bool] = None,
    is_stabilizer_hybrid: bool = False,
    is_schmidt_decompose: bool = True,
    is_schmidt_decompose_multi: bool = False,
    near_clifford_export: bool = False,
    is_binary_decision_tree: bool = False,
    is_tensor_network: bool = True,
) -> Any:
    """Create a ``QrackSimulator`` supporting both v1.x camelCase and v2.x snake_case.

    When ``near_clifford_export=True``, configures ``QStabilizerHybrid`` with
    ``QUnit`` (Schmidt decomposition) explicitly disabled so ``out_to_file()``
    succeeds per PyQrack v2.33.0 specification.

    When ``is_tensor_network=False``, disables ``QTensorNetwork`` so exact dense
    validation runs do not silently prune small long-range controlled phases.
    """
    pq = import_pyqrack()
    sim_cls = pq.QrackSimulator
    params = inspect.signature(sim_cls.__init__).parameters
    if is_gpu is None:
        is_gpu = os.environ.get("AQFT_USE_CPU", "0") != "1"

    if near_clifford_export:
        is_stabilizer_hybrid = True
        is_schmidt_decompose = False
        is_schmidt_decompose_multi = False

    if "qubitCount" in params:
        # PyQrack v1.x camelCase API
        kw: Dict[str, Any] = {
            "isGpu": bool(is_gpu),
            "isStabilizerHybrid": bool(is_stabilizer_hybrid),
            "isSchmidtDecompose": bool(is_schmidt_decompose),
            "isSchmidtDecomposeMulti": bool(is_schmidt_decompose_multi),
            "isBinaryDecisionTree": bool(is_binary_decision_tree),
            "isTensorNetwork": bool(is_tensor_network),
        }
        if clone_sid > -1:
            kw["cloneSid"] = int(clone_sid)
        else:
            kw["qubitCount"] = int(qubit_count)
        if near_clifford_export:
            kw["isTensorNetwork"] = False
            kw["isGpu"] = False
        return sim_cls(**_filter_kwargs_for_callable(sim_cls.__init__, kw))

    # PyQrack v2.x snake_case API
    if near_clifford_export and "is_near_clifford_tableau_writer" in params:
        kw = {
            "is_near_clifford_tableau_writer": True,
            "is_stabilizer_hybrid": True,
            "is_schmidt_decompose_multi": False,
            "is_binary_decision_tree": bool(is_binary_decision_tree),
            "is_gpu": False,
        }
        if clone_sid > -1:
            kw["clone_sid"] = int(clone_sid)
        else:
            kw["qubit_count"] = int(qubit_count)
        return sim_cls(**_filter_kwargs_for_callable(sim_cls.__init__, kw))

    if near_clifford_export:
        # Low-level fallback disabling QUnit and QTensorNetwork directly.
        from pyqrack.qrack_system import Qrack  # noqa: PLC0415

        sim = sim_cls.__new__(sim_cls)
        sim.is_pure_stabilizer = False
        sim.sid = None
        if clone_sid > -1:
            sim.sid = Qrack.qrack_lib.init_clone(int(clone_sid))
        else:
            sim.sid = Qrack.qrack_lib.init_count_type(
                int(qubit_count),
                False,  # is_tensor_network
                False,  # is_schmidt_decompose_multi
                False,  # is_schmidt_decompose (QUnit OFF)
                True,   # is_stabilizer_hybrid ON
                bool(is_binary_decision_tree),
                True,   # is_paged
                False,  # is_noisy
                True,   # is_cpu_gpu_hybrid
                False,  # is_gpu (CPU tableau writer)
                False,  # is_host_pointer
                False,  # is_sparse
            )
        sim._throw_if_error()
        return sim

    if not is_tensor_network and clone_sid < 0:
        from pyqrack.qrack_system import Qrack  # noqa: PLC0415

        sim = sim_cls.__new__(sim_cls)
        sim.is_pure_stabilizer = False
        sim.sid = Qrack.qrack_lib.init_count_type(
            int(qubit_count),
            False,  # is_tensor_network OFF
            bool(is_schmidt_decompose_multi),
            bool(is_schmidt_decompose),
            bool(is_stabilizer_hybrid),
            bool(is_binary_decision_tree),
            True,   # is_paged
            False,  # is_noisy
            True,   # is_cpu_gpu_hybrid
            bool(is_gpu),
            bool(os.environ.get("PYQRACK_HOST_POINTER_DEFAULT_ON")),
            False,  # is_sparse
        )
        sim._throw_if_error()
        return sim

    kw = {
        "is_gpu": bool(is_gpu),
        "is_stabilizer_hybrid": bool(is_stabilizer_hybrid),
        "is_schmidt_decompose_multi": bool(is_schmidt_decompose_multi),
        "is_binary_decision_tree": bool(is_binary_decision_tree),
    }
    if clone_sid > -1:
        kw["clone_sid"] = int(clone_sid)
    else:
        kw["qubit_count"] = int(qubit_count)
    return sim_cls(**_filter_kwargs_for_callable(sim_cls.__init__, kw))


def clone_qrack_simulator(sim: Any) -> Any:
    """Safely clone a ``QrackSimulator`` via ``clone_sid`` / ``cloneSid``."""
    return make_qrack_simulator(clone_sid=int(sim.sid))


def make_qrack_ace(
    qubit_count: int,
    block_width: int,
    is_gpu: Optional[bool] = None,
    is_torus: bool = False,
    is_1d_chain: bool = True,
    is_error_detection: bool = False,
    is_boundary_repetition_code: bool = False,
    use_crossbars: bool = False,
    sdrp: Optional[float] = None,
    enforce_paging_guard: bool = True,
) -> Any:
    """Instantiate ``QrackAceBackend`` configured as a 1D patch chain of width ``b``.

    Defaults ``is_error_detection=False`` (avoids upstream NaN issue past ~4
    cycles) and ``use_crossbars=False`` (preserves O(L * 2**b) memory scaling).
    """
    max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
    if enforce_paging_guard and 2 * block_width > max_paging_qb:
        raise ValueError(
            f"Overlapping pair width 2*b={2 * block_width} exceeds "
            f"QRACK_MAX_PAGING_QB={max_paging_qb}."
        )
    pq = import_pyqrack()
    ace_cls = pq.QrackAceBackend
    if is_gpu is None:
        is_gpu = os.environ.get("AQFT_USE_CPU", "0") != "1"

    # In QrackAceBackend, a column sequence is [True]*long_range_columns + [False],
    # so patch width is long_range_columns + 1 -> set long_range_columns = b - 1.
    lrc = max(1, int(block_width) - 1)
    lrr = 1
    kw = {
        "qubit_count": int(qubit_count),
        "qubitCount": int(qubit_count),
        "long_range_columns": lrc,
        "long_range_rows": lrr,
        "is_gpu": bool(is_gpu),
        "isGpu": bool(is_gpu),
        "is_torus": bool(is_torus),
        "is_1d_chain": bool(is_1d_chain),
        "is_error_detection": bool(is_error_detection),
        "is_boundary_repetition_code": bool(is_boundary_repetition_code),
        "use_crossbars": bool(use_crossbars),
    }
    ace = ace_cls(**_filter_kwargs_for_callable(ace_cls.__init__, kw))
    if sdrp is not None and hasattr(ace, "set_sdrp"):
        ace.set_sdrp(float(sdrp))
    return ace


# ---------------------------------------------------------------------------
# Exact fp64 NumPy statevector reference backend (shares gate interface)
# ---------------------------------------------------------------------------


class _LocalPauli:
    PauliI = 0
    PauliX = 1
    PauliY = 2
    PauliZ = 3


class StatevectorRef:
    """Exact complex128 statevector simulator for validation (n <= 16).

    Matches PyQrack's gate interface:
      - qubit ``0`` is LSB (bit 0 of computational basis index).
      - ``r(PauliZ, theta, q)`` applies ``exp(-i * theta/2 * Z) = diag(e^{-i*theta/2}, e^{+i*theta/2})``.
    """

    def __init__(self, n: int, state: Optional[np.ndarray] = None) -> None:
        if n > MAX_STATEVECTOR_NQ:
            raise ValueError(f"StatevectorRef restricted to n <= {MAX_STATEVECTOR_NQ}, got {n}.")
        self.n = int(n)
        dim = 1 << self.n
        if state is None:
            self.state = np.zeros(dim, dtype=np.complex128)
            self.state[0] = 1.0 + 0.0j
        else:
            arr = np.asarray(state, dtype=np.complex128).copy()
            if arr.shape != (dim,):
                raise ValueError(f"Expected state shape ({dim},), got {arr.shape}.")
            self.state = arr
        self._rng = np.random.default_rng(42)

    def num_qubits(self) -> int:
        return self.n

    def clone(self) -> "StatevectorRef":
        return StatevectorRef(self.n, self.state)

    def in_ket(self, ket: Sequence[complex]) -> None:
        arr = np.asarray(ket, dtype=np.complex128)
        if arr.shape != (1 << self.n,):
            raise ValueError(f"Expected ket length {1 << self.n}, got {arr.size}.")
        self.state = arr.copy()

    def out_ket(self) -> List[complex]:
        return self.state.tolist()

    def _apply_1q(self, q: int, mat: np.ndarray) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        v0 = psi[:, 0, :].copy()
        v1 = psi[:, 1, :].copy()
        psi[:, 0, :] = mat[0, 0] * v0 + mat[0, 1] * v1
        psi[:, 1, :] = mat[1, 0] * v0 + mat[1, 1] * v1

    def h(self, q: int) -> None:
        s = 1.0 / math.sqrt(2.0)
        self._apply_1q(q, np.array([[s, s], [s, -s]], dtype=np.complex128))

    def x(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, [0, 1], :] = psi[:, [1, 0], :]

    def y(self, q: int) -> None:
        self._apply_1q(q, np.array([[0, -1j], [1j, 0]], dtype=np.complex128))

    def z(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, 1, :] *= -1.0

    def s(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, 1, :] *= 1j

    def adjs(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, 1, :] *= -1j

    def t(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, 1, :] *= np.exp(1j * math.pi / 4.0)

    def adjt(self, q: int) -> None:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        psi[:, 1, :] *= np.exp(-1j * math.pi / 4.0)

    def r(self, basis: int, theta: float, q: int) -> None:
        half = 0.5 * float(theta)
        c, s = math.cos(half), math.sin(half)
        if basis == _LocalPauli.PauliZ or int(basis) == 3:
            bit = 1 << q
            psi = self.state.reshape(-1, 2, bit)
            psi[:, 0, :] *= complex(c, -s)
            psi[:, 1, :] *= complex(c, s)
        elif basis == _LocalPauli.PauliX or int(basis) == 1:
            self._apply_1q(q, np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128))
        elif basis == _LocalPauli.PauliY or int(basis) == 2:
            self._apply_1q(q, np.array([[c, -s], [s, c]], dtype=np.complex128))
        else:
            raise ValueError(f"Unsupported Pauli basis: {basis}")

    def mcx(self, controls: Sequence[int], targ: int) -> None:
        dim = 1 << self.n
        mask = 0
        for c in controls:
            mask |= 1 << int(c)
        tbit = 1 << int(targ)
        idx = np.arange(dim, dtype=np.int64)
        sel = idx[((idx & mask) == mask) & ((idx & tbit) == 0)]
        partner = sel | tbit
        tmp = self.state[sel].copy()
        self.state[sel] = self.state[partner]
        self.state[partner] = tmp

    def cx(self, ctrl: int, targ: int) -> None:
        self.mcx([ctrl], targ)

    def swap(self, q1: int, q2: int) -> None:
        if q1 == q2:
            return
        dim = 1 << self.n
        b1, b2 = 1 << q1, 1 << q2
        idx = np.arange(dim, dtype=np.int64)
        sel = idx[((idx & b1) != 0) & ((idx & b2) == 0)]
        partner = (sel ^ b1) | b2
        tmp = self.state[sel].copy()
        self.state[sel] = self.state[partner]
        self.state[partner] = tmp

    def prob(self, q: int) -> float:
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        return float(np.sum(np.abs(psi[:, 1, :]) ** 2))

    def prob_perm(self, qubits: Sequence[int], values: Sequence[bool]) -> float:
        dim = 1 << self.n
        idx = np.arange(dim, dtype=np.int64)
        mask = np.ones(dim, dtype=bool)
        for q, v in zip(qubits, values):
            bit = (idx >> int(q)) & 1
            mask &= bit == (1 if v else 0)
        return float(np.sum(np.abs(self.state[mask]) ** 2))

    def m(self, q: int) -> bool:
        p1 = self.prob(q)
        outcome = bool(self._rng.random() < p1)
        bit = 1 << q
        psi = self.state.reshape(-1, 2, bit)
        if outcome:
            psi[:, 0, :] = 0.0
            norm = math.sqrt(max(p1, 1e-30))
        else:
            psi[:, 1, :] = 0.0
            norm = math.sqrt(max(1.0 - p1, 1e-30))
        self.state /= norm
        return outcome

    def measure_shots(self, qubits: Sequence[int], shots: int) -> List[int]:
        probs = np.abs(self.state) ** 2
        probs /= np.sum(probs)
        samples = self._rng.choice(1 << self.n, size=int(shots), p=probs)
        out = []
        for s in samples:
            val = 0
            for pos, q in enumerate(qubits):
                if (int(s) >> int(q)) & 1:
                    val |= 1 << pos
            out.append(val)
        return out


# ---------------------------------------------------------------------------
# Gate helpers, bit ordering & block-wise AQFT (Paper Sections II, III, App. B)
# ---------------------------------------------------------------------------


def _pauli_z_enum(sim: Any) -> Any:
    """Return Pauli.PauliZ matching ``sim`` (PyQrack or StatevectorRef)."""
    if isinstance(sim, StatevectorRef):
        return _LocalPauli.PauliZ
    pq = import_pyqrack()
    return pq.Pauli.PauliZ


def _record_phase_gate(theta: float, gate_counts: Optional[Dict[str, int]]) -> None:
    """Classify a Z-rotation by angle ``theta`` (modulo 2*pi) into Clifford / T / RZ."""
    if gate_counts is None:
        return
    ang = (theta % (2.0 * math.pi))
    if ang > math.pi:
        ang -= 2.0 * math.pi
    eps = 1e-9
    if abs(ang) < eps:
        return
    if abs(abs(ang) - math.pi) < eps or abs(abs(ang) - math.pi / 2.0) < eps:
        gate_counts["clifford_phase"] = gate_counts.get("clifford_phase", 0) + 1
    elif abs(abs(ang) - math.pi / 4.0) < eps or abs(abs(ang) - 3.0 * math.pi / 4.0) < eps:
        gate_counts["t_gates"] = gate_counts.get("t_gates", 0) + 1
    else:
        gate_counts["rz_non_clifford"] = gate_counts.get("rz_non_clifford", 0) + 1


def _apply_rz_exact(
    sim: Any,
    q: int,
    theta: float,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> None:
    """Apply ``diag(1, exp(i * theta))`` via Clifford+$R_Z$ gates.

    Note: ``P(theta) = diag(1, e^{i*theta}) = e^{i*theta/2} R_Z(theta)``.
    PyQrack's ``r(Pauli.PauliZ, theta, q)`` implements ``exp(-i * theta/2 * Z)``.
    """
    ang = theta % (2.0 * math.pi)
    if ang > math.pi:
        ang -= 2.0 * math.pi
    if abs(ang) < 1e-12:
        return

    eps = 1e-9
    if abs(abs(ang) - math.pi) < eps:
        sim.z(q)
        if gate_counts is not None:
            gate_counts["clifford_phase"] = gate_counts.get("clifford_phase", 0) + 1
        return
    if abs(ang - math.pi / 2.0) < eps:
        sim.s(q)
        if gate_counts is not None:
            gate_counts["clifford_phase"] = gate_counts.get("clifford_phase", 0) + 1
        return
    if abs(ang + math.pi / 2.0) < eps:
        sim.adjs(q)
        if gate_counts is not None:
            gate_counts["clifford_phase"] = gate_counts.get("clifford_phase", 0) + 1
        return
    if abs(ang - math.pi / 4.0) < eps:
        sim.t(q)
        if gate_counts is not None:
            gate_counts["t_gates"] = gate_counts.get("t_gates", 0) + 1
        return
    if abs(ang + math.pi / 4.0) < eps:
        sim.adjt(q)
        if gate_counts is not None:
            gate_counts["t_gates"] = gate_counts.get("t_gates", 0) + 1
        return

    pz = _pauli_z_enum(sim)
    sim.r(pz, ang, q)
    if global_phase_acc is not None:
        global_phase_acc[0] += 0.5 * ang
    _record_phase_gate(ang, gate_counts)


def apply_cp(
    sim: Any,
    ctrl: int,
    targ: int,
    theta: float,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> None:
    """Apply controlled-phase ``diag(1, 1, 1, exp(i * theta))`` in Clifford+$R_Z$.

    Exact identity:
      ``CP(theta) = (P(theta/2) x P(theta/2)) . CX . (I x P(-theta/2)) . CX``
    with global phase ``e^{i * theta/4}`` accumulated when using ``r(PauliZ, ...)``.
    """
    ang = theta % (2.0 * math.pi)
    if ang > math.pi:
        ang -= 2.0 * math.pi
    if abs(ang) < 1e-12:
        return
    half = 0.5 * ang
    _apply_rz_exact(sim, ctrl, half, gate_counts, global_phase_acc)
    _apply_rz_exact(sim, targ, half, gate_counts, global_phase_acc)
    sim.mcx([ctrl], targ)
    _apply_rz_exact(sim, targ, -half, gate_counts, global_phase_acc)
    sim.mcx([ctrl], targ)
    if gate_counts is not None:
        gate_counts["cnot"] = gate_counts.get("cnot", 0) + 2


def apply_swap(
    sim: Any,
    q1: int,
    q2: int,
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
) -> None:
    """Swap qubits ``q1`` and ``q2`` (native ``swap`` or 3-CNOT decomposition)."""
    if q1 == q2:
        return
    if strict_clifford_rz:
        sim.mcx([q1], q2)
        sim.mcx([q2], q1)
        sim.mcx([q1], q2)
        if gate_counts is not None:
            gate_counts["cnot"] = gate_counts.get("cnot", 0) + 3
    else:
        sim.swap(q1, q2)
        if gate_counts is not None:
            gate_counts["swap"] = gate_counts.get("swap", 0) + 1


def apply_qubit_permutation(
    sim: Any,
    src_order: Sequence[int],
    dst_order: Sequence[int],
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
) -> None:
    """Move state stored at qubit ``src_order[k]`` to physical qubit ``dst_order[k]``."""
    if len(src_order) != len(dst_order):
        raise ValueError("src_order and dst_order must have equal length.")
    # Build current location map: physical qubit -> logical label currently stored there
    # Goal: logical label k ends at physical qubit dst_order[k]
    phys_to_label = {int(q): k for k, q in enumerate(src_order)}
    label_to_phys = {k: int(q) for k, q in enumerate(src_order)}
    for k, target_phys in enumerate(dst_order):
        target_phys = int(target_phys)
        cur_phys = label_to_phys[k]
        if cur_phys == target_phys:
            continue
        other_label = phys_to_label[target_phys]
        apply_swap(sim, cur_phys, target_phys, strict_clifford_rz, gate_counts)
        phys_to_label[target_phys] = k
        phys_to_label[cur_phys] = other_label
        label_to_phys[k] = target_phys
        label_to_phys[other_label] = cur_phys


def partition_blocks(n: int, b: int) -> List[List[int]]:
    """Partition ``n`` qubits into ``L = ceil(n / b)`` MSB-to-LSB blocks ``A_1..A_L``.

    Convention: qubit ``0`` is LSB (``2^0``), qubit ``n - 1`` is MSB (``2^{n-1}``).
    Block ``A_1`` holds the ``b`` most significant qubits; ``A_L`` holds the
    remaining ``a_L = n - (L - 1)*b`` least significant qubits. Within each
    block, qubits are listed LSB-to-MSB.
    """
    if n < 1 or b < 1:
        raise ValueError(f"Expected n >= 1, b >= 1; got n={n}, b={b}.")
    blocks: List[List[int]] = []
    hi = n
    while hi > 0:
        lo = max(0, hi - b)
        blocks.append(list(range(lo, hi)))
        hi = lo
    return blocks


def ace_aligned_blocks(n: int, b: int) -> Tuple[List[List[int]], List[int], List[int]]:
    """Return patch-aligned ``(blocks, in_phys, out_phys)`` for virtual block reversal ``Pi``.

    Aligns blocks ``A_1, ..., A_L`` directly with ``QrackAceBackend`` 1D patch
    boundaries ``[i*b, min(n, (i+1)*b))`` even when ``n % b != 0``.
      - ``in_phys`` maps logical input bit ``k`` (``0`` = LSB in ``A_L``,
        ``n-1`` = MSB in ``A_1``) to physical ACE qubit ``in_phys[k]``.
      - ``out_phys`` maps logical output bit ``k`` (``0`` = LSB in ``A_1``,
        ``n-1`` = MSB in ``A_L``) directly to physical ACE qubit ``k``,
        realizing ``Pi`` purely by classical wire relabeling (zero SWAPs).
    """
    if n < 1 or b < 1:
        raise ValueError(f"Expected n >= 1, b >= 1; got n={n}, b={b}.")
    L = math.ceil(n / b)
    blocks = [list(range(i * b, min(n, (i + 1) * b))) for i in range(L)]
    in_phys = [q for blk in reversed(blocks) for q in blk]
    out_phys = list(range(n))
    return blocks, in_phys, out_phys


def lemma_iii1_bound(n: int, b: int) -> float:
    """Lemma III.1 (Eq. 8) operator-norm upper bound: ``2*pi*max{L-2, 0}*2**(-b)``."""
    L = math.ceil(n / b)
    return 2.0 * math.pi * max(L - 2, 0) * (2.0 ** (-b))


def exact_qft_matrix(n: int) -> np.ndarray:
    """Return the exact analytical ``F_{2^n}`` matrix from Eq. (1)."""
    if n > 12:
        raise ValueError(f"exact_qft_matrix restricted to n <= 12, got {n}.")
    dim = 1 << n
    idx = np.arange(dim, dtype=np.float64)
    return np.exp(2j * math.pi * np.outer(idx, idx) / dim) / math.sqrt(dim)


def exact_qft_basis_phases(n: int, x: int) -> np.ndarray:
    """Return per-qubit phases ``phi_k = 2*pi*x / 2**(n - k)`` for ``F_{2^n}|x>``.

    Matches ``F_{2^n}|x> = bigotimes_{k=0}^{n-1} (|0> + e^{i*phi_k}|1>)/sqrt(2)``,
    where qubit ``k = 0`` is LSB (``phi_0 = 2*pi*x / 2^n``).
    """
    x_mod = int(x) % (1 << n)
    # Use modular reduction in integer arithmetic to stay exact even for n >= 64!
    phases = np.empty(n, dtype=np.float64)
    for k in range(n):
        shift = n - k  # denominator is 2**(n - k)
        if shift <= 64:
            denom = 1 << shift
            rem = x_mod & (denom - 1)
            phases[k] = 2.0 * math.pi * (rem / float(denom))
        else:
            # High precision float fallback via bit shifts
            mask = (1 << shift) - 1
            rem = x_mod & mask
            # Keep top 53 bits of rem / 2**shift
            top_shift = shift - 53
            phases[k] = 2.0 * math.pi * ((rem >> top_shift) / float(1 << 53))
    return phases


def exact_qft_state(n: int, x: int) -> np.ndarray:
    """Return exact statevector ``F_{2^n}|x>`` via product-state factorization (n <= 16)."""
    if n > MAX_STATEVECTOR_NQ:
        raise ValueError(f"exact_qft_state restricted to n <= {MAX_STATEVECTOR_NQ}, got {n}.")
    phases = exact_qft_basis_phases(n, x)
    # Build kronecker product from MSB (k = n-1) down to LSB (k = 0)
    state = np.array([1.0 + 0.0j], dtype=np.complex128)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for k in range(n - 1, -1, -1):
        q_state = np.array([inv_sqrt2, inv_sqrt2 * np.exp(1j * phases[k])], dtype=np.complex128)
        state = np.kron(state, q_state)
    return state


def apply_qft_block(
    sim: Any,
    qubits: Sequence[int],
    inverse: bool = False,
    with_reversal: bool = True,
    strict_clifford_rz: bool = False,
    max_distance: Optional[int] = None,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> None:
    """Apply exact (or distance-truncated) QFT/IQFT on ``qubits`` (LSB-to-MSB).

    Matches Eq. (1): ``F_{2^s}|x> = 2^{-s/2} sum_y exp(+2*pi*i*x*y/2^s) |y>``.
    When ``max_distance=w``, keeps only controlled rotations with ``j - m < w``
    (e.g. ``w=2`` retains pi and pi/2 gates for the imperfect Choi state ``|F~_{5,2}>``).
    """
    qs = [int(q) for q in qubits]
    s = len(qs)
    sign = -1.0 if inverse else 1.0

    if not inverse:
        for j in range(s - 1, -1, -1):
            sim.h(qs[j])
            if gate_counts is not None:
                gate_counts["h"] = gate_counts.get("h", 0) + 1
            for m in range(j - 1, -1, -1):
                dist = j - m + 1
                if max_distance is not None and dist > max_distance:
                    continue
                theta = sign * 2.0 * math.pi / float(1 << dist)
                apply_cp(sim, qs[m], qs[j], theta, gate_counts, global_phase_acc)
        if with_reversal:
            for k in range(s // 2):
                apply_swap(sim, qs[k], qs[s - 1 - k], strict_clifford_rz, gate_counts)
    else:
        if with_reversal:
            for k in range(s // 2):
                apply_swap(sim, qs[k], qs[s - 1 - k], strict_clifford_rz, gate_counts)
        for j in range(s):
            for m in range(j):
                dist = j - m + 1
                if max_distance is not None and dist > max_distance:
                    continue
                theta = sign * 2.0 * math.pi / float(1 << dist)
                apply_cp(sim, qs[m], qs[j], theta, gate_counts, global_phase_acc)
            sim.h(qs[j])
            if gate_counts is not None:
                gate_counts["h"] = gate_counts.get("h", 0) + 1


def apply_block_coupling(
    sim: Any,
    block_i: Sequence[int],
    block_next: Sequence[int],
    sign: float = 1.0,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> None:
    """Apply phase coupling ``C_i |x, y> = exp(sign * 2*pi*i * x*y / 2^{a_i + a_{i+1}}) |x, y>``.

    ``block_i`` and ``block_next`` are listed LSB-to-MSB.
    """
    a_i = len(block_i)
    a_next = len(block_next)
    total = a_i + a_next
    for p, qp in enumerate(block_i):
        for r, qr in enumerate(block_next):
            exp_pow = total - (p + r)
            if exp_pow <= 0:
                continue
            theta = sign * 2.0 * math.pi / float(1 << exp_pow)
            apply_cp(sim, int(qp), int(qr), theta, gate_counts, global_phase_acc)


def apply_block_reversal(
    sim: Any,
    blocks: Sequence[Sequence[int]],
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
) -> None:
    """Apply block-order reversal ``Pi`` preserving internal bit order within each block.

    If ``blocks = [A_1, ..., A_L]`` holds MSB-to-LSB blocks (``A_1`` at highest
    qubit indices, ``A_L`` at lowest), ``Pi`` moves ``A_1`` to the lowest indices
    and ``A_L`` to the highest indices while keeping each block's internal LSB->MSB
    order intact. Works for unequal block widths (``a_L <= b``).
    """
    if len(blocks) <= 1:
        return
    src_order = [int(q) for blk in blocks for q in blk]
    dst_order = sorted(src_order)
    apply_qubit_permutation(sim, src_order, dst_order, strict_clifford_rz, gate_counts)


def apply_exact_qft(
    sim: Any,
    n: int,
    inverse: bool = False,
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> Dict[str, int]:
    """Apply exact ``F_{2^n}`` (or ``F_{2^n}^dagger``) matching Eq. (1)."""
    counts = gate_counts if gate_counts is not None else {}
    apply_qft_block(
        sim,
        list(range(n)),
        inverse=inverse,
        with_reversal=True,
        strict_clifford_rz=strict_clifford_rz,
        gate_counts=counts,
        global_phase_acc=global_phase_acc,
    )
    return counts


def apply_block_aqft_on_blocks(
    sim: Any,
    blocks: Sequence[Sequence[int]],
    mode: str = "overlapping_pairs",
    with_block_reversal: bool = True,
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> Dict[str, int]:
    """Apply block-wise AQFT ``U_{n,b}`` directly on an ordered block list ``[A_1, ..., A_L]``.

    Args:
        sim: Target simulator (``QrackSimulator``, ``QrackAceBackend``, or ``StatevectorRef``).
        blocks: MSB-to-LSB blocks ``[A_1, ..., A_L]``, each internally LSB-to-MSB.
        mode:
          - ``"overlapping_pairs"`` (Eq. B2): ``(prod W_i F_i^dagger) W_1``
          - ``"direct_couplings"`` (Eq. 7): ``F_L C_{L-1} F_{L-1} ... C_1 F_1``
        with_block_reversal: If True, append physical block-order reversal ``Pi``.
        strict_clifford_rz: If True, emit 3-CNOT swaps (for ``QStabilizerHybrid``).
    """
    counts = gate_counts if gate_counts is not None else {}
    blks = [[int(q) for q in blk] for blk in blocks]
    L = len(blks)

    if L == 1:
        apply_qft_block(
            sim,
            blks[0],
            inverse=False,
            with_reversal=True,
            strict_clifford_rz=strict_clifford_rz,
            gate_counts=counts,
            global_phase_acc=global_phase_acc,
        )
        return counts

    if mode == "direct_couplings":
        # Eq. (7): F_L C_{L-1} F_{L-1} ... C_1 F_1 (rightmost acts first)
        for i in range(L):
            apply_qft_block(
                sim,
                blks[i],
                inverse=False,
                with_reversal=True,
                strict_clifford_rz=strict_clifford_rz,
                gate_counts=counts,
                global_phase_acc=global_phase_acc,
            )
            if i < L - 1:
                apply_block_coupling(
                    sim,
                    blks[i],
                    blks[i + 1],
                    sign=1.0,
                    gate_counts=counts,
                    global_phase_acc=global_phase_acc,
                )
    elif mode == "overlapping_pairs":
        # Eq. (B2): W_i = Pi_{a_i, a_{i+1}}^dagger F_{a_i + a_{i+1}} = F_{i+1} C_i F_i
        # Acting right-to-left: W_1, then for i = 2..L-1 apply F_i^dagger followed by W_i
        for i in range(L - 1):
            if i > 0:
                apply_qft_block(
                    sim,
                    blks[i],
                    inverse=True,
                    with_reversal=True,
                    strict_clifford_rz=strict_clifford_rz,
                    gate_counts=counts,
                    global_phase_acc=global_phase_acc,
                )
            # Pair register in LSB-to-MSB order: A_{i+1} (LSB) + A_i (MSB)
            pair_qubits = blks[i + 1] + blks[i]
            apply_qft_block(
                sim,
                pair_qubits,
                inverse=False,
                with_reversal=True,
                strict_clifford_rz=strict_clifford_rz,
                gate_counts=counts,
                global_phase_acc=global_phase_acc,
            )
            # Undo pair block exchange Pi_{a_i, a_{i+1}}:
            # After F_{a_i+a_{i+1}}, output j (width a_i) sits at pair_qubits[:a_i]
            # and output k (width a_{i+1}) sits at pair_qubits[a_i:].
            # Move j -> blks[i] and k -> blks[i+1] (handles unequal block widths).
            apply_qubit_permutation(
                sim,
                pair_qubits,
                blks[i] + blks[i + 1],
                strict_clifford_rz,
                counts,
            )
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    if with_block_reversal:
        apply_block_reversal(sim, blks, strict_clifford_rz, counts)
    return counts


def apply_block_aqft(
    sim: Any,
    n: int,
    b: int,
    mode: str = "overlapping_pairs",
    with_block_reversal: bool = True,
    strict_clifford_rz: bool = False,
    gate_counts: Optional[Dict[str, int]] = None,
    global_phase_acc: Optional[List[float]] = None,
) -> Dict[str, int]:
    """Apply block-wise AQFT ``U_{n,b}`` from Section III / Appendix B."""
    blocks = partition_blocks(n, b)
    return apply_block_aqft_on_blocks(
        sim,
        blocks,
        mode=mode,
        with_block_reversal=with_block_reversal,
        strict_clifford_rz=strict_clifford_rz,
        gate_counts=gate_counts,
        global_phase_acc=global_phase_acc,
    )


def _prepare_basis(sim: Any, n: int, x: int) -> None:
    """Prepare computational basis state ``|x>`` from ``|0^n>``."""
    for q in range(n):
        if (int(x) >> q) & 1:
            sim.x(q)


def _align_global_phase(vec: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, float]:
    """Align global phase of ``vec`` to ``ref`` and return ``(aligned_vec, l2_err)``."""
    overlap = np.vdot(ref, vec)
    if abs(overlap) > 1e-15:
        phase = overlap / abs(overlap)
        aligned = vec * np.conj(phase)
    else:
        aligned = vec
    return aligned, float(np.linalg.norm(aligned - ref))


def bit_order_self_test(
    use_pyqrack: bool = True,
    is_gpu: bool = False,
) -> Dict[str, Any]:
    """Explicit bit- and block-order self-test (Cell 2).

    Tests:
      1. Exact matrix agreement for n in {4, 6, 8} (L = 1) in fp64 NumPy.
      2. Asymmetric inputs |1> and |2^{n-4}> on n = 4 (LSB phase e^{i*pi/8}).
      3. Optional PyQrack QrackSimulator cross-check + Qrack native qft()/iqft()
         convention audit.
    """
    results: Dict[str, Any] = {"numpy_matrix_tests": {}, "asymmetric_tests": {}}

    for n in (4, 6, 8):
        ref_mat = exact_qft_matrix(n)
        dim = 1 << n
        # Test L=1 matrix agreement (sample all columns for n=4,6 and 8 cols for n=8 to stay fast)
        cols = list(range(dim)) if n <= 6 else [0, 1, 2, 16, 17, 127, 128, 255]
        max_err_direct = 0.0
        max_err_overlap = 0.0
        for x in cols:
            s_dir = StatevectorRef(n)
            _prepare_basis(s_dir, n, x)
            gp = [0.0]
            apply_block_aqft(s_dir, n, b=n, mode="direct_couplings", global_phase_acc=gp)
            out_dir = np.asarray(s_dir.out_ket()) * np.exp(1j * gp[0])
            err_dir = float(np.linalg.norm(out_dir - ref_mat[:, x]))
            max_err_direct = max(max_err_direct, err_dir)

            s_ov = StatevectorRef(n)
            _prepare_basis(s_ov, n, x)
            gp2 = [0.0]
            apply_block_aqft(s_ov, n, b=n // 2, mode="overlapping_pairs", global_phase_acc=gp2)
            out_ov = np.asarray(s_ov.out_ket()) * np.exp(1j * gp2[0])
            # L=2 has zero truncation error (max{L-2, 0} == 0)
            err_ov = float(np.linalg.norm(out_ov - ref_mat[:, x]))
            max_err_overlap = max(max_err_overlap, err_ov)

        results["numpy_matrix_tests"][f"n={n}"] = {
            "L1_max_l2_err": float(max_err_direct),
            "L2_overlapping_max_l2_err": float(max_err_overlap),
            "passed": bool(max_err_direct < 1e-12 and max_err_overlap < 1e-12),
        }

    # Asymmetric tests on n = 4: |1> and |2^{n-4}> = |1> (also check n=6, x=|2^{n-4}>=|4>)
    for n, x in ((4, 1), (4, 1 << (4 - 4)), (6, 1), (6, 1 << (6 - 4))):
        sim = StatevectorRef(n)
        _prepare_basis(sim, n, x)
        gp = [0.0]
        apply_exact_qft(sim, n, global_phase_acc=gp)
        vec = np.asarray(sim.out_ket()) * np.exp(1j * gp[0])
        ref = exact_qft_state(n, x)
        err = float(np.linalg.norm(vec - ref))
        # Check LSB phase ratio vec[1] / vec[0]
        lsb_ratio = vec[1] / vec[0]
        expected_ratio = np.exp(2j * math.pi * x / (1 << n))
        phase_err = float(abs(lsb_ratio - expected_ratio))
        results["asymmetric_tests"][f"n={n}_x={x}"] = {
            "l2_err": err,
            "lsb_phase_err": phase_err,
            "lsb_phase_expected_deg": float(np.degrees(np.angle(expected_ratio))),
            "lsb_phase_measured_deg": float(np.degrees(np.angle(lsb_ratio))),
            "passed": bool(err < 1e-12 and phase_err < 1e-12),
        }

    if use_pyqrack:
        pq_res: Dict[str, Any] = {}
        n = 4
        for x in (1, 1 << (n - 4)):
            qsim = make_qrack_simulator(qubit_count=n, is_gpu=is_gpu, is_tensor_network=False)
            _prepare_basis(qsim, n, x)
            gp = [0.0]
            apply_block_aqft(qsim, n, b=n, global_phase_acc=gp)
            vec = np.asarray(qsim.out_ket(), dtype=np.complex128) * np.exp(1j * gp[0])
            ref = exact_qft_state(n, x)
            _, err = _align_global_phase(vec, ref)
            pq_res[f"gate_level_n={n}_x={x}_l2_err"] = float(err)

        # Audit Qrack's native qft() vs iqft() bit-reversal + sign convention
        x_test = 1
        q_nat = make_qrack_simulator(qubit_count=n, is_gpu=is_gpu, is_tensor_network=False)
        _prepare_basis(q_nat, n, x_test)
        q_nat.qft(list(range(n)))
        vec_qft = np.asarray(q_nat.out_ket(), dtype=np.complex128)

        q_inat = make_qrack_simulator(qubit_count=n, is_gpu=is_gpu, is_tensor_network=False)
        _prepare_basis(q_inat, n, x_test)
        q_inat.iqft(list(range(n)))
        vec_iqft = np.asarray(q_inat.out_ket(), dtype=np.complex128)

        dim_n = 1 << n
        ys = np.arange(dim_n, dtype=np.float64)
        bit_rev = [int(f"{y:0{n}b}"[::-1], 2) for y in range(dim_n)]
        ref_x = exact_qft_state(n, x_test)
        ref_qft_qrack = np.exp(-2j * math.pi * x_test * np.array(bit_rev, dtype=np.float64) / dim_n) / math.sqrt(dim_n)
        ref_iqft_qrack = np.exp(+2j * math.pi * bit_rev[x_test] * ys / dim_n) / math.sqrt(dim_n)

        _, err_qft_vs_eq1 = _align_global_phase(vec_qft, ref_x)
        _, err_qft_qrack = _align_global_phase(vec_qft, ref_qft_qrack)
        _, err_iqft_qrack = _align_global_phase(vec_iqft, ref_iqft_qrack)

        pq_res["native_qft_vs_eq1_l2_err"] = float(err_qft_vs_eq1)
        pq_res["native_qft_vs_qrack_conv_l2_err"] = float(err_qft_qrack)
        pq_res["native_iqft_vs_qrack_conv_l2_err"] = float(err_iqft_qrack)
        pq_res["convention_note"] = (
            "Qrack native qft(|x>) computes exp(-2*pi*i * x * rev(y) / 2^n); "
            "native iqft(|x>) computes exp(+2*pi*i * rev(x) * y / 2^n)."
        )
        pq_res["passed"] = bool(
            pq_res["gate_level_n=4_x=1_l2_err"] < 1e-4
            and err_qft_qrack < 1e-4
            and err_iqft_qrack < 1e-4
        )
        results["pyqrack_check"] = pq_res

    all_ok = bool(
        all(v["passed"] for v in results["numpy_matrix_tests"].values())
        and all(v["passed"] for v in results["asymmetric_tests"].values())
        and (results["pyqrack_check"]["passed"] if use_pyqrack else True)
    )
    results["all_passed"] = all_ok
    return results


# ---------------------------------------------------------------------------
# ACE Backend & Patch-Engine (Cell 3 & Cell 6)
# ---------------------------------------------------------------------------


@dataclass
class AQFTAceEngine:
    """Wrapper around ``QrackAceBackend`` for block-wise AQFT on patched registers."""

    n: int
    b: int
    is_gpu: Optional[bool] = None
    sdrp: Optional[float] = None
    is_error_detection: bool = False
    use_crossbars: bool = False
    enforce_paging_guard: bool = True
    virtual_pi: bool = True
    backend: Any = field(init=False)
    blocks: List[List[int]] = field(init=False)
    in_phys: List[int] = field(init=False)
    out_phys: List[int] = field(init=False)
    seam_qubits: List[int] = field(init=False)
    rss_before_mb: float = field(init=False)
    rss_after_init_mb: float = field(init=False)
    gate_counts: Dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.rss_before_mb = _get_rss_mb()
        if self.virtual_pi:
            self.blocks, self.in_phys, self.out_phys = ace_aligned_blocks(self.n, self.b)
        else:
            self.blocks = partition_blocks(self.n, self.b)
            self.in_phys = list(range(self.n))
            self.out_phys = list(range(self.n))
        self.backend = make_qrack_ace(
            qubit_count=self.n,
            block_width=self.b,
            is_gpu=self.is_gpu,
            is_torus=False,
            is_1d_chain=True,
            is_error_detection=self.is_error_detection,
            is_boundary_repetition_code=False,
            use_crossbars=self.use_crossbars,
            sdrp=self.sdrp,
            enforce_paging_guard=self.enforce_paging_guard,
        )
        self.seam_qubits = [
            q for q in range(self.n) if len(self.backend._unpack(q)) > 1
        ]
        self.rss_after_init_mb = _get_rss_mb()

    def clone(self) -> "AQFTAceEngine":
        """Safely clone the underlying ``QrackAceBackend`` instance."""
        obj = AQFTAceEngine.__new__(AQFTAceEngine)
        obj.n = self.n
        obj.b = self.b
        obj.is_gpu = self.is_gpu
        obj.sdrp = self.sdrp
        obj.is_error_detection = self.is_error_detection
        obj.use_crossbars = self.use_crossbars
        obj.enforce_paging_guard = self.enforce_paging_guard
        obj.virtual_pi = self.virtual_pi
        obj.blocks = [list(blk) for blk in self.blocks]
        obj.in_phys = list(self.in_phys)
        obj.out_phys = list(self.out_phys)
        obj.seam_qubits = list(self.seam_qubits)
        obj.rss_before_mb = _get_rss_mb()
        obj.backend = self.backend.clone()
        obj.rss_after_init_mb = _get_rss_mb()
        obj.gate_counts = dict(self.gate_counts)
        return obj

    def out_ket(self) -> Any:
        """Guard preventing exponential statevector extraction on ACE or wide registers."""
        raise ValueError(
            "out_ket() is forbidden on QrackAceBackend / wide registers. "
            "Use measure_shots(), prob(), or QrackSimulator with n <= 18."
        )

    def in_ket(self, _ket: Any) -> Any:
        """Guard preventing exponential statevector injection on ACE registers."""
        raise ValueError(
            "in_ket() is forbidden on QrackAceBackend / wide registers."
        )

    def prepare_basis_state(self, x: int) -> None:
        for q in range(self.n):
            if (int(x) >> q) & 1:
                self.backend.x(self.in_phys[q])

    def prepare_periodic_dyadic(self, period_power: int) -> int:
        """Prepare uniform superposition over multiples of ``r = 2**period_power``.

        On an ``n``-qubit register this is simply ``H`` on logical qubits
        ``[period_power, ..., n - 1]`` (zero entanglement, exact at any ``n``).
        The exact QFT maps this to a uniform superposition over multiples of
        ``2**(n - period_power)`` (``r`` frequency peaks).
        """
        if not (0 <= period_power < self.n):
            raise ValueError(f"period_power must be in [0, {self.n - 1}]")
        for q in range(period_power, self.n):
            self.backend.h(self.in_phys[q])
        return 1 << period_power

    def run_block_aqft(
        self,
        mode: str = "overlapping_pairs",
        with_block_reversal: Optional[bool] = None,
        strict_clifford_rz: bool = False,
    ) -> Dict[str, int]:
        if with_block_reversal is None:
            with_block_reversal = not self.virtual_pi
        counts: Dict[str, int] = {}
        apply_block_aqft_on_blocks(
            self.backend,
            self.blocks,
            mode=mode,
            with_block_reversal=with_block_reversal,
            strict_clifford_rz=strict_clifford_rz,
            gate_counts=counts,
        )
        self.gate_counts = counts
        return counts

    def measure_per_qubit_phase_errors(self, x: int) -> Dict[str, Any]:
        """Measure per-qubit phase error on product output ``F_{2^n}|x>`` using ``clone()``.

        Works at any register width ``n`` without materializing ``2**n`` amplitudes.
        For each logical output qubit ``k``, applies ``R_Z(-phi_k)`` and ``H`` on
        ``out_phys[k]`` of a clone; on the ideal state, ``prob(out_phys[k]) == 0``.
        """
        ideal_phases = exact_qft_basis_phases(self.n, x)
        cl = self.clone()
        pz = _pauli_z_enum(cl.backend)
        errors = []
        for k in range(self.n):
            phys = cl.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                cl.backend.r(pz, -ideal_phases[k], phys)
            cl.backend.h(phys)
            p1 = float(cl.backend.prob(phys))
            errors.append(p1)
        return {
            "per_qubit_p_err": errors,
            "mean_p_err": float(np.mean(errors)),
            "max_p_err": float(np.max(errors)),
            "seam_qubits": self.seam_qubits,
        }

    def analytical_uncompute_and_verify(
        self,
        x: int,
        shots: int = 4096,
    ) -> Dict[str, Any]:
        """Uncompute analytical product state ``F_{2^n}|x>`` back to ``|0^n>``.

        Applies local ``R_Z(-2*pi*x / 2^{n-k})`` and ``H`` on every logical output
        qubit ``out_phys[k]``, then measures per-qubit error probability via
        ``prob(out_phys[k])`` and global ``|0^n>`` return probability via
        ``measure_shots(out_phys, shots)``.
        """
        ideal_phases = exact_qft_basis_phases(self.n, x)
        pz = _pauli_z_enum(self.backend)
        for k in range(self.n):
            phys = self.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                self.backend.r(pz, -ideal_phases[k], phys)
            self.backend.h(phys)
        per_qubit_err = [float(self.backend.prob(self.out_phys[k])) for k in range(self.n)]
        # PyQrack measure_shots returns Python ints of arbitrary precision
        samples = self.backend.measure_shots(self.out_phys, int(shots))
        p0_shots = sum(1 for s in samples if s == 0) / float(len(samples))
        seam_set = set(self.seam_qubits)
        seam_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] in seam_set]
        bulk_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] not in seam_set]
        return {
            "x": int(x),
            "shots": int(shots),
            "global_p0_shots": p0_shots,
            "per_qubit_p_err": per_qubit_err,
            "mean_p_err": float(np.mean(per_qubit_err)),
            "max_p_err": float(np.max(per_qubit_err)),
            "mean_seam_err": float(np.mean(seam_errs)) if seam_errs else 0.0,
            "mean_bulk_err": float(np.mean(bulk_errs)) if bulk_errs else 0.0,
        }

    def periodic_peak_verify(
        self,
        period_power: int,
        shots: int = 2048,
    ) -> Dict[str, Any]:
        """Measure sparse peak hit rate and sparse XEB score for periodic input ``r=2^k``.

        Ideal QFT of ``M^{-1/2} sum_m |m * r>`` has exact uniform support on
        multiples of ``step = 2**(n - period_power)`` (``r`` peaks).
        """
        r = 1 << period_power
        shift = self.n - period_power
        step = 1 << shift
        mask = step - 1
        samples = self.backend.measure_shots(self.out_phys, int(shots))
        hits = sum(1 for s in samples if (s & mask) == 0)
        peak_overlap = hits / float(len(samples))
        # Sparse linear XEB: ideal prob is 1/r on peaks and 0 elsewhere
        # E[2^n * p_ideal(s)] - 1 = (2^n / r) * peak_overlap - 1
        # Normalized by ideal ceiling (2^n / r - 1) without overflowing float for n >= 1024
        inv_ratio = math.ldexp(1.0, -shift)
        xeb_norm = (peak_overlap - inv_ratio) / max(1.0 - inv_ratio, 1e-16)
        return {
            "period_r": r,
            "peak_step": step,
            "shots": int(shots),
            "peak_overlap": peak_overlap,
            "xeb_normalized": float(xeb_norm),
        }


# ---------------------------------------------------------------------------
# Ghost Loom Multi-Tile Engine (alternative to QrackAceBackend)
# ---------------------------------------------------------------------------


@dataclass
class AQFTGhostLoomEngine:
    """Multi-tile Ghost Loom / Mean-Field / Cut engine for block-wise AQFT.

    Partitions the ``n``-qubit register across ``L = ceil(n / b)`` exact
    ``QrackSimulator`` tiles (``is_tensor_network=False``), optionally
    expanding each tile with a weight-ranked ``ghost`` halo of neighboring
    qubits up to ``ghost_max_width``:
      - ``"ghost"``: exact 2-qubit gates on shared tiles + mean-field fallback
        at the halo frontier with drift tracking.
      - ``"mean"`` : no ghost qubits (``w = b``); mean-field Z/X rotations across seams.
      - ``"cut"``  : no ghost qubits; cross-seam 2-qubit gates dropped entirely.
    """

    n: int
    b: int
    loom_mode: str = "ghost"
    ghost_hops: int = 1
    ghost_max_width: Optional[int] = None
    is_gpu: Optional[bool] = None
    enforce_paging_guard: bool = True
    virtual_pi: bool = True
    extra_coupling_edges: Sequence[Tuple[int, int, float]] = ()
    blocks: List[List[int]] = field(init=False)
    in_phys: List[int] = field(init=False)
    out_phys: List[int] = field(init=False)
    L: int = field(init=False)
    chip_of: List[int] = field(init=False)
    local_of: List[int] = field(init=False)
    chip_members: List[List[int]] = field(init=False)
    chip_widths: List[int] = field(init=False)
    ghost_of: Dict[int, List[Tuple[int, int]]] = field(init=False)
    widest_tile: int = field(init=False)
    total_ghosts: int = field(init=False)
    seam_qubits: List[int] = field(init=False)
    sims: List[Any] = field(init=False)
    rss_before_mb: float = field(init=False)
    rss_after_init_mb: float = field(init=False)
    cross_cp: int = field(default=0, init=False)
    ghosted_cp: int = field(default=0, init=False)
    meanfield_cp: int = field(default=0, init=False)
    drifts: List[float] = field(default_factory=list, init=False)
    gate_counts: Dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.loom_mode not in ("ghost", "mean", "cut"):
            raise ValueError(
                f"loom_mode must be 'ghost', 'mean', or 'cut'; got {self.loom_mode!r}"
            )
        self.rss_before_mb = _get_rss_mb()
        max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
        if self.ghost_max_width is None:
            if self.loom_mode == "ghost":
                self.ghost_max_width = min(2 * self.b, max_paging_qb)
            else:
                self.ghost_max_width = self.b
        else:
            self.ghost_max_width = int(self.ghost_max_width)
        if self.enforce_paging_guard and self.ghost_max_width > max_paging_qb:
            raise ValueError(
                f"ghost_max_width={self.ghost_max_width} exceeds "
                f"QRACK_MAX_PAGING_QB={max_paging_qb}."
            )
        if self.ghost_max_width < self.b:
            self.ghost_max_width = self.b

        if self.virtual_pi:
            self.blocks, self.in_phys, self.out_phys = ace_aligned_blocks(self.n, self.b)
        else:
            self.blocks = partition_blocks(self.n, self.b)
            self.in_phys = list(range(self.n))
            self.out_phys = list(range(self.n))
        self.L = len(self.blocks)

        self.chip_of = [0] * self.n
        self.local_of = [0] * self.n
        self.chip_members = [list(blk) for blk in self.blocks]
        for c, blk in enumerate(self.blocks):
            for idx, q in enumerate(blk):
                self.chip_of[q] = c
                self.local_of[q] = idx

        # Build Eq. (7) adjacent-block coupling weight graph + any extra edges
        adj_w: List[Dict[int, float]] = [{} for _ in range(self.n)]
        for i in range(self.L - 1):
            bi, bn = self.blocks[i], self.blocks[i + 1]
            tot = len(bi) + len(bn)
            for p, qp in enumerate(bi):
                for r, qr in enumerate(bn):
                    ep = tot - (p + r)
                    if ep > 0:
                        w = 2.0 * math.pi / float(1 << ep)
                        adj_w[qp][qr] = adj_w[qp].get(qr, 0.0) + w
                        adj_w[qr][qp] = adj_w[qr].get(qp, 0.0) + w
        for u, v, w in self.extra_coupling_edges:
            ui, vi, wf = int(u), int(v), float(w)
            if ui != vi:
                adj_w[ui][vi] = adj_w[ui].get(vi, 0.0) + wf
                adj_w[vi][ui] = adj_w[vi].get(ui, 0.0) + wf

        # Assign ghost halo per tile sorted by descending coupling weight
        self.chip_widths = [len(m) for m in self.chip_members]
        self.ghost_of = {}
        if self.loom_mode == "ghost" and int(self.ghost_hops) >= 1:
            for c in range(self.L):
                held = set(self.chip_members[c])
                for _hop in range(int(self.ghost_hops)):
                    scores: Dict[int, float] = {}
                    for q in held:
                        for nb, w in adj_w[q].items():
                            if nb not in held:
                                scores[nb] = scores.get(nb, 0.0) + w
                    for nb, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])):
                        if self.chip_widths[c] >= self.ghost_max_width:
                            break
                        self.ghost_of.setdefault(nb, []).append((c, self.chip_widths[c]))
                        self.chip_widths[c] += 1
                        held.add(nb)

        self.widest_tile = max(self.chip_widths) if self.chip_widths else 0
        self.total_ghosts = sum(
            w - len(m) for w, m in zip(self.chip_widths, self.chip_members)
        )
        # Boundary qubits that touch another tile (either via ghost replica or cross-tile edge)
        seam_set = set(self.ghost_of.keys())
        for i in range(self.L - 1):
            seam_set.add(self.blocks[i][-1])
            seam_set.add(self.blocks[i + 1][0])
        self.seam_qubits = sorted(seam_set)

        self.sims = [
            make_qrack_simulator(
                qubit_count=w,
                is_gpu=self.is_gpu,
                is_tensor_network=False,
            )
            for w in self.chip_widths
        ]
        self.rss_after_init_mb = _get_rss_mb()

    def clone(self) -> "AQFTGhostLoomEngine":
        """Safely clone every tile ``QrackSimulator`` via ``clone_sid``."""
        obj = AQFTGhostLoomEngine.__new__(AQFTGhostLoomEngine)
        obj.n = self.n
        obj.b = self.b
        obj.loom_mode = self.loom_mode
        obj.ghost_hops = self.ghost_hops
        obj.ghost_max_width = self.ghost_max_width
        obj.is_gpu = self.is_gpu
        obj.enforce_paging_guard = self.enforce_paging_guard
        obj.virtual_pi = self.virtual_pi
        obj.extra_coupling_edges = tuple(self.extra_coupling_edges)
        obj.blocks = [list(blk) for blk in self.blocks]
        obj.in_phys = list(self.in_phys)
        obj.out_phys = list(self.out_phys)
        obj.L = self.L
        obj.chip_of = list(self.chip_of)
        obj.local_of = list(self.local_of)
        obj.chip_members = [list(m) for m in self.chip_members]
        obj.chip_widths = list(self.chip_widths)
        obj.ghost_of = {k: list(v) for k, v in self.ghost_of.items()}
        obj.widest_tile = self.widest_tile
        obj.total_ghosts = self.total_ghosts
        obj.seam_qubits = list(self.seam_qubits)
        obj.rss_before_mb = _get_rss_mb()
        obj.sims = [clone_qrack_simulator(s) for s in self.sims]
        obj.rss_after_init_mb = _get_rss_mb()
        obj.cross_cp = self.cross_cp
        obj.ghosted_cp = self.ghosted_cp
        obj.meanfield_cp = self.meanfield_cp
        obj.drifts = list(self.drifts)
        obj.gate_counts = dict(self.gate_counts)
        return obj

    def out_ket(self) -> Any:
        """Guard preventing exponential statevector extraction on tiled registers."""
        raise ValueError(
            "out_ket() is forbidden on AQFTGhostLoomEngine. "
            "Use measure_shots_global(), prob(), or QrackSimulator with n <= 18."
        )

    def in_ket(self, _ket: Any) -> Any:
        """Guard preventing exponential statevector injection on tiled registers."""
        raise ValueError("in_ket() is forbidden on AQFTGhostLoomEngine.")

    def _reps(self, q: int) -> List[Tuple[int, int]]:
        return [(self.chip_of[q], self.local_of[q])] + self.ghost_of.get(q, [])

    def _apply_1q(self, fn_name: str, q: int, *args: Any) -> None:
        for c, lq in self._reps(q):
            getattr(self.sims[c], fn_name)(lq, *args)

    def _apply_rz(self, q: int, theta: float) -> None:
        for c, lq in self._reps(q):
            _apply_rz_exact(self.sims[c], lq, theta, gate_counts=self.gate_counts)

    def _apply_cp(self, u: int, v: int, theta: float) -> None:
        cu, cv = self.chip_of[u], self.chip_of[v]
        is_cross = cu != cv
        if is_cross:
            self.cross_cp += 1
            if self.loom_mode == "cut":
                return
        ra = dict(self._reps(u))
        rb = dict(self._reps(v))
        p_u: Optional[float] = None
        p_v: Optional[float] = None
        for c in sorted(set(ra) | set(rb)):
            if c in ra and c in rb:
                if is_cross:
                    self.ghosted_cp += 1
                apply_cp(self.sims[c], ra[c], rb[c], theta, gate_counts=self.gate_counts)
            elif c in ra:
                if p_v is None:
                    p_v = float(self.sims[cv].prob(self.local_of[v]))
                    for gc, glq in self.ghost_of.get(v, ()):
                        self.drifts.append(abs(float(self.sims[gc].prob(glq)) - p_v))
                self.meanfield_cp += 1
                if abs(p_v * theta) > 1e-12:
                    _apply_rz_exact(self.sims[c], ra[c], p_v * theta, gate_counts=self.gate_counts)
            else:
                if p_u is None:
                    p_u = float(self.sims[cu].prob(self.local_of[u]))
                    for gc, glq in self.ghost_of.get(u, ()):
                        self.drifts.append(abs(float(self.sims[gc].prob(glq)) - p_u))
                self.meanfield_cp += 1
                if abs(p_u * theta) > 1e-12:
                    _apply_rz_exact(self.sims[c], rb[c], p_u * theta, gate_counts=self.gate_counts)

    def _apply_mcx(self, u: int, v: int) -> None:
        cu, cv = self.chip_of[u], self.chip_of[v]
        if cu != cv and self.loom_mode == "cut":
            return
        ra = dict(self._reps(u))
        rb = dict(self._reps(v))
        p_u: Optional[float] = None
        for c in sorted(set(ra) | set(rb)):
            if c in ra and c in rb:
                self.sims[c].mcx([ra[c]], rb[c])
                self.gate_counts["cnot"] = self.gate_counts.get("cnot", 0) + 1
            elif c in rb:
                if p_u is None:
                    p_u = float(self.sims[cu].prob(self.local_of[u]))
                    for gc, glq in self.ghost_of.get(u, ()):
                        self.drifts.append(abs(float(self.sims[gc].prob(glq)) - p_u))
                if p_u > 1e-12:
                    pq = import_pyqrack()
                    self.sims[c].r(pq.Pauli.PauliX, p_u * math.pi, rb[c])

    def _apply_swap(self, u: int, v: int) -> None:
        if u == v:
            return
        ra = dict(self._reps(u))
        rb = dict(self._reps(v))
        for c in sorted(set(ra) & set(rb)):
            self.sims[c].swap(ra[c], rb[c])
            self.gate_counts["swap"] = self.gate_counts.get("swap", 0) + 1

    def _apply_qft_block(self, qubits: Sequence[int], inverse: bool = False) -> None:
        qs = [int(q) for q in qubits]
        s = len(qs)
        sign = -1.0 if inverse else 1.0
        if not inverse:
            for j in range(s - 1, -1, -1):
                self._apply_1q("h", qs[j])
                self.gate_counts["h"] = self.gate_counts.get("h", 0) + 1
                for m in range(j - 1, -1, -1):
                    theta = sign * 2.0 * math.pi / float(1 << (j - m + 1))
                    self._apply_cp(qs[m], qs[j], theta)
            for k in range(s // 2):
                self._apply_swap(qs[k], qs[s - 1 - k])
        else:
            for k in range(s // 2):
                self._apply_swap(qs[k], qs[s - 1 - k])
            for j in range(s):
                for m in range(j):
                    theta = sign * 2.0 * math.pi / float(1 << (j - m + 1))
                    self._apply_cp(qs[m], qs[j], theta)
                self._apply_1q("h", qs[j])
                self.gate_counts["h"] = self.gate_counts.get("h", 0) + 1

    def _apply_permutation(self, src_order: Sequence[int], dst_order: Sequence[int]) -> None:
        phys_to_label = {int(q): k for k, q in enumerate(src_order)}
        label_to_phys = {k: int(q) for k, q in enumerate(src_order)}
        for k, target_phys in enumerate(dst_order):
            target_phys = int(target_phys)
            cur_phys = label_to_phys[k]
            if cur_phys == target_phys:
                continue
            other_label = phys_to_label[target_phys]
            self._apply_swap(cur_phys, target_phys)
            phys_to_label[target_phys] = k
            phys_to_label[cur_phys] = other_label
            label_to_phys[k] = target_phys
            label_to_phys[other_label] = cur_phys

    def prepare_basis_state(self, x: int) -> None:
        for q in range(self.n):
            if (int(x) >> q) & 1:
                self._apply_1q("x", self.in_phys[q])

    def prepare_periodic_dyadic(self, period_power: int) -> int:
        if not (0 <= period_power < self.n):
            raise ValueError(f"period_power must be in [0, {self.n - 1}]")
        for q in range(period_power, self.n):
            self._apply_1q("h", self.in_phys[q])
        return 1 << period_power

    def prepare_seam_bell_pairs(self, logical_pairs: Sequence[Tuple[int, int]]) -> None:
        for a, c in logical_pairs:
            pa, pc = self.in_phys[int(a)], self.in_phys[int(c)]
            self._apply_1q("h", pa)
            self._apply_mcx(pa, pc)

    def run_block_aqft(
        self,
        mode: str = "direct_couplings",
        with_block_reversal: Optional[bool] = None,
        strict_clifford_rz: bool = False,
    ) -> Dict[str, int]:
        del strict_clifford_rz  # Ghost Loom uses native swap on shared tiles
        if with_block_reversal is None:
            with_block_reversal = not self.virtual_pi
        self.gate_counts = {}
        self.cross_cp = 0
        self.ghosted_cp = 0
        self.meanfield_cp = 0
        self.drifts = []

        if self.L == 1:
            self._apply_qft_block(self.blocks[0], inverse=False)
            return dict(self.gate_counts)

        if mode == "direct_couplings":
            for i in range(self.L):
                self._apply_qft_block(self.blocks[i], inverse=False)
                if i < self.L - 1:
                    bi, bn = self.blocks[i], self.blocks[i + 1]
                    tot = len(bi) + len(bn)
                    for p, qp in enumerate(bi):
                        for r, qr in enumerate(bn):
                            ep = tot - (p + r)
                            if ep > 0:
                                self._apply_cp(qp, qr, 2.0 * math.pi / float(1 << ep))
        elif mode == "overlapping_pairs":
            for i in range(self.L - 1):
                if i > 0:
                    self._apply_qft_block(self.blocks[i], inverse=True)
                pair_qubits = self.blocks[i + 1] + self.blocks[i]
                self._apply_qft_block(pair_qubits, inverse=False)
                self._apply_permutation(pair_qubits, self.blocks[i] + self.blocks[i + 1])
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        if with_block_reversal:
            src_order = [q for blk in self.blocks for q in blk]
            self._apply_permutation(src_order, sorted(src_order))
        return dict(self.gate_counts)

    def prob(self, q: int) -> float:
        qi = int(q)
        return float(self.sims[self.chip_of[qi]].prob(self.local_of[qi]))

    def measure_shots_global(self, qubits: Sequence[int], shots: int) -> List[int]:
        """Sample each tile's home qubits once and stitch into global integers."""
        q_list = [int(q) for q in qubits]
        n_shots = int(shots)
        per_tile_reqs: Dict[int, List[Tuple[int, int]]] = {}
        for out_pos, q in enumerate(q_list):
            c = self.chip_of[q]
            per_tile_reqs.setdefault(c, []).append((out_pos, self.local_of[q]))

        out = [0] * n_shots
        for c, reqs in per_tile_reqs.items():
            local_qs = [lq for _, lq in reqs]
            tile_samples = self.sims[c].measure_shots(local_qs, n_shots)
            for s_idx, val in enumerate(tile_samples):
                v = int(val)
                if v == 0:
                    continue
                acc = out[s_idx]
                for local_bit, (out_pos, _) in enumerate(reqs):
                    if (v >> local_bit) & 1:
                        acc |= 1 << out_pos
                out[s_idx] = acc
        return out

    def ghost_telemetry(self) -> Dict[str, Any]:
        cov = (
            1.0
            if self.cross_cp == 0
            else self.ghosted_cp / float(max(1, self.ghosted_cp + self.meanfield_cp))
        )
        return {
            "loom_mode": self.loom_mode,
            "ghost_hops": int(self.ghost_hops) if self.loom_mode == "ghost" else 0,
            "ghost_max_width": int(self.ghost_max_width or 0),
            "widest_tile": int(self.widest_tile),
            "total_ghosts": int(self.total_ghosts),
            "chip_widths": [int(w) for w in self.chip_widths],
            "cross_cp": int(self.cross_cp),
            "ghosted_cp": int(self.ghosted_cp),
            "meanfield_cp": int(self.meanfield_cp),
            "ghost_coverage": round(float(cov), 4),
            "mean_ghost_drift": float(np.mean(self.drifts)) if self.drifts else 0.0,
        }

    def measure_per_qubit_phase_errors(self, x: int) -> Dict[str, Any]:
        ideal_phases = exact_qft_basis_phases(self.n, x)
        cl = self.clone()
        for k in range(self.n):
            phys = cl.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                cl._apply_rz(phys, -ideal_phases[k])
            cl._apply_1q("h", phys)
        errors = [cl.prob(cl.out_phys[k]) for k in range(self.n)]
        return {
            "per_qubit_p_err": errors,
            "mean_p_err": float(np.mean(errors)),
            "max_p_err": float(np.max(errors)),
            "seam_qubits": self.seam_qubits,
            **self.ghost_telemetry(),
        }

    def analytical_uncompute_and_verify(
        self,
        x: int,
        shots: int = 4096,
    ) -> Dict[str, Any]:
        ideal_phases = exact_qft_basis_phases(self.n, x)
        for k in range(self.n):
            phys = self.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                self._apply_rz(phys, -ideal_phases[k])
            self._apply_1q("h", phys)
        per_qubit_err = [self.prob(self.out_phys[k]) for k in range(self.n)]
        samples = self.measure_shots_global(self.out_phys, int(shots))
        p0_shots = sum(1 for s in samples if s == 0) / float(len(samples))
        seam_set = set(self.seam_qubits)
        seam_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] in seam_set]
        bulk_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] not in seam_set]
        return {
            "x": int(x),
            "shots": int(shots),
            "global_p0_shots": p0_shots,
            "per_qubit_p_err": per_qubit_err,
            "mean_p_err": float(np.mean(per_qubit_err)),
            "max_p_err": float(np.max(per_qubit_err)),
            "mean_seam_err": float(np.mean(seam_errs)) if seam_errs else 0.0,
            "mean_bulk_err": float(np.mean(bulk_errs)) if bulk_errs else 0.0,
            **self.ghost_telemetry(),
        }

    def periodic_peak_verify(
        self,
        period_power: int,
        shots: int = 2048,
    ) -> Dict[str, Any]:
        r = 1 << period_power
        shift = self.n - period_power
        step = 1 << shift
        mask = step - 1
        samples = self.measure_shots_global(self.out_phys, int(shots))
        hits = sum(1 for s in samples if (s & mask) == 0)
        peak_overlap = hits / float(len(samples))
        inv_ratio = math.ldexp(1.0, -shift)
        xeb_norm = (peak_overlap - inv_ratio) / max(1.0 - inv_ratio, 1e-16)
        return {
            "period_r": r,
            "peak_step": step,
            "shots": int(shots),
            "peak_overlap": peak_overlap,
            "xeb_normalized": float(xeb_norm),
            **self.ghost_telemetry(),
        }


# ---------------------------------------------------------------------------
# QrackBridge Patch-and-Bond Engine (3rd benchmark backend)
# ---------------------------------------------------------------------------


@dataclass
class AQFTBridgeEngine:
    """Wrapper around PyQrack's native ``QrackBridge`` for block-wise AQFT.

    Partitions the ``n``-qubit register across ``L = ceil(n / b)`` exact
    ``QrackBridge`` patches (``is_tensor_network=False``, ``wrap=False``) linked
    by teleported bond qubits capped at ``max_bonds``, applying controlled-phase
    gates via native 1-bond ``mcmtrx``.
    """

    n: int
    b: int
    max_bonds: int = 4
    truncation: str = "greedy"
    is_gpu: Optional[bool] = None
    enforce_paging_guard: bool = True
    virtual_pi: bool = True
    seed: Optional[int] = None
    blocks: List[List[int]] = field(init=False)
    in_phys: List[int] = field(init=False)
    out_phys: List[int] = field(init=False)
    L: int = field(init=False)
    patch_widths: List[int] = field(init=False)
    seam_qubits: List[int] = field(init=False)
    backend: Any = field(init=False)
    rss_before_mb: float = field(init=False)
    rss_after_init_mb: float = field(init=False)
    gate_counts: Dict[str, int] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.rss_before_mb = _get_rss_mb()
        if self.virtual_pi:
            self.blocks, self.in_phys, self.out_phys = ace_aligned_blocks(self.n, self.b)
        else:
            self.blocks = partition_blocks(self.n, self.b)
            self.in_phys = list(range(self.n))
            self.out_phys = list(range(self.n))
        self.L = len(self.blocks)

        max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
        worst_patch_qb = (
            self.n
            if self.L == 1
            else math.ceil(self.n / self.L) + (int(self.max_bonds) if self.L == 2 else 2 * int(self.max_bonds))
        )
        if self.enforce_paging_guard and worst_patch_qb > max_paging_qb:
            raise ValueError(
                f"QrackBridge worst_patch_qb={worst_patch_qb} exceeds "
                f"QRACK_MAX_PAGING_QB={max_paging_qb}."
            )

        pq = import_pyqrack()
        bridge_cls = getattr(pq, "QrackBridge", None)
        if bridge_cls is None:
            raise RuntimeError("Installed pyqrack does not expose QrackBridge.")
        use_gpu = (
            (os.environ.get("AQFT_USE_CPU", "0") != "1")
            if self.is_gpu is None
            else bool(self.is_gpu)
        )
        kw = {
            "qubit_count": int(self.n),
            "max_bonds": int(self.max_bonds),
            "truncation": self.truncation,
            "patches": int(self.L),
            "wrap": False,
            "seed": self.seed,
            "is_tensor_network": False,
            "is_gpu": use_gpu,
        }
        filtered = {
            k: v
            for k, v in _filter_kwargs_for_callable(bridge_cls.__init__, kw).items()
            if k != "qubit_count"
        }
        self.backend = bridge_cls(int(self.n), **filtered)

        part = getattr(self.backend, "part", None)
        if part is not None:
            self.patch_widths = [len(p) for p in part]
        else:
            self.patch_widths = [math.ceil(self.n / self.L)] * self.L

        patch_of = getattr(self.backend, "patch_of", None)
        if callable(patch_of):
            p_ids = [int(patch_of(q)) for q in range(self.n)]
            seams: List[int] = []
            for q in range(self.n):
                if (q > 0 and p_ids[q] != p_ids[q - 1]) or (q + 1 < self.n and p_ids[q] != p_ids[q + 1]):
                    seams.append(q)
            self.seam_qubits = seams
        else:
            self.seam_qubits = []
        self.rss_after_init_mb = _get_rss_mb()

    def clone(self) -> "AQFTBridgeEngine":
        obj = AQFTBridgeEngine.__new__(AQFTBridgeEngine)
        obj.n = self.n
        obj.b = self.b
        obj.max_bonds = self.max_bonds
        obj.truncation = self.truncation
        obj.is_gpu = self.is_gpu
        obj.enforce_paging_guard = self.enforce_paging_guard
        obj.virtual_pi = self.virtual_pi
        obj.seed = self.seed
        obj.blocks = [list(blk) for blk in self.blocks]
        obj.in_phys = list(self.in_phys)
        obj.out_phys = list(self.out_phys)
        obj.L = self.L
        obj.patch_widths = list(self.patch_widths)
        obj.seam_qubits = list(self.seam_qubits)
        obj.rss_before_mb = _get_rss_mb()
        obj.backend = self.backend.clone()
        obj.rss_after_init_mb = _get_rss_mb()
        obj.gate_counts = dict(self.gate_counts)
        return obj

    def out_ket(self) -> Any:
        raise ValueError(
            "out_ket() is forbidden on AQFTBridgeEngine / wide registers. "
            "Use measure_shots(), prob(), or QrackSimulator with n <= 18."
        )

    def in_ket(self, _ket: Any) -> Any:
        raise ValueError("in_ket() is forbidden on AQFTBridgeEngine registers.")

    def _bump(self, key: str, inc: int = 1) -> None:
        self.gate_counts[key] = self.gate_counts.get(key, 0) + inc

    def _apply_rz(self, q: int, theta: float) -> None:
        qi = int(q)
        th = float(theta)
        if abs(th) < 1e-12:
            return
        if hasattr(self.backend, "mtrx"):
            self.backend.mtrx([cmath.exp(-0.5j * th), 0.0, 0.0, cmath.exp(0.5j * th)], qi)
        else:
            self.backend.u(qi, 0.0, 0.0, th)

    def _apply_cp(self, ctrl: int, tgt: int, phi: float) -> None:
        ph = float(phi)
        if abs(ph) < 1e-12:
            return
        self.backend.mcmtrx([int(ctrl)], [1.0, 0.0, 0.0, cmath.exp(1j * ph)], int(tgt))
        self._bump("cp")

    def _apply_qft_block(self, qs: Sequence[int], inverse: bool = False) -> None:
        m = len(qs)
        if not inverse:
            for k in range(m - 1, -1, -1):
                self.backend.h(int(qs[k]))
                self._bump("h")
                for j in range(k - 1, -1, -1):
                    self._apply_cp(qs[j], qs[k], 2.0 * math.pi / float(1 << (k - j + 1)))
            for i in range(m // 2):
                self.backend.swap(int(qs[i]), int(qs[m - 1 - i]))
                self._bump("swap")
        else:
            for i in range(m // 2):
                self.backend.swap(int(qs[i]), int(qs[m - 1 - i]))
                self._bump("swap")
            for k in range(m):
                for j in range(k):
                    self._apply_cp(qs[j], qs[k], -2.0 * math.pi / float(1 << (k - j + 1)))
                self.backend.h(int(qs[k]))
                self._bump("h")

    def _apply_permutation(self, src: Sequence[int], dst: Sequence[int]) -> None:
        cur = [int(q) for q in src]
        target = [int(q) for q in dst]
        pos = {q: i for i, q in enumerate(cur)}
        for i in range(len(target)):
            want = target[i]
            j = pos[want]
            if i != j:
                qi, qj = cur[i], cur[j]
                self.backend.swap(qi, qj)
                self._bump("swap")
                cur[i], cur[j] = qj, qi
                pos[qj] = i
                pos[qi] = j

    def prepare_basis_state(self, x: int) -> None:
        for k in range(self.n):
            if (int(x) >> k) & 1:
                self.backend.x(int(self.in_phys[k]))

    def prepare_periodic_dyadic(self, period_power: int) -> None:
        if period_power < 0 or period_power >= self.n:
            raise ValueError(f"period_power must be in [0, {self.n - 1}].")
        for k in range(period_power, self.n):
            self.backend.h(int(self.in_phys[k]))

    def prepare_seam_bell_pairs(self, seam_pairs: Sequence[Tuple[int, int]]) -> None:
        for a, c in seam_pairs:
            qa, qc = int(self.in_phys[a]), int(self.in_phys[c])
            self.backend.h(qa)
            self.backend.mcx([qa], qc)

    def run_block_aqft(
        self,
        mode: str = "direct_couplings",
        with_block_reversal: Optional[bool] = None,
    ) -> Dict[str, int]:
        if with_block_reversal is None:
            with_block_reversal = not self.virtual_pi
        self.gate_counts = {}

        if self.L == 1:
            self._apply_qft_block(self.blocks[0], inverse=False)
            return dict(self.gate_counts)

        if mode == "direct_couplings":
            for i in range(self.L):
                self._apply_qft_block(self.blocks[i], inverse=False)
                if i < self.L - 1:
                    bi, bn = self.blocks[i], self.blocks[i + 1]
                    tot = len(bi) + len(bn)
                    for p, qp in enumerate(bi):
                        for r, qr in enumerate(bn):
                            ep = tot - (p + r)
                            if ep > 0:
                                self._apply_cp(qp, qr, 2.0 * math.pi / float(1 << ep))
        elif mode == "overlapping_pairs":
            for i in range(self.L - 1):
                if i > 0:
                    self._apply_qft_block(self.blocks[i], inverse=True)
                pair_qubits = self.blocks[i + 1] + self.blocks[i]
                self._apply_qft_block(pair_qubits, inverse=False)
                self._apply_permutation(pair_qubits, self.blocks[i] + self.blocks[i + 1])
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        if with_block_reversal:
            src_order = [q for blk in self.blocks for q in blk]
            self._apply_permutation(src_order, sorted(src_order))
        return dict(self.gate_counts)

    def prob(self, q: int) -> float:
        return float(self.backend.prob(int(q)))

    def bridge_telemetry(self) -> Dict[str, Any]:
        return {
            "max_bonds": int(self.max_bonds),
            "widest_tile": int(getattr(self.backend, "peak_patch_qubits", max(self.patch_widths))),
            "peak_bonds": int(getattr(self.backend, "peak_bonds", 0)),
            "truncations": int(getattr(self.backend, "truncations", 0)),
            "fidelity_estimate": float(getattr(self.backend, "fidelity_estimate", 1.0)),
            "patch_widths": [int(w) for w in self.patch_widths],
        }

    def measure_per_qubit_phase_errors(self, x: int) -> Dict[str, Any]:
        ideal_phases = exact_qft_basis_phases(self.n, x)
        cl = self.clone()
        for k in range(self.n):
            phys = cl.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                cl._apply_rz(phys, -ideal_phases[k])
            cl.backend.h(int(phys))
        errors = [cl.prob(cl.out_phys[k]) for k in range(self.n)]
        return {
            "per_qubit_p_err": errors,
            "mean_p_err": float(np.mean(errors)),
            "max_p_err": float(np.max(errors)),
            "seam_qubits": self.seam_qubits,
            **self.bridge_telemetry(),
        }

    def analytical_uncompute_and_verify(
        self,
        x: int,
        shots: int = 4096,
    ) -> Dict[str, Any]:
        ideal_phases = exact_qft_basis_phases(self.n, x)
        for k in range(self.n):
            phys = self.out_phys[k]
            if abs(ideal_phases[k]) > 1e-12:
                self._apply_rz(phys, -ideal_phases[k])
            self.backend.h(int(phys))
        per_qubit_err = [self.prob(self.out_phys[k]) for k in range(self.n)]
        samples = self.backend.measure_shots(self.out_phys, int(shots))
        p0_shots = sum(1 for s in samples if s == 0) / float(len(samples))
        seam_set = set(self.seam_qubits)
        seam_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] in seam_set]
        bulk_errs = [per_qubit_err[k] for k in range(self.n) if self.out_phys[k] not in seam_set]
        return {
            "x": int(x),
            "shots": int(shots),
            "global_p0_shots": p0_shots,
            "per_qubit_p_err": per_qubit_err,
            "mean_p_err": float(np.mean(per_qubit_err)),
            "max_p_err": float(np.max(per_qubit_err)),
            "mean_seam_err": float(np.mean(seam_errs)) if seam_errs else 0.0,
            "mean_bulk_err": float(np.mean(bulk_errs)) if bulk_errs else 0.0,
            **self.bridge_telemetry(),
        }

    def periodic_peak_verify(
        self,
        period_power: int,
        shots: int = 2048,
    ) -> Dict[str, Any]:
        r = 1 << period_power
        shift = self.n - period_power
        step = 1 << shift
        mask = step - 1
        samples = self.backend.measure_shots(self.out_phys, int(shots))
        hits = sum(1 for s in samples if (s & mask) == 0)
        peak_overlap = hits / float(len(samples))
        inv_ratio = math.ldexp(1.0, -shift)
        xeb_norm = (peak_overlap - inv_ratio) / max(1.0 - inv_ratio, 1e-16)
        return {
            "period_r": r,
            "peak_step": step,
            "shots": int(shots),
            "peak_overlap": peak_overlap,
            "xeb_normalized": float(xeb_norm),
            **self.bridge_telemetry(),
        }


# ---------------------------------------------------------------------------
# Adaptive Fourier-Choi State & Syndrome Extraction Prototype (Cell 4)
# ---------------------------------------------------------------------------


def _apply_draper_modular_add(
    sim: Any,
    src_qs: Sequence[int],
    dst_qs: Sequence[int],
    sign: float = 1.0,
) -> None:
    """In-place ancilla-free QFT-Draper modular addition/subtraction:
    ``|x>_src |y>_dst -> |x>_src |(y + sign*x) mod 2^p>_dst``.
    """
    p = len(dst_qs)
    if len(src_qs) != p:
        raise ValueError("src_qs and dst_qs must have equal width.")
    # Transform dst to Fourier basis (without reversal so dst[j] has weight 2^j -> phase 2*pi*y/2^{j+1})
    # For simplicity use standard reversal so dst[k] has phase 2*pi*y/2^{p-k}.
    apply_qft_block(sim, dst_qs, inverse=False, with_reversal=True)
    # Apply phase exp(sign * 2*pi*i * x * k / 2^p)
    for a, qa in enumerate(src_qs):
        for b, qb in enumerate(dst_qs):
            exp_pow = p - (a + b)
            if exp_pow <= 0:
                continue
            theta = sign * 2.0 * math.pi / float(1 << exp_pow)
            apply_cp(sim, int(qa), int(qb), theta)
    apply_qft_block(sim, dst_qs, inverse=True, with_reversal=True)


def _ideal_choi_state(p: int) -> np.ndarray:
    """Exact normalized Choi state ``|F_p>`` on ``2p`` qubits ``(R, S)``."""
    dim = 1 << p
    mat = exact_qft_matrix(p)  # mat[y, x] = <y|F|x>
    # Layout: R on high p qubits, S on low p qubits -> index = x*dim + y
    vec = mat.T.reshape(dim * dim) / math.sqrt(dim)
    return vec


def _prepare_choi_on_sim(
    sim: Any,
    r_qs: Sequence[int],
    s_qs: Sequence[int],
    max_distance: Optional[int] = None,
) -> None:
    """Prepare ``|F_{p,w}>`` by Bell pairs on ``(R, S)`` followed by (truncated) QFT on ``S``."""
    for qr, qs in zip(r_qs, s_qs):
        sim.h(int(qr))
        sim.mcx([int(qr)], int(qs))
    apply_qft_block(sim, s_qs, inverse=False, with_reversal=True, max_distance=max_distance)


def _choi_fidelity_from_mat(vec: np.ndarray, p: int) -> float:
    """Compute exact fidelity ``|<F_p | vec>|^2`` for a ``2p``-qubit Choi state."""
    ideal = _ideal_choi_state(p)
    return float(abs(np.vdot(ideal, vec)) ** 2)


def run_choi_syndrome_prototype(
    p: int = 5,
    w: int = 2,
    shots: int = 128,
    seed: int = 42,
    use_pyqrack: bool = False,
    is_gpu: bool = False,
) -> Dict[str, Any]:
    """Run the Cell 4 adaptive Fourier-Choi prototype ``|F~_{5,2}>`` + 1 syndrome round.

    Retains ``pi`` (Hadamard) and ``pi/2`` (``dist <= 2``) gates; omits
    ``pi/4, pi/8, pi/16``. Performs one syndrome-extraction round between data
    register ``(R_d, S_d)`` and check register ``(R_c, S_c)``:
      - ``+R_d`` onto ``R_c``
      - ``-S_c`` onto ``S_d``
      - Z-basis measurement of ``R_c`` -> ``r``
      - Inverse QFT ``F_{2^p}^dagger`` on ``S_c`` + Z-basis measurement -> ``t``
      - Syndrome ``s = (t - r) mod 2^p``.

    Computes exact syndrome distribution ``P(s)`` via fast matrix/tensor
    contraction (exact across all ``2^{2p}`` outcomes without needing 20-qubit
    dense simulation on CPU), plus an optional PyQrack ``QrackSimulator``
    shot-based verification with ``m()``.
    """
    dim = 1 << p
    # Build exact 10-qubit ideal |F_p> and imperfect |F~_{p,w}> matrices M[y, x]
    s_id = StatevectorRef(2 * p)
    _prepare_choi_on_sim(s_id, list(range(p, 2 * p)), list(range(p)), max_distance=None)
    # Remove any global phase differences by aligning to analytical _ideal_choi_state
    vec_id, _ = _align_global_phase(np.asarray(s_id.out_ket()), _ideal_choi_state(p))

    s_imp = StatevectorRef(2 * p)
    _prepare_choi_on_sim(s_imp, list(range(p, 2 * p)), list(range(p)), max_distance=w)
    vec_imp = np.asarray(s_imp.out_ket(), dtype=np.complex128)
    raw_fidelity = float(abs(np.vdot(vec_id, vec_imp)) ** 2)

    # Analytical Kraus-operator representation of one syndrome round on two Choi states:
    # Let D[y, x] = <x, y | psi_d> * sqrt(dim), C[y, x] = <x, y | psi_c> * sqrt(dim).
    # After (+R_d on R_c), (-S_c on S_d), Z-meas R_c -> r, F^dagger on S_c + Z-meas -> t:
    # Unnormalized post-measurement state on (R_d, S_d) has matrix entry:
    #   M_{r,t}[v, x_d] = (1/dim^(3/2)) * sum_{y_c} e^{-2*pi*i*t*y_c/dim}
    #                       * D[(v + y_c) mod dim, x_d]
    #                       * C[y_c, (r - x_d) mod dim]
    D = vec_imp.reshape(dim, dim).T * float(dim)  # D[y, x] with ||D||_F^2 == dim^2
    C = D.copy()
    F_ideal = exact_qft_matrix(p)  # F[y, x] = e^{+2*pi*i*x*y/dim}/sqrt(dim)

    def _round_stats(D_mat: np.ndarray, C_mat: np.ndarray) -> Dict[str, Any]:
        # Ideal control check via identical formula
        # Vectorize over all y_c with FFT along axis 0!
        # Let s = (t - r) mod dim. Evaluate for r = 0..dim-1, then average.
        syndrome_probs = np.zeros(dim, dtype=np.float64)
        post_fids = np.zeros(dim, dtype=np.float64)
        post_weights = np.zeros(dim, dtype=np.float64)
        # Also track optimal phase-shift feedforward correction per syndrome s
        corr_weighted_fid = 0.0
        for r in range(dim):
            # Build tensor T[y_c, v, x_d] = D[(v + y_c) % dim, x_d] * C[y_c, (r - x_d) % dim]
            x_idx = np.arange(dim)
            xr = (r - x_idx) % dim
            y_idx = np.arange(dim)[:, None]
            v_idx = np.arange(dim)[None, :]
            vy = (v_idx + y_idx) % dim  # (dim, dim)
            # D_shift[y_c, v, x_d] = D[vy[y_c, v], x_d]
            D_shift = D_mat[vy, :]  # (dim, dim, dim)
            C_shift = C_mat[:, xr]  # (dim, dim)
            T = D_shift * C_shift[:, None, :]  # (y_c, v, x_d)
            # Apply F_ideal^dagger along y_c -> index t
            # np.fft.fft gives sum_{y_c} e^{-2*pi*i*t*y_c/dim} T[y_c, v, x_d]
            M_all_t = np.fft.fft(T, axis=0) / (dim ** 1.5)  # (t, v, x_d)
            # Normalize: each (r, t) has probability ||M_{r,t}||_F^2 / dim
            for t in range(dim):
                Mt = M_all_t[t]
                prob_rt = float(np.sum(np.abs(Mt) ** 2)) / float(dim * dim)
                if prob_rt < 1e-18:
                    continue
                s = (t - r) % dim
                syndrome_probs[s] += prob_rt
                # Unnormalized fidelity with ideal F_ideal (||F_ideal||_F^2 = dim, ||Mt||_F^2 = prob_rt * dim^2)
                ov = np.sum(np.conj(F_ideal) * Mt)
                fid_rt = (float(abs(ov) ** 2) / float(dim ** 3)) / prob_rt
                post_fids[s] += prob_rt * fid_rt
                post_weights[s] += prob_rt
                # Best classical feedforward correction: shift S_d by (-s mod dim) or best shift
                best_f = fid_rt
                if s != 0:
                    for shift_y in range(dim):
                        ov_sh = np.sum(np.conj(F_ideal) * np.roll(Mt, -shift_y, axis=0))
                        f_sh = (float(abs(ov_sh) ** 2) / float(dim ** 3)) / prob_rt
                        if f_sh > best_f:
                            best_f = f_sh
                corr_weighted_fid += prob_rt * best_f

        mean_post_fid = np.divide(
            post_fids,
            post_weights,
            out=np.zeros_like(post_fids),
            where=post_weights > 1e-18,
        )
        return {
            "syndrome_probs": syndrome_probs,
            "s0_prob": float(syndrome_probs[0]),
            "s0_fidelity": float(mean_post_fid[0]),
            "avg_post_fidelity_no_ff": float(np.sum(post_fids)),
            "avg_fidelity_with_ff": float(corr_weighted_fid),
        }

    # 1. Control check on ideal |F_5> x |F_5>
    D_ideal = F_ideal * math.sqrt(dim)
    ideal_stats = _round_stats(D_ideal, D_ideal)

    # 2. Imperfect |F~_{5,2}> x |F~_{5,2}>
    imp_stats = _round_stats(D, C)

    out: Dict[str, Any] = {
        "p": p,
        "w": w,
        "retained_phases": ["pi", "pi/2"],
        "omitted_phases": ["pi/4", "pi/8", "pi/16"][: max(0, p - w)],
        "raw_fidelity": raw_fidelity,
        "ideal_control_s0_prob": ideal_stats["s0_prob"],
        "ideal_control_s0_fidelity": ideal_stats["s0_fidelity"],
        "imperfect_s0_prob": imp_stats["s0_prob"],
        "imperfect_s0_fidelity": imp_stats["s0_fidelity"],
        "fidelity_gain_s0_postselect": imp_stats["s0_fidelity"] - raw_fidelity,
        "avg_fidelity_after_1_round_no_ff": imp_stats["avg_post_fidelity_no_ff"],
        "avg_fidelity_after_1_round_with_ff": imp_stats["avg_fidelity_with_ff"],
        "fidelity_gain_with_ff": imp_stats["avg_fidelity_with_ff"] - raw_fidelity,
        "syndrome_probs": [float(v) for v in imp_stats["syndrome_probs"]],
    }

    # Optional PyQrack m() + classical feedforward verification on a 4p-qubit QrackSimulator
    # (uses p qubits per register -> for p=5 that is 20 qubits; run only when explicitly requested)
    if use_pyqrack:
        rng = np.random.default_rng(seed)
        r_d = list(range(p, 2 * p))
        s_d = list(range(0, p))
        r_c = list(range(3 * p, 4 * p))
        s_c = list(range(2 * p, 3 * p))
        s_counts: Dict[int, int] = {}
        n_shots = max(1, int(shots))
        for _ in range(n_shots):
            qsim = make_qrack_simulator(qubit_count=4 * p, is_gpu=is_gpu)
            _prepare_choi_on_sim(qsim, r_d, s_d, max_distance=w)
            _prepare_choi_on_sim(qsim, r_c, s_c, max_distance=w)
            _apply_draper_modular_add(qsim, r_d, r_c, sign=1.0)
            _apply_draper_modular_add(qsim, s_c, s_d, sign=-1.0)
            r_val = 0
            for k, qr in enumerate(r_c):
                if qsim.m(qr):
                    r_val |= 1 << k
            apply_qft_block(qsim, s_c, inverse=True, with_reversal=True)
            t_val = 0
            for k, qs in enumerate(s_c):
                if qsim.m(qs):
                    t_val |= 1 << k
            syndrome = (t_val - r_val) % dim
            s_counts[syndrome] = s_counts.get(syndrome, 0) + 1
            del rng
        out["pyqrack_shots"] = n_shots
        out["pyqrack_syndrome_counts"] = {str(k): v for k, v in sorted(s_counts.items())}
        out["pyqrack_s0_empirical"] = s_counts.get(0, 0) / float(n_shots)

    return out


# ---------------------------------------------------------------------------
# Exact Validation Suite (Cell 5: n in {8, 12, 16})
# ---------------------------------------------------------------------------


def run_exact_validation_suite(
    n_values: Sequence[int] = (8, 12),
    b_map: Optional[Dict[int, List[int]]] = None,
    seed: int = 42,
    use_pyqrack: bool = True,
    is_gpu: bool = False,
) -> Dict[str, Any]:
    """Run the 4 automated exact validation tests comparing dense, block-AQFT, and ACE."""
    if b_map is None:
        b_map = {n: [b for b in (2, 4, 6, 8) if b <= n] for n in n_values}
    rng = np.random.default_rng(seed)
    records: List[Dict[str, Any]] = []
    seam_phase_profiles: List[Dict[str, Any]] = []

    for n in n_values:
        if n > MAX_STATEVECTOR_NQ:
            raise ValueError(f"Exact validation requires n <= {MAX_STATEVECTOR_NQ}, got {n}.")
        # Build Haar-random state once per n
        haar = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
        haar /= np.linalg.norm(haar)

        # Reference exact QFT outputs on the 3 statevector test inputs
        ref_zero = exact_qft_state(n, 0)
        x_app_n = 1 << (n - 4)
        ref_app_n = exact_qft_state(n, x_app_n)

        # Exact Haar output via QrackSimulator (fast even at n=16) or StatevectorRef
        if use_pyqrack:
            q_ref = make_qrack_simulator(qubit_count=n, is_gpu=is_gpu, is_tensor_network=False)
            q_ref.in_ket(haar.tolist())
            gp_ref = [0.0]
            apply_exact_qft(q_ref, n, global_phase_acc=gp_ref)
            ref_haar = np.asarray(q_ref.out_ket(), dtype=np.complex128) * np.exp(1j * gp_ref[0])
        else:
            s_ref = StatevectorRef(n, haar)
            gp_ref = [0.0]
            apply_exact_qft(s_ref, n, global_phase_acc=gp_ref)
            ref_haar = np.asarray(s_ref.out_ket(), dtype=np.complex128) * np.exp(1j * gp_ref[0])

        x_probe = (1 << (n - 1)) | (1 << (n // 2)) | 1

        for b in b_map.get(n, [4]):
            L = math.ceil(n / b)
            bound = lemma_iii1_bound(n, b)
            tol = max(bound, 1e-4 if use_pyqrack else 1e-11)

            def _run_sv(init_ket: Optional[np.ndarray], init_x: Optional[int]) -> np.ndarray:
                if use_pyqrack:
                    sim = make_qrack_simulator(qubit_count=n, is_gpu=is_gpu, is_tensor_network=False)
                    if init_ket is not None:
                        sim.in_ket(init_ket.tolist())
                    elif init_x is not None:
                        _prepare_basis(sim, n, init_x)
                    gp = [0.0]
                    apply_block_aqft(sim, n, b, mode="overlapping_pairs", global_phase_acc=gp)
                    return np.asarray(sim.out_ket(), dtype=np.complex128) * np.exp(1j * gp[0])
                sim = StatevectorRef(n, init_ket)
                if init_ket is None and init_x is not None:
                    _prepare_basis(sim, n, init_x)
                gp = [0.0]
                apply_block_aqft(sim, n, b, mode="overlapping_pairs", global_phase_acc=gp)
                return np.asarray(sim.out_ket(), dtype=np.complex128) * np.exp(1j * gp[0])

            # Test 1: Appendix N |0^n> -> |+>^{\otimes n}
            out_zero = _run_sv(None, 0)
            _, err_zero = _align_global_phase(out_zero, ref_zero)

            # Test 2: Appendix N |2^{n-4}> (LSB phase e^{i*pi/8})
            out_app_n = _run_sv(None, x_app_n)
            _, err_app_n = _align_global_phase(out_app_n, ref_app_n)
            lsb_ratio = out_app_n[1] / out_app_n[0] if abs(out_app_n[0]) > 1e-12 else 0.0
            lsb_phase_err = abs(lsb_ratio - np.exp(1j * math.pi / 8.0))

            # Test 3: Haar-random state vs Lemma III.1 bound
            out_haar = _run_sv(haar, None)
            _, err_haar = _align_global_phase(out_haar, ref_haar)

            # Test 4: ACE per-qubit phase error (seam vs bulk) on basis input |x_probe>
            ace_mean_err = None
            ace_max_err = None
            ace_seam_err = None
            ace_bulk_err = None
            ace_seam_qubits: List[int] = []
            if use_pyqrack and 2 * b <= int(os.environ.get("QRACK_MAX_PAGING_QB", "24")):
                eng = AQFTAceEngine(n=n, b=b, is_gpu=is_gpu)
                eng.prepare_basis_state(x_probe)
                eng.run_block_aqft(mode="overlapping_pairs")
                res4 = eng.analytical_uncompute_and_verify(x_probe, shots=512)
                ace_mean_err = res4["mean_p_err"]
                ace_max_err = res4["max_p_err"]
                ace_seam_err = res4["mean_seam_err"]
                ace_bulk_err = res4["mean_bulk_err"]
                ace_seam_qubits = eng.seam_qubits
                seam_phase_profiles.append(
                    {
                        "n": n,
                        "b": b,
                        "L": L,
                        "seam_qubits": ace_seam_qubits,
                        "per_qubit_p_err": res4["per_qubit_p_err"],
                    }
                )

            rec = {
                "n": int(n),
                "b": int(b),
                "L": int(L),
                "lemma_iii1_bound": float(bound),
                "test1_zero_l2_err": float(err_zero),
                "test1_pass": bool(err_zero <= tol),
                "test2_2nm4_l2_err": float(err_app_n),
                "test2_lsb_phase_err": float(lsb_phase_err),
                "test2_pass": bool(err_app_n <= tol and lsb_phase_err <= tol),
                "test3_haar_l2_err": float(err_haar),
                "test3_pass": bool(err_haar <= tol),
                "test4_ace_mean_p_err": float(ace_mean_err) if ace_mean_err is not None else None,
                "test4_ace_max_p_err": float(ace_max_err) if ace_max_err is not None else None,
                "test4_ace_seam_err": float(ace_seam_err) if ace_seam_err is not None else None,
                "test4_ace_bulk_err": float(ace_bulk_err) if ace_bulk_err is not None else None,
                "test4_seam_qubits": [int(q) for q in ace_seam_qubits],
                "all_pass": bool(
                    err_zero <= tol
                    and err_app_n <= tol
                    and lsb_phase_err <= tol
                    and err_haar <= tol
                ),
            }
            records.append(rec)

    return {
        "records": records,
        "seam_phase_profiles": seam_phase_profiles,
        "all_passed": bool(all(r["all_pass"] for r in records)),
    }


# ---------------------------------------------------------------------------
# Wide Registers & Scaling Benchmark (Cell 6: n = 20..64+)
# ---------------------------------------------------------------------------


def _ensure_spawn_pythonpath() -> None:
    """Ensure spawned worker processes can import ``aqft_engine`` (critical on Colab)."""
    aqft_dir = str(Path(__file__).resolve().parent)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p] if existing else []
    if aqft_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([aqft_dir] + parts) if parts else aqft_dir


def _worker_init(env_overrides: Dict[str, str]) -> None:
    """Initializer for ``spawn`` workers: pin BLAS/OpenMP threads and apply pre-import QRACK_* env."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    for k, v in env_overrides.items():
        os.environ[k] = v


def _run_single_benchmark_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one independent ``(n, b, backend)`` benchmark task and return its result row."""
    backend = str(task["backend"])
    mode = str(task["mode"])
    n = int(task["n"])
    b = int(task["b"])
    shots = int(task["shots"])
    is_gpu = task["is_gpu"]
    use_gpu_eff = (
        (os.environ.get("AQFT_USE_CPU", "0") != "1") if is_gpu is None else bool(is_gpu)
    )
    L = math.ceil(n / b)
    n_layers = max(1, 2 * L - 3)
    x_test = ((1 << (n - 1)) | (1 << (n // 2)) | 1) & ((1 << n) - 1)
    period_k = min(3, n - 2)
    rss0 = _get_rss_mb()
    vram0, vram_scope0 = _get_vram_mb(use_gpu=use_gpu_eff)

    if backend == "ace":
        t0 = time.perf_counter()
        eng = AQFTAceEngine(n=n, b=b, is_gpu=is_gpu, virtual_pi=bool(task.get("virtual_pi", True)))
        eng.prepare_basis_state(x_test)
        counts = eng.run_block_aqft(mode=mode)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_live = _get_rss_mb()
        vram_live, vram_scope1 = _get_vram_mb(use_gpu=use_gpu_eff)
        ver = eng.analytical_uncompute_and_verify(x_test, shots=shots)
        rss1 = max(rss_live, _get_rss_mb())
        vram_after_ver, vram_scope2 = _get_vram_mb(use_gpu=use_gpu_eff)
        vram1 = max(vram_live, vram_after_ver)
        del eng
        eng_p = AQFTAceEngine(n=n, b=b, is_gpu=is_gpu, virtual_pi=bool(task.get("virtual_pi", True)))
        eng_p.prepare_periodic_dyadic(period_k)
        eng_p.run_block_aqft(mode=mode)
        rss_p = _get_rss_mb()
        vram_p, vram_scope_p = _get_vram_mb(use_gpu=use_gpu_eff)
        rss1 = max(rss1, rss_p)
        vram1 = max(vram1, vram_p)
        per = eng_p.periodic_peak_verify(period_k, shots=shots)
        del eng_p
        widest_tile = int(b)
        total_ghosts = 0
        ghost_coverage = 0.0
        mean_ghost_drift = 0.0
        peak_bonds = 0
        truncations = 0
        fidelity_estimate = 1.0
    elif backend in ("ghost_loom", "loom_mean", "loom_cut"):
        lm = str(task["loom_mode"])
        hops = int(task["ghost_hops"])
        wmax = min(int(task["ghost_max_width"]), n)
        t0 = time.perf_counter()
        eng_l = AQFTGhostLoomEngine(
            n=n,
            b=b,
            loom_mode=lm,
            ghost_hops=hops,
            ghost_max_width=wmax,
            is_gpu=is_gpu,
            virtual_pi=True,
        )
        eng_l.prepare_basis_state(x_test)
        counts = eng_l.run_block_aqft(mode=mode)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_live = _get_rss_mb()
        vram_live, vram_scope1 = _get_vram_mb(use_gpu=use_gpu_eff)
        ver = eng_l.analytical_uncompute_and_verify(x_test, shots=shots)
        rss1 = max(rss_live, _get_rss_mb())
        vram_after_ver, vram_scope2 = _get_vram_mb(use_gpu=use_gpu_eff)
        vram1 = max(vram_live, vram_after_ver)
        tel = eng_l.ghost_telemetry()
        del eng_l
        eng_lp = AQFTGhostLoomEngine(
            n=n,
            b=b,
            loom_mode=lm,
            ghost_hops=hops,
            ghost_max_width=wmax,
            is_gpu=is_gpu,
            virtual_pi=True,
        )
        eng_lp.prepare_periodic_dyadic(period_k)
        eng_lp.run_block_aqft(mode=mode)
        rss_p = _get_rss_mb()
        vram_p, vram_scope_p = _get_vram_mb(use_gpu=use_gpu_eff)
        rss1 = max(rss1, rss_p)
        vram1 = max(vram1, vram_p)
        per = eng_lp.periodic_peak_verify(period_k, shots=shots)
        del eng_lp
        widest_tile = int(tel["widest_tile"])
        total_ghosts = int(tel["total_ghosts"])
        ghost_coverage = float(tel["ghost_coverage"])
        mean_ghost_drift = float(tel["mean_ghost_drift"])
        peak_bonds = 0
        truncations = 0
        fidelity_estimate = 1.0
    elif backend == "qrack_bridge":
        max_bonds = int(task["bridge_max_bonds"])
        t0 = time.perf_counter()
        eng_br = AQFTBridgeEngine(
            n=n,
            b=b,
            max_bonds=max_bonds,
            is_gpu=is_gpu,
            virtual_pi=True,
        )
        eng_br.prepare_basis_state(x_test)
        counts = eng_br.run_block_aqft(mode=mode)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rss_live = _get_rss_mb()
        vram_live, vram_scope1 = _get_vram_mb(use_gpu=use_gpu_eff)
        ver = eng_br.analytical_uncompute_and_verify(x_test, shots=shots)
        rss1 = max(rss_live, _get_rss_mb())
        vram_after_ver, vram_scope2 = _get_vram_mb(use_gpu=use_gpu_eff)
        vram1 = max(vram_live, vram_after_ver)
        tel_br = eng_br.bridge_telemetry()
        del eng_br
        eng_br_p = AQFTBridgeEngine(
            n=n,
            b=b,
            max_bonds=max_bonds,
            is_gpu=is_gpu,
            virtual_pi=True,
        )
        eng_br_p.prepare_periodic_dyadic(period_k)
        eng_br_p.run_block_aqft(mode=mode)
        rss_p = _get_rss_mb()
        vram_p, vram_scope_p = _get_vram_mb(use_gpu=use_gpu_eff)
        rss1 = max(rss1, rss_p)
        vram1 = max(vram1, vram_p)
        per = eng_br_p.periodic_peak_verify(period_k, shots=shots)
        del eng_br_p
        widest_tile = int(tel_br["widest_tile"])
        total_ghosts = 0
        ghost_coverage = 0.0
        mean_ghost_drift = 0.0
        peak_bonds = int(tel_br["peak_bonds"])
        truncations = int(tel_br["truncations"])
        fidelity_estimate = float(tel_br["fidelity_estimate"])
    else:
        raise ValueError(f"Unknown benchmark backend: {backend!r}")

    vram_scope = next(
        (s for s in (vram_scope1, vram_scope2, vram_scope_p, vram_scope0) if s != "none"),
        "none",
    )

    if widest_tile >= 18:
        gc.collect()

    est_mem_val = round(float(task.get("_est_mem_mb", 0.0)), 3)
    row: Dict[str, Any] = {
        "backend": backend,
        "mode": mode,
        "n": int(n),
        "b": int(b),
        "L": int(L),
        "n_layers": int(n_layers),
        "total_gates": int(sum(counts.values())),
        "widest_tile": widest_tile,
        "total_ghosts": total_ghosts,
        "ghost_coverage": ghost_coverage,
        "mean_ghost_drift": mean_ghost_drift,
        "peak_bonds": peak_bonds,
        "truncations": truncations,
        "fidelity_estimate": fidelity_estimate,
        "wall_ms": round(wall_ms, 3),
        "ms_per_layer": round(wall_ms / float(n_layers), 3),
        "rss_before_mb": rss0,
        "rss_after_mb": rss1,
        "rss_delta_mb": round(rss1 - rss0, 3),
        "vram_before_mb": vram0,
        "vram_after_mb": vram1,
        "vram_delta_mb": round(vram1 - vram0, 3),
        "vram_scope": vram_scope,
        "est_mem_mb": est_mem_val,
        "qubits_per_gb_ram_used": round(float(n) / max(rss1 / 1024.0, 1e-9), 2),
        "qubits_per_gb_vram_used": round(float(n) / (vram1 / 1024.0), 2) if vram1 > 0.0 else 0.0,
        "qubits_per_gb_est_dense": round(float(n) / (est_mem_val / 1024.0), 2) if est_mem_val > 0.0 else 0.0,
        "global_p0_shots": float(ver["global_p0_shots"]),
        "mean_p_err": float(ver["mean_p_err"]),
        "max_p_err": float(ver["max_p_err"]),
        "mean_seam_err": float(ver["mean_seam_err"]),
        "mean_bulk_err": float(ver["mean_bulk_err"]),
        "periodic_peak_overlap": float(per["peak_overlap"]),
        "periodic_xeb_norm": float(per["xeb_normalized"]),
    }
    return row


def _run_single_benchmark_task_timed(task: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
    """Run one benchmark task and return ``(row, full_task_wall_ms)``."""
    t0 = time.perf_counter()
    row = _run_single_benchmark_task(task)
    return row, (time.perf_counter() - t0) * 1000.0


def _resolve_worker_count(workers: Optional[int], is_gpu: bool, n_tasks: int = 0) -> int:
    if workers is None or int(workers) <= 0:
        if 0 < int(n_tasks) < 4:
            return 1
        return int(plan_resource_profile(force_cpu=not is_gpu)["recommended_workers"])
    return max(1, int(workers))


def _dispatch_benchmark_tasks(
    tasks: List[Dict[str, Any]],
    workers: int,
    max_mem_mb: Optional[float],
    is_gpu: bool,
    progress: bool = False,
    progress_label: str = "bench",
) -> Tuple[List[Dict[str, Any]], int, float, float]:
    """Run benchmark tasks sequentially or across a memory-gated LPT ``spawn`` worker pool."""
    if not tasks:
        return [], 1, 0.0, 0.0

    total = len(tasks)
    t_start = time.perf_counter()
    if workers <= 1 or total <= 1:
        if progress:
            print(f"[{progress_label}] running {total} tasks across 1 worker(s)...", flush=True)
        rows: List[Dict[str, Any]] = []
        sum_total_ms = 0.0
        last_print = t_start
        for done_count, t in enumerate(tasks, start=1):
            row, t_ms = _run_single_benchmark_task_timed(t)
            rows.append(row)
            sum_total_ms += t_ms
            now = time.perf_counter()
            if progress and (total <= 12 or done_count == total or (now - last_print) >= 2.0):
                print(
                    f"[{progress_label}] {done_count}/{total} ({100.0 * done_count / total:5.1f}%) "
                    f"elapsed={now - t_start:.1f}s last={row['backend']}(n={row['n']},b={row['b']}) "
                    f"{t_ms:.0f}ms in_flight=0",
                    flush=True,
                )
                last_print = now
        return rows, 1, (time.perf_counter() - t_start) * 1000.0, sum_total_ms

    _ensure_spawn_pythonpath()
    n_workers = min(int(workers), total)
    per_worker_overhead = 450.0 if is_gpu else 128.0
    task_mem_budget: Optional[float] = (
        max(512.0, float(max_mem_mb) - n_workers * per_worker_overhead)
        if max_mem_mb is not None
        else None
    )

    # Longest-Processing-Time / heaviest-cost-first queue
    queue = sorted(
        tasks,
        key=lambda t: (
            -float(t.get("_est_cost", t["_est_mem_mb"])),
            -float(t["_est_mem_mb"]),
            -int(t["b"]),
            -int(t["n"]),
        ),
    )
    env_snap = {
        k: v
        for k, v in os.environ.items()
        if k.startswith("QRACK_") or k in ("AQFT_USE_CPU", "PYQRACK_SHARED_LIB_PATH")
    }

    if progress:
        print(f"[{progress_label}] running {total} tasks across {n_workers} worker(s)...", flush=True)

    results_by_idx: Dict[int, Dict[str, Any]] = {}
    sum_total_ms = 0.0
    in_flight: Dict[concurrent.futures.Future, Tuple[int, float]] = {}
    in_flight_mem = 0.0
    done_count = 0
    last_print = t_start

    mp_ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_ctx,
        initializer=_worker_init,
        initargs=(env_snap,),
    ) as pool:
        while queue or in_flight:
            dispatched = True
            while queue and len(in_flight) < n_workers and dispatched:
                dispatched = False
                for idx_q, cand in enumerate(queue):
                    est_mb = float(cand["_est_mem_mb"])
                    if (
                        task_mem_budget is None
                        or (in_flight_mem + est_mb <= task_mem_budget)
                        or len(in_flight) == 0
                    ):
                        task = queue.pop(idx_q)
                        fut = pool.submit(_run_single_benchmark_task_timed, task)
                        in_flight[fut] = (int(task["_order_idx"]), est_mb)
                        in_flight_mem += est_mb
                        dispatched = True
                        break
            if not in_flight:
                break
            done, _ = concurrent.futures.wait(
                list(in_flight.keys()),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for fut in done:
                order_idx, est_mb = in_flight.pop(fut)
                in_flight_mem = max(0.0, in_flight_mem - est_mb)
                row, t_ms = fut.result()
                results_by_idx[order_idx] = row
                sum_total_ms += t_ms
                done_count += 1
                now = time.perf_counter()
                if progress and (total <= 12 or done_count == total or (now - last_print) >= 2.0):
                    print(
                        f"[{progress_label}] {done_count}/{total} ({100.0 * done_count / total:5.1f}%) "
                        f"elapsed={now - t_start:.1f}s last={row['backend']}(n={row['n']},b={row['b']}) "
                        f"{t_ms:.0f}ms in_flight={len(in_flight)}",
                        flush=True,
                    )
                    last_print = now

    ordered_rows = [results_by_idx[k] for k in sorted(results_by_idx.keys())]
    return ordered_rows, n_workers, (time.perf_counter() - t_start) * 1000.0, sum_total_ms


def run_scaling_benchmark(
    n_list: Sequence[int] = (20, 24, 32, 48, 64),
    b_list: Sequence[int] = (4, 6, 8),
    shots: int = 1024,
    is_gpu: Optional[bool] = None,
    mode: str = "overlapping_pairs",
    max_mem_mb: Optional[float] = None,
    workers: int = 0,
    ace_max_shots: Optional[int] = 256,
    progress: bool = True,
) -> Dict[str, Any]:
    """Scale ``AQFTAceEngine`` across wide registers using only scalable readouts.

    Strictly avoids ``out_ket()`` / ``in_ket()``; verifies via analytical
    product-state uncomputation to ``|0^n>`` and periodic dyadic peak overlap.
    Set ``workers=0`` for auto-sized ``spawn`` parallelism, ``1`` for sequential.
    ``ace_max_shots`` caps shots for PyQrack's pure-Python
    ``QrackAceBackend.measure_shots`` loop (``None`` or ``<= 0`` = uncapped).
    """
    skipped_pairs: List[Dict[str, Any]] = []
    tasks: List[Dict[str, Any]] = []
    max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
    use_gpu_eff = (
        (os.environ.get("AQFT_USE_CPU", "0") != "1") if is_gpu is None else bool(is_gpu)
    )
    ace_shots = (
        min(int(shots), int(ace_max_shots))
        if (ace_max_shots is not None and int(ace_max_shots) > 0)
        else int(shots)
    )

    order_idx = 0
    for b in b_list:
        if 2 * b > max_paging_qb:
            continue
        for n in n_list:
            est = estimate_aqft_pair_memory_mb(n, b, ghost_max_mult=2, max_paging_qb=max_paging_qb)
            if max_mem_mb is not None and est["ace_mb"] > max_mem_mb:
                skipped_pairs.append(
                    {
                        "n": int(n),
                        "b": int(b),
                        "estimated_peak_mb": est["ace_mb"],
                        "max_mem_mb": round(float(max_mem_mb), 2),
                        "reason": "exceeds_memory_budget",
                    }
                )
                continue
            tasks.append(
                {
                    "backend": "ace",
                    "mode": mode,
                    "n": int(n),
                    "b": int(b),
                    "shots": int(ace_shots),
                    "is_gpu": is_gpu,
                    "virtual_pi": True,
                    "_order_idx": order_idx,
                    "_est_mem_mb": max(1.0, float(est["ace_mb"])),
                    "_est_cost": float(ace_shots) * float(n) * float(1 << min(int(b), 16)) * 1e-4,
                }
            )
            order_idx += 1

    eff_workers = _resolve_worker_count(workers, use_gpu_eff, n_tasks=len(tasks))
    full_rows, workers_used, batch_wall_ms, sum_task_total_ms = _dispatch_benchmark_tasks(
        tasks,
        eff_workers,
        max_mem_mb,
        use_gpu_eff,
        progress=progress,
        progress_label="scale",
    )
    ace_keys = (
        "n",
        "b",
        "L",
        "n_layers",
        "total_gates",
        "wall_ms",
        "ms_per_layer",
        "rss_before_mb",
        "rss_after_mb",
        "rss_delta_mb",
        "vram_before_mb",
        "vram_after_mb",
        "vram_delta_mb",
        "vram_scope",
        "est_mem_mb",
        "qubits_per_gb_ram_used",
        "qubits_per_gb_vram_used",
        "qubits_per_gb_est_dense",
        "global_p0_shots",
        "mean_p_err",
        "max_p_err",
        "mean_seam_err",
        "mean_bulk_err",
        "periodic_peak_overlap",
        "periodic_xeb_norm",
    )
    rows = [{k: r[k] for k in ace_keys} for r in full_rows]

    # Fit log-log runtime scaling slope vs n for each b
    slopes: Dict[str, float] = {}
    for b in b_list:
        sub = [r for r in rows if r["b"] == b and r["wall_ms"] > 0]
        if len(sub) >= 2:
            xs = np.log([r["n"] for r in sub])
            ys = np.log([r["wall_ms"] for r in sub])
            slope = float(np.polyfit(xs, ys, 1)[0])
            slopes[f"b={b}"] = round(slope, 3)

    sum_task_wall_ms = round(float(sum_task_total_ms), 3)
    parallel_speedup = round(sum_task_wall_ms / max(batch_wall_ms, 1e-6), 3)
    return {
        "rows": rows,
        "log_log_slopes_vs_n": slopes,
        "skipped_pairs": skipped_pairs,
        "workers_used": int(workers_used),
        "batch_wall_ms": round(float(batch_wall_ms), 3),
        "sum_task_wall_ms": sum_task_wall_ms,
        "parallel_speedup": parallel_speedup,
        "ace_shots_used": int(ace_shots),
    }


def run_ace_vs_ghost_loom_entangled_audit(
    n: int = 12,
    b: int = 4,
    is_gpu: bool = False,
    include_bridge: bool = True,
    bridge_bonds: Sequence[int] = (1, 4),
) -> Dict[str, Any]:
    """Compare ACE vs Ghost Loom (cut/mean/ghost 2b/3b) vs QrackBridge on cross-seam Bell pairs.

    Prepares Bell pairs straddling every block seam ``(k*b - 1, k*b)``, runs
    pure Eq. (7) ``direct_couplings`` with virtual block reversal ``Pi``, and
    measures ``MAE(pZ)`` and ``MAE(pX)`` against exact fp64 ``StatevectorRef``.
    """
    blocks, in_phys, out_phys = ace_aligned_blocks(n, b)
    L = len(blocks)
    seam_pairs = [(k * b - 1, k * b) for k in range(1, L)]
    extra_edges = [(in_phys[a], in_phys[c], 10.0) for a, c in seam_pairs]

    # Exact fp64 StatevectorRef baseline
    sv = StatevectorRef(n)
    for a, c in seam_pairs:
        sv.h(in_phys[a])
        sv.mcx([in_phys[a]], in_phys[c])
    apply_block_aqft_on_blocks(sv, blocks, mode="direct_couplings", with_block_reversal=False)
    ref_pz = np.array([sv.prob(q) for q in out_phys], dtype=np.float64)
    sv_x = sv.clone()
    for q in out_phys:
        sv_x.h(q)
    ref_px = np.array([sv_x.prob(q) for q in out_phys], dtype=np.float64)

    rows: List[Dict[str, Any]] = []

    # 1. QrackAceBackend (virtual_pi=True, direct_couplings)
    t0 = time.perf_counter()
    eng_ace = AQFTAceEngine(n=n, b=b, is_gpu=is_gpu, virtual_pi=True)
    for a, c in seam_pairs:
        eng_ace.backend.h(eng_ace.in_phys[a])
        eng_ace.backend.mcx([eng_ace.in_phys[a]], eng_ace.in_phys[c])
    eng_ace.run_block_aqft(mode="direct_couplings")
    ace_wall_ms = (time.perf_counter() - t0) * 1000.0
    ace_pz = np.array([float(eng_ace.backend.prob(q)) for q in eng_ace.out_phys], dtype=np.float64)
    ace_x = eng_ace.clone()
    for q in ace_x.out_phys:
        ace_x.backend.h(q)
    ace_px = np.array([float(ace_x.backend.prob(q)) for q in ace_x.out_phys], dtype=np.float64)
    rows.append(
        {
            "engine": "ace",
            "widest_tile": int(b),
            "total_ghosts": 0,
            "ghost_coverage": 0.0,
            "mean_ghost_drift": 0.0,
            "peak_bonds": 0,
            "truncations": 0,
            "fidelity_estimate": 1.0,
            "mae_pz": float(np.mean(np.abs(ace_pz - ref_pz))),
            "mae_px": float(np.mean(np.abs(ace_px - ref_px))),
            "wall_ms": round(ace_wall_ms, 3),
        }
    )

    # 2. Ghost Loom variants: cut, mean, ghost (2b), ghost (3b)
    max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
    specs = [
        ("loom_cut", "cut", 0, b),
        ("loom_mean", "mean", 0, b),
        ("loom_ghost_2b", "ghost", 1, min(2 * b, n, max_paging_qb)),
        ("loom_ghost_3b", "ghost", 1, min(3 * b, n, max_paging_qb)),
    ]
    for label, lm, hops, wmax in specs:
        t0 = time.perf_counter()
        eng_l = AQFTGhostLoomEngine(
            n=n,
            b=b,
            loom_mode=lm,
            ghost_hops=hops,
            ghost_max_width=wmax,
            is_gpu=is_gpu,
            virtual_pi=True,
            extra_coupling_edges=extra_edges,
        )
        eng_l.prepare_seam_bell_pairs(seam_pairs)
        eng_l.run_block_aqft(mode="direct_couplings")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        pz = np.array([eng_l.prob(q) for q in eng_l.out_phys], dtype=np.float64)
        eng_lx = eng_l.clone()
        for q in eng_lx.out_phys:
            eng_lx._apply_1q("h", q)
        px = np.array([eng_lx.prob(q) for q in eng_lx.out_phys], dtype=np.float64)
        tel = eng_l.ghost_telemetry()
        rows.append(
            {
                "engine": label,
                "widest_tile": tel["widest_tile"],
                "total_ghosts": tel["total_ghosts"],
                "ghost_coverage": tel["ghost_coverage"],
                "mean_ghost_drift": tel["mean_ghost_drift"],
                "peak_bonds": 0,
                "truncations": 0,
                "fidelity_estimate": 1.0,
                "mae_pz": float(np.mean(np.abs(pz - ref_pz))),
                "mae_px": float(np.mean(np.abs(px - ref_px))),
                "wall_ms": round(wall_ms, 3),
            }
        )

    # 3. QrackBridge variants (e.g., max_bonds=1, 4)
    if include_bridge and hasattr(import_pyqrack(), "QrackBridge"):
        for mb in bridge_bonds:
            t0 = time.perf_counter()
            eng_br = AQFTBridgeEngine(
                n=n,
                b=b,
                max_bonds=int(mb),
                is_gpu=is_gpu,
                virtual_pi=True,
            )
            eng_br.prepare_seam_bell_pairs(seam_pairs)
            eng_br.run_block_aqft(mode="direct_couplings")
            wall_ms = (time.perf_counter() - t0) * 1000.0
            pz = np.array([eng_br.prob(q) for q in eng_br.out_phys], dtype=np.float64)
            eng_brx = eng_br.clone()
            for q in eng_brx.out_phys:
                eng_brx.backend.h(int(q))
            px = np.array([eng_brx.prob(q) for q in eng_brx.out_phys], dtype=np.float64)
            tel_br = eng_br.bridge_telemetry()
            rows.append(
                {
                    "engine": f"bridge_b{int(mb)}",
                    "widest_tile": tel_br["widest_tile"],
                    "total_ghosts": 0,
                    "ghost_coverage": 0.0,
                    "mean_ghost_drift": 0.0,
                    "peak_bonds": tel_br["peak_bonds"],
                    "truncations": tel_br["truncations"],
                    "fidelity_estimate": tel_br["fidelity_estimate"],
                    "mae_pz": float(np.mean(np.abs(pz - ref_pz))),
                    "mae_px": float(np.mean(np.abs(px - ref_px))),
                    "wall_ms": round(wall_ms, 3),
                }
            )
            del eng_br, eng_brx

    by_name = {r["engine"]: r for r in rows}
    hierarchy_ok = bool(
        by_name["loom_ghost_3b"]["mae_px"] <= by_name["loom_ghost_2b"]["mae_px"] + 1e-9
        and by_name["loom_ghost_2b"]["mae_px"] < by_name["loom_mean"]["mae_px"]
        and by_name["loom_ghost_2b"]["mae_px"] < by_name["ace"]["mae_px"]
    )
    if bridge_bonds:
        top_key = f"bridge_b{int(max(bridge_bonds))}"
        if top_key in by_name:
            hierarchy_ok = hierarchy_ok and bool(by_name[top_key]["mae_px"] < by_name["ace"]["mae_px"])
    return {
        "n": int(n),
        "b": int(b),
        "seam_pairs": seam_pairs,
        "rows": rows,
        "hierarchy_passed": hierarchy_ok,
    }


def run_ace_vs_ghost_loom_benchmark(
    n_list: Sequence[int] = (20, 24, 32, 48, 64),
    b_list: Sequence[int] = (4, 6, 8, 10),
    shots: int = 1024,
    is_gpu: Optional[bool] = None,
    ace_mode: str = "overlapping_pairs",
    loom_mode: str = "direct_couplings",
    ghost_max_mult: int = 2,
    include_mean_cut: bool = False,
    max_mem_mb: Optional[float] = None,
    include_bridge: bool = True,
    bridge_mode: str = "direct_couplings",
    bridge_max_bonds: int = 4,
    workers: int = 0,
    ace_max_shots: Optional[int] = 256,
    progress: bool = True,
) -> Dict[str, Any]:
    """Head-to-head scaling benchmark comparing ACE, Ghost Loom, and QrackBridge.

    Set ``workers=0`` for auto-sized ``spawn`` parallelism, ``1`` for sequential.
    ``ace_max_shots`` caps shots for PyQrack's pure-Python
    ``QrackAceBackend.measure_shots`` loop (``None`` or ``<= 0`` = uncapped).
    """
    skipped_pairs: List[Dict[str, Any]] = []
    tasks: List[Dict[str, Any]] = []
    max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
    has_bridge = bool(include_bridge and hasattr(import_pyqrack(), "QrackBridge"))
    use_gpu_eff = (
        (os.environ.get("AQFT_USE_CPU", "0") != "1") if is_gpu is None else bool(is_gpu)
    )
    ace_shots = (
        min(int(shots), int(ace_max_shots))
        if (ace_max_shots is not None and int(ace_max_shots) > 0)
        else int(shots)
    )

    order_idx = 0
    for b in b_list:
        if 2 * b > max_paging_qb:
            continue
        w_ghost = min(int(ghost_max_mult) * int(b), max_paging_qb)
        for n in n_list:
            est = estimate_aqft_pair_memory_mb(
                n,
                b,
                ghost_max_mult=ghost_max_mult,
                max_paging_qb=max_paging_qb,
                bridge_max_bonds=bridge_max_bonds,
            )
            if max_mem_mb is not None and est["peak_mb"] > max_mem_mb:
                skipped_pairs.append(
                    {
                        "n": int(n),
                        "b": int(b),
                        "estimated_peak_mb": est["peak_mb"],
                        "max_mem_mb": round(float(max_mem_mb), 2),
                        "reason": "exceeds_memory_budget",
                    }
                )
                continue
            L = math.ceil(n / b)

            # 1. QrackAceBackend task (capped shots for pure-Python clone+m_all loop)
            tasks.append(
                {
                    "backend": "ace",
                    "mode": ace_mode,
                    "n": int(n),
                    "b": int(b),
                    "shots": int(ace_shots),
                    "is_gpu": is_gpu,
                    "virtual_pi": True,
                    "_order_idx": order_idx,
                    "_est_mem_mb": max(1.0, float(est["ace_mb"])),
                    "_est_cost": float(ace_shots) * float(n) * float(1 << min(int(b), 16)) * 1e-4,
                }
            )
            order_idx += 1

            # 2. Ghost Loom (+ optional mean/cut) tasks
            loom_variants: List[Tuple[str, str, int, int]] = [
                ("ghost_loom", "ghost", 1, w_ghost),
            ]
            if include_mean_cut:
                loom_variants.extend(
                    [
                        ("loom_mean", "mean", 0, b),
                        ("loom_cut", "cut", 0, b),
                    ]
                )
            for label, lm, hops, wmax in loom_variants:
                tasks.append(
                    {
                        "backend": label,
                        "mode": loom_mode,
                        "loom_mode": lm,
                        "ghost_hops": int(hops),
                        "ghost_max_width": min(int(wmax), int(n)),
                        "n": int(n),
                        "b": int(b),
                        "shots": int(shots),
                        "is_gpu": is_gpu,
                        "_order_idx": order_idx,
                        "_est_mem_mb": max(1.0, float(est["ghost_mb"])),
                        "_est_cost": float(L) * float(1 << min(int(wmax), int(n), 24)) * 1e-3,
                    }
                )
                order_idx += 1

            # 3. QrackBridge task
            if has_bridge:
                worst_patch_qb = (
                    n
                    if L == 1
                    else math.ceil(n / L)
                    + (int(bridge_max_bonds) if L == 2 else 2 * int(bridge_max_bonds))
                )
                if worst_patch_qb <= max_paging_qb:
                    tasks.append(
                        {
                            "backend": "qrack_bridge",
                            "mode": bridge_mode,
                            "bridge_max_bonds": int(bridge_max_bonds),
                            "n": int(n),
                            "b": int(b),
                            "shots": int(shots),
                            "is_gpu": is_gpu,
                            "_order_idx": order_idx,
                            "_est_mem_mb": max(1.0, float(est["bridge_mb"])),
                            "_est_cost": float(L) * float(1 << min(int(worst_patch_qb), 24)) * 1e-3,
                        }
                    )
                    order_idx += 1

    eff_workers = _resolve_worker_count(workers, use_gpu_eff, n_tasks=len(tasks))
    rows, workers_used, batch_wall_ms, sum_task_total_ms = _dispatch_benchmark_tasks(
        tasks,
        eff_workers,
        max_mem_mb,
        use_gpu_eff,
        progress=progress,
        progress_label="compare",
    )

    # Fit log-log runtime slopes vs O(n) per (backend, b)
    slopes: Dict[str, float] = {}
    backends = sorted({r["backend"] for r in rows})
    for bk in backends:
        for b in b_list:
            sub = [r for r in rows if r["backend"] == bk and r["b"] == b and r["wall_ms"] > 0]
            if len(sub) >= 2:
                xs = np.log([r["n"] for r in sub])
                ys = np.log([r["wall_ms"] for r in sub])
                slopes[f"{bk}_b={b}"] = round(float(np.polyfit(xs, ys, 1)[0]), 3)

    # Pairwise speedup & error ratios per (n, b)
    pair_summary: List[Dict[str, Any]] = []
    ace_map = {(r["n"], r["b"]): r for r in rows if r["backend"] == "ace"}
    ghost_map = {(r["n"], r["b"]): r for r in rows if r["backend"] == "ghost_loom"}
    bridge_map = {(r["n"], r["b"]): r for r in rows if r["backend"] == "qrack_bridge"}
    for key in sorted(set(ace_map) & set(ghost_map)):
        ra, rg = ace_map[key], ghost_map[key]
        speedup = ra["wall_ms"] / max(rg["wall_ms"], 1e-9)
        err_ratio = ra["mean_p_err"] / max(rg["mean_p_err"], 1e-16)
        entry: Dict[str, Any] = {
            "n": key[0],
            "b": key[1],
            "ace_wall_ms": ra["wall_ms"],
            "ghost_wall_ms": rg["wall_ms"],
            "ghost_speedup_vs_ace": round(float(speedup), 3),
            "ace_mean_p_err": ra["mean_p_err"],
            "ghost_mean_p_err": rg["mean_p_err"],
            "ace_to_ghost_err_ratio": round(float(err_ratio), 2),
            "ace_peak_overlap": ra["periodic_peak_overlap"],
            "ghost_peak_overlap": rg["periodic_peak_overlap"],
            "ghost_coverage": rg["ghost_coverage"],
        }
        rb = bridge_map.get(key)
        if rb is not None:
            entry["bridge_wall_ms"] = rb["wall_ms"]
            entry["bridge_speedup_vs_ace"] = round(float(ra["wall_ms"] / max(rb["wall_ms"], 1e-9)), 3)
            entry["bridge_speedup_vs_ghost"] = round(float(rg["wall_ms"] / max(rb["wall_ms"], 1e-9)), 3)
            entry["bridge_mean_p_err"] = rb["mean_p_err"]
            entry["bridge_peak_overlap"] = rb["periodic_peak_overlap"]
            entry["bridge_peak_bonds"] = rb["peak_bonds"]
            entry["bridge_truncations"] = rb["truncations"]
            entry["bridge_fidelity_estimate"] = rb["fidelity_estimate"]
        pair_summary.append(entry)

    sum_task_wall_ms = round(float(sum_task_total_ms), 3)
    parallel_speedup = round(sum_task_wall_ms / max(batch_wall_ms, 1e-6), 3)
    return {
        "rows": rows,
        "skipped_pairs": skipped_pairs,
        "log_log_slopes_vs_n": slopes,
        "pair_summary": pair_summary,
        "ace_mode": ace_mode,
        "loom_mode": loom_mode,
        "bridge_mode": bridge_mode,
        "ghost_max_mult": int(ghost_max_mult),
        "bridge_max_bonds": int(bridge_max_bonds),
        "workers_used": int(workers_used),
        "batch_wall_ms": round(float(batch_wall_ms), 3),
        "sum_task_wall_ms": sum_task_wall_ms,
        "parallel_speedup": parallel_speedup,
        "ace_shots_used": int(ace_shots),
    }


def run_aqft_density_benchmark(
    n_list: Sequence[int] = (64, 128, 256, 512, 1024),
    b_list: Sequence[int] = (4,),
    shots: int = 256,
    is_gpu: Optional[bool] = None,
    ace_mode: str = "overlapping_pairs",
    loom_mode: str = "direct_couplings",
    ghost_max_mult: int = 2,
    include_bridge: bool = True,
    bridge_mode: str = "direct_couplings",
    bridge_max_bonds: int = 4,
    ace_max_n: int = 512,
    ace_max_shots: int = 64,
    max_mem_mb: Optional[float] = None,
    workers: int = 0,
    progress: bool = True,
    hw: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Benchmark AQFT qubit density (qubits / GiB of VRAM or RAM) vs dense statevector ceiling.

    Pushes register width ``n`` to hundreds or thousands of qubits (capped for
    ``ace`` at ``ace_max_n`` / ``ace_max_shots`` due to its pure-Python shot loop)
    and checks per-backend memory budgets independently so lighter backends keep
    scaling even if a wider-tile backend skips.
    """
    if hw is None:
        hw = probe_hardware_resources()
    max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
    has_bridge = bool(include_bridge and hasattr(import_pyqrack(), "QrackBridge"))
    use_gpu_eff = (
        (os.environ.get("AQFT_USE_CPU", "0") != "1") if is_gpu is None else bool(is_gpu)
    )
    vram_avail_mb = float(hw.get("vram_available_mb") or hw.get("vram_total_mb") or 0.0)
    ram_avail_mb = float(hw.get("ram_available_mb") or hw.get("ram_total_mb") or 4096.0)
    primary_mem_mb = vram_avail_mb if (use_gpu_eff and vram_avail_mb > 0.0) else ram_avail_mb
    dense_sv = compute_dense_statevector_capacity(primary_mem_mb)

    ace_shots = (
        min(int(shots), int(ace_max_shots))
        if (ace_max_shots is not None and int(ace_max_shots) > 0)
        else int(shots)
    )

    skipped_pairs: List[Dict[str, Any]] = []
    tasks: List[Dict[str, Any]] = []
    order_idx = 0
    for b in b_list:
        b_i = int(b)
        if 2 * b_i > max_paging_qb:
            continue
        for n in n_list:
            n_i = int(n)
            L = math.ceil(n_i / b_i)
            est = estimate_aqft_pair_memory_mb(
                n_i,
                b_i,
                ghost_max_mult=ghost_max_mult,
                max_paging_qb=max_paging_qb,
                bridge_max_bonds=bridge_max_bonds,
            )

            # 1. QrackAceBackend (capped at ace_max_n & ace_max_shots)
            if n_i <= int(ace_max_n):
                if max_mem_mb is not None and est["ace_mb"] > max_mem_mb:
                    skipped_pairs.append(
                        {
                            "n": n_i,
                            "b": b_i,
                            "backend": "ace",
                            "estimated_peak_mb": est["ace_mb"],
                            "max_mem_mb": round(float(max_mem_mb), 2),
                            "reason": "exceeds_memory_budget",
                        }
                    )
                else:
                    tasks.append(
                        {
                            "backend": "ace",
                            "mode": ace_mode,
                            "n": n_i,
                            "b": b_i,
                            "shots": int(ace_shots),
                            "is_gpu": is_gpu,
                            "virtual_pi": True,
                            "_order_idx": order_idx,
                            "_est_mem_mb": max(1.0, float(est["ace_mb"])),
                            "_est_cost": float(ace_shots) * float(n_i) * float(1 << min(b_i, 16)) * 1e-4,
                        }
                    )
                    order_idx += 1

            # 2. Ghost Loom
            w_ghost = min(int(ghost_max_mult) * b_i, n_i, max_paging_qb)
            if max_mem_mb is not None and est["ghost_mb"] > max_mem_mb:
                skipped_pairs.append(
                    {
                        "n": n_i,
                        "b": b_i,
                        "backend": "ghost_loom",
                        "estimated_peak_mb": est["ghost_mb"],
                        "max_mem_mb": round(float(max_mem_mb), 2),
                        "reason": "exceeds_memory_budget",
                    }
                )
            else:
                tasks.append(
                    {
                        "backend": "ghost_loom",
                        "mode": loom_mode,
                        "loom_mode": "ghost",
                        "ghost_hops": 1,
                        "ghost_max_width": int(w_ghost),
                        "n": n_i,
                        "b": b_i,
                        "shots": int(shots),
                        "is_gpu": is_gpu,
                        "_order_idx": order_idx,
                        "_est_mem_mb": max(1.0, float(est["ghost_mb"])),
                        "_est_cost": float(L) * float(1 << min(int(w_ghost), 24)) * 1e-3,
                    }
                )
                order_idx += 1

            # 3. QrackBridge
            if has_bridge:
                worst_patch_qb = (
                    n_i
                    if L == 1
                    else math.ceil(n_i / L)
                    + (int(bridge_max_bonds) if L == 2 else 2 * int(bridge_max_bonds))
                )
                if worst_patch_qb > max_paging_qb:
                    skipped_pairs.append(
                        {
                            "n": n_i,
                            "b": b_i,
                            "backend": "qrack_bridge",
                            "estimated_peak_mb": est["bridge_mb"],
                            "max_mem_mb": round(float(max_mem_mb), 2) if max_mem_mb is not None else None,
                            "reason": "exceeds_paging_guard",
                        }
                    )
                elif max_mem_mb is not None and est["bridge_mb"] > max_mem_mb:
                    skipped_pairs.append(
                        {
                            "n": n_i,
                            "b": b_i,
                            "backend": "qrack_bridge",
                            "estimated_peak_mb": est["bridge_mb"],
                            "max_mem_mb": round(float(max_mem_mb), 2),
                            "reason": "exceeds_memory_budget",
                        }
                    )
                else:
                    tasks.append(
                        {
                            "backend": "qrack_bridge",
                            "mode": bridge_mode,
                            "bridge_max_bonds": int(bridge_max_bonds),
                            "n": n_i,
                            "b": b_i,
                            "shots": int(shots),
                            "is_gpu": is_gpu,
                            "_order_idx": order_idx,
                            "_est_mem_mb": max(1.0, float(est["bridge_mb"])),
                            "_est_cost": float(L) * float(1 << min(int(worst_patch_qb), 24)) * 1e-3,
                        }
                    )
                    order_idx += 1

    eff_workers = _resolve_worker_count(workers, use_gpu_eff, n_tasks=len(tasks))
    rows, workers_used, batch_wall_ms, sum_task_total_ms = _dispatch_benchmark_tasks(
        tasks,
        eff_workers,
        max_mem_mb,
        use_gpu_eff,
        progress=progress,
        progress_label="density",
    )

    vram_avail_gib = vram_avail_mb / 1024.0
    ram_avail_gib = ram_avail_mb / 1024.0
    for r in rows:
        r["qubits_per_gb_vram_avail"] = (
            round(float(r["n"]) / vram_avail_gib, 3)
            if (use_gpu_eff and vram_avail_gib > 0.0)
            else 0.0
        )
        r["qubits_per_gb_ram_avail"] = round(float(r["n"]) / max(ram_avail_gib, 1e-9), 3)

    dense_max_qb = max(int(dense_sv["dense_max_qubits"]), 1)
    density_summary: Dict[str, Dict[str, Any]] = {}
    for bk in sorted({str(r["backend"]) for r in rows}):
        sub = [r for r in rows if r["backend"] == bk]
        max_n = max(int(r["n"]) for r in sub)
        acc_sub = [
            r
            for r in sub
            if float(r["mean_p_err"]) < 1e-3 and float(r["periodic_peak_overlap"]) >= 0.95
        ]
        max_n_acc = max((int(r["n"]) for r in acc_sub), default=0)
        row_at_max = min(
            [r for r in sub if int(r["n"]) == max_n],
            key=lambda r: float(r["wall_ms"]),
        )
        density_summary[bk] = {
            "max_n_achieved": int(max_n),
            "max_n_accurate": int(max_n_acc),
            "qubits_per_gb_avail_vram": (
                round(float(max_n) / vram_avail_gib, 3)
                if (use_gpu_eff and vram_avail_gib > 0.0)
                else 0.0
            ),
            "qubits_per_gb_avail_ram": round(float(max_n) / max(ram_avail_gib, 1e-9), 3),
            "peak_qubits_per_gb_used_vram": max(float(r["qubits_per_gb_vram_used"]) for r in sub),
            "peak_qubits_per_gb_used_ram": max(float(r["qubits_per_gb_ram_used"]) for r in sub),
            "peak_vram_mb": max(float(r["vram_after_mb"]) for r in sub),
            "peak_rss_mb": max(float(r["rss_after_mb"]) for r in sub),
            "density_gain_vs_dense": round(float(max_n) / float(dense_max_qb), 2),
            "accurate_density_gain_vs_dense": round(float(max_n_acc) / float(dense_max_qb), 2),
            "ms_per_qubit_at_max_n": round(float(row_at_max["wall_ms"]) / max(float(max_n), 1.0), 4),
        }

    sum_task_wall_ms = round(float(sum_task_total_ms), 3)
    parallel_speedup = round(sum_task_wall_ms / max(batch_wall_ms, 1e-6), 3)
    return {
        "rows": rows,
        "skipped_pairs": skipped_pairs,
        "density_summary": density_summary,
        "hardware_capacity": {
            "use_gpu": bool(use_gpu_eff),
            "ram_avail_gib": round(ram_avail_gib, 3),
            "vram_avail_gib": round(vram_avail_gib, 3),
            **dense_sv,
        },
        "workers_used": int(workers_used),
        "batch_wall_ms": round(float(batch_wall_ms), 3),
        "sum_task_wall_ms": sum_task_wall_ms,
        "parallel_speedup": parallel_speedup,
        "ace_max_n": int(ace_max_n),
        "ace_shots_used": int(ace_shots),
    }


# ---------------------------------------------------------------------------
# Clifford+RZ & QStabilizerHybrid Export (Cell 7)
# ---------------------------------------------------------------------------


def _validate_tableau_file(path: Path) -> Dict[str, Any]:
    """Validate basic structure of a PyQrack ``out_to_file()`` tableau/MPS dump."""
    raw = path.read_bytes()
    size_bytes = len(raw)
    text = raw.decode("utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {
        "file_path": str(path),
        "size_bytes": size_bytes,
        "line_count": len(lines),
        "first_lines_preview": lines[:6],
        "non_empty": size_bytes > 0 and len(lines) >= 2,
    }


def run_stabilizer_hybrid_export(
    n: int = 8,
    b: int = 4,
    out_dir: Optional[Union[str, Path]] = None,
    run_measurement_if_small: bool = True,
    shots: int = 256,
) -> Dict[str, Any]:
    """Build Clifford+$R_Z$ block-AQFT on ``QStabilizerHybrid`` (QUnit disabled) & export.

    Strictly separates timing of:
      (a) unitary construction,
      (b) ``out_to_file()`` export (+ format validation),
      (c) optional ``file_to_qiskit_circuit()`` conversion, and
      (d) optional final measurement (ONLY when ``n <= 12`` and non-Clifford count <= 64).
    """
    if out_dir is None:
        out_dir = Path(tempfile.gettempdir())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    export_path = out_dir / f"aqft_n{n}_b{b}_stabilizer.txt"

    # (a) Unitary build on QStabilizerHybrid with QUnit disabled
    t0 = time.perf_counter()
    sim = make_qrack_simulator(
        qubit_count=n,
        is_stabilizer_hybrid=True,
        is_schmidt_decompose=False,
        is_schmidt_decompose_multi=False,
        near_clifford_export=True,
        is_gpu=False,
    )
    sim.x(0)
    gate_counts = apply_block_aqft(
        sim,
        n,
        b,
        mode="overlapping_pairs",
        strict_clifford_rz=True,
    )
    t_build_ms = (time.perf_counter() - t0) * 1000.0

    # Compare against exact QFT gate counts
    exact_counts: Dict[str, int] = {}
    dummy_sim = StatevectorRef(min(n, MAX_STATEVECTOR_NQ))
    if n <= MAX_STATEVECTOR_NQ:
        apply_exact_qft(dummy_sim, n, strict_clifford_rz=True, gate_counts=exact_counts)

    # (b) out_to_file() export
    t1 = time.perf_counter()
    export_ok = False
    export_error = None
    file_check: Dict[str, Any] = {}
    try:
        sim.out_to_file(str(export_path))
        export_ok = True
        file_check = _validate_tableau_file(export_path)
    except Exception as exc:
        export_error = repr(exc)
    t_export_ms = (time.perf_counter() - t1) * 1000.0

    # (c) file_to_qiskit_circuit() round-trip test
    qiskit_status = "skipped"
    qiskit_error = None
    qiskit_depth = None
    if export_ok:
        pq = import_pyqrack()
        try:
            qc = pq.QrackSimulator.file_to_qiskit_circuit(str(export_path))
            qiskit_status = "ok"
            qiskit_depth = qc.depth()
        except Exception as exc:
            msg = str(exc)
            if "qiskit" in msg.lower() or "install" in msg.lower():
                qiskit_status = "skipped_qiskit_unavailable"
            else:
                qiskit_status = "error"
            qiskit_error = msg

    # (d) Optional end measurement (strictly gated on small n & low non-Clifford count)
    non_clifford = gate_counts.get("t_gates", 0) + gate_counts.get("rz_non_clifford", 0)
    t_meas_ms = None
    meas_summary = None
    if run_measurement_if_small and n <= 12 and non_clifford <= 64:
        t2 = time.perf_counter()
        samples = sim.measure_shots(list(range(n)), int(shots))
        t_meas_ms = (time.perf_counter() - t2) * 1000.0
        meas_summary = {
            "shots": int(shots),
            "unique_outcomes": len(set(samples)),
            "expected_uniform_support": 1 << n,
        }

    return {
        "n": n,
        "b": b,
        "gate_counts_aqft": gate_counts,
        "gate_counts_exact_ref": exact_counts,
        "non_clifford_count": non_clifford,
        "t_build_ms": round(t_build_ms, 3),
        "t_export_ms": round(t_export_ms, 3),
        "t_measure_ms": round(t_meas_ms, 3) if t_meas_ms is not None else None,
        "export_ok": export_ok,
        "export_error": export_error,
        "file_check": file_check,
        "qiskit_roundtrip_status": qiskit_status,
        "qiskit_roundtrip_depth": qiskit_depth,
        "qiskit_roundtrip_error": qiskit_error,
        "measurement_summary": meas_summary,
    }


# ---------------------------------------------------------------------------
# Dark-Mode ASCII-Only Telemetry Visualizations (Cell 8)
# ---------------------------------------------------------------------------


def generate_telemetry_plots(
    validation_result: Dict[str, Any],
    scaling_result: Dict[str, Any],
    out_dir: Union[str, Path],
    comparison_result: Optional[Dict[str, Any]] = None,
    entangled_result: Optional[Dict[str, Any]] = None,
    density_result: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Generate dark-mode, strictly ASCII-only matplotlib PNG telemetry figures."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "#0d1117",
            "axes.facecolor": "#161b22",
            "axes.edgecolor": "#30363d",
            "axes.labelcolor": "#c9d1d9",
            "text.color": "#c9d1d9",
            "xtick.color": "#8b949e",
            "ytick.color": "#8b949e",
            "grid.color": "#30363d",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "legend.facecolor": "#161b22",
            "legend.edgecolor": "#30363d",
            "savefig.facecolor": "#0d1117",
            "font.family": "monospace",
        }
    )

    saved: List[str] = []
    val_records = validation_result.get("records", [])
    scale_rows = scaling_result.get("rows", [])

    # Figure 1: Error vs block width b against Lemma III.1 bound
    fig1, ax1 = plt.subplots(figsize=(8, 4.8), dpi=130)
    by_n: Dict[int, List[Dict[str, Any]]] = {}
    for r in val_records:
        by_n.setdefault(r["n"], []).append(r)
    palette = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657"]
    for idx, (n_val, recs) in enumerate(sorted(by_n.items())):
        recs = sorted(recs, key=lambda d: d["b"])
        bs = [d["b"] for d in recs]
        errs = [max(d["test3_haar_l2_err"], 1e-16) for d in recs]
        bnds = [max(d["lemma_iii1_bound"], 1e-16) for d in recs]
        c = palette[idx % len(palette)]
        ax1.semilogy(bs, errs, marker="o", linewidth=2.0, color=c, label=f"measured Haar L2 (n={n_val})")
        ax1.semilogy(bs, bnds, linestyle=":", linewidth=1.6, color=c, label=f"Lemma III.1 bound (n={n_val})")
    ax1.set_title("Block-AQFT Operator Error vs Block Width b (ASCII)")
    ax1.set_xlabel("Block width b (qubits)")
    ax1.set_ylabel("L2 error / Lemma III.1 bound (log scale)")
    ax1.grid(True)
    ax1.legend(fontsize=8)
    fig1.tight_layout()
    p1 = out_path / "aqft_error_vs_b.png"
    fig1.savefig(p1)
    plt.close(fig1)
    saved.append(str(p1))

    # Figure 2: Wall-clock runtime & RSS memory vs register width n
    fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=130)
    by_b: Dict[int, List[Dict[str, Any]]] = {}
    for r in scale_rows:
        by_b.setdefault(r["b"], []).append(r)
    for idx, (b_val, rows) in enumerate(sorted(by_b.items())):
        rows = sorted(rows, key=lambda d: d["n"])
        ns = [d["n"] for d in rows]
        ts = [d["wall_ms"] for d in rows]
        ms_mem = [max(d["rss_after_mb"], 0.1) for d in rows]
        c = palette[idx % len(palette)]
        ax2a.plot(ns, ts, marker="s", linewidth=2.0, color=c, label=f"b={b_val}")
        ax2b.plot(ns, ms_mem, marker="^", linewidth=2.0, color=c, label=f"b={b_val}")
    if scale_rows:
        ns_all = sorted({d["n"] for d in scale_rows})
        if len(ns_all) >= 2:
            t_ref_0 = min(d["wall_ms"] for d in scale_rows if d["n"] == ns_all[0])
            ax2a.plot(
                ns_all,
                [t_ref_0 * (nv / ns_all[0]) for nv in ns_all],
                linestyle="--",
                color="#8b949e",
                label="O(n) slope ref",
            )
    ax2a.set_title("Wall-Clock Runtime vs Register Width n")
    ax2a.set_xlabel("Register width n (qubits)")
    ax2a.set_ylabel("Total runtime (ms)")
    ax2a.grid(True)
    ax2a.legend(fontsize=8)
    ax2b.set_title("Process RSS Memory vs Register Width n")
    ax2b.set_xlabel("Register width n (qubits)")
    ax2b.set_ylabel("RSS memory (MB)")
    ax2b.grid(True)
    ax2b.legend(fontsize=8)
    fig2.tight_layout()
    p2 = out_path / "aqft_scaling_runtime_memory.png"
    fig2.savefig(p2)
    plt.close(fig2)
    saved.append(str(p2))

    # Figure 3: Qubit-position heatmap of phase error around ACE patch seams
    profiles = validation_result.get("seam_phase_profiles", [])
    fig3, ax3 = plt.subplots(figsize=(9, 4.2), dpi=130)
    if profiles:
        max_n = max(p["n"] for p in profiles)
        mat = np.full((len(profiles), max_n), np.nan, dtype=np.float64)
        ylabels = []
        for row_idx, prof in enumerate(profiles):
            errs = prof["per_qubit_p_err"]
            mat[row_idx, : len(errs)] = errs
            ylabels.append(f"n={prof['n']}, b={prof['b']}")
        im = ax3.imshow(mat, aspect="auto", cmap="inferno", interpolation="nearest")
        ax3.set_yticks(range(len(ylabels)))
        ax3.set_yticklabels(ylabels)
        ax3.set_xticks(range(max_n))
        for row_idx, prof in enumerate(profiles):
            for sq in prof["seam_qubits"]:
                ax3.plot(sq, row_idx, marker="x", color="#58a6ff", markersize=7, markeredgewidth=1.5)
        cbar = fig3.colorbar(im, ax=ax3)
        cbar.set_label("Per-qubit uncompute error prob")
        ax3.set_title("Per-Qubit Phase Error Heatmap (x = ACE seam qubit)")
    else:
        ax3.text(
            0.5,
            0.5,
            "No ACE seam profile recorded",
            ha="center",
            va="center",
            transform=ax3.transAxes,
        )
        ax3.set_title("Per-Qubit Phase Error Heatmap (No Data)")
    ax3.set_xlabel("Qubit index (0 = LSB)")
    ax3.set_ylabel("Config (n, b)")
    fig3.tight_layout()
    p3 = out_path / "aqft_seam_phase_heatmap.png"
    fig3.savefig(p3)
    plt.close(fig3)
    saved.append(str(p3))

    # Figure 4 (optional): Head-to-head ACE vs Ghost Loom vs QrackBridge comparison (3 panels)
    comp_rows = (comparison_result or {}).get("rows", [])
    ent_rows = (entangled_result or {}).get("rows", [])
    if comp_rows or ent_rows:
        fig4, (ax4a, ax4b, ax4c) = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=130)

        # Panel A: Wall-clock runtime vs n (ACE vs Ghost Loom vs QrackBridge)
        by_bk_b: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for r in comp_rows:
            by_bk_b.setdefault((r["backend"], r["b"]), []).append(r)
        for idx, ((bk, b_val), rows) in enumerate(sorted(by_bk_b.items())):
            rows = sorted(rows, key=lambda d: d["n"])
            ns = [d["n"] for d in rows]
            ts = [d["wall_ms"] for d in rows]
            es = [max(d["mean_p_err"], 1e-12) for d in rows]
            if bk == "ghost_loom":
                ls, mk = "-", "o"
            elif bk == "qrack_bridge":
                ls, mk = "-.", "^"
            else:
                ls, mk = "--", "s"
            c = palette[idx % len(palette)]
            ax4a.plot(ns, ts, linestyle=ls, marker=mk, linewidth=2.0, color=c, label=f"{bk} (b={b_val})")
            ax4b.semilogy(ns, es, linestyle=ls, marker=mk, linewidth=2.0, color=c, label=f"{bk} (b={b_val})")
        ax4a.set_title("Runtime vs n: ACE vs Ghost Loom vs Bridge")
        ax4a.set_xlabel("Register width n (qubits)")
        ax4a.set_ylabel("Wall-clock runtime (ms)")
        ax4a.grid(True)
        if by_bk_b:
            ax4a.legend(fontsize=7)

        ax4b.set_title("Uncompute mean_p_err vs n (log)")
        ax4b.set_xlabel("Register width n (qubits)")
        ax4b.set_ylabel("Mean per-qubit error prob")
        ax4b.grid(True)
        if by_bk_b:
            ax4b.legend(fontsize=7)

        # Panel C: Cross-seam entangled MAE(pX) bar chart
        if ent_rows:
            labels = [r["engine"] for r in ent_rows]
            maes = [r["mae_px"] for r in ent_rows]
            bar_colors = [
                "#3fb950"
                if "ghost" in lbl
                else ("#d2a8ff" if "bridge" in lbl else ("#58a6ff" if lbl == "ace" else "#f78166"))
                for lbl in labels
            ]
            bars = ax4c.bar(range(len(labels)), maes, color=bar_colors, edgecolor="#30363d")
            ax4c.set_xticks(range(len(labels)))
            ax4c.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
            for bar, val in zip(bars, maes):
                ax4c.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val,
                    f"{val:.1e}" if val < 0.01 else f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
            ax4c.set_ylabel("MAE(pX) vs exact FP64 ref")
        else:
            ax4c.text(
                0.5,
                0.5,
                "No entangled audit data",
                ha="center",
                va="center",
                transform=ax4c.transAxes,
            )
        ax4c.set_title("Cross-Seam Entangled MAE(pX)")
        ax4c.grid(True, axis="y")

        fig4.tight_layout()
        p4 = out_path / "aqft_ace_vs_ghost_loom.png"
        fig4.savefig(p4)
        plt.close(fig4)
        saved.append(str(p4))

    # Figure 5: Resource heatmap per iteration (n, b) and variant (RAM RSS / GPU VRAM)
    res_rows = comp_rows if comp_rows else scale_rows
    if res_rows:
        known_order = ("ace", "ghost_loom", "qrack_bridge", "loom_mean", "loom_cut")
        present = {str(r.get("backend", "ace")) for r in res_rows}
        variants = [v for v in known_order if v in present] + sorted(present - set(known_order))
        ns_grid = sorted({int(r["n"]) for r in res_rows})
        bs_grid = sorted({int(r["b"]) for r in res_rows})
        n_idx = {nv: i for i, nv in enumerate(ns_grid)}
        b_idx = {bv: i for i, bv in enumerate(bs_grid)}

        has_vram = any(float(r.get("vram_after_mb", 0.0)) > 0.0 for r in res_rows)
        n_vars = len(variants)
        ram_mats: Dict[str, np.ndarray] = {}
        bot_mats: Dict[str, np.ndarray] = {}
        for var in variants:
            m_ram = np.full((len(bs_grid), len(ns_grid)), np.nan, dtype=np.float64)
            m_bot = np.full((len(bs_grid), len(ns_grid)), np.nan, dtype=np.float64)
            for r in res_rows:
                if str(r.get("backend", "ace")) != var:
                    continue
                ri = b_idx[int(r["b"])]
                ci = n_idx[int(r["n"])]
                ram_val = float(r.get("rss_after_mb", 0.0))
                bot_val = (
                    float(r.get("vram_after_mb", 0.0))
                    if has_vram
                    else float(r.get("est_mem_mb", 0.0))
                )
                m_ram[ri, ci] = max(ram_val, m_ram[ri, ci]) if not np.isnan(m_ram[ri, ci]) else ram_val
                m_bot[ri, ci] = max(bot_val, m_bot[ri, ci]) if not np.isnan(m_bot[ri, ci]) else bot_val
            ram_mats[var] = m_ram
            bot_mats[var] = m_bot

        def _range_for(mats: Dict[str, np.ndarray]) -> Tuple[float, float]:
            stacked = np.concatenate([m.ravel() for m in mats.values()])
            valid = stacked[~np.isnan(stacked)]
            if valid.size == 0:
                return 0.0, 1.0
            vmin = float(np.min(valid))
            vmax = float(np.max(valid))
            if vmax <= vmin:
                vmax = vmin + 1.0
            return vmin, vmax

        ram_vmin, ram_vmax = _range_for(ram_mats)
        bot_vmin, bot_vmax = _range_for(bot_mats)

        cmap_ram = plt.get_cmap("viridis").copy()
        cmap_ram.set_bad("#21262d")
        cmap_bot = plt.get_cmap("inferno").copy()
        cmap_bot.set_bad("#21262d")

        fig5, axes = plt.subplots(
            2,
            n_vars,
            figsize=(max(6.2, 4.8 * n_vars), 7.6),
            dpi=130,
            squeeze=False,
        )
        fig5.suptitle(
            "Resource Heatmap per Iteration (n, b) and Variant (RAM / VRAM)",
            fontsize=12,
            color="#c9d1d9",
            y=0.97,
        )

        row_specs = [
            (0, ram_mats, ram_vmin, ram_vmax, cmap_ram, "RAM RSS (MiB)", "Measured Host RAM RSS (MiB)"),
            (
                1,
                bot_mats,
                bot_vmin,
                bot_vmax,
                cmap_bot,
                "GPU VRAM (MiB)" if has_vram else "VRAM N/A (CPU) | Est. MiB",
                "Measured GPU VRAM (MiB)" if has_vram else "Est. Statevector Footprint (MiB)",
            ),
        ]

        im_by_row: Dict[int, Any] = {}
        for row_i, mats, vmin, vmax, cmap, col_suffix, _cbar_lbl in row_specs:
            denom = max(vmax - vmin, 1e-9)
            for col_i, var in enumerate(variants):
                ax = axes[row_i, col_i]
                mat = mats[var]
                im = ax.imshow(
                    mat,
                    aspect="auto",
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    interpolation="nearest",
                    origin="lower",
                )
                im_by_row[row_i] = im
                ax.set_title(f"{var} - {col_suffix}", fontsize=10)
                ax.set_xticks(range(len(ns_grid)))
                ax.set_xticklabels([str(nv) for nv in ns_grid], fontsize=8)
                ax.set_yticks(range(len(bs_grid)))
                ax.set_yticklabels([str(bv) for bv in bs_grid], fontsize=8)
                if row_i == 1:
                    ax.set_xlabel("Register width n (qubits)", fontsize=9)
                if col_i == 0:
                    ax.set_ylabel("Block width b", fontsize=9)
                for ri in range(len(bs_grid)):
                    for ci in range(len(ns_grid)):
                        val = mat[ri, ci]
                        if np.isnan(val):
                            txt = "skip"
                            txt_color = "#8b949e"
                        else:
                            txt = f"{val:.0f}" if val >= 100.0 else f"{val:.1f}"
                            norm_val = (val - vmin) / denom
                            txt_color = "#0d1117" if norm_val > 0.62 else "#f0f6fc"
                        ax.text(
                            ci,
                            ri,
                            txt,
                            ha="center",
                            va="center",
                            fontsize=7.5 if len(ns_grid) <= 7 else 6.5,
                            color=txt_color,
                            fontweight="bold",
                        )

        right_edge = 0.84 if n_vars == 1 else 0.89
        fig5.subplots_adjust(
            left=0.09 if n_vars == 1 else 0.06,
            right=right_edge,
            top=0.88,
            bottom=0.10,
            wspace=0.22,
            hspace=0.34,
        )
        for row_i, _mats, _vmin, _vmax, _cmap, _col_suffix, cbar_lbl in row_specs:
            pos_right = axes[row_i, -1].get_position()
            cax = fig5.add_axes([right_edge + 0.018, pos_right.y0, 0.018, pos_right.height])
            cbar = fig5.colorbar(im_by_row[row_i], cax=cax)
            cbar.set_label(cbar_lbl, fontsize=9)

        p5 = out_path / "aqft_resource_heatmap.png"
        fig5.savefig(p5)
        plt.close(fig5)
        saved.append(str(p5))

    # Figure 6 (optional): AQFT Qubit Density Frontier (qubits / GiB vs dense statevector)
    density_rows = (density_result or {}).get("rows", [])
    if density_rows:
        hw_cap = (density_result or {}).get("hardware_capacity", {})
        d_summary = (density_result or {}).get("density_summary", {})
        use_gpu_d = bool(hw_cap.get("use_gpu")) and any(
            float(r.get("vram_after_mb", 0.0)) > 0.0 for r in density_rows
        )
        dense_qpg = float(hw_cap.get("dense_qubits_per_gib") or 0.0)
        dense_max_q = int(hw_cap.get("dense_max_qubits") or 0)
        mem_lbl = "VRAM" if use_gpu_d else "RAM"

        fig6, (ax6a, ax6b, ax6c) = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=130)
        by_bk_b_d: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for r in density_rows:
            by_bk_b_d.setdefault((str(r["backend"]), int(r["b"])), []).append(r)

        for idx, ((bk, b_val), d_rows) in enumerate(sorted(by_bk_b_d.items())):
            d_rows = sorted(d_rows, key=lambda d: int(d["n"]))
            ns_d = [int(d["n"]) for d in d_rows]
            qpg_used = [
                max(
                    float(
                        d.get("qubits_per_gb_vram_used", 0.0)
                        if use_gpu_d
                        else d.get("qubits_per_gb_ram_used", 0.0)
                    ),
                    0.1,
                )
                for d in d_rows
            ]
            ms_per_q = [float(d["wall_ms"]) / max(float(d["n"]), 1.0) for d in d_rows]
            if bk == "ghost_loom":
                ls, mk = "-", "o"
            elif bk == "qrack_bridge":
                ls, mk = "-.", "^"
            else:
                ls, mk = "--", "s"
            c = palette[idx % len(palette)]
            ax6a.loglog(ns_d, qpg_used, linestyle=ls, marker=mk, linewidth=2.0, color=c, label=f"{bk} (b={b_val})")
            ax6c.plot(ns_d, ms_per_q, linestyle=ls, marker=mk, linewidth=2.0, color=c, label=f"{bk} (b={b_val})")

        if dense_qpg > 0.0:
            ax6a.axhline(
                dense_qpg,
                linestyle=":",
                linewidth=1.8,
                color="#f78166",
                label=f"Dense SV ({dense_qpg:.2f} q/GiB, max {dense_max_q}q)",
            )
        ax6a.set_title(f"Qubits / GiB Used {mem_lbl} vs n")
        ax6a.set_xlabel("Register width n (qubits, log)")
        ax6a.set_ylabel(f"Qubits per GiB used {mem_lbl} (log)")
        ax6a.grid(True, which="both")
        ax6a.legend(fontsize=7)

        # Panel B: Max & Accurate Qubits per GiB Available Memory vs Dense Baseline
        known_order_d = ("ace", "ghost_loom", "qrack_bridge")
        bks = [bk for bk in known_order_d if bk in d_summary] + sorted(
            set(d_summary) - set(known_order_d)
        )
        bar_labels = ["dense_sv"] + bks
        avail_key = (
            "qubits_per_gb_avail_vram"
            if (bool(hw_cap.get("use_gpu")) and float(hw_cap.get("vram_avail_gib") or 0.0) > 0.0)
            else "qubits_per_gb_avail_ram"
        )
        avail_mem_lbl = "VRAM" if avail_key.endswith("vram") else "RAM"
        avail_gib = float(
            hw_cap.get("vram_avail_gib" if avail_mem_lbl == "VRAM" else "ram_avail_gib") or 1.0
        )
        max_vals = [dense_qpg] + [float(d_summary[bk].get(avail_key, 0.0)) for bk in bks]
        acc_vals = [dense_qpg] + [
            float(d_summary[bk].get("max_n_accurate", 0)) / max(avail_gib, 1e-9) for bk in bks
        ]
        xs_b = np.arange(len(bar_labels))
        width_b = 0.36
        bars_max = ax6b.bar(xs_b - width_b / 2.0, max_vals, width_b, color="#58a6ff", edgecolor="#30363d", label="max n / GiB")
        bars_acc = ax6b.bar(xs_b + width_b / 2.0, acc_vals, width_b, color="#3fb950", edgecolor="#30363d", label="accurate n / GiB")
        ax6b.set_xticks(xs_b)
        ax6b.set_xticklabels(bar_labels, rotation=15, ha="right", fontsize=8)
        for i_b, (bm, bk_lbl) in enumerate(zip(bars_max, bar_labels)):
            val = bm.get_height()
            if bk_lbl == "dense_sv":
                note = f"{dense_max_q}q"
            else:
                gain = float(d_summary[bk_lbl].get("density_gain_vs_dense", 0.0))
                max_n_b = int(d_summary[bk_lbl].get("max_n_achieved", 0))
                note = f"{max_n_b}q\n({gain:.1f}x)"
            ax6b.text(
                bm.get_x() + bm.get_width() / 2.0,
                val,
                note,
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#c9d1d9",
            )
        ax6b.set_title(f"Qubits / GiB Avail. {avail_mem_lbl} (vs Dense)")
        ax6b.set_ylabel(f"Qubits per GiB available {avail_mem_lbl}")
        ax6b.grid(True, axis="y")
        ax6b.legend(fontsize=7)

        # Panel C: Runtime per qubit vs n (demonstrates O(n) scaling)
        ax6c.set_xscale("log", base=2)
        ax6c.set_title("Runtime per Qubit (wall_ms / n) vs n")
        ax6c.set_xlabel("Register width n (qubits, log2)")
        ax6c.set_ylabel("AQFT runtime per qubit (ms/q)")
        ax6c.grid(True, which="both")
        ax6c.legend(fontsize=7)

        fig6.tight_layout()
        p6 = out_path / "aqft_qubit_density.png"
        fig6.savefig(p6)
        plt.close(fig6)
        saved.append(str(p6))

    return saved


# ---------------------------------------------------------------------------
# Artifact Exporter (Cell 9)
# ---------------------------------------------------------------------------


def export_benchmark_artifacts(
    out_dir: Union[str, Path],
    env_audit: Dict[str, Any],
    api_contract: Dict[str, Any],
    bit_order_res: Dict[str, Any],
    choi_res: Dict[str, Any],
    validation_res: Dict[str, Any],
    scaling_res: Dict[str, Any],
    stabilizer_res: Dict[str, Any],
    plot_paths: Sequence[str],
    seed: int = 42,
    comparison_res: Optional[Dict[str, Any]] = None,
    entangled_res: Optional[Dict[str, Any]] = None,
    resource_profile: Optional[Dict[str, Any]] = None,
    density_res: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """Export all structured metrics and metadata as JSON + CSV artifacts."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    artifact: Dict[str, Any] = {
        "schema_version": "1.1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed,
        "env_audit": env_audit,
        "api_contract": api_contract,
        "bit_order_self_test": bit_order_res,
        "choi_syndrome_prototype": choi_res,
        "exact_validation": validation_res,
        "scaling_benchmark": scaling_res,
        "stabilizer_hybrid_export": stabilizer_res,
        "plot_paths": list(plot_paths),
    }
    if resource_profile is not None:
        artifact["resource_profile"] = resource_profile
    if comparison_res is not None:
        artifact["ace_vs_ghost_loom_benchmark"] = comparison_res
    if entangled_res is not None:
        artifact["ace_vs_ghost_loom_entangled_audit"] = entangled_res
    if density_res is not None:
        artifact["aqft_density_benchmark"] = density_res

    json_path = out_path / "aqft_benchmark_artifact.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2)

    csv_path = out_path / "aqft_scaling_results.csv"
    rows = scaling_res.get("rows", [])
    fieldnames = (
        list(rows[0].keys())
        if rows
        else [
            "n",
            "b",
            "L",
            "n_layers",
            "total_gates",
            "wall_ms",
            "ms_per_layer",
            "rss_before_mb",
            "rss_after_mb",
            "rss_delta_mb",
            "vram_before_mb",
            "vram_after_mb",
            "vram_delta_mb",
            "vram_scope",
            "est_mem_mb",
            "qubits_per_gb_ram_used",
            "qubits_per_gb_vram_used",
            "qubits_per_gb_est_dense",
            "global_p0_shots",
            "mean_p_err",
            "max_p_err",
            "mean_seam_err",
            "mean_bulk_err",
            "periodic_peak_overlap",
            "periodic_xeb_norm",
        ]
    )
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    result_paths: Dict[str, str] = {"json": str(json_path), "csv": str(csv_path)}
    comp_rows = (comparison_res or {}).get("rows", [])
    if comp_rows:
        comp_csv_path = out_path / "aqft_ace_vs_ghost_loom.csv"
        with open(comp_csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
            writer.writeheader()
            for row in comp_rows:
                writer.writerow(row)
        result_paths["comparison_csv"] = str(comp_csv_path)

    density_rows = (density_res or {}).get("rows", [])
    if density_rows:
        density_csv_path = out_path / "aqft_qubit_density.csv"
        with open(density_csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(density_rows[0].keys()))
            writer.writeheader()
            for row in density_rows:
                writer.writerow(row)
        result_paths["density_csv"] = str(density_csv_path)

    return result_paths


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="PyQrack ACE & Ghost Loom block-wise AQFT runner and verifier."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "validate", "scale", "compare", "density", "export", "all"),
        default="smoke",
    )
    parser.add_argument("--cpu", action="store_true", help="Force CPU fallback.")
    parser.add_argument("--out-dir", default=".", help="Output directory for artifacts.")
    parser.add_argument("--n-list", default=None, help="Comma-separated widths for scaling (default: 12,16,20 or auto).")
    parser.add_argument("--b-list", default=None, help="Comma-separated block widths for scaling (default: 4,6 or auto).")
    parser.add_argument("--shots", type=int, default=None, help="Shots per verification run (default: 1024 or auto).")
    parser.add_argument("--density-n-list", default=None, help="Comma-separated widths for qubit-density sweep (default: auto).")
    parser.add_argument("--density-b-list", default=None, help="Comma-separated block widths for qubit-density sweep (default: auto).")
    parser.add_argument("--density-ace-max-n", type=int, default=None, help="Max width n for ACE in qubit-density sweep (default: auto).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ghost-max-mult", type=int, default=2, help="Max Ghost Loom tile width multiplier * b.")
    parser.add_argument("--bridge-max-bonds", type=int, default=4, help="Max QrackBridge bond qubits per cut.")
    parser.add_argument("--no-bridge", action="store_true", help="Skip QrackBridge in compare/all modes.")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel spawn workers (0 = auto from RAM/VRAM, 1 = sequential).",
    )
    parser.add_argument(
        "--ace-max-shots",
        type=int,
        default=256,
        help="Cap per-task shots for QrackAceBackend pure-Python measure_shots loop (0 = uncapped).",
    )
    parser.add_argument("--bootstrap-env", action="store_true", help="Set default QRACK_* env vars if missing.")
    parser.add_argument("--auto-scale", action="store_true", help="Auto-size QRACK_* ceilings and sweeps from RAM/VRAM.")
    args = parser.parse_args(argv)

    resource_profile: Optional[Dict[str, Any]] = None
    if args.auto_scale:
        resource_profile = plan_resource_profile(
            force_cpu=args.cpu,
            ghost_max_mult=args.ghost_max_mult,
        )
        print(
            f"[auto-scale] tier={resource_profile['tier']} gpu={resource_profile['use_gpu']} "
            f"ram_budget={resource_profile['ram_budget_mb']:.0f}MiB "
            f"vram_budget={resource_profile['vram_budget_mb']:.0f}MiB "
            f"paging_qb={resource_profile['qrack_max_paging_qb']} "
            f"cpu_qb={resource_profile['qrack_max_cpu_qb']} "
            f"alloc_mb={resource_profile['qrack_max_alloc_mb']} "
            f"n={resource_profile['scale_ns']} b={resource_profile['scale_bs']} "
            f"shots={resource_profile['scale_shots']} workers={resource_profile['recommended_workers']}"
        )

    if args.bootstrap_env or args.auto_scale:
        if resource_profile is not None:
            bootstrap_colab_env(
                use_cpu=not resource_profile["use_gpu"],
                max_paging_qb=resource_profile["qrack_max_paging_qb"],
                max_cpu_qb=resource_profile["qrack_max_cpu_qb"],
                max_alloc_mb=resource_profile["qrack_max_alloc_mb"],
            )
        else:
            bootstrap_colab_env(use_cpu=args.cpu)
    if args.cpu:
        os.environ["AQFT_USE_CPU"] = "1"
        os.environ["QRACK_DEFAULT_DEVICE"] = "-1"
        os.environ["QRACK_OCL_DEFAULT_DEVICE"] = "-1"

    n_list = (
        _parse_int_list(args.n_list)
        if args.n_list is not None
        else (list(resource_profile["scale_ns"]) if resource_profile is not None else [12, 16, 20])
    )
    b_list = (
        _parse_int_list(args.b_list)
        if args.b_list is not None
        else (list(resource_profile["scale_bs"]) if resource_profile is not None else [4, 6])
    )
    shots = (
        int(args.shots)
        if args.shots is not None
        else (int(resource_profile["scale_shots"]) if resource_profile is not None else 1024)
    )
    workers = (
        int(args.workers)
        if args.workers is not None
        else (int(resource_profile["recommended_workers"]) if resource_profile is not None else 0)
    )
    ace_max_shots = None if int(args.ace_max_shots) <= 0 else int(args.ace_max_shots)
    max_mem_mb = float(resource_profile["effective_budget_mb"]) if resource_profile is not None else None

    env_audit = audit_pre_import_env(strict=not (args.bootstrap_env or args.auto_scale))
    api = introspect_pyqrack_api()
    is_gpu = not args.cpu and os.environ.get("AQFT_USE_CPU", "0") != "1"

    if args.mode in ("smoke", "all"):
        bo = bit_order_self_test(use_pyqrack=True, is_gpu=is_gpu)
        print(f"[smoke] bit_order_self_test all_passed={bo['all_passed']}")
        eng = AQFTAceEngine(n=12, b=4, is_gpu=is_gpu)
        eng.prepare_basis_state(1)
        eng.run_block_aqft()
        ver = eng.analytical_uncompute_and_verify(1, shots=min(shots, 512))
        print(
            f"[smoke] ACE n=12, b=4 seams={eng.seam_qubits} "
            f"p0={ver['global_p0_shots']:.4f} mean_p_err={ver['mean_p_err']:.3e}"
        )
        gl = AQFTGhostLoomEngine(n=12, b=4, ghost_max_width=8, is_gpu=is_gpu)
        gl.prepare_basis_state(1)
        gl.run_block_aqft()
        ver_gl = gl.analytical_uncompute_and_verify(1, shots=min(shots, 512))
        print(
            f"[smoke] GhostLoom n=12, b=4 tiles={gl.chip_widths} cov={ver_gl['ghost_coverage']:.2f} "
            f"p0={ver_gl['global_p0_shots']:.4f} mean_p_err={ver_gl['mean_p_err']:.3e}"
        )
        if not args.no_bridge and api.get("has_QrackBridge"):
            br = AQFTBridgeEngine(n=12, b=4, max_bonds=args.bridge_max_bonds, is_gpu=is_gpu)
            br.prepare_basis_state(1)
            br.run_block_aqft()
            ver_br = br.analytical_uncompute_and_verify(1, shots=min(shots, 512))
            print(
                f"[smoke] QrackBridge n=12, b=4 patches={br.patch_widths} peak_b={ver_br['peak_bonds']} "
                f"trunc={ver_br['truncations']} fid={ver_br['fidelity_estimate']:.4f} "
                f"p0={ver_br['global_p0_shots']:.4f} mean_p_err={ver_br['mean_p_err']:.3e}"
            )
    else:
        bo = {}

    val_res: Dict[str, Any] = {"records": [], "seam_phase_profiles": [], "all_passed": True}
    if args.mode in ("validate", "all"):
        val_ns = tuple(resource_profile["val_ns"]) if resource_profile is not None else (8, 12)
        val_b_map = (
            {int(k): v for k, v in resource_profile["val_b_map"].items()}
            if resource_profile is not None
            else None
        )
        val_res = run_exact_validation_suite(
            n_values=val_ns,
            b_map=val_b_map,
            seed=args.seed,
            use_pyqrack=True,
            is_gpu=is_gpu,
        )
        print(f"[validate] all_passed={val_res['all_passed']} ({len(val_res['records'])} configs)")

    scale_res: Dict[str, Any] = {"rows": [], "log_log_slopes_vs_n": {}, "skipped_pairs": []}
    if args.mode == "scale":
        scale_res = run_scaling_benchmark(
            n_list=n_list,
            b_list=b_list,
            shots=shots,
            is_gpu=is_gpu,
            max_mem_mb=max_mem_mb,
            workers=workers,
            ace_max_shots=ace_max_shots,
        )
        print(
            f"[scale] rows={len(scale_res['rows'])} skipped={len(scale_res['skipped_pairs'])} "
            f"workers={scale_res['workers_used']} ace_shots={scale_res['ace_shots_used']} "
            f"batch={scale_res['batch_wall_ms']:.1f}ms "
            f"speedup={scale_res['parallel_speedup']:.2f}x slopes={scale_res['log_log_slopes_vs_n']}"
        )

    comp_res: Optional[Dict[str, Any]] = None
    ent_res: Optional[Dict[str, Any]] = None
    if args.mode in ("compare", "all"):
        include_bridge = not args.no_bridge
        comp_res = run_ace_vs_ghost_loom_benchmark(
            n_list=n_list,
            b_list=b_list,
            shots=shots,
            is_gpu=is_gpu,
            ghost_max_mult=args.ghost_max_mult,
            max_mem_mb=max_mem_mb,
            include_bridge=include_bridge,
            bridge_max_bonds=args.bridge_max_bonds,
            workers=workers,
            ace_max_shots=ace_max_shots,
        )
        scale_res = {
            "rows": [r for r in comp_res["rows"] if r["backend"] == "ace"],
            "log_log_slopes_vs_n": {
                k.replace("ace_", ""): v
                for k, v in comp_res["log_log_slopes_vs_n"].items()
                if k.startswith("ace_")
            },
            "skipped_pairs": list(comp_res.get("skipped_pairs", [])),
        }
        ent_res = run_ace_vs_ghost_loom_entangled_audit(
            n=12,
            b=4,
            is_gpu=is_gpu,
            include_bridge=include_bridge,
        )
        print(
            f"[compare] rows={len(comp_res['rows'])} skipped={len(comp_res.get('skipped_pairs', []))} "
            f"workers={comp_res['workers_used']} ace_shots={comp_res['ace_shots_used']} "
            f"batch={comp_res['batch_wall_ms']:.1f}ms "
            f"sum_task={comp_res['sum_task_wall_ms']:.1f}ms ({comp_res['parallel_speedup']:.2f}x) "
            f"slopes={comp_res['log_log_slopes_vs_n']} "
            f"entangled_hierarchy_passed={ent_res['hierarchy_passed']}"
        )
        for ps in comp_res["pair_summary"]:
            br_str = ""
            if "bridge_wall_ms" in ps:
                br_str = (
                    f" bridge={ps['bridge_wall_ms']:7.2f}ms ({ps['bridge_speedup_vs_ace']:.2f}x) "
                    f"br_err={ps['bridge_mean_p_err']:.2e} br_peak={ps['bridge_peak_overlap']:.2f}"
                )
            print(
                f"  n={ps['n']:2d} b={ps['b']:2d}: ace={ps['ace_wall_ms']:7.2f}ms ghost={ps['ghost_wall_ms']:7.2f}ms "
                f"({ps['ghost_speedup_vs_ace']:.2f}x) ace_err={ps['ace_mean_p_err']:.2e} "
                f"ghost_err={ps['ghost_mean_p_err']:.2e} peak=({ps['ace_peak_overlap']:.2f}/{ps['ghost_peak_overlap']:.2f})"
                + br_str
            )

    density_res: Optional[Dict[str, Any]] = None
    if args.mode in ("density", "all"):
        d_ns = (
            _parse_int_list(args.density_n_list)
            if args.density_n_list is not None
            else (
                list(resource_profile["density_ns"])
                if resource_profile is not None
                else [64, 128, 256, 512, 1024]
            )
        )
        d_bs = (
            _parse_int_list(args.density_b_list)
            if args.density_b_list is not None
            else (
                list(resource_profile["density_bs"])
                if resource_profile is not None
                else [4]
            )
        )
        d_ace_max_n = (
            int(args.density_ace_max_n)
            if args.density_ace_max_n is not None
            else (
                int(resource_profile["density_ace_max_n"])
                if resource_profile is not None
                else 256
            )
        )
        d_shots = (
            int(resource_profile["density_shots"])
            if resource_profile is not None
            else min(shots, 256)
        )
        density_res = run_aqft_density_benchmark(
            n_list=d_ns,
            b_list=d_bs,
            shots=d_shots,
            is_gpu=is_gpu,
            ghost_max_mult=args.ghost_max_mult,
            include_bridge=not args.no_bridge,
            bridge_max_bonds=args.bridge_max_bonds,
            ace_max_n=d_ace_max_n,
            ace_max_shots=min(d_shots, 64),
            max_mem_mb=max_mem_mb,
            workers=workers,
        )
        hc = density_res["hardware_capacity"]
        mem_tag = "VRAM" if (hc["use_gpu"] and hc["vram_avail_gib"] > 0) else "RAM"
        print(
            f"[density] rows={len(density_res['rows'])} skipped={len(density_res['skipped_pairs'])} "
            f"workers={density_res['workers_used']} batch={density_res['batch_wall_ms']:.1f}ms "
            f"({density_res['parallel_speedup']:.2f}x) dense_sv={hc['dense_max_qubits']}q "
            f"({hc['dense_qubits_per_gib']:.2f} q/GiB {mem_tag})"
        )
        for bk, ds in density_res["density_summary"].items():
            q_avail = (
                ds["qubits_per_gb_avail_vram"]
                if mem_tag == "VRAM"
                else ds["qubits_per_gb_avail_ram"]
            )
            q_used = (
                ds["peak_qubits_per_gb_used_vram"]
                if mem_tag == "VRAM"
                else ds["peak_qubits_per_gb_used_ram"]
            )
            print(
                f"  {bk:>12s}: max_n={ds['max_n_achieved']:4d} acc_n={ds['max_n_accurate']:4d} "
                f"q/GiB_avail={q_avail:6.2f} q/GiB_used={q_used:7.1f} "
                f"gain={ds['density_gain_vs_dense']:6.1f}x ms/q={ds['ms_per_qubit_at_max_n']:.3f} "
                f"peak_vram={ds['peak_vram_mb']:.1f}MiB peak_rss={ds['peak_rss_mb']:.1f}MiB"
            )

    stab_res: Dict[str, Any] = {}
    if args.mode in ("export", "all"):
        stab_res = run_stabilizer_hybrid_export(n=8, b=4, out_dir=args.out_dir, shots=256)
        print(
            f"[export] export_ok={stab_res['export_ok']} "
            f"t_build_ms={stab_res['t_build_ms']} t_export_ms={stab_res['t_export_ms']} "
            f"qiskit={stab_res['qiskit_roundtrip_status']}"
        )

    if args.mode == "all":
        choi_res = run_choi_syndrome_prototype(p=5, w=2, use_pyqrack=False)
        plots = generate_telemetry_plots(
            val_res,
            scale_res,
            args.out_dir,
            comparison_result=comp_res,
            entangled_result=ent_res,
            density_result=density_res,
        )
        artifacts = export_benchmark_artifacts(
            args.out_dir,
            env_audit,
            api,
            bo,
            choi_res,
            val_res,
            scale_res,
            stab_res,
            plots,
            seed=args.seed,
            comparison_res=comp_res,
            entangled_res=ent_res,
            resource_profile=resource_profile,
            density_res=density_res,
        )
        print(f"[all] exported artifacts: {artifacts}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
