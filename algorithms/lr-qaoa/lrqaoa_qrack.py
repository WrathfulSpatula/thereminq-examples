"""Gate-level LR-QAOA simulation engine on PyQrack (exact, SDRP, light-cone, ACE).

Architectural Separation Principle:
    This module executes ONLY literal Trotterized gate-level LR-QAOA unitaries
    ``prod_{k=0}^{p-1} U_B(beta_k) U_C(gamma_k) |+>^{otimes N_q}`` with zero
    classical post-processing. It NEVER imports ``pyqrackising``.

``pyqrack`` is imported strictly lazily so the main Jupyter kernel remains free
of native ``libqrack`` state and spawned workers read ``QRACK_*`` env vars cleanly.
"""

from __future__ import annotations

import collections
import concurrent.futures
import inspect
import math
import multiprocessing
import os
import resource
import shutil
import subprocess
import time
from typing import Any, Sequence

import networkx as nx
import numpy as np

from lrqaoa_io import (
    analytical_random_stats,
    compute_r_eff,
    counts_from_uint8,
    evaluate_cuts_uint8,
    graph_edge_list,
    linear_ramp_schedule,
    normalize_topology,
)

QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"

_PYQRACK_CACHE: Any = None


# --------------------------------------------------------------------------- hardware & lazy pyqrack API
def import_pyqrack() -> Any:
    """Lazily import ``pyqrack``, honoring ``PYQRACK_SHARED_LIB_PATH`` if present."""
    global _PYQRACK_CACHE
    if _PYQRACK_CACHE is not None:
        return _PYQRACK_CACHE
    if os.path.exists(QRACK_LIB_PATH):
        os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
    import pyqrack  # noqa: PLC0415

    _PYQRACK_CACHE = pyqrack
    return pyqrack


def probe_hardware_resources() -> dict[str, Any]:
    """Probe CPU cores, host RAM, and GPU VRAM/GTT without importing pyqrack."""
    cpu_cores = os.cpu_count() or 1
    ram_total_mb = None
    ram_avail_mb = None
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_total_mb = round(int(line.split()[1]) / 1024.0, 2)
                elif line.startswith("MemAvailable:"):
                    ram_avail_mb = round(int(line.split()[1]) / 1024.0, 2)

    gpus: list[dict[str, Any]] = []
    vram_total_mb = None
    vram_used_mb = None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                tot, used, free = float(parts[1]), float(parts[2]), float(parts[3])
                gpus.append(
                    {
                        "vendor": "nvidia",
                        "name": parts[0],
                        "vram_total_mb": tot,
                        "vram_used_mb": used,
                        "vram_free_mb": free,
                    }
                )
                vram_total_mb = max(vram_total_mb or 0.0, tot)
                vram_used_mb = max(vram_used_mb or 0.0, used)
    except Exception:
        pass

    # AMD sysfs VRAM/GTT fallback
    if not gpus and os.path.isdir("/sys/class/drm"):
        for entry in sorted(os.listdir("/sys/class/drm")):
            dev_dir = f"/sys/class/drm/{entry}/device"
            tot_p = f"{dev_dir}/mem_info_vram_total"
            used_p = f"{dev_dir}/mem_info_vram_used"
            gtt_p = f"{dev_dir}/mem_info_gtt_used"
            if os.path.isfile(tot_p) and os.path.isfile(used_p):
                try:
                    tot = int(open(tot_p, "r", encoding="utf-8").read().strip()) / (1024.0**2)
                    used = int(open(used_p, "r", encoding="utf-8").read().strip()) / (1024.0**2)
                    gtt = (
                        int(open(gtt_p, "r", encoding="utf-8").read().strip()) / (1024.0**2)
                        if os.path.isfile(gtt_p)
                        else None
                    )
                    gpus.append(
                        {
                            "vendor": "amd",
                            "name": entry,
                            "vram_total_mb": round(tot, 2),
                            "vram_used_mb": round(used, 2),
                            "gtt_used_mb": round(gtt, 2) if gtt is not None else None,
                        }
                    )
                    vram_total_mb = max(vram_total_mb or 0.0, round(tot, 2))
                    vram_used_mb = max(vram_used_mb or 0.0, round(used, 2))
                except Exception:
                    pass

    # Non-NVIDIA OpenCL fallback (Mesa Rusticl, Intel OpenCL, or pre-exported device >= 0)
    if not gpus:
        ocl_source = None
        if shutil.which("clinfo"):
            try:
                cl_out = subprocess.run(
                    ["clinfo", "-l"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if cl_out.returncode == 0 and cl_out.stdout:
                    cur_platform = ""
                    for raw_line in cl_out.stdout.splitlines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        if line.startswith("Platform #"):
                            cur_platform = line.lower()
                        elif "Device #" in line:
                            combined = f"{cur_platform} {line.lower()}"
                            gpu_hint = any(
                                tok in combined
                                for tok in ("rusticl", "amd", "radeon", "intel", "nvidia", "gpu", "arc", "iris")
                            )
                            cpu_only = ("cpu" in combined or "pocl" in combined) and not gpu_hint
                            if gpu_hint or not cpu_only:
                                ocl_source = f"clinfo:{line}"
                                break
            except Exception:
                pass
        if ocl_source is None and os.environ.get("RUSTICL_ENABLE", "").strip():
            ocl_source = f"RUSTICL_ENABLE={os.environ['RUSTICL_ENABLE'].strip()}"
        if ocl_source is None:
            raw_dev = os.environ.get("QRACK_OCL_DEFAULT_DEVICE", "").strip()
            if raw_dev:
                try:
                    if int(raw_dev) >= 0:
                        ocl_source = f"QRACK_OCL_DEFAULT_DEVICE={raw_dev}"
                except ValueError:
                    pass
        if ocl_source is not None:
            gpus.append(
                {
                    "vendor": "opencl",
                    "name": ocl_source,
                    "vram_total_mb": None,
                    "vram_used_mb": 0.0,
                }
            )

    return {
        "cpu_logical_cores": cpu_cores,
        "ram_total_mb": ram_total_mb,
        "ram_available_mb": ram_avail_mb,
        "has_gpu": bool(gpus),
        "gpus": gpus,
        "vram_total_mb": vram_total_mb,
        "vram_used_mb": vram_used_mb,
    }


def current_peak_rss_mb() -> float:
    """Return peak resident set size in MiB (Linux ru_maxrss is in KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru) / 1024.0, 2)


# --------------------------------------------------------------------------- autoscaling & ACE patch guard (no pyqrack import)
def _max_qb_for_mb(mb: float, amp_bytes: int = 8) -> int:
    amps = max(1.0, (max(1.0, float(mb)) * 1024.0 * 1024.0) / float(amp_bytes))
    return max(16, min(36, int(math.floor(math.log2(amps)))))


def estimate_ace_patch_stats(
    nq: int,
    lrc: int,
    lrr: int,
    is_1d_chain: bool,
    amp_bytes: int = 8,
) -> tuple[int, int, float]:
    """Pure-arithmetic estimate of ``(n_patches, max_patch_qb, est_dense_mb)`` for ``QrackAceBackend``."""
    n = max(1, int(nq))
    c = max(1, int(lrc))
    r = max(1, int(lrr))
    if is_1d_chain:
        stride = max(1, c + 1)
        n_patches = int(math.ceil(n / stride))
        max_q = min(n, c + 2)
        est_mb = float(n_patches) * ((1 << max_q) * amp_bytes) / (1024.0 * 1024.0)
        return n_patches, max_q, est_mb

    # Mirrors QrackAceBackend._factor_width(nq)
    col_len = max(1, int(math.floor(math.sqrt(n))))
    row_len = max(1, int(math.ceil(n / col_len)))
    n_patches = int(math.ceil(row_len / max(1, c + 1)) * math.ceil(col_len / max(1, r + 1)))
    max_q = min(n, (c + 2) * (r + 2))
    # Approximate upper-bound dense allocation (assume ~half interior max patches, at least 1)
    max_count = max(1, n_patches // 2) if n_patches > 2 else 1
    est_mb = float(max_count) * ((1 << min(max_q, 40)) * amp_bytes) / (1024.0 * 1024.0)
    return n_patches, max_q, est_mb


def plan_ace_geometry(
    nq: int,
    topology: str = "NL",
    lrc: int = 4,
    lrr: int = 4,
    ace_layout: str = "auto",
    max_patch_qb: int = 20,
) -> dict[str, Any]:
    """Resolve safe ``QrackAceBackend`` layout and clamp patch widths to ``<= max_patch_qb``.

    Prevents the 2D ``(lrc + 2) * (lrr + 2) = 36``-qubit (~541 GiB) patch explosion
    when ``(4, 4)`` is used on wide NL/1D lattices, and aligns ``NL``/``1D`` layouts
    1-to-1 with ``partition_graph_for_ace`` contiguous spatial patches.
    """
    topo = normalize_topology(topology)
    layout_req = str(ace_layout or "auto").strip().lower()
    cap = max(6, int(max_patch_qb))
    if layout_req == "1d_partitioned":
        is_1d = True
    elif layout_req == "2d":
        is_1d = False
    elif layout_req == "auto":
        is_1d = topo in {"1D", "NL"}
    else:
        raise ValueError(f"Unsupported ace_layout '{ace_layout}'. Expected 'auto', '1d_partitioned', or '2d'.")

    eff_lrc = max(2, int(lrc))
    eff_lrr = 1 if is_1d else max(2, int(lrr))
    clamped = False

    if is_1d:
        max_lrc = max(2, cap - 2)
        if eff_lrc > max_lrc:
            eff_lrc = max_lrc
            clamped = True
        eff_lrr = 1
    else:
        while (eff_lrc + 2) * (eff_lrr + 2) > cap and (eff_lrc > 2 or eff_lrr > 2):
            if eff_lrc >= eff_lrr and eff_lrc > 2:
                eff_lrc -= 1
            elif eff_lrr > 2:
                eff_lrr -= 1
            clamped = True
        if (eff_lrc + 2) * (eff_lrr + 2) > cap:
            is_1d = True
            eff_lrc = max(2, cap - 2)
            eff_lrr = 1
            clamped = True

    n_patches, est_max_q, est_dense_mb = estimate_ace_patch_stats(nq, eff_lrc, eff_lrr, is_1d)
    patch_size = (eff_lrc + 1) if is_1d else max(2, (eff_lrc + 1) * (eff_lrr + 1))
    return {
        "ace_layout": "1d_partitioned" if is_1d else "2d",
        "is_1d_chain": is_1d,
        "lrc": int(eff_lrc),
        "lrr": int(eff_lrr),
        "patch_size": int(patch_size),
        "est_patches": int(n_patches),
        "est_max_patch_qb": int(est_max_q),
        "est_dense_mb": round(float(est_dense_mb), 4),
        "clamped": bool(clamped),
    }


def plan_resource_profile(
    hw: dict[str, Any] | None = None,
    force_cpu: bool = False,
    quick_demo: bool = False,
    workers_override: int = 0,
    max_paging_qb_override: int | None = None,
    max_alloc_qb_override: int | None = None,
    max_alloc_mb_override: int | None = None,
) -> dict[str, Any]:
    """Auto-size RAM/VRAM budgets, ``QRACK_*`` ceilings, ACE geometry, and parallel workers.

    Does NOT import ``pyqrack`` so it is safe to call from Cell 0 or the coordinator.
    """
    info = probe_hardware_resources() if hw is None else hw
    cpu_cores = max(1, int(info.get("cpu_logical_cores") or 1))
    ram_total_mb = float(info.get("ram_total_mb") or 8192.0)
    ram_avail_mb = float(info.get("ram_available_mb") or ram_total_mb)
    has_gpu = bool(info.get("has_gpu")) and not bool(force_cpu)

    vram_total_mb = float(info.get("vram_total_mb") or 0.0) if has_gpu else 0.0
    vram_free_mb = 0.0
    if has_gpu:
        gpus = info.get("gpus") or []
        if gpus:
            vram_free_mb = max(
                float(g.get("vram_free_mb") or (float(g.get("vram_total_mb") or 0.0) - float(g.get("vram_used_mb") or 0.0)))
                for g in gpus
                if isinstance(g, dict)
            )
        if vram_free_mb <= 0.0:
            vram_free_mb = vram_total_mb

    has_known_vram = has_gpu and vram_free_mb > 0.0
    ram_budget_mb = ram_avail_mb * 0.75
    vram_budget_mb = (vram_free_mb * 0.80) if has_known_vram else 0.0
    effective_budget_mb = min(ram_budget_mb, vram_budget_mb) if has_known_vram else ram_budget_mb
    per_worker_overhead_mb = 450.0 if has_gpu else 128.0

    # Tier classification
    if has_gpu:
        if vram_total_mb >= 60 * 1024:
            tier = "gpu_ultra_80g"
        elif vram_total_mb >= 32 * 1024:
            tier = "gpu_ultra"
        elif vram_total_mb >= 18 * 1024:
            tier = "gpu_high"
        elif vram_total_mb >= 10 * 1024:
            tier = "gpu_mid"
        else:
            tier = "gpu_entry"
    else:
        if ram_total_mb >= 24 * 1024 and cpu_cores >= 8:
            tier = "cpu_high"
        elif ram_total_mb >= 8 * 1024:
            tier = "cpu_mid"
        else:
            tier = "cpu_low"

    default_gpu_qb = min(30, _max_qb_for_mb(vram_budget_mb)) if has_known_vram else min(28, _max_qb_for_mb(ram_budget_mb))
    default_cpu_qb = min(30, _max_qb_for_mb(ram_budget_mb))
    qrack_max_paging_qb = int(max_paging_qb_override) if max_paging_qb_override else default_gpu_qb
    qrack_max_alloc_qb = int(max_alloc_qb_override) if max_alloc_qb_override else qrack_max_paging_qb
    qrack_max_cpu_qb = default_cpu_qb
    qrack_max_alloc_mb = int(max_alloc_mb_override) if max_alloc_mb_override else int(min(effective_budget_mb, 65536.0))

    if tier in {"gpu_ultra_80g", "gpu_ultra", "gpu_high"}:
        max_patch_qb = 20
        ace_lrc_1d = 10
        ace_lrc_nl = 12
    elif tier in {"gpu_mid", "gpu_entry"}:
        max_patch_qb = 18
        ace_lrc_1d = 10
        ace_lrc_nl = 10
    else:
        max_patch_qb = 16
        ace_lrc_1d = 8
        ace_lrc_nl = 8

    cpu_limit = min(12, max(1, cpu_cores - 1) if cpu_cores >= 4 else max(1, cpu_cores))
    if has_gpu:
        if has_known_vram:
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
                min(cpu_limit, max(1, int(ram_budget_mb // 768.0))),
            )
    else:
        recommended_workers = max(
            1,
            min(cpu_limit, max(1, int(ram_budget_mb // 512.0))),
        )
    if quick_demo:
        recommended_workers = min(recommended_workers, 6)
    if int(workers_override) > 0:
        recommended_workers = int(workers_override)

    if has_gpu:
        tier_gpu_cap = {
            "gpu_ultra_80g": 6,
            "gpu_ultra": 5,
            "gpu_high": 4,
            "gpu_mid": 3,
            "gpu_entry": 2,
        }.get(tier, 2)
        recommended_gpu_workers = max(1, min(int(recommended_workers), tier_gpu_cap))
    else:
        recommended_gpu_workers = 0

    max_exact_lc_qubits = min(qrack_max_paging_qb, 28)
    lc_he_max_p = 4 if max_exact_lc_qubits < 35 else 5

    return {
        "tier": tier,
        "use_gpu": has_gpu,
        "cpu_logical_cores": cpu_cores,
        "ram_total_mb": round(ram_total_mb, 2),
        "ram_available_mb": round(ram_avail_mb, 2),
        "vram_total_mb": round(vram_total_mb, 2),
        "vram_free_mb": round(vram_free_mb, 2),
        "ram_budget_mb": round(ram_budget_mb, 2),
        "vram_budget_mb": round(vram_budget_mb, 2),
        "effective_budget_mb": round(effective_budget_mb, 2),
        "per_worker_overhead_mb": per_worker_overhead_mb,
        "qrack_max_paging_qb": qrack_max_paging_qb,
        "qrack_max_alloc_qb": qrack_max_alloc_qb,
        "qrack_max_cpu_qb": qrack_max_cpu_qb,
        "qrack_max_alloc_mb": qrack_max_alloc_mb,
        "max_patch_qb": max_patch_qb,
        "max_exact_lc_qubits": int(max_exact_lc_qubits),
        "lc_he_max_p": int(lc_he_max_p),
        "ace_lrc_1d": ace_lrc_1d,
        "ace_lrc_nl": ace_lrc_nl,
        "recommended_workers": int(recommended_workers),
        "recommended_gpu_workers": int(recommended_gpu_workers),
    }


def estimate_task_memory_mb(cfg: dict[str, Any], use_gpu: bool = True) -> float:
    """Estimate peak worker memory footprint (MiB) including runtime overhead."""
    overhead = 450.0 if use_gpu else 128.0
    backend = str(cfg.get("backend", "exact")).lower()
    topo = str(cfg.get("topology", "1D")).upper()
    nq = int(cfg.get("nq") or (156 if topo in {"NL", "HE", "SQ"} else 100))
    p = max(1, int(cfg.get("p") or 3))

    if backend in {"exact", "sdrp"}:
        sv_mb = ((1 << min(nq, 34)) * 8) / (1024.0 * 1024.0)
        return round(overhead + sv_mb * 1.5, 2)

    if backend == "lightcone":
        if topo == "1D":
            cone_q = min(nq, 2 * p + 2)
        else:
            # Conservative bound for Heavy-Hex / bounded-degree NL
            cone_q = min(nq, 2 + 4 * p + max(0, p - 1) * 4)
        sv_mb = ((1 << min(cone_q, 30)) * 8) / (1024.0 * 1024.0)
        return round(overhead + sv_mb * 1.5, 2)

    # ACE backend
    geom = plan_ace_geometry(
        nq=nq,
        topology=topo,
        lrc=int(cfg.get("ace_lrc") or 4),
        lrr=int(cfg.get("ace_lrr") or 4),
        ace_layout=str(cfg.get("ace_layout") or "auto"),
        max_patch_qb=int(cfg.get("ace_max_patch_qb") or 20),
    )
    return round(overhead + float(geom["est_dense_mb"]) * 1.5, 2)


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def introspect_pyqrack_api() -> dict[str, Any]:
    pq = import_pyqrack()
    sim_cls = pq.QrackSimulator
    ace_cls = getattr(pq, "QrackAceBackend", None)
    params = list(inspect.signature(sim_cls.__init__).parameters.keys())
    convention = "camelCase" if "qubitCount" in params else "snake_case"
    return {
        "pyqrack_version": getattr(pq, "__version__", "unknown"),
        "param_convention": convention,
        "sim_init_params": params,
        "ace_init_params": (
            list(inspect.signature(ace_cls.__init__).parameters.keys())
            if ace_cls is not None
            else []
        ),
        "has_QrackAceBackend": ace_cls is not None,
    }


def _resolve_is_opencl(is_opencl: bool | None) -> bool:
    if is_opencl is not None:
        return bool(is_opencl)
    if os.environ.get("LRQAOA_USE_CPU", "0") == "1":
        return False
    dev = os.environ.get("QRACK_OCL_DEFAULT_DEVICE")
    if dev is not None and str(dev).strip() == "-1":
        return False
    return True


def make_qrack_simulator(
    qubit_count: int = -1,
    clone_sid: int = -1,
    is_opencl: bool | None = None,
    is_schmidt_decompose: bool = True,
    is_stabilizer_hybrid: bool = False,
    is_tensor_network: bool = False,
    is_cpu_gpu_hybrid: bool = True,
    is_binary_decision_tree: bool = False,
    is_paged: bool = True,
) -> Any:
    """Instantiate ``QrackSimulator`` across v1.x camelCase and v2.x snake_case APIs.

    When ``is_tensor_network=False`` on v2.x, constructs via ``init_count_type`` so
    ``QTensorNetwork`` cannot silently prune small rotation angles during exact runs.
    """
    pq = import_pyqrack()
    sim_cls = pq.QrackSimulator
    params = inspect.signature(sim_cls.__init__).parameters
    use_gpu = _resolve_is_opencl(is_opencl)

    if "qubitCount" in params:
        kw: dict[str, Any] = {
            "isOpenCL": use_gpu,
            "isGpu": use_gpu,
            "isSchmidtDecompose": bool(is_schmidt_decompose),
            "isStabilizerHybrid": bool(is_stabilizer_hybrid),
            "isTensorNetwork": bool(is_tensor_network),
            "isCpuGpuHybrid": bool(is_cpu_gpu_hybrid),
            "isBinaryDecisionTree": bool(is_binary_decision_tree),
        }
        if clone_sid > -1:
            kw["cloneSid"] = int(clone_sid)
        else:
            kw["qubitCount"] = int(qubit_count)
        return sim_cls(**_filter_kwargs(sim_cls.__init__, kw))

    # v2.x snake_case API
    if not is_tensor_network and clone_sid < 0:
        from pyqrack.qrack_system import Qrack  # noqa: PLC0415

        sim = sim_cls.__new__(sim_cls)
        sim.is_pure_stabilizer = False
        sim.sid = Qrack.qrack_lib.init_count_type(
            int(qubit_count),
            False,  # is_tensor_network OFF
            False,  # is_schmidt_decompose_multi
            bool(is_schmidt_decompose),
            bool(is_stabilizer_hybrid),
            bool(is_binary_decision_tree),
            bool(is_paged),
            False,  # is_noisy
            bool(is_cpu_gpu_hybrid),
            bool(use_gpu),
            bool(os.environ.get("PYQRACK_HOST_POINTER_DEFAULT_ON")),
            False,  # is_sparse
        )
        sim._throw_if_error()
        return sim

    kw = {
        "is_gpu": use_gpu,
        "is_stabilizer_hybrid": bool(is_stabilizer_hybrid),
        "is_binary_decision_tree": bool(is_binary_decision_tree),
    }
    if clone_sid > -1:
        kw["clone_sid"] = int(clone_sid)
    else:
        kw["qubit_count"] = int(qubit_count)
    return sim_cls(**_filter_kwargs(sim_cls.__init__, kw))


def make_qrack_ace(
    qubit_count: int,
    long_range_columns: int = 4,
    long_range_rows: int = 4,
    is_1d_chain: bool = False,
    is_torus: bool = False,
    is_error_detection: bool = False,
    use_crossbars: bool = False,
    is_opencl: bool | None = None,
    sdrp: float | None = None,
    is_stabilizer_hybrid: bool = False,
) -> Any:
    """Instantiate ``QrackAceBackend`` with safe defaults (error detection OFF)."""
    pq = import_pyqrack()
    ace_cls = pq.QrackAceBackend
    params = inspect.signature(ace_cls.__init__).parameters
    use_gpu = _resolve_is_opencl(is_opencl)

    if "qubitCount" in params:
        kw: dict[str, Any] = {
            "qubitCount": int(qubit_count),
            "longRangeColumns": int(long_range_columns),
            "longRangeRows": int(long_range_rows),
            "is1DChain": bool(is_1d_chain),
            "isTorus": bool(is_torus),
            "isErrorDetection": bool(is_error_detection),
            "useCrossbars": bool(use_crossbars),
            "isOpenCL": use_gpu,
            "isGpu": use_gpu,
            "isStabilizerHybrid": bool(is_stabilizer_hybrid),
        }
    else:
        kw = {
            "qubit_count": int(qubit_count),
            "long_range_columns": int(long_range_columns),
            "long_range_rows": int(long_range_rows),
            "is_1d_chain": bool(is_1d_chain),
            "is_torus": bool(is_torus),
            "is_error_detection": bool(is_error_detection),
            "use_crossbars": bool(use_crossbars),
            "is_gpu": use_gpu,
            "is_stabilizer_hybrid": bool(is_stabilizer_hybrid),
        }

    ace = ace_cls(**_filter_kwargs(ace_cls.__init__, kw))
    if sdrp is not None and sdrp > 0.0 and hasattr(ace, "set_sdrp"):
        ace.set_sdrp(float(sdrp))
    return ace


# --------------------------------------------------------------------------- gate-level LR-QAOA circuit
def _apply_rzz(sim: Any, u: int, v: int, theta: float, pauli_z: Any) -> None:
    """Apply ``exp(-i (theta/2) Z_u Z_v)`` via ``CNOT(u,v) RZ(theta, v) CNOT(u,v)``."""
    sim.mcx([u], v)
    sim.r(pauli_z, float(theta), v)
    sim.mcx([u], v)


def apply_lrqaoa_circuit(
    sim: Any,
    edges_w: Sequence[tuple[int, int, float]],
    nq: int,
    betas: Sequence[float],
    gammas: Sequence[float],
    normalize_weights: bool = True,
    sign_parity: float = 1.0,
) -> int:
    """Execute literal Trotterized LR-QAOA circuit from ``|+>^{otimes nq}``.

    Each layer ``k in 0..p-1`` applies:
        - Problem unitary ``U_C(gamma_k)``: ``RZZ(2 * gamma_k * w_uv)`` per edge
        - Mixer unitary ``U_B(beta_k)``: ``RX(-2 * beta_k)`` per qubit

    Returns the number of logical 2-qubit ``RZZ`` gates applied.
    """
    pq = import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ

    for q in range(nq):
        sim.h(q)

    if normalize_weights and edges_w:
        max_w = max(abs(float(w)) for _, _, w in edges_w)
        if max_w <= 0.0:
            max_w = 1.0
    else:
        max_w = 1.0

    sp = float(sign_parity)
    n_rzz = 0
    for beta_k, gamma_k in zip(betas, gammas):
        g_scale = sp * 2.0 * float(gamma_k) / max_w
        for u, v, w in edges_w:
            if abs(w) > 1e-12:
                _apply_rzz(sim, int(u), int(v), g_scale * float(w), pauli_z)
                n_rzz += 1
        b_angle = sp * (-2.0) * float(beta_k)
        for q in range(nq):
            sim.r(pauli_x, b_angle, q)

    return n_rzz


# --------------------------------------------------------------------------- expectation & overflow-safe sampling
def exact_zz_expectation(sim: Any, u: int, v: int) -> float:
    """Return exact two-qubit correlator ``<Z_u Z_v>`` without shot noise."""
    pq = import_pyqrack()
    if hasattr(sim, "pauli_expectation"):
        val = float(sim.pauli_expectation([int(u), int(v)], [pq.Pauli.PauliZ, pq.Pauli.PauliZ]))
        if not math.isnan(val):
            return val
    # Fallback from joint probabilities via prob_perm
    p00 = float(sim.prob_perm([int(u), int(v)], [False, False]))
    p01 = float(sim.prob_perm([int(u), int(v)], [False, True]))
    p10 = float(sim.prob_perm([int(u), int(v)], [True, False]))
    p11 = float(sim.prob_perm([int(u), int(v)], [True, True]))
    return (p00 + p11) - (p01 + p10)


def exact_maxcut_expectation(sim: Any, G: nx.Graph, max_cut: float) -> tuple[float, float]:
    """Compute exact ``(E[C], E[r])`` via edge-by-edge ``<Z_u Z_v>`` correlators."""
    exp_cut = 0.0
    for u, v, w in graph_edge_list(G):
        zz = exact_zz_expectation(sim, u, v)
        exp_cut += w * 0.5 * (1.0 - zz)
    exp_r = exp_cut / float(max_cut) if max_cut > 0.0 else 0.0
    return float(exp_cut), float(exp_r)


def sample_bitstrings_uint8(
    sim: Any,
    nq: int,
    shots: int,
    is_ace: bool = False,
) -> np.ndarray:
    """Sample ``shots`` bitstrings into a ``(shots, nq)`` ``np.uint8`` array.

    For ``nq > 64`` or ``QrackAceBackend``, clones the state and reads ``m(q)``
    bit-by-bit to avoid the 64-bit integer shot-mask limit in ``measure_shots()``.
    """
    if shots <= 0:
        return np.empty((0, nq), dtype=np.uint8)

    if not is_ace and nq <= 64:
        raw = sim.measure_shots(list(range(nq)), int(shots))
        arr = np.empty((len(raw), nq), dtype=np.uint8)
        for s_idx, mask in enumerate(raw):
            m_int = int(mask)
            for q in range(nq):
                arr[s_idx, q] = (m_int >> q) & 1
        return arr

    # Overflow-safe cloning + bit-by-bit readout (also handles QrackAceBackend)
    arr = np.empty((shots, nq), dtype=np.uint8)
    for s_idx in range(shots):
        if is_ace:
            clone = sim.clone()
        else:
            clone = make_qrack_simulator(clone_sid=sim.sid)
        for q in range(nq):
            arr[s_idx, q] = 1 if clone.m(q) else 0
    return arr


def run_negative_control(
    G: nx.Graph,
    max_cut: float,
    shots: int = 1000,
    r_rand_threshold: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Negative control with uniformly random bitstrings confirming ``r_eff <= 0``."""
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(shots, G.number_of_nodes()), dtype=np.uint8)
    cuts = evaluate_cuts_uint8(bits, G)
    r_mean = float(cuts.mean() / max_cut) if max_cut > 0 else 0.0
    if r_rand_threshold is None:
        r_rand_threshold = analytical_random_stats(G, max_cut, shots)["threshold_3sigma"]
    r_eff = compute_r_eff(r_mean, r_rand_threshold)
    return {
        "r_mean": r_mean,
        "r_rand_threshold": float(r_rand_threshold),
        "r_eff": r_eff,
        "passes_negative_control": bool(r_eff <= 0.0),
    }


# --------------------------------------------------------------------------- Track 1: Exact & SDRP runner
def run_exact_qrack(
    G: nx.Graph,
    max_cut: float,
    p: int,
    delta_gamma: float,
    delta_beta: float | None = None,
    shots: int = 1000,
    sdrp: float | None = None,
    is_opencl: bool | None = None,
    normalize_weights: bool = True,
    sign_parity: float = 1.0,
    compute_shots: bool = True,
    return_samples: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact (or SDRP-truncated) gate-level LR-QAOA on ``QrackSimulator``."""
    nq = G.number_of_nodes()
    edges_w = graph_edge_list(G)
    betas, gammas = linear_ramp_schedule(p, delta_gamma, delta_beta)

    t0 = time.perf_counter()
    sim = make_qrack_simulator(
        qubit_count=nq,
        is_opencl=is_opencl,
        is_schmidt_decompose=True,
        is_stabilizer_hybrid=False,
        is_tensor_network=False,
    )
    if sdrp is not None and sdrp > 0.0 and hasattr(sim, "set_sdrp"):
        sim.set_sdrp(float(sdrp))

    n_rzz = apply_lrqaoa_circuit(
        sim,
        edges_w,
        nq,
        betas,
        gammas,
        normalize_weights=normalize_weights,
        sign_parity=sign_parity,
    )
    exp_cut, r_exact = exact_maxcut_expectation(sim, G, max_cut)
    wall_circuit = time.perf_counter() - t0

    r_shots = None
    r_best = None
    counts = None
    if compute_shots and shots > 0:
        bits = sample_bitstrings_uint8(sim, nq, shots, is_ace=False)
        cuts = evaluate_cuts_uint8(bits, G)
        r_shots = float(cuts.mean() / max_cut)
        r_best = float(cuts.max() / max_cut)
        if return_samples:
            counts = counts_from_uint8(bits)

    wall_total = time.perf_counter() - t0
    ana = analytical_random_stats(G, max_cut, shots if shots > 0 else 1000)
    r_eff_exact = compute_r_eff(r_exact, ana["threshold_3sigma"])
    r_eff_shots = compute_r_eff(r_shots, ana["threshold_3sigma"]) if r_shots is not None else None
    neg = run_negative_control(G, max_cut, shots if shots > 0 else 1000, ana["threshold_3sigma"], seed=seed)

    has_nan = bool(math.isnan(r_exact) or (r_shots is not None and math.isnan(r_shots)))
    out: dict[str, Any] = {
        "backend": "sdrp" if (sdrp is not None and sdrp > 0.0) else "exact",
        "nq": nq,
        "edges": len(edges_w),
        "p": int(p),
        "delta": float(delta_gamma),
        "delta_beta": float(delta_gamma if delta_beta is None else delta_beta),
        "sdrp": float(sdrp or 0.0),
        "shots": int(shots),
        "normalize_weights": bool(normalize_weights),
        "sign_parity": float(sign_parity),
        "n_rzz_gates": n_rzz,
        "n_2q_cx_equiv": 2 * n_rzz,
        "expected_cut": exp_cut,
        "r_exact": r_exact,
        "r_shots": r_shots,
        "r_best": r_best,
        "r_rand_mean": ana["mean"],
        "r_rand_sigma": ana["sigma_r"],
        "r_rand_3sigma": ana["threshold_3sigma"],
        "r_eff": r_eff_exact,
        "r_eff_exact": r_eff_exact,
        "r_eff_shots": r_eff_shots,
        "neg_control_r_eff": neg["r_eff"],
        "wall_circuit_s": round(wall_circuit, 6),
        "wall_time_s": round(wall_total, 6),
        "effective_2q_gates_per_s": round((2 * n_rzz) / max(wall_circuit, 1e-9), 2),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
    }
    if return_samples and counts is not None:
        out["samples"] = counts
    return out


# --------------------------------------------------------------------------- Track 2: Exact Light-Cone engine
_LC_SIM_CACHE: tuple[int, bool, Any] | None = None


def _clear_reusable_lc_simulator() -> None:
    """Release the single-entry light-cone simulator cache."""
    global _LC_SIM_CACHE
    _LC_SIM_CACHE = None


def _get_reusable_lc_simulator(k: int, is_opencl: bool) -> Any:
    """Return a clean ``|0>^k`` flat QEngine, reusing the cached simulator via ``reset_all()``."""
    global _LC_SIM_CACHE
    key_k = int(k)
    key_ocl = bool(is_opencl)
    if _LC_SIM_CACHE is not None and _LC_SIM_CACHE[0] == key_k and _LC_SIM_CACHE[1] == key_ocl:
        sim = _LC_SIM_CACHE[2]
        sim.reset_all()
        return sim
    # Drop the previous entry first so VRAM/RAM never accumulates across different k values.
    _LC_SIM_CACHE = None
    large = key_k > 26
    sim = make_qrack_simulator(
        qubit_count=key_k,
        is_opencl=key_ocl,
        is_schmidt_decompose=False,
        is_stabilizer_hybrid=False,
        is_tensor_network=False,
        is_cpu_gpu_hybrid=large,
        is_paged=large,
    )
    _LC_SIM_CACHE = (key_k, key_ocl, sim)
    return sim


def extract_edge_light_cone(
    G: nx.Graph,
    u: int,
    v: int,
    p: int,
    prune_outer_boundary: bool = True,
    return_distances: bool = False,
) -> tuple[Any, ...]:
    """Extract induced light-cone subgraph of edge ``(u, v)`` at LR-QAOA depth ``p``.

    Includes all vertices within shortest-path distance ``<= p`` from ``{u, v}``.
    Relabels ``u -> 0``, ``v -> 1``, and remaining vertices ``2..k-1``.

    When ``prune_outer_boundary=True``, omits edges whose endpoints are both at
    exact distance ``p`` (they commute with all inner gates and cancel in ``<Z_u Z_v>``).
    When ``return_distances=True``, returns ``(cone_edges, k, rdist)`` where ``rdist``
    maps each relabeled qubit ``0..k-1`` to its shortest-path distance from ``{0, 1}``.
    """
    u_i, v_i = int(u), int(v)
    dist: dict[int, int] = {u_i: 0, v_i: 0}
    queue = collections.deque([u_i, v_i])
    while queue:
        node = queue.popleft()
        d = dist[node]
        if d >= p:
            continue
        for nbr in G.neighbors(node):
            nb = int(nbr)
            if nb not in dist:
                dist[nb] = d + 1
                queue.append(nb)

    relabel: dict[int, int] = {u_i: 0, v_i: 1}
    next_id = 2
    for node in sorted(dist.keys()):
        if node not in relabel:
            relabel[node] = next_id
            next_id += 1

    cone_edges: list[tuple[int, int, float]] = []
    for a, b, data in G.edges(data=True):
        ai, bi = int(a), int(b)
        if ai in dist and bi in dist:
            if prune_outer_boundary and dist[ai] == p and dist[bi] == p:
                continue
            ra, rb = relabel[ai], relabel[bi]
            if ra > rb:
                ra, rb = rb, ra
            cone_edges.append((ra, rb, float(data.get("weight", 1.0))))
    cone_edges.sort()
    k = len(relabel)
    if return_distances:
        rdist = [0] * k
        for node, d_val in dist.items():
            rdist[relabel[node]] = int(d_val)
        return cone_edges, k, tuple(rdist)
    return cone_edges, k


def _eval_light_cone_task(args: tuple[Any, ...]) -> tuple[Any, float]:
    if len(args) >= 10:
        key, cone_edges, k, betas, gammas, normalize_w, max_w, is_opencl, sign_parity, rdist = args[:10]
    else:
        key, cone_edges, k, betas, gammas, normalize_w, max_w, is_opencl, sign_parity = args[:9]
        rdist = None

    sim = _get_reusable_lc_simulator(int(k), bool(is_opencl))
    pq = import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ
    use_phase_parity = hasattr(sim, "phase_parity")

    for q in range(k):
        sim.h(q)
    scale_denom = max_w if normalize_w else 1.0
    sp = float(sign_parity)
    n_layers = len(betas)
    for layer_idx, (beta_k, gamma_k) in enumerate(zip(betas, gammas)):
        g_scale = sp * 2.0 * float(gamma_k) / scale_denom
        b_angle = sp * (-2.0) * float(beta_k)
        if rdist is not None:
            rem = n_layers - layer_idx
            cut_d = rem - 1
            for a, b, w in cone_edges:
                if abs(w) > 1e-12 and (rdist[a] <= cut_d or rdist[b] <= cut_d):
                    angle = g_scale * float(w)
                    if use_phase_parity:
                        sim.phase_parity(angle, [a, b])
                    else:
                        _apply_rzz(sim, a, b, angle, pauli_z)
            for q in range(k):
                if rdist[q] <= cut_d:
                    sim.r(pauli_x, b_angle, q)
        else:
            for a, b, w in cone_edges:
                if abs(w) > 1e-12:
                    angle = g_scale * float(w)
                    if use_phase_parity:
                        sim.phase_parity(angle, [a, b])
                    else:
                        _apply_rzz(sim, a, b, angle, pauli_z)
            for q in range(k):
                sim.r(pauli_x, b_angle, q)
    zz = exact_zz_expectation(sim, 0, 1)
    return key, float(zz)


def run_light_cone_qrack(
    G: nx.Graph,
    max_cut: float,
    p: int,
    delta_gamma: float,
    delta_beta: float | None = None,
    workers: int = 1,
    is_opencl: bool | None = None,
    normalize_weights: bool = False,
    sign_parity: float = 1.0,
    prune_outer_boundary: bool = True,
    max_cone_qubits: int = 30,
    gpu_threshold_qb: int = 20,
) -> dict[str, Any]:
    """Compute exact noiseless ``E[r]`` via per-edge light-cone decomposition.

    Uses flat ``QEngine`` statevectors reused via ``reset_all()``, native
    single-pass ``phase_parity`` gates, and Heisenberg causal layer pruning.
    Cones strictly smaller than ``gpu_threshold_qb`` run on CPU (parallelized
    across ``workers``); larger cones execute serially in-process on a single
    persistent GPU simulator to prevent OpenCL context thrashing.
    """
    t0 = time.perf_counter()
    edges_w = graph_edge_list(G)
    global_max_w = max((abs(w) for _, _, w in edges_w), default=1.0) or 1.0
    betas, gammas = linear_ramp_schedule(p, delta_gamma, delta_beta)
    allow_gpu = _resolve_is_opencl(is_opencl)
    gpu_thresh = int(gpu_threshold_qb)

    # Deduplicate isomorphic weighted edge light cones for substantial speedups.
    edge_keys: list[tuple[float, Any]] = []
    unique_tasks: dict[Any, tuple[Any, ...]] = {}
    cone_sizes: list[int] = []
    cpu_cones = 0
    gpu_cones = 0
    max_k = 0
    for u, v, w in edges_w:
        cone_edges, k, rdist = extract_edge_light_cone(
            G, u, v, p, prune_outer_boundary=prune_outer_boundary, return_distances=True
        )
        cone_sizes.append(k)
        if k > max_k:
            max_k = k
        if k > max_cone_qubits:
            raise MemoryError(
                f"Light-cone for edge ({u}, {v}) at p={p} requires {k} qubits > max_cone_qubits={max_cone_qubits}."
            )
        canon = (k, rdist, tuple((a, b, round(ew, 12)) for a, b, ew in cone_edges))
        edge_keys.append((w, canon))
        if canon not in unique_tasks:
            task_is_opencl = bool(allow_gpu and k >= gpu_thresh)
            if task_is_opencl:
                gpu_cones += 1
            else:
                cpu_cones += 1
            unique_tasks[canon] = (
                canon,
                cone_edges,
                k,
                betas.tolist(),
                gammas.tolist(),
                bool(normalize_weights),
                global_max_w,
                task_is_opencl,
                float(sign_parity),
                rdist,
            )

    zz_cache: dict[Any, float] = {}
    cpu_tasks = sorted((t for t in unique_tasks.values() if not t[7]), key=lambda t: int(t[2]))
    gpu_tasks = sorted((t for t in unique_tasks.values() if t[7]), key=lambda t: int(t[2]))

    try:
        if cpu_tasks:
            if workers > 1 and len(cpu_tasks) > 1:
                ctx = multiprocessing.get_context("spawn")
                with concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(int(workers), len(cpu_tasks)),
                    mp_context=ctx,
                ) as ex:
                    for key, zz in ex.map(_eval_light_cone_task, cpu_tasks):
                        zz_cache[key] = zz
            else:
                for task in cpu_tasks:
                    key, zz = _eval_light_cone_task(task)
                    zz_cache[key] = zz

        # Always execute GPU cones serially in-process so a single OpenCL simulator is reused via reset_all().
        for task in gpu_tasks:
            key, zz = _eval_light_cone_task(task)
            zz_cache[key] = zz
    finally:
        _clear_reusable_lc_simulator()

    exp_cut = 0.0
    for w, key in edge_keys:
        exp_cut += w * 0.5 * (1.0 - zz_cache[key])
    exp_r = exp_cut / float(max_cut) if max_cut > 0.0 else 0.0
    wall_s = time.perf_counter() - t0
    ana = analytical_random_stats(G, max_cut, 1000)
    r_eff = compute_r_eff(exp_r, ana["threshold_3sigma"])

    return {
        "backend": "lightcone",
        "nq": G.number_of_nodes(),
        "total_edges": len(edges_w),
        "unique_cones": len(unique_tasks),
        "cpu_cones": int(cpu_cones),
        "gpu_cones": int(gpu_cones),
        "gpu_threshold_qb": gpu_thresh,
        "p": int(p),
        "delta": float(delta_gamma),
        "delta_beta": float(delta_gamma if delta_beta is None else delta_beta),
        "normalize_weights": bool(normalize_weights),
        "prune_outer_boundary": bool(prune_outer_boundary),
        "max_cone_qubits_seen": int(max_k),
        "mean_cone_qubits": round(float(np.mean(cone_sizes)) if cone_sizes else 0.0, 2),
        "expected_cut": float(exp_cut),
        "r_exact": float(exp_r),
        "r_eff": r_eff,
        "r_eff_exact": r_eff,
        "r_eff_shots": None,
        "r_rand_3sigma": ana["threshold_3sigma"],
        "workers": int(workers),
        "wall_time_s": round(wall_s, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if math.isnan(exp_r) else "ok",
    }


def verify_table2_bulk_lightcone(
    n_draws: int = 24,
    seed: int = 42,
    is_opencl: bool = False,
    p: int = 3,
    delta: float = 1.0,
) -> dict[str, Any]:
    """Estimate bulk Heavy-Hex Table 2 expectation over random weights in ``{0.1, 0.2, 0.3, 0.5, 1.0}``."""
    from lrqaoa_io import make_heavy_hex_graph  # noqa: PLC0415

    G_he, _, _ = make_heavy_hex_graph(5, unit_weight=True)
    bulk_edge = max(G_he.edges(), key=lambda e: extract_edge_light_cone(G_he, e[0], e[1], p)[1])
    base_edges, k, rdist = extract_edge_light_cone(
        G_he, bulk_edge[0], bulk_edge[1], p, return_distances=True
    )
    betas, gammas = linear_ramp_schedule(p, delta)
    rng = np.random.default_rng(seed)
    weight_pool = np.array([0.1, 0.2, 0.3, 0.5, 1.0], dtype=np.float64)

    edge_rs: list[float] = []
    num_acc = 0.0
    den_acc = 0.0
    try:
        for idx in range(max(1, int(n_draws))):
            drawn = rng.choice(weight_pool, size=len(base_edges))
            w_edges = [(a, b, float(w)) for (a, b, _), w in zip(base_edges, drawn)]
            target_w = next(w for a, b, w in w_edges if (a == 0 and b == 1) or (a == 1 and b == 0))
            _, zz = _eval_light_cone_task(
                (idx, w_edges, k, betas.tolist(), gammas.tolist(), False, 1.0, bool(is_opencl), 1.0, rdist)
            )
            edge_r = 0.5 * (1.0 - zz)
            edge_rs.append(float(edge_r))
            num_acc += target_w * edge_r
            den_acc += target_w
    finally:
        _clear_reusable_lc_simulator()

    mean_r = float(num_acc / den_acc) if den_acc > 0 else float(np.mean(edge_rs))
    se_r = float(np.std(edge_rs, ddof=1) / math.sqrt(len(edge_rs))) if len(edge_rs) > 1 else 0.0
    table2_ref = 0.7668
    return {
        "topology": "Heavy-Hex bulk",
        "p": int(p),
        "delta": float(delta),
        "cone_qubits": int(k),
        "n_draws": int(n_draws),
        "mean_r": round(mean_r, 6),
        "unweighted_mean_r": round(float(np.mean(edge_rs)), 6),
        "se_r": round(se_r, 6),
        "table2_ref": table2_ref,
        "diff_vs_table2": round(mean_r - table2_ref, 6),
    }


# --------------------------------------------------------------------------- Track 3: Spatial partitioning & ACE
def _count_cut_edges(edges: Sequence[tuple[int, int]], pos: dict[int, int], patch_size: int) -> int:
    return sum(1 for u, v in edges if (pos[u] // patch_size) != (pos[v] // patch_size))


def partition_graph_for_ace(
    G: nx.Graph,
    topology: str = "NL",
    patch_size: int = 16,
    two_opt_passes: int = 3,
) -> dict[str, Any]:
    """Build spatially localized node ordering minimizing inter-patch coupler cuts."""
    topo = normalize_topology(topology)
    nodes = sorted(int(n) for n in G.nodes())
    nq = len(nodes)
    edges = [(int(u), int(v)) for u, v in G.edges()]
    ps = max(2, int(patch_size))

    if topo in {"1D", "FC"} or nq <= ps or not edges:
        perm = {n: i for i, n in enumerate(nodes)}
        inv = list(nodes)
        cuts = _count_cut_edges(edges, perm, ps)
        return {
            "perm": perm,
            "inv_perm": inv,
            "patch_size": ps,
            "cut_edges": cuts,
            "total_edges": len(edges),
            "cut_fraction": round(cuts / max(1, len(edges)), 4),
            "method": "identity",
        }

    # Candidate 1: BFS ordering from minimum-degree peripheral node
    start = min(nodes, key=lambda n: G.degree(n))
    bfs_order: list[int] = []
    seen: set[int] = set()
    for seed_node in [start] + nodes:
        if seed_node in seen:
            continue
        q = collections.deque([seed_node])
        seen.add(seed_node)
        while q:
            cur = q.popleft()
            bfs_order.append(cur)
            for nb in sorted(G.neighbors(cur), key=lambda x: G.degree(x)):
                nbi = int(nb)
                if nbi not in seen:
                    seen.add(nbi)
                    q.append(nbi)

    candidates: list[tuple[str, list[int]]] = [("bfs", bfs_order)]

    # Candidate 2: Fiedler vector (spectral) ordering per connected component
    try:
        spec_order: list[int] = []
        for comp in nx.connected_components(G):
            sub_nodes = sorted(int(x) for x in comp)
            if len(sub_nodes) <= 2:
                spec_order.extend(sub_nodes)
                continue
            sub = G.subgraph(sub_nodes)
            fv = nx.fiedler_vector(sub, normalized=False, weight=None)
            ordered = [sub_nodes[i] for i in np.argsort(fv)]
            spec_order.extend(ordered)
        candidates.append(("spectral", spec_order))
    except Exception:
        pass

    # Candidate 3: Greedy region-growing (minimizes boundary perimeter on Heavy-Hex / 2D)
    unassigned = set(nodes)
    adj_set: dict[int, set[int]] = {n: {int(nb) for nb in G.neighbors(n)} for n in nodes}
    rg_order: list[int] = []
    while unassigned:
        seed_n = min(unassigned, key=lambda n: (len(adj_set[n] & unassigned), n))
        patch = [seed_n]
        patch_set = {seed_n}
        unassigned.remove(seed_n)
        while len(patch) < ps and unassigned:
            frontier: set[int] = set()
            for u in patch:
                frontier.update(adj_set[u] & unassigned)
            if not frontier:
                nxt = min(unassigned, key=lambda n: (len(adj_set[n] & unassigned), n))
            else:
                nxt = max(
                    frontier,
                    key=lambda n: (
                        len(adj_set[n] & patch_set),
                        -len(adj_set[n] & unassigned),
                        -n,
                    ),
                )
            patch.append(nxt)
            patch_set.add(nxt)
            unassigned.remove(nxt)
        rg_order.extend(patch)
    candidates.append(("region_grow", rg_order))

    # Candidate 4: 2D rectangular tiling for regular grid lattices (e.g., 120Q = 12x10 nighthawk-r1)
    if nodes == list(range(nq)):
        for n_rows in range(2, int(math.isqrt(nq)) + 1):
            if nq % n_rows != 0:
                continue
            n_cols = nq // n_rows
            for r_dim, c_dim in ((n_rows, n_cols), (n_cols, n_rows)):
                for tr in range(2, min(r_dim, ps) + 1):
                    tc = max(1, ps // tr)
                    if tc < 2 or tc > c_dim:
                        continue
                    tile_order: list[int] = []
                    for rb in range(0, r_dim, tr):
                        for cb in range(0, c_dim, tc):
                            for r in range(rb, min(r_dim, rb + tr)):
                                for c in range(cb, min(c_dim, cb + tc)):
                                    tile_order.append(r * c_dim + c)
                    if len(tile_order) == nq:
                        candidates.append((f"tile_2d_{tr}x{tc}", tile_order))

    best_name, best_order = min(
        candidates,
        key=lambda item: _count_cut_edges(edges, {n: i for i, n in enumerate(item[1])}, ps),
    )

    pos = {n: i for i, n in enumerate(best_order)}
    order = list(best_order)
    adj: dict[int, list[int]] = {n: [int(nb) for nb in G.neighbors(n)] for n in nodes}

    # Multi-patch boundary 2-opt refinement across any cut edge (u, v) with patch(u) != patch(v)
    for _ in range(max(0, int(two_opt_passes))):
        improved = False
        for u, v in edges:
            pu = pos[u] // ps
            pv = pos[v] // ps
            if pu == pv:
                continue
            pb_start = pv * ps
            pb_end = min(nq, pb_start + ps)
            u_in_pu = sum(1 for nb in adj[u] if pos[nb] // ps == pu)
            u_in_pv = sum(1 for nb in adj[u] if pos[nb] // ps == pv)
            if u_in_pv <= u_in_pu:
                continue
            best_gain = 0
            best_w = -1
            for iw in range(pb_start, pb_end):
                w = order[iw]
                w_in_pv = sum(1 for nb in adj[w] if pos[nb] // ps == pv)
                w_in_pu = sum(1 for nb in adj[w] if pos[nb] // ps == pu)
                gain = (u_in_pv - u_in_pu) + (w_in_pu - w_in_pv)
                if w in adj_set[u]:
                    gain -= 2
                if gain > best_gain:
                    best_gain = gain
                    best_w = w
            if best_gain > 0 and best_w != -1:
                iu, iw = pos[u], pos[best_w]
                order[iu], order[iw] = best_w, u
                pos[u], pos[best_w] = iw, iu
                improved = True
        if not improved:
            break

    cuts = _count_cut_edges(edges, pos, ps)
    return {
        "perm": pos,
        "inv_perm": order,
        "patch_size": ps,
        "cut_edges": cuts,
        "total_edges": len(edges),
        "cut_fraction": round(cuts / max(1, len(edges)), 4),
        "method": best_name,
    }


def run_ace_qrack(
    G: nx.Graph,
    max_cut: float,
    p: int,
    delta_gamma: float,
    delta_beta: float | None = None,
    topology: str = "NL",
    shots: int = 1000,
    long_range_columns: int = 4,
    long_range_rows: int = 4,
    ace_layout: str = "auto",
    max_patch_qb: int = 20,
    sdrp: float | None = None,
    is_opencl: bool | None = None,
    normalize_weights: bool = True,
    sign_parity: float = 1.0,
    return_samples: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run patched ``QrackAceBackend`` LR-QAOA with safe defaults and overflow-safe sampling."""
    topo = normalize_topology(topology)
    nq = G.number_of_nodes()
    geom = plan_ace_geometry(
        nq=nq,
        topology=topo,
        lrc=long_range_columns,
        lrr=long_range_rows,
        ace_layout=ace_layout,
        max_patch_qb=max_patch_qb,
    )
    eff_lrc = geom["lrc"]
    eff_lrr = geom["lrr"]
    is_1d = geom["is_1d_chain"]
    part = partition_graph_for_ace(G, topology=topo, patch_size=geom["patch_size"])
    perm = part["perm"]
    inv_perm = part["inv_perm"]

    relabeled_edges = [
        (perm[int(u)], perm[int(v)], float(d.get("weight", 1.0)))
        for u, v, d in G.edges(data=True)
    ]
    betas, gammas = linear_ramp_schedule(p, delta_gamma, delta_beta)

    t0 = time.perf_counter()
    ace = make_qrack_ace(
        qubit_count=nq,
        long_range_columns=eff_lrc,
        long_range_rows=eff_lrr,
        is_1d_chain=is_1d,
        is_torus=False,
        is_error_detection=False,
        use_crossbars=False,
        is_opencl=is_opencl,
        sdrp=sdrp,
    )
    actual_patch_sizes = [int(s.num_qubits()) for s in getattr(ace, "sim", [])]
    ace_num_patches = len(actual_patch_sizes) if actual_patch_sizes else geom["est_patches"]
    ace_max_patch_qb = max(actual_patch_sizes) if actual_patch_sizes else geom["est_max_patch_qb"]
    n_rzz = apply_lrqaoa_circuit(
        ace,
        relabeled_edges,
        nq,
        betas,
        gammas,
        normalize_weights=normalize_weights,
        sign_parity=sign_parity,
    )
    wall_circuit = time.perf_counter() - t0

    # Check for NaN propagation on marginal probabilities before sampling.
    has_nan = False
    try:
        probe_probs = [float(ace.prob(q)) for q in range(min(nq, 8))]
        has_nan = any(math.isnan(x) for x in probe_probs)
    except Exception:
        pass

    bits_perm = sample_bitstrings_uint8(ace, nq, shots, is_ace=True)
    # Unpermute columns back to original node labels 0..nq-1.
    bits = np.empty_like(bits_perm)
    for new_q, old_node in enumerate(inv_perm):
        bits[:, old_node] = bits_perm[:, new_q]

    cuts = evaluate_cuts_uint8(bits, G)
    r_shots = float(cuts.mean() / max_cut)
    r_best = float(cuts.max() / max_cut)
    has_nan = has_nan or math.isnan(r_shots)
    wall_total = time.perf_counter() - t0

    ana = analytical_random_stats(G, max_cut, shots)
    r_eff = compute_r_eff(r_shots, ana["threshold_3sigma"])
    neg = run_negative_control(G, max_cut, shots, ana["threshold_3sigma"], seed=seed)

    out: dict[str, Any] = {
        "backend": "ace",
        "topology": topo,
        "nq": nq,
        "edges": len(relabeled_edges),
        "p": int(p),
        "delta": float(delta_gamma),
        "delta_beta": float(delta_gamma if delta_beta is None else delta_beta),
        "sdrp": float(sdrp or 0.0),
        "ace_lrc": int(eff_lrc),
        "ace_lrr": int(eff_lrr),
        "ace_is_1d_chain": bool(is_1d),
        "ace_layout": geom["ace_layout"],
        "ace_num_patches": int(ace_num_patches),
        "ace_max_patch_qb": int(ace_max_patch_qb),
        "ace_clamped": bool(geom["clamped"]),
        "partition_method": part["method"],
        "partition_cut_edges": part["cut_edges"],
        "partition_cut_fraction": part["cut_fraction"],
        "shots": int(shots),
        "normalize_weights": bool(normalize_weights),
        "sign_parity": float(sign_parity),
        "n_rzz_gates": n_rzz,
        "n_2q_cx_equiv": 2 * n_rzz,
        "r_exact": None,
        "r_shots": r_shots,
        "r_best": r_best,
        "r_rand_mean": ana["mean"],
        "r_rand_sigma": ana["sigma_r"],
        "r_rand_3sigma": ana["threshold_3sigma"],
        "r_eff": r_eff,
        "r_eff_exact": None,
        "r_eff_shots": r_eff,
        "neg_control_r_eff": neg["r_eff"],
        "wall_circuit_s": round(wall_circuit, 6),
        "wall_time_s": round(wall_total, 6),
        "effective_2q_gates_per_s": round((2 * n_rzz) / max(wall_circuit, 1e-9), 2),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
    }
    if return_samples:
        out["samples"] = counts_from_uint8(bits)
    return out
