"""Backend registry and width-aware CPU/GPU router for architecture.squal."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from ..topology import BlockGraph, compute_elimination_schedule
from .base import BlockEngine, SeamCoupler, ShotBatchResult
from .seam_stitchers import (
    GhostLoomStitcher,
    HardCutStitcher,
    MeanFieldLoomStitcher,
    QrackBridgeStitcher,
)
from .separable import SeparableBlockBackend
from .sliding_window import SlidingWindowBackend

BACKEND_NAMES: Tuple[str, ...] = (
    "separable",
    "sliding_window",
    "exact_12q",
    "exact_16q",
    "exact_24q",
    "hard_cut",
    "mean_field_loom",
    "ghost_loom",
    "qrack_bridge",
)


def route_backend_and_device(
    graph: BlockGraph,
    requested_backend: Optional[str] = None,
    *,
    is_gpu: bool = False,
    window_qubits: Optional[int] = None,
    max_patch_blocks: int = 2,
) -> Dict[str, Any]:
    """Select backend and enforce hardware routing guard (<=16q CPU-pinned, >=24q GPU-eligible)."""
    sched = compute_elimination_schedule(graph)
    mpb = max(1, min(2, int(max_patch_blocks)))
    if requested_backend is None or requested_backend == "auto":
        backend = sched.recommended_backend
    else:
        backend = requested_backend.strip().lower()
    if backend not in BACKEND_NAMES:
        raise ValueError(f"Unknown backend {backend!r}. Valid: {BACKEND_NAMES}")

    if backend == "separable":
        eff_w = 8
    elif backend == "exact_12q":
        eff_w = 12
    elif backend == "exact_16q":
        eff_w = 16
    elif backend == "exact_24q":
        eff_w = 24
    elif backend == "sliding_window":
        if window_qubits is not None:
            eff_w = int(window_qubits)
        elif sched.min_exact_window_blocks == 2:
            eff_w = 16
        elif sched.min_exact_window_blocks == 3:
            eff_w = 24
        else:
            eff_w = max(12, sched.min_exact_window_qubits)
    elif backend == "ghost_loom":
        eff_w = 8 * mpb + 4
    elif backend in ("hard_cut", "mean_field_loom"):
        eff_w = 8 * mpb
    else:
        eff_w = 16

    if is_gpu and eff_w >= 24:
        eff_gpu = True
        reason = f"window={eff_w}q >= 24q: GPU/hybrid eligible"
    elif is_gpu:
        eff_gpu = False
        reason = f"hardware_guard: pinned {eff_w}q (<=20q patch) to CPU (avoids OpenCL launch overhead)"
    else:
        eff_gpu = False
        reason = "cpu_requested"

    return {
        "backend": backend,
        "window_qubits": eff_w,
        "effective_is_gpu": eff_gpu,
        "routing_reason": reason,
        "schedule": sched,
    }


def get_backend(
    name: str,
    *,
    fppow: int = 5,
    is_gpu: bool = False,
    bond_dim: int = 4,
    window_qubits: Optional[int] = None,
    max_patch_blocks: int = 2,
    device_id: Optional[int] = None,
) -> BlockEngine:
    """Instantiate a backend adapter by name."""
    key = name.strip().lower()
    if key == "separable":
        return SeparableBlockBackend(fppow=fppow, is_gpu=False, device_id=device_id)
    if key == "exact_12q":
        return SlidingWindowBackend(window_qubits=12, fppow=fppow, is_gpu=False, device_id=device_id)
    if key == "exact_16q":
        return SlidingWindowBackend(window_qubits=16, fppow=fppow, is_gpu=False, device_id=device_id)
    if key == "exact_24q":
        return SlidingWindowBackend(window_qubits=24, fppow=fppow, is_gpu=is_gpu, device_id=device_id)
    if key == "sliding_window":
        return SlidingWindowBackend(window_qubits=window_qubits, fppow=fppow, is_gpu=is_gpu, device_id=device_id)
    if key == "hard_cut":
        return HardCutStitcher(fppow=fppow, is_gpu=False, bond_dim=bond_dim, max_patch_blocks=max_patch_blocks)
    if key == "mean_field_loom":
        return MeanFieldLoomStitcher(fppow=fppow, is_gpu=False, bond_dim=bond_dim, max_patch_blocks=max_patch_blocks)
    if key == "ghost_loom":
        return GhostLoomStitcher(fppow=fppow, is_gpu=False, bond_dim=bond_dim, max_patch_blocks=max_patch_blocks)
    if key == "qrack_bridge":
        return QrackBridgeStitcher(bond_dim=bond_dim, fppow=fppow, is_gpu=False)
    raise ValueError(f"Unknown backend {name!r}. Valid: {BACKEND_NAMES}")


__all__ = [
    "BACKEND_NAMES",
    "BlockEngine",
    "SeamCoupler",
    "ShotBatchResult",
    "SeparableBlockBackend",
    "SlidingWindowBackend",
    "HardCutStitcher",
    "MeanFieldLoomStitcher",
    "GhostLoomStitcher",
    "QrackBridgeStitcher",
    "route_backend_and_device",
    "get_backend",
]
