#!/usr/bin/env python3
"""squale80_qrack.py: Exact physical-level PyQrack digital twin of Infleqtion's Sqale 80-qubit processor.

Reproduces the two 30-logical-qubit (80-physical-qubit) Instantaneous Quantum Polynomial-time
(IQP) demonstrations on Infleqtion's Sqale neutral-atom quantum processor reported in:

    D. C. Cole, E. Novakoski, R. Rines, B. Thotakura et al. (Infleqtion & JPMorganChase),
    "Logical IQP circuits with in-place entangling gates on a neutral atom quantum processor,"
    arXiv:2612.14493v1 (Dec 2026).

Architecture (following Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf):
  * Phase 1: Single-precision PyQrack (FPPOW=5, fp32 -> 512 KB / 16-qubit window),
             multi-process CPU/OpenCL worker pools, hardware planner (`plan --json`).
  * Phase 2: Causal-order 16-qubit sliding-window ("measure-and-recycle") engine for the
             open-1D-chain HGS circuit (constant 512 KB statevector for B=10..100+ blocks),
             plus 8-qubit separable fast path for State-Prep control and Mortgage-Pooling QUBO.
  * Phase 3: Bit-for-bit [[8,3,2]] stabilizer/logical conventions, Fig. 2 2x4 state-prep
             circuit (10 nearest-neighbor CZs), Appendix C double-CZ primitives (4 physical
             CZs per seam on j in {1,2,5,6}), Fig. 3 HGS circuit, and Fig. 6 compiled
             Mortgage-Pooling QUBO circuit + Eqs. (27)-(29) XORs + Appendix F LP/QUBO data.
  * Phase 4: Unified hardware-calibrated noise & loss model (SqaleNoiseParams) shared across
             all circuits without per-circuit retuning: prep loss (23.5% full-80 survival),
             2-qubit Rydberg CZ Pauli error (98.8% postselected fidelity), early-loss partner
             kicks, MCR loss (37.4%) + continuous Gaussian RZ dephasing (97.2%/98.2% Ramsey),
             and toggleable post-MCR thermal acceleration.
  * Phase 5: Raw 80-trit ({0,1,ERASED}) dataset logging (.npz), [[8,3,2]] strict + single-
             erasure sweep (r=0..B), [[16,6,4]] Tesseract decoder (L0Z0, L3Z0, L0Z1,
             L3Z0+L1Z1), exact O(B) transfer-matrix HGS support & 6LQ marginals, Robbins
             anytime-valid 95% CIs (Appendix H), and 10x10 stabilizer-failure correlations.
  * Phase 6: End-to-end validation harness (`validate`) comparing against all 8 Sqale targets.
  * Phase 7: Follow-on research extensions (`deconvolve`, `ft-prep`, `delayed-erasure`, `scale`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import functools
import importlib.util
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Configure compiled libqrack path BEFORE any worker imports pyqrack.
QRACK_LIB_PATH = os.environ.get("QRACK_LIB_PATH", "/usr/local/lib/qrack/libqrack_pinvoke.so")
if os.path.exists(QRACK_LIB_PATH):
    os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
_NO_ICD_DIR = os.path.join(tempfile.gettempdir(), "squale80_no_icd")
if "--cpu" in sys.argv:
    _parsed_w = 16
    for _i, _tok in enumerate(sys.argv):
        if _tok == "--window-qubits" and _i + 1 < len(sys.argv):
            try:
                _parsed_w = int(sys.argv[_i + 1])
            except ValueError:
                pass
        elif _tok.startswith("--window-qubits="):
            try:
                _parsed_w = int(_tok.split("=", 1)[1])
            except ValueError:
                pass
    _cpu_qb = str(max(18, _parsed_w + (1 if "ft-prep" in sys.argv else 0)))
    os.environ.setdefault("QRACK_MAX_CPU_QB", _cpu_qb)
    os.makedirs(_NO_ICD_DIR, exist_ok=True)
    os.environ.setdefault("OCL_ICD_VENDORS", _NO_ICD_DIR)

import numpy as np

# Lazy PyQrack globals: importing this module must NOT initialize an OpenCL context in
# the parent process, so spawned CPU/GPU workers can isolate their own environment.
Pauli = None  # type: ignore[assignment]
QrackSimulator = None  # type: ignore[assignment]
Qrack = None  # type: ignore[assignment]
HAVE_QRACK = importlib.util.find_spec("pyqrack") is not None
_QRACK_LOADED = False
_QRACK_ERR: Optional[Exception] = None
_CACHED_FPPOW: Optional[int] = None

# ---------------------------------------------------------------------------
# Constants: Physical encoding, circuit definitions, and Sqale targets
# ---------------------------------------------------------------------------

MIN_WINDOW_QUBITS = 8
MIN_HGS_WINDOW_QUBITS = 12
DEFAULT_WINDOW_QUBITS = 16
MAX_WINDOW_QUBITS = 32
_HGS_NON_SEAM_INDICES: Tuple[int, ...] = (0, 3, 4, 7)

ERASED = 2  # Trit encoding: 0, 1, ERASED=2
LOSS_ALIVE = -1
LOSS_PREP_L0 = 0
LOSS_PREP_L1 = 1
LOSS_PREP_L2 = 2
LOSS_MCR = 3
LOSS_INTERBLOCK = 4
LOSS_FT_CHECK = 5

LOSS_STAGE_NAMES = {
    LOSS_ALIVE: "alive",
    LOSS_PREP_L0: "prep_L0",
    LOSS_PREP_L1: "prep_L1",
    LOSS_PREP_L2: "prep_L2",
    LOSS_MCR: "mcr",
    LOSS_INTERBLOCK: "interblock_cz",
    LOSS_FT_CHECK: "ft_check",
}

# [[8,3,2]] code conventions (arXiv:2612.14493v1, Section II.2, Eqs. 3-14)
# Vertex j = 4*x + 2*y + z in F_2^3
LOGICAL_X_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3),  # Xbar_0
    (0, 1, 4, 5),  # Xbar_1
    (0, 2, 4, 6),  # Xbar_2
)
LOGICAL_Z_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 4),  # Zbar_0
    (0, 2),  # Zbar_1
    (0, 1),  # Zbar_2
)
Z_STABILIZER_SUPPORTS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7),  # S_Z,0
    (0, 1, 2, 3),              # S_Z,1
    (0, 1, 4, 5),              # S_Z,2
    (0, 2, 4, 6),              # S_Z,3
)

# Signed RZ phases in multiples of pi/4 (mod 8) on physical qubits 0..7
LOGICAL_Z_PHASES: Dict[int, Tuple[int, ...]] = {
    0: (4, 0, 0, 0, 4, 0, 0, 0),  # Z0 Z4
    1: (4, 0, 4, 0, 0, 0, 0, 0),  # Z0 Z2
    2: (4, 4, 0, 0, 0, 0, 0, 0),  # Z0 Z1
}
LOGICAL_CZ_PHASES: Dict[Tuple[int, int], Tuple[int, ...]] = {
    (0, 1): (-2, 0, 2, 0, 2, 0, -2, 0),   # S0^dg S2 S4 S6^dg
    (0, 2): (-2, 2, 0, 0, 2, -2, 0, 0),   # S0^dg S1 S4 S5^dg
    (1, 2): (-2, 2, 2, -2, 0, 0, 0, 0),   # S0^dg S1 S2 S3^dg
}
LOGICAL_CCZ_PHASES: Tuple[int, ...] = (1, -1, -1, 1, -1, 1, 1, -1)  # T0 T1^dg T2^dg T3 T4^dg T5 T6 T7^dg

# Exact Fig. 2 non-fault-tolerant |+++>_L preparation circuit compiled to native {H, CZ}
# on a 2x4 physical grid (10 nearest-neighbor CZs).
PREP_INIT_H: Tuple[int, ...] = (1, 2, 5, 6)
PREP_LAYER0_CZ: Tuple[Tuple[int, int], ...] = ((1, 2), (5, 6))
PREP_LAYER0_POST_H: Tuple[int, ...] = (2, 6, 0, 3, 4, 7)
PREP_LAYER1_CZ: Tuple[Tuple[int, int], ...] = ((1, 0), (2, 3), (5, 4), (6, 7))
PREP_LAYER1_POST_H: Tuple[int, ...] = (1, 2, 5, 6)
PREP_LAYER2_CZ: Tuple[Tuple[int, int], ...] = ((0, 4), (1, 5), (2, 6), (3, 7))
PREP_LAYER2_POST_H: Tuple[int, ...] = (4, 5, 6, 7)

# Appendix C interblock double-CZ primitives (physical indices j paired between blocks A and B)
DOUBLE_CZ_12: Tuple[int, ...] = (0, 1, 2, 3)       # CZbar_{A1,B2} CZbar_{A2,B1}
DOUBLE_CZ_01: Tuple[int, ...] = (0, 2, 4, 6)       # CZbar_{A0,B1} CZbar_{A1,B0}
DOUBLE_CZ_02: Tuple[int, ...] = (0, 1, 4, 5)       # CZbar_{A0,B2} CZbar_{A2,B0}
# Product of DOUBLE_CZ_01 and DOUBLE_CZ_02 cancels j=0,4 -> 4 physical CZs per HGS seam
DOUBLE_CZ_HGS_SEAM: Tuple[int, ...] = (1, 2, 5, 6)

# Fig. 10 AOD reconfiguration partition: 4 moved atoms and 4 spectator atoms per block
MCR_MOVED_INDICES: Tuple[int, ...] = (0, 1, 2, 3)
MCR_SPECTATOR_INDICES: Tuple[int, ...] = (4, 5, 6, 7)

# [[16,6,4]] Tesseract code parity-check & logical matrices (Appendix B)
TESSERACT_HX = np.array(
    [
        [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0],
        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
    ],
    dtype=np.uint8,
)
TESSERACT_LX = np.array(
    [
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Xbar_0^(16) = Xbar_0^(8,A)
        [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Xbar_1^(16)
        [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Xbar_2^(16) = Xbar_1^(8,A)
        [1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],  # Xbar_3^(16)
        [1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # Xbar_4^(16) = Xbar_2^(8,A)
        [1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # Xbar_5^(16)
    ],
    dtype=np.uint8,
)
TESSERACT_COL_SYNDROMES: Tuple[int, ...] = tuple(
    int(sum(int(TESSERACT_HX[r, c]) << r for r in range(5))) for c in range(16)
)
TESSERACT_SYN_TO_COL: Dict[int, int] = {syn: col for col, syn in enumerate(TESSERACT_COL_SYNDROMES)}
TESSERACT_POLICIES: Tuple[str, ...] = ("L0Z0", "L3Z0", "L0Z1", "L3Z0+L1Z1")

# Compiled Fig. 6 Mortgage-Pooling QUBO circuit (10 blocks, zero post-prep CZs, zero MCR)
# Derived by pushing transversal CNOT ladder left into |+++>_L and canceling odd CZ/CCZ pairs.
MP_COMPILED_BLOCKS: Tuple[Tuple[Tuple[int, ...], Tuple[Tuple[int, int], ...], bool], ...] = (
    ((), ((0, 1), (1, 2)), True),   # Block 0: x_{1,1}, x_{1,2}, x_{1,3}
    ((2,), (), False),               # Block 1: x_{2,1}, x_{2,2}, x_{2,3}
    ((2,), ((0, 2), (1, 2)), True),  # Block 2: x_{3,1}, x_{3,2}, x_{3,3}
    ((1,), (), False),               # Block 3: x_{4,1}, x_{4,2}, x_{4,3}
    ((), ((0, 1), (0, 2)), True),    # Block 4: x_{5,1}, x_{5,2}, x_{5,3}
    ((1,), (), False),               # Block 5: x_{6,1}, x_{6,2}, x_{6,3}
    ((), ((0, 1), (0, 2)), True),    # Block 6: x_{7,1}, x_{7,2}, x_{7,3}
    ((0,), (), False),               # Block 7: x_{8,1}, x_{8,2}, x_{8,3}
    ((0,), ((0, 1), (0, 2)), True),  # Block 8: x_{9,1}, x_{9,2}, x_{9,3}
    ((0, 1, 2), (), False),          # Block 9: y_1, y_2, y_3
)

# Appendix F Mortgage-Pooling instance data (9 mortgages, 3 pools)
MP_BALANCES: Tuple[int, ...] = (215, 147, 177, 137, 115, 122, 90, 148, 102)
MP_BASE_PAYOFFS: Tuple[float, ...] = (10.99, 11.12, 8.24, 13.74, 18.57, 17.42, 8.63, 9.49, 10.02)
MP_CAPACITIES: Tuple[int, ...] = (430, 428, 410)
MP_MIN_FILLS: Tuple[int, ...] = (237, 235, 226)
MP_DELTA: int = 146
MP_OPTIMAL_PAYOFF: float = 110.02
MP_TABLE2_PAYOFF: float = 98.73
MP_TABLE2_QUBO_ENERGY: float = -106.85

# Experimental validation targets (arXiv:2612.14493v1 & Blueprint Phase 6 table)
SQALE_TARGETS: Dict[str, Any] = {
    "stateprep_80_survival": 0.235,
    "stateprep_80_survival_ci": 0.007,
    "stateprep_target_ppp": 0.918,
    "stateprep_target_ppp_ci": 0.009,
    "stateprep_error_mpp": 0.040,
    "stateprep_error_mpp_ci": 0.005,
    "stateprep_single_block_pass": 0.788,
    "stateprep_single_block_pass_ci": 0.004,
    "stateprep_joint_10_pass": 0.1115,
    "stateprep_joint_10_indep": 0.1033,
    "hgs_strict_yield": 39 / 88218,
    "hgs_strict_nlxeb": 0.205,
    "hgs_strict_nlxeb_ci": (0.0579, 0.4419),
    "hgs_recovered_yield": 1408 / 88218,
    "hgs_recovered_support_gain": 12.0,
    "hgs_recovered_nlxeb": 0.068,
    "hgs_recovered_nlxeb_ci": (0.0455, 0.0961),
    "hgs_single_block_pass": 0.578,
    "hgs_pair_nlxeb_strict": 0.693,
    "hgs_pair_nlxeb_recovered": 0.537,
    "hgs_joint_10_pass": 0.0117,
    "hgs_joint_10_indep": 0.0065,
    "qubo_strict_yield": 0.0115,
    "qubo_strict_in_support": 0.58,
    "qubo_strict_nlxeb": 0.643,
    "qubo_strict_nlxeb_ci": (0.297, 1.042),
    "qubo_feasible_gain": 0.69,
    "qubo_best_payoff_ratio": 0.897,
    "tesseract_kx_gain": 33.0,
    "tesseract_qx_strict": 1.00,
    "tesseract_qx_mixed": 0.7437,
    "tesseract_qx_loss_only": 0.9810,
    "tesseract_qx_stab_only": 0.8839,
    "mcr_80_survival": 0.374,
    "mcr_ramsey_moved": 0.972,
    "mcr_ramsey_spectator": 0.982,
    "cz_postselected_fidelity": 0.988,
}

# Precomputed 15 non-identity 2-qubit Pauli pairs: (0=I, 1=X, 2=Y, 3=Z)
_TWO_Q_PAULIS: Tuple[Tuple[int, int], ...] = tuple(
    (pa, pb) for pa in range(4) for pb in range(4) if (pa, pb) != (0, 0)
)


# ---------------------------------------------------------------------------
# Phase 1: Qrack configuration, precision check, and simulator construction
# ---------------------------------------------------------------------------


def _ensure_qrack() -> None:
    """Lazily import PyQrack inside the active process after env vars are configured."""
    global Pauli, QrackSimulator, Qrack, HAVE_QRACK, _QRACK_LOADED, _QRACK_ERR, _CACHED_FPPOW
    if _QRACK_LOADED:
        return
    try:
        from pyqrack import Pauli as _Pauli, QrackSimulator as _QrackSimulator
        from pyqrack.qrack_system import Qrack as _Qrack

        Pauli = _Pauli
        QrackSimulator = _QrackSimulator
        Qrack = _Qrack
        HAVE_QRACK = True
        _QRACK_LOADED = True
        _QRACK_ERR = None
        try:
            _CACHED_FPPOW = int(Qrack.fppow)
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        HAVE_QRACK = False
        _QRACK_ERR = exc
        raise RuntimeError(
            "PyQrack failed to import. Install `pyqrack-cpu` (or OpenCL `pyqrack`) "
            f"and system BLAS (`libopenblas0`). Original error: {exc}"
        ) from exc


def _need_qrack() -> None:
    _ensure_qrack()


def get_qrack_fppow() -> int:
    """Return active Qrack floating-point power (4=fp16, 5=fp32, 6=fp64) without touching GPU."""
    global _CACHED_FPPOW
    if _CACHED_FPPOW is not None:
        return _CACHED_FPPOW
    if _QRACK_LOADED and Qrack is not None:
        try:
            _CACHED_FPPOW = int(Qrack.fppow)
            return _CACHED_FPPOW
        except Exception:  # noqa: BLE001
            return 5
    if not HAVE_QRACK:
        return 5
    # Probe in a short isolated subprocess with empty OCL_ICD_VENDORS so `plan --json`
    # never initializes an OpenCL context in the parent process.
    try:
        env = os.environ.copy()
        os.makedirs(_NO_ICD_DIR, exist_ok=True)
        env["OCL_ICD_VENDORS"] = _NO_ICD_DIR
        out = subprocess.run(
            [sys.executable, "-c", "from pyqrack.qrack_system import Qrack; print(int(Qrack.fppow))"],
            capture_output=True, text=True, timeout=15, env=env,
        )
        if out.returncode == 0:
            lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip().isdigit()]
            if lines:
                _CACHED_FPPOW = int(lines[-1])
                return _CACHED_FPPOW
    except Exception:  # noqa: BLE001
        pass
    return 5


def validate_window_qubits(window_qubits: int, *, mode: Optional[str] = None) -> int:
    """Validate sliding-window register width (8..32 qubits; exact HGS requires >= 12)."""
    w = int(window_qubits)
    if w < MIN_WINDOW_QUBITS or w > MAX_WINDOW_QUBITS:
        raise ValueError(
            f"window_qubits must be between {MIN_WINDOW_QUBITS} and {MAX_WINDOW_QUBITS} (got {w})."
        )
    if mode == "hgs" and w < MIN_HGS_WINDOW_QUBITS:
        raise ValueError(
            f"Exact physical HGS interblock streaming requires window_qubits >= {MIN_HGS_WINDOW_QUBITS} "
            f"(4 live seam qubits + 8 incoming block qubits), got {w}. "
            f"Window sizes {MIN_WINDOW_QUBITS}..{MIN_HGS_WINDOW_QUBITS - 1} apply to 8-qubit separable circuits."
        )
    return w


def precision_info(
    fppow: Optional[int] = None,
    *,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    w = validate_window_qubits(window_qubits)
    fp = get_qrack_fppow() if fppow is None else int(fppow)
    amp_bytes = 2 ** (fp - 2)  # complex pair: fp16=4B, fp32=8B, fp64=16B
    label = {4: "fp16 (NOT recommended)", 5: "fp32 (recommended baseline)", 6: "fp64 (reference)"}.get(
        fp, f"fppow={fp}"
    )
    warning = None
    if fp == 4:
        warning = (
            "FPPOW=4 (fp16) coarsely quantizes small MCR dephasing angles and suffers "
            "subnormal underflow below 2^-14 (~6.1e-5). Rebuild with FPPOW=5."
        )
    w_bytes = (1 << w) * amp_bytes
    return {
        "fppow": fp,
        "precision": label,
        "amp_bytes": amp_bytes,
        "window_qubits": w,
        "window_bytes": w_bytes,
        "window_kb": w_bytes / 1024.0,
        "window_mb": w_bytes / float(1024 * 1024),
        "hgs_min_window_qubits": MIN_HGS_WINDOW_QUBITS,
        "window_16q_bytes": (1 << 16) * amp_bytes,
        "window_16q_kb": ((1 << 16) * amp_bytes) / 1024.0,
        "separable_8q_bytes": (1 << 8) * amp_bytes,
        "warning": warning,
    }


def make_simulator(
    n_qubits: int,
    *,
    is_gpu: bool = False,
    is_stabilizer_hybrid: bool = False,
    is_schmidt_decompose: bool = True,
    is_cpu_gpu_hybrid: bool = True,
    device_id: Optional[int] = None,
    concurrency: Optional[int] = None,
) -> "QrackSimulator":
    """Construct a PyQrack QrackSimulator with exact tensor-network-free settings.

    Keeping ``is_schmidt_decompose=True`` with ``is_stabilizer_hybrid=False`` allows the
    sliding-window register (8..32 qubits, default 16) to execute each block's state prep
    and MCR gates in an 8-qubit product partition (256 amplitudes), fusing only across
    interblock CZ seams, then splitting back as qubits are measured out and recycled.
    For ``n_qubits > 20``, ``is_paged=True`` is enabled automatically so OpenCL buffers
    remain within device allocation limits.
    """
    if is_gpu:
        if os.environ.get("OCL_ICD_VENDORS") == _NO_ICD_DIR:
            os.environ.pop("OCL_ICD_VENDORS", None)
        # Do not let a CPU width cap force GPU workers onto CPU or trip fidelity guards.
        os.environ.pop("QRACK_MAX_CPU_QB", None)
        if device_id is not None:
            dev_str = str(int(device_id))
            os.environ["QRACK_DEFAULT_DEVICE"] = dev_str
            os.environ["QRACK_OCL_DEFAULT_DEVICE"] = dev_str
            os.environ["QRACK_QUNITMULTI_DEVICES"] = dev_str
            os.environ["QRACK_QPAGER_DEVICES"] = dev_str
    else:
        if not _QRACK_LOADED:
            os.makedirs(_NO_ICD_DIR, exist_ok=True)
            os.environ["OCL_ICD_VENDORS"] = _NO_ICD_DIR
        os.environ["QRACK_MAX_CPU_QB"] = str(max(18, int(n_qubits)))

    _ensure_qrack()
    use_paged = bool(int(n_qubits) > 20)

    if hasattr(Qrack, "qrack_lib") and hasattr(Qrack.qrack_lib, "init_count_type"):
        sim = QrackSimulator.__new__(QrackSimulator)
        sim.is_pure_stabilizer = False
        sim.sid = None
        sim.sid = Qrack.qrack_lib.init_count_type(
            int(n_qubits),
            False,                                  # is_tensor_network
            False,                                  # is_schmidt_decompose_multi
            bool(is_schmidt_decompose),             # is_schmidt_decompose
            bool(is_stabilizer_hybrid),             # is_stabilizer_hybrid
            False,                                  # is_binary_decision_tree
            use_paged,                              # is_paged (off for <=20q L1/L2/L3 speed; on for 21..32q)
            False,                                  # use internal Qrack noise (we apply explicit channel)
            bool(is_gpu and is_cpu_gpu_hybrid),     # is_cpu_gpu_hybrid
            bool(is_gpu),                           # is_gpu
            False,                                  # is_host_pointer
            False,                                  # is_sparse
        )
        sim._throw_if_error()
    else:
        sim = QrackSimulator(
            int(n_qubits),
            is_stabilizer_hybrid=bool(is_stabilizer_hybrid),
            is_gpu=bool(is_gpu),
        )
    if concurrency is not None and hasattr(sim, "set_concurrency"):
        try:
            sim.set_concurrency(int(concurrency))
        except Exception:  # noqa: BLE001
            pass
    return sim


def _gpu_max_workers(
    vram_gb: float,
    *,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
    amp_bytes: int = 8,
) -> int:
    """Estimate safe concurrent OpenCL worker processes per GPU for ``window_qubits``."""
    sv_gb = ((1 << int(window_qubits)) * int(amp_bytes)) / float(1 << 30)
    if 1.15 * sv_gb + 1.0 > float(vram_gb):
        return 0
    per_worker_gb = max(0.60, 1.25 * sv_gb + 0.60)
    return max(1, int((float(vram_gb) - 1.5) / per_worker_gb))


def _host_ram_gb() -> Optional[float]:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / (1024 * 1024), 2)
    except OSError:
        pass
    return None


def _cpu_max_workers_for_ram(
    host_ram_gb: Optional[float],
    *,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
    amp_bytes: int = 8,
) -> Optional[int]:
    """Estimate safe concurrent CPU worker processes given host RAM and window statevector size."""
    if host_ram_gb is None:
        return None
    sv_gb = ((1 << int(window_qubits)) * int(amp_bytes)) / float(1 << 30)
    per_worker_gb = max(0.25, 1.25 * sv_gb + 0.25)
    avail = max(0.5, float(host_ram_gb) - 2.0)
    return max(1, int(avail / per_worker_gb))


def detect_opencl_gpus() -> List[Dict[str, Any]]:
    """Probe GPU devices and VRAM without initializing an OpenCL context."""
    gpus: List[Dict[str, Any]] = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0:
                for ln in out.stdout.splitlines():
                    parts = [p.strip() for p in ln.split(",")]
                    if len(parts) >= 3:
                        try:
                            idx = int(parts[0])
                            vram_gb = round(float(parts[2]) / 1024.0, 2)
                        except ValueError:
                            continue
                        gpus.append({
                            "index": idx,
                            "name": parts[1],
                            "vram_gb": vram_gb,
                            "max_workers": _gpu_max_workers(vram_gb),
                        })
                if gpus:
                    return gpus
        except Exception:  # noqa: BLE001
            pass

    if shutil.which("clinfo"):
        try:
            out_txt = subprocess.run(["clinfo", "-l"], capture_output=True, text=True, timeout=5).stdout
            idx = 0
            for ln in out_txt.splitlines():
                if "Device #" in ln and not any(tok in ln.lower() for tok in ("cpu", "pthread", "pocl")):
                    vram_gb = 8.0
                    gpus.append({
                        "index": idx,
                        "name": ln.split(":", 1)[-1].strip(),
                        "vram_gb": vram_gb,
                        "max_workers": _gpu_max_workers(vram_gb),
                    })
                    idx += 1
        except Exception:  # noqa: BLE001
            pass
    return gpus


def build_hardware_plan(*, window_qubits: int = DEFAULT_WINDOW_QUBITS) -> Dict[str, Any]:
    w = validate_window_qubits(window_qubits)
    pinfo = precision_info(window_qubits=w)
    amp_bytes = int(pinfo["amp_bytes"])
    cpus = max(1, os.cpu_count() or 1)
    gpus_raw = detect_opencl_gpus()
    mem_gb = _host_ram_gb()
    ram_cap = _cpu_max_workers_for_ram(mem_gb, window_qubits=w, amp_bytes=amp_bytes)
    rec_cpu_w = min(cpus, ram_cap) if ram_cap is not None else cpus

    gpus: List[Dict[str, Any]] = []
    for g in gpus_raw:
        g_copy = dict(g)
        vram = float(g_copy.get("vram_gb", 8.0))
        w_cap = _gpu_max_workers(vram, window_qubits=w, amp_bytes=amp_bytes)
        if w == DEFAULT_WINDOW_QUBITS and "max_workers" in g_copy:
            w_cap = min(w_cap, int(g_copy["max_workers"]))
        g_copy["max_workers"] = w_cap
        gpus.append(g_copy)

    if gpus:
        total_vram_cap = sum(int(g["max_workers"]) for g in gpus)
        if total_vram_cap == 0:
            rec_gpu_w = 0
            rec_workers = rec_cpu_w
            oversub_gpu = 0
            hybrid_split = {"gpu_workers": 0, "cpu_workers": rec_cpu_w}
            backend = "cpu"
        else:
            if cpus <= 4:
                rec_gpu_w = min(max(cpus, 4 * len(gpus)), total_vram_cap)
            else:
                rec_gpu_w = min(cpus, total_vram_cap)
            rec_workers = max(1, rec_gpu_w)
            hyb_gpu = min(max(2, cpus // 2), total_vram_cap)
            hyb_cpu = min(max(0, cpus - hyb_gpu), rec_cpu_w)
            oversub_gpu = min(max(cpus + 4, int(round(1.5 * cpus))), total_vram_cap)
            hybrid_split = {"gpu_workers": hyb_gpu, "cpu_workers": hyb_cpu}
            backend = "opencl"
    else:
        total_vram_cap = 0
        rec_gpu_w = 0
        rec_workers = rec_cpu_w
        oversub_gpu = 0
        hybrid_split = {"gpu_workers": 0, "cpu_workers": rec_cpu_w}
        backend = "cpu"

    window_note: Optional[str] = None
    sv_gb = pinfo["window_bytes"] / float(1 << 30)
    if w < MIN_HGS_WINDOW_QUBITS:
        window_note = (
            f"Window {w}q applies to 8-qubit separable circuits (stateprep/qubo) only; "
            f"exact physical HGS streaming requires >= {MIN_HGS_WINDOW_QUBITS} qubits."
        )
    elif gpus and total_vram_cap == 0:
        window_note = f"Window {w}q ({sv_gb:.2f} GiB/worker) exceeds single-GPU VRAM; falling back to CPU ({rec_cpu_w}w)."
    elif mem_gb is not None and 1.15 * sv_gb + 1.0 > mem_gb:
        window_note = f"WARNING: Window {w}q ({sv_gb:.2f} GiB/worker) exceeds host RAM ({mem_gb:.2f} GiB)."
    elif w > 20:
        window_note = f"Window {w}q uses is_paged=True (QPager) with memory-capped worker counts."

    sv_label = (
        f"{pinfo['window_mb']:.1f} MB"
        if pinfo["window_mb"] >= 1.0
        else f"{pinfo['window_kb']:.0f} KB"
    )
    prec_short = "fp32" if pinfo["fppow"] == 5 else ("fp64" if pinfo["fppow"] == 6 else f"fppow={pinfo['fppow']}")

    return {
        "device": "squale80",
        "reference": "arXiv:2612.14493v1",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "qrack_available": HAVE_QRACK,
        "window_qubits": w,
        "window_note": window_note,
        "precision": pinfo,
        "cpu_cores": cpus,
        "host_ram_gb": mem_gb,
        "opencl_gpus": gpus,
        "total_gpu_vram_worker_cap": total_vram_cap,
        "recommended_backend": backend,
        "recommended_workers": rec_workers,
        "recommended_gpu_workers": rec_gpu_w,
        "recommended_cpu_workers": rec_cpu_w,
        "recommended_oversub_gpu_workers": oversub_gpu,
        "recommended_hybrid_split": hybrid_split,
        "hgs_target_shots": [100_000, 1_000_000],
        "expected_hgs_strict_hits_at_100k": round(100_000 * SQALE_TARGETS["hgs_strict_yield"]),
        "expected_hgs_supported_at_100k": round(100_000 * (8 / 88218)),
        "scaling_law": f"Constant {sv_label} ({prec_short}, {w}q window) statevector, O(B) runtime per shot",
    }


# ---------------------------------------------------------------------------
# Phase 4: Unified Hardware-Calibrated Noise & Loss Model
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SqaleNoiseParams:
    """Single unified physical error & loss model shared across ALL circuits.

    No per-circuit branching is permitted: differences between State-Prep, Mortgage-Pooling
    QUBO, and HGS emerge purely from the physical operations each circuit executes.

    Hardware-locked parameters (Cole et al., arXiv:2612.14493v1):
      * ``cz_infidelity = 0.012``       -> 98.8% postselected CZ fidelity
      * ``prep_survival_80 = 0.235``    -> 23.5(7)% full 80-atom state-prep survival
      * ``mcr_survival_80 = 0.374``     -> 37.4(23)% full 80-atom 3-move MCR survival
      * ``ramsey_moved = 0.972``        -> 97.2(4)% moved-atom Ramsey fidelity
      * ``ramsey_spectator = 0.982``    -> 98.2(2)% spectator-atom Ramsey fidelity
    """

    # Locked Sqale telemetry
    cz_infidelity: float = 0.012
    prep_survival_80: float = 0.235
    mcr_survival_80: float = 0.374
    ramsey_moved: float = 0.972
    ramsey_spectator: float = 0.982

    # Calibrated physical channel shape (unified across all circuits)
    cz_z_bias: float = 2.0
    prep_idle_z_layers: Tuple[float, float, float] = (0.0040, 0.0060, 0.0060)
    single_qubit_rz_error: float = 0.0018
    readout_flip_prob: float = 0.0235

    # Early-loss partner kick (unblocked single-qubit Rydberg evolution when partner is missing)
    partner_kick_angle: float = 0.90
    partner_kick_pauli_prob: float = 0.55
    partner_kick_z_fraction: float = 0.80

    # Post-MCR thermal acceleration (heating from 3 AOD moves degrades subsequent CZs)
    thermal_alpha: float = 3.0
    thermal_cz_loss_prob: float = 0.0032
    thermal_shot_sigma: float = 0.55

    # Optional research toggles (Phase 7 deconvolution)
    seam_pauli_enabled: bool = True
    early_loss_kick_enabled: bool = True

    @property
    def prep_atom_loss_total(self) -> float:
        return 1.0 - (self.prep_survival_80 ** (1.0 / 80.0))

    @property
    def prep_layer_loss_prob(self) -> float:
        # Distributed across the 3 global trap-drop CZ layers so exact 80-atom survival = 0.235
        surv_per_atom = self.prep_survival_80 ** (1.0 / 80.0)
        return 1.0 - (surv_per_atom ** (1.0 / 3.0))

    @property
    def mcr_atom_loss_prob(self) -> float:
        return 1.0 - (self.mcr_survival_80 ** (1.0 / 80.0))

    @property
    def sigma_moved(self) -> float:
        # F = (1 + exp(-sigma^2 / 2)) / 2  =>  sigma = sqrt(-2 * ln(2F - 1))
        val = max(1e-9, 2.0 * self.ramsey_moved - 1.0)
        return math.sqrt(-2.0 * math.log(val))

    @property
    def sigma_spectator(self) -> float:
        val = max(1e-9, 2.0 * self.ramsey_spectator - 1.0)
        return math.sqrt(-2.0 * math.log(val))

    def cz_pauli_cdf(self) -> Tuple[float, ...]:
        weights = [
            self.cz_z_bias if (pa in (0, 3) and pb in (0, 3)) else 1.0
            for pa, pb in _TWO_Q_PAULIS
        ]
        tot = sum(weights)
        acc = 0.0
        cdf = []
        for w in weights:
            acc += w / tot
            cdf.append(acc)
        cdf[-1] = 1.0
        return tuple(cdf)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def noiseless(cls) -> "SqaleNoiseParams":
        return cls(
            cz_infidelity=0.0,
            prep_survival_80=1.0,
            mcr_survival_80=1.0,
            ramsey_moved=1.0,
            ramsey_spectator=1.0,
            prep_idle_z_layers=(0.0, 0.0, 0.0),
            single_qubit_rz_error=0.0,
            readout_flip_prob=0.0,
            partner_kick_angle=0.0,
            partner_kick_pauli_prob=0.0,
            thermal_alpha=1.0,
            thermal_cz_loss_prob=0.0,
            thermal_shot_sigma=0.0,
            seam_pauli_enabled=False,
            early_loss_kick_enabled=False,
        )


def _sample_cdf(u: float, cdf: Tuple[float, ...]) -> int:
    for idx, c in enumerate(cdf):
        if u <= c:
            return idx
    return len(cdf) - 1


# ---------------------------------------------------------------------------
# Phase 2 & 3: Low-level PyQrack physical primitives & exact circuit builders
# ---------------------------------------------------------------------------


def _apply_single_pauli(sim: "QrackSimulator", q: int, code: int) -> None:
    if code == 1:
        sim.x(q)
    elif code == 2:
        sim.y(q)
    elif code == 3:
        sim.z(q)


def _apply_rz_eighth_turns(sim: "QrackSimulator", q: int, k_pi_over_4: int) -> int:
    """Apply diag(1, exp(i * k * pi / 4)) on qubit q; return 1 if non-identity gate applied."""
    k = k_pi_over_4 % 8
    if k == 0:
        return 0
    if k == 1:
        sim.t(q)
    elif k == 2:
        sim.s(q)
    elif k == 3:
        sim.s(q)
        sim.t(q)
    elif k == 4:
        sim.z(q)
    elif k == 5:
        sim.z(q)
        sim.t(q)
    elif k == 6:
        sim.adjs(q)
    elif k == 7:
        sim.adjt(q)
    return 1


def _kill_and_reset_atom(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    idx: int,
    stage: int,
) -> None:
    """Exact Stinespring partial trace of a lost atom: measure, discard outcome, reset to |0>."""
    if not alive[idx]:
        return
    q = slot[idx]
    alive[idx] = False
    loss_stage[idx] = stage
    if sim.m(q):
        sim.x(q)


def _apply_partner_kick(
    sim: "QrackSimulator",
    q_surv: int,
    rng: random.Random,
    noise: SqaleNoiseParams,
    alpha_eff: float,
) -> None:
    """Unblocked single-qubit Rydberg kick on surviving partner when paired atom was lost."""
    if not noise.early_loss_kick_enabled:
        return
    if noise.partner_kick_angle != 0.0:
        sim.r(Pauli.PauliZ, noise.partner_kick_angle, q_surv)
    p_kick = min(0.75, noise.partner_kick_pauli_prob * (0.85 + 0.15 * alpha_eff))
    if p_kick > 0.0 and rng.random() < p_kick:
        if rng.random() < noise.partner_kick_z_fraction:
            sim.z(q_surv)
        else:
            sim.x(q_surv) if rng.random() < 0.5 else sim.y(q_surv)


def _apply_physical_cz(
    sim: "QrackSimulator",
    slot_a: List[int],
    alive_a: List[bool],
    loss_a: List[int],
    ia: int,
    slot_b: List[int],
    alive_b: List[bool],
    loss_b: List[int],
    ib: int,
    rng: random.Random,
    noise: SqaleNoiseParams,
    cz_cdf: Tuple[float, ...],
    *,
    stage: int,
    alpha_eff: float = 1.0,
    allow_post_loss: bool = False,
    apply_pauli: bool = True,
) -> None:
    aa = alive_a[ia]
    ab = alive_b[ib]
    if not aa and not ab:
        return
    if aa and not ab:
        _apply_partner_kick(sim, slot_a[ia], rng, noise, alpha_eff)
        return
    if ab and not aa:
        _apply_partner_kick(sim, slot_b[ib], rng, noise, alpha_eff)
        return

    qa, qb = slot_a[ia], slot_b[ib]
    sim.mcz([qa], qb)

    if apply_pauli:
        p_err = min(0.9375, noise.cz_infidelity * alpha_eff)
        if p_err > 0.0 and rng.random() < p_err:
            pa, pb = _TWO_Q_PAULIS[_sample_cdf(rng.random(), cz_cdf)]
            _apply_single_pauli(sim, qa, pa)
            _apply_single_pauli(sim, qb, pb)

    if allow_post_loss and noise.thermal_cz_loss_prob > 0.0:
        p_loss = min(0.5, noise.thermal_cz_loss_prob * alpha_eff)
        if rng.random() < p_loss:
            _kill_and_reset_atom(sim, slot_a, alive_a, loss_a, ia, stage)
        if rng.random() < p_loss:
            _kill_and_reset_atom(sim, slot_b, alive_b, loss_b, ib, stage)


def _apply_prep_layer_hazards(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    p_loss: float,
    p_idle_z: float,
    stage: int,
) -> None:
    """Apply global trap-drop idle Z-dephasing and atom-loss hazard at the end of a prep layer."""
    for j in range(8):
        if not alive[j]:
            continue
        if p_idle_z > 0.0 and rng.random() < p_idle_z:
            sim.z(slot[j])
        if p_loss > 0.0 and rng.random() < p_loss:
            _kill_and_reset_atom(sim, slot, alive, loss_stage, j, stage)


def prep_block(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    noise: SqaleNoiseParams,
    cz_cdf: Tuple[float, ...],
    *,
    ft_ancilla: Optional[int] = None,
    max_ft_attempts: int = 8,
) -> int:
    """Prepare one [[8,3,2]] block in |+++>_L using the exact Fig. 2 2x4 circuit (10 CZs).

    When ``ft_ancilla`` is provided (Phase 7 fault-tolerant prep extension), performs a
    flagged/postselected ancilla parity verification of Xbar_0 = X0 X1 X2 X3 inside the
    single-block partition (rejecting and re-preparing on non-zero syndrome, up to
    ``max_ft_attempts``). Note: Xbar_0 detects the dominant |-++>_L error without disturbing
    ideal |+++>_L. Returns number of preparation attempts used.
    """
    p_layer_loss = noise.prep_layer_loss_prob
    iz0, iz1, iz2 = noise.prep_idle_z_layers

    attempts = 0
    while True:
        attempts += 1
        for j in range(8):
            alive[j] = True
            loss_stage[j] = LOSS_ALIVE

        for j in PREP_INIT_H:
            sim.h(slot[j])

        # Prep Layer 0 (2 CZs)
        for ia, ib in PREP_LAYER0_CZ:
            _apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L0, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz0, LOSS_PREP_L0)
        for j in PREP_LAYER0_POST_H:
            if alive[j]:
                sim.h(slot[j])

        # Prep Layer 1 (4 CZs)
        for ia, ib in PREP_LAYER1_CZ:
            _apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L1, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz1, LOSS_PREP_L1)
        for j in PREP_LAYER1_POST_H:
            if alive[j]:
                sim.h(slot[j])

        # Prep Layer 2 (4 CZs)
        for ia, ib in PREP_LAYER2_CZ:
            _apply_physical_cz(
                sim, slot, alive, loss_stage, ia, slot, alive, loss_stage, ib,
                rng, noise, cz_cdf, stage=LOSS_PREP_L2, alpha_eff=1.0,
            )
        _apply_prep_layer_hazards(sim, slot, alive, loss_stage, rng, p_layer_loss, iz2, LOSS_PREP_L2)
        for j in PREP_LAYER2_POST_H:
            if alive[j]:
                sim.h(slot[j])

        if ft_ancilla is None:
            return attempts

        # Fault-tolerant postselected prep gadget: measure Xbar_0 = X0 X1 X2 X3 via ancilla.
        # In ideal |+++>_L, Xbar_0 = +1 (ancilla measures 0). A Z error producing |-++>_L flips
        # ancilla to 1 and triggers re-preparation (also rejecting lost qubits in the check).
        if all(alive[j] for j in (0, 1, 2, 3)) and attempts < max_ft_attempts:
            sim.h(ft_ancilla)
            for j in (0, 1, 2, 3):
                sim.mcx([ft_ancilla], slot[j])
                # Model small ancilla-check CZ error (same physical CZ fidelity)
                if noise.cz_infidelity > 0.0 and rng.random() < noise.cz_infidelity:
                    pa, pb = _TWO_Q_PAULIS[_sample_cdf(rng.random(), cz_cdf)]
                    _apply_single_pauli(sim, ft_ancilla, pa)
                    _apply_single_pauli(sim, slot[j], pb)
            sim.h(ft_ancilla)
            flag = sim.m(ft_ancilla)
            if flag:
                sim.x(ft_ancilla)
                # Reset slot qubits to |0> and retry preparation
                for j in range(8):
                    if alive[j] and sim.m(slot[j]):
                        sim.x(slot[j])
                continue
        return attempts


def apply_mcr_noise(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    loss_stage: List[int],
    rng: random.Random,
    noise: SqaleNoiseParams,
) -> None:
    """Apply 3-move mid-circuit reconfiguration loss and continuous Gaussian RZ dephasing."""
    p_loss = noise.mcr_atom_loss_prob
    sig_m = noise.sigma_moved
    sig_s = noise.sigma_spectator
    for j in range(8):
        if not alive[j]:
            continue
        if p_loss > 0.0 and rng.random() < p_loss:
            _kill_and_reset_atom(sim, slot, alive, loss_stage, j, LOSS_MCR)
            continue
        sigma = sig_m if j in MCR_MOVED_INDICES else sig_s
        if sigma > 0.0:
            sim.r(Pauli.PauliZ, rng.gauss(0.0, sigma), slot[j])


def compile_intrablock_phases(
    z_qubits: Sequence[int] = (),
    cz_pairs: Sequence[Tuple[int, int]] = (),
    has_ccz: bool = False,
) -> Tuple[int, ...]:
    """Compile logical Z, CZ, CCZ on one [[8,3,2]] block into net physical RZ(k * pi/4) mod 8."""
    phases = [0] * 8
    for q in z_qubits:
        for j, d in enumerate(LOGICAL_Z_PHASES[q]):
            phases[j] += d
    for a, b in cz_pairs:
        key = (min(a, b), max(a, b))
        for j, d in enumerate(LOGICAL_CZ_PHASES[key]):
            phases[j] += d
    if has_ccz:
        for j, d in enumerate(LOGICAL_CCZ_PHASES):
            phases[j] += d
    return tuple(p % 8 for p in phases)


def apply_compiled_phases(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    phases_eighth_turns: Sequence[int],
    rng: random.Random,
    noise: SqaleNoiseParams,
) -> None:
    """Apply compiled transversal single-qubit RZ gates with calibrated single-qubit error."""
    p_rz = noise.single_qubit_rz_error
    for j in range(8):
        if not alive[j]:
            continue
        applied = _apply_rz_eighth_turns(sim, slot[j], phases_eighth_turns[j])
        if applied and p_rz > 0.0 and rng.random() < p_rz:
            sim.z(slot[j])


def measure_and_reset_slot(
    sim: "QrackSimulator",
    slot: List[int],
    alive: List[bool],
    rng: random.Random,
    noise: SqaleNoiseParams,
    out_record: np.ndarray,
    offset: int,
) -> None:
    """Measure surviving atoms in the X-basis (H + m), emit ERASED for lost atoms, reset to |0>."""
    p_ro = noise.readout_flip_prob
    for j in range(8):
        q = slot[j]
        if alive[j]:
            if p_ro > 0.0 and rng.random() < p_ro:
                sim.z(q)
            sim.h(q)
            bit = int(sim.m(q))
            if bit:
                sim.x(q)
            out_record[offset + j] = bit
        else:
            # Already collapsed & reset to |0> when lost.
            out_record[offset + j] = ERASED


# Precomputed phase vectors for HGS and Mortgage-Pooling QUBO blocks
_HGS_PHASE_END = compile_intrablock_phases(cz_pairs=((0, 1), (0, 2)))
_HGS_PHASE_CCZ = compile_intrablock_phases(has_ccz=True)
_HGS_PHASE_ID = (0,) * 8

_MP_BLOCK_PHASES: Tuple[Tuple[int, ...], ...] = tuple(
    compile_intrablock_phases(z_qubits=zs, cz_pairs=czs, has_ccz=ccz)
    for zs, czs, ccz in MP_COMPILED_BLOCKS
)


def hgs_block_phases(block_idx: int) -> Tuple[int, ...]:
    """Return net physical RZ(k * pi/4) phases for block b in the generalized B-block HGS chain."""
    if block_idx in (0, 1):
        return _HGS_PHASE_END
    if block_idx % 2 == 0:
        return _HGS_PHASE_CCZ
    return _HGS_PHASE_ID


def _sample_shot_thermal_alpha(rng: random.Random, noise: SqaleNoiseParams) -> float:
    """Return effective post-MCR thermal CZ multiplier for this shot."""
    base = max(0.0, float(noise.thermal_alpha))
    if noise.thermal_shot_sigma <= 0.0:
        return base
    # Mean-1 log-normal fluctuation (preserves average CZ infidelity while inducing shot correlations)
    sig = float(noise.thermal_shot_sigma)
    factor = math.exp(rng.gauss(-0.5 * sig * sig, sig))
    return max(0.1, base * factor)


def run_hgs_shot(
    sim: "QrackSimulator",
    n_blocks: int,
    rng: random.Random,
    noise: SqaleNoiseParams,
    cz_cdf: Tuple[float, ...],
    out_record: np.ndarray,
    out_loss_stage: np.ndarray,
    *,
    ft_ancilla: Optional[int] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> None:
    """Execute one exact 8*n_blocks-physical-qubit HGS shot on a ``window_qubits`` sliding window.

    Supports ``12 <= window_qubits <= 32`` (default ``16``):
      * ``12..15``: compressed exact window recycling non-seam qubits ``{0,3,4,7}`` early.
      * ``16``: classic 2-block (``512 KB`` fp32) sliding window.
      * ``17..32``: multi-block exact window keeping up to ``window_qubits`` entangled qubits live.
    """
    w = validate_window_qubits(window_qubits, mode="hgs")
    if n_blocks < 2:
        raise ValueError("HGS sliding window requires n_blocks >= 2")

    alpha_eff = _sample_shot_thermal_alpha(rng, noise)
    p_rz = noise.single_qubit_rz_error
    p_ro = noise.readout_flip_prob
    free_qubits: List[int] = list(range(w))
    active: Any = deque()

    def _measure_entry_indices(entry: Dict[str, Any], indices: Iterable[int]) -> None:
        b_idx = int(entry["block_idx"])
        phases = hgs_block_phases(b_idx)
        slot = entry["slot"]
        alive = entry["alive"]
        loss = entry["loss"]
        measured = entry["measured"]
        off = 8 * b_idx
        for j in indices:
            if measured[j]:
                continue
            q = slot[j]
            if alive[j]:
                applied = _apply_rz_eighth_turns(sim, q, phases[j])
                if applied and p_rz > 0.0 and rng.random() < p_rz:
                    sim.z(q)
                if p_ro > 0.0 and rng.random() < p_ro:
                    sim.z(q)
                sim.h(q)
                bit = int(sim.m(q))
                if bit:
                    sim.x(q)
                out_record[off + j] = bit
            else:
                out_record[off + j] = ERASED
            out_loss_stage[off + j] = loss[j]
            measured[j] = True
            free_qubits.append(q)

    for b in range(n_blocks):
        while len(free_qubits) < 8:
            if (
                len(free_qubits) >= 4
                and active
                and any(not active[0]["measured"][j] for j in _HGS_NON_SEAM_INDICES)
            ):
                _measure_entry_indices(active[0], _HGS_NON_SEAM_INDICES)
            elif active and active[0]["right_seam_done"]:
                oldest = active.popleft()
                _measure_entry_indices(oldest, range(8))
            else:
                reclaimed = False
                for entry in active:
                    if any(not entry["measured"][j] for j in _HGS_NON_SEAM_INDICES):
                        _measure_entry_indices(entry, _HGS_NON_SEAM_INDICES)
                        reclaimed = True
                        break
                if not reclaimed:
                    raise RuntimeError(f"Sliding window ({w}q) deadlocked allocating block {b}.")

        slot_b = [free_qubits.pop(0) for _ in range(8)]
        alive_b = [True] * 8
        loss_b = [LOSS_ALIVE] * 8
        prep_block(sim, slot_b, alive_b, loss_b, rng, noise, cz_cdf, ft_ancilla=ft_ancilla)
        apply_mcr_noise(sim, slot_b, alive_b, loss_b, rng, noise)

        curr: Dict[str, Any] = {
            "block_idx": b,
            "slot": slot_b,
            "alive": alive_b,
            "loss": loss_b,
            "measured": [False] * 8,
            "right_seam_done": False,
        }

        if active:
            prev = active[-1]
            slot_a, alive_a, loss_a = prev["slot"], prev["alive"], prev["loss"]
            for j in DOUBLE_CZ_HGS_SEAM:
                if noise.seam_pauli_enabled:
                    _apply_physical_cz(
                        sim, slot_a, alive_a, loss_a, j, slot_b, alive_b, loss_b, j,
                        rng, noise, cz_cdf, stage=LOSS_INTERBLOCK,
                        alpha_eff=alpha_eff, allow_post_loss=True, apply_pauli=True,
                    )
                else:
                    # Deconvolution mode: keep ideal entanglement & loss, replace correlated 2q Pauli
                    # with independent per-qubit Z/depolarizing flips of matching marginal rate.
                    _apply_physical_cz(
                        sim, slot_a, alive_a, loss_a, j, slot_b, alive_b, loss_b, j,
                        rng, noise, cz_cdf, stage=LOSS_INTERBLOCK,
                        alpha_eff=alpha_eff, allow_post_loss=True, apply_pauli=False,
                    )
                    p_marg = min(0.5, 0.5 * noise.cz_infidelity * alpha_eff)
                    if p_marg > 0.0:
                        if alive_a[j] and rng.random() < p_marg:
                            _apply_single_pauli(sim, slot_a[j], rng.choice((1, 2, 3)))
                        if alive_b[j] and rng.random() < p_marg:
                            _apply_single_pauli(sim, slot_b[j], rng.choice((1, 2, 3)))
            prev["right_seam_done"] = True

        active.append(curr)

    while active:
        _measure_entry_indices(active.popleft(), range(8))


def run_separable_shot(
    sim: "QrackSimulator",
    n_blocks: int,
    block_phases: Sequence[Tuple[int, ...]],
    rng: random.Random,
    noise: SqaleNoiseParams,
    cz_cdf: Tuple[float, ...],
    out_record: np.ndarray,
    out_loss_stage: np.ndarray,
    *,
    ft_ancilla: Optional[int] = None,
) -> None:
    """Execute one 8-qubit separable shot (State-Prep control or Mortgage-Pooling QUBO)."""
    slot = list(range(8))
    alive = [True] * 8
    loss_stage = [LOSS_ALIVE] * 8
    for b in range(n_blocks):
        prep_block(sim, slot, alive, loss_stage, rng, noise, cz_cdf, ft_ancilla=ft_ancilla)
        if any(block_phases[b]):
            apply_compiled_phases(sim, slot, alive, block_phases[b], rng, noise)
        off = 8 * b
        measure_and_reset_slot(sim, slot, alive, rng, noise, out_record, off)
        out_loss_stage[off:off + 8] = loss_stage


# ---------------------------------------------------------------------------
# Multi-process parallel shot execution
# ---------------------------------------------------------------------------


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec >= 3600:
        return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"
    if sec >= 60:
        return f"{sec // 60}m{sec % 60:02d}s"
    return f"{sec}s"


def resolve_worker_topology(
    mode: str,
    *,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Tuple[int, int, List[int]]:
    """Resolve ``(n_gpu_workers, n_cpu_workers, gpu_ids)`` for a simulation mode.

    Explicit ``gpu_workers`` / ``cpu_workers`` always take precedence.
    For 8-qubit separable circuits (``stateprep``, ``qubo``), 256-amplitude blocks run
    fastest in CPU L1 cache with zero OpenCL init overhead, so they default to pure CPU
    workers unless ``gpu_workers`` or ``force_gpu`` is explicitly requested.
    For HGS, auto-selected worker counts are capped by host RAM and GPU VRAM for ``window_qubits``.
    """
    w = validate_window_qubits(window_qubits, mode=mode)
    cpus = max(1, os.cpu_count() or 1)
    gpu_ids = [int(x) for x in gpus] if gpus else []
    if is_gpu and not gpu_ids:
        probed = detect_opencl_gpus()
        gpu_ids = [int(g["index"]) for g in probed] if probed else [0]

    if gpu_workers is not None or cpu_workers is not None:
        w_gpu = max(0, int(gpu_workers or 0))
        w_cpu = max(0, int(cpu_workers or 0))
        if w_gpu > 0 and not gpu_ids:
            probed = detect_opencl_gpus()
            gpu_ids = [int(g["index"]) for g in probed] if probed else [0]
        if w_gpu == 0 and w_cpu == 0:
            w_cpu = cpus
        return w_gpu, w_cpu, gpu_ids

    # 8-qubit separable fast path: prefer CPU workers unless explicitly forced to GPU.
    if mode in ("stateprep", "qubo") and not force_gpu:
        n_cpu = max(1, int(workers) if workers > 0 else cpus)
        return 0, n_cpu, []

    amp_bytes = int(precision_info(window_qubits=w)["amp_bytes"]) if mode == "hgs" else 8
    ram_cap = _cpu_max_workers_for_ram(_host_ram_gb(), window_qubits=w, amp_bytes=amp_bytes) if mode == "hgs" else None
    cpu_cap = min(cpus, ram_cap) if ram_cap is not None else cpus

    if is_gpu:
        if workers > 0:
            w_gpu = max(1, int(workers))
        else:
            probed = detect_opencl_gpus()
            if probed:
                cap = sum(
                    _gpu_max_workers(float(g.get("vram_gb", 8.0)), window_qubits=w, amp_bytes=amp_bytes)
                    if mode == "hgs" else int(g["max_workers"])
                    for g in probed
                )
                if mode == "hgs" and w == DEFAULT_WINDOW_QUBITS:
                    cap = min(cap, sum(int(g["max_workers"]) for g in probed))
                if cap == 0:
                    n_cpu = max(1, min(cpu_cap, cpus))
                    return 0, n_cpu, []
                w_gpu = min(max(cpus, 4 * len(probed)), cap) if cpus <= 4 else min(cpus, cap)
            else:
                w_gpu = max(1, cpus)
        return w_gpu, 0, gpu_ids

    n_cpu = max(1, int(workers) if workers > 0 else cpu_cap)
    return 0, n_cpu, []


def _run_shots_with_sim(
    sim: "QrackSimulator",
    mode: str,
    n_shots: int,
    n_blocks: int,
    rng: random.Random,
    noise: SqaleNoiseParams,
    cz_cdf: Tuple[float, ...],
    ft_anc: Optional[int],
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Tuple[np.ndarray, np.ndarray]:
    records = np.empty((n_shots, 8 * n_blocks), dtype=np.uint8)
    loss_stages = np.full((n_shots, 8 * n_blocks), LOSS_ALIVE, dtype=np.int8)
    if mode == "hgs":
        for i in range(n_shots):
            run_hgs_shot(
                sim, n_blocks, rng, noise, cz_cdf, records[i], loss_stages[i],
                ft_ancilla=ft_anc, window_qubits=window_qubits,
            )
    elif mode == "stateprep":
        zero_phases = ((0,) * 8,) * n_blocks
        for i in range(n_shots):
            run_separable_shot(
                sim, n_blocks, zero_phases, rng, noise, cz_cdf, records[i], loss_stages[i], ft_ancilla=ft_anc
            )
    elif mode == "qubo":
        if n_blocks != 10:
            raise ValueError("Mortgage-Pooling QUBO requires n_blocks=10")
        for i in range(n_shots):
            run_separable_shot(
                sim, 10, _MP_BLOCK_PHASES, rng, noise, cz_cdf, records[i], loss_stages[i], ft_ancilla=ft_anc
            )
    else:
        raise ValueError(f"Unknown simulation mode: {mode}")
    return records, loss_stages


def _persistent_worker_loop(
    task_queue: Any,
    result_queue: Any,
    mode: str,
    n_blocks: int,
    noise_dict: Dict[str, Any],
    is_gpu: bool,
    is_cpu_gpu_hybrid: bool,
    is_stab: bool,
    device_id: Optional[int],
    ft_prep: bool,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> None:
    """Long-lived worker process pulling micro-chunks from ``task_queue`` until ``None``."""
    worker_kind = "gpu" if is_gpu else "cpu"
    try:
        # Prevent BLAS/OpenMP oversubscription across concurrent worker processes.
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        w = validate_window_qubits(window_qubits, mode=mode)
        noise = SqaleNoiseParams(**noise_dict)
        cz_cdf = noise.cz_pauli_cdf()
        if mode == "hgs":
            n_q = w + (1 if ft_prep else 0)
            ft_anc = w if ft_prep else None
        else:
            n_q = 9 if ft_prep else 8
            ft_anc = 8 if ft_prep else None

        sim = make_simulator(
            n_q,
            is_gpu=is_gpu,
            is_stabilizer_hybrid=is_stab,
            is_schmidt_decompose=True,
            is_cpu_gpu_hybrid=is_cpu_gpu_hybrid,
            device_id=device_id,
            concurrency=1,
        )
        # Signal parent that simulator / OpenCL JIT initialization succeeded.
        result_queue.put((-2, None, None, worker_kind))

        while True:
            item = task_queue.get()
            if item is None:
                break
            chunk_idx, chunk_shots, chunk_seed = item
            rng = random.Random(chunk_seed)
            rec, ls = _run_shots_with_sim(
                sim, mode, chunk_shots, n_blocks, rng, noise, cz_cdf, ft_anc, window_qubits=w
            )
            result_queue.put((chunk_idx, rec, ls, worker_kind))
    except Exception:  # noqa: BLE001
        result_queue.put((-1, traceback.format_exc(), None, worker_kind))


def _worker_simulate_chunk(
    args: Tuple[Any, ...]
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Single-chunk helper kept for direct compatibility and inline 1-worker runs."""
    if len(args) == 9:
        mode, n_shots, n_blocks, seed, noise_dict, is_gpu, is_stab, device_id, ft_prep = args
        window_qubits = DEFAULT_WINDOW_QUBITS
    else:
        mode, n_shots, n_blocks, seed, noise_dict, is_gpu, is_stab, device_id, ft_prep, window_qubits = args
    w = validate_window_qubits(window_qubits, mode=mode)
    noise = SqaleNoiseParams(**noise_dict)
    cz_cdf = noise.cz_pauli_cdf()
    rng = random.Random(seed)
    if mode == "hgs":
        n_q = w + (1 if ft_prep else 0)
        ft_anc = w if ft_prep else None
    else:
        n_q = 9 if ft_prep else 8
        ft_anc = 8 if ft_prep else None

    sim = make_simulator(
        n_q,
        is_gpu=is_gpu,
        is_stabilizer_hybrid=is_stab,
        is_schmidt_decompose=True,
        device_id=device_id,
        concurrency=1,
    )
    t0 = time.perf_counter()
    records, loss_stages = _run_shots_with_sim(
        sim, mode, n_shots, n_blocks, rng, noise, cz_cdf, ft_anc, window_qubits=w
    )
    dt = time.perf_counter() - t0
    return records, loss_stages, dt


def _format_exitcode(code: Optional[int]) -> str:
    if code is None:
        return "None"
    if code < 0:
        try:
            return f"{code} ({signal.Signals(-code).name})"
        except ValueError:
            return str(code)
    return str(code)


def _simulate_batch_with_stats(
    mode: str,
    n_shots: int,
    *,
    n_blocks: int = 10,
    noise: Optional[SqaleNoiseParams] = None,
    seed: int = 20261218,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    is_stabilizer_hybrid: bool = False,
    ft_prep: bool = False,
    progress: bool = False,
    chunk_size: Optional[int] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]:
    """Run ``n_shots`` trajectories and return ``(records, loss_stages, wall, stats)``."""
    w = validate_window_qubits(window_qubits, mode=mode)
    params = SqaleNoiseParams() if noise is None else noise
    noise_dict = params.to_dict()

    w_gpu, w_cpu, gpu_ids = resolve_worker_topology(
        mode,
        workers=workers,
        is_gpu=is_gpu,
        gpus=gpus,
        gpu_workers=gpu_workers,
        cpu_workers=cpu_workers,
        force_gpu=force_gpu,
        window_qubits=w,
    )
    total_workers = max(1, min(w_gpu + w_cpu, max(1, int(n_shots))))
    if total_workers < w_gpu + w_cpu:
        # Shrink excess workers when n_shots is tiny (e.g. unit tests)
        w_gpu = min(w_gpu, total_workers)
        w_cpu = total_workers - w_gpu

    if total_workers == 1:
        use_gpu = w_gpu > 0
        dev = gpu_ids[0] if (use_gpu and gpu_ids) else None
        if use_gpu and force_gpu:
            # Inline single pure-GPU run
            noise_obj = SqaleNoiseParams(**noise_dict)
            n_q = (w + (1 if ft_prep else 0)) if mode == "hgs" else (9 if ft_prep else 8)
            ft_anc = (w if ft_prep else None) if mode == "hgs" else (8 if ft_prep else None)
            sim = make_simulator(
                n_q, is_gpu=True, is_stabilizer_hybrid=is_stabilizer_hybrid,
                is_schmidt_decompose=True, is_cpu_gpu_hybrid=False, device_id=dev, concurrency=1,
            )
            t0 = time.perf_counter()
            rec, ls = _run_shots_with_sim(
                sim, mode, n_shots, n_blocks, random.Random(seed), noise_obj, noise_obj.cz_pauli_cdf(),
                ft_anc, window_qubits=w,
            )
            wall = time.perf_counter() - t0
        else:
            rec, ls, wall = _worker_simulate_chunk(
                (mode, n_shots, n_blocks, seed, noise_dict, use_gpu, is_stabilizer_hybrid, dev, ft_prep, w)
            )
        stats = {
            "wall_s": wall,
            "init_s": 0.0,
            "steady_s": max(1e-6, wall),
            "steady_shots_per_s": n_shots / max(1e-6, wall),
            "wall_shots_per_s": n_shots / max(wall, 1e-9),
            "gpu_workers": 1 if use_gpu else 0,
            "cpu_workers": 0 if use_gpu else 1,
            "gpu_shots": n_shots if use_gpu else 0,
            "cpu_shots": 0 if use_gpu else n_shots,
        }
        return rec, ls, wall, stats

    # Dynamic micro-chunking for load balancing across heterogeneous GPU & CPU workers.
    if chunk_size is not None and chunk_size > 0:
        csize = int(chunk_size)
    else:
        target_chunks = max(total_workers * 6, min(256, max(1, n_shots // 64)))
        if w >= 32:
            min_csize, max_csize = 1, 1
        elif w >= 30:
            min_csize, max_csize = 1, 2
        elif w >= 28:
            min_csize, max_csize = 1, 4
        elif w >= 24:
            min_csize, max_csize = 1, 16
        else:
            min_csize = 1 if n_shots < total_workers * 8 else 8
            max_csize = 500
        csize = max(min_csize, min(max_csize, (n_shots + target_chunks - 1) // target_chunks))

    chunks: List[Tuple[int, int, int]] = []
    offset = 0
    c_idx = 0
    while offset < n_shots:
        cnt = min(csize, n_shots - offset)
        chunks.append((c_idx, cnt, seed + 100003 * c_idx))
        offset += cnt
        c_idx += 1

    ctx = mp.get_context("spawn")
    task_q: Any = ctx.Queue()
    result_q: Any = ctx.Queue()

    proc_info: List[Tuple[Any, str]] = []
    for i in range(w_gpu):
        dev = gpu_ids[i % len(gpu_ids)] if gpu_ids else 0
        p = ctx.Process(
            target=_persistent_worker_loop,
            args=(task_q, result_q, mode, n_blocks, noise_dict, True, not force_gpu, is_stabilizer_hybrid, dev, ft_prep, w),
            daemon=True,
        )
        proc_info.append((p, "gpu"))
    for _ in range(w_cpu):
        p = ctx.Process(
            target=_persistent_worker_loop,
            args=(task_q, result_q, mode, n_blocks, noise_dict, False, False, is_stabilizer_hybrid, None, ft_prep, w),
            daemon=True,
        )
        proc_info.append((p, "cpu"))

    t0 = time.perf_counter()
    for p, _ in proc_info:
        p.start()

    for item in chunks:
        task_q.put(item)
    for _ in proc_info:
        task_q.put(None)

    done_chunks: List[Tuple[int, np.ndarray, np.ndarray]] = []
    shots_done = 0
    last_print = t0
    gpu_shots = 0
    cpu_shots = 0
    ready_workers = 0
    t_first_ready: Optional[float] = None
    t_all_ready: Optional[float] = None
    shots_at_all_ready: Optional[int] = None
    failed = False

    def _check_worker_health() -> None:
        for p, kind in proc_info:
            if p.exitcode is not None and p.exitcode != 0:
                raise RuntimeError(
                    f"Worker ({kind}) died unexpectedly with exitcode={_format_exitcode(p.exitcode)}"
                )

    def _handle_message(msg: Tuple[Any, Any, Any, str]) -> None:
        nonlocal shots_done, gpu_shots, cpu_shots, last_print, ready_workers, t_first_ready, t_all_ready, shots_at_all_ready
        c_idx_r, rec_r, ls_r, kind_r = msg
        if c_idx_r == -2:
            ready_workers += 1
            now_r = time.perf_counter()
            if t_first_ready is None:
                t_first_ready = now_r
            if ready_workers >= len(proc_info) and t_all_ready is None:
                t_all_ready = now_r
                shots_at_all_ready = shots_done
            return
        if c_idx_r == -1:
            raise RuntimeError(f"Worker ({kind_r}) failed:\n{rec_r}")
        done_chunks.append((c_idx_r, rec_r, ls_r))
        n_r = int(rec_r.shape[0])
        shots_done += n_r
        if kind_r == "gpu":
            gpu_shots += n_r
        else:
            cpu_shots += n_r
        now = time.perf_counter()
        if progress and (now - last_print >= 3.0 or shots_done == n_shots):
            elapsed = max(1e-6, now - t0)
            rate = shots_done / elapsed
            eta = (n_shots - shots_done) / max(rate, 1e-9)
            pct = 100.0 * shots_done / max(1, n_shots)
            print(
                f"  [{mode}] {shots_done:,}/{n_shots:,} shots ({pct:.1f}%) | "
                f"{rate:.1f} shots/s (GPU: {w_gpu}w/{gpu_shots:,}s, CPU: {w_cpu}w/{cpu_shots:,}s) | "
                f"ETA {_format_eta(eta)}",
                flush=True,
            )
            last_print = now

    try:
        while len(done_chunks) < len(chunks):
            try:
                msg = result_q.get(timeout=1.0)
            except queue.Empty:
                _check_worker_health()
                if all(not p.is_alive() for p, _ in proc_info):
                    while True:
                        try:
                            msg = result_q.get_nowait()
                        except queue.Empty:
                            break
                        _handle_message(msg)
                    if len(done_chunks) < len(chunks):
                        _check_worker_health()
                        raise RuntimeError("All worker processes exited before completing all chunks")
                continue
            _handle_message(msg)
    except Exception:
        failed = True
        raise
    finally:
        if failed:
            for p, _ in proc_info:
                if p.is_alive():
                    p.terminate()
        for p, _ in proc_info:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        for q in (task_q, result_q):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:  # noqa: BLE001
                pass

    wall = time.perf_counter() - t0
    all_ready_init_s = max(0.0, t_all_ready - t0) if t_all_ready is not None else None
    first_ready_init_s = max(0.0, t_first_ready - t0) if t_first_ready is not None else None
    shots_after_all = (n_shots - shots_at_all_ready) if shots_at_all_ready is not None else 0
    if all_ready_init_s is not None and shots_after_all >= max(1, n_shots // 4) and (wall - all_ready_init_s) >= 0.05:
        init_s = all_ready_init_s
        steady_s = max(1e-6, wall - init_s)
        steady_shots = shots_after_all
    elif first_ready_init_s is not None:
        init_s = first_ready_init_s
        steady_s = max(1e-6, wall - init_s)
        steady_shots = n_shots
    else:
        init_s = 0.0
        steady_s = max(1e-6, wall)
        steady_shots = n_shots
    stats = {
        "wall_s": wall,
        "init_s": init_s,
        "steady_s": steady_s,
        "steady_shots_per_s": steady_shots / steady_s,
        "wall_shots_per_s": n_shots / max(wall, 1e-9),
        "gpu_workers": w_gpu,
        "cpu_workers": w_cpu,
        "gpu_shots": gpu_shots,
        "cpu_shots": cpu_shots,
    }
    done_chunks.sort(key=lambda t: t[0])
    records = np.concatenate([t[1] for t in done_chunks], axis=0)
    loss_stages = np.concatenate([t[2] for t in done_chunks], axis=0)
    return records, loss_stages, wall, stats


def simulate_batch(
    mode: str,
    n_shots: int,
    *,
    n_blocks: int = 10,
    noise: Optional[SqaleNoiseParams] = None,
    seed: int = 20261218,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    is_stabilizer_hybrid: bool = False,
    ft_prep: bool = False,
    progress: bool = False,
    chunk_size: Optional[int] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run ``n_shots`` trajectories across a heterogeneous CPU+GPU dynamic-chunk worker pool."""
    records, loss_stages, wall, _ = _simulate_batch_with_stats(
        mode,
        n_shots,
        n_blocks=n_blocks,
        noise=noise,
        seed=seed,
        workers=workers,
        is_gpu=is_gpu,
        gpus=gpus,
        gpu_workers=gpu_workers,
        cpu_workers=cpu_workers,
        force_gpu=force_gpu,
        is_stabilizer_hybrid=is_stabilizer_hybrid,
        ft_prep=ft_prep,
        progress=progress,
        chunk_size=chunk_size,
        window_qubits=window_qubits,
    )
    return records, loss_stages, wall


# ---------------------------------------------------------------------------
# Phase 5: Classical Decoding, Postselection & Statistical Diagnostics
# ---------------------------------------------------------------------------


def save_dataset_npz(
    path: Path,
    records: np.ndarray,
    loss_stages: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        records=records.astype(np.uint8, copy=False),
        loss_stages=loss_stages.astype(np.int8, copy=False),
        metadata=np.array([json.dumps(metadata)], dtype=object),
    )


def load_dataset_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["metadata"][0]))
    return data["records"], data["loss_stages"], meta


def decode_832_dataset(
    records: np.ndarray,
    max_recovered_blocks: int = 0,
    *,
    apply_mp_xors: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized [[8,3,2]] decoder with single-erasure recovery up to ``max_recovered_blocks``.

    Returns:
      * ``accepted_mask``: bool[N]
      * ``logical_bits``: uint8[N_acc, 3*B]
      * ``n_recovered_per_shot``: uint8[N_acc] (count of 1-erasure reconstructed blocks)
    """
    n_shots, n_phys = records.shape
    if n_phys % 8 != 0:
        raise ValueError(f"Expected multiple of 8 physical qubits, got {n_phys}")
    n_blocks = n_phys // 8
    blk = records.reshape(n_shots, n_blocks, 8)
    erased = blk == ERASED
    n_erased = erased.sum(axis=2)  # [N, B]
    clean = np.where(erased, 0, blk).astype(np.uint8)
    parity = clean.sum(axis=2) & 1  # [N, B]

    # Intact blocks must have even parity; 1-erasure blocks reconstruct uniquely; >=2 reject
    intact_ok = (n_erased == 0) & (parity == 0)
    one_erased = n_erased == 1
    block_ok = intact_ok | one_erased
    n_rec_total = one_erased.sum(axis=1)
    accepted = block_ok.all(axis=1) & (n_rec_total <= max_recovered_blocks)

    if not np.any(accepted):
        return accepted, np.empty((0, 3 * n_blocks), dtype=np.uint8), np.empty((0,), dtype=np.uint8)

    acc_clean = clean[accepted].copy()
    acc_erased = erased[accepted]
    acc_one = one_erased[accepted]
    acc_par = parity[accepted]
    # For single-erasure blocks, y_s = xor_{j != s} y_j = parity of remaining bits (erased was set to 0)
    fill_mask = acc_erased & acc_one[:, :, None]
    acc_clean[fill_mask] = np.broadcast_to(acc_par[:, :, None], acc_clean.shape)[fill_mask]

    # Decode logical Xbar_0=(0,1,2,3), Xbar_1=(0,1,4,5), Xbar_2=(0,2,4,6)
    x0 = (acc_clean[:, :, 0] ^ acc_clean[:, :, 1] ^ acc_clean[:, :, 2] ^ acc_clean[:, :, 3])
    x1 = (acc_clean[:, :, 0] ^ acc_clean[:, :, 1] ^ acc_clean[:, :, 4] ^ acc_clean[:, :, 5])
    x2 = (acc_clean[:, :, 0] ^ acc_clean[:, :, 2] ^ acc_clean[:, :, 4] ^ acc_clean[:, :, 6])
    logical = np.stack([x0, x1, x2], axis=2).reshape(-1, 3 * n_blocks).astype(np.uint8)

    if apply_mp_xors and n_blocks == 10:
        # Exact Eqs. (27)-(29) from Cole et al.: computed from raw decoded bits
        b1 = logical[:, 1].copy()
        b3 = logical[:, 3].copy()
        b5 = logical[:, 5].copy()
        b26 = logical[:, 26].copy()
        b28 = logical[:, 28].copy()
        logical[:, 1] = b1 ^ b5
        logical[:, 5] = b5 ^ b3
        logical[:, 26] = b26 ^ b28

    return accepted, logical, n_rec_total[accepted].astype(np.uint8)


def tesseract_decode_block(trits16: Sequence[int], policy: str) -> Optional[Tuple[int, ...]]:
    """Decode one 16-trit [[16,6,4]] tesseract block under policy in TESSERACT_POLICIES."""
    if policy not in TESSERACT_POLICIES:
        raise ValueError(f"Unknown tesseract policy: {policy}")
    lost = [i for i, v in enumerate(trits16) if v == ERASED]
    w_l = len(lost)
    vals = [0 if v == ERASED else int(v) for v in trits16]
    syn = 0
    for i, v in enumerate(vals):
        if v:
            syn ^= TESSERACT_COL_SYNDROMES[i]

    if policy == "L0Z0":
        return tuple(vals) if (w_l == 0 and syn == 0) else None

    if policy == "L0Z1":
        if w_l != 0:
            return None
        if syn == 0:
            return tuple(vals)
        col = TESSERACT_SYN_TO_COL.get(syn)
        if col is None:
            return None
        vals[col] ^= 1
        return tuple(vals)

    if policy in ("L3Z0", "L3Z0+L1Z1"):
        if w_l > 3:
            return None
        # Loss-only step: unique erasure assignment giving trivial 5-bit syndrome (cubic-cell check)
        sols = []
        for mask in range(1 << w_l):
            s = syn
            for k, site in enumerate(lost):
                if (mask >> k) & 1:
                    s ^= TESSERACT_COL_SYNDROMES[site]
            if s == 0:
                sols.append(mask)
        if len(sols) == 1:
            mask = sols[0]
            for k, site in enumerate(lost):
                vals[site] = (mask >> k) & 1
            return tuple(vals)
        if policy == "L3Z0":
            return None

        # Mixed step: w_L <= 1 combined with 1 physical Z error on a surviving atom
        if w_l <= 1:
            z_sols = []
            for mask in range(1 << w_l):
                s = syn
                for k, site in enumerate(lost):
                    if (mask >> k) & 1:
                        s ^= TESSERACT_COL_SYNDROMES[site]
                col = TESSERACT_SYN_TO_COL.get(s)
                if col is not None and col not in lost:
                    z_sols.append((mask, col))
            if len(z_sols) == 1:
                mask, col = z_sols[0]
                for k, site in enumerate(lost):
                    vals[site] = (mask >> k) & 1
                vals[col] ^= 1
                return tuple(vals)
        return None
    return None


def decode_tesseract_dataset(records: np.ndarray) -> Dict[str, Any]:
    """Re-analyze 80-trit state-prep dataset as five [[16,6,4]] tesseract blocks."""
    n_shots, n_phys = records.shape
    if n_phys % 16 != 0:
        raise ValueError(f"Expected multiple of 16 physical qubits, got {n_phys}")
    n_pairs = n_phys // 16
    n_even_checks = 3 * n_pairs
    results: Dict[str, Any] = {}
    strict_kx = 0
    pair0_mixed_counts = Counter()

    for pol in TESSERACT_POLICIES:
        n_acc = 0
        k_x = 0
        for s in range(n_shots):
            row = records[s]
            ok = True
            on_target = True
            for p_idx in range(n_pairs):
                rec = tesseract_decode_block(row[16 * p_idx:16 * (p_idx + 1)], pol)
                if rec is None:
                    ok = False
                    break
                # Compute 6 logical X outcomes via L_X
                lx = [sum(int(TESSERACT_LX[j, c]) * rec[c] for c in range(16)) & 1 for j in range(6)]
                if p_idx == 0 and pol == "L3Z0+L1Z1":
                    pair0_mixed_counts[tuple(lx)] += 1
                if lx[0] != 0 or lx[2] != 0 or lx[4] != 0:
                    on_target = False
            if ok:
                n_acc += 1
                if on_target:
                    k_x += 1
        q_x = (k_x / n_acc) if n_acc > 0 else 0.0
        if pol == "L0Z0":
            strict_kx = k_x
        results[pol] = {
            "N_acc": n_acc,
            "acceptance_rate": n_acc / n_shots if n_shots else 0.0,
            "K_X": k_x,
            "Q_X": q_x,
            "per_logical_agreement": (q_x ** (1.0 / n_even_checks)) if q_x > 0 else 0.0,
            "K_X_gain_vs_strict": (k_x / strict_kx) if strict_kx > 0 else None,
        }

    # Format 64-outcome pair (0,1) distribution under Mixed Recovery
    tot_p0 = sum(pair0_mixed_counts.values())
    pair0_hist = [0.0] * 64
    if tot_p0 > 0:
        for (l0, l1, l2, l3, l4, l5), cnt in pair0_mixed_counts.items():
            even_idx = (l0 << 2) | (l2 << 1) | l4
            odd_idx = (l1 << 2) | (l3 << 1) | l5
            pair0_hist[(even_idx << 3) | odd_idx] = cnt / tot_p0

    return {
        "n_raw": n_shots,
        "n_pairs": n_pairs,
        "policies": results,
        "pair0_mixed_6lq_hist": pair0_hist,
    }


# ---------------------------------------------------------------------------
# Exact O(B) HGS transfer matrix, 6LQ marginals, and Robbins anytime-valid CIs
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=64)
def _hgs_block_matrices(block_idx: int) -> Tuple[Tuple[Tuple[int, ...], ...], ...]:
    """4-state (a0, a1^a2) exact integer transfer matrices M[xb][prev_s][curr_s] for HGS."""
    bm = []
    for xb in range(8):
        x0, x1, x2 = (xb >> 2) & 1, (xb >> 1) & 1, xb & 1
        mat = []
        for ps in range(4):
            pa0, pa12 = (ps >> 1) & 1, ps & 1
            row = [0, 0, 0, 0]
            for z in range(8):
                z0, z1, z2 = (z >> 2) & 1, (z >> 1) & 1, z & 1
                cs = (z0 << 1) | (z1 ^ z2)
                if block_idx in (0, 1):
                    intra = z0 & (z1 ^ z2)
                elif block_idx % 2 == 0:
                    intra = z0 & z1 & z2
                else:
                    intra = 0
                ph = intra ^ (x0 & z0) ^ (x1 & z1) ^ (x2 & z2)
                if block_idx > 0:
                    ph ^= (pa0 & (z1 ^ z2)) ^ (pa12 & z0)
                row[cs] += -1 if ph else 1
            mat.append(tuple(row))
        bm.append(tuple(mat))
    return tuple(bm)


def hgs_exact_in_support(logical_bits_3b: Sequence[int]) -> bool:
    """Exact O(B) membership test in the uniform support |S(B)| = 2^{2B-2} of the HGS circuit."""
    n_blocks = len(logical_bits_3b) // 3
    x0 = (int(logical_bits_3b[0]) << 2) | (int(logical_bits_3b[1]) << 1) | int(logical_bits_3b[2])
    v = list(_hgs_block_matrices(0)[x0][0])
    for b in range(1, n_blocks):
        xb = (
            (int(logical_bits_3b[3 * b]) << 2)
            | (int(logical_bits_3b[3 * b + 1]) << 1)
            | int(logical_bits_3b[3 * b + 2])
        )
        m = _hgs_block_matrices(b)[xb]
        v = [
            v[0] * m[0][c] + v[1] * m[1][c] + v[2] * m[2][c] + v[3] * m[3][c]
            for c in range(4)
        ]
        if not any(v):
            return False
    return (v[0] + v[1] + v[2] + v[3]) != 0


def hgs_support_log2_size(n_blocks: int) -> int:
    return 2 * n_blocks - 2


def hgs_pair_ideal_marginals(n_blocks: int = 10) -> List[List[float]]:
    """Exact 64-outcome 6LQ ideal marginals for disjoint pairs (0,1), (2,3), ..., (B-2,B-1)."""
    def mat_sq_fixed(b: int, xb: int) -> np.ndarray:
        m = np.array(_hgs_block_matrices(b)[xb], dtype=np.float64)
        t = np.zeros((16, 16), dtype=np.float64)
        for p1 in range(4):
            for p2 in range(4):
                r = p1 * 4 + p2
                t[r] = np.outer(m[p1], m[p2]).reshape(16) / 64.0
        return t

    def mat_sq_sum(b: int) -> np.ndarray:
        return sum(mat_sq_fixed(b, xb) for xb in range(8))

    sums = [mat_sq_sum(b) for b in range(n_blocks)]
    marginals: List[List[float]] = []
    for p_idx in range(n_blocks // 2):
        b_l, b_r = 2 * p_idx, 2 * p_idx + 1
        v_l = np.zeros(16, dtype=np.float64)
        v_l[0] = 1.0
        for b in range(b_l):
            v_l = v_l @ sums[b]
        v_r = np.ones(16, dtype=np.float64)
        for b in range(n_blocks - 1, b_r, -1):
            v_r = sums[b] @ v_r
        probs = np.zeros(64, dtype=np.float64)
        for x_l in range(8):
            v1 = v_l @ mat_sq_fixed(b_l, x_l)
            for x_r in range(8):
                v2 = v1 @ mat_sq_fixed(b_r, x_r)
                probs[(x_l << 3) | x_r] = float(v2 @ v_r)
        marginals.append(probs.tolist())
    return marginals


def _robbins_log_score(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -1e9
    if p >= 1.0:
        return 0.0 if k == n else -1e9
    return (
        math.log(n + 1)
        + math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def robbins_ci(n: int, k: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Anytime-valid Robbins confidence interval (Appendix H): R(n,k;p) > alpha."""
    if n <= 0:
        return (0.0, 1.0)
    thr = math.log(alpha)
    p_hat = k / n
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, p_hat
        for _ in range(80):
            m = 0.5 * (a + b)
            if _robbins_log_score(n, k, m) > thr:
                b = m
            else:
                a = m
        lo = b
    if k == n:
        hi = 1.0
    else:
        a, b = p_hat, 1.0
        for _ in range(80):
            m = 0.5 * (a + b)
            if _robbins_log_score(n, k, m) > thr:
                a = m
            else:
                b = m
        hi = a
    return (lo, hi)


def clopper_pearson_ci(n: int, k: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson binomial CI for comparison with Appendix H footnote."""
    if n <= 0:
        return (0.0, 1.0)
    try:
        from scipy.stats import beta as beta_dist

        lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
        hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
        return (lo, hi)
    except Exception:  # noqa: BLE001
        return robbins_ci(n, k, alpha=alpha)


def nlxeb_uniform(n_acc: int, n_hits: int, n_logical: int, log2_support: int) -> Dict[str, Any]:
    """Compute NL-XEB and Robbins/Clopper-Pearson 95% CIs for uniform-support distributions."""
    p_unif = 2.0 ** (log2_support - n_logical)
    denom = 1.0 - p_unif

    def to_xeb(q: float) -> float:
        return (q - p_unif) / denom

    if n_acc == 0:
        return {
            "accepted": 0,
            "supported": 0,
            "nlxeb": 0.0,
            "robbins_95": [0.0, 1.0],
            "clopper_pearson_95": [0.0, 1.0],
        }
    q_hat = n_hits / n_acc
    r_lo, r_hi = robbins_ci(n_acc, n_hits)
    cp_lo, cp_hi = clopper_pearson_ci(n_acc, n_hits)
    return {
        "accepted": int(n_acc),
        "supported": int(n_hits),
        "support_fraction": q_hat,
        "nlxeb": to_xeb(q_hat),
        "robbins_95": [to_xeb(r_lo), to_xeb(r_hi)],
        "clopper_pearson_95": [to_xeb(cp_lo), to_xeb(cp_hi)],
    }


def analyze_stabilizer_correlations(
    records: np.ndarray,
    *,
    n_bootstrap: int = 400,
    seed: int = 1234,
) -> Dict[str, Any]:
    """Analyze Fig. 4d parity-failure correlations conditioned on all atoms surviving."""
    n_shots, n_phys = records.shape
    n_blocks = n_phys // 8
    blk = records.reshape(n_shots, n_blocks, 8)
    all_alive = (blk != ERASED).all(axis=(1, 2))
    n_alive = int(all_alive.sum())

    # Single-block parity pass conditioned on that block's 8 atoms surviving
    blk_alive = (blk != ERASED).all(axis=2)
    clean = np.where(blk == ERASED, 0, blk).astype(np.uint8)
    blk_fail = (clean.sum(axis=2) & 1).astype(np.float64)
    per_block_pass_cond_blk = [
        float(1.0 - blk_fail[blk_alive[:, b], b].mean()) if blk_alive[:, b].any() else 0.0
        for b in range(n_blocks)
    ]

    if n_alive < 5:
        return {
            "n_all_alive": n_alive,
            "all_alive_fraction": n_alive / n_shots if n_shots else 0.0,
            "single_block_pass_cond_block": float(np.mean(per_block_pass_cond_blk)),
            "single_block_pass_all80": 0.0,
            "joint_pass_all80": 0.0,
            "indep_joint_product": 0.0,
            "corr_matrix": np.eye(n_blocks).tolist(),
            "mean_corr_by_sep": {},
        }

    fails = blk_fail[all_alive]  # [n_alive, B], 1=fail, 0=pass
    pass_rates = 1.0 - fails.mean(axis=0)
    joint_pass = float((fails.sum(axis=1) == 0).mean())
    indep_prod = float(np.prod(pass_rates))

    std = fails.std(axis=0)
    if np.all(std > 1e-12):
        corr = np.corrcoef(fails, rowvar=False)
    else:
        corr = np.eye(n_blocks)
        for i in range(n_blocks):
            for j in range(n_blocks):
                if i != j and std[i] > 1e-12 and std[j] > 1e-12:
                    corr[i, j] = np.corrcoef(fails[:, i], fails[:, j])[0, 1]

    rng = np.random.default_rng(seed)
    sep_stats: Dict[str, Dict[str, Any]] = {}
    for sep in range(1, n_blocks):
        pairs = [(i, i + sep) for i in range(n_blocks - sep)]
        vals = [float(corr[i, j]) for i, j in pairs]
        mean_val = float(np.mean(vals))
        boot_means = []
        if n_bootstrap > 0 and n_alive >= 20:
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n_alive, size=n_alive)
                fb = fails[idx]
                sb = fb.std(axis=0)
                if np.any(sb <= 1e-12):
                    continue
                cb = np.corrcoef(fb, rowvar=False)
                boot_means.append(float(np.mean([cb[i, j] for i, j in pairs])))
        if boot_means:
            ci_lo = float(np.percentile(boot_means, 2.5))
            ci_hi = float(np.percentile(boot_means, 97.5))
        else:
            ci_lo, ci_hi = mean_val, mean_val
        sep_stats[str(sep)] = {"mean": mean_val, "ci_95": [ci_lo, ci_hi]}

    return {
        "n_all_alive": n_alive,
        "all_alive_fraction": n_alive / n_shots if n_shots else 0.0,
        "single_block_pass_cond_block": float(np.mean(per_block_pass_cond_blk)),
        "single_block_pass_all80": float(np.mean(pass_rates)),
        "per_block_pass_all80": [float(x) for x in pass_rates],
        "joint_pass_all80": joint_pass,
        "indep_joint_product": indep_prod,
        "joint_to_indep_ratio": (joint_pass / indep_prod) if indep_prod > 0 else None,
        "corr_matrix": corr.tolist(),
        "mean_corr_by_sep": sep_stats,
    }


def analyze_hgs_dataset(records: np.ndarray, *, n_bootstrap: int = 300) -> Dict[str, Any]:
    """Complete Phase 5 analysis for an HGS dataset (r=0..B sweep, 6LQ marginals, correlations)."""
    n_shots, n_phys = records.shape
    n_blocks = n_phys // 8
    n_logical = 3 * n_blocks
    log2_s = hgs_support_log2_size(n_blocks)

    # Decode once under max recovery r=B, then slice by n_recovered_per_shot <= r!
    _, logical_all, n_rec_all = decode_832_dataset(records, max_recovered_blocks=n_blocks)
    in_supp = np.array([hgs_exact_in_support(logical_all[i]) for i in range(len(logical_all))], dtype=bool)

    sweep: List[Dict[str, Any]] = []
    for r in range(n_blocks + 1):
        mask_r = n_rec_all <= r
        n_acc = int(mask_r.sum())
        n_hits = int(in_supp[mask_r].sum())
        entry = nlxeb_uniform(n_acc, n_hits, n_logical, log2_s)
        entry["max_recovered_blocks"] = r
        entry["yield"] = n_acc / n_shots if n_shots else 0.0
        sweep.append(entry)

    strict_hits = sweep[0]["supported"]
    rec_hits = sweep[n_blocks]["supported"]
    support_gain = (rec_hits / strict_hits) if strict_hits > 0 else None

    # 6-logical-qubit marginals (local postselection per disjoint pair)
    ideal_marginals = hgs_pair_ideal_marginals(n_blocks)
    blk = records.reshape(n_shots, n_blocks, 8)
    pair_metrics: List[Dict[str, Any]] = []
    strict_xebs = []
    rec_xebs = []
    for p_idx in range(n_blocks // 2):
        b_l, b_r = 2 * p_idx, 2 * p_idx + 1
        pair_rec = blk[:, [b_l, b_r], :].reshape(n_shots, 16)
        p_ideal = np.array(ideal_marginals[p_idx], dtype=np.float64)
        sum_p2 = float(np.sum(p_ideal ** 2))
        denom = sum_p2 - (1.0 / 64.0)

        p_entry: Dict[str, Any] = {"pair": [b_l + 1, b_r + 1], "ideal": p_ideal.tolist()}
        for label, max_r in (("strict", 0), ("recovered", 2)):
            _, log6, _ = decode_832_dataset(pair_rec, max_recovered_blocks=max_r)
            hist = np.zeros(64, dtype=np.float64)
            if len(log6) > 0:
                idx6 = (
                    (log6[:, 0].astype(np.int64) << 5)
                    | (log6[:, 1].astype(np.int64) << 4)
                    | (log6[:, 2].astype(np.int64) << 3)
                    | (log6[:, 3].astype(np.int64) << 2)
                    | (log6[:, 4].astype(np.int64) << 1)
                    | log6[:, 5].astype(np.int64)
                )
                hist = np.bincount(idx6, minlength=64).astype(np.float64) / len(log6)
                avg_p = float(np.mean(p_ideal[idx6]))
                xeb = (avg_p - 1.0 / 64.0) / denom
            else:
                xeb = 0.0
            p_entry[label] = {"accepted": int(len(log6)), "nlxeb": xeb, "hist": hist.tolist()}
            if label == "strict":
                strict_xebs.append(xeb)
            else:
                rec_xebs.append(xeb)
        pair_metrics.append(p_entry)

    corrs = analyze_stabilizer_correlations(records, n_bootstrap=n_bootstrap)

    return {
        "n_raw": n_shots,
        "n_blocks": n_blocks,
        "n_logical": n_logical,
        "log2_support": log2_s,
        "sweep": sweep,
        "strict": sweep[0],
        "recovered": sweep[n_blocks],
        "support_hit_gain": support_gain,
        "pair_marginals": pair_metrics,
        "pair_avg_nlxeb_strict": float(np.mean(strict_xebs)) if strict_xebs else 0.0,
        "pair_avg_nlxeb_recovered": float(np.mean(rec_xebs)) if rec_xebs else 0.0,
        "correlations": corrs,
    }


def analyze_stateprep_dataset(records: np.ndarray) -> Dict[str, Any]:
    """Analyze State-Prep control under [[8,3,2]] strict postselection and [[16,6,4]] Tesseract."""
    n_shots, n_phys = records.shape
    n_blocks = n_phys // 8
    blk = records.reshape(n_shots, n_blocks, 8)
    corrs = analyze_stabilizer_correlations(records, n_bootstrap=200)

    # Per-block logical X-basis outcomes conditioned on that block being intact & even parity
    trip_counts = np.zeros(8, dtype=np.int64)
    per_block_dist = np.zeros((n_blocks, 8), dtype=np.float64)
    for b in range(n_blocks):
        _, log3, _ = decode_832_dataset(blk[:, b, :], max_recovered_blocks=0)
        if len(log3) > 0:
            idx3 = (log3[:, 0].astype(np.int64) << 2) | (log3[:, 1].astype(np.int64) << 1) | log3[:, 2].astype(np.int64)
            cnt = np.bincount(idx3, minlength=8)
            trip_counts += cnt
            per_block_dist[b] = cnt / len(log3)
    tot_trip = int(trip_counts.sum())
    avg_dist = (trip_counts / tot_trip).tolist() if tot_trip > 0 else [0.0] * 8
    # Index 0 = +++, Index 4 = -++
    acc_strict, _, _ = decode_832_dataset(records, max_recovered_blocks=0)
    tesseract = decode_tesseract_dataset(records) if n_phys % 16 == 0 else None
    return {
        "n_raw": n_shots,
        "n_blocks": n_blocks,
        "strict_yield": float(acc_strict.mean()),
        "strict_accepted": int(acc_strict.sum()),
        "target_ppp": float(avg_dist[0]),
        "error_mpp": float(avg_dist[4]),
        "avg_logical_distribution": avg_dist,
        "per_block_distribution": per_block_dist.tolist(),
        "correlations": corrs,
        "tesseract": tesseract,
    }


# ---------------------------------------------------------------------------
# Mortgage-Pooling exact distribution, LP feasibility, and QUBO energy (Appendix F)
# ---------------------------------------------------------------------------


def _mp_single_block_probs(
    z_qubits: Sequence[int],
    cz_pairs: Sequence[Tuple[int, int]],
    has_ccz: bool,
) -> Tuple[float, ...]:
    """Exact 8-outcome probability distribution for one compiled MP block (bit 0 = local q0)."""
    probs = []
    for x in range(8):
        s = 0
        for z in range(8):
            zs = (z & 1, (z >> 1) & 1, (z >> 2) & 1)
            ph = 0
            for q in z_qubits:
                ph ^= zs[q]
            for i, j in cz_pairs:
                ph ^= zs[i] & zs[j]
            if has_ccz:
                ph ^= zs[0] & zs[1] & zs[2]
            ph ^= ((x & 1) & zs[0]) ^ (((x >> 1) & 1) & zs[1]) ^ (((x >> 2) & 1) & zs[2])
            s += -1 if ph else 1
        probs.append((s / 8.0) ** 2)
    return tuple(probs)


_MP_BLOCK_PROBS: Tuple[Tuple[float, ...], ...] = tuple(
    _mp_single_block_probs(zs, czs, ccz) for zs, czs, ccz in MP_COMPILED_BLOCKS
)
MP_SUM_P2: float = math.prod(sum(p * p for p in bp) for bp in _MP_BLOCK_PROBS)


def mp_ideal_prob(bits_after_xor: Sequence[int]) -> float:
    """Exact probability of a 30-bit post-processed mortgage-pooling string under Fig. 6."""
    # Invert Eqs. (27)-(29): first undo b5' = b5 ^ b3, then undo b1' = b1 ^ b5, and b26' = b26 ^ b28
    b = [int(v) for v in bits_after_xor]
    b[5] ^= b[3]
    b[1] ^= b[5]
    b[26] ^= b[28]
    prob = 1.0
    for blk in range(10):
        idx = b[3 * blk] | (b[3 * blk + 1] << 1) | (b[3 * blk + 2] << 2)
        p = _MP_BLOCK_PROBS[blk][idx]
        if p == 0.0:
            return 0.0
        prob *= p
    return prob


def mp_check_feasible_and_payoff(bits: Sequence[int]) -> Tuple[bool, float, Tuple[int, int, int]]:
    """Exact LP feasibility & payoff check (Eq. 20 & Appendix F)."""
    w = [0, 0, 0]
    payoff = 0.0
    feasible = True
    for i in range(9):
        cnt = 0
        for j in range(3):
            if bits[3 * i + j]:
                cnt += 1
                w[j] += MP_BALANCES[i]
                payoff += MP_BASE_PAYOFFS[i] + 0.1 * (j + 1)
        if cnt > 1:
            feasible = False
    y = (int(bits[27]), int(bits[28]), int(bits[29]))
    for j in range(3):
        if not (MP_MIN_FILLS[j] * y[j] <= w[j] <= MP_CAPACITIES[j] * y[j]):
            feasible = False
    for j in range(3):
        for k in range(j + 1, 3):
            if y[j] and y[k] and abs(w[j] - w[k]) > MP_DELTA:
                feasible = False
    return feasible, round(payoff, 6), (w[0], w[1], w[2])


def mp_qubo_energy(
    bits: Sequence[int],
    *,
    s_obj: float = 1.0,
    s_pool: float = 10000.0,
    s_cross: float = 10000.0,
    big_m: float = 600.0,
    lam_a: float = 20.0,
    lam_p: float = 2.0,
    lam_c: float = 0.48,
) -> float:
    """Evaluate Eqs. (21)-(26) QUBO energy.

    Note: Appendix F publishes instance data (b_i, pi_i, C_j, F_j, Delta) and Table 2's
    QUBO energy (-106.85) but omits the exact penalty scalars (S_pool, S_cross, M, lam_*);
    default scalars reproduce the soft negative-interval penalty scale of Fig. 7.
    """
    w = [0.0, 0.0, 0.0]
    payoff = 0.0
    h_assign = 0.0
    for i in range(9):
        xs = (int(bits[3 * i]), int(bits[3 * i + 1]), int(bits[3 * i + 2]))
        h_assign += xs[0] * xs[1] + xs[0] * xs[2] + xs[1] * xs[2]
        for j in range(3):
            if xs[j]:
                w[j] += MP_BALANCES[i]
                payoff += MP_BASE_PAYOFFS[i] + 0.1 * (j + 1)
    y = (int(bits[27]), int(bits[28]), int(bits[29]))
    h_obj = -payoff / s_obj
    h_pool = sum((w[j] - MP_CAPACITIES[j] * y[j]) * (w[j] - MP_MIN_FILLS[j] * y[j]) for j in range(3)) / s_pool
    h_cross = 0.0
    for j in range(3):
        for k in range(j + 1, 3):
            d_eff = MP_DELTA + big_m * (2 - y[j] - y[k])
            h_cross += (w[j] - w[k]) ** 2 - d_eff ** 2
    h_cross /= s_cross
    return float(h_obj + lam_a * h_assign + lam_p * h_pool + lam_c * h_cross)


def mp_ideal_summary() -> Dict[str, Any]:
    """Enumerate all 2^15 ideal supported mortgage-pooling strings for exact theory reference."""
    import itertools

    nz = [[(x, p) for x, p in enumerate(bp) if p > 1e-12] for bp in _MP_BLOCK_PROBS]
    feas_cnt = 0
    feas_mass = 0.0
    best_pay = 0.0
    energies_all = []
    probs_all = []
    energies_feas = []
    probs_feas = []
    for combo in itertools.product(*nz):
        bits = [0] * 30
        prob = 1.0
        for b, (x, p) in enumerate(combo):
            bits[3 * b] = x & 1
            bits[3 * b + 1] = (x >> 1) & 1
            bits[3 * b + 2] = (x >> 2) & 1
            prob *= p
        b1, b3, b5, b26, b28 = bits[1], bits[3], bits[5], bits[26], bits[28]
        bits[1] = b1 ^ b5
        bits[5] = b5 ^ b3
        bits[26] = b26 ^ b28
        e = mp_qubo_energy(bits)
        energies_all.append(e)
        probs_all.append(prob)
        ok, pay, _ = mp_check_feasible_and_payoff(bits)
        if ok:
            feas_cnt += 1
            feas_mass += prob
            energies_feas.append(e)
            probs_feas.append(prob)
            if pay > best_pay:
                best_pay = pay
    return {
        "support_size": len(energies_all),
        "feasible_count": feas_cnt,
        "feasible_mass": feas_mass,
        "best_payoff_in_support": best_pay,
        "sum_p2": MP_SUM_P2,
        "energies_all": energies_all,
        "probs_all": probs_all,
        "energies_feas": energies_feas,
        "probs_feas": probs_feas,
    }


def analyze_qubo_dataset(records: np.ndarray) -> Dict[str, Any]:
    """Analyze 80-trit Mortgage-Pooling dataset under strict and single-erasure recovery."""
    n_shots = records.shape[0]
    d_inv = 2.0 ** -30
    denom = MP_SUM_P2 - d_inv

    def eval_policy(max_r: int) -> Dict[str, Any]:
        _, logical, _ = decode_832_dataset(records, max_recovered_blocks=max_r, apply_mp_xors=True)
        n_acc = len(logical)
        if n_acc == 0:
            return {
                "accepted": 0, "yield": 0.0, "in_support": 0, "in_support_fraction": 0.0,
                "nlxeb": 0.0, "feasible_count": 0, "feasible_fraction": 0.0,
                "best_payoff": 0.0, "best_payoff_ratio": 0.0, "best_energy": 0.0,
                "energies_all": [], "energies_feas": [],
            }
        probs = np.array([mp_ideal_prob(logical[i]) for i in range(n_acc)], dtype=np.float64)
        in_supp = int(np.sum(probs > 0.0))
        nlxeb = float((np.mean(probs) - d_inv) / denom)
        r_lo, r_hi = robbins_ci(n_acc, in_supp)
        # Transform CI via support ratio scale (approx matching uniform bound scale)
        avg_p_supp = float(np.mean(probs[probs > 0.0])) if in_supp > 0 else MP_SUM_P2
        ci_lo = float((r_lo * avg_p_supp - d_inv) / denom)
        ci_hi = float((r_hi * avg_p_supp - d_inv) / denom)

        energies_all = []
        energies_feas = []
        best_pay = 0.0
        best_e = 1e9
        for i in range(n_acc):
            bits = logical[i]
            e = mp_qubo_energy(bits)
            energies_all.append(e)
            ok, pay, _ = mp_check_feasible_and_payoff(bits)
            if ok:
                energies_feas.append(e)
                if pay > best_pay:
                    best_pay = pay
                if e < best_e:
                    best_e = e
        return {
            "accepted": n_acc,
            "yield": n_acc / n_shots if n_shots else 0.0,
            "in_support": in_supp,
            "in_support_fraction": in_supp / n_acc,
            "nlxeb": nlxeb,
            "nlxeb_ci_approx": [ci_lo, ci_hi],
            "feasible_count": len(energies_feas),
            "feasible_fraction": len(energies_feas) / n_acc,
            "best_payoff": best_pay,
            "best_payoff_ratio": best_pay / MP_OPTIMAL_PAYOFF,
            "best_energy": best_e if energies_feas else None,
            "energies_all": energies_all,
            "energies_feas": energies_feas,
        }

    strict = eval_policy(0)
    recovered = eval_policy(10)
    feas_gain = (
        (recovered["feasible_count"] - strict["feasible_count"]) / strict["feasible_count"]
        if strict["feasible_count"] > 0
        else None
    )
    return {
        "n_raw": n_shots,
        "strict": strict,
        "recovered": recovered,
        "feasible_gain_fraction": feas_gain,
    }


# ---------------------------------------------------------------------------
# Phase 7: Follow-On Research Extensions
# ---------------------------------------------------------------------------


def run_deconvolution_ablation(
    *,
    n_shots: int = 8000,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    progress: bool = False,
    seed: int = 701,
    base_noise: Optional[SqaleNoiseParams] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    """2x2 ablation: local seam Pauli propagation vs global thermal acceleration/fluctuation."""
    w = validate_window_qubits(window_qubits, mode="hgs")
    base = SqaleNoiseParams() if base_noise is None else base_noise
    configs = [
        ("neither", False, 1.0, 0.0),
        ("seam_only", True, 1.0, 0.0),
        ("thermal_only", False, base.thermal_alpha, base.thermal_shot_sigma),
        ("both_calibrated", True, base.thermal_alpha, base.thermal_shot_sigma),
    ]
    out: Dict[str, Any] = {}
    for idx, (label, seam_on, alpha, sigma) in enumerate(configs):
        p = dataclasses.replace(
            base,
            seam_pauli_enabled=seam_on,
            thermal_alpha=alpha,
            thermal_shot_sigma=sigma,
        )
        recs, _, wall = simulate_batch(
            "hgs", n_shots, n_blocks=10, noise=p, seed=seed + 997 * idx,
            workers=workers, is_gpu=is_gpu, gpus=gpus,
            gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu, progress=progress,
            window_qubits=w,
        )
        corrs = analyze_stabilizer_correlations(recs, n_bootstrap=200)
        d1 = corrs["mean_corr_by_sep"].get("1", {"mean": 0.0, "ci_95": [0.0, 0.0]})
        d2 = corrs["mean_corr_by_sep"].get("2", {"mean": 0.0, "ci_95": [0.0, 0.0]})
        out[label] = {
            "seam_pauli_enabled": seam_on,
            "thermal_alpha": alpha,
            "thermal_shot_sigma": sigma,
            "window_qubits": w,
            "wall_s": round(wall, 3),
            "n_all_alive": corrs["n_all_alive"],
            "single_block_pass_all80": corrs["single_block_pass_all80"],
            "joint_pass_all80": corrs["joint_pass_all80"],
            "indep_joint_product": corrs["indep_joint_product"],
            "joint_to_indep_ratio": corrs["joint_to_indep_ratio"],
            "rho_d1": d1["mean"],
            "rho_d1_ci": d1["ci_95"],
            "rho_d2": d2["mean"],
        }
    return out


def run_ft_prep_comparison(
    *,
    stateprep_shots: int = 3000,
    hgs_shots: int = 5000,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    progress: bool = False,
    seed: int = 702,
    base_noise: Optional[SqaleNoiseParams] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    """Compare non-FT Fig. 2 prep against flagged/postselected Xbar_0-ancilla FT prep."""
    w = validate_window_qubits(window_qubits, mode="hgs")
    base = SqaleNoiseParams() if base_noise is None else base_noise
    out: Dict[str, Any] = {}
    for label, ft in (("non_ft_prep", False), ("ft_ancilla_prep", True)):
        sp_rec, _, sp_wall = simulate_batch(
            "stateprep", stateprep_shots, n_blocks=10, noise=base, seed=seed + (10 if ft else 0),
            workers=workers, is_gpu=is_gpu, gpus=gpus,
            gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu, progress=progress, ft_prep=ft,
            window_qubits=w,
        )
        sp_res = analyze_stateprep_dataset(sp_rec)
        hgs_rec, _, hgs_wall = simulate_batch(
            "hgs", hgs_shots, n_blocks=10, noise=base, seed=seed + 100 + (10 if ft else 0),
            workers=workers, is_gpu=is_gpu, gpus=gpus,
            gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu, progress=progress, ft_prep=ft,
            window_qubits=w,
        )
        hgs_res = analyze_hgs_dataset(hgs_rec, n_bootstrap=100)
        out[label] = {
            "ft_prep": ft,
            "window_qubits": w,
            "stateprep_wall_s": round(sp_wall, 3),
            "hgs_wall_s": round(hgs_wall, 3),
            "stateprep_target_ppp": sp_res["target_ppp"],
            "stateprep_error_mpp": sp_res["error_mpp"],
            "stateprep_single_block_pass": sp_res["correlations"]["single_block_pass_cond_block"],
            "hgs_strict": hgs_res["strict"],
            "hgs_recovered": hgs_res["recovered"],
            "hgs_pair_avg_nlxeb_strict": hgs_res["pair_avg_nlxeb_strict"],
            "hgs_pair_avg_nlxeb_recovered": hgs_res["pair_avg_nlxeb_recovered"],
        }
    return out


def analyze_delayed_erasure(records: np.ndarray, loss_stages: np.ndarray) -> Dict[str, Any]:
    """Compare naive terminal parity recovery vs loss-timestamp-aware delayed-erasure decoding."""
    n_shots, n_phys = records.shape
    n_blocks = n_phys // 8
    n_logical = 3 * n_blocks
    log2_s = hgs_support_log2_size(n_blocks)

    blk_r = records.reshape(n_shots, n_blocks, 8)
    blk_s = loss_stages.reshape(n_shots, n_blocks, 8)
    erased = blk_r == ERASED
    n_erased = erased.sum(axis=2)

    # Standard single-erasure recovery (all r <= B accepted)
    acc_mask, logical_all, n_rec = decode_832_dataset(records, max_recovered_blocks=n_blocks)
    in_supp = np.array([hgs_exact_in_support(logical_all[i]) for i in range(len(logical_all))], dtype=bool)

    # Stratify recovered shots by earliest erasure stage across the shot
    # Late loss: only at MCR or interblock (no missed prep CZs); Early loss: lost during prep L0/L1/L2
    acc_stages = blk_s[acc_mask]
    earliest_stage = np.where(acc_stages >= 0, acc_stages, 99).min(axis=(1, 2))

    # Strict (no loss), late-only (earliest >= LOSS_MCR), early-only (earliest in {L0, L1, L2})
    is_strict = n_rec == 0
    is_late = (~is_strict) & (earliest_stage >= LOSS_MCR)
    is_early = (~is_strict) & (earliest_stage < LOSS_MCR)

    # Delayed-erasure policy: accept intact blocks + blocks whose single erasure occurred late
    # (filtering out high-partner-kick early prep losses while keeping late MCR/interblock losses)
    delayed_keep = is_strict | is_late
    # Even tighter: exclude interblock partner-kick erasures (keep MCR-only + strict)
    delayed_no_kick = is_strict | ((~is_strict) & (earliest_stage == LOSS_MCR))

    def summarize(mask: np.ndarray, name: str) -> Dict[str, Any]:
        e = nlxeb_uniform(int(mask.sum()), int(in_supp[mask].sum()), n_logical, log2_s)
        e["policy"] = name
        e["yield"] = float(mask.sum()) / n_shots if n_shots else 0.0
        return e

    return {
        "n_raw": n_shots,
        "strict": summarize(is_strict, "strict_L0"),
        "naive_recovered_all": summarize(np.ones(len(logical_all), dtype=bool), "naive_recovered_all"),
        "early_prep_losses_only": summarize(is_early, "early_prep_losses_only"),
        "late_losses_only": summarize(is_late, "late_losses_only"),
        "delayed_filter_no_early_prep": summarize(delayed_keep, "delayed_filter_no_early_prep"),
        "delayed_mcr_only": summarize(delayed_no_kick, "delayed_mcr_only"),
    }


def run_scaling_benchmark(
    block_counts: Sequence[int] = (10, 20, 40, 60, 100),
    *,
    shots_noiseless: int = 16,
    shots_noisy: int = 64,
    workers: int = 0,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    gpu_workers: Optional[int] = None,
    cpu_workers: Optional[int] = None,
    force_gpu: bool = False,
    seed: int = 704,
    base_noise: Optional[SqaleNoiseParams] = None,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    """Benchmark constant-memory sliding window scaling linearly O(B) up to B=100+ (800+ qubits)."""
    w = validate_window_qubits(window_qubits, mode="hgs")
    pinfo = precision_info(window_qubits=w)
    noise = SqaleNoiseParams() if base_noise is None else base_noise
    noiseless = SqaleNoiseParams.noiseless()
    w_gpu, w_cpu, _ = resolve_worker_topology(
        "hgs", workers=workers, is_gpu=is_gpu, gpus=gpus,
        gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu,
        window_qubits=w,
    )
    eff_workers_max = max(1, w_gpu + w_cpu)
    rows = []
    for b in block_counts:
        if b % 2 != 0 or b < 4:
            raise ValueError(f"Block count must be even >= 4, got {b}")
        eff_id = min(eff_workers_max, max(1, shots_noiseless))
        rec_id, _, wall_id = simulate_batch(
            "hgs", shots_noiseless, n_blocks=b, noise=noiseless, seed=seed + b,
            workers=workers, is_gpu=is_gpu, gpus=gpus,
            gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu,
            window_qubits=w,
        )
        acc_id, log_id, _ = decode_832_dataset(rec_id, max_recovered_blocks=0)
        in_supp_id = sum(1 for i in range(len(log_id)) if hgs_exact_in_support(log_id[i]))

        eff_n = min(eff_workers_max, max(1, shots_noisy))
        rec_n, _, wall_n = simulate_batch(
            "hgs", shots_noisy, n_blocks=b, noise=noise, seed=seed + 1000 + b,
            workers=workers, is_gpu=is_gpu, gpus=gpus,
            gpu_workers=gpu_workers, cpu_workers=cpu_workers, force_gpu=force_gpu,
            window_qubits=w,
        )
        all_alive = (rec_n != ERASED).all(axis=1)
        blk_n = rec_n.reshape(shots_noisy, b, 8)
        one_or_zero = ((blk_n == ERASED).sum(axis=2) <= 1).all(axis=1)
        rows.append({
            "blocks": b,
            "physical_qubits": 8 * b,
            "logical_qubits": 3 * b,
            "support_log2": hgs_support_log2_size(b),
            "window_qubits": w,
            "statevector_kb": pinfo["window_kb"],
            "workers_gpu": w_gpu,
            "workers_cpu": w_cpu,
            "noiseless_shots": shots_noiseless,
            "noiseless_exact_support_rate": in_supp_id / max(1, int(acc_id.sum())),
            "noiseless_ms_per_shot": (wall_id * eff_id / shots_noiseless) * 1000.0,
            "noiseless_aggregate_shots_per_s": shots_noiseless / max(wall_id, 1e-9),
            "noisy_shots": shots_noisy,
            "noisy_ms_per_shot": (wall_n * eff_n / shots_noisy) * 1000.0,
            "noisy_ms_per_shot_per_block": ((wall_n * eff_n / shots_noisy) * 1000.0) / b,
            "noisy_aggregate_shots_per_s": shots_noisy / max(wall_n, 1e-9),
            "empirical_all_alive_rate": float(all_alive.mean()),
            "empirical_le1_erasure_rate": float(one_or_zero.mean()),
            # Exact analytical scaling of survival & single-erasure recoverability
            "analytical_strict_survival": float(
                (noise.prep_survival_80 * noise.mcr_survival_80) ** (b / 10.0)
            ),
        })
    return {"precision": pinfo, "window_qubits": w, "rows": rows}


def run_compute_benchmark(
    *,
    n_shots: int = 400,
    is_gpu: bool = False,
    gpus: Optional[Sequence[int]] = None,
    seed: int = 9001,
    verbose: bool = False,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    """Auto-tune CPU vs OpenCL GPU vs hybrid CPU+GPU worker topology on ``window_qubits`` (HGS >=12q, stateprep <12q)."""
    w = validate_window_qubits(window_qubits)
    bench_mode = "hgs" if w >= MIN_HGS_WINDOW_QUBITS else "stateprep"
    amp_bytes = int(precision_info(window_qubits=w)["amp_bytes"])
    cpus = max(1, os.cpu_count() or 1)
    ram_cap = _cpu_max_workers_for_ram(_host_ram_gb(), window_qubits=w, amp_bytes=amp_bytes)
    cpu_cap = min(cpus, ram_cap) if ram_cap is not None else cpus
    gpu_ids = [int(x) for x in gpus] if gpus else []
    probed = detect_opencl_gpus() if is_gpu else []
    if is_gpu and not gpu_ids:
        gpu_ids = [int(g["index"]) for g in probed] if probed else [0]
    if probed:
        vram_cap = sum(
            _gpu_max_workers(float(g.get("vram_gb", 8.0)), window_qubits=w, amp_bytes=amp_bytes)
            for g in probed
        )
        if w == DEFAULT_WINDOW_QUBITS:
            vram_cap = min(vram_cap, sum(int(g["max_workers"]) for g in probed))
    else:
        vram_cap = cpu_cap if is_gpu else 0

    candidates: List[Dict[str, Any]] = []
    seen_cfgs = set()

    def _add_cand(name: str, wg: int, wc: int, fg: bool) -> None:
        key = (int(wg), int(wc), bool(fg))
        if key in seen_cfgs or (wg <= 0 and wc <= 0):
            return
        seen_cfgs.add(key)
        candidates.append({"name": name, "gpu_workers": int(wg), "cpu_workers": int(wc), "force_gpu": bool(fg)})

    if not is_gpu or vram_cap == 0:
        _add_cand("single_core", 0, 1, False)
        if cpu_cap > 1:
            _add_cand(f"all_cpu_{cpu_cap}w", 0, cpu_cap, False)
    else:
        n_gpu_base = max(1, min(cpus, vram_cap))
        hyb_gpu = max(1, min(max(2, cpus // 2), vram_cap))
        hyb_cpu = min(max(1, cpus - hyb_gpu), cpu_cap)
        _add_cand(f"all_cpu_{cpu_cap}w", 0, cpu_cap, False)
        if cpus >= 4 and cpu_cap >= 2:
            g2 = min(2, vram_cap)
            c2 = min(cpus - g2, cpu_cap)
            if c2 > 0:
                _add_cand(f"hybrid_{g2}g_{c2}c", g2, c2, True)
        if cpus >= 6 and cpu_cap >= 2:
            g4 = min(4, vram_cap)
            c4 = min(cpus - g4, cpu_cap)
            if c4 > 0:
                _add_cand(f"hybrid_{g4}g_{c4}c", g4, c4, True)
        if cpus >= 2 and hyb_cpu > 0:
            _add_cand(f"hybrid_{hyb_gpu}g_{hyb_cpu}c", hyb_gpu, hyb_cpu, True)
        _add_cand(f"all_gpu_hybrid_{n_gpu_base}w", n_gpu_base, 0, False)
        _add_cand(f"all_gpu_pure_{n_gpu_base}w", n_gpu_base, 0, True)
        oversub = min(max(cpus + 4, int(round(1.5 * cpus))), vram_cap)
        if oversub > n_gpu_base:
            _add_cand(f"oversub_gpu_{oversub}w", oversub, 0, True)

    noise = SqaleNoiseParams()
    results: List[Dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        wg = int(cand["gpu_workers"])
        wc = int(cand["cpu_workers"])
        fg = bool(cand["force_gpu"])
        try:
            _, _, wall, stats = _simulate_batch_with_stats(
                bench_mode,
                n_shots,
                n_blocks=10,
                noise=noise,
                seed=seed + 37 * idx,
                is_gpu=(wg > 0),
                gpus=gpu_ids if wg > 0 else None,
                gpu_workers=wg,
                cpu_workers=wc,
                force_gpu=fg,
                progress=False,
                window_qubits=w,
            )
            steady_rate = float(stats["steady_shots_per_s"])
            wall_rate = float(stats["wall_shots_per_s"])
            init_s = float(stats["init_s"])
            if verbose:
                print(
                    f"  [bench] {cand['name']} -> {steady_rate:.1f} steady shots/s "
                    f"(init {init_s:.2f}s, wall {wall:.2f}s, g/c={stats['gpu_shots']}/{stats['cpu_shots']})",
                    file=sys.stderr,
                    flush=True,
                )
            cli_args = ["--gpu-workers", str(wg), "--cpu-workers", str(wc)]
            if wg > 0:
                cli_args.append("--gpu")
                if gpu_ids:
                    cli_args += ["--gpus", ",".join(str(x) for x in gpu_ids)]
                if fg:
                    cli_args.append("--force-gpu")
            else:
                cli_args.append("--cpu")
            if w != DEFAULT_WINDOW_QUBITS:
                cli_args += ["--window-qubits", str(w)]
            results.append({
                "name": cand["name"],
                "gpu_workers": wg,
                "cpu_workers": wc,
                "force_gpu": fg,
                "window_qubits": w,
                "n_shots": n_shots,
                "wall_s": round(wall, 3),
                "init_s": round(init_s, 3),
                "steady_s": round(float(stats["steady_s"]), 3),
                "shots_per_s": round(steady_rate, 2),
                "wall_shots_per_s": round(wall_rate, 2),
                "gpu_shots": int(stats["gpu_shots"]),
                "cpu_shots": int(stats["cpu_shots"]),
                "cli_args": cli_args,
                "error": None,
            })
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  [bench] {cand['name']} -> ERROR: {exc}", file=sys.stderr, flush=True)
            results.append({
                "name": cand["name"],
                "gpu_workers": wg,
                "cpu_workers": wc,
                "force_gpu": fg,
                "window_qubits": w,
                "n_shots": n_shots,
                "wall_s": None,
                "init_s": None,
                "steady_s": None,
                "shots_per_s": 0.0,
                "wall_shots_per_s": 0.0,
                "gpu_shots": 0,
                "cpu_shots": 0,
                "cli_args": [],
                "error": str(exc),
            })

    ok = [r for r in results if r["error"] is None and r["shots_per_s"] > 0]
    active_ok = [r for r in ok if r["gpu_workers"] == 0 or r["gpu_shots"] > 0]
    pool = active_ok if active_ok else ok
    best = max(pool, key=lambda r: r["shots_per_s"]) if pool else results[0]
    return {
        "cpu_cores": cpus,
        "cpu_worker_cap": cpu_cap,
        "gpus": probed,
        "vram_worker_cap": vram_cap,
        "window_qubits": w,
        "mode": bench_mode,
        "n_shots": n_shots,
        "candidates": results,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Built-in selftest
# ---------------------------------------------------------------------------


def run_selftest(
    *,
    is_gpu: bool = False,
    window_qubits: int = DEFAULT_WINDOW_QUBITS,
) -> Dict[str, Any]:
    w = validate_window_qubits(window_qubits)
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))
        status = "PASS" if cond else "FAIL"
        print(f"  [{status}] {name}" + (f" -- {detail}" if detail else ""), flush=True)

    pinfo = precision_info(window_qubits=w)
    sv_str = f"{pinfo['window_mb']:.1f} MB" if pinfo["window_mb"] >= 1.0 else f"{pinfo['window_kb']:.0f} KB"
    check("precision_fppow", pinfo["fppow"] >= 4, f"fppow={pinfo['fppow']} ({sv_str}/{w}q)")

    # 1. Fig. 2 state-prep exactness + |-++>_L single-Z fault mode
    sim8 = make_simulator(8, is_gpu=is_gpu)
    slot = list(range(8))
    alive = [True] * 8
    ls = [LOSS_ALIVE] * 8
    z_noise = SqaleNoiseParams.noiseless()
    rng = random.Random(1)
    ok_prep = True
    for _ in range(32):
        prep_block(sim8, slot, alive, ls, rng, z_noise, z_noise.cz_pauli_cdf())
        rec = np.zeros(8, dtype=np.uint8)
        measure_and_reset_slot(sim8, slot, alive, rng, z_noise, rec, 0)
        if int(rec.sum()) & 1 != 0:
            ok_prep = False
        x0 = int(rec[0] ^ rec[1] ^ rec[2] ^ rec[3])
        x1 = int(rec[0] ^ rec[1] ^ rec[4] ^ rec[5])
        x2 = int(rec[0] ^ rec[2] ^ rec[4] ^ rec[6])
        if (x0, x1, x2) != (0, 0, 0):
            ok_prep = False
    check("fig2_stateprep_exact_32_shots", ok_prep, "all S_X=+1 and |+++>_L")

    # Reset purity check
    max_p = max(sim8.prob(q) for q in range(8))
    check("slot_reset_purity_8q", max_p < 1e-10, f"max prob={max_p:.2e}")
    del sim8

    # 2. Noiseless 80q HGS sliding window -> 100% exact support |S|=2^18 (inline single worker)
    if w >= MIN_HGS_WINDOW_QUBITS:
        hgs_shots_st = 1 if w >= 30 else (2 if w >= 28 else (8 if w >= 24 else 40))
        rec_hgs, _, dt_hgs = simulate_batch(
            "hgs", hgs_shots_st, n_blocks=10, noise=z_noise, seed=2,
            is_gpu=is_gpu, workers=1, window_qubits=w,
        )
        acc, log30, _ = decode_832_dataset(rec_hgs, max_recovered_blocks=0)
        hits = sum(1 for i in range(len(log30)) if hgs_exact_in_support(log30[i]))
        hgs_ok = int(acc.sum()) == hgs_shots_st and hits == hgs_shots_st
        hgs_detail = (
            f"w={w}q, acc={int(acc.sum())}/{hgs_shots_st}, "
            f"hits={hits}/{hgs_shots_st}, {dt_hgs*1000/hgs_shots_st:.2f} ms/shot"
        )
        if is_gpu and not hgs_ok:
            hgs_detail += " (try --ocl-sync if async OpenCL diverged)"
        check("hgs_80q_noiseless_support", hgs_ok, hgs_detail)
    else:
        print(
            f"  [SKIP] hgs_80q_noiseless_support -- exact HGS requires window_qubits >= {MIN_HGS_WINDOW_QUBITS} "
            f"(requested {w}); separable checks verified",
            flush=True,
        )

    # 3. Noiseless 80q Mortgage-Pooling separable -> 100% exact support |S|=2^15 (inline CPU worker)
    rec_mp, _, dt_mp = simulate_batch(
        "qubo", 40, n_blocks=10, noise=z_noise, seed=3, is_gpu=False, workers=1, window_qubits=w,
    )
    acc_m, log_m, _ = decode_832_dataset(rec_mp, max_recovered_blocks=0, apply_mp_xors=True)
    hits_m = sum(1 for i in range(len(log_m)) if mp_ideal_prob(log_m[i]) > 0.0)
    check(
        "qubo_80q_noiseless_support",
        int(acc_m.sum()) == 40 and hits_m == 40,
        f"acc={int(acc_m.sum())}/40, hits={hits_m}/40, {dt_mp*1000/40:.2f} ms/shot",
    )

    # 4. Robbins CI exact reproduction of Table 1
    r1 = nlxeb_uniform(39, 8, 30, 18)
    r2 = nlxeb_uniform(1408, 96, 30, 18)
    ok_r1 = abs(r1["nlxeb"] * 100 - 20.49) < 0.05 and abs(r1["robbins_95"][0] * 100 - 5.79) < 0.05 and abs(r1["robbins_95"][1] * 100 - 44.19) < 0.05
    ok_r2 = abs(r2["nlxeb"] * 100 - 6.80) < 0.05 and abs(r2["robbins_95"][0] * 100 - 4.55) < 0.05 and abs(r2["robbins_95"][1] * 100 - 9.61) < 0.05
    check(
        "robbins_ci_table1_exact",
        ok_r1 and ok_r2,
        f"strict=[{r1['robbins_95'][0]*100:.2f}%, {r1['robbins_95'][1]*100:.2f}%], rec=[{r2['robbins_95'][0]*100:.2f}%, {r2['robbins_95'][1]*100:.2f}%]",
    )

    # 5. Tesseract [[16,6,4]] decoder spot check
    tr = [0] * 16
    tr[2] = ERASED; tr[5] = ERASED; tr[11] = ERASED
    rec_t = tesseract_decode_block(tr, "L3Z0")
    tr2 = [0] * 16
    tr2[4] = ERASED; tr2[13] = 1
    rec_t2 = tesseract_decode_block(tr2, "L3Z0+L1Z1")
    check(
        "tesseract_decoder_spot",
        rec_t == (0,) * 16 and rec_t2 == (0,) * 16,
        "L3Z0 & L1Z1 recovered exact codeword",
    )

    all_ok = all(ok for _, ok, _ in checks)
    return {"passed": all_ok, "window_qubits": w, "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]}


# ---------------------------------------------------------------------------
# CLI & validation harness
# ---------------------------------------------------------------------------


def _print_validation_table(sp: Dict[str, Any], hgs: Optional[Dict[str, Any]], qubo: Dict[str, Any]) -> None:
    tess = sp["tesseract"]["policies"] if sp.get("tesseract") else {}
    kx_gain = tess.get("L3Z0+L1Z1", {}).get("K_X_gain_vs_strict")
    print("\n=== Sqale 80-Qubit Digital Twin vs Experimental Targets (arXiv:2612.14493v1) ===")
    rows = [
        ("State-Prep 80-atom survival", f"{sp['correlations']['all_alive_fraction']*100:.1f}%", "23.5(7)%"),
        ("State-Prep |+++>_L / |-++>_L", f"{sp['target_ppp']*100:.1f}% / {sp['error_mpp']*100:.1f}%", "91.8(9)% / 4.0(5)%"),
        ("State-Prep 1-blk / 10-blk pass", f"{sp['correlations']['single_block_pass_cond_block']*100:.1f}% / {sp['correlations']['joint_pass_all80']*100:.1f}% (indep {sp['correlations']['indep_joint_product']*100:.1f}%)", "78.8(4)% / 11.1(18)% (indep 10.33%)"),
    ]
    if hgs is not None:
        rows += [
            ("HGS (Strict r=0) yield / NL-XEB", f"{hgs['strict']['yield']*100:.3f}% / {hgs['strict']['nlxeb']*100:.1f}% [{hgs['strict']['robbins_95'][0]*100:.1f}, {hgs['strict']['robbins_95'][1]*100:.1f}]", "0.04% / 20.5% [5.8, 44.2]"),
            ("HGS (Rec r=10) gain / NL-XEB", f"{(hgs['support_hit_gain'] or 0):.1f}x / {hgs['recovered']['nlxeb']*100:.1f}% [{hgs['recovered']['robbins_95'][0]*100:.1f}, {hgs['recovered']['robbins_95'][1]*100:.1f}]", "12x / 6.8% [4.6, 9.6]"),
            ("HGS 6LQ marginal NL-XEB (S/R)", f"{hgs['pair_avg_nlxeb_strict']*100:.1f}% / {hgs['pair_avg_nlxeb_recovered']*100:.1f}%", "69.3(5)% / 53.7(4)%"),
            ("HGS 1-blk pass (all-80 alive)", f"{hgs['correlations']['single_block_pass_cond_block']*100:.1f}%", "57.8(1)%"),
            ("HGS 10-blk joint vs indep", f"{hgs['correlations']['joint_pass_all80']*100:.2f}% vs {hgs['correlations']['indep_joint_product']*100:.2f}%", "1.17% vs 0.65%"),
        ]
    rows += [
        ("Mortgage QUBO yield / NL-XEB", f"{qubo['strict']['yield']*100:.2f}% / {qubo['strict']['nlxeb']*100:.1f}%", "1.15% / 64.3%"),
        ("Mortgage QUBO feas gain / opt%", f"+{(qubo['feasible_gain_fraction'] or 0)*100:.0f}% / {qubo['recovered']['best_payoff_ratio']*100:.1f}%", "+69% / 89.7%"),
    ]
    if tess:
        rows.append((
            "Tesseract K_X gain / Q_X (S->M)",
            f"{(kx_gain or 0):.1f}x / {tess['L0Z0']['Q_X']*100:.1f}% -> {tess['L3Z0+L1Z1']['Q_X']*100:.1f}%",
            "33x / 100% -> 74.4%",
        ))
    print(f"{'Metric':34s} | {'PyQrack Digital Twin':38s} | Sqale Target")
    print("-" * 102)
    for m, twin, tgt in rows:
        print(f"{m:34s} | {twin:38s} | {tgt}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Sqale 80-qubit neutral-atom PyQrack digital twin (arXiv:2612.14493v1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    window_help = (
        f"Sliding-window register width in qubits ({MIN_WINDOW_QUBITS}..{MAX_WINDOW_QUBITS}, "
        f"default {DEFAULT_WINDOW_QUBITS}; exact HGS requires >= {MIN_HGS_WINDOW_QUBITS})"
    )

    p_plan = sub.add_parser("plan", help="Report precision, memory footprint, and compute strategy")
    p_plan.add_argument("--json", action="store_true")
    p_plan.add_argument("--window-qubits", type=int, default=DEFAULT_WINDOW_QUBITS, help=window_help)

    p_st = sub.add_parser("selftest", help="Run exactness and decoder verification checks")
    p_st.add_argument("--gpu", action="store_true")
    p_st.add_argument("--cpu", action="store_true")
    p_st.add_argument("--ocl-sync", action="store_true", help="With --gpu: set QRACK_OCL_SYNC=1 to synchronize OpenCL queue after every dispatch")
    p_st.add_argument("--window-qubits", type=int, default=DEFAULT_WINDOW_QUBITS, help=window_help)

    def add_common_sim(p: argparse.ArgumentParser) -> None:
        p.add_argument("--window-qubits", type=int, default=DEFAULT_WINDOW_QUBITS, help=window_help)
        p.add_argument("--workers", type=int, default=0, help="Total workers (0 = auto-use all available compute)")
        p.add_argument("--gpu-workers", type=int, default=None, help="Explicit OpenCL GPU worker processes")
        p.add_argument("--cpu-workers", type=int, default=None, help="Explicit CPU worker processes")
        p.add_argument("--force-gpu", action="store_true", help="Disable CPU/GPU hybrid fallback on GPU workers")
        p.add_argument("--ocl-sync", action="store_true", help="With --gpu: set QRACK_OCL_SYNC=1 to synchronize OpenCL queue after every dispatch")
        p.add_argument("--no-progress", action="store_true", help="Disable live shot progress updates")
        p.add_argument("--gpu", action="store_true")
        p.add_argument("--cpu", action="store_true")
        p.add_argument("--gpus", type=str, default=None, help="Comma-separated OpenCL device IDs")
        p.add_argument("--seed", type=int, default=20261218)
        p.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent / "records" / "run"))
        p.add_argument("--no-npz", action="store_true", help="Do not persist raw 80-trit NPZ datasets")
        p.add_argument("--noiseless", action="store_true")

    p_bench = sub.add_parser("bench", help="Auto-tune CPU vs OpenCL GPU vs hybrid worker topology on HGS")
    p_bench.add_argument("--window-qubits", type=int, default=DEFAULT_WINDOW_QUBITS, help=window_help)
    p_bench.add_argument("--shots", type=int, default=400)
    p_bench.add_argument("--gpu", action="store_true")
    p_bench.add_argument("--cpu", action="store_true")
    p_bench.add_argument("--ocl-sync", action="store_true", help="With --gpu: set QRACK_OCL_SYNC=1 to synchronize OpenCL queue after every dispatch")
    p_bench.add_argument("--gpus", type=str, default=None, help="Comma-separated OpenCL device IDs")
    p_bench.add_argument("--seed", type=int, default=9001)
    p_bench.add_argument("--json", action="store_true")
    p_bench.add_argument("--out", type=str, default=None, help="Optional path to write benchmark JSON (immune to C++ OpenCL stdout banners)")

    p_val = sub.add_parser("validate", help="Run all Phase 6 validation benchmarks (State-Prep, Tesseract, QUBO, HGS)")
    add_common_sim(p_val)
    p_val.add_argument("--stateprep-shots", type=int, default=5223)
    p_val.add_argument("--qubo-shots", type=int, default=9105)
    p_val.add_argument("--hgs-shots", type=int, default=10000)

    p_dec = sub.add_parser("deconvolve", help="Phase 7: 2x2 ablation of seam Pauli vs thermal correlations")
    add_common_sim(p_dec)
    p_dec.add_argument("--shots", type=int, default=8000)

    p_ft = sub.add_parser("ft-prep", help="Phase 7: Compare non-FT Fig. 2 vs flagged-ancilla FT prep")
    add_common_sim(p_ft)
    p_ft.add_argument("--stateprep-shots", type=int, default=3000)
    p_ft.add_argument("--hgs-shots", type=int, default=5000)

    p_de = sub.add_parser("delayed-erasure", help="Phase 7: Compare naive vs timestamp-aware delayed-erasure decoding")
    add_common_sim(p_de)
    p_de.add_argument("--shots", type=int, default=6000)

    p_sc = sub.add_parser("scale", help="Phase 7: Benchmark O(B) sliding window up to B=100+ (800+ physical qubits)")
    add_common_sim(p_sc)
    p_sc.add_argument("--blocks", type=int, nargs="+", default=[10, 20, 40, 60, 100])
    p_sc.add_argument("--noiseless-shots", type=int, default=16)
    p_sc.add_argument("--noisy-shots", type=int, default=64)

    args = parser.parse_args(argv)
    if getattr(args, "ocl_sync", False):
        os.environ["QRACK_OCL_SYNC"] = "1"

    if args.cmd == "plan":
        w = validate_window_qubits(args.window_qubits)
        plan = build_hardware_plan(window_qubits=w)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            p = plan["precision"]
            sv_str = f"{p['window_mb']:.1f} MB" if p["window_mb"] >= 1.0 else f"{p['window_kb']:.0f} KB"
            print(f"Sqale80 plan | {p['precision']} | {w}q={sv_str} | 8q={p['separable_8q_bytes']} B")
            print(f"Host: {plan['cpu_cores']} vCPUs, {plan['host_ram_gb']} GB RAM, GPUs={plan['opencl_gpus']}")
            print(
                f"Recommended: --{plan['recommended_backend']} --workers {plan['recommended_workers']} "
                f"(GPU={plan['recommended_gpu_workers']}w, CPU={plan['recommended_cpu_workers']}w, "
                f"hybrid={plan['recommended_hybrid_split']}, oversub={plan['recommended_oversub_gpu_workers']}w)"
            )
            if plan.get("window_note"):
                print(f"NOTE: {plan['window_note']}")
            if p["warning"]:
                print(f"WARNING: {p['warning']}")
        return 0

    if args.cmd == "selftest":
        res = run_selftest(is_gpu=bool(args.gpu and not args.cpu), window_qubits=args.window_qubits)
        return 0 if res["passed"] else 1

    if args.cmd == "bench":
        gpu_list = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
        is_gpu = bool(args.gpu and not args.cpu)
        res = run_compute_benchmark(
            n_shots=args.shots, is_gpu=is_gpu, gpus=gpu_list, seed=args.seed,
            verbose=not args.json, window_qubits=args.window_qubits,
        )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"Sqale80 {res.get('mode', 'hgs').upper()} compute benchmark ({args.shots} shots, {res['window_qubits']}q window, "
                f"{res['cpu_cores']} vCPUs, GPUs={res['gpus']})"
            )
            print(f"{'Config':22s} | {'GPU':>3s} | {'CPU':>3s} | {'Pure':>4s} | {'Init (s)':>8s} | {'Wall (s)':>8s} | {'g/c':>9s} | {'shots/s':>9s}")
            print("-" * 87)
            for r in res["candidates"]:
                is_s = f"{r['init_s']:.2f}" if r.get("init_s") is not None else "ERR"
                ws = f"{r['wall_s']:.2f}" if r["wall_s"] is not None else "ERR"
                split = f"{r.get('gpu_shots', 0)}/{r.get('cpu_shots', 0)}"
                print(
                    f"{r['name']:22s} | {r['gpu_workers']:3d} | {r['cpu_workers']:3d} | "
                    f"{'yes' if r['force_gpu'] else 'no':>4s} | {is_s:>8s} | {ws:>8s} | {split:>9s} | {r['shots_per_s']:9.1f}"
                )
                if r.get("error"):
                    print(f"  ERROR: {r['error']}")
            b = res["best"]
            print(f"\nBest: {b['name']} ({b['shots_per_s']:.1f} steady shots/s) -> {' '.join(b['cli_args'])}")
        return 0

    w_q = validate_window_qubits(args.window_qubits)
    gpu_list = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    is_gpu = bool(args.gpu and not args.cpu)
    show_progress = not bool(args.no_progress)
    noise = SqaleNoiseParams.noiseless() if args.noiseless else SqaleNoiseParams()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common_kw = {
        "workers": args.workers,
        "is_gpu": is_gpu,
        "gpus": gpu_list,
        "gpu_workers": args.gpu_workers,
        "cpu_workers": args.cpu_workers,
        "force_gpu": bool(args.force_gpu),
        "progress": show_progress,
        "window_qubits": w_q,
    }

    if args.cmd == "validate":
        run_hgs = bool(w_q >= MIN_HGS_WINDOW_QUBITS and args.hgs_shots > 0)
        sep_cpus = args.workers if args.workers > 0 else max(1, os.cpu_count() or 1)
        sep_kw = {
            **common_kw,
            "is_gpu": False,
            "gpus": None,
            "gpu_workers": 0,
            "cpu_workers": sep_cpus,
            "force_gpu": False,
        }
        sp_top = (0, sep_cpus, [])
        if run_hgs:
            h_top = resolve_worker_topology(
                "hgs", workers=args.workers, is_gpu=is_gpu, gpus=gpu_list,
                gpu_workers=args.gpu_workers, cpu_workers=args.cpu_workers,
                force_gpu=bool(args.force_gpu), window_qubits=w_q,
            )
        else:
            h_top = (0, 0, [])
        print(
            f"Running Sqale 80q validation (fppow={get_qrack_fppow()} | window={w_q}q | "
            f"mode={'full' if run_hgs else 'separable_only'} | "
            f"separable: {sp_top[0]} GPU + {sp_top[1]} CPU | HGS: {h_top[0]} GPU + {h_top[1]} CPU | "
            f"force_gpu={bool(args.force_gpu)})...",
            flush=True,
        )
        sp_rec, sp_ls, sp_w = simulate_batch("stateprep", args.stateprep_shots, noise=noise, seed=args.seed, **sep_kw)
        print(f"  State-Prep: {args.stateprep_shots:,} shots in {sp_w:.2f}s ({args.stateprep_shots/max(sp_w,1e-9):.1f} shots/s)", flush=True)
        sp_res = analyze_stateprep_dataset(sp_rec)

        q_rec, q_ls, q_w = simulate_batch("qubo", args.qubo_shots, noise=noise, seed=args.seed + 1, **sep_kw)
        print(f"  Mortgage QUBO: {args.qubo_shots:,} shots in {q_w:.2f}s ({args.qubo_shots/max(q_w,1e-9):.1f} shots/s)", flush=True)
        q_res = analyze_qubo_dataset(q_rec)
        q_theory = mp_ideal_summary()

        h_rec: Optional[np.ndarray] = None
        h_ls: Optional[np.ndarray] = None
        h_res: Optional[Dict[str, Any]] = None
        de_res: Optional[Dict[str, Any]] = None
        h_rate: Optional[float] = None
        if run_hgs:
            h_rec, h_ls, h_w = simulate_batch("hgs", args.hgs_shots, noise=noise, seed=args.seed + 2, **common_kw)
            h_rate = args.hgs_shots / max(h_w, 1e-9)
            print(f"  HGS ({w_q}q window): {args.hgs_shots:,} shots in {h_w:.2f}s ({h_rate:.1f} shots/s)", flush=True)
            h_res = analyze_hgs_dataset(h_rec)
            de_res = analyze_delayed_erasure(h_rec, h_ls)
        else:
            print(
                f"  Skipping HGS ({w_q}q window: separable-only; exact physical HGS requires >= {MIN_HGS_WINDOW_QUBITS}q)",
                flush=True,
            )

        if not args.no_npz:
            save_dataset_npz(out_dir / "stateprep_raw.npz", sp_rec, sp_ls, {"mode": "stateprep", "noise": noise.to_dict()})
            save_dataset_npz(out_dir / "qubo_raw.npz", q_rec, q_ls, {"mode": "qubo", "noise": noise.to_dict()})
            if h_rec is not None and h_ls is not None:
                save_dataset_npz(out_dir / "hgs_raw.npz", h_rec, h_ls, {"mode": "hgs", "window_qubits": w_q, "noise": noise.to_dict()})

        summary = {
            "noise": noise.to_dict(),
            "mode": "full" if run_hgs else "separable_only",
            "window_qubits": w_q,
            "precision": precision_info(window_qubits=w_q),
            "targets": SQALE_TARGETS,
            "workers": {
                "separable": {"gpu": sp_top[0], "cpu": sp_top[1]},
                "hgs": {"gpu": h_top[0], "cpu": h_top[1]},
                "force_gpu": bool(args.force_gpu),
            },
            "throughput": {
                "stateprep_shots_per_s": args.stateprep_shots / max(sp_w, 1e-9),
                "qubo_shots_per_s": args.qubo_shots / max(q_w, 1e-9),
                "hgs_shots_per_s": h_rate,
            },
            "stateprep": sp_res,
            "qubo": q_res,
            "qubo_ideal": {k: v for k, v in q_theory.items() if k not in ("energies_all", "probs_all", "energies_feas", "probs_feas")},
            "hgs": h_res,
            "delayed_erasure": de_res,
        }
        (out_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        _print_validation_table(sp_res, h_res, q_res)
        return 0

    if args.cmd == "deconvolve":
        res = run_deconvolution_ablation(
            n_shots=args.shots, seed=args.seed, base_noise=noise, **common_kw
        )
        (out_dir / "deconvolve.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "ft-prep":
        res = run_ft_prep_comparison(
            stateprep_shots=args.stateprep_shots, hgs_shots=args.hgs_shots,
            seed=args.seed, base_noise=noise, **common_kw,
        )
        (out_dir / "ft_prep.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "delayed-erasure":
        rec, ls, wall = simulate_batch("hgs", args.shots, noise=noise, seed=args.seed, **common_kw)
        res = analyze_delayed_erasure(rec, ls)
        res["window_qubits"] = w_q
        res["wall_s"] = round(wall, 3)
        (out_dir / "delayed_erasure.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "scale":
        res = run_scaling_benchmark(
            block_counts=args.blocks, shots_noiseless=args.noiseless_shots,
            shots_noisy=args.noisy_shots, workers=args.workers, is_gpu=is_gpu, gpus=gpu_list,
            gpu_workers=args.gpu_workers, cpu_workers=args.cpu_workers, force_gpu=bool(args.force_gpu),
            seed=args.seed, base_noise=noise, window_qubits=w_q,
        )
        (out_dir / "scaling.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
