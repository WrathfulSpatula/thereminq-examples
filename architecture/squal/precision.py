"""Runtime FPPOW=5/6 dispatch, mandatory fp64 log-probability accounting,
exact complex128 NumpyFP64Simulator fallback, and automated precision-drift audit.
"""

from __future__ import annotations

import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FP32_UNDERFLOW_LOG_THRESHOLD: float = math.log(2.0 ** -126)  # ~ -87.33654475


class LogProbAccumulator:
    """Float64 sequential log-probability accumulator avoiding fp32 underflow at B > 40."""

    def __init__(self) -> None:
        self.total_log_prob: np.float64 = np.float64(0.0)
        self.count: int = 0
        self.min_step_prob: float = 1.0

    def add_prob(self, p: float) -> None:
        p_clamped = max(float(p), 1e-300)
        if p_clamped < self.min_step_prob:
            self.min_step_prob = p_clamped
        self.total_log_prob = np.float64(self.total_log_prob + math.log(p_clamped))
        self.count += 1

    def add_log_prob(self, lp: float) -> None:
        self.total_log_prob = np.float64(self.total_log_prob + float(lp))
        self.count += 1

    @property
    def log_prob(self) -> float:
        return float(self.total_log_prob)

    @property
    def log2_prob(self) -> float:
        return float(self.total_log_prob) / math.log(2.0)

    @property
    def log10_prob(self) -> float:
        return float(self.total_log_prob) / math.log(10.0)

    @property
    def prob_fp64(self) -> float:
        lp = float(self.total_log_prob)
        if lp < -745.0:
            return 0.0
        return math.exp(lp)

    @property
    def would_underflow_fp32(self) -> bool:
        return float(self.total_log_prob) < FP32_UNDERFLOW_LOG_THRESHOLD

    @property
    def is_finite(self) -> bool:
        return bool(np.isfinite(self.total_log_prob))


class NumpyFP64Simulator:
    """Exact complex128 (fp64) statevector simulator matching Qrack's LSB qubit ordering.

    Used automatically when ``fppow=6`` is requested on hosts whose compiled ``libqrack``
    wheel is built at ``FPPOW=5`` (fp32) only.
    """

    def __init__(self, n_qubits: int, seed: Optional[int] = None) -> None:
        self.n_qubits = int(n_qubits)
        self._dim = 1 << self.n_qubits
        self.state = np.zeros(self._dim, dtype=np.complex128)
        self.state[0] = 1.0 + 0.0j
        self._rng = random.Random(seed)
        self._inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def set_concurrency(self, _n: int) -> None:
        pass

    def _view1(self, q: int) -> np.ndarray:
        return self.state.reshape(1 << (self.n_qubits - q - 1), 2, 1 << q)

    def _view2(self, qa: int, qb: int) -> Tuple[np.ndarray, bool]:
        """Return 5D view with axis 1 = hi qubit and axis 3 = lo qubit."""
        hi, lo = (qa, qb) if qa > qb else (qb, qa)
        shape = (
            1 << (self.n_qubits - hi - 1),
            2,
            1 << (hi - lo - 1),
            2,
            1 << lo,
        )
        return self.state.reshape(shape), (qa == hi)

    def h(self, q: int) -> None:
        v = self._view1(q)
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = (a + b) * self._inv_sqrt2
        v[:, 1, :] = (a - b) * self._inv_sqrt2

    def x(self, q: int) -> None:
        v = self._view1(q)
        a = v[:, 0, :].copy()
        v[:, 0, :] = v[:, 1, :]
        v[:, 1, :] = a

    def y(self, q: int) -> None:
        v = self._view1(q)
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = -1.0j * b
        v[:, 1, :] = 1.0j * a

    def z(self, q: int) -> None:
        self._view1(q)[:, 1, :] *= -1.0

    def s(self, q: int) -> None:
        self._view1(q)[:, 1, :] *= 1.0j

    def adjs(self, q: int) -> None:
        self._view1(q)[:, 1, :] *= -1.0j

    def t(self, q: int) -> None:
        self._view1(q)[:, 1, :] *= complex(self._inv_sqrt2, self._inv_sqrt2)

    def adjt(self, q: int) -> None:
        self._view1(q)[:, 1, :] *= complex(self._inv_sqrt2, -self._inv_sqrt2)

    def r(self, pauli_code: Any, angle: float, q: int) -> None:
        ang = float(angle)
        if ang == 0.0:
            return
        code = int(pauli_code)
        v = self._view1(q)
        c = math.cos(0.5 * ang)
        s = math.sin(0.5 * ang)
        if code == 3:  # PauliZ
            v[:, 0, :] *= complex(c, -s)
            v[:, 1, :] *= complex(c, s)
        elif code == 1:  # PauliX
            a = v[:, 0, :].copy()
            b = v[:, 1, :]
            v[:, 0, :] = c * a - 1.0j * s * b
            v[:, 1, :] = -1.0j * s * a + c * b
        elif code == 2:  # PauliY
            a = v[:, 0, :].copy()
            b = v[:, 1, :]
            v[:, 0, :] = c * a - s * b
            v[:, 1, :] = s * a + c * b

    def u(self, q: int, th: float, ph: float, lm: float) -> None:
        v = self._view1(q)
        c = math.cos(0.5 * float(th))
        s = math.sin(0.5 * float(th))
        e_lm = complex(math.cos(float(lm)), math.sin(float(lm)))
        e_ph = complex(math.cos(float(ph)), math.sin(float(ph)))
        e_phlm = complex(math.cos(float(ph) + float(lm)), math.sin(float(ph) + float(lm)))
        a = v[:, 0, :].copy()
        b = v[:, 1, :]
        v[:, 0, :] = c * a - e_lm * s * b
        v[:, 1, :] = e_ph * s * a + e_phlm * c * b

    def cz(self, qa: int, qb: int) -> None:
        self.mcz([qa], qb)

    def mcz(self, controls: Sequence[int], target: int) -> None:
        if len(controls) == 1:
            v, _ = self._view2(controls[0], target)
            v[:, 1, :, 1, :] *= -1.0
            return
        mask = 1 << target
        for c in controls:
            mask |= 1 << c
        idx = np.arange(self._dim, dtype=np.int64)
        self.state[(idx & mask) == mask] *= -1.0

    def cx(self, control: int, target: int) -> None:
        self.mcx([control], target)

    def mcx(self, controls: Sequence[int], target: int) -> None:
        if len(controls) == 1:
            v, ctrl_is_hi = self._view2(controls[0], target)
            if ctrl_is_hi:
                tmp = v[:, 1, :, 0, :].copy()
                v[:, 1, :, 0, :] = v[:, 1, :, 1, :]
                v[:, 1, :, 1, :] = tmp
            else:
                tmp = v[:, 0, :, 1, :].copy()
                v[:, 0, :, 1, :] = v[:, 1, :, 1, :]
                v[:, 1, :, 1, :] = tmp
            return
        cmask = 0
        for c in controls:
            cmask |= 1 << c
        tbit = 1 << target
        idx = np.arange(self._dim, dtype=np.int64)
        sel = ((idx & cmask) == cmask) & ((idx & tbit) == 0)
        i0 = idx[sel]
        i1 = i0 | tbit
        tmp = self.state[i0].copy()
        self.state[i0] = self.state[i1]
        self.state[i1] = tmp

    def prob(self, q: int) -> float:
        v = self._view1(q)
        p1 = float(np.sum(v[:, 1, :].real ** 2 + v[:, 1, :].imag ** 2))
        return min(1.0, max(0.0, p1))

    def m(self, q: int, rng: Optional[random.Random] = None) -> int:
        v = self._view1(q)
        p1 = self.prob(q)
        r = rng if rng is not None else self._rng
        bit = 1 if r.random() < p1 else 0
        if bit == 1:
            v[:, 0, :] = 0.0
            norm = math.sqrt(max(p1, 1e-300))
            v[:, 1, :] /= norm
        else:
            v[:, 1, :] = 0.0
            norm = math.sqrt(max(1.0 - p1, 1e-300))
            v[:, 0, :] /= norm
        return bit

    def out_ket(self) -> List[complex]:
        return self.state.tolist()


def configure_fppow_env(fppow: int) -> Dict[str, Any]:
    """Validate and configure runtime precision mode (5=fp32, 6=fp64) before worker spawn."""
    fp = int(fppow)
    if fp not in (5, 6):
        raise ValueError(f"Unsupported fppow={fp}; expected 5 (fp32) or 6 (fp64).")
    uses_numpy_fallback = False
    lib_env = os.environ.get("QRACK_LIB_PATH_FP64" if fp == 6 else "QRACK_LIB_PATH_FP32")
    if lib_env and os.path.exists(lib_env):
        os.environ["PYQRACK_SHARED_LIB_PATH"] = lib_env
    elif fp == 6:
        # Probe without mutating global OpenCL state: check cached/default libqrack precision
        uses_numpy_fallback = _default_pyqrack_fppow() != 6
    amp_bytes = 8 if fp == 5 else 16
    return {
        "fppow": fp,
        "precision_label": "fp32" if fp == 5 else "fp64",
        "amp_bytes": amp_bytes,
        "uses_numpy_fp64_fallback": uses_numpy_fallback,
        "backend_impl": "numpy_complex128" if uses_numpy_fallback else f"pyqrack_fppow{fp}",
    }


def _default_pyqrack_fppow() -> int:
    try:
        from pyqrack.qrack_system import Qrack

        return int(Qrack.fppow)
    except Exception:  # noqa: BLE001
        return 5


def precision_metadata(fppow: int, window_qubits: int) -> Dict[str, Any]:
    """Return memory footprint and precision metadata for ``window_qubits``."""
    info = configure_fppow_env(fppow)
    w = int(window_qubits)
    sv_bytes = (1 << w) * int(info["amp_bytes"])
    info.update(
        {
            "window_qubits": w,
            "window_bytes": sv_bytes,
            "window_kb": sv_bytes / 1024.0,
            "window_mb": sv_bytes / (1024.0 * 1024.0),
            "fp32_underflow_log_threshold": FP32_UNDERFLOW_LOG_THRESHOLD,
        }
    )
    return info


def measure_qubit_with_logp(
    sim: Any,
    q: int,
    rng: random.Random,
    log_acc: Optional[LogProbAccumulator] = None,
) -> int:
    """Measure qubit ``q`` while optionally accumulating log p(x_k | x_<k) in float64."""
    p1 = min(1.0, max(0.0, float(sim.prob(q)))) if log_acc is not None else 0.0
    try:
        bit = int(sim.m(q, rng=rng))
    except TypeError:
        bit = int(sim.m(q))
    if log_acc is not None:
        log_acc.add_prob(p1 if bit else (1.0 - p1))
    return bit


def _single_trajectory_drift(seed: int, noise_profile: str) -> Dict[str, float]:
    """Compare fp32 QrackSimulator vs fp64 NumpyFP64Simulator on a deterministic 2-block HGS prep+seam."""
    from .backends.base import make_pyqrack_simulator
    from .code_832 import (
        DOUBLE_CZ_HGS_SEAM,
        apply_mcr_noise,
        apply_seam_edge,
        prep_block,
    )
    from .noise import make_noise_profile

    noise = make_noise_profile(noise_profile)
    # Remove stochastic loss/Pauli inside deterministic amplitude comparison to isolate FP drift
    det_noise = make_noise_profile(
        "noiseless",
        ramsey_moved=noise.ramsey_moved,
        ramsey_spectator=noise.ramsey_spectator,
        pauli_twirl=False,
    )
    cdf = det_noise.cz_pauli_cdf()

    def _run_on(sim: Any) -> np.ndarray:
        r = random.Random(seed)
        sa, sb = list(range(8)), list(range(8, 16))
        aa, ab = [True] * 8, [True] * 8
        la, lb = [-1] * 8, [-1] * 8
        prep_block(sim, sa, aa, la, r, det_noise, cdf)
        apply_mcr_noise(sim, sa, aa, la, r, det_noise)
        prep_block(sim, sb, ab, lb, r, det_noise, cdf)
        apply_mcr_noise(sim, sb, ab, lb, r, det_noise)
        apply_seam_edge(sim, sa, aa, la, sb, ab, lb, DOUBLE_CZ_HGS_SEAM, r, det_noise, cdf, alpha_eff=1.0)
        return np.array(sim.out_ket(), dtype=np.complex128)

    sim32 = make_pyqrack_simulator(16, is_gpu=False, is_schmidt_decompose=False)
    sim64 = NumpyFP64Simulator(16, seed=seed)
    v32 = _run_on(sim32)
    v64 = _run_on(sim64)

    ov = np.vdot(v64, v32)
    phase = (ov / abs(ov)) if abs(ov) > 0.0 else (1.0 + 0.0j)
    v32_aligned = v32 * np.conj(phase)

    p32 = np.abs(v32) ** 2
    p64 = np.abs(v64) ** 2
    max_prob_diff = float(np.max(np.abs(p32 - p64)))
    sig = np.abs(v64) > 1e-6
    if np.any(sig):
        ang = np.angle(v32_aligned[sig] / v64[sig])
        max_phase_drift = float(np.max(np.abs(ang)))
    else:
        max_phase_drift = 0.0

    return {
        "state_overlap": float(abs(ov)),
        "max_amplitude_phase_drift_rad": max_phase_drift,
        "max_prob_abs_diff": max_prob_diff,
    }


def _pair_marginal_hists(records: np.ndarray, n_blocks: int) -> np.ndarray:
    from .code_832 import ERASED

    n_shots = records.shape[0]
    blk = records.reshape(n_shots, n_blocks, 8)
    n_pairs = max(1, n_blocks - 1)
    hists = np.zeros((n_pairs, 64), dtype=np.float64)
    for k in range(n_pairs):
        b0 = blk[:, k, :]
        b1 = blk[:, k + 1, :]
        ok = (b0 != ERASED).all(axis=1) & (b1 != ERASED).all(axis=1)
        if not np.any(ok):
            continue
        p0 = b0[ok].sum(axis=1) & 1
        p1 = b1[ok].sum(axis=1) & 1
        ok2 = (p0 == 0) & (p1 == 0)
        if not np.any(ok2):
            continue
        c0 = b0[ok][ok2]
        c1 = b1[ok][ok2]
        x0 = c0[:, 0] ^ c0[:, 1] ^ c0[:, 2] ^ c0[:, 3]
        x1 = c0[:, 0] ^ c0[:, 1] ^ c0[:, 4] ^ c0[:, 5]
        x2 = c0[:, 0] ^ c0[:, 2] ^ c0[:, 4] ^ c0[:, 6]
        y0 = c1[:, 0] ^ c1[:, 1] ^ c1[:, 2] ^ c1[:, 3]
        y1 = c1[:, 0] ^ c1[:, 1] ^ c1[:, 4] ^ c1[:, 5]
        y2 = c1[:, 0] ^ c1[:, 2] ^ c1[:, 4] ^ c1[:, 6]
        idx = (x0 << 5) | (x1 << 4) | (x2 << 3) | (y0 << 2) | (y1 << 1) | y2
        hists[k] = np.bincount(idx, minlength=64).astype(np.float64) / float(len(idx))
    return hists


def run_precision_diff(
    topology: str,
    blocks_list: Sequence[int],
    *,
    shots: int = 100,
    seed: int = 42,
    noise_profile: str = "zero_loss",
    window_qubits: int = 12,
) -> Dict[str, Any]:
    """Paired deterministic-seed fp32 vs fp64 precision-drift and log-prob underflow audit."""
    from .backends.sliding_window import SlidingWindowBackend
    from .noise import make_noise_profile
    from .topology import build_topology

    drift = _single_trajectory_drift(seed, noise_profile)
    noise = make_noise_profile(noise_profile)
    rows: List[Dict[str, Any]] = []

    for b in blocks_list:
        graph = build_topology(topology, blocks=int(b))
        eng32 = SlidingWindowBackend(window_qubits=window_qubits, fppow=5, is_gpu=False)
        eng64 = SlidingWindowBackend(window_qubits=window_qubits, fppow=6, is_gpu=False)

        t0 = time.perf_counter()
        res32 = eng32.run_shots(graph, noise, n_shots=shots, seed=seed, track_log_probs=True)
        w32 = time.perf_counter() - t0

        t1 = time.perf_counter()
        res64 = eng64.run_shots(graph, noise, n_shots=shots, seed=seed, track_log_probs=True)
        w64 = time.perf_counter() - t1

        h32 = _pair_marginal_hists(res32.records, graph.num_blocks)
        h64 = _pair_marginal_hists(res64.records, graph.num_blocks)
        tvds = 0.5 * np.sum(np.abs(h32 - h64), axis=1)

        lp64 = res64.log_probs if res64.log_probs is not None else np.zeros(shots, dtype=np.float64)
        fp32_underflow_frac = float(np.mean(lp64 < FP32_UNDERFLOW_LOG_THRESHOLD))
        fp64_underflow_cnt = int(np.sum(~np.isfinite(lp64)))
        rows.append(
            {
                "blocks": int(b),
                "physical_qubits": graph.num_physical_qubits,
                "logical_qubits": graph.num_logical_qubits,
                "window_qubits": int(window_qubits),
                "shots": int(shots),
                "fp32_wall_s": round(w32, 4),
                "fp64_wall_s": round(w64, 4),
                "fp64_overhead_ratio": round(w64 / max(w32, 1e-9), 3),
                "six_lq_marginal_tvd_delta_mean": float(np.mean(tvds)),
                "six_lq_marginal_tvd_delta_max": float(np.max(tvds)),
                "min_log_prob_fp64": float(np.min(lp64)),
                "mean_log_prob_fp64": float(np.mean(lp64)),
                "fp32_underflow_fraction": fp32_underflow_frac,
                "fp64_underflow_count": fp64_underflow_cnt,
            }
        )

    return {
        "topology": topology,
        "noise_profile": noise_profile,
        "seed": int(seed),
        "fp32_underflow_log_threshold": FP32_UNDERFLOW_LOG_THRESHOLD,
        "deterministic_amplitude_audit": drift,
        "rows": rows,
    }
