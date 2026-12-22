"""Phase 2 tests: fp64 log-probability non-underflow at B=100, NumpyFP64Simulator exactness,
and automated fp32 vs fp64 precision-diff audit.
"""

from __future__ import annotations

import random

import numpy as np

from architecture.squal.backends.base import make_pyqrack_simulator
from architecture.squal.code_832 import DOUBLE_CZ_HGS_SEAM, apply_seam_edge, prep_block
from architecture.squal.noise import make_noise_profile
from architecture.squal.precision import (
    FP32_UNDERFLOW_LOG_THRESHOLD,
    LogProbAccumulator,
    NumpyFP64Simulator,
    run_precision_diff,
)


def test_log_prob_accumulator_no_underflow_at_b100():
    acc = LogProbAccumulator()
    # B=100 HGS uniform support has 2^198 outcomes -> p = 2^-198 << 2^-126 (fp32 underflows!)
    for _ in range(198):
        acc.add_prob(0.5)
    assert acc.is_finite
    assert acc.would_underflow_fp32
    assert abs(acc.log2_prob - (-198.0)) < 1e-10
    assert acc.log_prob < FP32_UNDERFLOW_LOG_THRESHOLD


def test_numpy_fp64_matches_pyqrack_on_2block_hgs():
    noise = make_noise_profile("noiseless")
    cdf = noise.cz_pauli_cdf()

    def _prep_and_seam(sim):
        rng = random.Random(12)
        sa, sb = list(range(8)), list(range(8, 16))
        aa, ab = [True] * 8, [True] * 8
        la, lb = [-1] * 8, [-1] * 8
        prep_block(sim, sa, aa, la, rng, noise, cdf)
        prep_block(sim, sb, ab, lb, rng, noise, cdf)
        apply_seam_edge(sim, sa, aa, la, sb, ab, lb, DOUBLE_CZ_HGS_SEAM, rng, noise, cdf)
        return np.array(sim.out_ket(), dtype=np.complex128)

    v32 = _prep_and_seam(make_pyqrack_simulator(16, is_gpu=False, is_schmidt_decompose=False))
    v64 = _prep_and_seam(NumpyFP64Simulator(16, seed=12))
    overlap = abs(np.vdot(v64, v32))
    assert overlap > 1.0 - 1e-6


def test_run_precision_diff_b10_and_b40():
    report = run_precision_diff("chain_1d", [10, 40], shots=12, seed=42, noise_profile="zero_loss", window_qubits=12)
    drift = report["deterministic_amplitude_audit"]
    assert drift["state_overlap"] > 0.99999
    assert drift["max_amplitude_phase_drift_rad"] < 1e-4
    assert len(report["rows"]) == 2
    for row in report["rows"]:
        assert row["fp64_underflow_count"] == 0
        assert 0.0 <= row["six_lq_marginal_tvd_delta_mean"] <= 1.0
    # At B=40 (120 logical qubits), exact trajectory probabilities lie near/below fp32 underflow
    assert report["rows"][1]["min_log_prob_fp64"] < -20.0
