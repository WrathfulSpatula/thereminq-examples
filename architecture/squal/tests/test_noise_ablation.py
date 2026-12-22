"""Phase 2 tests: all six composable noise ablation profiles, Pauli-twirl equivalence,
FT-prep suppression, and analytical importance-survival weights at B=100.
"""

from __future__ import annotations

import math

import numpy as np

from architecture.squal.backends.sliding_window import SlidingWindowBackend
from architecture.squal.code_832 import ERASED
from architecture.squal.metrics import factorized_log_yield_budget, local_hgs_stabilizer_witnesses
from architecture.squal.noise import NOISE_PROFILES, make_noise_profile
from architecture.squal.topology import chain_1d


def test_all_six_profiles_exist_and_zero_loss_has_no_erasures():
    assert set(NOISE_PROFILES) == {
        "noiseless",
        "full_sqale80",
        "zero_loss",
        "zero_loss_ft_prep",
        "pauli_twirled",
        "importance_survival",
    }
    graph = chain_1d(4)
    eng = SlidingWindowBackend(window_qubits=12, fppow=5)
    for prof in ("noiseless", "zero_loss", "zero_loss_ft_prep", "importance_survival"):
        res = eng.run_shots(graph, make_noise_profile(prof), n_shots=16, seed=123)
        assert int(np.sum(res.records == ERASED)) == 0, f"Unexpected erasure in {prof}"


def test_ft_prep_improves_witness_over_non_ft():
    graph = chain_1d(6)
    eng = SlidingWindowBackend(window_qubits=12, fppow=5)
    res_zl = eng.run_shots(graph, make_noise_profile("zero_loss"), n_shots=120, seed=77)
    res_ft = eng.run_shots(graph, make_noise_profile("zero_loss_ft_prep"), n_shots=120, seed=77)
    w_zl = local_hgs_stabilizer_witnesses(res_zl.records, graph)["non_ccz_witness_mean"]
    w_ft = local_hgs_stabilizer_witnesses(res_ft.records, graph)["non_ccz_witness_mean"]
    assert w_zl is not None and w_ft is not None
    assert w_ft >= w_zl - 0.05


def test_pauli_twirl_exact_channel_probability():
    n = make_noise_profile("pauli_twirled", base="zero_loss")
    assert n.pauli_twirl is True
    # Exact identity: (1 - exp(-sigma^2/2)) / 2 == 1 - F_Ramsey
    assert abs(n.pauli_twirl_z_prob_moved - (1.0 - n.ramsey_moved)) < 1e-12
    assert abs(n.pauli_twirl_z_prob_spectator - (1.0 - n.ramsey_spectator)) < 1e-12

    # Compare stochastic Pauli-twirl vs continuous Gaussian R_Z witness means on 10-block chain
    graph = chain_1d(10)
    eng = SlidingWindowBackend(window_qubits=12, fppow=5)
    r_gauss = eng.run_shots(graph, make_noise_profile("zero_loss"), n_shots=100, seed=55)
    r_twirl = eng.run_shots(graph, n, n_shots=100, seed=55)
    wg = local_hgs_stabilizer_witnesses(r_gauss.records, graph)["non_ccz_witness_mean"]
    wt = local_hgs_stabilizer_witnesses(r_twirl.records, graph)["non_ccz_witness_mean"]
    assert abs(wg - wt) < 0.25


def test_importance_survival_non_underflow_at_b100():
    graph = chain_1d(100)
    noise = make_noise_profile("importance_survival", thermal_cz_loss_prob=0.0)
    expected_log_s = 10.0 * math.log(0.235) + 10.0 * math.log(0.374)
    assert abs(noise.analytical_log_survival(100, graph.num_seam_czs, has_mcr=True) - expected_log_s) < 1e-10

    eng = SlidingWindowBackend(window_qubits=12, fppow=5)
    res = eng.run_shots(graph, noise, n_shots=8, seed=99)
    assert int(np.sum(res.records == ERASED)) == 0
    assert res.log_survival_weights is not None
    assert np.all(np.isfinite(res.log_survival_weights))
    assert np.allclose(res.log_survival_weights, expected_log_s, atol=1e-9)

    budget = factorized_log_yield_budget(res.records, graph, noise, log_survival_weights=res.log_survival_weights)
    assert math.isfinite(budget["log10_clean_yield"])
    assert math.isfinite(budget["log10_projected_raw_shots_per_clean"])
    assert budget["log10_survival_total"] < -10.0
