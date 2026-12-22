"""Comprehensive pytest suite for the Sqale 80-qubit PyQrack digital twin (arXiv:2612.14493v1)."""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import squale80_qrack as sq  # noqa: E402


# ---------------------------------------------------------------------------
# Phase 1 & 3: [[8,3,2]] code, Fig. 2 state prep, and Appendix C double-CZ
# ---------------------------------------------------------------------------


def test_precision_fp32_or_better():
    info = sq.precision_info()
    assert info["fppow"] >= 5, f"Expected FPPOW>=5 (fp32/fp64), got {info['fppow']}"
    assert info["window_16q_kb"] == (512.0 if info["fppow"] == 5 else 1024.0)


def test_fig2_stateprep_exact_and_single_z_mpp_fault():
    """Verify Fig. 2 prepares exact |+++>_L and Z_5 after H(5) yields |-++>_L with S_X=+1."""
    sim = sq.make_simulator(8, is_gpu=False)
    slot = list(range(8))
    alive = [True] * 8
    ls = [sq.LOSS_ALIVE] * 8
    z_noise = sq.SqaleNoiseParams.noiseless()
    cdf = z_noise.cz_pauli_cdf()
    rng = random.Random(101)

    for _ in range(40):
        sq.prep_block(sim, slot, alive, ls, rng, z_noise, cdf)
        rec = np.zeros(8, dtype=np.uint8)
        sq.measure_and_reset_slot(sim, slot, alive, rng, z_noise, rec, 0)
        assert int(rec.sum()) % 2 == 0
        assert (int(rec[0] ^ rec[1] ^ rec[2] ^ rec[3]),
                int(rec[0] ^ rec[1] ^ rec[4] ^ rec[5]),
                int(rec[0] ^ rec[2] ^ rec[4] ^ rec[6])) == (0, 0, 0)
    # All qubits reset cleanly to |0>
    assert all(sim.prob(q) < 1e-10 for q in range(8))

    # Inject single Z on qubit 5 right after initial H(5) -> undetectable |-++>_L error
    for j in sq.PREP_INIT_H:
        sim.h(j)
    sim.z(5)
    for ia, ib in sq.PREP_LAYER0_CZ:
        sim.mcz([ia], ib)
    for j in sq.PREP_LAYER0_POST_H:
        sim.h(j)
    for ia, ib in sq.PREP_LAYER1_CZ:
        sim.mcz([ia], ib)
    for j in sq.PREP_LAYER1_POST_H:
        sim.h(j)
    for ia, ib in sq.PREP_LAYER2_CZ:
        sim.mcz([ia], ib)
    for j in sq.PREP_LAYER2_POST_H:
        sim.h(j)
    rec = np.zeros(8, dtype=np.uint8)
    sq.measure_and_reset_slot(sim, slot, alive, rng, z_noise, rec, 0)
    assert int(rec.sum()) % 2 == 0  # passes S_X check!
    assert (int(rec[0] ^ rec[1] ^ rec[2] ^ rec[3]),
            int(rec[0] ^ rec[1] ^ rec[4] ^ rec[5]),
            int(rec[0] ^ rec[2] ^ rec[4] ^ rec[6])) == (1, 0, 0)  # |-++>_L!


def test_transversal_cz_and_ccz_in_pyqrack():
    """Verify CZbar_{01}, CZbar_{02}, CZbar_{12}, and CCZbar_{012} on all 8 encoded basis states."""
    sim = sq.make_simulator(8, is_gpu=False)

    def prepare_encoded_ket(a0: int, a1: int, a2: int) -> None:
        # |a0,a1,a2>_L = Zbar_0^{a0} Zbar_1^{a1} Zbar_2^{a2} |+++>_L? No, Xbar!
        # Start from |+++>_L then check logical X? Easier: prepare |000>_L = (|00000000>+|11111111>)/sqrt(2),
        # then apply Xbar_0^{a0} Xbar_1^{a1} Xbar_2^{a2}.
        sim.h(0)
        for q in range(1, 8):
            sim.mcx([0], q)
        if a0:
            for q in sq.LOGICAL_X_SUPPORTS[0]:
                sim.x(q)
        if a1:
            for q in sq.LOGICAL_X_SUPPORTS[1]:
                sim.x(q)
        if a2:
            for q in sq.LOGICAL_X_SUPPORTS[2]:
                sim.x(q)

    def reset_8() -> None:
        for q in range(8):
            if sim.m(q):
                sim.x(q)

    # Check phase relative to reference |000>_L using an ancilla-free interference check:
    # Apply gate to |+++>_L = (1/sqrt(8)) sum |a0,a1,a2>_L, then apply H^{\otimes 8} and check Xbar outcome!
    # Wait: even simpler, check exact phase on |a0,a1,a2>_L by inspecting first nonzero amplitude of out_ket()!
    for label, phases, expected_fn in [
        ("CZ01", sq.compile_intrablock_phases(cz_pairs=((0, 1),)), lambda a, b, c: (-1) ** (a & b)),
        ("CZ02", sq.compile_intrablock_phases(cz_pairs=((0, 2),)), lambda a, b, c: (-1) ** (a & c)),
        ("CZ12", sq.compile_intrablock_phases(cz_pairs=((1, 2),)), lambda a, b, c: (-1) ** (b & c)),
        ("CCZ012", sq.compile_intrablock_phases(has_ccz=True), lambda a, b, c: (-1) ** (a & b & c)),
    ]:
        for a0, a1, a2 in itertools.product((0, 1), repeat=3):
            prepare_encoded_ket(a0, a1, a2)
            ket_before = sim.out_ket()
            idx_nz = max(range(256), key=lambda k: abs(ket_before[k]))
            amp_before = ket_before[idx_nz]
            for q in range(8):
                sq._apply_rz_eighth_turns(sim, q, phases[q])
            ket_after = sim.out_ket()
            ratio = ket_after[idx_nz] / amp_before
            exp = expected_fn(a0, a1, a2)
            assert abs(ratio - exp) < 1e-4, f"{label} at ({a0},{a1},{a2}): got {ratio}, expected {exp}"
            reset_8()


@pytest.mark.parametrize(
    "sites,expected_fn",
    [
        (sq.DOUBLE_CZ_12, lambda a, b: (-1) ** ((a[1] & b[2]) ^ (a[2] & b[1]))),
        (sq.DOUBLE_CZ_01, lambda a, b: (-1) ** ((a[0] & b[1]) ^ (a[1] & b[0]))),
        (sq.DOUBLE_CZ_02, lambda a, b: (-1) ** ((a[0] & b[2]) ^ (a[2] & b[0]))),
        (
            sq.DOUBLE_CZ_HGS_SEAM,
            lambda a, b: (-1) ** ((a[0] & b[1]) ^ (a[1] & b[0]) ^ (a[0] & b[2]) ^ (a[2] & b[0])),
        ),
    ],
)
def test_appendix_c_double_cz_primitives_pyqrack(sites, expected_fn):
    """Test all four 4-CZ interblock double-CZ primitives on QrackSimulator(16)."""
    sim = sq.make_simulator(16, is_gpu=False)

    def prep_block_ket(off: int, bits: tuple[int, int, int]) -> None:
        sim.h(off)
        for q in range(1, 8):
            sim.mcx([off], off + q)
        for l_idx, val in enumerate(bits):
            if val:
                for q in sq.LOGICAL_X_SUPPORTS[l_idx]:
                    sim.x(off + q)

    def reset_16() -> None:
        for q in range(16):
            if sim.m(q):
                sim.x(q)

    # Sample representative encoded basis pairs covering all logical phase patterns
    sample_pairs = [
        ((0, 0, 0), (0, 0, 0)),
        ((1, 0, 0), (0, 1, 0)),
        ((1, 0, 0), (0, 0, 1)),
        ((0, 1, 0), (1, 0, 0)),
        ((0, 1, 0), (0, 0, 1)),
        ((0, 0, 1), (0, 1, 0)),
        ((1, 1, 0), (1, 1, 0)),
        ((1, 1, 1), (1, 1, 1)),
        ((1, 0, 1), (0, 1, 1)),
    ]
    for a, b in sample_pairs:
        prep_block_ket(0, a)
        prep_block_ket(8, b)
        ket0 = sim.out_ket()
        idx = max(range(len(ket0)), key=lambda k: abs(ket0[k]))
        amp0 = ket0[idx]
        for j in sites:
            sim.mcz([j], 8 + j)
        ket1 = sim.out_ket()
        ratio = ket1[idx] / amp0
        exp = expected_fn(a, b)
        assert abs(ratio - exp) < 1e-4, f"sites={sites} a={a} b={b}: got {ratio}, exp {exp}"
        reset_16()


# ---------------------------------------------------------------------------
# Phase 2 & 5: Sliding-window purity, HGS exact support, marginals, and QUBO
# ---------------------------------------------------------------------------


def test_hgs_80q_noiseless_support_and_slot_purity():
    z_noise = sq.SqaleNoiseParams.noiseless()
    sim = sq.make_simulator(16, is_gpu=False)
    rng = random.Random(202)
    rec = np.empty(80, dtype=np.uint8)
    ls = np.empty(80, dtype=np.int8)
    for _ in range(60):
        sq.run_hgs_shot(sim, 10, rng, z_noise, z_noise.cz_pauli_cdf(), rec, ls)
        assert all(sim.prob(q) < 1e-10 for q in range(16)), "Slot not pure |0> after shot"
        acc, log30, _ = sq.decode_832_dataset(rec[None, :], max_recovered_blocks=0)
        assert int(acc.sum()) == 1
        assert sq.hgs_exact_in_support(log30[0])


def test_hgs_6lq_marginals_match_transfer_matrix():
    z_noise = sq.SqaleNoiseParams.noiseless()
    recs, _, _ = sq.simulate_batch("hgs", 400, n_blocks=10, noise=z_noise, seed=303)
    res = sq.analyze_hgs_dataset(recs, n_bootstrap=0)
    assert res["strict"]["accepted"] == 400
    assert res["strict"]["supported"] == 400
    assert abs(res["strict"]["nlxeb"] - 1.0) < 1e-12
    # Ideal pair-averaged NL-XEB must be ~1.0 (within Monte Carlo variance)
    assert res["pair_avg_nlxeb_strict"] > 0.85
    # Verify exact ideal marginal sums to 1 and matches Fig. 4b support counts (16, 32, 32, 32, 16)
    expected_nz = [16, 32, 32, 32, 16]
    for p_entry, exp_nz in zip(res["pair_marginals"], expected_nz):
        ideal = np.array(p_entry["ideal"])
        assert abs(ideal.sum() - 1.0) < 1e-12
        assert int((ideal > 1e-12).sum()) == exp_nz


def test_qubo_80q_noiseless_and_appendix_f_lp():
    z_noise = sq.SqaleNoiseParams.noiseless()
    recs, _, _ = sq.simulate_batch("qubo", 80, n_blocks=10, noise=z_noise, seed=404)
    res = sq.analyze_qubo_dataset(recs)
    assert res["strict"]["accepted"] == 80
    assert res["strict"]["in_support"] == 80
    assert res["strict"]["in_support_fraction"] == 1.0

    # Exact enumeration over 2^15 ideal support
    ideal = sq.mp_ideal_summary()
    assert ideal["support_size"] == (1 << 15)
    assert ideal["feasible_count"] == 90
    assert 0.10 <= ideal["feasible_mass"] <= 0.11

    # Table 2 solution exact feasibility & payoff (98.73 / 110.02 = 89.7%)
    t2 = [0] * 30
    for m in (5, 7, 8):
        t2[3 * (m - 1) + 0] = 1
    for m in (4, 6, 9):
        t2[3 * (m - 1) + 1] = 1
    for m in (2, 3):
        t2[3 * (m - 1) + 2] = 1
    t2[27] = t2[28] = t2[29] = 1
    ok, pay, w = sq.mp_check_feasible_and_payoff(t2)
    assert ok and pay == 98.73 and w == (353, 361, 324)
    assert abs(pay / sq.MP_OPTIMAL_PAYOFF - 0.897) < 0.001


# ---------------------------------------------------------------------------
# Phase 5: Tesseract [[16,6,4]] exhaustive decoder & Robbins anytime-valid CI
# ---------------------------------------------------------------------------


def test_tesseract_decoder_exhaustive_2wz_plus_wl_le_3():
    """Verify exact recovery for ALL error patterns obeying 2*w_Z + w_L <= 3."""
    # Start with zero codeword (linear code -> covers every codeword identically)
    # 1. w_L = 0, w_Z <= 1 (16 patterns + trivial)
    assert sq.tesseract_decode_block([0] * 16, "L0Z0") == (0,) * 16
    assert sq.tesseract_decode_block([0] * 16, "L0Z1") == (0,) * 16
    for z in range(16):
        tr = [0] * 16
        tr[z] = 1
        assert sq.tesseract_decode_block(tr, "L0Z0") is None
        assert sq.tesseract_decode_block(tr, "L0Z1") == (0,) * 16
        assert sq.tesseract_decode_block(tr, "L3Z0+L1Z1") == (0,) * 16

    # 2. w_L in {1, 2, 3}, w_Z = 0 (all C(16,1)+C(16,2)+C(16,3) = 696 patterns)
    for wl in (1, 2, 3):
        for sites in itertools.combinations(range(16), wl):
            tr = [0] * 16
            for s in sites:
                tr[s] = sq.ERASED
            assert sq.tesseract_decode_block(tr, "L3Z0") == (0,) * 16
            assert sq.tesseract_decode_block(tr, "L3Z0+L1Z1") == (0,) * 16

    # 3. w_L = 1, w_Z = 1 (all 16 * 15 = 240 patterns)
    for e in range(16):
        for z in range(16):
            if e == z:
                continue
            tr = [0] * 16
            tr[e] = sq.ERASED
            tr[z] = 1
            assert sq.tesseract_decode_block(tr, "L3Z0") is None
            assert sq.tesseract_decode_block(tr, "L3Z0+L1Z1") == (0,) * 16

    # 4. w_L = 4 must be rejected by all policies
    tr4 = [0] * 16
    for s in (0, 1, 2, 3):
        tr4[s] = sq.ERASED
    for pol in sq.TESSERACT_POLICIES:
        assert sq.tesseract_decode_block(tr4, pol) is None


def test_robbins_ci_matches_paper_table1():
    s = sq.nlxeb_uniform(39, 8, 30, 18)
    assert abs(s["nlxeb"] * 100.0 - 20.49) < 0.05
    assert abs(s["robbins_95"][0] * 100.0 - 5.79) < 0.05
    assert abs(s["robbins_95"][1] * 100.0 - 44.19) < 0.05

    r = sq.nlxeb_uniform(1408, 96, 30, 18)
    assert abs(r["nlxeb"] * 100.0 - 6.80) < 0.05
    assert abs(r["robbins_95"][0] * 100.0 - 4.55) < 0.05
    assert abs(r["robbins_95"][1] * 100.0 - 9.61) < 0.05


# ---------------------------------------------------------------------------
# Phase 4 & 6: Unified noisy digital-twin sanity checks
# ---------------------------------------------------------------------------


def test_noisy_stateprep_and_tesseract_calibration():
    recs, _, _ = sq.simulate_batch("stateprep", 1500, seed=505)
    sp = sq.analyze_stateprep_dataset(recs)
    # 80-atom survival near 23.5%, single-block pass near 78.8%, +++ near 91.8%, -++ near 4.0%
    assert 0.19 <= sp["correlations"]["all_alive_fraction"] <= 0.28
    assert 0.72 <= sp["correlations"]["single_block_pass_cond_block"] <= 0.85
    assert 0.88 <= sp["target_ppp"] <= 0.96
    assert 0.02 <= sp["error_mpp"] <= 0.075
    # Tesseract mixed recovery improves K_X massively with Q_X dropping from ~100% toward ~74%
    tess = sp["tesseract"]["policies"]
    assert tess["L0Z0"]["Q_X"] >= 0.90
    assert 0.65 <= tess["L3Z0+L1Z1"]["Q_X"] <= 0.85
    assert tess["L3Z0+L1Z1"]["K_X_gain_vs_strict"] >= 15.0


def test_noisy_qubo_and_hgs_recovery_slope():
    q_recs, _, _ = sq.simulate_batch("qubo", 1500, seed=606)
    q = sq.analyze_qubo_dataset(q_recs)
    assert 0.004 <= q["strict"]["yield"] <= 0.030
    assert q["strict"]["in_support_fraction"] >= 0.45
    assert q["strict"]["nlxeb"] > 0.0
    assert q["recovered"]["feasible_count"] >= q["strict"]["feasible_count"]

    h_recs, h_ls, _ = sq.simulate_batch("hgs", 600, seed=607)
    h = sq.analyze_hgs_dataset(h_recs, n_bootstrap=20)
    # 6LQ marginal NL-XEB drops from strict (~69%) to recovered (~54%)
    assert 0.55 <= h["pair_avg_nlxeb_strict"] <= 0.85
    assert 0.40 <= h["pair_avg_nlxeb_recovered"] <= 0.70
    assert h["pair_avg_nlxeb_strict"] > h["pair_avg_nlxeb_recovered"]
    # Delayed-erasure analyzer runs cleanly on recorded loss timestamps
    de = sq.analyze_delayed_erasure(h_recs, h_ls)
    assert de["n_raw"] == 600


# ---------------------------------------------------------------------------
# Phase 7: Follow-on research extensions (incl. B=100 / 800-physical-qubit chain)
# ---------------------------------------------------------------------------


def test_phase7_scaling_to_800_physical_qubits():
    res = sq.run_scaling_benchmark(block_counts=(10, 100), shots_noiseless=4, shots_noisy=4)
    rows = {r["blocks"]: r for r in res["rows"]}
    assert rows[100]["physical_qubits"] == 800
    assert rows[100]["logical_qubits"] == 300
    assert rows[100]["support_log2"] == 198
    assert rows[100]["noiseless_exact_support_rate"] == 1.0
    assert rows[100]["statevector_kb"] == rows[10]["statevector_kb"]


def test_colab_notebook_valid_json_and_python_syntax():
    nb_path = HERE / "squale80_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"squale80_colab_cell_{i}.py", "exec")
    cell2_src = "".join(code_cells[1]["source"])
    assert 'WINDOW_SWEEP = "8,12,16,20,24,28"' in cell2_src
    assert "INCLUDE_30Q = False" in cell2_src
    assert "INCLUDE_32Q = False" in cell2_src
    cell3_src = "".join(code_cells[2]["source"])
    assert "STATEPREP_SHOTS = 10000" in cell3_src
    assert "QUBO_SHOTS = 10000" in cell3_src
    assert "HGS_SHOTS = 10000" in cell3_src
    assert '"30", "32"' in cell3_src
    assert "fig_window_sweep.png" in "".join(code_cells[4]["source"])


# ---------------------------------------------------------------------------
# Multi-worker CPU/GPU scaling & planner tests
# ---------------------------------------------------------------------------


def test_build_hardware_plan_uses_all_compute_on_a100_host(monkeypatch):
    monkeypatch.setattr(sq.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(
        sq,
        "detect_opencl_gpus",
        lambda: [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "max_workers": 64}],
    )
    plan = sq.build_hardware_plan()
    assert plan["recommended_backend"] == "opencl"
    assert plan["recommended_workers"] == 12
    assert plan["recommended_gpu_workers"] == 12
    assert plan["recommended_cpu_workers"] == 12
    assert plan["recommended_hybrid_split"] == {"gpu_workers": 6, "cpu_workers": 6}
    assert plan["recommended_oversub_gpu_workers"] == 18


def test_resolve_worker_topology_defaults_and_overrides(monkeypatch):
    monkeypatch.setattr(sq.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(
        sq,
        "detect_opencl_gpus",
        lambda: [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "max_workers": 64}],
    )
    # Separable 8q circuits stay on all CPU workers unless explicitly forced to GPU
    assert sq.resolve_worker_topology("stateprep", is_gpu=True) == (0, 12, [])
    assert sq.resolve_worker_topology("qubo", is_gpu=True) == (0, 12, [])
    assert sq.resolve_worker_topology("qubo", is_gpu=True, force_gpu=True) == (12, 0, [0])
    # 16q HGS uses all GPU workers by default on a 12-vCPU A100 host
    assert sq.resolve_worker_topology("hgs", is_gpu=True) == (12, 0, [0])
    # Explicit hybrid override honored verbatim
    assert sq.resolve_worker_topology("hgs", is_gpu=True, gpu_workers=6, cpu_workers=6) == (6, 6, [0])


def test_dynamic_multiworker_pool_noiseless_hgs():
    z_noise = sq.SqaleNoiseParams.noiseless()
    recs, ls, wall = sq.simulate_batch(
        "hgs", 64, n_blocks=10, noise=z_noise, seed=808,
        is_gpu=False, gpu_workers=0, cpu_workers=4, chunk_size=12,
    )
    assert recs.shape == (64, 80)
    assert ls.shape == (64, 80)
    assert wall > 0.0
    acc, log30, _ = sq.decode_832_dataset(recs, max_recovered_blocks=0)
    assert int(acc.sum()) == 64
    assert all(sq.hgs_exact_in_support(log30[i]) for i in range(64))


def _crash_worker_sigabrt(*_args):
    """Top-level spawn-picklable worker simulating an abrupt SIGABRT crash."""
    os._exit(134)


def test_simulate_batch_detects_aborted_worker_without_hanging(monkeypatch):
    monkeypatch.setattr(sq, "_persistent_worker_loop", _crash_worker_sigabrt)
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="exitcode"):
        sq.simulate_batch(
            "hgs", 16, n_blocks=10, noise=sq.SqaleNoiseParams.noiseless(),
            seed=999, is_gpu=False, gpu_workers=0, cpu_workers=2, chunk_size=8,
        )
    assert (time.perf_counter() - t0) < 5.0


def test_run_selftest_uses_inline_single_worker(monkeypatch):
    calls = []
    real_sim = sq.simulate_batch

    def spy_sim(mode, n_shots, **kwargs):
        calls.append((mode, n_shots, kwargs))
        return real_sim(mode, n_shots, **kwargs)

    monkeypatch.setattr(sq, "simulate_batch", spy_sim)
    res = sq.run_selftest(is_gpu=False)
    assert res["passed"] is True
    assert [c[0] for c in calls] == ["hgs", "qubo"]
    assert all(c[2].get("workers") == 1 for c in calls)


def test_compute_benchmark_and_parallel_scale():
    bench = sq.run_compute_benchmark(n_shots=40, is_gpu=False, seed=909)
    best = bench["best"]
    assert best["shots_per_s"] > 0.0
    assert best["wall_shots_per_s"] > 0.0
    assert best["init_s"] is not None and best["init_s"] >= 0.0
    assert best["steady_s"] is not None and best["steady_s"] > 0.0
    assert best["error"] is None
    assert "--cpu" in best["cli_args"]

    sc = sq.run_scaling_benchmark(block_counts=(10, 20), shots_noiseless=4, shots_noisy=16, workers=2, is_gpu=False)
    rows = {r["blocks"]: r for r in sc["rows"]}
    assert rows[10]["noiseless_exact_support_rate"] == 1.0
    assert rows[20]["noiseless_exact_support_rate"] == 1.0
    assert rows[20]["noisy_aggregate_shots_per_s"] > 0.0


def test_bench_cli_writes_clean_json_out_file(tmp_path):
    out_file = tmp_path / "bench_out.json"
    rc = sq.main(["bench", "--cpu", "--shots", "24", "--out", str(out_file)])
    assert rc == 0
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["best"]["shots_per_s"] > 0.0
    assert data["best"]["error"] is None


# ---------------------------------------------------------------------------
# Configurable 8..32-qubit sliding window tests
# ---------------------------------------------------------------------------


def test_window_qubits_bounds_and_validation():
    for bad in (7, 0, -4, 33, 64):
        with pytest.raises(ValueError, match="between 8 and 32"):
            sq.validate_window_qubits(bad)
    for w_sep in (8, 9, 10, 11):
        assert sq.validate_window_qubits(w_sep) == w_sep
        assert sq.validate_window_qubits(w_sep, mode="stateprep") == w_sep
        assert sq.validate_window_qubits(w_sep, mode="qubo") == w_sep
        assert sq.build_hardware_plan(window_qubits=w_sep)["window_qubits"] == w_sep
        with pytest.raises(ValueError, match=">= 12"):
            sq.validate_window_qubits(w_sep, mode="hgs")
    for w_hgs in (12, 15, 16, 20, 24, 28, 32):
        assert sq.validate_window_qubits(w_hgs, mode="hgs") == w_hgs


def test_hgs_configurable_window_exactness_12q_16q_20q():
    z_noise = sq.SqaleNoiseParams.noiseless()
    for w in (12, 16, 20):
        recs, ls, _ = sq.simulate_batch(
            "hgs", 12, n_blocks=10, noise=z_noise, seed=1200 + w,
            is_gpu=False, workers=1, window_qubits=w,
        )
        assert recs.shape == (12, 80)
        assert ls.shape == (12, 80)
        acc, log30, _ = sq.decode_832_dataset(recs, max_recovered_blocks=0)
        assert int(acc.sum()) == 12
        assert all(sq.hgs_exact_in_support(log30[i]) for i in range(12))

    # 24q multi-block window (3 full blocks live simultaneously, is_paged=True)
    recs24, _, _ = sq.simulate_batch(
        "hgs", 2, n_blocks=10, noise=z_noise, seed=1224,
        is_gpu=False, workers=1, window_qubits=24,
    )
    acc24, log24, _ = sq.decode_832_dataset(recs24, max_recovered_blocks=0)
    assert int(acc24.sum()) == 2
    assert all(sq.hgs_exact_in_support(log24[i]) for i in range(2))


def test_noisy_hgs_12q_matches_16q_statistics():
    recs, _, _ = sq.simulate_batch(
        "hgs", 300, n_blocks=10, seed=1312, is_gpu=False, workers=2, window_qubits=12,
    )
    h = sq.analyze_hgs_dataset(recs, n_bootstrap=20)
    assert 0.55 <= h["pair_avg_nlxeb_strict"] <= 0.85
    assert 0.40 <= h["pair_avg_nlxeb_recovered"] <= 0.72
    assert h["pair_avg_nlxeb_strict"] > h["pair_avg_nlxeb_recovered"]
    assert 0.50 <= h["correlations"]["single_block_pass_cond_block"] <= 0.70


def test_hardware_plan_caps_workers_for_large_windows(monkeypatch):
    monkeypatch.setattr(sq.os, "cpu_count", lambda: 12)
    monkeypatch.setattr(sq, "_host_ram_gb", lambda: 83.5)
    monkeypatch.setattr(
        sq,
        "detect_opencl_gpus",
        lambda: [{"index": 0, "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40.0, "max_workers": 64}],
    )
    p8 = sq.build_hardware_plan(window_qubits=8)
    assert p8["precision"]["window_kb"] == 2.0
    assert p8["window_note"] is not None

    p12 = sq.build_hardware_plan(window_qubits=12)
    assert p12["precision"]["window_kb"] == 32.0
    assert p12["recommended_gpu_workers"] == 12

    p20 = sq.build_hardware_plan(window_qubits=20)
    assert p20["precision"]["window_mb"] == 8.0
    assert p20["recommended_gpu_workers"] == 12

    p24 = sq.build_hardware_plan(window_qubits=24)
    assert p24["precision"]["window_mb"] == 128.0
    assert "QPager" in (p24["window_note"] or "")
    assert p24["recommended_gpu_workers"] == 12

    p28 = sq.build_hardware_plan(window_qubits=28)
    assert p28["precision"]["window_mb"] == 2048.0
    assert "QPager" in (p28["window_note"] or "")
    assert 1 <= p28["recommended_gpu_workers"] <= 12

    p30 = sq.build_hardware_plan(window_qubits=30)
    assert p30["precision"]["window_mb"] == 8192.0
    assert "QPager" in (p30["window_note"] or "")
    assert 1 <= p30["recommended_gpu_workers"] <= 4

    p32 = sq.build_hardware_plan(window_qubits=32)
    assert p32["precision"]["window_mb"] == 32768.0
    assert p32["recommended_gpu_workers"] == 1
    assert p32["recommended_cpu_workers"] <= 2


def test_selftest_at_12q_and_8q():
    r12 = sq.run_selftest(is_gpu=False, window_qubits=12)
    assert r12["passed"] is True
    assert r12["window_qubits"] == 12
    assert any(c["name"] == "hgs_80q_noiseless_support" and c["ok"] for c in r12["checks"])

    r8 = sq.run_selftest(is_gpu=False, window_qubits=8)
    assert r8["passed"] is True
    assert r8["window_qubits"] == 8
    assert not any(c["name"] == "hgs_80q_noiseless_support" for c in r8["checks"])


def test_graph_dynamic_window_and_precision_labels(tmp_path):
    import squale80_graph as sg

    assert sg._format_sv_size(32.0) == "32 KB"
    assert sg._format_sv_size(512.0) == "512 KB"
    assert sg._format_sv_size(1024.0) == "1 MB"
    assert sg._format_sv_size(8192.0) == "8 MB"
    assert sg._format_sv_size(131072.0) == "128 MB"
    assert sg._format_sv_size(2097152.0) == "2 GB"
    assert sg._format_sv_size(33554432.0) == "32 GB"
    assert sg._format_sv_size(1536.0) == "1.5 MB"

    assert sg._precision_short_label({"fppow": 4}) == "fp16"
    assert sg._precision_short_label({"fppow": 5}) == "fp32"
    assert sg._precision_short_label({"fppow": 6}) == "fp64"
    assert sg._precision_short_label({"precision": "fp64 (reference)"}) == "fp64"
    assert sg._precision_short_label(None) == "fp32"

    # 12q fp32
    assert sg._extract_window_meta({"window_qubits": 12, "precision": {"fppow": 5, "window_kb": 32.0}}) == (12, 32.0, "fp32")
    # 16q fp64
    assert sg._extract_window_meta({"precision": {"fppow": 6, "amp_bytes": 16, "window_qubits": 16, "window_kb": 1024.0}}) == (16, 1024.0, "fp64")
    # 24q fp32 from scaling row
    assert sg._extract_window_meta({"precision": {"fppow": 5}, "rows": [{"window_qubits": 24, "statevector_kb": 131072.0}]}) == (24, 131072.0, "fp32")
    # 32q fp32
    assert sg._extract_window_meta({"window_qubits": 32, "precision": {"fppow": 5, "amp_bytes": 8}}) == (32, 33554432.0, "fp32")
    # Legacy JSON fallback (no window_qubits field)
    assert sg._extract_window_meta({"precision": {"fppow": 5, "window_16q_kb": 512.0}}) == (16, 512.0, "fp32")

    # Smoke-render extensions & poster with 24q fp64 scaling metadata
    local_val = HERE / "records" / "local_validation"
    summary = json.loads((local_val / "validation_summary.json").read_text(encoding="utf-8"))
    summary["window_qubits"] = 12
    summary["precision"] = {**summary["precision"], "fppow": 6, "precision": "fp64 (reference)", "amp_bytes": 16, "window_qubits": 12, "window_kb": 64.0}
    scaling = {
        "window_qubits": 24,
        "precision": {"fppow": 6, "amp_bytes": 16, "window_qubits": 24, "window_kb": 262144.0},
        "rows": [
            {"physical_qubits": 80, "window_qubits": 24, "statevector_kb": 262144.0, "noisy_ms_per_shot": 10.0, "noiseless_ms_per_shot": 8.0},
            {"physical_qubits": 160, "window_qubits": 24, "statevector_kb": 262144.0, "noisy_ms_per_shot": 20.0, "noiseless_ms_per_shot": 16.0},
        ],
    }
    ext_png = tmp_path / "fig_extensions.png"
    poster_png = tmp_path / "squale80_poster.png"
    sg.plot_extensions(None, None, None, scaling, ext_png)
    sg.plot_poster(summary, scaling, poster_png)
    assert ext_png.exists() and ext_png.stat().st_size > 1000
    assert poster_png.exists() and poster_png.stat().st_size > 1000


def test_bench_and_validate_at_8q_separable(tmp_path):
    import squale80_graph as sg

    b8 = sq.run_compute_benchmark(n_shots=16, is_gpu=False, seed=808, window_qubits=8)
    assert b8["window_qubits"] == 8
    assert b8["mode"] == "stateprep"
    assert b8["best"]["shots_per_s"] > 0.0
    assert b8["best"]["error"] is None

    val_dir = tmp_path / "val_8q"
    rc = sq.main([
        "validate", "--cpu", "--window-qubits", "8",
        "--stateprep-shots", "16", "--qubo-shots", "16", "--hgs-shots", "0",
        "--no-npz", "--out-dir", str(val_dir),
    ])
    assert rc == 0
    v_sum = json.loads((val_dir / "validation_summary.json").read_text(encoding="utf-8"))
    assert v_sum["mode"] == "separable_only"
    assert v_sum["window_qubits"] == 8
    assert v_sum["hgs"] is None
    assert v_sum["delayed_erasure"] is None
    assert v_sum["throughput"]["hgs_shots_per_s"] is None
    assert v_sum["throughput"]["stateprep_shots_per_s"] > 0.0

    # Ensure graph CLI skips HGS-only figures cleanly for separable-only summary
    out_dir = tmp_path / "figs_8q"
    assert sg.plot_tesseract(v_sum, out_dir / "fig_tesseract.png") is None
    assert (out_dir / "fig_tesseract.png").exists()


def test_plot_window_sweep_renders_8_to_28(tmp_path, monkeypatch):
    import squale80_graph as sg

    def _entry(w, sv_kb, cpu_r, hyb_r, gpu_r, with_val=True):
        mode = "stateprep" if w < 12 else "hgs"
        cands = [
            {"name": "all_cpu_12w", "gpu_workers": 0, "cpu_workers": 12, "shots_per_s": cpu_r, "init_s": 2.0, "steady_s": 4.0, "error": None},
            {"name": "hybrid_2g_10c", "gpu_workers": 2, "cpu_workers": 10, "shots_per_s": hyb_r, "init_s": 3.0, "steady_s": 4.5, "error": None},
            {"name": "all_gpu_12w", "gpu_workers": 12, "cpu_workers": 0, "shots_per_s": gpu_r, "init_s": 5.0, "steady_s": 20.0, "error": None},
        ]
        best = max(cands, key=lambda c: c["shots_per_s"])
        e = {
            "window_qubits": w,
            "bench_mode": mode,
            "precision": {"fppow": 5, "window_qubits": w, "window_kb": sv_kb},
            "bench": {"mode": mode, "candidates": cands, "best": best},
        }
        if with_val:
            if w < 12:
                e["validation"] = {
                    "mode": "separable_only",
                    "hgs_shots": 0,
                    "stateprep_shots": 10000,
                    "qubo_shots": 10000,
                    "stateprep_shots_per_s": cpu_r,
                    "qubo_shots_per_s": cpu_r * 0.95,
                    "hgs_shots_per_s": None,
                }
            else:
                e["validation"] = {
                    "mode": "full",
                    "hgs_shots": 10000,
                    "pair_avg_nlxeb_strict": 0.72,
                    "pair_avg_nlxeb_recovered": 0.58,
                    "single_block_pass": 0.585,
                }
        return e

    # Bench + validation across all 6 windows (8q separable + 12..28q exact HGS)
    sweep_full = {
        "precision": {"fppow": 5},
        "windows": [
            _entry(8, 2.0, 540.0, 310.0, 45.0, True),
            _entry(12, 32.0, 210.0, 180.0, 20.0, True),
            _entry(16, 512.0, 84.2, 84.0, 16.9, True),
            _entry(20, 8192.0, 18.5, 22.0, 14.0, True),
            _entry(24, 131072.0, 3.2, 4.8, 6.5, True),
            _entry(28, 2097152.0, 0.3, 0.8, 1.9, True),
        ],
    }
    full_png = tmp_path / "full_sweep.png"
    sg.plot_window_sweep(sweep_full, full_png)
    assert full_png.exists() and full_png.stat().st_size > 1000

    # Bench-only via CLI --in-dir (no validation_summary.json present)
    sweep_only_dir = tmp_path / "sweep_only"
    sweep_only_dir.mkdir()
    sweep_bench = {
        "precision": {"fppow": 5},
        "windows": [
            _entry(8, 2.0, 540.0, 310.0, 45.0, False),
            _entry(12, 32.0, 210.0, 180.0, 20.0, False),
            _entry(16, 512.0, 84.2, 84.0, 16.9, False),
            _entry(20, 8192.0, 18.5, 22.0, 14.0, False),
            _entry(24, 131072.0, 3.2, 4.8, 6.5, False),
            _entry(28, 2097152.0, 0.3, 0.8, 1.9, False),
        ],
    }
    (sweep_only_dir / "window_sweep.json").write_text(json.dumps(sweep_bench), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["squale80_graph.py", "--in-dir", str(sweep_only_dir)])
    assert sg.main() == 0
    out_png = sweep_only_dir / "fig_window_sweep.png"
    assert out_png.exists() and out_png.stat().st_size > 1000

    # Opt-in 8-window sweep including 30q (8 GB) and 32q (32 GB)
    sweep_8 = {
        "precision": {"fppow": 5},
        "windows": list(sweep_full["windows"]) + [
            _entry(30, 8388608.0, 0.08, 0.25, 0.55, True),
            _entry(32, 33554432.0, 0.02, 0.06, 0.14, True),
        ],
    }
    ultra_png = tmp_path / "full_sweep_8w.png"
    sg.plot_window_sweep(sweep_8, ultra_png)
    assert ultra_png.exists() and ultra_png.stat().st_size > 1000


def test_bench_excludes_zero_gpu_shot_hybrid(monkeypatch):
    monkeypatch.setattr(
        sq,
        "detect_opencl_gpus",
        lambda: [{"index": 0, "name": "FakeGPU", "vram_gb": 40.0, "max_workers": 16}],
    )
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    monkeypatch.setattr(sq, "_host_ram_gb", lambda: 128.0)

    def _fake_sim(mode, n_shots, **kwargs):
        wg = int(kwargs.get("gpu_workers", 0))
        wc = int(kwargs.get("cpu_workers", 0))
        if wg == 0:
            wall = 4.38
            stats = {
                "wall_s": wall,
                "init_s": 3.07,
                "steady_s": 1.31,
                "steady_shots_per_s": 12.2,
                "wall_shots_per_s": n_shots / wall,
                "gpu_shots": 0,
                "cpu_shots": n_shots,
            }
        elif wc > 0:
            wall = 4.66
            stats = {
                "wall_s": wall,
                "init_s": 3.71,
                "steady_s": 0.95,
                "steady_shots_per_s": 16.9,
                "wall_shots_per_s": n_shots / wall,
                "gpu_shots": 0,
                "cpu_shots": n_shots,
            }
        else:
            wall = 9.35
            stats = {
                "wall_s": wall,
                "init_s": 6.63,
                "steady_s": 2.72,
                "steady_shots_per_s": 5.9,
                "wall_shots_per_s": n_shots / wall,
                "gpu_shots": n_shots,
                "cpu_shots": 0,
            }
        return None, None, wall, stats

    monkeypatch.setattr(sq, "_simulate_batch_with_stats", _fake_sim)
    res = sq.run_compute_benchmark(n_shots=16, is_gpu=True, window_qubits=24)
    assert res["best"]["gpu_workers"] == 0
    assert res["best"]["name"].startswith("all_cpu_")

