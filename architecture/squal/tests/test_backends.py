"""Phase 3 & 4 tests: exact 24q ring/ladder ground truths, pluggable seam stitchers,
800-qubit 10x10 grid smoke run, and barebone JSON-first CLI verification.
"""

from __future__ import annotations

import json
import numpy as np

from architecture.squal.backends import get_backend
from architecture.squal.cli import main as cli_main
from architecture.squal.metrics import evaluate_all_metrics
from architecture.squal.noise import make_noise_profile
from architecture.squal.topology import grid_2d, ladder_2xN, ring_1d


def test_exact_24q_ring_and_ladder_ground_truth():
    noise = make_noise_profile("noiseless")
    eng = get_backend("exact_24q", fppow=5)

    for graph in (ring_1d(10), ladder_2xN(10)):
        batch = eng.run_shots(graph, noise, n_shots=8, seed=101, track_log_probs=True)
        m = evaluate_all_metrics(batch, graph, noise)
        wit = m["local_hgs_witnesses"]
        assert wit["exact_support_rate"] == 1.0, f"{graph.name} failed exact support"
        assert wit["non_ccz_witness_mean"] == 1.0, f"{graph.name} non-CCZ witness != 1.0"
        assert batch.log_probs is not None and np.all(np.isfinite(batch.log_probs))


def test_seam_stitchers_on_ladder_2x5():
    graph = ladder_2xN(10)
    noise_nl = make_noise_profile("noiseless")

    for bname in ("hard_cut", "mean_field_loom", "ghost_loom", "qrack_bridge"):
        eng = get_backend(bname, fppow=5, bond_dim=4)
        batch = eng.run_shots(graph, noise_nl, n_shots=4, seed=202)
        m = evaluate_all_metrics(batch, graph, noise_nl)
        eb = m["error_budget"]
        assert batch.records.shape == (4, 80)
        assert eb["ms_per_shot_per_block"] > 0.0
        if bname == "ghost_loom":
            assert eb["mean_ghost_drift"] is not None
        if bname == "qrack_bridge":
            assert m["local_hgs_witnesses"]["exact_support_rate"] == 1.0
            assert m["local_hgs_witnesses"]["non_ccz_witness_mean"] == 1.0


def test_grid_2d_10x10_800_qubits_qrack_bridge_and_ghost_loom():
    graph = grid_2d(10, 10)
    noise = make_noise_profile("zero_loss_ft_prep")

    eng_qb = get_backend("qrack_bridge", fppow=5, bond_dim=4)
    batch_qb = eng_qb.run_shots(graph, noise, n_shots=4, seed=303, track_log_probs=True)
    assert batch_qb.records.shape == (4, 800)
    assert batch_qb.discarded_schmidt_weights is not None
    assert float(np.mean(batch_qb.discarded_schmidt_weights)) > 0.0
    assert batch_qb.log_probs is not None and np.all(np.isfinite(batch_qb.log_probs))
    m_qb = evaluate_all_metrics(batch_qb, graph, noise)
    assert m_qb["legacy_nlxeb"]["enabled"] is False
    assert m_qb["error_budget"]["ms_per_shot_per_block"] < 100.0

    eng_gl = get_backend("ghost_loom", fppow=5)
    batch_gl = eng_gl.run_shots(graph, noise, n_shots=2, seed=404)
    assert batch_gl.records.shape == (2, 800)
    assert batch_gl.ghost_drifts is not None


def test_cli_subcommands_smoke(tmp_path):
    p_ab = tmp_path / "ablate.json"
    assert cli_main([
        "ablate", "--topology", "chain_1d", "--blocks", "10,20",
        "--profiles", "noiseless,zero_loss", "--shots", "4", "--workers", "1", "--out", str(p_ab),
    ]) == 0
    assert len(json.loads(p_ab.read_text())["rows"]) == 4

    p_pr = tmp_path / "prec.json"
    assert cli_main([
        "precision-diff", "--topology", "chain_1d", "--blocks", "10",
        "--shots", "4", "--out", str(p_pr),
    ]) == 0
    assert json.loads(p_pr.read_text())["rows"][0]["fp64_underflow_count"] == 0

    p_sc = tmp_path / "seam.json"
    assert cli_main([
        "seam-compare", "--topology", "ladder_2xN", "--blocks", "6",
        "--noise", "noiseless", "--backends", "exact_24q,hard_cut,mean_field_loom,ghost_loom,qrack_bridge",
        "--shots", "4", "--workers", "1", "--out", str(p_sc),
    ]) == 0
    assert len(json.loads(p_sc.read_text())["rows"]) == 5

    p_sw = tmp_path / "sweep.json"
    assert cli_main([
        "sweep", "--topology", "grid_2d", "--shape", "4x4",
        "--backend", "qrack_bridge", "--bond-dim", "4", "--noise", "zero_loss_ft_prep",
        "--shots", "4", "--workers", "1", "--out", str(p_sw),
    ]) == 0
    assert json.loads(p_sw.read_text())["graph"]["num_physical_qubits"] == 128

    p_bn = tmp_path / "bench.json"
    assert cli_main([
        "bench", "--topology", "chain_1d", "--blocks", "10",
        "--window-qubits", "12", "--shots", "8", "--out", str(p_bn),
    ]) == 0
    assert json.loads(p_bn.read_text())["best"]["shots_per_s"] > 0.0
