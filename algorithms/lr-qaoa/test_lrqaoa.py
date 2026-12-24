"""Comprehensive verification suite for algorithms/lr-qaoa/."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lrqaoa_io as io  # noqa: E402
import lrqaoa_ising as qi  # noqa: E402
import lrqaoa_qrack as qr  # noqa: E402
import lrqaoa_viz as viz  # noqa: E402
import worker_lrqaoa as wk  # noqa: E402


def _numpy_exact_lrqaoa_r(
    G,
    max_cut: float,
    p: int,
    delta_gamma: float,
    delta_beta: float | None = None,
    normalize_weights: bool = True,
) -> float:
    """Independent dense complex128 NumPy statevector reference (nq <= 14)."""
    n = G.number_of_nodes()
    psi = np.ones(1 << n, dtype=np.complex128) / math.sqrt(1 << n)
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
    u, v, w = io.graph_edge_arrays(G)
    diff = (bits[:, u] ^ bits[:, v]).astype(np.float64)
    cuts = (diff * w[None, :]).sum(axis=1)
    max_w = float(np.max(np.abs(w))) if (normalize_weights and w.size) else 1.0
    z_sum = (((1.0 - 2.0 * diff) * w[None, :]).sum(axis=1)) / max_w
    betas, gammas = io.linear_ramp_schedule(p, delta_gamma, delta_beta)
    for b, g in zip(betas, gammas):
        psi *= np.exp(-1j * g * z_sum)
        c, s = math.cos(b), 1j * math.sin(b)
        for q in range(n):
            stride = 1 << q
            pr = psi.reshape(-1, 2, stride)
            p0 = pr[:, 0, :].copy()
            p1 = pr[:, 1, :].copy()
            pr[:, 0, :] = c * p0 + s * p1
            pr[:, 1, :] = s * p0 + c * p1
    probs = np.abs(psi) ** 2
    return float((probs * cuts).sum() / max_cut)


def _has_upstream_dataset() -> bool:
    return (io.resolve_dataset_dir() / "Data").is_dir()


# --------------------------------------------------------------------------- 1. Unit & Math Checks
def test_vectorized_wmc_and_random_baseline():
    G, opt, mc = io.make_1d_chain_graph(8, seed=7)
    c_str = io.evaluate_cuts_bitstrings([opt], G)[0]
    assert math.isclose(c_str, mc, rel_tol=1e-9, abs_tol=1e-9)

    emp = io.empirical_random_baseline(G, mc, shots=1000, n_subsets=100, seed=1)
    assert abs(emp["mean"] - emp["analytical"]["mean"]) < 0.01
    assert emp["sigma_rel_err"] < 0.25  # 100 subsets have ~7% SE on std estimate
    assert math.isclose(
        io.compute_r_eff(1.0, emp["threshold_3sigma"]),
        1.0,
        abs_tol=1e-12,
    )
    assert io.compute_r_eff(emp["threshold_3sigma"], emp["threshold_3sigma"]) == 0.0


def test_ramp_schedule_and_paper_deltas():
    betas, gammas = io.linear_ramp_schedule(4, 1.0)
    assert np.allclose(gammas, [0.25, 0.50, 0.75, 1.00])
    assert np.allclose(betas, [1.00, 0.75, 0.50, 0.25])
    assert io.default_paper_delta("1D", 100) == 1.0
    assert io.default_paper_delta("NL", 156) == 1.0
    assert io.default_paper_delta("FC", 15) == 0.63
    assert io.default_paper_delta("FC", 20) == 0.3
    assert io.default_paper_delta("FC", 35) == 0.3
    assert io.default_paper_delta("FC", 56) == 0.2
    assert io.default_paper_delta("FC", 93) == 0.2


def test_main_kernel_hygiene():
    # Ensure lrqaoa_io and lrqaoa_ising do not import pyqrack
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import lrqaoa_io, lrqaoa_ising, lrqaoa_qrack; "
        "assert 'pyqrack' not in sys.modules; "
        "assert 'pyqrackising' not in sys.modules"
    ) % str(HERE)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------------- 2. Gate Sign Parity & Exact Ref
def test_exact_qrack_matches_numpy_statevector_and_negative_control():
    G1, _, mc1 = io.make_1d_chain_graph(5, seed=11)
    for p_val in (3, 7):
        ref = _numpy_exact_lrqaoa_r(G1, mc1, p=p_val, delta_gamma=1.0, normalize_weights=True)
        res = qr.run_exact_qrack(
            G1, mc1, p=p_val, delta_gamma=1.0, shots=500, is_opencl=False, normalize_weights=True
        )
        assert res["status"] == "ok"
        assert abs(res["r_exact"] - ref) < 1e-5
        assert res["r_exact"] > 0.7
        assert res["neg_control_r_eff"] <= 0.0

    # Wrong relative sign (+gamma, +beta) must invert r below 0.5
    inv = qr.run_exact_qrack(
        G1, mc1, p=3, delta_gamma=1.0, delta_beta=-1.0, shots=0, compute_shots=False, is_opencl=False, normalize_weights=True
    )
    assert inv["r_exact"] < 0.5

    # Weighted 6Q FC parity check
    Gfc, _, mcfc = io.make_fc_graph(6, seed=19)
    ref_fc = _numpy_exact_lrqaoa_r(Gfc, mcfc, p=4, delta_gamma=0.63, normalize_weights=True)
    res_fc = qr.run_exact_qrack(
        Gfc, mcfc, p=4, delta_gamma=0.63, shots=0, compute_shots=False, is_opencl=False, normalize_weights=True
    )
    assert abs(res_fc["r_exact"] - ref_fc) < 1e-5


# --------------------------------------------------------------------------- 3. Verification Gate 1 (Upstream)
@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_gate1_5q_1d_against_qasm_simulator():
    G5, _, mc5 = io.load_problem_graph("1D", nq=5)
    q5 = io.load_qpu_curve("qasm_simulator", "5_1D.npy")
    q_map = dict(zip(q5["ps"], q5["rs"]))
    for p_val in (3, 5, 10, 20, 50):
        ref = _numpy_exact_lrqaoa_r(G5, mc5, p=p_val, delta_gamma=1.0, normalize_weights=True)
        res = qr.run_exact_qrack(
            G5, mc5, p=p_val, delta_gamma=1.0, shots=0, compute_shots=False, is_opencl=False, normalize_weights=True
        )
        assert abs(res["r_exact"] - ref) < 1e-5
        # Finite-shot (1000 shots) qasm_simulator agrees closely with exact E[r]
        if p_val in q_map:
            assert abs(res["r_exact"] - q_map[p_val]) < 0.03


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_gate1_15q_fc_against_qasm_simulator():
    G15, _, mc15 = io.load_problem_graph("FC", nq=15)
    q15 = io.load_qpu_curve("qasm_simulator", "15_FC.npy")
    q_map = dict(zip(q15["ps"], q15["rs"]))
    res = qr.run_exact_qrack(
        G15, mc15, p=3, delta_gamma=0.63, shots=0, compute_shots=False, is_opencl=False, normalize_weights=True
    )
    assert res["status"] == "ok"
    assert res["r_exact"] > 0.75
    assert abs(res["r_exact"] - q_map[3]) < 0.03


# --------------------------------------------------------------------------- 4. Verification Gate 2 (Light-Cone)
def test_light_cone_exact_parity_with_full_simulator():
    # 1D-10 at p=3
    G10, _, mc10 = io.make_1d_chain_graph(10, seed=5)
    full = qr.run_exact_qrack(G10, mc10, p=3, delta_gamma=1.0, shots=0, compute_shots=False, is_opencl=False, normalize_weights=True)
    lc_pruned = qr.run_light_cone_qrack(G10, mc10, p=3, delta_gamma=1.0, is_opencl=False, normalize_weights=True, prune_outer_boundary=True)
    lc_unpruned = qr.run_light_cone_qrack(G10, mc10, p=3, delta_gamma=1.0, is_opencl=False, normalize_weights=True, prune_outer_boundary=False)
    assert abs(lc_pruned["r_exact"] - full["r_exact"]) < 1e-5
    assert abs(lc_unpruned["r_exact"] - full["r_exact"]) < 1e-5

    # 3x4 Square lattice at p=2
    Gsq, _, mcsq = io.make_square_lattice_graph(3, 4, unit_weight=False, seed=3)
    full_sq = qr.run_exact_qrack(Gsq, mcsq, p=2, delta_gamma=1.0, shots=0, compute_shots=False, is_opencl=False, normalize_weights=False)
    lc_sq = qr.run_light_cone_qrack(Gsq, mcsq, p=2, delta_gamma=1.0, is_opencl=False, normalize_weights=False)
    assert abs(lc_sq["r_exact"] - full_sq["r_exact"]) < 1e-5


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_light_cone_1d_100q_matches_upstream_tn():
    G100, _, mc100 = io.load_problem_graph("1D", nq=100)
    res_p3 = qr.run_light_cone_qrack(G100, mc100, p=3, delta_gamma=1.0, is_opencl=False, normalize_weights=True)
    res_p4 = qr.run_light_cone_qrack(G100, mc100, p=4, delta_gamma=1.0, is_opencl=False, normalize_weights=True)
    assert res_p3["max_cone_qubits_seen"] == 8
    assert res_p4["max_cone_qubits_seen"] == 10
    # Matches upstream Data/TN/100_1D*.npy (0.784-0.795 at p=3, 0.827-0.831 at p=4)
    assert abs(res_p3["r_exact"] - 0.784) < 0.02
    assert abs(res_p4["r_exact"] - 0.831) < 0.02


# --------------------------------------------------------------------------- 5. 64-bit limit, ACE guard & partitioning
def test_spatial_partitioning_reduces_cuts():
    Gsq, _, _ = io.make_square_lattice_graph(8, 8, unit_weight=True)
    rng = np.random.default_rng(123)
    perm_rand = {n: int(p) for n, p in zip(Gsq.nodes(), rng.permutation(Gsq.number_of_nodes()))}
    rand_cuts = sum(1 for u, v in Gsq.edges() if (perm_rand[u] // 16) != (perm_rand[v] // 16))
    part = qr.partition_graph_for_ace(Gsq, topology="NL", patch_size=16)
    assert part["cut_edges"] < rand_cuts


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_worker_subprocess_ace_gt64_qubits_no_nan(tmp_path: Path):
    jsonl = tmp_path / "telemetry.jsonl"
    samples_file = tmp_path / "samples_70.json"
    rec = wk.dispatch_worker_point(
        topology="1D",
        nq=70,
        p=5,
        delta=1.0,
        backend="ace",
        shots=64,
        ace_lrc=4,
        ace_lrr=1,
        device=-1,
        out_jsonl=jsonl,
        save_samples_npz=samples_file,
        timeout_s=180.0,
        python_exe=sys.executable,
    )
    assert rec["status"] == "ok", rec
    assert not math.isnan(rec["r_shots"])
    assert rec["r_shots"] > rec["r_rand_3sigma"]
    assert rec["neg_control_r_eff"] <= 0.0
    counts = json.loads(samples_file.read_text(encoding="utf-8"))
    # Confirm zero 64-bit truncation: every sampled bitstring has length 70
    assert all(len(bs) == 70 for bs in counts.keys())
    rows = io.load_jsonl(jsonl)
    assert len(rows) == 1


# --------------------------------------------------------------------------- 6. PyQrackIsing Separation & Execution
@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_pyqrackising_solvers_and_cross_audit():
    G15, _, mc15 = io.load_problem_graph("FC", nq=15)
    r_tfim = qi.run_ising_solver(G15, mc15, solver="maxcut_tfim", quality=2, is_maxcut_gpu=False)
    r_sg = qi.run_ising_solver(G15, mc15, solver="spin_glass_solver", quality=2, is_maxcut_gpu=False)
    assert r_tfim["best_r"] > 0.95
    assert r_sg["best_r"] > 0.95

    G56, _, mc56 = io.load_problem_graph("FC", nq=56)
    G93, _, mc93 = io.load_problem_graph("FC", nq=93)
    row56 = qi.run_ising_solver(G56, mc56, solver="maxcut_tfim", quality=2, is_maxcut_gpu=False, matched_shots=7)
    row56["topology"] = "FC"
    row93 = qi.run_ising_solver(G93, mc93, solver="maxcut_tfim", quality=2, is_maxcut_gpu=False, matched_shots=10)
    row93["topology"] = "FC"
    assert row56["best_r"] > 0.90
    assert row93["best_r"] > 0.90

    audit = qi.optima_cross_audit([row56, row93])
    assert "H2-1_56Q" in audit["qpu_comparisons"]
    assert "Helios-1_93Q" in audit["qpu_comparisons"]


# --------------------------------------------------------------------------- 7. Upstream Schema Validation
@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_upstream_build_site_data_validates_export(tmp_path: Path):
    data_root = tmp_path / "Data"
    data_root.mkdir()
    dataset_root = io.resolve_dataset_dir()
    shutil.copy2(dataset_root / "Data" / "registry.json", data_root / "registry.json")

    G5, opt5, mc5 = io.load_problem_graph("1D", nq=5)
    r5 = qr.run_exact_qrack(G5, mc5, p=5, delta_gamma=1.0, shots=200, is_opencl=False, return_samples=True)
    io.export_upstream_npy(data_root, "exact", 5, "1D", G5, opt5, {1.0: {5: r5["samples"]}}, shots=200)

    G100, opt100, mc100 = io.load_problem_graph("1D", nq=100)
    r100 = qr.run_ace_qrack(G100, mc100, p=3, delta_gamma=1.0, topology="1D", shots=64, long_range_columns=4, long_range_rows=1, is_opencl=False, return_samples=True)
    io.export_upstream_npy(data_root, "ace", 100, "1D", G100, opt100, {1.0: {3: r100["samples"]}}, shots=64)

    out_json = tmp_path / "site_results.json"
    proc = subprocess.run(
        [sys.executable, str(dataset_root / "scripts" / "build_site_data.py"), "--data-dir", str(data_root), "--out", str(out_json)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    ids = {r["id"] for r in payload["runs"]}
    assert "pyqrack_exact/5_1D" in ids
    assert "pyqrack_ace/100_1D" in ids
    for r in payload["runs"]:
        assert r["best"]["r"] > 0.5
        assert r["r_eff"] is not None
        assert r["passes"] is True


# --------------------------------------------------------------------------- 8. Launcher, Notebook & Figures
def test_launcher_notebook_and_viz(tmp_path: Path):
    audit_json = tmp_path / "env_audit.json"
    proc = subprocess.run(
        [str(HERE / "launch_lrqaoa_jupyter.sh"), "--env-only", "--cpu", "--out-json", str(audit_json)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    audit = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit["pre_import_shell_env"] is True
    assert audit["pyqrack_imported_in_audit"] is False
    assert "QRACK_OCL_DEFAULT_DEVICE" in audit["qrack_env"]

    nb = nbformat.read(HERE / "lr_qaoa_benchmark.ipynb", as_version=4)
    nbformat.validate(nb)
    assert "colab-badge.svg" not in "".join(nb.cells[0].source)

    # Render all 4 figures with representative telemetry rows
    tel = [
        {"topology": "1D", "nq": 100, "p": 3, "backend": "lightcone", "r_exact": 0.783, "r_eff": 0.55, "wall_time_s": 0.25, "status": "ok"},
        {"topology": "1D", "nq": 100, "p": 3, "backend": "ace", "r_shots": 0.72, "r_eff": 0.42, "wall_time_s": 1.1, "status": "ok"},
        {"topology": "NL", "nq": 156, "p": 3, "backend": "lightcone", "r_exact": 0.67, "r_eff": 0.34, "wall_time_s": 2.0, "status": "ok"},
        {"topology": "FC", "nq": 15, "p": 3, "backend": "exact", "r_exact": 0.84, "r_eff": 0.48, "wall_time_s": 0.3, "status": "ok"},
        {"topology": "FC", "nq": 15, "p": 3, "backend": "sdrp", "sdrp": 0.1, "r_exact": 0.82, "r_eff": 0.41, "wall_time_s": 0.2, "status": "ok"},
    ]
    ising = [
        {"topology": "FC", "nq": 56, "backend": "pyqrackising_maxcut_tfim", "r_eff": 0.99, "wall_time_ms": 12.0, "status": "ok"},
        {"topology": "FC", "nq": 93, "backend": "pyqrackising_maxcut_tfim", "r_eff": 0.98, "wall_time_ms": 35.0, "status": "ok"},
    ]
    paths = viz.build_all_figures(tel, tmp_path / "plots", lightcone_rows=tel, ising_rows=ising)
    assert len(paths) == 4
    for p_str in paths.values():
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 10_000


def test_worker_sentinel_parsing_with_stdout_noise(monkeypatch):
    noisy_stdout = (
        "No platforms found. Check OpenCL installation!\n"
        f"native prefix {wk.JSON_SENTINEL}"
        + json.dumps({"status": "ok", "r_exact": 0.827115, "backend": "exact"})
        + "\ntrailing OpenCL warning line\n"
    )
    fake_proc = subprocess.CompletedProcess(
        args=["python"], returncode=0, stdout=noisy_stdout, stderr=""
    )
    monkeypatch.setattr(wk.subprocess, "run", lambda *a, **kw: fake_proc)
    rec = wk.dispatch_worker_point(topology="1D", nq=5, p=3, backend="exact")
    assert rec["status"] == "ok"
    assert math.isclose(rec["r_exact"], 0.827115, abs_tol=1e-9)

    # Error fallback includes both stderr and stdout tails
    fail_proc = subprocess.CompletedProcess(
        args=["python"],
        returncode=1,
        stdout="some stdout clue",
        stderr="OSError: libclblast.so.1: cannot open shared object file",
    )
    monkeypatch.setattr(wk.subprocess, "run", lambda *a, **kw: fail_proc)
    err_rec = wk.dispatch_worker_point(topology="1D", nq=5, p=3, backend="exact")
    assert err_rec["status"] == "error"
    assert "libclblast.so.1" in err_rec["error"]
    assert "some stdout clue" in err_rec["error"]


def test_plan_resource_profile_and_ace_geometry_guard():
    # Mock 12-core A100 40G profile -> 11 workers, gpu_ultra, max_patch_qb=20
    a100 = {
        "cpu_logical_cores": 12,
        "ram_total_mb": 85477.0,
        "ram_available_mb": 81000.0,
        "has_gpu": True,
        "vram_total_mb": 40960.0,
        "gpus": [{"name": "NVIDIA A100-SXM4-40GB", "vram_total_mb": 40960.0, "vram_free_mb": 40400.0}],
    }
    p_a100 = qr.plan_resource_profile(hw=a100, quick_demo=False)
    assert p_a100["tier"] == "gpu_ultra"
    assert p_a100["recommended_workers"] == 11
    assert p_a100["recommended_gpu_workers"] == 5
    assert p_a100["max_patch_qb"] == 20
    assert p_a100["ace_lrc_nl"] == 12

    # Mock 12-core L4 24G profile -> 11 workers, gpu_high
    l4 = {
        "cpu_logical_cores": 12,
        "ram_total_mb": 54229.0,
        "ram_available_mb": 52000.0,
        "has_gpu": True,
        "vram_total_mb": 23034.0,
        "gpus": [{"name": "NVIDIA L4", "vram_total_mb": 23034.0, "vram_free_mb": 22500.0}],
    }
    p_l4 = qr.plan_resource_profile(hw=l4, quick_demo=False)
    assert p_l4["tier"] == "gpu_high"
    assert p_l4["recommended_workers"] == 11
    assert p_l4["recommended_gpu_workers"] == 4

    # Mock CPU-only 4-core host -> cpu_mid, max_patch_qb=16
    cpu_hw = {
        "cpu_logical_cores": 4,
        "ram_total_mb": 16384.0,
        "ram_available_mb": 12000.0,
        "has_gpu": False,
        "vram_total_mb": None,
        "gpus": [],
    }
    p_cpu = qr.plan_resource_profile(hw=cpu_hw, quick_demo=False)
    assert p_cpu["tier"] == "cpu_mid"
    assert p_cpu["use_gpu"] is False
    assert p_cpu["recommended_workers"] == 3
    assert p_cpu["recommended_gpu_workers"] == 0
    assert p_cpu["max_patch_qb"] == 16

    # Verify 156Q (4,4) 2D request is clamped well below 36Q explosion
    g_2d = qr.plan_ace_geometry(nq=156, topology="NL", lrc=4, lrr=4, ace_layout="2d", max_patch_qb=20)
    assert g_2d["clamped"] is True
    assert g_2d["est_max_patch_qb"] <= 20

    # Verify NL "auto" aligns to 1d_partitioned
    g_auto = qr.plan_ace_geometry(nq=156, topology="NL", lrc=10, lrr=4, ace_layout="auto", max_patch_qb=20)
    assert g_auto["is_1d_chain"] is True
    assert g_auto["ace_layout"] == "1d_partitioned"
    assert g_auto["est_max_patch_qb"] == 12


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_parallel_run_sweep_156q_nl_ace(tmp_path: Path):
    jsonl = tmp_path / "sweep_156.jsonl"
    cfgs = [
        dict(
            topology="NL", nl_key="Heron-r2", p=p_val, delta=1.0, backend="ace",
            shots=32, ace_lrc=10, ace_lrr=1, ace_layout="1d_partitioned",
            ace_max_patch_qb=16, device=-1,
        )
        for p_val in (3, 5)
    ]
    stats = wk.run_sweep_with_stats(
        cfgs,
        out_jsonl=jsonl,
        timeout_s=60.0,
        workers=2,
        use_gpu=False,
        progress=True,
        progress_label="test-156Q",
    )
    rows = stats["rows"]
    assert len(rows) == 2
    assert stats["workers_used"] == 2
    assert stats["batch_wall_s"] < 30.0
    assert [r["p"] for r in rows] == [3, 5]  # deterministic original order
    for rec in rows:
        assert rec["status"] == "ok", rec
        assert rec["ace_is_1d_chain"] is True
        assert rec["ace_max_patch_qb"] <= 14
        assert rec["r_shots"] > 0.60
    persisted = io.load_jsonl(jsonl)
    assert len(persisted) == 2


def test_r_eff_exact_vs_shots_and_dedup():
    G5, _, mc5 = io.make_1d_chain_graph(5, seed=3)
    res = qr.run_exact_qrack(G5, mc5, p=3, delta_gamma=1.0, shots=200, is_opencl=False)
    assert "r_eff_exact" in res and "r_eff_shots" in res
    assert res["r_eff"] == res["r_eff_exact"]
    assert res["r_eff_shots"] is not None

    rows = [
        {"topology": "1D", "nq": 5, "nl_key": None, "p": 3, "delta": 1.0, "backend": "exact", "sdrp": 0.0, "status": "ok", "r_exact": 0.80},
        {"topology": "1D", "nq": 5, "nl_key": None, "p": 3, "delta": 1.0, "backend": "exact", "sdrp": 0.0, "status": "error", "r_exact": None},
        {"topology": "1D", "nq": 5, "nl_key": None, "p": 3, "delta": 1.0, "backend": "exact", "sdrp": 0.0, "status": "ok", "r_exact": 0.827},
        {"topology": "1D", "nq": 5, "nl_key": None, "p": 3, "delta": 1.0, "backend": "exact", "sdrp": 0.0, "status": "timeout", "r_exact": None},
    ]
    dedup = io.deduplicate_telemetry_rows(rows)
    assert len(dedup) == 1
    assert dedup[0]["status"] == "ok"
    assert math.isclose(dedup[0]["r_exact"], 0.827, abs_tol=1e-9)


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_heavy_hex_region_grow_partition_below_25pct():
    G_he, _, _ = io.load_problem_graph("NL", nl_key="Heron-r2")
    part = qr.partition_graph_for_ace(G_he, topology="NL", patch_size=13)
    assert part["cut_fraction"] < 0.25, part


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_light_cone_cpu_gpu_router_and_table2_bulk():
    G12, _, mc12 = io.make_1d_chain_graph(12, seed=7)
    res = qr.run_light_cone_qrack(
        G12, mc12, p=3, delta_gamma=1.0, is_opencl=True, normalize_weights=True, gpu_threshold_qb=20
    )
    assert res["status"] == "ok"
    assert res["gpu_threshold_qb"] == 20
    assert res["cpu_cones"] == res["unique_cones"]
    assert res["gpu_cones"] == 0
    assert res["r_eff_exact"] == res["r_eff"]
    assert res["r_eff_shots"] is None

    # Verify A100 40G profile caps exact HE light-cone at p=4 (avoids 256 GiB p=5 OOM)
    a100 = {
        "cpu_logical_cores": 12,
        "ram_total_mb": 85477.0,
        "ram_available_mb": 81000.0,
        "has_gpu": True,
        "vram_total_mb": 40960.0,
        "gpus": [{"name": "NVIDIA A100-SXM4-40GB", "vram_total_mb": 40960.0, "vram_free_mb": 40400.0}],
    }
    prof = qr.plan_resource_profile(hw=a100, quick_demo=False)
    assert prof["lc_he_max_p"] == 4
    assert prof["max_exact_lc_qubits"] <= 28

    bulk = qr.verify_table2_bulk_lightcone(n_draws=12, seed=42, is_opencl=False)
    assert abs(bulk["mean_r"] - 0.7668) < 0.035, bulk


def test_opencl_gpu_fallback_and_unknown_vram_profile(monkeypatch, tmp_path: Path):
    # Unknown-VRAM OpenCL GPU profile must stay positive & usable
    ocl_hw = {
        "cpu_logical_cores": 8,
        "ram_total_mb": 32768.0,
        "ram_available_mb": 24000.0,
        "has_gpu": True,
        "vram_total_mb": None,
        "gpus": [{"vendor": "opencl", "name": "rusticl", "vram_total_mb": None, "vram_used_mb": 0.0}],
    }
    prof = qr.plan_resource_profile(hw=ocl_hw, quick_demo=False)
    assert prof["use_gpu"] is True
    assert prof["effective_budget_mb"] > 0
    assert prof["recommended_workers"] >= 1
    assert prof["qrack_max_paging_qb"] >= 16

    # probe_hardware_resources fallback when nvidia-smi/AMD sysfs are absent
    real_check_output = qr.subprocess.check_output
    real_isdir = qr.os.path.isdir
    real_which = qr.shutil.which

    def fake_check_output(*args, **kwargs):
        raise FileNotFoundError("no nvidia-smi")

    def fake_isdir(p):
        if str(p) == "/sys/class/drm":
            return False
        return real_isdir(p)

    def fake_which(name):
        if name == "clinfo":
            return None
        return real_which(name)

    monkeypatch.setattr(qr.subprocess, "check_output", fake_check_output)
    monkeypatch.setattr(qr.os.path, "isdir", fake_isdir)
    monkeypatch.setattr(qr.shutil, "which", fake_which)

    monkeypatch.setenv("RUSTICL_ENABLE", "radeonsi")
    monkeypatch.delenv("QRACK_OCL_DEFAULT_DEVICE", raising=False)
    hw_rusticl = qr.probe_hardware_resources()
    assert hw_rusticl["has_gpu"] is True
    assert hw_rusticl["gpus"][0]["vendor"] == "opencl"
    assert "RUSTICL_ENABLE" in hw_rusticl["gpus"][0]["name"]

    monkeypatch.delenv("RUSTICL_ENABLE", raising=False)
    monkeypatch.setenv("QRACK_OCL_DEFAULT_DEVICE", "0")
    hw_dev0 = qr.probe_hardware_resources()
    assert hw_dev0["has_gpu"] is True
    assert "QRACK_OCL_DEFAULT_DEVICE=0" in hw_dev0["gpus"][0]["name"]


def test_notebook_preflight_patches_and_120q_sq_overlay(tmp_path: Path):
    nb = nbformat.read(HERE / "lr_qaoa_benchmark.ipynb", as_version=4)
    nbformat.validate(nb)

    md0 = "".join(nb.cells[0].source)
    assert "colab-badge.svg" not in md0

    c0 = "".join(nb.cells[1].source)
    assert "TELEMETRY_PARQUET" in c0
    assert "for _log_p in (TELEMETRY_JSONL, TELEMETRY_PARQUET, ISING_JSONL):" in c0
    assert "clinfo" in c0
    assert "RUSTICL_ENABLE" in c0
    assert "QRACK_OCL_DEFAULT_DEVICE" in c0
    assert "if AUTO_SCALE:" in c0
    assert "sys.modules.pop(_mod, None)" in c0

    c4 = "".join(nb.cells[5].source)
    assert "wk.run_sweep(" in c4
    assert "dispatch_worker_point" not in c4

    c6 = "".join(nb.cells[7].source)
    assert '_bulk_env["QRACK_OCL_DEFAULT_DEVICE"] = "-1"' in c6
    assert 'ln.strip().startswith("{")' in c6

    c7 = "".join(nb.cells[8].source)
    assert "p != 3" in c7
    assert "nighthawk-r1" in c7

    c8 = "".join(nb.cells[9].source)
    assert "wk.run_sweep_with_stats(" in c8
    assert "ACE_LRC_1D" in c8
    assert "ACE_MAX_PATCH_QB" in c8
    assert "ace_lrc=4" not in c8
    assert "ace_shots =" in c8

    c10 = "".join(nb.cells[11].source)
    assert "s_val == 0.0 and p_val in _gate1_fc_done" in c10

    c11 = "".join(nb.cells[12].source)
    assert "importlib.reload(qi)" in c11
    assert "run_ising_benchmark_suite_with_stats" in c11
    assert "workers=(1 if QUICK_DEMO else PLANNED_WORKERS)" in c11
    assert "mem_budget_mb=EFFECTIVE_BUDGET_MB" in c11

    c14 = "".join(nb.cells[15].source)
    assert "importlib.reload(viz)" in c14
    assert "TELEMETRY_PARQUET" in c14
    assert "deduplicate_telemetry_rows" in c14

    # Ensure Figure 1 renders cleanly with 120Q SQ exact light-cone rows
    lc_rows = [
        {"topology": "1D", "nq": 100, "p": 3, "delta": 1.0, "backend": "lightcone", "r_exact": 0.783, "status": "ok"},
        {"topology": "NL", "nq": 156, "p": 3, "delta": 0.75, "backend": "lightcone", "r_exact": 0.71, "status": "ok"},
        {"topology": "NL", "nq": 120, "nl_key": "nighthawk-r1", "p": 1, "delta": 1.0, "backend": "lightcone", "r_exact": 0.42, "status": "ok"},
        {"topology": "NL", "nq": 120, "nl_key": "nighthawk-r1", "p": 2, "delta": 0.75, "backend": "lightcone", "r_exact": 0.58, "status": "ok"},
    ]
    out_fig1 = viz.plot_1d_nl_depth_scaling(telemetry_rows=lc_rows, lightcone_rows=lc_rows, out_path=tmp_path / "fig1.png")
    assert out_fig1.exists() and out_fig1.stat().st_size > 10_000


@pytest.mark.skipif(not _has_upstream_dataset(), reason="Upstream dataset not cloned")
def test_parallel_ising_benchmark_suite_spawn_and_order(tmp_path: Path):
    out_jsonl = tmp_path / "ising_parallel.jsonl"
    stats = qi.run_ising_benchmark_suite_with_stats(
        fc_sizes=[15, 35],
        chain_sizes=[],
        nl_keys=[],
        solvers=("maxcut_tfim", "spin_glass_solver"),
        qualities=(2,),
        is_maxcut_gpu=False,
        out_jsonl=out_jsonl,
        warmup=True,
        workers=2,
        progress=True,
        progress_label="test-Ising",
    )
    rows = stats["rows"]
    assert stats["workers_used"] == 2
    assert len(rows) == 4
    assert [(r["nq"], r["solver"]) for r in rows] == [
        (15, "maxcut_tfim"),
        (15, "spin_glass_solver"),
        (35, "maxcut_tfim"),
        (35, "spin_glass_solver"),
    ]
    for r in rows:
        assert r["status"] == "ok"
        assert r["best_r"] > 0.85
    assert len(io.load_jsonl(out_jsonl)) == 4
    chk = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import lrqaoa_ising; assert 'pyqrack' not in sys.modules"],
        capture_output=True, text=True, check=False,
    )
    assert chk.returncode == 0, chk.stderr


def test_ising_dtype_time_limit_and_heartbeat_signatures():
    import inspect

    G, _opt, mc = io.make_1d_chain_graph(12, seed=5)
    mat = qi._graph_to_adjacency_matrix(G)
    expected_dtype = qi._pyqrackising_dtype()
    assert mat.dtype == expected_dtype
    assert mat.dtype == np.float32
    assert mat.flags["C_CONTIGUOUS"] is True

    res = qi.run_ising_solver(G, mc, solver="maxcut_tfim", quality=2, is_maxcut_gpu=False, time_limit_s=5.0)
    assert res["status"] == "ok"
    assert res["best_r"] > 0.85

    sig_ising = inspect.signature(qi.run_ising_benchmark_suite_with_stats).parameters
    assert "time_limit_s" in sig_ising
    assert "heartbeat_s" in sig_ising

    sig_wk = inspect.signature(wk.run_sweep_with_stats).parameters
    assert "heartbeat_s" in sig_wk


def test_worker_auto_cpu_routing_and_dual_delta_labels():
    assert wk.resolve_worker_device({"backend": "exact", "nq": 15, "device": 0}) == -1
    assert wk.resolve_worker_device({"backend": "sdrp", "nq": 15, "device": 0}) == -1
    assert wk.resolve_worker_device({"backend": "exact", "nq": 22, "device": 0}) == 0
    assert (
        wk.resolve_worker_device(
            {"backend": "ace", "topology": "1D", "nq": 100, "ace_lrc": 10, "ace_lrr": 1, "ace_layout": "1d_partitioned", "device": 0}
        )
        == -1
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "ace", "topology": "NL", "nl_key": "Heron-r2", "ace_lrc": 12, "ace_lrr": 1, "ace_layout": "1d_partitioned", "device": 0}
        )
        == -1
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "ace", "topology": "NL", "nl_key": "Heron-r2", "ace_lrc": 16, "ace_lrr": 1, "ace_layout": "1d_partitioned", "device": 0}
        )
        == 0
    )
    assert wk.resolve_worker_device({"backend": "lightcone", "topology": "NL", "device": 0}) == 0
    assert (
        wk.resolve_worker_device(
            {"backend": "lightcone", "topology": "1D", "nq": 100, "p": 8, "lc_gpu_threshold_qb": 20, "device": 0}
        )
        == -1
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "lightcone", "topology": "1D", "nq": 100, "p": 9, "lc_gpu_threshold_qb": 20, "device": 0}
        )
        == 0
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "lightcone", "topology": "NL", "nl_key": "Heron-r2", "p": 3, "lc_gpu_threshold_qb": 20, "device": 0}
        )
        == -1
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "lightcone", "topology": "NL", "nl_key": "Heron-r2", "p": 4, "lc_gpu_threshold_qb": 20, "device": 0}
        )
        == 0
    )
    assert (
        wk.resolve_worker_device(
            {"backend": "lightcone", "topology": "NL", "nl_key": "nighthawk-r1", "p": 2, "lc_gpu_threshold_qb": 20, "device": 0}
        )
        == -1
    )

    import inspect

    assert inspect.signature(wk.run_sweep_with_stats).parameters["max_gpu_in_flight"].default == 0

    lbl = wk._format_task_label({"backend": "ace", "topology": "NL", "nl_key": "Heron-r2", "p": 5, "delta": 0.75})
    assert "d=0.75" in lbl
    assert "Heron-r2" in lbl
    lbl_sdrp = wk._format_task_label({"backend": "sdrp", "topology": "FC", "nq": 15, "p": 5, "delta": 0.63, "sdrp": 0.1})
    assert "d=0.63" in lbl_sdrp
    assert "sdrp=0.10" in lbl_sdrp



