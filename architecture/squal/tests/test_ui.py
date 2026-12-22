"""Tests for squal_colab.ipynb, squal_ui.py dashboards, SqualWorkbench, and max_patch_blocks."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib._pylab_helpers import Gcf  # noqa: E402
import pytest  # noqa: E402

from architecture.squal.backends import get_backend, route_backend_and_device  # noqa: E402
from architecture.squal.metrics import evaluate_all_metrics  # noqa: E402
from architecture.squal.noise import make_noise_profile  # noqa: E402
from architecture.squal.runner import run_batch_parallel  # noqa: E402
from architecture.squal.squal_ui import (  # noqa: E402
    PRESETS,
    SqualWorkbench,
    format_report_summary,
    render_ablation_dashboard,
    render_precision_diff_dashboard,
    render_run_dashboard,
    render_seam_compare_dashboard,
    render_topology_and_patching_figure,
)
from architecture.squal.topology import chain_1d, grid_2d, ladder_2xN, ring_1d  # noqa: E402

HERE = Path(__file__).resolve().parent.parent


def test_core_package_excludes_ui_and_plotting_on_import():
    code = (
        "import sys; import architecture.squal; "
        "from architecture.squal import code_832, noise, topology, precision, decoders, metrics, backends, runner, cli; "
        "bad = [m for m in sys.modules if m == 'pyqrack' or m.startswith('pyqrack.') "
        "or m == 'matplotlib' or m.startswith('matplotlib.') "
        "or m == 'ipywidgets' or m.startswith('ipywidgets.')]; "
        "assert not bad, f'Unexpected eager imports: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


def test_notebook_json_and_code_cells_compile():
    nb_path = HERE / "squal_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 4
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        compile(src, f"squal_colab.ipynb#cell{idx}", "exec")


def test_max_patch_blocks_routes_and_executes():
    graph = ladder_2xN(6)
    noise = make_noise_profile("zero_loss")
    for mpb in (1, 2):
        route = route_backend_and_device(graph, "hard_cut", max_patch_blocks=mpb, is_gpu=True)
        assert route["window_qubits"] == 8 * mpb
        assert route["effective_is_gpu"] is False
        eng = get_backend("hard_cut", max_patch_blocks=mpb)
        assert eng.max_patch_blocks == mpb
        batch = run_batch_parallel(graph, "hard_cut", noise, 4, max_patch_blocks=mpb, workers=1, seed=11)
        assert batch.metadata["max_patch_blocks"] == mpb
        assert batch.records.shape == (4, 48)

    r_gl = route_backend_and_device(graph, "ghost_loom", max_patch_blocks=1, is_gpu=True)
    assert r_gl["window_qubits"] == 12


def test_topology_and_dashboard_renderers(tmp_path):
    figs = [
        ("topo_chain", render_topology_and_patching_figure(chain_1d(10), "exact_12q")),
        ("topo_ring", render_topology_and_patching_figure(ring_1d(10), "exact_24q", is_gpu=True)),
        ("topo_ladder", render_topology_and_patching_figure(ladder_2xN(10), "ghost_loom", max_patch_blocks=2)),
        ("topo_grid10", render_topology_and_patching_figure(grid_2d(10, 10), "qrack_bridge", bond_dim=4)),
    ]

    # Single-run 6-panel dashboard
    g = chain_1d(10)
    n = make_noise_profile("zero_loss")
    batch = run_batch_parallel(g, "exact_12q", n, 8, workers=1, seed=7, track_log_probs=True)
    m = evaluate_all_metrics(batch, g, n)
    figs.append(("run_dash", render_run_dashboard(batch, g, n, m)))

    # Synthetic seam-compare, ablation, precision-diff dashboards
    seam_rep = {
        "graph": ladder_2xN(6).to_dict(),
        "bond_dim": 4,
        "shots": 8,
        "rows": [
            {"noise": "noiseless", "backend": "exact_24q", "metrics": m},
            {"noise": "noiseless", "backend": "hard_cut", "metrics": m},
            {"noise": "zero_loss", "backend": "qrack_bridge", "metrics": m},
        ],
    }
    figs.append(("seam_dash", render_seam_compare_dashboard(seam_rep)))

    abl_rep = {
        "topology": "chain_1d",
        "fppow": 5,
        "shots": 8,
        "rows": [
            {"blocks": 10, "physical_qubits": 80, "logical_qubits": 30, "profile": "full_sqale80", "metrics": m},
            {"blocks": 20, "physical_qubits": 160, "logical_qubits": 60, "profile": "full_sqale80", "metrics": m},
            {"blocks": 10, "physical_qubits": 80, "logical_qubits": 30, "profile": "zero_loss", "metrics": m},
            {"blocks": 20, "physical_qubits": 160, "logical_qubits": 60, "profile": "zero_loss", "metrics": m},
        ],
    }
    figs.append(("abl_dash", render_ablation_dashboard(abl_rep)))

    prec_rep = {
        "topology": "chain_1d",
        "noise_profile": "zero_loss",
        "seed": 42,
        "deterministic_amplitude_audit": {
            "state_overlap": 0.99999985,
            "max_amplitude_phase_drift_rad": 2.15e-7,
            "max_prob_abs_diff": 2.71e-9,
        },
        "rows": [
            {"blocks": 10, "mean_log_prob_fp64": -45.7, "min_log_prob_fp64": -52.6, "fp32_underflow_fraction": 0.0, "fp64_underflow_count": 0, "fp32_wall_s": 0.6, "fp64_wall_s": 0.4},
            {"blocks": 40, "mean_log_prob_fp64": -187.0, "min_log_prob_fp64": -198.0, "fp32_underflow_fraction": 1.0, "fp64_underflow_count": 0, "fp32_wall_s": 2.5, "fp64_wall_s": 1.7},
        ],
    }
    figs.append(("prec_dash", render_precision_diff_dashboard(prec_rep)))

    for label, fig in figs:
        out_png = tmp_path / f"{label}.png"
        fig.savefig(out_png, dpi=100)
        plt.close(fig)
        assert out_png.exists() and out_png.stat().st_size > 5000, f"Figure {label} too small or missing"


def test_squal_workbench_presets_run_and_export(tmp_path):
    pytest.importorskip("ipywidgets")
    wb = SqualWorkbench()
    assert len(PRESETS) == 5
    for name in PRESETS:
        wb.apply_preset(name, refresh=False)
        cfg = wb.get_config()
        assert cfg["graph"]["num_blocks"] >= 2

    wb.apply_preset("Sqale-80 Baseline (1D 10-blk, 12q)", refresh=False)
    wb.w_shots.value = 6
    wb.w_workers.value = 1
    report, fig = wb.run_current(display_output=False)
    assert report["mode"] == "single_run"
    assert report["graph"]["num_physical_qubits"] == 80
    assert fig is not None

    saved = wb.export_outputs(str(tmp_path / "export"))
    for key in ("topology_png", "results_png", "results_json"):
        assert key in saved and Path(saved[key]).exists() and Path(saved[key]).stat().st_size > 100
    plt.close("all")


def test_topology_renderer_emits_no_matplotlib_warnings(caplog):
    cases = [
        (chain_1d(10), "exact_12q"),
        (ring_1d(10), "exact_24q"),
        (ladder_2xN(10), "ghost_loom"),
        (grid_2d(10, 10), "qrack_bridge"),
    ]
    with caplog.at_level(logging.WARNING, logger="matplotlib"):
        for graph, backend in cases:
            fig = render_topology_and_patching_figure(graph, backend)
            fig.canvas.draw()
            plt.close(fig)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not warnings, f"Unexpected matplotlib warnings: {warnings}"


def test_workbench_closes_figures_to_prevent_duplicate_display(tmp_path):
    pytest.importorskip("ipywidgets")
    plt.close("all")
    wb = SqualWorkbench()
    wb.w_shots.value = 4
    wb.w_workers.value = 1

    wb.refresh_topology_view()
    assert len(Gcf.get_all_fig_managers()) == 0

    report, fig = wb.run_current(display_output=False)
    assert report["mode"] == "single_run"
    assert fig is not None
    assert len(Gcf.get_all_fig_managers()) == 0

    saved = wb.export_outputs(str(tmp_path / "closed_export"))
    for key in ("topology_png", "results_png", "results_json"):
        assert key in saved and Path(saved[key]).exists() and Path(saved[key]).stat().st_size > 100


def test_format_report_summary_single_and_seam_compare():
    g = chain_1d(6)
    noise = make_noise_profile("zero_loss")
    batch = run_batch_parallel(g, "exact_12q", noise, 4, workers=1, seed=5)
    metrics = evaluate_all_metrics(batch, g, noise)

    single_report = {
        "mode": "single_run",
        "graph": g.to_dict(),
        "metadata": batch.metadata,
        "metrics": metrics,
    }
    txt_single = format_report_summary(single_report)
    assert "[single_run]" in txt_single
    assert "exact_12q" in txt_single
    assert "shots/s" in txt_single
    assert "log10(Y)=" in txt_single

    seam_report = {
        "mode": "seam_compare",
        "graph": ladder_2xN(6).to_dict(),
        "bond_dim": 4,
        "shots": 4,
        "rows": [
            {"noise": "noiseless", "backend": "exact_24q", "metrics": metrics},
            {"noise": "zero_loss", "backend": "qrack_bridge", "metrics": metrics},
        ],
    }
    txt_seam = format_report_summary(seam_report)
    assert "[seam_compare]" in txt_seam
    assert "exact_24q" in txt_seam
    assert "qrack_bridge" in txt_seam


def test_colab_bootstrap_installs_qrack_runtime_libs_lazily():
    import ast

    nb = json.loads((HERE / "squal_colab.ipynb").read_text(encoding="utf-8"))
    cell1_src = "".join(nb["cells"][1]["source"])
    for token in ("libclblast1", "ocl-icd-libopencl1", "libopenblas0", "nvidia.icd"):
        assert token in cell1_src, f"Cell 1 missing expected Qrack runtime token: {token}"

    # Verify Cell 1 never imports pyqrack directly into the notebook kernel (probes must run in subprocesses).
    tree = ast.parse(cell1_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "pyqrack" and not alias.name.startswith("pyqrack.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "pyqrack" and not node.module.startswith("pyqrack.")


