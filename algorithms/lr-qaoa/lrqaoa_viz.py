"""Diagnostic visualization dashboard for LR-QAOA on PyQrack & PyQrackIsing.

Produces the four dark-mode, ASCII-only publication figures specified in
Phase 5 of LR-QAOA_Benchmark_Implementation_Plan.pdf:
  1. fig1_1d_nl_depth_scaling.png   -- 1D-Chain 100Q & NL 156Q HE (+ 120Q SQ)
  2. fig2_fc15_sdrp_calibration.png -- FC 15Q Exact vs SDRP vs QPU baselines
  3. fig3_fc_width_scaling.png      -- FC Width Scaling (5Q-93Q) log r_eff vs N_q
  4. fig4_wall_clock_reality.png    -- Log-log runtime (s) vs r_eff
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lrqaoa_io import deduplicate_telemetry_rows

DARK_BG = "#0f1117"
PANEL_BG = "#161b26"
GRID_COLOR = "#2a3242"
TEXT_COLOR = "#e6edf3"
MUTED_COLOR = "#9aa4b2"

COLORS = {
    "exact": "#38bdf8",
    "lightcone": "#22d3ee",
    "lightcone_0.75": "#06b6d4",
    "ace": "#a78bfa",
    "ace_0.75": "#f59e0b",
    "sdrp_0.0": "#38bdf8",
    "sdrp_0.05": "#34d399",
    "sdrp_0.1": "#fbbf24",
    "sdrp_0.2": "#fb923c",
    "sdrp_0.3": "#f87171",
    "ising": "#4ade80",
    "ising_cpu": "#86efac",
    "ibm_pittsburgh": "#60a5fa",
    "ibm_boston": "#818cf8",
    "ibm_miami": "#c084fc",
    "qasm": "#facc15",
    "h1": "#f472b6",
    "h2": "#ec4899",
    "helios": "#fb7185",
    "ionq_forte": "#2dd4bf",
    "ionq_fe": "#14b8a6",
    "ionq_aria": "#5eead4",
}


def _apply_dark_style(fig: plt.Figure, axes: Sequence[plt.Axes]) -> None:
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7)


def _save_fig(fig: plt.Figure, out_path: Path | str) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return dest


def _rows_for(
    rows: Sequence[Mapping[str, Any]],
    topology: str,
    nq: int | None = None,
    backend: str | None = None,
    nl_key: str | None = None,
) -> list[Mapping[str, Any]]:
    out = []
    for r in rows:
        if r.get("status") not in (None, "ok"):
            continue
        if r.get("topology") != topology:
            continue
        if nq is not None and int(r.get("nq", -1)) != int(nq):
            continue
        if backend is not None and r.get("backend") != backend:
            continue
        if nl_key is not None and r.get("nl_key") != nl_key:
            continue
        out.append(r)
    out.sort(key=lambda x: (int(x.get("p", 0)), float(x.get("delta") or 0.0), float(x.get("sdrp", 0.0))))
    return out


def _group_by_delta(rows: Sequence[Mapping[str, Any]]) -> dict[float, list[Mapping[str, Any]]]:
    groups: dict[float, list[Mapping[str, Any]]] = {}
    for r in rows:
        d = round(float(r.get("delta") if r.get("delta") is not None else 1.0), 2)
        groups.setdefault(d, []).append(r)
    for grp in groups.values():
        grp.sort(key=lambda x: int(x.get("p", 0)))
    return groups


def plot_1d_nl_depth_scaling(
    telemetry_rows: Sequence[Mapping[str, Any]],
    lightcone_rows: Sequence[Mapping[str, Any]] | None = None,
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
    out_path: Path | str = "fig1_1d_nl_depth_scaling.png",
) -> Path:
    """Figure 1: 1D-Chain 100Q & NL 156Q HE (+ 120Q SQ) r vs. p (deduplicated, dual-delta NL)."""
    tel = deduplicate_telemetry_rows(telemetry_rows)
    lc_rows = deduplicate_telemetry_rows(lightcone_rows) if lightcone_rows else tel
    base = baselines or {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=False)
    _apply_dark_style(fig, [ax1, ax2])

    # Panel A: 1D-Chain 100Q
    lc_1d = _rows_for(lc_rows, "1D", nq=100, backend="lightcone")
    if lc_1d:
        ax1.plot(
            [r["p"] for r in lc_1d],
            [r["r_exact"] for r in lc_1d],
            "-o",
            color=COLORS["lightcone"],
            linewidth=2.0,
            markersize=5,
            label="Exact Light-Cone (PyQrack)",
        )
    ace_1d = _rows_for(tel, "1D", nq=100, backend="ace")
    if ace_1d:
        ax1.plot(
            [r["p"] for r in ace_1d],
            [r["r_shots"] for r in ace_1d],
            "-s",
            color=COLORS["ace"],
            linewidth=1.8,
            markersize=4,
            label="QrackAceBackend (1D patches)",
        )
    for key, label, col in (
        ("ibm_pittsburgh_100_1D", "ibm_pittsburgh (peak r=0.870 @ p=20)", COLORS["ibm_pittsburgh"]),
        ("ibm_boston_100_1D", "ibm_boston (peak r=0.841)", COLORS["ibm_boston"]),
    ):
        if key in base and base[key]:
            c = base[key]
            ax1.plot(c["ps"], c["rs"], "--", color=col, linewidth=1.4, label=label)
    ax1.axhline(0.870, color=COLORS["ibm_pittsburgh"], linestyle=":", alpha=0.5, linewidth=1.0)
    ax1.axhline(0.841, color=COLORS["ibm_boston"], linestyle=":", alpha=0.5, linewidth=1.0)
    ax1.axhline(0.5, color=MUTED_COLOR, linestyle="-.", linewidth=0.9, label="Random mean (~0.50)")
    ax1.set_title("1D-Chain 100Q: r vs. LR-QAOA Depth p")
    ax1.set_xlabel("Depth p")
    ax1.set_ylabel("Approximation Ratio r")
    ax1.set_ylim(0.30, 1.02)
    ax1.legend(loc="lower right", fontsize=8, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # Panel B: NL 156Q HE (+ 120Q SQ), split by delta so 1.0 and 0.75 do not zig-zag
    lc_nl_by_d = _group_by_delta(_rows_for(lc_rows, "NL", nq=156, backend="lightcone"))
    for d_val in sorted(lc_nl_by_d.keys()):
        grp = lc_nl_by_d[d_val]
        col = COLORS["lightcone_0.75"] if abs(d_val - 0.75) < 0.05 else COLORS["lightcone"]
        ls = "-." if abs(d_val - 0.75) < 0.05 else "-"
        ax2.plot(
            [r["p"] for r in grp],
            [r["r_exact"] for r in grp],
            linestyle=ls,
            marker="o",
            color=col,
            linewidth=2.0,
            markersize=5,
            label=f"Exact LC 156Q HE (delta={d_val:.2f})",
        )

    lc_sq_by_d = _group_by_delta(_rows_for(lc_rows, "NL", nq=120, backend="lightcone"))
    for d_val in sorted(lc_sq_by_d.keys()):
        grp = lc_sq_by_d[d_val]
        col = COLORS["ibm_miami"] if abs(d_val - 0.75) < 0.05 else COLORS["sdrp_0.05"]
        ls = "-." if abs(d_val - 0.75) < 0.05 else "-"
        ax2.plot(
            [r["p"] for r in grp],
            [r["r_exact"] for r in grp],
            linestyle=ls,
            marker="D",
            color=col,
            linewidth=1.8,
            markersize=5,
            label=f"Exact LC 120Q SQ (delta={d_val:.2f})",
        )

    ace_nl_by_d = _group_by_delta(_rows_for(tel, "NL", nq=156, backend="ace"))
    for d_val in sorted(ace_nl_by_d.keys()):
        grp = ace_nl_by_d[d_val]
        col = COLORS["ace_0.75"] if abs(d_val - 0.75) < 0.05 else COLORS["ace"]
        ls = "-." if abs(d_val - 0.75) < 0.05 else "-"
        ax2.plot(
            [r["p"] for r in grp],
            [r["r_shots"] for r in grp],
            linestyle=ls,
            marker="s",
            color=col,
            linewidth=1.8,
            markersize=4,
            label=f"ACE 156Q HE (delta={d_val:.2f})",
        )

    ace_sq_by_d = _group_by_delta(_rows_for(tel, "NL", nq=120, backend="ace"))
    for d_val in sorted(ace_sq_by_d.keys()):
        grp = ace_sq_by_d[d_val]
        ax2.plot(
            [r["p"] for r in grp],
            [r["r_shots"] for r in grp],
            "-^",
            color=COLORS["sdrp_0.05"],
            linewidth=1.6,
            markersize=4,
            label=f"ACE 120Q SQ (delta={d_val:.2f})",
        )

    for key, label, col in (
        ("ibm_boston_156_HE", "ibm_boston 156Q HE (delta=0.75, peak=0.835)", COLORS["ibm_boston"]),
        ("ibm_miami_120_SQ", "ibm_miami 120Q SQ (delta=0.75, peak=0.661)", COLORS["ibm_miami"]),
    ):
        if key in base and base[key]:
            c = base[key]
            ax2.plot(c["ps"], c["rs"], "--", color=col, linewidth=1.4, label=label)
    ax2.axhline(0.835, color=COLORS["ibm_boston"], linestyle=":", alpha=0.5, linewidth=1.0)
    ax2.axhline(0.661, color=COLORS["ibm_miami"], linestyle=":", alpha=0.5, linewidth=1.0)
    ax2.axhline(0.5, color=MUTED_COLOR, linestyle="-.", linewidth=0.9, label="Random mean (~0.50)")
    ax2.set_title("Native Layout (156Q HE / 120Q SQ): r vs. p")
    ax2.set_xlabel("Depth p")
    ax2.set_ylabel("Approximation Ratio r")
    ax2.set_ylim(0.30, 1.02)
    ax2.legend(loc="lower right", fontsize=7.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle("Figure 1: Bounded-Degree LR-QAOA Depth Scaling (PyQrack vs. IBM Heron)", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, out_path)


def plot_fc15_sdrp_calibration(
    telemetry_rows: Sequence[Mapping[str, Any]],
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
    out_path: Path | str = "fig2_fc15_sdrp_calibration.png",
) -> Path:
    """Figure 2: FC 15Q Calibration -- exact PyQrack, SDRP family, H1-1E, and IonQ Forte."""
    tel = deduplicate_telemetry_rows(telemetry_rows)
    base = baselines or {}
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    _apply_dark_style(fig, [ax])

    exact_fc = _rows_for(tel, "FC", nq=15, backend="exact")
    if exact_fc:
        ys = [r["r_exact"] if r.get("r_exact") is not None else r["r_shots"] for r in exact_fc]
        ax.plot([r["p"] for r in exact_fc], ys, "-o", color=COLORS["exact"], linewidth=2.2, label="PyQrack Exact E[r] (SDRP=0.0)")

    # Group SDRP sweeps by threshold
    sdrp_groups: dict[float, list[Mapping[str, Any]]] = {}
    for r in tel:
        if r.get("status") not in (None, "ok"):
            continue
        if r.get("topology") == "FC" and int(r.get("nq", -1)) == 15 and r.get("backend") == "sdrp":
            s_val = round(float(r.get("sdrp", 0.0)), 4)
            sdrp_groups.setdefault(s_val, []).append(r)
    for s_val in sorted(sdrp_groups.keys()):
        grp = sorted(sdrp_groups[s_val], key=lambda x: int(x["p"]))
        col = COLORS.get(f"sdrp_{s_val}", "#fbbf24")
        ys = [r["r_exact"] if r.get("r_exact") is not None else r["r_shots"] for r in grp]
        ax.plot([r["p"] for r in grp], ys, "-s", color=col, linewidth=1.6, markersize=4, label=f"PyQrack E[r] SDRP={s_val}")

    for key, label, col in (
        ("qasm_15_FC", "qasm_simulator (upstream)", COLORS["qasm"]),
        ("H1-1E_15_FC", "quantinuum_H1-1E", COLORS["h1"]),
        ("ionq_forte_15_FC", "ionq_forte", COLORS["ionq_forte"]),
    ):
        if key in base and base[key]:
            c = base[key]
            ax.plot(c["ps"], c["rs"], "--", color=col, linewidth=1.5, label=label)

    ax.set_title("Figure 2: FC 15Q Calibration (Exact PyQrack, SDRP Family, Trapped-Ion Baselines)")
    ax.set_xlabel("LR-QAOA Depth p")
    ax.set_ylabel("Approximation Ratio r")
    ax.set_ylim(0.55, 1.02)
    ax.legend(loc="lower right", fontsize=8.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_fc_width_scaling(
    telemetry_rows: Sequence[Mapping[str, Any]],
    ising_rows: Sequence[Mapping[str, Any]] | None = None,
    baselines: Mapping[str, Mapping[str, Any]] | None = None,
    out_path: Path | str = "fig3_fc_width_scaling.png",
) -> Path:
    """Figure 3: FC Width Scaling (5Q-93Q), log-scale r_eff vs. N_q."""
    tel = deduplicate_telemetry_rows(telemetry_rows)
    base = baselines or {}
    i_rows = list(ising_rows or [])
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    _apply_dark_style(fig, [ax])

    def _scatter_best(rows: Sequence[Mapping[str, Any]], backend_match: set[str], label: str, color: str, marker: str) -> None:
        best: dict[int, float] = {}
        for r in rows:
            if r.get("status") not in (None, "ok"):
                continue
            if r.get("topology") != "FC":
                continue
            if r.get("backend") not in backend_match:
                continue
            val = r.get("r_eff_exact") if r.get("r_eff_exact") is not None else r.get("r_eff")
            if val is None or val <= 0:
                continue
            n = int(r["nq"])
            if n not in best or float(val) > best[n]:
                best[n] = float(val)
        if best:
            xs = sorted(best.keys())
            ys = [best[n] for n in xs]
            ax.plot(xs, ys, f"-{marker}", color=color, linewidth=1.8, markersize=6, label=label)

    _scatter_best(tel, {"exact"}, "PyQrack Exact (r_eff_exact)", COLORS["exact"], "o")
    _scatter_best(tel, {"ace", "sdrp"}, "PyQrack ACE / SDRP", COLORS["ace"], "s")
    _scatter_best(i_rows, {"pyqrackising_maxcut_tfim", "pyqrackising_spin_glass_solver"}, "PyQrackIsing (classical ref)", COLORS["ising"], "D")

    hw_series = base.get("fc_width_series", {})
    for name, style_key, marker in (
        ("quantinuum_helios_1", "helios", "^"),
        ("H2-1", "h2", "v"),
        ("ibm_boston", "ibm_boston", "P"),
        ("ionq_forte_enterprise", "ionq_fe", "X"),
    ):
        pts = hw_series.get(name)
        if pts:
            pairs = sorted((int(n), float(v)) for n, v in pts if v is not None and v > 0)
            if pairs:
                ax.plot(
                    [x for x, _ in pairs],
                    [y for _, y in pairs],
                    f"--{marker}",
                    color=COLORS[style_key],
                    linewidth=1.4,
                    markersize=6,
                    label=name,
                )

    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.3)
    ax.set_xlabel("Problem Width N_q (qubits)")
    ax.set_ylabel("Effective Approximation Ratio r_eff (log scale)")
    ax.set_title("Figure 3: Fully Connected Width Scaling (5Q-93Q) -- Gate-Level vs. Classical vs. QPU")
    ax.legend(loc="lower left", fontsize=8.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_wall_clock_reality_check(
    telemetry_rows: Sequence[Mapping[str, Any]],
    ising_rows: Sequence[Mapping[str, Any]] | None = None,
    layer_times: Mapping[str, Any] | None = None,
    out_path: Path | str = "fig4_wall_clock_reality.png",
) -> Path:
    """Figure 4: Wall-Clock Reality Check -- log-log runtime (s) vs. r_eff."""
    tel = deduplicate_telemetry_rows(telemetry_rows)
    i_rows = list(ising_rows or [])
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    _apply_dark_style(fig, [ax])

    def _plot_pts(
        rows: Sequence[Mapping[str, Any]],
        backends: set[str],
        label: str,
        color: str,
        marker: str,
        ms_key: str | None = None,
        gpu_filter: bool | None = None,
    ) -> None:
        xs, ys = [], []
        for r in rows:
            if r.get("status") not in (None, "ok"):
                continue
            if r.get("backend") not in backends:
                continue
            if gpu_filter is not None and bool(r.get("used_gpu", False)) is not gpu_filter:
                continue
            reff = r.get("r_eff_exact") if r.get("r_eff_exact") is not None else r.get("r_eff")
            t_s = (float(r[ms_key]) / 1000.0) if (ms_key and ms_key in r) else r.get("wall_time_s")
            if reff is None or t_s is None or reff <= 0 or t_s <= 0:
                continue
            xs.append(float(t_s))
            ys.append(float(reff))
        if xs:
            ax.scatter(xs, ys, s=48, color=color, marker=marker, alpha=0.85, label=label, edgecolors=DARK_BG, linewidth=0.6)

    _plot_pts(tel, {"exact", "lightcone"}, "PyQrack Exact / Light-Cone", COLORS["exact"], "o")
    _plot_pts(tel, {"ace", "sdrp"}, "PyQrack ACE / SDRP", COLORS["ace"], "s")
    ising_set = {"pyqrackising_maxcut_tfim", "pyqrackising_spin_glass_solver"}
    _plot_pts(i_rows, ising_set, "PyQrackIsing (GPU)", COLORS["ising"], "D", ms_key="wall_time_ms", gpu_filter=True)
    _plot_pts(i_rows, ising_set, "PyQrackIsing (CPU)", COLORS["ising_cpu"], "^", ms_key="wall_time_ms", gpu_filter=False)

    # Hardware wall-clock reference markers from plan Phase 5
    ax.axvline(0.5, color=COLORS["ibm_boston"], linestyle="--", linewidth=1.2, alpha=0.8, label="IBM Heron (~0.5 s / 1k shots)")
    ax.axvline(18000.0, color=COLORS["ionq_aria"], linestyle=":", linewidth=1.3, alpha=0.8, label="Trapped-ion ionq_aria_2 (~18,000 s)")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-Clock Runtime (s, log scale)")
    ax.set_ylabel("Effective Approximation Ratio r_eff (log scale)")
    ax.set_title("Figure 4: Wall-Clock Reality Check (Runtime vs. Effective Ratio r_eff)")
    ax.legend(loc="lower right", fontsize=8.2, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def build_all_figures(
    telemetry_rows: Sequence[Mapping[str, Any]],
    out_dir: Path | str,
    lightcone_rows: Sequence[Mapping[str, Any]] | None = None,
    ising_rows: Sequence[Mapping[str, Any]] | None = None,
    baselines: Mapping[str, Any] | None = None,
    layer_times: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Generate all 4 diagnostic dashboard figures and return ``{name: path}``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {
        "fig1": str(plot_1d_nl_depth_scaling(telemetry_rows, lightcone_rows, baselines, out / "fig1_1d_nl_depth_scaling.png")),
        "fig2": str(plot_fc15_sdrp_calibration(telemetry_rows, baselines, out / "fig2_fc15_sdrp_calibration.png")),
        "fig3": str(plot_fc_width_scaling(telemetry_rows, ising_rows, baselines, out / "fig3_fc_width_scaling.png")),
        "fig4": str(plot_wall_clock_reality_check(telemetry_rows, ising_rows, layer_times, out / "fig4_wall_clock_reality.png")),
    }
