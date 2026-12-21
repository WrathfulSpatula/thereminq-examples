#!/usr/bin/env python3
"""squale80_graph.py: Publication-grade plotting suite for the Sqale 80-qubit PyQrack digital twin.

Reads JSON outputs from ``squale80_qrack.py`` (``validation_summary.json``, ``deconvolve.json``,
``ft_prep.json``, ``delayed_erasure.json``, ``scaling.json``) and renders:
  * fig_hgs_4panel.png   : Fig. 4 reproduction (fidelity-throughput, 6LQ marginal, prep, correlations)
  * fig_qubo_energy.png  : Fig. 7 reproduction (Mortgage-Pooling QUBO energy & feasible payoff lobes)
  * fig_tesseract.png    : Fig. 9 reproduction ([[16,6,4]] Tesseract policies & 6LQ reconstruction)
  * fig_extensions.png   : Phase 7 summary (deconvolution, FT-prep, delayed erasure, O(B) scaling)
  * fig_window_sweep.png : Sliding-window comparison across W = 12, 16, 24q (throughput, memory, physics)
  * squale80_poster.png  : One-page overview poster with validation scorecard table
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

TEAL = "#2a8c99"
NAVY = "#1d3557"
PURPLE = "#6f4e9c"
ORANGE = "#d97724"
BLUE = "#2b6cb0"
SLATE = "#4a5568"
LIGHT_BG = "#f8fafc"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _format_sv_size(sv_kb: float) -> str:
    """Format a binary KiB statevector size cleanly as KB, MB, or GB."""
    kb = float(sv_kb)
    if kb >= 1024.0 * 1024.0:
        val, unit = kb / (1024.0 * 1024.0), "GB"
    elif kb >= 1024.0:
        val, unit = kb / 1024.0, "MB"
    else:
        val, unit = kb, "KB"
    if abs(val - round(val)) < 1e-6:
        return f"{int(round(val))} {unit}"
    return f"{val:.1f} {unit}"


def _precision_short_label(pinfo: Optional[Dict[str, Any]]) -> str:
    """Return compact precision label (fp16/fp32/fp64/fppow=N) from precision metadata."""
    if not pinfo:
        return "fp32"
    fp = pinfo.get("fppow")
    if fp is not None:
        fp_int = int(fp)
        return {4: "fp16", 5: "fp32", 6: "fp64"}.get(fp_int, f"fppow={fp_int}")
    prec = str(pinfo.get("precision", "")).strip()
    if prec:
        return prec.split()[0]
    return "fp32"


def _extract_window_meta(
    payload: Optional[Dict[str, Any]],
    *,
    fallback_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, float, str]:
    """Resolve (window_qubits, statevector_kb, precision_short) from JSON payloads."""
    pinfo = (payload or {}).get("precision") or (fallback_payload or {}).get("precision") or {}
    rows = (payload or {}).get("rows") or []
    first_row = rows[0] if rows else {}

    w_raw = (
        (payload or {}).get("window_qubits")
        or first_row.get("window_qubits")
        or pinfo.get("window_qubits")
        or (fallback_payload or {}).get("window_qubits")
        or ((fallback_payload or {}).get("precision") or {}).get("window_qubits")
    )
    w_q = int(w_raw) if w_raw is not None else 16

    amp_bytes = int(pinfo["amp_bytes"]) if pinfo.get("amp_bytes") is not None else None
    if first_row.get("statevector_kb") is not None:
        sv_kb = float(first_row["statevector_kb"])
    elif pinfo.get("window_kb") is not None:
        sv_kb = float(pinfo["window_kb"])
    elif amp_bytes is not None:
        sv_kb = ((1 << w_q) * amp_bytes) / 1024.0
    elif pinfo.get("window_16q_kb") is not None and w_q == 16:
        sv_kb = float(pinfo["window_16q_kb"])
    else:
        sv_kb = ((1 << w_q) * 8) / 1024.0

    prec_short = _precision_short_label(pinfo)
    return w_q, sv_kb, prec_short


def _kde_1d(samples: np.ndarray, weights: Optional[np.ndarray], grid: np.ndarray, bw: float) -> np.ndarray:
    """Reflected Gaussian KDE matching Fig. 7 style (bandwidth 9 energy units)."""
    if len(samples) == 0:
        return np.zeros_like(grid)
    w = np.ones_like(samples, dtype=np.float64) / len(samples) if weights is None else weights / np.sum(weights)
    e_min = float(np.min(samples))
    diff1 = (grid[:, None] - samples[None, :]) / bw
    diff2 = (grid[:, None] - (2.0 * e_min - samples[None, :])) / bw
    dens = (np.exp(-0.5 * diff1 * diff1) + np.exp(-0.5 * diff2 * diff2)) @ w
    dens /= bw * np.sqrt(2.0 * np.pi)
    return dens


def plot_hgs_4panel(summary: Dict[str, Any], out_path: Path) -> None:
    hgs = summary["hgs"]
    sp = summary["stateprep"]

    fig = plt.figure(figsize=(13.5, 7.2), dpi=180, facecolor="white")
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28)

    # (a) Fidelity-throughput tradeoff
    ax = fig.add_subplot(gs[0, 0])
    sweep = hgs["sweep"]
    xs = [row["accepted"] for row in sweep]
    ys = [row["nlxeb"] * 100.0 for row in sweep]
    lo = [row["robbins_95"][0] * 100.0 for row in sweep]
    hi = [row["robbins_95"][1] * 100.0 for row in sweep]
    hits = [row["supported"] for row in sweep]

    ax.fill_between(xs, lo, hi, color=TEAL, alpha=0.18, label="Robbins 95% CI")
    ax.plot(xs, ys, "-o", color=TEAL, lw=2.0, markersize=4.5, mfc="white", mew=1.5, label="NL-XEB (%)")
    ax.set_xlabel("Accepted shots")
    ax.set_ylabel("NL-XEB (%)", color=NAVY)
    ax.set_title("a  Fidelity–throughput tradeoff (r = 0..10)", loc="left", fontweight="bold", fontsize=11)
    ax.grid(True, alpha=0.25)
    y_top = max(35.0, min(105.0, max(hi) * 1.1 if hi else 35.0))
    ax.set_ylim(0, y_top)

    ax2 = ax.twinx()
    ax2.plot(xs, hits, ":", color=NAVY, lw=1.8, label="Support hits")
    ax2.set_ylabel("Support hits", color=NAVY)
    if xs:
        ax.annotate("Strict\n(r=0)", xy=(xs[0], ys[0]), xytext=(xs[0] + max(1, xs[-1] * 0.08), min(y_top * 0.85, ys[0] + 4)),
                    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8), fontsize=8)
        ax.annotate("Recovered\n(r=10)", xy=(xs[-1], ys[-1]), xytext=(max(0, xs[-1] * 0.65), min(y_top * 0.55, ys[-1] + 6)),
                    arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.8), fontsize=8)

    # (b) Example 6LQ marginal distribution (blocks 3 & 4 -> index 1)
    sub_gs = gs[0, 1].subgridspec(2, 1, hspace=0.16)
    pair_list = hgs["pair_marginals"]
    pair_idx = 1 if len(pair_list) > 1 else 0
    pm = pair_list[pair_idx]
    ideal = np.array(pm["ideal"])
    idx64 = np.arange(64)

    for row_i, (label, color) in enumerate((("strict", "#cbd5e1"), ("recovered", TEAL))):
        axb = fig.add_subplot(sub_gs[row_i, 0])
        meas = np.array(pm[label]["hist"])
        axb.bar(idx64, meas, width=0.85, color=color, edgecolor="none", alpha=0.88)
        axb.bar(idx64, ideal, width=0.85, facecolor="none", edgecolor="#111827", linewidth=0.7)
        axb.set_xlim(-0.8, 63.8)
        axb.set_ylim(0, max(0.06, float(max(ideal.max(), meas.max())) * 1.25))
        axb.set_ylabel(f"{label.capitalize()} p̂", fontsize=8.5)
        axb.text(0.98, 0.82, f"NL-XEB = {pm[label]['nlxeb']*100:.1f}%", transform=axb.transAxes,
                 ha="right", fontsize=8.5, fontweight="bold", color=NAVY)
        if row_i == 0:
            axb.set_title(f"b  6LQ marginal distribution (blocks {pm['pair'][0]} & {pm['pair'][1]})",
                          loc="left", fontweight="bold", fontsize=11)
            axb.set_xticklabels([])
        else:
            axb.set_xlabel("Logical bitstring index (0..63)", fontsize=9)
            axb.set_xticks([0, 15, 31, 47, 63])
        axb.set_yticks([])

    # (c) State preparation logical outcomes (blocks 1..10)
    axc = fig.add_subplot(gs[1, 0])
    labels_3 = ["+++", "++-", "+-+", "+--", "-++", "-+-", "--+", "---"]
    pbd = np.array(sp["per_block_distribution"])  # [B, 8]
    n_b = pbd.shape[0]
    w_bar = 0.72 / n_b
    for st in range(8):
        col = TEAL if st == 0 else PURPLE
        for b in range(n_b):
            axc.bar(st - 0.36 + (b + 0.5) * w_bar, pbd[b, st], width=w_bar * 0.92, color=col, alpha=0.82)
    axc.set_xticks(range(8))
    axc.set_xticklabels(labels_3, fontsize=9)
    axc.set_ylim(0, 1.05)
    axc.set_ylabel("Probability")
    axc.set_xlabel("Prepared logical state")
    axc.set_title("c  State preparation (strict postselection, blocks 1–10)", loc="left", fontweight="bold", fontsize=11)
    axc.grid(axis="y", alpha=0.25)
    axc.annotate(f"Target\n{sp['target_ppp']*100:.1f}%", xy=(0.15, sp["target_ppp"]),
                 xytext=(1.0, 0.76), arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.9), fontsize=8.5)
    axc.annotate(f"Dominant error\n{sp['error_mpp']*100:.1f}%", xy=(4.0, sp["error_mpp"] + 0.01),
                 xytext=(4.0, 0.25), ha="center", arrowprops=dict(arrowstyle="-", color=SLATE, lw=0.9), fontsize=8.5)

    # (d) Stabilizer-failure correlations
    axd = fig.add_subplot(gs[1, 1])
    corr = np.array(hgs["correlations"]["corr_matrix"], dtype=np.float64)
    n_blk = corr.shape[0]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    masked_corr = np.ma.masked_where(mask, corr * 100.0)
    cmap = plt.cm.PuBuGn.copy()
    cmap.set_bad(color="white")
    im = axd.imshow(masked_corr, vmin=-6.0, vmax=6.0, cmap=cmap, origin="upper")
    # Highlight nearest-neighbor cells (i, i-1)
    for i in range(1, n_blk):
        rect = plt.Rectangle((i - 1.5, i - 0.5), 1, 1, fill=False, edgecolor="#334155", linewidth=0.9)
        axd.add_patch(rect)
    axd.set_xticks(range(0, n_blk, 2))
    axd.set_xticklabels([str(i + 1) for i in range(0, n_blk, 2)])
    axd.set_yticks(range(0, n_blk, 2))
    axd.set_yticklabels([str(i + 1) for i in range(0, n_blk, 2)])
    axd.set_xlabel("Block")
    axd.set_title("d  Stabilizer-failure correlations (all-80 alive)", loc="left", fontweight="bold", fontsize=11)
    cbar = fig.colorbar(im, ax=axd, fraction=0.045, pad=0.03)
    cbar.set_label("Correlation (%)", fontsize=8.5)

    # Inset: mean correlation vs separation
    sep_stats = hgs["correlations"]["mean_corr_by_sep"]
    if sep_stats:
        ins = axd.inset_axes([0.58, 0.59, 0.39, 0.36])
        ins.set_facecolor("white")
        seps = sorted(int(k) for k in sep_stats.keys())[:7]
        means = [sep_stats[str(s)]["mean"] * 100.0 for s in seps]
        elo = [means[i] - sep_stats[str(seps[i])]["ci_95"][0] * 100.0 for i in range(len(seps))]
        ehi = [sep_stats[str(seps[i])]["ci_95"][1] * 100.0 - means[i] for i in range(len(seps))]
        ins.axhline(0.0, color=SLATE, ls="--", lw=0.7)
        ins.errorbar(seps, means, yerr=[elo, ehi], fmt="-o", color=NAVY, markersize=3, lw=1.2, capsize=1.5)
        ins.set_xlabel("Separation", fontsize=7.5)
        ins.set_ylabel("⟨ρ⟩ (%)", fontsize=7.5)
        ins.tick_params(labelsize=7)
        ins.set_xticks([1, 4, 7])
        ins.spines["top"].set_visible(False)
        ins.spines["right"].set_visible(False)

    fig.suptitle("Sqale 80-Qubit PyQrack Digital Twin — HGS & State-Prep Benchmarks (arXiv:2612.14493v1)",
                 fontsize=13, fontweight="bold", color=NAVY, y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_qubo_energy(summary: Dict[str, Any], out_path: Path) -> None:
    qubo = summary["qubo"]
    ideal_d = summary.get("qubo_ideal_dist")
    if ideal_d is None:
        import sys as _sys

        _here = str(Path(__file__).resolve().parent)
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        import squale80_qrack as _sq

        ideal_d = _sq.mp_ideal_summary()

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180, facecolor="white")
    all_e_min = -115.0
    grid = np.linspace(all_e_min, 65.0, 240)
    bw = 9.0

    cols = []
    if ideal_d:
        ea = np.array(ideal_d["energies_all"], dtype=np.float64)
        pa = np.array(ideal_d["probs_all"], dtype=np.float64)
        ef = np.array(ideal_d["energies_feas"], dtype=np.float64)
        pf = np.array(ideal_d["probs_feas"], dtype=np.float64)
        feas_pct = summary.get("qubo_ideal", {}).get("feasible_mass", ideal_d.get("feasible_mass", 0.0)) * 100.0
        cols.append(("theory\nideal circuit", PURPLE, "-", ea, pa, ef, pf, feas_pct, True))
    for key, title, color in (
        ("strict", "strict\npostselection", BLUE),
        ("recovered", "loss\ncorrected", ORANGE),
    ):
        d = qubo[key]
        ea = np.array(d.get("energies_all", []), dtype=np.float64)
        ef = np.array(d.get("energies_feas", []), dtype=np.float64)
        cols.append((title, color, "--", ea, None, ef, None, d["feasible_fraction"] * 100.0, False))

    max_width = 0.38
    for idx, (label, color, ls, ea, pa, ef, pf, share, is_theory) in enumerate(cols):
        cx = float(idx)
        ax.axvline(cx, color="#cbd5e1", lw=1.0, zorder=1)
        if len(ea) > 0:
            da = _kde_1d(ea, pa, grid, bw)
            scale = max_width / max(1e-9, float(da.max()))
            ax.fill_betweenx(grid, cx - da * scale, cx, color=color, alpha=0.18, zorder=2)
            ax.plot(cx - da * scale, grid, color=color, ls=ls, lw=1.9, zorder=3)
            if is_theory and len(ef) > 0:
                df = _kde_1d(ef, pf, grid, bw) * (float(np.sum(pf)) / max(1e-9, float(np.sum(pa))))
                df_sc = min(max_width, float(df.max()) * scale * 2.5) / max(1e-9, float(df.max()))
                ax.fill_betweenx(grid, cx, cx + df * df_sc, color=color, alpha=0.28, hatch="///", edgecolor=color, lw=0.0)
                ax.plot(cx + df * df_sc, grid, color=color, ls=ls, lw=1.9)
            elif len(ef) > 0:
                bins = np.arange(-115.0, 70.0, 9.0)
                hist, edges = np.histogram(ef, bins=bins)
                if hist.max() > 0:
                    hw = (hist / hist.max()) * (max_width * 0.72)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    ax.barh(centers, hw, height=8.2, left=cx, color=color, alpha=0.35, hatch="///", edgecolor=color, lw=0.5)
        ax.text(cx, 69.0, f"{share:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=12, color=color)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=10.5)
    ax.set_ylim(-118.0, 78.0)
    ax.set_xlim(-0.55, len(cols) - 0.45)
    ax.set_ylabel("Mortgage-pooling QUBO energy E", fontsize=11)
    ax.set_title("Mortgage-Pooling QUBO Energy Distributions (constraint-satisfying share above column)",
                 fontweight="bold", color=NAVY, pad=16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(axis="y", alpha=0.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_tesseract(summary: Dict[str, Any], out_path: Path) -> None:
    tess = summary["stateprep"].get("tesseract")
    if not tess:
        return
    fig = plt.figure(figsize=(11.5, 4.8), dpi=180, facecolor="white")
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.1, 1.0], wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    pols = ["L0Z0", "L3Z0", "L0Z1", "L3Z0+L1Z1"]
    nice = ["Strict\n(L0Z0)", "Loss-only\n(L3Z0)", "Stabilizer-only\n(L0Z1)", "Mixed\n(L3Z0+L1Z1)"]
    xs = [tess["policies"][p]["acceptance_rate"] * 100.0 for p in pols]
    ys = [tess["policies"][p]["Q_X"] * 100.0 for p in pols]
    ax.plot(xs, ys, "--", color="#94a3b8", lw=1.2, zorder=1)
    for x, y, lbl, p in zip(xs, ys, nice, pols):
        ax.scatter([x], [y], s=95, color=TEAL if "Mixed" in lbl else BLUE, edgecolor="white", lw=1.5, zorder=3)
        kx = tess["policies"][p]["K_X"]
        off_y = -6.0 if p == "L0Z0" else (3.0 if p == "L3Z0+L1Z1" else -5.5)
        ax.annotate(f"{lbl}\nK_X={kx}", xy=(x, y), xytext=(x + 1.2, max(62.0, min(102.0, y + off_y))),
                    fontsize=8, color=NAVY)
    ax.set_xlabel("Acceptance rate (%)")
    ax.set_ylabel("Shots matching X target Q_X (%)")
    ax.set_xlim(-2, max(55.0, max(xs) * 1.15))
    ax.set_ylim(60, 105)
    ax.grid(True, alpha=0.25)
    ax.set_title("a  [[16,6,4]] Tesseract recovery tradeoff", loc="left", fontweight="bold", fontsize=11)

    ax2 = fig.add_subplot(gs[0, 1])
    hist = np.array(tess["pair0_mixed_6lq_hist"], dtype=np.float64).reshape(8, 8) * 100.0
    im = ax2.imshow(hist, cmap="PuBuGn", origin="lower", aspect="auto")
    trip = ["+++", "++-", "+-+", "+--", "-++", "-+-", "--+", "---"]
    ax2.set_xticks(range(8))
    ax2.set_xticklabels(trip, fontsize=7.5, rotation=35)
    ax2.set_yticks(range(8))
    ax2.set_yticklabels(trip, fontsize=7.5)
    ax2.set_xlabel("Odd qubits (1, 3, 5) — ideal |000⟩ (uniform X)")
    ax2.set_ylabel("Even qubits (0, 2, 4) — ideal |+++⟩")
    ax2.set_title("b  6LQ marginal (pair 1–2, Mixed Recovery)", loc="left", fontweight="bold", fontsize=11)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Probability (%)", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_extensions(
    deconvolve: Optional[Dict[str, Any]],
    ft_prep: Optional[Dict[str, Any]],
    delayed: Optional[Dict[str, Any]],
    scaling: Optional[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0), dpi=180, facecolor="white")
    fig.subplots_adjust(hspace=0.38, wspace=0.28)

    # (a) Correlation deconvolution
    ax = axes[0, 0]
    if deconvolve:
        keys = ["neither", "seam_only", "thermal_only", "both_calibrated"]
        keys = [k for k in keys if k in deconvolve]
        labels = [k.replace("_", "\n") for k in keys]
        rhos = [deconvolve[k]["rho_d1"] * 100.0 for k in keys]
        ratios = [
            0.0 if deconvolve[k]["joint_to_indep_ratio"] is None else float(deconvolve[k]["joint_to_indep_ratio"])
            for k in keys
        ]
        x = np.arange(len(keys))
        bars = ax.bar(x, rhos, color=[SLATE, BLUE, ORANGE, TEAL][:len(keys)], alpha=0.88)
        ax.axhline(0, color=SLATE, lw=0.8, ls="--")
        y_min = min(rhos + [0.0])
        y_max = max(rhos + [0.0])
        span = max(1.0, y_max - y_min)
        ax.set_ylim(y_min - 0.18 * span, y_max + 0.22 * span)
        for b, rho, rat in zip(bars, rhos, ratios):
            if rho >= 0:
                ax.text(b.get_x() + b.get_width() / 2, rho + 0.04 * span, f"{rat:.2f}×", ha="center", va="bottom", fontsize=8, color=NAVY)
            else:
                ax.text(b.get_x() + b.get_width() / 2, rho - 0.04 * span, f"{rat:.2f}×", ha="center", va="top", fontsize=8, color=NAVY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Nearest-neighbor ⟨ρ(d=1)⟩ (%)")
        ax.set_title("a  Correlation deconvolution (ratio = joint / indep)", loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No deconvolve.json", ha="center", va="center", transform=ax.transAxes)

    # (b) FT-prep vs non-FT-prep
    ax = axes[0, 1]
    if ft_prep:
        cats = ["State-Prep\n|+++⟩_L", "State-Prep\n|-++⟩_L", "6LQ Pair\nStrict XEB", "6LQ Pair\nRec. XEB"]
        non_ft = [
            ft_prep["non_ft_prep"]["stateprep_target_ppp"] * 100.0,
            ft_prep["non_ft_prep"]["stateprep_error_mpp"] * 100.0,
            ft_prep["non_ft_prep"]["hgs_pair_avg_nlxeb_strict"] * 100.0,
            ft_prep["non_ft_prep"]["hgs_pair_avg_nlxeb_recovered"] * 100.0,
        ]
        ft = [
            ft_prep["ft_ancilla_prep"]["stateprep_target_ppp"] * 100.0,
            ft_prep["ft_ancilla_prep"]["stateprep_error_mpp"] * 100.0,
            ft_prep["ft_ancilla_prep"]["hgs_pair_avg_nlxeb_strict"] * 100.0,
            ft_prep["ft_ancilla_prep"]["hgs_pair_avg_nlxeb_recovered"] * 100.0,
        ]
        x = np.arange(len(cats))
        ax.bar(x - 0.18, non_ft, width=0.34, color=SLATE, alpha=0.82, label="Fig. 2 non-FT")
        ax.bar(x + 0.18, ft, width=0.34, color=TEAL, alpha=0.90, label="Flagged ancilla FT")
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.5)
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 108)
        ax.legend(fontsize=8)
        ax.set_title("b  Fault-tolerant state-prep upgrade", loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No ft_prep.json", ha="center", va="center", transform=ax.transAxes)

    # (c) Delayed-erasure decoding
    ax = axes[1, 0]
    if delayed:
        keys = ["strict", "delayed_mcr_only", "delayed_filter_no_early_prep", "naive_recovered_all", "early_prep_losses_only"]
        keys = [k for k in keys if k in delayed]
        nice = [k.replace("_", "\n") for k in keys]
        vals = [delayed[k]["nlxeb"] * 100.0 for k in keys]
        lo = [max(0.0, vals[i] - delayed[keys[i]]["robbins_95"][0] * 100.0) for i in range(len(keys))]
        hi = [max(0.0, delayed[keys[i]]["robbins_95"][1] * 100.0 - vals[i]) for i in range(len(keys))]
        x = np.arange(len(keys))
        ax.bar(x, vals, color=[NAVY, TEAL, BLUE, ORANGE, PURPLE][:len(keys)], alpha=0.86)
        ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor="#111827", capsize=3, lw=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(nice, fontsize=7.5)
        ax.set_ylabel("NL-XEB (%)")
        ax.set_title("c  Delayed-erasure timestamp decoding", loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No delayed_erasure.json", ha="center", va="center", transform=ax.transAxes)

    # (d) Linear O(B) scaling up to 800 physical qubits
    ax = axes[1, 1]
    if scaling:
        rows = scaling["rows"]
        phys = [r["physical_qubits"] for r in rows]
        ms_noisy = [r["noisy_ms_per_shot"] for r in rows]
        ms_id = [r["noiseless_ms_per_shot"] for r in rows]
        w_q, sv_kb, prec_short = _extract_window_meta(scaling)
        sv_label = _format_sv_size(sv_kb)
        ax.plot(phys, ms_id, "-s", color=BLUE, lw=1.8, label="Noiseless O(B)")
        ax.plot(phys, ms_noisy, "-o", color=TEAL, lw=2.0, label="Noisy O(B)")
        ax.set_xlabel("Physical qubits (8B)")
        ax.set_ylabel("Wall time (ms / shot)")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.text(0.97, 0.08, f"Constant SV = {sv_label}\n({prec_short}, {w_q}q window)", transform=ax.transAxes,
                ha="right", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT_BG, ec="#cbd5e1"))
        ax.set_title("d  Linear scaling beyond hardware limits", loc="left", fontweight="bold", fontsize=10.5)
        ax.grid(True, alpha=0.25)
    else:
        ax.text(0.5, 0.5, "No scaling.json", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle("Sqale 80-Qubit Digital Twin — Phase 7 Research Extensions",
                 fontsize=13, fontweight="bold", color=NAVY, y=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def plot_poster(
    summary: Dict[str, Any],
    scaling: Optional[Dict[str, Any]],
    out_path: Path,
) -> None:
    hgs = summary["hgs"]
    sp = summary["stateprep"]
    qubo = summary["qubo"]
    tess = sp["tesseract"]["policies"]

    fig = plt.figure(figsize=(14.0, 8.2), dpi=180, facecolor="#f8fafc")
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    # Top banner text
    pinfo = summary["precision"]
    w_q, sv_kb, _ = _extract_window_meta(summary)
    sv_label = _format_sv_size(sv_kb)
    fig.suptitle(
        "SQUALE-80  |  Infleqtion Sqale Neutral-Atom Digital Twin on PyQrack (arXiv:2612.14493v1)",
        fontsize=15, fontweight="bold", color=NAVY, y=0.97,
    )
    fig.text(
        0.5, 0.928,
        f"Exact {w_q}-qubit sliding-window engine ({pinfo['precision']}, {sv_label}/worker)  •  "
        f"8-qubit separable QUBO fast path  •  Single unified SqaleNoiseParams",
        ha="center", fontsize=10, color=SLATE,
    )

    # Panel 1: HGS Fidelity-Throughput
    ax1 = fig.add_subplot(gs[0, 0])
    sw = hgs["sweep"]
    xs = [r["accepted"] for r in sw]
    ys = [r["nlxeb"] * 100.0 for r in sw]
    lo = [r["robbins_95"][0] * 100.0 for r in sw]
    hi = [r["robbins_95"][1] * 100.0 for r in sw]
    ax1.fill_between(xs, lo, hi, color=TEAL, alpha=0.2)
    ax1.plot(xs, ys, "-o", color=TEAL, lw=2, ms=4, mfc="white")
    ax1.set_title("HGS Fidelity–Throughput (r=0..10)", fontweight="bold", color=NAVY, fontsize=10.5)
    ax1.set_xlabel("Accepted shots")
    ax1.set_ylabel("NL-XEB (%)")
    ax1.grid(True, alpha=0.25)

    # Panel 2: State-prep logical distribution
    ax2 = fig.add_subplot(gs[0, 1])
    lbls = ["+++", "++-", "+-+", "+--", "-++", "-+-", "--+", "---"]
    vals = [v * 100.0 for v in sp["avg_logical_distribution"]]
    ax2.bar(lbls, vals, color=[TEAL] + [PURPLE] * 7, alpha=0.88)
    ax2.set_title("State-Prep Logical Outcomes", fontweight="bold", color=NAVY, fontsize=10.5)
    ax2.set_ylabel("Probability (%)")
    ax2.grid(axis="y", alpha=0.25)

    # Panel 3: Tesseract recovery
    ax3 = fig.add_subplot(gs[0, 2])
    pols = ["L0Z0", "L3Z0", "L0Z1", "L3Z0+L1Z1"]
    ax3.plot([tess[p]["acceptance_rate"] * 100.0 for p in pols], [tess[p]["Q_X"] * 100.0 for p in pols], "-o", color=BLUE, lw=2, ms=6)
    offsets = {
        "L0Z0": (1.8, 0.2, "left"),
        "L3Z0": (1.8, 0.5, "left"),
        "L0Z1": (1.8, 1.0, "left"),
        "L3Z0+L1Z1": (-1.5, 2.8, "right"),
    }
    for p in pols:
        dx, dy, ha = offsets[p]
        ax3.text(tess[p]["acceptance_rate"] * 100.0 + dx, tess[p]["Q_X"] * 100.0 + dy, p, fontsize=7.5, color=NAVY, ha=ha)
    ax3.set_title("[[16,6,4]] Tesseract Recovery", fontweight="bold", color=NAVY, fontsize=10.5)
    ax3.set_xlabel("Acceptance rate (%)")
    ax3.set_ylabel("Q_X (%)")
    ax3.set_xlim(-2, 56)
    ax3.set_ylim(60, 105)
    ax3.grid(True, alpha=0.25)

    # Bottom-left + center: Validation scorecard table
    axt = fig.add_subplot(gs[1, :2])
    axt.axis("off")
    kx_gain = tess["L3Z0+L1Z1"]["K_X_gain_vs_strict"] or 0.0
    table_rows = [
        ["State-Prep 80-atom survival", f"{sp['correlations']['all_alive_fraction']*100:.1f}%", "23.5(7)%"],
        ["State-Prep |+++⟩_L / |-++⟩_L", f"{sp['target_ppp']*100:.1f}% / {sp['error_mpp']*100:.1f}%", "91.8(9)% / 4.0(5)%"],
        ["State-Prep 1-blk / 10-blk pass", f"{sp['correlations']['single_block_pass_cond_block']*100:.1f}% / {sp['correlations']['joint_pass_all80']*100:.1f}%", "78.8(4)% / 11.1(18)%"],
        ["HGS (Strict r=0) yield / NL-XEB", f"{hgs['strict']['yield']*100:.3f}% / {hgs['strict']['nlxeb']*100:.1f}%", "0.04% / 20.5% [5.8, 44.2]"],
        ["HGS (Rec r=10) gain / NL-XEB", f"{(hgs['support_hit_gain'] or 0):.1f}× / {hgs['recovered']['nlxeb']*100:.1f}%", "12× / 6.8% [4.6, 9.6]"],
        ["HGS 6LQ marginals (S / R)", f"{hgs['pair_avg_nlxeb_strict']*100:.1f}% / {hgs['pair_avg_nlxeb_recovered']*100:.1f}%", "69.3(5)% / 53.7(4)%"],
        ["HGS 10-blk joint vs indep", f"{hgs['correlations']['joint_pass_all80']*100:.2f}% vs {hgs['correlations']['indep_joint_product']*100:.2f}%", "1.17% vs 0.65%"],
        ["Mortgage QUBO yield / NL-XEB", f"{qubo['strict']['yield']*100:.2f}% / {qubo['strict']['nlxeb']*100:.1f}%", "1.15% / 64.3%"],
        ["Mortgage QUBO feas gain / opt%", f"+{(qubo['feasible_gain_fraction'] or 0)*100:.0f}% / {qubo['recovered']['best_payoff_ratio']*100:.1f}%", "+69% / 89.7%"],
        ["Tesseract K_X gain / Q_X", f"{kx_gain:.1f}× / {tess['L0Z0']['Q_X']*100:.0f}%→{tess['L3Z0+L1Z1']['Q_X']*100:.1f}%", "33× / 100%→74.4%"],
    ]
    tbl = axt.table(
        cellText=table_rows,
        colLabels=["Benchmark Metric", "PyQrack Digital Twin", "Sqale Experimental Target"],
        loc="center",
        cellLoc="left",
        colWidths=[0.42, 0.29, 0.29],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1.0, 1.38)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(NAVY)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#edf2f7")
        else:
            cell.set_facecolor("white")
        cell.set_edgecolor("#cbd5e1")
    axt.set_title("Validation Scorecard (Unified Noise Parameters)", fontweight="bold", color=NAVY, fontsize=11, pad=6)

    # Bottom-right: Scaling curve
    ax4 = fig.add_subplot(gs[1, 2])
    if scaling:
        rows = scaling["rows"]
        sc_w, sc_sv_kb, _ = _extract_window_meta(scaling, fallback_payload=summary)
        sc_sv_label = _format_sv_size(sc_sv_kb)
        ax4.plot([r["physical_qubits"] for r in rows], [r["noisy_ms_per_shot"] for r in rows], "-o", color=TEAL, lw=2, label="Noisy")
        ax4.plot([r["physical_qubits"] for r in rows], [r["noiseless_ms_per_shot"] for r in rows], "-s", color=ORANGE, lw=1.6, label="Noiseless")
        ax4.set_xlabel("Physical qubits (8B)")
        ax4.set_ylabel("ms / shot")
        ax4.legend(fontsize=8)
        ax4.set_title(f"O(B) Constant-{sc_sv_label} ({sc_w}q) Scaling", fontweight="bold", color=NAVY, fontsize=10.5)
        ax4.grid(True, alpha=0.25)
    else:
        ax4.text(0.5, 0.5, "Run `scale` subcommand\nfor 80–800q curve", ha="center", va="center", transform=ax4.transAxes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def _sweep_backend_rates(entry: Dict[str, Any]) -> Tuple[float, float, float]:
    """Extract (all_cpu, best_hybrid, best_gpu) steady shots/s for one window entry."""
    if any(k in entry for k in ("all_cpu_shots_per_s", "best_hybrid_shots_per_s", "best_gpu_shots_per_s")):
        return (
            float(entry.get("all_cpu_shots_per_s") or 0.0),
            float(entry.get("best_hybrid_shots_per_s") or 0.0),
            float(entry.get("best_gpu_shots_per_s") or 0.0),
        )
    cands = (entry.get("bench") or {}).get("candidates") or []
    cpu_rates = [float(r["shots_per_s"]) for r in cands if r.get("error") is None and r.get("gpu_workers", 0) == 0]
    hyb_rates = [
        float(r["shots_per_s"])
        for r in cands
        if r.get("error") is None and r.get("gpu_workers", 0) > 0 and r.get("cpu_workers", 0) > 0
    ]
    gpu_rates = [
        float(r["shots_per_s"])
        for r in cands
        if r.get("error") is None and r.get("gpu_workers", 0) > 0 and r.get("cpu_workers", 0) == 0
    ]
    return (
        max(cpu_rates) if cpu_rates else 0.0,
        max(hyb_rates) if hyb_rates else 0.0,
        max(gpu_rates) if gpu_rates else 0.0,
    )


def plot_window_sweep(sweep: Dict[str, Any], out_path: Path) -> None:
    """Plot 3-panel comparison across swept sliding-window widths (e.g., 8, 12, 16, 20, 24, 28q)."""
    entries = sorted(sweep.get("windows", []), key=lambda r: int(r["window_qubits"]))
    if not entries:
        return

    wide = len(entries) >= 5
    ultra_wide = len(entries) >= 7
    fig_sz = (18.0, 5.2) if ultra_wide else ((16.5, 5.0) if wide else (15.0, 4.8))
    fig, axes = plt.subplots(1, 3, figsize=fig_sz, dpi=180, facecolor="white")
    fig.subplots_adjust(wspace=0.33, top=0.80, bottom=0.21)

    ws = [int(e["window_qubits"]) for e in entries]
    sv_kbs: List[float] = []
    is_sep: List[bool] = []
    for e, w in zip(entries, ws):
        _, sv_kb, _ = _extract_window_meta(e)
        sv_kbs.append(sv_kb)
        b_mode = e.get("bench_mode") or (e.get("bench") or {}).get("mode")
        is_sep.append(w < 12 or b_mode == "stateprep")
    has_sep = any(is_sep)
    x_labels = [
        f"{w}q{'*' if sep else ''}\n({_format_sv_size(kb)})"
        for w, kb, sep in zip(ws, sv_kbs, is_sep)
    ]
    short_labels = [f"{w}q{'*' if sep else ''}" for w, sep in zip(ws, is_sep)]
    x = np.arange(len(entries))

    # (a) Steady throughput by backend
    ax = axes[0]
    all_cpu = [_sweep_backend_rates(e)[0] for e in entries]
    best_hyb = [_sweep_backend_rates(e)[1] for e in entries]
    best_gpu = [_sweep_backend_rates(e)[2] for e in entries]
    series = [
        (lbl, vals, col)
        for lbl, vals, col in (
            ("All CPU", all_cpu, TEAL),
            ("Best Hybrid", best_hyb, BLUE),
            ("Best GPU", best_gpu, ORANGE),
        )
        if any(v > 0.0 for v in vals)
    ]
    pos_vals = [v for _, vals, _ in series for v in vals if v > 0.0]
    use_log = bool(pos_vals and (max(pos_vals) / min(pos_vals) > 15.0))
    if series:
        bw = min(0.26, 0.72 / len(series))
        offsets = np.linspace(-0.5 * (len(series) - 1) * bw, 0.5 * (len(series) - 1) * bw, len(series))
        val_fs = 5.8 if ultra_wide else (6.5 if wide else 7.0)
        for off, (lbl, vals, col) in zip(offsets, series):
            bars = ax.bar(x + off, vals, width=bw * 0.92, color=col, alpha=0.88, label=lbl)
            for b, v in zip(bars, vals):
                if v > 0.0:
                    yt = v * 1.12 if use_log else v + max(pos_vals) * 0.02
                    ax.text(b.get_x() + b.get_width() / 2, yt, f"{v:.1f}", ha="center", va="bottom", fontsize=val_fs, color=NAVY)
        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(min(pos_vals) * 0.5, max(pos_vals) * 2.2)
        else:
            ax.set_ylim(0, max(pos_vals) * 1.25)
        ax.legend(fontsize=8, loc="upper right")
    else:
        ax.text(0.5, 0.5, "No benchmark data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=7.8 if ultra_wide else (8.5 if wide else 9.0))
    ax.set_ylabel("Steady throughput (shots / s)")
    ax.set_title("a  Throughput by backend", loc="left", fontweight="bold", fontsize=10.5, color=NAVY)
    ax.grid(axis="y", alpha=0.25, which="both")

    # (b) Winning throughput & latency vs window size
    ax = axes[1]
    best_rates = []
    for e, sep in zip(entries, is_sep):
        b = (e.get("bench") or {}).get("best") or {}
        val = e.get("validation") or {}
        rate = float(e.get("best_shots_per_s") or b.get("shots_per_s") or 0.0)
        if rate <= 0.0:
            rate = max(_sweep_backend_rates(e))
        if rate <= 0.0:
            fallback = val.get("stateprep_shots_per_s") if sep else val.get("hgs_shots_per_s")
            rate = float(fallback or 0.0)
        best_rates.append(rate)
    pos_best = [r for r in best_rates if r > 0.0]
    if pos_best:
        lat_ms = [1000.0 / r if r > 0.0 else np.nan for r in best_rates]
        valid_lat = [v for v in lat_ms if np.isfinite(v)]
        use_log_b = bool(max(pos_best) / min(pos_best) > 15.0)
        ax.plot(x, [r if r > 0.0 else np.nan for r in best_rates], "-o", color=TEAL, lw=2.2, ms=6.0, label="Steady shots/s")
        for xi, w, kb, sep, r in zip(x, ws, sv_kbs, is_sep, best_rates):
            if r <= 0.0:
                continue
            suffix = "\nsep." if sep else ("\nQPager" if w > 20 else "")
            tag = _format_sv_size(kb) + suffix
            ax.annotate(tag, xy=(xi, r), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.2 if ultra_wide else (6.8 if wide else 7.5), color=NAVY)
        if use_log_b:
            ax.set_yscale("log")
            ax.set_ylim(min(pos_best) * 0.45, max(pos_best) * 3.0)
        else:
            ax.set_ylim(0, max(pos_best) * 1.32)
        ax.set_ylabel("Winning steady shots / s", color=TEAL)
        ax.tick_params(axis="y", labelcolor=TEAL)

        ax2 = ax.twinx()
        ax2.plot(x, lat_ms, "--s", color=ORANGE, lw=1.8, ms=5.0, label="ms / shot")
        if valid_lat:
            if use_log_b:
                ax2.set_yscale("log")
                ax2.set_ylim(min(valid_lat) * 0.45, max(valid_lat) * 3.0)
            else:
                ax2.set_ylim(0, max(valid_lat) * 1.32)
        ax2.set_ylabel("Latency (ms / shot)", color=ORANGE)
        ax2.tick_params(axis="y", labelcolor=ORANGE)
    else:
        ax.text(0.5, 0.5, "No winning rate data", ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.8 if ultra_wide else (9.0 if wide else 9.5))
    ax.set_xlabel("Sliding-window width")
    ax.set_title("b  Best throughput & latency vs. window", loc="left", fontweight="bold", fontsize=10.5, color=NAVY)
    ax.grid(True, alpha=0.25, which="both")

    # (c) Physics invariance across HGS-validated windows (or init vs steady wall-time fallback)
    ax = axes[2]
    val_entries = [
        e for e in entries
        if e.get("validation") and e["validation"].get("pair_avg_nlxeb_strict") is not None
    ]
    if val_entries:
        vx = np.arange(len(val_entries))
        v_ws = [int(e["window_qubits"]) for e in val_entries]
        s_xeb = [float(e["validation"].get("pair_avg_nlxeb_strict", 0.0)) * 100.0 for e in val_entries]
        r_xeb = [float(e["validation"].get("pair_avg_nlxeb_recovered", 0.0)) * 100.0 for e in val_entries]
        p1 = [float(e["validation"].get("single_block_pass", 0.0)) * 100.0 for e in val_entries]
        bw = 0.24
        ax.bar(vx - bw, s_xeb, width=bw * 0.92, color=TEAL, alpha=0.88, label="6LQ Strict XEB")
        ax.bar(vx, r_xeb, width=bw * 0.92, color=BLUE, alpha=0.88, label="6LQ Rec. XEB")
        ax.bar(vx + bw, p1, width=bw * 0.92, color=PURPLE, alpha=0.88, label="1-blk pass (all-80)")
        ax.axhline(69.3, color=TEAL, ls="--", lw=0.9, alpha=0.7)
        ax.axhline(53.7, color=BLUE, ls="--", lw=0.9, alpha=0.7)
        ax.axhline(57.8, color=PURPLE, ls="--", lw=0.9, alpha=0.7)
        ax.set_xticks(vx)
        ax.set_xticklabels([f"{w}q" for w in v_ws], fontsize=7.8 if ultra_wide else (9.0 if wide else 9.5))
        ax.set_ylim(0, 100)
        ax.set_ylabel("Observable (%)")
        ax.legend(fontsize=7.5, loc="upper right")
        ax.set_title("c  HGS physics invariance (dashed = Sqale)", loc="left", fontweight="bold", fontsize=10.5, color=NAVY)
        ax.grid(axis="y", alpha=0.25)
    else:
        inits = [float(((e.get("bench") or {}).get("best") or {}).get("init_s") or 0.0) for e in entries]
        steadies = [float(((e.get("bench") or {}).get("best") or {}).get("steady_s") or 0.0) for e in entries]
        ax.bar(x, inits, width=0.52, color=SLATE, alpha=0.85, label="Init (s)")
        ax.bar(x, steadies, width=0.52, bottom=inits, color=TEAL, alpha=0.88, label="Steady (s)")
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=7.8 if ultra_wide else (9.0 if wide else 9.5))
        ax.set_ylabel("Wall time (s)")
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title("c  Winning init vs. steady time", loc="left", fontweight="bold", fontsize=10.5, color=NAVY)
        ax.grid(axis="y", alpha=0.25)

    pinfo = sweep.get("precision") or (entries[0].get("precision") if entries else {})
    prec_short = _precision_short_label(pinfo)
    w_list_str = ", ".join(f"{w}q" for w in ws)
    fig.suptitle(
        f"Squale-80 Sliding-Window Sweep ({w_list_str}, {prec_short})",
        fontsize=13, fontweight="bold", color=NAVY, y=0.96,
    )
    if has_sep:
        sep_list = ", ".join(f"{w}q" for w, sep in zip(ws, is_sep) if sep)
        fig.text(
            0.5, 0.025,
            f"*{sep_list}: separable State-Prep/QUBO only (exact physical HGS requires ≥ 12q)",
            ha="center", va="bottom", fontsize=8.5, color=SLATE, style="italic",
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Sqale80 digital-twin validation figures and poster.")
    parser.add_argument("--in-dir", type=str, required=True, help="Directory with validation_summary.json / window_sweep.json etc.")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for PNGs (defaults to --in-dir)")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = _load_json(in_dir / "validation_summary.json")
    window_sweep = _load_json(in_dir / "window_sweep.json")
    if summary is None and window_sweep is None:
        raise FileNotFoundError(
            f"Missing both {in_dir / 'validation_summary.json'} and {in_dir / 'window_sweep.json'}"
        )

    if summary is not None:
        deconvolve = _load_json(in_dir / "deconvolve.json")
        ft_prep = _load_json(in_dir / "ft_prep.json")
        delayed = _load_json(in_dir / "delayed_erasure.json") or summary.get("delayed_erasure")
        scaling = _load_json(in_dir / "scaling.json")

        if summary.get("qubo") is not None:
            plot_qubo_energy(summary, out_dir / "fig_qubo_energy.png")
        if summary.get("stateprep") is not None:
            plot_tesseract(summary, out_dir / "fig_tesseract.png")
        if summary.get("hgs") is not None:
            plot_hgs_4panel(summary, out_dir / "fig_hgs_4panel.png")
            plot_extensions(deconvolve, ft_prep, delayed, scaling, out_dir / "fig_extensions.png")
            plot_poster(summary, scaling, out_dir / "squale80_poster.png")

    if window_sweep is not None:
        plot_window_sweep(window_sweep, out_dir / "fig_window_sweep.png")

    print(f"Rendered figures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
