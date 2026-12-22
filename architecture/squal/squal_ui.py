"""Optional interactive Jupyter/Colab workbench UI and visualization suite for architecture.squal.

This module is intentionally NOT imported by ``architecture/squal/__init__.py`` so the core
scaling package remains free of ``matplotlib`` and ``ipywidgets`` dependencies.
"""

from __future__ import annotations

import json
import math
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from .backends import BACKEND_NAMES, route_backend_and_device
from .backends.base import ShotBatchResult
from .backends.seam_stitchers import partition_graph
from .code_832 import (
    ERASED,
    MCR_MOVED_INDICES,
    SEAM_PRIMITIVES,
    hgs_chain_adjacent_pair_ideal_marginals,
)
from .metrics import _decode_pair_hist, evaluate_all_metrics
from .noise import NOISE_PROFILES, SqaleNoiseParams, make_noise_profile
from .precision import FP32_UNDERFLOW_LOG_THRESHOLD, precision_metadata, run_precision_diff
from .runner import run_batch_parallel
from .topology import (
    BlockGraph,
    build_topology,
    compute_elimination_schedule,
)

# ---------------------------------------------------------------------------
# Palette & Presets
# ---------------------------------------------------------------------------

PALETTE: Dict[str, str] = {
    "navy": "#0f172a",
    "slate": "#475569",
    "muted": "#94a3b8",
    "bg": "#f8fafc",
    "grid": "#e2e8f0",
    "teal": "#0d9488",
    "coral": "#ea580c",
    "amber": "#d97706",
    "blue": "#2563eb",
    "violet": "#7c3aed",
    "emerald": "#16a34a",
    "rose": "#e11d48",
}

PRESETS: Dict[str, Dict[str, Any]] = {
    "Sqale-80 Baseline (1D 10-blk, 12q)": {
        "topology": "chain_1d",
        "blocks": 10,
        "rows": 2,
        "cols": 5,
        "primitive": "hgs_seam",
        "backend": "exact_12q",
        "window_qubits": 12,
        "max_patch_blocks": 2,
        "bond_dim": 4,
        "fppow": 5,
        "noise_profile": "full_sqale80",
        "shots": 200,
        "run_mode": "single_run",
    },
    "24q Ring Ground Truth (10-blk)": {
        "topology": "ring_1d",
        "blocks": 10,
        "rows": 2,
        "cols": 5,
        "primitive": "hgs_seam",
        "backend": "exact_24q",
        "window_qubits": 24,
        "max_patch_blocks": 2,
        "bond_dim": 4,
        "fppow": 5,
        "noise_profile": "noiseless",
        "shots": 16,
        "run_mode": "single_run",
    },
    "2x5 Ladder Seam Calibration": {
        "topology": "ladder_2xN",
        "blocks": 10,
        "rows": 2,
        "cols": 5,
        "primitive": "hgs_seam",
        "backend": "qrack_bridge",
        "window_qubits": 24,
        "max_patch_blocks": 2,
        "bond_dim": 4,
        "fppow": 5,
        "noise_profile": "zero_loss",
        "shots": 16,
        "run_mode": "seam_compare",
    },
    "800q 1D Chain (100-blk, 12q)": {
        "topology": "chain_1d",
        "blocks": 100,
        "rows": 10,
        "cols": 10,
        "primitive": "hgs_seam",
        "backend": "exact_12q",
        "window_qubits": 12,
        "max_patch_blocks": 2,
        "bond_dim": 4,
        "fppow": 5,
        "noise_profile": "zero_loss_ft_prep",
        "shots": 64,
        "run_mode": "single_run",
    },
    "800q 2D 10x10 Grid (QrackBridge)": {
        "topology": "grid_2d",
        "blocks": 100,
        "rows": 10,
        "cols": 10,
        "primitive": "hgs_seam",
        "backend": "qrack_bridge",
        "window_qubits": 16,
        "max_patch_blocks": 2,
        "bond_dim": 4,
        "fppow": 5,
        "noise_profile": "zero_loss_ft_prep",
        "shots": 16,
        "run_mode": "single_run",
    },
}

_COUPLING_LABELS: Dict[str, str] = {
    "hard_cut": "Cut (drop seam CZs)",
    "mean_field_loom": "Mean-field R_Z(pi*P(1))",
    "ghost_loom": "4 Ghost qubits (exact seam CZ)",
    "qrack_bridge": "QrackBridge Schmidt cut",
}

_PATCH_FILLS: Tuple[str, ...] = (
    "#ccfbf1",
    "#dbeafe",
    "#ede9fe",
    "#fef3c7",
    "#fce7f3",
    "#dcfce7",
)


def _style_axis(ax: Any, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=7)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=PALETTE["slate"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=PALETTE["slate"])
    ax.tick_params(colors=PALETTE["slate"], labelsize=8.5)
    ax.grid(True, linestyle="--", linewidth=0.5, color=PALETTE["grid"], alpha=0.85)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")


def _compute_layout(graph: BlockGraph) -> Dict[int, Tuple[float, float]]:
    """Compute clean 2D coordinates for any BlockGraph topology."""
    n = graph.num_blocks
    pos: Dict[int, Tuple[float, float]] = {}
    if graph.topology_kind == "ring_1d":
        radius = max(1.6, 0.32 * n)
        for b in range(n):
            ang = 0.5 * math.pi - (2.0 * math.pi * b / n)
            pos[b] = (radius * math.cos(ang), radius * math.sin(ang))
    elif graph.topology_kind == "ladder_2xN" and graph.shape is not None:
        _, cols = graph.shape
        for c in range(cols):
            pos[2 * c] = (float(c), 1.0)
            pos[2 * c + 1] = (float(c), 0.0)
    elif graph.topology_kind == "grid_2d" and graph.shape is not None:
        rows, cols = graph.shape
        for r in range(rows):
            for c in range(cols):
                pos[r * cols + c] = (float(c), float(rows - 1 - r))
    elif graph.topology_kind in ("chain_1d", "separable"):
        if n <= 16:
            for b in range(n):
                pos[b] = (float(b), 0.0)
        else:
            # Serpentine wrap keeps 40..100-block chains readable without squashing horizontally
            cols = 10 if n >= 40 else 8
            for b in range(n):
                row = b // cols
                col = b % cols
                if row % 2 == 1:
                    col = cols - 1 - col
                pos[b] = (float(col), float(-row))
    else:
        radius = max(1.5, 0.3 * n)
        for b in range(n):
            ang = 0.5 * math.pi - (2.0 * math.pi * b / n)
            pos[b] = (radius * math.cos(ang), radius * math.sin(ang))
    return pos


def _format_mem_mb(mb: float) -> str:
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GB"
    if mb >= 1.0:
        return f"{mb:.2f} MB"
    return f"{mb * 1024.0:.1f} KB"


def _is_mode_b_bridge(graph: BlockGraph, backend: str) -> bool:
    if backend != "qrack_bridge":
        return False
    if graph.num_blocks > 20 or graph.num_blocks < 2:
        return True
    n = graph.num_blocks
    for e in graph.edges:
        span = abs(e.u - e.v)
        if graph.topology_kind == "ring_1d":
            span = min(span, n - span)
        if span > 2:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Live Topology, Patching & Window-Sizing Visualizer
# ---------------------------------------------------------------------------


def render_topology_and_patching_figure(
    graph: BlockGraph,
    backend_name: str = "auto",
    *,
    window_qubits: Optional[int] = None,
    max_patch_blocks: int = 2,
    bond_dim: int = 4,
    fppow: int = 5,
    is_gpu: bool = False,
    primitive: Optional[str] = None,
) -> Figure:
    """Visualize block topology, patch/row-strip cuts, elimination frontier, and [[8,3,2]] seam mask."""
    route = route_backend_and_device(
        graph,
        backend_name,
        is_gpu=is_gpu,
        window_qubits=window_qubits,
        max_patch_blocks=max_patch_blocks,
    )
    sched = route["schedule"]
    backend = route["backend"]
    eff_w = int(route["window_qubits"])
    eff_gpu = bool(route["effective_is_gpu"])
    pmeta = precision_metadata(fppow, eff_w)

    fig = plt.figure(figsize=(13.6, 5.6), dpi=120, constrained_layout=True, facecolor="white")
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.38, 1.0], height_ratios=[1.15, 0.95])
    ax_topo = fig.add_subplot(gs[:, 0])
    ax_front = fig.add_subplot(gs[0, 1])
    ax_mask = fig.add_subplot(gs[1, 1])

    # ---- Left: Topology & Patching Map ----
    pos = _compute_layout(graph)
    ax_topo.set_facecolor(PALETTE["bg"])
    mode_b = _is_mode_b_bridge(graph, backend)
    patched = backend in ("hard_cut", "mean_field_loom", "ghost_loom") or mode_b

    exact_edges = []
    stitched_edges = []
    patch_groups: List[Tuple[int, ...]] = []

    if mode_b and graph.topology_kind == "grid_2d" and graph.shape is not None:
        rows, cols = graph.shape
        patch_groups = [tuple(r * cols + c for c in range(cols)) for r in range(rows)]
        b2g = {b: g_idx for g_idx, grp in enumerate(patch_groups) for b in grp}
        for e in graph.edges:
            (exact_edges if b2g[e.u] == b2g[e.v] else stitched_edges).append(e)
        for g_idx, grp in enumerate(patch_groups):
            xs = [pos[b][0] for b in grp]
            ys = [pos[b][1] for b in grp]
            rect = mpatches.FancyBboxPatch(
                (min(xs) - 0.36, min(ys) - 0.34),
                (max(xs) - min(xs)) + 0.72,
                0.68,
                boxstyle="round,pad=0.04,rounding_size=0.14",
                facecolor=_PATCH_FILLS[g_idx % len(_PATCH_FILLS)],
                edgecolor=PALETTE["teal"],
                linewidth=0.9,
                alpha=0.55,
                zorder=0,
            )
            ax_topo.add_patch(rect)
    elif patched:
        part = partition_graph(graph, max_patch_blocks=max_patch_blocks)
        patch_groups = list(part.patches)
        for p_idx, grp in enumerate(patch_groups):
            xs = [pos[b][0] for b in grp]
            ys = [pos[b][1] for b in grp]
            pad_x = 0.32
            pad_y = 0.30
            rect = mpatches.FancyBboxPatch(
                (min(xs) - pad_x, min(ys) - pad_y),
                (max(xs) - min(xs)) + 2 * pad_x,
                (max(ys) - min(ys)) + 2 * pad_y,
                boxstyle="round,pad=0.03,rounding_size=0.14",
                facecolor=_PATCH_FILLS[p_idx % len(_PATCH_FILLS)],
                edgecolor="#64748b",
                linewidth=0.8,
                alpha=0.52,
                zorder=0,
            )
            ax_topo.add_patch(rect)
        for intra in part.intra_edges:
            exact_edges.extend(intra)
        stitched_edges.extend(part.severed_edges)
    else:
        exact_edges = list(graph.edges)

    # Draw edges
    for e in exact_edges:
        x0, y0 = pos[e.u]
        x1, y1 = pos[e.v]
        is_wrap = graph.topology_kind == "ring_1d" and {e.u, e.v} == {0, graph.num_blocks - 1}
        ax_topo.plot(
            [x0, x1],
            [y0, y1],
            color=PALETTE["violet"] if is_wrap else PALETTE["teal"],
            linewidth=2.2 if graph.num_blocks <= 30 else 1.15,
            alpha=0.92,
            zorder=1,
        )
    for e in stitched_edges:
        x0, y0 = pos[e.u]
        x1, y1 = pos[e.v]
        ax_topo.plot(
            [x0, x1],
            [y0, y1],
            color=PALETTE["coral"],
            linestyle=(0, (3.5, 2.5)),
            linewidth=1.9 if graph.num_blocks <= 30 else 1.0,
            alpha=0.88,
            zorder=1,
        )

    # Draw nodes colored by elimination order (exact) or patch index (patched)
    elim_rank = {b: idx for idx, b in enumerate(sched.order)}
    n = graph.num_blocks
    node_size = 240 if n <= 16 else (130 if n <= 40 else 58)
    cmap = plt.cm.viridis

    for b in range(n):
        x, y = pos[b]
        spec = graph.block_gates[b]
        marker = "s" if spec.cz_pairs else ("H" if spec.has_ccz else "o")
        color = cmap(elim_rank[b] / max(1, n - 1)) if not patched else PALETTE["blue"]
        if patched and patch_groups:
            if spec.has_ccz:
                color = PALETTE["violet"]
            elif spec.cz_pairs:
                color = PALETTE["emerald"]
            else:
                color = PALETTE["blue"]
        ax_topo.scatter(
            [x],
            [y],
            s=node_size,
            marker=marker,
            color=color,
            edgecolor="white",
            linewidth=1.0,
            zorder=3,
        )
        if n <= 40:
            ax_topo.text(
                x,
                y,
                str(b),
                ha="center",
                va="center",
                fontsize=7.2 if n <= 20 else 5.8,
                color="white",
                fontweight="bold",
                zorder=4,
            )

    xs_all = [p[0] for p in pos.values()]
    ys_all = [p[1] for p in pos.values()]
    dx = max(1.0, max(xs_all) - min(xs_all))
    y_span = max(ys_all) - min(ys_all)
    ax_topo.set_xlim(min(xs_all) - 0.85, max(xs_all) + 0.85)
    ax_topo.set_ylim(min(ys_all) - 0.85, max(ys_all) + 0.85)
    if y_span < 0.5:
        ax_topo.set_ylim(-2.2, 2.2)
    ax_topo.set_aspect("equal", adjustable="box")
    ax_topo.set_xticks([])
    ax_topo.set_yticks([])
    for spine in ax_topo.spines.values():
        spine.set_color("#cbd5e1")

    # Legend
    legend_handles = [
        mpatches.Patch(color=PALETTE["teal"], label=f"Exact seam ({len(exact_edges)})"),
    ]
    if stitched_edges:
        lbl = _COUPLING_LABELS.get(backend, backend)
        if backend == "qrack_bridge":
            lbl += f" (chi={bond_dim})"
        legend_handles.append(
            plt.Line2D([0], [0], color=PALETTE["coral"], linestyle="--", lw=2.0, label=f"{lbl} ({len(stitched_edges)})")
        )
    legend_handles.extend([
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor=PALETTE["emerald"], markersize=7, label="End CZ blk"),
        plt.Line2D([0], [0], marker="H", color="w", markerfacecolor=PALETTE["violet"], markersize=8, label="CCZ blk"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["blue"], markersize=7, label="Identity blk"),
    ])
    ax_topo.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=2,
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
    )

    dev_tag = "GPU/hybrid" if eff_gpu else "CPU-pinned"
    mode_tag = "Mode B (row strips + bridge)" if mode_b else ("Mode A (native bridge)" if backend == "qrack_bridge" else backend)
    ax_topo.set_title(
        f"{graph.name}: {n} blocks ({graph.num_physical_qubits}q phys / {graph.num_logical_qubits}q log)\n"
        f"{mode_tag} | {eff_w}q ({_format_mem_mb(pmeta['window_mb'])} {pmeta['precision_label']}) | {dev_tag}",
        fontsize=10.2,
        fontweight="bold",
        color=PALETTE["navy"],
        pad=8,
    )

    # ---- Right Top: Elimination Frontier & Window Budget ----
    t_steps = np.arange(len(sched.steps))
    live_uncomp = np.array([8 * st.peak_live_during for st in sched.steps], dtype=np.float64)
    # Approximate compressed live curve from schedule
    live_comp = np.maximum(8.0, np.minimum(live_uncomp, np.full_like(live_uncomp, sched.compressed_window_qubits)))
    if len(live_comp) > 0:
        live_comp[0] = 8.0

    ax_front.plot(t_steps, live_uncomp, color=PALETTE["blue"], lw=2.0, label="Uncompressed exact (8·W)")
    ax_front.plot(t_steps, live_comp, color=PALETTE["teal"], lw=1.6, linestyle="--", label=f"Compressed ({sched.compressed_window_qubits}q peak)")
    ax_front.axhline(eff_w, color=PALETTE["emerald"], lw=1.5, linestyle=":", label=f"Selected window ({eff_w}q)")
    ax_front.axhline(24, color=PALETTE["amber"], lw=1.1, linestyle="-.", alpha=0.85, label="24q GPU unlock")
    ax_front.axhline(32, color=PALETTE["rose"], lw=1.1, linestyle="-.", alpha=0.8, label="32q stitcher trigger")
    ax_front.set_ylim(0, max(44.0, float(live_uncomp.max()) * 1.48 if len(live_uncomp) else 44.0))
    _style_axis(ax_front, "Elimination Frontier vs Window Budget", "Elimination step", "Live qubits")
    ax_front.legend(loc="upper center", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Right Bottom: [[8,3,2]] Active Seam Mask (2x4 Physical Array) ----
    prim_name = primitive or (graph.edges[0].primitive if graph.edges else "hgs_seam")
    active_sites = set(SEAM_PRIMITIVES.get(prim_name, (1, 2, 5, 6)))
    # Physical 2x4 array: top row (x=0): 0,1,2,3 (AOD moved); bottom row (x=1): 4,5,6,7 (spectator)
    for j in range(8):
        row = 0 if j < 4 else 1
        col = j % 4
        y = 1.1 - row * 1.0
        x = col * 1.15
        is_act = j in active_sites
        circ = mpatches.Circle(
            (x, y),
            0.31,
            facecolor=PALETTE["coral"] if is_act else "#cbd5e1",
            edgecolor=PALETTE["navy"] if is_act else "#64748b",
            linewidth=1.5 if is_act else 1.0,
            zorder=3,
        )
        ax_mask.add_patch(circ)
        ax_mask.text(
            x, y, f"j={j}",
            ha="center", va="center",
            fontsize=8.2, fontweight="bold",
            color="white" if is_act else PALETTE["navy"],
            zorder=4,
        )

    # Dashed boxes separating moved vs spectator atoms
    moved_box = mpatches.FancyBboxPatch((-0.48, 0.72), 4.41, 0.76, boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fill=False, edgecolor=PALETTE["blue"], linestyle="--", lw=1.0)
    spec_box = mpatches.FancyBboxPatch((-0.48, -0.28), 4.41, 0.76, boxstyle="round,pad=0.02,rounding_size=0.1",
                                       fill=False, edgecolor=PALETTE["slate"], linestyle="--", lw=1.0)
    ax_mask.add_patch(moved_box)
    ax_mask.add_patch(spec_box)
    ax_mask.text(4.05, 1.1, "AOD\nmoved", va="center", fontsize=7.5, color=PALETTE["blue"], fontweight="bold")
    ax_mask.text(4.05, 0.1, "Spectator", va="center", fontsize=7.5, color=PALETTE["slate"], fontweight="bold")

    ax_mask.set_xlim(-0.62, 5.15)
    ax_mask.set_ylim(-0.46, 1.66)
    ax_mask.set_aspect("equal")
    ax_mask.set_xticks([])
    ax_mask.set_yticks([])
    for spine in ("top", "right", "left", "bottom"):
        ax_mask.spines[spine].set_color("#cbd5e1")
    ax_mask.set_facecolor(PALETTE["bg"])
    idle_sorted = sorted(set(range(8)) - active_sites)
    ax_mask.set_title(
        f"[[8,3,2]] Seam Mask ({prim_name}): active={sorted(active_sites)} | elided={idle_sorted}",
        fontsize=9.6, fontweight="bold", color=PALETTE["navy"], pad=6,
    )
    ax_mask.legend(
        handles=[
            mpatches.Patch(color=PALETTE["coral"], label="Active seam qubit"),
            mpatches.Patch(color="#cbd5e1", label="Idle / ACE-elided"),
        ],
        loc="lower left", bbox_to_anchor=(0.0, -0.14), ncol=2, fontsize=7.6, frameon=False,
    )

    return fig


# ---------------------------------------------------------------------------
# 2. Four Measurement & Performance Dashboard Renderers
# ---------------------------------------------------------------------------


def render_run_dashboard(
    batch: ShotBatchResult,
    graph: BlockGraph,
    noise: SqaleNoiseParams,
    metrics: Dict[str, Any],
) -> Figure:
    """6-panel (2x3) measurement and performance dashboard for a single simulation run."""
    n_shots = int(batch.records.shape[0])
    n_blocks = graph.num_blocks
    blk = batch.records.reshape(n_shots, n_blocks, 8)
    blk_alive = (blk != ERASED).all(axis=2)
    clean = np.where(blk == ERASED, 0, blk).astype(np.uint8)
    blk_pass = blk_alive & ((clean.sum(axis=2) & 1) == 0)

    surv_per_blk = blk_alive.mean(axis=0)
    pass_per_blk = np.array([
        float(blk_pass[blk_alive[:, b], b].mean()) if blk_alive[:, b].any() else 0.0
        for b in range(n_blocks)
    ])

    fig, axes = plt.subplots(2, 3, figsize=(15.6, 9.2), dpi=120, constrained_layout=True, facecolor="white")
    fig.suptitle(
        f"Squal Measurement & Performance Dashboard — {graph.name} "
        f"({graph.num_physical_qubits}q phys / {graph.num_logical_qubits}q log | "
        f"{batch.metadata.get('backend', '?')} | {n_shots} shots)",
        fontsize=12.5, fontweight="bold", color=PALETTE["navy"],
    )

    # Panel 1: Per-Block Survival & Parity Pass (heatmap for grid_2d, curve otherwise)
    ax1 = axes[0, 0]
    if graph.topology_kind == "grid_2d" and graph.shape is not None:
        r_cnt, c_cnt = graph.shape
        mat = pass_per_blk.reshape(r_cnt, c_cnt) * 100.0
        im = ax1.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=100.0, aspect="auto")
        cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
        cbar.set_label("Parity pass (%)", fontsize=8)
        if r_cnt * c_cnt <= 25:
            for r in range(r_cnt):
                for c in range(c_cnt):
                    ax1.text(c, r, f"{mat[r, c]:.0f}", ha="center", va="center", fontsize=6.5, color=PALETTE["navy"])
        _style_axis(ax1, "1. 2D Grid Parity Pass Heatmap (%)", "Column", "Row")
    else:
        bx = np.arange(n_blocks)
        ax1.plot(bx, surv_per_blk * 100.0, color=PALETTE["blue"], lw=1.8, marker="o" if n_blocks <= 24 else None,
                 markersize=4, label="Block survival %")
        ax1.plot(bx, pass_per_blk * 100.0, color=PALETTE["teal"], lw=1.8, marker="s" if n_blocks <= 24 else None,
                 markersize=3.5, label="Cond. X⊗8 parity pass %")
        ax1.axhline(57.8, color=PALETTE["amber"], linestyle="--", lw=1.2, label="Sqale-80 57.8%")
        ax1.set_ylim(-3, 108)
        _style_axis(ax1, "1. Per-Block Survival & Parity Pass", "Block index", "Rate (%)")
        ax1.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white")

    # Panel 2: Local HGS Stabilizer Witnesses <K_v>
    ax2 = axes[0, 1]
    wit_info = metrics.get("local_hgs_witnesses", {})
    w_vals = []
    w_colors = []
    for b, spec in enumerate(graph.block_gates):
        m = blk_pass[:, b]
        if not np.any(m):
            w_vals.append(0.0)
        else:
            cb = clean[m, b, :]
            x1 = cb[:, 0] ^ cb[:, 1] ^ cb[:, 4] ^ cb[:, 5]
            x2 = cb[:, 0] ^ cb[:, 2] ^ cb[:, 4] ^ cb[:, 6]
            raw = float(np.mean(np.where((x1 ^ x2) == 0, 1.0, -1.0)))
            w_vals.append(2.0 * raw if spec.has_ccz else raw)
        w_colors.append(PALETTE["violet"] if spec.has_ccz else PALETTE["teal"])
    if n_blocks <= 30:
        ax2.bar(np.arange(n_blocks), w_vals, color=w_colors, alpha=0.88, width=0.78)
    else:
        ax2.plot(np.arange(n_blocks), w_vals, color=PALETTE["teal"], lw=1.2, alpha=0.9)
    ax2.axhline(1.0, color=PALETTE["navy"], linestyle="--", lw=1.1, label="Ideal +1.0")
    ax2.axhline(0.0, color="#cbd5e1", lw=0.8)
    ax2.set_ylim(-1.1, 2.2 if any(s.has_ccz for s in graph.block_gates) else 1.25)
    supp = wit_info.get("exact_support_rate")
    supp_txt = f"{supp * 100:.1f}%" if supp is not None else "n/a"
    mw = wit_info.get("mean_witness")
    mw_txt = f"{mw:.3f}" if mw is not None else "n/a"
    ax2.text(
        0.02, 0.96, f"Mean <K_v>: {mw_txt}\nExact support: {supp_txt}",
        transform=ax2.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )
    _style_axis(ax2, "2. Local HGS Stabilizer Witnesses <K_v>", "Block index", "Normalized <K_v>")
    ax2.legend(handles=[
        mpatches.Patch(color=PALETTE["teal"], label="Non-CCZ (ideal 1.0)"),
        mpatches.Patch(color=PALETTE["violet"], label="CCZ 2·<X1X2> (ideal 1.0)"),
    ], loc="lower right", fontsize=7.3, frameon=True, facecolor="white")

    # Panel 3: Sliding-Pair 6LQ Marginals (64-outcome distribution for pair 0,1)
    ax3 = axes[0, 2]
    p6_info = metrics.get("sliding_pair_6lq", {})
    if n_blocks >= 2:
        hist0, n_acc0 = _decode_pair_hist(blk[:, 0, :], blk[:, 1, :])
        xs64 = np.arange(64)
        ax3.bar(xs64, hist0, color=PALETTE["blue"], alpha=0.82, width=0.8, label=f"Empirical (n={n_acc0})")
        if graph.topology_kind == "chain_1d":
            ideal0 = hgs_chain_adjacent_pair_ideal_marginals(n_blocks)[0]
            ax3.plot(xs64, ideal0, color=PALETTE["coral"], lw=1.2, alpha=0.9, label="Exact ideal")
        mtvd = p6_info.get("mean_tvd")
        etvd = p6_info.get("edge_tvd")
        btvd = p6_info.get("bulk_tvd")
        lines = []
        if mtvd is not None:
            lines.append(f"Mean TVD: {mtvd:.3f}")
        if etvd is not None and btvd is not None:
            lines.append(f"Edge/Bulk: {etvd:.3f} / {btvd:.3f}")
        if lines:
            ax3.text(0.98, 0.96, "\n".join(lines), transform=ax3.transAxes, ha="right", va="top", fontsize=7.6,
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.9))
    _style_axis(ax3, "3. 6LQ Marginal Distribution (Blocks 0,1)", "6-logical outcome (0..63)", "Probability")
    ax3.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")

    # Panel 4: Spatial Stabilizer-Failure Correlations <rho(d)>
    ax4 = axes[1, 0]
    corr_info = metrics.get("spatial_correlations", {})
    rho_map = corr_info.get("rho_by_distance", {})
    if rho_map:
        ds = [int(k) for k in sorted(rho_map.keys(), key=int)]
        vals = [float(rho_map[str(d)]["mean"]) for d in ds]
        cols_bar = [PALETTE["coral"] if d == 1 else PALETTE["blue"] for d in ds]
        ax4.bar(ds, vals, color=cols_bar, alpha=0.88, width=0.72)
        ax4.set_xticks(ds)
    else:
        ax4.text(0.5, 0.5, "Insufficient correlated pairs", ha="center", va="center", transform=ax4.transAxes, color=PALETTE["slate"])
    ax4.axhline(0.0, color=PALETTE["navy"], lw=0.9)
    cond = corr_info.get("conditioning", "n/a")
    rd1 = corr_info.get("rho_d1", 0.0)
    ax4.text(0.98, 0.96, f"cond: {cond}\n<rho(d=1)>: {rd1:+.3f}", transform=ax4.transAxes, ha="right", va="top",
             fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.9))
    _style_axis(ax4, "4. Spatial Failure Correlations <rho(d)>", "Graph distance d", "Mean Pearson rho(d)")

    # Panel 5: Log-Yield Budget & fp64 Log-Probability Histogram
    ax5 = axes[1, 1]
    ly = metrics.get("log_yield_budget", {})
    if batch.log_probs is not None and len(batch.log_probs) > 0 and np.any(np.isfinite(batch.log_probs)):
        lp = batch.log_probs[np.isfinite(batch.log_probs)]
        counts, _, _ = ax5.hist(lp, bins=min(24, max(6, len(lp) // 3)), color=PALETTE["violet"], alpha=0.78, edgecolor="white")
        ax5.set_ylim(0.0, max(1.0, float(np.max(counts))) * 1.28)
        ax5.axvline(FP32_UNDERFLOW_LOG_THRESHOLD, color=PALETTE["rose"], linestyle="--", lw=1.6,
                    label=f"fp32 wall ({FP32_UNDERFLOW_LOG_THRESHOLD:.1f})")
        ax5.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
        _style_axis(ax5, "5. fp64 Trajectory log P(x)", "ln P(x) (float64)", "Shot count")
    else:
        labels = ["log10(Surv)", "log10(Pass)", "log10(Yield)"]
        vals = [ly.get("log10_survival_total", 0.0), ly.get("log10_parity_pass_total", 0.0), ly.get("log10_clean_yield", 0.0)]
        ax5.bar(labels, vals, color=[PALETTE["blue"], PALETTE["teal"], PALETTE["coral"]], alpha=0.88)
        _style_axis(ax5, "5. Factorized log10 Clean-Yield Budget", "", "log10 probability")
    ax5.text(
        0.98, 0.96,
        f"log10 Y: {ly.get('log10_clean_yield', 0.0):.2f}\n"
        f"log10 shots/clean: {ly.get('log10_projected_raw_shots_per_clean', 0.0):.2f}",
        transform=ax5.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )

    # Panel 6: Performance & Seam Error Budget Scorecard
    ax6 = axes[1, 2]
    ax6.set_facecolor(PALETTE["bg"])
    ax6.axis("off")
    eb = metrics.get("error_budget", {})
    xeb = metrics.get("legacy_nlxeb", {})
    gd = eb.get("mean_ghost_drift")
    gd_str = f"{gd:.4f}" if gd is not None else "n/a"
    mem_val = eb.get("peak_worker_memory_mb")
    mem_str = _format_mem_mb(float(mem_val)) if mem_val is not None else "n/a"
    xeb_str = (f"{xeb.get('nlxeb', 0.0) * 100:.1f}%" if xeb.get("enabled") else f"off ({xeb.get('reason', 'gated')})")
    rows_txt = [
        ("Backend / Mode", f"{batch.metadata.get('backend', '?')} ({batch.metadata.get('mode', 'exact')})"),
        ("Window / Device", f"{batch.metadata.get('window_qubits', '?')}q | {'GPU' if batch.metadata.get('effective_is_gpu') else 'CPU'}"),
        ("Wall Time", f"{eb.get('wall_s', 0.0):.3f} s"),
        ("Throughput", f"{eb.get('shots_per_s', 0.0):.2f} shots/s"),
        ("Latency / block", f"{eb.get('ms_per_shot_per_block', 0.0):.3f} ms/shot/blk"),
        ("Peak Worker RAM", mem_str),
        ("Discarded Weight", f"{eb.get('mean_discarded_schmidt_weight', 0.0):.4f} (max {eb.get('max_discarded_schmidt_weight', 0.0):.4f})"),
        ("Mean Truncations", f"{eb.get('mean_truncations', 0.0):.2f}"),
        ("Mean Ghost Drift", gd_str),
        ("Silent Logical-Z", f"{ly.get('silent_logical_z_error_rate_non_ccz', 0.0) * 100:.2f}%"),
        ("Legacy NL-XEB", xeb_str),
    ]
    ax6.set_title("6. Performance & Error Budget Scorecard", fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=7)
    y_cur = 0.92
    for k, v in rows_txt:
        ax6.text(0.03, y_cur, k, fontsize=8.4, color=PALETTE["slate"], fontweight="bold", transform=ax6.transAxes)
        ax6.text(0.97, y_cur, v, fontsize=8.2, color=PALETTE["navy"], ha="right", family="monospace", transform=ax6.transAxes)
        ax6.plot([0.03, 0.97], [y_cur - 0.025, y_cur - 0.025], color=PALETTE["grid"], lw=0.7, transform=ax6.transAxes)
        y_cur -= 0.082

    return fig


def render_seam_compare_dashboard(report: Dict[str, Any]) -> Figure:
    """4-panel (2x2) seam-stitcher Pareto & calibration dashboard."""
    rows = report.get("rows", [])
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8), dpi=120, constrained_layout=True, facecolor="white")
    ginfo = report.get("graph", {})
    fig.suptitle(
        f"Seam-Stitcher Calibration — {ginfo.get('name', '?')} "
        f"({ginfo.get('num_physical_qubits', '?')}q | bond_dim={report.get('bond_dim', '?')} | {report.get('shots', '?')} shots)",
        fontsize=12.5, fontweight="bold", color=PALETTE["navy"],
    )

    noises = list(dict.fromkeys(r["noise"] for r in rows))
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    colors = [PALETTE["teal"], PALETTE["coral"], PALETTE["blue"], PALETTE["violet"], PALETTE["amber"], PALETTE["emerald"]]
    b_color = {b: colors[i % len(colors)] for i, b in enumerate(backends)}

    # Panel 1: Accuracy vs Latency Pareto
    ax1 = axes[0, 0]
    for r in rows:
        eb = r["metrics"]["error_budget"]
        w = r["metrics"]["local_hgs_witnesses"].get("non_ccz_witness_mean")
        lat = max(float(eb.get("ms_per_shot_per_block", 0.01)), 1e-3)
        if w is not None:
            mk = "o" if r["noise"] == noises[0] else "s"
            ax1.scatter([lat], [w], s=95, color=b_color[r["backend"]], marker=mk, edgecolor="white", zorder=3)
            ax1.annotate(
                f"{r['backend']}\n({r['noise']})", (lat, w),
                textcoords="offset points", xytext=(6, 4), fontsize=7.0, color=PALETTE["navy"],
            )
    ax1.set_xscale("log")
    _style_axis(ax1, "1. Accuracy vs Latency Pareto", "ms / shot / block (log)", "Non-CCZ Witness <K_v>")

    # Panel 2: 6LQ Marginal TVD vs reference
    ax2 = axes[0, 1]
    x = np.arange(len(backends))
    width = 0.72 / max(1, len(noises))
    for ni, prof in enumerate(noises):
        vals = []
        for b in backends:
            hit = next((r for r in rows if r["noise"] == prof and r["backend"] == b), None)
            tvd = hit["metrics"]["sliding_pair_6lq"].get("mean_tvd") if hit else None
            vals.append(float(tvd) if tvd is not None else 0.0)
        ax2.bar(x + (ni - 0.5 * (len(noises) - 1)) * width, vals, width=width, label=prof, color=colors[ni % len(colors)], alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(backends, rotation=18, ha="right", fontsize=8)
    _style_axis(ax2, "2. 6LQ Marginal TVD vs Reference", "", "Mean TVD (lower is better)")
    ax2.legend(fontsize=7.8, frameon=True, facecolor="white")

    # Panel 3: Discarded Weight & Ghost Drift
    ax3 = axes[1, 0]
    first_noise = noises[0] if noises else None
    disc_vals, gdrift_vals = [], []
    for b in backends:
        hit = next((r for r in rows if r["noise"] == first_noise and r["backend"] == b), None)
        eb = hit["metrics"]["error_budget"] if hit else {}
        disc_vals.append(float(eb.get("mean_discarded_schmidt_weight") or 0.0))
        gdrift_vals.append(float(eb.get("mean_ghost_drift") or 0.0))
    ax3.bar(x - 0.18, disc_vals, width=0.36, color=PALETTE["coral"], label="Discarded Schmidt wt")
    ax3.bar(x + 0.18, gdrift_vals, width=0.36, color=PALETTE["violet"], label="Ghost drift")
    ax3.set_xticks(x)
    ax3.set_xticklabels(backends, rotation=18, ha="right", fontsize=8)
    _style_axis(ax3, f"3. Approximation Error Budget ({first_noise})", "", "Error metric")
    ax3.legend(fontsize=7.8, frameon=True, facecolor="white")

    # Panel 4: Throughput & Peak Worker RAM
    ax4 = axes[1, 1]
    tps, rams = [], []
    for b in backends:
        hit = next((r for r in rows if r["noise"] == first_noise and r["backend"] == b), None)
        eb = hit["metrics"]["error_budget"] if hit else {}
        tps.append(max(float(eb.get("shots_per_s") or 1e-3), 1e-3))
        rams.append(float(eb.get("peak_worker_memory_mb") or 0.0))
    bars = ax4.bar(x, tps, color=[b_color[b] for b in backends], alpha=0.88, width=0.58)
    ax4.set_yscale("log")
    for rect, ram in zip(bars, rams):
        ax4.text(rect.get_x() + rect.get_width() / 2, rect.get_height() * 1.15,
                 _format_mem_mb(ram), ha="center", va="bottom", fontsize=7.0, color=PALETTE["slate"])
    ax4.set_xticks(x)
    ax4.set_xticklabels(backends, rotation=18, ha="right", fontsize=8)
    _style_axis(ax4, f"4. Throughput & Peak Worker RAM ({first_noise})", "", "shots / s (log)")

    return fig


def render_ablation_dashboard(report: Dict[str, Any]) -> Figure:
    """4-panel (2x2) noise ablation scaling dashboard vs B = 10..100 (80..800 qubits)."""
    rows = report.get("rows", [])
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.8), dpi=120, constrained_layout=True, facecolor="white")
    fig.suptitle(
        f"Noise Ablation Scaling — {report.get('topology', '?')} "
        f"(fppow={report.get('fppow', 5)} | {report.get('shots', '?')} shots/point)",
        fontsize=12.5, fontweight="bold", color=PALETTE["navy"],
    )

    profiles = list(dict.fromkeys(r["profile"] for r in rows))
    blocks_all = sorted(set(int(r["blocks"]) for r in rows))
    phys_all = [8 * b for b in blocks_all]
    colors = [PALETTE["coral"], PALETTE["blue"], PALETTE["emerald"], PALETTE["violet"], PALETTE["amber"], PALETTE["teal"]]

    for pi, prof in enumerate(profiles):
        sub = sorted([r for r in rows if r["profile"] == prof], key=lambda r: int(r["blocks"]))
        xs = [int(r["physical_qubits"]) for r in sub]
        bs = [int(r["blocks"]) for r in sub]
        col = colors[pi % len(colors)]

        y_log = [float(r["metrics"]["log_yield_budget"]["log10_clean_yield"]) for r in sub]
        w_non = [r["metrics"]["local_hgs_witnesses"].get("non_ccz_witness_mean") for r in sub]
        p_pass = [float(r["metrics"]["log_yield_budget"]["conditioned_per_block_parity_pass"]) * 100.0 for r in sub]
        lat = [float(r["metrics"]["error_budget"]["ms_per_shot_per_block"]) for r in sub]

        axes[0, 0].plot(xs, y_log, marker="o", lw=1.9, color=col, label=prof)
        w_clean = [float(v) if v is not None else np.nan for v in w_non]
        axes[0, 1].plot(bs, w_clean, marker="o", lw=1.9, color=col, label=prof)
        axes[1, 0].plot(bs, p_pass, marker="o", lw=1.9, color=col, label=prof)
        axes[1, 1].plot(bs, lat, marker="o", lw=1.9, color=col, label=prof)

    # Reference physical walls on panel 1
    if blocks_all:
        b_arr = np.array(blocks_all, dtype=np.float64)
        vac_wall = (b_arr / 10.0) * (math.log10(0.235) + math.log10(0.374))
        par_wall = b_arr * math.log10(0.578)
        ft_wall = b_arr * math.log10(0.918)
        axes[0, 0].plot(phys_all, vac_wall, linestyle=":", color="#475569", lw=1.2, label="Vacuum wall")
        axes[0, 0].plot(phys_all, par_wall, linestyle="--", color="#94a3b8", lw=1.2, label="0.578^B parity wall")
        axes[0, 0].plot(phys_all, ft_wall, linestyle="-.", color="#64748b", lw=1.2, label="0.918^B non-FT prep")

    _style_axis(axes[0, 0], "1. Factorized log10 Clean Yield vs Qubits", "Physical qubits (8B)", "log10 P(clean)")
    _style_axis(axes[0, 1], "2. Non-CCZ Witness <K_v> vs Blocks", "Blocks B", "Mean <K_v>")
    _style_axis(axes[1, 0], "3. Cond. Per-Block Parity Pass vs Blocks", "Blocks B", "Pass rate (%)")
    _style_axis(axes[1, 1], "4. Scaling Latency vs Blocks", "Blocks B", "ms / shot / block")
    for ax in axes.flat:
        ax.legend(fontsize=7.3, frameon=True, facecolor="white")
    return fig


def render_precision_diff_dashboard(report: Dict[str, Any]) -> Figure:
    """3-panel (1x3) fp32 vs fp64 drift & log-probability underflow audit dashboard."""
    rows = report.get("rows", [])
    audit = report.get("deterministic_amplitude_audit", {})
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=120, constrained_layout=True, facecolor="white")
    fig.suptitle(
        f"Precision Drift & Underflow Audit — {report.get('topology', '?')} "
        f"({report.get('noise_profile', '?')} | seed={report.get('seed', 42)})",
        fontsize=12.0, fontweight="bold", color=PALETTE["navy"],
    )

    bs = [int(r["blocks"]) for r in rows]
    mean_lp = [float(r["mean_log_prob_fp64"]) for r in rows]
    min_lp = [float(r["min_log_prob_fp64"]) for r in rows]
    uf32 = [float(r["fp32_underflow_fraction"]) * 100.0 for r in rows]
    t32 = [float(r["fp32_wall_s"]) for r in rows]
    t64 = [float(r["fp64_wall_s"]) for r in rows]

    # Panel 1: fp64 log-prob vs fp32 underflow wall
    axes[0].plot(bs, mean_lp, marker="o", lw=2.0, color=PALETTE["teal"], label="Mean ln P (fp64)")
    axes[0].plot(bs, min_lp, marker="s", lw=1.6, linestyle="--", color=PALETTE["blue"], label="Min ln P (fp64)")
    axes[0].axhline(FP32_UNDERFLOW_LOG_THRESHOLD, color=PALETTE["rose"], linestyle=":", lw=1.8,
                    label=f"fp32 underflow ({FP32_UNDERFLOW_LOG_THRESHOLD:.1f})")
    for b, ml, u in zip(bs, mean_lp, uf32):
        axes[0].annotate(f"fp32 UF:\n{u:.0f}%", (b, ml), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=7.0, color=PALETTE["rose"])
    _style_axis(axes[0], "1. Log-Probability vs fp32 Underflow Wall", "Blocks B", "ln P(x) (float64)")
    axes[0].legend(fontsize=7.3, frameon=True, facecolor="white")

    # Panel 2: fp32 vs fp64 wall time
    x = np.arange(len(bs))
    axes[1].bar(x - 0.18, t32, width=0.35, color=PALETTE["teal"], label="fp32 (PyQrack)")
    axes[1].bar(x + 0.18, t64, width=0.35, color=PALETTE["violet"], label="fp64 (FPPOW=6 / NumPy)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"B={b}\n({8*b}q)" for b in bs], fontsize=8)
    _style_axis(axes[1], "2. Runtime: fp32 vs fp64", "", "Wall time (s)")
    axes[1].legend(fontsize=7.5, frameon=True, facecolor="white")

    # Panel 3: Deterministic Amplitude Audit KPI Card
    ax3 = axes[2]
    ax3.set_facecolor(PALETTE["bg"])
    ax3.axis("off")
    ax3.set_title("3. Deterministic 2-Block Audit", fontsize=10.5, fontweight="bold", color=PALETTE["navy"], pad=7)
    lines = [
        ("State Overlap", f"{audit.get('state_overlap', 0.0):.8f}"),
        ("Max Phase Drift", f"{audit.get('max_amplitude_phase_drift_rad', 0.0):.3e} rad"),
        ("Max Prob Abs Diff", f"{audit.get('max_prob_abs_diff', 0.0):.3e}"),
        ("fp64 Underflows", str(sum(int(r.get("fp64_underflow_count", 0)) for r in rows))),
        ("fp32 UF @ max B", f"{uf32[-1]:.0f}%" if uf32 else "n/a"),
    ]
    y_cur = 0.84
    for k, v in lines:
        ax3.text(0.05, y_cur, k, fontsize=9.0, fontweight="bold", color=PALETTE["slate"], transform=ax3.transAxes)
        ax3.text(0.95, y_cur, v, fontsize=9.0, ha="right", family="monospace", color=PALETTE["navy"], transform=ax3.transAxes)
        ax3.plot([0.05, 0.95], [y_cur - 0.04, y_cur - 0.04], color=PALETTE["grid"], lw=0.8, transform=ax3.transAxes)
        y_cur -= 0.16

    return fig


def format_report_summary(report: Dict[str, Any]) -> str:
    """Format a concise multi-line KPI summary for any workbench run mode."""
    mode = str(report.get("mode", "unknown"))
    if mode == "single_run":
        ginfo = report.get("graph", {})
        meta = report.get("metadata", {})
        metrics = report.get("metrics", {})
        eb = metrics.get("error_budget", {})
        ly = metrics.get("log_yield_budget", {})
        wit = metrics.get("local_hgs_witnesses", {})
        mem_val = eb.get("peak_worker_memory_mb")
        mem_str = _format_mem_mb(float(mem_val)) if mem_val is not None else "n/a"
        surv = ly.get("per_block_survival_rate")
        if surv is None:
            surv = ly.get("mean_block_survival_rate")
        surv_str = f"{float(surv) * 100.0:.2f}%" if surv is not None else "n/a"
        ppass = ly.get("conditioned_per_block_parity_pass")
        ppass_str = f"{float(ppass) * 100.0:.2f}%" if ppass is not None else "n/a"
        mw = wit.get("mean_witness")
        mw_str = f"{float(mw):.4f}" if mw is not None else "n/a"
        y_log = ly.get("log10_clean_yield")
        y_str = f"{float(y_log):.2f}" if y_log is not None else "n/a"
        dev = "GPU/hybrid" if meta.get("effective_is_gpu") else "CPU-pinned"
        shots = meta.get("n_shots", report.get("shots", "?"))
        return "\n".join([
            f"[single_run] {ginfo.get('name', '?')} ({ginfo.get('num_physical_qubits', '?')}q phys / {ginfo.get('num_logical_qubits', '?')}q log)",
            f"  Backend   : {meta.get('backend', '?')} ({meta.get('window_qubits', '?')}q, {dev}) | shots={shots}",
            f"  Perf      : wall={float(eb.get('wall_s', 0.0)):.3f} s | {float(eb.get('shots_per_s', 0.0)):.2f} shots/s | {float(eb.get('ms_per_shot_per_block', 0.0)):.3f} ms/shot/blk | RAM={mem_str}",
            f"  Physics   : survival={surv_str} | cond_parity_pass={ppass_str} | mean <K_v>={mw_str} | log10(Y)={y_str}",
        ])

    if mode == "seam_compare":
        ginfo = report.get("graph", {})
        rows = report.get("rows", [])
        lines = [
            f"[seam_compare] {ginfo.get('name', '?')} ({ginfo.get('num_physical_qubits', '?')}q phys | bond_dim={report.get('bond_dim', '?')} | shots={report.get('shots', '?')})",
        ]
        for r in rows:
            eb = r.get("metrics", {}).get("error_budget", {})
            wit = r.get("metrics", {}).get("local_hgs_witnesses", {}).get("non_ccz_witness_mean")
            tvd = r.get("metrics", {}).get("sliding_pair_6lq", {}).get("mean_tvd")
            wit_s = f"{float(wit):.4f}" if wit is not None else "n/a"
            tvd_s = f"{float(tvd):.4f}" if tvd is not None else "n/a"
            lines.append(
                f"  {r.get('noise', '?'):18s} | {r.get('backend', '?'):16s} | "
                f"<K_v>={wit_s} | TVD={tvd_s} | {float(eb.get('ms_per_shot_per_block', 0.0)):.3f} ms/shot/blk"
            )
        return "\n".join(lines)

    if mode == "ablate":
        rows = report.get("rows", [])
        profs = list(dict.fromkeys(r.get("profile", "?") for r in rows))
        blks = sorted(set(int(r.get("blocks", 0)) for r in rows))
        lines = [
            f"[ablate] topology={report.get('topology', '?')} | fppow={report.get('fppow', 5)} | shots={report.get('shots', '?')} | blocks={blks} | profiles={profs}",
        ]
        if blks:
            max_b = max(blks)
            for r in rows:
                if int(r.get("blocks", 0)) == max_b:
                    ly = r.get("metrics", {}).get("log_yield_budget", {})
                    eb = r.get("metrics", {}).get("error_budget", {})
                    lines.append(
                        f"  B={max_b} ({r.get('physical_qubits', '?')}q) | {r.get('profile', '?'):18s} | "
                        f"log10(Y)={float(ly.get('log10_clean_yield', 0.0)):.2f} | "
                        f"{float(eb.get('ms_per_shot_per_block', 0.0)):.3f} ms/shot/blk"
                    )
        return "\n".join(lines)

    if mode == "precision_diff":
        rows = report.get("rows", [])
        audit = report.get("deterministic_amplitude_audit", {})
        lines = [
            f"[precision_diff] topology={report.get('topology', '?')} | noise={report.get('noise_profile', '?')} | seed={report.get('seed', '?')}",
            f"  2-block audit: overlap={float(audit.get('state_overlap', 0.0)):.8f} | max_phase_drift={float(audit.get('max_amplitude_phase_drift_rad', 0.0)):.3e} rad",
        ]
        for r in rows:
            lines.append(
                f"  B={r.get('blocks', '?')} | mean lnP={float(r.get('mean_log_prob_fp64', 0.0)):.2f} | "
                f"fp32 UF={float(r.get('fp32_underflow_fraction', 0.0)) * 100.0:.1f}% | "
                f"fp64 UF={int(r.get('fp64_underflow_count', 0))}"
            )
        return "\n".join(lines)

    return f"[{mode}] completed ({len(report)} keys)"


# ---------------------------------------------------------------------------
# 3. Interactive ipywidgets Workbench (SqualWorkbench)
# ---------------------------------------------------------------------------


class SqualWorkbench:
    """Interactive Jupyter/Colab dashboard controlling all architecture.squal tunables."""

    def __init__(self, *, default_preset: str = "Sqale-80 Baseline (1D 10-blk, 12q)") -> None:
        import ipywidgets as W

        self._W = W
        self._updating = False
        self._displayed = False
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_figure: Optional[Figure] = None
        self.last_topology_figure: Optional[Figure] = None

        # ---- Preset bar ----
        preset_btns = []
        for label in PRESETS:
            b = W.Button(description=label, layout=W.Layout(width="auto", margin="2px 4px 2px 0"))
            b.on_click(lambda _btn, name=label: self.apply_preset(name))
            preset_btns.append(b)
        self.preset_bar = W.Box(preset_btns, layout=W.Layout(flex_flow="row wrap", margin="0 0 6px 0"))

        # ---- Tab 1: Topology & Size ----
        self.w_topology = W.Dropdown(
            options=["chain_1d", "ring_1d", "ladder_2xN", "grid_2d", "separable"],
            value="chain_1d", description="Topology:", style={"description_width": "110px"},
        )
        self.w_blocks = W.IntSlider(
            value=10, min=2, max=100, step=1, description="Blocks B:",
            continuous_update=False, style={"description_width": "110px"},
        )
        self.w_rows = W.IntSlider(
            value=2, min=2, max=10, step=1, description="Grid rows R:",
            continuous_update=False, style={"description_width": "110px"},
        )
        self.w_cols = W.IntSlider(
            value=5, min=2, max=10, step=1, description="Grid cols C:",
            continuous_update=False, style={"description_width": "110px"},
        )
        self.w_primitive = W.Dropdown(
            options=list(SEAM_PRIMITIVES.keys()), value="hgs_seam",
            description="Seam prim:", style={"description_width": "110px"},
        )
        self.w_mcr_moves = W.IntSlider(
            value=3, min=0, max=6, step=1, description="MCR moves:",
            continuous_update=False, style={"description_width": "110px"},
        )

        # ---- Tab 2: Patching & Compute ----
        self.w_backend = W.Dropdown(
            options=["auto"] + list(BACKEND_NAMES), value="exact_12q",
            description="Backend:", style={"description_width": "125px"},
        )
        self.w_window_qubits = W.IntSlider(
            value=12, min=8, max=32, step=1, description="Window qubits:",
            continuous_update=False, style={"description_width": "125px"},
        )
        self.w_max_patch_blocks = W.Dropdown(
            options=[("1 block (8q)", 1), ("2 blocks (16q)", 2)], value=2,
            description="Patch size:", style={"description_width": "125px"},
        )
        self.w_bond_dim = W.IntSlider(
            value=4, min=1, max=16, step=1, description="Bridge bond_dim:",
            continuous_update=False, style={"description_width": "125px"},
        )
        self.w_fppow = W.Dropdown(
            options=[("5 (fp32)", 5), ("6 (fp64)", 6)], value=5,
            description="Precision:", style={"description_width": "125px"},
        )
        self.w_gpu = W.Checkbox(value=False, description="Request GPU (auto-guarded ≤20q → CPU)", indent=False)
        self.w_shots = W.BoundedIntText(
            value=200, min=1, max=200000, step=10, description="Shots:",
            style={"description_width": "125px"},
        )
        self.w_workers = W.BoundedIntText(
            value=0, min=0, max=64, step=1, description="Workers (0=auto):",
            style={"description_width": "125px"},
        )
        self.w_seed = W.BoundedIntText(
            value=1001, min=0, max=2**31 - 1, step=1, description="Seed:",
            style={"description_width": "125px"},
        )
        self.w_track_logp = W.Checkbox(value=True, description="Track fp64 log P(x)", indent=False)
        self.w_legacy_xeb = W.Checkbox(value=False, description="Enable legacy NL-XEB (chain B≤20)", indent=False)

        # ---- Tab 3: Noise & Ablations ----
        self.w_noise_profile = W.Dropdown(
            options=list(NOISE_PROFILES), value="full_sqale80",
            description="Profile:", style={"description_width": "125px"},
        )
        self.w_cz_inf = W.FloatSlider(value=0.012, min=0.0, max=0.1, step=0.001, readout_format=".3f",
                                      description="cz_infidelity:", continuous_update=False, style={"description_width": "125px"})
        self.w_cz_zbias = W.FloatSlider(value=2.0, min=0.5, max=10.0, step=0.25, readout_format=".2f",
                                        description="cz_z_bias:", continuous_update=False, style={"description_width": "125px"})
        self.w_prep_surv = W.FloatSlider(value=0.235, min=0.05, max=1.0, step=0.005, readout_format=".3f",
                                         description="prep_survival_80:", continuous_update=False, style={"description_width": "125px"})
        self.w_mcr_surv = W.FloatSlider(value=0.374, min=0.05, max=1.0, step=0.005, readout_format=".3f",
                                        description="mcr_survival_80:", continuous_update=False, style={"description_width": "125px"})
        self.w_ram_m = W.FloatSlider(value=0.972, min=0.5, max=1.0, step=0.002, readout_format=".3f",
                                     description="ramsey_moved:", continuous_update=False, style={"description_width": "125px"})
        self.w_ram_s = W.FloatSlider(value=0.982, min=0.5, max=1.0, step=0.002, readout_format=".3f",
                                     description="ramsey_spectator:", continuous_update=False, style={"description_width": "125px"})
        self.w_ro_flip = W.FloatSlider(value=0.0235, min=0.0, max=0.1, step=0.001, readout_format=".4f",
                                       description="readout_flip_prob:", continuous_update=False, style={"description_width": "125px"})
        self.w_rz_err = W.FloatSlider(value=0.0018, min=0.0, max=0.02, step=0.0002, readout_format=".4f",
                                      description="single_q_rz_err:", continuous_update=False, style={"description_width": "125px"})
        self.w_th_alpha = W.FloatSlider(value=3.0, min=0.0, max=8.0, step=0.1, readout_format=".1f",
                                        description="thermal_alpha:", continuous_update=False, style={"description_width": "125px"})
        self.w_th_loss = W.FloatSlider(value=0.0032, min=0.0, max=0.02, step=0.0004, readout_format=".4f",
                                       description="thermal_cz_loss:", continuous_update=False, style={"description_width": "125px"})
        self.w_th_sig = W.FloatSlider(value=0.55, min=0.0, max=1.5, step=0.05, readout_format=".2f",
                                      description="thermal_shot_sig:", continuous_update=False, style={"description_width": "125px"})
        self.w_seam_pauli = W.Checkbox(value=True, description="seam_pauli_enabled", indent=False)
        self.w_kick = W.Checkbox(value=True, description="early_loss_kick_enabled", indent=False)
        self.w_ft_prep = W.Checkbox(value=False, description="ideal_ft_prep", indent=False)
        self.w_twirl = W.Checkbox(value=False, description="pauli_twirl", indent=False)
        self.w_imp_surv = W.Checkbox(value=False, description="importance_survival", indent=False)

        # ---- Tab 4: Campaign Mode ----
        self.w_run_mode = W.ToggleButtons(
            options=[
                ("Single Run", "single_run"),
                ("Seam Compare", "seam_compare"),
                ("Noise Ablation", "ablate"),
                ("Precision Diff", "precision_diff"),
            ],
            value="single_run",
            description="Mode:",
        )
        self.w_cmp_backends = W.SelectMultiple(
            options=["exact_24q", "hard_cut", "mean_field_loom", "ghost_loom", "qrack_bridge"],
            value=("exact_24q", "hard_cut", "mean_field_loom", "ghost_loom", "qrack_bridge"),
            description="Backends:",
            rows=5,
            style={"description_width": "110px"},
        )
        self.w_cmp_noises = W.SelectMultiple(
            options=list(NOISE_PROFILES),
            value=("noiseless", "zero_loss"),
            description="Noises:",
            rows=4,
            style={"description_width": "110px"},
        )
        self.w_ablate_blocks = W.Text(
            value="10,20,40,60,100", description="Block list:", style={"description_width": "110px"}
        )
        self.w_ablate_profiles = W.SelectMultiple(
            options=list(NOISE_PROFILES),
            value=("full_sqale80", "zero_loss", "zero_loss_ft_prep", "pauli_twirled"),
            description="Profiles:",
            rows=5,
            style={"description_width": "110px"},
        )
        self.w_out_dir = W.Text(value="records/squal_ui", description="Export dir:", style={"description_width": "110px"})

        # ---- Tabs ----
        tab1 = W.VBox([
            W.HBox([self.w_topology, self.w_primitive]),
            W.HBox([self.w_blocks, self.w_mcr_moves]),
            W.HBox([self.w_rows, self.w_cols]),
        ])
        tab2 = W.VBox([
            W.HBox([self.w_backend, self.w_window_qubits]),
            W.HBox([self.w_max_patch_blocks, self.w_bond_dim]),
            W.HBox([self.w_fppow, self.w_gpu]),
            W.HBox([self.w_shots, self.w_workers, self.w_seed]),
            W.HBox([self.w_track_logp, self.w_legacy_xeb]),
        ])
        tab3 = W.VBox([
            self.w_noise_profile,
            W.HBox([self.w_cz_inf, self.w_cz_zbias, self.w_prep_surv]),
            W.HBox([self.w_mcr_surv, self.w_ram_m, self.w_ram_s]),
            W.HBox([self.w_ro_flip, self.w_rz_err, self.w_th_alpha]),
            W.HBox([self.w_th_loss, self.w_th_sig]),
            W.HBox([self.w_seam_pauli, self.w_kick, self.w_ft_prep, self.w_twirl, self.w_imp_surv]),
        ])
        tab4 = W.VBox([
            self.w_run_mode,
            W.HBox([self.w_cmp_backends, self.w_cmp_noises]),
            W.HBox([self.w_ablate_blocks, self.w_ablate_profiles]),
            self.w_out_dir,
        ])
        self.tabs = W.Tab(children=[tab1, tab2, tab3, tab4])
        for i, title in enumerate(("Topology & Size", "Patching & Compute", "Noise & Ablations", "Campaign Mode")):
            self.tabs.set_title(i, title)

        # ---- Status, Actions & Outputs ----
        self.w_status = W.HTML(value="")
        self.btn_run = W.Button(description="Run Simulation", button_style="primary", icon="play")
        self.btn_refresh = W.Button(description="Refresh Topology", icon="refresh")
        self.btn_export = W.Button(description="Export JSON + PNGs", button_style="success", icon="download")
        self.action_bar = W.HBox([self.btn_run, self.btn_refresh, self.btn_export], layout=W.Layout(margin="8px 0"))

        self.out_topo = W.Output()
        self.out_log = W.Output()
        self.out_results = W.Output()

        self.btn_run.on_click(lambda _b: self._on_run_clicked())
        self.btn_refresh.on_click(lambda _b: self.refresh_topology_view())
        self.btn_export.on_click(lambda _b: self._on_export_clicked())

        self.w_noise_profile.observe(self._on_profile_changed, names="value")
        for w in (
            self.w_topology, self.w_blocks, self.w_rows, self.w_cols, self.w_primitive,
            self.w_mcr_moves, self.w_backend, self.w_window_qubits, self.w_max_patch_blocks,
            self.w_bond_dim, self.w_fppow, self.w_gpu,
        ):
            w.observe(self._on_layout_changed, names="value")

        self.root = W.VBox([
            W.HTML(
                "<div style='padding:8px 12px;background:#0f172a;color:#f8fafc;border-radius:6px;margin-bottom:6px;'>"
                "<b>architecture.squal Interactive Workbench</b> — "
                "Configure [[8,3,2]] topology, patching, stitchers, precision & noise, then run & inspect live dashboards."
                "</div>"
            ),
            self.preset_bar,
            self.tabs,
            self.w_status,
            self.action_bar,
            self.out_topo,
            self.out_log,
            self.out_results,
        ])

        if default_preset in PRESETS:
            self.apply_preset(default_preset, refresh=False)
        else:
            self._sync_visibility()
            self._update_status_banner()

    def _sync_visibility(self) -> None:
        topo = self.w_topology.value
        is_grid = topo == "grid_2d"
        is_lad = topo == "ladder_2xN"
        self.w_rows.disabled = not is_grid
        self.w_cols.disabled = not (is_grid or is_lad)
        self.w_blocks.disabled = is_grid or is_lad

    def _on_profile_changed(self, _change: Any) -> None:
        if self._updating:
            return
        self._apply_noise_profile(self.w_noise_profile.value)
        self._update_status_banner()

    def _apply_noise_profile(self, name: str) -> None:
        p = make_noise_profile(name)
        prev = self._updating
        self._updating = True
        try:
            self.w_cz_inf.value = float(p.cz_infidelity)
            self.w_cz_zbias.value = float(p.cz_z_bias)
            self.w_prep_surv.value = float(p.prep_survival_80)
            self.w_mcr_surv.value = float(p.mcr_survival_80)
            self.w_ram_m.value = float(p.ramsey_moved)
            self.w_ram_s.value = float(p.ramsey_spectator)
            self.w_ro_flip.value = float(p.readout_flip_prob)
            self.w_rz_err.value = float(p.single_qubit_rz_error)
            self.w_th_alpha.value = float(p.thermal_alpha)
            self.w_th_loss.value = float(p.thermal_cz_loss_prob)
            self.w_th_sig.value = float(p.thermal_shot_sigma)
            self.w_seam_pauli.value = bool(p.seam_pauli_enabled)
            self.w_kick.value = bool(p.early_loss_kick_enabled)
            self.w_ft_prep.value = bool(p.ideal_ft_prep)
            self.w_twirl.value = bool(p.pauli_twirl)
            self.w_imp_surv.value = bool(p.importance_survival)
        finally:
            self._updating = prev

    def _on_layout_changed(self, _change: Any) -> None:
        if self._updating:
            return
        self._sync_visibility()
        self._update_status_banner()
        if self._displayed:
            self.refresh_topology_view()

    def apply_preset(self, name: str, *, refresh: bool = True) -> None:
        """Apply a named configuration preset coherently."""
        cfg = PRESETS[name]
        self._updating = True
        try:
            self.w_topology.value = cfg["topology"]
            self.w_rows.value = int(cfg["rows"])
            self.w_cols.value = int(cfg["cols"])
            self.w_blocks.value = int(cfg["blocks"])
            self.w_primitive.value = cfg["primitive"]
            self.w_backend.value = cfg["backend"]
            self.w_window_qubits.value = int(cfg["window_qubits"])
            self.w_max_patch_blocks.value = int(cfg["max_patch_blocks"])
            self.w_bond_dim.value = int(cfg["bond_dim"])
            self.w_fppow.value = int(cfg["fppow"])
            self.w_noise_profile.value = cfg["noise_profile"]
            self._apply_noise_profile(cfg["noise_profile"])
            self.w_shots.value = int(cfg["shots"])
            self.w_run_mode.value = cfg["run_mode"]
        finally:
            self._updating = False
        self._sync_visibility()
        self._update_status_banner()
        if refresh:
            self.refresh_topology_view()

    def build_graph(self) -> BlockGraph:
        """Construct the active BlockGraph from current widgets."""
        topo = self.w_topology.value
        prim = self.w_primitive.value
        if topo == "grid_2d":
            g = build_topology(topo, shape=f"{int(self.w_rows.value)}x{int(self.w_cols.value)}", primitive=prim)
        elif topo == "ladder_2xN":
            g = build_topology(topo, shape=f"2x{int(self.w_cols.value)}", primitive=prim)
        else:
            b = max(3 if topo == "ring_1d" else 2, int(self.w_blocks.value))
            g = build_topology(topo, blocks=b, primitive=prim)
        if g.mcr_moves != int(self.w_mcr_moves.value):
            import dataclasses
            g = dataclasses.replace(g, mcr_moves=int(self.w_mcr_moves.value))
        return g

    def build_noise(self) -> SqaleNoiseParams:
        """Construct the active SqaleNoiseParams from current noise sliders & toggles."""
        return SqaleNoiseParams(
            cz_infidelity=float(self.w_cz_inf.value),
            cz_z_bias=float(self.w_cz_zbias.value),
            prep_survival_80=float(self.w_prep_surv.value),
            mcr_survival_80=float(self.w_mcr_surv.value),
            ramsey_moved=float(self.w_ram_m.value),
            ramsey_spectator=float(self.w_ram_s.value),
            readout_flip_prob=float(self.w_ro_flip.value),
            single_qubit_rz_error=float(self.w_rz_err.value),
            thermal_alpha=float(self.w_th_alpha.value),
            thermal_cz_loss_prob=float(self.w_th_loss.value),
            thermal_shot_sigma=float(self.w_th_sig.value),
            seam_pauli_enabled=bool(self.w_seam_pauli.value),
            early_loss_kick_enabled=bool(self.w_kick.value),
            ft_prep=bool(self.w_ft_prep.value),
            ideal_ft_prep=bool(self.w_ft_prep.value),
            pauli_twirl=bool(self.w_twirl.value),
            importance_survival=bool(self.w_imp_surv.value),
        )

    def get_config(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of all active widget settings."""
        g = self.build_graph()
        return {
            "graph": g.to_dict(),
            "backend": self.w_backend.value,
            "window_qubits": int(self.w_window_qubits.value),
            "max_patch_blocks": int(self.w_max_patch_blocks.value),
            "bond_dim": int(self.w_bond_dim.value),
            "fppow": int(self.w_fppow.value),
            "is_gpu": bool(self.w_gpu.value),
            "shots": int(self.w_shots.value),
            "workers": int(self.w_workers.value),
            "seed": int(self.w_seed.value),
            "track_log_probs": bool(self.w_track_logp.value),
            "legacy_xeb": bool(self.w_legacy_xeb.value),
            "noise_profile": self.w_noise_profile.value,
            "noise": self.build_noise().to_dict(),
            "run_mode": self.w_run_mode.value,
            "export_dir": self.w_out_dir.value,
        }

    def _update_status_banner(self) -> None:
        g = self.build_graph()
        w_req = int(self.w_window_qubits.value) if self.w_backend.value == "sliding_window" else None
        route = route_backend_and_device(
            g, self.w_backend.value, is_gpu=bool(self.w_gpu.value),
            window_qubits=w_req, max_patch_blocks=int(self.w_max_patch_blocks.value),
        )
        pmeta = precision_metadata(int(self.w_fppow.value), int(route["window_qubits"]))
        dev = "GPU/hybrid" if route["effective_is_gpu"] else "CPU-pinned"
        self.w_status.value = (
            "<div style='padding:6px 10px;background:#f1f5f9;border-left:4px solid #0d9488;"
            "font-family:monospace;font-size:12px;color:#0f172a;border-radius:3px;'>"
            f"<b>{g.name}</b> | {g.num_blocks} blks ({g.num_physical_qubits}q phys / {g.num_logical_qubits}q log) "
            f"| seams={len(g.edges)} | min_exact_W={route['schedule'].min_exact_window_blocks} "
            f"({route['schedule'].min_exact_window_qubits}q) → "
            f"<b>{route['backend']}</b> ({route['window_qubits']}q, {_format_mem_mb(pmeta['window_mb'])} "
            f"{pmeta['precision_label']}, <b>{dev}</b>) | {route['routing_reason']}"
            "</div>"
        )

    def refresh_topology_view(self) -> Figure:
        """Render and display the live topology, patching, frontier & seam-mask figure."""
        from IPython.display import clear_output, display

        g = self.build_graph()
        w_req = int(self.w_window_qubits.value) if self.w_backend.value == "sliding_window" else None
        if self.last_topology_figure is not None:
            plt.close(self.last_topology_figure)
        fig = render_topology_and_patching_figure(
            g,
            self.w_backend.value,
            window_qubits=w_req,
            max_patch_blocks=int(self.w_max_patch_blocks.value),
            bond_dim=int(self.w_bond_dim.value),
            fppow=int(self.w_fppow.value),
            is_gpu=bool(self.w_gpu.value),
            primitive=self.w_primitive.value,
        )
        plt.close(fig)
        self.last_topology_figure = fig
        with self.out_topo:
            clear_output(wait=True)
            display(fig)
        return fig

    def run_current(self, *, display_output: bool = False) -> Tuple[Dict[str, Any], Figure]:
        """Execute the currently configured simulation mode and render its dashboard figure."""
        mode = self.w_run_mode.value
        g = self.build_graph()
        noise = self.build_noise()
        shots = int(self.w_shots.value)
        workers = int(self.w_workers.value)
        seed = int(self.w_seed.value)
        fppow = int(self.w_fppow.value)
        bond_dim = int(self.w_bond_dim.value)
        mpb = int(self.w_max_patch_blocks.value)
        is_gpu = bool(self.w_gpu.value)
        w_req = int(self.w_window_qubits.value) if self.w_backend.value == "sliding_window" else None

        if mode == "single_run":
            batch = run_batch_parallel(
                g, self.w_backend.value, noise, shots,
                fppow=fppow, seed=seed, workers=workers, is_gpu=is_gpu,
                bond_dim=bond_dim, window_qubits=w_req, max_patch_blocks=mpb,
                track_log_probs=bool(self.w_track_logp.value),
            )
            metrics = evaluate_all_metrics(batch, g, noise, legacy_xeb=bool(self.w_legacy_xeb.value))
            report: Dict[str, Any] = {
                "mode": "single_run",
                "graph": g.to_dict(),
                "noise": noise.to_dict(),
                "metadata": batch.metadata,
                "metrics": metrics,
            }
            fig = render_run_dashboard(batch, g, noise, metrics)

        elif mode == "seam_compare":
            b_list = list(self.w_cmp_backends.value) or ["exact_24q", "hard_cut", "qrack_bridge"]
            n_list = list(self.w_cmp_noises.value) or ["noiseless"]
            rows = []
            for prof in n_list:
                np_obj = make_noise_profile(prof)
                ref_margs = None
                for bname in b_list:
                    batch = run_batch_parallel(
                        g, bname, np_obj, shots,
                        fppow=fppow, seed=seed, workers=workers, is_gpu=is_gpu,
                        bond_dim=bond_dim, max_patch_blocks=mpb,
                    )
                    is_ref = ref_margs is None and bname.startswith("exact_")
                    m = evaluate_all_metrics(
                        batch, g, np_obj,
                        reference_marginals=ref_margs if not is_ref else None,
                        include_pair_hists=is_ref,
                        legacy_xeb=bool(self.w_legacy_xeb.value),
                    )
                    if is_ref:
                        ref_margs = m["sliding_pair_6lq"].pop("hists", None)
                        m["sliding_pair_6lq"]["mean_tvd"] = 0.0
                        m["sliding_pair_6lq"]["mean_fidelity"] = 1.0
                    rows.append({"noise": prof, "backend": bname, "metadata": batch.metadata, "metrics": m})
            report = {"mode": "seam_compare", "graph": g.to_dict(), "shots": shots, "bond_dim": bond_dim, "rows": rows}
            fig = render_seam_compare_dashboard(report)

        elif mode == "ablate":
            b_nums = [int(x.strip()) for x in self.w_ablate_blocks.value.split(",") if x.strip()]
            profs = list(self.w_ablate_profiles.value) or ["full_sqale80", "zero_loss"]
            rows = []
            for b in b_nums:
                gb = build_topology(self.w_topology.value, blocks=b, primitive=self.w_primitive.value)
                for prof in profs:
                    np_obj = make_noise_profile(prof)
                    batch = run_batch_parallel(
                        gb, self.w_backend.value, np_obj, shots,
                        fppow=fppow, seed=seed + 97 * b, workers=workers, is_gpu=is_gpu,
                        bond_dim=bond_dim, window_qubits=w_req, max_patch_blocks=mpb,
                        track_log_probs=bool(self.w_track_logp.value),
                    )
                    m = evaluate_all_metrics(batch, gb, np_obj, legacy_xeb=bool(self.w_legacy_xeb.value))
                    rows.append({
                        "blocks": b, "physical_qubits": gb.num_physical_qubits,
                        "logical_qubits": gb.num_logical_qubits, "profile": prof, "metrics": m,
                    })
            report = {"mode": "ablate", "topology": self.w_topology.value, "fppow": fppow, "shots": shots, "rows": rows}
            fig = render_ablation_dashboard(report)

        elif mode == "precision_diff":
            b_nums = [int(x.strip()) for x in self.w_ablate_blocks.value.split(",") if x.strip()]
            w_p = int(self.w_window_qubits.value) if int(self.w_window_qubits.value) >= 12 else 12
            report = run_precision_diff(
                self.w_topology.value, b_nums, shots=shots, seed=seed,
                noise_profile=self.w_noise_profile.value, window_qubits=w_p,
            )
            report["mode"] = "precision_diff"
            fig = render_precision_diff_dashboard(report)

        else:
            raise ValueError(f"Unknown run_mode: {mode!r}")

        if self.last_figure is not None:
            plt.close(self.last_figure)
        plt.close(fig)
        self.last_result = report
        self.last_figure = fig

        if display_output:
            from IPython.display import clear_output, display
            with self.out_results:
                clear_output(wait=True)
                display(fig)
        return report, fig

    def _on_run_clicked(self) -> None:
        from IPython.display import clear_output

        self.btn_run.disabled = True
        with self.out_log:
            clear_output(wait=True)
            print(f"Running mode='{self.w_run_mode.value}' ...")
        try:
            self.refresh_topology_view()
            report, _ = self.run_current(display_output=True)
            with self.out_log:
                clear_output(wait=True)
                print(format_report_summary(report))
        except Exception:  # noqa: BLE001
            with self.out_log:
                clear_output(wait=True)
                print(traceback.format_exc())
        finally:
            self.btn_run.disabled = False

    def export_outputs(self, out_dir: Optional[str] = None) -> Dict[str, str]:
        """Save topology figure, results dashboard PNG, and JSON report to ``out_dir``."""
        target = Path(out_dir or self.w_out_dir.value)
        target.mkdir(parents=True, exist_ok=True)
        saved: Dict[str, str] = {}
        if self.last_topology_figure is None:
            g = self.build_graph()
            w_req = int(self.w_window_qubits.value) if self.w_backend.value == "sliding_window" else None
            self.last_topology_figure = render_topology_and_patching_figure(
                g, self.w_backend.value, window_qubits=w_req,
                max_patch_blocks=int(self.w_max_patch_blocks.value),
                bond_dim=int(self.w_bond_dim.value), fppow=int(self.w_fppow.value),
                is_gpu=bool(self.w_gpu.value), primitive=self.w_primitive.value,
            )
        p_topo = target / "squal_topology.png"
        self.last_topology_figure.savefig(p_topo, dpi=140, bbox_inches="tight")
        saved["topology_png"] = str(p_topo)

        if self.last_figure is not None:
            p_res = target / "squal_results.png"
            self.last_figure.savefig(p_res, dpi=140, bbox_inches="tight")
            saved["results_png"] = str(p_res)

        if self.last_result is not None:
            p_json = target / "squal_results.json"
            p_json.write_text(json.dumps(self.last_result, indent=2) + "\n", encoding="utf-8")
            saved["results_json"] = str(p_json)
        return saved

    def _on_export_clicked(self) -> None:
        from IPython.display import clear_output

        saved = self.export_outputs()
        with self.out_log:
            clear_output(wait=True)
            print("Exported:", json.dumps(saved, indent=2))

    def display(self) -> None:
        """Render the full interactive workbench UI in Jupyter / Google Colab."""
        from IPython.display import display

        self._displayed = True
        display(self.root)
        self.refresh_topology_view()
