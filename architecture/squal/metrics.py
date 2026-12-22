"""Scalable 800-qubit metrics suite and gated legacy NL-XEB comparator.

First-class observables (all O(B) or O(B^2) classical cost, zero global amplitude enumeration):
  1. ``sliding_pair_6lq_metrics``       : 64-outcome marginals on all adjacent pairs / edges.
  2. ``spatial_stabilizer_correlations``: <rho(d)> vs shortest-path graph distance d.
  3. ``factorized_log_yield_budget``    : float64 log10 clean yield & projected raw shots.
  4. ``local_hgs_stabilizer_witnesses`` : exact O(B) <K_v> witnesses + exact support rate.
  5. ``seam_truncation_error_budget``   : discarded Schmidt weight, ghost drift, memory & latency.
Legacy:
  * ``legacy_nlxeb_metrics``            : disabled by default for B > 20 or non-1D graphs.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .backends.base import ShotBatchResult
from .code_832 import (
    ERASED,
    hgs_chain_adjacent_pair_ideal_marginals,
    hgs_graph_in_support,
    hgs_support_log2_size,
)
from .decoders import decode_832_dataset
from .noise import SqaleNoiseParams
from .topology import BlockGraph


def _decode_pair_hist(blk_u: np.ndarray, blk_v: np.ndarray, *, max_erased_per_blk: int = 0) -> Tuple[np.ndarray, int]:
    """Compute empirical 64-outcome 6LQ marginal histogram for block pair (u, v)."""
    eu = blk_u == ERASED
    ev = blk_v == ERASED
    neu = eu.sum(axis=1)
    nev = ev.sum(axis=1)
    cu = np.where(eu, 0, blk_u).astype(np.uint8)
    cv = np.where(ev, 0, blk_v).astype(np.uint8)
    pu = cu.sum(axis=1) & 1
    pv = cv.sum(axis=1) & 1

    ok_u = ((neu == 0) & (pu == 0)) | ((neu == 1) & (max_erased_per_blk >= 1))
    ok_v = ((nev == 0) & (pv == 0)) | ((nev == 1) & (max_erased_per_blk >= 1))
    ok = ok_u & ok_v
    n_acc = int(ok.sum())
    if n_acc == 0:
        return np.zeros(64, dtype=np.float64), 0

    acu = cu[ok].copy()
    acv = cv[ok].copy()
    if max_erased_per_blk >= 1:
        fu = eu[ok] & (neu[ok, None] == 1)
        fv = ev[ok] & (nev[ok, None] == 1)
        acu[fu] = np.broadcast_to(pu[ok, None], acu.shape)[fu]
        acv[fv] = np.broadcast_to(pv[ok, None], acv.shape)[fv]

    x0 = acu[:, 0] ^ acu[:, 1] ^ acu[:, 2] ^ acu[:, 3]
    x1 = acu[:, 0] ^ acu[:, 1] ^ acu[:, 4] ^ acu[:, 5]
    x2 = acu[:, 0] ^ acu[:, 2] ^ acu[:, 4] ^ acu[:, 6]
    y0 = acv[:, 0] ^ acv[:, 1] ^ acv[:, 2] ^ acv[:, 3]
    y1 = acv[:, 0] ^ acv[:, 1] ^ acv[:, 4] ^ acv[:, 5]
    y2 = acv[:, 0] ^ acv[:, 2] ^ acv[:, 4] ^ acv[:, 6]
    idx = (x0 << 5) | (x1 << 4) | (x2 << 3) | (y0 << 2) | (y1 << 1) | y2
    hist = np.bincount(idx, minlength=64).astype(np.float64) / float(n_acc)
    return hist, n_acc


def sliding_pair_6lq_metrics(
    records: np.ndarray,
    graph: BlockGraph,
    *,
    ideal_marginals: Optional[Sequence[Sequence[float]]] = None,
    reference_marginals: Optional[Dict[str, Sequence[float]]] = None,
    max_erased_per_blk: int = 0,
    include_hists: bool = False,
) -> Dict[str, Any]:
    """Compute sliding-pair 6LQ marginals, TVD, fidelity, and chain-edge vs bulk degradation."""
    n_shots = records.shape[0]
    n_blocks = graph.num_blocks
    blk = records.reshape(n_shots, n_blocks, 8)

    if graph.topology_kind == "chain_1d":
        pairs: List[Tuple[int, int]] = [(k, k + 1) for k in range(n_blocks - 1)]
        if ideal_marginals is None:
            ideal_marginals = hgs_chain_adjacent_pair_ideal_marginals(n_blocks)
    elif graph.edges:
        pairs = [(e.u, e.v) for e in graph.edges]
    else:
        pairs = [(k, k + 1) for k in range(n_blocks - 1)]

    tvds: List[float] = []
    fids: List[float] = []
    edge_tvds: List[float] = []
    bulk_tvds: List[float] = []
    hists_out: Dict[str, List[float]] = {}
    accepted_counts: List[int] = []

    for i, (u, v) in enumerate(pairs):
        hist, n_acc = _decode_pair_hist(blk[:, u, :], blk[:, v, :], max_erased_per_blk=max_erased_per_blk)
        key = f"{u}-{v}"
        accepted_counts.append(n_acc)
        if include_hists:
            hists_out[key] = hist.tolist()

        ref: Optional[np.ndarray] = None
        if reference_marginals is not None and key in reference_marginals:
            ref = np.array(reference_marginals[key], dtype=np.float64)
        elif ideal_marginals is not None and i < len(ideal_marginals):
            ref = np.array(ideal_marginals[i], dtype=np.float64)

        if ref is not None and n_acc > 0:
            tvd = 0.5 * float(np.sum(np.abs(hist - ref)))
            bc = float(np.sum(np.sqrt(np.maximum(hist, 0.0) * np.maximum(ref, 0.0))))
            fid = bc * bc
            tvds.append(tvd)
            fids.append(fid)
            if i == 0 or i == len(pairs) - 1:
                edge_tvds.append(tvd)
            else:
                bulk_tvds.append(tvd)

    out: Dict[str, Any] = {
        "n_pairs": len(pairs),
        "mean_accepted_per_pair": float(np.mean(accepted_counts)) if accepted_counts else 0.0,
        "has_reference": bool(tvds),
        "mean_tvd": float(np.mean(tvds)) if tvds else None,
        "max_tvd": float(np.max(tvds)) if tvds else None,
        "mean_fidelity": float(np.mean(fids)) if fids else None,
        "min_fidelity": float(np.min(fids)) if fids else None,
        "edge_tvd": float(np.mean(edge_tvds)) if edge_tvds else None,
        "bulk_tvd": float(np.mean(bulk_tvds)) if bulk_tvds else None,
    }
    if include_hists:
        out["hists"] = hists_out
    return out


def spatial_stabilizer_correlations(
    records: np.ndarray,
    graph: BlockGraph,
    *,
    n_bootstrap: int = 200,
    seed: int = 1234,
    max_dist_report: int = 10,
) -> Dict[str, Any]:
    """Compute <rho(d)> parity-failure correlations vs shortest-path graph distance d."""
    n_shots = records.shape[0]
    n_blocks = graph.num_blocks
    blk = records.reshape(n_shots, n_blocks, 8)
    blk_alive = (blk != ERASED).all(axis=2)  # [N, B]
    clean = np.where(blk == ERASED, 0, blk).astype(np.uint8)
    blk_fail = (clean.sum(axis=2) & 1).astype(np.float64)  # [N, B], 1=fail
    all_alive = blk_alive.all(axis=1)
    n_all_alive = int(all_alive.sum())

    dists = graph.shortest_path_distances()
    pairs_by_d: Dict[int, List[Tuple[int, int]]] = {}
    for i in range(n_blocks):
        for j in range(i + 1, n_blocks):
            d = dists[i][j]
            if 1 <= d <= max_dist_report:
                pairs_by_d.setdefault(d, []).append((i, j))

    by_d: Dict[str, Dict[str, Any]] = {}
    if n_all_alive >= 5:
        conditioning = "all_alive"
        fails = blk_fail[all_alive]
        # Compute correlation matrix once on all-alive shots
        std = fails.std(axis=0)
        corr = np.eye(n_blocks, dtype=np.float64)
        for i in range(n_blocks):
            if std[i] <= 1e-12:
                continue
            for j in range(i + 1, n_blocks):
                if std[j] > 1e-12:
                    c = float(np.corrcoef(fails[:, i], fails[:, j])[0, 1])
                    corr[i, j] = corr[j, i] = c if math.isfinite(c) else 0.0
        for d, plist in sorted(pairs_by_d.items()):
            vals = [corr[i, j] for i, j in plist]
            by_d[str(d)] = {
                "mean": float(np.mean(vals)),
                "n_pairs": len(plist),
            }
    else:
        # Pairwise-alive fallback so B=100 under full_sqale80 still produces meaningful rho(d)
        conditioning = "pair_alive_fallback"
        for d, plist in sorted(pairs_by_d.items()):
            # Sample up to 64 pairs per distance for O(B) runtime at B=100
            sub = plist[:64]
            vals: List[float] = []
            for i, j in sub:
                mask = blk_alive[:, i] & blk_alive[:, j]
                if int(mask.sum()) < 5:
                    continue
                fi = blk_fail[mask, i]
                fj = blk_fail[mask, j]
                if fi.std() > 1e-12 and fj.std() > 1e-12:
                    c = float(np.corrcoef(fi, fj)[0, 1])
                    if math.isfinite(c):
                        vals.append(c)
            by_d[str(d)] = {
                "mean": float(np.mean(vals)) if vals else 0.0,
                "n_pairs": len(vals),
            }

    return {
        "conditioning": conditioning,
        "n_all_alive": n_all_alive,
        "all_alive_fraction": float(n_all_alive / n_shots) if n_shots else 0.0,
        "rho_by_distance": by_d,
        "rho_d1": by_d["1"]["mean"] if "1" in by_d else 0.0,
    }


def factorized_log_yield_budget(
    records: np.ndarray,
    graph: BlockGraph,
    noise: SqaleNoiseParams,
    log_survival_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Float64 factorized log-yield budget avoiding fp32/fp64 underflow at B=100."""
    n_shots = records.shape[0]
    n_blocks = graph.num_blocks
    blk = records.reshape(n_shots, n_blocks, 8)
    blk_alive = (blk != ERASED).all(axis=2)
    clean = np.where(blk == ERASED, 0, blk).astype(np.uint8)
    blk_pass = blk_alive & ((clean.sum(axis=2) & 1) == 0)

    emp_surv_blk = float(blk_alive.mean())
    n_alive_entries = int(blk_alive.sum())
    cond_pass_blk = float(blk_pass.sum() / n_alive_entries) if n_alive_entries > 0 else 0.0

    # Silent logical-Z error rate estimated on intact, parity-passing non-CCZ blocks (ideal x1^x2 == 0)
    non_ccz_indices = [b for b, spec in enumerate(graph.block_gates) if not spec.has_ccz]
    silent_err_cnt = 0
    silent_tot_cnt = 0
    for b in non_ccz_indices:
        m = blk_pass[:, b]
        if not np.any(m):
            continue
        cb = clean[m, b, :]
        x1 = cb[:, 0] ^ cb[:, 1] ^ cb[:, 4] ^ cb[:, 5]
        x2 = cb[:, 0] ^ cb[:, 2] ^ cb[:, 4] ^ cb[:, 6]
        silent_err_cnt += int(np.sum((x1 ^ x2) != 0))
        silent_tot_cnt += int(cb.shape[0])
    silent_z_rate = float(silent_err_cnt / silent_tot_cnt) if silent_tot_cnt > 0 else 0.0

    ln10 = math.log(10.0)
    if log_survival_weights is not None and len(log_survival_weights) > 0:
        log10_surv_total = float(np.mean(log_survival_weights)) / ln10
        surv_per_blk_eff = math.exp(float(np.mean(log_survival_weights)) / max(1, n_blocks))
    else:
        log10_surv_total = (
            n_blocks * math.log10(max(emp_surv_blk, 1e-300))
            if emp_surv_blk > 0.0
            else noise.analytical_log_survival(
                n_blocks, graph.num_seam_czs, has_mcr=(graph.mcr_moves > 0), alpha_eff=max(1.0, noise.thermal_alpha)
            )
            / ln10
        )
        surv_per_blk_eff = emp_surv_blk

    log10_pass_total = n_blocks * math.log10(max(cond_pass_blk, 1e-300)) if cond_pass_blk > 0.0 else -1e9
    log10_clean_yield = log10_surv_total + log10_pass_total
    log10_raw_shots_per_clean = -log10_clean_yield

    return {
        "empirical_per_block_survival": emp_surv_blk,
        "effective_per_block_survival": float(surv_per_blk_eff),
        "conditioned_per_block_parity_pass": cond_pass_blk,
        "silent_logical_z_error_rate_non_ccz": silent_z_rate,
        "log10_survival_total": float(log10_surv_total),
        "log10_parity_pass_total": float(log10_pass_total),
        "log10_clean_yield": float(log10_clean_yield),
        "log10_projected_raw_shots_per_clean": float(log10_raw_shots_per_clean),
        "analytical_log10_survival_baseline": float(
            noise.analytical_log_survival(
                n_blocks, graph.num_seam_czs, has_mcr=(graph.mcr_moves > 0), alpha_eff=1.0
            )
            / ln10
        ),
    }


def local_hgs_stabilizer_witnesses(records: np.ndarray, graph: BlockGraph) -> Dict[str, Any]:
    """Exact O(B) local HGS stabilizer expectations <K_v> and exact support rate (chain/ring/ladder)."""
    n_shots = records.shape[0]
    n_blocks = graph.num_blocks
    blk = records.reshape(n_shots, n_blocks, 8)
    blk_alive = (blk != ERASED).all(axis=2)
    clean = np.where(blk == ERASED, 0, blk).astype(np.uint8)
    blk_pass = blk_alive & ((clean.sum(axis=2) & 1) == 0)

    non_ccz_vals: List[float] = []
    ccz_raw_vals: List[float] = []
    ccz_norm_vals: List[float] = []
    all_norm_vals: List[float] = []
    per_block: List[Dict[str, Any]] = []

    for b, spec in enumerate(graph.block_gates):
        m = blk_pass[:, b]
        n_ok = int(m.sum())
        if n_ok == 0:
            per_block.append({"block": b, "has_ccz": spec.has_ccz, "n_acc": 0, "witness": None})
            continue
        cb = clean[m, b, :]
        x1 = cb[:, 0] ^ cb[:, 1] ^ cb[:, 4] ^ cb[:, 5]
        x2 = cb[:, 0] ^ cb[:, 2] ^ cb[:, 4] ^ cb[:, 6]
        raw_exp = float(np.mean(np.where((x1 ^ x2) == 0, 1.0, -1.0)))
        if spec.has_ccz:
            # On ideal HGS degree-3 CCZ blocks, <X1 X2> = +0.5 -> normalized witness = 2 * raw_exp (ideal +1.0)
            norm_exp = 2.0 * raw_exp
            ccz_raw_vals.append(raw_exp)
            ccz_norm_vals.append(norm_exp)
        else:
            norm_exp = raw_exp
            non_ccz_vals.append(raw_exp)
        all_norm_vals.append(norm_exp)
        per_block.append({"block": b, "has_ccz": spec.has_ccz, "n_acc": n_ok, "witness": norm_exp})

    # Exact O(B) global support membership check on chain_1d / ring_1d / ladder_2xN
    acc_mask, logical_bits, _ = decode_832_dataset(records, max_recovered_blocks=0)
    exact_supp_rate: Optional[float] = None
    exact_supp_hits = 0
    exact_supp_acc = int(acc_mask.sum())
    if exact_supp_acc > 0:
        first_check = hgs_graph_in_support(logical_bits[0], graph)
        if first_check is not None:
            hits = 1 if first_check else 0
            for i in range(1, exact_supp_acc):
                if hgs_graph_in_support(logical_bits[i], graph):
                    hits += 1
            exact_supp_hits = hits
            exact_supp_rate = float(hits / exact_supp_acc)

    return {
        "mean_witness": float(np.mean(all_norm_vals)) if all_norm_vals else None,
        "non_ccz_witness_mean": float(np.mean(non_ccz_vals)) if non_ccz_vals else None,
        "ccz_raw_mean": float(np.mean(ccz_raw_vals)) if ccz_raw_vals else None,
        "ccz_normalized_mean": float(np.mean(ccz_norm_vals)) if ccz_norm_vals else None,
        "strict_accepted_shots": exact_supp_acc,
        "exact_support_hits": exact_supp_hits,
        "exact_support_rate": exact_supp_rate,
    }


def seam_truncation_error_budget(
    batch: ShotBatchResult,
    n_blocks: int,
    peak_worker_memory_mb: Optional[float] = None,
) -> Dict[str, Any]:
    """Summarize approximation error budget, latency, throughput, and memory footprint."""
    n_shots = int(batch.records.shape[0])
    wall = max(float(batch.wall_s), 1e-9)
    shots_per_s = n_shots / wall
    ms_per_shot_per_blk = (wall * 1000.0) / max(1, n_shots * n_blocks)

    disc = batch.discarded_schmidt_weights
    trunc = batch.truncation_counts
    gd = batch.ghost_drifts
    mem_mb = peak_worker_memory_mb
    if mem_mb is None:
        mem_mb = batch.metadata.get("peak_worker_memory_mb")

    return {
        "n_shots": n_shots,
        "wall_s": round(float(batch.wall_s), 4),
        "shots_per_s": round(shots_per_s, 3),
        "ms_per_shot_per_block": round(ms_per_shot_per_blk, 4),
        "peak_worker_memory_mb": float(mem_mb) if mem_mb is not None else None,
        "mean_discarded_schmidt_weight": float(np.mean(disc)) if disc is not None and len(disc) else 0.0,
        "max_discarded_schmidt_weight": float(np.max(disc)) if disc is not None and len(disc) else 0.0,
        "cumulative_discarded_schmidt_weight": float(np.sum(disc)) if disc is not None and len(disc) else 0.0,
        "mean_truncations": float(np.mean(trunc)) if trunc is not None and len(trunc) else 0.0,
        "mean_ghost_drift": float(np.mean(gd)) if gd is not None and len(gd) else None,
    }


def legacy_nlxeb_metrics(
    records: np.ndarray,
    graph: BlockGraph,
    *,
    enabled: bool = False,
) -> Dict[str, Any]:
    """Tagged legacy uniform-support NL-XEB (disabled by default for B > 20 or non-1D graphs)."""
    if not enabled:
        return {"enabled": False, "reason": "disabled_by_default (pass --legacy-xeb)"}
    if graph.topology_kind != "chain_1d":
        return {"enabled": False, "reason": f"unsupported_topology ({graph.topology_kind}; chain_1d only)"}
    if graph.num_blocks > 20:
        return {"enabled": False, "reason": f"suppressed_for_B_gt_20 (B={graph.num_blocks})"}

    n_blocks = graph.num_blocks
    n_logical = 3 * n_blocks
    log2_s = hgs_support_log2_size(n_blocks)
    p_unif = 2.0 ** (log2_s - n_logical)
    denom = 1.0 - p_unif

    acc_mask, logical_bits, _ = decode_832_dataset(records, max_recovered_blocks=0)
    n_acc = int(acc_mask.sum())
    if n_acc == 0:
        return {"enabled": True, "accepted": 0, "supported": 0, "nlxeb": 0.0}
    n_hits = sum(1 for i in range(n_acc) if hgs_graph_in_support(logical_bits[i], graph))
    q_hat = n_hits / n_acc
    return {
        "enabled": True,
        "accepted": n_acc,
        "supported": n_hits,
        "support_fraction": q_hat,
        "nlxeb": (q_hat - p_unif) / denom,
    }


def evaluate_all_metrics(
    batch: ShotBatchResult,
    graph: BlockGraph,
    noise: SqaleNoiseParams,
    *,
    reference_marginals: Optional[Dict[str, Sequence[float]]] = None,
    include_pair_hists: bool = False,
    legacy_xeb: bool = False,
) -> Dict[str, Any]:
    """Compute all 5 scalable 800q observables plus optional gated legacy NL-XEB."""
    return {
        "sliding_pair_6lq": sliding_pair_6lq_metrics(
            batch.records,
            graph,
            reference_marginals=reference_marginals,
            include_hists=include_pair_hists,
        ),
        "spatial_correlations": spatial_stabilizer_correlations(batch.records, graph),
        "log_yield_budget": factorized_log_yield_budget(
            batch.records, graph, noise, log_survival_weights=batch.log_survival_weights
        ),
        "local_hgs_witnesses": local_hgs_stabilizer_witnesses(batch.records, graph),
        "error_budget": seam_truncation_error_budget(batch, graph.num_blocks),
        "legacy_nlxeb": legacy_nlxeb_metrics(batch.records, graph, enabled=legacy_xeb),
    }
