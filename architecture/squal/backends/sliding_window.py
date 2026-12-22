"""Elimination-schedule-driven exact sliding-window engine (12q/16q chains, 24q rings & ladders)."""

from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ..code_832 import (
    ERASED,
    LOSS_ALIVE,
    apply_mcr_noise,
    apply_seam_edge,
    measure_and_reset_qubit,
    prep_block,
    sample_shot_thermal_alpha,
)
from ..noise import SqaleNoiseParams
from ..precision import LogProbAccumulator, precision_metadata
from ..topology import BlockGraph, SeamEdge, compute_elimination_schedule
from .base import ShotBatchResult, make_simulator


class SlidingWindowBackend:
    """Exact measure-and-recycle PyQrack/NumPyFP64 backend driven by greedy elimination order."""

    name = "sliding_window"

    def __init__(
        self,
        *,
        window_qubits: Optional[int] = None,
        fppow: int = 5,
        is_gpu: bool = False,
        device_id: Optional[int] = None,
    ) -> None:
        self.requested_window_qubits = int(window_qubits) if window_qubits is not None else None
        self.fppow = int(fppow)
        self.requested_is_gpu = bool(is_gpu)
        self.device_id = device_id

    def resolve_window(self, graph: BlockGraph) -> Tuple[int, Any, bool]:
        sched = compute_elimination_schedule(graph)
        if self.requested_window_qubits is not None:
            w = self.requested_window_qubits
            if w < max(12, sched.compressed_window_qubits):
                raise ValueError(
                    f"window_qubits={w} is too small for {graph.name}: exact compressed execution "
                    f"requires >= {max(12, sched.compressed_window_qubits)}q "
                    f"(uncompressed {sched.min_exact_window_qubits}q)."
                )
        else:
            # Default: 16q on 1D open chains, 24q on rings/ladders, min exact otherwise
            if sched.min_exact_window_blocks == 2:
                w = 16
            elif sched.min_exact_window_blocks == 3:
                w = 24
            else:
                w = max(12, sched.min_exact_window_qubits)
        # Hardware routing guard: keep <=16q pinned to CPU; unlock GPU at >=24q.
        effective_gpu = bool(self.requested_is_gpu and w >= 24)
        return w, sched, effective_gpu

    def run_shots(
        self,
        graph: BlockGraph,
        noise: SqaleNoiseParams,
        n_shots: int,
        *,
        seed: int = 1001,
        track_log_probs: bool = False,
    ) -> ShotBatchResult:
        w, sched, effective_gpu = self.resolve_window(graph)
        n_blocks = graph.num_blocks
        phases_list = [spec.phases for spec in graph.block_gates]
        ft_anc = w if (noise.ft_prep and not noise.ideal_ft_prep) else None
        sim_q = (w + 1) if ft_anc is not None else w

        # For NumpyFP64 fallback, keep simulator width tight for speed if w > compressed need
        sim = make_simulator(
            sim_q,
            fppow=self.fppow,
            is_gpu=effective_gpu,
            seed=seed,
            device_id=self.device_id,
        )
        cdf = noise.cz_pauli_cdf()

        # Precompute incident edges and site dependencies per block
        incident: List[List[SeamEdge]] = [[] for _ in range(n_blocks)]
        for e in graph.edges:
            incident[e.u].append(e)
            incident[e.v].append(e)

        records = np.empty((n_shots, 8 * n_blocks), dtype=np.uint8)
        loss_stages = np.full((n_shots, 8 * n_blocks), LOSS_ALIVE, dtype=np.int8)
        log_probs = np.zeros(n_shots, dtype=np.float64) if track_log_probs else None
        log_surv = np.zeros(n_shots, dtype=np.float64) if noise.importance_survival else None

        rng = random.Random(seed)
        order = sched.order
        n_seam_czs = graph.num_seam_czs
        has_mcr = graph.mcr_moves > 0
        t0 = time.perf_counter()

        for s in range(n_shots):
            alpha_eff = sample_shot_thermal_alpha(rng, noise)
            free_qubits: List[int] = list(range(w))
            active: Dict[int, Dict[str, Any]] = {}
            done_edges: Set[Tuple[int, int]] = set()
            log_acc = LogProbAccumulator() if track_log_probs else None

            def _needed_sites(blk_id: int) -> Set[int]:
                needed: Set[int] = set()
                for e in incident[blk_id]:
                    if e.key not in done_edges:
                        needed.update(e.physical_sites)
                return needed

            def _measure_indices(blk_id: int, indices: List[int]) -> None:
                entry = active[blk_id]
                phases = phases_list[blk_id]
                slot = entry["slot"]
                alive = entry["alive"]
                loss = entry["loss"]
                measured = entry["measured"]
                off = 8 * blk_id
                for j in indices:
                    if measured[j]:
                        continue
                    q = slot[j]
                    bit = measure_and_reset_qubit(sim, q, alive[j], phases[j], rng, noise, log_acc=log_acc)
                    records[s, off + j] = bit if alive[j] else ERASED
                    loss_stages[s, off + j] = loss[j]
                    measured[j] = True
                    free_qubits.append(q)

            def _retire_finished() -> None:
                for blk_id in list(active.keys()):
                    if all(e.key in done_edges for e in incident[blk_id]):
                        _measure_indices(blk_id, list(range(8)))
                        del active[blk_id]

            for b in order:
                _retire_finished()
                while len(free_qubits) < 8:
                    reclaimed = False
                    for blk_id in list(active.keys()):
                        needed = _needed_sites(blk_id)
                        reclaimable = [
                            j for j in range(8)
                            if (not active[blk_id]["measured"][j]) and (j not in needed)
                        ]
                        if reclaimable:
                            _measure_indices(blk_id, reclaimable)
                            reclaimed = True
                            if len(free_qubits) >= 8:
                                break
                    if not reclaimed:
                        raise RuntimeError(
                            f"SlidingWindowBackend ({w}q) deadlocked allocating block {b} on {graph.name}."
                        )

                slot_b = [free_qubits.pop(0) for _ in range(8)]
                alive_b = [True] * 8
                loss_b = [LOSS_ALIVE] * 8
                prep_block(sim, slot_b, alive_b, loss_b, rng, noise, cdf, ft_ancilla=ft_anc)
                if has_mcr:
                    apply_mcr_noise(sim, slot_b, alive_b, loss_b, rng, noise)
                active[b] = {
                    "slot": slot_b,
                    "alive": alive_b,
                    "loss": loss_b,
                    "measured": [False] * 8,
                }

                # Apply all seam edges connecting b to already-active neighbors
                for e in incident[b]:
                    if e.key in done_edges:
                        continue
                    other = e.v if e.u == b else e.u
                    if other in active:
                        ua, va = (e.u, e.v)
                        ea, eb = active[ua], active[va]
                        apply_seam_edge(
                            sim,
                            ea["slot"], ea["alive"], ea["loss"],
                            eb["slot"], eb["alive"], eb["loss"],
                            e.physical_sites,
                            rng,
                            noise,
                            cdf,
                            alpha_eff=alpha_eff,
                        )
                        done_edges.add(e.key)

                _retire_finished()

            for blk_id in list(active.keys()):
                _measure_indices(blk_id, list(range(8)))
                del active[blk_id]

            if log_probs is not None and log_acc is not None:
                log_probs[s] = log_acc.log_prob
            if log_surv is not None:
                log_surv[s] = noise.analytical_log_survival(
                    n_blocks, n_seam_czs, has_mcr=has_mcr, alpha_eff=alpha_eff
                )

        wall = time.perf_counter() - t0
        pmeta = precision_metadata(self.fppow, sim_q)
        return ShotBatchResult(
            records=records,
            loss_stages=loss_stages,
            log_probs=log_probs,
            log_survival_weights=log_surv,
            wall_s=wall,
            metadata={
                "backend": f"exact_{w}q" if self.requested_window_qubits else self.name,
                "window_qubits": w,
                "sim_qubits": sim_q,
                "elimination_order": list(order),
                "min_exact_window_blocks": sched.min_exact_window_blocks,
                "effective_is_gpu": effective_gpu,
                "precision": pmeta,
                "peak_worker_memory_mb": float(pmeta["window_mb"]),
            },
        )
