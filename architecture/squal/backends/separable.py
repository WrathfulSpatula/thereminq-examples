"""8-qubit (2 KB) L1-cache fast-path engine for zero-seam separable [[8,3,2]] circuits."""

from __future__ import annotations

import random
import time
from typing import Optional

import numpy as np

from ..code_832 import (
    LOSS_ALIVE,
    apply_compiled_phases,
    measure_and_reset_slot,
    prep_block,
)
from ..noise import SqaleNoiseParams
from ..precision import LogProbAccumulator, precision_metadata
from ..topology import BlockGraph
from .base import ShotBatchResult, make_simulator


class SeparableBlockBackend:
    """Executes zero-seam [[8,3,2]] block circuits on a reusable 8-qubit simulator."""

    name = "separable"

    def __init__(self, *, fppow: int = 5, is_gpu: bool = False, device_id: Optional[int] = None) -> None:
        self.fppow = int(fppow)
        # Hardware routing guard: 8q (2 KB) is always pinned to CPU.
        self.is_gpu = False
        self.requested_is_gpu = bool(is_gpu)
        self.device_id = device_id
        self.window_qubits = 8

    def run_shots(
        self,
        graph: BlockGraph,
        noise: SqaleNoiseParams,
        n_shots: int,
        *,
        seed: int = 1001,
        track_log_probs: bool = False,
    ) -> ShotBatchResult:
        if graph.edges:
            raise ValueError(
                f"SeparableBlockBackend requires zero-seam graphs, got {len(graph.edges)} edges."
            )
        n_blocks = graph.num_blocks
        ft_anc = 8 if (noise.ft_prep and not noise.ideal_ft_prep) else None
        n_q = 9 if ft_anc is not None else 8
        sim = make_simulator(n_q, fppow=self.fppow, is_gpu=False, seed=seed, device_id=self.device_id)
        cdf = noise.cz_pauli_cdf()
        phases_list = [spec.phases for spec in graph.block_gates]

        records = np.empty((n_shots, 8 * n_blocks), dtype=np.uint8)
        loss_stages = np.full((n_shots, 8 * n_blocks), LOSS_ALIVE, dtype=np.int8)
        log_probs = np.zeros(n_shots, dtype=np.float64) if track_log_probs else None
        log_surv = np.zeros(n_shots, dtype=np.float64) if noise.importance_survival else None

        slot = list(range(8))
        rng = random.Random(seed)
        t0 = time.perf_counter()
        for s in range(n_shots):
            alive = [True] * 8
            loss = [LOSS_ALIVE] * 8
            log_acc = LogProbAccumulator() if track_log_probs else None
            for b in range(n_blocks):
                prep_block(sim, slot, alive, loss, rng, noise, cdf, ft_ancilla=ft_anc)
                ph = phases_list[b]
                if any(ph):
                    apply_compiled_phases(sim, slot, alive, ph, rng, noise)
                off = 8 * b
                measure_and_reset_slot(sim, slot, alive, rng, noise, records[s], off, log_acc=log_acc)
                loss_stages[s, off : off + 8] = loss
            if log_probs is not None and log_acc is not None:
                log_probs[s] = log_acc.log_prob
            if log_surv is not None:
                log_surv[s] = noise.analytical_log_survival(n_blocks, 0, has_mcr=False, alpha_eff=1.0)
        wall = time.perf_counter() - t0
        pmeta = precision_metadata(self.fppow, self.window_qubits)
        return ShotBatchResult(
            records=records,
            loss_stages=loss_stages,
            log_probs=log_probs,
            log_survival_weights=log_surv,
            wall_s=wall,
            metadata={
                "backend": self.name,
                "window_qubits": self.window_qubits,
                "effective_is_gpu": False,
                "precision": pmeta,
                "peak_worker_memory_mb": float(pmeta["window_mb"]),
            },
        )
