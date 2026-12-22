"""Lazy-init micro-chunk worker pool with width-aware CPU/GPU routing, OpenCL safety,
and fixed steady-state throughput / zero-GPU-shot bench selection.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import signal
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .backends import ShotBatchResult, get_backend, route_backend_and_device
from .code_832 import LOSS_ALIVE
from .noise import SqaleNoiseParams
from .precision import configure_fppow_env
from .topology import BlockGraph


def _format_exitcode(code: Optional[int]) -> str:
    if code is None:
        return "None"
    if code < 0:
        sig = -code
        try:
            return f"{code} ({signal.Signals(sig).name})"
        except ValueError:
            return f"{code} (SIG {sig})"
    return str(code)


def _worker_loop(
    task_q: Any,
    result_q: Any,
    graph: BlockGraph,
    backend_name: str,
    noise_dict: Dict[str, Any],
    fppow: int,
    is_gpu: bool,
    bond_dim: int,
    window_qubits: Optional[int],
    max_patch_blocks: int,
    track_log_probs: bool,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    configure_fppow_env(fppow)
    kind = "gpu" if is_gpu else "cpu"
    try:
        noise = SqaleNoiseParams(**noise_dict)
        engine = get_backend(
            backend_name,
            fppow=fppow,
            is_gpu=is_gpu,
            bond_dim=bond_dim,
            window_qubits=window_qubits,
            max_patch_blocks=max_patch_blocks,
        )
        result_q.put((-2, None, None, None, None, None, None, None, kind))
        while True:
            item = task_q.get()
            if item is None:
                break
            c_idx, count, c_seed = item
            res = engine.run_shots(graph, noise, count, seed=c_seed, track_log_probs=track_log_probs)
            result_q.put(
                (
                    c_idx,
                    res.records,
                    res.loss_stages,
                    res.log_probs,
                    res.log_survival_weights,
                    res.discarded_schmidt_weights,
                    res.ghost_drifts,
                    res.truncation_counts,
                    kind,
                )
            )
    except Exception:  # noqa: BLE001
        result_q.put((-1, traceback.format_exc(), None, None, None, None, None, None, kind))


def _concat_optional(chunks: List[Optional[np.ndarray]]) -> Optional[np.ndarray]:
    if not chunks or chunks[0] is None:
        return None
    return np.concatenate([c for c in chunks if c is not None], axis=0)


def run_batch_parallel(
    graph: BlockGraph,
    backend_name: Optional[str],
    noise: SqaleNoiseParams,
    n_shots: int,
    *,
    fppow: int = 5,
    seed: int = 1001,
    workers: int = 0,
    gpu_workers: int = 0,
    cpu_workers: int = 0,
    is_gpu: bool = False,
    bond_dim: int = 4,
    window_qubits: Optional[int] = None,
    max_patch_blocks: int = 2,
    track_log_probs: bool = False,
) -> ShotBatchResult:
    """Execute ``n_shots`` with width-aware CPU/GPU routing and lazy-init worker pool."""
    configure_fppow_env(fppow)
    route = route_backend_and_device(
        graph,
        backend_name,
        is_gpu=(is_gpu or gpu_workers > 0),
        window_qubits=window_qubits,
        max_patch_blocks=max_patch_blocks,
    )
    resolved_backend = route["backend"]
    eff_w = route["window_qubits"]
    eff_gpu = route["effective_is_gpu"]

    if n_shots <= 0:
        return ShotBatchResult(
            records=np.empty((0, 8 * graph.num_blocks), dtype=np.uint8),
            loss_stages=np.full((0, 8 * graph.num_blocks), LOSS_ALIVE, dtype=np.int8),
            wall_s=0.0,
            metadata=dict(route),
        )

    cpus = max(1, os.cpu_count() or 1)
    if gpu_workers > 0 or cpu_workers > 0:
        w_gpu = int(gpu_workers) if eff_gpu else 0
        w_cpu = int(cpu_workers) if eff_gpu else max(1, int(cpu_workers) + int(gpu_workers))
    elif workers > 0:
        w_gpu = int(workers) if eff_gpu else 0
        w_cpu = 0 if eff_gpu else int(workers)
    else:
        w_gpu = 0
        w_cpu = 1 if (n_shots <= 8 or graph.num_blocks >= 60 and n_shots <= 16) else min(cpus, 4)

    total_w = w_gpu + w_cpu
    if total_w <= 1 or n_shots <= 4:
        engine = get_backend(
            resolved_backend,
            fppow=fppow,
            is_gpu=eff_gpu,
            bond_dim=bond_dim,
            window_qubits=window_qubits,
            max_patch_blocks=max_patch_blocks,
        )
        res = engine.run_shots(graph, noise, n_shots, seed=seed, track_log_probs=track_log_probs)
        res.metadata.setdefault("routing_reason", route["routing_reason"])
        res.metadata["workers_gpu"] = w_gpu
        res.metadata["workers_cpu"] = w_cpu
        res.metadata["steady_shots_per_s"] = n_shots / max(res.wall_s, 1e-9)
        return res

    target_chunks = max(total_w * 2, 1)
    csize = max(1, (n_shots + target_chunks - 1) // target_chunks)
    chunks: List[Tuple[int, int, int]] = []
    off = 0
    c_idx = 0
    while off < n_shots:
        cnt = min(csize, n_shots - off)
        chunks.append((c_idx, cnt, seed + 100003 * c_idx))
        off += cnt
        c_idx += 1

    ctx = mp.get_context("spawn")
    task_q: Any = ctx.Queue()
    result_q: Any = ctx.Queue()
    noise_dict = noise.to_dict()

    procs: List[Tuple[Any, str]] = []
    for _ in range(w_gpu):
        p = ctx.Process(
            target=_worker_loop,
            args=(task_q, result_q, graph, resolved_backend, noise_dict, fppow, True, bond_dim, window_qubits, max_patch_blocks, track_log_probs),
            daemon=True,
        )
        procs.append((p, "gpu"))
    for _ in range(w_cpu):
        p = ctx.Process(
            target=_worker_loop,
            args=(task_q, result_q, graph, resolved_backend, noise_dict, fppow, False, bond_dim, window_qubits, max_patch_blocks, track_log_probs),
            daemon=True,
        )
        procs.append((p, "cpu"))

    t0 = time.perf_counter()
    for p, _ in procs:
        p.start()
    for ch in chunks:
        task_q.put(ch)
    for _ in procs:
        task_q.put(None)

    done: List[Tuple[Any, ...]] = []
    ready_workers = 0
    shots_done = 0
    gpu_shots = 0
    cpu_shots = 0
    t_first_ready: Optional[float] = None
    t_all_ready: Optional[float] = None
    shots_at_all_ready: Optional[int] = None
    failed = False

    def _check_health() -> None:
        for p, kind in procs:
            if p.exitcode is not None and p.exitcode != 0:
                raise RuntimeError(f"Worker ({kind}) died with exitcode={_format_exitcode(p.exitcode)}")

    def _handle(msg: Tuple[Any, ...]) -> None:
        nonlocal ready_workers, shots_done, gpu_shots, cpu_shots, t_first_ready, t_all_ready, shots_at_all_ready
        idx_r = msg[0]
        kind_r = msg[8]
        if idx_r == -2:
            ready_workers += 1
            now_r = time.perf_counter()
            if t_first_ready is None:
                t_first_ready = now_r
            if ready_workers >= len(procs) and t_all_ready is None:
                t_all_ready = now_r
                shots_at_all_ready = shots_done
            return
        if idx_r == -1:
            raise RuntimeError(f"Worker ({kind_r}) failed:\n{msg[1]}")
        done.append(msg)
        n_r = int(msg[1].shape[0])
        shots_done += n_r
        if kind_r == "gpu":
            gpu_shots += n_r
        else:
            cpu_shots += n_r

    try:
        while len(done) < len(chunks):
            try:
                msg = result_q.get(timeout=1.0)
            except queue.Empty:
                _check_health()
                if all(not p.is_alive() for p, _ in procs):
                    while True:
                        try:
                            _handle(result_q.get_nowait())
                        except queue.Empty:
                            break
                    if len(done) < len(chunks):
                        _check_health()
                        raise RuntimeError("Workers exited before finishing all chunks")
                continue
            _handle(msg)
    except Exception:
        failed = True
        raise
    finally:
        if failed:
            for p, _ in procs:
                if p.is_alive():
                    p.terminate()
        for p, _ in procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
        for q in (task_q, result_q):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:  # noqa: BLE001
                pass

    wall = time.perf_counter() - t0
    all_ready_init_s = max(0.0, t_all_ready - t0) if t_all_ready is not None else None
    first_ready_init_s = max(0.0, t_first_ready - t0) if t_first_ready is not None else None
    shots_after_all = (n_shots - shots_at_all_ready) if shots_at_all_ready is not None else 0
    if all_ready_init_s is not None and shots_after_all >= max(1, n_shots // 4) and (wall - all_ready_init_s) >= 0.05:
        init_s = all_ready_init_s
        steady_s = max(1e-6, wall - init_s)
        steady_shots = shots_after_all
    elif first_ready_init_s is not None:
        init_s = first_ready_init_s
        steady_s = max(1e-6, wall - init_s)
        steady_shots = n_shots
    else:
        init_s = 0.0
        steady_s = max(1e-6, wall)
        steady_shots = n_shots

    done.sort(key=lambda t: t[0])
    amp_bytes = 8 if fppow == 5 else 16
    mem_mb = ((1 << eff_w) * amp_bytes) / (1024.0 * 1024.0)
    return ShotBatchResult(
        records=np.concatenate([t[1] for t in done], axis=0),
        loss_stages=np.concatenate([t[2] for t in done], axis=0),
        log_probs=_concat_optional([t[3] for t in done]),
        log_survival_weights=_concat_optional([t[4] for t in done]),
        discarded_schmidt_weights=_concat_optional([t[5] for t in done]),
        ghost_drifts=_concat_optional([t[6] for t in done]),
        truncation_counts=_concat_optional([t[7] for t in done]),
        wall_s=wall,
        metadata={
            "backend": resolved_backend,
            "window_qubits": eff_w,
            "effective_is_gpu": eff_gpu,
            "routing_reason": route["routing_reason"],
            "workers_gpu": w_gpu,
            "workers_cpu": w_cpu,
            "gpu_shots": gpu_shots,
            "cpu_shots": cpu_shots,
            "init_s": round(init_s, 4),
            "steady_s": round(steady_s, 4),
            "steady_shots_per_s": round(steady_shots / steady_s, 3),
            "peak_worker_memory_mb": float(mem_mb),
        },
    )


def run_bench(
    graph: BlockGraph,
    *,
    backend_name: Optional[str] = None,
    window_qubits: Optional[int] = None,
    n_shots: int = 64,
    is_gpu: bool = False,
    fppow: int = 5,
    seed: int = 9001,
) -> Dict[str, Any]:
    """Benchmark candidate worker topologies with zero-GPU-shot candidate filtering."""
    route = route_backend_and_device(graph, backend_name, is_gpu=is_gpu, window_qubits=window_qubits)
    cpus = max(1, os.cpu_count() or 1)
    noise = SqaleNoiseParams()
    candidates: List[Tuple[str, int, int]] = [("single_core", 0, 1)]
    if cpus > 1:
        candidates.append((f"all_cpu_{cpus}w", 0, cpus))
    if route["effective_is_gpu"] and cpus >= 2:
        candidates.append((f"hybrid_1g_{cpus - 1}c", 1, cpus - 1))
        candidates.append((f"all_gpu_{cpus}w", cpus, 0))

    rows: List[Dict[str, Any]] = []
    for idx, (cname, wg, wc) in enumerate(candidates):
        try:
            res = run_batch_parallel(
                graph,
                route["backend"],
                noise,
                n_shots,
                fppow=fppow,
                seed=seed + 31 * idx,
                gpu_workers=wg,
                cpu_workers=wc,
                is_gpu=(wg > 0),
                window_qubits=window_qubits,
            )
            rows.append(
                {
                    "name": cname,
                    "gpu_workers": wg,
                    "cpu_workers": wc,
                    "wall_s": round(res.wall_s, 4),
                    "shots_per_s": float(res.metadata.get("steady_shots_per_s", n_shots / max(res.wall_s, 1e-9))),
                    "gpu_shots": int(res.metadata.get("gpu_shots", 0)),
                    "cpu_shots": int(res.metadata.get("cpu_shots", n_shots)),
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "name": cname,
                    "gpu_workers": wg,
                    "cpu_workers": wc,
                    "wall_s": None,
                    "shots_per_s": 0.0,
                    "gpu_shots": 0,
                    "cpu_shots": 0,
                    "error": str(exc),
                }
            )

    ok = [r for r in rows if r["error"] is None and r["shots_per_s"] > 0.0]
    active_ok = [r for r in ok if r["gpu_workers"] == 0 or r["gpu_shots"] > 0]
    pool = active_ok if active_ok else ok
    best = max(pool, key=lambda r: r["shots_per_s"]) if pool else rows[0]
    return {
        "graph": graph.to_dict(),
        "backend": route["backend"],
        "window_qubits": route["window_qubits"],
        "routing_reason": route["routing_reason"],
        "candidates": rows,
        "best": best,
    }
