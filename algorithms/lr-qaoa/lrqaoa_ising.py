"""Classical utility baseline & reference optimum solver using PyQrackIsing.

Architectural Separation Principle:
    PyQrackIsing (continuous / heuristic TFIM Max-Cut solver) is kept strictly
    separated from gate-level PyQrack simulation. This module NEVER imports
    ``pyqrack``.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import inspect
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any, Sequence

import networkx as nx
import numpy as np

from lrqaoa_io import (
    analytical_random_stats,
    append_jsonl,
    compute_r_eff,
    evaluate_cuts_bitstrings,
    list_available_problems,
    load_problem_graph,
    load_qpu_curve,
)


def _import_pyqrackising() -> Any:
    import pyqrackising  # noqa: PLC0415

    return pyqrackising


def _pyqrackising_dtype() -> Any:
    """Return pyqrackising's compiled OpenCL scalar dtype (float32 by default)."""
    try:
        from pyqrackising import maxcut_tfim_util as _mtu  # noqa: PLC0415

        return getattr(getattr(_mtu, "opencl_context", None), "dtype", np.float32)
    except Exception:
        return np.float32


def _graph_to_adjacency_matrix(G: nx.Graph, dtype: Any | None = None) -> np.ndarray:
    """Build a symmetric C-contiguous adjacency matrix matching pyqrackising's kernel dtype."""
    target_dtype = _pyqrackising_dtype() if dtype is None else dtype
    n = G.number_of_nodes()
    mat = np.zeros((n, n), dtype=target_dtype)
    for u, v, d in G.edges(data=True):
        w = target_dtype(float(d.get("weight", 1.0))) if callable(target_dtype) else float(d.get("weight", 1.0))
        mat[int(u), int(v)] = w
        mat[int(v), int(u)] = w
    return np.ascontiguousarray(mat, dtype=target_dtype)


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _reconcile_bitstring_cut(
    raw_bitstring: Any,
    reported_cut: float,
    G: nx.Graph,
) -> tuple[str, float]:
    """Verify bitstring cut matches solver's reported cut (checks reversal if needed)."""
    bs = str(raw_bitstring).strip()
    n = G.number_of_nodes()
    if len(bs) == n and set(bs).issubset({"0", "1"}):
        c_fwd = float(evaluate_cuts_bitstrings([bs], G)[0])
        if abs(c_fwd - reported_cut) <= 1e-5 * max(1.0, abs(reported_cut)):
            return bs, c_fwd
        bs_rev = bs[::-1]
        c_rev = float(evaluate_cuts_bitstrings([bs_rev], G)[0])
        if abs(c_rev - reported_cut) <= 1e-5 * max(1.0, abs(reported_cut)):
            return bs_rev, c_rev
        return (bs_rev, c_rev) if abs(c_rev - reported_cut) < abs(c_fwd - reported_cut) else (bs, c_fwd)
    return bs, float(reported_cut)


_OPENCL_GPU_CACHE: bool | None = None


def _has_opencl_gpu() -> bool:
    """Return True only if pyopencl is installed AND exposes a bindable GPU device."""
    global _OPENCL_GPU_CACHE
    if _OPENCL_GPU_CACHE is not None:
        return _OPENCL_GPU_CACHE
    if importlib.util.find_spec("pyopencl") is None:
        _OPENCL_GPU_CACHE = False
        return False
    try:
        import pyopencl as cl  # noqa: PLC0415

        found = any(
            bool(plat.get_devices(device_type=cl.device_type.GPU))
            for plat in cl.get_platforms()
        )
        _OPENCL_GPU_CACHE = found
        return found
    except Exception:
        _OPENCL_GPU_CACHE = False
        return False


def run_ising_solver(
    G: nx.Graph,
    max_cut: float,
    solver: str = "maxcut_tfim",
    quality: int = 2,
    is_maxcut_gpu: bool = True,
    shots: int | None = None,
    n_repeats: int = 1,
    seed: int = 42,
    matched_shots: int = 1000,
    time_limit_s: float | None = 30.0,
) -> dict[str, Any]:
    """Run ``pyqrackising.maxcut_tfim`` or ``spin_glass_solver`` on graph ``G``."""
    pqi = _import_pyqrackising()
    if solver == "maxcut_tfim":
        fn = pqi.maxcut_tfim
    elif solver == "spin_glass_solver":
        fn = pqi.spin_glass_solver
    elif solver == "spin_glass_solver_bls":
        fn = pqi.spin_glass_solver_bls
    elif solver == "bls_refine":
        fn = pqi.bls_refine
    else:
        raise ValueError(f"Unknown solver '{solver}'. Expected 'maxcut_tfim', 'spin_glass_solver', 'spin_glass_solver_bls', or 'bls_refine'.")

    G_m = _graph_to_adjacency_matrix(G)
    cuts: list[float] = []
    times_ms: list[float] = []
    best_bs = ""
    best_cut = -1.0
    used_gpu = bool(is_maxcut_gpu) and _has_opencl_gpu()

    for rep in range(max(1, int(n_repeats))):
        kw_base: dict[str, Any] = {
            "quality": int(quality),
            "is_spin_glass": False,
            "is_maxcut_gpu": used_gpu,
            "seed": int(seed) + rep,
        }
        if shots is not None:
            kw_base["shots"] = int(shots)
        if time_limit_s is not None and float(time_limit_s) > 0:
            if solver in ["spin_glass_solver_bls", "bls_refine"]:
                kw_base["time_limit"] = float(quality) * 2.5
            else:
                kw_base["time_limit"] = float(time_limit_s)
        kw = _filter_kwargs(fn, kw_base)

        t0 = time.perf_counter()
        try:
            res = fn(G_m, **kw)
        except Exception:
            if used_gpu:
                used_gpu = False
                kw["is_maxcut_gpu"] = False
                t0 = time.perf_counter()
                res = fn(G_m, **kw)
            else:
                raise
        dt_ms = (time.perf_counter() - t0) * 1000.0

        # Both solvers return (bitstring, cut_value, cut_nodes, energy) or similar tuple
        raw_bs = res[0]
        raw_cut = float(res[1])
        bs, verified_cut = _reconcile_bitstring_cut(raw_bs, raw_cut, G)

        # OpenCL consistency guard: fall back to CPU if GPU returns NaN/Inf or wildly mismatched cut
        if used_gpu and (
            not np.isfinite(verified_cut)
            or (abs(verified_cut) > 1e-6 and abs(raw_cut - verified_cut) > max(1e-2, 0.05 * abs(verified_cut)))
        ):
            used_gpu = False
            kw["is_maxcut_gpu"] = False
            t0 = time.perf_counter()
            res = fn(G_m, **kw)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            raw_bs = res[0]
            raw_cut = float(res[1])
            bs, verified_cut = _reconcile_bitstring_cut(raw_bs, raw_cut, G)

        times_ms.append(dt_ms)
        cuts.append(verified_cut)
        if verified_cut > best_cut:
            best_cut = verified_cut
            best_bs = bs

    mean_cut = float(np.mean(cuts))
    best_r = float(best_cut / max_cut) if max_cut > 0 else 0.0
    mean_r = float(mean_cut / max_cut) if max_cut > 0 else 0.0
    ana_1000 = analytical_random_stats(G, max_cut, 1000)
    ana_matched = analytical_random_stats(G, max_cut, matched_shots)

    return {
        "backend": f"pyqrackising_{solver}",
        "solver": solver,
        "nq": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "quality": int(quality),
        "n_repeats": int(n_repeats),
        "used_gpu": used_gpu,
        "max_cut_ref": float(max_cut),
        "best_cut": float(best_cut),
        "mean_cut": mean_cut,
        "best_r": best_r,
        "mean_r": mean_r,
        "r_rand_3sigma_1000": ana_1000["threshold_3sigma"],
        "r_eff": compute_r_eff(best_r, ana_1000["threshold_3sigma"]),
        "r_eff_mean": compute_r_eff(mean_r, ana_1000["threshold_3sigma"]),
        "matched_shots": int(matched_shots),
        "r_eff_matched": compute_r_eff(best_r, ana_matched["threshold_3sigma"]),
        "wall_time_ms": round(float(np.mean(times_ms)), 3),
        "total_wall_time_ms": round(float(np.sum(times_ms)), 3),
        "best_bitstring": best_bs,
        "status": "ok",
    }


def _warmup_ising_solvers(
    solvers: Sequence[str],
    is_maxcut_gpu: bool,
    seed: int = 42,
) -> None:
    """Warm up both exact (<24Q) and heuristic/local_search/OpenCL (>=24Q) paths."""
    pqi = _import_pyqrackising()
    use_gpu = bool(is_maxcut_gpu) and _has_opencl_gpu()

    G_small = nx.complete_graph(4)
    for u, v in G_small.edges():
        G_small[u][v]["weight"] = 1.0
    G_heur = nx.cycle_graph(25)
    for u, v in G_heur.edges():
        G_heur[u][v]["weight"] = 1.0

    for solver in solvers:
        try:
            run_ising_solver(
                G_small, 4.0, solver=solver, quality=2, is_maxcut_gpu=use_gpu, seed=seed, time_limit_s=2.0
            )
        except Exception:
            pass
        try:
            fn = pqi.maxcut_tfim if solver == "maxcut_tfim" else pqi.spin_glass_solver
            G_m = _graph_to_adjacency_matrix(G_heur)
            kw = _filter_kwargs(
                fn,
                {
                    "quality": 2,
                    "shots": 64,
                    "gray_iterations": 64,
                    "is_spin_glass": False,
                    "is_maxcut_gpu": use_gpu,
                    "seed": int(seed),
                    "time_limit": 2.0,
                },
            )
            fn(G_m, **kw)
        except Exception:
            pass


def _ising_worker_init(
    solvers: tuple[str, ...],
    is_maxcut_gpu: bool,
    warmup: bool,
    seed: int,
    threads_per_worker: int,
) -> None:
    """Configure thread counts before importing Numba/PyQrackIsing and warm up worker."""
    t_str = str(max(1, int(threads_per_worker)))
    os.environ["NUMBA_NUM_THREADS"] = t_str
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    if warmup and solvers:
        _warmup_ising_solvers(solvers, is_maxcut_gpu=is_maxcut_gpu, seed=seed)


def _ising_worker_run(task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Execute one serialized PyQrackIsing task inside a spawned worker process."""
    G = nx.Graph()
    G.add_nodes_from(range(int(task["nq"])))
    for u, v, w in task["edges"]:
        G.add_edge(int(u), int(v), weight=float(w))
    row = run_ising_solver(
        G,
        float(task["max_cut"]),
        solver=str(task["solver"]),
        quality=int(task["quality"]),
        is_maxcut_gpu=bool(task["is_maxcut_gpu"]),
        matched_shots=int(task["matched_shots"]),
        seed=int(task["seed"]),
        time_limit_s=task.get("time_limit_s", 30.0),
    )
    row["topology"] = str(task["topology"])
    row["nl_key"] = task["nl_key"]
    return int(task["order_idx"]), row


def _task_label(task: dict[str, Any]) -> str:
    tag = task.get("nl_key") or f"{task.get('nq')}Q"
    return f"{task.get('topology')} {tag} {task.get('solver')} q={task.get('quality')}"


def _ensure_module_dir_on_pythonpath() -> None:
    """Ensure spawned workers (e.g. on Colab where only sys.path was modified) can import this module."""
    mod_dir = str(Path(__file__).resolve().parent)
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if mod_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([mod_dir, *parts]) if parts else mod_dir


def run_ising_benchmark_suite_with_stats(
    dataset_dir: Path | str | None = None,
    fc_sizes: Sequence[int] | None = None,
    chain_sizes: Sequence[int] | None = None,
    nl_keys: Sequence[str] | None = None,
    solvers: Sequence[str] = ("maxcut_tfim", "spin_glass_solver"),
    qualities: Sequence[int] = (2, 4, 6),
    is_maxcut_gpu: bool = True,
    out_jsonl: Path | str | None = None,
    seed: int = 42,
    warmup: bool = True,
    workers: int = 0,
    mem_budget_mb: float | None = None,
    progress: bool = False,
    progress_label: str = "Ising",
    time_limit_s: float | None = 30.0,
    heartbeat_s: float = 10.0,
) -> dict[str, Any]:
    """Run PyQrackIsing across FC, 1D-Chain, and NL problem banks with optional LPT parallel workers."""
    avail = list_available_problems(dataset_dir)
    if fc_sizes is None:
        fc_sizes = [n for n in (5, 10, 15, 20, 25, 30, 35, 40, 50, 56, 75, 85, 90, 93) if n in avail["FC"]]
    if chain_sizes is None:
        chain_sizes = [n for n in (100, 127) if n in avail["1D"]]
    if nl_keys is None:
        nl_keys = [k for k in ("iqm_emerald", "Eagle-r3", "Heron-r1", "Heron-r2", "nighthawk-r1") if k in avail["NL"]]

    specs: list[tuple[str, int | None, str | None]] = []
    for n in fc_sizes:
        specs.append(("FC", int(n), None))
    for n in chain_sizes:
        specs.append(("1D", int(n), None))
    for key in nl_keys:
        specs.append(("NL", None, str(key)))

    tasks: list[dict[str, Any]] = []
    for topo, nq, nl_key in specs:
        G, _opt, max_cut = load_problem_graph(topo, nq=nq, nl_key=nl_key, dataset_dir=dataset_dir)
        edges = [(int(u), int(v), float(d.get("weight", 1.0))) for u, v, d in G.edges(data=True)]
        n_nodes = int(G.number_of_nodes())
        matched = 7 if (topo == "FC" and nq == 56) else (10 if (topo == "FC" and nq == 93) else 1000)
        for solver in solvers:
            for q in qualities:
                tasks.append(
                    {
                        "order_idx": len(tasks),
                        "topology": topo,
                        "nq": n_nodes,
                        "nl_key": nl_key,
                        "edges": edges,
                        "max_cut": float(max_cut),
                        "solver": str(solver),
                        "quality": int(q),
                        "is_maxcut_gpu": bool(is_maxcut_gpu),
                        "matched_shots": int(matched),
                        "seed": int(seed),
                        "time_limit_s": time_limit_s,
                    }
                )

    total = len(tasks)
    if total == 0:
        return {
            "rows": [],
            "workers_used": 0,
            "batch_wall_s": 0.0,
            "sum_task_wall_s": 0.0,
            "parallel_speedup": 1.0,
        }

    cpu_cores = max(1, os.cpu_count() or 1)
    if int(workers) <= 0:
        n_workers = max(1, min(total, 12, cpu_cores - 1 if cpu_cores >= 4 else cpu_cores))
    else:
        n_workers = max(1, min(int(workers), total))
    if is_maxcut_gpu and mem_budget_mb is not None and float(mem_budget_mb) > 0:
        n_workers = max(1, min(n_workers, max(1, int(float(mem_budget_mb) // 512.0))))

    results_by_idx: dict[int, dict[str, Any]] = {}
    print_every = 1 if total <= 24 else max(1, total // 10)
    hb_timeout = max(1.0, float(heartbeat_s))

    if n_workers == 1:
        if warmup and solvers:
            if progress:
                print(f"[{progress_label}] Pre-warming Numba JIT cache...", flush=True)
            _warmup_ising_solvers(solvers, is_maxcut_gpu=is_maxcut_gpu, seed=seed)
        if progress:
            print(f"[{progress_label}] Running {total} task(s) sequentially (workers=1, gpu={bool(is_maxcut_gpu)})", flush=True)
        t_start = time.perf_counter()
        for done_count, task in enumerate(tasks, start=1):
            idx, row = _ising_worker_run(task)
            results_by_idx[idx] = row
            if out_jsonl is not None:
                append_jsonl(out_jsonl, row)
            if progress and (done_count == total or done_count % print_every == 0):
                tag = row.get("nl_key") or f"{row.get('nq')}Q"
                print(
                    f"[{progress_label}] {done_count}/{total} done ({row.get('topology')} {tag} {row.get('solver')} q={row.get('quality')}: {row.get('wall_time_ms')}ms, gpu={row.get('used_gpu')})",
                    flush=True,
                )
        batch_wall_s = time.perf_counter() - t_start
    else:
        # Pre-populate Numba disk cache once on CPU so spawned workers avoid .nbi/.nbc write races
        # and coordinator stays free of OpenCL driver state prior to spawn.
        if warmup and solvers:
            if progress:
                print(f"[{progress_label}] Pre-warming Numba JIT cache...", flush=True)
            _warmup_ising_solvers(solvers, is_maxcut_gpu=False, seed=seed)

        _ensure_module_dir_on_pythonpath()
        threads_per_worker = max(1, cpu_cores // n_workers)
        lpt_tasks = sorted(
            tasks,
            key=lambda t: (int(t["nq"]), 1 if t["solver"] == "spin_glass_solver" else 0, int(t["quality"])),
            reverse=True,
        )
        if progress:
            print(
                f"[{progress_label}] Dispatching {total} task(s) across workers={n_workers} "
                f"(threads/worker={threads_per_worker}, gpu={bool(is_maxcut_gpu)}, time_limit={time_limit_s}s)",
                flush=True,
            )
        t_start = time.perf_counter()
        done_count = 0
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_ising_worker_init,
            initargs=(tuple(solvers), bool(is_maxcut_gpu), bool(warmup), int(seed), int(threads_per_worker)),
        ) as pool:
            pending: dict[concurrent.futures.Future[tuple[int, dict[str, Any]]], dict[str, Any]] = {
                pool.submit(_ising_worker_run, t): t for t in lpt_tasks
            }
            while pending:
                done, _ = concurrent.futures.wait(
                    list(pending.keys()),
                    timeout=hb_timeout,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    if progress:
                        elapsed = time.perf_counter() - t_start
                        active = [_task_label(t) for t in list(pending.values())[:3]]
                        print(
                            f"[{progress_label}] heartbeat: {done_count}/{total} done, "
                            f"in_flight={len(pending)}, elapsed={elapsed:.1f}s, active={active}",
                            flush=True,
                        )
                    continue
                for fut in done:
                    pending.pop(fut)
                    idx, row = fut.result()
                    results_by_idx[idx] = row
                    done_count += 1
                    if out_jsonl is not None:
                        append_jsonl(out_jsonl, row)
                    if progress and (done_count == total or done_count % print_every == 0):
                        tag = row.get("nl_key") or f"{row.get('nq')}Q"
                        print(
                            f"[{progress_label}] {done_count}/{total} done ({row.get('topology')} {tag} {row.get('solver')} q={row.get('quality')}: {row.get('wall_time_ms')}ms, gpu={row.get('used_gpu')})",
                            flush=True,
                        )
        batch_wall_s = time.perf_counter() - t_start

    rows = [results_by_idx[i] for i in range(total)]
    sum_task_wall_s = sum(float(r.get("wall_time_ms", 0.0)) / 1000.0 for r in rows)
    parallel_speedup = round(sum_task_wall_s / batch_wall_s, 2) if batch_wall_s > 0 else 1.0
    if progress:
        print(
            f"[{progress_label}] Done: {total} task(s), workers={n_workers}, "
            f"batch_wall={batch_wall_s:.2f}s, sum_task_wall={sum_task_wall_s:.2f}s, "
            f"parallel_speedup={parallel_speedup:.2f}x",
            flush=True,
        )
    return {
        "rows": rows,
        "workers_used": int(n_workers),
        "batch_wall_s": round(batch_wall_s, 3),
        "sum_task_wall_s": round(sum_task_wall_s, 3),
        "parallel_speedup": parallel_speedup,
    }


def run_ising_benchmark_suite(
    dataset_dir: Path | str | None = None,
    fc_sizes: Sequence[int] | None = None,
    chain_sizes: Sequence[int] | None = None,
    nl_keys: Sequence[str] | None = None,
    solvers: Sequence[str] = ("maxcut_tfim", "spin_glass_solver"),
    qualities: Sequence[int] = (2, 4, 6),
    is_maxcut_gpu: bool = True,
    out_jsonl: Path | str | None = None,
    seed: int = 42,
    warmup: bool = True,
    workers: int = 0,
    mem_budget_mb: float | None = None,
    progress: bool = False,
    progress_label: str = "Ising",
    time_limit_s: float | None = 30.0,
    heartbeat_s: float = 10.0,
) -> list[dict[str, Any]]:
    """Run PyQrackIsing across FC, 1D-Chain, and NL problem banks (returns ordered rows)."""
    return run_ising_benchmark_suite_with_stats(
        dataset_dir=dataset_dir,
        fc_sizes=fc_sizes,
        chain_sizes=chain_sizes,
        nl_keys=nl_keys,
        solvers=solvers,
        qualities=qualities,
        is_maxcut_gpu=is_maxcut_gpu,
        out_jsonl=out_jsonl,
        seed=seed,
        warmup=warmup,
        workers=workers,
        mem_budget_mb=mem_budget_mb,
        progress=progress,
        progress_label=progress_label,
        time_limit_s=time_limit_s,
        heartbeat_s=heartbeat_s,
    )["rows"]


def optima_cross_audit(
    ising_rows: Sequence[dict[str, Any]],
    dataset_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Compare PyQrackIsing cuts on 50Q-93Q FC against stored CPLEX optima and Quantinuum QPUs."""
    fc_50_93 = [r for r in ising_rows if r.get("topology") == "FC" and 50 <= int(r.get("nq", 0)) <= 93]
    best_by_nq: dict[int, dict[str, Any]] = {}
    for row in fc_50_93:
        n = int(row["nq"])
        if n not in best_by_nq or row["best_r"] > best_by_nq[n]["best_r"]:
            best_by_nq[n] = row

    comparisons: dict[str, Any] = {}
    for label, backend, filename, nq_target, approx_qpu_wall_s in (
        ("H2-1_56Q", "H2-1", "56_FC.npy", 56, 300.0),
        ("Helios-1_93Q", "quantinuum_helios_1", "93_FC.npy", 93, 600.0),
    ):
        entry: dict[str, Any] = {"nq": nq_target, "qpu_backend": backend, "file": filename}
        try:
            qpu = load_qpu_curve(backend, filename, dataset_dir=dataset_dir)
            entry["qpu_best_r"] = qpu["best_r"]
            entry["qpu_r_eff"] = qpu["r_eff"]
            entry["qpu_shots"] = qpu["shots"]
        except Exception as exc:
            entry["qpu_error"] = str(exc)

        if nq_target in best_by_nq:
            ir = best_by_nq[nq_target]
            entry["ising_solver"] = ir["solver"]
            entry["ising_quality"] = ir["quality"]
            entry["ising_best_cut"] = ir["best_cut"]
            entry["cplex_opt_cut"] = ir["max_cut_ref"]
            entry["ising_best_r"] = ir["best_r"]
            entry["ising_r_eff"] = ir["r_eff"]
            entry["ising_wall_ms"] = ir["wall_time_ms"]
            if ir["wall_time_ms"] > 0:
                entry["est_speedup_vs_qpu_wall"] = round(
                    (approx_qpu_wall_s * 1000.0) / ir["wall_time_ms"], 1
                )
        comparisons[label] = entry

    return {
        "fc_50_93_summary": [best_by_nq[k] for k in sorted(best_by_nq.keys())],
        "qpu_comparisons": comparisons,
    }
