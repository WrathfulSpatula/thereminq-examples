#!/usr/bin/env python3
"""Isolated worker CLI & subprocess dispatcher for LR-QAOA PyQrack sweeps.

Sets all ``QRACK_*`` environment variables from CLI flags BEFORE importing
``lrqaoa_qrack`` / ``pyqrack`` so SDRP thresholds, paging limits, and OpenCL
device selections take effect cleanly on every sweep point.

OOM kills (exit code -9 / 137) and timeouts are caught by ``dispatch_worker_point``
and recorded as structured JSONL rows so prior results are never lost.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
JSON_SENTINEL = "__LRQAOA_JSON__"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def _set_pre_import_env(args: argparse.Namespace) -> dict[str, str]:
    """Configure QRACK_* environment variables strictly BEFORE importing pyqrack."""
    applied: dict[str, str] = {}
    if args.device is not None:
        dev = str(int(args.device))
        os.environ["QRACK_OCL_DEFAULT_DEVICE"] = dev
        os.environ["QRACK_DEFAULT_DEVICE"] = dev
        applied["QRACK_OCL_DEFAULT_DEVICE"] = dev
        applied["QRACK_DEFAULT_DEVICE"] = dev
        if int(args.device) < 0:
            os.environ["LRQAOA_USE_CPU"] = "1"
            applied["LRQAOA_USE_CPU"] = "1"
        else:
            os.environ["LRQAOA_USE_CPU"] = "0"
            applied["LRQAOA_USE_CPU"] = "0"
    if args.max_paging_qb is not None:
        os.environ["QRACK_MAX_PAGING_QB"] = str(int(args.max_paging_qb))
        applied["QRACK_MAX_PAGING_QB"] = str(int(args.max_paging_qb))
    if args.max_alloc_qb is not None:
        os.environ["QRACK_MAX_ALLOC_QB"] = str(int(args.max_alloc_qb))
        applied["QRACK_MAX_ALLOC_QB"] = str(int(args.max_alloc_qb))
    if args.max_alloc_mb is not None:
        os.environ["QRACK_MAX_ALLOC_MB"] = str(int(args.max_alloc_mb))
        applied["QRACK_MAX_ALLOC_MB"] = str(int(args.max_alloc_mb))
    if args.sdrp is not None and args.sdrp > 0.0:
        val = str(float(args.sdrp))
        os.environ["QRACK_QBDT_SEPARABILITY_THRESHOLD"] = val
        os.environ["QRACK_QUNIT_SEPARABILITY_THRESHOLD"] = val
        applied["QRACK_QBDT_SEPARABILITY_THRESHOLD"] = val
        applied["QRACK_QUNIT_SEPARABILITY_THRESHOLD"] = val
    if getattr(args, "omp_threads", None) is not None and int(args.omp_threads) > 0:
        t_val = str(int(args.omp_threads))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[k] = t_val
            applied[k] = t_val
    os.environ.setdefault("QRACK_DISABLE_QUNIT_FIDELITY_GUARD", "1")
    return applied


def jsonl_to_parquet(
    jsonl_path: Path | str,
    parquet_path: Path | str,
    deduplicate: bool = True,
) -> Path:
    """Convert a telemetry JSONL log into a Parquet file (requires pandas + pyarrow)."""
    import pandas as pd  # noqa: PLC0415

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if deduplicate:
        import lrqaoa_io as io  # noqa: PLC0415

        rows = io.deduplicate_telemetry_rows(rows)
    out = Path(parquet_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    return out


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Isolated LR-QAOA PyQrack worker")
    ap.add_argument("--topology", required=True, choices=["1D", "NL", "HE", "SQ", "FC"])
    ap.add_argument("--nq", type=int, default=None, help="Qubit count (required for 1D/FC)")
    ap.add_argument("--nl-key", type=str, default=None, help="Key in NL-problems.npy (e.g. Heron-r2)")
    ap.add_argument("--p", type=int, required=True, help="LR-QAOA depth (number of layers)")
    ap.add_argument("--delta", type=float, default=None, help="Ramp slope Delta_gamma (default: paper schedule)")
    ap.add_argument("--delta-beta", type=float, default=None, help="Optional separate Delta_beta")
    ap.add_argument(
        "--backend",
        required=True,
        choices=["exact", "sdrp", "ace", "lightcone"],
    )
    ap.add_argument("--sdrp", type=float, default=0.0, help="SDRP rounding parameter")
    ap.add_argument("--device", type=int, default=None, help="OpenCL device index (-1 forces CPU)")
    ap.add_argument("--shots", type=int, default=1000, help="Number of finite shots")
    ap.add_argument("--max-paging-qb", type=int, default=None)
    ap.add_argument("--max-alloc-qb", type=int, default=None)
    ap.add_argument("--max-alloc-mb", type=int, default=None)
    ap.add_argument("--ace-lrc", type=int, default=4, help="QrackAceBackend long_range_columns")
    ap.add_argument("--ace-lrr", type=int, default=4, help="QrackAceBackend long_range_rows")
    ap.add_argument("--ace-layout", choices=["auto", "1d_partitioned", "2d"], default="auto", help="ACE layout strategy")
    ap.add_argument("--ace-max-patch-qb", type=int, default=20, help="Hard upper cap on ACE patch qubit count")
    ap.add_argument("--omp-threads", type=int, default=None, help="Pin OMP/BLAS threads per worker before import")
    ap.add_argument("--lc-gpu-threshold-qb", type=int, default=20, help="Light-cone qubit threshold for routing to GPU vs CPU")
    ap.add_argument("--workers", type=int, default=1, help="Parallel workers (lightcone backend)")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--out-jsonl", type=str, default=None, help="Append telemetry row JSONL path")
    ap.add_argument("--out-parquet", type=str, default=None, help="Optional Parquet export path")
    ap.add_argument("--save-samples-npz", type=str, default=None, help="Optional path to save sample counts JSON")
    ap.add_argument("--normalize-weights", dest="normalize_weights", action="store_true", default=None)
    ap.add_argument("--no-normalize-weights", dest="normalize_weights", action="store_false")
    ap.add_argument("--sign-parity", type=float, default=1.0)
    ap.add_argument("--negative-control", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    return ap


def run_worker_cli(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    applied_env = _set_pre_import_env(args)

    # Import IO and PyQrack wrapper AFTER env vars are finalized.
    import lrqaoa_io as io  # noqa: PLC0415
    import lrqaoa_qrack as qr  # noqa: PLC0415

    topo = io.normalize_topology(args.topology)
    G, _opt, max_cut = io.load_problem_graph(
        topo,
        nq=args.nq,
        nl_key=args.nl_key,
        dataset_dir=args.dataset_dir,
    )
    nq = G.number_of_nodes()
    delta_g = float(args.delta) if args.delta is not None else io.default_paper_delta(topo, nq)
    # Upstream circuits.py normalizes FC and 1D by max(|w|), leaves NL raw.
    norm_w = (topo in {"1D", "FC"}) if args.normalize_weights is None else bool(args.normalize_weights)
    is_opencl = False if (args.device is not None and args.device < 0) else None
    want_samples = bool(args.save_samples_npz)

    hw = qr.probe_hardware_resources()
    try:
        if args.backend in {"exact", "sdrp"}:
            sdrp_val = float(args.sdrp) if args.backend == "sdrp" or args.sdrp > 0.0 else None
            rec = qr.run_exact_qrack(
                G,
                max_cut,
                p=args.p,
                delta_gamma=delta_g,
                delta_beta=args.delta_beta,
                shots=args.shots,
                sdrp=sdrp_val,
                is_opencl=is_opencl,
                normalize_weights=norm_w,
                sign_parity=args.sign_parity,
                return_samples=want_samples,
                seed=args.seed,
            )
        elif args.backend == "lightcone":
            rec = qr.run_light_cone_qrack(
                G,
                max_cut,
                p=args.p,
                delta_gamma=delta_g,
                delta_beta=args.delta_beta,
                workers=args.workers,
                is_opencl=is_opencl,
                normalize_weights=norm_w,
                sign_parity=args.sign_parity,
                gpu_threshold_qb=args.lc_gpu_threshold_qb,
            )
        elif args.backend == "ace":
            rec = qr.run_ace_qrack(
                G,
                max_cut,
                p=args.p,
                delta_gamma=delta_g,
                delta_beta=args.delta_beta,
                topology=topo,
                shots=args.shots,
                long_range_columns=args.ace_lrc,
                long_range_rows=args.ace_lrr,
                ace_layout=args.ace_layout,
                max_patch_qb=args.ace_max_patch_qb,
                sdrp=args.sdrp if args.sdrp > 0.0 else None,
                is_opencl=is_opencl,
                normalize_weights=norm_w,
                sign_parity=args.sign_parity,
                return_samples=want_samples,
                seed=args.seed,
            )
        else:
            raise ValueError(f"Unsupported backend: {args.backend}")
    except Exception as exc:
        rec = {
            "backend": args.backend,
            "topology": topo,
            "nq": nq,
            "p": int(args.p),
            "delta": delta_g,
            "sdrp": float(args.sdrp),
            "shots": int(args.shots),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    samples = rec.pop("samples", None)
    rec["topology"] = topo
    rec["nl_key"] = args.nl_key
    rec["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    rec["gpu_vram_used_mb"] = hw.get("vram_used_mb")
    rec["gpu_vram_total_mb"] = hw.get("vram_total_mb")
    rec["gpu_gtt_used_mb"] = (
        hw["gpus"][0].get("gtt_used_mb")
        if hw.get("gpus") and isinstance(hw["gpus"][0], dict)
        else None
    )
    rec["applied_env"] = applied_env

    if args.negative_control and "neg_control_r_eff" not in rec:
        neg = qr.run_negative_control(G, max_cut, shots=args.shots, seed=args.seed)
        rec["neg_control_r_eff"] = neg["r_eff"]

    if samples is not None and args.save_samples_npz:
        sp = Path(args.save_samples_npz)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(samples), encoding="utf-8")
        rec["samples_file"] = str(sp)

    if args.out_jsonl:
        io.append_jsonl(args.out_jsonl, rec)
        if args.out_parquet:
            try:
                jsonl_to_parquet(args.out_jsonl, args.out_parquet)
            except Exception as exc:
                print(f"[worker_lrqaoa] Warning: parquet export failed: {exc}", file=sys.stderr)

    sys.stdout.flush()
    print(f"\n{JSON_SENTINEL}{json.dumps(rec)}", flush=True)
    return 0 if rec.get("status") == "ok" else 1


def dispatch_worker_point(
    *,
    topology: str,
    p: int,
    backend: str,
    nq: int | None = None,
    nl_key: str | None = None,
    delta: float | None = None,
    delta_beta: float | None = None,
    sdrp: float = 0.0,
    device: int | None = None,
    shots: int = 1000,
    max_paging_qb: int | None = None,
    max_alloc_qb: int | None = None,
    max_alloc_mb: int | None = None,
    ace_lrc: int = 4,
    ace_lrr: int = 4,
    ace_layout: str = "auto",
    ace_max_patch_qb: int = 20,
    omp_threads: int | None = None,
    lc_gpu_threshold_qb: int = 20,
    workers: int = 1,
    dataset_dir: Path | str | None = None,
    out_jsonl: Path | str | None = None,
    out_parquet: Path | str | None = None,
    save_samples_npz: Path | str | None = None,
    normalize_weights: bool | None = None,
    sign_parity: float = 1.0,
    negative_control: bool = False,
    seed: int = 42,
    timeout_s: float | None = 600.0,
    python_exe: str | None = None,
) -> dict[str, Any]:
    """Spawn an isolated ``worker_lrqaoa.py`` subprocess for one benchmark point."""
    exe = python_exe or sys.executable
    cmd = [
        exe,
        str(Path(__file__).resolve()),
        "--topology", str(topology),
        "--p", str(int(p)),
        "--backend", str(backend),
        "--sdrp", str(float(sdrp)),
        "--shots", str(int(shots)),
        "--ace-lrc", str(int(ace_lrc)),
        "--ace-lrr", str(int(ace_lrr)),
        "--ace-layout", str(ace_layout),
        "--ace-max-patch-qb", str(int(ace_max_patch_qb)),
        "--lc-gpu-threshold-qb", str(int(lc_gpu_threshold_qb)),
        "--workers", str(int(workers)),
        "--sign-parity", str(float(sign_parity)),
        "--seed", str(int(seed)),
    ]
    if omp_threads is not None and int(omp_threads) > 0:
        cmd += ["--omp-threads", str(int(omp_threads))]
    if nq is not None:
        cmd += ["--nq", str(int(nq))]
    if nl_key is not None:
        cmd += ["--nl-key", str(nl_key)]
    if delta is not None:
        cmd += ["--delta", str(float(delta))]
    if delta_beta is not None:
        cmd += ["--delta-beta", str(float(delta_beta))]
    if device is not None:
        cmd += ["--device", str(int(device))]
    if max_paging_qb is not None:
        cmd += ["--max-paging-qb", str(int(max_paging_qb))]
    if max_alloc_qb is not None:
        cmd += ["--max-alloc-qb", str(int(max_alloc_qb))]
    if max_alloc_mb is not None:
        cmd += ["--max-alloc-mb", str(int(max_alloc_mb))]
    if dataset_dir is not None:
        cmd += ["--dataset-dir", str(dataset_dir)]
    if out_jsonl is not None:
        cmd += ["--out-jsonl", str(out_jsonl)]
    if out_parquet is not None:
        cmd += ["--out-parquet", str(out_parquet)]
    if save_samples_npz is not None:
        cmd += ["--save-samples-npz", str(save_samples_npz)]
    if normalize_weights is True:
        cmd += ["--normalize-weights"]
    elif normalize_weights is False:
        cmd += ["--no-normalize-weights"]
    if negative_control:
        cmd += ["--negative-control"]

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        rec = {
            "backend": backend,
            "topology": topology,
            "nq": nq,
            "nl_key": nl_key,
            "p": int(p),
            "delta": delta,
            "sdrp": float(sdrp),
            "shots": int(shots),
            "wall_time_s": round(time.perf_counter() - t0, 3),
            "status": "timeout",
            "error": f"Worker timed out after {timeout_s}s",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if out_jsonl is not None:
            import lrqaoa_io as io  # noqa: PLC0415

            io.append_jsonl(out_jsonl, rec)
        return rec

    # Parse JSON_SENTINEL-prefixed lines first (immune to native C++/OpenCL stdout noise).
    stdout_lines = proc.stdout.splitlines()
    for line in reversed(stdout_lines):
        stripped = line.strip()
        if JSON_SENTINEL in stripped:
            payload = stripped.split(JSON_SENTINEL, 1)[1].strip()
            try:
                return json.loads(payload)
            except json.JSONDecodeError:
                pass
    # Fallback to raw JSON lines.
    for line in reversed(stdout_lines):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                pass

    status = "oom" if proc.returncode in (-9, 137) else "error"
    err_parts = []
    if proc.stderr and proc.stderr.strip():
        err_parts.append(f"stderr: {proc.stderr.strip()[-500:]}")
    if proc.stdout and proc.stdout.strip():
        err_parts.append(f"stdout: {proc.stdout.strip()[-500:]}")
    error_msg = " | ".join(err_parts) if err_parts else f"exit code {proc.returncode}"
    rec = {
        "backend": backend,
        "topology": topology,
        "nq": nq,
        "nl_key": nl_key,
        "p": int(p),
        "delta": delta,
        "sdrp": float(sdrp),
        "shots": int(shots),
        "returncode": proc.returncode,
        "wall_time_s": round(time.perf_counter() - t0, 3),
        "status": status,
        "error": error_msg,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if out_jsonl is not None:
        import lrqaoa_io as io  # noqa: PLC0415

        io.append_jsonl(out_jsonl, rec)
    return rec


def _task_priority_cost(cfg: dict[str, Any]) -> tuple[float, int, int]:
    """LPT priority key: schedule deepest/widest/highest-memory tasks first."""
    topo = str(cfg.get("topology", "1D")).upper()
    nq = int(cfg.get("nq") or (156 if topo in {"NL", "HE", "SQ"} else 100))
    p = max(1, int(cfg.get("p") or 1))
    backend_w = {"lightcone": 4, "ace": 3, "exact": 2, "sdrp": 2}.get(str(cfg.get("backend", "")).lower(), 1)
    return (float(backend_w * nq * p), nq, p)


def resolve_worker_device(
    cfg: dict[str, Any],
    exact_gpu_threshold_qb: int = 18,
    ace_gpu_threshold_qb: int = 17,
) -> int | None:
    """Route small exact/SDRP statevectors, narrow ACE patches, and guaranteed-CPU light-cones to CPU (-1)."""
    req_dev = cfg.get("device")
    if req_dev is not None and int(req_dev) < 0:
        return -1

    backend = str(cfg.get("backend", "exact")).lower()
    if backend in {"exact", "sdrp"}:
        if cfg.get("nq") is not None and int(cfg["nq"]) <= int(exact_gpu_threshold_qb):
            return -1
        return req_dev

    if backend == "lightcone":
        lc_thresh = int(cfg.get("lc_gpu_threshold_qb") or 20)
        topo = str(cfg.get("topology", "1D")).upper()
        p_val = max(1, int(cfg.get("p") or 1))
        nq_val = int(cfg.get("nq") or 100)
        nl_key = str(cfg.get("nl_key") or "")
        if topo == "1D" and min(nq_val, 2 * p_val + 2) < lc_thresh:
            return -1
        if topo == "NL" and (
            (nl_key == "Heron-r2" and p_val <= 3 and lc_thresh >= 16)
            or (nl_key == "nighthawk-r1" and p_val <= 2 and lc_thresh >= 19)
        ):
            return -1
        return req_dev

    if backend == "ace":
        import lrqaoa_qrack as qr  # noqa: PLC0415

        topo = str(cfg.get("topology", "NL")).upper()
        nq_default = 156 if topo in {"NL", "HE", "SQ"} else 100
        geom = qr.plan_ace_geometry(
            nq=int(cfg.get("nq") or nq_default),
            topology=topo,
            lrc=int(cfg.get("ace_lrc") or 4),
            lrr=int(cfg.get("ace_lrr") or 4),
            ace_layout=str(cfg.get("ace_layout") or "auto"),
            max_patch_qb=int(cfg.get("ace_max_patch_qb") or 20),
        )
        if int(geom["est_max_patch_qb"]) < int(ace_gpu_threshold_qb):
            return -1

    return req_dev


def _format_task_label(cfg: dict[str, Any]) -> str:
    """Format a compact, unambiguous task label including delta (and sdrp when > 0)."""
    tag = cfg.get("nl_key") or f"{cfg.get('nq')}Q"
    parts = [f"{cfg.get('topology')},{tag},p={cfg.get('p')}"]
    delta = cfg.get("delta")
    if delta is not None:
        parts.append(f"d={float(delta):.2f}")
    sdrp = cfg.get("sdrp")
    if sdrp is not None and float(sdrp) > 0.0:
        parts.append(f"sdrp={float(sdrp):.2f}")
    return f"{cfg.get('backend')}({','.join(parts)})"


def run_sweep_with_stats(
    configs: Sequence[dict[str, Any]],
    out_jsonl: Path | str | None = None,
    out_parquet: Path | str | None = None,
    timeout_s: float | None = 600.0,
    workers: int = 0,
    mem_budget_mb: float | None = None,
    use_gpu: bool | None = None,
    progress: bool = True,
    progress_label: str = "sweep",
    heartbeat_s: float = 15.0,
    auto_cpu_small_tasks: bool = True,
    exact_gpu_threshold_qb: int = 18,
    ace_gpu_threshold_qb: int = 17,
    max_gpu_in_flight: int = 0,
) -> dict[str, Any]:
    """Run benchmark configs via a memory-gated LPT parallel subprocess pool.

    Each child runs in an isolated ``worker_lrqaoa.py`` process with ``out_jsonl=None``;
    the coordinator thread appends completed JSONL records atomically so concurrent
    results never interleave, and returns rows in the original input order.
    At most ``max_gpu_in_flight`` GPU tasks run simultaneously (``0`` auto-scales
    from ``plan_resource_profile()['recommended_gpu_workers']``) while CPU tasks
    saturate remaining cores.
    """
    import lrqaoa_io as io  # noqa: PLC0415
    import lrqaoa_qrack as qr  # noqa: PLC0415

    total = len(configs)
    if total == 0:
        return {
            "rows": [],
            "workers_used": 0,
            "batch_wall_s": 0.0,
            "sum_task_wall_s": 0.0,
            "parallel_speedup": 1.0,
        }

    prof = qr.plan_resource_profile(force_cpu=(use_gpu is False))
    eff_gpu = prof["use_gpu"] if use_gpu is None else bool(use_gpu)
    eff_budget = float(mem_budget_mb) if mem_budget_mb is not None else float(prof["effective_budget_mb"])
    n_workers = int(workers) if int(workers) > 0 else int(prof["recommended_workers"])
    n_workers = max(1, min(n_workers, total))
    if int(max_gpu_in_flight) > 0:
        gpu_cap = int(max_gpu_in_flight)
    elif eff_gpu:
        gpu_cap = max(1, min(n_workers, int(prof.get("recommended_gpu_workers") or 2)))
    else:
        gpu_cap = 0

    # Build LPT-ordered queue preserving original index.
    queue: list[dict[str, Any]] = []
    n_cpu_routed = 0
    n_gpu_tasks = 0
    for idx, cfg in enumerate(configs):
        cfg_copy = dict(cfg)
        req_dev = cfg_copy.get("device")
        eff_dev = req_dev
        if auto_cpu_small_tasks:
            eff_dev = resolve_worker_device(
                cfg_copy,
                exact_gpu_threshold_qb=exact_gpu_threshold_qb,
                ace_gpu_threshold_qb=ace_gpu_threshold_qb,
            )
            if eff_dev is not None:
                cfg_copy["device"] = eff_dev
            if (req_dev is None or int(req_dev) >= 0) and eff_dev is not None and int(eff_dev) < 0 and eff_gpu:
                n_cpu_routed += 1
        task_uses_gpu = bool(eff_gpu and (eff_dev is None or int(eff_dev) >= 0))
        if task_uses_gpu:
            n_gpu_tasks += 1
        est_mb = qr.estimate_task_memory_mb(cfg_copy, use_gpu=task_uses_gpu)
        prio = _task_priority_cost(cfg_copy)
        queue.append({"order_idx": idx, "cfg": cfg_copy, "est_mb": est_mb, "prio": prio, "uses_gpu": task_uses_gpu})
    queue.sort(key=lambda item: item["prio"], reverse=True)

    results_by_idx: dict[int, dict[str, Any]] = {}
    in_flight: dict[concurrent.futures.Future[dict[str, Any]], tuple[int, float, dict[str, Any], bool]] = {}
    in_flight_mem = 0.0
    gpu_in_flight = 0
    sum_task_wall_s = 0.0
    done_count = 0
    t_start = time.perf_counter()
    last_print = 0.0

    def _submit_one(executor: concurrent.futures.ThreadPoolExecutor, item: dict[str, Any]) -> concurrent.futures.Future[dict[str, Any]]:
        c = dict(item["cfg"])
        c.pop("out_jsonl", None)
        c.pop("out_parquet", None)
        if n_workers > 1 and "omp_threads" not in c:
            c["omp_threads"] = 1
        return executor.submit(
            dispatch_worker_point,
            out_jsonl=None,
            timeout_s=timeout_s,
            **c,
        )

    if progress:
        cpu_note = f", cpu_routed={n_cpu_routed}" if n_cpu_routed > 0 else ""
        gpu_cap_note = f", max_gpu_in_flight={gpu_cap}" if (eff_gpu and n_gpu_tasks > 0) else ""
        print(
            f"[{progress_label}] Dispatching {total} task(s) across workers={n_workers} "
            f"(mem_budget={eff_budget:.0f} MiB, gpu={eff_gpu}{cpu_note}{gpu_cap_note})",
            flush=True,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        while queue or in_flight:
            dispatched = True
            while queue and len(in_flight) < n_workers and dispatched:
                dispatched = False
                for q_idx, cand in enumerate(queue):
                    cand_gpu = bool(cand["uses_gpu"])
                    if cand_gpu and gpu_cap > 0 and gpu_in_flight >= gpu_cap and len(in_flight) > 0:
                        continue
                    est_mb = float(cand["est_mb"])
                    if (in_flight_mem + est_mb <= eff_budget) or len(in_flight) == 0:
                        item = queue.pop(q_idx)
                        fut = _submit_one(pool, item)
                        in_flight[fut] = (int(item["order_idx"]), est_mb, item["cfg"], cand_gpu)
                        in_flight_mem += est_mb
                        if cand_gpu:
                            gpu_in_flight += 1
                        dispatched = True
                        break
            if not in_flight:
                break
            done, _ = concurrent.futures.wait(
                list(in_flight.keys()),
                timeout=max(1.0, float(heartbeat_s)),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                if progress:
                    elapsed = time.perf_counter() - t_start
                    active = [_format_task_label(c) for _o, _m, c, _g in list(in_flight.values())[:3]]
                    print(
                        f"[{progress_label}] heartbeat: {done_count}/{total} done, "
                        f"in_flight={len(in_flight)}, queued={len(queue)}, "
                        f"elapsed={elapsed:.1f}s, active={active}",
                        flush=True,
                    )
                continue
            for fut in done:
                order_idx, est_mb, cfg_used, was_gpu = in_flight.pop(fut)
                in_flight_mem = max(0.0, in_flight_mem - est_mb)
                if was_gpu:
                    gpu_in_flight = max(0, gpu_in_flight - 1)
                rec = fut.result()
                results_by_idx[order_idx] = rec
                sum_task_wall_s += float(rec.get("wall_time_s") or 0.0)
                done_count += 1
                if out_jsonl is not None:
                    io.append_jsonl(out_jsonl, rec)
                now = time.perf_counter()
                if progress and (total <= 12 or done_count == total or (now - last_print) >= 1.5 or rec.get("status") != "ok"):
                    print(
                        f"[{progress_label}] {done_count}/{total} ({100.0 * done_count / total:5.1f}%) "
                        f"elapsed={now - t_start:.1f}s in_flight={len(in_flight)} "
                        f"{_format_task_label(cfg_used)} "
                        f"status={rec.get('status')} t={rec.get('wall_time_s')}s",
                        flush=True,
                    )
                    last_print = now

    batch_wall_s = time.perf_counter() - t_start
    speedup = sum_task_wall_s / max(batch_wall_s, 1e-9)
    if progress:
        print(
            f"[{progress_label}] Done: {total} task(s), workers={n_workers}, "
            f"batch_wall={batch_wall_s:.2f}s, sum_task_wall={sum_task_wall_s:.2f}s, "
            f"parallel_speedup={speedup:.2f}x",
            flush=True,
        )

    if out_parquet is not None and out_jsonl is not None:
        try:
            jsonl_to_parquet(out_jsonl, out_parquet)
        except Exception as exc:
            print(f"[worker_lrqaoa] Warning: parquet export failed: {exc}", file=sys.stderr)

    ordered_rows = [results_by_idx[i] for i in range(total)]
    return {
        "rows": ordered_rows,
        "workers_used": n_workers,
        "batch_wall_s": round(batch_wall_s, 4),
        "sum_task_wall_s": round(sum_task_wall_s, 4),
        "parallel_speedup": round(speedup, 3),
    }


def run_sweep(
    configs: Sequence[dict[str, Any]],
    out_jsonl: Path | str | None = None,
    out_parquet: Path | str | None = None,
    timeout_s: float | None = 600.0,
    workers: int = 0,
    mem_budget_mb: float | None = None,
    use_gpu: bool | None = None,
    progress: bool = True,
    progress_label: str = "sweep",
    heartbeat_s: float = 15.0,
    auto_cpu_small_tasks: bool = True,
    exact_gpu_threshold_qb: int = 18,
    ace_gpu_threshold_qb: int = 17,
    max_gpu_in_flight: int = 0,
) -> list[dict[str, Any]]:
    """Run benchmark configs in parallel (auto-scaled) and return rows in input order."""
    return run_sweep_with_stats(
        configs,
        out_jsonl=out_jsonl,
        out_parquet=out_parquet,
        timeout_s=timeout_s,
        workers=workers,
        mem_budget_mb=mem_budget_mb,
        use_gpu=use_gpu,
        progress=progress,
        progress_label=progress_label,
        heartbeat_s=heartbeat_s,
        auto_cpu_small_tasks=auto_cpu_small_tasks,
        exact_gpu_threshold_qb=exact_gpu_threshold_qb,
        ace_gpu_threshold_qb=ace_gpu_threshold_qb,
        max_gpu_in_flight=max_gpu_in_flight,
    )["rows"]


if __name__ == "__main__":
    raise SystemExit(run_worker_cli())
