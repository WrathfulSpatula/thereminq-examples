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
    os.environ.setdefault("QRACK_DISABLE_QUNIT_FIDELITY_GUARD", "1")
    return applied


def jsonl_to_parquet(jsonl_path: Path | str, parquet_path: Path | str) -> Path:
    """Convert a telemetry JSONL log into a Parquet file (requires pandas + pyarrow)."""
    import pandas as pd  # noqa: PLC0415

    rows: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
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
        "--workers", str(int(workers)),
        "--sign-parity", str(float(sign_parity)),
        "--seed", str(int(seed)),
    ]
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


def run_sweep(
    configs: Sequence[dict[str, Any]],
    out_jsonl: Path | str,
    out_parquet: Path | str | None = None,
    timeout_s: float | None = 600.0,
) -> list[dict[str, Any]]:
    """Run a sequence of benchmark point dicts sequentially in isolated workers."""
    results: list[dict[str, Any]] = []
    for cfg in configs:
        rec = dispatch_worker_point(
            out_jsonl=out_jsonl,
            timeout_s=timeout_s,
            **cfg,
        )
        results.append(rec)
    if out_parquet is not None:
        try:
            jsonl_to_parquet(out_jsonl, out_parquet)
        except Exception as exc:
            print(f"[worker_lrqaoa] Warning: parquet export failed: {exc}", file=sys.stderr)
    return results


if __name__ == "__main__":
    raise SystemExit(run_worker_cli())
