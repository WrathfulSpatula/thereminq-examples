"""Barebone JSON-first CLI for architecture.squal (zero plotting dependencies).

Subcommands:
  * ``ablate``         : Scaling sweep across block counts & composable noise profiles.
  * ``precision-diff`` : Paired deterministic-seed fp32 vs fp64 drift & underflow audit.
  * ``seam-compare``   : Stitcher accuracy-vs-throughput Pareto calibration against exact 24q.
  * ``sweep``          : Single-topology / single-backend benchmark & scaling sweep (e.g. 10x10 800q).
  * ``bench``          : Worker-topology throughput benchmark with zero-GPU-shot filtering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .backends import BACKEND_NAMES, route_backend_and_device
from .metrics import evaluate_all_metrics, sliding_pair_6lq_metrics
from .noise import NOISE_PROFILES, make_noise_profile
from .precision import run_precision_diff
from .runner import run_batch_parallel, run_bench
from .topology import build_topology


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _write_json(payload: Dict[str, Any], out_path: Optional[str]) -> None:
    text = json.dumps(payload, indent=2)
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
    print(text)


def _cmd_ablate(args: argparse.Namespace) -> int:
    blocks_list = _parse_int_list(args.blocks)
    profiles = _parse_str_list(args.profiles)
    rows: List[Dict[str, Any]] = []
    for b in blocks_list:
        graph = build_topology(args.topology, blocks=b, shape=args.shape)
        for prof in profiles:
            noise = make_noise_profile(prof)
            batch = run_batch_parallel(
                graph,
                args.backend,
                noise,
                args.shots,
                fppow=args.fppow,
                seed=args.seed + 97 * b,
                workers=args.workers,
                is_gpu=args.gpu,
                bond_dim=args.bond_dim,
                window_qubits=args.window_qubits,
                track_log_probs=True,
            )
            metrics = evaluate_all_metrics(batch, graph, noise, legacy_xeb=args.legacy_xeb)
            rows.append(
                {
                    "blocks": b,
                    "physical_qubits": graph.num_physical_qubits,
                    "logical_qubits": graph.num_logical_qubits,
                    "profile": prof,
                    "backend": batch.metadata.get("backend"),
                    "window_qubits": batch.metadata.get("window_qubits"),
                    "effective_is_gpu": batch.metadata.get("effective_is_gpu"),
                    "metrics": metrics,
                }
            )
    _write_json(
        {
            "command": "ablate",
            "topology": args.topology,
            "fppow": args.fppow,
            "shots": args.shots,
            "rows": rows,
        },
        args.out,
    )
    return 0


def _cmd_precision_diff(args: argparse.Namespace) -> int:
    blocks_list = _parse_int_list(args.blocks)
    w = args.window_qubits if args.window_qubits is not None else 12
    report = run_precision_diff(
        args.topology,
        blocks_list,
        shots=args.shots,
        seed=args.seed,
        noise_profile=args.noise,
        window_qubits=w,
    )
    report["command"] = "precision-diff"
    _write_json(report, args.out)
    return 0


def _cmd_seam_compare(args: argparse.Namespace) -> int:
    graph = build_topology(args.topology, blocks=args.blocks, shape=args.shape)
    noises = _parse_str_list(args.noise)
    backends = _parse_str_list(args.backends)
    rows: List[Dict[str, Any]] = []

    for prof in noises:
        noise = make_noise_profile(prof)
        ref_marginals: Optional[Dict[str, List[float]]] = None
        for bname in backends:
            batch = run_batch_parallel(
                graph,
                bname,
                noise,
                args.shots,
                fppow=args.fppow,
                seed=args.seed,
                workers=args.workers,
                is_gpu=args.gpu,
                bond_dim=args.bond_dim,
                track_log_probs=False,
            )
            is_ref = ref_marginals is None and bname.startswith("exact_")
            metrics = evaluate_all_metrics(
                batch,
                graph,
                noise,
                reference_marginals=ref_marginals if not is_ref else None,
                include_pair_hists=is_ref,
                legacy_xeb=args.legacy_xeb,
            )
            if is_ref:
                ref_marginals = metrics["sliding_pair_6lq"].pop("hists", None)
                # Reference self-comparison has 0 TVD / 1.0 fidelity
                metrics["sliding_pair_6lq"]["mean_tvd"] = 0.0
                metrics["sliding_pair_6lq"]["mean_fidelity"] = 1.0
            rows.append(
                {
                    "noise": prof,
                    "backend": bname,
                    "metadata": {
                        "mode": batch.metadata.get("mode"),
                        "window_qubits": batch.metadata.get("window_qubits"),
                        "effective_is_gpu": batch.metadata.get("effective_is_gpu"),
                    },
                    "metrics": metrics,
                }
            )
    _write_json(
        {
            "command": "seam-compare",
            "graph": graph.to_dict(),
            "shots": args.shots,
            "bond_dim": args.bond_dim,
            "rows": rows,
        },
        args.out,
    )
    return 0


def _cmd_sweep(args: argparse.Namespace) -> int:
    graph = build_topology(args.topology, blocks=args.blocks, shape=args.shape)
    noise = make_noise_profile(args.noise)
    route = route_backend_and_device(
        graph,
        args.backend,
        is_gpu=args.gpu,
        window_qubits=args.window_qubits,
    )
    batch = run_batch_parallel(
        graph,
        args.backend,
        noise,
        args.shots,
        fppow=args.fppow,
        seed=args.seed,
        workers=args.workers,
        is_gpu=args.gpu,
        bond_dim=args.bond_dim,
        window_qubits=args.window_qubits,
        track_log_probs=True,
    )
    metrics = evaluate_all_metrics(batch, graph, noise, legacy_xeb=args.legacy_xeb)
    _write_json(
        {
            "command": "sweep",
            "graph": graph.to_dict(),
            "noise": args.noise,
            "fppow": args.fppow,
            "backend": route["backend"],
            "bond_dim": args.bond_dim,
            "routing_reason": route["routing_reason"],
            "schedule": route["schedule"].to_dict(),
            "metrics": metrics,
        },
        args.out,
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    graph = build_topology(args.topology, blocks=args.blocks, shape=args.shape)
    report = run_bench(
        graph,
        backend_name=args.backend,
        window_qubits=args.window_qubits,
        n_shots=args.shots,
        is_gpu=args.gpu,
        fppow=args.fppow,
        seed=args.seed,
    )
    report["command"] = "bench"
    _write_json(report, args.out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m architecture.squal.cli", description="Sqale 80-to-800q scaling harness")
    sub = p.add_subparsers(dest="subcommand", required=True)

    # 1. ablate
    p_ab = sub.add_parser("ablate", help="Run block-count & noise-profile ablation sweep")
    p_ab.add_argument("--topology", default="chain_1d")
    p_ab.add_argument("--blocks", default="10,20,40,60,100")
    p_ab.add_argument("--shape", default=None)
    p_ab.add_argument("--profiles", default="full_sqale80,zero_loss,zero_loss_ft_prep,pauli_twirled")
    p_ab.add_argument("--backend", default="auto")
    p_ab.add_argument("--window-qubits", type=int, default=None)
    p_ab.add_argument("--bond-dim", type=int, default=4)
    p_ab.add_argument("--fppow", type=int, choices=(5, 6), default=5)
    p_ab.add_argument("--shots", type=int, default=200)
    p_ab.add_argument("--workers", type=int, default=0)
    p_ab.add_argument("--seed", type=int, default=1001)
    p_ab.add_argument("--gpu", action="store_true")
    p_ab.add_argument("--legacy-xeb", action="store_true")
    p_ab.add_argument("--out", default=None)
    p_ab.set_defaults(func=_cmd_ablate)

    # 2. precision-diff
    p_pr = sub.add_parser("precision-diff", help="Compare fp32 vs fp64 drift & log-prob underflow")
    p_pr.add_argument("--topology", default="chain_1d")
    p_pr.add_argument("--blocks", default="10,40,100")
    p_pr.add_argument("--noise", default="zero_loss")
    p_pr.add_argument("--window-qubits", type=int, default=12)
    p_pr.add_argument("--shots", type=int, default=100)
    p_pr.add_argument("--seed", type=int, default=42)
    p_pr.add_argument("--out", default=None)
    p_pr.set_defaults(func=_cmd_precision_diff)

    # 3. seam-compare
    p_sc = sub.add_parser("seam-compare", help="Calibrate seam stitchers against exact 24q ground truth")
    p_sc.add_argument("--topology", default="ladder_2xN")
    p_sc.add_argument("--blocks", type=int, default=10)
    p_sc.add_argument("--shape", default=None)
    p_sc.add_argument("--noise", default="noiseless,zero_loss")
    p_sc.add_argument("--backends", default="exact_24q,hard_cut,mean_field_loom,ghost_loom,qrack_bridge")
    p_sc.add_argument("--bond-dim", type=int, default=4)
    p_sc.add_argument("--fppow", type=int, choices=(5, 6), default=5)
    p_sc.add_argument("--shots", type=int, default=100)
    p_sc.add_argument("--workers", type=int, default=0)
    p_sc.add_argument("--seed", type=int, default=2026)
    p_sc.add_argument("--gpu", action="store_true")
    p_sc.add_argument("--legacy-xeb", action="store_true")
    p_sc.add_argument("--out", default=None)
    p_sc.set_defaults(func=_cmd_seam_compare)

    # 4. sweep
    p_sw = sub.add_parser("sweep", help="Execute a single topology/backend sweep (e.g. grid_2d 10x10)")
    p_sw.add_argument("--topology", default="grid_2d")
    p_sw.add_argument("--blocks", type=int, default=100)
    p_sw.add_argument("--shape", default="10x10")
    p_sw.add_argument("--backend", default="qrack_bridge", choices=("auto",) + BACKEND_NAMES)
    p_sw.add_argument("--window-qubits", type=int, default=None)
    p_sw.add_argument("--bond-dim", type=int, default=4)
    p_sw.add_argument("--noise", default="zero_loss_ft_prep", choices=NOISE_PROFILES)
    p_sw.add_argument("--fppow", type=int, choices=(5, 6), default=5)
    p_sw.add_argument("--shots", type=int, default=100)
    p_sw.add_argument("--workers", type=int, default=0)
    p_sw.add_argument("--seed", type=int, default=3030)
    p_sw.add_argument("--gpu", action="store_true")
    p_sw.add_argument("--legacy-xeb", action="store_true")
    p_sw.add_argument("--out", default=None)
    p_sw.set_defaults(func=_cmd_sweep)

    # 5. bench
    p_bn = sub.add_parser("bench", help="Benchmark worker topologies")
    p_bn.add_argument("--topology", default="chain_1d")
    p_bn.add_argument("--blocks", type=int, default=10)
    p_bn.add_argument("--shape", default=None)
    p_bn.add_argument("--backend", default="auto")
    p_bn.add_argument("--window-qubits", type=int, default=16)
    p_bn.add_argument("--fppow", type=int, choices=(5, 6), default=5)
    p_bn.add_argument("--shots", type=int, default=64)
    p_bn.add_argument("--seed", type=int, default=9001)
    p_bn.add_argument("--gpu", action="store_true")
    p_bn.add_argument("--out", default=None)
    p_bn.set_defaults(func=_cmd_bench)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
