"""Automated tests for U(1) OTOC CLI outputs, log parsing, and generated graph suite."""

from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import u1_otoc_graph as ug
import u1_otoc_qrack as uq

QRACK_SCRIPT = HERE / "u1_otoc_qrack.py"
GRAPH_SCRIPT = HERE / "u1_otoc_graph.py"


def _assert_valid_png(test_case: unittest.TestCase, path: Path, min_bytes: int = 30_000, min_w: int = 1500, min_h: int = 750) -> None:
    test_case.assertTrue(path.exists(), f"Missing PNG: {path}")
    size = path.stat().st_size
    test_case.assertGreater(size, min_bytes, f"PNG too small ({size} B): {path}")
    with Image.open(path) as img:
        w, h = img.size
        test_case.assertGreaterEqual(w, min_w, f"PNG width {w} < {min_w} for {path}")
        test_case.assertGreaterEqual(h, min_h, f"PNG height {h} < {min_h} for {path}")
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    test_case.assertTrue(np.isfinite(arr).all(), f"Non-finite pixel values in {path}")
    test_case.assertGreater(float(arr.std()), 0.04, f"Nearly uniform/blank image {path}")
    non_white = float(np.mean(np.min(arr, axis=2) < 0.96))
    test_case.assertGreater(non_white, 0.04, f"Sparse non-white pixels ({non_white:.3f}) in {path}")


class TestU1OtocGraphs(unittest.TestCase):
    def test_cli_json_outputs_and_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            th_json = td_p / "theory.jsonl"
            run_json = td_p / "run.jsonl"
            dec_json = td_p / "decomp.jsonl"
            mit_json = td_p / "mitigate.jsonl"

            subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "theory", "--qubits", "10", "--step", "1", "--out", str(th_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--k",
                    "2",
                    "--engine",
                    "sector",
                    "--charges",
                    "1",
                    "4",
                    "6",
                    "--out",
                    str(run_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "decomp",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--q",
                    "6",
                    "--masks",
                    "8",
                    "--out",
                    str(dec_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "mitigate",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--shots",
                    "120",
                    "--leakage",
                    "0.06",
                    "--out",
                    str(mit_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            gen = ug.render_all(
                [th_json, run_json, dec_json, mit_json],
                out_summary=td_p / "summary.png",
                save_dir=td_p / "plots",
                figs="1,5",
                csv_out=td_p / "summary.csv",
            )
            for key in ("summary", "fig01", "fig05", "csv"):
                self.assertIn(key, gen)
            _assert_valid_png(self, gen["summary"])
            _assert_valid_png(self, gen["fig01"])
            _assert_valid_png(self, gen["fig05"])
            self.assertTrue(gen["csv"].exists() and gen["csv"].stat().st_size > 100)

    def test_cli_stdout_log_parsing_and_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            th_json = td_p / "th.jsonl"
            run_json = td_p / "run.jsonl"
            dec_json = td_p / "dec.jsonl"
            mit_json = td_p / "mit.jsonl"

            p_th = subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "theory", "--qubits", "10", "--step", "1", "--out", str(th_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            p_run = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--k",
                    "2",
                    "--engine",
                    "sector",
                    "--charges",
                    "0",
                    "1",
                    "4",
                    "7",
                    "--out",
                    str(run_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            p_dec = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "decomp",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--q",
                    "6",
                    "--masks",
                    "8",
                    "--out",
                    str(dec_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            p_mit = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "mitigate",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--shots",
                    "120",
                    "--leakage",
                    "0.06",
                    "--out",
                    str(mit_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            combined_stdout = "\n".join([p_th.stdout, p_run.stdout, p_dec.stdout, p_mit.stdout])
            parsed = ug.parse_cli_stdout_log(combined_stdout)
            json_secs = ug.load_inputs([th_json, run_json, dec_json, mit_json])

            # Check numeric consistency (< 1e-4) between captured stdout and JSONL records
            self.assertEqual(len(parsed["theory_scan"]), len(json_secs["theory_scan"]))
            th_by_q = {r["q"]: r for r in json_secs["theory_scan"]}
            for row in parsed["theory_scan"]:
                ref = th_by_q[row["q"]]
                self.assertAlmostEqual(row["c4"], ref["c4"], delta=1e-4)
                self.assertAlmostEqual(row["c4_diag"], ref["c4_diag"], delta=1e-4)

            self.assertEqual(len(parsed["run_scan"]), len(json_secs["run_scan"]))
            run_by_q = {r["q"]: r for r in json_secs["run_scan"]}
            for row in parsed["run_scan"]:
                self.assertAlmostEqual(row["val"], run_by_q[row["q"]]["val"], delta=1e-4)

            self.assertEqual(len(parsed["decomp_single"]), 1)
            dec_ref = json_secs["decomp_single"][0]
            self.assertAlmostEqual(parsed["decomp_single"][0]["c4"], dec_ref["c4"], delta=1e-4)
            self.assertAlmostEqual(parsed["decomp_single"][0]["c4_diag_mc"], dec_ref["c4_diag_mc"], delta=1e-4)

            self.assertEqual(len(parsed["mitigate_scan"]), len(json_secs["mitigate_scan"]))
            mit_by_q = {r["q"]: r for r in json_secs["mitigate_scan"]}
            for row in parsed["mitigate_scan"]:
                ref = mit_by_q[row["q"]]
                self.assertAlmostEqual(row["c4_exact"], ref["c4_exact"], delta=1e-4)
                self.assertAlmostEqual(row["ps_raw"], ref["ps_raw"], delta=1e-4)
                self.assertAlmostEqual(row["mitigated"], ref["mitigated"], delta=1e-4)

            # Render directly from captured .log file
            log_file = td_p / "captured_cli.log"
            log_file.write_text(combined_stdout, encoding="utf-8")
            gen = ug.render_all([log_file], out_summary=td_p / "log_summary.png", save_dir=td_p / "log_plots", figs="1,5")
            _assert_valid_png(self, gen["summary"])
            _assert_valid_png(self, gen["fig01"])
            _assert_valid_png(self, gen["fig05"])

    def test_repository_generated_plots_integrity(self) -> None:
        expected_pngs = [
            HERE / "u1_otoc_trapped_ion_summary.png",
            HERE / "plots" / "01_u1_theory_sector_decomposition.png",
            HERE / "plots" / "02_zenodo_n34_n64_validation.png",
            HERE / "plots" / "03_pyqrack_3d_otoc_landscape.png",
            HERE / "plots" / "04_pyqrack_engine_feasibility_scaling.png",
            HERE / "plots" / "05_z4_coherence_and_helios_mitigation.png",
            HERE / "plots" / "06_trapped_ion_rrg_and_lightcone.png",
            HERE / "plots" / "07_nighthawk_patches_bridge_ghost_loom.png",
        ]
        for png in expected_pngs:
            _assert_valid_png(self, png, min_bytes=30_000, min_w=1500, min_h=750)

        csv_path = HERE / "data" / "u1_otoc_summary.csv"
        self.assertTrue(csv_path.exists(), f"Missing summary CSV: {csv_path}")
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreater(len(rows), 100)
        self.assertTrue(
            {"category", "topology", "N", "t", "q", "engine", "metric", "value"}.issubset(rows[0].keys())
        )
        cats = {r["category"] for r in rows}
        self.assertIn("nighthawk_seam_engines", cats)
        self.assertIn("nighthawk61_otoc", cats)

    def test_nighthawk_ace_bridge_and_ghost_loom_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runs = [
                (
                    td_p / "nd_loom.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "loom",
                        "--loom", "ghost",
                        "--loom-chips", "2",
                        "--ghost-hops", "1",
                    ],
                ),
                (
                    td_p / "nd_ace.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "ace",
                        "--ace-max-width", "6",
                        "--ace-layout", "anneal",
                    ],
                ),
                (
                    td_p / "nd_bridge.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "bridge",
                        "--bonds", "2",
                        "--bridge-rzz", "cp1",
                        "--bridge-order", "bfs",
                    ],
                ),
                (
                    td_p / "nh61_sec.jsonl",
                    [
                        "--topology", "nighthawk61",
                        "--qubits", "61",
                        "--depth", "6",
                        "--otoc-dist", "3",
                        "--charges", "0", "1", "60",
                        "--engine", "sector",
                    ],
                ),
            ]
            stdouts: List[str] = []
            json_paths: List[Path] = []
            for out_p, extra_args in runs:
                proc = subprocess.run(
                    [sys.executable, str(QRACK_SCRIPT), "run", *extra_args, "--out", str(out_p)],
                    cwd=str(REPO_ROOT),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                stdouts.append(proc.stdout)
                json_paths.append(out_p)

            parsed = ug.parse_cli_stdout_log("\n".join(stdouts))
            json_secs = ug.load_inputs(json_paths)
            self.assertEqual(len(parsed["run_scan"]), 15)
            self.assertEqual(len(json_secs["run_scan"]), 15)

            json_by_key = {(r["topology"], r["engine"], int(r["q"])): r for r in json_secs["run_scan"]}
            topos_seen = set()
            engines_seen = set()
            for row in parsed["run_scan"]:
                topos_seen.add(row["topology"])
                engines_seen.add(row["engine"])
                ref = json_by_key[(row["topology"], row["engine"], int(row["q"]))]
                self.assertAlmostEqual(row["val"], ref["val"], delta=1e-4)

            self.assertEqual(topos_seen, {"nighthawk_dual", "nighthawk61"})
            self.assertEqual(engines_seen, {"loom", "ace", "bridge", "sector"})

            bench_p = HERE / "data" / "u1_otoc_benchmark.jsonl"
            if bench_p.exists():
                gen = ug.render_all(
                    [bench_p],
                    out_summary=None,
                    save_dir=td_p / "plots",
                    figs="7",
                    csv_out=td_p / "nh.csv",
                )
                self.assertIn("fig07", gen)
                _assert_valid_png(self, gen["fig07"])

    def test_graph_selftest_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(GRAPH_SCRIPT), "--selftest"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("u1_otoc_graph.py --selftest PASSED", proc.stdout)

    def test_resource_plan_cli_and_resume(self) -> None:
        import json
        import tempfile

        p_redir = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import json, os, sys\nsys.path.insert(0, {str(HERE)!r})\n"
                    "import u1_otoc_qrack as uq\n"
                    "with uq._redirect_c_stdout_to_stderr():\n"
                    "    os.write(1, b'Device #0, Building JIT.\\n')\n"
                    "print(json.dumps({'ok': True}), flush=True)\n"
                ),
            ],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(p_redir.stdout), {"ok": True})
        self.assertNotIn("Building JIT", p_redir.stdout)
        self.assertIn("Building JIT", p_redir.stderr)

        def run_plan(cli_args):
            proc = subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "plan", *cli_args, "--json"],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            s = proc.stdout.strip()
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                dec = json.JSONDecoder()
                pos = s.find("{")
                while pos >= 0:
                    try:
                        obj, _ = dec.raw_decode(s, pos)
                        if isinstance(obj, dict) and "engine" in obj:
                            return obj
                    except json.JSONDecodeError:
                        pass
                    pos = s.find("{", pos + 1)
                raise

        p_q28 = run_plan(["--engine", "qrack", "--qubits", "28", "--vram-gb", "15"])
        self.assertTrue(p_q28["fits"])
        self.assertTrue(p_q28["resident_gpu"])

        p_q30_15 = run_plan(["--engine", "qrack", "--qubits", "30", "--vram-gb", "15"])
        self.assertFalse(p_q30_15["fits"])
        self.assertEqual(p_q30_15["mode"], "overflow")

        p_q30_22 = run_plan(["--engine", "qrack", "--qubits", "30", "--vram-gb", "22.5"])
        self.assertTrue(p_q30_22["fits"])

        p_ace = run_plan(
            [
                "--engine",
                "ace",
                "--topology",
                "nighthawk61",
                "--ace-max-width",
                "24",
                "--vram-gb",
                "22.5",
            ]
        )
        self.assertTrue(p_ace["fits"])
        self.assertLessEqual(p_ace["widest_patch"], 24)
        self.assertGreaterEqual(p_ace["patches"], 2)
        self.assertEqual(p_ace["widths"], p_ace["selected"]["widths"])
        self.assertEqual(p_ace["ace_sites"], 64)
        self.assertGreaterEqual(p_ace["boundary_qubits"], 10)
        self.assertIs(p_ace["ace_boundary_rep"], True)
        self.assertAlmostEqual(p_ace["context_gib"], 0.11, places=4)
        self.assertGreaterEqual(p_ace["mem_gib"], 0.11)
        self.assertEqual(uq.plan_otoc_ace(61, topology="nighthawk61", ace_max_width=12, host_gb=8.0)["ace_sites"], 61)
        self.assertEqual(uq.plan_otoc_ace(78, topology="nighthawk78", ace_max_width=0, vram_gb=15.0)["ace_sites"], 81)

        g78 = uq.build_matching_graph(78, topology="nighthawk78", otoc_dist=4)
        self.assertTrue(set(g78["physical_ids"]).isdisjoint({34, 62, 107}))
        self.assertIn((11, 8), g78["cells"])

        p_br = run_plan(
            [
                "--engine",
                "bridge",
                "--topology",
                "nighthawk_dual",
                "--qubits",
                "20",
                "--bridge-patches",
                "2",
                "--bonds",
                "3",
                "--vram-gb",
                "15",
            ]
        )
        self.assertTrue(p_br["fits"])
        self.assertEqual(p_br["widths"], [13, 13])
        self.assertAlmostEqual(p_br["context_gib"], 0.11, places=4)
        self.assertGreaterEqual(p_br["mem_gib"], 0.11)
        p_q12 = uq.plan_otoc_qrack(12, vram_gb=15.0)
        self.assertAlmostEqual(p_q12["context_gib"], 0.11, places=4)
        self.assertGreaterEqual(p_q12["mem_gib"], 0.11)

        sec_charges = ["0", "1", "2", "3", "4", "5", "60", "61", "62", "63"]
        p_sec40 = run_plan(["--engine", "sector", "--qubits", "64", "--charges", *sec_charges, "--host-gb", "40"])
        self.assertIn(4, p_sec40["fitting_charges"])
        self.assertIn(60, p_sec40["fitting_charges"])
        self.assertNotIn(5, p_sec40["fitting_charges"])

        p_sec9 = run_plan(["--engine", "sector", "--qubits", "64", "--charges", *sec_charges, "--host-gb", "9.0"])
        self.assertIn(3, p_sec9["fitting_charges"])
        self.assertIn(61, p_sec9["fitting_charges"])
        self.assertNotIn(4, p_sec9["fitting_charges"])
        self.assertNotIn(60, p_sec9["fitting_charges"])

        g = uq.build_matching_graph(8, topology="nighthawk_dual")
        fwd = uq.sample_forward_cycle_ops(8, 4, g)
        ops = uq.build_echo_ops(fwd, g["qb"], g["qm"], k_order=2, light_cone=True)
        lp = uq.plan_otoc_loom(
            8,
            ops=ops,
            qm=g["qm"],
            loom_mode="ghost",
            loom_chips=2,
            ghost_hops=1,
            ghost_max_width=10,
            graph=g,
        )
        lr = uq.run_otoc_loom(
            8,
            ops,
            [0],
            g["qm"],
            loom_mode="ghost",
            loom_chips=2,
            ghost_hops=1,
            ghost_max_width=10,
            graph=g,
        )
        self.assertEqual(lp["chip_widths"], lr["chip_widths"])
        self.assertEqual(lp["widest_chip"], lr["widest_chip"])
        self.assertEqual(lp["total_ghosts"], lr["total_ghosts"])
        self.assertIn("val", lr)

        g61 = uq.build_matching_graph(61, topology="nighthawk61", otoc_dist=4)
        fwd61 = uq.sample_forward_cycle_ops(61, 12, g61, gate_seed=11685)
        e61 = uq.build_echo_ops(fwd61, g61["qb"], g61["qm"], k_order=2, light_cone=True)
        p_loom4 = uq.plan_otoc_loom(
            61,
            ops=e61,
            qm=g61["qm"],
            loom_mode="ghost",
            loom_chips=4,
            ghost_hops=1,
            ghost_max_width=24,
            graph=g61,
            vram_gb=15.0,
        )
        adj61 = [[] for _ in range(61)]
        for u_e, v_e in g61["edges"]:
            adj61[u_e].append(v_e)
            adj61[v_e].append(u_e)

        def _bfs61(start: int) -> List[int]:
            dists = [-1] * 61
            dists[start] = 0
            q_bfs = [start]
            for cur in q_bfs:
                for nxt in adj61[cur]:
                    if dists[nxt] < 0:
                        dists[nxt] = dists[cur] + 1
                        q_bfs.append(nxt)
            return dists

        ds61, dt61 = _bfs61(g61["qm"]), _bfs61(g61["qb"])
        corr61 = {q for q in range(61) if ds61[q] + dt61[q] == ds61[g61["qb"]]}
        co4 = p_loom4["chip_of"]
        corr_chips4 = {co4[q] for q in corr61}
        corr_cuts4 = sum(1 for u_e, v_e in g61["edges"] if u_e in corr61 and v_e in corr61 and co4[u_e] != co4[v_e])
        self.assertLessEqual(len(corr_chips4), 2)
        self.assertLessEqual(corr_cuts4, 1)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            png_path = tmp_dir / "nh61_loom_plan.png"
            p_loom = run_plan(
                [
                    "--engine",
                    "loom",
                    "--topology",
                    "nighthawk61",
                    "--otoc-dist",
                    "4",
                    "--loom-chips",
                    "6",
                    "--ghost-hops",
                    "1",
                    "--ghost-max-width",
                    "19",
                    "--vram-gb",
                    "15",
                    "--png",
                    str(png_path),
                ]
            )
            self.assertTrue(p_loom["fits"])
            self.assertEqual(p_loom["widest_chip"], 19)
            self.assertAlmostEqual(p_loom["ghost_coverage"], 1.0, places=6)
            self.assertEqual(p_loom["exact_home_cross_rzz"], 498)
            self.assertEqual(p_loom["cross_chip_rzz"], 498)
            self.assertAlmostEqual(p_loom["context_gib"], 0.11, places=4)
            self.assertGreaterEqual(p_loom["mem_gib"], 0.11)
            _assert_valid_png(self, png_path, min_bytes=20_000, min_w=800, min_h=500)

            out_jsonl = tmp_dir / "resume_sector.jsonl"
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--engine",
                    "sector",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--charges",
                    "0",
                    "1",
                    "--out",
                    str(out_jsonl),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--engine",
                    "sector",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--charges",
                    "0",
                    "1",
                    "4",
                    "--resume",
                    "--out",
                    str(out_jsonl),
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("# resume: 2 cached, wrote 1 new", proc2.stdout)
            rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual({int(r["q"]) for r in rows}, {0, 1, 4})
            parsed_log = ug.parse_cli_stdout_log(proc2.stdout)
            self.assertEqual(len(parsed_log["run_scan"]), 3)
            self.assertEqual({int(r["q"]) for r in parsed_log["run_scan"]}, {0, 1, 4})

            p_wd = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--engine",
                    "sector",
                    "--qubits",
                    "16",
                    "--depth",
                    "12",
                    "--charges",
                    "6",
                    "7",
                    "8",
                    "--max-rss-gb",
                    "0.001",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_wd.returncode, 3)
            self.assertIn("[watchdog] resident memory", p_wd.stderr)

            p_wd_ok = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--engine",
                    "sector",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--charges",
                    "0",
                    "1",
                    "--max-rss-gb",
                    "4.0",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_wd_ok.returncode, 0)

            p_miss = subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "zenodo", "--zip", str(tmp_dir / "missing_zenodo.zip")],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(p_miss.returncode, 0)
            self.assertIn("Zenodo archive not found", p_miss.stderr)

            import zipfile

            body_qasm = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nrzz(0.3) q[0],q[1];\nrzz(0.2) q[2],q[3];\n'
            layer1_q0 = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\n'
            layer1_q1 = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[4];\nx q[1];\n'
            syn_zip = tmp_dir / "synthetic_zenodo.zip"
            with zipfile.ZipFile(syn_zip, "w") as zf:
                zf.writestr("u1_otoc_circuits/N34_seed11685/values.csv", "order,t,q,val,backend\nC2,10,0,1.0,ref\n")
                zf.writestr("u1_otoc_circuits/N34_seed11685/meta.json", json.dumps({"qm": 0}))
                zf.writestr("u1_otoc_circuits/N64_t14_seed11685/meta.json", json.dumps({"qm": 0}))
                for folder in ("C2_t10", "C4_t10", "C4_t12", "C4_t50"):
                    zf.writestr(f"u1_otoc_circuits/N34_seed11685/{folder}/body.qasm", body_qasm)
                    zf.writestr(f"u1_otoc_circuits/N34_seed11685/{folder}/layer1_q00.qasm", layer1_q0)
                    if folder == "C2_t10":
                        zf.writestr(f"u1_otoc_circuits/N34_seed11685/{folder}/layer1_q01.qasm", layer1_q1)
                zf.writestr("u1_otoc_circuits/N64_t14_seed11685/body.qasm", body_qasm)
                zf.writestr("u1_otoc_circuits/N64_t14_seed11685/layer1_q00.qasm", layer1_q0)

            zen_out = tmp_dir / "zen_resume.jsonl"
            p_z1 = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "zenodo",
                    "--zip",
                    str(syn_zip),
                    "--n34-charges",
                    "0",
                    "1",
                    "9",
                    "--n64-charges",
                    "0",
                    "5",
                    "--max-rss-gb",
                    "4.0",
                    "--resume",
                    "--out",
                    str(zen_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_z1.returncode, 0, msg=p_z1.stderr)
            self.assertIn("missing layer1 QASM", p_z1.stderr)
            self.assertIn("n/a", p_z1.stdout)
            zen_rows = [json.loads(line) for line in zen_out.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(zen_rows), 6)

            p_z2 = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "zenodo",
                    "--zip",
                    str(syn_zip),
                    "--n34-charges",
                    "0",
                    "1",
                    "9",
                    "--n64-charges",
                    "0",
                    "5",
                    "--resume",
                    "--out",
                    str(zen_out),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(p_z2.returncode, 0, msg=p_z2.stderr)
            self.assertIn("# resume: 6 cached, wrote 0 new", p_z2.stdout)

        self.assertEqual(uq._selftest_qrack_tol(4), 5e-3)
        self.assertEqual(uq._selftest_qrack_tol(8), 2e-4)
        self.assertEqual(uq._selftest_qrack_tol(16), 1e-5)

        class _LegacyBridge:
            def __init__(self, n: int, p: int):
                self.n = n
                self.P = p
                base, rem = divmod(n, p)
                sizes = [base + (1 if k >= p - rem else 0) for k in range(p)]
                start = [sum(sizes[:k]) for k in range(p)]
                self.side = {
                    q: (k, i)
                    for k in range(p)
                    for i, q in enumerate(range(start[k], start[k] + sizes[k]))
                }
                self.ops = []

            def x(self, q):
                self.ops.append(("x", q))

            def u(self, q, th, ph, lm):
                self.ops.append(("u", q, th, ph, lm))

            def mcx(self, c, t):
                self.ops.append(("mcx", tuple(c), t))

            def mcmtrx(self, c, m, t):
                self.ops.append(("mcmtrx", tuple(c), t))

            def out_ket(self):
                # Normalized state where qubit 0 is |1> (prob(0)=0.25) and qubit 1 is |0> (prob(1)=0.75)
                import math

                return [0.0, 0.5, math.sqrt(0.75), 0.0]

        dummy = _LegacyBridge(8, 2)
        self.assertEqual(uq._bridge_patch_of(dummy, 0), 0)
        self.assertEqual(uq._bridge_patch_of(dummy, 4), 1)
        del dummy.side
        self.assertEqual(uq._bridge_patch_of(dummy, 0), 0)
        self.assertEqual(uq._bridge_patch_of(dummy, 4), 1)
        uq._apply_bridge_op(dummy, "z", (0,), None)
        uq._apply_bridge_op(dummy, "rz", (1,), 0.4)
        uq._apply_bridge_op(dummy, "rzz", (0, 4), 0.5, rzz_mode="cp1")
        uq._apply_bridge_op(dummy, "rzz", (0, 4), 0.5, rzz_mode="cx2")
        uq._apply_bridge_op(dummy, "rzz", (0, 1), 0.5, rzz_mode="cp1")
        self.assertTrue(any(op[0] == "mcmtrx" for op in dummy.ops))
        self.assertTrue(any(op[0] == "mcx" for op in dummy.ops))
        self.assertAlmostEqual(uq._bridge_prob(dummy, 0), 0.25, places=6)
        self.assertAlmostEqual(uq._bridge_prob(dummy, 1), 0.75, places=6)

    def test_colab_notebook_scaling_profiles(self) -> None:
        import json

        nb_path = HERE / "u1_otoc_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 15)

        import re

        code_cells = {}
        md_cells = []
        for idx, cell in enumerate(cells):
            src = "".join(cell.get("source", []))
            if cell.get("cell_type") == "code":
                try:
                    ast.parse(src)
                except SyntaxError as exc:
                    self.fail(f"Notebook code cell #{idx} ({cell.get('id')}) failed ast.parse: {exc}")
                if cell.get("id"):
                    code_cells[cell["id"]] = src
            elif cell.get("cell_type") == "markdown":
                md_cells.append(src)
                self.assertNotIn("colab-badge.svg", src)
                self.assertNotIn("<img", src.lower())
                self.assertIsNone(re.search(r"!\[[^\]]*\]\(\s*https?://", src))

        self.assertGreater(len(md_cells), 0)
        self.assertIn(
            "[Open in Colab](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/qecho/u1_otoc_colab.ipynb)",
            md_cells[0],
        )

        self.assertIn("u1-setup", code_cells)
        for ln in code_cells["u1-setup"].splitlines():
            if '"uninstall"' in ln:
                self.assertIn('"--root-user-action=ignore"', ln)
        self.assertIn("def _has_opencl_gpu(", code_cells["u1-setup"])
        self.assertIn("has_nvidia or has_opencl_gpu", code_cells["u1-setup"])
        ocl_body = code_cells["u1-setup"].split("def _has_opencl_gpu(", 1)[1].split("\nhas_nvidia =", 1)[0]
        ocl_fn_src = "import subprocess, sys\ndef _has_opencl_gpu(" + ocl_body
        ocl_ns = {}
        exec(ocl_fn_src, ocl_ns)
        self.assertIsInstance(ocl_ns["_has_opencl_gpu"](), bool)

        self.assertIn("u1-selftest", code_cells)
        self.assertIn('globals().get("USE_GPU"', code_cells["u1-selftest"])
        self.assertIn("u1-fetch", code_cells)
        self.assertIn('"u1_otoc_colab.ipynb"', code_cells["u1-fetch"])
        self.assertIn('"PYTHONUNBUFFERED": "1"', code_cells["u1-fetch"])
        self.assertIn("u1-gpu-sweep", code_cells)
        self.assertIn('globals().get("USE_GPU"', code_cells["u1-gpu-sweep"])
        self.assertIn("gpu_run_cli_args(RESOURCE_CONFIG)", code_cells["u1-gpu-sweep"])
        self.assertIn("*multi_gpu_flags", code_cells["u1-gpu-sweep"])
        self.assertIn("u1-nighthawk", code_cells)
        self.assertIn('globals().get("USE_GPU"', code_cells["u1-nighthawk"])
        self.assertIn("gpu_run_cli_args(RESOURCE_CONFIG)", code_cells["u1-nighthawk"])
        self.assertIn("*multi_gpu_flags", code_cells["u1-nighthawk"])
        self.assertIn("def _with_depth(", code_cells["u1-nighthawk"])
        self.assertIn('_with_depth(loom_p["run_args"], NH_DEPTH)', code_cells["u1-nighthawk"])
        self.assertIn('_with_depth(ace_p["run_args"], NH_DEPTH)', code_cells["u1-nighthawk"])
        self.assertIn('_with_depth(tp["run_args"], NH_DEPTH)', code_cells["u1-nighthawk"])
        self.assertIn('cfg_t.get("sector_planned_gib"', code_cells["u1-nighthawk"])
        self.assertIn("[TIMEOUT:", code_cells["u1-nighthawk"])
        self.assertIn("u1-plot", code_cells)
        self.assertIn('globals().get("USE_GPU"', code_cells["u1-plot"])
        self.assertIn('globals().get("ZENODO_ZIP"', code_cells["u1-plot"])

        probe_src = code_cells.get("u1-resource-probe")
        self.assertIsNotNone(probe_src, "Missing u1-resource-probe cell in u1_otoc_colab.ipynb")
        self.assertIn('"USE_GPU" not in globals()', probe_src)
        marker = "# --- Execute probe & dimensioning ---"
        self.assertIn(marker, probe_src)
        ns = {}
        exec(probe_src.split(marker, 1)[0], ns)

        real_probe = ns["run_plan_json"](
            ["--engine", "qrack", "--qubits", "20", "--host-gb", "4.0"],
            qrack_script=str(QRACK_SCRIPT),
        )
        self.assertTrue(real_probe["fits"])

        parser = uq.build_arg_parser()
        plan_cache = {}

        def local_plan_fn(cli_args):
            key = tuple(str(x) for x in cli_args)
            if key in plan_cache:
                return plan_cache[key]
            parsed = parser.parse_args(["plan", *key, "--json"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                uq.cmd_plan(parsed)
            data = json.loads(buf.getvalue())
            plan_cache[key] = data
            return data

        def gpu_dev(idx: int, name: str, vram_gib: float, max_alloc_gib: float, pci: str, dup=None):
            return {
                "index": idx,
                "type": "GPU",
                "platform": "NVIDIA CUDA",
                "device": name,
                "global_mem_gib": vram_gib,
                "max_alloc_gib": max_alloc_gib,
                "free_mem_gib": None,
                "pci": pci,
                "duplicate_of": dup,
            }

        multi_gpu_devs = [
            gpu_dev(i, "NVIDIA GeForce 8G", 8.0, 2.0, f"0000:0{i + 1}:00.0") for i in range(6)
        ] + [
            gpu_dev(6 + i, "NVIDIA GeForce 8G (RustiCL)", 8.0, 2.0, f"0000:0{i + 1}:00.0", dup=i) for i in range(6)
        ]

        profiles = {
            "tiny_cpu": ({"total_gib": 4.0, "avail_gib": 4.0}, [], 2),
            "std_cpu": ({"total_gib": 12.7, "avail_gib": 12.7}, [], 2),
            "high_cpu": ({"total_gib": 51.0, "avail_gib": 51.0}, [], 8),
            "t4": ({"total_gib": 12.7, "avail_gib": 12.7}, [gpu_dev(0, "Tesla T4", 15.0, 3.75, "0000:00:04.0")], 2),
            "l4": ({"total_gib": 51.0, "avail_gib": 51.0}, [gpu_dev(0, "NVIDIA L4", 22.5, 5.62, "0000:00:04.0")], 12),
            "a100_40": (
                {"total_gib": 83.5, "avail_gib": 83.5},
                [gpu_dev(0, "NVIDIA A100-SXM4-40GB", 40.0, 10.0, "0000:00:04.0")],
                12,
            ),
            "a100_80": (
                {"total_gib": 167.0, "avail_gib": 167.0},
                [gpu_dev(0, "NVIDIA A100-SXM4-80GB", 80.0, 20.0, "0000:00:04.0")],
                12,
            ),
            "multi_gpu": ({"total_gib": 64.0, "avail_gib": 64.0}, multi_gpu_devs, 6),
            "local_48c_contended": (
                {"total_gib": 80.31, "avail_gib": 71.54},
                [
                    {
                        "index": 0,
                        "type": "GPU",
                        "platform": "rusticl",
                        "device": "AMD Radeon Pro VII",
                        "global_mem_gib": 16.0,
                        "max_alloc_gib": 2.0,
                        "free_mem_gib": 12.28,
                        "pci": "0000:05:00.0",
                        "duplicate_of": None,
                    }
                ],
                48,
            ),
        }

        sized = {}
        for name, (sys_ram, ocl_devs, cores) in profiles.items():
            cfg = ns["dimension_resources"](sys_ram, ocl_devs, amp_bytes=8, cpu_cores=cores)
            ns["size_all_workloads"](cfg, plan_fn=local_plan_fn)
            sized[name] = cfg
            for wkey in ("qrack_rrg", "zenodo", "nighthawk61", "nighthawk78", "nighthawk_dual", "grid2d"):
                self.assertIn(wkey, cfg["workloads"])

        self.assertLessEqual(
            sized["tiny_cpu"]["workloads"]["qrack_rrg"]["frontier_n"],
            sized["std_cpu"]["workloads"]["qrack_rrg"]["frontier_n"],
        )
        self.assertLessEqual(
            sized["std_cpu"]["workloads"]["qrack_rrg"]["frontier_n"],
            sized["high_cpu"]["workloads"]["qrack_rrg"]["frontier_n"],
        )
        self.assertLessEqual(
            sized["tiny_cpu"]["workloads"]["qrack_rrg"]["paged_max_n"],
            sized["std_cpu"]["workloads"]["qrack_rrg"]["paged_max_n"],
        )
        self.assertLessEqual(
            sized["std_cpu"]["workloads"]["qrack_rrg"]["paged_max_n"],
            sized["high_cpu"]["workloads"]["qrack_rrg"]["paged_max_n"],
        )

        self.assertGreaterEqual(sized["t4"]["workloads"]["qrack_rrg"]["paged_max_n"], 28)
        self.assertLessEqual(
            sized["t4"]["workloads"]["qrack_rrg"]["paged_max_n"],
            sized["l4"]["workloads"]["qrack_rrg"]["paged_max_n"],
        )
        self.assertLessEqual(
            sized["l4"]["workloads"]["qrack_rrg"]["paged_max_n"],
            sized["a100_40"]["workloads"]["qrack_rrg"]["paged_max_n"],
        )
        self.assertLessEqual(
            sized["a100_40"]["workloads"]["qrack_rrg"]["paged_max_n"],
            sized["a100_80"]["workloads"]["qrack_rrg"]["paged_max_n"],
        )
        self.assertGreaterEqual(sized["a100_80"]["workloads"]["qrack_rrg"]["paged_max_n"], 32)

        self.assertNotIn(4, sized["std_cpu"]["workloads"]["zenodo"]["n64_max_charges"])
        self.assertIn(4, sized["high_cpu"]["workloads"]["zenodo"]["n64_max_charges"])
        self.assertIn(60, sized["high_cpu"]["workloads"]["zenodo"]["n64_max_charges"])
        self.assertIn(4, sized["local_48c_contended"]["workloads"]["zenodo"]["n64_max_charges"])
        self.assertIn(60, sized["local_48c_contended"]["workloads"]["zenodo"]["n64_max_charges"])
        self.assertNotIn(4, sized["local_48c_contended"]["workloads"]["zenodo"]["n64_quick_charges"])
        self.assertNotIn(60, sized["local_48c_contended"]["workloads"]["zenodo"]["n64_quick_charges"])
        self.assertGreater(sized["local_48c_contended"]["workloads"]["nighthawk61"]["sector_planned_gib"], 1.2)

        self.assertEqual(sized["multi_gpu"]["n_gpus"], 6)
        self.assertGreaterEqual(sized["multi_gpu"]["workloads"]["qrack_rrg"]["paged_max_n"], 31)

        self.assertIn("Zenodo N34 / N64 quick", probe_src)
        self.assertIn("0.12 if USE_GPU_EFF else 0.05", code_cells["u1-nighthawk"])
        self.assertEqual(sized["t4"]["workloads"]["nighthawk61"]["ace"]["ace_sites"], 64)
        self.assertGreaterEqual(sized["t4"]["workloads"]["nighthawk61"]["ace"]["boundary_qubits"], 10)
        self.assertLessEqual(sized["std_cpu"]["workloads"]["nighthawk61"]["ace"]["ace_max_width"], 20)
        self.assertLessEqual(
            sized["t4"]["workloads"]["zenodo"]["quick_gib"],
            sized["t4"]["workloads"]["zenodo"]["max_gib"],
        )
        exec_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertEqual(len(exec_cells), 9)
        self.assertTrue(all(bool(c.get("outputs")) for c in exec_cells))

        scaled_t4 = ns["dimension_resources"](
            profiles["t4"][0],
            profiles["t4"][1],
            amp_bytes=8,
            cpu_cores=2,
            plan_scale=1.25,
        )
        self.assertAlmostEqual(ns["plan_vram_gib"](scaled_t4), 18.75, places=2)
        self.assertAlmostEqual(scaled_t4["max_alloc_gib"], 3.75, places=2)

        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QRACK_OCL_DEFAULT_DEVICE", None)
            os.environ.pop("_U1_OTOC_AUTO_OCL_DEFAULT_DEVICE", None)
            mg_ram, mg_devs, mg_cores = profiles["multi_gpu"]
            mg1 = ns["dimension_resources"](mg_ram, mg_devs, amp_bytes=8, cpu_cores=mg_cores)
            self.assertEqual(mg1["n_gpus"], 6)

            auto_idx = str(mg1["gpu_indices"][0])
            os.environ["QRACK_OCL_DEFAULT_DEVICE"] = auto_idx
            os.environ["_U1_OTOC_AUTO_OCL_DEFAULT_DEVICE"] = auto_idx
            mg2 = ns["dimension_resources"](mg_ram, mg_devs, amp_bytes=8, cpu_cores=mg_cores)
            self.assertEqual(mg2["n_gpus"], 6)
            self.assertEqual(len(mg2["gpu_indices"]), 6)

            os.environ["QRACK_OCL_DEFAULT_DEVICE"] = "2"
            mg3 = ns["dimension_resources"](mg_ram, mg_devs, amp_bytes=8, cpu_cores=mg_cores)
            self.assertEqual(mg3["n_gpus"], 1)
            self.assertEqual(mg3["gpu_indices"], [2])

            os.environ.pop("QRACK_OCL_DEFAULT_DEVICE", None)
            os.environ.pop("_U1_OTOC_AUTO_OCL_DEFAULT_DEVICE", None)
            os.environ.pop("QRACK_QPAGER_DEVICES", None)
            os.environ.pop("_U1_OTOC_AUTO_OCL_GPU_LIST", None)
            dual_platform_distinct = [
                {
                    "index": 0,
                    "type": "GPU",
                    "platform": "rusticl",
                    "device": "AMD Radeon Pro VII",
                    "global_mem_gib": 16.0,
                    "max_alloc_gib": 4.0,
                    "free_mem_gib": None,
                    "pci": "0000:05:00.0",
                    "duplicate_of": None,
                },
                {
                    "index": 1,
                    "type": "GPU",
                    "platform": "NVIDIA CUDA",
                    "device": "GTX 1080 Ti",
                    "global_mem_gib": 11.0,
                    "max_alloc_gib": 2.75,
                    "free_mem_gib": None,
                    "pci": "0000:01:00.0",
                    "duplicate_of": None,
                },
            ]
            dual_cfg = ns["dimension_resources"](
                {"total_gib": 64.0, "avail_gib": 64.0},
                dual_platform_distinct,
                amp_bytes=8,
                cpu_cores=16,
            )
            ns["size_all_workloads"](dual_cfg, plan_fn=local_plan_fn)
            self.assertEqual(dual_cfg["n_gpus"], 2)
            self.assertEqual(dual_cfg["gpu_indices"], [0, 1])
            self.assertEqual(dual_cfg["gpu_vrams"], [16.0, 11.0])
            self.assertAlmostEqual(dual_cfg["total_vram_gib"], 27.0, places=2)
            self.assertGreaterEqual(dual_cfg["workloads"]["qrack_rrg"]["frontier_n"], 29)
            dual_cli = ns["gpu_run_cli_args"](dual_cfg)
            self.assertIn("--gpus", dual_cli)
            self.assertEqual(dual_cli[dual_cli.index("--gpus") + 1], "0,1")
            self.assertIn("--vram-gbs", dual_cli)
            self.assertEqual(dual_cli[dual_cli.index("--vram-gbs") + 1], "16,11")

            dup_pci_devs = [
                {
                    "index": 0,
                    "type": "GPU",
                    "platform": "rusticl",
                    "device": "AMD Radeon Pro VII",
                    "global_mem_gib": 16.0,
                    "max_alloc_gib": 4.0,
                    "free_mem_gib": None,
                    "pci": "0000:05:00.0",
                    "duplicate_of": None,
                },
                {
                    "index": 1,
                    "type": "GPU",
                    "platform": "clvk",
                    "device": "AMD Radeon Pro VII",
                    "global_mem_gib": 15.75,
                    "max_alloc_gib": 3.94,
                    "free_mem_gib": None,
                    "pci": "0000:05:00.0",
                    "duplicate_of": 0,
                },
            ]
            dup_default = ns["dimension_resources"](
                {"total_gib": 64.0, "avail_gib": 64.0},
                dup_pci_devs,
                amp_bytes=8,
                cpu_cores=16,
            )
            self.assertEqual(dup_default["n_gpus"], 1)
            self.assertEqual(dup_default["gpu_indices"], [0])
            dup_override = ns["dimension_resources"](
                {"total_gib": 64.0, "avail_gib": 64.0},
                dup_pci_devs,
                amp_bytes=8,
                cpu_cores=16,
                override_gpus="0,1",
            )
            self.assertEqual(dup_override["n_gpus"], 2)
            self.assertEqual(dup_override["gpu_indices"], [0, 1])

        noisy = (
            'Device #0, Building JIT.\nDefault platform: rusticl\n'
            '{"engine": "loom", "fits": true}\nOpenCL device #0: AMD Radeon Pro VII\n'
        )
        self.assertEqual(ns["_extract_json_object"](noisy), {"engine": "loom", "fits": True})

        tracer_src = code_cells.get("u1-plan-maps-tracer")
        self.assertIsNotNone(tracer_src, "Missing u1-plan-maps-tracer cell in u1_otoc_colab.ipynb")
        self.assertIn("def _cmd_uses_gpu(", tracer_src)
        bench_fn_src = (
            "def _cmd_uses_gpu("
            + tracer_src.split("def _cmd_uses_gpu(", 1)[1].split("# Render topology & partition plan maps", 1)[0]
        )

        import re
        import threading
        import time

        trace_calls: List[Dict[str, Any]] = []
        mem_state: Dict[str, Any] = {
            "phase": "base",
            "base": {0: 0.0, "host": 1.0},
            "peak": {0: 0.0, "host": 1.5},
            "peak_hits": 0,
            "target_hits": 2,
            "lines": [],
            "event": threading.Event(),
        }

        def fake_device_mem_used_gib(_devs):
            if mem_state["phase"] == "peak":
                mem_state["peak_hits"] += 1
                if mem_state["peak_hits"] >= mem_state.get("target_hits", 2):
                    mem_state["event"].set()
                return dict(mem_state["peak"])
            return dict(mem_state["base"])

        def fake_run_logged(_cmd, timeout=None, on_line=None):
            mem_state["phase"] = "peak"
            mem_state["event"].wait(timeout=2.0)
            if on_line is not None and mem_state.get("lines"):
                for ln in mem_state["lines"]:
                    on_line(ln)
                mem_state["event"].clear()
                mem_state["target_hits"] = mem_state["peak_hits"] + 2
                mem_state["event"].wait(timeout=2.0)
            return {"rc": 0, "out": "", "seconds": 0.05, "timed_out": False}

        def spy_save_mem_trace(trace, keys, labels, workers, planned, capacity, stem):
            trace_calls.append(
                {
                    "trace_len": len(trace),
                    "qs": [r["q"] for r in trace],
                    "keys": list(keys),
                    "labels": dict(labels),
                    "workers": list(workers),
                    "planned": planned,
                    "capacity": capacity,
                    "stem": stem,
                }
            )

        tns: Dict[str, Any] = {
            "re": re,
            "threading": threading,
            "time": time,
            "MEM_TRACE": True,
            "MEM_TRACE_PER_WORKER": True,
            "SAMPLE_EVERY_S": 0.005,
            "SERIES": ["#2563eb", "#ea580c"],
            "RESOURCE_CONFIG": {"stack": "opencl-gpu", "vram_gib": 14.56, "sys_total_gib": 12.67},
            "OCL_DEVS": [{"index": 0, "global_mem_gib": 14.56}],
            "device_mem_used_gib": fake_device_mem_used_gib,
            "nvidia_worker_mem_gib": lambda: {},
            "run_logged": fake_run_logged,
            "_proc_start": lambda pid: pid,
            "save_mem_trace": spy_save_mem_trace,
        }
        exec(bench_fn_src, tns)

        self.assertFalse(tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "zenodo", "--download"], "opencl-gpu"))
        self.assertFalse(tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "--gpu", "zenodo"], "opencl-gpu"))
        self.assertFalse(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "run", "--engine", "sector"], "opencl-gpu")
        )
        self.assertFalse(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "sector"], "opencl-gpu")
        )
        self.assertFalse(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine=sector"], "opencl-gpu")
        )
        self.assertFalse(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "run", "--engine", "qrack"], "opencl-gpu")
        )
        self.assertTrue(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "qrack"], "opencl-gpu")
        )
        self.assertFalse(
            tns["_cmd_uses_gpu"](["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "qrack"], "system-ram-cpu")
        )
        self.assertEqual(
            tns["_cmd_charges"](
                ["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "qrack", "--charges", "1", "14", "--vram-gb", "12.28"]
            ),
            [1, 14],
        )

        # Case 1: CPU-only zenodo command on an opencl-gpu host
        out_cpu = io.StringIO()
        with contextlib.redirect_stdout(out_cpu):
            res_cpu = tns["bench_otoc"](
                "Zenodo CPU-on-GPU",
                ["python", "u1_otoc_qrack.py", "zenodo", "--download"],
                1.0,
                "data/test_zen",
            )
        self.assertEqual(res_cpu["target"], "host")
        self.assertFalse(res_cpu["contended"])
        self.assertAlmostEqual(res_cpu["main_used"], 0.5, places=6)
        self.assertAlmostEqual(res_cpu["gpu_used"], 0.0, places=6)
        self.assertAlmostEqual(res_cpu["host_used"], 0.5, places=6)
        self.assertIn("planned=1.00 GiB (host)", out_cpu.getvalue())
        self.assertIn("peak / planned (host) = 50%", out_cpu.getvalue())
        self.assertEqual(len(trace_calls), 1)
        self.assertEqual(trace_calls[0]["keys"], ["host"])
        self.assertAlmostEqual(trace_calls[0]["planned"], 2.0, places=6)
        self.assertAlmostEqual(trace_calls[0]["capacity"], 12.67, places=6)

        # Case 2: GPU qrack command on the same opencl-gpu host
        mem_state["phase"] = "base"
        mem_state["base"] = {0: 0.1, "host": 1.0}
        mem_state["peak"] = {0: 2.1, "host": 1.2}
        mem_state["peak_hits"] = 0
        mem_state["target_hits"] = 2
        mem_state["lines"] = []
        mem_state["event"] = threading.Event()
        out_gpu = io.StringIO()
        with contextlib.redirect_stdout(out_gpu):
            res_gpu = tns["bench_otoc"](
                "RRG GPU Run",
                ["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "qrack"],
                2.0,
                "data/test_rrg",
            )
        self.assertEqual(res_gpu["target"], "GPU")
        self.assertFalse(res_gpu["contended"])
        self.assertAlmostEqual(res_gpu["main_used"], 2.0, places=6)
        self.assertAlmostEqual(res_gpu["gpu_used"], 2.0, places=6)
        self.assertAlmostEqual(res_gpu["host_used"], 0.2, places=6)
        self.assertIn("planned=2.00 GiB (GPU)", out_gpu.getvalue())
        self.assertIn("peak / planned (GPU) = 100%", out_gpu.getvalue())
        self.assertEqual(len(trace_calls), 2)
        self.assertEqual(trace_calls[1]["keys"], [0, "host"])
        self.assertAlmostEqual(trace_calls[1]["planned"], 2.1, places=6)
        self.assertAlmostEqual(trace_calls[1]["capacity"], 14.56, places=6)

        # Case 3: Contended GPU run (base 15.01 / 16.00 GiB) + charge band tracking
        tns["OCL_DEVS"] = [{"index": 0, "global_mem_gib": 16.0}]
        tns["RESOURCE_CONFIG"] = {"stack": "opencl-gpu", "vram_gib": 16.0, "sys_total_gib": 80.31}
        mem_state["phase"] = "base"
        mem_state["base"] = {0: 15.01, "host": 10.0}
        mem_state["peak"] = {0: 15.92, "host": 14.18}
        mem_state["peak_hits"] = 0
        mem_state["target_hits"] = 2
        mem_state["lines"] = ["  1    0.879252    0.947739  -0.068487   10.000\n"]
        mem_state["event"] = threading.Event()
        out_contended = io.StringIO()
        with contextlib.redirect_stdout(out_contended):
            res_contended = tns["bench_otoc"](
                "Contended Frontier N=28",
                ["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "qrack", "--charges", "1", "14"],
                2.0,
                "data/test_contended",
            )
        self.assertEqual(res_contended["target"], "GPU")
        self.assertTrue(res_contended["contended"])
        self.assertAlmostEqual(res_contended["live_free_gib"], 0.99, places=2)
        self.assertIn("live GPU contention before", out_contended.getvalue())
        self.assertIn("GPU contention: base=15.01 GiB", out_contended.getvalue())
        self.assertIn("(contended;", out_contended.getvalue())
        self.assertIn("planned=2.00 GiB (GPU)", out_contended.getvalue())
        self.assertIn("peak / planned (GPU)", out_contended.getvalue())
        self.assertEqual(len(trace_calls), 3)
        self.assertIn(1, trace_calls[2]["qs"])
        self.assertIn(14, trace_calls[2]["qs"])

        # Case 4: Real save_mem_trace PNG render when base+planned exceeds device capacity
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        save_fn_src = (
            "def save_mem_trace("
            + tracer_src.split("def save_mem_trace(", 1)[1].split("def _cmd_uses_gpu(", 1)[0]
        )
        displayed: List[Any] = []
        sns: Dict[str, Any] = {
            "csv": csv,
            "plt": plt,
            "SERIES": ["#2563eb", "#ea580c"],
            "Image": lambda filename: filename,
            "display": displayed.append,
        }
        exec(save_fn_src, sns)
        with tempfile.TemporaryDirectory() as td_mem:
            stem = str(Path(td_mem) / "contended_trace")
            fake_trace = [
                {"t": 0.0, "q": 1, "mem": {0: 15.01, "host": 10.0}, "workers": {}},
                {"t": 10.0, "q": 14, "mem": {0: 15.92, "host": 14.18}, "workers": {}},
            ]
            sns["save_mem_trace"](
                fake_trace,
                [0, "host"],
                {0: "GPU 0", "host": "host RAM"},
                [],
                17.01,
                16.0,
                stem,
            )
            self.assertTrue(Path(f"{stem}.mem.csv").is_file())
            png_trace = Path(f"{stem}.mem.png")
            _assert_valid_png(self, png_trace, min_bytes=5_000, min_w=600, min_h=250)
            self.assertEqual(displayed, [f"{stem}.mem.png"])

        # Case 5: Mocked 2-GPU bench_otoc trace (per-GPU delta breakdown + valid 2-GPU PNG)
        tns["OCL_DEVS"] = [
            {"index": 0, "global_mem_gib": 16.0},
            {"index": 1, "global_mem_gib": 11.0},
        ]
        tns["RESOURCE_CONFIG"] = {
            "stack": "opencl-gpu",
            "vram_gib": 11.0,
            "total_vram_gib": 27.0,
            "sys_total_gib": 80.0,
        }
        mem_state["phase"] = "base"
        mem_state["base"] = {0: 0.2, 1: 0.3, "host": 2.0}
        mem_state["peak"] = {0: 2.2, 1: 1.8, "host": 2.5}
        mem_state["peak_hits"] = 0
        mem_state["target_hits"] = 2
        mem_state["lines"] = ["  4    0.750000    0.750000  +0.000000   1.000\n"]
        mem_state["event"] = threading.Event()
        out_mgpu = io.StringIO()
        with contextlib.redirect_stdout(out_mgpu):
            res_mgpu = tns["bench_otoc"](
                "Multi-GPU Loom",
                ["python", "u1_otoc_qrack.py", "--gpu", "run", "--engine", "loom", "--gpus", "0,1"],
                4.0,
                "data/test_mgpu",
            )
        self.assertEqual(res_mgpu["target"], "GPU")
        self.assertFalse(res_mgpu["contended"])
        self.assertAlmostEqual(res_mgpu["gpu_used"], 3.5, places=6)
        self.assertIn("per-GPU delta:", out_mgpu.getvalue())
        self.assertIn("GPU 0=2.00 GiB (peak 2.20)", out_mgpu.getvalue())
        self.assertIn("GPU 1=1.50 GiB (peak 1.80)", out_mgpu.getvalue())
        self.assertEqual(trace_calls[-1]["keys"], [0, 1, "host"])
        self.assertIsNotNone(trace_calls[-1]["planned"])
        self.assertAlmostEqual(trace_calls[-1]["planned"], 2.3, places=6)
        with tempfile.TemporaryDirectory() as td_mgpu:
            mgpu_stem = str(Path(td_mgpu) / "mgpu_trace")
            fake_mgpu_trace = [
                {"t": 0.0, "q": 4, "mem": {0: 0.2, 1: 0.3, "host": 2.0}, "workers": {}},
                {"t": 1.0, "q": 4, "mem": {0: 2.2, 1: 1.8, "host": 2.5}, "workers": {}},
            ]
            sns["SERIES"] = ["#2563eb", "#16a34a", "#ea580c"]
            sns["save_mem_trace"](
                fake_mgpu_trace,
                [0, 1, "host"],
                {0: "GPU 0", 1: "GPU 1", "host": "host RAM"},
                [],
                2.3,
                16.0,
                mgpu_stem,
            )
            _assert_valid_png(self, Path(f"{mgpu_stem}.mem.png"), min_bytes=5_000, min_w=600, min_h=250)

    def test_multi_gpu_planning_and_isolation(self) -> None:
        from unittest import mock

        self.assertEqual(uq.parse_gpus(None), [])
        self.assertEqual(uq.parse_gpus("0,1"), [0, 1])
        self.assertEqual(uq.parse_gpus("0-2,4"), [0, 1, 2, 4])
        self.assertEqual(uq.parse_vram_gbs(None), [])
        self.assertEqual(uq.parse_vram_gbs("16,11"), [16.0, 11.0])

        self.assertEqual(uq._assign_sims_to_gpus([28, 28, 28, 28], [0, 1]), [0, 1, 0, 1])
        hetero_even = uq._assign_sims_to_gpus([28, 28, 28, 28], [0, 1], vram_gbs=[16.0, 11.0])
        self.assertEqual(set(hetero_even), {0, 1})
        self.assertEqual(
            uq._assign_sims_to_gpus([28, 27, 26, 25], [0, 1], vram_gbs=[16.0, 11.0]),
            [0, 0, 0, 0],
        )

        ds1 = uq.die_split_multi([28, 28, 28, 28], vram_gb=8.0, n_gpus=1)
        ds2 = uq.die_split_multi([28, 28, 28, 28], vram_gb=8.0, n_gpus=2)
        ds_het = uq.die_split_multi([29, 28, 28], vram_gbs=[16.0, 11.0])
        self.assertFalse(ds1["fits"])
        self.assertEqual(ds1["active_gpus"], 1)
        self.assertTrue(ds2["fits"])
        self.assertEqual(ds2["active_gpus"], 2)
        self.assertTrue(ds_het["fits"])
        self.assertEqual(ds_het["active_gpus"], 2)

        g78 = uq.build_matching_graph(78, topology="nighthawk78", otoc_dist=4)
        fwd78 = uq.sample_forward_cycle_ops(78, 12, g78, gate_seed=11685)
        e78 = uq.build_echo_ops(fwd78, g78["qb"], g78["qm"], k_order=2, light_cone=True)
        loom1 = uq.plan_otoc_loom(
            78, ops=e78, qm=g78["qm"], loom_mode="ghost", loom_chips=4,
            ghost_hops=1, ghost_max_width=28, graph=g78, vram_gb=8.0, n_gpus=1,
        )
        loom2 = uq.plan_otoc_loom(
            78, ops=e78, qm=g78["qm"], loom_mode="ghost", loom_chips=4,
            ghost_hops=1, ghost_max_width=28, graph=g78, vram_gb=8.0, n_gpus=2,
        )
        self.assertFalse(loom1["fits"])
        self.assertTrue(loom2["fits"])
        self.assertEqual(loom2["active_gpus"], 2)
        self.assertAlmostEqual(loom2["context_gib"], 0.22, places=4)

        ace1 = uq.plan_otoc_ace(
            78, topology="nighthawk78", ace_max_width=0, ace_error_detection=False, vram_gb=1.0, n_gpus=1,
        )
        ace2 = uq.plan_otoc_ace(
            78, topology="nighthawk78", ace_max_width=0, ace_error_detection=False, vram_gb=1.0, n_gpus=2,
        )
        self.assertFalse(ace1["fits"])
        self.assertTrue(ace2["fits"])
        self.assertEqual(ace2["active_gpus"], 2)

        p_bridge = uq.plan_otoc_bridge(24, bonds=4, bridge_patches=2, vram_gbs=[16.0, 11.0])
        self.assertTrue(p_bridge["fits"])
        self.assertEqual(p_bridge["n_gpus"], 2)

        p_qrack = uq.plan_otoc_qrack(30, vram_gbs=[16.0, 11.0])
        self.assertTrue(p_qrack["fits"])
        self.assertEqual(p_qrack["n_gpus"], 2)
        self.assertEqual(p_qrack["active_gpus"], 2)
        self.assertAlmostEqual(p_qrack["context_gib"], 0.22, places=4)

        cli_plan = subprocess.run(
            [sys.executable, str(QRACK_SCRIPT), "plan", "--engine", "qrack", "--qubits", "30", "--vram-gbs", "16,11", "--json"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        cli_data = json.loads(cli_plan.stdout)
        self.assertTrue(cli_data["fits"])
        self.assertEqual(cli_data["n_gpus"], 2)
        self.assertEqual(cli_data["active_gpus"], 2)
        self.assertEqual(cli_data["vram_gbs"], [16.0, 11.0])

        clean_base = {"PATH": "/usr/bin"}
        no_clvk_plan = {"devices": None, "clvk": False, "clvk_dir": "", "other_dir": ""}
        with mock.patch.object(uq, "_opencl_isolation_plan", return_value=no_clvk_plan):
            env_w1 = uq.build_gpu_worker_env(1, base=clean_base)
            self.assertNotIn("OCL_ICD_VENDORS", env_w1)
            self.assertEqual(env_w1["QRACK_OCL_DEFAULT_DEVICE"], "1")
            self.assertEqual(env_w1["QRACK_QPAGER_DEVICES"], "1")
            self.assertEqual(env_w1["QRACK_QUNITMULTI_DEVICES"], "1")
            env_multi, local_multi = uq.build_multi_gpu_env([0, 1], base=clean_base)
            self.assertNotIn("OCL_ICD_VENDORS", env_multi)
            self.assertEqual(local_multi, [0, 1])
            self.assertEqual(env_multi["QRACK_QPAGER_DEVICES"], "0,1")

        mixed_plan = {
            "devices": [
                {"platform": "rusticl", "device": "A", "pci": [0, 5, 0, 0]},
                {"platform": "clvk", "device": "A", "pci": [0, 5, 0, 0]},
                {"platform": "rusticl", "device": "B", "pci": [0, 9, 0, 0]},
            ],
            "clvk": True,
            "clvk_dir": "/tmp/fake_clvk",
            "other_dir": "/tmp/fake_other",
        }
        with mock.patch.object(uq, "_opencl_isolation_plan", return_value=mixed_plan):
            env_clvk = uq.build_gpu_worker_env(1, base=clean_base)
            self.assertEqual(env_clvk["OCL_ICD_VENDORS"], "/tmp/fake_clvk")
            self.assertEqual(env_clvk["DRI_PRIME"], "pci-0000_05_00_0")
            self.assertEqual(env_clvk["MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE"], "1")
            self.assertEqual(env_clvk["QRACK_OCL_DEFAULT_DEVICE"], "0")
            self.assertEqual(env_clvk["QRACK_QPAGER_DEVICES"], "0")
            self.assertEqual(env_clvk["QRACK_QUNITMULTI_DEVICES"], "0")

            env_other = uq.build_gpu_worker_env(2, base=clean_base)
            self.assertEqual(env_other["OCL_ICD_VENDORS"], "/tmp/fake_other")
            self.assertEqual(env_other["QRACK_OCL_DEFAULT_DEVICE"], "1")
            self.assertEqual(env_other["QRACK_QPAGER_DEVICES"], "1")
            self.assertEqual(env_other["QRACK_QUNITMULTI_DEVICES"], "1")

            env_pair, local_pair = uq.build_multi_gpu_env([0, 2], base=clean_base)
            self.assertEqual(env_pair["OCL_ICD_VENDORS"], "/tmp/fake_other")
            self.assertEqual(local_pair, [0, 1])
            self.assertEqual(env_pair["QRACK_QPAGER_DEVICES"], "0,1")

            env_clvk_m, local_clvk_m = uq.build_multi_gpu_env([1], base=clean_base)
            self.assertEqual(env_clvk_m["OCL_ICD_VENDORS"], "/tmp/fake_clvk")
            self.assertEqual(local_clvk_m, [0])

    def test_multi_worker_parallel_cli_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            w1_out = tmp_dir / "w1.jsonl"
            w2_out = tmp_dir / "w2.jsonl"
            common_args = [
                sys.executable, str(QRACK_SCRIPT), "run",
                "--topology", "nighthawk_dual", "--qubits", "8", "--depth", "4",
                "--charges", "0", "1", "2", "3", "4",
            ]
            p_w1 = subprocess.run(
                [*common_args, "--workers", "1", "--out", str(w1_out)],
                cwd=str(REPO_ROOT), check=True, capture_output=True, text=True,
            )
            self.assertEqual(p_w1.returncode, 0)
            p_w2 = subprocess.run(
                [*common_args, "--workers", "2", "--out", str(w2_out)],
                cwd=str(REPO_ROOT), check=True, capture_output=True, text=True,
            )
            self.assertEqual(p_w2.returncode, 0)
            self.assertIn("# multi-worker parallel: 2 CPU worker(s)", p_w2.stdout)
            self.assertTrue("[w0]" in p_w2.stdout or "[w1]" in p_w2.stdout)

            r1 = {rec["q"]: rec for rec in (json.loads(ln) for ln in w1_out.read_text(encoding="utf-8").splitlines() if ln.strip())}
            r2 = {rec["q"]: rec for rec in (json.loads(ln) for ln in w2_out.read_text(encoding="utf-8").splitlines() if ln.strip())}
            self.assertEqual(sorted(r1), [0, 1, 2, 3, 4])
            self.assertEqual(sorted(r2), [0, 1, 2, 3, 4])
            for q_val in (0, 1, 2, 3, 4):
                self.assertAlmostEqual(r2[q_val]["val"], r1[q_val]["val"], places=12)

            p_res = subprocess.run(
                [*common_args, "--workers", "2", "--resume", "--out", str(w2_out)],
                cwd=str(REPO_ROOT), check=True, capture_output=True, text=True,
            )
            self.assertIn("# resume: 5 cached, wrote 0 new records", p_res.stdout)
            lines_after = [ln for ln in w2_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines_after), 5)


if __name__ == "__main__":
    unittest.main()
