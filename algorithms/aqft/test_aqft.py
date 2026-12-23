#!/usr/bin/env python3
"""Unit and integration tests for algorithms/aqft (lightweight CPU runs)."""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

AQFT_DIR = Path(__file__).resolve().parent
if str(AQFT_DIR) not in sys.path:
    sys.path.insert(0, str(AQFT_DIR))

import aqft_engine  # noqa: E402


class TestPreImportEnvAndLauncher(unittest.TestCase):
    def test_audit_fails_when_qrack_env_missing(self) -> None:
        code = (
            "import os, sys\n"
            f"sys.path.insert(0, {str(AQFT_DIR)!r})\n"
            "for k in list(os.environ):\n"
            "    if k.startswith('QRACK_'):\n"
            "        os.environ.pop(k)\n"
            "import aqft_engine\n"
            "try:\n"
            "    aqft_engine.audit_pre_import_env(strict=True)\n"
            "    sys.exit(2)\n"
            "except AssertionError:\n"
            "    sys.exit(0)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")

    def test_launch_wrapper_env_only_writes_valid_json(self) -> None:
        wrapper = AQFT_DIR / "launch_aqft_jupyter.sh"
        self.assertTrue(wrapper.exists())
        self.assertTrue(os.access(wrapper, os.X_OK))
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "env_audit.json"
            res = subprocess.run(
                [str(wrapper), "--env-only", "--cpu", "--out-json", str(out_json)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")
            self.assertTrue(out_json.exists())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("qrack_env", data)
            self.assertEqual(data["qrack_env"]["QRACK_DEFAULT_DEVICE"], "-1")
            self.assertEqual(data["qrack_env"]["AQFT_USE_CPU"], "1")
            for k in ("QRACK_MAX_PAGING_QB", "QRACK_MAX_CPU_QB", "QRACK_MAX_ALLOC_MB"):
                self.assertIn(k, data["qrack_env"])

    def test_aqft_engine_import_is_lazy(self) -> None:
        code = (
            f"import sys; sys.path.insert(0, {str(AQFT_DIR)!r}); "
            "import aqft_engine; "
            "assert 'pyqrack' not in sys.modules"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_probe_hardware_resources_contract(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(AQFT_DIR)!r})\n"
            "import aqft_engine\n"
            "hw = aqft_engine.probe_hardware_resources()\n"
            "assert 'pyqrack' not in sys.modules\n"
            "for k in ('cpu_logical_cores', 'ram_total_mb', 'ram_available_mb', 'gpus', 'gpu_count', 'has_gpu', 'primary_gpu_name', 'vram_total_mb', 'vram_available_mb'):\n"
            "    assert k in hw, k\n"
            "assert hw['cpu_logical_cores'] >= 1\n"
            "assert hw['ram_total_mb'] is not None and hw['ram_total_mb'] > 0\n"
            "assert hw['ram_available_mb'] is not None and hw['ram_available_mb'] > 0\n"
            "assert isinstance(hw['gpus'], list)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"stderr={res.stderr} stdout={res.stdout}")

    def test_vram_parsers_and_cpu_fallback(self) -> None:
        apps_out = "\n".join(
            [
                "1234, 512",
                "5678, 128",
                "1234, 256",
                "1234, [N/A]",
                "bad, line",
            ]
        )
        self.assertEqual(aqft_engine._parse_nvidia_smi_compute_apps(apps_out, 1234), 768.0)
        self.assertEqual(aqft_engine._parse_nvidia_smi_compute_apps(apps_out, 5678), 128.0)
        self.assertIsNone(aqft_engine._parse_nvidia_smi_compute_apps(apps_out, 9999))
        self.assertIsNone(aqft_engine._parse_nvidia_smi_compute_apps("1234, [N/A]", 1234))

        gpu_out = "1024\n2048.5\n[N/A]\n"
        self.assertEqual(aqft_engine._parse_nvidia_smi_mem_used(gpu_out, device_idx=0), 1024.0)
        self.assertEqual(aqft_engine._parse_nvidia_smi_mem_used(gpu_out, device_idx=1), 2048.5)
        self.assertEqual(aqft_engine._parse_nvidia_smi_mem_used(gpu_out, device_idx=9), 1024.0)
        self.assertIsNone(aqft_engine._parse_nvidia_smi_mem_used("[N/A]\n", device_idx=0))

        self.assertEqual(aqft_engine._get_vram_mb(use_gpu=False), (0.0, "none"))

    def test_plan_resource_profile_tiers_ram_vram(self) -> None:
        def _hw(ram_mb: float, cpu: int, vram_mb: float = 0.0, gpu_name: str = ""):
            has_gpu = vram_mb > 0.0
            return {
                "cpu_logical_cores": cpu,
                "ram_total_mb": ram_mb,
                "ram_available_mb": ram_mb,
                "gpus": (
                    [{"index": 0, "name": gpu_name, "vram_total_mb": vram_mb, "vram_available_mb": vram_mb, "source": "synthetic"}]
                    if has_gpu
                    else []
                ),
                "gpu_count": 1 if has_gpu else 0,
                "has_gpu": has_gpu,
                "primary_gpu_name": gpu_name if has_gpu else None,
                "vram_total_mb": vram_mb if has_gpu else None,
                "vram_available_mb": vram_mb if has_gpu else None,
            }

        p80 = aqft_engine.plan_resource_profile(hw=_hw(87040, 12, 81920, "A100-80GB"))
        self.assertEqual(p80["tier"], "gpu_ultra_80g")
        self.assertTrue(p80["use_gpu"])
        self.assertIn(192, p80["scale_ns"])
        self.assertIn(12, p80["scale_bs"])
        self.assertIn(18, p80["val_ns"])
        self.assertGreaterEqual(p80["qrack_max_paging_qb"], 29)

        pt4 = aqft_engine.plan_resource_profile(hw=_hw(13000, 4, 15360, "T4"))
        self.assertEqual(pt4["tier"], "gpu_mid")
        self.assertIn(96, pt4["scale_ns"])
        self.assertIn(10, pt4["scale_bs"])
        self.assertGreaterEqual(p80["recommended_workers"], 4)
        self.assertGreaterEqual(p80["recommended_workers"], pt4["recommended_workers"])
        self.assertGreaterEqual(pt4["recommended_workers"], 1)

        p8g = aqft_engine.plan_resource_profile(hw=_hw(16384, 8, 8192, "RTX"))
        self.assertEqual(p8g["tier"], "gpu_entry")
        self.assertIn(8, p8g["scale_bs"])
        self.assertNotIn(10, p8g["scale_bs"])

        pcm = aqft_engine.plan_resource_profile(hw=_hw(12288, 4))
        self.assertEqual(pcm["tier"], "cpu_mid")
        self.assertFalse(pcm["use_gpu"])
        self.assertIn(48, pcm["scale_ns"])
        self.assertEqual(pcm["scale_bs"], [4, 6])

        pcl = aqft_engine.plan_resource_profile(hw=_hw(4096, 2))
        self.assertEqual(pcl["tier"], "cpu_low")
        self.assertEqual(pcl["scale_bs"], [4])

        pqd = aqft_engine.plan_resource_profile(hw=_hw(87040, 12, 81920, "A100-80GB"), quick_demo=True)
        self.assertEqual(pqd["tier"], "quick_demo")
        self.assertEqual(pqd["scale_ns"], [16, 20])
        self.assertEqual(pqd["scale_bs"], [4, 6])

        # Explicit overrides are respected verbatim
        pov = aqft_engine.plan_resource_profile(
            hw=_hw(87040, 12, 81920, "A100-80GB"),
            max_paging_qb_override=22,
            max_cpu_qb_override=20,
            max_alloc_mb_override=2048,
        )
        self.assertEqual(pov["qrack_max_paging_qb"], 22)
        self.assertEqual(pov["qrack_max_cpu_qb"], 20)
        self.assertEqual(pov["qrack_max_alloc_mb"], 2048)

        # Higher ghost_max_mult respects the effective memory budget:
        # on 12 GB GPU (~9 GiB budget), b=10 fits at n=20 (w=20) but (96, 10) with ghost_max_mult=3 exceeds budget
        pm2 = aqft_engine.plan_resource_profile(hw=_hw(4096, 2, 1024, "TinyGPU"), ghost_max_mult=2)
        pm3 = aqft_engine.plan_resource_profile(hw=_hw(4096, 2, 1024, "TinyGPU"), ghost_max_mult=3)
        self.assertLessEqual(max(pm3["scale_bs"]), max(pm2["scale_bs"]))
        p10 = aqft_engine.plan_resource_profile(hw=_hw(16384, 8, 12000, "T4-like"), ghost_max_mult=3)
        self.assertLessEqual(p10["estimated_peak_mb"], p10["effective_budget_mb"])
        est_96_10 = aqft_engine.estimate_aqft_pair_memory_mb(
            96, 10, ghost_max_mult=3, max_paging_qb=p10["qrack_max_paging_qb"]
        )
        self.assertGreater(est_96_10["peak_mb"], p10["effective_budget_mb"])


class TestExactMathAndBlockAQFT(unittest.TestCase):
    def test_partition_blocks_convention(self) -> None:
        self.assertEqual(aqft_engine.partition_blocks(10, 4), [[6, 7, 8, 9], [2, 3, 4, 5], [0, 1]])
        self.assertEqual(aqft_engine.partition_blocks(8, 4), [[4, 5, 6, 7], [0, 1, 2, 3]])
        self.assertEqual(aqft_engine.partition_blocks(4, 8), [[0, 1, 2, 3]])

    def test_exact_qft_and_block_eq7_eqb2_identity(self) -> None:
        # Include non-divisible (n=7, b=3) and (n=10, b=4) plus divisible (n=8, b=4)
        for n, b in ((4, 2), (6, 3), (7, 3), (8, 4), (10, 4)):
            rng = np.random.default_rng(100 + n)
            psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
            psi /= np.linalg.norm(psi)

            s_dir = aqft_engine.StatevectorRef(n, psi)
            gp_d = [0.0]
            aqft_engine.apply_block_aqft(s_dir, n, b, mode="direct_couplings", global_phase_acc=gp_d)
            v_dir = np.asarray(s_dir.out_ket()) * np.exp(1j * gp_d[0])

            s_ov = aqft_engine.StatevectorRef(n, psi)
            gp_o = [0.0]
            aqft_engine.apply_block_aqft(s_ov, n, b, mode="overlapping_pairs", global_phase_acc=gp_o)
            v_ov = np.asarray(s_ov.out_ket()) * np.exp(1j * gp_o[0])

            _, err_eq = aqft_engine._align_global_phase(v_dir, v_ov)
            self.assertLess(err_eq, 1e-11, f"Eq.(7) != Eq.(B2) for n={n}, b={b}: {err_eq}")

            # Check Lemma III.1 upper bound against exact QFT
            s_ref = aqft_engine.StatevectorRef(n, psi)
            gp_r = [0.0]
            aqft_engine.apply_exact_qft(s_ref, n, global_phase_acc=gp_r)
            v_ref = np.asarray(s_ref.out_ket()) * np.exp(1j * gp_r[0])

            _, err_ref = aqft_engine._align_global_phase(v_ov, v_ref)
            bound = aqft_engine.lemma_iii1_bound(n, b)
            self.assertLessEqual(err_ref, max(bound, 1e-11), f"n={n}, b={b}: {err_ref} > {bound}")

    def test_appendix_n_vectors_and_bit_order_numpy(self) -> None:
        bo = aqft_engine.bit_order_self_test(use_pyqrack=False)
        self.assertTrue(bo["all_passed"], json.dumps(bo, indent=2))

    def test_analytical_product_state_uncompute(self) -> None:
        n = 8
        for x in (0, 1, 13, 1 << (n - 4), 173):
            sim = aqft_engine.StatevectorRef(n)
            aqft_engine._prepare_basis(sim, n, x)
            aqft_engine.apply_exact_qft(sim, n)
            phases = aqft_engine.exact_qft_basis_phases(n, x)
            for k in range(n):
                if abs(phases[k]) > 1e-12:
                    sim.r(aqft_engine._LocalPauli.PauliZ, -phases[k], k)
                sim.h(k)
            p0 = sim.prob_perm(list(range(n)), [False] * n)
            self.assertAlmostEqual(p0, 1.0, places=11)

    def test_choi_syndrome_prototype_gain(self) -> None:
        res = aqft_engine.run_choi_syndrome_prototype(p=5, w=2, use_pyqrack=False)
        self.assertAlmostEqual(sum(res["syndrome_probs"]), 1.0, places=10)
        self.assertAlmostEqual(res["ideal_control_s0_prob"], 1.0, places=10)
        self.assertAlmostEqual(res["ideal_control_s0_fidelity"], 1.0, places=10)
        self.assertGreater(res["imperfect_s0_fidelity"], res["raw_fidelity"])
        self.assertGreaterEqual(
            res["avg_fidelity_after_1_round_with_ff"],
            res["avg_fidelity_after_1_round_no_ff"],
        )
        # Since w=2 preserves pi and pi/2 phases, nonzero syndromes occur on multiples of 4
        off_support = sum(p for s, p in enumerate(res["syndrome_probs"]) if (s % 4) != 0)
        self.assertAlmostEqual(off_support, 0.0, places=10)


class TestPyQrackIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if "pyqrack" not in sys.modules:
            aqft_engine.bootstrap_colab_env(use_cpu=True, max_paging_qb=24, max_cpu_qb=24, max_alloc_mb=2048)
        os.environ["AQFT_USE_CPU"] = "1"
        os.environ["QRACK_DEFAULT_DEVICE"] = "-1"
        os.environ["QRACK_OCL_DEFAULT_DEVICE"] = "-1"
        cls.api = aqft_engine.introspect_pyqrack_api()

    def test_api_introspection_contract(self) -> None:
        self.assertTrue(self.api["has_QrackAceBackend"])
        self.assertTrue(self.api["has_QrackBridge"])
        self.assertIn(self.api["param_convention"], ("camelCase", "snake_case"))
        self.assertIsNotNone(self.api["QrackSimulator_methods"]["out_to_file"])
        self.assertIsNotNone(self.api["QrackAceBackend_methods"]["measure_shots"])

    def test_bit_order_self_test_pyqrack(self) -> None:
        bo = aqft_engine.bit_order_self_test(use_pyqrack=True, is_gpu=False)
        self.assertTrue(bo["all_passed"], json.dumps(bo, indent=2))

    def test_ace_engine_n12_and_n20_guards(self) -> None:
        eng12 = aqft_engine.AQFTAceEngine(n=12, b=4, is_gpu=False)
        self.assertEqual(len(eng12.blocks), 3)
        self.assertTrue(len(eng12.seam_qubits) > 0)
        with self.assertRaises(ValueError):
            eng12.out_ket()
        eng12.prepare_basis_state(1)
        eng12.run_block_aqft(mode="overlapping_pairs")
        cl = eng12.clone()
        self.assertEqual(cl.seam_qubits, eng12.seam_qubits)
        ver = eng12.analytical_uncompute_and_verify(1, shots=256)
        self.assertGreaterEqual(ver["global_p0_shots"], 0.0)
        self.assertLessEqual(ver["global_p0_shots"], 1.0)

        # Wide register n=20, b=4 (no out_ket allowed)
        eng20 = aqft_engine.AQFTAceEngine(n=20, b=4, is_gpu=False)
        with self.assertRaises(ValueError):
            eng20.out_ket()
        eng20.prepare_basis_state(1)
        eng20.run_block_aqft(mode="overlapping_pairs")
        ver20 = eng20.analytical_uncompute_and_verify(1, shots=128)
        self.assertEqual(len(ver20["per_qubit_p_err"]), 20)

    def test_ace_paging_guard(self) -> None:
        with self.assertRaises(ValueError):
            aqft_engine.AQFTAceEngine(n=32, b=16, is_gpu=False, enforce_paging_guard=True)

    def test_exact_validation_suite_n8_n12(self) -> None:
        res = aqft_engine.run_exact_validation_suite(
            n_values=(8, 12),
            b_map={8: [4, 8], 12: [4, 6]},
            seed=42,
            use_pyqrack=True,
            is_gpu=False,
        )
        self.assertTrue(res["all_passed"], json.dumps(res["records"], indent=2))

    def test_exact_validation_n16_b8_b10_no_qtn_artifact(self) -> None:
        res = aqft_engine.run_exact_validation_suite(
            n_values=(16,),
            b_map={16: [8, 10]},
            seed=42,
            use_pyqrack=True,
            is_gpu=False,
        )
        self.assertTrue(res["all_passed"], json.dumps(res["records"], indent=2))
        for rec in res["records"]:
            self.assertLess(rec["test1_zero_l2_err"], 1e-5, rec)
            self.assertLess(rec["test2_2nm4_l2_err"], 1e-5, rec)

    def test_ace_aligned_virtual_pi_exact_equivalence(self) -> None:
        for n, b in ((7, 3), (8, 4), (10, 4)):
            blocks, in_phys, out_phys = aqft_engine.ace_aligned_blocks(n, b)
            x = (1 << (n - 1)) | (1 << (n // 2)) | 1
            for mode in ("direct_couplings", "overlapping_pairs"):
                sv_std = aqft_engine.StatevectorRef(n)
                aqft_engine._prepare_basis(sv_std, n, x)
                aqft_engine.apply_block_aqft(
                    sv_std, n, b, mode=mode, with_block_reversal=True
                )

                sv_aln = aqft_engine.StatevectorRef(n)
                for k in range(n):
                    if (x >> k) & 1:
                        sv_aln.x(in_phys[k])
                aqft_engine.apply_block_aqft_on_blocks(
                    sv_aln, blocks, mode=mode, with_block_reversal=False
                )
                self.assertEqual(out_phys, list(range(n)))
                _, err = aqft_engine._align_global_phase(
                    np.asarray(sv_aln.out_ket()), np.asarray(sv_std.out_ket())
                )
                self.assertLess(err, 1e-12, f"n={n}, b={b}, mode={mode}: err={err}")

    def test_ace_virtual_pi_l2_seam_and_periodic_peak(self) -> None:
        # L=2 (n=16, b=8) overlapping_pairs with virtual Pi removes the single-seam flip
        x = (1 << 15) | (1 << 8) | 1
        eng = aqft_engine.AQFTAceEngine(n=16, b=8, is_gpu=False, virtual_pi=True)
        eng.prepare_basis_state(x)
        eng.run_block_aqft(mode="overlapping_pairs")
        ver = eng.analytical_uncompute_and_verify(x, shots=256)
        self.assertLess(ver["mean_p_err"], 1e-3, ver)
        self.assertGreater(ver["global_p0_shots"], 0.95, ver)

        # Pure direct_couplings with virtual Pi recovers periodic dyadic peaks deterministically at L=2
        eng_p = aqft_engine.AQFTAceEngine(n=16, b=8, is_gpu=False, virtual_pi=True)
        eng_p.prepare_periodic_dyadic(3)
        eng_p.run_block_aqft(mode="direct_couplings")
        per = eng_p.periodic_peak_verify(3, shots=256)
        self.assertGreater(per["peak_overlap"], 0.9, per)

    def test_stabilizer_hybrid_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = aqft_engine.run_stabilizer_hybrid_export(
                n=8,
                b=4,
                out_dir=td,
                run_measurement_if_small=True,
                shots=128,
            )
            self.assertTrue(res["export_ok"], f"export failed: {res['export_error']}")
            self.assertTrue(res["file_check"]["non_empty"])
            self.assertIsNotNone(res["t_build_ms"])
            self.assertIsNotNone(res["t_export_ms"])
            self.assertIn(
                res["qiskit_roundtrip_status"],
                ("ok", "skipped_qiskit_unavailable"),
            )

    def test_plots_and_artifacts_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            val_res = aqft_engine.run_exact_validation_suite(
                n_values=(8,),
                b_map={8: [2, 4, 8]},
                use_pyqrack=True,
                is_gpu=False,
            )
            scale_res = aqft_engine.run_scaling_benchmark(
                n_list=(12, 16),
                b_list=(4,),
                shots=128,
                is_gpu=False,
                workers=1,
                progress=False,
            )
            plots = aqft_engine.generate_telemetry_plots(val_res, scale_res, td)
            self.assertEqual(len(plots), 4)
            self.assertTrue(any(Path(p).name == "aqft_resource_heatmap.png" for p in plots))
            for p in plots:
                self.assertTrue(Path(p).exists())
                self.assertGreater(Path(p).stat().st_size, 1000)

            env_audit = aqft_engine.audit_pre_import_env(strict=False)
            bo = aqft_engine.bit_order_self_test(use_pyqrack=False)
            choi = aqft_engine.run_choi_syndrome_prototype(p=5, w=2, use_pyqrack=False)
            stab = aqft_engine.run_stabilizer_hybrid_export(n=8, b=4, out_dir=td, shots=64)
            arts = aqft_engine.export_benchmark_artifacts(
                td, env_audit, self.api, bo, choi, val_res, scale_res, stab, plots, seed=42
            )
            self.assertTrue(Path(arts["json"]).exists())
            self.assertTrue(Path(arts["csv"]).exists())
            loaded = json.loads(Path(arts["json"]).read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], "1.1")
            with open(arts["csv"], "r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            for col in ("rss_after_mb", "vram_after_mb", "vram_delta_mb", "est_mem_mb"):
                self.assertIn(col, rows[0])

    def test_ghost_loom_guards_and_clone(self) -> None:
        eng = aqft_engine.AQFTGhostLoomEngine(n=12, b=4, ghost_max_width=8, is_gpu=False)
        self.assertEqual(len(eng.blocks), 3)
        self.assertTrue(len(eng.seam_qubits) > 0)
        with self.assertRaises(ValueError):
            eng.out_ket()
        with self.assertRaises(ValueError):
            eng.in_ket(np.zeros(1 << 12, dtype=np.complex128))
        max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
        with self.assertRaises(ValueError):
            aqft_engine.AQFTGhostLoomEngine(
                n=32, b=4, ghost_max_width=max_paging_qb + 2, is_gpu=False, enforce_paging_guard=True
            )
        eng.prepare_basis_state(1)
        eng.run_block_aqft(mode="direct_couplings")
        cl = eng.clone()
        self.assertEqual(cl.chip_widths, eng.chip_widths)
        self.assertEqual(cl.seam_qubits, eng.seam_qubits)
        for q in eng.out_phys:
            self.assertAlmostEqual(cl.prob(q), eng.prob(q), places=9)

    def test_ghost_loom_wide_accuracy_and_periodic(self) -> None:
        for n in (20, 32):
            x = (1 << (n - 1)) | (1 << (n // 2)) | 1
            eng = aqft_engine.AQFTGhostLoomEngine(n=n, b=4, ghost_max_width=8, is_gpu=False)
            eng.prepare_basis_state(x)
            eng.run_block_aqft(mode="direct_couplings")
            ver = eng.analytical_uncompute_and_verify(x, shots=256)
            self.assertGreaterEqual(ver["global_p0_shots"], 0.99, ver)
            self.assertLess(ver["mean_p_err"], 1e-3, ver)

            eng_p = aqft_engine.AQFTGhostLoomEngine(n=n, b=4, ghost_max_width=8, is_gpu=False)
            eng_p.prepare_periodic_dyadic(3)
            eng_p.run_block_aqft(mode="direct_couplings")
            per = eng_p.periodic_peak_verify(3, shots=256)
            self.assertAlmostEqual(per["peak_overlap"], 1.0, places=9, msg=str(per))

    def test_ghost_loom_vs_ace_entangled_hierarchy(self) -> None:
        ent = aqft_engine.run_ace_vs_ghost_loom_entangled_audit(n=12, b=4, is_gpu=False)
        self.assertTrue(ent["hierarchy_passed"], json.dumps(ent, indent=2))

    def test_ace_vs_ghost_loom_benchmark_and_4th_plot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            val_res = aqft_engine.run_exact_validation_suite(
                n_values=(8,),
                b_map={8: [4]},
                use_pyqrack=True,
                is_gpu=False,
            )
            comp_res = aqft_engine.run_ace_vs_ghost_loom_benchmark(
                n_list=(12, 16),
                b_list=(4,),
                shots=128,
                is_gpu=False,
                workers=1,
                progress=False,
            )
            backends = {r["backend"] for r in comp_res["rows"]}
            self.assertEqual(backends, {"ace", "ghost_loom", "qrack_bridge"})
            self.assertEqual(len(comp_res["rows"]), 6)
            ent_res = aqft_engine.run_ace_vs_ghost_loom_entangled_audit(n=12, b=4, is_gpu=False)
            self.assertIn("bridge_b4", {r["engine"] for r in ent_res["rows"]})
            scale_res = {
                "rows": [r for r in comp_res["rows"] if r["backend"] == "ace"],
                "log_log_slopes_vs_n": {},
            }
            plots = aqft_engine.generate_telemetry_plots(
                val_res,
                scale_res,
                td,
                comparison_result=comp_res,
                entangled_result=ent_res,
            )
            self.assertEqual(len(plots), 5)
            self.assertTrue(any(Path(p).name == "aqft_resource_heatmap.png" for p in plots))
            for p in plots:
                self.assertTrue(Path(p).exists())
                self.assertGreater(Path(p).stat().st_size, 1000)

            # Verify GPU VRAM heatmap branch renders cleanly when vram_after_mb > 0
            gpu_comp_res = dict(comp_res)
            gpu_comp_res["rows"] = [
                {**r, "vram_after_mb": 256.0 + 16.0 * i, "vram_delta_mb": 64.0, "vram_scope": "pid"}
                for i, r in enumerate(comp_res["rows"])
            ]
            with tempfile.TemporaryDirectory() as td_gpu:
                gpu_plots = aqft_engine.generate_telemetry_plots(
                    val_res,
                    scale_res,
                    td_gpu,
                    comparison_result=gpu_comp_res,
                    entangled_result=ent_res,
                )
                self.assertEqual(len(gpu_plots), 5)
                hm_gpu = Path(td_gpu) / "aqft_resource_heatmap.png"
                self.assertTrue(hm_gpu.exists())
                self.assertGreater(hm_gpu.stat().st_size, 1000)

            env_audit = aqft_engine.audit_pre_import_env(strict=False)
            bo = aqft_engine.bit_order_self_test(use_pyqrack=False)
            choi = aqft_engine.run_choi_syndrome_prototype(p=5, w=2, use_pyqrack=False)
            stab = aqft_engine.run_stabilizer_hybrid_export(n=8, b=4, out_dir=td, shots=64)
            arts = aqft_engine.export_benchmark_artifacts(
                td,
                env_audit,
                self.api,
                bo,
                choi,
                val_res,
                scale_res,
                stab,
                plots,
                seed=42,
                comparison_res=comp_res,
                entangled_res=ent_res,
            )
            self.assertIn("comparison_csv", arts)
            self.assertTrue(Path(arts["comparison_csv"]).exists())
            with open(arts["comparison_csv"], "r", encoding="utf-8") as fh:
                comp_rows = list(csv.DictReader(fh))
            self.assertEqual(len(comp_rows), 6)
            for col in ("vram_after_mb", "vram_delta_mb", "vram_scope", "est_mem_mb"):
                self.assertIn(col, comp_rows[0])

    def test_benchmark_skips_pairs_over_memory_budget(self) -> None:
        res = aqft_engine.run_ace_vs_ghost_loom_benchmark(
            n_list=(12, 16),
            b_list=(4, 8),
            shots=64,
            is_gpu=False,
            max_mem_mb=0.5,
            workers=1,
            progress=False,
        )
        ran_pairs = {(r["n"], r["b"]) for r in res["rows"]}
        skipped_pairs = {(p["n"], p["b"]) for p in res["skipped_pairs"]}
        self.assertIn((12, 4), ran_pairs)
        self.assertIn((16, 4), ran_pairs)
        # (12, 8) caps w_ghost at n=12 (~0.16 MiB <= 0.5 MiB), while (16, 8) needs ~2.5 MiB
        self.assertIn((12, 8), ran_pairs)
        self.assertIn((16, 8), skipped_pairs)
        self.assertNotIn((16, 8), ran_pairs)

    def test_bridge_engine_guards_and_clone(self) -> None:
        eng = aqft_engine.AQFTBridgeEngine(n=12, b=4, max_bonds=4, is_gpu=False)
        self.assertEqual(len(eng.blocks), 3)
        self.assertTrue(len(eng.seam_qubits) > 0)
        with self.assertRaises(ValueError):
            eng.out_ket()
        with self.assertRaises(ValueError):
            eng.in_ket(np.zeros(1 << 12, dtype=np.complex128))
        max_paging_qb = int(os.environ.get("QRACK_MAX_PAGING_QB", "24"))
        with self.assertRaises(ValueError):
            aqft_engine.AQFTBridgeEngine(
                n=32, b=4, max_bonds=max_paging_qb, is_gpu=False, enforce_paging_guard=True
            )
        eng.prepare_basis_state(1)
        eng.run_block_aqft(mode="direct_couplings")
        cl = eng.clone()
        self.assertEqual(cl.patch_widths, eng.patch_widths)
        self.assertEqual(cl.seam_qubits, eng.seam_qubits)
        for q in eng.out_phys:
            self.assertAlmostEqual(cl.prob(q), eng.prob(q), places=9)

    def test_bridge_wide_accuracy_and_periodic(self) -> None:
        for n in (20, 32):
            x = (1 << (n - 1)) | (1 << (n // 2)) | 1
            eng = aqft_engine.AQFTBridgeEngine(n=n, b=4, max_bonds=4, is_gpu=False)
            eng.prepare_basis_state(x)
            eng.run_block_aqft(mode="direct_couplings")
            ver = eng.analytical_uncompute_and_verify(x, shots=256)
            self.assertGreaterEqual(ver["global_p0_shots"], 0.99, ver)
            self.assertLess(ver["mean_p_err"], 1e-3, ver)
            self.assertEqual(ver["truncations"], 0, ver)
            self.assertGreaterEqual(ver["fidelity_estimate"], 0.999, ver)

            eng_p = aqft_engine.AQFTBridgeEngine(n=n, b=4, max_bonds=4, is_gpu=False)
            eng_p.prepare_periodic_dyadic(3)
            eng_p.run_block_aqft(mode="direct_couplings")
            per = eng_p.periodic_peak_verify(3, shots=256)
            self.assertAlmostEqual(per["peak_overlap"], 1.0, places=9, msg=str(per))

    def test_parallel_spawn_benchmark_matches_sequential(self) -> None:
        self.assertEqual(aqft_engine._resolve_worker_count(0, False, n_tasks=2), 1)
        self.assertEqual(aqft_engine._resolve_worker_count(2, False, n_tasks=2), 2)
        capped = aqft_engine.run_ace_vs_ghost_loom_benchmark(
            n_list=(12,),
            b_list=(4,),
            shots=1024,
            ace_max_shots=64,
            is_gpu=False,
            workers=1,
            progress=False,
        )
        self.assertEqual(capped["ace_shots_used"], 64)

        res = aqft_engine.run_ace_vs_ghost_loom_benchmark(
            n_list=(12, 16),
            b_list=(4,),
            shots=128,
            is_gpu=False,
            workers=2,
            progress=False,
        )
        self.assertEqual(res["workers_used"], 2)
        self.assertEqual(len(res["rows"]), 6)
        order = [(r["n"], r["b"], r["backend"]) for r in res["rows"]]
        self.assertEqual(
            order,
            [
                (12, 4, "ace"),
                (12, 4, "ghost_loom"),
                (12, 4, "qrack_bridge"),
                (16, 4, "ace"),
                (16, 4, "ghost_loom"),
                (16, 4, "qrack_bridge"),
            ],
        )
        self.assertGreater(res["batch_wall_ms"], 0.0)
        self.assertGreater(res["parallel_speedup"], 0.0)
        for r in res["rows"]:
            if r["backend"] in ("ghost_loom", "qrack_bridge"):
                self.assertGreaterEqual(r["global_p0_shots"], 0.99, r)
                self.assertAlmostEqual(r["periodic_peak_overlap"], 1.0, places=9, msg=str(r))

    def test_large_n_periodic_no_overflow_and_density_benchmark(self) -> None:
        cap = aqft_engine.compute_dense_statevector_capacity(23034.0)
        self.assertEqual(cap["dense_max_qubits"], 31)
        self.assertGreater(cap["dense_qubits_per_gib"], 1.3)

        hw_l4 = {
            "cpu_logical_cores": 12,
            "ram_total_mb": 54229.0,
            "ram_available_mb": 52443.0,
            "gpus": [{"index": 0, "name": "NVIDIA L4", "vram_total_mb": 23034.0, "vram_available_mb": 22564.0, "source": "synthetic"}],
            "gpu_count": 1,
            "has_gpu": True,
            "primary_gpu_name": "NVIDIA L4",
            "vram_total_mb": 23034.0,
            "vram_available_mb": 22564.0,
        }
        p_l4 = aqft_engine.plan_resource_profile(hw=hw_l4)
        self.assertEqual(p_l4["tier"], "gpu_high")
        self.assertIn(4096, p_l4["density_ns"])
        self.assertIn(8192, p_l4["density_ns"])

        # Verify bitwise periodic_peak_verify handles n >= 1024 with zero OverflowError
        eng_big = aqft_engine.AQFTBridgeEngine(n=1040, b=4, max_bonds=4, is_gpu=False)
        eng_big.prepare_periodic_dyadic(3)
        eng_big.run_block_aqft(mode="direct_couplings")
        per_big = eng_big.periodic_peak_verify(3, shots=16)
        self.assertAlmostEqual(per_big["peak_overlap"], 1.0, places=9, msg=str(per_big))
        self.assertAlmostEqual(per_big["xeb_normalized"], 1.0, places=9, msg=str(per_big))

        # Run lightweight density benchmark, plot Figure 6 (CPU + synthetic GPU), and export CSV
        density_res = aqft_engine.run_aqft_density_benchmark(
            n_list=(32, 64, 128),
            b_list=(4,),
            shots=32,
            ace_max_n=64,
            is_gpu=False,
            workers=1,
            progress=False,
        )
        ds = density_res["density_summary"]
        self.assertEqual(ds["ace"]["max_n_achieved"], 64)
        self.assertEqual(ds["ghost_loom"]["max_n_achieved"], 128)
        self.assertEqual(ds["ghost_loom"]["max_n_accurate"], 128)
        self.assertEqual(ds["qrack_bridge"]["max_n_achieved"], 128)
        self.assertEqual(ds["qrack_bridge"]["max_n_accurate"], 128)
        self.assertGreater(ds["qrack_bridge"]["density_gain_vs_dense"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            val_res = {"records": [], "seam_phase_profiles": [], "all_passed": True}
            scale_res = {"rows": [r for r in density_res["rows"] if r["backend"] == "ace"], "log_log_slopes_vs_n": {}}
            plots = aqft_engine.generate_telemetry_plots(
                val_res, scale_res, td, density_result=density_res
            )
            p_density = Path(td) / "aqft_qubit_density.png"
            self.assertTrue(p_density.exists())
            self.assertGreater(p_density.stat().st_size, 1000)

            # Synthetic GPU VRAM path for Figure 6
            gpu_d = dict(density_res)
            gpu_d["hardware_capacity"] = {
                **density_res["hardware_capacity"],
                "use_gpu": True,
                "vram_avail_gib": 22.0,
                "dense_max_qubits": 31,
                "dense_qubits_per_gib": 1.41,
            }
            gpu_d["rows"] = [
                {
                    **r,
                    "vram_after_mb": 188.0 + 4.0 * i,
                    "qubits_per_gb_vram_used": round(float(r["n"]) / ((188.0 + 4.0 * i) / 1024.0), 2),
                    "qubits_per_gb_vram_avail": round(float(r["n"]) / 22.0, 3),
                }
                for i, r in enumerate(density_res["rows"])
            ]
            with tempfile.TemporaryDirectory() as td_gpu:
                aqft_engine.generate_telemetry_plots(val_res, scale_res, td_gpu, density_result=gpu_d)
                p_gpu = Path(td_gpu) / "aqft_qubit_density.png"
                self.assertTrue(p_gpu.exists())
                self.assertGreater(p_gpu.stat().st_size, 1000)

            env_audit = aqft_engine.audit_pre_import_env(strict=False)
            arts = aqft_engine.export_benchmark_artifacts(
                td, env_audit, self.api, {}, {}, val_res, scale_res, {}, plots, density_res=density_res
            )
            self.assertIn("density_csv", arts)
            self.assertTrue(Path(arts["density_csv"]).exists())


class TestNotebookIntegrity(unittest.TestCase):
    def test_notebook_structure_and_python_syntax(self) -> None:
        nb_path = AQFT_DIR / "pyqrack_ace_aqft.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 10, "Expected Cells 0 through 9 (10 code cells).")
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            filtered = "\n".join(
                ln for ln in src.splitlines() if not ln.lstrip().startswith(("%", "!"))
            )
            ast.parse(filtered, filename=f"cell_{idx}.py")
            # Confirm Cell numbering header
            self.assertIn(f"Cell {idx}:", src)


if __name__ == "__main__":
    unittest.main()
