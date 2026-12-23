# PyQrack ACE Block-Wise Approximate Quantum Fourier Transform (`algorithms/aqft/`)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/aqft/pyqrack_ace_aqft.ipynb)

Reproducible implementation of the **block-wise Approximate Quantum Fourier Transform (AQFT)** from **Mele, Eisert, and Bittel (Dec 22, 2026)**, *"Optimal Approximate Quantum Fourier Transform"* (`hexagon:2612.05861v1`), built for **PyQrack v2.33.0+ & ACE** (`QrackSimulator`, `QrackAceBackend`, and `QStabilizerHybrid`) following [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf).

> **Specs & Papers**: Local copies of both specifications live under [`Docs/`](./Docs/):
> - [`Docs/2612.05861v1.pdf`](./Docs/2612.05861v1.pdf) — Optimal Approximate Quantum Fourier Transform (Mele, Eisert, Bittel, Dec 22, 2026)
> - [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf) — PyQrack v2.33.0 & ACE implementation blueprint

---

## Architecture & Theoretical Mapping

The manuscript partitions an $n$-qubit register into $L = \lceil n/b \rceil$ contiguous blocks $A_1, \dots, A_L$ (MSB to LSB) of width $b$ (with $a_L = n - (L-1)b$), coupling each transformed block only to its immediate neighbor:

$$U_{n,b} = \Pi \widehat{F}_L \widehat{C}_{L-1} \widehat{F}_{L-1} \cdots \widehat{C}_1 \widehat{F}_1 = \Pi \left(\prod_{i=L-1}^{2} W_i \widehat{F}_i^\dagger\right) W_1, \qquad W_i = \widehat{F}_{i+1} \widehat{C}_i \widehat{F}_i$$

with operator-norm truncation error bounded by **Lemma III.1 (Eq. 8)**:

$$\|U_{n,b} - F_{2^n}\|_{\mathrm{op}} \le 2\pi \max\{L - 2, 0\}\, 2^{-b}.$$

| Paper / Blueprint Concept | Implementation |
| :--- | :--- |
| Block partition $A_1, \dots, A_L$ of width $b$ | `partition_blocks(n, b)` & `AQFTAceEngine` (`is_1d_chain=True`, `is_torus=False`, `long_range_columns=b-1`) |
| Ghost Loom multi-tile alternative (`ghost` / `mean` / `cut`) | `AQFTGhostLoomEngine` (exact `QrackSimulator` tiles, `is_tensor_network=False`, weight-ranked halo up to `ghost_max_width`, `virtual_pi=True`, `ghost_coverage` & `mean_ghost_drift` telemetry) |
| `QrackBridge` patch-and-bond alternative (3rd benchmark backend) | `AQFTBridgeEngine` (native `QrackBridge`, `L` patches, `wrap=False`, `is_tensor_network=False`, 1-bond `mcmtrx` controlled-phase, `max_bonds` cap, `peak_bonds`/`truncations`/`fidelity_estimate` telemetry) |
| Overlapping pairs $W_i \widehat{F}_i^\dagger$ (Eq. B2) & direct couplings (Eq. 7) | `apply_block_aqft(..., mode="overlapping_pairs" \| "direct_couplings")` |
| Optimal $\{H, T, \mathrm{CNOT}\}$ / Clifford+$R_Z$ decomposition (Theorems I.1 & I.2) | `apply_cp()` + `run_stabilizer_hybrid_export()` (`QStabilizerHybrid`, `QUnit` disabled) |
| Imperfect Fourier-Choi state $|\tilde{F}_{5,2}\rangle$ & syndrome extraction | `run_choi_syndrome_prototype(p=5, w=2)` (`+R_d` on `R_c`, `-S_c` on `S_d`, `s=(t-r) mod 32`) |
| Appendix N test vectors ($|0^n\rangle \mapsto |+\rangle^{\otimes n}$ and $|2^{n-4}\rangle$ with LSB phase $e^{i\pi/8}$) | `bit_order_self_test()` & `run_exact_validation_suite()` |
| Scalable verification ($n = 20 \dots 64+$ without $2^n$ statevector) | `analytical_uncompute_and_verify()` + `periodic_peak_verify()` (`measure_shots()`, `prob()`) |

### Bit-Ordering Convention

- Explicit convention matching paper Eq. (1): $x = \sum_{j=0}^{n-1} 2^j x[j]$, qubit `0` = LSB, qubit `n - 1` = MSB.
- `bit_order_self_test()` verifies gate-level exact agreement against $F_{2^n}$ and explicitly audits PyQrack's native `qft()` / `iqft()` convention (`qft(|x>)` computes $e^{-2\pi i x \cdot \mathrm{rev}(y)/2^n}$; `iqft(|x>)` computes $e^{+2\pi i \mathrm{rev}(x) \cdot y/2^n}$).

### Key PyQrack Guardrails

- **Pre-import env vars**: `launch_aqft_jupyter.sh` exports `QRACK_DEFAULT_DEVICE`, `QRACK_OCL_DEFAULT_DEVICE`, `QRACK_MAX_PAGING_QB`, `QRACK_MAX_CPU_QB`, and `QRACK_MAX_ALLOC_MB` before Python loads `libqrack_pinvoke.so`, writing `aqft_env_audit.json`. `aqft_engine.py` imports `pyqrack` lazily.
- **v1.x / v2.x signature adapter**: `introspect_pyqrack_api()` inspects `QrackSimulator`, `QrackAceBackend`, and `QrackBridge` with `inspect.signature` and transparently maps camelCase (v1.x) and snake_case (v2.33.0+) constructor arguments.
- **`QUnit` disabled on export**: `run_stabilizer_hybrid_export()` uses `is_near_clifford_tableau_writer=True` (v2.33.0+) or disables `isSchmidtDecompose` / `isTensorNetwork` (v1.x) so `out_to_file()` succeeds, and separates timing of unitary build, export, and measurement.
- **Statevector guard**: `out_ket()` and `in_ket()` are strictly forbidden on `QrackAceBackend`, `AQFTGhostLoomEngine`, `AQFTBridgeEngine`, and for `n > 18`.
- **Exact dense validation (`QTensorNetwork` off)**: `bit_order_self_test()` and `run_exact_validation_suite()` construct `QrackSimulator` with `is_tensor_network=False` to avoid silent ~`3.3e-4` small-angle pruning by `QTensorNetwork` on 16-qubit QFT blocks (`b >= 8`).
- **Virtual block reversal $\Pi$ (`virtual_pi=True`)**: `AQFTAceEngine`, `AQFTGhostLoomEngine`, and `AQFTBridgeEngine` all default to patch-aligned `ace_aligned_blocks(n, b)`, placing MSB-to-LSB blocks directly on contiguous patches `[i*b, min(n, (i+1)*b))` and realizing the final block reversal $\Pi$ purely by classical wire relabeling (`in_phys` / `out_phys`) with zero physical cross-patch SWAPs.
- **ACE defaults**: `is_error_detection=False` (avoids upstream NaN issue past ~4 cycles) and `use_crossbars=False` (preserves $O(L \cdot 2^b)$ memory scaling).
- **RAM/VRAM auto-scaling (`AUTO_SCALE = True`)**: Before importing `pyqrack` or creating an OpenCL context, `probe_hardware_resources()` reads host RAM (`/proc/meminfo`) and GPU VRAM (`nvidia-smi` → AMD sysfs → `clinfo`), and `plan_resource_profile()` sizes `QRACK_MAX_PAGING_QB`, `QRACK_MAX_CPU_QB`, `QRACK_MAX_ALLOC_MB`, exact-validation widths `val_ns`, scaling sweeps (`scale_ns`, `scale_bs`, `scale_shots`), and per-`(n, b)` memory budgets (`max_mem_mb`):
  - `gpu_ultra_80g` (`>= 60 GB` VRAM, `>= 48 GB` RAM): `val_ns=(8,12,16,18)`, `n=20..192`, `b=4..12`, `shots=4096`
  - `gpu_ultra` / `gpu_high` (`>= 18 GB` VRAM): `n=20..128`, `b=4..12`, `shots=4096` (`val_ns` adds `18` when `>= 36 GB` VRAM & `>= 12 GB` RAM)
  - `gpu_mid` (`>= 10 GB` VRAM, e.g., T4): `n=20..96`, `b=4..10`, `shots=4096`
  - `gpu_entry` (`< 10 GB` VRAM): `n=20..64`, `b=4..8`, `shots=2048`
  - `cpu_high` (`>= 24 GB` RAM, `>= 8` cores): `n=20..64`, `b=4..8`, `shots=2048`
  - `cpu_mid` (`>= 8 GB` RAM): `n=16..48`, `b=4..6`, `shots=1024`
  - `cpu_low` (`< 8 GB` RAM): `val_ns=(8,12)`, `n=16..32`, `b=(4,)`, `shots=512`
  Setting `MAX_PAGING_QB`, `MAX_CPU_QB`, or `MAX_ALLOC_MB` above `0` (or passing `--max-*` to `launch_aqft_jupyter.sh`) overrides the auto-sized ceiling; pairs exceeding `effective_budget_mb` are skipped gracefully and logged in `skipped_pairs`.
- **Parallel benchmark workers (`WORKERS = 0`)**: `run_scaling_benchmark()` and `run_ace_vs_ghost_loom_benchmark()` default to `workers=0` (auto-sized from `plan_resource_profile()["recommended_workers"]`, staying sequential on tiny `< 4`-task calls) and dispatch independent `(n, b, backend)` tasks across a `multiprocessing.get_context("spawn")` `ProcessPoolExecutor` using runtime-cost-first Longest-Processing-Time + memory-gated scheduling with live flushed progress output. Each worker pins `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before loading `pyqrack`, reserves per-worker OpenCL/process overhead (`450 MiB` GPU / `128 MiB` CPU) from `max_mem_mb`, and returns rows sorted into deterministic `(b, n, backend)` order with `workers_used`, `batch_wall_ms`, `sum_task_wall_ms`, `parallel_speedup`, and `ace_shots_used`. Because PyQrack's `QrackAceBackend.measure_shots` runs a pure-Python shot-by-shot `clone() + m_all()` loop, ACE tasks default to `ace_max_shots=256` (override with `--ace-max-shots 0` for uncapped shots) while C++-batched Ghost Loom and `QrackBridge` always run full `shots`. Set `WORKERS = 1` (notebook) or `--workers 1` (CLI) for sequential execution.

### Ghost Loom Alternative (`AQFTGhostLoomEngine`)

`AQFTGhostLoomEngine` provides a pure, self-contained multi-tile alternative to `QrackAceBackend` modeled on the Ghost Loom pattern used elsewhere in this repo (`algorithms/qecho/`, `architecture/squal/`). It partitions the $n$-qubit register into $L = \lceil n/b \rceil$ exact `QrackSimulator` tiles (`is_tensor_network=False`) and supports three seam modes:

- **`loom_mode="ghost"` (default):** Expands each tile with a weight-ranked halo of neighboring qubits (from the Eq. (7) adjacent-block coupling graph plus any `extra_coupling_edges`) up to `ghost_max_width` (defaults to `min(2*b, QRACK_MAX_PAGING_QB)`), running cross-seam two-qubit gates exactly when endpoints share a tile and falling back to mean-field rotations with `mean_ghost_drift` tracking at the halo frontier.
- **`loom_mode="mean"`:** No ghost qubits (`w = b`); mean-field $Z$/$X$ rotations across seams.
- **`loom_mode="cut"`:** No ghost qubits (`w = b`); cross-seam two-qubit gates dropped entirely.

It defaults to `mode="direct_couplings"` (Eq. 7, zero cross-tile SWAPs), also supports `mode="overlapping_pairs"` (Eq. B2), enforces the same `QRACK_MAX_PAGING_QB` and `out_ket()`/`in_ket()` guards as `AQFTAceEngine`, and reports `ghost_coverage` and `mean_ghost_drift` telemetry.

### `QrackBridge` Alternative (`AQFTBridgeEngine`)

`AQFTBridgeEngine` wraps PyQrack's native `QrackBridge` as the third benchmarked backend (`qrack_bridge`). It partitions the $n$-qubit register across `L = ceil(n / b)` exact patches (`wrap=False`, `is_tensor_network=False`) joined by teleported bond qubits capped at `max_bonds` (default `4`), applies controlled-phase gates directly via 1-bond `mcmtrx` (defaulting to Eq. (7) `direct_couplings` with `virtual_pi=True`), enforces the same `QRACK_MAX_PAGING_QB` and `out_ket()`/`in_ket()` guards, and reports `peak_bonds`, `truncations`, `widest_tile`, and `fidelity_estimate`.

---

## Verified Colab A100 OpenCL GPU Benchmark (`19f883a`)

Executed in [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) on Google Colab (**NVIDIA A100-SXM4-40GB**, `40,960 MiB` VRAM / `40,442 MiB` available, `85,477 MiB` RAM / `83,404 MiB` available, 12 CPU logical cores, `PyQrack 2.34.2`, auto-scaled `tier=gpu_ultra`, `budget=31842 MiB`, `QRACK_MAX_PAGING_QB=29`, `QRACK_MAX_CPU_QB=28`, `QRACK_MAX_ALLOC_MB=31744`, **11 parallel `spawn` workers**):

- **Bit-Order Self-Test (Cell 2):** Exact NumPy matrix errors `3.434e-15` (`n=4`), `1.404e-14` (`n=6`), `5.790e-14` (`n=8`); Appendix N LSB phase (`22.5000 deg` = $\pi/8$) error `6.008e-16`; PyQrack gate-level `1.99e-7` (`1.986e-07`).
- **Smoke Test (Cell 3, `n=12, b=4`):** ACE `p0=1.0000`, `mean_p_err=4.167e-06`, `seam_err=1.882e-05`, `bulk_err=1.235e-06`; Ghost Loom (`tiles=[8, 8, 8]`, `cov=0.46`) `p0=1.0000`, `mean_p_err=4.167e-06`; `QrackBridge` (`patches=[4, 4, 4]`, `peak_b=0`, `trunc=0`, `fid=1.0000`) `p0=1.0000`, `mean_p_err=4.167e-06`.
- **Adaptive Choi $|\tilde{F}_{5,2}\rangle$ (Cell 4):** Ideal control `P(s=0)=1.000000`, `F(s=0)=1.000000`; raw fidelity `0.542354` → post-selected `s=0` fidelity `0.594264` (**`+0.051910` gain** at `P(s=0)=0.508773`).
- **`QStabilizerHybrid` Export (Cell 7, `n=8, b=4`):** Unitary build `2.911 ms`, `out_to_file()` `0.664 ms` (`2,413 bytes`, `65 lines`, `export_ok=True`); `file_to_qiskit_circuit()` skipped when `qiskit` is not installed.

### Exact Validation Suite (Cell 5, `QTensorNetwork` off, `virtual_pi=True` — 13/13 PASS)

| `n` | `b` | `L` | Lemma III.1 Bound | `T1 \|0>` | `T2 \|2^(n-4)>` | `T3 Haar` | `ACE mean` | PASS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8 | 2 | 4 | `3.142e+00` | `1.710e-07` | `1.809e-07` | `3.770e-01` | `2.687e-01` | True |
| 8 | 4 | 2 | `0.000e+00` | `5.199e-08` | `5.209e-07` | `1.665e-16` | `2.661e-02` | True |
| 8 | 8 | 1 | `0.000e+00` | `4.046e-08` | `2.865e-07` | `1.665e-16` | `0.000e+00` | True |
| 12 | 4 | 3 | `3.927e-01` | `1.739e-07` | `3.699e-07` | `8.089e-02` | `1.009e-01` | True |
| 12 | 6 | 2 | `0.000e+00` | `5.946e-08` | `3.558e-07` | `1.637e-16` | `1.194e-03` | True |
| 12 | 12 | 1 | `0.000e+00` | `2.231e-07` | `2.713e-07` | `1.637e-16` | `0.000e+00` | True |
| 16 | 4 | 4 | `7.854e-01` | `4.708e-07` | `5.907e-07` | `1.187e-01` | `3.487e-03` | True |
| 16 | 6 | 3 | `9.817e-02` | `1.396e-07` | `2.676e-07` | `2.084e-02` | `9.626e-02` | True |
| 16 | 8 | 2 | `0.000e+00` | `3.056e-07` | `6.374e-07` | `0.000e+00` | `2.017e-05` | True |
| 16 | 10 | 2 | `0.000e+00` | `2.861e-07` | `7.396e-07` | `0.000e+00` | `6.992e-05` | True |
| 18 | 6 | 3 | `9.817e-02` | `5.635e-08` | `4.525e-07` | `2.131e-02` | `7.257e-02` | True |
| 18 | 9 | 2 | `0.000e+00` | `5.672e-07` | `2.854e-07` | `0.000e+00` | `2.407e-06` | True |
| 18 | 12 | 2 | `0.000e+00` | `2.158e-07` | `3.078e-07` | `0.000e+00` | `8.159e-03` | True |

> **Note on virtual $\Pi$:** Enabling `virtual_pi=True` removes the single-seam $\pi$-flip observed at $L=2$ in the pre-virtual-$\Pi$ `4ce4008` baseline (for example, `n=16, b=8` drops from `6.257e-02` to `2.017e-05`). Cell 6 exposes `ACE_MODE`, `GHOST_MAX_MULT`, and `BRIDGE_MAX_BONDS` so all three backends can be compared cleanly.

### Wide-Register 3-Way Scaling Comparison (`n=20..128, b=4..12`, 105 tasks in `198.7 s` across 11 workers)

Measured on Colab A100 OpenCL GPU with `n in {20, 24, 32, 48, 64, 96, 128}`, `b in {4, 6, 8, 10, 12}`, `shots=4096` (`ace_shots=256` cap on PyQrack's pure-Python `clone()+m_all()` loop), `GHOST_MAX_MULT=2`, `BRIDGE_MAX_BONDS=4`, `virtual_pi=True`, `ace_mode="overlapping_pairs"`, and `loom_mode`/`bridge_mode="direct_couplings"`. Representative widths (`n=20, 64, 128`) across all five block widths (`QrackBridge` had `trunc=0` on all 15 rows below):

| `n` | `b` | ACE (ms) | Ghost Loom (ms) | `QrackBridge` (ms) | Ghost / Bridge vs ACE | `mean_p_err` (ACE / Ghost / Bridge) | Peak Ov (ACE / Ghost / Bridge) |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| 20 | 4 | 67.04 | 23.95 | 14.17 | `2.80x` / `4.73x` | `1.01e-01` / `4.26e-05` / `4.26e-05` | `0.0000` / `1.0000` / `1.0000` |
| 20 | 6 | 77.08 | 120.75 | 24.44 | `0.64x` / `3.15x` | `6.52e-02` / `2.51e-06` / `3.38e-06` | `0.0000` / `1.0000` / `1.0000` |
| 20 | 8 | 79.33 | 578.26 | 44.22 | `0.14x` / `1.79x` | `6.91e-02` / `9.19e-09` / `2.23e-06` | `0.0000` / `1.0000` / `1.0000` |
| 20 | 10 | 91.98 | 1006.15 | 151.49 | `0.09x` / `0.61x` | `5.42e-07` / `0.00e+00` / `3.30e-06` | `0.0000` / `1.0000` / `1.0000` |
| 20 | 12 | 77.47 | 807.90 | 217.78 | `0.10x` / `0.36x` | `1.54e-02` / `0.00e+00` / `2.83e-06` | `0.0000` / `1.0000` / `1.0000` |
| 64 | 4 | 372.19 | 85.49 | 48.35 | `4.35x` / `7.70x` | `8.67e-02` / `1.57e-06` / `1.57e-06` | `0.0000` / `1.0000` / `1.0000` |
| 64 | 6 | 438.46 | 242.50 | 140.47 | `1.81x` / `3.12x` | `5.47e-02` / `8.33e-07` / `2.87e-06` | `0.0000` / `1.0000` / `1.0000` |
| 64 | 8 | 480.20 | 1930.68 | 134.31 | `0.25x` / `3.58x` | `5.98e-02` / `0.00e+00` / `5.15e-06` | `0.0000` / `1.0000` / `1.0000` |
| 64 | 10 | 577.29 | 4445.83 | 857.70 | `0.13x` / `0.67x` | `3.51e-02` / `2.87e-09` / `5.10e-06` | `0.0000` / `1.0000` / `0.9998` |
| 64 | 12 | 618.96 | 11160.43 | 2937.61 | `0.06x` / `0.21x` | `3.93e-02` / `0.00e+00` / `5.41e-06` | `0.0000` / `1.0000` / `1.0000` |
| 128 | 4 | 882.42 | 171.73 | 95.20 | `5.14x` / `9.27x` | `5.07e-02` / `7.84e-07` / `7.84e-07` | `0.0000` / `1.0000` / `1.0000` |
| 128 | 6 | 1016.53 | 410.14 | 333.96 | `2.48x` / `3.04x` | `4.14e-02` / `4.17e-07` / `2.35e-06` | `0.0000` / `1.0000` / `1.0000` |
| 128 | 8 | 1105.42 | 4285.61 | 237.26 | `0.26x` / `4.66x` | `2.83e-02` / `0.00e+00` / `5.73e-06` | `0.0000` / `1.0000` / `1.0000` |
| 128 | 10 | 1258.97 | 15137.99 | 1987.83 | `0.08x` / `0.63x` | `4.34e-02` / `0.00e+00` / `6.58e-06` | `0.0000` / `1.0000` / `0.9995` |
| 128 | 12 | 6659.67 | 14635.88 | 28002.59 | `0.46x` / `0.24x` | `1.74e-02` / `0.00e+00` / `5.89e-06` | `0.0000` / `1.0000` / `0.9995` |

Log-log scaling slopes vs $O(n)$ (across all 7 widths `n=20..128`):
- `ace`: `b=4: 1.324`, `b=6: 1.355`, `b=8: 1.462`, `b=10: 1.454`, `b=12: 2.646`
- `ghost_loom`: `b=4: 1.067`, `b=6: 0.668`, `b=8: 1.132`, `b=10: 1.517`, `b=12: 1.061`
- `qrack_bridge`: `b=4: 1.067`, `b=6: 1.333`, `b=8: 1.032`, `b=10: 1.456`, `b=12: 2.152`

### Cross-Seam Entangled Bell-Pair Audit (`n=12, b=4`, A100 GPU, `hierarchy_passed=True`)

Evaluated against an exact FP64 `StatevectorRef` baseline with Bell pairs straddling every block seam `[(k*b - 1, k*b)]`:

| Engine | Widest Tile `w` | Cov | `pk_b` | `trunc` | `fid_est` | `MAE(pZ)` | `MAE(pX)` | Wall (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ace` | 4 | `0.00` | 0 | 0 | `1.0000` | `7.693e-02` | `3.056e-01` | 20.55 |
| `loom_cut` | 4 | `0.00` | 0 | 0 | `1.0000` | `7.958e-02` | `1.440e-01` | 1.20 |
| `loom_mean` | 4 | `0.00` | 0 | 0 | `1.0000` | `9.732e-02` | `7.551e-02` | 2.26 |
| `loom_ghost_2b` | 8 | `0.47` | 0 | 0 | `1.0000` | `3.291e-03` | `2.915e-03` | 11.21 |
| `loom_ghost_3b` | 12 | `0.67` | 0 | 0 | `1.0000` | `1.080e-04` | `8.758e-08` | 20.06 |
| `bridge_b1` | 6 | `0.00` | 2 | 5 | `0.9969` | `3.013e-05` | `1.547e-04` | 6.10 |
| `bridge_b4` | 7 | `0.00` | 2 | 0 | `1.0000` | `3.594e-06` | `3.503e-06` | 6.75 |

Cells 8–9 rendered the first 4 dark-mode ASCII-only figures in `19f883a` (`aqft_error_vs_b.png`, `aqft_scaling_runtime_memory.png`, `aqft_seam_phase_heatmap.png`, and `aqft_ace_vs_ghost_loom.png`) and exported `aqft_benchmark_artifact.json`, `aqft_scaling_results.csv`, and `aqft_ace_vs_ghost_loom.csv`. Newly added **Figure 5** (`aqft_resource_heatmap.png`) plots per-iteration `(n, b)` × variant RAM RSS and GPU VRAM heatmaps alongside per-task `vram_before_mb`, `vram_after_mb`, `vram_delta_mb`, `vram_scope`, and `est_mem_mb` columns.

---

## Verified Colab L4 Parallel, Heatmap & 8,192-Qubit Density Run (`24d91e6`)

Executed cleanly across all 10 cells (zero source diffs vs `736960b`) in [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) on Google Colab (**NVIDIA L4**, `23,034 MiB` VRAM / `22,564 MiB` available, `54,229 MiB` RAM, 12 CPU logical cores, auto-scaled `tier=gpu_high`, `budget=17539 MiB`, `QRACK_MAX_PAGING_QB=29`, `QRACK_MAX_CPU_QB=28`, `QRACK_MAX_ALLOC_MB=17408`, **11 parallel `spawn` workers**). All 6 dark-mode PNGs rendered and embedded, and all 4 JSON/CSV artifacts exported (`aqft_benchmark_artifact.json`, `aqft_scaling_results.csv`, `aqft_ace_vs_ghost_loom.csv`, `aqft_qubit_density.csv`).

- **3-way scaling sweep (`n=20..128, b=4..12`, `shots=4096`, `ace_shots=256`):** 105/105 tasks finished in **`104.0 s`** (`batch_wall_ms=104,040.2 ms` vs `sum_task_ms=771,083.8 ms` → **`7.41x` effective speedup**). Peak per-worker memory (`aqft_resource_heatmap.png`): `ace` (`631.4 MiB` RAM, `188.0 MiB` VRAM), `qrack_bridge` (`631.3 MiB` RAM, `188.0 MiB` VRAM), `ghost_loom` (`631.4 MiB` RAM, `572.0 MiB` VRAM at `n=24, b=12`).
- **AQFT Qubit Density Frontier (`n=64..8192, b=(4, 8)`, 40 tasks in `60.9 s`, `7.06x` speedup, dense SV ceiling = `31q` = `1.41 q/GiB VRAM`):**

| Backend | `max_n` | `acc_n` | `q/GiB` Avail VRAM | `q/GiB` Used VRAM | Gain vs Dense SV | `ms/q` at `max_n` | Peak VRAM (MiB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_sv` (theoretical) | 31 | 31 | `1.41` | — | `1.0x` | — | — |
| `ace` (capped at `512`) | 512 | 0 | `23.24` | `2,818.8` | `16.5x` | `10.233` | `186.0` |
| `ghost_loom` | **8,192** | **8,192** | **`371.77`** | **`45,100.0`** | **`264.3x`** | `1.560` | `188.0` |
| `qrack_bridge` | **8,192** | **8,192** | **`371.77`** | **`45,100.0`** | **`264.3x`** | **`1.300`** | `186.0` |

---

## Files

| File | Description |
| :--- | :--- |
| [`launch_aqft_jupyter.sh`](./launch_aqft_jupyter.sh) | Pre-launch Bash wrapper that auto-sizes `QRACK_*` env vars from RAM/VRAM (or honors explicit overrides), writes `aqft_env_audit.json`, and launches Jupyter Lab |
| [`aqft_engine.py`](./aqft_engine.py) | Core engine, RAM/VRAM resource probe & planner, live per-task RSS/VRAM & qubit-density telemetry, exact `StatevectorRef`, `AQFTAceEngine`, `AQFTGhostLoomEngine`, `AQFTBridgeEngine`, Choi-state prototype, validation/scaling/3-way/density (`n=64..8192`) suites, `QStabilizerHybrid` export, 6 dark-mode ASCII plots (incl. `aqft_resource_heatmap.png` & `aqft_qubit_density.png`), JSON/CSV artifact export, and CLI |
| [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) | 10-cell (Cells 0–9) reproducible Jupyter/Colab notebook with `AUTO_SCALE`, peak RAM/VRAM summaries, AQFT qubit-density frontier, and 3-way ACE vs Ghost Loom vs `QrackBridge` comparison |
| [`test_aqft.py`](./test_aqft.py) | Lightweight CPU `unittest` suite (31 tests) validating math, auto-scaling planner & memory guards, VRAM parsers, `n>=1024` bitwise peak verification, qubit-density frontier, parallel `spawn` workers, PyQrack ACE, Ghost Loom, `QrackBridge`, stabilizer integration, plotting, artifacts, and notebook syntax |
| [`Docs/`](./Docs/) | Attached specification PDFs (`2612.05861v1.pdf` and `PyQrack_ACE_Implementatieplan_AQFT.pdf`) |

---

## Usage

### 1. Local Jupyter (Recommended pre-launch wrapper)
```bash
cd algorithms/aqft
./launch_aqft_jupyter.sh          # Auto-detects OpenCL GPU/VRAM & RAM
./launch_aqft_jupyter.sh --cpu    # Force CPU fallback (auto-sized from RAM)
./launch_aqft_jupyter.sh --env-only --cpu   # Write aqft_env_audit.json only
```

### 2. Google Colab
Click **Open in Colab** at the top of this README. Cell 0 handles repository checkout, OpenCL/BLAS library installation, RAM/VRAM auto-scaling (`AUTO_SCALE = True`, `MAX_* = 0`), parallel worker auto-sizing (`WORKERS = 0`), and pre-import `QRACK_*` bootstrapping. Set `QUICK_DEMO = False` for full GPU/CPU sweeps scaled to the attached runtime.

### 3. CLI & Tests
```bash
# Quick smoke test (ACE + Ghost Loom + QrackBridge, auto-sized from RAM/VRAM)
python3 aqft_engine.py --mode smoke --cpu --bootstrap-env --auto-scale

# 3-way ACE vs Ghost Loom vs QrackBridge scaling & entangled Bell-pair audit (parallel workers)
python3 aqft_engine.py --mode compare --cpu --bootstrap-env --n-list 12,16,20,32 --b-list 4 --shots 256 --ghost-max-mult 2 --bridge-max-bonds 4 --workers 0

# High-width AQFT qubit-density benchmark (qubits / GiB of VRAM or RAM vs dense statevector ceiling)
python3 aqft_engine.py --mode density --cpu --bootstrap-env --density-n-list 64,128,256,512,1024 --density-b-list 4 --shots 64 --density-ace-max-n 256 --workers 0

# Exact validation + 3-way comparison + density frontier + stabilizer export + 6 plots + JSON/CSV artifacts (auto-scaled)
python3 aqft_engine.py --mode all --auto-scale --workers 0 --out-dir ./aqft_outputs

# Run unit tests (31 tests)
python3 -m unittest -v test_aqft.py
```

---

## References

1. A. A. Mele, J. Eisert, and L. Bittel, *"Optimal Approximate Quantum Fourier Transform,"* (Dec 22, 2026), `hexagon:2612.05861v1` — local copy in [`Docs/2612.05861v1.pdf`](./Docs/2612.05861v1.pdf).
2. D. Strano, B. Bollay, A. Blaauw, N. Shammah, W. J. Zeng, and A. Mari, *"Exact and approximate simulation of large quantum circuits on a single GPU,"* *Proc. IEEE QCE*, pp. 949–958 (2023), [arXiv:2304.14969](https://arxiv.org/abs/2304.14969).
3. PyQrack ACE Implementation Plan for Block-wise AQFT — local copy in [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf).
