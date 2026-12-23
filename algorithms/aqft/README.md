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

## Verified Colab OpenCL GPU Benchmark (`69180b5`)

Executed in [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) on Google Colab (OpenCL GPU, `PyQrack 2.34.2`, 12 CPU cores, 85 GB RAM, `QRACK_MAX_PAGING_QB=24`, `QRACK_MAX_ALLOC_MB=4096`):

- **Bit-Order Self-Test (Cell 2):** Exact NumPy matrix errors `3.43e-15` (`n=4`), `1.40e-14` (`n=6`), `5.79e-14` (`n=8`); Appendix N LSB phase (`22.5000 deg` = $\pi/8$) error `6.01e-16`; PyQrack gate-level `1.39e-7`.
- **Smoke Test (Cell 3, `n=12, b=4`):** ACE `p0=0.9580`, `mean_p_err=4.225e-03`, `seam_err=1.882e-05`; Ghost Loom (`tiles=[8, 8, 8]`, `cov=0.46`) `p0=1.0000`, `mean_p_err=4.167e-06`.
- **Adaptive Choi $|\tilde{F}_{5,2}\rangle$ (Cell 4):** Ideal control `P(s=0)=1.000000`, `F(s=0)=1.000000`; raw fidelity `0.542354` → post-selected `s=0` fidelity `0.594264` (**`+0.051910` gain** at `P(s=0)=0.508773`).
- **`QStabilizerHybrid` Export (Cell 7, `n=8, b=4`):** Unitary build `2.831 ms`, `out_to_file()` `0.622 ms` (`2,413 bytes`, `65 lines`, `export_ok=True`); `file_to_qiskit_circuit()` skipped when `qiskit` is not installed.

### Exact Validation Suite (Cell 5, `QTensorNetwork` off, `virtual_pi=True` — 10/10 PASS)

| `n` | `b` | `L` | Lemma III.1 Bound | `T1 \|0>` | `T2 \|2^(n-4)>` | `T3 Haar` | `ACE mean` | PASS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8 | 2 | 4 | `3.142e+00` | `1.839e-07` | `1.882e-07` | `3.770e-01` | `1.385e-01` | True |
| 8 | 4 | 2 | `0.000e+00` | `3.093e-07` | `1.329e-07` | `1.665e-16` | `3.013e-02` | True |
| 8 | 8 | 1 | `0.000e+00` | `1.176e-07` | `2.852e-07` | `1.665e-16` | `0.000e+00` | True |
| 12 | 4 | 3 | `3.927e-01` | `2.395e-07` | `3.884e-07` | `8.089e-02` | `1.133e-01` | True |
| 12 | 6 | 2 | `0.000e+00` | `2.794e-07` | `6.486e-07` | `1.637e-16` | `2.372e-04` | True |
| 12 | 12 | 1 | `0.000e+00` | `2.155e-07` | `2.353e-07` | `1.637e-16` | `0.000e+00` | True |
| 16 | 4 | 4 | `7.854e-01` | `3.192e-07` | `4.611e-07` | `1.187e-01` | `3.487e-03` | True |
| 16 | 6 | 3 | `9.817e-02` | `3.571e-07` | `4.147e-07` | `2.084e-02` | `8.614e-02` | True |
| 16 | 8 | 2 | `0.000e+00` | `3.631e-07` | `5.115e-07` | `0.000e+00` | `4.862e-05` | True |
| 16 | 10 | 2 | `0.000e+00` | `2.835e-07` | `5.725e-07` | `0.000e+00` | `3.129e-02` | True |

> **Note on virtual $\Pi$:** Enabling `virtual_pi=True` removes the single-seam $\pi$-flip observed at $L=2$ in the pre-virtual-$\Pi$ `4ce4008` baseline (for example, `n=16, b=8` drops from `6.257e-02` to `4.862e-05`). Cell 6 exposes `ACE_MODE`, `GHOST_MAX_MULT`, and `BRIDGE_MAX_BONDS` so all three backends can be compared cleanly.

### Wide-Register Scaling Comparison: `AQFTAceEngine` vs `AQFTGhostLoomEngine` (Cell 6)

Measured on Colab OpenCL GPU with `n in {20, 24, 32, 48, 64}`, `b in {4, 6, 8, 10}`, `shots=4096`, `GHOST_MAX_MULT=2`, `virtual_pi=True`, `ace_mode="overlapping_pairs"`, and `loom_mode="direct_couplings"`:

| `n` | `b` | `w_max` | Ghost Cov | ACE Gates / Ghost Gates | ACE (ms) | Ghost (ms) | Speedup | ACE `p0` / Ghost `p0` | ACE `mean_p_err` | Ghost `mean_p_err` | Peak Ov (ACE / Ghost) |
| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 20 | 4 | 8 | `0.37` | 732 / 742 | 43.22 | 15.63 | `2.77x` | `0.0000` / `0.9990` | `7.727e-02` | `4.258e-05` | `0.0000` / `1.0000` |
| 24 | 4 | 8 | `0.35` | 924 / 892 | 64.88 | 19.21 | `3.38x` | `0.0000` / `1.0000` | `1.549e-01` | `4.176e-06` | `0.0000` / `1.0000` |
| 32 | 4 | 8 | `0.33` | 1308 / 1174 | 80.36 | 25.89 | `3.10x` | `0.0000` / `1.0000` | `1.380e-01` | `3.137e-06` | `0.0000` / `1.0000` |
| 48 | 4 | 8 | `0.32` | 2076 / 1742 | 147.75 | 38.92 | `3.80x` | `0.0000` / `0.9998` | `8.128e-02` | `2.091e-06` | `0.0000` / `1.0000` |
| 64 | 4 | 8 | `0.31` | 2844 / 2310 | 207.15 | 52.15 | `3.97x` | `0.0000` / `0.9998` | `5.020e-02` | `1.568e-06` | `0.0000` / `1.0000` |
| 20 | 6 | 12 | `0.41` | 1034 / 1176 | 48.41 | 32.81 | `1.48x` | `0.0000` / `1.0000` | `5.562e-02` | `2.509e-06` | `0.0000` / `1.0000` |
| 24 | 6 | 12 | `0.40` | 1230 / 1377 | 58.40 | 36.76 | `1.59x` | `0.9978` / `1.0000` | `1.004e-04` | `7.659e-09` | `0.0000` / `1.0000` |
| 32 | 6 | 12 | `0.35` | 1910 / 1854 | 105.96 | 48.48 | `2.19x` | `0.0000` / `1.0000` | `7.321e-02` | `1.666e-06` | `0.0000` / `1.0000` |
| 48 | 6 | 12 | `0.33` | 2982 / 2709 | 173.51 | 73.90 | `2.35x` | `0.0000` / `1.0000` | `6.990e-02` | `7.660e-09` | `0.0000` / `1.0000` |
| 64 | 6 | 12 | `0.32` | 4190 / 3580 | 252.92 | 96.78 | `2.61x` | `0.0000` / `0.9998` | `6.298e-02` | `8.330e-07` | `0.0000` / `1.0000` |
| 20 | 8 | 16 | `0.53` | 1140 / 1594 | 46.71 | 53.41 | `0.88x` | `0.0000` / `1.0000` | `8.021e-02` | `9.189e-09` | `0.0000` / `1.0000` |
| 24 | 8 | 16 | `0.46` | 1416 / 1880 | 60.82 | 60.96 | `1.00x` | `0.0000` / `1.0000` | `4.394e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 32 | 8 | 16 | `0.40` | 2200 / 2476 | 97.89 | 87.66 | `1.12x` | `0.2871` / `1.0000` | `2.246e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 48 | 8 | 16 | `0.35` | 3768 / 3688 | 211.55 | 134.93 | `1.57x` | `0.0000` / `1.0000` | `7.954e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 64 | 8 | 16 | `0.33` | 5336 / 4876 | 276.25 | 181.49 | `1.52x` | `0.0000` / `1.0000` | `6.149e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 20 | 10 | 20 | `1.00` | 990 / 1940 | 45.63 | 62.16 | `0.73x` | `1.0000` / `1.0000` | `5.416e-07` | `0.000e+00` | `0.0000` / `1.0000` |
| 24 | 10 | 20 | `0.54` | 1718 / 2434 | 74.92 | 88.20 | `0.85x` | `0.0000` / `1.0000` | `6.472e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 32 | 10 | 20 | `0.40` | 2818 / 3292 | 118.47 | 121.04 | `0.98x` | `0.0000` / `1.0000` | `4.765e-02` | `5.745e-09` | `0.0000` / `1.0000` |
| 48 | 10 | 20 | `0.37` | 4498 / 4653 | 209.01 | 185.25 | `1.13x` | `0.0000` / `1.0000` | `2.776e-02` | `0.000e+00` | `0.0000` / `1.0000` |
| 64 | 10 | 20 | `0.34` | 6638 / 6204 | 345.95 | 256.56 | `1.35x` | `0.0000` / `1.0000` | `4.426e-02` | `2.873e-09` | `0.0000` / `1.0000` |

Log-log scaling slopes vs $O(n)$:
- `ace`: `b=4: 1.305`, `b=6: 1.452`, `b=8: 1.595`, `b=10: 1.662`
- `ghost_loom`: `b=4: 1.030`, `b=6: 0.954`, `b=8: 1.077`, `b=10: 1.172`

### Cross-Seam Entangled Bell-Pair Audit (`n=12, b=4`, `direct_couplings`, `virtual_pi=True`)

Evaluated on Colab OpenCL GPU against an exact FP64 `StatevectorRef` baseline with Bell pairs straddling every block seam `[(k*b - 1, k*b)]` (`hierarchy_passed=True`):

| Engine | Widest Tile `w` | Coverage | `MAE(pZ)` | `MAE(pX)` | Wall (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ace` | 4 | `0.00` | `7.389e-02` | `3.538e-01` | 25.49 |
| `loom_cut` | 4 | `0.00` | `7.958e-02` | `1.440e-01` | 1.24 |
| `loom_mean` | 4 | `0.00` | `9.732e-02` | `7.551e-02` | 2.26 |
| `loom_ghost_2b` | 8 | `0.47` | `3.291e-03` | `2.915e-03` | 11.38 |
| `loom_ghost_3b` | 12 | `0.67` | `1.080e-04` | `1.668e-07` | 19.40 |

Cells 8–9 rendered all 4 dark-mode ASCII-only figures (`aqft_error_vs_b.png`, `aqft_scaling_runtime_memory.png`, `aqft_seam_phase_heatmap.png`, and `aqft_ace_vs_ghost_loom.png`) and exported `aqft_benchmark_artifact.json`, `aqft_scaling_results.csv`, and `aqft_ace_vs_ghost_loom.csv`.

---

## Verified CPU 3-Way Comparison: ACE vs Ghost Loom vs `QrackBridge`

Measured with `run_ace_vs_ghost_loom_benchmark()` (`b=4`, `shots=256`, `virtual_pi=True`, `ghost_max_width=8`, `bridge_max_bonds=4`) on CPU (`pyqrack-cpu`):

| `n` | `b` | ACE (ms) | Ghost Loom (ms) | `QrackBridge` (ms) | Bridge vs ACE / Ghost | `mean_p_err` (ACE / Ghost / Bridge) | Peak Ov (ACE / Ghost / Bridge) | Bridge `pk_b` / `tr` / `fid` |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| 12 | 4 | 26.43 | 9.80 | 4.45 | `5.94x` / `2.20x` | `1.13e-01` / `4.17e-06` / `4.17e-06` | `0.00` / `1.00` / `1.00` | `0` / `0` / `1.0000` |
| 16 | 4 | 40.89 | 13.08 | 6.26 | `6.54x` / `2.09x` | `2.05e-02` / `3.14e-06` / `3.14e-06` | `0.00` / `1.00` / `1.00` | `0` / `0` / `1.0000` |
| 20 | 4 | 60.53 | 16.37 | 8.02 | `7.55x` / `2.04x` | `6.97e-02` / `4.26e-05` / `4.26e-05` | `0.00` / `1.00` / `1.00` | `0` / `0` / `1.0000` |
| 32 | 4 | 118.11 | 27.38 | 13.35 | `8.85x` / `2.05x` | `1.13e-01` / `3.14e-06` / `3.14e-06` | `0.00` / `1.00` / `1.00` | `0` / `0` / `1.0000` |
| 64 | 4 | 307.43 | 52.88 | 28.02 | `10.97x` / `1.89x` | `7.46e-02` / `1.57e-06` / `1.57e-06` | `0.00` / `1.00` / `1.00` | `0` / `0` / `1.0000` |

Log-log scaling slopes vs $O(n)$: `ace_b=4: 1.464`, `ghost_loom_b=4: 1.014`, `qrack_bridge_b=4: 1.094`.

### Cross-Seam Entangled Bell-Pair Audit (`n=12, b=4`, CPU, `hierarchy_passed=True`)

| Engine | Widest Tile `w` | Cov | `pk_b` | `trunc` | `fid_est` | `MAE(pZ)` | `MAE(pX)` | Wall (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ace` | 4 | `0.00` | 0 | 0 | `1.0000` | `7.661e-02` | `1.633e-01` | 25.67 |
| `loom_cut` | 4 | `0.00` | 0 | 0 | `1.0000` | `7.958e-02` | `1.440e-01` | 1.72 |
| `loom_mean` | 4 | `0.00` | 0 | 0 | `1.0000` | `9.732e-02` | `7.551e-02` | 3.19 |
| `loom_ghost_2b` | 8 | `0.47` | 0 | 0 | `1.0000` | `3.291e-03` | `2.915e-03` | 11.26 |
| `loom_ghost_3b` | 12 | `0.67` | 0 | 0 | `1.0000` | `1.080e-04` | `1.382e-07` | 19.12 |
| `bridge_b1` | 6 | `0.00` | 2 | 5 | `0.9969` | `3.013e-05` | `1.547e-04` | 5.99 |
| `bridge_b4` | 7 | `0.00` | 2 | 0 | `1.0000` | `3.594e-06` | `3.503e-06` | 6.67 |

---

## Files

| File | Description |
| :--- | :--- |
| [`launch_aqft_jupyter.sh`](./launch_aqft_jupyter.sh) | Pre-launch Bash wrapper that auto-sizes `QRACK_*` env vars from RAM/VRAM (or honors explicit overrides), writes `aqft_env_audit.json`, and launches Jupyter Lab |
| [`aqft_engine.py`](./aqft_engine.py) | Core engine, RAM/VRAM resource probe & planner, exact `StatevectorRef`, `AQFTAceEngine`, `AQFTGhostLoomEngine`, `AQFTBridgeEngine`, Choi-state prototype, validation/scaling/3-way comparison suites, `QStabilizerHybrid` export, 4 dark-mode ASCII plots, JSON/CSV artifact export, and CLI |
| [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) | 10-cell (Cells 0–9) reproducible Jupyter/Colab notebook with `AUTO_SCALE` and 3-way ACE vs Ghost Loom vs `QrackBridge` comparison |
| [`test_aqft.py`](./test_aqft.py) | Lightweight CPU `unittest` suite (29 tests) validating math, auto-scaling planner & memory guards, parallel `spawn` workers, PyQrack ACE, Ghost Loom, `QrackBridge`, stabilizer integration, plotting, artifacts, and notebook syntax |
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

# Exact validation + 3-way comparison + stabilizer export + 4 plots + JSON/CSV artifacts (auto-scaled)
python3 aqft_engine.py --mode all --auto-scale --workers 0 --out-dir ./aqft_outputs

# Run unit tests (29 tests)
python3 -m unittest -v test_aqft.py
```

---

## References

1. A. A. Mele, J. Eisert, and L. Bittel, *"Optimal Approximate Quantum Fourier Transform,"* (Dec 22, 2026), `hexagon:2612.05861v1` — local copy in [`Docs/2612.05861v1.pdf`](./Docs/2612.05861v1.pdf).
2. D. Strano, B. Bollay, A. Blaauw, N. Shammah, W. J. Zeng, and A. Mari, *"Exact and approximate simulation of large quantum circuits on a single GPU,"* *Proc. IEEE QCE*, pp. 949–958 (2023), [arXiv:2304.14969](https://arxiv.org/abs/2304.14969).
3. PyQrack ACE Implementation Plan for Block-wise AQFT — local copy in [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf).
