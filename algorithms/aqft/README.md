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
- **v1.x / v2.x signature adapter**: `introspect_pyqrack_api()` inspects `QrackSimulator` and `QrackAceBackend` with `inspect.signature` and transparently maps camelCase (v1.x) and snake_case (v2.33.0+) constructor arguments.
- **`QUnit` disabled on export**: `run_stabilizer_hybrid_export()` uses `is_near_clifford_tableau_writer=True` (v2.33.0+) or disables `isSchmidtDecompose` / `isTensorNetwork` (v1.x) so `out_to_file()` succeeds, and separates timing of unitary build, export, and measurement.
- **Statevector guard**: `out_ket()` and `in_ket()` are strictly forbidden on `QrackAceBackend`, `AQFTGhostLoomEngine`, and for `n > 18`.
- **Exact dense validation (`QTensorNetwork` off)**: `bit_order_self_test()` and `run_exact_validation_suite()` construct `QrackSimulator` with `is_tensor_network=False` to avoid silent ~`3.3e-4` small-angle pruning by `QTensorNetwork` on 16-qubit QFT blocks (`b >= 8`).
- **Virtual block reversal $\Pi$ (`virtual_pi=True`)**: Both `AQFTAceEngine` and `AQFTGhostLoomEngine` default to patch-aligned `ace_aligned_blocks(n, b)`, placing MSB-to-LSB blocks directly on contiguous patches `[i*b, min(n, (i+1)*b))` and realizing the final block reversal $\Pi$ purely by classical wire relabeling (`in_phys` / `out_phys`) with zero physical cross-patch SWAPs.
- **ACE defaults**: `is_error_detection=False` (avoids upstream NaN issue past ~4 cycles) and `use_crossbars=False` (preserves $O(L \cdot 2^b)$ memory scaling).

### Ghost Loom Alternative (`AQFTGhostLoomEngine`)

`AQFTGhostLoomEngine` provides a pure, self-contained multi-tile alternative to `QrackAceBackend` modeled on the Ghost Loom pattern used elsewhere in this repo (`algorithms/qecho/`, `architecture/squal/`). It partitions the $n$-qubit register into $L = \lceil n/b \rceil$ exact `QrackSimulator` tiles (`is_tensor_network=False`) and supports three seam modes:

- **`loom_mode="ghost"` (default):** Expands each tile with a weight-ranked halo of neighboring qubits (from the Eq. (7) adjacent-block coupling graph plus any `extra_coupling_edges`) up to `ghost_max_width` (defaults to `min(2*b, QRACK_MAX_PAGING_QB)`), running cross-seam two-qubit gates exactly when endpoints share a tile and falling back to mean-field rotations with `mean_ghost_drift` tracking at the halo frontier.
- **`loom_mode="mean"`:** No ghost qubits (`w = b`); mean-field $Z$/$X$ rotations across seams.
- **`loom_mode="cut"`:** No ghost qubits (`w = b`); cross-seam two-qubit gates dropped entirely.

It defaults to `mode="direct_couplings"` (Eq. 7, zero cross-tile SWAPs), also supports `mode="overlapping_pairs"` (Eq. B2), enforces the same `QRACK_MAX_PAGING_QB` and `out_ket()`/`in_ket()` guards as `AQFTAceEngine`, and reports `ghost_coverage` and `mean_ghost_drift` telemetry.

---

## Verified Colab OpenCL GPU Benchmark (`4ce4008`)

Executed in [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) on Google Colab (OpenCL GPU, `PyQrack 2.34.2`, 12 CPU cores, 85 GB RAM, `QRACK_MAX_PAGING_QB=24`, `QRACK_MAX_ALLOC_MB=4096`):

- **Bit-Order Self-Test (Cell 2):** Exact NumPy matrix errors `3.43e-15` (`n=4`), `1.40e-14` (`n=6`), `5.79e-14` (`n=8`); Appendix N LSB phase (`22.5000 deg` = $\pi/8$) error `6.01e-16`; PyQrack gate-level `2.31e-7`.
- **Adaptive Choi $|\tilde{F}_{5,2}\rangle$ (Cell 4):** Ideal control `P(s=0)=1.000000`, `F(s=0)=1.000000`; raw fidelity `0.542354` → post-selected `s=0` fidelity `0.594264` (**`+0.051910` gain** at `P(s=0)=0.508773`).
- **`QStabilizerHybrid` Export (Cell 7, `n=8, b=4`):** Unitary build `3.038 ms`, `out_to_file()` `0.561 ms` (`2,413 bytes`, `65 lines`, `export_ok=True`); `file_to_qiskit_circuit()` skipped when `qiskit` is not installed.

### Exact Validation Suite (Cell 5, `QTensorNetwork` off — 10/10 PASS)

| `n` | `b` | `L` | Lemma III.1 Bound | `T1 \|0>` | `T2 \|2^(n-4)>` | `T3 Haar` | `ACE mean` | PASS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 8 | 2 | 4 | `3.142e+00` | `1.440e-07` | `1.965e-07` | `3.770e-01` | `2.975e-01` | True |
| 8 | 4 | 2 | `0.000e+00` | `1.543e-07` | `3.789e-07` | `1.665e-16` | `1.556e-01` | True |
| 8 | 8 | 1 | `0.000e+00` | `1.602e-07` | `2.692e-07` | `1.665e-16` | `0.000e+00` | True |
| 12 | 4 | 3 | `3.927e-01` | `3.506e-07` | `2.604e-07` | `8.089e-02` | `1.503e-01` | True |
| 12 | 6 | 2 | `0.000e+00` | `4.396e-08` | `7.344e-07` | `1.637e-16` | `8.410e-02` | True |
| 12 | 12 | 1 | `0.000e+00` | `8.260e-09` | `5.562e-07` | `1.637e-16` | `0.000e+00` | True |
| 16 | 4 | 4 | `7.854e-01` | `3.076e-07` | `4.837e-07` | `1.187e-01` | `1.339e-01` | True |
| 16 | 6 | 3 | `9.817e-02` | `1.725e-07` | `1.290e-06` | `2.084e-02` | `2.115e-01` | True |
| 16 | 8 | 2 | `0.000e+00` | `4.307e-07` | `5.210e-07` | `0.000e+00` | `6.257e-02` | True |
| 16 | 10 | 2 | `0.000e+00` | `3.315e-07` | `3.788e-07` | `0.000e+00` | `2.543e-02` | True |

### Wide-Register Scaling (Cell 6, pre-virtual-$\Pi$ physical SWAP baseline from `4ce4008`)

| `n` | `b` | `L` | Gates | Wall (ms) | ms/layer | dRSS (MB) | `p0` | `mean_err` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 4 | 5 | 740 | 47.52 | 6.79 | 0.01 | 0.2820 | `3.651e-02` |
| 32 | 4 | 8 | 1324 | 95.88 | 7.38 | 0.00 | 0.0002 | `7.206e-02` |
| 64 | 4 | 16 | 2876 | 237.96 | 8.21 | 0.00 | 0.0000 | `5.660e-02` |
| 20 | 8 | 3 | 1156 | 51.03 | 17.01 | -0.02 | 0.9749 | `1.097e-03` |
| 64 | 8 | 8 | 5368 | 364.61 | 28.05 | 0.00 | 0.0000 | `3.126e-02` |
| 24 | 10 | 3 | 1740 | 86.13 | 28.71 | 0.00 | 0.6804 | `1.401e-02` |
| 32 | 10 | 4 | 2846 | 196.70 | 39.34 | -0.01 | 0.5034 | `1.969e-02` |
| 48 | 10 | 5 | 4542 | 200.72 | 28.67 | -0.01 | 0.4846 | `1.323e-02` |
| 64 | 10 | 7 | 6696 | 394.31 | 35.85 | 0.04 | 0.3845 | `1.209e-02` |

Log-log runtime slopes vs $O(n)$: `b=4: 1.43`, `b=6: 1.311`, `b=8: 1.668`, `b=10: 1.728`.

> **Note on virtual $\Pi$ & ACE seam modes:** In the pre-virtual-$\Pi$ `4ce4008` baseline above, physical cross-patch `swap()` gates scrambled `periodic_peak_overlap` to `0.0000` and induced a single-seam $\pi$-flip at $L=2$ (`n=2b`, e.g. `0.06257 ≈ 1/16` at `n=16, b=8`). Enabling `virtual_pi=True` (now the default on `AQFTAceEngine`) eliminates physical cross-patch block-reversal SWAPs:
> - Pure Eq. (B2) `overlapping_pairs` removes the $L=2$ seam flip (`n=16, b=8`: `mean_p_err ~ 2e-5`, `p0 = 1.0`; `n=20, b=10`: `mean_p_err ~ 5e-7`, `p0 = 1.0`).
> - Pure Eq. (7) `direct_couplings` avoids overlapping-pair cross-seam permutations and recovers periodic dyadic peaks (`peak_overlap = 1.0` deterministically on `n=16, b=8`, and `0.16–1.0` stochastically across 3 seams on `n=16, b=4` vs `0.0000` pre-virtual-$\Pi$).
> Cell 6 exposes `ACE_MODE` (`"overlapping_pairs"` or `"direct_couplings"`) and `GHOST_MAX_MULT` so both pure ACE constructions and Ghost Loom can be compared cleanly.

---

## Verified CPU Comparison: `AQFTAceEngine` vs `AQFTGhostLoomEngine`

Measured with `run_ace_vs_ghost_loom_benchmark()` (`b=4`, `shots=256`, `virtual_pi=True`, `ace_mode="overlapping_pairs"`, `loom_mode="direct_couplings"`, `ghost_max_width=8`) on CPU (`pyqrack-cpu`):

| `n` | `b` | ACE (ms) | Ghost Loom (ms) | Speedup | ACE `mean_p_err` | Ghost `mean_p_err` | Peak Overlap (ACE / Ghost) | Ghost Cov |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 12 | 4 | 52.69 | 11.06 | `4.76x` | `1.133e-01` | `4.167e-06` | `0.00` / `1.00` | `0.46` |
| 16 | 4 | 50.14 | 14.79 | `3.39x` | `1.284e-02` | `3.137e-06` | `0.00` / `1.00` | `0.40` |
| 20 | 4 | 70.58 | 17.59 | `4.01x` | `8.029e-02` | `4.258e-05` | `0.00` / `1.00` | `0.37` |
| 32 | 4 | 136.44 | 28.71 | `4.75x` | `1.587e-01` | `3.137e-06` | `0.00` / `1.00` | `0.33` |
| 64 | 4 | 339.83 | 56.32 | `6.03x` | `8.259e-02` | `1.568e-06` | `0.00` / `1.00` | `0.31` |

Log-log runtime slopes vs $O(n)$: `ace_b=4: 1.205`, `ghost_loom_b=4: 0.973`.

### Cross-Seam Entangled Bell-Pair Audit (`n=12, b=4`, `direct_couplings`, `virtual_pi=True`)

Evaluated against an exact FP64 `StatevectorRef` baseline with Bell pairs straddling every block seam `[(k*b - 1, k*b)]` (`hierarchy_passed=True`):

| Engine | Widest Tile `w` | Ghosts | Coverage | `MAE(pZ)` | `MAE(pX)` | Mean Drift | Wall (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ace` | 4 | 0 | `0.00` | `6.245e-02` | `2.221e-01` | `0.00e+00` | 35.84 |
| `loom_cut` | 4 | 0 | `0.00` | `7.958e-02` | `1.440e-01` | `0.00e+00` | 1.95 |
| `loom_mean` | 4 | 0 | `0.00` | `9.732e-02` | `7.551e-02` | `0.00e+00` | 3.52 |
| `loom_ghost_2b` | 8 | 12 | `0.47` | `3.291e-03` | `2.915e-03` | `1.94e-07` | 13.81 |
| `loom_ghost_3b` | 12 | 16 | `0.67` | `1.080e-04` | `9.013e-08` | `8.29e-08` | 23.82 |

For full GPU sweeps across `b in {4, 6, 8, 10}` and `n = 20..64`, run Cell 6 on Colab; Cell 8 generates a 4th dark-mode ASCII-only comparison figure (`aqft_ace_vs_ghost_loom.png`), and Cell 9 exports `aqft_ace_vs_ghost_loom.csv` alongside `aqft_benchmark_artifact.json` (`schema_version="1.1"`).

---

## Files

| File | Description |
| :--- | :--- |
| [`launch_aqft_jupyter.sh`](./launch_aqft_jupyter.sh) | Pre-launch Bash wrapper setting `QRACK_*` env vars, writing `aqft_env_audit.json`, and launching Jupyter Lab |
| [`aqft_engine.py`](./aqft_engine.py) | Core engine, exact `StatevectorRef`, `AQFTAceEngine`, `AQFTGhostLoomEngine`, Choi-state prototype, validation/scaling/comparison suites, `QStabilizerHybrid` export, 4 dark-mode ASCII plots, JSON/CSV artifact export, and CLI |
| [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) | 10-cell (Cells 0–9) reproducible Jupyter/Colab notebook with ACE vs Ghost Loom comparison |
| [`test_aqft.py`](./test_aqft.py) | Lightweight CPU `unittest` suite (23 tests) validating math, guards, PyQrack ACE, Ghost Loom, stabilizer integration, plotting, artifacts, and notebook syntax |
| [`Docs/`](./Docs/) | Attached specification PDFs (`2612.05861v1.pdf` and `PyQrack_ACE_Implementatieplan_AQFT.pdf`) |

---

## Usage

### 1. Local Jupyter (Recommended pre-launch wrapper)
```bash
cd algorithms/aqft
./launch_aqft_jupyter.sh          # Auto-detects OpenCL GPU or falls back to CPU
./launch_aqft_jupyter.sh --cpu    # Force CPU fallback
./launch_aqft_jupyter.sh --env-only --cpu   # Write aqft_env_audit.json only
```

### 2. Google Colab
Click **Open in Colab** at the top of this README. Cell 0 handles repository checkout, OpenCL/BLAS library installation, and pre-import `QRACK_*` bootstrapping. Set `QUICK_DEMO = False` for full `n = 20..64+` GPU sweeps.

### 3. CLI & Tests
```bash
# Quick smoke test (ACE + Ghost Loom, auto-bootstraps env vars)
python3 aqft_engine.py --mode smoke --cpu --bootstrap-env

# Head-to-head ACE vs Ghost Loom scaling & entangled Bell-pair audit
python3 aqft_engine.py --mode compare --cpu --bootstrap-env --n-list 12,16,20,32 --b-list 4 --shots 256 --ghost-max-mult 2

# Exact validation + ACE vs Ghost Loom + stabilizer export + 4 plots + JSON/CSV artifacts
python3 aqft_engine.py --mode all --cpu --bootstrap-env --n-list 12,16,20 --b-list 4,6 --out-dir ./aqft_outputs

# Run unit tests (23 tests)
python3 -m unittest -v test_aqft.py
```

---

## References

1. A. A. Mele, J. Eisert, and L. Bittel, *"Optimal Approximate Quantum Fourier Transform,"* (Dec 22, 2026), `hexagon:2612.05861v1` — local copy in [`Docs/2612.05861v1.pdf`](./Docs/2612.05861v1.pdf).
2. D. Strano, B. Bollay, A. Blaauw, N. Shammah, W. J. Zeng, and A. Mari, *"Exact and approximate simulation of large quantum circuits on a single GPU,"* *Proc. IEEE QCE*, pp. 949–958 (2023), [arXiv:2304.14969](https://arxiv.org/abs/2304.14969).
3. PyQrack ACE Implementation Plan for Block-wise AQFT — local copy in [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf).
