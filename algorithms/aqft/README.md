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
- **Statevector guard**: `out_ket()` and `in_ket()` are strictly forbidden on `QrackAceBackend` and for `n > 18`.
- **Exact dense validation (`QTensorNetwork` off)**: `bit_order_self_test()` and `run_exact_validation_suite()` construct `QrackSimulator` with `is_tensor_network=False` to avoid silent ~`3.3e-4` small-angle pruning by `QTensorNetwork` on 16-qubit QFT blocks (`b >= 8`).
- **ACE defaults**: `is_error_detection=False` (avoids upstream NaN issue past ~4 cycles) and `use_crossbars=False` (preserves $O(L \cdot 2^b)$ memory scaling).

---

## Files

| File | Description |
| :--- | :--- |
| [`launch_aqft_jupyter.sh`](./launch_aqft_jupyter.sh) | Pre-launch Bash wrapper setting `QRACK_*` env vars, writing `aqft_env_audit.json`, and launching Jupyter Lab |
| [`aqft_engine.py`](./aqft_engine.py) | Core engine, exact `StatevectorRef`, `AQFTAceEngine`, Choi-state prototype, validation/scaling suites, `QStabilizerHybrid` export, dark-mode ASCII plots, JSON/CSV artifact export, and CLI |
| [`pyqrack_ace_aqft.ipynb`](./pyqrack_ace_aqft.ipynb) | 10-cell (Cells 0–9) reproducible Jupyter/Colab notebook matching the implementation plan |
| [`test_aqft.py`](./test_aqft.py) | Lightweight CPU `unittest` suite validating math, guards, PyQrack ACE/stabilizer integration, plotting, artifacts, and notebook syntax |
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
# Quick smoke test (auto-bootstraps env vars)
python3 aqft_engine.py --mode smoke --cpu --bootstrap-env

# Exact validation + stabilizer export + plots + JSON/CSV artifacts
python3 aqft_engine.py --mode all --cpu --bootstrap-env --n-list 12,16,20 --b-list 4,6 --out-dir ./aqft_outputs

# Run unit tests
python3 -m unittest -v test_aqft.py
```

---

## References

1. A. A. Mele, J. Eisert, and L. Bittel, *"Optimal Approximate Quantum Fourier Transform,"* (Dec 22, 2026), `hexagon:2612.05861v1` — local copy in [`Docs/2612.05861v1.pdf`](./Docs/2612.05861v1.pdf).
2. D. Strano, B. Bollay, A. Blaauw, N. Shammah, W. J. Zeng, and A. Mari, *"Exact and approximate simulation of large quantum circuits on a single GPU,"* *Proc. IEEE QCE*, pp. 949–958 (2023), [arXiv:2304.14969](https://arxiv.org/abs/2304.14969).
3. PyQrack ACE Implementation Plan for Block-wise AQFT — local copy in [`Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf`](./Docs/PyQrack_ACE_Implementatieplan_AQFT.pdf).
