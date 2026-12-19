# Squale-80 (`arXiv:2612.14493v1`): Infleqtion Sqale Neutral-Atom Digital Twin on PyQrack

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/devices/released/squale80/squale80_colab.ipynb)

Exact physical-level **PyQrack** digital twin of Infleqtion's **Sqale** 80-physical-qubit (30-logical-qubit) neutral-atom quantum processor executing the two Instantaneous Quantum Polynomial-time (IQP) demonstrations reported in Cole *et al.*, *"Logical IQP circuits with in-place entangling gates on a neutral atom quantum processor"* ([arXiv:2612.14493v1](https://arxiv.org/abs/2612.14493), Dec 2026), built directly from [`Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf`](./Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf).

![Sqale-80 Poster](./squale80_poster.png)

---

## Core Architecture (Beating the $2^{80}$ Wall)

A monolithic 80-qubit statevector is infeasible once non-Clifford physical `T` / `T†` gates and continuous Gaussian `R_Z(δφ)` mid-circuit reconfiguration (MCR) dephasing push Qrack out of `QStabilizerHybrid` mode. Because interblock entanglement in the 10-block hypergraph state (HGS) circuit acts only between adjacent `[[8,3,2]]` blocks along an open 1D chain `(1,2), (2,3), …, (9,10)`:

- **16-qubit sliding-window ("measure-and-recycle") engine (`run_hgs_shot`)**: Allocates a single reusable `QrackSimulator(16)` with `is_schmidt_decompose=True`, `is_stabilizer_hybrid=False`, `is_paged=False`, `is_tensor_network=False` at **`FPPOW=5` (fp32 = 512 KB per worker)**. Each block prepares and undergoes MCR inside an 8-qubit product partition (256 amplitudes), fuses to 16 qubits (65,536 amplitudes) only across the 4 interblock physical CZs, measures and resets `Slot A` to `|0⟩^{⊗8}`, and swaps slot pointers.
- **8-qubit separable fast path (`run_separable_shot`)**: After pushing transversal CNOTs left into `|+++⟩_L` and pushing terminal targeted CNOTs past the final Hadamards (Eqs. 27–29), the compiled Mortgage-Pooling QUBO circuit has zero post-prep physical two-qubit gates and zero MCR, reducing to ten independent `QrackSimulator(8)` runs (256 amplitudes = 2 KB each).
- **Exact partial trace on atom loss**: When an atom is lost, it is immediately collapsed and reset (`if sim.m(q): sim.x(q)`) with its classical outcome discarded and its `loss_stage` recorded; subsequent CZ gates involving that missing atom skip `mcz()` and apply an unblocked single-qubit Rydberg partner kick to the surviving atom.

## Files

| File | Purpose |
| :--- | :--- |
| [`squale80_qrack.py`](./squale80_qrack.py) | Core engine covering Phases 1–7 (`plan`, `selftest`, `validate`, `deconvolve`, `ft-prep`, `delayed-erasure`, `scale`) |
| [`squale80_graph.py`](./squale80_graph.py) | Plotting suite rendering Figs. 4, 7, 9, Phase 7 extensions, and `squale80_poster.png` |
| [`squale80_colab.ipynb`](./squale80_colab.ipynb) | Google Colab CPU / OpenCL GPU runner (`10^5–10^6` HGS shots & Phase 7 campaigns) |
| [`test_squale80.py`](./test_squale80.py) | 16-test `pytest` suite verifying code identities, double-CZs, exact supports, Tesseract decoding, Robbins CIs, calibration, and 800q scaling |
| [`squale80_poster.png`](./squale80_poster.png) | One-page validation scorecard and overview poster |
| [`records/local_validation/`](./records/local_validation/) | Compact JSON records and rendered PNG figures from the verified local 4-vCPU validation run |
| [`Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf`](./Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf) | Attached architecture & simulation blueprint |

---

## Exact Circuit & Code Conventions (`arXiv:2612.14493v1`)

Physical qubits `j = 0..7` index cube vertices `(x, y, z)` via `j = 4x + 2y + z`:

- **Stabilizer & Logical Operators**: `S_X = X_0…X_7` (even parity), `X̄_0 = X_0X_1X_2X_3`, `X̄_1 = X_0X_1X_4X_5`, `X̄_2 = X_0X_2X_4X_6`, `Z̄_0 = Z_0Z_4`, `Z̄_1 = Z_0Z_2`, `Z̄_2 = Z_0Z_1`.
- **Intrablock Transversal Gates**: `CZ̄_01 = S_0† S_2 S_4 S_6†`, `CZ̄_02 = S_0† S_1 S_4 S_5†`, `CZ̄_12 = S_0† S_1 S_2 S_3†`, `CCZ̄_012 = T_0 T_1† T_2† T_3 T_4† T_5 T_6 T_7†`.
- **Fig. 2 Non-FT `|+++⟩_L` State Prep (`2×4` array, 10 CZs)**: Native `{H, CZ}` compilation across 3 CZ layers `(1,2),(5,6)`, `(1,0),(2,3),(5,4),(6,7)`, and `(0,4),(1,5),(2,6),(3,7)`. Preserves the undetectable single-`Z` fault mode preparing `|-++⟩_L`.
- **Appendix C Double-CZ Primitives**: Pair `j ∈ {0,1,2,3}` (`CZ̄_{A1,B2}CZ̄_{A2,B1}`), `{0,2,4,6}` (`CZ̄_{A0,B1}CZ̄_{A1,B0}`), `{0,1,4,5}` (`CZ̄_{A0,B2}CZ̄_{A2,B0}`). On the HGS chain, each seam applies the product of `{0,2,4,6}` and `{0,1,4,5}` where `j = 0, 4` cancel, leaving **4 physical CZs per seam on `j ∈ {1,2,5,6}`** (`9 × 4 = 36` interblock CZs total).
- **Compiled Fig. 6 Mortgage-Pooling QUBO Circuit**: 10 independent `[[8,3,2]]` blocks (even blocks carry `CCZ̄` + 2 `CZ̄`s + optional `Z̄`; odd blocks carry only `Z̄`), followed by Eqs. (27)–(29) terminal XORs `b₁' = b₁ ⊕ b₅`, `b₅' = b₅ ⊕ b₃`, `b₂₆' = b₂₆ ⊕ b₂₈`. Exact support is `2^{15}` of `2^{30}` with **90 feasible strings** (`10.40%` ideal mass), exact LP optimum **`110.02`**, Table 2 payoff **`98.73` (`89.7%`)**, and calibrated QUBO penalty scalars (`lam_p = 2.0, lam_c = 0.48`, `s_pool = s_cross = 10000`) reproducing Table 2's energy **`-106.85`** (note: Appendix F omits raw penalty scalars).
- **`[[16,6,4]]` Tesseract Re-Analysis**: Pairs adjacent blocks `(1,2)…(9,10)` into 5 blocks with exact 5×16 `H_X` and 6×16 `L_X` (Appendix B), implementing all four policies obeying `2w_Z + w_L ≤ 3`: `L0Z0`, `L3Z0`, `L0Z1`, and `L3Z0+L1Z1`.

---

## Unified Physical Noise Model (`SqaleNoiseParams`)

A single frozen parameter set is shared across **all** circuits with no per-circuit branching:

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `cz_infidelity` | `0.012` | Locked: 98.8% postselected CZ fidelity (2q Pauli channel) |
| `prep_survival_80` | `0.235` | Locked: 23.5(7)% full 80-atom state-prep survival across 3 CZ layers |
| `mcr_survival_80` | `0.374` | Locked: 37.4(23)% full 80-atom survival across 3 AOD moves (HGS only) |
| `ramsey_moved` / `ramsey_spectator` | `0.972` / `0.982` | Locked: continuous Gaussian `R_Z(δφ)` dephasing (`σ = 0.340 / 0.271 rad`) |
| `cz_z_bias` | `2.0` | Z-bias weight on `{IZ, ZI, ZZ}` in 2-qubit Pauli CZ channel |
| `prep_idle_z_layers` | `(0.0040, 0.0060, 0.0060)` | Global trap-drop idle Z-dephasing per prep layer |
| `single_qubit_rz_error` | `0.0018` | Residual error per nonzero post-prep local `R_Z` gate |
| `readout_flip_prob` | `0.0235` | Combined global microwave `GR` + terminal X-readout flip |
| `partner_kick_angle` / `pauli_prob` / `z_fraction` | `0.90` / `0.55` / `0.80` | Unblocked Rydberg kick on surviving partner of a lost atom |
| `thermal_alpha` / `thermal_cz_loss_prob` / `thermal_shot_sigma` | `3.0` / `0.0032` / `0.55` | Post-MCR thermal CZ acceleration & shot-to-shot fluctuation |

---

## Validation Results (`records/local_validation/`)

Measured on 4-vCPU Linux VM (`pyqrack-cpu`, `FPPOW=5` fp32): **365 shots/s** (State-Prep), **353 shots/s** (Mortgage QUBO), **42 shots/s** (16q HGS sliding window). Run [`squale80_colab.ipynb`](./squale80_colab.ipynb) for `10^5–10^6`-shot HGS statistics to narrow Robbins 95% CIs.

### Phase 6 Benchmarks (`5,223` State-Prep, `9,105` QUBO, `10,000` HGS raw shots)

| Experiment / Metric | PyQrack Digital Twin | Sqale Experimental Target |
| :--- | :--- | :--- |
| State-Prep 80-atom survival | `23.8%` | `23.5(7)%` |
| State-Prep `\|+++⟩_L` / `\|-++⟩_L` | `91.1%` / `4.9%` | `91.8(9)%` / `4.0(5)%` |
| State-Prep 1-block / 10-block parity pass | `79.7%` / `9.0%` (indep `9.8%`) | `78.8(4)%` / `11.1(18)%` (indep `10.33%`) |
| HGS (Strict `r=0`) yield / NL-XEB | `0.050%` / `40.0% [3.0, 89.9]` | `0.04%` / `20.5% [5.8, 44.2]` |
| HGS (Recovered `r=10`) hit gain / NL-XEB | `3.5×` / `4.8% [0.9, 13.6]` | `12×` / `6.8% [4.6, 9.6]` |
| HGS 6LQ marginals (Strict / Recovered) | `72.7%` / `58.5%` | `69.3(5)%` / `53.7(4)%` |
| HGS 1-block pass (all-80 alive) | `58.8%` | `57.8(1)%` |
| HGS 10-block joint pass vs independent | `1.07%` vs `0.90%` | `1.17%` vs `0.65%` |
| Mortgage QUBO strict yield / NL-XEB | `1.97%` / `47.8%` (`66.5%` in support) | `1.15%` / `64.3% [29.7, 104.2]` (`58%`) |
| Mortgage QUBO feasible gain / best payoff | `+150%` (`8→20`) / `101.48` (`92.2%`) | `+69%` / `98.73` (`89.7%`) |
| Tesseract `[[16,6,4]]` `K_X` gain / `Q_X` | `47.0×` (`40→1,879`) / `100.0% → 71.1%` | `33×` / `100% → 74.4%` |

Tesseract per-policy breakdown on the same `5,223` State-Prep shots: `L0Z0` (`N_acc=40, Q_X=100.0%`), `L3Z0` (`153, 92.8%`), `L0Z1` (`556, 83.6%`), `L3Z0+L1Z1` (`2,644, 71.1%`).

### Phase 7 Research Extensions

- **Correlation Deconvolution (`deconvolve`, 2,000 HGS shots × 4 configs)**: Joint-to-independent 10-block pass ratio progresses from **`0.00×`** (`neither`) → **`1.36×`** (`seam_only`) → **`1.76×`** (`thermal_only`, `⟨ρ(d=1)⟩ = +4.6%`) → **`2.17×`** (`both_calibrated`), matching Sqale's `1.17% / 0.65% = 1.80×`.
- **Fault-Tolerant State Prep (`ft-prep`, flagged `X̄_0` ancilla)**: Suppresses the `|-++⟩_L` failure mode **12.8×** (`4.72% → 0.37%`), lifts `|+++⟩_L` from `91.5% → 96.1%`, lifts single-block parity pass from `79.7% → 82.1%`, and lifts HGS 6LQ marginal NL-XEB from `71.1% → 76.0%` (strict) and `57.0% → 61.6%` (recovered). Note: on CPU, `ft-prep` sets `QRACK_MAX_CPU_QB=18` for the 17-qubit ancilla register.
- **Delayed-Erasure Decoding (`delayed-erasure`, stratified on `validation_summary.json`)**: Shots with only early prep erasures suffer `NL-XEB = 1.7%` (`116` accepted, `2` supported) due to partner kicks, whereas late MCR/interblock erasures retain **`12.5%`** (`24` accepted, `3` supported). Filtering out early prep losses yields **`17.2%` NL-XEB** (`29` accepted, `5` supported) vs `4.8%` naive recovery.
- **Linear Scaling Beyond Hardware Limits (`scale`, constant 512 KB fp32 statevector)**:

| Blocks `B` | Physical / Logical Qubits | Support `log2 \|S\|` | Statevector | Noiseless Support Rate | Noisy `ms / shot` | `ms / shot / block` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `80 / 30` | `18` | `512 KB` | `100%` | `65.3` | `6.53` |
| `20` | `160 / 60` | `38` | `512 KB` | `100%` | `138.9` | `6.94` |
| `40` | `320 / 120` | `78` | `512 KB` | `100%` | `273.1` | `6.83` |
| `60` | `480 / 180` | `118` | `512 KB` | `100%` | `427.9` | `7.13` |
| `100` | `800 / 300` | `198` | `512 KB` | `100%` | `711.7` | `7.12` |

---

## Multi-Worker Scaling (Full CPU & GPU Compute)

Single-process OpenCL runs only use ~1 CPU core and ~12% of an A100-class GPU on the 512 KB 16-qubit window. `squale80_qrack.py` now scales automatically across all available cores and GPU SMs:

- **Lazy PyQrack initialization**: Importing `squale80_qrack.py` or running `plan --json` never initializes an OpenCL context in the parent process, so spawned CPU and GPU workers isolate cleanly (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `set_concurrency(1)`).
- **Dynamic micro-chunk pool**: Long-lived worker processes pull micro-chunks from a shared queue for load balancing across heterogeneous GPU + CPU workers (`--gpu-workers`, `--cpu-workers`, `--force-gpu`), printing live throughput and ETA.
- **Smart defaults**: On a 12-vCPU + A100-40GB host, `plan` recommends **12 GPU workers** (or hybrid `6 GPU + 6 CPU`, or oversubscribed `18 GPU`) for 16-qubit HGS while keeping the 8-qubit separable circuits (`stateprep`, `qubo`) on **all 12 CPU workers** (256-amplitude blocks run fastest in L1 cache without OpenCL launch overhead; pass `--force-gpu` to override).
- **Live auto-tuner (`bench`) & OpenCL safety**: `squale80_colab.ipynb` disables/stops NVIDIA CUDA MPS (which is CUDA-only and can abort OpenCL clients with `SIGABRT`), runs a 2-process concurrent OpenCL smoke check, streams live `selftest` and simulation output, and benchmarks `all_cpu`, `hybrid_2g`, `hybrid_4g`, `hybrid`, `all_gpu_hybrid`, `all_gpu_pure`, and `oversub_gpu` using **steady-state throughput** (excluding OpenCL JIT startup). Pass `--ocl-sync` with `--gpu` if an OpenCL driver requires synchronous queue dispatch (`QRACK_OCL_SYNC=1`). Spawned workers report non-zero signal exit codes cleanly instead of hanging.

---

## CLI Usage

```bash
cd devices/released/squale80

python3 squale80_qrack.py plan --json
python3 squale80_qrack.py selftest --cpu
python3 squale80_qrack.py selftest --gpu --ocl-sync   # if async OpenCL diverges
python3 -m pytest test_squale80.py -v

# Auto-tune CPU vs OpenCL GPU vs hybrid worker topology on 16q HGS
python3 squale80_qrack.py bench --gpu --shots 400      # GPU host
python3 squale80_qrack.py bench --cpu --shots 200      # CPU-only host

# Full validation campaign (--workers 0 auto-uses all available compute)
python3 squale80_qrack.py validate --workers 0 \
    --stateprep-shots 5223 --qubo-shots 9105 --hgs-shots 10000 \
    --out-dir records/local_validation

# Explicit heterogeneous hybrid split (e.g., 12-vCPU + A100-40GB Colab)
python3 squale80_qrack.py validate --gpu --gpus 0 --gpu-workers 6 --cpu-workers 6 --force-gpu \
    --stateprep-shots 10000 --qubo-shots 10000 --hgs-shots 100000 \
    --out-dir records/colab_validation

# Phase 7 extensions
python3 squale80_qrack.py deconvolve --workers 0 --shots 2000 --out-dir records/local_validation
python3 squale80_qrack.py ft-prep --workers 0 --stateprep-shots 2000 --hgs-shots 2000 --out-dir records/local_validation
python3 squale80_qrack.py delayed-erasure --workers 0 --shots 6000 --out-dir records/local_validation
python3 squale80_qrack.py scale --workers 0 --blocks 10 20 40 60 100 --out-dir records/local_validation

# Render all figures and poster
python3 squale80_graph.py --in-dir records/local_validation
```
