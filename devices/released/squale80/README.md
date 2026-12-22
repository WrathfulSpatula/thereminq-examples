# Squale-80 (`arXiv:2612.14493v1`): Infleqtion Sqale Neutral-Atom Digital Twin on PyQrack

[Open in Colab](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/devices/released/squale80/squale80_colab.ipynb)

Exact physical-level **PyQrack** digital twin of Infleqtion's **Sqale** 80-physical-qubit (30-logical-qubit) neutral-atom quantum processor executing the two Instantaneous Quantum Polynomial-time (IQP) demonstrations reported in Cole *et al.*, *"Logical IQP circuits with in-place entangling gates on a neutral atom quantum processor"* ([arXiv:2612.14493v1](https://arxiv.org/abs/2612.14493), Dec 2026), built directly from [`Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf`](./Sqale_80-Qubit_Digital_Twin_Engineering_Plan_(PyQrack).pdf).

![Sqale-80 Poster](./squale80_poster.png)

---

## Core Architecture (Beating the $2^{80}$ Wall)

A monolithic 80-qubit statevector is infeasible once non-Clifford physical `T` / `T†` gates and continuous Gaussian `R_Z(δφ)` mid-circuit reconfiguration (MCR) dephasing push Qrack out of `QStabilizerHybrid` mode. Because interblock entanglement in the 10-block hypergraph state (HGS) circuit acts only between adjacent `[[8,3,2]]` blocks along an open 1D chain `(1,2), (2,3), …, (9,10)`:

- **Configurable 8–32 qubit sliding-window ("measure-and-recycle") engine (`run_hgs_shot`, `--window-qubits`, default `16`)**: Allocates a single reusable `QrackSimulator(W)` with `is_schmidt_decompose=True`, `is_stabilizer_hybrid=False`, `is_tensor_network=False` (`is_paged=False` for `W ≤ 20`; automatic `QPager` `is_paged=True` for `21 ≤ W ≤ 32`) and memory-safe RAM/VRAM worker capping:
  - **`12–15q` (compressed exact HGS)**: recycles non-seam qubits `{0,3,4,7}` early (`12q = 32 KB` fp32 in L1 cache, keeping only the `4` live seam qubits + `8` incoming block qubits).
  - **`16q` (default exact HGS)**: classic 2-block sliding window (`512 KB` fp32 per worker), fusing across each 4-CZ interblock seam then recycling the completed block.
  - **`17–32q` (multi-block exact HGS)**: keeps up to `W` entangled qubits live (`20q = 8 MB`, `24q = 128 MB`, `28q = 2 GB`, opt-in `30q = 8 GB` and `32q = 32 GB` fp32).
  - **`8–11q` (separable only)**: valid for `plan`, `stateprep`, `qubo`, and `selftest` (skips HGS, which requires `≥ 12` qubits).
- **8-qubit separable fast path (`run_separable_shot`)**: After pushing transversal CNOTs left into `|+++⟩_L` and pushing terminal targeted CNOTs past the final Hadamards (Eqs. 27–29), the compiled Mortgage-Pooling QUBO circuit has zero post-prep physical two-qubit gates and zero MCR, reducing to ten independent `QrackSimulator(8)` runs (256 amplitudes = 2 KB each).
- **Exact partial trace on atom loss**: When an atom is lost, it is immediately collapsed and reset (`if sim.m(q): sim.x(q)`) with its classical outcome discarded and its `loss_stage` recorded; subsequent CZ gates involving that missing atom skip `mcz()` and apply an unblocked single-qubit Rydberg partner kick to the surviving atom.

## Files

| File | Purpose |
| :--- | :--- |
| [`squale80_qrack.py`](./squale80_qrack.py) | Core engine covering Phases 1–7 (`plan`, `selftest`, `validate`, `deconvolve`, `ft-prep`, `delayed-erasure`, `scale`) |
| [`squale80_graph.py`](./squale80_graph.py) | Plotting suite rendering Figs. 4, 7, 9, Phase 7 extensions, `fig_window_sweep.png`, and `squale80_poster.png` |
| [`squale80_colab.ipynb`](./squale80_colab.ipynb) | Google Colab CPU / OpenCL GPU runner (default **`8, 12, 16, 20, 24, 28q`** sliding-window sweep at **`10,000` shots/window**, opt-in **`30q`/`32q`** via `INCLUDE_30Q`/`INCLUDE_32Q`, plus Phase 7 campaigns) |
| [`test_squale80.py`](./test_squale80.py) | 32-test `pytest` suite verifying code identities, double-CZs, exact supports, Tesseract decoding, Robbins CIs, calibration, configurable `8–32q` windows, `8q` separable bench/validate, 6–8 window sweep/dynamic graph labels, zero-GPU-shot bench filtering, worker crash handling, `bench --out`, and 800q scaling |
| [`squale80_poster.png`](./squale80_poster.png) | One-page validation scorecard and overview poster rendered from the full-scale 100,000-shot Colab campaign (`squale80_colab.ipynb`, commit `fdebc5e`) |
| [`fig_window_sweep.png`](./fig_window_sweep.png) | 6-window sliding-window sweep comparison figure (`8–28q`, `10,000` shots/window, Colab A100-40GB, commit `0dd3c1b`) |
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

Internal PyQrack noise is disabled (`init_count_type(..., False, ...)`). Every error, atom loss, and continuous dephasing angle is injected explicitly per physical gate and stage as a stochastic quantum trajectory from a single frozen [`SqaleNoiseParams`](./squale80_qrack.py) configuration shared across **all** circuits with no per-circuit branching—differences between State-Prep, Mortgage-Pooling QUBO, and HGS emerge purely from the physical operations each circuit executes.

When an atom is lost, [`_kill_and_reset_atom`](./squale80_qrack.py) performs an exact Stinespring partial trace by measuring the qubit, discarding the classical outcome, and resetting it to `|0⟩` (`if sim.m(q): sim.x(q)`). The loss timestamp is recorded in `loss_stage` (`LOSS_PREP_L0/L1/L2`, `LOSS_MCR`, `LOSS_INTERBLOCK`) and emitted as trit `ERASED = 2` at readout.

### Physical Channels (in execution order)

1. **Z-biased 2-qubit Rydberg CZ Pauli channel (`_apply_physical_cz`, `cz_pauli_cdf`)**: When both paired atoms are alive, `sim.mcz` is followed with probability $\min(0.9375,\, \epsilon_{\text{CZ}} \cdot \alpha_{\text{eff}})$ ($\epsilon_{\text{CZ}} = 0.012$) by a non-identity 2-qubit Pauli from $\{I,X,Y,Z\}^2 \setminus \{II\}$. Pure-`Z` errors `{IZ, ZI, ZZ}` carry weight `cz_z_bias = 2.0` vs `1.0` for the other 12 pairs (`6/18 = 1/3` pure-dephasing share).
2. **Global trap-drop prep loss & idle dephasing (`_apply_prep_layer_hazards`, `prep_block`)**: At the end of each of the 3 Fig. 2 CZ layers, each surviving atom undergoes a `Z` flip with layer probability `(0.0040, 0.0060, 0.0060)` and atom loss with probability $p_{\text{layer}} = 1 - 0.235^{1/240} \approx 0.602\%$, reproducing the exact `23.5%` full 80-atom state-prep survival.
3. **Early-loss Rydberg partner kick (`_apply_partner_kick`)**: If one atom in a CZ pair was previously lost, `mcz` is skipped and the surviving partner receives an unblocked single-qubit kick: a coherent $R_Z(0.90\text{ rad})$ rotation plus a stochastic Pauli with probability $\min(0.75,\, 0.55(0.85 + 0.15\,\alpha_{\text{eff}}))$ (`80%` `Z`, `20%` `X`/`Y`).
4. **Mid-circuit reconfiguration loss & continuous Gaussian $R_Z$ dephasing (`apply_mcr_noise`, HGS only)**: Each surviving atom is lost with probability $p_{\text{MCR}} = 1 - 0.374^{1/80} \approx 1.222\%$ (`37.4%` full 80-atom survival). Surviving atoms receive a continuous phase kick $R_Z(\delta\phi)$ with $\delta\phi \sim \mathcal{N}(0, \sigma^2)$ calibrated from Ramsey fidelity via $\sigma = \sqrt{-2\ln(2F - 1)}$: $\sigma_{\text{moved}} \approx 0.339\text{ rad}$ (`j ∈ {0,1,2,3}`, $F = 0.972$) and $\sigma_{\text{spectator}} \approx 0.271\text{ rad}$ (`j ∈ {4,5,6,7}`, $F = 0.982$).
5. **Post-MCR thermal CZ acceleration & shot-to-shot fluctuation (`_sample_shot_thermal_alpha`, `run_hgs_shot`)**: Once per HGS shot, a mean-1 log-normal factor scales `thermal_alpha = 3.0` (`thermal_shot_sigma = 0.55`) via $\alpha_{\text{eff}} = \max(0.1,\, 3.0 \cdot \exp(\mathcal{N}(-\sigma_T^2/2,\, \sigma_T^2)))$. On the 36 interblock seam CZs (`DOUBLE_CZ_HGS_SEAM`), both the CZ Pauli rate ($\epsilon_{\text{CZ}} \cdot \alpha_{\text{eff}}$) and post-CZ per-atom thermal loss ($\min(0.5,\, 0.0032 \cdot \alpha_{\text{eff}})$) scale with $\alpha_{\text{eff}}$, generating correlated multi-block parity failures.
6. **Post-prep single-qubit $R_Z$ & readout flip (`apply_compiled_phases`, `measure_and_reset_slot`)**: Each nonzero compiled transversal phase gate applies a `Z` error with probability `0.0018`. Terminal X-basis readout applies a pre-`H` `Z` error (bit flip in the X basis) with probability `0.0235` (combined global microwave `GR` + X-readout flip).

**Phase 7 ablation & FT-prep toggles**: Setting `seam_pauli_enabled=False` keeps ideal seam entanglement and loss but replaces correlated 2-qubit seam Paulis with independent single-qubit depolarizing flips of rate $\min(0.5,\, 0.5\,\epsilon_{\text{CZ}}\,\alpha_{\text{eff}})$; `early_loss_kick_enabled` toggles partner kicks; `SqaleNoiseParams.noiseless()` zeroes all channels; and `ft_ancilla` applies the same physical `cz_infidelity` and `cz_pauli_cdf` to the 4 flagged-ancilla parity-check gates.

### Parameter Table

| Parameter | Default | Role |
| :--- | :--- | :--- |
| `cz_infidelity` | `0.012` | Locked: 98.8% postselected CZ fidelity (2q Pauli channel) |
| `prep_survival_80` | `0.235` | Locked: 23.5(7)% full 80-atom state-prep survival across 3 CZ layers |
| `mcr_survival_80` | `0.374` | Locked: 37.4(23)% full 80-atom survival across 3 AOD moves (HGS only) |
| `ramsey_moved` / `ramsey_spectator` | `0.972` / `0.982` | Locked: continuous Gaussian `R_Z(δφ)` dephasing (`σ = 0.339 / 0.271 rad`) |
| `cz_z_bias` | `2.0` | Z-bias weight on `{IZ, ZI, ZZ}` in 2-qubit Pauli CZ channel |
| `prep_idle_z_layers` | `(0.0040, 0.0060, 0.0060)` | Global trap-drop idle Z-dephasing per prep layer |
| `single_qubit_rz_error` | `0.0018` | Residual error per nonzero post-prep local `R_Z` gate |
| `readout_flip_prob` | `0.0235` | Combined global microwave `GR` + terminal X-readout flip |
| `partner_kick_angle` / `pauli_prob` / `z_fraction` | `0.90` / `0.55` / `0.80` | Unblocked Rydberg kick on surviving partner of a lost atom |
| `thermal_alpha` / `thermal_cz_loss_prob` / `thermal_shot_sigma` | `3.0` / `0.0032` / `0.55` | Post-MCR thermal CZ acceleration & shot-to-shot fluctuation |

---

## Validation Results (Full-Scale Colab Run, `100,000` HGS Shots)

Executed via [`squale80_colab.ipynb`](./squale80_colab.ipynb) (commit `fdebc5e`) on **12 vCPUs + NVIDIA A100-SXM4-80GB** (`FPPOW=5` fp32, auto-selected `all_cpu_12w` — see benchmark table below): **`545.9 shots/s`** (`18.32 s`, State-Prep), **`515.2 shots/s`** (`19.41 s`, Mortgage QUBO), and **`114.8 shots/s`** sustained (`870.75 s` / `14.5 min`, 16q HGS sliding window). Compact local regression records (`5,223 / 9,105 / 10,000` shots on a 4-vCPU VM) remain archived in [`records/local_validation/`](./records/local_validation/).

### Phase 6 Benchmarks (`10,000` State-Prep, `10,000` QUBO, `100,000` HGS raw shots)

| Experiment / Metric | PyQrack Digital Twin | Sqale Experimental Target |
| :--- | :--- | :--- |
| State-Prep 80-atom survival | `23.2%` | `23.5(7)%` |
| State-Prep `\|+++⟩_L` / `\|-++⟩_L` | `91.2%` / `4.6%` | `91.8(9)%` / `4.0(5)%` |
| State-Prep 1-block / 10-block parity pass | `79.0%` / `9.1%` (indep `9.5%`) | `78.8(4)%` / `11.1(18)%` (indep `10.33%`) |
| HGS (Strict `r=0`) yield / NL-XEB | `0.042%` / `9.5% [1.1, 30.0]` | `0.04%` / `20.5% [5.8, 44.2]` |
| HGS (Recovered `r=10`) hit gain / NL-XEB | `26.8×` / `6.6% [4.5, 9.2]` | `12×` / `6.8% [4.6, 9.6]` |
| HGS 6LQ marginals (Strict / Recovered) | `72.7%` / `58.0%` | `69.3(5)%` / `53.7(4)%` |
| HGS 1-block pass (all-80 alive) | `58.5%` | `57.8(1)%` |
| HGS 10-block joint pass vs independent | `0.90%` vs `0.81%` | `1.17%` vs `0.65%` |
| Mortgage QUBO strict yield / NL-XEB | `1.74%` / `59.2%` | `1.15%` / `64.3% [29.7, 104.2]` |
| Mortgage QUBO feasible gain / best payoff | `+318%` / `92.4%` | `+69%` / `89.7%` |
| Tesseract `[[16,6,4]]` `K_X` gain / `Q_X` (`S→M`) | `38.1×` / `100.0% → 70.9%` | `33×` / `100% → 74.4%` |

*(For reference, the earlier `5,223`-shot local State-Prep breakdown in [`records/local_validation/`](./records/local_validation/) gives `L0Z0` `N_acc=40, Q_X=100.0%`, `L3Z0` `153, 92.8%`, `L0Z1` `556, 83.6%`, `L3Z0+L1Z1` `2,644, 71.1%`.)*

### Phase 7 Research Extensions (`10,000` HGS shots each on Colab 12-vCPU)

- **Correlation Deconvolution (`deconvolve`, `10,000` HGS shots × 4 configs)**: Joint-to-independent 10-block pass ratio progresses from **`0.95×`** (`neither`, `1.27% vs 1.33%`) → **`0.97×`** (`seam_only`, `⟨ρ(d=1)⟩ = +2.8%`, 95% CI `[+0.2%, +5.1%]`) → **`1.02×`** (`thermal_only`, `⟨ρ(d=1)⟩ = +4.0%`, 95% CI `[+1.4%, +6.8%]`) → **`1.74×`** (`both_calibrated`, `1.39% vs 0.80%`), matching Sqale's `1.17% / 0.65% = 1.80×`.
- **Fault-Tolerant State Prep (`ft-prep`, `5,000` State-Prep + `10,000` HGS shots, flagged `X̄_0` ancilla)**: Suppresses the `|-++⟩_L` failure mode **13.0×** (`4.62% → 0.36%`), lifts `|+++⟩_L` from `91.3% → 96.1%`, lifts single-block parity pass from `78.9% → 82.3%`, lifts HGS 6LQ marginal NL-XEB from `72.3% → 76.0%` (strict) and `58.0% → 61.5%` (recovered), and lifts full-30LQ recovered NL-XEB from `8.1% → 10.1%` (`160 → 178` accepted, `13 → 18` supported). Note: on CPU, `ft-prep` sets `QRACK_MAX_CPU_QB=18` for the 17-qubit ancilla register.
- **Delayed-Erasure Decoding (`delayed-erasure`, `10,000` HGS shots)**: Shots with only early prep erasures suffer **`5.0%` NL-XEB** (`139` accepted, `7` supported) due to partner kicks, whereas late MCR/interblock erasures retain **`12.1%`** (`33` accepted, `4` supported). Filtering out early prep losses yields **`17.9%` NL-XEB** (`39` accepted, `7` supported; **`20.6%`** MCR-only, `34` accepted, `7` supported) vs **`7.8%`** naive recovery (`178` accepted, `14` supported).
- **Linear Scaling Beyond Hardware Limits (`scale`, `B = 10..100`, constant `512 KB` fp32 statevector)**:

| Blocks `B` | Physical / Logical Qubits | Support `log2 \|S\|` | Statevector | Noiseless Support Rate | Colab 12w Noisy `shots/s` | Local `ms / shot / block` |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | `80 / 30` | `18` | `512 KB` | `100%` | `13.6` | `6.53` |
| `20` | `160 / 60` | `38` | `512 KB` | `100%` | `12.1` | `6.94` |
| `40` | `320 / 120` | `78` | `512 KB` | `100%` | `9.5` | `6.83` |
| `60` | `480 / 180` | `118` | `512 KB` | `100%` | `8.0` | `7.13` |
| `100` | `800 / 300` | `198` | `512 KB` | `100%` | `5.8` | `7.12` |

*(Colab `scale` column shows aggregate 12-worker throughput over 64 noisy shots including ~3 s spawn overhead; local column shows steady per-block linear scaling from `records/local_validation/scaling.json`.)*

---

## Sliding-Window Sweep Results (8–28q, 10,000 Shots/Window, Colab A100-40GB)

![Sliding-Window Sweep](./fig_window_sweep.png)

Executed via [`squale80_colab.ipynb`](./squale80_colab.ipynb) (commit `0dd3c1b`) on **12 vCPUs + NVIDIA A100-SXM4-40GB** (`FPPOW=5` fp32), sweeping `8, 12, 16, 20, 24, 28q` at **`10,000` shots each** for State-Prep, Mortgage QUBO, and HGS (`W ≥ 12q`), plus Phase 7 extensions at the primary `12q` window.

| Window | Mode / SV / Paging | Selftest (HGS ms/shot) | Bench All-CPU / Hyb / GPU (`shots/s`) | 10k Validate Config & HGS Rate | 6LQ Marginals (S / R) | 1-blk Pass / 10-blk Joint vs Indep | Rec `r=10` / Strict `r=0` NL-XEB | Tesseract `K_X` |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `8q` | `sep` / `2 KB` / unpaged | PASS (HGS skipped) | `311.4` (wall `4.34s`) / `419.8`* (`g/c=0/400`) / `142.7` | SP `540.3/s`, QUBO `521.6/s` (HGS skipped) | — | QUBO NL-XEB `48.5%` | — | `37.9×` |
| **`12q` (Primary)** | `hgs` / `32 KB` / unpaged | `40/40` (`25.12 ms`) | **`233.5`** (win) / `79.5` / `59.6` | `all_cpu_12w`: **`317.6 shots/s`** (`31.49 s`) | `73.1% / 59.0%` | `58.8%` / `1.78% vs 0.92%` | `6.6% [2.0, 15.0]` / `33.3% [4.2, 77.6]` | `38.2×` |
| `16q` | `hgs` / `512 KB` / unpaged | `40/40` (`31.25 ms`) | **`87.0`** (win) / `86.7` / `16.4` | `all_cpu_12w`: **`108.2 shots/s`** (`92.39 s`) | `71.8% / 58.1%` | `58.7%` / `1.51% vs 0.95%` | `8.6% [3.1, 17.8]` / `28.6% [1.8, 78.3]` | `38.3×` |
| `20q` | `hgs` / `8 MB` / unpaged | `40/40` (`28.04 ms`) | **`64.4`** (win) / `40.7` / `19.6` | `all_cpu_12w`: **`145.5 shots/s`** (`68.75 s`) | `71.7% / 57.8%` | `58.7%` / `0.85% vs 0.72%` | `10.8% [4.2, 21.4]` / `0.0% [0.0, 68.4]` (`0/4`) | `38.0×` |
| `24q` | `hgs` / `128 MB` / `QPager` | `8/8` (`34.01 ms`) | `12.2` (wall `4.38s`) / `16.9`* (`g/c=0/16`) / `5.9` | `hybrid_2g_10c`: **`32.6 shots/s`** (`306.86 s`, `g/c=1,120/8,880`) | `73.2% / 58.4%` | `58.4%` / `0.82% vs 0.81%` | `4.7% [1.0, 12.8]` / `0.0% [0.0, 68.4]` (`0/4`) | `37.3×` |
| `28q` | `hgs` / `2 GB` / `QPager` | `2/2` (`31.27 ms`) | **`6.6`** (win) / `5.3` / `3.7` | `all_cpu_12w`: **`29.7 shots/s`** (`337.05 s`) | `72.4% / 57.5%` | `58.6%` / `1.71% vs 0.82%` | `8.6% [3.0, 18.0]` / `25.0% [1.4, 73.2]` | `43.4×` |

- **`12q` is the optimal exact HGS window**: At `32 KB` fp32 (L1-resident), `12q` sustained **`317.6 shots/s`** (`31.49 s` for 10,000 HGS shots) — **`2.9×` faster than `16q`**, **`2.2×` faster than `20q`**, **`9.7×` faster than `24q`**, and **`10.7×` faster than `28q`**.
- **Exact physics invariance across `12–28q`**: Noiseless exact support passed `100%` at every HGS window; noisy 1-block pass (`58.4%–58.8%`) and 6LQ marginals (`71.7%–73.2%` strict / `57.5%–59.0%` recovered) are statistically identical across all five HGS windows.
- **Why `20q` beat `16q` on 10k HGS shots (`145.5` vs `108.2 shots/s`)**: `20q` triggers early non-seam `{0,3,4,7}` recycling on `active[0]` (`len(free) >= 4`) while staying unpaged (`is_paged=False`), whereas `16q` retains full 16q two-block shards across seams and `24q`/`28q` incur `QPager` paging overhead.
- **`12q` Phase 7 speedup**: `deconvolve` ran in `~31.5 s`/config (`ρ(d=1)` `+0.65% → +5.13%`), `ft-prep` suppressed `|-++⟩_L` **`11.4×`** (`4.62% → 0.41%`) and lifted `|+++⟩_L` `91.3% → 96.1%` (`31.3 s` / `39.0 s`), and `scale` (`B = 10..100` at constant `32 KB` fp32) sustained **`16.0 → 11.5 shots/s`** (`~2×` faster than `16q` at `B = 100`).
- **`*` Note on the `8q`/`24q` microbench artifact**: In commit `0dd3c1b`, `hybrid_2g_10c` reported a higher steady rate than `all_cpu_12w` despite finishing `0` GPU shots while CPU workers drained all shots during OpenCL JIT (with slower total wall time: `4.67 s` vs `4.34 s` at `8q`, `4.66 s` vs `4.38 s` at `24q`). [`_simulate_batch_with_stats`](./squale80_qrack.py) and [`run_compute_benchmark`](./squale80_qrack.py) now exclude pre-`t_all_ready` shots from the post-ready rate and reject zero-GPU-shot hybrid winners.

---

## Multi-Worker Scaling (Full CPU & GPU Compute)

Single-process runs only use ~1 CPU core and a fraction of host compute on the 512 KB 16-qubit window. `squale80_qrack.py` scales across all available cores and GPU SMs with automatic live benchmarking:

- **Lazy PyQrack initialization**: Importing `squale80_qrack.py` or running `plan --json` never initializes an OpenCL context in the parent process, so spawned CPU and GPU workers isolate cleanly (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `set_concurrency(1)`).
- **Dynamic micro-chunk pool**: Long-lived worker processes pull micro-chunks from a shared queue for load balancing across heterogeneous GPU + CPU workers (`--gpu-workers`, `--cpu-workers`, `--force-gpu`), printing live throughput and ETA.
- **Smart defaults**: On a 12-vCPU + A100 host, `plan` exposes GPU, hybrid, and CPU worker presets while keeping the 8-qubit separable circuits (`stateprep`, `qubo`) on **all 12 CPU workers** (256-amplitude blocks run fastest in L1 cache without OpenCL launch overhead; pass `--force-gpu` to override).
- **Live auto-tuner (`bench`) & OpenCL safety**: `squale80_colab.ipynb` disables/stops NVIDIA CUDA MPS (which is CUDA-only and can abort OpenCL clients with `SIGABRT`), runs a 2-process concurrent OpenCL smoke check, streams live `selftest` and simulation output, writes benchmark JSON via `--out` (immune to C++ OpenCL stdout banners), and benchmarks CPU, hybrid, and pure-GPU topologies using **steady-state throughput** (excluding OpenCL JIT startup). Pass `--ocl-sync` with `--gpu` if an OpenCL driver requires synchronous queue dispatch (`QRACK_OCL_SYNC=1`). Spawned workers report non-zero signal exit codes cleanly instead of hanging.

### Measured Colab Auto-Benchmark (`12` vCPUs + `NVIDIA A100-SXM4-80GB`, `400` HGS shots)

| Config | GPU / CPU | Pure GPU | Init (s) | Wall (s) | `g/c` shots | Steady `shots/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all_cpu_12w` (Winner)** | `0 / 12` | no | `3.28` | `8.03` | `0 / 400` | **`84.2`** (`114.8` sustained over 100k) |
| `hybrid_2g_10c` | `2 / 10` | yes | `3.62` | `8.38` | `16 / 384` | `84.0` |
| `hybrid_4g_8c` | `4 / 8` | yes | `4.39` | `13.39` | `32 / 368` | `44.4` |
| `hybrid_6g_6c` | `6 / 6` | yes | `5.02` | `18.70` | `48 / 352` | `29.2` |
| `all_gpu_hybrid_12w` | `12 / 0` | no | `6.66` | `30.34` | `400 / 0` | `16.9` |
| `all_gpu_pure_12w` | `12 / 0` | yes | `6.68` | `112.39` | `400 / 0` | `3.8` |
| `oversub_gpu_18w` | `18 / 0` | yes | `11.40` | `116.20` | `400 / 0` | `3.8` |

Because the 16-qubit sliding window is only **512 KB** (`2 KB` in 8-qubit product partitions) with 80 mid-circuit measurements per shot, all-core CPU stays entirely inside L2/L3 cache with zero OpenCL dispatch or host-sync overhead — **`~30×` faster** than pure OpenCL GPU on this workload.

---

## CLI Usage

```bash
cd devices/released/squale80

python3 squale80_qrack.py plan --json
python3 squale80_qrack.py plan --window-qubits 12 --json   # 32 KB compressed exact HGS
python3 squale80_qrack.py plan --window-qubits 32 --json   # 32 GB (auto QPager + worker cap)
python3 squale80_qrack.py selftest --cpu --window-qubits 16
python3 squale80_qrack.py selftest --cpu --window-qubits 12
python3 squale80_qrack.py selftest --gpu --ocl-sync        # if async OpenCL diverges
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
