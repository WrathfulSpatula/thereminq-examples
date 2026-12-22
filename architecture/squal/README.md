# `architecture/squal`: Barebone Sqale Neutral-Atom IQP Scaling Harness (80–800+ Qubits)

[Open in Colab](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/architecture/squal/squal_colab.ipynb)

Dependency-minimal, topology-general extraction of the validated Sqale `[[8,3,2]]` neutral-atom IQP simulation engine from [`devices/released/squale80/`](../../devices/released/squale80/) (`arXiv:2612.14493v1`). Designed for controlled scaling studies across `B = 10..100` blocks (`80..800` physical / `30..300` logical qubits), `fp32`/`fp64` precision audits, composable noise ablations, 2D block graphs, and pluggable seam-stitching backends — with **zero plotting dependencies** and **strict lazy PyQrack/OpenCL imports**.

`devices/released/squale80/` remains frozen as the reproducible `arXiv:2612.14493v1` benchmark package. For an interactive Jupyter / Google Colab UI covering all topology, patching, noise, and precision tunables with live dashboards, open [`squal_colab.ipynb`](./squal_colab.ipynb) (backed by the optional [`squal_ui.py`](./squal_ui.py) module).

---

## Package Layout

```text
architecture/squal/
├── README.md                  # Scaling contract, backend matrix, scorecard, CLI
├── __init__.py                # Lazy exports (zero pyqrack/matplotlib/ipywidgets import on load)
├── code_832.py                # Stateless [[8,3,2]] operators, Fig. 2 / FT prep, Appendix C double-CZs, O(B) transfer matrices
├── topology.py                # BlockGraph, SeamEdge, factories (1D chain/ring, 2xN ladder, 2D grid, custom), greedy window sizing
├── noise.py                   # Frozen SqaleNoiseParams + 6 composable ablation profiles + analytical log-survival
├── precision.py               # FPPOW=5/6 dispatch, float64 LogProbAccumulator, NumpyFP64Simulator fallback, precision-diff audit
├── backends/
│   ├── __init__.py            # Registry & width-aware CPU/GPU router (<=20q CPU-pinned, >=24q GPU-eligible)
│   ├── base.py                # BlockEngine / SeamCoupler protocols, ShotBatchResult, lazy simulator/bridge factories
│   ├── separable.py           # 8q (2 KB) L1-cache fast path for zero-seam circuits
│   ├── sliding_window.py      # Elimination-schedule-driven exact W=12..32q engine (12q/16q chains, 24q rings/ladders)
│   └── seam_stitchers.py      # HardCut, MeanFieldLoom, GhostLoom, and QrackBridge (4-qubit active mask {1,2,5,6})
├── decoders.py                # Vectorized [[8,3,2]] decoder + generalized [[16,6,4]] Tesseract (any even B)
├── metrics.py                 # 5 scalable 800q observables + gated legacy NL-XEB
├── runner.py                  # Lazy-init spawn worker pool, OpenCL safety, fixed steady-rate & zero-GPU-shot bench
├── cli.py                     # Barebone JSON-first CLI (ablate, precision-diff, seam-compare, sweep, bench)
├── squal_ui.py                # Optional ipywidgets + matplotlib interactive workbench & dashboard renderers
├── squal_colab.ipynb          # Interactive Jupyter / Google Colab UI notebook
└── tests/                     # 6-module pytest suite (incl. test_ui.py)
```

---

## Topology Routing & Backend Matrix

A greedy elimination ordering (`compute_elimination_schedule` in [`topology.py`](./topology.py)) computes `min_exact_window_blocks` (`W`) and routes execution automatically while enforcing the hardware guard (**keep `≤ 20q` patches pinned to CPU** where L1/L2/L3 cache beat pure OpenCL GPU by `~30×` on A100; unlock GPU workers only at **`≥ 24q`**):

| Min Window `W` | Qubits / Memory (`fp32` / `fp64`) | Topologies | Backend | Device Routing |
| :---: | :---: | :--- | :--- | :--- |
| `W = 1` | `8q` (`2 KB` / `4 KB`) | `separable` (zero seams) | `SeparableBlockBackend` | CPU-pinned |
| `W = 2` | `12q` compressed (`32 KB` / `64 KB`), `16q` (`512 KB` / `1 MB`) | `chain_1d` | `SlidingWindowBackend` | CPU-pinned |
| `W = 3` | `24q` (`128 MB` / `256 MB`, `QPager`) | `ring_1d`, `ladder_2xN` | `SlidingWindowBackend` | GPU/hybrid eligible (`≥ 24q`) |
| `W ≥ 4` | `≥ 32q` (`≥ 32 GB` exact) | `grid_2d` (e.g. `10×10`), dense custom | `hard_cut`, `mean_field_loom`, `ghost_loom`, `qrack_bridge` | CPU-pinned (`≤ 20q` patches) |

### Seam-Stitching Adapters (`backends/seam_stitchers.py`)

All stitchers respect the **4-qubit active HGS seam mask `j ∈ {1, 2, 5, 6}`** (ACE-style elision of idle `{0, 3, 4, 7}`):

- **`hard_cut`**: Drops cross-patch CZs on severed edges; zero-correlation baseline.
- **`mean_field_loom`**: Replaces severed CZs with conditional single-qubit `R_Z(π · P(1))` fed from pre-seam partner marginals.
- **`ghost_loom`**: Allocates 4 reusable boundary ghost qubits per `≤ 16q` patch (`≤ 20q` CPU total) to apply exact seam CZs and track `ghost_drift = |p_ghost − p_partner|`.
- **`qrack_bridge`**:
  - **Mode A** (`B ≤ 20`, edge span `≤ 2`: chains, rings with `wrap=True`, column-major `2×N` ladders): runs the full block graph natively on PyQrack's `QrackBridge` with rank cap `max_bonds=bond_dim`, logging `1 − fidelity_estimate` and `truncations`.
  - **Mode B** (`grid_2d` such as `10×10` = 800 qubits): runs exact `16q` horizontal row strips on CPU and couples vertical cuts across the 4 active seam qubits via a rank-capped 2-patch `QrackBridge(8, max_bonds=bond_dim, patches=2)` bridge, emitting an explicit per-seam discarded Schmidt weight budget.

---

## Noise Ablation Profiles (`noise.py`)

Three physical walls govern naive `B = 100` (`800`-atom) scaling under frozen Sqale-80 telemetry:

1. **Vacuum loss wall**: `0.235^{10} × 0.374^{10} ≈ 2.8 × 10^{-11}` before thermal seam CZ loss.
2. **Parity wall**: `0.578^{100} ≈ 1.9 × 10^{-24}` conditioned per-block `X^{⊗8}` pass survival.
3. **Non-FT prep wall**: `0.918^{100} ≈ 1.9 × 10^{-4}` clean target-state survival from undetectable `|-++⟩_L` faults.

| Profile | Atom Loss (prep / MCR / thermal) | State Prep | Ramsey Dephasing | Purpose at 800 Qubits (`B=100`) |
| :--- | :--- | :--- | :--- | :--- |
| `noiseless` | `0%` | Ideal `\|+++⟩_L` | Off | Support verification & ground truth |
| `full_sqale80` | Frozen `(0.235, 0.374, 0.0032)` | Fig. 2 non-FT | Continuous `R_Z(δφ)` | `arXiv:2612.14493v1` regression anchor |
| `zero_loss` | `0%` (partner kick off) | Fig. 2 non-FT | Continuous `R_Z(δφ)` | Isolates CZ, dephasing, readout & prep walls |
| `zero_loss_ft_prep` | `0%` (partner kick off) | Ideal / flagged FT `\|+++⟩_L` | Continuous `R_Z(δφ)` | Tests removing the `4.0%` `|-++⟩_L` fault |
| `pauli_twirled` | Configurable (`base`) | Configurable | Stochastic `Z`, `p_Z = (1 − e^{-σ²/2})/2` | Tests coherent phase buildup vs incoherent Pauli |
| `importance_survival` | Analytical `float64` `log P(survive)` | Configurable | Continuous `R_Z(δφ)` | Conditions on all-alive with exact survival weight |

---

## Verified Local Scaling Scorecard

Measured on the **4-vCPU Linux VM** (`FPPOW=5` fp32 PyQrack-CPU + `complex128` `NumpyFP64Simulator` fallback for `fppow=6`). Use Google Colab (commands below) for high-shot production sweeps.

### 1. Exact `chain_1d` Ablation Sweep (`12q` compressed window, `40` shots/point)

| `B` (`Phys / Log`) | `full_sqale80` `log10 Y` / `wit` / `ms/s/b` | `zero_loss` `log10 Y` / `wit` | `zero_loss_ft_prep` `log10 Y` / `wit` | `pauli_twirled` `log10 Y` / `wit` | `importance_survival` `log10 Y` / `wit` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| `10` (`80 / 30`) | `-4.09` / `0.638` / `3.94` | `-2.40` / `0.824` | `-1.80` / `0.922` | `-3.42` / `0.693` | `-3.75` / `0.824` |
| `20` (`160 / 60`) | `-6.65` / `0.763` / `3.33` | `-4.44` / `0.779` | `-4.00` / `0.884` | `-7.23` / `0.672` | `-6.87` / `0.784` |
| `40` (`320 / 120`) | `-15.76` / `0.774` / `3.36` | `-9.02` / `0.772` | `-7.84` / `0.866` | `-15.54` / `0.736` | `-14.13` / `0.791` |
| `60` (`480 / 180`) | `-23.18` / `0.731` / `3.17` | `-13.66` / `0.816` | `-11.36` / `0.880` | `-23.71` / `0.713` | `-22.28` / `0.794` |
| **`100` (`800 / 300`)** | **`-38.01` / `0.706` / `3.29`** | **`-21.13` / `0.767`** | **`-19.50` / `0.857`** | **`-37.68` / `0.774`** | **`-35.29` / `0.773`** |

- Constant **`~3.2–4.3 ms/shot/block`** from `80q` to `800q`.
- Removing atom loss lifts `B = 100` clean yield by **`+16.9` orders of magnitude** (`-38.01 → -21.13`); adding FT prep lifts non-CCZ witness from **`0.767 → 0.857`** (`log10 Y = -19.50`).

### 2. Precision Audit (`fp32` vs `fp64`, `chain_1d`, `zero_loss`, `seed=42`)

- **Deterministic 2-block continuous-MCR + seam amplitude audit**: `state_overlap = 0.99999985`, `max_amplitude_phase_drift_rad = 2.15 × 10^{-7} rad`, `max_prob_abs_diff = 2.71 × 10^{-9}`.
- **Log-probability non-underflow (`20` shots/point)**:

| `B` (`Log Q`) | Mean `log P` (`fp64`) | Min `log P` (`fp64`) | `fp32` Underflow Fraction (`< 2^{-126}`) | `fp64` Underflow Count |
| ---: | :---: | :---: | :---: | :---: |
| `10` (`30`) | `-45.72` | `-52.60` | `0.0%` | `0` |
| `40` (`120`) | `-187.03` | `-198.00` | **`100.0%`** | **`0`** |
| `100` (`300`) | `-475.73` | `-503.39` | **`100.0%`** | **`0`** |

*(Note: Qrack's internal measurement RNG is independent of Python's `random.Random`, so finite-sample 64-outcome 6LQ TVD delta requires high shot counts such as `--shots 1000` on Colab.)*

### 3. Seam-Stitcher Calibration (`ladder_2x5` / `80q`, `bond_dim=4`, `2` shots/point)

| Noise | Backend | Exact Support | Non-CCZ Witness | Discarded Weight | Ghost Drift | `ms / shot / block` | Worker RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `noiseless` | `exact_24q` | **`1.0`** | **`1.0`** | `0.000` | — | `687.02` | `128 MB` |
| `noiseless` | `hard_cut` | `0.5` | `1.0` | `4.000` | — | **`4.46`** | `0.5 MB` |
| `noiseless` | `mean_field_loom` | `1.0` | `1.0` | `2.000` | — | `5.53` | `0.5 MB` |
| `noiseless` | `ghost_loom` | — | `1.0` | `0.000` | `0.000` | `6.20` | `8.0 MB` |
| `noiseless` | `qrack_bridge` (`Mode A`) | **`1.0`** | **`1.0`** | `0.962` | — | `33.26` | `0.02 MB` |
| `zero_loss` | `exact_24q` | — | `1.0` | `0.000` | — | `531.35` | `128 MB` |
| `zero_loss` | `hard_cut` | — | `0.5` | `4.000` | — | `4.69` | `0.5 MB` |
| `zero_loss` | `mean_field_loom` | — | `1.0` | `2.000` | — | `5.71` | `0.5 MB` |
| `zero_loss` | `ghost_loom` | — | `0.5` | `0.000` | `0.000` | `7.13` | `8.0 MB` |
| `zero_loss` | `qrack_bridge` (`Mode A`) | `0.0` | `0.333` | `0.960` | — | `35.08` | `0.02 MB` |

### 4. 2D 800-Qubit Stress Test (`grid_2d` `10×10` = `800` physical / `300` logical, `10` shots)

- Backend: `qrack_bridge` (`Mode B`: exact `16q` horizontal strips + `8q` active-seam `QrackBridge(max_bonds=4, patches=2)` vertical cuts), profile `zero_loss_ft_prep`.
- Wall time: **`8.28 s`** (**`1.21 shots/s`**, **`8.28 ms/shot/block`**, **`0.5 MB` peak worker RAM**).
- Observables: `conditioned_per_block_parity_pass = 0.608`, `log10_clean_yield = -21.61`, `non_ccz_witness_mean = 0.806`, `mean_discarded_schmidt_weight = 5.625` (90 vertical seams), `legacy_nlxeb.enabled = False`.

---

## Barebone CLI Contract (Colab / HPC Ready)

```bash
# 1. Exact 1D scaling + noise ablation up to 800 physical / 300 logical qubits
python3 -m architecture.squal.cli ablate \
  --topology chain_1d --blocks 10,20,40,60,100 \
  --profiles full_sqale80,zero_loss,zero_loss_ft_prep,pauli_twirled \
  --fppow 5 --shots 2000 --out records/ablation_800q.json

# 2. fp32 vs fp64 drift and throughput verification
python3 -m architecture.squal.cli precision-diff \
  --topology chain_1d --blocks 10,40,100 --shots 1000 --seed 42 \
  --out records/precision_diff.json

# 3. Seam-stitcher accuracy calibration against exact 24q ring / ladder ground truth
python3 -m architecture.squal.cli seam-compare \
  --topology ladder_2xN --blocks 10 --noise noiseless,zero_loss \
  --backends exact_24q,hard_cut,mean_field_loom,ghost_loom,qrack_bridge \
  --out records/seam_calibration.json

# 4. 2D 800-qubit grid stress test (10x10 blocks = 800 physical / 300 logical qubits)
python3 -m architecture.squal.cli sweep \
  --topology grid_2d --shape 10x10 --backend qrack_bridge --bond-dim 4 \
  --noise zero_loss_ft_prep --shots 500 --out records/grid_10x10_800q.json

# 5. Worker topology benchmark (with zero-GPU-shot candidate filtering)
python3 -m architecture.squal.cli bench \
  --topology chain_1d --blocks 10 --window-qubits 16 --shots 64 --out records/bench.json
```

---

## Theoretical Limits of Discrete Degree-3 IQP & NL-XEB

- **Why NL-XEB is gated (`--legacy-xeb`, disabled for `B > 20` or non-1D graphs)**: Support-membership NL-XEB only tests whether a decoded bitstring falls inside the ideal support `S`, making it blind to distribution collapse inside `S` and classically uncomputable on generic non-1D graphs.
- **Why `float64` log-space accounting is mandatory**: Exact trajectory probabilities drop below `2^{-126}` (`ln p < -87.34`) by `B = 40` (`120` logical qubits) and reach `~10^{-207}` by `B = 100` (`300` logical qubits), causing immediate `fp32` underflow.
- **Exact vs approximate boundary**: Open 1D chains (`W = 2`) scale exactly to arbitrary `B` in constant `32 KB–512 KB` RAM; 1D rings and `2×N` ladders (`W = 3`) scale exactly in `128 MB` (`QPager`). Beyond `W ≥ 4` (2D `R×C` grids with `min(R,C) ≥ 3`), exact statevector memory grows exponentially with the minor axis (`2^{8(min(R,C)+1)}`), requiring seam-stitching adapters with explicit error budgets (`ghost_drift` or discarded Schmidt weight).
- **Running tests**:
  ```bash
  python3 -m pytest architecture/squal/tests/ -v
  python3 -m pytest devices/released/squale80/test_squale80.py -v
  ```
