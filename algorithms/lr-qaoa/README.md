# LR-QAOA Benchmarking on PyQrack & PyQrackIsing (`algorithms/lr-qaoa/`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/lr-qaoa/lr_qaoa_benchmark.ipynb)

Reproducible Jupyter/Colab benchmark suite implementing the Linear Ramp Quantum Approximate Optimization Algorithm (**LR-QAOA**) protocol from **Montanez-Barrera, Michielsen & Bernal Neira, *npj Quantum Information* 12:225 (2026)** (`arXiv:2502.06471`) on **PyQrack** and **PyQrackIsing**, following [`Docs/LR-QAOA_Benchmark_Implementation_Plan.pdf`](./Docs/LR-QAOA_Benchmark_Implementation_Plan.pdf).

> **Architectural Separation Principle**: Gate-level circuit simulation (**PyQrack**: `QrackSimulator` & `QrackAceBackend`) and the continuous/heuristic TFIM Max-Cut solver (**PyQrackIsing**) are strictly separated:
> - `lrqaoa_qrack.py` executes the literal Trotterized LR-QAOA unitary $\prod_{k=0}^{p-1} U_B(\beta_k) U_C(\gamma_k)\,|+\rangle^{\otimes N_q}$ with zero post-processing and never imports `pyqrackising`.
> - `lrqaoa_ising.py` runs `pyqrackising.maxcut_tfim` and `spin_glass_solver` purely as the classical utility bar and reference optimum solver for wide graphs ($N_q \ge 40$) and never imports `pyqrack`.
> - `lrqaoa_io.py` and `launch_lrqaoa_jupyter.sh` never import either native library, keeping the main Jupyter kernel clean so spawned workers initialize `libqrack` and `QRACK_*` environment variables reliably.

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`launch_lrqaoa_jupyter.sh`](./launch_lrqaoa_jupyter.sh) | Pre-launch wrapper exporting `QRACK_OCL_DEFAULT_DEVICE`, `QRACK_MAX_PAGING_QB`, `QRACK_MAX_ALLOC_QB`, `QRACK_MAX_CPU_QB`, and `QRACK_MAX_ALLOC_MB` before Python starts; writes `lrqaoa_env_audit.json` without importing `pyqrack`. |
| [`lrqaoa_io.py`](./lrqaoa_io.py) | Upstream dataset loader (`alejomonbar/LR-QAOA-QPU-Benchmarking`, tolerant unpickler), standardized `networkx.Graph` loaders (`1D`, `NL`/`HE`/`SQ`, `FC`), vectorized WMC evaluator, empirical vs. analytical random $\sigma_r$ baseline, ramp schedule, 31-QPU curve loader, and upstream `.npy` exporter compatible with `scripts/build_site_data.py`. |
| [`lrqaoa_qrack.py`](./lrqaoa_qrack.py) | Lazy-imported PyQrack gate-level engine with v1.x camelCase / v2.x snake_case adapter, RAM/VRAM autoscaler (`plan_resource_profile()`), ACE patch-size safety guard (`plan_ace_geometry()`, `is_error_detection=False`, `use_crossbars=False`), exact `QrackSimulator` & SDRP runner, exact per-edge light-cone engine (isomorphic cone deduplication & outer-boundary pruning), spatially partitioned `QrackAceBackend` runner, and overflow-safe bit-by-bit sampling for $N_q > 64$. |
| [`worker_lrqaoa.py`](./worker_lrqaoa.py) | Isolated worker CLI & memory-gated LPT parallel subprocess pool (`run_sweep()`, `run_sweep_with_stats()`): sets `QRACK_*` and BLAS/OMP thread-pinning env vars prior to `pyqrack` import, emits sentinel-prefixed JSON records, streams atomic coordinator JSONL/Parquet telemetry, and catches OOM/timeouts without losing prior points. |
| [`lrqaoa_ising.py`](./lrqaoa_ising.py) | Strictly separated `PyQrackIsing` classical utility baseline (`maxcut_tfim`, `spin_glass_solver`), bitstring cut reconciliation, FC/1D/NL suite runner, and CPLEX / Quantinuum `H2-1` & `Helios-1` optima cross-audit. |
| [`lrqaoa_viz.py`](./lrqaoa_viz.py) | 4-figure dark-mode ASCII-only diagnostic dashboard (`fig1_1d_nl_depth_scaling.png`, `fig2_fc15_sdrp_calibration.png`, `fig3_fc_width_scaling.png`, `fig4_wall_clock_reality.png`). |
| [`lr_qaoa_benchmark.ipynb`](./lr_qaoa_benchmark.ipynb) | End-to-end 17-cell Google Colab & local Jupyter notebook covering Phases 0-5 (`QUICK_DEMO = True` default for fast CPU verification; set `QUICK_DEMO = False` on Colab L4/A100 GPUs for full sweeps). |
| [`test_lrqaoa.py`](./test_lrqaoa.py) | 13-test pytest suite verifying WMC math, Gate 1/2 parity, light-cones, 64-bit-safe ACE worker execution, `PyQrackIsing` separation, upstream `build_site_data.py` schema validation, launcher, notebook, and plots. |
| [`logged_results/lightcone_ext_a100.jsonl`](./logged_results/lightcone_ext_a100.jsonl) | Logged results of Aryan Blaauw's full light-cone sweep in Cell 7 (Colab A100, commit `5a35fab`), including its 5 timeouts. Cell 7 loads these by default, since a fresh run took about 50 minutes on the A100, and can take over 2 hours on a smaller GPU; un-comment `RUN_LIGHTCONE_EXT_FRESH = True` in that cell to run it. `r_exact` has the 6 digits that were printed, and `r_eff` is derived from it. |
| [`Docs/LR-QAOA_Benchmark_Implementation_Plan.pdf`](./Docs/LR-QAOA_Benchmark_Implementation_Plan.pdf) | Local copy of the implementation blueprint. |

---

## Quickstart

### 1. Google Colab (Recommended for Full Sweeps)

Open [`lr_qaoa_benchmark.ipynb`](./lr_qaoa_benchmark.ipynb) using the badge above, select a GPU runtime (L4 / A100), set `QUICK_DEMO = False` in Cell 0, and run all cells. Cell 0 automatically installs dependencies, clones this repository and `alejomonbar/LR-QAOA-QPU-Benchmarking`, and configures pre-import `QRACK_*` environment variables.

### 2. Local Jupyter

```bash
./algorithms/lr-qaoa/launch_lrqaoa_jupyter.sh --sync-dataset
# Or CPU-only dry-run audit:
./algorithms/lr-qaoa/launch_lrqaoa_jupyter.sh --env-only --cpu --out-json /tmp/lrqaoa_env_audit.json
```

### 3. Isolated Worker CLI

```bash
# Exact 5Q 1D-chain at p=3 (Gate 1 check)
python3 algorithms/lr-qaoa/worker_lrqaoa.py \
  --topology 1D --nq 5 --p 3 --delta 1.0 --backend exact --device -1 \
  --out-jsonl lrqaoa_outputs/telemetry.jsonl --negative-control

# Exact light-cone 156Q Heavy-Hex at p=3 (Gate 2)
python3 algorithms/lr-qaoa/worker_lrqaoa.py \
  --topology NL --nl-key Heron-r2 --p 3 --delta 1.0 --backend lightcone --workers 4 \
  --out-jsonl lrqaoa_outputs/telemetry.jsonl

# Patched QrackAceBackend 100Q 1D-chain at p=20 (overflow-safe >64-bit readout)
python3 algorithms/lr-qaoa/worker_lrqaoa.py \
  --topology 1D --nq 100 --p 20 --delta 1.0 --backend ace --shots 1000 \
  --ace-lrc 4 --ace-lrr 1 --out-jsonl lrqaoa_outputs/telemetry.jsonl
```

### 4. Verification Suite

```bash
pytest -v algorithms/lr-qaoa/test_lrqaoa.py
```

---

## Verified CPU Baseline Results (`pyqrack==2.35.0`, `pyqrackising==9.22.0`)

Verified on Linux x86_64 CPU against the cloned upstream `alejomonbar/LR-QAOA-QPU-Benchmarking` dataset (`13/13` pytest checks passed):

- **Verification Gate 1 (Exact `QrackSimulator` vs. `complex128` NumPy & `qasm_simulator`):**
  - `5Q 1D-Chain`, $\Delta = 1.0$, normalized weights ($w / \max|w|$):
    - $p = 3$: PyQrack `E[r] = 0.827115` == NumPy `0.827115` (vs. 1000-shot `qasm_simulator` `0.817500`); inverted relative sign $(+\gamma, +\beta)$ gives `0.172885`.
    - $p = 10$: PyQrack `E[r] = 0.970737` == NumPy `0.970737` (vs. 1000-shot `qasm_simulator` `0.969333`).
  - `15Q FC`, $\Delta = 0.63$, $p = 3$: passed within tolerance of `qasm_simulator` (`0.836818`).
  - Negative control (uniform random bitstrings): $r_{\mathrm{eff}} \le 0$ confirmed on all runs.
- **Verification Gate 2 (Exact Per-Edge Light-Cone Engine):**
  - Local-vs-global exact parity (`1D-12`, $p = 3$, $\Delta = 1.0$): full `QrackSimulator = 0.83272380`, pruned light-cone `= 0.83272387`, unpruned light-cone `= 0.83272384` (**max diff `6.31e-08`**).
  - `1D-Chain 100Q` ($\Delta = 1.0$, normalized weights): `p=3` (`max_k=8`) `E[r] = 0.782870` (upstream TN: `0.78374–0.79509`), `p=4` (`max_k=10`) `E[r] = 0.830825` (upstream TN: `0.82734–0.83094`), `p=5` (`max_k=12`) `E[r] = 0.857302` (upstream TN: `0.85765–0.86182`).
  - Upstream `NL-problems.npy` Heavy-Hex at $p = 3$, $\Delta = 1.00$ (`max_k = 15`, raw weights):
    - `Eagle-r3` (127Q): `E[r] = 0.772731` (`8.12 s` CPU)
    - `Heron-r1` (133Q): `E[r] = 0.778200` (`8.92 s` CPU)
    - `Heron-r2` (156Q): `E[r] = 0.753928` (`11.08 s` CPU)
    - Mean across the three Heavy-Hex layouts: `0.7683` (Table 2 reference: `0.7668`).
- **64-Bit Shot-Mask Limit & ACE Guard:** Isolated subprocess run on `1D-70Q` at $p = 5$ with `QrackAceBackend` (`is_error_detection=False`, `use_crossbars=False`) completed with zero NaNs, full 70-bit bitstrings (no 64-bit truncation), $r_{\mathrm{shots}} > r_{\mathrm{rand},3\sigma}$, and negative control $r_{\mathrm{eff}} \le 0$.
- **Upstream Schema Validation:** Exported `pyqrack_exact/5_1D.npy` and `pyqrack_ace/100_1D.npy` passed upstream `scripts/build_site_data.py` unchanged with exit code `0`.
- **Note on Full Sweeps:** Heavy sweeps (`156Q HE p=1..5`, `100Q 1D p=1..12`, `FC 35Q-93Q`, full `PyQrackIsing` `quality={2,4,6}`) are configured for Google Colab GPUs via `QUICK_DEMO = False` in [`lr_qaoa_benchmark.ipynb`](./lr_qaoa_benchmark.ipynb).

---

## Verified Colab A100 Benchmark (`908bbe3`)

Executed end-to-end across all 17 cells of [`lr_qaoa_benchmark.ipynb`](./lr_qaoa_benchmark.ipynb) on Google Colab (**NVIDIA A100-SXM4-40GB**, `QUICK_DEMO = True`, Python 3.13, `pyqrack` OpenCL GPU, zero timeouts):

- **Gate 1 (Exact `QrackSimulator` vs. `qasm_simulator`, 1000 shots):**
  - `5Q 1D`: `p=3` `0.827115` (`qasm=0.817500`), `p=5` `0.917410` (`0.918833`), `p=10` `0.970737` (`0.969333`), `p=20` `0.993318` (`0.995333`), `p=50` `0.999717` (`1.000000`).
  - `15Q FC`: `p=3` `0.838188` (`qasm=0.836818`), `p=5` `0.923445` (`0.925032`), `p=10` `0.957160` (`0.955488`).
  - Negative control on `5Q 1D p=3`: `r_eff = -0.0551` (passes `<= 0`).
- **Gate 2 & Noiseless Exact Light-Cone Ceiling:**
  - `1D 100Q`: `p=1` `0.346386`, `p=2` `0.677519`, `p=3` `0.782870` (`2.18 s`), `p=4` `0.830825`, `p=5` `0.857302`.
  - `HE 156Q (Heron-r2)`: `p=1` `0.378319`, `p=2` `0.627292`, `p=3` `0.753928` (`max_k=15`, `uniq=176`, `46.03 s`).
- **Patched `QrackAceBackend` Sweeps (Zero Timeouts, 55 telemetry rows saved):**
  - `1D 100Q`: `p=3` `r=0.6656` (`r_eff=0.3043`, `3.98 s`), `p=5` `r=0.7747` (`r_eff=0.5312`, `4.11 s`), `p=10` `r=0.8083` (`r_eff=0.6011`, `4.32 s`).
  - `NL 156Q (Heron-r2)`: `p=3` `r=0.6610` (`r_eff=0.3050`, `cut_frac=0.483`), `p=5` `r=0.7011` (`r_eff=0.3871`, `cut_frac=0.483`).
  - `FC 15Q` SDRP calibration: `sdrp=0.00` (`p=3: 0.8382`, `p=5: 0.9234`), `sdrp=0.10` (`p=3: 0.8403`, `p=5: 0.9173`), `sdrp=0.30` (`p=3: 0.8381`, `p=5: 0.8308`).
  - `FC 35Q ACE p=3`: `r=0.7920`, `r_eff=0.0182` (vs. `ibm_boston` reference `r_eff=0.004`).
- **`PyQrackIsing` Classical Utility Baseline & Cross-Audit (`quality=2`, CPU path — `pyopencl` not installed in that Colab image):**
  - `FC 56Q` vs. `H2-1`: `spin_glass_solver` **`669.3 / 669.3` (`r=1.0000`, `r_eff=1.0000`)** in **`3.02 ms`** (`~99,305x` est. speedup vs. `H2-1` `r=0.8718`, `r_eff=0.0793`).
  - `FC 93Q` vs. `Helios-1`: `spin_glass_solver` **`1762.7 / 1775.4` (`r=0.9928`, `r_eff=0.9513`)** in **`8.89 ms`** (`~67,484x` est. speedup vs. `Helios-1` `r=0.8747`, `r_eff=0.0486`).
  - `1D 100Q`: `r=0.9800` (`10.47 ms`); `NL 156Q`: `r=0.9518` (`34.03 ms`).
  - *(Note: `FC 15` / `FC 35` timings in `908bbe3` included initial Numba JIT compilation; `run_ising_benchmark_suite` now includes `warmup=True`, and `used_gpu` now checks `pyopencl` availability.)*
- **Upstream Export & Dashboard:** `Data/pyqrack_exact/5_1D.npy` validated by upstream `scripts/build_site_data.py` (`rc=0`, `1 runs on 33 devices, 0 pending`) and all 4 dashboard PNGs rendered.

### Pre-Flight Audit Notes (Before `QUICK_DEMO = False`)

- **Upstream vs. paper discrepancies flagged by loader:**
  1. `quantinuum_helios_1/93_FC.npy` evaluates to `r = 0.8747, r_eff = 0.0486` (paper text/Table 1 reports `0.884 / 0.089`; Fig. 4b plots near `0.05`).
  2. Upstream `ibm_boston/156_HEw1.npy` and `ibm_miami/120_NL.npy` actually ran at **`delta = 0.75`** rather than `1.0`. Cells 6, 7, and 9 now run **both** `delta = 1.0` (Table 2) and `delta = 0.75` (apples-to-apples vs. IBM Heron).
- **`r_eff` split & telemetry hygiene:** `r_eff_exact` and `r_eff_shots` are logged and displayed separately (`FC 15Q` SDRP calibration uses `shots = 1000`); Cell 0 clears `telemetry.jsonl` / `ising_baseline.jsonl` unless `RESUME_RUN = True`, and `io.deduplicate_telemetry_rows()` deduplicates Parquet exports and all 4 plots.
- **`region_grow` Heavy-Hex partitioning:** `partition_graph_for_ace()` now adds `region_grow`, `tile_2d`, and multi-patch boundary 2-opt, reducing `Heron-r2` (`156Q, ps=13`) seam cut fraction to **`0.182`** (well below `0.25`).
- **Hybrid CPU/GPU light-cone router & `p=5` cap:** `run_light_cone_qrack(..., gpu_threshold_qb=20)` routes small cones (`k < 20`, e.g., `p=3` `max_k=15`) to CPU workers and large cones (`k >= 20`, e.g., `p=4` `max_k=23`) to GPU; `plan_resource_profile()` caps exact `Heron-r2` light-cone at `lc_he_max_p = 4` on A100/L4/T4 (`max_k=23`, 64 MiB) to avoid `p=5` (`max_k=35`, 256 GiB).
- **`PyQrackIsing` OpenCL GPU probe:** `_has_opencl_gpu()` enumerates real OpenCL GPU devices via `pyopencl.get_platforms()` so `used_gpu` is never falsely `True`, and Plot 4 splits `PyQrackIsing (GPU)` vs. `PyQrackIsing (CPU)`.

---

## Reference Verification Targets

| Target Milestone | Topology & Width | Depth / Shots | Reference Benchmark Value |
| :--- | :--- | :--- | :--- |
| Gate 2: Exact Light-Cone (HE) | Heavy-Hex NL ($\Delta = 1.0$) | $p = 3$ (exact) | $r = 0.7668$ (Table 2) |
| Gate 2: Exact Light-Cone (SQ) | Square Lattice NL ($\Delta = 1.0$) | $p = 3$ (exact) | $r = 0.6472$ (Table 2) |
| Superconducting 1D-Chain Peak | 1D-Chain, 100Q | $p = 20, M = 1000$ | `ibm_pittsburgh`: $r = 0.870$ (fractional gates) |
| Superconducting NL Peak | Heavy-Hex, 156Q | $p = 25, M = 1000$ | `ibm_boston`: $r = 0.835$ (fractional gates) |
| Trapped-Ion FC Frontier | Fully Connected, 93Q | $p = 3, M = 10$ | `quantinuum_helios_1`: $r = 0.884, r_{\mathrm{eff}} = 0.089$ |
| Superconducting FC Frontier | Fully Connected, 35Q | $p = 3, M = 1000$ | `ibm_boston`: $r_{\mathrm{eff}} = 0.004$ (5,355 2Q gates) |

---

## References

- J. A. Montanez-Barrera, K. Michielsen, and D. E. Bernal Neira, *"Evaluating the performance of quantum processing units at large width and depth,"* *npj Quantum Information* **12**, 225 (2026), [arXiv:2502.06471](https://arxiv.org/abs/2502.06471).
- J. A. Montanez-Barrera and K. Michielsen, *"Towards a universal QAOA protocol: Evidence of a scaling advantage in solving some combinatorial optimization problems,"* [arXiv:2405.09169](https://arxiv.org/abs/2405.09169) (2024).
- Upstream benchmark repository & dataset: [alejomonbar/LR-QAOA-QPU-Benchmarking](https://github.com/alejomonbar/LR-QAOA-QPU-Benchmarking).
