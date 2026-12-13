# Quantum Echoes (OTOC) Simulator

This directory contains a suite of scripts for simulating and analyzing Out-of-Time-Order Correlators (OTOCs), which are used to study quantum chaos and information scrambling. The name "Quantum Echoes" and the reference to a Google blog post suggest that these simulations are related to the experiments performed on Google's Sycamore processor.

## Key Scripts

### `otoc_statevector_simulation.py`
A simple example script demonstrating how to use the `generate_otoc_samples` function from the `pyqrackising` library.
*   **Parameters**: Uses hardcoded parameters (`J`, `h`, `z`, `theta`, `t`) and `n_qubits=56`.
*   **Method**: Simulates OTOC using a specified Pauli string (`X` on the first qubit, `I` elsewhere) and measures in the Z basis.
*   **Usage**: Run directly with python.

### `otoc_validation_isingonly_cpu.py`
A validation tool for OTOC simulations. It reduces the transverse field Ising model from a $2^n$-dimensional problem to an $(n+1)$-dimensional approximation to check against Trotter error.
*   **Method**: Calculates experiment probabilities using `generate_otoc_samples` and compares marginal probabilities.
*   **Arguments**:
    1.  `n_qubits` (default: 16)
    2.  `depth` (default: 16)
    3.  `cycles` (default: 3)
    4.  `butterfly_fraction` (optional, default: 1/n_qubits)

### `otoc_validation_isingonly_cpu.sh`
A shell script designed to execute the CPU-based OTOC validation. It likely wraps the python script with specific arguments or environment settings.

### `otoc_validation_isingonly_graph.py`
A visualization tool that parses log files (expected in `otoc_sweep_log/`) from OTOC simulations to analyze performance scaling.
*   **Features**:
    *   Parses logs for execution time and probability of the zero state.
    *   Generates a 3D surface plot of execution time vs. qubits and depth using `vedo`.
    *   Handles data cleaning and interpolation for smoother visualization.
    *   Saves the plot as `otoc_sweep_3d_plot.png`.

### `otocs-prediction-512.py`
A predictive analysis tool that estimates simulation times for large qubit counts (up to 10,000) at a fixed depth (default: 512).
*   **Method**: Parses logs matching `q*_d512.log` in `otoc_sweep_log/` and performs linear regression on execution times.
*   **Output**: Prints predicted times for various qubit milestones and saves a trend plot as `qubit_time_prediction_linear_10k_d512.png`.

## Subdirectories

*   **`Docs/`**: Contains documentation and references related to OTOC simulations.
*   **`Prototyping/`**: Contains prototyping code and experimental scripts.

## Usage

To run the basic statevector simulation:
```bash
python3 otoc_statevector_simulation.py
```

To run the validation script with custom parameters (e.g., 20 qubits, depth 10, 5 cycles):
```bash
python3 otoc_validation_isingonly_cpu.py 20 10 5
```

To visualize results (ensure you have log files in `otoc_sweep_log/`):
```bash
python3 otoc_validation_isingonly_graph.py
```

## Overview

The scripts in this directory provide a comprehensive set of tools for simulating, analyzing, and visualizing OTOCs. They are designed to be used with the `pyqrackising` library and can be run on both CPUs and GPUs. The visualizations produced by these scripts provide valuable insights into the behavior of OTOCs in quantum systems.

<img width="7680" height="4167" alt="otoc_sweep_3d_plot (3)" src="https://github.com/user-attachments/assets/f741752b-b39a-487d-9cdf-32ad0e4eff50" />


---

## Trapped-Ion $U(1)$ Charge-Conserving OTOCs (`arXiv:2612.10163v1`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/qecho/u1_otoc_colab.ipynb)

The suite [`u1_otoc_qrack.py`](./u1_otoc_qrack.py), [`u1_otoc_graph.py`](./u1_otoc_graph.py), [`test_u1_otoc_graphs.py`](./test_u1_otoc_graphs.py), and [`u1_otoc_colab.ipynb`](./u1_otoc_colab.ipynb) extends `algorithms/qecho/` to simulate, verify, and benchmark **charge-conserving trapped-ion out-of-time-ordered correlators** from Gharibyan *et al.*, *"Heuristic Quantum Advantage from the Butterfly Effect: OTOCs of Charge-Conserving Circuits on a Trapped-Ion Processor"* ([arXiv:2612.10163v1](https://arxiv.org/html/2612.10163v1), companion OpenQASM 2 dataset [doi:10.5281/zenodo.24906483](https://doi.org/10.5281/zenodo.24906483)).

### Protocol Summary

1. **Ancilla-Free Single-Circuit Echo**: On a $d=5$ edge-colored random regular graph ($N$ qubits, diameter pair $B = X_{q_b}$, $M = Z_{q_m}$), random $R_z$ layers + Haar-random $U(1)$ two-qubit gates $\mathrm{diag}(e^{i\alpha}, e^{i\beta} V, e^{i\gamma})$ conserve total Hamming charge $Q = \sum_{j=0}^{N-1} n_j$:
   $$\mathcal{C}_\psi^{(2k)} = \mathrm{Tr}\!\left[|\psi\rangle\langle\psi|(W Z_M)^{2k}\right] = z_\psi \langle\phi_k|Z_M|\phi_k\rangle, \qquad |\phi_k\rangle = (W Z_M)^{k-1} W |\psi\rangle, \quad W = U^\dagger X_B U.$$
   Excitations are prepared on the $q$ qubits furthest from $q_m$ ($z_\psi = +1$); $\langle Z_{q_m}\rangle$ is read natively as $1 - 2\cdot\mathrm{prob}(q_m)$ following the exact pattern of [`Prototyping/quecho-pyqrack.py`](./Prototyping/quecho-pyqrack.py).
2. **Exact Sector-Wise Haar Closed Forms & Coherent Cancellation**: `exact_u1_otoc_theory()` evaluates Theorem A.2.1 ($\mathbb{E}[\mathcal{C}^{(2)}]$), Theorem A.2.3 ($\mathbb{E}[\mathcal{C}^{(4)}] = g + f z_\psi$), and Proposition B.2.1 ($\mathbb{E}[\mathcal{C}^{(4)}_{\text{diag}}]$ + $\mathbb{E}[\mathcal{C}^{(4)}_{\text{off}}]$) in exact `fractions.Fraction` arithmetic. Above half-filling ($0.6 \le q/N \le 0.8$), the incoherent charge random walk ($\mathbb{E}[\mathcal{C}^{(4)}_{\text{diag}}] \to z_\psi \mu$) and coherent interference ($\mathbb{E}[\mathcal{C}^{(4)}_{\text{off}}] \to \mu^2(1 - z_\psi \mu)$) carry **opposite signs**, nearly cancelling at $N=64, q=50$ ($\mathcal{C}^{(4)}_{\text{diag}} = -0.528$, $\mathcal{C}^{(4)}_{\text{off}} = +0.454 \implies \mathbb{E}[\mathcal{C}^{(4)}] = -0.0735$).
3. **Causal Light-Cone & Trapped-Ion $\{U_3, R_{ZZ}\}$ Synthesis**: Each Haar $U(1)$ gate compiles analytically into at most 3 `rzz` + `u3` gates (`< 1e-11` unitary accuracy), and backward/sandwich causal cone pruning (`build_echo_ops(..., light_cone=True)`) removes cancelling gate pairs identically (`< 1e-5` on FP32 PyQrack).
4. **Experimental Diagnostics & Mitigation**:
   - **$\mathbb{Z}_4$ Phase-Mask Dephasing (`decomp`)**: Conjugating the second echo with $\Phi_{\mathbf{k}} = \bigotimes_j S^{k_j}$ ($k_j \in \mathbb{Z}_4$) isolates $\mathcal{C}^{(4)}_{\text{diag}}$ experimentally without mid-circuit measurement.
   - **Charge Postselection & Tail-Anchored Mitigation (`mitigate`)**: Rejects bitstrings outside $|y| \in \{q-2, q, q+2\}$ and calibrates a 1-parameter additive shift $b$ from exact dilute/nearly-full sectors ($q \le 5, q \ge N-5$).

---

### Comparison with Overlapping Work in `thereminq-examples`

| Existing Repository Work | Relationship & Contrast vs. `arXiv:2612.10163v1` |
| :--- | :--- |
| [`Prototyping/quecho-pyqrack.py`](./Prototyping/quecho-pyqrack.py) | **Direct methodological match**: already implements the Google *Nature* 2025 (`s41586-025-09526-6`) ancilla-free folded echo ($k=1, 2$) and `1 - 2 * sim.prob(qm)` readout without shot noise, on a 4-qubit CNOT toy unitary. `u1_otoc_qrack.py` lifts this exact pattern to $N$-qubit $U(1)$ random regular expanders and `{u3, rzz}` trapped-ion QASMs. |
| [`Prototyping/otocs-pyqrack.py`](./Prototyping/otocs-pyqrack.py), [`otocs-pyqrack2d.py`](./Prototyping/otocs-pyqrack2d.py) | **Symmetry & readout contrast**: evolve 1D/2D NMR double-quantum Hamiltonians $H = \sum (J_{zz} Z Z + J_{dq}(YY - XX))$, where $XX - YY = 2(\sigma^+\sigma^+ + \sigma^-\sigma^-)$ changes excitation count by $\pm 2$ (conserving $\mathbb{Z}_2$ parity rather than $U(1)$ charge $Q$) and evaluate two-branch `out_ket()` overlaps. *Note*: legacy `otocs-pyqrack*.py` hardcodes `sim.r(3, ...)` assuming `PauliZ == 3`, whereas PyQrack's `Pauli` enum defines `PauliZ = 2, PauliY = 3`; `u1_otoc_qrack.py` uses `Pauli.PauliZ` and native `phase_parity`. |
| [`otoc_validation_isingonly_cpu.py`](./otoc_validation_isingonly_cpu.py) | **Symmetry-sector conceptual precursor**: reduces 2D torus TFIM (`pyqrackising`) near $|0\dots 0\rangle$ to an $(n+1)$-dimensional Hamming-weight marginal approximation without Trotter error. TFIM mixes Hamming sectors continuously, whereas $U(1)$ circuits strictly block-diagonalize into $\binom{N}{q}$ sectors even at arbitrary depth. |
| [`Docs/2510.19550v1.pdf`](./Docs/2510.19550v1.pdf) | **Direct application sibling (Ref. [48] of `2612.10163v1`)**: Google Willow 9q/15q NMR molecular-geometry OTOCs use planar SWAP networks + Pauli-path ZNE on superconducting grids; trapped-ion all-to-all shuttling removes SWAP overhead for $U(1)$-conserving spin echoes. |
| [`applications/peaked/`](../../applications/peaked/) | **Direct BlueQubit Quantinuum lineage (Ref. [15] of `2612.10163v1`)**: studies BlueQubit's immediately preceding peaked-circuit advantage paper (`arXiv:2510.25838`) using `QrackSimulator`, `QBDD` (`qpepyqrackqbdd.py`), sparse 36q filtering, and OTOC map heuristics (`otoc_maps_solver_P1`). |
| [`applications/ising/quantinuum/`](../../applications/ising/quantinuum/) | Benchmarks PyQrack `QrackAceBackend` / `SDRP` scans against Quantinuum trapped-ion TFIM runs (`island-run`, `run352`). |
| [`algorithms/rcs/nn_qab/`](../rcs/nn_qab/) & [`algorithms/sdrp/`](../sdrp/) | Explains **why** patch elision works on 2D planar grids ($\text{B-to-B} \ge 2.5$) while failing on $d=5$ trapped-ion expanders ($\text{B-to-B} \to 0$). |
| [`devices/announced/nighthawk-r3/`](../../devices/announced/nighthawk-r3/) (`nighthawk_qrack.py`) & [`devices/released/nighthawk/`](../../devices/released/nighthawk/) | **Nighthawk seam engines & 61q/78q `ibm_phoenix` lattices**: integrates `QrackAceBackend` patches (co-located boundary authority, 2-opt simulated annealing placement, `--no-ace-error-detection` default avoiding cycle-5 NaNs), 1-bond controlled-phase `QrackBridge` (`--bridge-rzz cp1` + `--bridge-order bfs`, cutting `RZZ` bond cost from `2` to `1`), multi-chip `Ghost Loom` (`--engine loom --loom ghost --ghost-hops`), and the `61`-qubit (`b9dd86b`) / `78`-qubit (`33fbdd0`) `ibm_phoenix` + dual-chip `l`-coupler topologies (`arXiv:2609.28657`, `arXiv:2610.29986`). |
| [`devices/virtual/timemachine/`](../../devices/virtual/timemachine/) | Implements Schwinger–Keldysh timefold switchback gate cancellation (`REQ-FLD-02`), directly analogous to `2612.10163v1` Appendix D.1 causal light-cone pruning, on `sg_sim` (with `is_tensor_network=False`). |

---

### Feasibility of Trapped-Ion & Nighthawk $U(1)$ OTOC Simulation in PyQrack

| PyQrack / Hybrid Backend | Regime & Feasibility on Trapped-Ion $d=5$ RRG & Nighthawk 2D $U(1)$ OTOCs | Key Technical Bottleneck / Strength |
| :--- | :--- | :--- |
| **`QrackSimulator` OpenCL GPU / `QPager`** | **Exact & fast up to $N \le 30$ (single GPU) and $N \le 34$ (`QPager` / multi-GPU, matching Table 1)** | Dense FP32 storage costs $2^{N+3}$ bytes ($2\text{ GiB}$ at $N=28$, $8\text{ GiB}$ at $N=30$, $128\text{ GiB}$ at $N=34$). Ancilla-free `1 - 2*sim.prob(qm)` avoids full-ket host transfers; PyQrack's `QUnit` shards power-of-two subsystems ($2^n$) rather than $\binom{n}{q}$ charge blocks, so connected $N=64$ expanders overflow dense $2^{64}$ even when $q=2$. |
| **`QBDD` (`is_binary_decision_tree=True`)** | **Exact at small $N$ and structured dilute regimes ($t$ shallow or low weight)** | At $N=10, t=6$, reproduces exact SV to $< 4\times 10^{-5}$, already exhibiting a $\sim 10\times$ runtime peak at half-filling ($q=5$, `1.49 s` vs `0.15 s` at $q=0$). Continuous Haar phases spoil BDD value-sharing as $D_q$ grows at $N \ge 20\text{--}64$. |
| **`QStabilizerHybrid`** | **Infeasible at $t=14$** | The Helios `N64_t14_seed11685` circuit compiles to `3,421` continuous `u3` + `1,683` non-Clifford `rzz` gates; near-Clifford branching grows exponentially with magic-angle count. |
| **`SDRP` / `QrackAceBackend` / `QrackBridge`** | **Truncates coherences above half-filling on expanders; excels across 2D Nighthawk seams with 1-bond CP** | A $d=5$ random regular expander has $\Theta(N)$ cut edges ($\text{B-to-B} \to 0$) and tree bond dimension $\chi_{\min} \approx 1.4 \times 10^6 \approx 2^{20.4}$ at $N=64, t=14, q=50$ (Appendix H). On planar/dual-chip Nighthawk topologies (`grid2d`, `nighthawk_dual`, `nighthawk61`), `QrackAceBackend` (`--ace-layout anneal`, `--no-ace-error-detection`) lowers cut load $x$ (`21 -> 18` at $N=12$), while `QrackBridge` (`--bridge-rzz cp1 --bridge-order bfs`) reduces peak seam bonds (`4 -> 3`) and cuts MAE to `0.0294` across `nighthawk_dual`. |
| **`Ghost Loom` (`--engine loom --loom ghost`)** | **Scalable multi-chip halo expansion on `nighthawk_dual` & `61q/78q` lattices** | Expands $l$-coupler boundary gates across `ghost_hops` local neighbor hops within `--ghost-max-width`: on `nighthawk_dual` ($N=12, t=8$), MAE drops from `0.8482` (`cut`) $\to$ `0.4913` (`mean`) $\to$ `0.0620` (`hops=1`) $\to$ **`0.0179`** (`hops=2`, **$47.3\times$** lower than hard cut). On 6-tile `nighthawk61` ($N=61, t=12$), `ghost` (`w <= 14`) restores cross-seam butterfly transport where hard `cut` (`w <= 11`) locks at `+1.0`. |
| **`sector` (`U(1)` Sparse Vectorized Solver + Gauge Recovery)** | **Exact at any $N \le 64$ in calibration tails ($q \le 3\text{--}6, q \ge N-5$ locally; broader on Colab High-RAM)** | Recovers wire gauge frames $P_w \in U(2)$ across `{u3, rzz}` blocks (handling both $\Delta Q = 0$ and the $\le 2$ $\Delta Q = \pm 1$ butterfly insertions), keeping only sorted active `uint64` bitmasks of dimension $\le \binom{N}{q \pm 2}$. |

---

### CLI Usage & Verified Results

```bash
# 1. Run 12-check deterministic self-test (~11 s CPU)
python3 algorithms/qecho/u1_otoc_qrack.py selftest

# 2. Validate against BlueQubit's Zenodo OpenQASM 2 dataset (10.5281/zenodo.24906483)
python3 algorithms/qecho/u1_otoc_qrack.py zenodo --zip /tmp/bq_u1_otoc_circuits.zip --download

# 3. Run multi-engine PyQrack feasibility campaign + render all 8 PNG figures & summary CSV
python3 algorithms/qecho/u1_otoc_qrack.py feasibility --out algorithms/qecho/data/u1_otoc_benchmark.jsonl
python3 algorithms/qecho/u1_otoc_graph.py --in algorithms/qecho/data/u1_otoc_benchmark.jsonl --out algorithms/qecho/u1_otoc_trapped_ion_summary.png --save algorithms/qecho/plots --figs all --csv algorithms/qecho/data/u1_otoc_summary.csv

# 4. Run individual scans / Z_4 phase-mask / Helios mitigation demos (add --gpu on OpenCL hosts)
#    All four subcommands accept `--out <file>.jsonl` or raw stdout can be captured as `.log` and passed to `u1_otoc_graph.py --in`.
python3 algorithms/qecho/u1_otoc_qrack.py theory --qubits 64 --step 8 --out algorithms/qecho/data/theory_n64.jsonl
python3 algorithms/qecho/u1_otoc_qrack.py run --qubits 12 --depth 8 --engine qrack --charges 0 2 6 9 11 --out algorithms/qecho/data/run_n12.jsonl
python3 algorithms/qecho/u1_otoc_qrack.py decomp --qubits 10 --depth 8 --q 8 --masks 16 --out algorithms/qecho/data/decomp_n10.jsonl
python3 algorithms/qecho/u1_otoc_qrack.py mitigate --qubits 10 --depth 8 --shots 600 --out algorithms/qecho/data/mitigate_n10.jsonl

# 5. Nighthawk topologies (grid2d, nighthawk61, nighthawk78, nighthawk_dual) & seam engines (ace, bridge, loom)
python3 algorithms/qecho/u1_otoc_qrack.py run --topology nighthawk_dual --qubits 12 --depth 8 --l-couplers 4 --engine bridge --bonds 2 --bridge-rzz cp1 --bridge-order bfs --charges 0 3 6 9 11
python3 algorithms/qecho/u1_otoc_qrack.py run --topology nighthawk_dual --qubits 12 --depth 8 --l-couplers 4 --engine loom --loom ghost --loom-chips 2 --ghost-hops 2 --charges 0 3 6 9 11
python3 algorithms/qecho/u1_otoc_qrack.py run --topology nighthawk61 --qubits 61 --depth 12 --otoc-dist 4 --engine loom --loom ghost --loom-chips 6 --ghost-hops 1 --ghost-max-width 14 --charges 0 1 2 30 58 59 60
python3 algorithms/qecho/u1_otoc_qrack.py run --topology nighthawk61 --qubits 61 --depth 12 --otoc-dist 4 --engine ace --ace-layout anneal --ace-max-width 12 --charges 0 1 2 58 59 60

# 6. Zero-allocation resource/layout planning (VRAM, GTT, host RAM, --png map) and incremental --resume / RSS guard
python3 algorithms/qecho/u1_otoc_qrack.py plan --engine loom --topology nighthawk61 --otoc-dist 4 --loom-chips 6 --ghost-hops 1 --ghost-max-width 19 --vram-gb 15 --png nh61_plan.png
python3 algorithms/qecho/u1_otoc_qrack.py plan --engine sector --qubits 64 --charges 0 1 2 3 4 5 60 61 62 63 --host-gb 40 --json
python3 algorithms/qecho/u1_otoc_qrack.py run --engine sector --qubits 64 --depth 14 --charges 0 1 2 3 --max-rss-gb 42 --resume --out zenodo_tail.jsonl

# 7. Run standalone graph self-test and automated unittest suite (JSONL, stdout logs, & PNG integrity)
python3 algorithms/qecho/u1_otoc_graph.py --selftest
python3 -m unittest discover -s algorithms/qecho -p "test_*.py" -v
```

*   **Cloud Compute ([`u1_otoc_colab.ipynb`](./u1_otoc_colab.ipynb))**: Dynamically probes system RAM (with Linux cgroup v2/v1 limits), CPU cores, OpenCL GPUs (VRAM, max alloc, PCI bus deduplication, live free VRAM), and `PyQrack` amplitude precision (`Qrack.fppow`), then dimensions `qrack_rrg`, `zenodo`, and Nighthawk (`ace`, `bridge`, `loom` tile scaling) workloads via `u1_otoc_qrack.py plan --json`, renders visual plan maps, traces live GPU/host memory (`bench_otoc`), and benchmarks tile-count scaling across Google Colab CPU, High-RAM, T4, L4, A100, and multi-GPU runtimes.
*   **Zenodo `N34_seed11685` & `N64_t14_seed11685` Verification (`sector` vs. official dataset)**:
    *   Matches `values.csv` `smallk-dense-cpu-c128` (`complex128`) entries (`C4 t=10, q=33`: `0.60512167`, `abs_err = 1.59e-9`; `C4 t=12, q=33`: `-0.26120220`, `abs_err = 1.55e-9`) and `C2_t10` (`5.58e-10..1.61e-8`). (`cloud-gpu-sv` `C4` rows reflect ~`1.1e-4` single-precision attenuation).
    *   Evaluates the exact 64-qubit Helios calibration circuit (`N64_t14_seed11685/body.qasm`, 3,421 `u3` + 1,683 `rzz` gates) on CPU: `q=0 -> 0.986600` (`1,654` states, `0.05s`), `q=1 -> 0.977436` (`37,530` states, `0.24s`), `q=2 -> 0.959310` (`597,034` states, `5.13s`), `q=62 -> 0.233979` (`580,494` states, `4.49s`), `q=63 -> -0.148514` (`30,914` states, `0.23s`) — confirming hole-sector dynamics at $t=14$ have not yet reached the Theorem A.2.3 plateau (`+0.6709`, `+0.7724`), necessitating exact tail calibration.
*   **PyQrack Multi-Engine Accuracy & Topology Benchmark (`N = 10, t = 6`, $q = 0 \dots 9$, vs. exact FP32 `QrackSimulator` in [`data/u1_otoc_benchmark.jsonl`](./data/u1_otoc_benchmark.jsonl))**:

    | Topology | Backend | Mean $\|\Delta\mathcal{C}^{(4)}\|$ | Max $\|\Delta\mathcal{C}^{(4)}\|$ | Mean / Max Time (s) | Physical / Algorithmic Finding |
    | :--- | :--- | ---: | ---: | ---: | :--- |
    | `d=5 RRG` | `sector` (`U(1)` sparse) | `1.32e-05` | `2.05e-05` | `0.0112` / `0.0177` | Exact FP64 charge-sector solver matching FP32 `QrackSimulator` to single-precision floor |
    | `d=5 RRG` | `QBDD` | `1.72e-05` | `4.58e-05` | `0.9130` / `1.5680` | Exact to FP32 floor; displays a $\sim 10\times$ half-filling BDD phase dome (`1.568 s` at $q=5$ vs. `0.15 s` at $q=0$) |
    | `d=5 RRG` | `SDRP` (`0.05` / `0.15`) | `1.86e-07` / `4.97e-07` | `4.17e-07` / `1.07e-06` | `0.0318` / `0.0367` | Monolithic `QrackSimulator` without patch cuts preserves full coherences |
    | `d=5 RRG` | `QrackBridge` (`b=1 / 2 / 3`) | `0.509` / `0.201` / `0.197` | `1.231` / `0.542` / `0.516` | `0.0598`–`0.1478` / `0.1878` | Cutting $\Theta(N)$ expander edges ($\text{B-to-B} \to 0$) truncates coherent off-diagonal paths |
    | `1D ring` | `QrackBridge` (`b=3`) | `0.0678` | `0.1837` | `0.0614` / `0.0924` | $2.9\times$ lower truncation error on a local 1D ring vs. a $d=5$ expander at identical bond rank |

*   **Width Scaling (`t = 5, N = 6..14`) & Causal Light-Cone Pruning (`Appendix D.1`, $k = 2$)**:
    *   Measured wall-clock scaling at $t=5$ grows from `6.5 ms` ($N=6, q=1$) to `353.2 ms` ($N=14, q=1$) and `305.6 ms` ($N=14, q=10$) on dense `QrackSimulator`; `QBDD` rises from `36.7 ms` ($N=6$) to `731.0 ms` ($N=14, q=1$) and `698.0 ms` ($N=12, q=9$); sparse `sector` runs in `4.0 ms` ($N=6$) to `9.2 ms` ($N=14, q=1$) and `13.0 ms` ($N=14, q=10$).
    *   Backward/sandwich light-cone pruning (`build_echo_ops(..., light_cone=True)`) reduces compiled 3-$R_{ZZ}$ gate count at $N=64, t=14$ from `5,376` (`1,792` two-qubit $U(1)$ gates) to `3,168` (`1,056` two-qubit $U(1)$ gates, `58.9%` retained / `41.1%` pruned), and at $N=34, t=14$ from `2,856` to `1,920` (`67.2%` retained), agreeing to `< 1e-5` with unpruned `QrackSimulator` circuits.
*   **$\mathbb{Z}_4$ Phase-Mask Coherence Separation & Helios Tail Mitigation (`N = 10, t = 8`)**:
    *   Across $q = 0 \dots 9$ ($M = 24$ random $\mathbb{Z}_4$ masks), Monte Carlo dephasing isolates exact Eq. (160) $\mathcal{C}^{(4)}_{\text{diag}}$ with $\text{MAE} = 0.0157$; at $q = 8$, $|\hat{\mathcal{C}}_{\text{diag}} - \mathcal{C}_{\text{diag}}|$ converges from `0.0551` ($M=2$, $\text{SE}=0.0738$) to `1.82e-4` ($M=64$, $\text{SE}=0.0103$).
    *   Under $6\%$ readout/charge leakage (`400` shots/sector), charge postselection ($|y| \in \{q-2, q, q+2\}$, `65.3%–79.3%` survival) reduces $\text{MAE}$ vs. exact `QrackSimulator` $\mathcal{C}^{(4)}$ from `0.1606` (unpostselected) to `0.0955`, and leave-one-out tail calibration ($b = +0.0840$ from $q \in \{0, 1, 8, 9\}$) lowers $\text{MAE}$ to **`0.0498`** (**$3.2\times$** error reduction).
*   **Nighthawk Seam Decomposition (`nighthawk_dual` $N = 12, t = 8$ & `ibm_phoenix` `nighthawk61` $N = 61, t = 12$)**:
    *   *Dual-Chip $l$-Coupler Benchmark (`N = 12, t = 8`, $q = 0 \dots 11$, `4` couplers vs. exact `QrackSimulator`)*: hard `loom_cut` yields `MAE = 0.8482` (`max = 1.3494`, `20.1 ms`), `loom_mean` improves to `0.4913` (`max = 1.0709`, `22.6 ms`), `loom_ghost_h1` drops to `0.0620` (`w = 8`, `37.5 ms`), and **`loom_ghost_h2` achieves `MAE = 0.0179`** (`max = 0.0484`, `w = 10`, `72.0 ms`, **$47.3\times$** lower MAE than cut). On `QrackBridge` (`b = 2`), `--bridge-rzz cp1` + `--bridge-order bfs` lowers peak bond count (`4 -> 3`) and mean runtime (`60.2 -> 48.6 ms`) with `MAE = 0.0294`; on `QrackAceBackend` (`w = 8`), 2-opt simulated annealing lowers cut load $x$ (`21.00 -> 18.00`) and max error (`0.9104 -> 0.5935`, `MAE = 0.2716 / 0.3033`).
    *   *61-Qubit `ibm_phoenix` (`nighthawk61`, `b9dd86b` `8x8` minus `[17, 55, 62]`, `t = 12`, $q_m = 18$, $q_b = 41$, `otoc_dist = 4`, `graph_diameter = 14`)*: exact sparse `sector` evaluates `6` tail points (`w = 61`, `3.61 s` mean, `q=58: -0.1210, q=59: 0.2602, q=60: 0.4097`). Across 6 Loom tiles (`w <= 14`), `loom_cut` locks at `+1.0000` (`tail MAE = 0.4234`) by severing inter-chip $B \leftrightarrow M$ seams, whereas `loom_mean` (`w = 11`, `tail MAE = 0.1279`) and `Ghost Loom hops=1` (`w = 14`, `drift = 0.0510`, `tail MAE = 0.1869`, capturing non-monotonic negative inversion `q=58: -0.5550`) recover cross-seam scrambling without simulating 61 qubits; dense-cut `ace_patches` (`w = 10`, `x = 33.93`) damps to `~0` (`tail MAE = 0.6451`).
*   **Automated Verification Suite**: `u1_otoc_qrack.py selftest` passes **`12/12`** checks (`~11 s`), `u1_otoc_graph.py --selftest` passes, and [`test_u1_otoc_graphs.py`](./test_u1_otoc_graphs.py) passes **`7/7`** `unittest` checks (validating JSONL outputs, Nighthawk `ace`/`bridge`/`loom`/`sector` CLI stdout `.log` parsing consistency to `< 1e-4`, `plan` JSON/`--png` + `--resume` checks, 8 synthetic Colab hardware scaling profiles, `317`-row CSV schema, and resolution/entropy/non-white pixel checks across all **8** repository PNGs).

![Trapped-Ion U(1) OTOC Summary on PyQrack](./u1_otoc_trapped_ion_summary.png)

#### Generated Output Figures & Data (`plots/` & `data/`)

| Artifact | Description |
| :--- | :--- |
| [`u1_otoc_trapped_ion_summary.png`](./u1_otoc_trapped_ion_summary.png) | 4-panel executive summary: $N=64$ cancellation band, $N=10$ depth plateau convergence, multi-engine accuracy vs. `QrackSimulator`, and $\mathbb{Z}_4$/Helios tail mitigation |
| [`plots/01_u1_theory_sector_decomposition.png`](./plots/01_u1_theory_sector_decomposition.png) | Exact Theorem A.2.1/A.2.3/Prop B.2.1 curves, $N\to\infty$ Eq. (168) limit, and sector weights $(w_q, w_{q+2}, w_{q-2})$ vs. Hilbert dimension $\binom{N}{q}$ |
| [`plots/02_zenodo_n34_n64_validation.png`](./plots/02_zenodo_n34_n64_validation.png) | BlueQubit Zenodo `N=34` multi-depth sweep (`values.csv`), `u1_otoc_qrack` OpenQASM 2 gauge-recovery error (`<= 1.6e-9` vs. FP64), and `N=64, t=14` active states |
| [`plots/03_pyqrack_3d_otoc_landscape.png`](./plots/03_pyqrack_3d_otoc_landscape.png) | Full-statevector PyQrack 3D $\mathcal{C}^{(4)}(q,t)$ scrambling surface and 2D contour sign-inversion valley ($N=10, d=5$ RRG) |
| [`plots/04_pyqrack_engine_feasibility_scaling.png`](./plots/04_pyqrack_engine_feasibility_scaling.png) | Backend error across `sector`, `QBDD`, `SDRP`, and `QrackBridge`, `QBDD` half-filling phase dome, and measured width runtime + FP32 VRAM ceiling |
| [`plots/05_z4_coherence_and_helios_mitigation.png`](./plots/05_z4_coherence_and_helios_mitigation.png) | $\mathbb{Z}_4$ random phase-mask Monte Carlo separation (with $1/\sqrt{M}$ inset) and Helios postselection + leave-one-out tail shift recovery |
| [`plots/06_trapped_ion_rrg_and_lightcone.png`](./plots/06_trapped_ion_rrg_and_lightcone.png) | Edge-colored $d=5$ trapped-ion RRG expander diagram and Appendix D.1 causal light-cone $R_{ZZ}$ gate pruning across $N=10..64$ |
| [`plots/07_nighthawk_patches_bridge_ghost_loom.png`](./plots/07_nighthawk_patches_bridge_ghost_loom.png) | Dual-chip $l$-coupler seam errors across `ACE`, 1-bond CP `QrackBridge`, and `Ghost Loom` (`N=12, t=8`), plus the 61q `ibm_phoenix` 6-tile lattice map & `t=12` OTOC sweep |
| [`data/u1_otoc_summary.csv`](./data/u1_otoc_summary.csv) | Tabular metrics CSV (`317` rows) exported by [`u1_otoc_graph.py`](./u1_otoc_graph.py) across all benchmark sections |

![01 — Exact U(1) Theory & Sector Decomposition](./plots/01_u1_theory_sector_decomposition.png)
![02 — Zenodo N34/N64 OpenQASM 2 Validation](./plots/02_zenodo_n34_n64_validation.png)
![03 — PyQrack 3D OTOC Scrambling Landscape](./plots/03_pyqrack_3d_otoc_landscape.png)
![04 — PyQrack Backend Accuracy, QBDD Dome & Width Scaling](./plots/04_pyqrack_engine_feasibility_scaling.png)
![05 — Z4 Coherence Separation & Helios Tail Mitigation](./plots/05_z4_coherence_and_helios_mitigation.png)
![06 — d=5 RRG Connectivity & Causal Light-Cone RZZ Pruning](./plots/06_trapped_ion_rrg_and_lightcone.png)
![07 — IBM Nighthawk Seam Decomposition: ACE Patches, 1-Bond QrackBridge & Ghost Loom](./plots/07_nighthawk_patches_bridge_ghost_loom.png)

## Core Quantum Mechanical Concepts & ArXiv References

* [1503.01409] A bound on chaos (https://arxiv.org/abs/1503.01409)
* [1608.02765] Measuring Out-of-Time-Order Correlators on a Quantum Computer (https://arxiv.org/abs/1608.02765)
* [1903.01451] Scrambling and quantum teleportation (https://arxiv.org/abs/1903.01451)
* [2506.10191] Google Quantum AI, *Observation of constructive interference at the edge of quantum ergodicity*, Nature **646** (8086), 825–830 (2025) (https://www.nature.com/articles/s41586-025-09526-6)
* [2510.19550] Quantum computation of molecular geometry via many-body nuclear spin echoes (https://arxiv.org/abs/2510.19550)
* [2510.25838] Heuristic quantum advantage with peaked circuits (https://arxiv.org/abs/2510.25838)
* [2609.28657] T. Sedrakyan *et al.*, *Quantum computational advantage in random-circuit sampling on IBM superconducting quantum computers* (2026) (https://arxiv.org/abs/2609.28657)
* [2610.29986] N. M. Sundaresan *et al.*, *Meter-scale quantum interconnects between large quantum processors* (2026) (https://arxiv.org/abs/2610.29986)
* [2612.10163] H. Gharibyan, S. Hariprakash, N. E. Sherman, C.-J. Lin, H. Karapetyan, M. Z. Mullath, L. Broers, S. Yunoki, and H. Tepanyan, *Heuristic Quantum Advantage from the Butterfly Effect: OTOCs of Charge-Conserving Circuits on a Trapped-Ion Processor* (2026) (https://arxiv.org/abs/2612.10163)
