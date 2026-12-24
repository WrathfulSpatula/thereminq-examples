"""Core I/O, weighted Max-Cut evaluation, random-sampling baselines, and upstream export.

Pure NumPy / SciPy / NetworkX module: NEVER imports ``pyqrack`` or ``pyqrackising``
so the main Jupyter kernel remains free of heavy native library state.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import pickle
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np

DEFAULT_UPSTREAM_REPO = "https://github.com/alejomonbar/LR-QAOA-QPU-Benchmarking.git"
MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = MODULE_DIR / "upstream_data" / "LR-QAOA-QPU-Benchmarking"

NL_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "eagle-r3": ("Eagle-r3", "eagle-r3", "127Q_HE", "ibm_brisbane"),
    "127q_he": ("Eagle-r3", "127Q_HE"),
    "127_he": ("Eagle-r3",),
    "heron-r1": ("Heron-r1", "heron-r1", "133Q_HE", "ibm_torino"),
    "133q_he": ("Heron-r1", "133Q_HE"),
    "133_he": ("Heron-r1",),
    "heron-r2": ("Heron-r2", "heron-r2", "156Q_HE", "ibm_boston", "ibm_fez", "ibm_pittsburgh"),
    "156q_he": ("Heron-r2", "156Q_HE"),
    "156_he": ("Heron-r2",),
    "nighthawk-r1": ("nighthawk-r1", "Nighthawk-r1", "120Q_SQ", "ibm_miami", "ibm_phoenix"),
    "120q_sq": ("nighthawk-r1", "Nighthawk-r1"),
    "120_sq": ("nighthawk-r1",),
    "iqm_emerald": ("iqm_emerald", "IQM_Emerald", "54Q_SQ", "54_SQ"),
    "54q_sq": ("iqm_emerald", "IQM_Emerald", "iqm_54", "54"),
    "iqm_garnet": ("iqm_garnet", "IQM_Garnet", "20Q_SQ", "20_SQ"),
    "20q_sq": ("iqm_garnet", "IQM_Garnet", "iqm_20", "20"),
    "iqm_spark": ("iqm_spark", "IQM_Spark", "5Q_NL"),
}

# Reference verification targets from Section 3 of LR-QAOA_Benchmark_Implementation_Plan.pdf
REFERENCE_TARGETS: list[dict[str, Any]] = [
    {
        "milestone": "Gate 2: Exact Light-Cone (HE)",
        "topology": "NL",
        "label": "Heavy-Hex NL (Delta=1.0)",
        "nq": None,
        "p": 3,
        "shots": None,
        "metric": "r",
        "target": 0.7668,
        "source": "Table 2",
    },
    {
        "milestone": "Gate 2: Exact Light-Cone (SQ)",
        "topology": "NL",
        "label": "Square Lattice NL (Delta=1.0)",
        "nq": None,
        "p": 3,
        "shots": None,
        "metric": "r",
        "target": 0.6472,
        "source": "Table 2",
    },
    {
        "milestone": "Superconducting 1D-Chain Peak",
        "topology": "1D",
        "label": "1D-Chain, 100Q",
        "nq": 100,
        "p": 20,
        "shots": 1000,
        "metric": "r",
        "target": 0.870,
        "source": "ibm_pittsburgh (fractional gates)",
    },
    {
        "milestone": "Superconducting NL Peak",
        "topology": "NL",
        "label": "Heavy-Hex, 156Q",
        "nq": 156,
        "p": 25,
        "shots": 1000,
        "metric": "r",
        "target": 0.835,
        "source": "ibm_boston (fractional gates)",
    },
    {
        "milestone": "Trapped-Ion FC Frontier",
        "topology": "FC",
        "label": "Fully Connected, 93Q",
        "nq": 93,
        "p": 3,
        "shots": 10,
        "metric": "r_eff",
        "target": 0.089,
        "r_target": 0.884,
        "source": "quantinuum_helios-1 (r=0.884, r_eff=0.089)",
    },
    {
        "milestone": "Superconducting FC Frontier",
        "topology": "FC",
        "label": "Fully Connected, 35Q",
        "nq": 35,
        "p": 3,
        "shots": 1000,
        "metric": "r_eff",
        "target": 0.004,
        "source": "ibm_boston (5,355 2Q gates)",
    },
]


# --------------------------------------------------------------------------- tolerant unpickling
def _make_stub(*_args: Any, **_kwargs: Any) -> "_Stub":
    return _Stub()


class _StubMeta(type):
    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_stub


class _Stub(metaclass=_StubMeta):
    """Stand-in for classes from optional SDKs (qiskit, docplex, pytket, ...)."""

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def __setstate__(self, _state: Any) -> None:
        pass

    def __setitem__(self, _key: Any, _value: Any) -> None:
        pass

    def __call__(self, *_args: Any, **_kwargs: Any) -> "_Stub":
        return _Stub()

    def append(self, _item: Any) -> None:
        pass

    def extend(self, _items: Any) -> None:
        pass

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _make_stub


class _TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return type(name, (_Stub,), {"__module__": module})


def load_upstream_npy(path: Path | str) -> Any:
    """Load an upstream ``.npy`` dict without requiring qiskit/docplex/pytket."""
    p = Path(path)
    try:
        obj = np.load(p, allow_pickle=True)
        return obj.item() if getattr(obj, "ndim", 1) == 0 else obj
    except (ModuleNotFoundError, AttributeError):
        with open(p, "rb") as fh:
            major, _minor = np.lib.format.read_magic(fh)
            reader = (
                np.lib.format.read_array_header_1_0
                if major == 1
                else np.lib.format.read_array_header_2_0
            )
            reader(fh)
            arr = _TolerantUnpickler(fh, encoding="latin1").load()
        return arr.item() if getattr(arr, "ndim", 1) == 0 else arr


# --------------------------------------------------------------------------- dataset management
def resolve_dataset_dir(dataset_dir: Path | str | None = None) -> Path:
    if dataset_dir is not None:
        return Path(dataset_dir)
    env_dir = os.environ.get("LRQAOA_DATASET_DIR")
    if env_dir:
        return Path(env_dir)
    return DEFAULT_DATASET_DIR


def ensure_upstream_dataset(
    dataset_dir: Path | str | None = None,
    clone_if_missing: bool = True,
    repo_url: str = DEFAULT_UPSTREAM_REPO,
) -> Path:
    """Return path to upstream LR-QAOA dataset, shallow-cloning if requested."""
    target = resolve_dataset_dir(dataset_dir)
    if (target / "Data").is_dir():
        return target
    if not clone_if_missing:
        raise FileNotFoundError(
            f"Upstream dataset not found at {target} (expected Data/ subdirectory)."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", repo_url, str(target)],
        check=True,
    )
    return target


def normalize_topology(topology: str) -> str:
    t = topology.strip().upper()
    if t == "HE":
        return "NL"
    if t == "SQ":
        return "NL"
    if t not in {"1D", "NL", "FC"}:
        raise ValueError(f"Unsupported topology '{topology}'. Expected 1D, NL (or HE/SQ), or FC.")
    return t


def _standardize_graph_and_opt(
    G_raw: nx.Graph,
    optimal: str | Sequence[str],
) -> tuple[nx.Graph, str, float]:
    """Relabel nodes contiguously 0..n-1 with float edge attribute ``weight``."""
    opt_str = optimal[0] if isinstance(optimal, (list, tuple)) else str(optimal)
    raw_nodes = sorted(G_raw.nodes())
    mapping = {old: idx for idx, old in enumerate(raw_nodes)}
    G = nx.Graph()
    for idx in range(len(raw_nodes)):
        G.add_node(idx)
    for u, v, data in G_raw.edges(data=True):
        if u == v:
            continue
        w = float(data.get("weight", 1.0)) if isinstance(data, Mapping) else 1.0
        G.add_edge(mapping[u], mapping[v], weight=w)
    if len(opt_str) != G.number_of_nodes():
        raise ValueError(
            f"Optimal bitstring length ({len(opt_str)}) does not match node count ({G.number_of_nodes()})."
        )
    max_cut = float(evaluate_cuts_bitstrings([opt_str], G)[0])
    return G, opt_str, max_cut


def _resolve_nl_key(bank: Mapping[str, Any], nl_key: str) -> str:
    if nl_key in bank:
        return nl_key
    lower_map = {str(k).lower(): str(k) for k in bank.keys()}
    if nl_key.lower() in lower_map:
        return lower_map[nl_key.lower()]
    aliases = NL_KEY_ALIASES.get(nl_key.lower(), ())
    for cand in aliases:
        if cand in bank:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    # Substring fallback on node count (e.g., "156", "127", "54", "20")
    for k in bank.keys():
        if nl_key.lower() in str(k).lower():
            return str(k)
    raise KeyError(
        f"Native-layout key '{nl_key}' not found in NL-problems.npy. "
        f"Available keys: {sorted(map(str, bank.keys()))}"
    )


def list_available_problems(dataset_dir: Path | str | None = None) -> dict[str, list[Any]]:
    root = ensure_upstream_dataset(dataset_dir, clone_if_missing=False)
    data_dir = root / "Data"
    out: dict[str, list[Any]] = {"1D": [], "NL": [], "FC": []}
    p_1d = data_dir / "problems_1DChain.npy"
    if p_1d.exists():
        b = load_upstream_npy(p_1d)
        out["1D"] = sorted(int(k) for k in b.get("G", {}).keys())
    p_nl = data_dir / "NL-problems.npy"
    if p_nl.exists():
        b = load_upstream_npy(p_nl)
        out["NL"] = sorted(str(k) for k in b.keys())
    p_fc = data_dir / "WMC_FC.npy"
    if p_fc.exists():
        b = load_upstream_npy(p_fc)
        out["FC"] = sorted(int(k) for k in b.keys())
    return out


def load_problem_graph(
    topology: str,
    nq: int | None = None,
    nl_key: str | None = None,
    dataset_dir: Path | str | None = None,
) -> tuple[nx.Graph, str, float]:
    """Load standardized ``(G, optimal_bitstring, optimal_cut)`` from upstream banks."""
    topo = normalize_topology(topology)
    root = ensure_upstream_dataset(dataset_dir, clone_if_missing=False)
    data_dir = root / "Data"

    if topo == "1D":
        if nq is None:
            raise ValueError("nq is required for 1D topology.")
        bank = load_upstream_npy(data_dir / "problems_1DChain.npy")
        g_map = bank.get("G", {})
        sol_map = bank.get("sol", {})
        if int(nq) not in g_map:
            avail = sorted(int(k) for k in g_map.keys())
            raise KeyError(f"1D problem nq={nq} not found. Available: {avail}")
        return _standardize_graph_and_opt(g_map[int(nq)], sol_map[int(nq)])

    if topo == "FC":
        if nq is None:
            raise ValueError("nq is required for FC topology.")
        bank = load_upstream_npy(data_dir / "WMC_FC.npy")
        if int(nq) not in bank:
            avail = sorted(int(k) for k in bank.keys())
            raise KeyError(f"FC problem nq={nq} not found. Available: {avail}")
        entry = bank[int(nq)]
        return _standardize_graph_and_opt(entry["G"], entry["sol"])

    # NL topology
    bank = load_upstream_npy(data_dir / "NL-problems.npy")
    if nl_key is None:
        if nq is not None:
            for k, entry in bank.items():
                if entry["G"].number_of_nodes() == int(nq):
                    return _standardize_graph_and_opt(entry["G"], entry["sol"])
            raise KeyError(
                f"No NL problem with {nq} nodes found. "
                f"Sizes: { {str(k): v['G'].number_of_nodes() for k, v in bank.items()} }"
            )
        raise ValueError("Either nl_key or nq is required for NL topology.")
    resolved = _resolve_nl_key(bank, nl_key)
    entry = bank[resolved]
    return _standardize_graph_and_opt(entry["G"], entry["sol"])


# --------------------------------------------------------------------------- synthetic graph builders
def make_1d_chain_graph(
    nq: int,
    weights: Sequence[float] | None = None,
    seed: int = 123,
) -> tuple[nx.Graph, str, float]:
    """Build a deterministic weighted 1D path graph with analytical bipartite optimum."""
    rng = np.random.default_rng(seed)
    choices = list(weights) if weights is not None else [0.1, 0.2, 0.3, 0.5, 1.0]
    G = nx.Graph()
    G.add_nodes_from(range(nq))
    for i in range(nq - 1):
        G.add_edge(i, i + 1, weight=float(rng.choice(choices)))
    opt = "".join("0" if i % 2 == 0 else "1" for i in range(nq))
    max_cut = float(sum(d["weight"] for _, _, d in G.edges(data=True)))
    return G, opt, max_cut


def make_square_lattice_graph(
    rows: int,
    cols: int,
    unit_weight: bool = True,
    seed: int = 123,
) -> tuple[nx.Graph, str, float]:
    """Build a 2D square lattice graph (bipartite, analytical optimum)."""
    rng = np.random.default_rng(seed)
    choices = [0.1, 0.2, 0.3, 0.5, 1.0]
    G = nx.Graph()
    for r in range(rows):
        for c in range(cols):
            G.add_node(r * cols + c)
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                w = 1.0 if unit_weight else float(rng.choice(choices))
                G.add_edge(u, r * cols + (c + 1), weight=w)
            if r + 1 < rows:
                w = 1.0 if unit_weight else float(rng.choice(choices))
                G.add_edge(u, (r + 1) * cols + c, weight=w)
    opt = "".join("0" if ((r + c) % 2 == 0) else "1" for r in range(rows) for c in range(cols))
    max_cut = float(sum(d["weight"] for _, _, d in G.edges(data=True)))
    return G, opt, max_cut


def make_heavy_hex_graph(
    distance: int = 5,
    unit_weight: bool = True,
    seed: int = 123,
) -> tuple[nx.Graph, str, float]:
    """Build a bipartite heavy-hex lattice patch using networkx hexagonal lattice subdivision."""
    rng = np.random.default_rng(seed)
    choices = [0.1, 0.2, 0.3, 0.5, 1.0]
    H = nx.hexagonal_lattice_graph(distance, distance, periodic=False)
    H = nx.convert_node_labels_to_integers(H)
    G = nx.Graph()
    G.add_nodes_from(H.nodes())
    next_node = H.number_of_nodes()
    for u, v in list(H.edges()):
        mid = next_node
        next_node += 1
        G.add_node(mid)
        w1 = 1.0 if unit_weight else float(rng.choice(choices))
        w2 = 1.0 if unit_weight else float(rng.choice(choices))
        G.add_edge(u, mid, weight=w1)
        G.add_edge(mid, v, weight=w2)
    # Heavy-hex is bipartite (every edge of hexagonal graph is subdivided once).
    colour = nx.bipartite.color(G)
    opt = "".join(str(colour[i]) for i in range(G.number_of_nodes()))
    max_cut = float(sum(d["weight"] for _, _, d in G.edges(data=True)))
    return G, opt, max_cut


def make_fc_graph(
    nq: int,
    seed: int = 123,
    weights: Sequence[float] | None = None,
) -> tuple[nx.Graph, str | None, float | None]:
    """Build a weighted complete graph (returns opt=None unless nq <= 16)."""
    rng = np.random.default_rng(seed)
    choices = list(weights) if weights is not None else [0.1, 0.2, 0.5, 2.0]
    G = nx.Graph()
    G.add_nodes_from(range(nq))
    for i in range(nq):
        for j in range(i + 1, nq):
            G.add_edge(i, j, weight=float(rng.choice(choices)))
    if nq <= 16:
        opt, max_cut = brute_force_maxcut(G)
        return G, opt, max_cut
    return G, None, None


def brute_force_maxcut(G: nx.Graph) -> tuple[str, float]:
    """Exact brute-force Max-Cut solver for small graphs (nq <= 18)."""
    nq = G.number_of_nodes()
    if nq > 18:
        raise ValueError(f"brute_force_maxcut limited to nq <= 18 (got {nq}).")
    u, v, w = graph_edge_arrays(G)
    # Fix node 0 = 0 by Z2 symmetry
    half = 1 << (nq - 1)
    best_cut = -1.0
    best_idx = 0
    chunk = 65536
    shifts = np.arange(nq, dtype=np.uint32)
    for start in range(0, half, chunk):
        end = min(half, start + chunk)
        idx = np.arange(start, end, dtype=np.uint32) << 1
        bits = ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        cuts = ((bits[:, u] ^ bits[:, v]) * w[None, :]).sum(axis=1)
        pos = int(np.argmax(cuts))
        if float(cuts[pos]) > best_cut:
            best_cut = float(cuts[pos])
            best_idx = int(idx[pos])
    opt = "".join("1" if ((best_idx >> q) & 1) else "0" for q in range(nq))
    return opt, best_cut


# --------------------------------------------------------------------------- vectorized WMC evaluation
def graph_edge_arrays(G: nx.Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return contiguous ``(u, v, w)`` NumPy arrays for all edges in ``G``."""
    edges = list(G.edges(data=True))
    if not edges:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    u = np.array([int(a) for a, _b, _d in edges], dtype=np.int64)
    v = np.array([int(b) for _a, b, _d in edges], dtype=np.int64)
    w = np.array([float(d.get("weight", 1.0)) for _a, _b, d in edges], dtype=np.float64)
    return u, v, w


def graph_edge_list(G: nx.Graph) -> list[tuple[int, int, float]]:
    """Return list of ``(u, v, w)`` tuples with float weights."""
    return [(int(a), int(b), float(d.get("weight", 1.0))) for a, b, d in G.edges(data=True)]


def graph_total_weight(G: nx.Graph) -> float:
    return float(sum(float(d.get("weight", 1.0)) for _a, _b, d in G.edges(data=True)))


def evaluate_cuts_uint8(bits: np.ndarray, G: nx.Graph) -> np.ndarray:
    """Vectorized WMC evaluation: ``C(x) = sum_{(u,v)} w_uv * (x_u ^ x_v)``.

    ``bits`` has shape ``(n_samples, nq)`` with values in ``{0, 1}`` (uint8),
    where column ``q`` is the bit value of node ``q``.
    """
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    u, v, w = graph_edge_arrays(G)
    if u.size == 0:
        return np.zeros(arr.shape[0], dtype=np.float64)
    # Chunk to avoid large temporary allocations on wide/high-shot arrays.
    n_samples = arr.shape[0]
    chunk = max(1, min(4096, int(64_000_000 // max(1, u.size * 8))))
    out = np.empty(n_samples, dtype=np.float64)
    for start in range(0, n_samples, chunk):
        sl = arr[start : start + chunk]
        out[start : start + chunk] = ((sl[:, u] ^ sl[:, v]) * w[None, :]).sum(axis=1)
    return out


def uint8_from_bitstrings(bitstrings: Sequence[str]) -> np.ndarray:
    if not bitstrings:
        return np.empty((0, 0), dtype=np.uint8)
    n = len(bitstrings[0])
    buf = "".join(bitstrings).encode("ascii")
    return (np.frombuffer(buf, dtype=np.uint8).reshape(len(bitstrings), n) - 48).astype(np.uint8)


def evaluate_cuts_bitstrings(bitstrings: Sequence[str], G: nx.Graph) -> np.ndarray:
    if not bitstrings:
        return np.empty(0, dtype=np.float64)
    return evaluate_cuts_uint8(uint8_from_bitstrings(bitstrings), G)


def counts_from_uint8(bits: np.ndarray) -> dict[str, int]:
    """Convert ``(shots, nq)`` uint8 bit array into ``{bitstring: count}`` dict."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size == 0:
        return {}
    ascii_rows = arr + np.uint8(48)
    counts: dict[str, int] = defaultdict(int)
    for row in ascii_rows:
        counts[row.tobytes().decode("ascii")] += 1
    return dict(counts)


# --------------------------------------------------------------------------- random baseline & schedule
def analytical_random_stats(G: nx.Graph, max_cut: float, shots: int) -> dict[str, float]:
    """Analytical mean, std ``sigma_r``, and 3-sigma threshold for M random bitstrings.

    sigma_r = (1 / (2 * W * sqrt(M))) * sqrt(sum w_uv^2), where W = max_cut.
    """
    _u, _v, w = graph_edge_arrays(G)
    if max_cut <= 0 or shots <= 0 or w.size == 0:
        return {"mean": 0.5, "sigma_r": 0.0, "threshold_3sigma": 0.5, "shots": int(shots)}
    mean = float(0.5 * w.sum() / max_cut)
    sigma_r = float((1.0 / (2.0 * max_cut * math.sqrt(float(shots)))) * math.sqrt(float((w * w).sum())))
    return {
        "mean": mean,
        "sigma_r": sigma_r,
        "threshold_3sigma": mean + 3.0 * sigma_r,
        "shots": int(shots),
    }


def empirical_random_baseline(
    G: nx.Graph,
    max_cut: float,
    shots: int = 1000,
    n_subsets: int = 100,
    seed: int = 1,
) -> dict[str, Any]:
    """Compute ``r_rand`` as mean + 3*sigma over ``n_subsets`` random subsets of size ``shots``."""
    nq = G.number_of_nodes()
    rng = np.random.default_rng(seed)
    u, v, w = graph_edge_arrays(G)
    subset_means = np.empty(n_subsets, dtype=np.float64)
    for idx in range(n_subsets):
        bits = rng.integers(0, 2, size=(shots, nq), dtype=np.uint8)
        cuts = ((bits[:, u] ^ bits[:, v]) * w[None, :]).sum(axis=1)
        subset_means[idx] = float(cuts.mean() / max_cut)
    emp_mean = float(subset_means.mean())
    emp_std = float(subset_means.std(ddof=1)) if n_subsets > 1 else 0.0
    ana = analytical_random_stats(G, max_cut, shots)
    rel_err = (
        abs(emp_std - ana["sigma_r"]) / ana["sigma_r"]
        if ana["sigma_r"] > 0
        else 0.0
    )
    return {
        "mean": emp_mean,
        "std": emp_std,
        "threshold_3sigma": emp_mean + 3.0 * emp_std,
        "shots": int(shots),
        "n_subsets": int(n_subsets),
        "analytical": ana,
        "sigma_rel_err": float(rel_err),
    }


def compute_r_eff(r_val: float, r_rand_threshold: float) -> float:
    """Effective approximation ratio ``r_eff = (r - r_rand) / (1 - r_rand)``."""
    denom = 1.0 - float(r_rand_threshold)
    if denom <= 0.0:
        return 0.0
    return float((float(r_val) - float(r_rand_threshold)) / denom)


def linear_ramp_schedule(
    p: int,
    delta_gamma: float,
    delta_beta: float | None = None,
    decimals: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """LR-QAOA linear ramp: ``gamma_k = ((k+1)/p)*Delta_gamma``, ``beta_k = (1-k/p)*Delta_beta``.

    Returns ``(betas, gammas)`` each of shape ``(p,)``.
    """
    if p <= 0:
        raise ValueError(f"p must be positive, got {p}")
    db = float(delta_gamma if delta_beta is None else delta_beta)
    dg = float(delta_gamma)
    k = np.arange(p, dtype=np.float64)
    gammas = ((k + 1.0) / float(p)) * dg
    betas = (1.0 - k / float(p)) * db
    if decimals is not None:
        betas = np.round(betas, decimals)
        gammas = np.round(gammas, decimals)
    return betas, gammas


def default_paper_delta(topology: str, nq: int) -> float:
    """Hardcoded ramp schedule from Section 2 (Phase 1) of the implementation plan."""
    topo = normalize_topology(topology)
    if topo in {"1D", "NL"}:
        return 1.0
    # FC schedule
    if nq <= 17:
        return 0.63
    if nq <= 35:
        return 0.3
    if nq >= 40:
        return 0.2
    return 0.3


# --------------------------------------------------------------------------- upstream QPU baseline loaders
def _extract_r_curve(post_delta: Mapping[Any, Any]) -> tuple[list[int], list[float]]:
    ps = list(post_delta.keys())
    first = post_delta[ps[0]]
    if isinstance(first, Mapping) and "r" in first:
        pairs = sorted((int(p), float(post_delta[p]["r"])) for p in ps)
        return [x[0] for x in pairs], [x[1] for x in pairs]
    sections = sorted(k for k in first.keys() if isinstance(k, (int, np.integer)))
    best_max = -float("inf")
    best_curve: list[tuple[int, float]] | None = None
    for s in sections:
        curve = sorted(
            (int(p), float(post_delta[p][s]["r"]))
            for p in ps
            if isinstance(post_delta[p], Mapping) and s in post_delta[p]
        )
        if len(curve) == len(ps):
            mx = max(r for _, r in curve)
            if mx > best_max:
                best_max = mx
                best_curve = curve
    if best_curve is None:
        raise ValueError("No complete section found in postprocessing dictionary.")
    return [x[0] for x in best_curve], [x[1] for x in best_curve]


def _bootstrap_upstream_random(random_dict: Any, shots: int, n_bootstrap: int = 50) -> dict[str, float] | None:
    if not isinstance(random_dict, Mapping) or "results" not in random_dict:
        return None
    res = np.asarray(random_dict["results"])
    counts = res[:, 2].astype(int) if res.shape[1] > 2 else np.ones(len(res), dtype=int)
    pool = np.repeat(res[:, 1].astype(float), np.maximum(counts, 1))
    n = max(1, min(int(shots), len(pool)))
    rng = np.random.RandomState(1)
    means = np.empty(n_bootstrap, dtype=np.float64)
    for i in range(n_bootstrap):
        rng.shuffle(pool)
        means[i] = pool[:n].mean()
    mean = float(means.mean())
    std = float(means.std())
    return {"mean": mean, "std": std, "threshold": mean + 3.0 * std}


def load_qpu_curve(
    backend: str,
    filename: str,
    delta: float | None = None,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load a stored QPU / simulator benchmark curve from upstream ``Data/<backend>/<filename>``."""
    root = ensure_upstream_dataset(dataset_dir, clone_if_missing=False)
    path = root / "Data" / backend / filename
    data = load_upstream_npy(path)
    post = data["postprocessing"]
    if delta is None:
        chosen_delta = list(post.keys())[0]
    else:
        chosen_delta = min(post.keys(), key=lambda d: abs(float(d) - float(delta)))
    ps, rs = _extract_r_curve(post[chosen_delta])
    # Extract shots from recorded sample counts if available.
    try:
        p0 = list(post[chosen_delta].keys())[0]
        shots = int(sum(data["samples"][chosen_delta][p0].values()))
    except Exception:
        shots = int(data.get("shots") or 1000)
    rand_stats = _bootstrap_upstream_random(data.get("random"), shots)
    best_idx = int(np.argmax(rs))
    r_eff = (
        compute_r_eff(rs[best_idx], rand_stats["threshold"])
        if rand_stats is not None
        else None
    )
    return {
        "backend": backend,
        "file": filename,
        "delta": float(chosen_delta),
        "shots": shots,
        "ps": ps,
        "rs": rs,
        "best_p": ps[best_idx],
        "best_r": rs[best_idx],
        "random": rand_stats,
        "r_eff": r_eff,
        "raw": data,
    }


def load_reference_targets() -> list[dict[str, Any]]:
    return [dict(row) for row in REFERENCE_TARGETS]


def load_layer_times(dataset_dir: Path | str | None = None) -> dict[str, Any]:
    root = ensure_upstream_dataset(dataset_dir, clone_if_missing=False)
    path = root / "Data" / "layer_times.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- upstream schema export
def objective_maxcut_dict(samples: dict[str, int], G: nx.Graph, optimal: str) -> dict[str, Any]:
    """Build upstream-compatible ``objective_maxcut`` dictionary."""
    weights = {(int(i), int(j)): float(G[i][j].get("weight", 1.0)) for i, j in G.edges()}
    max_cut = float(evaluate_cuts_bitstrings([optimal], G)[0])
    strings = list(samples.keys())
    counts = np.array([samples[k] for k in strings], dtype=np.float64)
    cuts = evaluate_cuts_bitstrings(strings, G)
    total_shots = float(counts.sum()) if counts.size else 1.0
    return {
        "results": np.column_stack([cuts, cuts / max_cut, counts]),
        "G": G,
        "weights": weights,
        "max_cut": max_cut,
        "r": float((cuts * counts).sum() / (total_shots * max_cut)),
        "probability": float(counts[np.abs(cuts - max_cut) < 1e-6].sum() / total_shots),
    }


def _uniform_random_counts(num_samples: int, nq: int, seed: int = 1) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, size=(num_samples, nq), dtype=np.uint8)
    return counts_from_uint8(bits)


def export_upstream_npy(
    out_root: Path | str,
    track: str,
    nq: int,
    topology: str,
    G: nx.Graph,
    optimal: str,
    samples_by_delta_p: Mapping[float, Mapping[int, dict[str, int]]],
    shots: int,
    meta: dict[str, Any] | None = None,
    random_shots: int = 10_000,
    seed: int = 1,
    date_str: str | None = None,
) -> Path:
    """Export completed run to ``<out_root>/pyqrack_<track>/<nq>_<TOPO>.npy``.

    Uses exact upstream keys (``postprocessing``, ``random``, ``ps``, ``Deltas``,
    ``date``, ``status``, ``meta``) validated by ``scripts/build_site_data.py``.
    """
    topo = normalize_topology(topology)
    track_clean = track.removeprefix("pyqrack_")
    dest_dir = Path(out_root) / f"pyqrack_{track_clean}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{int(nq)}_{topo}.npy"

    deltas = [float(d) for d in samples_by_delta_p.keys()]
    all_ps: list[int] = sorted(
        {int(p) for by_p in samples_by_delta_p.values() for p in by_p.keys()}
    )

    post: dict[float, dict[int, dict[int, dict[str, Any]]]] = {}
    samples_clean: dict[float, dict[int, dict[str, int]]] = {}
    for d_key, by_p in samples_by_delta_p.items():
        df = float(d_key)
        post[df] = {}
        samples_clean[df] = {}
        for p_key, counts in by_p.items():
            pi = int(p_key)
            samples_clean[df][pi] = dict(counts)
            post[df][pi] = {0: objective_maxcut_dict(counts, G, optimal)}

    rand_counts = _uniform_random_counts(random_shots, G.number_of_nodes(), seed=seed)
    rand_obj = objective_maxcut_dict(rand_counts, G, optimal)

    payload: dict[str, Any] = {
        "postprocessing": post,
        "random": rand_obj,
        "ps": all_ps,
        "Deltas": deltas,
        "samples": samples_clean,
        "G": G,
        "optimal": optimal,
        "nq": int(nq),
        "sections": 1,
        "shots": int(shots),
        "date": date_str or dt.date.today().isoformat(),
        "status": "complete",
        "meta": dict(meta or {"track": track_clean, "engine": "pyqrack"}),
    }
    np.save(dest_path, payload, allow_pickle=True)
    return dest_path


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path | str, record: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=False) + "\n")
        fh.flush()


def deduplicate_telemetry_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate telemetry rows by benchmark key, preferring the latest ``status == 'ok'`` row."""
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    order: list[tuple[Any, ...]] = []
    for row in rows:
        key = (
            row.get("topology"),
            row.get("nq"),
            row.get("nl_key"),
            row.get("p"),
            round(float(row.get("delta") or 0.0), 4),
            row.get("backend"),
            round(float(row.get("sdrp") or 0.0), 4),
            row.get("ace_layout"),
            row.get("ace_lrc"),
        )
        row_d = dict(row)
        if key not in by_key:
            by_key[key] = row_d
            order.append(key)
        else:
            prev_ok = by_key[key].get("status") == "ok"
            curr_ok = row_d.get("status") == "ok"
            if curr_ok or not prev_ok:
                by_key[key] = row_d
                # Move to end so output preserves last-seen order of winning rows.
                order.remove(key)
                order.append(key)
    return [by_key[k] for k in order]

