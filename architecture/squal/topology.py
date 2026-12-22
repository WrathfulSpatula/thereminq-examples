"""Block-graph topology representation, factory constructors, and greedy elimination
window-sizing engine for [[8,3,2]] neutral-atom IQP processors.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .code_832 import (
    SEAM_LOGICAL_CZ_PAIRS,
    SEAM_PRIMITIVES,
    compile_intrablock_phases,
)


@dataclasses.dataclass(frozen=True)
class SeamEdge:
    """Interblock double-CZ seam edge connecting logical blocks ``u`` and ``v``."""

    u: int
    v: int
    primitive: str = "hgs_seam"

    def __post_init__(self) -> None:
        if self.u == self.v:
            raise ValueError(f"Self-loop seam edge not permitted on block {self.u}")
        if self.primitive not in SEAM_PRIMITIVES:
            raise ValueError(
                f"Unknown seam primitive {self.primitive!r}. Valid: {sorted(SEAM_PRIMITIVES)}"
            )

    @property
    def physical_sites(self) -> Tuple[int, ...]:
        return SEAM_PRIMITIVES[self.primitive]

    @property
    def logical_cz_pairs(self) -> Tuple[Tuple[int, int], ...]:
        return SEAM_LOGICAL_CZ_PAIRS[self.primitive]

    @property
    def key(self) -> Tuple[int, int]:
        return (min(self.u, self.v), max(self.u, self.v))


@dataclasses.dataclass(frozen=True)
class BlockGateSpec:
    """Compiled intrablock logical Z / CZ / CCZ gate specification on one [[8,3,2]] block."""

    z_qubits: Tuple[int, ...] = ()
    cz_pairs: Tuple[Tuple[int, int], ...] = ()
    has_ccz: bool = False

    @property
    def phases(self) -> Tuple[int, ...]:
        return compile_intrablock_phases(
            z_qubits=self.z_qubits,
            cz_pairs=self.cz_pairs,
            has_ccz=self.has_ccz,
        )


@dataclasses.dataclass(frozen=True)
class BlockGraph:
    """Explicit block-level interaction graph generalizing the 1D HGS chain."""

    name: str
    topology_kind: str
    num_blocks: int
    edges: Tuple[SeamEdge, ...]
    block_gates: Tuple[BlockGateSpec, ...]
    mcr_moves: int = 3
    shape: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        if self.num_blocks < 1:
            raise ValueError(f"num_blocks must be >= 1, got {self.num_blocks}")
        if len(self.block_gates) != self.num_blocks:
            raise ValueError(
                f"Expected {self.num_blocks} block_gates entries, got {len(self.block_gates)}"
            )
        for e in self.edges:
            if not (0 <= e.u < self.num_blocks and 0 <= e.v < self.num_blocks):
                raise ValueError(f"SeamEdge {e} out of bounds for num_blocks={self.num_blocks}")

    @property
    def num_physical_qubits(self) -> int:
        return 8 * self.num_blocks

    @property
    def num_logical_qubits(self) -> int:
        return 3 * self.num_blocks

    @property
    def num_seam_czs(self) -> int:
        return sum(len(e.physical_sites) for e in self.edges)

    def adjacency(self) -> Dict[int, Set[int]]:
        adj: Dict[int, Set[int]] = {b: set() for b in range(self.num_blocks)}
        for e in self.edges:
            adj[e.u].add(e.v)
            adj[e.v].add(e.u)
        return adj

    def shortest_path_distances(self) -> List[List[int]]:
        """All-pairs shortest-path distances between blocks (BFS; -1 if disconnected)."""
        adj = self.adjacency()
        dists: List[List[int]] = []
        for src in range(self.num_blocks):
            d = [-1] * self.num_blocks
            d[src] = 0
            frontier = [src]
            while frontier:
                nxt = []
                for u in frontier:
                    du = d[u] + 1
                    for v in adj[u]:
                        if d[v] == -1:
                            d[v] = du
                            nxt.append(v)
                frontier = nxt
            dists.append(d)
        return dists

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "topology_kind": self.topology_kind,
            "num_blocks": self.num_blocks,
            "num_physical_qubits": self.num_physical_qubits,
            "num_logical_qubits": self.num_logical_qubits,
            "num_edges": len(self.edges),
            "num_seam_czs": self.num_seam_czs,
            "mcr_moves": self.mcr_moves,
            "shape": list(self.shape) if self.shape is not None else None,
        }


@dataclasses.dataclass(frozen=True)
class EliminationStep:
    """One block insertion/seam/retirement step in an elimination schedule."""

    block: int
    seam_edges: Tuple[SeamEdge, ...]
    retire_blocks: Tuple[int, ...]
    live_after: int
    peak_live_during: int


@dataclasses.dataclass(frozen=True)
class EliminationSchedule:
    """Exact window-sizing schedule and automatic backend/device routing."""

    order: Tuple[int, ...]
    steps: Tuple[EliminationStep, ...]
    min_exact_window_blocks: int
    min_exact_window_qubits: int
    compressed_window_qubits: int
    recommended_backend: str
    recommended_device: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "order": list(self.order),
            "min_exact_window_blocks": self.min_exact_window_blocks,
            "min_exact_window_qubits": self.min_exact_window_qubits,
            "compressed_window_qubits": self.compressed_window_qubits,
            "recommended_backend": self.recommended_backend,
            "recommended_device": self.recommended_device,
        }


def default_hgs_block_gates(num_blocks: int) -> Tuple[BlockGateSpec, ...]:
    """Standard HGS block gates: end CZs on blocks 0,1; CCZ on even >=2; identity on odd >=3."""
    specs: List[BlockGateSpec] = []
    for b in range(num_blocks):
        if b in (0, 1):
            specs.append(BlockGateSpec(cz_pairs=((0, 1), (0, 2))))
        elif b % 2 == 0:
            specs.append(BlockGateSpec(has_ccz=True))
        else:
            specs.append(BlockGateSpec())
    return tuple(specs)


def separable_blocks(
    num_blocks: int,
    block_gates: Optional[Sequence[BlockGateSpec]] = None,
    *,
    name: Optional[str] = None,
) -> BlockGraph:
    """Zero-seam separable [[8,3,2]] blocks (routes to 8q SeparableBlockBackend)."""
    gates = tuple(block_gates) if block_gates is not None else tuple(BlockGateSpec() for _ in range(num_blocks))
    return BlockGraph(
        name=name or f"separable_{num_blocks}",
        topology_kind="separable",
        num_blocks=num_blocks,
        edges=(),
        block_gates=gates,
        mcr_moves=0,
    )


def chain_1d(num_blocks: int, primitive: str = "hgs_seam") -> BlockGraph:
    """Open 1D chain of B [[8,3,2]] blocks (exact W=2 / 16q CPU, or 12q compressed)."""
    if num_blocks < 2:
        raise ValueError(f"chain_1d requires num_blocks >= 2, got {num_blocks}")
    edges = tuple(SeamEdge(b, b + 1, primitive=primitive) for b in range(num_blocks - 1))
    return BlockGraph(
        name=f"chain_1d_{num_blocks}",
        topology_kind="chain_1d",
        num_blocks=num_blocks,
        edges=edges,
        block_gates=default_hgs_block_gates(num_blocks),
        mcr_moves=3,
    )


def ring_1d(num_blocks: int, primitive: str = "hgs_seam") -> BlockGraph:
    """Periodic 1D ring of B >= 3 [[8,3,2]] blocks (exact W=3 / 24q)."""
    if num_blocks < 3:
        raise ValueError(f"ring_1d requires num_blocks >= 3, got {num_blocks}")
    edges = tuple(SeamEdge(b, (b + 1) % num_blocks, primitive=primitive) for b in range(num_blocks))
    return BlockGraph(
        name=f"ring_1d_{num_blocks}",
        topology_kind="ring_1d",
        num_blocks=num_blocks,
        edges=edges,
        block_gates=default_hgs_block_gates(num_blocks),
        mcr_moves=3,
    )


def ladder_2xN(
    num_blocks: Optional[int] = None,
    *,
    cols: Optional[int] = None,
    primitive: str = "hgs_seam",
) -> BlockGraph:
    """2xC ladder graph using column-major indexing (2*c top, 2*c+1 bottom; exact W=3 / 24q)."""
    if cols is not None:
        c = int(cols)
        if c < 2:
            raise ValueError(f"ladder_2xN requires cols >= 2, got {c}")
        n = 2 * c
        if num_blocks is not None and int(num_blocks) != n:
            raise ValueError(f"Inconsistent num_blocks={num_blocks} and cols={c}")
    else:
        if num_blocks is None:
            n = 10
        else:
            n = int(num_blocks)
        if n < 4 or n % 2 != 0:
            raise ValueError(f"ladder_2xN requires even num_blocks >= 4, got {n}")
        c = n // 2

    edges: List[SeamEdge] = []
    for col in range(c):
        edges.append(SeamEdge(2 * col, 2 * col + 1, primitive=primitive))
    for col in range(c - 1):
        edges.append(SeamEdge(2 * col, 2 * (col + 1), primitive=primitive))
        edges.append(SeamEdge(2 * col + 1, 2 * (col + 1) + 1, primitive=primitive))
    return BlockGraph(
        name=f"ladder_2x{c}",
        topology_kind="ladder_2xN",
        num_blocks=n,
        edges=tuple(edges),
        block_gates=default_hgs_block_gates(n),
        mcr_moves=3,
        shape=(2, c),
    )


def grid_2d(rows: int, cols: int, primitive: str = "hgs_seam") -> BlockGraph:
    """2D R x C rectangular block grid in row-major order (r*cols + c)."""
    r_cnt, c_cnt = int(rows), int(cols)
    if r_cnt < 1 or c_cnt < 1:
        raise ValueError(f"grid_2d dimensions must be >= 1, got ({r_cnt}, {c_cnt})")
    n = r_cnt * c_cnt
    edges: List[SeamEdge] = []
    for r in range(r_cnt):
        for c in range(c_cnt):
            u = r * c_cnt + c
            if c + 1 < c_cnt:
                edges.append(SeamEdge(u, u + 1, primitive=primitive))
            if r + 1 < r_cnt:
                edges.append(SeamEdge(u, u + c_cnt, primitive=primitive))
    return BlockGraph(
        name=f"grid_2d_{r_cnt}x{c_cnt}",
        topology_kind="grid_2d",
        num_blocks=n,
        edges=tuple(edges),
        block_gates=default_hgs_block_gates(n),
        mcr_moves=3,
        shape=(r_cnt, c_cnt),
    )


def custom_graph(
    num_blocks: int,
    edges: Sequence[SeamEdge],
    block_gates: Optional[Sequence[BlockGateSpec]] = None,
    *,
    mcr_moves: int = 3,
    name: str = "custom",
) -> BlockGraph:
    """Construct a custom BlockGraph with explicit SeamEdge list."""
    gates = tuple(block_gates) if block_gates is not None else default_hgs_block_gates(num_blocks)
    return BlockGraph(
        name=name,
        topology_kind="custom",
        num_blocks=num_blocks,
        edges=tuple(edges),
        block_gates=gates,
        mcr_moves=mcr_moves,
    )


def _parse_shape(shape: str) -> Tuple[int, int]:
    parts = shape.lower().replace(" ", "").split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid shape {shape!r}; expected 'RxC' (e.g. '10x10').")
    return int(parts[0]), int(parts[1])


def build_topology(
    name: str,
    *,
    blocks: int = 10,
    shape: Optional[str] = None,
    primitive: str = "hgs_seam",
) -> BlockGraph:
    """Build a named BlockGraph topology from CLI/API strings."""
    key = name.strip().lower()
    if key in ("separable", "sep"):
        return separable_blocks(blocks)
    if key in ("chain", "chain_1d"):
        return chain_1d(blocks, primitive=primitive)
    if key in ("ring", "ring_1d"):
        return ring_1d(blocks, primitive=primitive)
    if key in ("ladder", "ladder_2xn"):
        if shape:
            r, c = _parse_shape(shape)
            if r == 2:
                return ladder_2xN(cols=c, primitive=primitive)
            if c == 2:
                return ladder_2xN(cols=r, primitive=primitive)
            raise ValueError(f"ladder_2xN requires one dimension == 2, got {shape!r}")
        return ladder_2xN(num_blocks=blocks, primitive=primitive)
    if key in ("grid", "grid_2d"):
        if shape:
            r, c = _parse_shape(shape)
            return grid_2d(r, c, primitive=primitive)
        side = int(round(blocks ** 0.5))
        if side * side == blocks:
            return grid_2d(side, side, primitive=primitive)
        raise ValueError(f"grid_2d requires --shape RxC (got blocks={blocks}, shape={shape!r})")
    raise ValueError(f"Unknown topology {name!r}. Valid: separable, chain_1d, ring_1d, ladder_2xN, grid_2d")


def _simulate_order(graph: BlockGraph, order: Sequence[int]) -> Tuple[Tuple[EliminationStep, ...], int, int]:
    """Simulate a block elimination ordering and return (steps, max_blocks, max_compressed_qubits)."""
    n = graph.num_blocks
    incident: Dict[int, List[SeamEdge]] = {b: [] for b in range(n)}
    for e in graph.edges:
        incident[e.u].append(e)
        incident[e.v].append(e)

    rem_edges: Dict[int, Set[Tuple[int, int]]] = {
        b: {e.key for e in incident[b]} for b in range(n)
    }
    # For compressed qubit tracking: track which physical sites remain needed on each active block.
    rem_sites: Dict[int, Set[int]] = {b: set() for b in range(n)}
    for e in graph.edges:
        rem_sites[e.u].update(e.physical_sites)
        rem_sites[e.v].update(e.physical_sites)

    def _needed_sites(b: int, done_keys: Set[Tuple[int, int]]) -> Set[int]:
        s: Set[int] = set()
        for e in incident[b]:
            if e.key not in done_keys:
                s.update(e.physical_sites)
        return s

    active: Set[int] = set()
    done_keys: Set[Tuple[int, int]] = set()
    steps: List[EliminationStep] = []
    max_live = 0
    max_comp_q = 0

    for b in order:
        active.add(b)
        peak_during = len(active)
        if peak_during > max_live:
            max_live = peak_during
        # Compute compressed qubits: 8 for newly added block + len(needed_sites) for previously active blocks
        comp_q = 8
        for a in active:
            if a != b:
                comp_q += len(_needed_sites(a, done_keys))
        if comp_q > max_comp_q:
            max_comp_q = comp_q

        applied_edges: List[SeamEdge] = []
        for e in incident[b]:
            other = e.v if e.u == b else e.u
            if other in active and e.key not in done_keys:
                done_keys.add(e.key)
                rem_edges[e.u].discard(e.key)
                rem_edges[e.v].discard(e.key)
                applied_edges.append(e)

        retired = sorted(a for a in active if not rem_edges[a])
        for a in retired:
            active.remove(a)

        steps.append(
            EliminationStep(
                block=b,
                seam_edges=tuple(applied_edges),
                retire_blocks=tuple(retired),
                live_after=len(active),
                peak_live_during=peak_during,
            )
        )

    return tuple(steps), max_live, max_comp_q


def _greedy_order(graph: BlockGraph, start: int) -> List[int]:
    n = graph.num_blocks
    adj = graph.adjacency()
    rem_deg = {b: len(adj[b]) for b in range(n)}
    active: Set[int] = set()
    visited: Set[int] = set()
    order: List[int] = []

    def _pick(b: int) -> None:
        visited.add(b)
        active.add(b)
        order.append(b)
        for nb in adj[b]:
            if nb in active:
                rem_deg[b] -= 1
                rem_deg[nb] -= 1
        for a in list(active):
            if rem_deg[a] == 0:
                active.remove(a)

    _pick(start)
    while len(visited) < n:
        best_b = -1
        best_score = None
        for cand in range(n):
            if cand in visited:
                continue
            adj_active = sum(1 for nb in adj[cand] if nb in active)
            # Count how many currently active vertices finish if we add cand
            retired_after = 0
            if rem_deg[cand] - adj_active == 0:
                retired_after += 1
            for nb in adj[cand]:
                if nb in active and rem_deg[nb] == 1:
                    retired_after += 1
            live_after = len(active) + 1 - retired_after
            score = (live_after, -retired_after, -adj_active, len(adj[cand]), cand)
            if best_score is None or score < best_score:
                best_score = score
                best_b = cand
        _pick(best_b)
    return order


def _grid_minor_order(graph: BlockGraph) -> Optional[List[int]]:
    if graph.shape is None:
        return None
    rows, cols = graph.shape
    if graph.topology_kind == "ladder_2xN":
        return list(range(graph.num_blocks))
    if graph.topology_kind == "grid_2d":
        if rows <= cols:
            return [r * cols + c for c in range(cols) for r in range(rows)]
        return [r * cols + c for r in range(rows) for c in range(cols)]
    return None


def compute_elimination_schedule(graph: BlockGraph) -> EliminationSchedule:
    """Compute a minimum-window elimination schedule and route backend/device."""
    n = graph.num_blocks
    if not graph.edges:
        order = tuple(range(n))
        steps, max_live, _ = _simulate_order(graph, order)
        return EliminationSchedule(
            order=order,
            steps=steps,
            min_exact_window_blocks=1,
            min_exact_window_qubits=8,
            compressed_window_qubits=8,
            recommended_backend="separable",
            recommended_device="cpu",
        )

    candidates: List[Tuple[int, ...]] = [tuple(range(n))]
    grid_ord = _grid_minor_order(graph)
    if grid_ord is not None:
        candidates.append(tuple(grid_ord))

    adj = graph.adjacency()
    min_deg = min(len(adj[b]) for b in range(n))
    starts = [b for b in range(n) if len(adj[b]) == min_deg]
    # Limit start sweeps on large graphs for O(B) planning speed
    for s in starts[:4]:
        candidates.append(tuple(_greedy_order(graph, s)))

    best_tuple = None
    best_res = None
    for ord_t in candidates:
        steps, max_live, max_comp_q = _simulate_order(graph, ord_t)
        key = (max_live, max_comp_q)
        if best_tuple is None or key < best_tuple:
            best_tuple = key
            best_res = (ord_t, steps, max_live, max_comp_q)

    assert best_res is not None
    order, steps, w_blocks, comp_q = best_res
    w_qubits = 8 * w_blocks
    if w_blocks == 1:
        rec_backend, rec_device = "separable", "cpu"
    elif w_blocks == 2:
        rec_backend, rec_device = "sliding_window", "cpu"
    elif w_blocks == 3:
        rec_backend, rec_device = "sliding_window", "gpu_or_hybrid"
    else:
        rec_backend, rec_device = "qrack_bridge", "cpu"

    return EliminationSchedule(
        order=order,
        steps=steps,
        min_exact_window_blocks=w_blocks,
        min_exact_window_qubits=w_qubits,
        compressed_window_qubits=comp_q,
        recommended_backend=rec_backend,
        recommended_device=rec_device,
    )
