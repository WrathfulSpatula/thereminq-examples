"""Phase 3 tests: topology construction, elimination ordering, window sizing, and GPU guard."""

from __future__ import annotations

from architecture.squal.backends import route_backend_and_device
from architecture.squal.topology import (
    SeamEdge,
    build_topology,
    chain_1d,
    compute_elimination_schedule,
    custom_graph,
    grid_2d,
    ladder_2xN,
    ring_1d,
    separable_blocks,
)


def test_window_sizing_across_topologies():
    s_sep = compute_elimination_schedule(separable_blocks(10))
    assert s_sep.min_exact_window_blocks == 1
    assert s_sep.min_exact_window_qubits == 8
    assert s_sep.recommended_backend == "separable"
    assert s_sep.recommended_device == "cpu"

    s_chain = compute_elimination_schedule(chain_1d(10))
    assert s_chain.min_exact_window_blocks == 2
    assert s_chain.min_exact_window_qubits == 16
    assert s_chain.compressed_window_qubits == 12
    assert s_chain.recommended_backend == "sliding_window"
    assert s_chain.recommended_device == "cpu"

    s_ring = compute_elimination_schedule(ring_1d(10))
    assert s_ring.min_exact_window_blocks == 3
    assert s_ring.min_exact_window_qubits == 24
    assert s_ring.recommended_backend == "sliding_window"
    assert s_ring.recommended_device == "gpu_or_hybrid"

    s_lad = compute_elimination_schedule(ladder_2xN(10))
    assert s_lad.min_exact_window_blocks == 3
    assert s_lad.min_exact_window_qubits == 24
    assert s_lad.recommended_backend == "sliding_window"
    assert s_lad.recommended_device == "gpu_or_hybrid"

    s_g4 = compute_elimination_schedule(grid_2d(4, 4))
    assert s_g4.min_exact_window_blocks == 5
    assert s_g4.recommended_backend == "qrack_bridge"

    s_g10 = compute_elimination_schedule(grid_2d(10, 10))
    assert s_g10.min_exact_window_blocks == 11
    assert s_g10.min_exact_window_qubits == 88
    assert s_g10.recommended_backend == "qrack_bridge"
    assert s_g10.recommended_device == "cpu"


def test_hardware_routing_guard_pins_small_windows_to_cpu():
    r_chain = route_backend_and_device(chain_1d(10), "exact_16q", is_gpu=True)
    assert r_chain["effective_is_gpu"] is False
    assert "hardware_guard" in r_chain["routing_reason"]

    r_12 = route_backend_and_device(chain_1d(10), "exact_12q", is_gpu=True)
    assert r_12["effective_is_gpu"] is False

    r_ring = route_backend_and_device(ring_1d(10), "exact_24q", is_gpu=True)
    assert r_ring["effective_is_gpu"] is True

    r_bridge = route_backend_and_device(grid_2d(10, 10), "qrack_bridge", is_gpu=True)
    assert r_bridge["effective_is_gpu"] is False


def test_custom_graph_and_build_topology_shapes():
    g = custom_graph(4, [SeamEdge(0, 1, "double_cz_01"), SeamEdge(1, 2, "double_cz_02"), SeamEdge(2, 3, "hgs_seam")])
    assert g.num_physical_qubits == 32
    assert g.num_seam_czs == 12
    sched = compute_elimination_schedule(g)
    assert sched.min_exact_window_blocks == 2

    g2 = build_topology("grid_2d", shape="10x10")
    assert g2.num_blocks == 100
    assert g2.num_physical_qubits == 800
    assert g2.num_logical_qubits == 300
    assert len(g2.edges) == 180

    lad = build_topology("ladder_2xN", shape="2x5")
    assert lad.num_blocks == 10
    assert lad.shape == (2, 5)
    assert len(lad.edges) == 13
