"""Regression and unit tests for the octahedron (n=6) rigidity and K5-weak saturation."""

import networkx as nx
import numpy as np
import pytest

from src.rigidity import (
    min_singular_value,
    min_tetrahedron_det,
    rigidity_matrix,
    rigidity_rank,
    rigidity_svd,
)
from src.saturation import is_k5_weakly_saturated, k5_weak_saturation_closure


def test_octahedron_random_realization_is_minimally_3_rigid():
    """Verify octahedron (n=6, |E|=12) has full rigidity rank 12 in random position."""
    G = nx.octahedral_graph()
    assert G.number_of_nodes() == 6
    assert G.number_of_edges() == 12

    rng = np.random.default_rng(42)
    p = rng.normal(size=(6, 3))

    R = rigidity_matrix(G, p)
    assert R.shape == (12, 18)

    sv = rigidity_svd(R)
    assert sv.shape == (12,)
    assert min_singular_value(R) > 1e-6
    assert rigidity_rank(R) == 12
    assert min_tetrahedron_det(p) > 1e-6


def test_octahedron_is_not_k5_weakly_saturated():
    """Verify octahedron stops before K6 under K5-weak saturation."""
    G = nx.octahedral_graph()
    closure = k5_weak_saturation_closure(G)
    assert closure.number_of_edges() == 12
    assert is_k5_weakly_saturated(G) is False


def test_octahedron_vertex_connectivity_is_four():
    """Verify octahedron has vertex-connectivity 4 (Lemma 3.1 filter target)."""
    G = nx.octahedral_graph()
    assert nx.node_connectivity(G) == 4


def test_bricard_octahedron_is_flexible_in_general_position():
    """Verify an explicit Type I Bricard octahedron is general-position yet rank < 12."""
    G = nx.octahedral_graph()
    # In nx.octahedral_graph(), opposite non-edge pairs are (0, 5), (1, 4), (2, 3).
    # Line symmetry across the z-axis ((x, y, z) <-> (-x, -y, z)) creates a Bricard flex.
    p = np.array(
        [
            [1.0, 0.2, 0.3],    # 0
            [0.3, 1.1, 1.4],    # 1
            [-0.8, 0.7, 2.5],   # 2
            [0.8, -0.7, 2.5],   # 3 (opposite 2)
            [-0.3, -1.1, 1.4],  # 4 (opposite 1)
            [-1.0, -0.2, 0.3],  # 5 (opposite 0)
        ],
        dtype=float,
    )

    assert min_tetrahedron_det(p) > 1e-2

    R = rigidity_matrix(G, p)
    assert min_singular_value(R) < 1e-10
    assert rigidity_rank(R) < 12
    assert rigidity_rank(R, tol=1e-10) == 11


def test_k5_weak_saturation_requires_triangle_among_common_neighbors():
    """Verify K5 - e saturates to K5, while 3 common neighbors forming only P3 do not."""
    k5_minus_e = nx.complete_graph(5)
    k5_minus_e.remove_edge(0, 1)
    assert is_k5_weakly_saturated(k5_minus_e) is True

    # Non-edge (0, 1) has common neighbors {2, 3, 4} inducing a path 2-3-4 (missing 2-4).
    p3_graph = nx.Graph()
    p3_graph.add_nodes_from(range(5))
    p3_graph.add_edges_from([(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4)])
    closure = k5_weak_saturation_closure(p3_graph)
    assert not closure.has_edge(0, 1)
    assert is_k5_weakly_saturated(p3_graph) is False


def test_min_tetrahedron_det_detects_coplanar_vertices_and_small_n():
    """Verify coplanar 4-tuples produce zero determinant and n < 4 raises ValueError."""
    p_coplanar = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.3, 0.4, 1.5],
        ],
        dtype=float,
    )
    assert min_tetrahedron_det(p_coplanar) < 1e-12

    with pytest.raises(ValueError):
        min_tetrahedron_det(np.zeros((3, 3), dtype=float))


def test_rigidity_matrix_uses_sorted_node_order_and_handles_empty_edges():
    """Verify vertex-to-row alignment is independent of edge insertion order."""
    G_ordered = nx.octahedral_graph()
    G_reordered = nx.Graph()
    G_reordered.add_edges_from(reversed(list(G_ordered.edges())))

    rng = np.random.default_rng(7)
    p = rng.normal(size=(6, 3))

    R1 = rigidity_matrix(G_ordered, p)
    R2 = rigidity_matrix(G_reordered, p)
    assert np.allclose(np.sort(rigidity_svd(R1)), np.sort(rigidity_svd(R2)))

    G_empty = nx.empty_graph(4)
    R_empty = rigidity_matrix(G_empty, np.zeros((4, 3), dtype=float))
    assert R_empty.shape == (0, 12)
    assert rigidity_rank(R_empty) == 0
