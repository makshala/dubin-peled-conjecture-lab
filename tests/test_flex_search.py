"""Tests for candidate graph generators and blind multistart flexibility search."""

import itertools

import networkx as nx

from src.flex_search import find_flexible_realization
from src.generators import (
    filter_candidates,
    generate_minimally_3_rigid,
    glue_on_3_separator,
)
from src.rigidity import (
    min_singular_value,
    min_tetrahedron_det,
    rigidity_matrix,
    rigidity_rank,
)
from src.saturation import is_k5_weakly_saturated


def test_flex_search_discovers_bricard_flex_on_octahedron_blindly():
    """Blind multistart search from random perturbations finds a general-position flex."""
    G = nx.octahedral_graph()
    result = find_flexible_realization(G, n_starts=30, sv_tol=1e-8, det_tol=1e-3, seed=42)

    assert result["found"] is True
    assert result["sigma_min"] < 1e-8
    assert result["min_det"] > 1e-3

    p = result["coords"]
    R = rigidity_matrix(G, p)
    assert min_singular_value(R) < 1e-8
    assert rigidity_rank(R, tol=1e-8) < 12
    assert min_tetrahedron_det(p) > 1e-3


def test_flex_search_does_not_find_flex_for_k4():
    """Complete graph K4 is infinitesimally rigid in every general-position realization."""
    G = nx.complete_graph(4)
    result = find_flexible_realization(G, n_starts=10, sv_tol=1e-8, det_tol=1e-3, seed=7)

    assert result["found"] is False
    assert result["sigma_min"] > 1e-3
    assert result["min_det"] > 1e-3


def test_generators_counts_and_filters_for_n_6_7_8():
    """Verify minimally 3-rigid counts and Lemma 3.1 / saturation filters for n=6, 7, 8."""
    by_n = generate_minimally_3_rigid(8)

    assert len(by_n[4]) == 1
    assert len(by_n[5]) == 1
    assert len(by_n[6]) == 4
    assert len(by_n[7]) == 26
    assert len(by_n[8]) == 374

    assert len(filter_candidates(by_n[6])) == 0

    cand_7 = filter_candidates(by_n[7])
    cand_8 = filter_candidates(by_n[8])
    assert len(cand_7) == 3
    assert len(cand_8) == 83

    for G in cand_7 + cand_8:
        n = G.number_of_nodes()
        assert G.number_of_edges() == 3 * n - 6
        assert nx.node_connectivity(G) == 3
        assert is_k5_weakly_saturated(G) is False


def test_glue_on_3_separator_produces_incomplete_separator_graphs():
    """Gluing two K5 - e copies along a 3-separator yields n=7 graphs with <3 edges on S."""
    k5_minus_e = nx.complete_graph(5)
    k5_minus_e.remove_edge(0, 1)

    glued = glue_on_3_separator(k5_minus_e, k5_minus_e)
    assert len(glued) >= 1

    for G in glued:
        assert G.number_of_nodes() == 7
        assert G.number_of_edges() == 15
        has_incomplete_3_sep = False
        for S in itertools.combinations(G.nodes(), 3):
            H = G.copy()
            H.remove_nodes_from(S)
            if not nx.is_connected(H) and G.subgraph(S).number_of_edges() < 3:
                has_incomplete_3_sep = True
                break
        assert has_incomplete_3_sep
