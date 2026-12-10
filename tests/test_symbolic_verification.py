"""Unit tests for independent SymPy symbolic verification of counterexample candidates."""

import networkx as nx
import sympy as sp

from verify_counterexample import (
    exact_is_k5_weakly_saturated,
    exact_min_tetrahedron_det,
    exact_tied_rigidity_matrix,
    verify_graph_counterexample,
)


def test_k4_passes_exact_symbolic_verification():
    """Verify K4 passes exact rational tied-down rigidity and K5-weak saturation."""
    G = nx.complete_graph(4)
    p = [
        [sp.Integer(0), sp.Integer(0), sp.Integer(0)],
        [sp.Integer(1), sp.Integer(0), sp.Integer(0)],
        [sp.Integer(0), sp.Integer(1), sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), sp.Integer(1)],
    ]

    R_tied, R_k3_tied = exact_tied_rigidity_matrix(G, p, anchors=(0, 1, 2))
    assert R_tied.shape == (12, 12)
    assert R_k3_tied.shape == (9, 9)
    assert R_k3_tied.det() != 0
    assert R_tied.det() != 0
    assert exact_min_tetrahedron_det(p) == sp.Integer(1)
    assert exact_is_k5_weakly_saturated(G) is True


def test_octahedron_fails_rigidity_on_exact_rational_bricard_realization():
    """Verify exact rational Type I Bricard octahedron is general-position yet rank-deficient."""
    G = nx.octahedral_graph()
    p = [
        [sp.Rational(1), sp.Rational(1, 5), sp.Rational(3, 10)],
        [sp.Rational(3, 10), sp.Rational(11, 10), sp.Rational(7, 5)],
        [sp.Rational(-4, 5), sp.Rational(7, 10), sp.Rational(5, 2)],
        [sp.Rational(4, 5), sp.Rational(-7, 10), sp.Rational(5, 2)],
        [sp.Rational(-3, 10), sp.Rational(-11, 10), sp.Rational(7, 5)],
        [sp.Rational(-1), sp.Rational(-1, 5), sp.Rational(3, 10)],
    ]

    assert exact_is_k5_weakly_saturated(G) is False
    min_det = exact_min_tetrahedron_det(p)
    assert min_det > 0

    R_tied, R_k3_tied = exact_tied_rigidity_matrix(G, p, anchors=(0, 1, 2))
    assert R_tied.shape == (18, 18)
    assert R_k3_tied.det() != 0
    assert R_tied.det() == 0

    report = verify_graph_counterexample(G, p)
    assert report["in_general_position"] is True
    assert report["is_infinitesimally_rigid"] is False
    assert report["is_k5_weakly_saturated"] is False


def test_exact_tied_rigidity_matrix_supports_symbolic_variables():
    """Verify tied-down determinant vanishes on coplanar symbolic slice z = 0."""
    G = nx.complete_graph(4)
    x, y, z = sp.symbols("x y z")
    p_sym = [
        [sp.Integer(0), sp.Integer(0), sp.Integer(0)],
        [sp.Integer(1), sp.Integer(0), sp.Integer(0)],
        [sp.Integer(0), sp.Integer(1), sp.Integer(0)],
        [x, y, z],
    ]

    R_tied, R_k3_tied = exact_tied_rigidity_matrix(G, p_sym, anchors=(0, 1, 2))
    assert R_k3_tied.det() != 0
    det_poly = sp.factor(R_tied.det())
    assert det_poly != 0
    assert sp.simplify(det_poly.subs(z, 0)) == 0


def test_exact_saturation_requires_k3_among_common_neighbors():
    """Verify independent SymPy module saturation matches K5 - e vs P3 behavior."""
    k5_minus_e = nx.complete_graph(5)
    k5_minus_e.remove_edge(0, 1)
    assert exact_is_k5_weakly_saturated(k5_minus_e) is True

    p3_graph = nx.Graph()
    p3_graph.add_nodes_from(range(5))
    p3_graph.add_edges_from([(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (3, 4)])
    assert exact_is_k5_weakly_saturated(p3_graph) is False
