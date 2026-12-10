"""Independent exact rational/symbolic verifier via SymPy (arXiv:2612.01128v2 Sec 2.2)."""

import itertools
from typing import Sequence

import networkx as nx
import sympy as sp


def to_exact_coords(p: Sequence[Sequence]) -> list[list[sp.Expr]]:
    """Convert coordinate array into exact SymPy expressions without float64 arithmetic."""
    exact: list[list[sp.Expr]] = []
    for row in p:
        if len(row) != 3:
            raise ValueError(f"Each vertex must have 3 coordinates, got {len(row)}.")
        exact_row: list[sp.Expr] = []
        for val in row:
            if isinstance(val, sp.Basic):
                exact_row.append(val)
            elif isinstance(val, int):
                exact_row.append(sp.Integer(val))
            elif isinstance(val, float):
                exact_row.append(sp.Rational(str(val)))
            else:
                exact_row.append(sp.sympify(val))
        exact.append(exact_row)
    return exact


def exact_min_tetrahedron_det(p: Sequence[Sequence]) -> sp.Expr:
    """Compute exact minimum |det| of 4x4 homogeneous [x, y, z, 1] matrices."""
    coords = to_exact_coords(p)
    n = len(coords)
    if n < 4:
        raise ValueError("At least 4 vertices are required for 4-tuple determinants.")

    dets: list[sp.Expr] = []
    for quad in itertools.combinations(range(n), 4):
        mat = sp.Matrix([[coords[idx][0], coords[idx][1], coords[idx][2], sp.Integer(1)] for idx in quad])
        det_val = sp.simplify(mat.det())
        if det_val == 0:
            return sp.Integer(0)
        dets.append(det_val)

    if all(d.is_number for d in dets):
        return min(sp.Abs(d) for d in dets)
    # Symbolic case: return product so non-zero iff every 4-tuple is non-coplanar.
    prod = sp.Integer(1)
    for d in dets:
        prod *= d
    return sp.simplify(prod)


def exact_rigidity_matrix(G: nx.Graph, p: Sequence[Sequence]) -> sp.Matrix:
    """Build exact |E| x 3n SymPy rigidity matrix R(G, p) in sorted node order."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    coords = to_exact_coords(p)
    if len(coords) != n:
        raise ValueError(f"Expected {n} vertex coordinates, got {len(coords)}.")

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edges = list(G.edges())
    rows = []
    for u, v in edges:
        i, j = node_to_idx[u], node_to_idx[v]
        row = [sp.Integer(0)] * (3 * n)
        for k in range(3):
            diff = coords[i][k] - coords[j][k]
            row[3 * i + k] = diff
            row[3 * j + k] = -diff
        rows.append(row)

    if not rows:
        return sp.zeros(0, 3 * n)
    return sp.Matrix(rows)


def _choose_tie_down_directions(
    coords: list[list[sp.Expr]],
    anchor_indices: tuple[int, int, int],
) -> list[list[list[sp.Expr]]]:
    """Select standard-basis tie-down directions ensuring nonzero Q_T when anchors are affine-indep."""
    basis = [
        [sp.Integer(1), sp.Integer(0), sp.Integer(0)],
        [sp.Integer(0), sp.Integer(1), sp.Integer(0)],
        [sp.Integer(0), sp.Integer(0), sp.Integer(1)],
    ]
    a1, a2, a3 = anchor_indices
    d12 = [coords[a2][k] - coords[a1][k] for k in range(3)]
    d13 = [coords[a3][k] - coords[a1][k] for k in range(3)]
    d23 = [coords[a3][k] - coords[a2][k] for k in range(3)]

    dirs_v1 = list(basis)

    dirs_v2 = basis[:2]
    for b_pair in itertools.combinations(basis, 2):
        mat2 = sp.Matrix([d12, b_pair[0], b_pair[1]])
        if sp.simplify(mat2.det()) != 0:
            dirs_v2 = list(b_pair)
            break

    dirs_v3 = [basis[0]]
    for b_vec in basis:
        mat3 = sp.Matrix([d13, d23, b_vec])
        if sp.simplify(mat3.det()) != 0:
            dirs_v3 = [b_vec]
            break

    return [dirs_v1, dirs_v2, dirs_v3]


def exact_tied_rigidity_matrix(
    G: nx.Graph,
    p: Sequence[Sequence],
    anchors: tuple = (0, 1, 2),
) -> tuple[sp.Matrix, sp.Matrix]:
    """Build exact 3n x 3n tied-down matrix R(G, p; T) and 9x9 anchor matrix R(K3, p; T).

    Follows Section 2.2 of arXiv:2612.01128v2: det R(G, p; T) = +/- Q_T(p, x) * P_G(p),
    where Q_T(p, x) = det R(K3, p; T).
    """
    nodes = sorted(G.nodes())
    n = len(nodes)
    coords = to_exact_coords(p)
    if len(coords) != n:
        raise ValueError(f"Expected {n} vertex coordinates, got {len(coords)}.")

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    anchor_indices = (node_to_idx[anchors[0]], node_to_idx[anchors[1]], node_to_idx[anchors[2]])
    anchor_dirs = _choose_tie_down_directions(coords, anchor_indices)

    R_base = exact_rigidity_matrix(G, coords)
    tie_rows = []
    for a_idx, dirs in zip(anchor_indices, anchor_dirs):
        for vec in dirs:
            row = [sp.Integer(0)] * (3 * n)
            for k in range(3):
                row[3 * a_idx + k] = vec[k]
            tie_rows.append(row)

    R_tied = R_base.col_join(sp.Matrix(tie_rows))

    # Build 9x9 R(K3, p; T) on the 3 anchor vertices to verify Q_T != 0.
    k3 = nx.complete_graph(3)
    k3_coords = [coords[idx] for idx in anchor_indices]
    R_k3_base = exact_rigidity_matrix(k3, k3_coords)
    k3_tie_rows = []
    for local_i, dirs in enumerate(anchor_dirs):
        for vec in dirs:
            row = [sp.Integer(0)] * 9
            for k in range(3):
                row[3 * local_i + k] = vec[k]
            k3_tie_rows.append(row)
    R_k3_tied = R_k3_base.col_join(sp.Matrix(k3_tie_rows))

    return R_tied, R_k3_tied


def exact_is_k5_weakly_saturated(G: nx.Graph) -> bool:
    """Independent exact check for K5-weak saturation."""
    H = G.copy()
    while True:
        added = False
        for u, v in list(nx.non_edges(H)):
            common = list(nx.common_neighbors(H, u, v))
            if len(common) >= 3 and any(
                H.has_edge(a, b) and H.has_edge(b, c) and H.has_edge(a, c)
                for a, b, c in itertools.combinations(common, 3)
            ):
                H.add_edge(u, v)
                added = True
        if not added:
            break
    n = H.number_of_nodes()
    return H.number_of_edges() == n * (n - 1) // 2


def verify_graph_counterexample(G: nx.Graph, p: Sequence[Sequence] | None = None) -> dict:
    """Run independent exact checks on graph G and optional exact/rational realization p."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    m = G.number_of_edges()
    is_edge_minimal = n >= 4 and m == 3 * n - 6
    connectivity = nx.node_connectivity(G) if n >= 2 else 0
    k5_sat = exact_is_k5_weakly_saturated(G)

    if p is None:
        # Use an explicit exact integer moment-curve realization (general position in R^3).
        p_check = [[sp.Integer(i + 1), sp.Integer((i + 1) ** 2), sp.Integer((i + 1) ** 3)] for i in range(n)]
    else:
        p_check = to_exact_coords(p)

    min_det = exact_min_tetrahedron_det(p_check)
    in_general_pos = bool(sp.simplify(min_det) != 0)
    anchors = (nodes[0], nodes[1], nodes[2])
    R_tied, R_k3_tied = exact_tied_rigidity_matrix(G, p_check, anchors=anchors)
    q_t_nonzero = bool(sp.simplify(R_k3_tied.det()) != 0)
    is_rigid = bool(is_edge_minimal and q_t_nonzero and sp.simplify(R_tied.det()) != 0)

    return {
        "n": n,
        "edges": m,
        "is_edge_minimal": is_edge_minimal,
        "node_connectivity": connectivity,
        "is_k5_weakly_saturated": k5_sat,
        "in_general_position": in_general_pos,
        "min_det": str(min_det),
        "q_t_nonzero": q_t_nonzero,
        "is_infinitesimally_rigid": is_rigid,
    }
