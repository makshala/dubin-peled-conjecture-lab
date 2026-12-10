"""Multistart numerical flexibility search in general position via analytic BFGS."""

import itertools

import networkx as nx
import numpy as np
from scipy.optimize import minimize

from src.rigidity import min_singular_value, min_tetrahedron_det, rigidity_matrix


def _normalize_rms(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Center coords at origin and scale to RMS radius 1 (||p||_F = sqrt(n))."""
    n = coords.shape[0]
    p_c = coords - coords.mean(axis=0)
    norm = float(np.linalg.norm(p_c))
    if norm < 1e-12:
        raise ValueError("Degenerate coordinate collapse during RMS normalization.")
    scale = float(np.sqrt(n)) / norm
    return p_c * scale, p_c, norm


def _objective_and_grad(
    x: np.ndarray,
    n: int,
    edges: np.ndarray,
    tuples: np.ndarray,
    det_floor: float,
    penalty_weight: float,
) -> tuple[float, np.ndarray]:
    """Evaluate sigma_min^2 + C^1 determinant penalty and its exact analytic gradient."""
    p_raw = x.reshape(n, 3)
    p_c = p_raw - p_raw.mean(axis=0)
    norm = float(np.linalg.norm(p_c))
    if norm < 1e-12:
        return 1e6, np.zeros_like(x)
    scale = float(np.sqrt(n)) / norm
    p = p_c * scale

    m = len(edges)
    R = np.zeros((m, 3 * n), dtype=float)
    diffs = p[edges[:, 0]] - p[edges[:, 1]]
    rows = np.arange(m)
    R[rows, 3 * edges[:, 0]] = diffs[:, 0]
    R[rows, 3 * edges[:, 0] + 1] = diffs[:, 1]
    R[rows, 3 * edges[:, 0] + 2] = diffs[:, 2]
    R[rows, 3 * edges[:, 1]] = -diffs[:, 0]
    R[rows, 3 * edges[:, 1] + 1] = -diffs[:, 1]
    R[rows, 3 * edges[:, 1] + 2] = -diffs[:, 2]

    U, s, Vt = np.linalg.svd(R, full_matrices=False)
    sv = float(s[-1])
    u_min = U[:, -1]
    v_min = Vt[-1].reshape(n, 3)

    grad_p = np.zeros_like(p)
    edge_contrib = (2.0 * sv * u_min)[:, None] * (v_min[edges[:, 0]] - v_min[edges[:, 1]])
    np.add.at(grad_p, edges[:, 0], edge_contrib)
    np.add.at(grad_p, edges[:, 1], -edge_contrib)
    val = sv**2

    # Evaluate 4x4 homogeneous determinants via scalar triple products.
    p0 = p[tuples[:, 0]]
    v1 = p[tuples[:, 1]] - p0
    v2 = p[tuples[:, 2]] - p0
    v3 = p[tuples[:, 3]] - p0
    c23 = np.cross(v2, v3)
    dets = np.einsum("ij,ij->i", v1, c23)
    abs_dets = np.abs(dets)
    mask = abs_dets < det_floor

    if np.any(mask):
        viol = det_floor - abs_dets[mask]
        val += penalty_weight * float(np.sum(viol**2))
        sgn = np.where(dets[mask] >= 0.0, 1.0, -1.0)
        factor = -2.0 * penalty_weight * viol * sgn
        g1 = factor[:, None] * c23[mask]
        g2 = factor[:, None] * np.cross(v3[mask], v1[mask])
        g3 = factor[:, None] * np.cross(v1[mask], v2[mask])
        g0 = -(g1 + g2 + g3)
        idx = tuples[mask]
        np.add.at(grad_p, idx[:, 0], g0)
        np.add.at(grad_p, idx[:, 1], g1)
        np.add.at(grad_p, idx[:, 2], g2)
        np.add.at(grad_p, idx[:, 3], g3)

    grad_pc = scale * (grad_p - np.sum(grad_p * p_c) / (norm**2) * p_c)
    grad_raw = grad_pc - grad_pc.mean(axis=0)
    return float(val), grad_raw.ravel()


def find_flexible_realization(
    G: nx.Graph,
    n_starts: int = 50,
    sv_tol: float = 1e-8,
    det_tol: float = 1e-3,
    det_floor: float = 0.05,
    penalty_weight: float = 10.0,
    maxiter: int = 500,
    seed: int = 0,
    stop_on_success: bool = True,
) -> dict:
    """Search for a rank-deficient general-position realization of G in R^3."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    if n < 4:
        raise ValueError("At least 4 vertices are required for 3D general-position search.")
    if n_starts < 1:
        raise ValueError("n_starts must be at least 1.")

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edges = np.array([(node_to_idx[u], node_to_idx[v]) for u, v in G.edges()], dtype=int)
    rng = np.random.default_rng(seed)

    if len(edges) == 0:
        p0, _, _ = _normalize_rms(rng.normal(size=(n, 3)))
        return {
            "coords": p0,
            "sigma_min": 0.0,
            "min_det": min_tetrahedron_det(p0),
            "found": min_tetrahedron_det(p0) > det_tol,
            "trials_run": 1,
        }

    tuples = np.array(list(itertools.combinations(range(n), 4)), dtype=int)
    best_valid: dict | None = None
    best_fallback: dict | None = None

    for trial in range(1, n_starts + 1):
        x0 = rng.normal(size=3 * n)
        res = minimize(
            _objective_and_grad,
            x0,
            args=(n, edges, tuples, det_floor, penalty_weight),
            jac=True,
            method="BFGS",
            options={"gtol": 1e-9, "maxiter": maxiter},
        )
        p_opt, _, _ = _normalize_rms(res.x.reshape(n, 3))
        sv = min_singular_value(rigidity_matrix(G, p_opt))
        md = min_tetrahedron_det(p_opt)
        found = bool(sv < sv_tol and md > det_tol)

        candidate = {
            "coords": p_opt,
            "sigma_min": sv,
            "min_det": md,
            "found": found,
            "trials_run": trial,
        }
        if md > det_tol and (best_valid is None or sv < best_valid["sigma_min"]):
            best_valid = candidate
        if best_fallback is None or sv < best_fallback["sigma_min"]:
            best_fallback = candidate

        if stop_on_success and found:
            return candidate

    return best_valid if best_valid is not None else best_fallback
