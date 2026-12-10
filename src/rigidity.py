"""3D bar-and-joint rigidity matrix, SVD rank checks, and general-position tests."""

import itertools

import networkx as nx
import numpy as np


def _as_coords_3d(p: np.ndarray, expected_n: int | None = None) -> np.ndarray:
    """Validate and reshape point coordinates to shape (n, 3)."""
    coords = np.asarray(p, dtype=float)
    if coords.ndim == 1:
        if coords.size % 3 != 0:
            raise ValueError(f"1D coordinate vector length must be divisible by 3, got {coords.size}.")
        coords = coords.reshape(-1, 3)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"Expected coordinate array of shape (n, 3), got {coords.shape}.")
    if expected_n is not None and coords.shape[0] != expected_n:
        raise ValueError(f"Expected coordinate array of shape ({expected_n}, 3), got {coords.shape}.")
    return coords


def rigidity_matrix(G: nx.Graph, p: np.ndarray) -> np.ndarray:
    """Construct the |E| x 3n 3D rigidity matrix R(G, p) in sorted node order."""
    nodes = sorted(G.nodes())
    n = len(nodes)
    coords = _as_coords_3d(p, expected_n=n)

    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    edges = list(G.edges())
    R = np.zeros((len(edges), 3 * n), dtype=float)

    for row, (u, v) in enumerate(edges):
        i = node_to_idx[u]
        j = node_to_idx[v]
        diff = coords[i] - coords[j]
        R[row, 3 * i : 3 * i + 3] = diff
        R[row, 3 * j : 3 * j + 3] = -diff

    return R


def rigidity_svd(R: np.ndarray) -> np.ndarray:
    """Return singular values of R in descending order."""
    R_arr = np.asarray(R, dtype=float)
    if R_arr.size == 0:
        return np.array([], dtype=float)
    return np.linalg.svd(R_arr, compute_uv=False)


def min_singular_value(R: np.ndarray) -> float:
    """Return the smallest singular value of R (or 0.0 if R is empty)."""
    sv = rigidity_svd(R)
    if sv.size == 0:
        return 0.0
    return float(sv[-1])


def rigidity_rank(R: np.ndarray, tol: float | None = None) -> int:
    """Compute matrix rank of R via numpy default tolerance or explicit SVD cutoff."""
    R_arr = np.asarray(R, dtype=float)
    if R_arr.size == 0:
        return 0
    if tol is None:
        return int(np.linalg.matrix_rank(R_arr))
    sv = rigidity_svd(R_arr)
    return int(np.sum(sv > tol))


def min_tetrahedron_det(p: np.ndarray) -> float:
    """Return min |det| of 4x4 homogeneous [x, y, z, 1] matrices over all 4-tuples.

    Note that |det| equals 6 times the corresponding tetrahedron volume.
    """
    coords = _as_coords_3d(p)

    n = coords.shape[0]
    if n < 4:
        raise ValueError("At least 4 vertices are required to evaluate 4-tuple determinants.")

    homog = np.hstack([coords, np.ones((n, 1), dtype=float)])
    tuples = np.array(list(itertools.combinations(range(n), 4)), dtype=int)
    mats = homog[tuples]
    dets = np.abs(np.linalg.det(mats))
    return float(np.min(dets))
