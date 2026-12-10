"""Minimally 3-rigid graph generators via Henneberg moves and 3-separator gluing."""

import itertools

import networkx as nx
import numpy as np

from src.rigidity import rigidity_matrix, rigidity_rank
from src.saturation import is_k5_weakly_saturated


def is_minimally_3_rigid(G: nx.Graph, seed: int = 12345) -> bool:
    """Return True if |E| == 3n - 6 and a generic realization has rank 3n - 6."""
    n = G.number_of_nodes()
    if n < 4 or G.number_of_edges() != 3 * n - 6:
        return False
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 3))
    R = rigidity_matrix(G, p)
    return rigidity_rank(R) == 3 * n - 6


def _relabel_contiguous(G: nx.Graph) -> nx.Graph:
    """Return a copy of G with vertices relabeled to 0..n-1 in sorted order."""
    mapping = {node: idx for idx, node in enumerate(sorted(G.nodes()))}
    return nx.relabel_nodes(G, mapping, copy=True)


def _graph_bucket_key(G: nx.Graph) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute an isomorphism-invariant signature from degrees and triangle counts."""
    degrees = tuple(sorted(deg for _, deg in G.degree()))
    triangles = tuple(sorted(nx.triangles(G).values()))
    return degrees, triangles


def _deduplicate_isomorphic(graphs: list[nx.Graph]) -> list[nx.Graph]:
    """Return non-isomorphic graphs preserving first-seen order."""
    seen: dict[tuple[tuple[int, ...], tuple[int, ...]], list[nx.Graph]] = {}
    unique: list[nx.Graph] = []
    for G in graphs:
        key = _graph_bucket_key(G)
        bucket = seen.setdefault(key, [])
        if not any(nx.is_isomorphic(G, H) for H in bucket):
            bucket.append(G)
            unique.append(G)
    return unique


def henneberg_step(graphs: list[nx.Graph], seed: int = 12345) -> list[nx.Graph]:
    """Generate unique minimally 3-rigid graphs via R^3 Henneberg Type I and II moves."""
    raw: list[nx.Graph] = []
    for G in graphs:
        base = _relabel_contiguous(G)
        n = base.number_of_nodes()

        # Type I (0-extension): add degree-3 vertex adjacent to 3 existing vertices.
        for tri in itertools.combinations(range(n), 3):
            H = base.copy()
            H.add_node(n)
            H.add_edges_from((n, v) for v in tri)
            raw.append(H)

        # Type II (1-extension): subdivide edge (u, v) and connect new vertex to 2 others.
        for u, v in list(base.edges()):
            others = [x for x in range(n) if x != u and x != v]
            for a, b in itertools.combinations(others, 2):
                H = base.copy()
                H.remove_edge(u, v)
                H.add_node(n)
                H.add_edges_from((n, x) for x in (u, v, a, b))
                raw.append(H)

    unique = _deduplicate_isomorphic(raw)
    return [H for H in unique if is_minimally_3_rigid(H, seed=seed)]


def glue_on_3_separator(G1: nx.Graph, G2: nx.Graph, seed: int = 12345) -> list[nx.Graph]:
    """Glue G1 and G2 along 3-vertex separators where G[S] induces fewer than 3 edges.

    Following Section 4.2 of arXiv:2612.01128v2, edge count |E(G)| = 3n - 6 holds
    iff E(G1[S]) | E(G2[S]) = K3; we restrict to |E(G1[S]) & E(G2[S])| < 3 so the
    resulting separator S induces an incomplete subgraph in G.
    """
    g1 = _relabel_contiguous(G1)
    g2 = _relabel_contiguous(G2)
    n1 = g1.number_of_nodes()
    n2 = g2.number_of_nodes()
    pairs_3 = ((0, 1), (0, 2), (1, 2))
    raw: list[nx.Graph] = []

    for s1 in itertools.combinations(range(n1), 3):
        s1_set = set(s1)
        e1 = {(i, j) for i, j in pairs_3 if g1.has_edge(s1[i], s1[j])}

        for s2 in itertools.combinations(range(n2), 3):
            s2_set = set(s2)
            for perm in itertools.permutations(range(3)):
                e2 = {(i, j) for i, j in pairs_3 if g2.has_edge(s2[perm[i]], s2[perm[j]])}
                if len(e1 | e2) != 3 or len(e1 & e2) >= 3:
                    continue

                # Relabel g2 vertices outside s2 to disjoint indices n1 .. n1 + n2 - 4.
                map2: dict[int, int] = {s2[perm[i]]: s1[i] for i in range(3)}
                next_id = n1
                for node in range(n2):
                    if node not in s2_set:
                        map2[node] = next_id
                        next_id += 1

                H = nx.Graph()
                H.add_nodes_from(range(n1 + n2 - 3))
                H.add_edges_from((u, v) for u, v in g1.edges() if not (u in s1_set and v in s1_set))
                H.add_edges_from(
                    (map2[u], map2[v]) for u, v in g2.edges() if not (u in s2_set and v in s2_set)
                )
                H.add_edges_from((s1[i], s1[j]) for i, j in (e1 & e2))
                raw.append(H)

    unique = _deduplicate_isomorphic(raw)
    return [H for H in unique if is_minimally_3_rigid(H, seed=seed)]


def generate_minimally_3_rigid(
    max_n: int,
    include_gluing: bool = True,
    seed: int = 12345,
) -> dict[int, list[nx.Graph]]:
    """Generate non-isomorphic minimally 3-rigid graphs for n = 4..max_n."""
    if max_n < 4:
        raise ValueError("max_n must be at least 4.")

    by_n: dict[int, list[nx.Graph]] = {4: [nx.complete_graph(4)]}
    for n in range(5, max_n + 1):
        candidates = henneberg_step(by_n[n - 1], seed=seed)
        if include_gluing:
            for n1 in range(4, n - 1):
                n2 = n + 3 - n1
                if n2 < n1 or n2 not in by_n:
                    continue
                for g1 in by_n[n1]:
                    for g2 in by_n[n2]:
                        candidates.extend(glue_on_3_separator(g1, g2, seed=seed))
        by_n[n] = _deduplicate_isomorphic(candidates)
    return by_n


def filter_candidates(graphs: list[nx.Graph]) -> list[nx.Graph]:
    """Keep graphs with vertex-connectivity 3 (Lemma 3.1) that are not K5-weakly saturated."""
    return [
        G
        for G in graphs
        if nx.node_connectivity(G) == 3 and not is_k5_weakly_saturated(G)
    ]
