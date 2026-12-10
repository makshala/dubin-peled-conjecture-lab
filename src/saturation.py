"""Exact K5-weak saturation closure for simple undirected graphs."""

import itertools

import networkx as nx


def _contains_triangle(G: nx.Graph, vertices: list) -> bool:
    """Return True if any 3 vertices in the list induce a K3 triangle in G."""
    return any(
        G.has_edge(a, b) and G.has_edge(b, c) and G.has_edge(a, c)
        for a, b, c in itertools.combinations(vertices, 3)
    )


def k5_weak_saturation_closure(G: nx.Graph) -> nx.Graph:
    """Iteratively add non-edges uv sharing 3 common neighbors forming a K3."""
    H = G.copy()
    while True:
        to_add = []
        for u, v in nx.non_edges(H):
            common = list(nx.common_neighbors(H, u, v))
            if len(common) >= 3 and _contains_triangle(H, common):
                to_add.append((u, v))
        if not to_add:
            break
        H.add_edges_from(to_add)
    return H


def is_k5_weakly_saturated(G: nx.Graph) -> bool:
    """Return True iff K5-weak saturation closure of G is the complete graph K_n."""
    n = G.number_of_nodes()
    closure = k5_weak_saturation_closure(G)
    return closure.number_of_edges() == n * (n - 1) // 2
