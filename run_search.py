"""Parallel counterexample search runner for the Dubin-Peled conjecture (n = 6..9)."""

import json
import time
from pathlib import Path

import networkx as nx
from joblib import Parallel, delayed
from tqdm import tqdm

from src.flex_search import find_flexible_realization
from src.generators import (
    _deduplicate_isomorphic,
    filter_candidates,
    generate_minimally_3_rigid,
    glue_on_3_separator,
    henneberg_step,
)
from verify_counterexample import verify_graph_counterexample

STAGE1_STARTS = 80
STAGE2_STARTS = 500
SV_TOL = 1e-8
DET_TOL = 1e-3
N9_HENNEBERG_PARENT_CAP = 25


def _is_candidate_graph(edges: list[list[int]], n: int) -> bool:
    """Check Lemma 3.1 connectivity (== 3) and non-K5-weak-saturation."""
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from((int(u), int(v)) for u, v in edges)
    return len(filter_candidates([G])) == 1


def _evaluate_candidate(idx: int, edges: list[tuple[int, int]], n: int) -> dict:
    """Run two-stage flexibility search (80 then 500 starts) on one candidate graph."""
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)

    stage1 = find_flexible_realization(
        G,
        n_starts=STAGE1_STARTS,
        sv_tol=SV_TOL,
        det_tol=DET_TOL,
        seed=1000 + idx,
        stop_on_success=True,
    )
    if stage1["found"]:
        return {
            "index": idx,
            "edges": [[int(u), int(v)] for u, v in sorted(G.edges())],
            "status": "flexible_stage1",
            "sigma_min": float(stage1["sigma_min"]),
            "min_det": float(stage1["min_det"]),
            "trials_run": int(stage1["trials_run"]),
        }

    stage2 = find_flexible_realization(
        G,
        n_starts=STAGE2_STARTS,
        sv_tol=SV_TOL,
        det_tol=DET_TOL,
        seed=2000 + idx,
        stop_on_success=True,
    )
    status = "flexible_stage2" if stage2["found"] else "surviving_candidate"
    return {
        "index": idx,
        "edges": [[int(u), int(v)] for u, v in sorted(G.edges())],
        "status": status,
        "sigma_min": float(stage2["sigma_min"]),
        "min_det": float(stage2["min_det"]),
        "trials_run": STAGE1_STARTS + int(stage2["trials_run"]),
    }


def _generate_n9_capped(by_n: dict[int, list[nx.Graph]]) -> list[nx.Graph]:
    """Generate n=9 minimally 3-rigid graphs via (5,7)+(6,6) 3-separator gluing and capped Henneberg."""
    glue_pairs = [
        (g1, g2)
        for n1, n2 in ((5, 7), (6, 6))
        for g1 in by_n[n1]
        for g2 in by_n[n2]
    ]
    glued_lists = list(
        tqdm(
            Parallel(n_jobs=-1, return_as="generator")(
                delayed(glue_on_3_separator)(g1, g2) for g1, g2 in glue_pairs
            ),
            total=len(glue_pairs),
            desc="n=9 3-sep gluing",
        )
    )
    glued_all = [g for sublist in glued_lists for g in sublist]

    parents_8 = by_n[8]
    step = max(1, len(parents_8) // N9_HENNEBERG_PARENT_CAP)
    sampled_parents = parents_8[::step][:N9_HENNEBERG_PARENT_CAP]
    hen_lists = list(
        tqdm(
            Parallel(n_jobs=-1, return_as="generator")(
                delayed(henneberg_step)([parent]) for parent in sampled_parents
            ),
            total=len(sampled_parents),
            desc="n=9 Henneberg (capped)",
        )
    )
    hen_all = [g for sublist in hen_lists for g in sublist]
    return _deduplicate_isomorphic(glued_all + hen_all)


def _filter_parallel(graphs: list[nx.Graph], n: int) -> list[nx.Graph]:
    """Filter candidates in parallel using Lemma 3.1 connectivity and K5-weak saturation."""
    edge_lists = [[[int(u), int(v)] for u, v in G.edges()] for G in graphs]
    flags = list(
        tqdm(
            Parallel(n_jobs=-1, return_as="generator")(
                delayed(_is_candidate_graph)(edges, n) for edges in edge_lists
            ),
            total=len(edge_lists),
            desc=f"n={n} filtering",
        )
    )
    return [G for G, keep in zip(graphs, flags) if keep]


def run_pipeline(output_path: Path = Path("data/search_results.json")) -> dict:
    """Execute the full search for n=6..9 and save structured metrics to JSON."""
    t_total_start = time.perf_counter()
    by_n = generate_minimally_3_rigid(8)
    by_n[9] = _generate_n9_capped(by_n)

    results_by_n: dict[str, dict] = {}
    for n in (6, 7, 8, 9):
        t_n_start = time.perf_counter()
        graphs = by_n[n]
        candidates = _filter_parallel(graphs, n) if n >= 8 else filter_candidates(graphs)

        evaluations: list[dict] = []
        if candidates:
            evaluations = list(
                tqdm(
                    Parallel(n_jobs=-1, return_as="generator")(
                        delayed(_evaluate_candidate)(idx, list(G.edges()), n)
                        for idx, G in enumerate(candidates)
                    ),
                    total=len(candidates),
                    desc=f"n={n} flex search",
                )
            )

        flex_stage1 = sum(1 for item in evaluations if item["status"] == "flexible_stage1")
        flex_stage2 = sum(1 for item in evaluations if item["status"] == "flexible_stage2")
        survivors = [item for item in evaluations if item["status"] == "surviving_candidate"]

        for surv in survivors:
            G_surv = nx.Graph()
            G_surv.add_nodes_from(range(n))
            G_surv.add_edges_from((u, v) for u, v in surv["edges"])
            surv["symbolic_verification"] = verify_graph_counterexample(G_surv)

        runtime_n = time.perf_counter() - t_n_start
        results_by_n[str(n)] = {
            "n": n,
            "total_minimally_3_rigid": len(graphs),
            "filtered_candidates": len(candidates),
            "flexible_stage1": flex_stage1,
            "flexible_stage2": flex_stage2,
            "flexible_total": flex_stage1 + flex_stage2,
            "surviving_candidates": len(survivors),
            "runtime_seconds": round(runtime_n, 3),
            "survivors": survivors,
            "candidates": evaluations,
        }
        print(
            f"n={n}: total={len(graphs)}, candidates={len(candidates)}, "
            f"flex1={flex_stage1}, flex2={flex_stage2}, survivors={len(survivors)}, "
            f"time={runtime_n:.2f}s"
        )

    summary = {
        "stage1_starts": STAGE1_STARTS,
        "stage2_starts": STAGE2_STARTS,
        "sv_tol": SV_TOL,
        "det_tol": DET_TOL,
        "n9_henneberg_parent_cap": N9_HENNEBERG_PARENT_CAP,
        "total_runtime_seconds": round(time.perf_counter() - t_total_start, 3),
        "results_by_n": results_by_n,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_pipeline()
