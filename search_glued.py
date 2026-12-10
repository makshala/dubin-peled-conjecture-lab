"""Exhaustive targeted 3-separator gluing search for n=9 ((5,7)+(6,6)) and n=10 ((6,7))."""

import json
import time
from pathlib import Path

import networkx as nx
from joblib import Parallel, delayed
from tqdm import tqdm

from run_search import (
    DET_TOL,
    STAGE1_STARTS,
    STAGE2_STARTS,
    SV_TOL,
    _evaluate_candidate,
    _filter_parallel,
)
from src.generators import (
    _deduplicate_isomorphic,
    generate_minimally_3_rigid,
    glue_on_3_separator,
)
from verify_counterexample import verify_graph_counterexample


def _glue_pairs_parallel(
    by_n: dict[int, list[nx.Graph]],
    size_pairs: tuple[tuple[int, int], ...],
    desc: str,
) -> list[nx.Graph]:
    """Exhaustively glue all pairs of minimally 3-rigid graphs along incomplete 3-separators."""
    pairs = [
        (g1, g2)
        for n1, n2 in size_pairs
        for g1 in by_n[n1]
        for g2 in by_n[n2]
    ]
    glued_lists = list(
        tqdm(
            Parallel(n_jobs=-1, return_as="generator")(
                delayed(glue_on_3_separator)(g1, g2) for g1, g2 in pairs
            ),
            total=len(pairs),
            desc=desc,
        )
    )
    return _deduplicate_isomorphic([g for sublist in glued_lists for g in sublist])


def run_glued_search(output_path: Path = Path("data/glued_search_results.json")) -> dict:
    """Run exhaustive 3-separator gluing search for n=9 and n=10 and save JSON metrics."""
    t_total_start = time.perf_counter()
    by_n = generate_minimally_3_rigid(7)

    configs = [
        (9, ((5, 7), (6, 6)), "n=9 gluing (5,7)+(6,6)"),
        (10, ((6, 7),), "n=10 gluing (6,7)"),
    ]

    results_by_n: dict[str, dict] = {}
    for n, size_pairs, desc in configs:
        t_n_start = time.perf_counter()
        glued_graphs = _glue_pairs_parallel(by_n, size_pairs, desc)
        candidates = _filter_parallel(glued_graphs, n)

        evaluations: list[dict] = []
        if candidates:
            evaluations = list(
                tqdm(
                    Parallel(n_jobs=-1, return_as="generator")(
                        delayed(_evaluate_candidate)(idx, list(G.edges()), n)
                        for idx, G in enumerate(candidates)
                    ),
                    total=len(candidates),
                    desc=f"n={n} glued flex search",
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
            "size_pairs": [list(p) for p in size_pairs],
            "total_glued_minimally_3_rigid": len(glued_graphs),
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
            f"n={n} (glued {size_pairs}): glued={len(glued_graphs)}, "
            f"candidates={len(candidates)}, flex1={flex_stage1}, flex2={flex_stage2}, "
            f"survivors={len(survivors)}, time={runtime_n:.2f}s"
        )

    summary = {
        "stage1_starts": STAGE1_STARTS,
        "stage2_starts": STAGE2_STARTS,
        "sv_tol": SV_TOL,
        "det_tol": DET_TOL,
        "total_runtime_seconds": round(time.perf_counter() - t_total_start, 3),
        "results_by_n": results_by_n,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    run_glued_search()
