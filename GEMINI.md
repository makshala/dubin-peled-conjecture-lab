# Project: Computational Attack on Dubin-Peled Conjecture (arXiv:2612.01128v2)

## 1. Research Goal & Mathematical Definitions
We are searching for a counterexample (or establishing the verification boundary for small n) for the conjecture by Oren Dubin and Yuval Peled (Dec 2026) in dimension d = 3:
> Every minimally 3-rigid graph on n >= 4 vertices whose EVERY general-position realization in R^3 is infinitesimally rigid is K5-weakly saturated.

### Strict Conditions (DO NOT SIMPLIFY):
1. **Minimal 3-rigidity:** Graph G=(V,E) has |V|=n, |E|=3n-6, and its rigidity matrix R(G, p) of size (3n-6) x 3n has rank(R) = 3n-6 for random coordinates p in R^(3n).
2. **Not K5-weakly saturated:** Iteratively adding edges uv (when non-adjacent vertices u, v share at least 3 common neighbors forming a K3 triangle) stops before reaching the complete graph K_n.
3. **General Position in R^3:** No 4 vertices lie on a single plane (all 4x4 tetrahedron volume determinants are non-zero).
4. **CRITICAL REGRESSION TEST (Octahedron, n=6, |E|=12):**
   - Octahedron satisfies (1) and (2), so it MUST pass the initial candidate filter.
   - Octahedron is NOT a counterexample because flexible Bricard octahedra exist in general position (no coplanar 4-tuples) where rank(R(G, p)) < 12. The flexibility optimizer must find such a realization and reject the octahedron.

## 2. Structural Insights from Full Paper (arXiv:2612.01128v2)
- **Lemma 3.1 (Connectivity Filter):** Every minimally 3-rigid graph on n >= 5 vertices whose general-position realizations are all infinitesimally rigid MUST have vertex-connectivity equal to 3 (`nx.node_connectivity(G) == 3`). Any 4-connected graph (such as the octahedron for n=6) admits a flexible general-position realization and must be discarded immediately after passing the octahedron unit test.
- **Section 4.2 (Candidate Construction Strategy):** The planar inductive proof breaks down in R^3 ONLY when a 3-vertex separator S = {x, y, z} induces fewer than 3 edges (1, 2, or 3 edges missing on S). Generators in `src/generators.py` should specifically construct graphs by gluing smaller pieces along a 3-vertex separator S with an incomplete induced subgraph G[S].

## 3. Repository Architecture
- `src/rigidity.py` — build rigidity matrix R(G, p), compute smallest singular value sigma_min (SVD), matrix rank, and minimum 4x4 determinant across all 4-tuples.
- `src/saturation.py` — exact K5-weak saturation algorithm.
- `src/generators.py` — generate unique minimally 3-rigid graphs with vertex-connectivity 3 (Henneberg type I & II moves in R^3 + 3-separator gluing).
- `src/flex_search.py` — multistart numerical optimizer (`scipy.optimize`) searching for flexible realizations in general position.
- `tests/test_octahedron.py` — regression test verifying octahedron (n=6) and flexible Bricard octahedron.
- `verify_counterexample.py` — independent verification script (including exact rational/symbolic check via `sympy`).

## 4. Engineering Rules (Karpathy-Style Coding Discipline)
1. **Think and ask before coding:** If any mathematical assumption or optimization parameter is ambiguous, state it and ask before writing code. Do not guess.
2. **Surgical Simplicity:** Write clean, flat functions using `numpy`, `scipy`, and `networkx`. Zero unnecessary factory classes, abstract wrappers, or boilerplate files.
3. **No Drive-By Edits:** Modify only the files specified in the current task. Do not refactor working code from previous steps unless explicitly requested.
4. **Goal-Driven Execution:** Define measurable success criteria (e.g., "pytest passes, sigma_min < 1e-10, min tetrahedron volume > 1e-3").
5. **Language Standard:** Write ALL code, variable/function names, docstrings, code comments, commit messages, and documentation (including `README.md`) strictly in English. Write chat explanations and responses addressed directly to me in Polish (without Polish diacritics).

## 5. Workflow (Superpowers TDD Protocol)
1. **Planning:** Break down each module into small steps and present a short plan before writing code.
2. **Red-Green-Refactor (Strict TDD):**
   - **RED:** Write the test in `tests/` first (e.g., `test_octahedron.py`) and run `.venv/Scripts/pytest.exe` to confirm failure.
   - **GREEN:** Write minimal code in `src/` to make the test pass.
   - **REFACTOR:** Clean up and re-run `.venv/Scripts/pytest.exe`.
3. **Python Execution:** Always run scripts and tests using the local virtual environment: `.venv/Scripts/python.exe` and `.venv/Scripts/pytest.exe`.
4. **No Premature Claims:** Never claim a counterexample is found before running 500 multistart numerical optimization trials AND symbolic verification in `SymPy`.