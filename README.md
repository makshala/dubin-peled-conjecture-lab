# Computational Search for Counterexamples to the Dubin–Peled Conjecture ($d = 3$)

A computational rigidity-theory laboratory investigating the **Dubin–Peled Conjecture** (Oren Dubin & Yuval Peled, Dec 2026, [arXiv:2612.01128v2](https://arxiv.org/abs/2612.01128v2)) in dimension $d = 3$.

## Conjecture Statement ($d = 3$)

> Every minimally $3$-rigid graph $G = (V, E)$ on $n \ge 4$ vertices whose **every** general-position realization in $\mathbb{R}^3$ is infinitesimally rigid is $K_5$-weakly saturated.

Equivalently, a counterexample in $\mathbb{R}^3$ would be a graph $G$ with $|E| = 3n - 6$ and generic rigidity rank $3n - 6$ that fails to saturate to $K_n$ under $K_5$-weak saturation (iteratively adding a non-edge $uv$ whenever $u, v$ share at least $3$ common neighbors inducing a $K_3$), while admitting **no** flexible realization in general position (no $4$ coplanar vertices).

## Methodology & Structural Ingredients

1. **Rigidity & General Position (`src/rigidity.py`):**
   - Constructs the $|E| \times 3n$ 3D rigidity matrix $R(G, p)$, computes its SVD singular values and matrix rank, and verifies general position via the minimum absolute $4 \times 4$ homogeneous determinant $|\det([p_i, 1; p_j, 1; p_k, 1; p_l, 1])| = 6\,V_{\text{tet}}$ across all $\binom{n}{4}$ vertex $4$-tuples.
2. **Exact $K_5$-Weak Saturation (`src/saturation.py`):**
   - Computes the $K_5$-weak saturation closure by iteratively adding missing edges $uv$ that complete a $K_5$ with three mutually adjacent common neighbors.
3. **Candidate Generation & Structural Filters (`src/generators.py`):**
   - Generates non-isomorphic minimally $3$-rigid graphs via $\mathbb{R}^3$ Henneberg Type I ($0$-extension) and Type II ($1$-extension) moves together with targeted $3$-separator gluing.
   - **Lemma 3.1 Filter:** Discards every graph on $n \ge 5$ vertices with `nx.node_connectivity(G) != 3`, since every $4$-connected minimally $3$-rigid graph admits a flexible (even universally rigid) general-position realization in $\mathbb{R}^3$.
   - **Section 4.2 Incomplete $3$-Separator Gluing (`glue_on_3_separator`):** Constructs graphs on $n = n_1 + n_2 - 3$ vertices by gluing minimally $3$-rigid components $G_1, G_2$ along $3$-vertex separators $S = \{x, y, z\}$ satisfying $E(G_1[S]) \cup E(G_2[S]) = K_3$ and $|E(G_1[S]) \cap E(G_2[S])| < 3$, directly targeting the configurations where planar-style inductive allocation fails.
4. **Blind Flexibility Discovery (`src/flex_search.py`):**
   - Multistart `scipy.optimize.minimize(..., method="BFGS", jac=True)` minimizing $\sigma_{\min}^2(R(G, p_{\text{norm}})) + w \sum_t \max(0, \tau - |\det_t|)^2$ with exact analytic gradients over centered, RMS-normalized coordinates ($\|p_{\text{norm}}\|_F = \sqrt{n}$) to prevent scale collapse.
   - Verified blindly against the $n = 6$ Octahedron regression test (discovering flexible Bricard-type realizations in general position with $\sigma_{\min} < 10^{-8}$ and $\min|\det_4| > 10^{-3}$ from random perturbations).
5. **Independent Exact Symbolic Verification (`verify_counterexample.py`):**
   - Zero-`float64` SymPy implementation constructing the $3n \times 3n$ tied-down rigidity matrix $R(G, p; T)$ and anchor matrix $R(K_3, p; T)$ from **Section 2.2** of `arXiv:2612.01128v2`, alongside independent $K_5$-weak saturation and exact rational/symbolic $4 \times 4$ determinant checks.

## Experimental Results

All flexibility searches used a two-stage filter (`stage1_starts = 80`, `stage2_starts = 500` for any survivor, acceptance thresholds `sv_tol = 1e-8` and `det_tol = 1e-3`).

### Main Pipeline (`data/search_results.json`, `run_search.py`)

| $n$ | Scope | Minimally $3$-Rigid | Filtered Candidates (`conn=3`, non-$K_5$-sat) | Flexible (Stage 1 / 2) | Surviving Counterexamples | Runtime (s) |
|---:|---|---:|---:|---:|---:|---:|
| 6 | Exhaustive | 4 | 0 | 0 / 0 | **0** | 0.002 |
| 7 | Exhaustive | 26 | 3 | 3 / 0 | **0** | 1.329 |
| 8 | Exhaustive | 374 | 83 | 83 / 0 | **0** | 9.052 |
| 9 | Glued `(5,7)+(6,6)` + 25 Henneberg parents | 5,636 | 1,958 | 1,958 / 0 | **0** | 219.494 |

### Targeted Incomplete $3$-Separator Gluing (`data/glued_search_results.json`, `search_glued.py`)

| $n$ | Gluing Pairs | Glued Minimally $3$-Rigid | Filtered Candidates | Flexible (Stage 1 / 2) | Surviving Counterexamples | Runtime (s) |
|---:|---|---:|---:|---:|---:|---:|
| 9 | `(5,7)` + `(6,6)` (exhaustive, all 26 `n=7` parents) | 1,832 | 539 | 539 / 0 | **0** | 72.910 |
| 10 | `(6,7)` (exhaustive across all $4 \times 26 = 104$ pairs) | 17,670 | 5,828 | 5,828 / 0 | **0** | 979.671 |

**Outcome:** Every filtered candidate across $n \le 8$ (exhaustive), the $n = 9$ combined run, and all exhaustive `(5,7)+(6,6)` ($n=9$) and `(6,7)` ($n=10$) incomplete $3$-separator gluings admitted a flexible realization in general position within Stage 1 (`n_starts = 80`), leaving **0 surviving counterexamples**.

## Reproduction

Run all commands using the project virtual environment:

```powershell
# 1. Run the full unit, regression, blind Bricard, and SymPy verification suite
.venv/Scripts/pytest.exe -v

# 2. Run the main parallel search pipeline (n = 6..9 -> data/search_results.json)
.venv/Scripts/python.exe run_search.py

# 3. Run the exhaustive 3-separator gluing search (n = 9, 10 -> data/glued_search_results.json)
.venv/Scripts/python.exe search_glued.py
```

### Programmatic Symbolic Verification (`verify_counterexample.py`)

```python
import networkx as nx
import sympy as sp
from verify_counterexample import (
    exact_min_tetrahedron_det,
    exact_tied_rigidity_matrix,
    verify_graph_counterexample,
)

G = nx.octahedral_graph()
p_bricard = [
    [sp.Rational(1), sp.Rational(1, 5), sp.Rational(3, 10)],
    [sp.Rational(3, 10), sp.Rational(11, 10), sp.Rational(7, 5)],
    [sp.Rational(-4, 5), sp.Rational(7, 10), sp.Rational(5, 2)],
    [sp.Rational(4, 5), sp.Rational(-7, 10), sp.Rational(5, 2)],
    [sp.Rational(-3, 10), sp.Rational(-11, 10), sp.Rational(7, 5)],
    [sp.Rational(-1), sp.Rational(-1, 5), sp.Rational(3, 10)],
]

R_tied, R_k3_tied = exact_tied_rigidity_matrix(G, p_bricard, anchors=(0, 1, 2))
assert R_k3_tied.det() != 0            # Non-vanishing tie-down factor Q_T
assert R_tied.det() == 0               # Exact rank deficiency (flexible)
assert exact_min_tetrahedron_det(p_bricard) > 0  # Strict general position

report = verify_graph_counterexample(G, p_bricard)
print(report)
```

## Repository Structure

- `src/rigidity.py` — 3D rigidity matrix, SVD singular values, rank, and $4 \times 4$ tetrahedron determinant checks.
- `src/saturation.py` — Exact $K_5$-weak saturation closure.
- `src/generators.py` — Henneberg Type I & II moves, Section 4.2 $3$-separator gluing, and Lemma 3.1 / saturation filters.
- `src/flex_search.py` — Analytic-gradient multistart BFGS flexibility optimizer.
- `run_search.py` — Parallel search campaign for $n = 6..9$ (`data/search_results.json`).
- `search_glued.py` — Exhaustive $3$-separator gluing search for $n = 9, 10$ (`data/glued_search_results.json`).
- `verify_counterexample.py` — Independent exact SymPy tied-down rigidity and saturation verifier.
- `tests/` — TDD test suite (`test_octahedron.py`, `test_flex_search.py`, `test_symbolic_verification.py`).
