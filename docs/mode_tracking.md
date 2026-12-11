# Mode and branch identification: which method does what

Module: [`src/eigenvalues/mode_tracking.py`](../src/eigenvalues/mode_tracking.py)

When a fixed point is continued to a saddle-node, three different questions get
asked and usually conflated:

1. **Which eigenvalue branch reaches zero?** — a question about the Jacobian `J`.
2. **What does the critical eigenvector look like?** — a question about `L(θ*)`.
3. **Which base-state mode *is* it?** — only well posed in an orthogonal basis.

They need different tools, and using the wrong one produces confident, wrong
answers. This page says which to use.

---

## Summary

| method | function | answers | safe to use? |
|---|---|---|---|
| Non-normality index | `non_normality_index` | *Can I trust overlap tracking at all?* | always — run it first |
| Jacobian branch tracking | `track_jacobian_branches` | (1) branch continuity | **only if the index is small.** It is not, on PanTaGruEl |
| Biorthogonal expansion | `biorthogonal_expansion` | (3) which base mode, deconvolved | yes, and it reports when the answer is "none" |
| Laplacian mode scan | `laplacian_mode_scan` | (2) and (3) | **yes — this is the recommended one** |

**Short version:** use `laplacian_mode_scan` for anything about mode identity.
Use Jacobian branches only to locate the Belyakov–Devaney transition and the
saddle-node.

---

## Why the obvious method fails

`J` is **not normal**. Its right eigenvectors are not orthogonal, so
`|⟨v_a, v_b⟩|` between *different* modes is not small, and matching consecutive
sweep samples by that overlap can lock onto the wrong branch while reporting a
near-perfect score.

On the stored PanTaGruEl runs, among the 12 slowest base-state modes:

```
non_normality_index(V0, ev0, k=12)  ->  0.682
```

That is the largest off-diagonal overlap between distinct modes. Against that
floor, a tracker reporting per-step overlaps of 0.96–1.00 is not evidence of
anything, and an overlap of 0.40 with a candidate parent is not evidence
against it.

Two failures this actually caused, both found by re-running:

- A tracker with median per-step overlap **1.0000** across 1146 converged
  states concluded the destabilising branch traced back to the base-state
  inter-area pair. Direct base↔final comparison, the Laplacian scan, and the
  biorthogonal expansion all contradict it.
- The same tracker on a heterogeneous toy chain returned a **different answer
  on a second run** of identical code, because `np.linalg.eig` ordering plus
  near-ties in the assignment are not reproducible.

A third, separate trap: seeding branches by "smallest `|Im λ|`" selects the
**real** eigenvalues first, since their `|Im|` is numerical noise (`~1e-17`) and
their relative order is arbitrary. `track_jacobian_branches(seed='slowest')`
restricts to genuinely oscillatory modes for this reason.

---

## The methods

### `non_normality_index(eigvecs, eigvals=None, k=12)`

Largest off-diagonal `|⟨v_a, v_b⟩|` among the `k` slowest modes. Zero for a
normal operator. **Run this before trusting any overlap-based result.**

### `track_jacobian_branches(files, k_branches=6, seed='slowest')`

Follows branches across samples by Hungarian assignment on right-eigenvector
overlap. Returns `(trajectory, values, worst_overlap)`.

*Valid for:* locating where a complex pair merges on the real axis (BD) and
where a branch approaches zero (SN).
*Not valid for:* "the mode that went critical started as X". Check
`worst_overlap`, but remember it is measured against a floor of 0.68 here.

### `biorthogonal_expansion(base_eigvecs, vector)`

Least-squares — i.e. dual-basis — coefficients of a mode in the base-mode
basis, plus the relative residual outside their span. This is the correct way
to ask "how much of base mode *a* is in *x*" when the basis is not orthogonal;
raw overlaps double-count.

The residual is the useful part: if it is large, the mode is not in the span of
the stored base modes at all and has no parent among them.

### `laplacian_mode_scan(state_files, nodes, lines, k=6)` — recommended

`L(θ*)` is **symmetric**, so its eigenvectors are orthogonal and its ordering is
unambiguous. Per sample it returns `lambda2`, `overlap_with_base_u2`,
`best_base_mode`, `min_weight`, `n_negative_lines`, `max_abs_dtheta` and
`critical_line`.

This is the diagnostic that identifies the failure, and the saddle-node is
`lambda2 → 0` by definition of the fold.

---

## What the recommended method shows on the EU runs

One-sided Balkan injection, full EU (`eu_redisp_incr_BA_ME_RS_BG_GR_one_side_deltaP`):

| ΔP | λ₂ | ⟨u₂, u₂ᵇᵃˢᵉ⟩ | best base mode | min b·cosΔθ | lines < 0 | max\|Δθ\| |
|---|---|---|---|---|---|---|
| 0 | 0.04243 | 1.000 | 2 | +5.89 | 0 | 0.476 |
| 72.9 | 0.04221 | 0.9999 | 2 | +5.39 | 0 | 0.786 |
| 131.2 | 0.04158 | 0.9984 | 2 | +2.88 | 0 | 1.234 |
| 145.8 | 0.04099 | 0.9949 | 2 | +1.86 | 0 | 1.450 |
| 159.9 | **0.00096** | **0.404** | **3** | **−19.67** | **1** | 1.979 |

λ₂ and its eigenvector are **frozen over ~90% of the sweep**, then a different
mode takes the λ₂ slot in the last few percent. The base-state inter-area mode
never destabilises and never appreciably softens — it ends the sweep as `u₃`,
overlap 0.913 against its own base-state shape (0.948 for Poland).

The corresponding Jacobian numbers, for contrast: the critical mode's
biorthogonal residual is **0.118**, its largest single base-mode share is
**0.061**, and the three slowest base modes together carry **0.122**. There is
no parent.

**Interpretation.** A line past π/2 does *not* make `L` indefinite — `L` is a
sum of rank-one edge terms and the rest of the mesh keeps it positive
semidefinite — but the negative term `w_m (x_i − x_j)²` rewards jumping across
that corridor, creating a locally soft direction. That direction descends into
the λ₂ slot. The mode that fails is therefore not a base-state mode that
migrates towards zero, but one **created** when a single corridor's stiffness
changes sign. A tree cannot show this: it folds at the first π/2 crossing, so no
surviving fixed point ever carries a negative weight.

---

## Pitfalls when reading stored runs

1. **Filter on `converged == True`.** Samples past the fold are stored with
   `converged = False` and arbitrary residuals. The ΔP = 159.95 MW Balkan
   sample (`final_error = 8.65e-2`) shows a spurious `+0.1960` eigenvalue; the
   neighbouring Poland sample (`final_error = 3.28e+08`) shows `+9.37`. Every
   *converged* state in every run has all `Re λ < 0`, as it must at a
   saddle-node: the fixed point stays stable until it disappears.
   `run_files(..., converged_only=True)` is the default for this reason.
2. **Drop the null modes.** The global phase shift gives `J` a zero eigenvalue.
   It is not a mode, and it wins any `argmax(Re λ)` selection.
   `load_eigenpairs` removes it.
3. **The `plotgrid` phase never reaches the bifurcation.** `run_plotting_sweep`
   clamps to `< safe_max_scale`, so it stops on the safe side by construction.
4. **The `bisection` phase is not a continuation path.** It is a bracketing
   sequence; sorting by ΔP interleaves iterations. `run_files` pools all phases,
   filters, sorts and de-duplicates to recover one path — 1146 converged states
   for the Balkan run.

---

## Typical use

```python
import numpy as np
import pandas as pd
from src.eigenvalues.mode_tracking import (
    run_files, load_eigenpairs, non_normality_index,
    biorthogonal_expansion, laplacian_mode_scan)

run = '.../results/bifurcation/power/eu_redisp_incr_BA_ME_RS_BG_GR_one_side_deltaP'
nodes = pd.read_csv('states/.../nodes.csv')
lines = pd.read_csv('states/.../lines.csv')

# 0. is overlap tracking trustworthy here?
ev0, V0 = load_eigenpairs(run_files(run, 'eigenvalues')[0])
print(non_normality_index(V0, ev0))          # 0.68 -> no

# 1. the answer that is well posed
df = laplacian_mode_scan(run_files(run, 'states', stride=80), nodes, lines)

# 2. does the critical Jacobian mode have a base-mode parent?
ev1, V1 = load_eigenpairs(run_files(run, 'eigenvalues')[-1])
crit = V1[:, int(np.argmin(np.abs(ev1)))]
coeffs, residual = biorthogonal_expansion(V0, crit)
```

Related: [`paper_outline.md`](paper_outline.md) §2 and §9, and
[`src/eigenvalues/loading_margin.py`](../src/eigenvalues/loading_margin.py) for
the λ₂ / max\|Δθ\| margin curves that share the `effective_laplacian` definition.
