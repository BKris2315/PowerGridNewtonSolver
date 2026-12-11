# Power-balance modes and the common-frequency solver

This note documents a series of related changes to the bifurcation-search pipeline
(`scripts/bifurc_power_v2/`) and the Newton solver (`src/newton_sparse/`), made together
in one session. It's meant to explain *why* each piece exists, not just what it does.

## Motivation

The original ask was a resilience-test experiment: increase power at some nodes (e.g. the
Balkans) with **no** compensating reduction elsewhere, and see where the grid loses its
fixed point / trips. Along the way this surfaced three separate, real issues:

1. `bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py`'s `CountryPowerSchedule`
   had no way to do a genuinely one-sided perturbation — omitting `--reduce-node-ids`
   silently fell back to `--reduce-countries`'s default value and touched those countries
   anyway.
2. Whatever imbalance a one-sided perturbation creates has to be resolved somewhere.
   `GridNewtonSolver` resolves it by silently dumping the entire imbalance onto whichever
   node happens to be `fixed_node` (last row of `nodes.csv`) — with no control over which
   node that is.
3. A specific experiment (increase-only in the Balkans, compared with vs. without Iberia
   attached) gave the *same* critical scale in both cases. This turned out not to be a bug:
   Iberia was already at zero interface flow (from a prior zero-flow redispatch) and the
   imbalance was always being absorbed at the same physical reference node regardless of
   Iberia's presence — see "Why with/without Iberia matched" below.

Each of the three issues got its own fix, described below in the order they were built.

## 1. One-sided power perturbations (`--increase-only` / `--reduce-only`)

**File:** `scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py`

`CountryPowerSchedule` gained a `mode` parameter (`"both"` / `"increase_only"` /
`"reduce_only"`). In `"both"` mode (the default, unchanged), both an increase and a reduce
selection are required and the reduce side compensates the increase side to conserve total
power — exactly the old behavior, including the fallback to `--increase-countries`/
`--reduce-countries` when no explicit node-ids are given.

In `"increase_only"`/`"reduce_only"` mode, the *other* side is skipped entirely: no
fallback to its default country list, no validation of its arguments, no compensation.
Only the active side's power is scaled/perturbed, and total system power is **not**
conserved.

CLI flags: `--increase-only`, `--reduce-only` (mutually exclusive).

## 2. Choosing which node absorbs the imbalance (`--slack-node-id` / `--slack-node-random`)

**File:** same script as above.

With a one-sided perturbation active, *some* node has to absorb the resulting imbalance
(see "Why the solver needs a slack node" below). By default that's just whichever node
happens to be last in `nodes.csv` — an accident of file layout, not something the CLI let
you choose.

`reorder_slack_node()` reorders `nodes.csv` rows (row order only — `id` values and
`lines.csv` are untouched) so a chosen node becomes `fixed_node`. The chosen node must be
a non-generator (load) bus, since the solver's fixed/reference bus has no dynamics of its
own.

CLI flags: `--slack-node-id <id>` (explicit), `--slack-node-random` (+
`--slack-random-seed` for reproducibility).

**Caveat for cross-network comparisons** (e.g. `full_redispatched` vs. `eu_wo_iberia`):
these two networks use *different* `id` numbering for the same physical node (Iberia's
removal re-indexes the remaining component to `0..N-1`), so the same `--slack-node-id`
value refers to different physical buses in each. Look up the matching `id` by `name` in
each file if you need the same physical bus in both.

## Why the solver needs a slack node

`GridNewtonSolver` fixes one node's angle (`fixed_node = n_nodes - 1`, the last CSV row)
and **drops its power-balance equation from the system entirely** — it's never checked.
This isn't a modeling choice made per-script, it's structural: summed over the whole
network, all `n_nodes` power-balance residuals always add up to exactly the network's
total injected power (line flows cancel out pairwise in the sum), regardless of the
angles. If you try to solve all `n_nodes` equations at once, that's one equation too many
whenever total power isn't already zero. Dropping one node's equation is required to get
a solvable (square) system.

Consequence: if you push a one-sided perturbation (`--increase-only`), the *other* `n-1`
equations are still solved to exactly zero, which — by that same summed-residual identity
— **forces** the dropped node's true residual to equal exactly the total imbalance. Its
listed `power` in `nodes.csv` never changes; the solved state just implies its real net
injection differs from that listed value by the imbalance amount. `check_power_balance()`'s
`slack_power` field reports this directly.

## Why with/without Iberia matched

Traced (not fixed — this was diagnostic, not a bug):

- `full_redispatched/nodes.csv` was built by `split_region_zero_flow_refactored.py`,
  which redispatches power so the ES/PT interface carries essentially zero flow
  (confirmed: ~1e-8 in `diagnostics/interface_flows_final.csv`) *before* any bifurcation
  experiment runs. So Iberia is already electrically inert in the base dispatch.
- The reference/slack node (`fixed_node`, last CSV row) is the same physical node
  (`Trapani-Salemi 220`, Italy) in both `full_redispatched/nodes.csv` and
  `eu_wo_iberia/nodes.csv` — confirmed by comparing the last rows of each file.
- Under `--increase-only`, 100% of the Balkan power surplus is absorbed at that one
  reference node, regardless of Iberia's presence.

So the two networks were mathematically equivalent from the perspective of the equations
actually being solved — Iberia never participated either way. Matching critical scales was
the expected outcome of the zero-flow redispatch + single-slack-node absorption combining,
not evidence that Iberia is irrelevant to grid stability in general.

## 3. The common-frequency solver (no dropped equation)

This was the bigger ask: rather than picking *which* node silently absorbs the imbalance,
don't force any node's frequency deviation to zero at all. Let the whole network settle at
a shared, possibly nonzero frequency deviation `omega_c`, with **every** node's equation
enforced — including the previously-dropped one.

**Implementation:** the existing `GridNewtonSolver` accepts
`power_balance_mode="single_slack"` (default) or
`power_balance_mode="common_frequency"`.

### The physics

All nodes must share the same frequency deviation for a genuine fixed point to exist at
all — if two buses had different nonzero frequencies, their relative phase would drift
linearly forever and there'd be no steady state to solve for. So instead of the base
class's per-generator `omega_i` (each forced to exactly 0), there's one shared `omega_c`,
and every node `i` (generator or load, including `fixed_node`) gets the same equation form:

```
D_i * omega_c = P_i - sum_j B_ij * sin(theta_i - theta_j)
```

where `D_i` is the existing `load_damping + gen_damping` (generators) /
`load_damping` (loads) damping value the base class already computes. When the network is
power-balanced, this reduces exactly to the base class's solution with `omega_c == 0`
(verified to ~1e-17, floating-point noise). When it isn't, `omega_c` comes out nonzero and
every node's equation is genuinely satisfied — no bus is treated as an infinite absorber.

### Design: one solver, selected by an argument

The first production pass used a subclass. It was consolidated after review because the
subclass duplicated the reduced sparse-system assembly and required callers to select a
different solver type. Both modes now live in `GridNewtonSolver` and are selected by the
`power_balance_mode` constructor argument.

The switch cannot be only one changed RHS line: the reduced matrix dimensions differ.
`single_slack` has `N-1+N_gen` unknowns, whereas `common_frequency` has `N` unknowns
(`N-1` relative angles plus `omega_c`). Accordingly, `_build_reduced_structure()` and
`build_reduced_system()` dispatch to private common-frequency helpers when the argument is
enabled. The Newton loop, file constructors, power updates, full/original Jacobian,
eigenvalue path, and the rest of the solver remain one shared implementation.

`_full_state()` broadcasts `omega_c` into all `n_generators` full-state slots. This is not
an approximation: at the converged equilibrium every generator has the same true
frequency deviation. It also lets the existing `build_original_jacobian()` remain
unchanged. `check_dynamic_balance()` returns per-node residuals in this mode, and
zero-flow-line control raises `NotImplementedError` because that preparation feature uses
the single-slack row layout.

**Also touched:** `src/eigenvalues/stability_analysis_refactored.py` —
`full_state_to_reduced_state`/`reduced_state_to_full_state` hardcoded `N_gen` when slicing
the frequency block out of a full state; generalized to derive that width from the
solver's own `Nt`/`N` instead (no behavior change in `single_slack`, correct in
`common_frequency`).

### CLI wiring

**File:** `bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py`

`--power-balance-mode {single_slack, common_frequency}` (default `single_slack`, i.e.
unchanged behavior). `_make_solver()` always constructs `GridNewtonSolver` and passes the
selected value through as its `power_balance_mode` argument. The option is mutually exclusive with
`--slack-node-id`/`--slack-node-random` (raises a clear error if both are set — there's no
single slack node to place in `common_frequency` mode).

`scripts/bifurc_power_v2/west_east.sh` and `west_east_wo_iberia.sh` got a matching
`POWER_BALANCE_MODE_FLAG` variable next to `SINGLE_SIDE_FLAG`/`SLACK_NODE_FLAG`.

### Out of scope (deliberately not touched)

- `scripts/split_region_zero_flow_refactored.py`'s zero-flow-line control machinery
  assumes the base class's row layout; not needed by the bifurcation search, not ported.
- Other historical solver modules are not extended; both modes belong to the primary
  `grid_newton_solver.py` implementation.

### Validation

- `notebooks/bifurc_power/no_slack_common_frequency_prototype.ipynb` — the original,
  executed proof-of-concept using an independent `scipy.optimize.root` implementation on a
  small synthetic network (validated against the *real* `GridNewtonSolver` for the
  balanced case). Established the exact expected numbers (e.g. `ΔP=5 → omega_c=20.0`) and
  showed the common-frequency formulation tolerates roughly 1.7x more one-sided imbalance
  before losing the fixed point entirely (δ≈400 vs δ≈230 on that network).
- `tests/test_grid_newton_solver_common_frequency.py` — the permanent regression suite
  (first automated tests `GridNewtonSolver` has had at all): balanced case matches the base
  solver to machine precision; unbalanced case reproduces the notebook's exact numbers;
  `check_jacobian()`'s existing finite-difference validator passes on the new assembly;
  `build_original_jacobian()` has the correct shape and near-zero global-rotation
  eigenvalue in both modes; full-state round-trips exactly.
- A full CLI run (`--increase-only --power-balance-mode common_frequency` on the same
  synthetic network) completed end-to-end: locator found the non-convergence bracket at
  δ≈400 (matching the notebook), bisection refined it, and the plotting sweep even caught a
  genuine eigenvalue crossing near the boundary.

## Files changed

- `src/newton_sparse/grid_newton_solver.py` — both balance modes,
  selected by one constructor argument; default behavior unchanged.
- `src/eigenvalues/stability_analysis_refactored.py` — generalized two conversion helpers.
- `scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py` —
  `CountryPowerSchedule` modes, slack-node selection/reordering, `--power-balance-mode`.
- `scripts/bifurc_power_v2/west_east.sh`, `west_east_wo_iberia.sh` — matching shell flags.
- `tests/test_grid_newton_solver_common_frequency.py` — new regression tests.
- `notebooks/bifurc_power/no_slack_common_frequency_prototype.ipynb` — the executed
  scipy-based prototype that the production implementation was validated against.
