# PowerGridNewtonSolver

Fixed points, continuation and linear stability of the swing equation on large power-grid
networks. The core is `GridNewtonSolver`, a sparse Newton solver (a Python/PyPardiso port of
the Fortran `newton_sparse.f90`), together with scripts that push a grid along a power or
line-capacity perturbation to its saddle-node bifurcation and track the Jacobian spectrum
on the way. Input data for the European PanTaGruEl grid are included.

This repository was split out of `GridFixPointAnalysis`. The directory layout is kept, so
modules are imported as `src.…` / `scripts.…` from the repository root.

## Layout

| path | content |
|---|---|
| `src/newton_sparse/grid_newton_solver.py` | `GridNewtonSolver`: fixed point, `Ppc` continuation, single-slack or common-frequency power balance, zero-flow line constraints, diagnostics |
| `src/newton_sparse/solver_plotting.py` | `GridNewtonSolverPlotter`: power balance, phase differences, line flows |
| `src/eigenvalues/` | Jacobian spectra (`stability_analysis_refactored.py`, `jacobian.py`), mode and branch tracking (`mode_tracking.py`, see `docs/mode_tracking.md`), loading margin, map and spectrum plotting (`plot_helper.py`) |
| `scripts/bifurc_power_v2/` | bifurcation search along a nodal power shift (locator, bisection, plotting sweep near the fold); `*.sh` are the Slurm job files used for the runs |
| `scripts/bifurc_capacity_v2/` | the same search along a line-capacity scaling |
| `scripts/split_region_zero_flow_refactored.py` | redispatch a region (e.g. ES+PT) to zero interface flow and split it off the network |
| `scripts/split_region_boundary_slack_proxies.py` | replace a split-off region by boundary slack proxies |
| `scripts/solver_parameter_cli.py` | shared solver-parameter CLI defaults |
| `states/pantagruel/` | solver-ready PanTaGruEl networks (`nodes.csv`, `lines.csv`) and node selections (`selected_nodes_*.dat`) |
| `data/raw_networks/pantagruel/` | PanTaGruEl source files (JSON exports, MATPOWER case, CSV tables) |
| `data/processed_networks/pantagruel/` | processed node and line lists, pandapower network |
| `notebooks/` | tutorials and illustrations (below) |
| `docs/` | notes on power-balance modes and on mode tracking |
| `legacy/fortran/` | the original Fortran solver and its parameter file, for reference |
| `tests/` | unit tests |

## Installation

```bash
python3.11 -m pip install -r requirements.txt
```

`pypardiso` (Intel MKL PARDISO) is optional but much faster. Without it the solver falls
back to `scipy.sparse.linalg.spsolve`.

## Input format

`nodes.csv` needs the columns `name, theta, power, load_damping, gen_damping, inertia`.
Generators must be the first rows. Their number is inferred as the leading run of rows
with nonzero `gen_damping` or `inertia`, or it can be passed as `n_gen`. If an `id` column
is present, the `nodei, nodej` columns of `lines.csv` refer to ids, otherwise to 0-based
row positions. `bij` is the line susceptance. The last row of `nodes.csv` is the reference
(fixed-angle) node.

Networks in `states/pantagruel/`:

| folder | nodes |
|---|---|
| `base_dispatch/` | full continental PanTaGruEl, 3809 |
| `splits/es_pt_zero_flow_v1/full_redispatched/` | same grid, redispatched to zero ES+PT interface flow, 3809 |
| `splits/es_pt_zero_flow_v1/eu_wo_iberia/` | the rest of Europe after removing ES+PT, 2831 |
| `splits/es_pt_zero_flow_v1/iberia/` | ES+PT alone, 978 |
| `splits/{balkans,denmark,greece,italy}_zero_flow_v1/` | other zero-flow splits (`region/`, `rest/`, `full_redispatched/`) |

## Quick start

All commands run from the repository root.

```python
from src.newton_sparse.grid_newton_solver import GridNewtonSolver
from scripts.solver_parameter_cli import script_default_solver_parameters

d = "states/pantagruel/base_dispatch"
solver = GridNewtonSolver.from_node_line_csvs(
    f"{d}/nodes.csv", f"{d}/lines.csv",
    params=script_default_solver_parameters(), use_extra_power=False,
)
res = solver.solve_fixed_point()
print(res.converged, res.final_error)
theta_omega = res.last_fixed_point     # full state [theta, omega]
J = res.last_jacobian                  # sparse Jacobian at the fixed point
```

Bifurcation search: shift power from one node set to another (`--use-delta-power`: the
shift is an absolute amount of power) until the fixed point is lost:

```bash
D=states/pantagruel/splits/es_pt_zero_flow_v1/eu_wo_iberia
python3.11 scripts/bifurc_power_v2/bifurcation_search_pypardiso_pitchfork_grid_precise_fine.py \
  --nodes-csv $D/nodes.csv --lines-csv $D/lines.csv \
  --increase-node-ids 269 281 296 302 303 319 320 321 330 332 336 343 344 346 351 364 366 \
  --reduce-node-ids 387 369 370 368 328 394 367 393 382 389 338 356 381 357 355 \
  --power-balance-mode common_frequency --use-delta-power \
  --factor-start 0 --factor-end 750 --initial-step 50 --target-precision 1 \
  --n-linear-points 4 --n-log-points 4 --log-distance-max 10 --log-distance-min 1 \
  --eig-k 20 --skip-plotting-sweep --no-diagnostic-plots --output-dir out/bif_demo
```

This coarse setting runs in about 20 s and brackets the fold near a shift of 172.7. The
production settings are in `scripts/bifurc_power_v2/*.sh`. `--help` lists one-sided
perturbations (`--increase-only`, `--reduce-only`), slack choice and resuming from a saved
state.

## Notebooks

| notebook | shows |
|---|---|
| `bifurc_power/no_slack_common_frequency_prototype.ipynb` | single-slack vs. common-frequency power balance on a small self-made network, runs in seconds |
| `bifurc_power/scenarios/single_scale_solver_experiment.ipynb` | one solve on PanTaGruEl with the bifurcation script's power schedule: Newton trace, power balance, line flows, spectrum |
| `bifurc_power/select_nodes.ipynb` | choosing the increase/reduce node sets; writes `selected_nodes_*.dat` into `states/` |
| `bifurc_capacity/eu_capacity_dispatch_scaling_spectrum.ipynb` | full Jacobian spectrum of PanTaGruEl under joint capacity and dispatch scaling |
| `datapreprocessing/data_preprocessing_pantagruel.ipynb` | building node and line lists from the PanTaGruEl data set |

The notebooks look for the repository root by walking up to a folder named
`PowerGridNewtonSolver`, so keep that name when cloning.

## Tests

```bash
python3.11 -m pytest tests
```

## Data

PanTaGruEl (https://zenodo.org/records/2642175). When using it, cite

- L. Pagnier, P. Jacquod, *Inertia location and slow network modes determine disturbance
  propagation in large-scale power grids*, PLOS ONE 14, e0213550 (2019).
- M. Tyloo, L. Pagnier, P. Jacquod, *The key player problem in complex oscillator networks
  and electric power grids: Resistance centralities identify local vulnerabilities*,
  Science Advances 5, eaaw8359 (2019).
