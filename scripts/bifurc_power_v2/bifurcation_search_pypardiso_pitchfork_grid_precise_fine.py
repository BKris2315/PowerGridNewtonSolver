"""Bifurcation search with PyPardiso/GridNewtonSolver and pitchfork-style plot grid.

This script mirrors the workflow of the newer ``calc_states_eigvals_bif.py``:

1. Fast coarse continuation to locate the first complex-eigenvalue-count change.
2. Bisection refinement of that bracket to estimate the critical scale ``scale_c``.
3. Clean plotting sweep up to ``scale_c`` with
   - linear spacing far from the bifurcation, and
   - logarithmic spacing in distance-to-bifurcation near ``scale_c``.

Compared with the old script, fixed points are computed with the refactored
``GridNewtonSolver``/PyPardiso pipeline and eigenvalues are computed through
``stability_analysis_refactored`` so the Jacobian is the verified solver
Jacobian rather than an independently rebuilt one.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

# Project path setup, matching the existing scripts but still safe when run from repo root.
while not os.getcwd().endswith("PowerGridNewtonSolver") and Path.cwd().parent != Path.cwd():
    os.chdir("..")
sys.path.append(os.getcwd())

from src.newton_sparse.grid_newton_solver import GridNewtonSolver

from scripts.solver_parameter_cli import (
    SolverParameters,
    add_script_solver_parameter_arguments,
    script_default_solver_parameters,
    script_solver_parameters_from_args,
)

try:
    from src.newton_sparse.solver_plotting import GridNewtonSolverPlotter
except Exception:  # pragma: no cover
    GridNewtonSolverPlotter = None  # type: ignore[assignment]

try:
    from src.eigenvalues.stability_analysis_refactored import (
        EigenAnalysisResult,
        compute_eigenpairs,
        reduced_jacobian_from_full_state,
        original_jacobian_from_full_state,
    )
except Exception:  # pragma: no cover
    from stability_analysis_refactored import (
        EigenAnalysisResult,
        compute_eigenpairs,
        reduced_jacobian_from_full_state,
    )


@dataclass(frozen=True)
class BifurcationRunConfig:
    """Configuration for the locator, bisection, and plotting sweep."""

    nodes_csv: str | Path
    lines_csv: str | Path
    solver_params: SolverParameters = field(default_factory=script_default_solver_parameters)
    workdir: str | Path = "."
    year: int = 2022
    month: int = 2
    day: int = 3
    hour: int = 10
    n_gen: Optional[int] = None
    initial_state_file: Optional[str | Path] = None

    factor_start: float = 1.0
    factor_end: float = 3.75
    initial_step: float = 5e-3
    target_precision: float = 1e-10
    use_delta_power: bool = False

    n_linear_points: int = 80
    n_log_points: int = 180
    log_distance_max: float = 1e-2
    log_distance_min: float = 1e-10

    increase_countries: tuple[str, ...] = ("FR",)
    reduce_countries: tuple[str, ...] = ("BA", "ME", "RS", "RO")

    # Optional explicit node-id selectors. When these are non-empty, they take
    # precedence over the corresponding country selector. Values are matched
    # against the nodes.csv ``id`` column after converting both sides to string,
    # so CLI values work for both numeric and string IDs.
    increase_node_ids: tuple[str, ...] = ()
    reduce_node_ids: tuple[str, ...] = ()

    change_only_generators: bool = False
    clamp_generators_at_zero: bool = False

    # "both" (default) requires and balances both an increase and a reduce
    # selection. "increase_only"/"reduce_only" perturb only one side, with no
    # fallback to the other side's country selector and no compensation.
    power_change_mode: str = "both"

    # Which physical node acts as the solver's numerical fixed/reference bus
    # (the one that silently absorbs any power imbalance). None (default)
    # leaves nodes.csv row order untouched, i.e. the pre-existing behavior.
    # If slack_node_random is True, slack_node_id is ignored and a
    # non-generator node is chosen at random (seeded by slack_random_seed).
    slack_node_id: Optional[int] = None
    slack_node_random: bool = False
    slack_random_seed: Optional[int] = None

    # "single_slack" (default): the solver drops fixed_node's equation entirely,
    # so any power imbalance is silently absorbed there (whichever node
    # --slack-node-id/--slack-node-random selects, or the last nodes.csv row
    # by default). "common_frequency": every node's equation is enforced,
    # including fixed_node's, using one shared frequency-deviation unknown;
    # an imbalance shows up as a genuine nonzero frequency deviation instead.
    # Mutually exclusive with --slack-node-id/--slack-node-random (there is no
    # single slack node to place in common_frequency mode).
    power_balance_mode: str = "single_slack"

    nr_of_tries: int = 1
    eig_k: int = 200
    eig_sigma: Optional[float] = 1e-8
    eig_tol: float = 0.0
    eig_maxiter: int = 50_000
    complex_tol: float = 1e-8
    which: float = None

    output_dir: str | Path = "bifurcation_results"
    make_diagnostic_plots: bool = False
    diagnostic_plot_format: str = "pdf"
    show_diagnostic_plots: bool = False


@dataclass(frozen=True)
class ScaleEvaluation:
    """Saved result for one scale value."""

    phase: str
    scale: float
    scale_c: float | None
    distance_to_bifurcation: float | None
    converged: bool
    final_error: float
    newton_iterations: int
    complex_count: int
    leading_real_part: float
    min_abs_eigenvalue: float
    max_eigen_residual: float
    elapsed_seconds: float
    state_file: str
    eigen_file: str


@dataclass(frozen=True)
class BifurcationBracket:
    """Final refined bifurcation bracket."""

    low_scale: float
    high_scale: float
    low_complex_count: int
    high_complex_count: int
    low_state_file: str
    bracket_width: float
    scale_c: float


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------
def build_scale_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Build a monotone continuation grid without cumulative ``arange`` drift."""
    if step <= 0.0:
        raise ValueError("step must be positive")
    if stop < start:
        raise ValueError("stop must be >= start")

    n_steps = int(np.floor((stop - start) / step))
    scales = start + step * np.arange(n_steps + 1, dtype=np.float64)
    if scales[-1] < stop:
        scales = np.append(scales, stop)
    return np.round(scales, 15)


def build_pitchfork_plot_grid(
    scale_c: float,
    factor_start: float,
    n_linear_points: int,
    n_log_points: int,
    log_distance_max: float,
    log_distance_min: float,
) -> np.ndarray:
    """Build a grid dense in ``distance = scale_c - scale`` near the bifurcation."""
    if scale_c <= factor_start:
        raise ValueError("scale_c must be larger than factor_start for a pre-bifurcation sweep")
    if log_distance_min <= 0.0 or log_distance_max <= 0.0:
        raise ValueError("log distances must be positive")
    if log_distance_min >= log_distance_max:
        raise ValueError("log_distance_min must be smaller than log_distance_max")

    linear_stop = scale_c - log_distance_max
    if linear_stop > factor_start and n_linear_points > 1:
        linear_scales = np.linspace(factor_start, linear_stop, n_linear_points)
    else:
        linear_scales = np.array([factor_start], dtype=np.float64)

    log_distances = np.geomspace(log_distance_max, log_distance_min, n_log_points)
    log_scales = scale_c - log_distances

    plot_scales = np.concatenate([linear_scales, log_scales])
    plot_scales = plot_scales[(plot_scales >= factor_start) & (plot_scales < scale_c)]
    plot_scales = np.unique(np.round(plot_scales, 15))
    plot_scales.sort()
    return plot_scales


# ---------------------------------------------------------------------------
# Slack/reference bus selection
# ---------------------------------------------------------------------------
def reorder_slack_node(
    nodes: pd.DataFrame,
    slack_node_id: Optional[int],
    random_seed: Optional[int] = None,
) -> tuple[pd.DataFrame, int]:
    """Reorder node rows so ``slack_node_id`` becomes the solver's fixed/reference bus.

    ``GridNewtonSolver`` always treats the *last row* of nodes.csv as its one
    numerical fixed-angle reference bus, which silently absorbs any power
    imbalance the rest of the network does not balance on its own (e.g. under
    ``--increase-only``/``--reduce-only``). Which physical node that is has
    otherwise been an accident of file row order.

    Only row order changes here -- every node's ``id`` value is preserved, so
    existing ``--increase-node-ids``/``--reduce-node-ids`` selections and
    lines.csv (which references nodes by id) keep referring to the same
    physical nodes without any remapping.

    The chosen slack node must be a non-generator (``gen_damping <= 0`` and
    ``inertia <= 0``): the solver's fixed bus has no dynamics of its own, and
    moving a generator row out of the generator-count prefix would silently
    misclassify it.
    """
    is_generator = (nodes["gen_damping"].to_numpy(dtype=float) > 0.0) | (nodes["inertia"].to_numpy(dtype=float) > 0.0)
    eligible_ids = nodes.loc[~is_generator, "id"].astype(int).to_numpy()
    if eligible_ids.size == 0:
        raise ValueError("No non-generator nodes available to act as the slack/reference bus")

    if slack_node_id is None:
        rng = np.random.default_rng(random_seed)
        chosen_id = int(rng.choice(eligible_ids))
    else:
        chosen_id = int(slack_node_id)
        if chosen_id not in set(nodes["id"].astype(int)):
            raise ValueError(f"--slack-node-id {chosen_id} not found in nodes.csv id column")
        if chosen_id not in set(eligible_ids.tolist()):
            raise ValueError(
                f"--slack-node-id {chosen_id} is a generator bus (gen_damping>0 or inertia>0); "
                "the solver's fixed/reference bus must be a non-generator (load) node"
            )

    current_last_id = int(nodes["id"].iloc[-1])
    if chosen_id == current_last_id:
        return nodes.reset_index(drop=True), chosen_id

    slack_mask = nodes["id"].astype(int) == chosen_id
    reordered = pd.concat([nodes.loc[~slack_mask], nodes.loc[slack_mask]], ignore_index=True)
    return reordered, chosen_id


# ---------------------------------------------------------------------------
# Power schedule
# ---------------------------------------------------------------------------
class CountryPowerSchedule:
    """Power perturbation schedule for country or explicit node-id selections.

    For a scale ``s``, powers in the increase selection are multiplied by ``s``.
    In the default mode (``mode="both"``), the resulting total increase is
    redistributed evenly as a negative change over the reduction selection so
    the total power sum remains unchanged.

    Selection is backward-compatible with the old country-level script:

    * if ``increase_node_ids`` is non-empty, it selects by the nodes.csv ``id``
      column and ignores ``increase_countries``; otherwise it selects by country;
    * if ``reduce_node_ids`` is non-empty, it selects by the nodes.csv ``id``
      column and ignores ``reduce_countries``; otherwise it selects by country.

    ``mode`` controls whether both sides participate:

    * ``"both"`` (default): increase and reduce sides are both required, and
      the reduce side compensates the increase side so total power is
      conserved. If a side has no explicit node-id selection, it falls back
      to its country selection (``increase_countries``/``reduce_countries``,
      which default to non-empty lists) -- this is the original behavior.
    * ``"increase_only"``: only the increase selection is scaled/perturbed.
      The reduce selection is ignored entirely -- no fallback to
      ``reduce_countries`` happens, and reduce-side arguments are not
      validated. Total system power is *not* conserved; the solver's own
      reference/slack handling must absorb the imbalance.
    * ``"reduce_only"``: the mirror image of ``increase_only`` -- only the
      reduce selection is scaled/perturbed, and the increase selection is
      ignored entirely.

    Each scale is constructed from the original base dispatch, not from the
    previously modified nodes. This makes bisection and plot-grid evaluation
    deterministic and order independent.
    """

    def __init__(
        self,
        base_nodes: pd.DataFrame,
        increase_countries: Sequence[str],
        reduce_countries: Sequence[str],
        increase_node_ids: Sequence[str] = (),
        reduce_node_ids: Sequence[str] = (),
        change_only_generators: bool = False,
        clamp_generators_at_zero: bool = False,
        mode: str = "both",
    ) -> None:
        self.base_nodes = base_nodes.copy()
        self.increase_countries = tuple(increase_countries)
        self.reduce_countries = tuple(reduce_countries)
        self.increase_node_ids = tuple(str(node_id) for node_id in increase_node_ids)
        self.reduce_node_ids = tuple(str(node_id) for node_id in reduce_node_ids)
        self.change_only_generators = bool(change_only_generators)
        self.clamp_generators_at_zero = bool(clamp_generators_at_zero)
        if mode not in ("both", "increase_only", "reduce_only"):
            raise ValueError(f"mode must be 'both', 'increase_only', or 'reduce_only', got {mode!r}")
        self.mode = mode
        self._validate()

    def _validate(self) -> None:
        missing = {"power", "country"} - set(self.base_nodes.columns)
        if missing:
            raise ValueError(f"nodes.csv is missing columns: {sorted(missing)}")
        if self.uses_node_id_selection and "id" not in self.base_nodes.columns:
            raise ValueError("Node-id selection requires an 'id' column in nodes.csv")
        if (self.change_only_generators or self.clamp_generators_at_zero) and "gen_damping" not in self.base_nodes.columns:
            raise ValueError("Generator-only/clamping options require gen_damping column")

        if self.uses_node_id_selection:
            existing_ids = set(self.base_nodes["id"].astype(str))
            if self.mode != "reduce_only":
                missing_inc = sorted(set(self.increase_node_ids) - existing_ids)
                if missing_inc:
                    raise ValueError(f"increase_node_ids not found in nodes.csv id column: {missing_inc}")
            if self.mode != "increase_only":
                missing_red = sorted(set(self.reduce_node_ids) - existing_ids)
                if missing_red:
                    raise ValueError(f"reduce_node_ids not found in nodes.csv id column: {missing_red}")

    @property
    def uses_node_id_selection(self) -> bool:
        return bool(self.increase_node_ids or self.reduce_node_ids)

    def _selection_mask(
        self,
        nodes: pd.DataFrame,
        *,
        node_ids: tuple[str, ...],
        countries: tuple[str, ...],
        label: str,
    ) -> pd.Series:
        if node_ids:
            if "id" not in nodes.columns:
                raise ValueError("Node-id selection requires an 'id' column in nodes.csv")
            mask = nodes["id"].astype(str).isin(node_ids)
        else:
            mask = nodes["country"].isin(countries)

        if self.change_only_generators:
            gen_mask = nodes["gen_damping"].to_numpy(dtype=float) != 0.0
            mask &= gen_mask

        if int(mask.sum()) == 0:
            if node_ids:
                raise ValueError(
                    f"No nodes selected for {label} node IDs {node_ids}. "
                    "If --change-only-generators is set, the selected IDs may all be non-generators."
                )
            raise ValueError(
                f"No nodes selected for {label} countries {countries}. "
                "If --change-only-generators is set, the selected countries may contain no generators."
            )

        return mask

    def _clamp_generator_power(self, nodes: pd.DataFrame) -> None:
        if not self.clamp_generators_at_zero:
            return
        gen_mask = nodes["gen_damping"].to_numpy(dtype=float) != 0.0
        clamp_mask = gen_mask & (nodes["power"].to_numpy(dtype=float) < 0.0)
        if np.any(clamp_mask):
            nodes.loc[clamp_mask, "power"] = 0.0

    def nodes_for_scale(
        self,
        scale: Optional[float] = None,
        delta_power: Optional[float] = None,
    ) -> tuple[pd.DataFrame, float, float]:
        """Return changed nodes plus ``(total_increase, total_reduction)``."""
        if (scale is None) == (delta_power is None):
            raise ValueError("Exactly one of scale or delta_power must be provided")

        nodes = self.base_nodes.copy()
        inc_mask = (
            self._selection_mask(
                nodes,
                node_ids=self.increase_node_ids,
                countries=self.increase_countries,
                label="increase",
            )
            if self.mode != "reduce_only"
            else None
        )
        red_mask = (
            self._selection_mask(
                nodes,
                node_ids=self.reduce_node_ids,
                countries=self.reduce_countries,
                label="reduction",
            )
            if self.mode != "increase_only"
            else None
        )

        if scale is not None:
            if self.mode == "both":
                original_sum = float(nodes["power"].sum())
                nodes.loc[inc_mask, "power"] *= float(scale)
                total_increase = float(nodes["power"].sum() - original_sum)
                weights_reduction = abs(nodes.loc[red_mask, "power"]) / float(abs(nodes.loc[red_mask, "power"]).sum())
                nodes.loc[red_mask, "power"] -= weights_reduction * float(total_increase)
            elif self.mode == "increase_only":
                nodes.loc[inc_mask, "power"] *= float(scale)
            else:  # reduce_only
                nodes.loc[red_mask, "power"] *= float(scale)
        elif delta_power is not None:
            if self.mode != "reduce_only":
                weights_delta_power_incr = abs(nodes.loc[inc_mask, "power"]) / float(abs(nodes.loc[inc_mask, "power"]).sum())
                distributed_delta_power_incr = weights_delta_power_incr * float(delta_power)
                nodes.loc[inc_mask, "power"] += distributed_delta_power_incr
            if self.mode != "increase_only":
                weights_delta_power_red = abs(nodes.loc[red_mask, "power"]) / float(abs(nodes.loc[red_mask, "power"]).sum())
                distributed_delta_power_red = weights_delta_power_red * float(delta_power)
                nodes.loc[red_mask, "power"] -= distributed_delta_power_red

        self._clamp_generator_power(nodes)
        total_increase = (
            float(nodes.loc[inc_mask, "power"].sum() - self.base_nodes.loc[inc_mask, "power"].sum())
            if inc_mask is not None
            else 0.0
        )
        total_reduction = (
            float(self.base_nodes.loc[red_mask, "power"].sum() - nodes.loc[red_mask, "power"].sum())
            if red_mask is not None
            else 0.0
        )
        return nodes, total_increase, total_reduction


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
class PyPardisoPitchforkBifurcationSearch:
    """Bifurcation locator + bisection + pitchfork plotting sweep."""

    def __init__(self, config: BifurcationRunConfig) -> None:
        if config.power_balance_mode == "common_frequency" and (
            config.slack_node_id is not None or config.slack_node_random
        ):
            raise ValueError(
                "--slack-node-id/--slack-node-random select a single fixed/reference bus, which "
                "does not exist in --power-balance-mode common_frequency (every node's equation is "
                "enforced there, including the one that would otherwise be dropped). Use one or the other."
            )
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.states_dir = self.output_dir / "states"
        self.eigen_dir = self.output_dir / "eigenvalues"
        self.tables_dir = self.output_dir / "tables"
        self.diagnostics_dir = self.output_dir / "diagnostics"
        
        for directory in (self.states_dir, self.eigen_dir, self.tables_dir, self.diagnostics_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.nodes_csv, self.lines_csv = self._prepare_slack_node(config)

        self.base_nodes = pd.read_csv(self.nodes_csv)
        self.power_schedule = CountryPowerSchedule(
            self.base_nodes,
            increase_countries=config.increase_countries,
            reduce_countries=config.reduce_countries,
            increase_node_ids=config.increase_node_ids,
            reduce_node_ids=config.reduce_node_ids,
            change_only_generators=config.change_only_generators,
            clamp_generators_at_zero=config.clamp_generators_at_zero,
            mode=config.power_change_mode,
        )
        print(f"[INFO] Power perturbation mode: {config.power_change_mode}")
        print(f"[INFO] Power balance mode: {config.power_balance_mode}")
        self.solver = self._make_solver()
        self.plotter = self._make_plotter()

    def _prepare_slack_node(self, config: BifurcationRunConfig) -> tuple[Path, Path]:
        """Optionally reorder nodes.csv so a chosen node becomes the fixed/reference bus.

        Returns the (nodes_csv, lines_csv) paths the solver and power
        schedule should actually read from.
        """
        if config.slack_node_id is None and not config.slack_node_random:
            return Path(config.nodes_csv), Path(config.lines_csv)

        nodes_raw = pd.read_csv(config.nodes_csv)
        requested_id = None if config.slack_node_random else config.slack_node_id
        reordered_nodes, chosen_id = reorder_slack_node(
            nodes_raw,
            slack_node_id=requested_id,
            random_seed=config.slack_random_seed,
        )
        nodes_path = self.output_dir / "reordered_nodes.csv"
        reordered_nodes.to_csv(nodes_path, index=False)
        selection = "random" if config.slack_node_random else "explicit"
        print(f"[INFO] Slack/reference bus ({selection}): node id={chosen_id}; reordered nodes written to {nodes_path}")
        (self.output_dir / "slack_node_selection.json").write_text(
            json.dumps({"selection": selection, "slack_node_id": chosen_id, "seed": config.slack_random_seed}, indent=2)
        )
        return nodes_path, Path(config.lines_csv)

    def _make_solver(self) -> GridNewtonSolver:
        return GridNewtonSolver.from_node_line_csvs(
            nodes_csv=self.nodes_csv,
            lines_csv=self.lines_csv,
            params=self.config.solver_params,
            year=self.config.year,
            month=self.config.month,
            day=self.config.day,
            hour=self.config.hour,
            workdir=self.config.workdir,
            n_gen=self.config.n_gen,
            use_extra_power=False,
            power_balance_mode=self.config.power_balance_mode,
        )

    def _make_plotter(self):
        if not self.config.make_diagnostic_plots:
            return None
        if GridNewtonSolverPlotter is None:
            raise ImportError(
                "Diagnostic plots requested, but GridNewtonSolverPlotter could not be imported. "
                "Use --no-diagnostic-plots or put solver_plotting.py on PYTHONPATH."
            )
        return GridNewtonSolverPlotter(self.solver)

    def _continuation_label(self, delta_power: Optional[float] = None) -> str:
        if delta_power is not None or self.config.use_delta_power:
            return "delta_power"
        return "scale"

    def _continuation_power_args(
        self,
        value: float,
        delta_power: Optional[float] = None,
    ) -> tuple[Optional[float], Optional[float], float, str]:
        if delta_power is not None:
            return None, float(delta_power), float(delta_power), "delta_power"
        if self.config.use_delta_power:
            return None, float(value), float(value), "delta_power"
        return float(value), None, float(value), "scale"

    def _apply_scale(self, scale: Optional[float], delta_power: Optional[float] = None) -> tuple[float, float]:
        nodes_scaled, total_inc, total_red = self.power_schedule.nodes_for_scale(
            scale=scale,
            delta_power=delta_power,
        )
        self.solver.set_node_power(
            np.arange(self.solver.n_nodes, dtype=np.int64),
            nodes_scaled["power"].to_numpy(dtype=np.float64),
        )
        return total_inc, total_red

    def _solve_fixed_point(
        self,
        warm_start_reduced: Optional[np.ndarray],
    ) -> tuple[bool, float, int, np.ndarray, np.ndarray, float]:
        if warm_start_reduced is not None:
            self.solver.set_state_from_reduced(warm_start_reduced)
        start = time.perf_counter()
        attempts = max(1, int(self.config.nr_of_tries))
        total_iterations = 0
        result = None
        for _attempt in range(attempts):
            result = self.solver.solve_fixed_point(store_jacobian=False)
            total_iterations += int(result.iterations)
            if result.converged:
                break

        assert result is not None
        elapsed = time.perf_counter() - start
        if not result.converged and attempts > 1:
            print(
                f"[WARN] Newton did not converge after {attempts} attempts "
                f"({total_iterations} total iterations); this continuation point may be at or past the "
                "bifurcation/solvability boundary"
            )
        full_state = result.last_fixed_point.copy() if result.fixed_points else self.solver._full_state().copy()  # type: ignore[attr-defined]
        return (
            bool(result.converged),
            float(result.final_error),
            int(total_iterations),
            full_state,
            self.solver.x.copy(),
            float(elapsed),
        )

    def _jacobian_from_state(self, full_state: np.ndarray, is_reduced: bool = False) -> csr_matrix:
        if is_reduced:
            jacobian, _ = reduced_jacobian_from_full_state(self.solver, full_state)
        else:
            jacobian, _ = original_jacobian_from_full_state(self.solver, full_state)
        return jacobian.tocsr()

    def _compute_eigen_metrics(self, jacobian: csr_matrix) -> tuple[EigenAnalysisResult, int, float, float, float]:
        eigen = compute_eigenpairs(
            jacobian,
            k=self.config.eig_k,
            sigma=self.config.eig_sigma,
            tol=self.config.eig_tol,
            maxiter=self.config.eig_maxiter,
            # which = self.config.which
            which = None
        )
        eigvals = eigen.eigenvalues
        complex_count = int(np.sum(np.abs(np.imag(eigvals)) > self.config.complex_tol))
        leading_real = float(np.max(np.real(eigvals)))
        min_abs = float(np.min(np.abs(eigvals)))
        max_residual = float(np.max(eigen.residuals)) if eigen.residuals.size else float("nan")
        return eigen, complex_count, leading_real, min_abs, max_residual

    @staticmethod
    def _same_complex_count(left: int, right: int) -> bool:
        # Complex eigenvalues should appear in conjugate pairs; ignore one-count
        # ARPACK bookkeeping noise when deciding whether a bifurcation was crossed.
        return abs(int(left) - int(right)) < 2

    def _save_diagnostic_plots(
        self,
        full_state: np.ndarray,
        value: float,
        phase: str,
        value_label: str = "scale",
    ) -> None:
        if self.plotter is None:
            return
        self.solver.set_state_from_full(full_state)
        safe = f"{value:.15f}"
        outdir = self.diagnostics_dir / f"{phase}_{value_label}{safe}"
        prefix = f"{phase}_{value_label}{safe}"
        outdir.mkdir(parents=True, exist_ok=True)
        # Prefer plotter batch method when available.
        if hasattr(self.plotter, "plot_all_basic_diagnostics"):
            self.plotter.plot_all_basic_diagnostics(
                full_state,
                output_dir=outdir,
                prefix=prefix,
                show=self.config.show_diagnostic_plots,
            )
        else:
            fmt = self.config.diagnostic_plot_format
            self.plotter.plot_power_balance(full_state, savepath=outdir / f"{prefix}_power_balance.{fmt}", show=False)
            self.plotter.plot_phase_difference_distribution(full_state, savepath=outdir / f"{prefix}_phase_diff.{fmt}", show=False)
            self.plotter.plot_dynamic_balance(savepath_prefix=outdir / f"{prefix}_dynamic", show=False)

    def evaluate_scale(
        self,
        scale: float,
        *,
        phase: str,
        warm_start_reduced: Optional[np.ndarray],
        delta_power: Optional[float] = None,
        scale_c: Optional[float] = None,
        make_plots: Optional[bool] = None,
    ) -> tuple[ScaleEvaluation, np.ndarray, str]:
        """Solve fixed point, compute eigenvalues, save state/eigen files."""
        schedule_scale, schedule_delta_power, value, value_label = self._continuation_power_args(
            scale,
            delta_power=delta_power,
        )
        total_inc, total_red = self._apply_scale(schedule_scale, delta_power=schedule_delta_power)
        print(
            f"\n[INFO] {phase}: {value_label}={value:.15f} "
            f"(inc={total_inc:.6g}, red={total_red:.6g})"
        )
        converged, final_error, iterations, full_state, reduced_state, elapsed = self._solve_fixed_point(warm_start_reduced)
        jacobian = self._jacobian_from_state(full_state)
        eigen, complex_count, leading_real, min_abs, max_residual = self._compute_eigen_metrics(jacobian)

        timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S.%f")[:-3]
        safe = f"{value:.15f}"
        state_file = self.states_dir / f"state_{phase}_{value_label}{safe}.npz"
        eigen_file = self.eigen_dir / f"eigenvalues_{phase}_{value_label}{safe}.npz"

        np.savez_compressed(
            state_file,
            scale=float(value),
            delta_power=np.nan if schedule_delta_power is None else float(schedule_delta_power),
            continuation_parameter=np.asarray(value_label),
            continuation_value=float(value),
            x_full=full_state,
            x_reduced=reduced_state,
            power=self.solver.power.copy(),
            converged=converged,
            final_error=final_error,
            iterations=iterations,
        )
        np.savez_compressed(
            eigen_file,
            phase=np.asarray(phase),
            scale=float(value),
            delta_power=np.nan if schedule_delta_power is None else float(schedule_delta_power),
            continuation_parameter=np.asarray(value_label),
            continuation_value=float(value),
            eigvals=eigen.eigenvalues,
            eigvecs=eigen.eigenvectors,
            residuals=eigen.residuals,
            jacobian_shape=np.asarray(eigen.jacobian_shape, dtype=np.int64),
            converged=converged,
            final_error=final_error,
            iterations=iterations,
            complex_tol=float(self.config.complex_tol),
            complex_count=complex_count,
            leading_real_part=leading_real,
            min_abs_eigenvalue=min_abs,
            max_eigen_residual=max_residual,
        )

        if make_plots if make_plots is not None else self.config.make_diagnostic_plots:
            self._save_diagnostic_plots(full_state, value, phase, value_label)

        distance = None if scale_c is None else float(scale_c - value)
        record = ScaleEvaluation(
            phase=phase,
            scale=float(value),
            scale_c=None if scale_c is None else float(scale_c),
            distance_to_bifurcation=distance,
            converged=converged,
            final_error=final_error,
            newton_iterations=iterations,
            complex_count=complex_count,
            leading_real_part=leading_real,
            min_abs_eigenvalue=min_abs,
            max_eigen_residual=max_residual,
            elapsed_seconds=elapsed,
            state_file=str(state_file),
            eigen_file=str(eigen_file),
        )
        print(
            f"[INFO] {value_label}={value:.15f}, converged={converged}, "
            f"complex={complex_count}, leading_real={leading_real:.6e}, elapsed={elapsed:.2f}s"
        )
        return record, reduced_state.copy(), str(state_file)

    def locate_first_bifurcation(self) -> tuple[float, float, str, int, list[ScaleEvaluation]]:
        """Coarse continuation pass to locate the first complex-count transition."""
        print("\n[INFO] Starting fast bifurcation locator pass")
        initial_state, initial_scale = self._load_initial_state()
        value_label = self._continuation_label()
        locator_start = float(self.config.factor_start)
        if initial_scale is not None:
            if initial_scale > self.config.factor_end:
                raise ValueError(
                    f"Initial state {value_label} {initial_scale:.15f} is above "
                    f"--factor-end {self.config.factor_end:.15f}"
                )
            if initial_scale > locator_start:
                locator_start = float(initial_scale)
                print(
                    f"[INFO] Resuming locator at state-file {value_label} {locator_start:.15f}; "
                    "lower continuation points are skipped"
                )
            elif initial_scale < locator_start:
                print(
                    f"[INFO] Initial state {value_label} {initial_scale:.15f} is below "
                    f"--factor-start {locator_start:.15f}; starting at --factor-start"
                )

        scales = build_scale_grid(locator_start, self.config.factor_end, self.config.initial_step)
        records: list[ScaleEvaluation] = []
        previous_count: Optional[int] = None
        previous_state: Optional[np.ndarray] = None
        last_safe_scale: Optional[float] = None
        last_safe_file: Optional[str] = None
        last_safe_count: Optional[int] = None

        for idx, scale in enumerate(scales):
            record, previous_state, state_file = self.evaluate_scale(
                float(scale),
                phase="locator",
                warm_start_reduced=initial_state if idx == 0 else previous_state,
                make_plots=False,
            )
            records.append(record)

            if previous_count is None:
                if not record.converged:
                    self._write_records(records, self.tables_dir / "locator_records.csv")
                    raise RuntimeError(
                        f"First locator {value_label} {scale:.15f} did not converge after "
                        f"{self.config.nr_of_tries} attempts. --factor-start may already be at or past "
                        "the bifurcation/solvability boundary."
                )
                previous_count = record.complex_count
                last_safe_scale = float(scale)
                last_safe_file = state_file
                last_safe_count = record.complex_count
                continue

            if not record.converged:
                assert last_safe_scale is not None and last_safe_file is not None and last_safe_count is not None
                print(
                    f"[INFO] Non-converged locator point after retries; "
                    f"bracketing {value_label}: [{last_safe_scale:.15f}, {scale:.15f}]"
                )
                self._write_records(records, self.tables_dir / "locator_records.csv")
                return last_safe_scale, float(scale), last_safe_file, int(last_safe_count), records

            if not self._same_complex_count(record.complex_count, previous_count):
                assert last_safe_scale is not None and last_safe_file is not None and last_safe_count is not None
                print(
                    f"[INFO] Bifurcation bracket found by complex-count change: "
                    f"{value_label}=[{last_safe_scale:.15f}, {scale:.15f}] "
                    f"complex_count {previous_count} -> {record.complex_count}"
                )
                self._write_records(records, self.tables_dir / "locator_records.csv")
                return last_safe_scale, float(scale), last_safe_file, int(last_safe_count), records

            if record.complex_count != previous_count:
                print(
                    f"[INFO] Ignoring one-count complex eigenvalue fluctuation at {value_label} {scale:.15f}: "
                    f"{previous_count} -> {record.complex_count}"
                )
            last_safe_scale = float(scale)
            last_safe_file = state_file
            last_safe_count = previous_count

        self._write_records(records, self.tables_dir / "locator_records.csv")
        raise RuntimeError("No bifurcation detected in current interval.")

    def _load_initial_state(self) -> tuple[Optional[np.ndarray], Optional[float]]:
        if self.config.initial_state_file is None:
            return None, None

        state_file = Path(self.config.initial_state_file)
        reduced_state = self._load_reduced_state(state_file)
        state_scale = self._load_state_scale(state_file)
        if state_scale is None:
            print(f"[INFO] Loaded initial warm-start state from {state_file}")
        else:
            print(
                f"[INFO] Loaded initial warm-start state from {state_file} "
                f"at {self._continuation_label()}={state_scale:.15f}"
            )
        return reduced_state, state_scale

    def _validate_reduced_state(self, state: np.ndarray, state_file: str | Path) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64).reshape(-1)
        if state.size != self.solver.Nt:
            raise ValueError(
                f"State file {state_file} has reduced state length {state.size}, "
                f"expected {self.solver.Nt}"
            )
        return state.copy()

    def _load_reduced_state(self, state_file: str | Path) -> np.ndarray:
        with np.load(state_file, allow_pickle=True) as data:
            if "x_reduced" in data:
                return self._validate_reduced_state(np.asarray(data["x_reduced"], dtype=np.float64), state_file)
            if "x" in data:
                # Old SparseNewtonSolver state file convention: x may be reduced/full depending on source.
                x = np.asarray(data["x"], dtype=np.float64)
                if x.size == self.solver.Nt:
                    return self._validate_reduced_state(x, state_file)
                if x.size == self.solver.Nt0:
                    self.solver.set_state_from_full(x)
                    return self.solver.x.copy()
            if "x_full" in data:
                self.solver.set_state_from_full(np.asarray(data["x_full"], dtype=np.float64))
                return self.solver.x.copy()
        raise ValueError(f"Could not load reduced state from {state_file}")

    def _load_state_scale(self, state_file: str | Path) -> Optional[float]:
        with np.load(state_file, allow_pickle=True) as data:
            if "continuation_parameter" in data:
                saved_label = str(np.asarray(data["continuation_parameter"]).reshape(-1)[0])
                expected_label = self._continuation_label()
                if saved_label != expected_label:
                    print(
                        f"[WARN] State file was saved for {saved_label}, "
                        f"but this run is using {expected_label}."
                    )

            keys = ("continuation_value", "delta_power", "scale", "factor")
            if not self.config.use_delta_power:
                keys = ("continuation_value", "scale", "factor")

            for key in keys:
                if key in data:
                    values = np.asarray(data[key], dtype=np.float64).reshape(-1)
                    if values.size and np.isfinite(values[0]):
                        return float(values[0])
        return None

    def refine_bifurcation_bracket(
        self,
        low_scale: float,
        high_scale: float,
        low_file: str,
        low_complex: int,
    ) -> tuple[BifurcationBracket, list[ScaleEvaluation]]:
        """Refine a bracket by bisection."""
        print("\n[INFO] Refining bifurcation bracket")
        value_label = self._continuation_label()
        records: list[ScaleEvaluation] = []
        low_state = self._load_reduced_state(low_file)
        high_complex: Optional[int] = None

        while (high_scale - low_scale) > self.config.target_precision:
            mid_scale = 0.5 * (low_scale + high_scale)
            record, mid_state, mid_file = self.evaluate_scale(
                mid_scale,
                phase="bisection",
                warm_start_reduced=low_state,
                make_plots=False,
            )
            records.append(record)

            if record.converged and self._same_complex_count(record.complex_count, low_complex):
                low_scale = mid_scale
                low_file = mid_file
                low_state = mid_state
            else:
                high_scale = mid_scale
                high_complex = record.complex_count
                if not record.converged:
                    print(
                        "[INFO] Bisection midpoint did not converge after retries; "
                        "using it as the unsafe/high side"
                    )

            print(
                f"[INFO] Current {value_label} bracket: [{low_scale:.15f}, {high_scale:.15f}], "
                f"width={high_scale - low_scale:.3e}"
            )

        if high_complex is None:
            # Evaluate high endpoint once if all bisection midpoints stayed on low side.
            high_record, _, _ = self.evaluate_scale(
                high_scale,
                phase="bisection_high",
                warm_start_reduced=low_state,
                make_plots=False,
            )
            records.append(high_record)
            high_complex = high_record.complex_count

        bracket = BifurcationBracket(
            low_scale=float(low_scale),
            high_scale=float(high_scale),
            low_complex_count=int(low_complex),
            high_complex_count=int(high_complex),
            low_state_file=str(low_file),
            bracket_width=float(high_scale - low_scale),
            scale_c=float(high_scale),
        )
        self._write_records(records, self.tables_dir / "bisection_records.csv")
        (self.output_dir / "bracket.json").write_text(json.dumps(asdict(bracket), indent=2))
        return bracket, records

    def estimate_critical_scale(self) -> tuple[BifurcationBracket, list[ScaleEvaluation]]:
        low, high, low_file, low_complex, locator_records = self.locate_first_bifurcation()
        bracket, bisection_records = self.refine_bifurcation_bracket(low, high, low_file, low_complex)
        value_label = self._continuation_label()
        print(
            f"\n[INFO] Refined bracket: [{bracket.low_scale:.15f}, {bracket.high_scale:.15f}]\n"
            f"[INFO] Final bracket width: {bracket.bracket_width:.3e}\n"
            f"[INFO] Estimated critical {value_label} = {bracket.scale_c:.15f}"
        )
        return bracket, locator_records + bisection_records

    def run_plotting_sweep(self, bracket: BifurcationBracket) -> pd.DataFrame:
        """Recompute a fresh fine plotting grid after locating ``scale_c``.

        This deliberately discards the coarse locator/bisection continuation
        path. The critical scale is first estimated by bisection, then a new
        scale grid is built on the safe side:

            scale = scale_c - distance

        with linear spacing far from the bifurcation and logarithmic spacing in
        ``distance`` close to it. The closest point is kept outside the final
        bracket by a safety margin so the plotting sweep does not accidentally
        sample inside the uncertain/unsafe interval.

        The fixed points/eigenvalues are recomputed from scratch on this grid in
        monotone continuation order from ``factor_start`` toward ``scale_c``.
        """
        print("\n[INFO] Starting clean fine-grid plotting sweep")

        value_label = self._continuation_label()
        scale_c = float(bracket.scale_c)
        bracket_width = float(bracket.bracket_width)
        safe_max_scale = float(bracket.low_scale)

        min_distance = max(float(self.config.log_distance_min), 2.0 * bracket_width)
        max_distance = float(self.config.log_distance_max)
        if max_distance <= min_distance:
            max_distance = 10.0 * min_distance

        linear_stop = scale_c - max_distance
        if linear_stop > self.config.factor_start and self.config.n_linear_points > 1:
            linear_scales = np.linspace(self.config.factor_start, linear_stop, self.config.n_linear_points)
        else:
            linear_scales = np.array([self.config.factor_start], dtype=np.float64)

        log_distances = np.geomspace(max_distance, min_distance, self.config.n_log_points)
        log_scales = scale_c - log_distances

        plot_scales = np.concatenate([linear_scales, log_scales])
        plot_scales = plot_scales[
            (plot_scales >= self.config.factor_start)
            & (plot_scales < safe_max_scale)
            & (plot_scales < scale_c - min_distance * 0.999999)
        ]
        plot_scales = np.unique(np.round(plot_scales, 15))
        plot_scales.sort()

        if plot_scales.size == 0:
            raise RuntimeError("Fine plotting grid is empty. Check scale_c/bracket/log-distance settings.")

        print(f"[INFO] Estimated critical {value_label}: {scale_c:.15f}")
        print(f"[INFO] Last safe bisection:     {safe_max_scale:.15f}")
        print(f"[INFO] Bracket width:           {bracket_width:.3e}")
        print(f"[INFO] Fine-grid min distance:  {min_distance:.3e}")
        print(f"[INFO] Fine-grid max distance:  {max_distance:.3e}")
        print(f"[INFO] Number of plot points:   {len(plot_scales)}")
        print(f"[INFO] First plot {value_label}: {plot_scales[0]:.15f}")
        print(f"[INFO] Last plot {value_label}:  {plot_scales[-1]:.15f}")
        print(f"[INFO] Last distance to bif:    {scale_c - plot_scales[-1]:.3e}")

        # Important: start the plotting sweep with a fresh solver so it does not
        # inherit the final bisection state. This makes the plot-grid stage a
        # genuine recomputation on the new grid, matching the intended old-code
        # workflow but with much denser spacing near scale_c.
        self.solver = self._make_solver()
        self.plotter = self._make_plotter()

        records: list[ScaleEvaluation] = []
        warm_state, _initial_scale = self._load_initial_state()
        for idx, scale in enumerate(plot_scales):
            record, warm_state, _ = self.evaluate_scale(
                float(scale),
                phase="plotgrid",
                warm_start_reduced=warm_state,
                scale_c=scale_c,
                make_plots=self.config.make_diagnostic_plots,
            )
            records.append(record)

        table = self._write_records(records, self.tables_dir / "bifurcation_tracking_plot_grid.csv")
        print(f"[INFO] Saved plotting sweep metadata: {self.tables_dir / 'bifurcation_tracking_plot_grid.csv'}")
        return table

    def plot_tracking_summary(self, tracking: pd.DataFrame, filename: str = "bifurcation_tracking_summary.pdf") -> Path:
        """Plot complex count and leading real part over distance-to-bifurcation."""
        import matplotlib.pyplot as plt

        output = self.output_dir / filename
        fig, ax1 = plt.subplots(figsize=(8, 5))
        x = tracking["distance_to_bifurcation"].to_numpy(dtype=float)
        ax1.plot(x, tracking["complex_count"], marker="o", linewidth=1)
        ax1.set_xscale("log")
        ax1.invert_xaxis()
        if self.config.use_delta_power:
            ax1.set_xlabel(r"$\Delta P_c - \Delta P$")
        else:
            ax1.set_xlabel(r"$\mathrm{scale}_c - \mathrm{scale}$")
        ax1.set_ylabel("number of complex eigenvalues")
        ax2 = ax1.twinx()
        ax2.plot(x, tracking["leading_real_part"], marker="x", linewidth=1)
        ax2.set_ylabel("leading real part")
        fig.tight_layout()
        fig.savefig(output, dpi=300)
        plt.close(fig)
        return output

    @staticmethod
    def _write_records(records: Sequence[ScaleEvaluation], path: Path) -> pd.DataFrame:
        table = pd.DataFrame([asdict(record) for record in records])
        table.to_csv(path, index=False)
        return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyPardiso bifurcation locator + bisection + pitchfork plot grid")
    parser.add_argument("--nodes-csv", required=True)
    parser.add_argument("--lines-csv", required=True)
    parser.add_argument("--workdir", default=".")
    add_script_solver_parameter_arguments(parser)
    parser.add_argument("--n-gen", type=int, default=None)
    parser.add_argument(
        "--initial-state-file",
        "--state-file",
        dest="initial_state_file",
        default=None,
        help=(
            "Optional .npz state file to warm-start continuation. If it contains "
            "a continuation value above --factor-start, the locator resumes from that value."
        ),
    )
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--month", type=int, default=2)
    parser.add_argument("--day", type=int, default=3)
    parser.add_argument("--hour", type=int, default=10)

    parser.add_argument("--increase-countries", nargs="+", default=["FR"])
    parser.add_argument("--reduce-countries", nargs="+", default=["BA", "ME", "RS", "RO"])
    parser.add_argument(
        "--increase-node-ids",
        nargs="*",
        default=[],
        help="Optional nodes.csv id values to scale up. If provided, overrides --increase-countries.",
    )
    parser.add_argument(
        "--reduce-node-ids",
        nargs="*",
        default=[],
        help="Optional nodes.csv id values to compensate/reduce. If provided, overrides --reduce-countries.",
    )
    parser.add_argument("--change-only-generators", action="store_true")
    parser.add_argument(
        "--clamp-generators-at-zero",
        action="store_true",
        help="After applying scale or delta-power changes, clamp generator rows to non-negative power.",
    )
    single_side_group = parser.add_mutually_exclusive_group()
    single_side_group.add_argument(
        "--increase-only",
        action="store_true",
        help=(
            "Perturb only the increase selection. The reduce selection/country "
            "fallback is skipped entirely and total system power is not "
            "conserved (no --reduce-countries/--reduce-node-ids required)."
        ),
    )
    single_side_group.add_argument(
        "--reduce-only",
        action="store_true",
        help=(
            "Perturb only the reduce selection. The increase selection/country "
            "fallback is skipped entirely and total system power is not "
            "conserved (no --increase-countries/--increase-node-ids required)."
        ),
    )
    slack_group = parser.add_mutually_exclusive_group()
    slack_group.add_argument(
        "--slack-node-id",
        type=int,
        default=None,
        help=(
            "nodes.csv id of the node to use as the solver's numerical fixed/reference "
            "bus (the one that silently absorbs any power imbalance, e.g. under "
            "--increase-only/--reduce-only). Must be a non-generator node. Default: "
            "whichever node is last in nodes.csv (unchanged pre-existing behavior)."
        ),
    )
    slack_group.add_argument(
        "--slack-node-random",
        action="store_true",
        help="Pick the fixed/reference bus uniformly at random among non-generator nodes.",
    )
    parser.add_argument(
        "--slack-random-seed",
        type=int,
        default=None,
        help="Seed for --slack-node-random, for reproducible random slack selection.",
    )
    parser.add_argument(
        "--power-balance-mode",
        choices=["single_slack", "common_frequency"],
        default="single_slack",
        help=(
            "'single_slack' (default): the solver drops the fixed/reference bus's own "
            "equation, so any power imbalance is silently absorbed there. "
            "'common_frequency': every node's equation is enforced, including the fixed "
            "bus's, using one shared frequency-deviation unknown -- an imbalance shows up "
            "as a genuine nonzero frequency deviation instead. Mutually exclusive with "
            "--slack-node-id/--slack-node-random."
        ),
    )

    parser.add_argument("--factor-start", type=float, default=1.0)
    parser.add_argument("--factor-end", type=float, default=3.75)
    parser.add_argument("--initial-step", type=float, default=5e-3)
    parser.add_argument("--target-precision", type=float, default=1e-10)
    parser.add_argument(
        "--use-delta-power",
        action="store_true",
        help=(
            "Use an absolute total power change instead of a multiplicative scale. "
            "In this mode --factor-start, --factor-end, --initial-step, "
            "--target-precision, and log-distance values are interpreted in power units."
        ),
    )

    parser.add_argument("--n-linear-points", type=int, default=80)
    parser.add_argument("--n-log-points", type=int, default=180)
    parser.add_argument("--log-distance-max", type=float, default=1e-2)
    parser.add_argument("--log-distance-min", type=float, default=1e-10)

    parser.add_argument(
        "--nr-of-tries",
        type=int,
        default=1,
        help=(
            "Maximum repeated Newton solve attempts at one continuation point. "
            "If all attempts fail during locator/bisection, that point is treated as the unsafe side."
        ),
    )
    parser.add_argument("--eig-k", type=int, default=200)
    parser.add_argument("--eig-sigma", type=float, default=1e-8)
    parser.add_argument("--eig-tol", type=float, default=0.0)
    parser.add_argument("--eig-maxiter", type=int, default=50_000)
    parser.add_argument("--complex-tol", type=float, default=1e-8)
    parser.add_argument("--which", type=str, default=None, help="Which eigenvalues to compute (passed to scipy.sparse.linalg.eigs)")

    parser.add_argument("--output-dir", default="bifurcation_results")
    parser.add_argument("--skip-plotting-sweep", action="store_true")
    parser.add_argument("--no-diagnostic-plots", action="store_true")
    parser.add_argument("--diagnostic-plot-format", choices=["pdf", "png", "svg"], default="pdf")
    parser.add_argument("--show-diagnostic-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.increase_only:
        power_change_mode = "increase_only"
    elif args.reduce_only:
        power_change_mode = "reduce_only"
    else:
        power_change_mode = "both"
    config = BifurcationRunConfig(
        nodes_csv=args.nodes_csv,
        lines_csv=args.lines_csv,
        solver_params=script_solver_parameters_from_args(args),
        workdir=args.workdir,
        year=args.year,
        month=args.month,
        day=args.day,
        hour=args.hour,
        n_gen=args.n_gen,
        initial_state_file=args.initial_state_file,
        factor_start=args.factor_start,
        factor_end=args.factor_end,
        initial_step=args.initial_step,
        target_precision=args.target_precision,
        use_delta_power=args.use_delta_power,
        n_linear_points=args.n_linear_points,
        n_log_points=args.n_log_points,
        log_distance_max=args.log_distance_max,
        log_distance_min=args.log_distance_min,
        increase_countries=tuple(args.increase_countries),
        reduce_countries=tuple(args.reduce_countries),
        increase_node_ids=tuple(args.increase_node_ids),
        reduce_node_ids=tuple(args.reduce_node_ids),
        change_only_generators=args.change_only_generators,
        clamp_generators_at_zero=args.clamp_generators_at_zero,
        power_change_mode=power_change_mode,
        power_balance_mode=args.power_balance_mode,
        slack_node_id=args.slack_node_id,
        slack_node_random=args.slack_node_random,
        slack_random_seed=args.slack_random_seed,
        nr_of_tries=args.nr_of_tries,
        eig_k=args.eig_k,
        eig_sigma=args.eig_sigma,
        eig_tol=args.eig_tol,
        eig_maxiter=args.eig_maxiter,
        complex_tol=args.complex_tol,
        which=args.which,
        output_dir=args.output_dir,
        make_diagnostic_plots=not args.no_diagnostic_plots,
        diagnostic_plot_format=args.diagnostic_plot_format,
        show_diagnostic_plots=args.show_diagnostic_plots,
    )
    search = PyPardisoPitchforkBifurcationSearch(config)
    bracket, _records = search.estimate_critical_scale()

    if not args.skip_plotting_sweep:
        tracking = search.run_plotting_sweep(bracket)
        summary = search.plot_tracking_summary(tracking)
        print(f"[INFO] Tracking summary written to {summary}")

    print("\n[INFO] Bifurcation search and plotting sweep finished")


if __name__ == "__main__":
    main()
