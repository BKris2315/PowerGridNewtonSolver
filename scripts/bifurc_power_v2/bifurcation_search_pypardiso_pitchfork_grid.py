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

    factor_start: float = 1.0
    factor_end: float = 3.75
    initial_step: float = 5e-3
    target_precision: float = 1e-10

    n_linear_points: int = 80
    n_log_points: int = 180
    log_distance_max: float = 1e-2
    log_distance_min: float = 1e-10

    increase_countries: tuple[str, ...] = ("FR",)
    reduce_countries: tuple[str, ...] = ("BA", "ME", "RS", "RO")
    change_only_generators: bool = False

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
# Power schedule
# ---------------------------------------------------------------------------
class CountryPowerSchedule:
    """Country-level power perturbation matching the old bifurcation script.

    For a scale ``s``, powers in ``increase_countries`` are multiplied by ``s``.
    The resulting total increase is redistributed evenly as a negative change
    over ``reduce_countries`` so the total power sum remains unchanged.

    Each scale is constructed from the original base dispatch, not from the
    previously modified nodes. This makes bisection and plot-grid evaluation
    deterministic and order independent.
    """

    def __init__(
        self,
        base_nodes: pd.DataFrame,
        increase_countries: Sequence[str],
        reduce_countries: Sequence[str],
        change_only_generators: bool = False,
    ) -> None:
        self.base_nodes = base_nodes.copy()
        self.increase_countries = tuple(increase_countries)
        self.reduce_countries = tuple(reduce_countries)
        self.change_only_generators = bool(change_only_generators)
        self._validate()

    def _validate(self) -> None:
        missing = {"power", "country"} - set(self.base_nodes.columns)
        if missing:
            raise ValueError(f"nodes.csv is missing columns: {sorted(missing)}")
        if self.change_only_generators and "gen_damping" not in self.base_nodes.columns:
            raise ValueError("change_only_generators=True requires gen_damping column")

    def nodes_for_scale(self, scale: float) -> tuple[pd.DataFrame, float, float]:
        """Return scaled nodes plus ``(total_increase, total_reduction)``."""
        nodes = self.base_nodes.copy()
        inc_mask = nodes["country"].isin(self.increase_countries)
        red_mask = nodes["country"].isin(self.reduce_countries)
        if self.change_only_generators:
            gen_mask = nodes["gen_damping"].to_numpy(dtype=float) != 0.0
            inc_mask &= gen_mask
            red_mask &= gen_mask

        if int(inc_mask.sum()) == 0:
            raise ValueError(f"No nodes selected for increase countries {self.increase_countries}")
        if int(red_mask.sum()) == 0:
            raise ValueError(f"No nodes selected for reduce countries {self.reduce_countries}")

        original_sum = float(nodes["power"].sum())
        nodes.loc[inc_mask, "power"] *= float(scale)
        total_increase = float(nodes["power"].sum() - original_sum)
        nodes.loc[red_mask, "power"] -= total_increase / int(red_mask.sum())
        total_reduction = float(nodes["power"].sum() - original_sum)
        return nodes, total_increase, total_reduction


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------
class PyPardisoPitchforkBifurcationSearch:
    """Bifurcation locator + bisection + pitchfork plotting sweep."""

    def __init__(self, config: BifurcationRunConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.states_dir = self.output_dir / "states"
        self.eigen_dir = self.output_dir / "eigenvalues"
        self.tables_dir = self.output_dir / "tables"
        self.diagnostics_dir = self.output_dir / "diagnostics"
        
        for directory in (self.states_dir, self.eigen_dir, self.tables_dir, self.diagnostics_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.base_nodes = pd.read_csv(config.nodes_csv)
        self.power_schedule = CountryPowerSchedule(
            self.base_nodes,
            increase_countries=config.increase_countries,
            reduce_countries=config.reduce_countries,
            change_only_generators=config.change_only_generators,
        )
        self.solver = self._make_solver()
        self.plotter = self._make_plotter()

    def _make_solver(self) -> GridNewtonSolver:
        return GridNewtonSolver.from_node_line_csvs(
            nodes_csv=self.config.nodes_csv,
            lines_csv=self.config.lines_csv,
            params=self.config.solver_params,
            year=self.config.year,
            month=self.config.month,
            day=self.config.day,
            hour=self.config.hour,
            workdir=self.config.workdir,
            n_gen=self.config.n_gen,
            use_extra_power=False,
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

    def _apply_scale(self, scale: float) -> tuple[float, float]:
        nodes_scaled, total_inc, total_red = self.power_schedule.nodes_for_scale(scale)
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
        result = self.solver.solve_fixed_point(store_jacobian=False)
        # Optional repeated refinement, similar in spirit to NR_OF_TRIES in the old script.
        # for _ in range(max(0, self.config.nr_of_tries - 1)):
            # result = self.solver.solve_fixed_point(store_jacobian=False)
        elapsed = time.perf_counter() - start
        full_state = result.last_fixed_point.copy() if result.fixed_points else self.solver._full_state().copy()  # type: ignore[attr-defined]
        return (
            bool(result.converged),
            float(result.final_error),
            int(result.iterations),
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

    def _save_diagnostic_plots(self, full_state: np.ndarray, scale: float, phase: str) -> None:
        if self.plotter is None:
            return
        self.solver.set_state_from_full(full_state)
        safe = f"{scale:.15f}"
        outdir = self.diagnostics_dir / f"{phase}_scale{safe}"
        prefix = f"{phase}_scale{safe}"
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
        scale_c: Optional[float] = None,
        make_plots: Optional[bool] = None,
    ) -> tuple[ScaleEvaluation, np.ndarray, str]:
        """Solve fixed point, compute eigenvalues, save state/eigen files."""
        total_inc, total_red = self._apply_scale(scale)
        print(
            f"\n[INFO] {phase}: scale={scale:.15f} "
            f"(inc={total_inc:.6g}, red={total_red:.6g})"
        )
        converged, final_error, iterations, full_state, reduced_state, elapsed = self._solve_fixed_point(warm_start_reduced)
        jacobian = self._jacobian_from_state(full_state)
        eigen, complex_count, leading_real, min_abs, max_residual = self._compute_eigen_metrics(jacobian)

        timestamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S.%f")[:-3]
        safe = f"{scale:.15f}"
        state_file = self.states_dir / f"state_{phase}_{timestamp}_scale{safe}.npz"
        eigen_file = self.eigen_dir / f"eigenvalues_{phase}_scale{safe}.npz"

        np.savez_compressed(
            state_file,
            scale=float(scale),
            x_full=full_state,
            x_reduced=reduced_state,
            power=self.solver.power.copy(),
            converged=converged,
            final_error=final_error,
            iterations=iterations,
        )
        np.savez_compressed(
            eigen_file,
            scale=float(scale),
            eigvals=eigen.eigenvalues,
            eigvecs=eigen.eigenvectors,
            residuals=eigen.residuals,
            jacobian_shape=np.asarray(eigen.jacobian_shape, dtype=np.int64),
            complex_count=complex_count,
            leading_real_part=leading_real,
            min_abs_eigenvalue=min_abs,
            max_eigen_residual=max_residual,
        )

        if make_plots if make_plots is not None else self.config.make_diagnostic_plots:
            self._save_diagnostic_plots(full_state, scale, phase)

        distance = None if scale_c is None else float(scale_c - scale)
        record = ScaleEvaluation(
            phase=phase,
            scale=float(scale),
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
            f"[INFO] scale={scale:.15f}, converged={converged}, "
            f"complex={complex_count}, leading_real={leading_real:.6e}, elapsed={elapsed:.2f}s"
        )
        return record, reduced_state.copy(), str(state_file)

    def locate_first_bifurcation(self) -> tuple[float, float, str, int, list[ScaleEvaluation]]:
        """Coarse continuation pass to locate the first complex-count transition."""
        print("\n[INFO] Starting fast bifurcation locator pass")
        scales = build_scale_grid(self.config.factor_start, self.config.factor_end, self.config.initial_step)
        records: list[ScaleEvaluation] = []
        previous_count: Optional[int] = None
        previous_state: Optional[np.ndarray] = None
        previous_file: Optional[str] = None
        last_safe_scale: Optional[float] = None
        last_safe_file: Optional[str] = None
        last_safe_count: Optional[int] = None

        for idx, scale in enumerate(scales):
            record, previous_state, state_file = self.evaluate_scale(
                float(scale),
                phase="locator",
                warm_start_reduced=None if idx == 0 else previous_state,
                make_plots=False,
            )
            records.append(record)

            if previous_count is None:
                previous_count = record.complex_count
                previous_file = state_file
                last_safe_scale = float(scale)
                last_safe_file = state_file
                last_safe_count = record.complex_count
                continue

            if record.complex_count != previous_count:
                assert last_safe_scale is not None and last_safe_file is not None and last_safe_count is not None
                print(f"[INFO] Bifurcation bracket found: [{last_safe_scale:.15f}, {scale:.15f}]")
                self._write_records(records, self.tables_dir / "locator_records.csv")
                return last_safe_scale, float(scale), last_safe_file, int(last_safe_count), records

            previous_count = record.complex_count
            previous_file = state_file
            last_safe_scale = float(scale)
            last_safe_file = state_file
            last_safe_count = record.complex_count

        self._write_records(records, self.tables_dir / "locator_records.csv")
        raise RuntimeError("No bifurcation detected in current interval.")

    def _load_reduced_state(self, state_file: str | Path) -> np.ndarray:
        data = np.load(state_file, allow_pickle=True)
        if "x_reduced" in data:
            return np.asarray(data["x_reduced"], dtype=np.float64)
        if "x" in data:
            # Old SparseNewtonSolver state file convention: x may be reduced/full depending on source.
            x = np.asarray(data["x"], dtype=np.float64)
            if x.size == self.solver.Nt:
                return x.copy()
        if "x_full" in data:
            self.solver.set_state_from_full(np.asarray(data["x_full"], dtype=np.float64))
            return self.solver.x.copy()
        raise ValueError(f"Could not load reduced state from {state_file}")

    def refine_bifurcation_bracket(
        self,
        low_scale: float,
        high_scale: float,
        low_file: str,
        low_complex: int,
    ) -> tuple[BifurcationBracket, list[ScaleEvaluation]]:
        """Refine a bracket by bisection."""
        print("\n[INFO] Refining bifurcation bracket")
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

            if record.complex_count == low_complex:
                low_scale = mid_scale
                low_file = mid_file
                low_state = mid_state
            else:
                high_scale = mid_scale
                high_complex = record.complex_count

            print(
                f"[INFO] Current bracket: [{low_scale:.15f}, {high_scale:.15f}], "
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
        print(
            f"\n[INFO] Refined bracket: [{bracket.low_scale:.15f}, {bracket.high_scale:.15f}]\n"
            f"[INFO] Final bracket width: {bracket.bracket_width:.3e}\n"
            f"[INFO] Estimated critical scale scale_c = {bracket.scale_c:.15f}"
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

        print(f"[INFO] Estimated scale_c:       {scale_c:.15f}")
        print(f"[INFO] Last safe bisection:     {safe_max_scale:.15f}")
        print(f"[INFO] Bracket width:           {bracket_width:.3e}")
        print(f"[INFO] Fine-grid min distance:  {min_distance:.3e}")
        print(f"[INFO] Fine-grid max distance:  {max_distance:.3e}")
        print(f"[INFO] Number of plot scales:   {len(plot_scales)}")
        print(f"[INFO] First plot scale:        {plot_scales[0]:.15f}")
        print(f"[INFO] Last plot scale:         {plot_scales[-1]:.15f}")
        print(f"[INFO] Last distance to bif:    {scale_c - plot_scales[-1]:.3e}")

        # Important: start the plotting sweep with a fresh solver so it does not
        # inherit the final bisection state. This makes the plot-grid stage a
        # genuine recomputation on the new grid, matching the intended old-code
        # workflow but with much denser spacing near scale_c.
        self.solver = self._make_solver()
        self.plotter = self._make_plotter()

        records: list[ScaleEvaluation] = []
        warm_state: Optional[np.ndarray] = None
        for idx, scale in enumerate(plot_scales):
            record, warm_state, _ = self.evaluate_scale(
                float(scale),
                phase="plotgrid",
                warm_start_reduced=None if idx == 0 else warm_state,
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
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--month", type=int, default=2)
    parser.add_argument("--day", type=int, default=3)
    parser.add_argument("--hour", type=int, default=10)

    parser.add_argument("--increase-countries", nargs="+", default=["FR"])
    parser.add_argument("--reduce-countries", nargs="+", default=["BA", "ME", "RS", "RO"])
    parser.add_argument("--change-only-generators", action="store_true")

    parser.add_argument("--factor-start", type=float, default=1.0)
    parser.add_argument("--factor-end", type=float, default=3.75)
    parser.add_argument("--initial-step", type=float, default=5e-3)
    parser.add_argument("--target-precision", type=float, default=1e-10)

    parser.add_argument("--n-linear-points", type=int, default=80)
    parser.add_argument("--n-log-points", type=int, default=180)
    parser.add_argument("--log-distance-max", type=float, default=1e-2)
    parser.add_argument("--log-distance-min", type=float, default=1e-10)

    parser.add_argument("--nr-of-tries", type=int, default=1)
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
        factor_start=args.factor_start,
        factor_end=args.factor_end,
        initial_step=args.initial_step,
        target_precision=args.target_precision,
        n_linear_points=args.n_linear_points,
        n_log_points=args.n_log_points,
        log_distance_max=args.log_distance_max,
        log_distance_min=args.log_distance_min,
        increase_countries=tuple(args.increase_countries),
        reduce_countries=tuple(args.reduce_countries),
        change_only_generators=args.change_only_generators,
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
