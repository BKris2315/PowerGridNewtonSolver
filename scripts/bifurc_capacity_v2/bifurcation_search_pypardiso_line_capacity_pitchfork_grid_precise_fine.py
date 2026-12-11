"""Line-capacity bifurcation search using the refactored PyPardiso pipeline.

This script is the line-capacity analogue of
``bifurcation_search_pypardiso_pitchfork_grid.py``.

Workflow
--------
1. Fast coarse continuation to locate the first bifurcation bracket while
   decreasing all line susceptances/capacities by a global factor ``bij_scale``.
2. Bisection refinement to estimate the critical scale ``scale_c``.
3. Rerun a clean plotting sweep up to the critical point using:
   - linear spacing far from the bifurcation
   - logarithmic spacing in distance-to-bifurcation near ``scale_c``

The old version used ``SparseNewtonSolver`` and rebuilt the eigenvalue Jacobian
separately. This version uses:

- ``GridNewtonSolver`` for the fixed-point solve
- ``stability_analysis_refactored`` for reduced Jacobian extraction/eigenpairs
- optional ``GridNewtonSolverPlotter`` diagnostics after each solved state

The bifurcation indicator follows the old line-capacity script: it detects the
first point where the number of complex eigenvalues decreases.
"""

from __future__ import annotations

import argparse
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

while not os.getcwd().endswith("PowerGridNewtonSolver"):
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
    raise ImportError(
        "Could not import stability_analysis_refactored. Make sure it's on PYTHONPATH."
    )   

@dataclass(frozen=True)
class LineCapacityBifurcationConfig:
    """Configuration for line-capacity bifurcation search."""

    nodes_csv: str | Path
    lines_csv: str | Path
    solver_params: SolverParameters = field(default_factory=script_default_solver_parameters)
    workdir: str | Path = "."
    year: int = 2022
    month: int = 2
    day: int = 3
    hour: int = 10
    n_gen: Optional[int] = None

    scale_start: float = 1.0
    scale_end: float = 0.25
    initial_step: float = 1e-3
    target_precision: float = 1e-10

    n_linear_points: int = 80
    n_log_points: int = 180
    log_distance_max: float = 1e-2
    log_distance_min: float = 1e-10

    eig_k: int = 50
    eig_sigma: float = 1e-8
    eig_tol: float = 0.0
    eig_maxiter: int = 50_000
    complex_tol: float = 1e-8

    output_dir: str | Path = "bifurcation_line_capacity_results"
    store_jacobians: bool = False

    make_diagnostic_plots: bool = False
    diagnostic_plot_format: str = "pdf"
    show_diagnostic_plots: bool = False


@dataclass(frozen=True)
class EquilibriumRecord:
    """Saved information for one evaluated line-capacity scale."""

    scale: float
    converged: bool
    final_error: float
    newton_iterations: int
    complex_count: int
    leading_real_part: float
    min_abs_eigenvalue: float
    elapsed_seconds: float
    state_file: str
    eigen_file: str


@dataclass(frozen=True)
class BracketResult:
    """Result of the line-capacity bifurcation search."""

    safe_scale: float
    unsafe_scale: float
    safe_complex_count: int
    unsafe_complex_count: int
    critical_scale: float
    bracket_width: float
    safe_state_file: str


def build_decreasing_grid(start: float, stop: float, step: float) -> np.ndarray:
    """Build a monotone decreasing grid from ``start`` down to ``stop``."""
    if step <= 0.0:
        raise ValueError("step must be positive")
    if start <= stop:
        raise ValueError("Expected start > stop for decreasing line-capacity sweep")

    n_steps = int(np.floor((start - stop) / step))
    scales = start - step * np.arange(n_steps + 1, dtype=np.float64)
    if scales[-1] > stop:
        scales = np.append(scales, stop)
    return np.round(scales, 15)


def build_pitchfork_plot_grid_decreasing(
    start: float,
    critical_scale: float,
    n_linear_points: int,
    n_log_points: int,
    log_distance_max: float,
    log_distance_min: float,
) -> np.ndarray:
    """Build plotting grid for decreasing line-capacity bifurcation.

    The physical sweep is from high capacity ``start`` toward lower capacity.
    Near the bifurcation, density is placed in ``d = scale - critical_scale``.
    """
    if start <= critical_scale:
        raise ValueError("Expected start > critical_scale for decreasing sweep")

    linear_stop = critical_scale + log_distance_max

    if linear_stop < start:
        linear_scales = np.linspace(start, linear_stop, n_linear_points)
    else:
        linear_scales = np.array([start], dtype=np.float64)

    log_distances = np.geomspace(log_distance_max, log_distance_min, n_log_points)
    log_scales = critical_scale + log_distances

    plot_scales = np.concatenate([linear_scales, log_scales])
    plot_scales = plot_scales[(plot_scales <= start) & (plot_scales > critical_scale)]
    plot_scales = np.unique(np.round(plot_scales, 15))
    plot_scales.sort()
    return plot_scales[::-1]


class LineCapacityBifurcationSearch:
    """Bifurcation search driven by a global line-capacity multiplier."""

    def __init__(self, config: LineCapacityBifurcationConfig) -> None:
        self.config = config

        self.output_dir = Path(config.output_dir)
        self.states_dir = self.output_dir / "states"
        self.eigen_dir = self.output_dir / "eigenvalues"
        self.tables_dir = self.output_dir / "tables"
        self.diagnostics_dir = self.output_dir / "diagnostics"
        for directory in (self.states_dir, self.eigen_dir, self.tables_dir, self.diagnostics_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.solver = self._make_solver()
        self.base_bij = self._get_bij_array().copy()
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
                "Run without --diagnostic-plots or put solver_plotting.py on PYTHONPATH."
            )
        return GridNewtonSolverPlotter(self.solver)

    def _get_bij_array(self) -> np.ndarray:
        """Return the solver's line-capacity/susceptance array across naming variants."""
        for name in ("b_ij", "bij"):
            if hasattr(self.solver, name):
                return getattr(self.solver, name)
        raise AttributeError("Solver has neither 'b_ij' nor 'bij' line-capacity array")

    def _set_bij_from_scale(self, scale: float) -> None:
        """Set line capacities absolutely to ``base_bij * scale``.

        Do not call ``scale_all_line_bij`` here: that helper multiplies the
        *current* values and would make the continuation cumulative during
        locator/bisection/plot-grid phases.
        """
        target = self.base_bij * float(scale)
        bij_array = self._get_bij_array()
        bij_array[:] = target


    def _set_warm_start(self, reduced_state: Optional[np.ndarray]) -> None:
        if reduced_state is None:
            return
        if hasattr(self.solver, "set_state_from_reduced"):
            self.solver.set_state_from_reduced(reduced_state)
        else:
            self.solver.x[:] = reduced_state

    def _full_state_from_solver(self) -> np.ndarray:
        if hasattr(self.solver, "_full_state"):
            return self.solver._full_state().copy()  # type: ignore[attr-defined]
        if hasattr(self.solver, "_full_x0"):
            return self.solver._full_x0().copy()  # type: ignore[attr-defined]
        full = np.empty(self.solver.N + self.solver.N_gen, dtype=np.float64)
        full[: self.solver.N - 1] = self.solver.x[: self.solver.N - 1]
        full[self.solver.N - 1] = 0.0
        full[self.solver.N :] = self.solver.x[self.solver.N - 1 :]
        return full

    def _solve_equilibrium(self, warm_start: Optional[np.ndarray]) -> tuple[bool, float, int, np.ndarray, float]:
        self._set_warm_start(warm_start)
        start = time.perf_counter()
        result = self.solver.solve_fixed_point(store_jacobian=self.config.store_jacobians)
        elapsed = time.perf_counter() - start
        full_state = result.last_fixed_point.copy() if result.fixed_points else self._full_state_from_solver()
        return result.converged, result.final_error, result.iterations, full_state, elapsed

    def _jacobian_from_state(self, full_state: np.ndarray, is_reduced: bool = False) -> csr_matrix:
        if is_reduced:
            jacobian, _ = reduced_jacobian_from_full_state(self.solver, full_state)
        else:
            jacobian, _ = original_jacobian_from_full_state(self.solver, full_state)
        return jacobian.tocsr()

    def _compute_eigen_metrics(self, jacobian: csr_matrix) -> tuple[EigenAnalysisResult, int, float, float]:
        eigen = compute_eigenpairs(
            jacobian,
            k=self.config.eig_k,
            sigma=self.config.eig_sigma,
            tol=self.config.eig_tol,
            maxiter=self.config.eig_maxiter,
            which = None
        )
        eigvals = eigen.eigenvalues
        complex_count = int(np.sum(np.abs(np.imag(eigvals)) > self.config.complex_tol))
        leading_real_part = float(np.max(np.real(eigvals)))
        min_abs_eigenvalue = float(np.min(np.abs(eigvals)))
        return eigen, complex_count, leading_real_part, min_abs_eigenvalue

    def _write_diagnostic_plots(self, full_state: np.ndarray, scale: float, label: str) -> None:
        if self.plotter is None:
            return

        if hasattr(self.solver, "set_state_from_full"):
            self.solver.set_state_from_full(full_state)
        safe_scale = f"{scale:.15f}"
        output_dir = self.diagnostics_dir / f"{label}_bijscale{safe_scale}"
        prefix = f"{label}_bijscale{safe_scale}"
        output_dir.mkdir(parents=True, exist_ok=True)

        if hasattr(self.plotter, "plot_all_basic_diagnostics"):
            self.plotter.plot_all_basic_diagnostics(
                full_state,
                output_dir=output_dir,
                prefix=prefix,
                show=self.config.show_diagnostic_plots,
            )

        fmt = self.config.diagnostic_plot_format.lower().lstrip(".")
        if fmt != "pdf":
            self.plotter.plot_power_balance(
                full_state,
                savepath=output_dir / f"{prefix}_power_balance.{fmt}",
                show=False,
            )
            self.plotter.plot_phase_difference_distribution(
                full_state,
                savepath=output_dir / f"{prefix}_phase_difference.{fmt}",
                show=False,
            )
            if hasattr(self.plotter, "plot_line_flows"):
                self.plotter.plot_line_flows(
                    full_state,
                    savepath=output_dir / f"{prefix}_line_flows.{fmt}",
                    show=False,
                )

    def evaluate_scale(
        self,
        scale: float,
        warm_start: Optional[np.ndarray] = None,
        label: str = "scan",
    ) -> tuple[EquilibriumRecord, np.ndarray]:
        """Solve, compute eigenvalues, save state/eigens, and return reduced warm start."""
        print(f"[INFO] Evaluating bij_scale={scale:.15g}")
        self._set_bij_from_scale(scale)
        converged, final_error, iterations, full_state, elapsed = self._solve_equilibrium(warm_start)

        jacobian = self._jacobian_from_state(full_state)
        eigen, complex_count, leading_real_part, min_abs = self._compute_eigen_metrics(jacobian)

        safe_scale = f"{scale:.15f}"
        state_file = self.states_dir / f"state_{label}_bijscale{safe_scale}.npz"
        eigen_file = self.eigen_dir / f"eigenvalues_{label}_bijscale{safe_scale}.npz"

        np.savez_compressed(
            state_file,
            bij_scale=float(scale),
            x_full=full_state,
            x_reduced=self.solver.x.copy(),
            power=self.solver.power.copy(),
            bij=self._get_bij_array().copy(),
            final_error=final_error,
            converged=converged,
        )
        np.savez_compressed(
            eigen_file,
            bij_scale=float(scale),
            eigvals=eigen.eigenvalues,
            eigvecs=eigen.eigenvectors,
            residuals=eigen.residuals,
            jacobian_shape=np.asarray(eigen.jacobian_shape, dtype=np.int64),
            complex_count=complex_count,
            leading_real_part=leading_real_part,
            min_abs_eigenvalue=min_abs,
        )

        self._write_diagnostic_plots(full_state, scale, label)

        record = EquilibriumRecord(
            scale=float(scale),
            converged=bool(converged),
            final_error=float(final_error),
            newton_iterations=int(iterations),
            complex_count=complex_count,
            leading_real_part=leading_real_part,
            min_abs_eigenvalue=min_abs,
            elapsed_seconds=float(elapsed),
            state_file=str(state_file),
            eigen_file=str(eigen_file),
        )

        print(
            "[INFO] bij_scale={:.15g}, converged={}, complex_count={}, leading_real={:.6e}, elapsed={:.2f}s".format(
                scale, converged, complex_count, leading_real_part, elapsed
            )
        )
        return record, self.solver.x.copy()

    def locate_first_bifurcation(self) -> tuple[float, float, np.ndarray, int, EquilibriumRecord]:
        """Coarse scan to find first decrease in complex eigenvalue count."""
        print("\n[INFO] Starting fast line-capacity bifurcation locator")

        scales = build_decreasing_grid(
            self.config.scale_start,
            self.config.scale_end,
            self.config.initial_step,
        )

        previous_complex: Optional[int] = None
        previous_scale: Optional[float] = None
        previous_state: Optional[np.ndarray] = None
        previous_record: Optional[EquilibriumRecord] = None
        warm_start: Optional[np.ndarray] = None

        records: list[EquilibriumRecord] = []

        for scale in scales:
            record, warm_start = self.evaluate_scale(float(scale), warm_start=warm_start, label="locator")
            records.append(record)

            if previous_complex is None:
                previous_complex = record.complex_count
                previous_scale = float(scale)
                previous_state = warm_start.copy()
                previous_record = record
                continue

            # Old line-capacity script detected nr_complex < prev_complex.
            if record.complex_count < previous_complex:
                assert previous_scale is not None
                assert previous_state is not None
                assert previous_record is not None
                print(
                    f"[INFO] Bifurcation bracket found: "
                    f"[safe={previous_scale:.15f}, unsafe={scale:.15f}] "
                    f"complex_count {previous_complex} -> {record.complex_count}"
                )
                self._write_records(records, self.tables_dir / "locator_records.csv")
                return (
                    previous_scale,
                    float(scale),
                    previous_state.copy(),
                    int(previous_complex),
                    previous_record,
                )

            previous_complex = record.complex_count
            previous_scale = float(scale)
            previous_state = warm_start.copy()
            previous_record = record

        self._write_records(records, self.tables_dir / "locator_records.csv")
        raise RuntimeError("No line-capacity bifurcation detected in current interval.")

    def refine_bifurcation_bracket(
        self,
        safe_scale: float,
        unsafe_scale: float,
        safe_state: np.ndarray,
        safe_complex_count: int,
        safe_state_file: str,
    ) -> tuple[float, float, np.ndarray, str, list[EquilibriumRecord]]:
        """Refine bracket by bisection.

        ``safe_scale`` is the high-capacity pre-bifurcation side.
        ``unsafe_scale`` is the lower-capacity post-bifurcation side.
        """
        print("\n[INFO] Refining line-capacity bifurcation bracket")
        records: list[EquilibriumRecord] = []
        unsafe = float(unsafe_scale)
        safe = float(safe_scale)
        safe_state_current = safe_state.copy()
        safe_file_current = str(safe_state_file)

        while (safe - unsafe) > self.config.target_precision:
            mid = 0.5 * (safe + unsafe)
            record, mid_state = self.evaluate_scale(mid, warm_start=safe_state_current, label="bisect")
            records.append(record)

            if record.complex_count == safe_complex_count:
                safe = mid
                safe_state_current = mid_state.copy()
                safe_file_current = record.state_file
            else:
                unsafe = mid

            print(f"[INFO] Current bracket: [unsafe={unsafe:.15f}, safe={safe:.15f}], width={safe - unsafe:.3e}")

        self._write_records(records, self.tables_dir / "bisection_records.csv")
        return safe, unsafe, safe_state_current, safe_file_current, records

    def estimate_critical_scale(self) -> BracketResult:
        """Locate and refine the critical line-capacity scale."""
        safe_scale, unsafe_scale, safe_state, safe_complex_count, safe_record = self.locate_first_bifurcation()
        refined_safe, refined_unsafe, _refined_state, refined_safe_file, records = self.refine_bifurcation_bracket(
            safe_scale=safe_scale,
            unsafe_scale=unsafe_scale,
            safe_state=safe_state,
            safe_complex_count=safe_complex_count,
            safe_state_file=str(safe_record.state_file),
        )

        unsafe_count = records[-1].complex_count if records else -1
        critical_scale = refined_unsafe  # first unsafe side, conservative for plotting distance
        bracket = BracketResult(
            safe_scale=float(refined_safe),
            unsafe_scale=float(refined_unsafe),
            safe_complex_count=int(safe_complex_count),
            unsafe_complex_count=int(unsafe_count),
            critical_scale=float(critical_scale),
            bracket_width=float(refined_safe - refined_unsafe),
            safe_state_file=str(safe_record.state_file),
        )
        (self.output_dir / "bracket.json").write_text(json.dumps(asdict(bracket), indent=2))
        print(
            f"\n[INFO] Refined line-capacity bracket: "
            f"[unsafe={refined_unsafe:.15f}, safe={refined_safe:.15f}]"
        )
        print(f"[INFO] Estimated critical bij_scale = {critical_scale:.15f}")
        return bracket

    def _load_reduced_state(self, state_file: str | Path) -> np.ndarray:
        """Load a reduced warm-start state from one of this script's state files."""
        data = np.load(state_file, allow_pickle=True)
        if "x_reduced" in data:
            return np.asarray(data["x_reduced"], dtype=np.float64)
        if "x_full" in data:
            if hasattr(self.solver, "set_state_from_full"):
                self.solver.set_state_from_full(np.asarray(data["x_full"], dtype=np.float64))
                return self.solver.x.copy()
        raise ValueError(f"Could not load a reduced state from {state_file}")

    def run_plotting_sweep(self, bracket: BracketResult) -> pd.DataFrame:
        """Recompute a fresh fine plotting grid after locating ``critical_scale``.

        For line-capacity bifurcation the safe side is at larger capacities:

            scale = critical_scale + distance

        The closest plotted point is kept outside the final bisection bracket by
        a safety margin. The state/eigenvalue computation is then redone from a
        fresh solver on the fine grid in monotone continuation order from
        ``scale_start`` down toward the bifurcation.
        """
        print("\n[INFO] Starting clean fine-grid line-capacity plotting sweep")

        critical_scale = float(bracket.critical_scale)
        bracket_width = float(bracket.bracket_width)
        safe_min_scale = float(bracket.safe_scale)

        min_distance = max(float(self.config.log_distance_min), 2.0 * bracket_width)
        max_distance = float(self.config.log_distance_max)
        if max_distance <= min_distance:
            max_distance = 10.0 * min_distance

        linear_end = critical_scale + max_distance
        if linear_end < self.config.scale_start and self.config.n_linear_points > 1:
            linear_scales = np.linspace(self.config.scale_start, linear_end, self.config.n_linear_points)
        else:
            linear_scales = np.array([self.config.scale_start], dtype=np.float64)

        log_distances = np.geomspace(max_distance, min_distance, self.config.n_log_points)
        log_scales = critical_scale + log_distances

        plot_scales = np.concatenate([linear_scales, log_scales])
        plot_scales = plot_scales[
            (plot_scales <= self.config.scale_start)
            & (plot_scales > safe_min_scale)
            & (plot_scales > critical_scale + min_distance * 0.999999)
        ]
        plot_scales = np.unique(np.round(plot_scales, 15))
        plot_scales = plot_scales[::-1]  # continuation order: high capacity -> near critical

        if plot_scales.size == 0:
            raise RuntimeError("Fine plotting grid is empty. Check critical_scale/bracket/log-distance settings.")

        print(f"[INFO] Estimated critical scale: {critical_scale:.15f}")
        print(f"[INFO] Last safe bisection:      {safe_min_scale:.15f}")
        print(f"[INFO] Bracket width:            {bracket_width:.3e}")
        print(f"[INFO] Fine-grid min distance:   {min_distance:.3e}")
        print(f"[INFO] Fine-grid max distance:   {max_distance:.3e}")
        print(f"[INFO] Number of plot scales:    {len(plot_scales)}")
        print(f"[INFO] First plot scale:         {plot_scales[0]:.15f}")
        print(f"[INFO] Last plot scale:          {plot_scales[-1]:.15f}")
        print(f"[INFO] Last distance to bif:     {plot_scales[-1] - critical_scale:.3e}")

        # Fresh solver: the plotting phase must not inherit the bisection state.
        self.solver = self._make_solver()
        self.base_bij = self._get_bij_array().copy()
        self.plotter = self._make_plotter()

        warm_start: Optional[np.ndarray] = None
        rows: list[dict[str, object]] = []
        for idx, scale in enumerate(plot_scales):
            record, warm_start = self.evaluate_scale(
                float(scale),
                warm_start=None if idx == 0 else warm_start,
                label="plot",
            )
            rows.append(
                {
                    **asdict(record),
                    "scale_c": float(critical_scale),
                    "dist_to_bif": float(scale - critical_scale),
                }
            )

        table = pd.DataFrame(rows)
        table_path = self.tables_dir / "bifurcation_tracking_plot_grid.csv"
        table.to_csv(table_path, index=False)
        print(f"[INFO] Saved plotting sweep metadata: {table_path}")
        return table

    @staticmethod
    def _write_records(records: Sequence[EquilibriumRecord], path: Path) -> pd.DataFrame:
        table = pd.DataFrame([asdict(record) for record in records])
        table.to_csv(path, index=False)
        return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyPardiso line-capacity bifurcation search")
    parser.add_argument("--nodes-csv", required=True)
    parser.add_argument("--lines-csv", required=True)
    parser.add_argument("--workdir", default=".")
    add_script_solver_parameter_arguments(parser)
    parser.add_argument("--n-gen", type=int, default=None)
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--month", type=int, default=2)
    parser.add_argument("--day", type=int, default=3)
    parser.add_argument("--hour", type=int, default=10)

    parser.add_argument("--scale-start", type=float, default=1.0)
    parser.add_argument("--scale-end", type=float, default=0.25)
    parser.add_argument("--initial-step", type=float, default=1e-3)
    parser.add_argument("--target-precision", type=float, default=1e-10)

    parser.add_argument("--n-linear-points", type=int, default=80)
    parser.add_argument("--n-log-points", type=int, default=180)
    parser.add_argument("--log-distance-max", type=float, default=1e-2)
    parser.add_argument("--log-distance-min", type=float, default=1e-10)

    parser.add_argument("--eig-k", type=int, default=50)
    parser.add_argument("--eig-sigma", type=float, default=1e-8)
    parser.add_argument("--output-dir", default="bifurcation_line_capacity_results")
    parser.add_argument("--skip-plot-grid", action="store_true")

    parser.add_argument("--diagnostic-plots", action="store_true")
    parser.add_argument("--diagnostic-plot-format", default="pdf", choices=["pdf", "png", "svg"])
    parser.add_argument("--show-diagnostic-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = LineCapacityBifurcationConfig(
        nodes_csv=args.nodes_csv,
        lines_csv=args.lines_csv,
        solver_params=script_solver_parameters_from_args(args),
        workdir=args.workdir,
        year=args.year,
        month=args.month,
        day=args.day,
        hour=args.hour,
        n_gen=args.n_gen,
        scale_start=args.scale_start,
        scale_end=args.scale_end,
        initial_step=args.initial_step,
        target_precision=args.target_precision,
        n_linear_points=args.n_linear_points,
        n_log_points=args.n_log_points,
        log_distance_max=args.log_distance_max,
        log_distance_min=args.log_distance_min,
        eig_k=args.eig_k,
        eig_sigma=args.eig_sigma,
        output_dir=args.output_dir,
        make_diagnostic_plots=args.diagnostic_plots,
        diagnostic_plot_format=args.diagnostic_plot_format,
        show_diagnostic_plots=args.show_diagnostic_plots,
    )

    search = LineCapacityBifurcationSearch(config)
    bracket = search.estimate_critical_scale()

    if not args.skip_plot_grid:
        search.run_plotting_sweep(bracket)

    print("\n[INFO] Line-capacity bifurcation search finished")


if __name__ == "__main__":
    main()
