"""Bifurcation search using the refactored PyPardiso grid Newton solver.

This is a cleaned replacement for the older continuation script.  It uses the
verified ``GridNewtonSolver`` for fixed-point solves and the shared
``stability_analysis_refactored`` utilities for Jacobian extraction/eigenpairs,
then detects a stability transition by monitoring the number of eigenvalues with
nonzero imaginary part. After bracketing the transition, it optionally evaluates
a fine grid inside the bracket so the transition can be plotted without rerunning
the search logic.

Expected project layout
-----------------------
This script assumes the refactored solver is importable as

    src.newton_sparse.grid_newton_solver

The solver itself uses ``pypardiso.spsolve`` when available and falls back to
SciPy otherwise.
"""
from __future__ import annotations
import os
import sys
while not os.getcwd().endswith("PowerGridNewtonSolver"):
    os.chdir("..")

sys.path.append(os.getcwd())

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable, Optional, Sequence
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.newton_sparse.grid_newton_solver import GridNewtonSolver

from scripts.solver_parameter_cli import (
    SolverParameters,
    add_script_solver_parameter_arguments,
    script_default_solver_parameters,
    script_solver_parameters_from_args,
)

try:
    from src.newton_sparse.solver_plotting import GridNewtonSolverPlotter
except Exception:  # pragma: no cover - diagnostics are optional
    GridNewtonSolverPlotter = None  # type: ignore[assignment]

try:
    from src.eigenvalues.stability_analysis_refactored import (
        EigenAnalysisResult,
        compute_eigenpairs,
        reduced_jacobian_from_full_state,
    )
except Exception:  # pragma: no cover - supports colocating the utility next to this script
    raise ImportError(
        "Could not import stability_analysis_refactored. Make sure it's on PYTHONPATH or in the same directory as this script."
    )   


@dataclass(frozen=True)
class BifurcationSearchConfig:
    """Configuration for continuation/bracketing/fine-grid evaluation."""

    nodes_csv: str | Path
    lines_csv: str | Path
    solver_params: SolverParameters = field(default_factory=script_default_solver_parameters)
    workdir: str | Path = "."
    year: int = 2022
    month: int = 2
    day: int = 3
    hour: int = 10
    n_gen: Optional[int] = None

    increase_countries: tuple[str, ...] = ("FR",)
    reduce_countries: tuple[str, ...] = ("BA", "ME", "RS", "RO")
    change_only_generators: bool = False

    factor_start: float = 1.0
    factor_end: float = 3.75
    initial_step: float = 1e-2
    step_reduction: float = 10.0
    target_precision: float = 1e-10

    eig_k: int = 200
    eig_sigma: float = 1e-8
    eig_tol: float = 0.0
    eig_maxiter: int = 50_000
    complex_tol: float = 1e-8

    fine_grid_points: int = 101
    output_dir: str | Path = "bifurcation_results"
    store_jacobians: bool = False
    max_continuation_levels: int = 20

    make_diagnostic_plots: bool = True
    diagnostic_plot_format: str = "pdf"
    show_diagnostic_plots: bool = False


@dataclass(frozen=True)
class EquilibriumRecord:
    """Saved information for one parameter value."""

    factor: float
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
    """Result of the adaptive bracketing phase."""

    lower_factor: float
    upper_factor: float
    lower_complex_count: int
    upper_complex_count: int
    final_step: float
    records: tuple[EquilibriumRecord, ...]


class PowerSchedule:
    """Deterministic country-level power modification.

    The old script updated the working ``nodes`` DataFrame inside the loop, which
    makes repeated evaluations order-dependent.  This schedule always derives
    each trial dispatch from the original base dispatch.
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
        self._validate_columns()

    def _validate_columns(self) -> None:
        missing = {"power", "country"} - set(self.base_nodes.columns)
        if missing:
            raise ValueError(f"nodes.csv is missing required columns: {sorted(missing)}")
        if self.change_only_generators and "gen_damping" not in self.base_nodes.columns:
            raise ValueError("change_only_generators=True requires a gen_damping column")

    def dispatch_for_factor(self, factor: float) -> pd.DataFrame:
        """Return a new nodes DataFrame with increased/reduced powers.

        Nodes in ``increase_countries`` are multiplied by ``factor``.  The total
        power increase is then subtracted evenly from nodes in
        ``reduce_countries`` so total injection remains unchanged.
        """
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

        original_total = float(nodes["power"].sum())
        nodes.loc[inc_mask, "power"] = nodes.loc[inc_mask, "power"] * float(factor)
        total_increase = float(nodes["power"].sum() - original_total)
        nodes.loc[red_mask, "power"] = nodes.loc[red_mask, "power"] - total_increase / int(red_mask.sum())
        return nodes


class PyPardisoBifurcationSearch:
    """Find and sample a bifurcation point using the verified Newton solver."""

    def __init__(self, config: BifurcationSearchConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.states_dir = self.output_dir / "states"
        self.eigen_dir = self.output_dir / "eigenvalues"
        self.tables_dir = self.output_dir / "tables"
        self.diagnostics_dir = self.output_dir / "diagnostics"
        for directory in (self.states_dir, self.eigen_dir, self.tables_dir, self.diagnostics_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.base_nodes = pd.read_csv(config.nodes_csv)
        self.power_schedule = PowerSchedule(
            self.base_nodes,
            config.increase_countries,
            config.reduce_countries,
            config.change_only_generators,
        )
        self.solver = self._make_solver()
        self._base_bij = self.solver.b_ij.copy()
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
        """Create an optional diagnostics plotter for the current solver."""
        if not self.config.make_diagnostic_plots:
            return None
        if GridNewtonSolverPlotter is None:
            raise ImportError(
                "Diagnostic plots requested, but GridNewtonSolverPlotter could not be imported. "
                "Put solver_plotting.py on PYTHONPATH or run with --no-diagnostic-plots."
            )
        return GridNewtonSolverPlotter(self.solver)

    def _apply_factor(self, factor: float) -> None:
        nodes = self.power_schedule.dispatch_for_factor(factor)
        self.solver.set_node_power(np.arange(self.solver.n_nodes), nodes["power"].to_numpy(dtype=float))
        # Keep line capacities at the original values.  If you want a b_ij-scale
        # bifurcation instead, replace this with self.solver.b_ij = factor * self._base_bij.
        self.solver.b_ij[:] = self._base_bij

    def _solve_equilibrium(self, warm_start: Optional[np.ndarray] = None) -> tuple[bool, float, int, np.ndarray, float]:
        if warm_start is not None:
            self.solver.set_state_from_reduced(warm_start)
        start = time.perf_counter()
        result = self.solver.solve_fixed_point(store_jacobian=self.config.store_jacobians)
        elapsed = time.perf_counter() - start
        if result.fixed_points:
            full_state = result.last_fixed_point.copy()
        else:
            full_state = self.solver._full_state().copy()  # type: ignore[attr-defined]
        return result.converged, result.final_error, result.iterations, full_state, elapsed

    def _reduced_jacobian_at_current_state(self, full_state: np.ndarray) -> csr_matrix:
        """Return the verified reduced Jacobian via stability_analysis_refactored."""
        jacobian, _full_state = reduced_jacobian_from_full_state(self.solver, full_state)
        return jacobian.tocsr()

    def _compute_eigen_metrics(self, jacobian: csr_matrix) -> tuple[EigenAnalysisResult, int, float, float]:
        """Compute eigenpairs through the shared stability-analysis utility module."""
        eigen = compute_eigenpairs(
            jacobian,
            k=self.config.eig_k,
            sigma=self.config.eig_sigma,
            tol=self.config.eig_tol,
            maxiter=self.config.eig_maxiter,
        )
        eigvals = eigen.eigenvalues
        complex_count = int(np.sum(np.abs(np.imag(eigvals)) > self.config.complex_tol))
        leading_real_part = float(np.max(np.real(eigvals)))
        min_abs_eigenvalue = float(np.min(np.abs(eigvals)))
        return eigen, complex_count, leading_real_part, min_abs_eigenvalue

    def _write_diagnostic_plots(self, full_state: np.ndarray, factor: float, label: str) -> None:
        """Save standard solver diagnostics for one solved state.

        The numerical solve/eigenvalue path does not depend on this method.  It
        only calls ``GridNewtonSolverPlotter`` after the current solver state has
        been updated to ``full_state``.
        """
        if self.plotter is None:
            return
        self.solver.set_state_from_full(full_state)
        safe_factor = f"{factor:.15f}"
        output_dir = self.diagnostics_dir / f"{label}_factor{safe_factor}"
        prefix = f"{label}_factor{safe_factor}"
        self.plotter.plot_all_basic_diagnostics(
            full_state,
            output_dir=output_dir,
            prefix=prefix,
            show=self.config.show_diagnostic_plots,
        )

        # The current plotter writes PDFs.  If a non-PDF format is requested,
        # create copies by re-running the individual plots with that extension.
        fmt = self.config.diagnostic_plot_format.lower().lstrip(".")
        if fmt != "pdf":
            self.plotter.plot_power_balance(
                full_state, savepath=output_dir / f"{prefix}_power_balance.{fmt}", show=False
            )
            self.plotter.plot_phase_difference_distribution(
                full_state, savepath=output_dir / f"{prefix}_phase_difference.{fmt}", show=False
            )
            self.plotter.plot_line_flows(
                full_state, savepath=output_dir / f"{prefix}_line_flows.{fmt}", show=False
            )
            self.plotter.plot_dynamic_balance(
                savepath_prefix=output_dir / f"{prefix}_dynamic_balance", show=False
            )

    def evaluate_factor(self, factor: float, warm_start: Optional[np.ndarray] = None, label: str = "scan") -> tuple[EquilibriumRecord, np.ndarray]:
        """Solve and evaluate eigenvalues for one factor."""
        print(f"[INFO] Evaluating factor={factor:.15g}")
        self._apply_factor(factor)
        converged, final_error, iterations, full_state, elapsed = self._solve_equilibrium(warm_start)
        jacobian = self._reduced_jacobian_at_current_state(full_state)
        eigen, complex_count, leading_real_part, min_abs = self._compute_eigen_metrics(jacobian)

        safe_factor = f"{factor:.15f}"
        state_file = self.states_dir / f"state_{label}_factor{safe_factor}.npz"
        eigen_file = self.eigen_dir / f"eigs_{label}_factor{safe_factor}.npz"

        np.savez_compressed(
            state_file,
            factor=factor,
            x_full=full_state,
            x_reduced=self.solver.x.copy(),
            power=self.solver.power.copy(),
            final_error=final_error,
            converged=converged,
        )
        np.savez_compressed(
            eigen_file,
            factor=factor,
            eigvals=eigen.eigenvalues,
            eigvecs=eigen.eigenvectors,
            residuals=eigen.residuals,
            jacobian_shape=np.asarray(eigen.jacobian_shape, dtype=np.int64),
            complex_count=complex_count,
            leading_real_part=leading_real_part,
            min_abs_eigenvalue=min_abs,
        )

        self._write_diagnostic_plots(full_state, factor, label)

        record = EquilibriumRecord(
            factor=float(factor),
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
            "[INFO] factor={:.15g}, converged={}, complex_count={}, leading_real={:.6e}, elapsed={:.2f}s".format(
                factor, converged, complex_count, leading_real_part, elapsed
            )
        )
        return record, self.solver.x.copy()

    def bracket_bifurcation(self) -> BracketResult:
        """Adaptive bracketing by detecting a change in complex eigenvalue count."""
        records: list[EquilibriumRecord] = []
        lower = float(self.config.factor_start)
        upper = float(self.config.factor_end)
        step = float(self.config.initial_step)
        previous_count: Optional[int] = None
        previous_factor: Optional[float] = None
        warm_start: Optional[np.ndarray] = None

        for level in range(self.config.max_continuation_levels):
            if step <= self.config.target_precision:
                break
            print(f"[INFO] Bracketing level={level}, interval=[{lower:.15g}, {upper:.15g}], step={step:.3e}")
            factors = np.arange(lower, upper + 0.5 * step, step)
            if factors.size < 2:
                factors = np.array([lower, upper], dtype=float)

            transition_found = False
            if level > 0 and previous_factor is not None:
                factors = factors[1:]

            for factor in factors:
                record, warm_start = self.evaluate_factor(float(factor), warm_start=warm_start, label=f"bracket_l{level}")
                records.append(record)

                if previous_count is None:
                    previous_count = record.complex_count
                    previous_factor = float(factor)
                    continue

                if record.complex_count != previous_count:
                    lower = float(previous_factor)
                    upper = float(factor)
                    lower_count = int(previous_count)
                    upper_count = int(record.complex_count)
                    print(
                        f"[INFO] Bifurcation bracket: [{lower:.15g}, {upper:.15g}] "
                        f"complex_count {lower_count} -> {upper_count}"
                    )
                    previous_count = lower_count
                    previous_factor = lower
                    transition_found = True
                    break

                previous_count = record.complex_count
                previous_factor = float(factor)

            if not transition_found:
                raise RuntimeError(
                    f"No complex-count transition found in interval [{lower}, {upper}] with step {step}."
                )

            step /= self.config.step_reduction

        if previous_factor is None:
            raise RuntimeError("No factors were evaluated.")

        bracket = BracketResult(
            lower_factor=lower,
            upper_factor=upper,
            lower_complex_count=lower_count,
            upper_complex_count=upper_count,
            final_step=step,
            records=tuple(records),
        )
        self._write_records(records, self.tables_dir / "bracketing_records.csv")
        (self.output_dir / "bracket.json").write_text(json.dumps(asdict(bracket), indent=2))
        return bracket

    def evaluate_fine_grid(self, lower: float, upper: float, points: Optional[int] = None) -> pd.DataFrame:
        """Evaluate a dense grid inside the bracket for plotting."""
        n_points = self.config.fine_grid_points if points is None else int(points)
        factors = np.linspace(float(lower), float(upper), n_points)
        records: list[EquilibriumRecord] = []
        warm_start: Optional[np.ndarray] = None
        for factor in factors:
            record, warm_start = self.evaluate_factor(float(factor), warm_start=warm_start, label="fine")
            records.append(record)
        table_path = self.tables_dir / "fine_grid_records.csv"
        return self._write_records(records, table_path)

    def plot_fine_grid_summary(self, table: pd.DataFrame, filename: str | Path = "fine_grid_summary.pdf") -> Path:
        """Create a compact plot of complex count and leading real part."""
        import matplotlib.pyplot as plt

        output = self.output_dir / filename
        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.plot(table["factor"], table["complex_count"], marker="o", linewidth=1)
        ax1.set_xlabel("factor")
        ax1.set_ylabel("number of complex eigenvalues")
        ax2 = ax1.twinx()
        ax2.plot(table["factor"], table["leading_real_part"], marker="x", linewidth=1)
        ax2.set_ylabel("leading real part")
        fig.tight_layout()
        fig.savefig(output, dpi=300)
        plt.close(fig)
        return output

    @staticmethod
    def _write_records(records: Sequence[EquilibriumRecord], path: Path) -> pd.DataFrame:
        table = pd.DataFrame([asdict(record) for record in records])
        table.to_csv(path, index=False)
        return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyPardiso bifurcation bracketing and fine-grid evaluation")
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
    parser.add_argument("--factor-start", type=float, default=1.0)
    parser.add_argument("--factor-end", type=float, default=3.75)
    parser.add_argument("--initial-step", type=float, default=1e-2)
    parser.add_argument("--target-precision", type=float, default=1e-10)
    parser.add_argument("--fine-grid-points", type=int, default=101)
    parser.add_argument("--output-dir", default="bifurcation_results")
    parser.add_argument("--eig-k", type=int, default=200)
    parser.add_argument("--eig-sigma", type=float, default=1e-8)
    parser.add_argument("--skip-fine-grid", action="store_true")
    parser.add_argument(
        "--no-diagnostic-plots",
        action="store_true",
        help="Disable per-factor GridNewtonSolverPlotter diagnostic plots.",
    )
    parser.add_argument(
        "--diagnostic-plot-format",
        default="pdf",
        choices=["pdf", "png", "svg"],
        help="Extra format for diagnostic plots. PDF is always supported by plot_all_basic_diagnostics.",
    )
    parser.add_argument(
        "--show-diagnostic-plots",
        action="store_true",
        help="Display diagnostic figures interactively as they are generated. Usually keep disabled for batch runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = BifurcationSearchConfig(
        nodes_csv=args.nodes_csv,
        lines_csv=args.lines_csv,
        solver_params=script_solver_parameters_from_args(args),
        workdir=args.workdir,
        year=args.year,
        month=args.month,
        day=args.day,
        hour=args.hour,
        n_gen=args.n_gen,
        increase_countries=tuple(args.increase_countries),
        reduce_countries=tuple(args.reduce_countries),
        factor_start=args.factor_start,
        factor_end=args.factor_end,
        initial_step=args.initial_step,
        target_precision=args.target_precision,
        fine_grid_points=args.fine_grid_points,
        output_dir=args.output_dir,
        eig_k=args.eig_k,
        eig_sigma=args.eig_sigma,
        make_diagnostic_plots=not args.no_diagnostic_plots,
        diagnostic_plot_format=args.diagnostic_plot_format,
        show_diagnostic_plots=args.show_diagnostic_plots,
    )
    search = PyPardisoBifurcationSearch(config)
    bracket = search.bracket_bifurcation()
    print(
        "[INFO] Final bracket: [{:.15g}, {:.15g}]".format(
            bracket.lower_factor, bracket.upper_factor
        )
    )
    if not args.skip_fine_grid:
        table = search.evaluate_fine_grid(bracket.lower_factor, bracket.upper_factor)
        plot_path = search.plot_fine_grid_summary(table)
        print(f"[INFO] Fine-grid summary written to {plot_path}")


if __name__ == "__main__":
    main()
