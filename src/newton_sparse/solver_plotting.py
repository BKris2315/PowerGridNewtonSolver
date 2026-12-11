"""Plotting helpers for GridNewtonSolver diagnostics.

This module intentionally keeps matplotlib out of the numerical solver.  The
``GridNewtonSolverPlotter`` class accepts a solver instance and uses the
solver's diagnostic methods, so plots stay consistent with the verified
Fortran-compatible physics implemented by the solver.

Typical use
-----------
    from solver_plotting import GridNewtonSolverPlotter

    result = solver.solve()
    plotter = GridNewtonSolverPlotter(solver)

    plotter.plot_power_balance(result.last_fixed_point, savepath="power_balance.pdf")
    plotter.plot_phase_difference_distribution(result.last_fixed_point, savepath="phase_diff.pdf")
    plotter.plot_dynamic_balance(savepath_prefix="dynamic_balance")
    plotter.plot_zero_flow_lines(result.last_fixed_point, line_indices=[10, 25, 31])
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
from types import SimpleNamespace

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class GridNewtonSolverPlotter:
    """Create diagnostic plots from a ``GridNewtonSolver`` instance.

    The plotter is deliberately thin: it calls the solver's diagnostic methods
    such as ``check_power_balance``, ``check_dynamic_balance`` and
    ``check_zero_flow_lines``. This avoids duplicating physics or accidentally
    plotting diagnostics computed from a different convention.

    Parameters
    ----------
    solver:
        A solver object exposing the diagnostic methods from
        ``grid_newton_solver.py``.
    """

    def __init__(self, solver: Any) -> None:
        self.solver = solver

    def plot_power_balance(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        savepath: Optional[str | Path] = None,
        show: bool = True,
        ax: Optional[Any] = None,
    ) -> Any:
        """Plot nodal power imbalance.

        Parameters
        ----------
        full_state:
            Full solver state ``[theta_0, ..., theta_N, omega_G]``. If omitted,
            the solver's current state is used.
        savepath:
            Optional path for saving the figure.
        show:
            Whether to display the figure immediately.
        ax:
            Optional matplotlib axes. If omitted, a new figure is created.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing the plot.
        """
        plt = self._pyplot()
        diagnostics = self._power_balance_diagnostics(full_state)
        fig, ax = self._figure_and_axis(plt, ax)

        node_index = np.arange(diagnostics.imbalance.size)
        ax.plot(node_index, diagnostics.imbalance, marker="o", linewidth=1)
        ax.axhline(0.0, linewidth=1)
        ax.axvline(self.solver.fixed_node, linestyle="--", linewidth=1, label="reference node")
        ax.set_xlabel("Node index")
        ax.set_ylabel("Power imbalance")
        # ax.set_title(
        #     "Nodal power balance "
        #     f"(max |imbalance|={diagnostics.max_abs_imbalance:.3e}, "
        #     f"slack={diagnostics.slack_power:.3e})"
        # )
        ax.legend()
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        return self._finalize_figure(fig, savepath=savepath, show=show)

    def plot_phase_difference_distribution(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        bins: int = 100,
        log_y: bool = True,
        savepath: Optional[str | Path] = None,
        show: bool = True,
        ax: Optional[Any] = None,
    ) -> Any:
        """Plot the distribution of line phase differences.

        The phase differences are the wrapped angles returned by the solver's
        ``check_power_balance`` method.
        """
        plt = self._pyplot()
        diagnostics = self._power_balance_diagnostics(full_state)
        fig, ax = self._figure_and_axis(plt, ax)

        ax.hist(diagnostics.phase_differences, bins=bins, density=True, histtype="stepfilled", alpha=0.7)
        ax.axvline(np.pi / 2.0, linestyle="--", c="r", linewidth=2, label="±π/2")
        ax.axvline(-np.pi / 2.0, linestyle="--", c="r", linewidth=2)
        ax.axvline(np.pi / 4.0, linestyle=":", c="k", linewidth=1.5, label="±π/4")
        ax.axvline(-np.pi / 4.0, linestyle=":", c="k", linewidth=1.5)
        if log_y:
            ax.set_yscale("log")
        ax.set_xlabel("Phase difference Δθ [rad]")
        ax.set_ylabel("Density")
        # ax.set_title("Line phase-difference distribution")
        ax.legend()
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        return self._finalize_figure(fig, savepath=savepath, show=show)

    def plot_line_flows(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        savepath: Optional[str | Path] = None,
        show: bool = True,
        ax: Optional[Any] = None,
    ) -> Any:
        """Plot signed line power flows in line-index order."""
        plt = self._pyplot()
        diagnostics = self._power_balance_diagnostics(full_state)
        fig, ax = self._figure_and_axis(plt, ax)

        line_index = np.arange(diagnostics.line_flows.size)
        ax.plot(line_index, diagnostics.line_flows, linewidth=1)
        ax.axhline(0.0, linewidth=1)
        ax.set_xlabel("Line index")
        ax.set_ylabel("Power flow")
        # ax.set_title("Line flows")
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)
        return self._finalize_figure(fig, savepath=savepath, show=show)

    def plot_dynamic_balance(
        self,
        reduced_state: Optional[Sequence[float]] = None,
        *,
        savepath_prefix: Optional[str | Path] = None,
        show: bool = True,
    ) -> tuple[Any, Any]:
        """Plot reduced phase and generator-frequency residuals.

        Returns two figures: ``(phase_figure, frequency_figure)``.
        """
        plt = self._pyplot()
        diagnostics = self._dynamic_balance_diagnostics(reduced_state)

        phase_fig, phase_ax = plt.subplots(figsize=(10, 5))
        phase_ax.plot(np.arange(diagnostics.phase_residual.size), diagnostics.phase_residual, linewidth=1)
        phase_ax.axhline(0.0, linewidth=1)
        phase_ax.set_xlabel("Reduced phase-equation index")
        phase_ax.set_ylabel("Phase Residual")
        # phase_ax.set_title(f"Phase residuals (L∞={np.max(np.abs(diagnostics.phase_residual)):.3e})")
        phase_ax.grid(True, which="both", linestyle="--", linewidth=0.5)

        freq_fig, freq_ax = plt.subplots(figsize=(10, 5))
        freq_ax.plot(np.arange(diagnostics.frequency_residual.size), diagnostics.frequency_residual, linewidth=1)
        freq_ax.axhline(0.0, linewidth=1)
        freq_ax.set_xlabel("Generator index")
        freq_ax.set_ylabel("Frequency Residual")
        # freq_ax.set_title(f"Frequency residuals (L∞={np.max(np.abs(diagnostics.frequency_residual)):.3e})")
        freq_ax.grid(True, which="both", linestyle="--", linewidth=0.5)

        if savepath_prefix is not None:
            prefix = Path(savepath_prefix)
            self._save_figure(phase_fig, prefix.with_name(prefix.name + "_phase.pdf"))
            self._save_figure(freq_fig, prefix.with_name(prefix.name + "_frequency.pdf"))

        if show:
            plt.show()
        else:
            plt.close(phase_fig)
            plt.close(freq_fig)
        return phase_fig, freq_fig

    def plot_zero_flow_lines(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        line_indices: Optional[Sequence[int]] = None,
        atol_angle: float = 1.0e-5,
        atol_flow: float = 1.0e-5,
        savepath: Optional[str | Path] = None,
        show: bool = True,
        ax: Optional[Any] = None,
    ) -> Any:
        """Plot absolute selected-line flows for zero-flow diagnostics."""
        plt = self._pyplot()
        diagnostics = self._zero_flow_diagnostics(
            full_state=full_state,
            line_indices=line_indices,
            atol_angle=atol_angle,
            atol_flow=atol_flow,
        )
        fig, ax = self._figure_and_axis(plt, ax)

        x = np.arange(diagnostics.line_indices.size)
        ax.bar(x, np.abs(diagnostics.flow))
        ax.axhline(atol_flow, linestyle="--", linewidth=1, label=f"tolerance={atol_flow:.1e}")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in diagnostics.line_indices], rotation=90)
        ax.set_xlabel("Selected line index")
        ax.set_ylabel("|Power flow|")
        # ax.set_title("Zero-flow line diagnostics" + (" (OK)" if diagnostics.ok else " (violations)"))
        ax.legend()
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5)
        return self._finalize_figure(fig, savepath=savepath, show=show)

    def plot_zero_flow_angles(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        line_indices: Optional[Sequence[int]] = None,
        atol_angle: float = 1.0e-5,
        atol_flow: float = 1.0e-5,
        savepath: Optional[str | Path] = None,
        show: bool = True,
        ax: Optional[Any] = None,
    ) -> Any:
        """Plot absolute angle differences for selected zero-flow lines."""
        plt = self._pyplot()
        diagnostics = self._zero_flow_diagnostics(
            full_state=full_state,
            line_indices=line_indices,
            atol_angle=atol_angle,
            atol_flow=atol_flow,
        )
        fig, ax = self._figure_and_axis(plt, ax)

        x = np.arange(diagnostics.line_indices.size)
        ax.bar(x, np.abs(diagnostics.angle_difference))
        ax.axhline(atol_angle, linestyle="--", linewidth=1, label=f"tolerance={atol_angle:.1e}")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in diagnostics.line_indices], rotation=90)
        ax.set_xlabel("Selected line index")
        ax.set_ylabel("|Δθ| [rad]")
        # ax.set_title("Zero-flow angle diagnostics" + (" (OK)" if diagnostics.ok else " (violations)"))
        ax.legend()
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5)
        return self._finalize_figure(fig, savepath=savepath, show=show)

    def plot_all_basic_diagnostics(
        self,
        full_state: Optional[Sequence[float]] = None,
        *,
        output_dir: str | Path = ".",
        prefix: str = "diagnostics",
        show: bool = False,
    ) -> dict[str, Any]:
        """Create a standard set of diagnostic plots and save them as PDFs.

        Returns a mapping from plot name to matplotlib figure.
        """
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        figures = {
            "power_balance": self.plot_power_balance(
                full_state, savepath=output / f"{prefix}_power_balance.pdf", show=show
            ),
            "phase_difference": self.plot_phase_difference_distribution(
                full_state, savepath=output / f"{prefix}_phase_difference.pdf", show=show
            ),
            "line_flows": self.plot_line_flows(
                full_state, savepath=output / f"{prefix}_line_flows.pdf", show=show
            ),
        }
        phase_fig, freq_fig = self.plot_dynamic_balance(
            savepath_prefix=output / f"{prefix}_dynamic_balance", show=show
        )
        figures["dynamic_phase"] = phase_fig
        figures["dynamic_frequency"] = freq_fig
        return figures


    # ------------------------------------------------------------------
    # Compatibility adapters
    # ------------------------------------------------------------------
    def _power_balance_diagnostics(self, full_state: Optional[Sequence[float]]) -> Any:
        """Return power-balance diagnostics for both old and new solver APIs."""
        if hasattr(self.solver, "check_power_balance"):
            diag = self.solver.check_power_balance(full_state)
            if hasattr(diag, "imbalance"):
                return diag

        theta = self._full_theta(full_state)
        node_i = self._attr("node_i", "nodei")
        node_j = self._attr("node_j", "nodej")
        bij = self._attr("b_ij", "bij")
        fixed_node = int(getattr(self.solver, "fixed_node", self._n_nodes() - 1))
        power = np.asarray(getattr(self.solver, "p", getattr(self.solver, "power")), dtype=np.float64)

        phase_differences = self._wrap_angle(theta[node_i] - theta[node_j])
        line_flows = bij * np.sin(phase_differences)
        imbalance = np.array(power, dtype=np.float64, copy=True)
        np.add.at(imbalance, node_i, -line_flows)
        np.add.at(imbalance, node_j, line_flows)

        return SimpleNamespace(
            max_abs_imbalance=float(np.max(np.abs(imbalance))) if imbalance.size else 0.0,
            slack_power=float(imbalance[fixed_node]),
            imbalance=imbalance,
            line_flows=line_flows,
            phase_differences=phase_differences,
        )

    def _dynamic_balance_diagnostics(self, reduced_state: Optional[Sequence[float]]) -> Any:
        """Return dynamic residual diagnostics for both old and new solver APIs."""
        if hasattr(self.solver, "check_dynamic_balance"):
            diag = self.solver.check_dynamic_balance(reduced_state)
            if hasattr(diag, "phase_residual"):
                return diag

        original = np.asarray(self.solver.x, dtype=np.float64).copy()
        if reduced_state is not None:
            self.solver.x[:] = np.asarray(reduced_state, dtype=np.float64)
        try:
            _, rhs = self.solver.build_reduced_system()
            residual = -np.asarray(rhs, dtype=np.float64)
        finally:
            if reduced_state is not None:
                self.solver.x[:] = original

        n_nodes = self._n_nodes()
        phase_residual = residual[: n_nodes - 1].copy()
        frequency_residual = residual[n_nodes - 1 :].copy()
        return SimpleNamespace(
            residual=residual,
            phase_residual=phase_residual,
            frequency_residual=frequency_residual,
            l1_norm=float(np.linalg.norm(residual, ord=1)),
            l2_norm=float(np.linalg.norm(residual)),
            linf_norm=float(np.linalg.norm(residual, ord=np.inf)),
        )

    def _zero_flow_diagnostics(
        self,
        *,
        full_state: Optional[Sequence[float]],
        line_indices: Optional[Sequence[int]],
        atol_angle: float,
        atol_flow: float,
    ) -> Any:
        """Return zero-flow diagnostics for both old and new solver APIs."""
        if hasattr(self.solver, "check_zero_flow_lines"):
            try:
                diag = self.solver.check_zero_flow_lines(
                    full_state=full_state,
                    line_indices=line_indices,
                    atol_angle=atol_angle,
                    atol_flow=atol_flow,
                )
                if hasattr(diag, "line_indices"):
                    return diag
            except TypeError:
                pass

        theta = self._full_theta(full_state)
        node_i_all = self._attr("node_i", "nodei")
        node_j_all = self._attr("node_j", "nodej")
        bij_all = self._attr("b_ij", "bij")
        if line_indices is None:
            line_indices = getattr(self.solver, "zero_flow_line_indices", getattr(self.solver, "zero_flow_lines", []))
        lines = np.asarray(line_indices, dtype=np.int64)
        if lines.size == 0:
            empty = np.asarray([], dtype=np.float64)
            empty_bool = np.asarray([], dtype=bool)
            return SimpleNamespace(ok=True, line_indices=lines, node_i=lines, node_j=lines,
                                   angle_difference=empty, flow=empty,
                                   angle_ok=empty_bool, flow_ok=empty_bool)

        node_i = node_i_all[lines]
        node_j = node_j_all[lines]
        angle = self._wrap_angle(theta[node_i] - theta[node_j])
        flow = bij_all[lines] * np.sin(angle)
        angle_ok = np.abs(angle) <= atol_angle
        flow_ok = np.abs(flow) <= atol_flow
        return SimpleNamespace(
            ok=bool(np.all(angle_ok & flow_ok)),
            line_indices=lines,
            node_i=node_i,
            node_j=node_j,
            angle_difference=angle,
            flow=flow,
            angle_ok=angle_ok,
            flow_ok=flow_ok,
        )

    def _full_theta(self, full_state: Optional[Sequence[float]]) -> FloatArray:
        """Extract full theta vector from a full or reduced solver state."""
        n_nodes = self._n_nodes()
        if full_state is None:
            if hasattr(self.solver, "_full_state"):
                state = np.asarray(self.solver._full_state(), dtype=np.float64)
            elif hasattr(self.solver, "_full_x0"):
                state = np.asarray(self.solver._full_x0(), dtype=np.float64)
            else:
                x = np.asarray(self.solver.x, dtype=np.float64)
                theta = np.zeros(n_nodes, dtype=np.float64)
                theta[: n_nodes - 1] = x[: n_nodes - 1]
                return theta
        else:
            state = np.asarray(full_state, dtype=np.float64)

        if state.size >= n_nodes:
            return state[:n_nodes].copy()
        theta = np.zeros(n_nodes, dtype=np.float64)
        theta[: state.size] = state
        return theta

    def _n_nodes(self) -> int:
        return int(getattr(self.solver, "n_nodes", getattr(self.solver, "N")))

    def _attr(self, *names: str) -> FloatArray:
        for name in names:
            if hasattr(self.solver, name):
                return np.asarray(getattr(self.solver, name))
        raise AttributeError(f"Solver has none of these attributes: {names}")

    @staticmethod
    def _wrap_angle(angle: np.ndarray) -> np.ndarray:
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    @staticmethod
    def _pyplot() -> Any:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install matplotlib to use GridNewtonSolverPlotter") from exc
        return plt

    @staticmethod
    def _figure_and_axis(plt: Any, ax: Optional[Any]) -> tuple[Any, Any]:
        if ax is not None:
            return ax.figure, ax
        return plt.subplots(figsize=(10, 6))

    @staticmethod
    def _save_figure(fig: Any, savepath: str | Path) -> None:
        path = Path(savepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=300, bbox_inches="tight")

    def _finalize_figure(self, fig: Any, *, savepath: Optional[str | Path], show: bool) -> Any:
        plt = self._pyplot()
        if savepath is not None:
            self._save_figure(fig, savepath)
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig
