"""Refactored optimized Python port of ``newton_sparse.f90``.

The implementation preserves the numerical logic and output layout of the
verified optimized port while cleaning up structure, naming, typing, and
responsibilities.

Two solve operations are supported:

* ``solve_fixed_point``: solve the current dispatch once, without extra power.
* ``solve_continuation``: reproduce the Fortran ``Ppc`` continuation when an
  extra-power file is loaded.

The performance-critical parts are vectorized with NumPy and use SciPy CSR
matrices. If ``pypardiso`` is installed, sparse solves use Intel MKL PARDISO;
otherwise SciPy's ``spsolve`` is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional, Sequence, TypeAlias
import argparse
import csv
import re
import time

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

try:  # pragma: no cover - availability depends on local environment
    from pypardiso import spsolve as sparse_solve
except Exception:  # pragma: no cover
    from scipy.sparse.linalg import spsolve as sparse_solve

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
SparseMatrix: TypeAlias = csr_matrix
PowerBalanceMode: TypeAlias = Literal["single_slack", "common_frequency"]


@dataclass(frozen=True)
class Node:
    """Network node data used by the Newton equations."""

    name: str
    theta: float
    power: float
    load_damping: float
    gen_damping: float
    inertia: float


@dataclass(frozen=True)
class Line:
    """Transmission line data.

    ``nodei`` and ``nodej`` are always stored internally as 0-based indices.
    """

    nodei: int
    nodej: int
    bij: float


@dataclass
class SolverParameters:
    """Newton continuation and output parameters.

    Field names intentionally match the Fortran parameter names to keep the
    output naming compatible with the original solver.
    """

    Ppc0: float = 0.0
    Ppc_write1: float = 0.0
    Ppc_write2: float = 1.0e3
    dPpc0: float = 5.0
    dPpclimit: float = 1.0e-12
    ntrial: int = 13
    tolf: float = 1.0e-6
    extraPfile: str = "nodesextrapower31_2"
    dispFile: str = "dispatch"
    resFile1: str = "fixedpoint41_2"
    resFile2: str = "Jmatrix41_2"


def copy_solver_parameters(params: SolverParameters) -> SolverParameters:
    """Return a detached ``SolverParameters`` instance."""
    return SolverParameters(**asdict(params))


@dataclass
class SolveResult:
    """Result returned by fixed-point and continuation solves."""

    ppc_values: list[float]
    fixed_points: list[FloatArray]
    original_jacobians: list[SparseMatrix]
    converged: bool
    final_error: float
    iterations: int = 0

    @property
    def last_fixed_point(self) -> FloatArray:
        """Most recently stored full state vector ``[theta, omega]``."""
        return self.fixed_points[-1]

    @property
    def last_ppc(self) -> float:
        """Most recently stored continuation value."""
        return self.ppc_values[-1]

    @property
    def last_jacobian(self) -> SparseMatrix:
        """Most recently stored original/full Jacobian."""
        return self.original_jacobians[-1]




@dataclass(frozen=True)
class PowerBalanceDiagnostics:
    """Nodal power-balance diagnostics for a full state vector."""

    max_abs_imbalance: float
    slack_power: float
    imbalance: FloatArray
    line_flows: FloatArray
    phase_differences: FloatArray


@dataclass(frozen=True)
class DynamicBalanceDiagnostics:
    """Reduced dynamic residual diagnostics for the current solver equations."""

    residual: FloatArray
    phase_residual: FloatArray
    frequency_residual: FloatArray
    l1_norm: float
    l2_norm: float
    linf_norm: float


@dataclass(frozen=True)
class CommonFrequencyDynamicBalanceDiagnostics:
    """Nodal residuals when every node shares one frequency deviation."""

    residual: FloatArray
    omega_c: float
    l1_norm: float
    l2_norm: float
    linf_norm: float


@dataclass(frozen=True)
class JacobianCheckResult:
    """Finite-difference comparison of the reduced analytic Jacobian."""

    max_abs_error: float
    mean_abs_error: float
    relative_frobenius_error: float
    sampled_columns: IntArray


@dataclass(frozen=True)
class ZeroFlowDiagnostics:
    """Diagnostics for selected zero-flow lines."""

    ok: bool
    line_indices: IntArray
    node_i: IntArray
    node_j: IntArray
    angle_difference: FloatArray
    flow: FloatArray
    angle_ok: NDArray[np.bool_]
    flow_ok: NDArray[np.bool_]

@dataclass(frozen=True)
class NewtonSolveState:
    """Low-level Newton solve result for the current power vector."""

    converged: bool
    final_error: float
    iterations: int
    full_state: FloatArray
    original_jacobian: Optional[SparseMatrix]


@dataclass(frozen=True)
class PowerNodeSelection:
    """Parsed add/dim node names from an extra-power file."""

    add_names: list[str]
    dim_names: list[str]

    @property
    def is_empty(self) -> bool:
        return not self.add_names and not self.dim_names


class GridNewtonSolver:
    """Optimized Newton solver matching the original Fortran logic.

    The reduced Newton state fixes the last node angle to zero. In the default
    ``single_slack`` power-balance mode, the last node's balance equation is
    dropped exactly like the Fortran implementation and generator frequencies
    follow the reduced angles. In ``common_frequency`` mode, every nodal
    equation is retained and one shared frequency follows the reduced angles.
    """

    def __init__(
        self,
        nodes: list[Node],
        lines: list[Line],
        n_gen: int,
        params: SolverParameters,
        add_power_nodes: Optional[list[str]] = None,
        dim_power_nodes: Optional[list[str]] = None,
        workdir: str | Path = ".",
        date_label: str = "0000-00-00_00.00",
        power_balance_mode: PowerBalanceMode = "single_slack",
    ) -> None:
        self.nodes = nodes
        self.lines = lines
        self.params = params
        self.workdir = Path(workdir)
        self.date_label = date_label

        self.n_nodes = len(nodes)
        self.n_generators = int(n_gen)
        self.n_lines = len(lines)
        self.fixed_node = self.n_nodes - 1
        if power_balance_mode not in ("single_slack", "common_frequency"):
            raise ValueError(
                "power_balance_mode must be 'single_slack' or 'common_frequency', "
                f"got {power_balance_mode!r}"
            )
        self.power_balance_mode: PowerBalanceMode = power_balance_mode

        # Compatibility aliases used in older notebooks/scripts.
        self.N = self.n_nodes
        self.N_gen = self.n_generators
        self.L = self.n_lines
        self.n_freq_reduced = 1 if self.power_balance_mode == "common_frequency" else self.n_generators
        self.Nt = self.n_nodes - 1 + self.n_freq_reduced
        self.Nt0 = self.n_nodes + self.n_generators

        self.extra_power_nodes = PowerNodeSelection(add_power_nodes or [], dim_power_nodes or [])
        self.add_power_nodes = self.extra_power_nodes.add_names
        self.dim_power_nodes = self.extra_power_nodes.dim_names

        self._validate_dimensions()
        self._initialize_state_arrays()
        self._prepare_extra_power_indices()
        self.zero_flow_line_indices = np.asarray([], dtype=np.int64)
        self.zero_flow_penalty = 0.0
        self._build_reduced_structure()
        self._build_original_structure()

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_files(
        cls,
        params: SolverParameters,
        year: int = 2024,
        month: int = 2,
        day: int = 3,
        hour: int = 10,
        workdir: str | Path = ".",
        use_extra_power: bool = True,
        power_balance_mode: PowerBalanceMode = "single_slack",
    ) -> "GridNewtonSolver":
        """Construct from the legacy Fortran dispatch file format."""
        root = Path(workdir)
        params = copy_solver_parameters(params)
        date_label = format_date_label(year, month, day, hour)
        power_nodes = _load_extra_power_selection(root, params, date_label, use_extra_power)

        dispatch_path = root / f"{params.dispFile}_{date_label}.csv"
        nodes, lines, n_gen = read_dispatch_file(dispatch_path)
        return cls(
            nodes=nodes,
            lines=lines,
            n_gen=n_gen,
            params=params,
            add_power_nodes=power_nodes.add_names,
            dim_power_nodes=power_nodes.dim_names,
            workdir=root,
            date_label=date_label,
            power_balance_mode=power_balance_mode,
        )

    @classmethod
    def from_node_line_csvs(
        cls,
        nodes_csv: str | Path,
        lines_csv: str | Path,
        params: SolverParameters,
        year: int = 2024,
        month: int = 2,
        day: int = 3,
        hour: int = 10,
        workdir: str | Path = ".",
        n_gen: Optional[int] = None,
        use_extra_power: bool = True,
        power_balance_mode: PowerBalanceMode = "single_slack",
    ) -> "GridNewtonSolver":
        """Construct from clean node and line CSV files.

        Required node columns are ``name, theta, power, load_damping,
        gen_damping, inertia``. If an ``id`` column is present, line endpoints
        are interpreted as ids and mapped to row positions. Otherwise line
        endpoints are interpreted as 0-based row positions.
        """
        root = Path(workdir)
        params = copy_solver_parameters(params)
        date_label = format_date_label(year, month, day, hour)
        power_nodes = _load_extra_power_selection(root, params, date_label, use_extra_power)

        nodes_path = resolve_relative_path(root, nodes_csv)
        lines_path = resolve_relative_path(root, lines_csv)
        nodes, lines, inferred_n_gen = read_node_line_csvs(nodes_path, lines_path, n_gen=n_gen)
        return cls(
            nodes=nodes,
            lines=lines,
            n_gen=inferred_n_gen,
            params=params,
            add_power_nodes=power_nodes.add_names,
            dim_power_nodes=power_nodes.dim_names,
            workdir=root,
            date_label=date_label,
            power_balance_mode=power_balance_mode,
        )

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------
    def _validate_dimensions(self) -> None:
        if self.n_nodes < 2:
            raise ValueError("Need at least two nodes")
        if not (1 <= self.n_generators <= self.n_nodes):
            raise ValueError(f"Invalid n_gen={self.n_generators}; expected 1..{self.n_nodes}")

    def _initialize_state_arrays(self) -> None:
        """Build vectorized node/line arrays and initial Newton state."""
        self.node_names = np.asarray([node.name.strip() for node in self.nodes], dtype=object)
        self.node_i = np.asarray([line.nodei for line in self.lines], dtype=np.int64)
        self.node_j = np.asarray([line.nodej for line in self.lines], dtype=np.int64)
        self.b_ij = np.asarray([line.bij for line in self.lines], dtype=np.float64)

        # Backward-compatible aliases.
        self.nodei = self.node_i
        self.nodej = self.node_j
        self.bij = self.b_ij

        if self.node_i.size:
            endpoints = np.r_[self.node_i, self.node_j]
            if np.any(endpoints < 0) or np.any(endpoints >= self.n_nodes):
                raise ValueError("Line endpoint outside valid node range")

        self.power = np.asarray([node.power for node in self.nodes], dtype=np.float64)
        load_damping = np.asarray([node.load_damping for node in self.nodes], dtype=np.float64)
        gen_damping = np.asarray([node.gen_damping for node in self.nodes], dtype=np.float64)
        inertia = np.asarray([node.inertia for node in self.nodes[: self.n_generators]], dtype=np.float64)

        self.x = np.zeros(self.Nt, dtype=np.float64)
        self.xfixed = np.zeros(self.Nt, dtype=np.float64)
        self.p = self.power.copy()
        self.p0 = self.power.copy()
        self.d = np.zeros(self.n_nodes, dtype=np.float64)
        self.d[: self.n_generators] = load_damping[: self.n_generators] + gen_damping[: self.n_generators]
        self.d[self.n_generators :] = load_damping[self.n_generators :]

        if np.any(self.d == 0.0):
            raise ZeroDivisionError("At least one damping value is zero")
        if np.any(inertia == 0.0):
            raise ZeroDivisionError("At least one generator inertia value is zero")

        self.dinv = 1.0 / self.d
        self.minv = 1.0 / inertia

        self.is_gen_i = self.node_i < self.n_generators
        self.is_gen_j = self.node_j < self.n_generators
        self.is_load_i = ~self.is_gen_i
        self.is_load_j = ~self.is_gen_j
        self.i_not_fixed = self.node_i != self.fixed_node
        self.j_not_fixed = self.node_j != self.fixed_node

    def _prepare_extra_power_indices(self) -> None:
        """Map extra-power node names to generator indices.

        The extra-power CSV may contain quoted names with spaces. Name parsing is
        handled with ``csv.reader`` by ``read_extra_power_file``; here we verify
        that those names actually match generator node names.
        """
        name_to_idx = {str(name).strip(): i for i, name in enumerate(self.node_names[: self.n_generators])}

        self.add_power_idx = _names_to_indices(self.extra_power_nodes.add_names, name_to_idx)
        self.dim_power_idx = _names_to_indices(self.extra_power_nodes.dim_names, name_to_idx)
        self.unmatched_add_power_nodes = _unmatched_names(self.extra_power_nodes.add_names, name_to_idx)
        self.unmatched_dim_power_nodes = _unmatched_names(self.extra_power_nodes.dim_names, name_to_idx)

        if not self.extra_power_nodes.is_empty and (self.add_power_idx.size == 0 or self.dim_power_idx.size == 0):
            raise ValueError(
                "Extra-power file was loaded, but add/dim node names did not match generator names. "
                f"matched add={self.add_power_idx.size}/{len(self.add_power_nodes)}, "
                f"matched dim={self.dim_power_idx.size}/{len(self.dim_power_nodes)}. "
                "Check quoted names and node ordering/name normalization."
            )

    # ------------------------------------------------------------------
    # Sparse structure construction
    # ------------------------------------------------------------------
    def _build_reduced_structure(self) -> None:
        """Build CSR coordinate template for the reduced Newton Jacobian."""
        if self.power_balance_mode == "common_frequency":
            self._build_common_frequency_structure()
            return

        builder = SparseTemplateBuilder()
        self.idxLineA = np.full(self.n_lines, -1, dtype=np.int64)
        self.idxLineB = np.full(self.n_lines, -1, dtype=np.int64)
        self.idxPhaseEqPhase = np.full(max(self.n_nodes - 1 - self.n_generators, 0), -1, dtype=np.int64)
        self.idxFreqEqPhase = np.full(self.n_generators, -1, dtype=np.int64)
        self.idxFreqEqOmega = np.full(self.n_generators, -1, dtype=np.int64)
        self.idxPhaseEqOmega = np.full(self.n_generators, -1, dtype=np.int64)

        for gen in range(self.n_generators):
            self.idxPhaseEqOmega[gen] = builder.add(gen, self.n_nodes - 1 + gen, 1.0)

        for load in range(self.n_generators, self.n_nodes - 1):
            self.idxPhaseEqPhase[load - self.n_generators] = builder.add(load, load)

        for gen in range(self.n_generators):
            row = self.n_nodes - 1 + gen
            self.idxFreqEqPhase[gen] = builder.add(row, gen)
            self.idxFreqEqOmega[gen] = builder.add(row, self.n_nodes - 1 + gen, -self.d[gen] * self.minv[gen])

        for line_idx, (node_i, node_j) in enumerate(zip(self.node_i, self.node_j)):
            self.idxLineA[line_idx] = self._add_reduced_line_entry(builder, int(node_i), int(node_j), side="A")
            self.idxLineB[line_idx] = self._add_reduced_line_entry(builder, int(node_j), int(node_i), side="B")

        self.reduced_rows, self.reduced_cols, self.reduced_data_template = builder.to_arrays()
        self._reduced_a_load = np.where(self.is_load_i & self.i_not_fixed)[0]
        self._reduced_b_load = np.where(self.is_load_j & self.j_not_fixed)[0]
        self._reduced_a_gen = np.where(self.is_gen_i)[0]
        self._reduced_b_gen = np.where(self.is_gen_j)[0]

    def _build_common_frequency_structure(self) -> None:
        """Build the reduced system with all nodal equations and one shared omega."""
        builder = SparseTemplateBuilder()
        omega_col = self.n_nodes - 1
        self.idxPhaseEqPhase = np.full(self.n_nodes - 1, -1, dtype=np.int64)
        self.idxLineA = np.full(self.n_lines, -1, dtype=np.int64)
        self.idxLineB = np.full(self.n_lines, -1, dtype=np.int64)

        for node in range(self.n_nodes - 1):
            self.idxPhaseEqPhase[node] = builder.add(node, node)
        for line_idx, (node_i, node_j) in enumerate(zip(self.node_i, self.node_j)):
            if node_j != self.fixed_node:
                self.idxLineA[line_idx] = builder.add(int(node_i), int(node_j))
            if node_i != self.fixed_node:
                self.idxLineB[line_idx] = builder.add(int(node_j), int(node_i))
        for row in range(self.n_nodes):
            builder.add(row, omega_col, -1.0)

        self.reduced_rows, self.reduced_cols, self.reduced_data_template = builder.to_arrays()

    def _add_reduced_line_entry(
        self,
        builder: "SparseTemplateBuilder",
        equation_node: int,
        neighbor_node: int,
        side: str,
    ) -> int:
        """Add one reduced off-diagonal line entry if it exists.

        ``side`` is only present to make call sites self-documenting. The logic
        itself is symmetric: generator equations live in frequency rows, load
        equations live in phase rows, and the fixed node has no column.
        """
        del side
        if equation_node < self.n_generators:
            if neighbor_node == self.fixed_node:
                return -1
            return builder.add(self.n_nodes - 1 + equation_node, neighbor_node)
        if equation_node == self.fixed_node or neighbor_node == self.fixed_node:
            return -1
        return builder.add(equation_node, neighbor_node)

    def _build_original_structure(self) -> None:
        """Build CSR coordinate template for the full/original Jacobian."""
        builder = SparseTemplateBuilder()
        self.idxLineA0 = np.full(self.n_lines, -1, dtype=np.int64)
        self.idxLineB0 = np.full(self.n_lines, -1, dtype=np.int64)
        self.idxPhaseEqPhase0 = np.full(self.n_nodes - self.n_generators, -1, dtype=np.int64)
        self.idxFreqEqPhase0 = np.full(self.n_generators, -1, dtype=np.int64)
        self.idxFreqEqOmega0 = np.full(self.n_generators, -1, dtype=np.int64)

        for gen in range(self.n_generators):
            builder.add(gen, self.n_nodes + gen, 1.0)

        for load in range(self.n_generators, self.n_nodes):
            self.idxPhaseEqPhase0[load - self.n_generators] = builder.add(load, load)

        for gen in range(self.n_generators):
            row = self.n_nodes + gen
            self.idxFreqEqPhase0[gen] = builder.add(row, gen)
            self.idxFreqEqOmega0[gen] = builder.add(row, self.n_nodes + gen, -self.d[gen] * self.minv[gen])

        for line_idx, (node_i, node_j) in enumerate(zip(self.node_i, self.node_j)):
            self.idxLineA0[line_idx] = self._add_original_line_entry(builder, int(node_i), int(node_j))
            self.idxLineB0[line_idx] = self._add_original_line_entry(builder, int(node_j), int(node_i))

        self.original_rows, self.original_cols, self.original_data_template = builder.to_arrays()
        self._original_a_load = np.where(self.is_load_i)[0]
        self._original_b_load = np.where(self.is_load_j)[0]
        self._original_a_gen = np.where(self.is_gen_i)[0]
        self._original_b_gen = np.where(self.is_gen_j)[0]

    def _add_original_line_entry(self, builder: "SparseTemplateBuilder", equation_node: int, neighbor_node: int) -> int:
        row = self.n_nodes + equation_node if equation_node < self.n_generators else equation_node
        return builder.add(row, neighbor_node)

    # ------------------------------------------------------------------
    # Matrix assembly
    # ------------------------------------------------------------------
    def _theta_reduced(self, node_indices: IntArray) -> FloatArray:
        """Return reduced-state angles for nodes, with fixed-node angle zero."""
        theta = np.zeros(len(node_indices), dtype=np.float64)
        not_fixed = node_indices != self.fixed_node
        theta[not_fixed] = self.x[node_indices[not_fixed]]
        return theta

    def build_reduced_system(self) -> tuple[SparseMatrix, FloatArray]:
        """Assemble the reduced Newton matrix and RHS for current ``x``/``p``.

        The returned RHS matches the Fortran ``deltax`` convention, i.e. it is
        the right-hand side solved and then added to ``x``.
        """
        if self.power_balance_mode == "common_frequency":
            return self._build_common_frequency_system()

        data = self.reduced_data_template.copy()
        rhs = np.zeros(self.Nt, dtype=np.float64)

        self._accumulate_reduced_load_start(data, rhs)
        self._accumulate_reduced_load_end(data, rhs)
        self._accumulate_reduced_gen_start(data, rhs)
        self._accumulate_reduced_gen_end(data, rhs)
        self._finish_reduced_rhs(rhs)
        self._apply_zero_flow_penalty(data, rhs)

        matrix = csr_matrix((data, (self.reduced_rows, self.reduced_cols)), shape=(self.Nt, self.Nt))
        return matrix, rhs

    def _build_common_frequency_system(self) -> tuple[SparseMatrix, FloatArray]:
        """Assemble ``D_i * omega_c = P_i - flow_i`` for every node."""
        data = self.reduced_data_template.copy()
        net_outflow = np.zeros(self.n_nodes, dtype=np.float64)

        for equation_nodes, neighbor_nodes, line_positions in (
            (self.node_i, self.node_j, self.idxLineA),
            (self.node_j, self.node_i, self.idxLineB),
        ):
            angle = self._theta_reduced(equation_nodes) - self._theta_reduced(neighbor_nodes)
            flow = self.b_ij * np.sin(angle)
            derivative = self.b_ij * np.cos(angle)
            np.add.at(net_outflow, equation_nodes, flow)

            has_diagonal = equation_nodes != self.fixed_node
            diagonal_nodes = equation_nodes[has_diagonal]
            np.add.at(
                data,
                self.idxPhaseEqPhase[diagonal_nodes],
                -self.dinv[diagonal_nodes] * derivative[has_diagonal],
            )
            has_off_diagonal = line_positions >= 0
            data[line_positions[has_off_diagonal]] = (
                self.dinv[equation_nodes[has_off_diagonal]] * derivative[has_off_diagonal]
            )

        residual = self.dinv * (self.p - net_outflow) - float(self.x[-1])
        matrix = csr_matrix(
            (data, (self.reduced_rows, self.reduced_cols)), shape=(self.Nt, self.Nt)
        )
        return matrix, -residual

    def _accumulate_reduced_load_start(self, data: FloatArray, rhs: FloatArray) -> None:
        self._accumulate_reduced_side(
            line_indices=self._reduced_a_load,
            equation_nodes=self.node_i,
            neighbor_nodes=self.node_j,
            diagonal_indices=self.idxPhaseEqPhase,
            diagonal_offset=self.n_generators,
            line_positions=self.idxLineA,
            scale=self.dinv,
            rhs=rhs,
            data=data,
            row_offset=0,
        )

    def _accumulate_reduced_load_end(self, data: FloatArray, rhs: FloatArray) -> None:
        self._accumulate_reduced_side(
            line_indices=self._reduced_b_load,
            equation_nodes=self.node_j,
            neighbor_nodes=self.node_i,
            diagonal_indices=self.idxPhaseEqPhase,
            diagonal_offset=self.n_generators,
            line_positions=self.idxLineB,
            scale=self.dinv,
            rhs=rhs,
            data=data,
            row_offset=0,
        )

    def _accumulate_reduced_gen_start(self, data: FloatArray, rhs: FloatArray) -> None:
        self._accumulate_reduced_side(
            line_indices=self._reduced_a_gen,
            equation_nodes=self.node_i,
            neighbor_nodes=self.node_j,
            diagonal_indices=self.idxFreqEqPhase,
            diagonal_offset=0,
            line_positions=self.idxLineA,
            scale=self.minv,
            rhs=rhs,
            data=data,
            row_offset=self.n_nodes - 1,
        )

    def _accumulate_reduced_gen_end(self, data: FloatArray, rhs: FloatArray) -> None:
        self._accumulate_reduced_side(
            line_indices=self._reduced_b_gen,
            equation_nodes=self.node_j,
            neighbor_nodes=self.node_i,
            diagonal_indices=self.idxFreqEqPhase,
            diagonal_offset=0,
            line_positions=self.idxLineB,
            scale=self.minv,
            rhs=rhs,
            data=data,
            row_offset=self.n_nodes - 1,
        )

    def _accumulate_reduced_side(
        self,
        line_indices: IntArray,
        equation_nodes: IntArray,
        neighbor_nodes: IntArray,
        diagonal_indices: IntArray,
        diagonal_offset: int,
        line_positions: IntArray,
        scale: FloatArray,
        rhs: FloatArray,
        data: FloatArray,
        row_offset: int,
    ) -> None:
        if line_indices.size == 0:
            return

        eq = equation_nodes[line_indices]
        nbr = neighbor_nodes[line_indices]
        angle = self.x[eq] - self._theta_reduced(nbr)
        sin_term = self.b_ij[line_indices] * np.sin(angle)
        jac_value = self.b_ij[line_indices] * np.cos(angle) * scale[eq]

        np.add.at(rhs, row_offset + eq, sin_term)
        np.add.at(data, diagonal_indices[eq - diagonal_offset], -jac_value)

        positions = line_positions[line_indices]
        valid = positions >= 0
        data[positions[valid]] = jac_value[valid]

    def _finish_reduced_rhs(self, rhs: FloatArray) -> None:
        generators = np.arange(self.n_generators)
        omega = self.x[self.n_nodes - 1 : self.n_nodes - 1 + self.n_generators]
        rhs[generators] = -omega
        rhs[self.n_nodes - 1 + generators] = -self.minv * (
            -self.d[: self.n_generators] * omega + self.p[: self.n_generators] - rhs[self.n_nodes - 1 + generators]
        )

        if self.n_nodes - 1 > self.n_generators:
            loads = np.arange(self.n_generators, self.n_nodes - 1)
            rhs[loads] = -self.dinv[loads] * (self.p[loads] - rhs[loads])

    def _apply_zero_flow_penalty(self, data: FloatArray, rhs: FloatArray) -> None:
        """Optionally add soft zero-flow penalties to the reduced system.

        The default penalty is zero, so the normal solver remains exactly
        Fortran-compatible. When enabled, each selected line contributes a
        residual term proportional to ``B_ij sin(theta_i - theta_j)`` to the
        two endpoint equations that exist in the reduced system. This is a
        diagnostic/control feature, not part of the original Fortran physics.
        """
        if self.zero_flow_penalty == 0.0 or self.zero_flow_line_indices.size == 0:
            return

        lines = self.zero_flow_line_indices
        node_i = self.node_i[lines]
        node_j = self.node_j[lines]
        theta_i = self._theta_reduced(node_i)
        theta_j = self._theta_reduced(node_j)
        angle = theta_i - theta_j
        flow = self.b_ij[lines] * np.sin(angle)
        derivative = self.b_ij[lines] * np.cos(angle)

        for side_sign, equation_nodes, neighbor_nodes, line_positions in (
            (1.0, node_i, node_j, self.idxLineA[lines]),
            (-1.0, node_j, node_i, self.idxLineB[lines]),
        ):
            self._apply_zero_flow_penalty_side(
                data=data,
                rhs=rhs,
                equation_nodes=equation_nodes,
                neighbor_nodes=neighbor_nodes,
                line_positions=line_positions,
                signed_flow=side_sign * flow,
                signed_derivative=side_sign * derivative,
            )

    def _apply_zero_flow_penalty_side(
        self,
        data: FloatArray,
        rhs: FloatArray,
        equation_nodes: IntArray,
        neighbor_nodes: IntArray,
        line_positions: IntArray,
        signed_flow: FloatArray,
        signed_derivative: FloatArray,
    ) -> None:
        """Apply zero-flow penalty terms for one endpoint orientation."""
        active = equation_nodes != self.fixed_node
        if not np.any(active):
            return

        mu = float(self.zero_flow_penalty)
        eq = equation_nodes[active]
        nbr = neighbor_nodes[active]
        pos = line_positions[active]
        flow = signed_flow[active]
        deriv = signed_derivative[active]

        rows = np.where(eq < self.n_generators, self.n_nodes - 1 + eq, eq)
        diag_pos = np.where(eq < self.n_generators, self.idxFreqEqPhase[eq], self.idxPhaseEqPhase[eq - self.n_generators])

        # build_reduced_system returns rhs = -F, therefore adding a residual
        # penalty +mu*flow means subtracting it from rhs.
        np.add.at(rhs, rows, -mu * flow)
        np.add.at(data, diag_pos, mu * deriv)

        valid_offdiag = (nbr != self.fixed_node) & (pos >= 0)
        if np.any(valid_offdiag):
            np.add.at(data, pos[valid_offdiag], -mu * deriv[valid_offdiag])

    def _full_state(self) -> FloatArray:
        """Return full state ``[theta_1..theta_N, omega_1..omega_Ngen]``."""
        full = np.empty(self.Nt0, dtype=np.float64)
        full[: self.n_nodes - 1] = self.x[: self.n_nodes - 1]
        full[self.fixed_node] = 0.0
        if self.power_balance_mode == "common_frequency":
            full[self.n_nodes :] = self.x[-1]
        else:
            full[self.n_nodes :] = self.x[self.n_nodes - 1 :]
        return full

    # Compatibility with previous optimized file.
    def _full_x0(self) -> FloatArray:
        return self._full_state()

    def build_original_jacobian(self) -> tuple[SparseMatrix, FloatArray]:
        """Assemble the full/original Jacobian for output/eigenvalue work."""
        full_state = self._full_state()
        data = self.original_data_template.copy()

        self._accumulate_original_side(
            self._original_a_load,
            self.node_i,
            self.node_j,
            self.idxPhaseEqPhase0,
            self.n_generators,
            self.idxLineA0,
            self.dinv,
            data,
        )
        self._accumulate_original_side(
            self._original_b_load,
            self.node_j,
            self.node_i,
            self.idxPhaseEqPhase0,
            self.n_generators,
            self.idxLineB0,
            self.dinv,
            data,
        )
        self._accumulate_original_side(
            self._original_a_gen,
            self.node_i,
            self.node_j,
            self.idxFreqEqPhase0,
            0,
            self.idxLineA0,
            self.minv,
            data,
        )
        self._accumulate_original_side(
            self._original_b_gen,
            self.node_j,
            self.node_i,
            self.idxFreqEqPhase0,
            0,
            self.idxLineB0,
            self.minv,
            data,
        )

        matrix = csr_matrix((data, (self.original_rows, self.original_cols)), shape=(self.Nt0, self.Nt0))
        return matrix, full_state

    def _accumulate_original_side(
        self,
        line_indices: IntArray,
        equation_nodes: IntArray,
        neighbor_nodes: IntArray,
        diagonal_indices: IntArray,
        diagonal_offset: int,
        line_positions: IntArray,
        scale: FloatArray,
        data: FloatArray,
    ) -> None:
        if line_indices.size == 0:
            return
        full_state = self._full_state()
        eq = equation_nodes[line_indices]
        nbr = neighbor_nodes[line_indices]
        values = self.b_ij[line_indices] * np.cos(full_state[eq] - full_state[nbr]) * scale[eq]
        data[line_positions[line_indices]] = values
        np.add.at(data, diagonal_indices[eq - diagonal_offset], -values)

    # ------------------------------------------------------------------
    # Power continuation
    # ------------------------------------------------------------------
    def apply_power_continuation_step(self, ppc: float) -> float:
        """Apply the Fortran add/dim generator power modification for ``ppc``."""
        self.p[:] = self.p0
        if self.add_power_idx.size == 0 and self.dim_power_idx.size == 0:
            return 0.0

        pref = float(np.sum(self.power[self.add_power_idx])) if self.add_power_idx.size else 0.0
        p_extra = 0.0

        if self.dim_power_idx.size:
            p_extra = float(np.sum(self.power[self.dim_power_idx] * ppc * 0.01))
            self.p[self.dim_power_idx] = self.power[self.dim_power_idx] * (1.0 - ppc * 0.01)

        if pref != 0.0 and self.add_power_idx.size:
            self.p[self.add_power_idx] = self.power[self.add_power_idx] * (1.0 + p_extra / pref)

        return p_extra

    # ------------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------------
    def _newton_solve_current_power(
        self,
        max_iter: Optional[int] = None,
        store_jacobian: bool = True,
    ) -> NewtonSolveState:
        """Run Newton iterations for the current ``self.p`` and ``self.x``."""
        max_newton_iter = self.params.ntrial if max_iter is None else int(max_iter)
        final_error = np.inf

        for iteration in range(1, max_newton_iter + 1):
            jacobian, rhs = self.build_reduced_system()
            final_error = float(np.sum(np.abs(rhs)))
            if final_error <= self.params.tolf:
                original_jacobian, full_state = self._optional_original_jacobian(store_jacobian)
                return NewtonSolveState(True, final_error, iteration, full_state.copy(), original_jacobian)

            step = sparse_solve(jacobian, rhs)
            self.x += np.asarray(step, dtype=np.float64).reshape(-1)

        original_jacobian, full_state = self._optional_original_jacobian(store_jacobian)
        return NewtonSolveState(False, final_error, max_newton_iter, full_state.copy(), original_jacobian)

    def _optional_original_jacobian(self, store_jacobian: bool) -> tuple[Optional[SparseMatrix], FloatArray]:
        if store_jacobian:
            jacobian, full_state = self.build_original_jacobian()
            return jacobian.copy(), full_state
        return None, self._full_state()

    def solve_fixed_point(self, max_iter: Optional[int] = None, store_jacobian: bool = True) -> SolveResult:
        """Solve the current dispatch once without continuation."""
        state = self._newton_solve_current_power(max_iter=max_iter, store_jacobian=store_jacobian)
        jacobians = [state.original_jacobian] if state.original_jacobian is not None else []
        return SolveResult(
            ppc_values=[float(self.params.Ppc0)],
            fixed_points=[state.full_state.copy()],
            original_jacobians=jacobians,
            converged=state.converged,
            final_error=state.final_error,
            iterations=state.iterations,
        )

    def solve_continuation(self, store_jacobians: bool = True, max_steps: Optional[int] = None) -> SolveResult:
        """Run Fortran-style ``Ppc`` continuation using the extra-power file."""
        ppc = self.params.Ppc0
        d_ppc = self.params.dPpc0
        self.xfixed[:] = self.x

        ppc_values: list[float] = []
        fixed_points: list[FloatArray] = []
        jacobians: list[SparseMatrix] = []
        final_error = np.inf
        total_newton_iterations = 0
        steps = 0

        while d_ppc > self.params.dPpclimit:
            steps += 1
            if max_steps is not None and steps > max_steps:
                break

            self.x[:] = self.xfixed
            self.apply_power_continuation_step(ppc)
            want_output = self.params.Ppc_write1 <= ppc < self.params.Ppc_write2

            state = self._newton_solve_current_power(
                max_iter=self.params.ntrial,
                store_jacobian=store_jacobians and want_output,
            )
            final_error = state.final_error
            total_newton_iterations += state.iterations

            if state.converged:
                self.xfixed[:] = self.x
                if want_output:
                    ppc_values.append(float(ppc))
                    fixed_points.append(state.full_state.copy())
                    if state.original_jacobian is not None:
                        jacobians.append(state.original_jacobian.copy())
            else:
                ppc -= d_ppc
                d_ppc /= 5.0

            ppc += d_ppc

        return SolveResult(
            ppc_values=ppc_values,
            fixed_points=fixed_points,
            original_jacobians=jacobians,
            converged=bool(fixed_points),
            final_error=final_error,
            iterations=total_newton_iterations if total_newton_iterations else steps,
        )

    def solve(self, store_jacobians: bool = True, max_steps: Optional[int] = None) -> SolveResult:
        """Choose fixed-point or continuation mode automatically."""
        if not self.extra_power_nodes.is_empty:
            return self.solve_continuation(store_jacobians=store_jacobians, max_steps=max_steps)
        return self.solve_fixed_point(store_jacobian=store_jacobians)

    # ------------------------------------------------------------------
    # State manipulation and diagnostics
    # ------------------------------------------------------------------
    def set_state_from_full(self, full_state: Sequence[float]) -> None:
        """Set the reduced internal state from a full ``[theta, omega]`` vector."""
        values = np.asarray(full_state, dtype=np.float64)
        if values.shape[0] != self.Nt0:
            raise ValueError(f"Expected full state of length {self.Nt0}, got {values.shape[0]}")
        self.x[: self.n_nodes - 1] = values[: self.n_nodes - 1]
        if self.power_balance_mode == "common_frequency":
            self.x[-1] = values[self.n_nodes]
        else:
            self.x[self.n_nodes - 1 :] = values[self.n_nodes : self.n_nodes + self.n_generators]

    def set_state_from_reduced(self, reduced_state: Sequence[float]) -> None:
        """Set the internal reduced state directly."""
        values = np.asarray(reduced_state, dtype=np.float64)
        if values.shape[0] != self.Nt:
            raise ValueError(f"Expected reduced state of length {self.Nt}, got {values.shape[0]}")
        self.x[:] = values

    def set_node_power(self, nodes: int | str | Sequence[int | str], values: float | Sequence[float]) -> None:
        """Change current and base power for one or more nodes.

        ``nodes`` can contain integer indices or exact node names. The update is
        applied to both ``self.p`` and ``self.p0`` so subsequent solves and
        continuation steps use the new dispatch as the baseline.
        """
        indices = self._resolve_node_indices(nodes)
        new_values = np.asarray([values] if np.isscalar(values) else values, dtype=np.float64)
        if new_values.size == 1 and indices.size > 1:
            new_values = np.full(indices.size, float(new_values[0]), dtype=np.float64)
        if new_values.size != indices.size:
            raise ValueError(f"Got {new_values.size} power values for {indices.size} nodes")
        self.power[indices] = new_values
        self.p0[indices] = new_values
        self.p[indices] = new_values

    def add_node_power(self, nodes: int | str | Sequence[int | str], delta: float | Sequence[float]) -> None:
        """Add an increment to current/base nodal power."""
        indices = self._resolve_node_indices(nodes)
        increments = np.asarray([delta] if np.isscalar(delta) else delta, dtype=np.float64)
        if increments.size == 1 and indices.size > 1:
            increments = np.full(indices.size, float(increments[0]), dtype=np.float64)
        if increments.size != indices.size:
            raise ValueError(f"Got {increments.size} increments for {indices.size} nodes")
        self.set_node_power(indices.tolist(), self.power[indices] + increments)

    def set_line_bij(self, lines: int | Sequence[int], values: float | Sequence[float]) -> None:
        """Set susceptance/capacity values for selected lines.

        This changes only line weights, not endpoints, so the sparse structure is
        still valid and does not need to be rebuilt.
        """
        indices = self._resolve_line_indices(lines)
        new_values = np.asarray([values] if np.isscalar(values) else values, dtype=np.float64)
        if new_values.size == 1 and indices.size > 1:
            new_values = np.full(indices.size, float(new_values[0]), dtype=np.float64)
        if new_values.size != indices.size:
            raise ValueError(f"Got {new_values.size} bij values for {indices.size} lines")
        self.b_ij[indices] = new_values

    def scale_line_bij(self, lines: int | Sequence[int], factor: float) -> None:
        """Multiply selected line susceptances/capacities by ``factor``."""
        indices = self._resolve_line_indices(lines)
        self.b_ij[indices] *= float(factor)

    def scale_all_line_bij(self, factor: float) -> None:
        """Multiply all line susceptances/capacities by ``factor``."""
        self.b_ij *= float(factor)

    def set_zero_flow_lines(self, lines: Sequence[int], penalty: float = 0.0) -> None:
        """Select lines for zero-flow diagnostics or soft-penalty solving."""
        if self.power_balance_mode == "common_frequency":
            raise NotImplementedError(
                "Zero-flow line control is not supported in common_frequency mode; "
                "use single_slack mode for zero-flow redispatch preparation."
            )
        self.zero_flow_line_indices = self._resolve_line_indices(lines)
        self.zero_flow_penalty = float(penalty)

    def clear_zero_flow_lines(self) -> None:
        """Remove selected zero-flow lines and disable the soft penalty."""
        self.zero_flow_line_indices = np.asarray([], dtype=np.int64)
        self.zero_flow_penalty = 0.0

    def check_zero_flow_lines(
        self,
        full_state: Optional[Sequence[float]] = None,
        line_indices: Optional[Sequence[int]] = None,
        atol_angle: float = 1.0e-5,
        atol_flow: float = 1.0e-5,
    ) -> ZeroFlowDiagnostics:
        """Check angle differences and power flows on selected lines."""
        state = self._state_for_diagnostics(full_state)
        lines = self.zero_flow_line_indices if line_indices is None else self._resolve_line_indices(line_indices)
        if lines.size == 0:
            empty_bool = np.asarray([], dtype=np.bool_)
            return ZeroFlowDiagnostics(True, lines, lines, lines, np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64), empty_bool, empty_bool)

        node_i = self.node_i[lines]
        node_j = self.node_j[lines]
        angle = wrap_angle(state[node_i] - state[node_j])
        flow = self.b_ij[lines] * np.sin(angle)
        angle_ok = np.abs(angle) <= atol_angle
        flow_ok = np.abs(flow) <= atol_flow
        return ZeroFlowDiagnostics(
            ok=bool(np.all(angle_ok & flow_ok)),
            line_indices=lines.copy(),
            node_i=node_i.copy(),
            node_j=node_j.copy(),
            angle_difference=angle,
            flow=flow,
            angle_ok=angle_ok,
            flow_ok=flow_ok,
        )

    def check_power_balance(self, full_state: Optional[Sequence[float]] = None) -> PowerBalanceDiagnostics:
        """Compute nodal power imbalance and line flows for a full state."""
        state = self._state_for_diagnostics(full_state)
        theta = state[: self.n_nodes]
        angle = wrap_angle(theta[self.node_i] - theta[self.node_j])
        flows = self.b_ij * np.sin(angle)
        imbalance = np.array(self.p, dtype=np.float64, copy=True)
        np.add.at(imbalance, self.node_i, -flows)
        np.add.at(imbalance, self.node_j, flows)
        return PowerBalanceDiagnostics(
            max_abs_imbalance=float(np.max(np.abs(imbalance))) if imbalance.size else 0.0,
            slack_power=float(imbalance[self.fixed_node]),
            imbalance=imbalance,
            line_flows=flows,
            phase_differences=angle,
        )

    def check_dynamic_balance(
        self, reduced_state: Optional[Sequence[float]] = None
    ) -> DynamicBalanceDiagnostics | CommonFrequencyDynamicBalanceDiagnostics:
        """Return the reduced dynamic residual for the current equations.

        The residual is ``F`` such that Newton solves ``J dx = -F``. Therefore
        this method negates the RHS returned by ``build_reduced_system``.
        """
        original = self.x.copy()
        if reduced_state is not None:
            self.set_state_from_reduced(reduced_state)
        try:
            _, rhs = self.build_reduced_system()
            residual = -rhs
        finally:
            if reduced_state is not None:
                self.x[:] = original

        if self.power_balance_mode == "common_frequency":
            return CommonFrequencyDynamicBalanceDiagnostics(
                residual=residual,
                omega_c=float(self.x[-1] if reduced_state is None else np.asarray(reduced_state)[-1]),
                l1_norm=float(np.linalg.norm(residual, ord=1)),
                l2_norm=float(np.linalg.norm(residual)),
                linf_norm=float(np.linalg.norm(residual, ord=np.inf)),
            )

        phase_residual = residual[: self.n_nodes - 1].copy()
        frequency_residual = residual[self.n_nodes - 1 :].copy()
        return DynamicBalanceDiagnostics(
            residual=residual,
            phase_residual=phase_residual,
            frequency_residual=frequency_residual,
            l1_norm=float(np.linalg.norm(residual, ord=1)),
            l2_norm=float(np.linalg.norm(residual)),
            linf_norm=float(np.linalg.norm(residual, ord=np.inf)),
        )

    @property
    def omega_c(self) -> float:
        """The shared frequency deviation in ``common_frequency`` mode."""
        if self.power_balance_mode != "common_frequency":
            raise AttributeError("omega_c is only defined in common_frequency mode")
        return float(self.x[-1])

    def check_jacobian(
        self,
        reduced_state: Optional[Sequence[float]] = None,
        eps: float = 1.0e-7,
        columns: Optional[Sequence[int]] = None,
        max_columns: Optional[int] = 128,
        random_seed: int = 0,
    ) -> JacobianCheckResult:
        """Finite-difference check for the reduced analytic Jacobian.

        By default a deterministic subset of columns is checked, which keeps the
        test usable for large grids. Pass ``columns=None, max_columns=None`` to
        check every column.
        """
        original = self.x.copy()
        if reduced_state is not None:
            self.set_state_from_reduced(reduced_state)
        try:
            jacobian, rhs0 = self.build_reduced_system()
            residual0 = -rhs0
            dense_jacobian = jacobian.toarray()
            check_columns = self._jacobian_check_columns(columns, max_columns, random_seed)
            fd = np.zeros((self.Nt, check_columns.size), dtype=np.float64)
            for out_col, col in enumerate(check_columns):
                self.x[:] = original if reduced_state is None else np.asarray(reduced_state, dtype=np.float64)
                self.x[col] += eps
                _, rhs_plus = self.build_reduced_system()
                fd[:, out_col] = (-rhs_plus - residual0) / eps
            analytic = dense_jacobian[:, check_columns]
            error = fd - analytic
            denom = np.linalg.norm(analytic) + 1.0e-30
            return JacobianCheckResult(
                max_abs_error=float(np.max(np.abs(error))) if error.size else 0.0,
                mean_abs_error=float(np.mean(np.abs(error))) if error.size else 0.0,
                relative_frobenius_error=float(np.linalg.norm(error) / denom),
                sampled_columns=check_columns,
            )
        finally:
            self.x[:] = original

    def save_state(
        self,
        filename: str | Path,
        result: Optional[SolveResult] = None,
        include_jacobian: bool = False,
    ) -> Path:
        """Save solver state and current parameters to ``.npz``."""
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        full_state = result.last_fixed_point if result is not None and result.fixed_points else self._full_state()
        payload: dict[str, Any] = {
            "x_reduced": self.x.copy(),
            "x_full": full_state.copy(),
            "power": self.p.copy(),
            "base_power": self.p0.copy(),
            "b_ij": self.b_ij.copy(),
            "node_i": self.node_i.copy(),
            "node_j": self.node_j.copy(),
            "date_label": np.asarray(self.date_label),
            "n_nodes": np.asarray(self.n_nodes),
            "n_generators": np.asarray(self.n_generators),
        }
        if result is not None:
            payload["ppc_values"] = np.asarray(result.ppc_values, dtype=np.float64)
            payload["converged"] = np.asarray(result.converged)
            payload["final_error"] = np.asarray(result.final_error)
        if include_jacobian and result is not None and result.original_jacobians:
            jacobian = result.last_jacobian.tocsr()
            payload["jacobian_data"] = jacobian.data
            payload["jacobian_indices"] = jacobian.indices
            payload["jacobian_indptr"] = jacobian.indptr
            payload["jacobian_shape"] = np.asarray(jacobian.shape)
        np.savez(path, **payload)
        return path

    def solve_with_zero_flow_selection(
        self,
        zero_flow_lines: Sequence[int],
        penalty_schedule: Sequence[float] = (0.0, 1.0e-2, 1.0e-1, 1.0),
        max_iter: Optional[int] = None,
        store_jacobian: bool = True,
        atol_flow: float = 1.0e-5,
    ) -> tuple[SolveResult, list[ZeroFlowDiagnostics]]:
        """Solve repeatedly while increasing a soft zero-flow penalty.

        This intentionally does not alter the default Fortran-compatible solve.
        It is an optional search heuristic inspired by the previous experimental
        solver: each penalty value starts from the previous solution, so the
        sequence acts like a simple homotopy toward lower selected line flows.
        """
        previous_lines = self.zero_flow_line_indices.copy()
        previous_penalty = float(self.zero_flow_penalty)
        self.set_zero_flow_lines(zero_flow_lines, penalty=0.0)

        diagnostics: list[ZeroFlowDiagnostics] = []
        result: Optional[SolveResult] = None
        try:
            for penalty in penalty_schedule:
                self.zero_flow_penalty = float(penalty)
                result = self.solve_fixed_point(max_iter=max_iter, store_jacobian=store_jacobian)
                if result.fixed_points:
                    self.set_state_from_full(result.last_fixed_point)
                    diagnostics.append(self.check_zero_flow_lines(result.last_fixed_point, atol_flow=atol_flow))
            if result is None:
                raise ValueError("penalty_schedule must contain at least one value")
            return result, diagnostics
        finally:
            self.zero_flow_line_indices = previous_lines
            self.zero_flow_penalty = previous_penalty

    def _resolve_node_indices(self, nodes: int | str | Sequence[int | str]) -> IntArray:
        if isinstance(nodes, (int, np.integer, str)):
            values: Sequence[int | str] = [nodes]
        else:
            values = nodes
        name_to_index = {str(name): idx for idx, name in enumerate(self.node_names)}
        indices: list[int] = []
        for item in values:
            if isinstance(item, str):
                key = item.strip()
                if key not in name_to_index:
                    raise KeyError(f"Unknown node name: {item!r}")
                indices.append(name_to_index[key])
            else:
                idx = int(item)
                if idx < 0 or idx >= self.n_nodes:
                    raise IndexError(f"Node index {idx} outside [0, {self.n_nodes - 1}]")
                indices.append(idx)
        return np.asarray(indices, dtype=np.int64)

    def _resolve_line_indices(self, lines: int | Sequence[int]) -> IntArray:
        if isinstance(lines, (int, np.integer)):
            values: Sequence[int] = [int(lines)]
        else:
            values = lines
        indices = np.asarray([int(line) for line in values], dtype=np.int64)
        if np.any(indices < 0) or np.any(indices >= self.n_lines):
            raise IndexError(f"Line indices must be in [0, {self.n_lines - 1}]")
        return indices

    def _state_for_diagnostics(self, full_state: Optional[Sequence[float]]) -> FloatArray:
        if full_state is None:
            return self._full_state()
        state = np.asarray(full_state, dtype=np.float64)
        if state.shape[0] == self.Nt0:
            return state
        if state.shape[0] == self.Nt:
            original = self.x.copy()
            try:
                self.set_state_from_reduced(state)
                return self._full_state()
            finally:
                self.x[:] = original
        raise ValueError(f"Expected full state length {self.Nt0} or reduced state length {self.Nt}, got {state.shape[0]}")

    def _jacobian_check_columns(
        self,
        columns: Optional[Sequence[int]],
        max_columns: Optional[int],
        random_seed: int,
    ) -> IntArray:
        if columns is not None:
            selected = np.asarray([int(col) for col in columns], dtype=np.int64)
        elif max_columns is None or max_columns >= self.Nt:
            selected = np.arange(self.Nt, dtype=np.int64)
        else:
            rng = np.random.default_rng(random_seed)
            selected = np.sort(rng.choice(self.Nt, size=int(max_columns), replace=False)).astype(np.int64)
        if np.any(selected < 0) or np.any(selected >= self.Nt):
            raise IndexError(f"Jacobian columns must be in [0, {self.Nt - 1}]")
        return selected

    # ------------------------------------------------------------------
    # Output and diagnostics
    # ------------------------------------------------------------------
    def write_results(self, result: SolveResult) -> tuple[Path, Path]:
        """Write Fortran-compatible fixed-point and Jacobian CSV files."""
        fixed_point_path = self.workdir / f"{self.params.resFile1}_{self.date_label}.csv"
        jacobian_path = self.workdir / f"{self.params.resFile2}_{self.date_label}.csv"

        with fixed_point_path.open("w") as handle:
            for ppc, full_state in zip(result.ppc_values, result.fixed_points):
                write_numeric_row(handle, np.r_[ppc, full_state])

        with jacobian_path.open("w") as handle:
            if result.original_jacobians:
                first_jacobian = result.original_jacobians[0].tocsr()
                write_integer_row(handle, first_jacobian.indices + 1)
                write_integer_row(handle, first_jacobian.indptr + 1)
            for ppc, jacobian in zip(result.ppc_values, result.original_jacobians):
                write_numeric_row(handle, np.r_[ppc, jacobian.tocsr().data])

        return fixed_point_path, jacobian_path

    def node_power_balance(self, full_state: FloatArray, p: Optional[FloatArray] = None) -> FloatArray:
        """Return nodal power-balance residuals for a full state vector."""
        balance = np.array(self.p if p is None else p, dtype=np.float64, copy=True)
        flows = self.b_ij * np.sin(full_state[self.node_i] - full_state[self.node_j])
        np.add.at(balance, self.node_i, -flows)
        np.add.at(balance, self.node_j, flows)
        return balance


class SparseTemplateBuilder:
    """Small helper for deterministic sparse-template construction."""

    def __init__(self) -> None:
        self.rows: list[int] = []
        self.cols: list[int] = []
        self.data: list[float] = []

    def add(self, row: int, col: int, value: float = 0.0) -> int:
        self.rows.append(int(row))
        self.cols.append(int(col))
        self.data.append(float(value))
        return len(self.data) - 1

    def to_arrays(self) -> tuple[IntArray, IntArray, FloatArray]:
        return (
            np.asarray(self.rows, dtype=np.int64),
            np.asarray(self.cols, dtype=np.int64),
            np.asarray(self.data, dtype=np.float64),
        )


# ----------------------------------------------------------------------
# File readers and utility functions
# ----------------------------------------------------------------------
def format_date_label(year: int, month: int, day: int, hour: int) -> str:
    """Return the date label used by the Fortran filenames."""
    return f"{year:04d}-{month:02d}-{day:02d}_{hour:02d}.00"


def resolve_relative_path(root: Path, path: str | Path) -> Path:
    """Resolve ``path`` relative to ``root`` unless it is already absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else root / candidate


def _load_extra_power_selection(
    root: Path,
    params: SolverParameters,
    date_label: str,
    use_extra_power: bool,
) -> PowerNodeSelection:
    if not use_extra_power or not params.extraPfile.strip():
        return PowerNodeSelection([], [])
    extra_path = root / f"{params.extraPfile}_{date_label}.csv"
    add_names, dim_names = read_extra_power_file(extra_path)
    return PowerNodeSelection(add_names, dim_names)


def _names_to_indices(names: list[str], name_to_idx: dict[str, int]) -> IntArray:
    return np.asarray([name_to_idx[name.strip()] for name in names if name.strip() in name_to_idx], dtype=np.int64)


def _unmatched_names(names: list[str], name_to_idx: dict[str, int]) -> list[str]:
    return [name for name in names if name.strip() and name.strip() not in name_to_idx]


def write_numeric_row(handle, values: FloatArray) -> None:
    handle.write(",".join(f"{float(value):.16g}" for value in values) + "\n")


def write_integer_row(handle, values: IntArray) -> None:
    handle.write(",".join(str(int(value)) for value in values) + "\n")


def wrap_angle(angle: FloatArray) -> FloatArray:
    """Map angles to the interval [-pi, pi)."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def _strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def _tokens(line: str) -> list[str]:
    return [token.strip().strip("'\"") for token in re.split(r"[\s,]+", _strip_comment(line)) if token.strip()]


def _as_float(text: str) -> float:
    return float(str(text).replace("D", "E").replace("d", "e"))


def read_extra_power_file(path: str | Path) -> tuple[list[str], list[str]]:
    """Read a ``nodesextrapower`` CSV while preserving quoted names."""
    with Path(path).open(newline="") as handle:
        rows = [[cell.strip().strip("'\"") for cell in row] for row in csv.reader(handle)]

    rows = [row for row in rows if row and any(cell != "" for cell in row)]
    if len(rows) < 4:
        raise ValueError(f"Extra-power file is too short: {path}")

    try:
        n_add = int(float(rows[1][0]))
        n_dim = int(float(rows[1][1]))
    except Exception as exc:
        raise ValueError(f"Could not read nodes_add,nodes_dim from {path}: row={rows[1]!r}") from exc

    cursor = 3
    if len(rows) < cursor + n_add + 1 + n_dim:
        raise ValueError(
            f"Extra-power file {path} has inconsistent counts: "
            f"n_add={n_add}, n_dim={n_dim}, rows={len(rows)}"
        )

    add_nodes = [rows[cursor + idx][0].strip() for idx in range(n_add)]
    cursor += n_add

    if cursor < len(rows) and rows[cursor] and rows[cursor][0].strip().lower() == "name":
        cursor += 1

    dim_nodes = [rows[cursor + idx][0].strip() for idx in range(n_dim)]
    return add_nodes, dim_nodes


def read_dispatch_file(path: str | Path) -> tuple[list[Node], list[Line], int]:
    """Read the legacy Fortran dispatch CSV format."""
    lines = [line for line in Path(path).read_text().splitlines() if _strip_comment(line)]
    cursor = 1  # skip header
    n_nodes, n_gen, n_lines = map(int, _tokens(lines[cursor])[:3])
    cursor += 2  # counts row + node header

    nodes: list[Node] = []
    for _ in range(n_nodes):
        tokens = _tokens(lines[cursor])
        cursor += 1
        if len(tokens) < 6:
            raise ValueError(f"Bad node row in {path}: {lines[cursor - 1]!r}")
        nodes.append(
            Node(
                name=tokens[0],
                theta=_as_float(tokens[1]),
                power=_as_float(tokens[2]),
                load_damping=_as_float(tokens[3]),
                gen_damping=_as_float(tokens[4]),
                inertia=_as_float(tokens[5]),
            )
        )

    cursor += 1  # line header
    grid_lines: list[Line] = []
    for _ in range(n_lines):
        tokens = _tokens(lines[cursor])
        cursor += 1
        if len(tokens) < 3:
            raise ValueError(f"Bad line row in {path}: {lines[cursor - 1]!r}")
        # Legacy Fortran dispatch uses 1-based node ids.
        grid_lines.append(Line(int(tokens[0]) - 1, int(tokens[1]) - 1, _as_float(tokens[2])))

    return nodes, grid_lines, n_gen


def _clean_header(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _read_csv_dicts(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        reader.fieldnames = [_clean_header(name) for name in reader.fieldnames]
        return [
            {_clean_header(key): (value.strip() if isinstance(value, str) else value) for key, value in row.items()}
            for row in reader
        ]


def read_node_line_csvs(
    nodes_csv: str | Path,
    lines_csv: str | Path,
    n_gen: Optional[int] = None,
) -> tuple[list[Node], list[Line], int]:
    """Read clean node and line CSVs."""
    node_rows = _read_csv_dicts(nodes_csv)
    line_rows = _read_csv_dicts(lines_csv)
    if not node_rows:
        raise ValueError(f"No node rows found in {nodes_csv}")
    if not line_rows:
        raise ValueError(f"No line rows found in {lines_csv}")

    required_node_columns = {"name", "theta", "power", "load_damping", "gen_damping", "inertia"}
    missing_nodes = required_node_columns - set(node_rows[0])
    if missing_nodes:
        raise ValueError(f"Missing required node columns in {nodes_csv}: {sorted(missing_nodes)}")

    nodes, id_to_position = _parse_nodes(node_rows)
    n_generators = infer_generator_count(nodes) if n_gen is None else int(n_gen)

    required_line_columns = {"nodei", "nodej", "bij"}
    missing_lines = required_line_columns - set(line_rows[0])
    if missing_lines:
        raise ValueError(f"Missing required line columns in {lines_csv}: {sorted(missing_lines)}")

    lines = _parse_lines(line_rows, len(nodes), id_to_position, nodes_csv)
    return nodes, lines, n_generators


def _parse_nodes(rows: list[dict[str, str]]) -> tuple[list[Node], dict[int, int]]:
    nodes: list[Node] = []
    id_to_position: dict[int, int] = {}
    has_id = "id" in rows[0]
    for position, row in enumerate(rows):
        nodes.append(
            Node(
                name=row["name"],
                theta=_as_float(row["theta"]),
                power=_as_float(row["power"]),
                load_damping=_as_float(row["load_damping"]),
                gen_damping=_as_float(row["gen_damping"]),
                inertia=_as_float(row["inertia"]),
            )
        )
        if has_id and row.get("id", "") != "":
            id_to_position[int(float(row["id"]))] = position
    return nodes, id_to_position


def infer_generator_count(nodes: list[Node]) -> int:
    """Infer generator count assuming generators are the first contiguous rows."""
    count = 0
    for node in nodes:
        if node.gen_damping > 0.0 or node.inertia > 0.0:
            count += 1
        else:
            break
    if count <= 0:
        raise ValueError("Could not infer n_gen; pass n_gen explicitly.")
    return count


def _parse_lines(
    rows: list[dict[str, str]],
    n_nodes: int,
    id_to_position: dict[int, int],
    nodes_csv: str | Path,
) -> list[Line]:
    has_node_ids = bool(id_to_position)

    def map_node(raw: str) -> int:
        key = int(float(raw))
        if has_node_ids:
            if key not in id_to_position:
                raise ValueError(f"Line references node id {key}, not present in {nodes_csv}")
            return id_to_position[key]
        if key < 0 or key >= n_nodes:
            raise ValueError(f"Line references node index {key}, outside [0, {n_nodes - 1}]")
        return key

    return [Line(map_node(row["nodei"]), map_node(row["nodej"]), _as_float(row["bij"])) for row in rows]


_SOLVER_PARAMETER_ARG_FIELDS = (
    ("solver_ppc0", "Ppc0"),
    ("solver_ppc_write1", "Ppc_write1"),
    ("solver_ppc_write2", "Ppc_write2"),
    ("solver_dppc0", "dPpc0"),
    ("solver_dppc_limit", "dPpclimit"),
    ("solver_ntrial", "ntrial"),
    ("solver_tolf", "tolf"),
    ("solver_extra_power_file", "extraPfile"),
    ("solver_dispatch_file", "dispFile"),
    ("solver_result_file", "resFile1"),
    ("solver_jacobian_file", "resFile2"),
)


def add_solver_parameter_arguments(
    parser: argparse.ArgumentParser,
    defaults: Optional[SolverParameters] = None,
) -> None:
    """Add direct solver-parameter CLI flags."""
    defaults = SolverParameters() if defaults is None else defaults
    parser.add_argument("--solver-ppc0", type=float, default=defaults.Ppc0)
    parser.add_argument("--solver-ppc-write1", type=float, default=defaults.Ppc_write1)
    parser.add_argument("--solver-ppc-write2", type=float, default=defaults.Ppc_write2)
    parser.add_argument("--solver-dppc0", type=float, default=defaults.dPpc0)
    parser.add_argument("--solver-dppc-limit", type=float, default=defaults.dPpclimit)
    parser.add_argument("--solver-ntrial", type=int, default=defaults.ntrial)
    parser.add_argument("--solver-tolf", type=float, default=defaults.tolf)
    parser.add_argument("--solver-extra-power-file", default=defaults.extraPfile)
    parser.add_argument("--solver-dispatch-file", default=defaults.dispFile)
    parser.add_argument("--solver-result-file", default=defaults.resFile1)
    parser.add_argument("--solver-jacobian-file", default=defaults.resFile2)


def solver_parameters_from_namespace(
    args: argparse.Namespace,
) -> SolverParameters:
    """Build ``SolverParameters`` from parsed CLI args."""
    return SolverParameters(
        Ppc0=float(args.solver_ppc0),
        Ppc_write1=float(args.solver_ppc_write1),
        Ppc_write2=float(args.solver_ppc_write2),
        dPpc0=float(args.solver_dppc0),
        dPpclimit=float(args.solver_dppc_limit),
        ntrial=int(args.solver_ntrial),
        tolf=float(args.solver_tolf),
        extraPfile=str(args.solver_extra_power_file),
        dispFile=str(args.solver_dispatch_file),
        resFile1=str(args.solver_result_file),
        resFile2=str(args.solver_jacobian_file),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refactored optimized Python/PyPardiso port of newton_sparse.f90")
    parser.add_argument("year", type=int)
    parser.add_argument("month", type=int)
    parser.add_argument("day", type=int)
    parser.add_argument("hour", type=int)
    parser.add_argument("--workdir", default=".")
    add_solver_parameter_arguments(parser)
    parser.add_argument("--nodes-csv", default=None)
    parser.add_argument("--lines-csv", default=None)
    parser.add_argument("--n-gen", type=int, default=None)
    parser.add_argument("--no-extra-power", action="store_true")
    parser.add_argument("--no-jacobians", action="store_true", help="Do not store/write original full Jacobians")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional safety cap for continuation steps")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    start = time.perf_counter()
    solver_params = solver_parameters_from_namespace(args)

    if args.nodes_csv and args.lines_csv:
        solver = GridNewtonSolver.from_node_line_csvs(
            nodes_csv=args.nodes_csv,
            lines_csv=args.lines_csv,
            params=solver_params,
            year=args.year,
            month=args.month,
            day=args.day,
            hour=args.hour,
            workdir=args.workdir,
            n_gen=args.n_gen,
            use_extra_power=not args.no_extra_power,
        )
    else:
        solver = GridNewtonSolver.from_files(
            params=solver_params,
            year=args.year,
            month=args.month,
            day=args.day,
            hour=args.hour,
            workdir=args.workdir,
            use_extra_power=not args.no_extra_power,
        )

    result = solver.solve(store_jacobians=not args.no_jacobians, max_steps=args.max_steps)
    fixed_point_path, jacobian_path = solver.write_results(result)
    elapsed = time.perf_counter() - start

    print(f"wrote {fixed_point_path}")
    print(f"wrote {jacobian_path}")
    print(
        f"converged={result.converged}, final_error={result.final_error}, "
        f"iterations_or_steps={result.iterations}, elapsed_sec={elapsed:.3f}"
    )
    if result.fixed_points:
        print(f"last Ppc={result.last_ppc}")


if __name__ == "__main__":
    main()
