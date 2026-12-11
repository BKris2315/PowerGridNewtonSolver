"""Eigenvalue/eigenvector utilities for the GridNewtonSolver.

This module intentionally reuses the Jacobian assembled by ``GridNewtonSolver``
instead of rebuilding the physics independently. That keeps the eigenvalue
analysis consistent with the Fortran-compatible Newton solver.

Typical use
-----------
    solver = GridNewtonSolver.from_node_line_csvs(...)
    result = solver.solve()

    J, x0 = reduced_jacobian_from_solver_result(solver, result)
    eig = compute_eigenpairs(J, k=100, sigma=1e-8)

Or from a Fortran/Python fixed-point CSV:
    ppc, x0 = read_fixed_point_csv("fixedpoint41_2_2022-02-03_10.00.csv")
    J, x0 = reduced_jacobian_from_full_state(solver, x0)
    eig = compute_eigenpairs(J, k=100, sigma=1e-8)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import eigs


EigenSelectionMode = Literal[
    "LM", "SM", "LR", "SR", "LI", "SI", "ALI", "ASI", "RealOnly", "ImagOnly", "SMSNI"
]


class GridNewtonSolverLike(Protocol):
    """Small protocol for the parts of GridNewtonSolver used here."""

    N: int
    N_gen: int
    Nt: int
    Nt0: int
    x: np.ndarray

    def build_reduced_system(self) -> tuple[csr_matrix, np.ndarray]: ...
    def build_original_jacobian(self) -> tuple[csr_matrix, np.ndarray]: ...


@dataclass(frozen=True)
class EigenAnalysisResult:
    """Eigenvalue analysis output.

    Attributes
    ----------
    eigenvalues:
        Complex eigenvalues.
    eigenvectors:
        Columns are right eigenvectors matching ``eigenvalues``.
    residuals:
        Norms ``||J v - lambda v||`` for each returned eigenpair.
    jacobian_shape:
        Shape of the matrix used for the analysis.
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    residuals: np.ndarray
    jacobian_shape: tuple[int, int]


# ---------------------------------------------------------------------------
# State conversion
# ---------------------------------------------------------------------------
def full_state_to_reduced_state(solver: GridNewtonSolverLike, full_state: np.ndarray) -> np.ndarray:
    """Convert full solver state ``[theta_0..theta_{N-1}, omega_0..omega_G]`` to reduced state.

    The Newton solver fixes ``theta_{N-1}=0`` and stores
    ``x = [theta_0..theta_{N-2}, freq_0..freq_{n_freq-1}]``, where ``n_freq``
    (derived from ``solver.Nt``, not hardcoded to ``N_gen``) is the number of
    frequency-type unknowns the solver's reduced system actually has -- one
    per generator in ``single_slack`` mode, or one shared value in
    ``common_frequency`` mode.
    """
    full_state = np.asarray(full_state, dtype=np.float64).reshape(-1)
    expected = solver.N + solver.N_gen
    if full_state.size != expected:
        raise ValueError(f"Expected full state length {expected}, got {full_state.size}")

    n_freq = solver.Nt - (solver.N - 1)
    reduced = np.empty(solver.Nt, dtype=np.float64)
    reduced[: solver.N - 1] = full_state[: solver.N - 1]
    # n_freq == N_gen: one-to-one; n_freq == 1: take the first slot as the
    # representative shared value (all generator slots are equal at a genuine
    # common-frequency fixed point).
    reduced[solver.N - 1 :] = full_state[solver.N : solver.N + n_freq]
    return reduced


def reduced_state_to_full_state(solver: GridNewtonSolverLike, reduced_state: np.ndarray) -> np.ndarray:
    """Convert reduced solver state to full state with reference angle set to zero."""
    reduced_state = np.asarray(reduced_state, dtype=np.float64).reshape(-1)
    if reduced_state.size != solver.Nt:
        raise ValueError(f"Expected reduced state length {solver.Nt}, got {reduced_state.size}")

    full = np.empty(solver.N + solver.N_gen, dtype=np.float64)
    full[: solver.N - 1] = reduced_state[: solver.N - 1]
    full[solver.N - 1] = 0.0

    n_freq = solver.Nt - (solver.N - 1)
    freq_values = reduced_state[solver.N - 1 :]
    if n_freq == solver.N_gen:
        full[solver.N :] = freq_values
    elif n_freq == 1:
        full[solver.N :] = freq_values[0]
    else:
        raise NotImplementedError(
            f"Cannot expand a reduced state with {n_freq} frequency unknowns into "
            f"{solver.N_gen} generator slots; only 1 (shared) or N_gen (per-generator) are supported."
        )
    return full


def set_solver_state_from_full_state(solver: GridNewtonSolverLike, full_state: np.ndarray) -> None:
    """Mutate ``solver.x`` so its current state matches a full fixed-point vector."""
    solver.x[:] = full_state_to_reduced_state(solver, full_state)


def set_solver_state_from_reduced_state(solver: GridNewtonSolverLike, reduced_state: np.ndarray) -> None:
    """Mutate ``solver.x`` from a reduced state vector."""
    reduced_state = np.asarray(reduced_state, dtype=np.float64).reshape(-1)
    if reduced_state.size != solver.Nt:
        raise ValueError(f"Expected reduced state length {solver.Nt}, got {reduced_state.size}")
    solver.x[:] = reduced_state


# ---------------------------------------------------------------------------
# Reading fixed-point CSVs
# ---------------------------------------------------------------------------
def read_fixed_point_csv(path: str | Path, row: int = -1) -> tuple[float, np.ndarray]:
    """Read a fixed-point CSV row written by the Fortran/Python solver.

    The expected row layout is ``Ppc, x0(1), x0(2), ...``. By default the last
    row is used, matching the usual "final fixed point" workflow.
    """
    data = pd.read_csv(path, header=None)
    if data.empty:
        raise ValueError(f"Fixed-point CSV is empty: {path}")
    selected = data.iloc[row].to_numpy(dtype=np.float64)
    if selected.size < 2:
        raise ValueError(f"Fixed-point row must contain Ppc and at least one state value: {path}")
    return float(selected[0]), selected[1:]


# ---------------------------------------------------------------------------
# Jacobian extraction from the verified solver
# ---------------------------------------------------------------------------
def reduced_jacobian_from_full_state(
    solver: GridNewtonSolverLike,
    full_state: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Return the reduced dynamic Jacobian at a full fixed-point state.

    This is the matrix whose eigenvalues are usually most useful for stability,
    because the reference-angle degree of freedom has already been removed.
    """
    set_solver_state_from_full_state(solver, full_state)
    jacobian, _rhs = solver.build_reduced_system()
    return jacobian.tocsr(), np.asarray(full_state, dtype=np.float64).copy()

def reduced_jacobian_from_reduced_state(
    solver: GridNewtonSolverLike,
    reduced_state: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Return the reduced dynamic Jacobian at a reduced solver state."""
    set_solver_state_from_reduced_state(solver, reduced_state)
    jacobian, _rhs = solver.build_reduced_system()
    return jacobian.tocsr(), reduced_state_to_full_state(solver, solver.x)


def original_jacobian_from_full_state(
    solver: GridNewtonSolverLike,
    full_state: np.ndarray,
) -> tuple[csr_matrix, np.ndarray]:
    """Return the full/original Jacobian at a full fixed-point state.

    This reproduces the Fortran-style output Jacobian. It includes the global
    angle-shift neutral mode, so expect a zero/near-zero eigenvalue.
    """
    set_solver_state_from_full_state(solver, full_state)
    jacobian, solver_full_state = solver.build_original_jacobian()
    return jacobian.tocsr(), solver_full_state


def reduced_jacobian_from_solver_result(
    solver: GridNewtonSolverLike,
    result: object,
    row: int = -1,
) -> tuple[csr_matrix, np.ndarray]:
    """Extract the reduced Jacobian from a ``SolveResult`` returned by the solver."""
    full_state = np.asarray(result.fixed_points[row], dtype=np.float64)
    return reduced_jacobian_from_full_state(solver, full_state)


# ---------------------------------------------------------------------------
# Eigenvalue computation and selection
# ---------------------------------------------------------------------------
def compute_eigenpairs(
    jacobian: csr_matrix,
    k: Optional[int] = 100,
    sigma: Optional[float] = 1e-8,
    which: str = "LM",
    tol: float = 0.0,
    maxiter: int = 50_000,
) -> EigenAnalysisResult:
    """Compute right eigenpairs of a sparse Jacobian.

    Parameters
    ----------
    jacobian:
        Square sparse/dense matrix.
    k:
        Number of eigenpairs. If ``None`` or ``k >= n - 1``, a dense solve is used.
    sigma:
        Shift-invert target. Use this to target eigenvalues near zero. Set to
        ``None`` to use ordinary ARPACK selection via ``which``.
    which:
        ARPACK selection mode when ``sigma is None``. Ignored by ARPACK in the
        usual shift-invert sense, where returned eigenvalues are nearest sigma.
    tol, maxiter:
        ARPACK tolerance and iteration cap.
    """
    if jacobian.shape[0] != jacobian.shape[1]:
        raise ValueError(f"Jacobian must be square, got {jacobian.shape}")

    n = jacobian.shape[0]
    if k is None or k >= n - 1:
        dense = jacobian.toarray() if issparse(jacobian) else np.asarray(jacobian)
        values, vectors = np.linalg.eig(dense)
    else:
        if which:
            print(f"Using ARPACK with shift-invert targeting sigma={sigma} and which='{which}'")
            values, vectors = eigs(
                jacobian,
                k=int(k),
                sigma=sigma,
                which=which,
                tol=tol,
                maxiter=maxiter,
            )
        else:
            print(f"Using ARPACK with shift-invert targeting sigma={sigma} and default selection")
            values, vectors = eigs(
                jacobian,
                k=int(k),
                sigma=sigma,
                tol=tol,
                maxiter=maxiter,
            )

    residuals = eigen_residuals(jacobian, values, vectors)
    return EigenAnalysisResult(values, vectors, residuals, tuple(jacobian.shape))


def eigen_residuals(jacobian: csr_matrix, eigenvalues: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    """Compute ``||J v - lambda v||`` for each eigenpair."""
    residuals = np.empty(len(eigenvalues), dtype=np.float64)
    for idx, value in enumerate(eigenvalues):
        vector = eigenvectors[:, idx]
        residuals[idx] = np.linalg.norm(jacobian @ vector - value * vector)
    return residuals


def select_eigenvalues(
    eigenvalues: np.ndarray,
    count: int,
    mode: EigenSelectionMode = "LR",
    *,
    return_indices: bool = False,
    tol: float = 1e-8,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Select eigenvalues by magnitude, real part, imaginary part, or filters."""
    values = np.asarray(eigenvalues)

    if mode == "LM":
        indices = np.argsort(-np.abs(values))
    elif mode == "SM":
        indices = np.argsort(np.abs(values))
    elif mode == "SMSNI":
        mask = np.abs(np.imag(values)) > tol
        indices = np.where(mask)[0][np.argsort(np.abs(values[mask]))]
    elif mode == "LR":
        indices = np.argsort(-np.real(values))
    elif mode == "SR":
        indices = np.argsort(np.real(values))
    elif mode == "LI":
        indices = np.argsort(-np.imag(values))
    elif mode == "SI":
        indices = np.argsort(np.imag(values))
    elif mode == "ALI":
        indices = np.argsort(-np.abs(np.imag(values)))
    elif mode == "ASI":
        indices = np.argsort(np.abs(np.imag(values)))
    elif mode == "RealOnly":
        indices = np.where(np.abs(np.imag(values)) <= tol)[0]
        indices = indices[np.argsort(-np.real(values[indices]))]
    elif mode == "ImagOnly":
        indices = np.where(np.abs(np.real(values)) <= tol)[0]
        indices = indices[np.argsort(-np.abs(np.imag(values[indices])))]
    else:
        raise ValueError(f"Unknown eigenvalue selection mode: {mode}")

    selected_indices = indices[:count]
    selected_values = values[selected_indices]
    if return_indices:
        return selected_values, selected_indices
    return selected_values
