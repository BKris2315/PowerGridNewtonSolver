"""Shared CLI helpers for configuring ``GridNewtonSolver`` parameters."""
from __future__ import annotations

import argparse

from src.newton_sparse.grid_newton_solver import (
    SolverParameters,
    add_solver_parameter_arguments,
    solver_parameters_from_namespace,
)


def script_default_solver_parameters() -> SolverParameters:
    """Return defaults used by the batch scripts."""
    return SolverParameters(
        Ppc0=0.0,
        Ppc_write1=0.0,
        Ppc_write2=1.0e3,
        dPpc0=5.0,
        dPpclimit=1.0e-12,
        ntrial=30,
        tolf=1.0e-6,
        extraPfile="nodesextrapower31_2",
        dispFile="dispatch",
        resFile1="fixedpoint41_2",
        resFile2="Jmatrix41_2",
    )


def add_script_solver_parameter_arguments(parser: argparse.ArgumentParser) -> None:
    """Add direct solver parameter arguments."""
    add_solver_parameter_arguments(parser, defaults=script_default_solver_parameters())


def script_solver_parameters_from_args(args: argparse.Namespace) -> SolverParameters:
    """Build script solver parameters from direct CLI arguments."""
    return solver_parameters_from_namespace(args)
