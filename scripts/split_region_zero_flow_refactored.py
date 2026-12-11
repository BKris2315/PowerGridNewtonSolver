#!/usr/bin/env python3
"""Create a versioned zero-interface-flow split using the refactored solver.

This script revisits the old ES/PT split workflow without overwriting the
existing ``states/pantagruel/eu_wo_iberia`` or ``states/pantagruel/iberia``
folders.

Workflow
--------
1. Solve the full network with the ordinary GridNewtonSolver equations.
2. Identify interface lines between a region, by default ES/PT, and the rest.
3. Iteratively redispatch selected control nodes so the interface flows and
   region net power go to zero.
4. Save a full redispatched dispatch plus the two disconnected components in a
   new versioned output folder.

The final split is an ordinary fixed point of the unmodified equations. Zero
interface flow is achieved by changing nodal powers, not by leaving any soft or
holonomic constraint in the saved system.

Redispatch method
-----------------
At each outer iteration the script solves the nonlinear fixed point for the
current nodal powers, then measures the flows on the future cut lines:

    flow_l = B_l sin(theta_i - theta_j)

The next redispatch is computed from a linearization around that solved state.
For every selected control node ``c`` the script asks: if power at this node is
changed by a small amount, how do the solved angles and therefore the cut-line
flows change? It answers this by solving the already assembled reduced Newton
Jacobian once per control node. The resulting sensitivity matrix has entries

    S_lc = B_l cos(theta_i - theta_j) * (d theta_i / d P_c - d theta_j / d P_c)

The power update ``delta_P`` is then found from a small constrained least-
squares problem:

    minimize || S delta_P + flow ||^2

with optional ridge regularization. By default two linear constraints are also
enforced:

* total balance: ``sum(delta_P) = 0``
* island balance: the power change on controls inside the selected region
  cancels the current net region power

After applying ``delta_P`` to the solver powers, the full nonlinear fixed point
is solved again. This repeats until the solved interface flows and region power
sum are below tolerance. The selected cut lines are only removed when writing
the final component CSVs; during redispatch the network remains connected.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pickle
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd


def _repo_root() -> Path:
    here = Path.cwd().resolve()
    while here.name != "PowerGridNewtonSolver" and here.parent != here:
        here = here.parent
    if here.name != "PowerGridNewtonSolver":
        raise RuntimeError("Could not locate PowerGridNewtonSolver repo root")
    return here


PROJECT_DIR = _repo_root()
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.newton_sparse.grid_newton_solver import (  # noqa: E402
    GridNewtonSolver,
    sparse_solve,
    wrap_angle,
)
from scripts.solver_parameter_cli import (  # noqa: E402
    add_script_solver_parameter_arguments,
    script_solver_parameters_from_args,
)


@dataclass(frozen=True)
class SolveSnapshot:
    stage: str
    iteration: int
    converged: bool
    final_error: float
    newton_iterations: int
    elapsed_seconds: float
    max_abs_interface_flow: float
    max_abs_interface_angle: float
    region_power_sum: float
    rest_power_sum: float
    total_power_sum: float


def read_tables(nodes_csv: Path, lines_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_csv(nodes_csv)
    lines = pd.read_csv(lines_csv)
    required_nodes = {"name", "theta", "power", "load_damping", "gen_damping", "inertia", "id", "country"}
    required_lines = {"nodei", "nodej", "bij"}
    missing_nodes = required_nodes - set(nodes.columns)
    missing_lines = required_lines - set(lines.columns)
    if missing_nodes:
        raise ValueError(f"{nodes_csv} is missing columns: {sorted(missing_nodes)}")
    if missing_lines:
        raise ValueError(f"{lines_csv} is missing columns: {sorted(missing_lines)}")

    expected_ids = np.arange(len(nodes), dtype=np.int64)
    ids = nodes["id"].to_numpy(dtype=np.int64)
    if not np.array_equal(ids, expected_ids):
        raise ValueError(
            "This script expects nodes.csv id values to equal row positions. "
            "That is true for the Pantagruel base dispatch used by the old split."
        )
    endpoints = lines[["nodei", "nodej"]].to_numpy(dtype=np.int64)
    if endpoints.min() < 0 or endpoints.max() >= len(nodes):
        raise ValueError("Line endpoints are outside the node id range")
    return nodes, lines


def make_solver(args: argparse.Namespace) -> GridNewtonSolver:
    solver_params = script_solver_parameters_from_args(args)
    solver_params.tolf = float(args.newton_tol)
    solver = GridNewtonSolver.from_node_line_csvs(
        nodes_csv=args.nodes_csv,
        lines_csv=args.lines_csv,
        params=solver_params,
        year=args.year,
        month=args.month,
        day=args.day,
        hour=args.hour,
        n_gen=args.n_gen,
        use_extra_power=False,
    )
    return solver


def initialize_state_from_node_thetas(solver: GridNewtonSolver, nodes: pd.DataFrame) -> None:
    """Warm-start reduced state from nodes.csv angles with the solver reference node fixed."""
    theta = nodes["theta"].to_numpy(dtype=np.float64)
    full = np.zeros(solver.Nt0, dtype=np.float64)
    full[: solver.n_nodes] = theta - theta[solver.fixed_node]
    solver.set_state_from_full(full)


def interface_line_indices(nodes: pd.DataFrame, lines: pd.DataFrame, region_countries: set[str]) -> np.ndarray:
    countries = nodes["country"].astype(str).str.upper().to_numpy()
    in_region = np.isin(countries, sorted(region_countries))
    endpoints = lines[["nodei", "nodej"]].to_numpy(dtype=np.int64)
    mask = in_region[endpoints[:, 0]] ^ in_region[endpoints[:, 1]]
    return np.flatnonzero(mask).astype(np.int64)


def full_state_from_result(solver: GridNewtonSolver, result) -> np.ndarray:
    if result.fixed_points:
        return np.asarray(result.fixed_points[-1], dtype=np.float64).copy()
    return solver._full_state().copy()  # type: ignore[attr-defined]


def solve_current(
    solver: GridNewtonSolver,
    *,
    max_iter: int,
    label: str,
    verbose: bool,
) -> tuple[object, np.ndarray, float]:
    start = time.perf_counter()
    result = solver.solve_fixed_point(max_iter=max_iter, store_jacobian=False)
    elapsed = time.perf_counter() - start
    full_state = full_state_from_result(solver, result)
    if verbose:
        print(
            f"[{label}] converged={result.converged}, "
            f"final_error={result.final_error:.6e}, "
            f"newton_iterations={result.iterations}, elapsed={elapsed:.2f}s"
        )
    return result, full_state, elapsed


def zero_flow_report(
    solver: GridNewtonSolver,
    full_state: np.ndarray,
    line_indices: Sequence[int],
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
) -> pd.DataFrame:
    diag = solver.check_zero_flow_lines(full_state=full_state, line_indices=line_indices)
    rows = []
    for pos, line_idx in enumerate(diag.line_indices):
        node_i = int(diag.node_i[pos])
        node_j = int(diag.node_j[pos])
        rows.append(
            {
                "line_index": int(line_idx),
                "node_i": node_i,
                "node_j": node_j,
                "name_i": str(nodes.loc[node_i, "name"]),
                "name_j": str(nodes.loc[node_j, "name"]),
                "country_i": str(nodes.loc[node_i, "country"]),
                "country_j": str(nodes.loc[node_j, "country"]),
                "bij": float(lines.loc[int(line_idx), "bij"]),
                "angle_difference": float(diag.angle_difference[pos]),
                "flow": float(diag.flow[pos]),
                "abs_flow": float(abs(diag.flow[pos])),
            }
        )
    return pd.DataFrame(rows)


def select_control_nodes(
    args: argparse.Namespace,
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    cut_line_indices: np.ndarray,
    region_countries: set[str],
    solver: GridNewtonSolver,
) -> np.ndarray:
    """Choose nodes whose powers may be changed by the redispatch loop.

    The default ``interface`` mode uses all endpoints of the future cut lines,
    which gives controls on both sides of the split. ``countries`` mode can use
    all nodes in selected countries, and explicit ``--control-node-ids`` wins
    over both modes. ``--generators-only`` keeps only rows that are generators
    under the solver's first-``n_gen`` ordering.
    """
    if args.control_node_ids:
        selected = np.asarray([int(node_id) for node_id in args.control_node_ids], dtype=np.int64)
    elif args.control_mode == "interface":
        endpoints = nodes_for_lines(cut_line_indices, lines)
        selected = np.asarray(sorted(set(endpoints.tolist())), dtype=np.int64)
    elif args.control_mode == "countries":
        if args.control_countries:
            countries = {country.upper() for country in args.control_countries}
        else:
            endpoint_countries = set(
                nodes.loc[nodes_for_lines(cut_line_indices, lines), "country"].astype(str).str.upper()
            )
            countries = region_countries | endpoint_countries
        selected = nodes.index[nodes["country"].astype(str).str.upper().isin(countries)].to_numpy(dtype=np.int64)
    else:
        raise ValueError(f"Unknown control mode: {args.control_mode}")

    if args.generators_only:
        selected = selected[selected < solver.n_generators]

    selected = selected[selected != solver.fixed_node]
    selected = np.asarray(sorted(set(selected.tolist())), dtype=np.int64)
    if selected.size == 0:
        raise ValueError("No control nodes selected")
    return selected


def nodes_for_lines(line_indices: np.ndarray, lines: pd.DataFrame) -> np.ndarray:
    endpoints = lines.loc[line_indices, ["nodei", "nodej"]].to_numpy(dtype=np.int64)
    return endpoints.reshape(-1)


def power_rhs_for_controls(solver: GridNewtonSolver, control_nodes: np.ndarray) -> np.ndarray:
    """Return RHS columns for linearized state sensitivities.

    The reduced Newton equations use different rows and scaling for generator
    and load buses. This helper builds the right-hand side that corresponds to
    a unit power change at each control node, matching the solver's own
    ``minv``/``dinv`` scaling. Solving ``J dx = rhs`` gives ``dx/dP`` columns.
    """
    rhs = np.zeros((solver.Nt, control_nodes.size), dtype=np.float64)
    for col, node in enumerate(control_nodes):
        if node == solver.fixed_node:
            raise ValueError("The fixed reference node cannot be used as a control")
        if node < solver.n_generators:
            rhs[solver.n_nodes - 1 + node, col] = -solver.minv[node]
        else:
            rhs[node, col] = -solver.dinv[node]
    return rhs


def solve_sensitivity_columns(jacobian, rhs: np.ndarray) -> np.ndarray:
    columns = []
    for col in range(rhs.shape[1]):
        columns.append(np.asarray(sparse_solve(jacobian, rhs[:, col]), dtype=np.float64).reshape(-1))
    return np.column_stack(columns)


def theta_rows_for_nodes(solver: GridNewtonSolver, node_ids: np.ndarray, dx_dp: np.ndarray) -> np.ndarray:
    theta_sens = np.zeros((node_ids.size, dx_dp.shape[1]), dtype=np.float64)
    active = node_ids != solver.fixed_node
    theta_sens[active, :] = dx_dp[node_ids[active], :]
    return theta_sens


def interface_flow_sensitivity(
    solver: GridNewtonSolver,
    full_state: np.ndarray,
    cut_line_indices: np.ndarray,
    control_nodes: np.ndarray,
) -> np.ndarray:
    """Linearize future cut-line flows with respect to control-node powers."""
    solver.set_state_from_full(full_state)
    jacobian, _rhs = solver.build_reduced_system()
    dx_dp = solve_sensitivity_columns(jacobian, power_rhs_for_controls(solver, control_nodes))

    node_i = solver.node_i[cut_line_indices]
    node_j = solver.node_j[cut_line_indices]
    angle = wrap_angle(full_state[node_i] - full_state[node_j])
    coeff = solver.b_ij[cut_line_indices] * np.cos(angle)
    theta_i = theta_rows_for_nodes(solver, node_i, dx_dp)
    theta_j = theta_rows_for_nodes(solver, node_j, dx_dp)
    return coeff[:, None] * (theta_i - theta_j)


def constrained_redispatch_step(
    sensitivity: np.ndarray,
    flow: np.ndarray,
    control_nodes: np.ndarray,
    nodes: pd.DataFrame,
    region_countries: set[str],
    *,
    region_power_sum: float,
    enforce_total_balance: bool,
    enforce_region_balance: bool,
    ridge: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve one constrained least-squares redispatch step.

    ``sensitivity`` is the cut-flow sensitivity matrix ``S`` and ``flow`` is the
    current cut-flow vector ``f``. The unconstrained target is ``S delta = -f``.
    When enabled, the total-balance constraint preserves system-wide net power,
    while the region-balance constraint forces the selected region's net power
    toward zero so each saved component is internally balanced after the cut.
    """
    n_control = control_nodes.size
    objective_matrix = sensitivity
    objective_rhs = -flow

    constraints = []
    targets = []
    if enforce_total_balance:
        constraints.append(np.ones(n_control, dtype=np.float64))
        targets.append(0.0)
    if enforce_region_balance:
        control_countries = nodes.loc[control_nodes, "country"].astype(str).str.upper().to_numpy()
        region_row = np.isin(control_countries, sorted(region_countries)).astype(np.float64)
        if np.all(region_row == 0.0) or np.all(region_row == 1.0):
            raise ValueError(
                "Region-balance constraint requires control nodes on both sides of the cut. "
                "Use interface controls or include countries from both components."
            )
        constraints.append(region_row)
        targets.append(-float(region_power_sum))

    c_matrix = np.vstack(constraints) if constraints else np.zeros((0, n_control), dtype=np.float64)
    c_rhs = np.asarray(targets, dtype=np.float64)

    normal = objective_matrix.T @ objective_matrix
    if ridge > 0.0:
        normal = normal + float(ridge) * np.eye(n_control)
    rhs = objective_matrix.T @ objective_rhs

    if c_matrix.size:
        kkt = np.block(
            [
                [normal, c_matrix.T],
                [c_matrix, np.zeros((c_matrix.shape[0], c_matrix.shape[0]), dtype=np.float64)],
            ]
        )
        kkt_rhs = np.concatenate([rhs, c_rhs])
        solution, *_ = np.linalg.lstsq(kkt, kkt_rhs, rcond=None)
        delta = solution[:n_control]
    else:
        delta, *_ = np.linalg.lstsq(normal, rhs, rcond=None)

    flow_residual = objective_matrix @ delta + flow
    constraint_residual = c_matrix @ delta - c_rhs if c_matrix.size else np.asarray([], dtype=np.float64)
    info = {
        "linear_max_abs_flow_after": float(np.max(np.abs(flow_residual))) if flow_residual.size else 0.0,
        "constraint_linf": float(np.max(np.abs(constraint_residual))) if constraint_residual.size else 0.0,
        "delta_l1": float(np.sum(np.abs(delta))),
        "delta_linf": float(np.max(np.abs(delta))) if delta.size else 0.0,
    }
    return delta, info


def component_power_sums(nodes: pd.DataFrame, region_countries: set[str], power: np.ndarray) -> tuple[float, float, float]:
    in_region = nodes["country"].astype(str).str.upper().isin(region_countries).to_numpy()
    region_sum = float(np.sum(power[in_region]))
    rest_sum = float(np.sum(power[~in_region]))
    total_sum = float(np.sum(power))
    return region_sum, rest_sum, total_sum


def snapshot(
    stage: str,
    iteration: int,
    result,
    elapsed: float,
    flow_table: pd.DataFrame,
    nodes: pd.DataFrame,
    region_countries: set[str],
    power: np.ndarray,
) -> SolveSnapshot:
    region_sum, rest_sum, total_sum = component_power_sums(nodes, region_countries, power)
    return SolveSnapshot(
        stage=stage,
        iteration=int(iteration),
        converged=bool(result.converged),
        final_error=float(result.final_error),
        newton_iterations=int(result.iterations),
        elapsed_seconds=float(elapsed),
        max_abs_interface_flow=float(flow_table["abs_flow"].max()) if len(flow_table) else 0.0,
        max_abs_interface_angle=float(flow_table["angle_difference"].abs().max()) if len(flow_table) else 0.0,
        region_power_sum=region_sum,
        rest_power_sum=rest_sum,
        total_power_sum=total_sum,
    )


def apply_delta_power(
    solver: GridNewtonSolver,
    control_nodes: np.ndarray,
    delta_power: np.ndarray,
    *,
    clamp_generators_at_zero: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    before = solver.power[control_nodes].copy()
    updated = solver.power[control_nodes] + delta_power
    clamped = np.zeros(control_nodes.size, dtype=bool)
    if clamp_generators_at_zero:
        generator_controls = control_nodes < solver.n_generators
        clamped = generator_controls & (updated < 0.0)
        updated[clamped] = 0.0
    solver.set_node_power(control_nodes.tolist(), updated)
    return updated - before, clamped


def save_outputs(
    output_dir: Path,
    nodes_final: pd.DataFrame,
    lines: pd.DataFrame,
    cut_line_indices: np.ndarray,
    region_countries: set[str],
    diagnostics: dict,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {output_dir}")

    cut_edges = lines.loc[cut_line_indices, ["nodei", "nodej"]].itertuples(index=False, name=None)
    components = split_and_reindex(nodes_final, lines, cut_edges)
    region_key, rest_key = assign_region_component(components, region_countries)

    if region_countries == {"ES", "PT"}:
        region_name = "iberia"
        rest_name = "eu_wo_iberia"
    else:
        region_name = "region"
        rest_name = "rest"

    output_dir.mkdir(parents=True, exist_ok=True)

    diagnostics_dir = output_dir / "diagnostics"
    full_dir = output_dir / "full_redispatched"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)

    nodes_final.to_csv(full_dir / "nodes.csv", index=False)
    lines.to_csv(full_dir / "lines.csv", index=False)

    for key, name in ((region_key, region_name), (rest_key, rest_name)):
        comp = components[key]
        comp_dir = output_dir / name
        comp_dir.mkdir(parents=True, exist_ok=True)
        comp["nodes"].to_csv(comp_dir / "nodes.csv", index=False)
        comp["lines"].to_csv(comp_dir / "lines.csv", index=False)
        with (comp_dir / "id_mapping.pkl").open("wb") as handle:
            pickle.dump(comp["id_map"], handle)
        legacy_mapping_name = f"id_mapping_{'eu' if name == 'eu_wo_iberia' else name}.pkl"
        with (comp_dir / legacy_mapping_name).open("wb") as handle:
            pickle.dump(comp["id_map"], handle)

    for filename, table in diagnostics.get("tables", {}).items():
        table.to_csv(diagnostics_dir / filename, index=False)

    payload = {key: value for key, value in diagnostics.items() if key != "tables"}
    (diagnostics_dir / "summary.json").write_text(json.dumps(payload, indent=2))


def split_and_reindex(
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    cut_edges: Iterable[tuple[int, int]],
) -> list[dict[str, object]]:
    n_nodes = len(nodes)
    parent = np.arange(n_nodes, dtype=np.int64)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    cut = {tuple(sorted((int(a), int(b)))) for a, b in cut_edges}
    for row in lines.itertuples(index=False):
        a = int(row.nodei)
        b = int(row.nodej)
        if tuple(sorted((a, b))) not in cut:
            union(a, b)

    groups: dict[int, list[int]] = {}
    for node in range(n_nodes):
        groups.setdefault(find(node), []).append(node)
    components = sorted(groups.values(), key=len, reverse=True)
    if len(components) < 2:
        raise ValueError(f"Cut did not split the grid; found {len(components)} component(s)")

    output = []
    for component_nodes in components:
        old_ids = np.asarray(sorted(component_nodes), dtype=np.int64)
        old_to_new = {int(old): int(new) for new, old in enumerate(old_ids)}
        node_mask = nodes.index.isin(old_ids)
        comp_nodes = nodes.loc[node_mask].copy()
        comp_nodes["id"] = comp_nodes.index.map(old_to_new).astype(int)
        line_mask = lines["nodei"].isin(old_to_new) & lines["nodej"].isin(old_to_new)
        comp_lines = lines.loc[line_mask].copy()
        comp_lines["nodei"] = comp_lines["nodei"].map(old_to_new).astype(int)
        comp_lines["nodej"] = comp_lines["nodej"].map(old_to_new).astype(int)
        comp_nodes = comp_nodes.reset_index(drop=True)
        comp_lines = comp_lines.reset_index(drop=True)
        output.append({"nodes": comp_nodes, "lines": comp_lines, "id_map": old_to_new})
    return output


def assign_region_component(components: list[dict[str, object]], region_countries: set[str]) -> tuple[int, int]:
    scores = []
    for idx, component in enumerate(components):
        nodes = component["nodes"]
        assert isinstance(nodes, pd.DataFrame)
        countries = nodes["country"].astype(str).str.upper()
        region_count = int(countries.isin(region_countries).sum())
        scores.append((region_count, idx))
    region_count, region_idx = max(scores)
    if region_count == 0:
        raise ValueError("No split component contains the requested region countries")
    rest_idx = 0 if region_idx != 0 else 1
    return region_idx, rest_idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes-csv", type=Path, default=PROJECT_DIR / "states/pantagruel/base_dispatch/nodes.csv")
    parser.add_argument("--lines-csv", type=Path, default=PROJECT_DIR / "states/pantagruel/base_dispatch/lines.csv")
    add_script_solver_parameter_arguments(parser)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "states/pantagruel/splits/es_pt_zero_flow_v1")
    parser.add_argument("--region-countries", nargs="+", default=["ES", "PT"])

    parser.add_argument("--control-mode", choices=["interface", "countries"], default="interface")
    parser.add_argument("--control-countries", nargs="*", default=None)
    parser.add_argument("--control-node-ids", nargs="*", default=None)
    parser.add_argument("--generators-only", action="store_true")
    parser.add_argument(
        "--clamp-generators-at-zero",
        action="store_true",
        help="Prevent generator controls from receiving negative final power during redispatch.",
    )
    parser.add_argument("--no-enforce-region-balance", action="store_true")
    parser.add_argument("--no-enforce-total-balance", action="store_true")

    parser.add_argument("--max-outer-iterations", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1e-10)
    parser.add_argument("--flow-tol", type=float, default=1e-5)
    parser.add_argument("--region-power-tol", type=float, default=1e-5)
    parser.add_argument("--newton-max-iter", type=int, default=80)
    parser.add_argument("--newton-tol", type=float, default=1e-6)

    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--month", type=int, default=2)
    parser.add_argument("--day", type=int, default=3)
    parser.add_argument("--hour", type=int, default=10)
    parser.add_argument("--n-gen", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_DIR)
    verbose = not args.quiet
    region_countries = {country.upper() for country in args.region_countries}

    nodes, lines = read_tables(args.nodes_csv, args.lines_csv)
    cut_line_indices = interface_line_indices(nodes, lines, region_countries)
    if cut_line_indices.size == 0:
        raise ValueError(f"No interface lines found for region countries {sorted(region_countries)}")

    if verbose:
        print(f"[INFO] Region countries: {sorted(region_countries)}")
        print(f"[INFO] Interface line indices: {cut_line_indices.tolist()}")
        print(f"[INFO] Output directory: {args.output_dir}")

    solver = make_solver(args)
    initialize_state_from_node_thetas(solver, nodes)
    solver.set_zero_flow_lines(cut_line_indices, penalty=0.0)

    result, full_state, elapsed = solve_current(
        solver,
        max_iter=args.newton_max_iter,
        label="initial",
        verbose=verbose,
    )
    flow_table = zero_flow_report(solver, full_state, cut_line_indices, nodes, lines)
    control_nodes = select_control_nodes(args, nodes, lines, cut_line_indices, region_countries, solver)

    if verbose:
        print("[INFO] Initial interface flow diagnostics:")
        print(flow_table[["line_index", "name_i", "country_i", "name_j", "country_j", "flow"]].to_string(index=False))
        print(f"[INFO] Selected {control_nodes.size} control nodes")

    snapshots = [
        snapshot("initial", 0, result, elapsed, flow_table, nodes, region_countries, solver.power)
    ]
    redispatch_rows = []

    for outer in range(1, args.max_outer_iterations + 1):
        current = snapshots[-1]
        if (
            current.converged
            and current.max_abs_interface_flow <= args.flow_tol
            and abs(current.region_power_sum) <= args.region_power_tol
            and abs(current.total_power_sum) <= args.region_power_tol
        ):
            if verbose:
                print(f"[INFO] Converged split target before iteration {outer}")
            break

        sensitivity = interface_flow_sensitivity(solver, full_state, cut_line_indices, control_nodes)
        delta, info = constrained_redispatch_step(
            sensitivity,
            flow_table["flow"].to_numpy(dtype=np.float64),
            control_nodes,
            nodes,
            region_countries,
            region_power_sum=current.region_power_sum,
            enforce_total_balance=not args.no_enforce_total_balance,
            enforce_region_balance=not args.no_enforce_region_balance,
            ridge=args.ridge,
        )
        delta *= float(args.alpha)
        applied_delta, clamped = apply_delta_power(
            solver,
            control_nodes,
            delta,
            clamp_generators_at_zero=args.clamp_generators_at_zero,
        )

        for node, requested_dp, applied_dp, was_clamped in zip(control_nodes, delta, applied_delta, clamped):
            redispatch_rows.append(
                {
                    "outer_iteration": outer,
                    "node_id": int(node),
                    "name": str(nodes.loc[int(node), "name"]),
                    "country": str(nodes.loc[int(node), "country"]),
                    "requested_delta_power": float(requested_dp),
                    "delta_power": float(applied_dp),
                    "generator_floor_clamped": bool(was_clamped),
                    "power_after": float(solver.power[int(node)]),
                }
            )

        if verbose:
            clamp_msg = ""
            if args.clamp_generators_at_zero:
                clipped_l1 = float(np.sum(np.abs(delta - applied_delta)))
                clamp_msg = f", generator_floor_clamped={int(clamped.sum())}, clipped_delta_l1={clipped_l1:.6e}"
            print(
                f"[redispatch {outer}] delta_linf={info['delta_linf'] * args.alpha:.6e}, "
                f"linear_max_abs_flow_after={info['linear_max_abs_flow_after']:.6e}, "
                f"constraint_linf={info['constraint_linf']:.6e}"
                f"{clamp_msg}"
            )

        result, full_state, elapsed = solve_current(
            solver,
            max_iter=args.newton_max_iter,
            label=f"outer {outer}",
            verbose=verbose,
        )
        flow_table = zero_flow_report(solver, full_state, cut_line_indices, nodes, lines)
        snapshots.append(snapshot("redispatch", outer, result, elapsed, flow_table, nodes, region_countries, solver.power))

        if verbose:
            last = snapshots[-1]
            print(
                f"[diagnostics {outer}] max_abs_flow={last.max_abs_interface_flow:.6e}, "
                f"region_power={last.region_power_sum:.6e}, total_power={last.total_power_sum:.6e}"
            )

    final = snapshots[-1]
    if not final.converged:
        raise RuntimeError("Final full-network solve did not converge; refusing to save split")
    if final.max_abs_interface_flow > args.flow_tol:
        raise RuntimeError(
            f"Final max interface flow {final.max_abs_interface_flow:.6e} exceeds --flow-tol {args.flow_tol:.6e}; "
            "refusing to save split"
        )
    if abs(final.region_power_sum) > args.region_power_tol:
        raise RuntimeError(
            f"Final region power sum {final.region_power_sum:.6e} exceeds --region-power-tol; refusing to save split"
        )

    nodes_final = nodes.copy()
    nodes_final["power"] = solver.power.copy()
    nodes_final["theta"] = full_state[: solver.n_nodes]

    final_flow_table = zero_flow_report(solver, full_state, cut_line_indices, nodes_final, lines)
    control_summary = (
        pd.DataFrame(redispatch_rows)
        .groupby(["node_id", "name", "country"], as_index=False)
        .agg(
            total_requested_delta_power=("requested_delta_power", "sum"),
            total_delta_power=("delta_power", "sum"),
            was_generator_floor_clamped=("generator_floor_clamped", "any"),
            final_power=("power_after", "last"),
        )
        if redispatch_rows
        else pd.DataFrame(
            columns=[
                "node_id",
                "name",
                "country",
                "total_requested_delta_power",
                "total_delta_power",
                "was_generator_floor_clamped",
                "final_power",
            ]
        )
    )

    summary = {
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "project_dir": str(PROJECT_DIR),
        "nodes_csv": str(args.nodes_csv),
        "lines_csv": str(args.lines_csv),
        "region_countries": sorted(region_countries),
        "cut_line_indices": cut_line_indices.tolist(),
        "control_mode": args.control_mode,
        "control_node_ids": control_nodes.tolist(),
        "generators_only": bool(args.generators_only),
        "clamp_generators_at_zero": bool(args.clamp_generators_at_zero),
        "enforce_total_balance": not args.no_enforce_total_balance,
        "enforce_region_balance": not args.no_enforce_region_balance,
        "alpha": float(args.alpha),
        "ridge": float(args.ridge),
        "flow_tol": float(args.flow_tol),
        "region_power_tol": float(args.region_power_tol),
        "final_snapshot": asdict(final),
        "snapshots": [asdict(item) for item in snapshots],
    }

    diagnostics = {
        **summary,
        "tables": {
            "interface_flows_final.csv": final_flow_table,
            "redispatch_by_iteration.csv": pd.DataFrame(redispatch_rows),
            "redispatch_summary.csv": control_summary,
            "iteration_summary.csv": pd.DataFrame([asdict(item) for item in snapshots]),
        },
    }
    save_outputs(args.output_dir, nodes_final, lines, cut_line_indices, region_countries, diagnostics)

    if verbose:
        print(f"[INFO] Saved split outputs under {args.output_dir}")
        print("[INFO] Final snapshot:")
        print(json.dumps(asdict(final), indent=2))


if __name__ == "__main__":
    main()
