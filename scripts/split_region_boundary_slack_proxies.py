#!/usr/bin/env python3
"""Remove a region while retaining its interconnector endpoints as boundary proxies.

This creates a reduced-grid scenario for transfer/bifurcation studies without
redispatching the retained network.  For every line crossing from the removed
region to the retained grid, the endpoint in the removed region is kept.  All
other removed-region nodes and lines are deleted.  The kept endpoints are
promoted to generator-like external boundary buses and can therefore be used
as explicit increase/reduction nodes by the bifurcation scripts.

The baseline power of each boundary proxy is not copied from the original bus.
It is set to the power sent through its retained interconnector lines at the
source ``theta`` values::

    P_proxy = sum_j B_proxy,j sin(theta_proxy - theta_j)

Consequently, removing the region does not require a redispatch to reproduce
the source operating point on the retained buses.

Terminology
-----------
These are often called boundary slack buses in reduced network models.  The
current Newton solver, however, supports exactly one numerical fixed-angle
reference bus (the final node row).  The retained endpoints produced here are
therefore controllable generator-like boundary proxies, not additional
fixed-angle numerical slack buses.  This is intentional: power changes at a
true numerical slack bus would not provide the control parameter required by
the bifurcation experiment.
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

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

REQUIRED_NODE_COLUMNS = {
    "name",
    "theta",
    "power",
    "load_damping",
    "gen_damping",
    "inertia",
    "id",
    "country",
}
REQUIRED_LINE_COLUMNS = {"nodei", "nodej", "bij"}


@dataclass(frozen=True)
class SplitSummary:
    removed_countries: list[str]
    source_node_count: int
    source_line_count: int
    output_node_count: int
    output_line_count: int
    removed_node_count: int
    removed_line_count: int
    boundary_proxy_count: int
    interface_line_count: int
    generator_count: int
    source_power_sum: float
    output_power_sum: float
    max_abs_source_angle_residual: float


def read_tables(nodes_csv: Path, lines_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = pd.read_csv(nodes_csv)
    lines = pd.read_csv(lines_csv)
    missing_nodes = REQUIRED_NODE_COLUMNS - set(nodes.columns)
    missing_lines = REQUIRED_LINE_COLUMNS - set(lines.columns)
    if missing_nodes:
        raise ValueError(f"{nodes_csv} is missing columns: {sorted(missing_nodes)}")
    if missing_lines:
        raise ValueError(f"{lines_csv} is missing columns: {sorted(missing_lines)}")
    if nodes["id"].duplicated().any():
        raise ValueError("nodes.csv contains duplicate id values")

    node_ids = set(nodes["id"].astype(int))
    endpoint_ids = set(lines[["nodei", "nodej"]].to_numpy(dtype=np.int64).reshape(-1))
    missing_endpoints = endpoint_ids - node_ids
    if missing_endpoints:
        raise ValueError(f"Line endpoints are absent from nodes.csv: {sorted(missing_endpoints)[:10]}")
    return nodes, lines


def find_interface_lines(
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    removed_countries: set[str],
) -> pd.DataFrame:
    country_by_id = nodes.set_index("id")["country"].astype(str).str.upper()
    node_i_removed = lines["nodei"].map(country_by_id).isin(removed_countries)
    node_j_removed = lines["nodej"].map(country_by_id).isin(removed_countries)
    return lines.loc[node_i_removed ^ node_j_removed].copy()


def _representative_generator_value(
    nodes: pd.DataFrame,
    column: str,
    requested: float | None,
) -> float:
    if requested is not None:
        if requested <= 0.0:
            raise ValueError(f"--proxy-{column.replace('_', '-')} must be positive")
        return float(requested)
    values = nodes.loc[(nodes["inertia"] > 0.0) & (nodes["gen_damping"] > 0.0), column]
    values = values[values > 0.0]
    if values.empty:
        raise ValueError(f"Cannot infer proxy {column}: no positive generator values")
    return float(values.median())


def _proxy_power(
    proxy_id: int,
    interface_lines: pd.DataFrame,
    theta_by_id: pd.Series,
) -> float:
    connected = interface_lines.loc[
        (interface_lines["nodei"] == proxy_id) | (interface_lines["nodej"] == proxy_id)
    ]
    power = 0.0
    for line in connected.itertuples(index=False):
        neighbor = int(line.nodej) if int(line.nodei) == proxy_id else int(line.nodei)
        power += float(line.bij) * np.sin(float(theta_by_id.loc[proxy_id] - theta_by_id.loc[neighbor]))
    return float(power)


def source_angle_residual(nodes: pd.DataFrame, lines: pd.DataFrame) -> pd.Series:
    """Return P_i - sum_j B_ij sin(theta_i-theta_j) for every output bus."""
    theta = nodes.set_index("id")["theta"].astype(float)
    residual = nodes.set_index("id")["power"].astype(float).copy()
    for line in lines.itertuples(index=False):
        node_i = int(line.nodei)
        node_j = int(line.nodej)
        flow = float(line.bij) * np.sin(float(theta.loc[node_i] - theta.loc[node_j]))
        residual.loc[node_i] -= flow
        residual.loc[node_j] += flow
    return residual


def build_boundary_proxy_grid(
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    removed_countries: set[str],
    *,
    proxy_inertia: float | None = None,
    proxy_gen_damping: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, int], SplitSummary]:
    removed_countries = {country.upper() for country in removed_countries}
    if not removed_countries:
        raise ValueError("At least one removed country is required")

    countries = nodes["country"].astype(str).str.upper()
    missing_countries = removed_countries - set(countries)
    if missing_countries:
        raise ValueError(f"Countries are absent from nodes.csv: {sorted(missing_countries)}")

    interface = find_interface_lines(nodes, lines, removed_countries)
    if interface.empty:
        raise ValueError(f"No interface lines found for {sorted(removed_countries)}")

    removed_ids = set(nodes.loc[countries.isin(removed_countries), "id"].astype(int))
    interface_endpoints = set(interface[["nodei", "nodej"]].to_numpy(dtype=np.int64).reshape(-1))
    proxy_ids = sorted(removed_ids & interface_endpoints)
    retained_ids = set(nodes.loc[~countries.isin(removed_countries), "id"].astype(int))
    kept_ids = retained_ids | set(proxy_ids)

    internal_retained = lines["nodei"].isin(retained_ids) & lines["nodej"].isin(retained_ids)
    output_lines = pd.concat([lines.loc[internal_retained], interface], axis=0)
    output_lines = output_lines.loc[~output_lines.index.duplicated()].copy()

    output_nodes = nodes.loc[nodes["id"].isin(kept_ids)].copy()
    output_nodes["original_id"] = output_nodes["id"].astype(int)
    output_nodes["is_boundary_proxy"] = output_nodes["original_id"].isin(proxy_ids)
    output_nodes["boundary_role"] = np.where(
        output_nodes["is_boundary_proxy"], "external_boundary_generator", "retained"
    )

    inertia = _representative_generator_value(nodes, "inertia", proxy_inertia)
    gen_damping = _representative_generator_value(nodes, "gen_damping", proxy_gen_damping)
    theta_by_id = nodes.set_index("id")["theta"].astype(float)

    boundary_rows = []
    for proxy_id in proxy_ids:
        row_mask = output_nodes["original_id"] == proxy_id
        original = nodes.loc[nodes["id"] == proxy_id].iloc[0]
        baseline_power = _proxy_power(proxy_id, interface, theta_by_id)
        output_nodes.loc[row_mask, "power"] = baseline_power
        if float(original["inertia"]) <= 0.0:
            output_nodes.loc[row_mask, "inertia"] = inertia
        if float(original["gen_damping"]) <= 0.0:
            output_nodes.loc[row_mask, "gen_damping"] = gen_damping
        boundary_rows.append(
            {
                "original_id": proxy_id,
                "name": str(original["name"]),
                "country": str(original["country"]),
                "original_power": float(original["power"]),
                "boundary_power": baseline_power,
                "connector_count": int(
                    ((interface["nodei"] == proxy_id) | (interface["nodej"] == proxy_id)).sum()
                ),
            }
        )

    # The solver infers generators from one contiguous prefix.  Reorder all
    # generator-like rows first, while leaving a non-generator as final fixed
    # reference bus whenever one is available.
    is_generator = (output_nodes["inertia"] > 0.0) | (output_nodes["gen_damping"] > 0.0)
    generators = output_nodes.loc[is_generator].sort_values("original_id")
    loads = output_nodes.loc[~is_generator].sort_values("original_id")
    output_nodes = pd.concat([generators, loads], ignore_index=True)
    output_nodes["id"] = np.arange(len(output_nodes), dtype=np.int64)
    old_to_new = dict(zip(output_nodes["original_id"].astype(int), output_nodes["id"].astype(int)))

    output_lines["nodei"] = output_lines["nodei"].map(old_to_new).astype(int)
    output_lines["nodej"] = output_lines["nodej"].map(old_to_new).astype(int)
    output_lines = output_lines.reset_index(drop=True)

    boundary = pd.DataFrame(boundary_rows)
    boundary["id"] = boundary["original_id"].map(old_to_new).astype(int)
    boundary = boundary[
        ["id", "original_id", "name", "country", "original_power", "boundary_power", "connector_count"]
    ].sort_values("id").reset_index(drop=True)

    residual = source_angle_residual(output_nodes, output_lines)
    summary = SplitSummary(
        removed_countries=sorted(removed_countries),
        source_node_count=len(nodes),
        source_line_count=len(lines),
        output_node_count=len(output_nodes),
        output_line_count=len(output_lines),
        removed_node_count=len(nodes) - len(output_nodes),
        removed_line_count=len(lines) - len(output_lines),
        boundary_proxy_count=len(boundary),
        interface_line_count=len(interface),
        generator_count=len(generators),
        source_power_sum=float(nodes["power"].sum()),
        output_power_sum=float(output_nodes["power"].sum()),
        max_abs_source_angle_residual=float(residual.abs().max()),
    )
    return output_nodes, output_lines, boundary, old_to_new, summary


def save_outputs(
    output_dir: Path,
    nodes: pd.DataFrame,
    lines: pd.DataFrame,
    boundary: pd.DataFrame,
    old_to_new: dict[int, int],
    summary: SplitSummary,
) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(output_dir / "nodes.csv", index=False)
    lines.to_csv(output_dir / "lines.csv", index=False)
    boundary.to_csv(output_dir / "boundary_proxies.csv", index=False)
    np.savetxt(
        output_dir / "selected_nodes_boundary_proxies.dat",
        boundary["id"].to_numpy(dtype=int)[None, :],
        fmt="%d",
    )
    bifurcation_args = boundary_bifurcation_args(boundary)
    (output_dir / "bifurcation_increase_args.txt").write_text(bifurcation_args + "\n")
    with (output_dir / "id_mapping.pkl").open("wb") as handle:
        pickle.dump(old_to_new, handle)
    (output_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2) + "\n")


def boundary_bifurcation_args(boundary: pd.DataFrame) -> str:
    node_ids = " ".join(str(node_id) for node_id in boundary["id"].astype(int))
    return f"--increase-node-ids {node_ids} --use-delta-power"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nodes-csv", type=Path, default=PROJECT_DIR / "states/pantagruel/base_dispatch/nodes.csv")
    parser.add_argument("--lines-csv", type=Path, default=PROJECT_DIR / "states/pantagruel/base_dispatch/lines.csv")
    parser.add_argument("--removed-countries", nargs="+", default=["ES", "PT"])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "states/pantagruel/splits/es_pt_boundary_proxies_v1/eu_wo_iberia_boundary",
    )
    parser.add_argument(
        "--proxy-inertia",
        type=float,
        default=None,
        help="Inertia assigned to load-type boundary endpoints (default: median source generator inertia).",
    )
    parser.add_argument(
        "--proxy-gen-damping",
        type=float,
        default=None,
        help="Generator damping assigned to load-type endpoints (default: median source generator value).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the split without writing files.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    nodes, lines = read_tables(args.nodes_csv, args.lines_csv)
    result = build_boundary_proxy_grid(
        nodes,
        lines,
        set(args.removed_countries),
        proxy_inertia=args.proxy_inertia,
        proxy_gen_damping=args.proxy_gen_damping,
    )
    output_nodes, output_lines, boundary, old_to_new, summary = result

    print(json.dumps(asdict(summary), indent=2))
    print("\nBoundary proxy buses:")
    print(boundary.to_string(index=False))
    print(f"\nSuggested bifurcation arguments:\n{boundary_bifurcation_args(boundary)}")
    if not args.dry_run:
        save_outputs(args.output_dir, output_nodes, output_lines, boundary, old_to_new, summary)
        print(f"\nSaved boundary-proxy grid under {args.output_dir}")


if __name__ == "__main__":
    main()
