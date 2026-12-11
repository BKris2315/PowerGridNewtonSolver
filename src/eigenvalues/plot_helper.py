import os
import sys
while not os.getcwd().endswith('PowerGridNewtonSolver'):
    os.chdir('..')
sys.path.append(os.getcwd())

import folium
import numpy as np
import igraph as ig
import pandas as pd
import geopandas as gpd
from pathlib import Path
import contextily as ctx
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from shapely.geometry import LineString
from typing import Union, Dict, List, Tuple, Union
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

CARTO_KEY_VARS = ("CARTODB_API_KEY", "BASEMAP_API")


def carto_api_key(explicit: str | None = None) -> str | None:
    """Resolve the CartoDB key from the flag, then the environment, then ``.env``."""
    if explicit:
        return explicit
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    for name in CARTO_KEY_VARS:
        value = os.environ.get(name)
        if value:
            return value
    return None

BASEMAP_API = carto_api_key()

def select_least_damped_modes(eigvals: np.ndarray, k: int = 20, real_tol: float = 1e-6):
    """
    Select least damped *oscillatory* modes.
    """
    # Remove the zero eigenvalue
    eigvals = eigvals[np.abs(eigvals) > real_tol]

    # Keep only oscillatory modes
    eigvals = eigvals[np.abs(eigvals.imag) > real_tol]

    # Sort by damping (largest real part first)
    idx = np.argsort(eigvals.real)[::-1]

    return eigvals[idx[:k]]

def select_smallest_imag_modes(eigvals: np.ndarray, k: int = 20, imag_tol: float = 1e-7):
    """
    Select modes with smallest imaginary part (closest to real axis).
    """
    # Remove zero eigenvalues
    eigvals = eigvals[np.abs(eigvals) > imag_tol]

    # Sort by absolute value of imaginary part
    idx = np.argsort(np.abs(eigvals.imag))

    return eigvals[idx[:k]]

def plot_least_damped_eigs(eigvals: np.ndarray, 
                           k: int = 20, 
                           xlim: Tuple = (-0.25, .025), 
                           ylim: Tuple = (-200, 200),
                           inset1_xlim: Tuple = (-0.05, 0.05),
                           inset1_ylim: Tuple = (-2, 2),
                           inset1_position: List = [0.58, 0.58, 0.35, 0.35],
                           inset2_xlim: Tuple = (-0.2, 0.2),
                           inset2_ylim: Tuple = (-10, 10),
                           inset2_position: List = [0.12, 0.58, 0.35, 0.35],
                           n_low_imag: int = 20,
                           figsize: Tuple = (7, 7),
                           fontsize: int = 20,
                           tick_labelsize: int = 16,
                           inset_labelsize: int = 12,
                           savepath: Union[str, None] = None):
    """
    Plot least damped eigenvalues with two insets:
    1) Zoom around eigenvalue at (0,0)
    2) Zoom of eigenvalues with smallest imaginary part

    The three size arguments default to the values this function has always
    hardcoded; raise them when the figure is shrunk to a paper column.
    """

    # --- Least damped modes
    eigs_sel = select_least_damped_modes(eigvals, k=k)

    # --- Eigenvalue closest to (0,0)
    idx_zero = np.argmin(np.abs(eigvals))
    eig_zero = eigvals[idx_zero]

    # --- Eigenvalues with smallest |imaginary part|
    mask = eigvals.imag != 0
    eigvals_nonzero_imag = eigvals[mask]
    eigs_low_imag = select_smallest_imag_modes(eigvals_nonzero_imag, k=n_low_imag)
    
    fig, ax = plt.subplots(figsize=figsize, dpi=90)

    ax.axvline(0, color="k", linestyle="--", linewidth=1)
    ax.axhline(0, color="k", linestyle="--", linewidth=1)

    # --- Main scatter
    ax.scatter(eigvals.real, eigvals.imag,
               c="k", s=5, alpha=1)

    ax.scatter(eigs_sel.real, eigs_sel.imag,
               c="r", s=30, marker="o")
    
    ax.scatter(eigs_low_imag.real, eigs_low_imag.imag,
               c="green", s=30, marker="o")

    # --- Highlight zero eigenvalue
    ax.scatter(eig_zero.real, eig_zero.imag,
               s=200, marker="*", c="gold",
               edgecolor="k", linewidth=1.2, zorder=6)

    # --- Axes
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(r"Re$(\lambda)$", fontsize=fontsize)
    ax.set_ylabel(r"Im$(\lambda)$", fontsize=fontsize)
    ax.tick_params(axis='both', which='major', labelsize=tick_labelsize)

    # ============================================================
    # INSET 1: zoom around (0,0)
    # ============================================================
    axins1 = fig.add_axes(inset1_position)

    axins1.scatter(eigvals.real, eigvals.imag, c="k", s=5)
    axins1.scatter(eigs_sel.real, eigs_sel.imag,
                   c="r", s=30, marker="o")
    axins1.scatter(eig_zero.real, eig_zero.imag,
                   s=160, marker="D", c="gold",
                   edgecolor="k", linewidth=1.0)

    axins1.axhline(0, color="k", linestyle="--", linewidth=1)
    axins1.axvline(0, color="k", linestyle="--", linewidth=1)

    axins1.set_xlim(inset1_xlim)
    axins1.set_ylim(inset1_ylim)
    axins1.tick_params(axis='both', labelsize=inset_labelsize)

    mark_inset(ax, axins1, loc1=2, loc2=4,
               fc="none", ec="r", lw=1)

    # ============================================================
    # INSET 2: eigenvalues with smallest imaginary part
    # ============================================================
    axins2 = fig.add_axes(inset2_position)

    axins2.scatter(eigvals.real, eigvals.imag,
                   c="k", s=15)

    axins2.scatter(eigs_low_imag.real, eigs_low_imag.imag,
                   c="green", s=30, marker="o")

    axins2.axhline(0, color="k", linestyle="--", linewidth=1)

    axins2.set_xlim(inset2_xlim)
    axins2.set_ylim(inset2_ylim)
    axins2.tick_params(axis='both', labelsize=inset_labelsize)

    mark_inset(ax, axins2, loc1=1, loc2=3,
               fc="none", ec="green", lw=1)

    # --- Save
    if savepath:
        os.makedirs(os.path.dirname(savepath), exist_ok=True)
        plt.savefig(savepath,
                    dpi=300, bbox_inches="tight")

    plt.show()

def build_phase_mode_dict_from_mapping(
    eigvec: np.ndarray,
    gen_idx: np.ndarray,
    load_idx: np.ndarray,
    buses: pd.DataFrame,
    mapping: Union[np.ndarray, list, dict],
    take_phase: bool = True,
    part: str = "theta"
):
    """
    Build a bus-level mode dictionary using the full eigenvector.

    Parameters
    ----------
    eigvec : np.ndarray
        Full eigenvector (length = 2*nG + nL)
    gen_idx : array-like
        Generator indices in nodes df
    load_idx : array-like
        Load indices in nodes df
    mapping : array-like
        node index -> bus index
    buses : DataFrame
        Buses dataframe
    take_phase : bool
        If True, use phase (angle); else use real part
    part : str
        "theta" or "omega" (generator frequency)
    """

    nG = len(gen_idx)
    nL = len(load_idx)

    # split eigenvector
    theta_G = eigvec[:nG]
    theta_L = eigvec[nG:nG+nL]
    omega_G = eigvec[nG+nL:]

    # initialize
    mode_dict = {bus_id: 0.0 for bus_id in buses.index.values}

    # generators
    for k, node_idx in enumerate(gen_idx):
        if mapping is None:
            bus_idx = node_idx  # assume direct mapping
        else:
            bus_idx = mapping[node_idx]
        bus_id = buses.index[bus_idx]

        val = theta_G[k] if part == "theta" else omega_G[k]
        mode_dict[bus_id] = np.angle(val) if take_phase else np.real(val)

    # loads
    for k, node_idx in enumerate(load_idx):
        if mapping is None:
            bus_idx = node_idx  # assume direct mapping
        else:
            bus_idx = mapping[node_idx]
        bus_id = buses.index[bus_idx]

        val = theta_L[k]
        mode_dict[bus_id] = np.angle(val) if take_phase else np.real(val)

    return mode_dict

def build_bus_mode_vector(
    mode_input: Union[dict, np.ndarray, list, pd.Series],
    buses: pd.DataFrame,
    *,
    input_kind: str = "auto",
    gen_idx: Union[np.ndarray, list, None] = None,
    load_idx: Union[np.ndarray, list, None] = None,
    mapping: Union[np.ndarray, list, dict, None] = None,
    eig_part: str = "theta",
    value_type: str = "angle",
    fill_value: float = 0.0,
):
    """
    Convert different mode input formats to a bus-id keyed dict.

    Supported inputs
    ----------------
    input_kind="bus_values":
        mode_input is already bus-level, either:
        - dict: bus_id -> value
        - array/list/Series aligned with buses.index

    input_kind="eigvec":
        mode_input is a full eigenvector with layout:
            [theta_G, theta_L, omega_G]
        Requires gen_idx and load_idx.

    input_kind="auto":
        Infer from length:
        - len == len(buses): bus-level values
        - len == 2*nG + nL: full eigenvector
    """

    if isinstance(mode_input, dict):
        if input_kind not in ("auto", "bus_values"):
            raise ValueError("dict input is only valid for bus-level values.")
        return {
            bus_id: mode_input.get(bus_id, fill_value)
            for bus_id in buses.index
        }

    vals = np.asarray(mode_input)

    if vals.ndim != 1:
        raise ValueError("mode_input must be a 1D array, list, Series, or dict.")

    n_bus = len(buses)

    if gen_idx is not None:
        gen_idx = np.asarray(gen_idx)
    if load_idx is not None:
        load_idx = np.asarray(load_idx)

    if input_kind == "auto":
        if len(vals) == n_bus:
            input_kind = "bus_values"
        elif gen_idx is not None and load_idx is not None:
            nG = len(gen_idx)
            nL = len(load_idx)
            if len(vals) == 2 * nG + nL:
                input_kind = "eigvec"
            else:
                raise ValueError(
                    f"Could not infer mode input type. Got length {len(vals)}; "
                    f"expected len(buses)={n_bus} for bus-level values or "
                    f"2*nG+nL={2*nG+nL} for eigenvector."
                )
        else:
            raise ValueError(
                "Could not infer input_kind. Pass input_kind='bus_values' or "
                "provide gen_idx/load_idx for eigenvector inference."
            )

    if input_kind == "bus_values":
        if len(vals) != n_bus:
            raise ValueError(
                f"Bus-level mode array must have length len(buses)={n_bus}, "
                f"got {len(vals)}."
            )

        return {
            bus_id: vals[k]
            for k, bus_id in enumerate(buses.index)
        }

    if input_kind == "eigvec":
        if gen_idx is None or load_idx is None:
            raise ValueError(
                "input_kind='eigvec' requires gen_idx and load_idx."
            )

        nG = len(gen_idx)
        nL = len(load_idx)

        expected = 2 * nG + nL
        if len(vals) != expected:
            raise ValueError(
                f"Eigenvector length mismatch. Expected 2*nG+nL={expected}, "
                f"got {len(vals)}."
            )

        theta_G = vals[:nG]
        theta_L = vals[nG:nG + nL]
        omega_G = vals[nG + nL:]

        mode_dict = {bus_id: fill_value for bus_id in buses.index}

        def node_to_bus_id(node_idx):
            if mapping is None:
                bus_pos = node_idx
            else:
                bus_pos = mapping[node_idx]
            return buses.index[bus_pos]

        for k, node_idx in enumerate(gen_idx):
            bus_id = node_to_bus_id(node_idx)

            if eig_part == "theta":
                val = theta_G[k]
            elif eig_part == "omega":
                val = omega_G[k]
            else:
                raise ValueError("eig_part must be 'theta' or 'omega'.")

            mode_dict[bus_id] = val

        if eig_part == "theta":
            for k, node_idx in enumerate(load_idx):
                bus_id = node_to_bus_id(node_idx)
                mode_dict[bus_id] = theta_L[k]

        return mode_dict

    raise ValueError("input_kind must be one of: 'auto', 'bus_values', 'eigvec'.")

def _prepare_mode_shape_data(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    mode_vector: Union[dict, np.ndarray],
    norm: bool = False,
    mode_value_type: str = "angle",
):
    """
    Shared preprocessing for both Matplotlib and Folium versions.

    Parameters
    ----------
    buses : DataFrame
        Must contain columns ["lat", "lon"] and use bus/node IDs as index.

    lines : DataFrame
        Must contain columns ["nodei", "nodej"].

    mode_vector : dict or ndarray
        If dict: maps bus/node ID -> mode value.
        If ndarray: must be aligned with buses.index.

    norm : bool
        If True, normalizes node values to [-1, 1].
        Edge phase differences are always kept in radians.

    mode_value_type : {"angle", "complex", "auto"}
        "angle":
            Treat mode_vector values as real phase/angle values in radians.
            This is likely the correct choice for state["x_full"].

        "complex":
            Treat mode_vector values as complex eigenvector entries and use np.angle(z).

        "auto":
            Use complex phase only if values have non-negligible imaginary part.
            Otherwise treat values as real angles.
    """

    buses_plot = buses.copy()

    # ------------------------------------------------------------
    # 1. Extract mode values in the order of buses.index
    # ------------------------------------------------------------
    if isinstance(mode_vector, dict):
        raw_vals = buses_plot.index.map(mode_vector).to_numpy()

        raw_vals = np.array([
            v if v is not None and not pd.isna(v) else 0.0
            for v in raw_vals
        ])
    else:
        raw_vals = np.asarray(mode_vector)

        if len(raw_vals) != len(buses_plot):
            raise ValueError(
                "If mode_vector is an array, it must have the same length as buses."
            )

    raw_vals = np.asarray(raw_vals)

    # ------------------------------------------------------------
    # 2. Convert to phase values
    # ------------------------------------------------------------
    if mode_value_type == "angle":
        # Values are already real angles in radians.
        # Wrap them to [-pi, pi].
        mode_phase = np.angle(np.exp(1j * np.real(raw_vals)))

    elif mode_value_type == "complex":
        # Values are complex eigenvector entries.
        mode_phase = np.angle(raw_vals.astype(complex))

    elif mode_value_type == "auto":
        raw_complex = raw_vals.astype(complex)

        if np.max(np.abs(np.imag(raw_complex))) > 1e-12:
            mode_phase = np.angle(raw_complex)
        else:
            mode_phase = np.angle(np.exp(1j * np.real(raw_complex)))

    else:
        raise ValueError(
            "mode_value_type must be one of: 'angle', 'complex', or 'auto'."
        )

    buses_plot["mode_val"] = mode_phase

    # ------------------------------------------------------------
    # 3. Node color normalization
    # ------------------------------------------------------------
    vmax = np.max(np.abs(buses_plot["mode_val"].to_numpy()))
    print(f"Max bus phase/value: {vmax}")

    if norm and vmax > 0:
        buses_plot["mode_val"] = buses_plot["mode_val"] / vmax
        bus_vmin, bus_vmax = -1.0, 1.0
    else:
        bus_vmin, bus_vmax = -np.pi, np.pi

    # ------------------------------------------------------------
    # 4. Build edge data with wrapped phase differences
    # ------------------------------------------------------------
    bus_coords = {
        idx: (row["lat"], row["lon"])
        for idx, row in buses_plot.iterrows()
    }

    edge_rows = []

    for _, line in lines.iterrows():
        i = line["nodei"]
        j = line["nodej"]

        if i not in bus_coords or j not in bus_coords:
            continue

        lat_i, lon_i = bus_coords[i]
        lat_j, lon_j = bus_coords[j]

        theta_i = buses_plot.loc[i, "mode_val"]
        theta_j = buses_plot.loc[j, "mode_val"]

        # Wrapped phase difference in [-pi, pi]
        dtheta = np.angle(np.exp(1j * (theta_i - theta_j)))

        edge_rows.append({
            "nodei": i,
            "nodej": j,
            "lat_i": lat_i,
            "lon_i": lon_i,
            "lat_j": lat_j,
            "lon_j": lon_j,
            "edge_val": dtheta,
        })

    edges_plot = pd.DataFrame(edge_rows)

    if len(edges_plot) > 0:
        print(
            "Max edge phase difference:",
            np.max(np.abs(edges_plot["edge_val"].to_numpy()))
        )

    edge_vmin, edge_vmax = -np.pi, np.pi

    return buses_plot, edges_plot, bus_vmin, bus_vmax, edge_vmin, edge_vmax

def plot_mode_shape(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    mode_vector: Union[dict, np.ndarray],
    norm: bool = False,
    savepath: Union[str, None] = None,
    color_edges_by_angle: bool = True,
    figsize: Tuple = (18, 12),
    mode_value_type: str = "angle",
    mode_input_kind: str = "auto",
    gen_idx: Union[np.ndarray, list, None] = None,
    load_idx: Union[np.ndarray, list, None] = None,
    mapping: Union[np.ndarray, list, dict, None] = None,
    eig_part: str = "theta",
    highlight_large_phase_edges: bool = True,
    phase_threshold: float = np.pi / 2,
    highlight_color: str = "lime",
    cmap: str = "brg",
    edge_colorbar: bool = True,
    markersize: int = 45,
    mec: str = "black",
):
    """
    Static Matplotlib/GeoPandas version.

    Lines with |phase difference| >= phase_threshold are highlighted
    with highlight_color.

    ``edge_colorbar=False`` drops the edge colourbar while keeping the edges
    coloured by phase difference; the bus colourbar is unaffected.
    """

    mode_dict = build_bus_mode_vector(
        mode_vector,
        buses,
        input_kind=mode_input_kind,
        gen_idx=gen_idx,
        load_idx=load_idx,
        mapping=mapping,
        eig_part=eig_part,
    )

    buses_plot, edges_plot, bus_vmin, bus_vmax, edge_vmin, edge_vmax = (
        _prepare_mode_shape_data(
            buses=buses,
            lines=lines,
            mode_vector=mode_dict,
            norm=norm,
            mode_value_type=mode_value_type,
        )
    )

    buses_gdf = gpd.GeoDataFrame(
        buses_plot,
        geometry=gpd.points_from_xy(buses_plot["lon"], buses_plot["lat"]),
        crs="EPSG:4326",
    ).to_crs(epsg=3857)

    edge_geoms = []
    edge_vals = []

    for _, row in edges_plot.iterrows():
        edge_geoms.append(
            LineString([
                (row["lon_i"], row["lat_i"]),
                (row["lon_j"], row["lat_j"]),
            ])
        )
        edge_vals.append(row["edge_val"])

    edges_gdf = gpd.GeoDataFrame(
        {"edge_val": edge_vals},
        geometry=edge_geoms,
        crs="EPSG:4326",
    ).to_crs(epsg=3857)

    if len(edges_gdf) > 0:
        edges_gdf["large_phase_jump"] = (
            np.abs(edges_gdf["edge_val"]) >= phase_threshold
        )
    else:
        edges_gdf["large_phase_jump"] = []

    fig, ax = plt.subplots(figsize=figsize)

    # ------------------------------------------------------------
    # Plot regular edges first
    # ------------------------------------------------------------
    if color_edges_by_angle:
        regular_edges = edges_gdf

        if highlight_large_phase_edges:
            regular_edges = edges_gdf[~edges_gdf["large_phase_jump"]]

        if len(regular_edges) > 0:
            edge_legend_kwds = (
                {"label": r"Edge phase difference $\Delta\theta$ [rad]"}
                if edge_colorbar
                else None
            )
            regular_edges.plot(
                ax=ax,
                column="edge_val",
                cmap=cmap,
                linewidth=2.5,
                alpha=0.9,
                legend=edge_colorbar,
                legend_kwds=edge_legend_kwds,
                vmin=edge_vmin,
                vmax=edge_vmax,
                zorder=2,
            )
    else:
        edges_gdf.plot(
            ax=ax,
            color="#444444",
            linewidth=1.2,
            alpha=0.6,
            zorder=1,
        )

    # ------------------------------------------------------------
    # Highlight large phase-jump edges
    # ------------------------------------------------------------
    if highlight_large_phase_edges and len(edges_gdf) > 0:
        jump_edges = edges_gdf[edges_gdf["large_phase_jump"]]

        if len(jump_edges) > 0:
            jump_edges.plot(
                ax=ax,
                color=highlight_color,
                linewidth=5.0,
                alpha=1.0,
                zorder=4,
                label=rf"$|\Delta\theta| \geq {phase_threshold:.2f}$",
            )

    # ------------------------------------------------------------
    # Plot nodes
    # ------------------------------------------------------------
    buses_gdf.plot(
        ax=ax,
        column="mode_val",
        cmap=cmap,
        markersize=markersize,
        edgecolor=mec,
        linewidth=0.6,
        legend=True,
        legend_kwds={
            "label": (
                "Node mode phase [rad]"
                if not norm
                else "Normalized node mode value [-]"
            )
        },
        vmin=bus_vmin,
        vmax=bus_vmax,
        zorder=5,
    )

    ctx.add_basemap(
        ax,
        source=ctx.providers.CartoDB.Positron(apikey=BASEMAP_API),
        alpha=0.8,
    )

    ax.set_axis_off()

    if highlight_large_phase_edges:
        ax.legend()

    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()
    
def plot_mode_shape_folium(
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    mode_vector: Union[dict, np.ndarray],
    norm: bool = False,
    savepath: Union[str, None] = None,
    color_edges_by_angle: bool = True,
    zoom_start: int = 6,
    mode_value_type: str = "angle",
    mode_input_kind: str = "auto",
    gen_idx: Union[np.ndarray, list, None] = None,
    load_idx: Union[np.ndarray, list, None] = None,
    mapping: Union[np.ndarray, list, dict, None] = None,
    eig_part: str = "theta",
    highlight_large_phase_edges: bool = True,
    phase_threshold: float = np.pi / 2,
    highlight_color: str = "lime",
    cmap: str = "brg",
):
    """
    Interactive Folium version.

    Lines with |phase difference| >= phase_threshold are highlighted
    with highlight_color.
    """

    mode_dict = build_bus_mode_vector(
        mode_vector,
        buses,
        input_kind=mode_input_kind,
        gen_idx=gen_idx,
        load_idx=load_idx,
        mapping=mapping,
        eig_part=eig_part,
    )

    buses_plot, edges_plot, bus_vmin, bus_vmax, edge_vmin, edge_vmax = (
        _prepare_mode_shape_data(
            buses=buses,
            lines=lines,
            mode_vector=mode_dict,
            norm=norm,
            mode_value_type=mode_value_type,
        )
    )

    center = [
        buses_plot["lat"].mean(),
        buses_plot["lon"].mean(),
    ]

    fmap = folium.Map(
        location=center,
        zoom_start=zoom_start,
        tiles=ctx.providers.CartoDB.Positron(apikey=BASEMAP_API),
    )

    bus_cmap = cm.get_cmap(cmap)
    edge_cmap = cm.get_cmap(cmap)

    bus_norm = mcolors.Normalize(vmin=bus_vmin, vmax=bus_vmax)
    edge_norm = mcolors.Normalize(vmin=edge_vmin, vmax=edge_vmax)

    def to_hex(color):
        return mcolors.to_hex(color, keep_alpha=False)

    # ------------------------------------------------------------
    # Plot edges
    # ------------------------------------------------------------
    for _, row in edges_plot.iterrows():
        dtheta = row["edge_val"]
        is_large_jump = np.abs(dtheta) >= phase_threshold

        if highlight_large_phase_edges and is_large_jump:
            color = highlight_color
            weight = 7
            opacity = 1.0
            tooltip = (
                f"{row['nodei']} → {row['nodej']}<br>"
                f"Δθ = {dtheta:.4f}<br>"
                f"|Δθ| ≥ π/2"
            )

        elif color_edges_by_angle:
            color = to_hex(edge_cmap(edge_norm(dtheta)))
            weight = 3
            opacity = 0.85
            tooltip = (
                f"{row['nodei']} → {row['nodej']}<br>"
                f"Δθ = {dtheta:.4f}"
            )

        else:
            color = "#444444"
            weight = 2
            opacity = 0.75
            tooltip = f"{row['nodei']} → {row['nodej']}"

        folium.PolyLine(
            locations=[
                (row["lat_i"], row["lon_i"]),
                (row["lat_j"], row["lon_j"]),
            ],
            color=color,
            weight=weight,
            opacity=opacity,
            tooltip=tooltip,
        ).add_to(fmap)

    # ------------------------------------------------------------
    # Plot nodes
    # ------------------------------------------------------------
    for idx, row in buses_plot.iterrows():
        val = row["mode_val"]
        color = to_hex(bus_cmap(bus_norm(val)))

        folium.CircleMarker(
            location=(row["lat"], row["lon"]),
            radius=5,
            color="black",
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=f"Bus {idx}<br>θ = {val:.4f}",
        ).add_to(fmap)

    if savepath:
        fmap.save(savepath)

    return fmap

import os
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from typing import Tuple, List, Union
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
from mpl_toolkits.axes_grid1.inset_locator import mark_inset


def animate_spectra_evolution(
    eigen_files,
    k: int = 20,
    xlim: Tuple = (-0.25, 0.025),
    ylim: Tuple = (-200, 200),
    inset1_xlim: Tuple = (-0.05, 0.05),
    inset1_ylim: Tuple = (-2, 2),
    inset1_position: List = [0.58, 0.58, 0.35, 0.35],
    inset2_xlim: Tuple = (-0.2, 0.2),
    inset2_ylim: Tuple = (-10, 10),
    inset2_position: List = [0.12, 0.58, 0.35, 0.35],
    n_low_imag: int = 20,
    interval: int = 300,
    savepath: Union[str, None] = None,
    dpi: int = 120,
):
    """
    Animate the evolution of eigenvalue spectra over scale kappa.

    Parameters
    ----------
    eigen_files : list[Path]
        List of .npz files containing at least:
            data["eigvals"]
            data["scale"]

    k : int
        Number of least damped modes to highlight.

    n_low_imag : int
        Number of nonzero-imag eigenvalues with smallest |imag| to highlight.

    interval : int
        Delay between frames in milliseconds.

    savepath : str or None
        If provided, saves animation.
        Supported examples:
            "spectra_evolution.mp4"
            "spectra_evolution.gif"

    dpi : int
        Output dpi for saved animation.
    """

    # ------------------------------------------------------------
    # Load all data once, so animation does not repeatedly hit disk
    # ------------------------------------------------------------
    frames = []
    nr_prev_complex = 0
    nr_complex = 0
    for i, file in enumerate(eigen_files):
        data = np.load(file, allow_pickle=True)
        scale = float(data["scale"])
        eigvals = data["eigvals"]

        eigs_sel = select_least_damped_modes(eigvals, k=k)

        idx_zero = np.argmin(np.abs(eigvals))
        eig_zero = eigvals[idx_zero]

        mask = eigvals.imag != 0
        eigvals_nonzero_imag = eigvals[mask]
        
        nr_complex = (eigvals.imag!=0).sum()
        if len(eigvals_nonzero_imag) > 0:
            eigs_low_imag = select_smallest_imag_modes(
                eigvals_nonzero_imag,
                k=n_low_imag,
            )
        else:
            eigs_low_imag = np.array([], dtype=complex)

        nr_complex = np.sum(eigvals.imag != 0)
        nr_real = np.sum(eigvals.imag == 0)

        frames.append({
            "file": file,
            "scale": scale,
            "eigvals": eigvals,
            "eigs_sel": eigs_sel,
            "eig_zero": eig_zero,
            "eigs_low_imag": eigs_low_imag,
            "nr_complex": nr_complex,
            "nr_real": nr_real,
        })
        if i > 2 and nr_complex != nr_prev_complex:
            break
        nr_prev_complex = nr_complex

    if len(frames) == 0:
        raise ValueError("No eigenvalue files were provided.")

    # ------------------------------------------------------------
    # Figure layout
    # ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 7), dpi=dpi)

    axins1 = fig.add_axes(inset1_position)
    axins2 = fig.add_axes(inset2_position)

    def setup_axes():
        ax.clear()
        axins1.clear()
        axins2.clear()

        # Main axis
        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.axhline(0, color="k", linestyle="--", linewidth=1)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(r"Re$(\lambda)$", fontsize=20)
        ax.set_ylabel(r"Im$(\lambda)$", fontsize=20)
        ax.tick_params(axis="both", which="major", labelsize=16)

        # Inset 1
        axins1.axhline(0, color="k", linestyle="--", linewidth=1)
        axins1.axvline(0, color="k", linestyle="--", linewidth=1)
        axins1.set_xlim(inset1_xlim)
        axins1.set_ylim(inset1_ylim)
        axins1.tick_params(axis="both", labelsize=12)

        # Inset 2
        axins2.axhline(0, color="k", linestyle="--", linewidth=1)
        axins2.set_xlim(inset2_xlim)
        axins2.set_ylim(inset2_ylim)
        axins2.tick_params(axis="both", labelsize=12)

    def update(frame_idx):
        frame = frames[frame_idx]

        eigvals = frame["eigvals"]
        eigs_sel = frame["eigs_sel"]
        eig_zero = frame["eig_zero"]
        eigs_low_imag = frame["eigs_low_imag"]
        scale = frame["scale"]
        nr_complex = frame["nr_complex"]
        nr_real = frame["nr_real"]

        setup_axes()

        # --------------------------------------------------------
        # Main spectrum
        # --------------------------------------------------------
        ax.scatter(
            eigvals.real,
            eigvals.imag,
            c="k",
            s=5,
            alpha=1,
            label="all eigenvalues",
        )

        ax.scatter(
            eigs_sel.real,
            eigs_sel.imag,
            c="r",
            s=30,
            marker="o",
            label="least damped",
        )

        if len(eigs_low_imag) > 0:
            ax.scatter(
                eigs_low_imag.real,
                eigs_low_imag.imag,
                c="green",
                s=30,
                marker="o",
                label="smallest |Im|",
            )

        ax.scatter(
            eig_zero.real,
            eig_zero.imag,
            s=200,
            marker="*",
            c="gold",
            edgecolor="k",
            linewidth=1.2,
            zorder=6,
            label="closest to zero",
        )

        ax.set_title(
            rf"Spectrum evolution, $\kappa$ = {scale:.6g}"
            "\n"
            rf"complex: {nr_complex}, real: {nr_real}",
            fontsize=16,
        )

        ax.legend(loc="lower left", fontsize=10)

        # --------------------------------------------------------
        # Inset 1: zoom around selected region / zero mode
        # --------------------------------------------------------
        axins1.scatter(eigvals.real, eigvals.imag, c="k", s=5)

        axins1.scatter(
            eigs_sel.real,
            eigs_sel.imag,
            c="r",
            s=30,
            marker="o",
        )

        axins1.scatter(
            eig_zero.real,
            eig_zero.imag,
            s=160,
            marker="D",
            c="gold",
            edgecolor="k",
            linewidth=1.0,
        )

        axins1.set_title("least damped / zero", fontsize=10)

        # --------------------------------------------------------
        # Inset 2: small imaginary-part modes
        # --------------------------------------------------------
        axins2.scatter(eigvals.real, eigvals.imag, c="k", s=15)

        if len(eigs_low_imag) > 0:
            axins2.scatter(
                eigs_low_imag.real,
                eigs_low_imag.imag,
                c="green",
                s=30,
                marker="o",
            )

        axins2.set_title("smallest |Im|", fontsize=10)

        # Draw inset connectors after plotting
        try:
            mark_inset(ax, axins1, loc1=2, loc2=4, fc="none", ec="r", lw=1)
            mark_inset(ax, axins2, loc1=1, loc2=3, fc="none", ec="green", lw=1)
        except Exception:
            # Sometimes mark_inset can be annoying with manually positioned axes.
            # The animation is still valid without connectors.
            pass

        return []

    anim = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
        repeat=True,
    )

    # ------------------------------------------------------------
    # Save animation if requested
    # ------------------------------------------------------------
    if savepath is not None:
        savepath = str(savepath)
        os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)

        if savepath.lower().endswith(".gif"):
            writer = PillowWriter(fps=max(1, int(1000 / interval)))
            anim.save(savepath, writer=writer, dpi=dpi)

        elif savepath.lower().endswith(".mp4"):
            writer = FFMpegWriter(fps=max(1, int(1000 / interval)))
            anim.save(savepath, writer=writer, dpi=dpi)

        else:
            raise ValueError("savepath must end with .gif or .mp4")

    plt.show()

    return anim

def animate_mode_shape_evolution(
    eigen_files,
    buses: pd.DataFrame,
    lines: pd.DataFrame,
    mode_index: Union[int, None] = None,
    mode_selector: str = "least_damped",
    eigvals_key: str = "eigvals",
    eigvecs_key: str = "eigvecs",
    scale_key: str = "scale",
    norm: bool = False,
    color_edges_by_angle: bool = True,
    figsize: Tuple = (18, 12),
    mode_value_type: str = "complex",
    mode_input_kind: str = "eigvec",
    gen_idx: Union[np.ndarray, list, None] = None,
    load_idx: Union[np.ndarray, list, None] = None,
    mapping: Union[np.ndarray, list, dict, None] = None,
    eig_part: str = "theta",
    highlight_large_phase_edges: bool = True,
    phase_threshold: float = np.pi / 2,
    highlight_color: str = "lime",
    cmap: str = "brg",
    interval: int = 300,
    savepath: Union[str, None] = None,
    dpi: int = 120,
):
    """
    Animate the geographic mode shape evolution over scale kappa.

    Parameters
    ----------
    eigen_files : list[Path]
        List of .npz files containing at least:
            data[eigvals_key]
            data[eigvecs_key]
            data[scale_key]

    buses : pd.DataFrame
        Must contain columns ["lat", "lon"] and use bus/node IDs as index.

    lines : pd.DataFrame
        Must contain columns ["nodei", "nodej"].

    mode_index : int or None
        If provided, use this eigenmode index in every file.

    mode_selector : str
        Used only when mode_index is None.

        Options:
            "least_damped"
                Select eigenvalue with largest real part.
            "closest_zero"
                Select eigenvalue closest to zero.
            "smallest_abs_imag_nonzero"
                Select nonzero-imaginary eigenvalue with smallest |imag|.

    mode_value_type : {"angle", "complex", "auto"}
        Passed to _prepare_mode_shape_data.
        For eigenvectors, "complex" is usually appropriate.

    mode_input_kind : {"auto", "bus_values", "eigvec"}
        Passed to build_bus_mode_vector.
        For full eigenvectors with layout [theta_G, theta_L, omega_G],
        use "eigvec".

    eig_part : {"theta", "omega"}
        Which part of the eigenvector to plot.

    interval : int
        Delay between frames in milliseconds.

    savepath : str or None
        If provided, saves animation.
        Supported:
            "mode_shape_evolution.mp4"
            "mode_shape_evolution.gif"

    dpi : int
        Output dpi for saved animation.
    """

    from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from shapely.geometry import LineString

    def _select_mode_index(eigvals):
        eigvals = np.asarray(eigvals)

        if mode_index is not None:
            if mode_index < 0 or mode_index >= len(eigvals):
                raise IndexError(
                    f"mode_index={mode_index} is outside valid range "
                    f"[0, {len(eigvals) - 1}]"
                )
            return int(mode_index)

        if mode_selector == "least_damped":
            return int(np.argmax(eigvals.real))

        if mode_selector == "closest_zero":
            return int(np.argmin(np.abs(eigvals)))

        if mode_selector == "smallest_abs_imag_nonzero":
            mask = np.abs(eigvals.imag) > 0
            if not np.any(mask):
                raise ValueError(
                    "No eigenvalues with nonzero imaginary part found."
                )
            idx_nonzero = np.where(mask)[0]
            local_idx = np.argmin(np.abs(eigvals[idx_nonzero].imag))
            return int(idx_nonzero[local_idx])

        raise ValueError(
            "mode_selector must be one of: "
            "'least_damped', 'closest_zero', "
            "'smallest_abs_imag_nonzero'."
        )

    def _extract_eigvec(eigvecs, idx):
        """
        Supports either:
            eigvecs[:, idx]  (eigenvectors are columns)
        or
            eigvecs[idx, :]  (eigenvectors are rows)
        """
        eigvecs = np.asarray(eigvecs)

        if eigvecs.ndim != 2:
            raise ValueError("eigvecs must be a 2D array.")

        expected_len = None
        if gen_idx is not None and load_idx is not None:
            expected_len = 2 * len(gen_idx) + len(load_idx)
        elif mode_input_kind == "bus_values":
            expected_len = len(buses)

        if expected_len is not None:
            if eigvecs.shape[0] == expected_len:
                return eigvecs[:, idx]
            if eigvecs.shape[1] == expected_len:
                return eigvecs[idx, :]

        if idx < eigvecs.shape[1]:
            return eigvecs[:, idx]
        if idx < eigvecs.shape[0]:
            return eigvecs[idx, :]

        raise IndexError(
            f"Could not extract eigenvector index {idx} "
            f"from eigvecs with shape {eigvecs.shape}."
        )

    # ------------------------------------------------------------
    # Load all frames once
    # ------------------------------------------------------------
    frames = []

    for file in eigen_files:
        data = np.load(file, allow_pickle=True)

        eigvals = data[eigvals_key]
        eigvecs = data[eigvecs_key]
        scale = float(data[scale_key])

        idx = _select_mode_index(eigvals)
        eigval = eigvals[idx]
        eigvec = _extract_eigvec(eigvecs, idx)

        mode_dict = build_bus_mode_vector(
            eigvec,
            buses,
            input_kind=mode_input_kind,
            gen_idx=gen_idx,
            load_idx=load_idx,
            mapping=mapping,
            eig_part=eig_part,
        )

        frames.append({
            "file": file,
            "scale": scale,
            "eigval": eigval,
            "mode_idx": idx,
            "mode_dict": mode_dict,
        })

    if len(frames) == 0:
        raise ValueError("No eigenvalue files were provided.")

    # ------------------------------------------------------------
    # Figure layout with dedicated colorbar axes
    # ------------------------------------------------------------
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_axes([0.05, 0.06, 0.72, 0.88])

    bus_cax = fig.add_axes([0.81, 0.16, 0.025, 0.68])

    if color_edges_by_angle:
        edge_cax = fig.add_axes([0.87, 0.16, 0.025, 0.68])
    else:
        edge_cax = None

    # Fixed colorbar ranges
    bus_norm = Normalize(vmin=-1.0, vmax=1.0) if norm else Normalize(vmin=-np.pi, vmax=np.pi)
    edge_norm = Normalize(vmin=-np.pi, vmax=np.pi)

    bus_sm = ScalarMappable(norm=bus_norm, cmap=cmap)
    bus_sm.set_array([])

    bus_cbar = fig.colorbar(bus_sm, cax=bus_cax)
    bus_cbar.set_label(
        "Normalized node mode value [-]" if norm else "Node mode phase [rad]",
        fontsize=12,
    )

    if color_edges_by_angle:
        edge_sm = ScalarMappable(norm=edge_norm, cmap=cmap)
        edge_sm.set_array([])

        edge_cbar = fig.colorbar(edge_sm, cax=edge_cax)
        edge_cbar.set_label(
            r"Edge phase difference $\Delta\theta$ [rad]",
            fontsize=12,
        )

    def update(frame_idx):
        frame = frames[frame_idx]
        ax.clear()

        buses_plot, edges_plot, bus_vmin, bus_vmax, edge_vmin, edge_vmax = (
            _prepare_mode_shape_data(
                buses=buses,
                lines=lines,
                mode_vector=frame["mode_dict"],
                norm=norm,
                mode_value_type=mode_value_type,
            )
        )

        buses_gdf = gpd.GeoDataFrame(
            buses_plot,
            geometry=gpd.points_from_xy(
                buses_plot["lon"],
                buses_plot["lat"],
            ),
            crs="EPSG:4326",
        ).to_crs(epsg=3857)

        edge_geoms = []
        edge_vals = []

        for _, row in edges_plot.iterrows():
            edge_geoms.append(
                LineString([
                    (row["lon_i"], row["lat_i"]),
                    (row["lon_j"], row["lat_j"]),
                ])
            )
            edge_vals.append(row["edge_val"])

        edges_gdf = gpd.GeoDataFrame(
            {"edge_val": edge_vals},
            geometry=edge_geoms,
            crs="EPSG:4326",
        ).to_crs(epsg=3857)

        if len(edges_gdf) > 0:
            edges_gdf["large_phase_jump"] = (
                np.abs(edges_gdf["edge_val"]) >= phase_threshold
            )
        else:
            edges_gdf["large_phase_jump"] = []

        # --------------------------------------------------------
        # Plot regular edges
        # --------------------------------------------------------
        if len(edges_gdf) > 0:
            if color_edges_by_angle:
                regular_edges = edges_gdf

                if highlight_large_phase_edges:
                    regular_edges = edges_gdf[~edges_gdf["large_phase_jump"]]

                if len(regular_edges) > 0:
                    regular_edges.plot(
                        ax=ax,
                        column="edge_val",
                        cmap=cmap,
                        linewidth=2.5,
                        alpha=0.9,
                        legend=False,
                        vmin=edge_vmin,
                        vmax=edge_vmax,
                        zorder=2,
                    )
            else:
                edges_gdf.plot(
                    ax=ax,
                    color="#444444",
                    linewidth=1.2,
                    alpha=0.6,
                    zorder=1,
                )

        # --------------------------------------------------------
        # Highlight large phase-jump edges
        # --------------------------------------------------------
        if highlight_large_phase_edges and len(edges_gdf) > 0:
            jump_edges = edges_gdf[edges_gdf["large_phase_jump"]]

            if len(jump_edges) > 0:
                jump_edges.plot(
                    ax=ax,
                    color=highlight_color,
                    linewidth=5.0,
                    alpha=1.0,
                    zorder=4,
                    label=rf"$|\Delta\theta| \geq {phase_threshold:.2f}$",
                )

        # --------------------------------------------------------
        # Plot nodes
        # --------------------------------------------------------
        buses_gdf.plot(
            ax=ax,
            column="mode_val",
            cmap=cmap,
            markersize=45,
            edgecolor="black",
            linewidth=0.6,
            legend=False,
            vmin=bus_vmin,
            vmax=bus_vmax,
            zorder=5,
        )

        try:
            ctx.add_basemap(
                ax,
                source=ctx.providers.CartoDB.Positron(apikey=BASEMAP_API),
                alpha=0.8,
            )
        except Exception:
            pass

        eigval = frame["eigval"]

        ax.set_title(
            rf"Mode shape evolution, $\kappa$ = {frame['scale']:.6g}"
            "\n"
            rf"mode index = {frame['mode_idx']}, "
            rf"$\lambda$ = {eigval.real:.4g} {eigval.imag:+.4g}i",
            fontsize=16,
        )

        ax.set_axis_off()

        handles, labels = ax.get_legend_handles_labels()
        if len(handles) > 0:
            ax.legend(loc="lower left", fontsize=10)

        return []

    anim = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
        repeat=True,
    )

    # ------------------------------------------------------------
    # Save animation if requested
    # ------------------------------------------------------------
    if savepath is not None:
        savepath = str(savepath)
        os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)

        if savepath.lower().endswith(".gif"):
            writer = PillowWriter(fps=max(1, int(1000 / interval)))
            anim.save(savepath, writer=writer, dpi=dpi)

        elif savepath.lower().endswith(".mp4"):
            writer = FFMpegWriter(fps=max(1, int(1000 / interval)))
            anim.save(savepath, writer=writer, dpi=dpi)

        else:
            raise ValueError("savepath must end with .gif or .mp4")

    plt.show()
    return anim