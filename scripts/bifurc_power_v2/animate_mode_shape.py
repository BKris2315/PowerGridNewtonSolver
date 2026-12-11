import os
import sys
while not os.getcwd().endswith('PowerGridNewtonSolver'):
    os.chdir('..')
sys.path.append(os.getcwd())

import time 
from datetime import datetime
import fnmatch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
random_seed = 42
plt.style.use("src/xmgr.mplstyle")
from matplotlib.colors import LinearSegmentedColormap

from src.eigenvalues.jacobian import *
from src.eigenvalues.stability_analysis_refactored import *
from src.eigenvalues.plot_helper import *
from src.newton_sparse.grid_newton_solver import GridNewtonSolver

def list_files(dir: str = './', 
               pattern: str = "*",
               exclude_pattern: str = None,
               on_date: str = None,
               before_date: str = None,
               after_date: str = None,
               mod_time_min: float = 100,
               mod_time_max: float = None) -> List[Path]:
    """List files with optional date/hour/minute filtering."""
    
    print(f"Listing files in {dir} pattern='{pattern}', exclude='{exclude_pattern}', "
          f"mod_time_min={mod_time_min}, mod_time_max={mod_time_max}, on_date={on_date}")

    target_dt = None
    precision = None  # 'day', 'hour', 'minute'

    # Parse flexible on_date
    if on_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                target_dt = datetime.strptime(on_date, fmt)
                precision = p
                break
            except ValueError:
                continue
        if target_dt is None:
            raise ValueError("on_date must be 'YYYY-MM-DD', 'YYYY-MM-DD HH', or 'YYYY-MM-DD HH:MM'")

    if before_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                before_dt = datetime.strptime(before_date, fmt)
                precision = p
                break
            except ValueError:
                continue

    if after_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                after_dt = datetime.strptime(after_date, fmt)
                precision = p
                break
            except ValueError:
                continue


    def matches_date(file_mtime: float) -> bool:
        if not target_dt:
            return True

        file_dt = datetime.fromtimestamp(file_mtime)

        if precision == "day":
            return file_dt.date() == target_dt.date()

        elif precision == "hour":
            return (
                file_dt.year == target_dt.year and
                file_dt.month == target_dt.month and
                file_dt.day == target_dt.day and
                file_dt.hour == target_dt.hour
            )

        elif precision == "minute":
            return (
                file_dt.year == target_dt.year and
                file_dt.month == target_dt.month and
                file_dt.day == target_dt.day and
                file_dt.hour == target_dt.hour and
                file_dt.minute == target_dt.minute
            )

        return True

    files = []
    
    if before_date:
        cutoff_time = before_dt.timestamp()
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime < cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern)) and
                matches_date(mtime)
            ):
                files.append(f)
        return files
            
    if after_date:
        cutoff_time = after_dt.timestamp()
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime > cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern)) and
                matches_date(mtime)
            ):
                files.append(f)
        return files
    
    if on_date:
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                matches_date(mtime) and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)
        return files

    if mod_time_max is None:
        cutoff_time = time.time() - mod_time_min
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime < cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)
    else:
        cutoff_time_min = time.time() - mod_time_max
        cutoff_time_max = time.time() - mod_time_min
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                cutoff_time_min < mtime < cutoff_time_max and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)

    return files

if __name__ == "__main__":
    # nodes = pd.read_csv('states/pantagruel/splits/es_pt_zero_flow_v1/full_redispatched/nodes.csv')
    # lines = pd.read_csv('states/pantagruel/splits/es_pt_zero_flow_v1/full_redispatched/lines.csv')
    # root = '/project/home/c_hetbk/c_heterogp/Power/stability_analysis/results/bifurcation/power/'

    # experiment = 'eu_redisp_PTincr_BA_ME_RS_BG_GR_west_east_deltaP_v1'
    # fig_save_path = 'figures/bif_via_delta_power/eu'
    # save_path_eigs = os.path.join(root, experiment, 'eigenvalues/')
    # save_path_states = os.path.join(root, experiment, 'states/')
    
    root = '/project/home/c_hetbk/c_heterogp/Power/stability_analysis/results/bifurcation/power/'

    experiment = 'eu_wo_iberia_redisp_FRincr_BA_ME_RS_BG_GR_west_east_deltaP_v2'
    save_path_eigs = os.path.join(root, experiment, 'eigenvalues/')
    save_path_states = os.path.join(root, experiment, 'states/')
    fig_save_path = 'figures/bif_via_delta_power/wo_iberia'
    
    nodes = pd.read_csv('states/pantagruel/splits/es_pt_zero_flow_v1/eu_wo_iberia/nodes.csv')
    lines = pd.read_csv('states/pantagruel/splits/es_pt_zero_flow_v1/eu_wo_iberia/lines.csv')

    eigen_files = sorted(
        list_files(
            dir=save_path_eigs,
            pattern="eig*power*",
            # exclude_pattern="*loc*",
        ),
        key=lambda f: float(f.stem.split("power")[-1].split(".npz")[0]),
    )

    # 1. Define your two colors and a neutral midpoint (Hex, RGB, or Named)
    color_low = "#005f73"       # Deep Teal
    color_mid = "#000000"       # Light Gray neutral center
    color_high = "#ee9b00"      # Coral Orange/Yellow

    # 2. Create the colormap
    colors_list = [color_low, color_mid, color_high]
    my_diverging_cmap = LinearSegmentedColormap.from_list("CustomDiverging", colors_list)

    M = nodes['inertia'].values    
    gen_idx  = np.where(M > 0)[0]
    load_idx = np.where(M == 0)[0]

    anim = animate_mode_shape_evolution(
        eigen_files=eigen_files,
        mode_input_kind="eigvec",
        buses=nodes,
        lines=lines,
        gen_idx=gen_idx,
        load_idx=load_idx,
        mapping=None,
        mode_index=3,
        eig_part="theta",
        interval=150,
        mode_value_type="complex",
        cmap=my_diverging_cmap,
        savepath=f'{fig_save_path}/anim_mode_evolution_{experiment}_mode3_theta_dP0_to_dP177.270542800054017.gif',
    )