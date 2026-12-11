import os
import sys
while not os.getcwd().endswith('PowerGridNewtonSolver'):
    os.chdir('..')
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.utils.data_preprocessor import list_files


def effective_laplacian(theta, edges_i, edges_j, bij):
    """
    Weighted Laplacian at a fixed point, L_ij = -b_ij cos(theta_i - theta_j).

    Args:
        theta: nodal angles at the fixed point
        edges_i, edges_j: line endpoint indices
        bij: line susceptances (already scaled, if the run scales them)

    Returns:
        (L, weights) with L sparse CSC and weights the per-line b_ij cos(dtheta)
    """
    weights = bij * np.cos(theta[edges_i] - theta[edges_j])
    n = len(theta)
    A = sp.coo_matrix(
        (np.r_[weights, weights], (np.r_[edges_i, edges_j], np.r_[edges_j, edges_i])),
        shape=(n, n),
    ).tocsr()
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc(), weights


def _radian_label(value, _):
    """Tick label as a multiple of pi/4, e.g. 0, $\\pi/4$, $\\pi/2$."""
    quarters = value / (np.pi / 4)
    n = int(round(quarters))
    if abs(quarters - n) > 1e-6:
        return f'{value:.2f}'
    if n == 0:
        return '0'
    sign = '-' if n < 0 else ''
    n = abs(n)
    denominator = 4 // np.gcd(n, 4)
    numerator = n // np.gcd(n, 4)
    head = '' if numerator == 1 else str(numerator)
    if denominator == 1:
        return rf'${sign}{head}\pi$'
    return rf'${sign}{head}\pi/{denominator}$'


def radian_yaxis(ax, step=np.pi / 4):
    """Label a radian y-axis in multiples of pi/4 instead of decimals."""
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(_radian_label))


def loading_margin_scan(save_path_states, nodes, lines,
                        pattern='state*', stride=1, sigma=-1e-4,
                        converged_only=True):
    """
    Scan a stored continuation sweep and return the two quantities that explain
    the saddle-node: the Fiedler value of L(theta*) and the largest line angle.

    The fixed point is lost when some line reaches |dtheta| = pi/2, its
    effective weight b_ij cos(dtheta) changes sign, and lambda2 -> 0 along the
    Fiedler direction. This returns both curves so that can be shown rather
    than asserted.

    Args:
        save_path_states: directory of stored ``state*.npz`` files
        nodes, lines: the network the sweep was run on
        pattern: glob for the state files
        stride: keep every ``stride``-th state (the full sweep is ~1 min)
        sigma: shift-invert target for the smallest Laplacian eigenvalues
        converged_only: drop states the solver did not converge to

    Notes:
        The continuation parameter is read from the npz itself: ``bij_scale``
        for line-capacity runs, otherwise ``delta_power`` / ``scale`` /
        ``continuation_value``. Line-capacity runs also store their scaled
        ``bij``, which is used in preference to ``lines.bij``.

        Past the bifurcation L is no longer positive semidefinite, so
        ``lambda_min`` is returned alongside ``lambda2``: if ``lambda_min``
        departs from zero the neutral mode has been displaced and ``lambda2``
        is no longer an algebraic connectivity.

    Returns:
        DataFrame with parameter, lambda_min, lambda2, max_abs_dtheta,
        critical_line (row index into ``lines``), converged
    """
    state_files = sorted(
        list_files(dir=save_path_states, pattern=pattern),
        key=lambda f: float(f.stem.split('_')[-1].lstrip('abcdefghijklmnopqrstuvwxyz')),
    )[::stride]

    edges_i = lines.nodei.values
    edges_j = lines.nodej.values
    n_nodes = len(nodes)

    rows = []
    for state_file in state_files:
        data = np.load(state_file, allow_pickle=True)
        keys = set(data.keys())
        converged = bool(data['converged']) if 'converged' in keys else True
        if converged_only and not converged:
            continue

        for name in ('bij_scale', 'delta_power', 'scale', 'continuation_value'):
            if name in keys:
                parameter = float(data[name])
                break
        else:
            raise KeyError(f"no continuation parameter in {state_file.name}")

        bij = data['bij'] if 'bij' in keys else lines.bij.values
        theta = data['x_full'][:n_nodes]
        L, weights = effective_laplacian(theta, edges_i, edges_j, bij)
        eigvals = np.sort(spla.eigsh(L, k=3, sigma=sigma, which='LM',
                                     return_eigenvectors=False))
        dtheta = np.abs(theta[edges_i] - theta[edges_j])

        rows.append({
            'parameter': parameter,
            'lambda_min': eigvals[0],
            'lambda2': eigvals[1],
            'max_abs_dtheta': dtheta.max(),
            'critical_line': int(np.argmax(dtheta)),
            'converged': converged,
        })

    return pd.DataFrame(rows).sort_values('parameter', ignore_index=True)


def plot_loading_margin(df, param_label=r'$\Delta P$ [MW]', x='parameter',
                        param_c=None, title=None, savepath=None):
    """
    Two stacked panels: lambda2 -> 0 and max|dtheta| -> pi/2 at the same point.

    Args:
        df: output of :func:`loading_margin_scan`
        param_label: x-axis label in the ``'parameter'`` framing
        x: ``'parameter'`` for the raw sweep, or ``'distance'`` to plot against
            ``param_c - parameter`` on a reversed log axis, matching the
            bifurcation diagrams
        param_c: critical parameter for the ``'distance'`` framing; defaults to
            the last scanned value
        title: figure title
        savepath: if given, the figure is written here at dpi=300
    """
    if x == 'distance':
        if param_c is None:
            param_c = df.parameter.max()
        xs = param_c - df.parameter.values
        keep = xs > 0
        xs, plot_df = xs[keep], df[keep]
        xlabel = r'$\Delta P^* - \Delta P$'
    else:
        xs, plot_df = df.parameter.values, df
        xlabel = param_label

    fig, axs = plt.subplots(2, 1, figsize=(7, 8), dpi=96, sharex=True)

    axs[0].plot(xs, plot_df.lambda2, 'o-', ms=3, color='C0')
    axs[0].axhline(0.0, color='k', lw=0.8, ls='--')
    axs[0].set_ylabel(r'$\lambda_2\left(L(\theta^*)\right)$')
    if (plot_df.lambda2 > 0).all():
        axs[0].set_yscale('log')

    axs[1].plot(xs, plot_df.max_abs_dtheta, 'o-', ms=3, color='C1')
    axs[1].axhline(np.pi / 2, color='k', lw=0.8, ls='--')
    axs[1].set_ylabel(r'$\max_{ij}|\Delta\theta_{ij}|$ [rad]')
    radian_yaxis(axs[1])
    axs[1].set_xlabel(xlabel)

    if x == 'distance':
        for ax in axs:
            ax.set_xscale('log')
        axs[1].invert_xaxis()

    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
    plt.show()
    return fig, axs
