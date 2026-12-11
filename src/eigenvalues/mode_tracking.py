"""Mode and branch identification for bifurcation sweeps.

Three questions get conflated when a fixed point is followed to a saddle-node,
and they need different tools:

1. *Which eigenvalue branch reaches zero?*  Followed on the Jacobian J.
2. *What does the critical eigenvector look like?*  A property of L(theta*).
3. *Which base-state mode is it?*  Only well posed in an orthogonal basis.

J is **not normal** for PanTaGruEl, so its right eigenvectors are far from
orthogonal and (1) cannot be answered by right-eigenvector overlap alone --
:func:`non_normality_index` measures how bad it is, and on the stored EU runs
it returns 0.68. Use :func:`laplacian_mode_scan` for anything about mode
identity: L(theta*) is symmetric, so its eigenvectors are orthogonal and its
ordering is unambiguous.

See ``docs/mode_tracking.md`` for which method to use when, and for the
evidence behind these warnings.
"""
import os
import sys
while not os.getcwd().endswith('PowerGridNewtonSolver'):
    os.chdir('..')
sys.path.append(os.getcwd())

import re
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse.linalg as spla
from scipy.optimize import linear_sum_assignment

from src.eigenvalues.loading_margin import effective_laplacian

_VALUE = re.compile(r'([0-9]+(?:\.[0-9]+)?)$')


def continuation_value(path):
    """Continuation parameter encoded in a stored file name."""
    match = _VALUE.search(Path(path).stem)
    if match is None:
        raise ValueError(f'no continuation value in {Path(path).name}')
    return float(match.group(1))


def run_files(run_dir, kind='eigenvalues', phases=('locator', 'plotgrid', 'bisection'),
              converged_only=True, stride=1):
    """Stored files of a bifurcation run as one continuation path.

    The sweep is spread over three phases and the bisection phase is a
    *bracketing* sequence, not a monotone path -- sorting by the continuation
    parameter and de-duplicating stitches them into something trackable.

    Args:
        run_dir: ``results/bifurcation/<type>/<experiment>``
        kind: ``'eigenvalues'`` or ``'states'``
        phases: which phases to include
        converged_only: drop states the solver did not converge to. **Keep this
            on.** Samples past the fold are stored with ``converged = False``
            and arbitrarily large residuals; their spectra are meaningless and
            have previously been mistaken for post-bifurcation eigenvalues.
        stride: keep every ``stride``-th file

    Returns:
        list of paths, ascending in the continuation parameter, de-duplicated
    """
    prefix = 'eigenvalues' if kind == 'eigenvalues' else 'state'
    found = []
    for phase in phases:
        found += glob(str(Path(run_dir) / kind / f'{prefix}_{phase}_*.npz'))

    keep, seen = [], set()
    for path in sorted(found, key=continuation_value):
        value = round(continuation_value(path), 12)
        if value in seen:
            continue
        if converged_only and not bool(np.load(path, allow_pickle=True)['converged']):
            continue
        seen.add(value)
        keep.append(Path(path))
    return keep[::stride]


def load_eigenpairs(path, null_tol=1e-6):
    """Eigenvalues and column-normalised eigenvectors, trivial null modes dropped.

    The global phase shift gives J a zero eigenvalue; it is not a mode and it
    wrecks any ``argmax(Re)`` selection, so it is removed here.
    """
    data = np.load(path, allow_pickle=True)
    eigvals = data['eigvals']
    eigvecs = data['eigvecs'] / np.linalg.norm(data['eigvecs'], axis=0, keepdims=True)
    live = np.abs(eigvals) > null_tol
    return eigvals[live], eigvecs[:, live]


def non_normality_index(eigvecs, eigvals=None, k=12):
    """Largest off-diagonal ``|<v_a, v_b>|`` among the k slowest modes.

    Zero for a normal operator. Anything appreciable means right-eigenvector
    overlap cannot separate branches: a tracker can score ~1.0 per step and
    still be following the wrong one. On PanTaGruEl this returns ~0.68.
    """
    if eigvals is not None:
        order = np.argsort(np.abs(eigvals.imag))[:k]
        eigvecs = eigvecs[:, order]
    else:
        eigvecs = eigvecs[:, :k]
    gram = np.abs(eigvecs.conj().T @ eigvecs)
    np.fill_diagonal(gram, 0.0)
    return float(gram.max())


def track_jacobian_branches(files, k_branches=6, seed='slowest', null_tol=1e-6):
    """Follow Jacobian branches by right-eigenvector overlap.

    **Only trustworthy when** :func:`non_normality_index` is small. It is not
    on PanTaGruEl; use this to locate the Belyakov-Devaney transition and the
    saddle-node, not to claim which base mode went critical.

    Args:
        files: eigen files from :func:`run_files`
        k_branches: how many branches to follow
        seed: ``'slowest'`` seeds on the smallest ``|Im|`` among *oscillatory*
            modes (never the real ones, whose ``|Im|`` is numerical noise and
            whose ordering is therefore arbitrary), ``'least_damped'`` seeds on
            the largest ``Re``.
        null_tol: modes with ``|lambda|`` below this are treated as the null pair

    Returns:
        (trajectory, values, worst_overlap) -- ``trajectory`` is
        ``(n_files, k_branches)`` complex, ``worst_overlap`` is the per-step
        minimum assignment score. Values well below 1 mean the tracking broke.
    """
    eigvals, eigvecs = load_eigenpairs(files[0], null_tol)
    if seed == 'slowest':
        oscillatory = np.flatnonzero(np.abs(eigvals.imag) > 1e-6)
        picks = oscillatory[np.argsort(np.abs(eigvals[oscillatory].imag))][:k_branches]
    elif seed == 'least_damped':
        picks = np.argsort(-eigvals.real)[:k_branches]
    else:
        raise ValueError(f"seed must be 'slowest' or 'least_damped', got {seed!r}")

    previous = eigvecs[:, picks]
    trajectory = [eigvals[picks]]
    values = [continuation_value(files[0])]
    worst = []
    for path in files[1:]:
        eigvals, eigvecs = load_eigenpairs(path, null_tol)
        overlap = np.abs(previous.conj().T @ eigvecs)
        rows, cols = linear_sum_assignment(-overlap)
        order = np.empty(k_branches, dtype=int)
        order[rows] = cols
        worst.append(float(overlap[np.arange(k_branches), order].min()))
        previous = eigvecs[:, order]
        trajectory.append(eigvals[order])
        values.append(continuation_value(path))
    return np.array(trajectory), np.array(values), np.array(worst)


def biorthogonal_expansion(base_eigvecs, vector):
    """Expand a mode in a non-orthogonal base-mode basis, properly.

    Raw overlaps ``|<v_a, x>|`` double-count when the basis is not orthogonal.
    The least-squares coefficients are the biorthogonal (dual-basis) ones, so
    they answer "how much of base mode a is in x" rather than "how similar do
    they look".

    Returns:
        (coefficients, relative_residual). A large residual means the mode is
        not in the span of the stored base modes at all -- i.e. it has no
        parent among them, which is the case at the EU saddle-nodes.
    """
    coefficients, *_ = np.linalg.lstsq(base_eigvecs, vector, rcond=None)
    residual = np.linalg.norm(vector - base_eigvecs @ coefficients)
    return coefficients, float(residual / np.linalg.norm(vector))


def laplacian_modes(theta, edges_i, edges_j, bij, k=8, sigma=-1e-4):
    """Softest non-trivial eigenpairs of L(theta*), constant null mode dropped.

    Entry ``j`` is ``(mu_{j+2}, u_{j+2})``, so entry 0 is the Fiedler pair.
    L is symmetric, so these eigenvectors are orthogonal and the ordering is
    unambiguous -- this is the basis every mode-identity claim should use.
    """
    laplacian, weights = effective_laplacian(theta, edges_i, edges_j, bij)
    if k + 1 >= laplacian.shape[0]:
        mu, V = np.linalg.eigh(laplacian.toarray())
    else:
        mu, V = spla.eigsh(laplacian, k=k + 1, sigma=sigma, which='LM')
        order = np.argsort(mu)
        mu, V = mu[order], V[:, order]
    return mu[1:k + 1], V[:, 1:k + 1], weights


def laplacian_mode_scan(state_files, nodes, lines, k=6, sigma=-1e-4):
    """Recommended diagnostic: follow L(theta*) along a stored sweep.

    Reports, per sample, the quantities that actually identify the failure:
    ``lambda2``; the overlap of the current Fiedler vector with the
    *base-state* one; which base mode the current Fiedler vector best matches;
    the most negative effective stiffness ``b_ij cos(dtheta_ij)`` and how many
    lines have gone negative; and the largest line angle.

    A line past pi/2 does **not** make L indefinite -- L is a sum of rank-one
    edge terms and the rest of the mesh keeps it positive semidefinite -- but
    it does create a locally soft direction, and that is what descends into the
    lambda2 slot while the base-state inter-area mode is merely renumbered.
    """
    edges_i, edges_j = lines.nodei.values, lines.nodej.values
    bij = lines.bij.values
    n_nodes = len(nodes)

    base_modes = None
    rows = []
    for path in state_files:
        theta = np.load(path, allow_pickle=True)['x_full'][:n_nodes]
        mu, V, weights = laplacian_modes(theta, edges_i, edges_j, bij, k, sigma)
        if base_modes is None:
            base_modes = V.copy()
        overlaps = np.abs(base_modes.T @ V[:, 0])
        dtheta = np.abs(theta[edges_i] - theta[edges_j])
        rows.append({
            'parameter': continuation_value(path),
            'lambda2': mu[0],
            'overlap_with_base_u2': overlaps[0],
            'best_base_mode': int(np.argmax(overlaps)) + 2,
            'best_overlap': overlaps.max(),
            'min_weight': weights.min(),
            'n_negative_lines': int((weights < 0).sum()),
            'max_abs_dtheta': dtheta.max(),
            'critical_line': int(np.argmax(dtheta)),
        })
    return pd.DataFrame(rows).sort_values('parameter', ignore_index=True)
