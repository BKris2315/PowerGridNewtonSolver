import os
import sys
while not os.getcwd().endswith('PowerGridNewtonSolver'):
    os.chdir('..')
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse.linalg as spla
from scipy.sparse import coo_matrix, csr_matrix, bmat, diags, identity

def build_swing_jacobian(theta_star, edges, M, D):
    N = len(theta_star)
    i = edges[:, 0].astype(int)
    j = edges[:, 1].astype(int)
    b = edges[:, 2]

    # Laplacian
    delta = theta_star[j] - theta_star[i]
    cos_terms = b * np.cos(delta)
    L = np.zeros((N, N))
    np.add.at(L, (i, j), -cos_terms)
    np.add.at(L, (j, i), -cos_terms)
    np.add.at(L, (i, i), cos_terms)
    np.add.at(L, (j, j), cos_terms)

    # Guard against zero inertia
    eps = 1e-6
    M_safe = np.where(M > 0, M, eps)
    invM = np.zeros_like(M, dtype=float)
    np.divide(1, M, out=invM, where=M != 0)


    # Jacobian assembly
    J_top = np.hstack([np.zeros((N, N)), np.eye(N)])
    J_bottom_left = -(L * invM[:, None])      # row scaled
    J_bottom_right = -np.diag(D * invM)
    J_bottom = np.hstack([J_bottom_left, J_bottom_right])
    J = np.vstack([J_top, J_bottom])

    # Replace any NaN/inf with 0 to avoid crashes
    J[~np.isfinite(J)] = 0.0
    return J

def build_swing_jacobian_partitioned(theta_star: np.ndarray, 
                                     edges: pd.DataFrame, 
                                     nodes: pd.DataFrame):
    """
    State ordering:
    x = [theta_G, theta_L, omega_G]

    nodes df must contain:
      - inertia
      - load_damping
      - gen_damping
    """

    M = nodes['inertia'].values
    D = (nodes['load_damping'] + nodes['gen_damping']).values
    N = len(theta_star)

    # --- classify nodes ---
    gen_idx = np.where(M > 0)[0]
    load_idx = np.where(M == 0)[0]

    nG = len(gen_idx)
    nL = len(load_idx)

    # --- build Laplacian ---
    i = edges[:, 0].astype(int)
    j = edges[:, 1].astype(int)
    b = edges[:, 2]

    delta = theta_star[j] - theta_star[i]
    cos_terms = b * np.cos(delta)

    L = np.zeros((N, N))
    np.add.at(L, (i, j), -cos_terms)
    np.add.at(L, (j, i), -cos_terms)
    np.add.at(L, (i, i), cos_terms)
    np.add.at(L, (j, j), cos_terms)

    # --- partition Laplacian ---
    L_GG = L[np.ix_(gen_idx, gen_idx)]
    L_GL = L[np.ix_(gen_idx, load_idx)]
    L_LG = L[np.ix_(load_idx, gen_idx)]
    L_LL = L[np.ix_(load_idx, load_idx)]

    # --- parameters ---
    M_G = M[gen_idx]
    D_G = D[gen_idx]
    D_L = D[load_idx]

    # --- safety checks ---
    assert np.all(M_G > 0)
    assert np.all(D_L > 0)

    # --- inverses ---
    invM_G = 1.0 / M_G
    invD_L = 1.0 / D_L

    # --- Jacobian blocks ---
    # theta_G dot
    J11 = np.zeros((nG, nG))
    J12 = np.zeros((nG, nL))
    J13 = np.eye(nG)

    # theta_L dot (algebraic → reduced ODE)
    J21 = -invD_L[:, None] * L_LG
    J22 = -invD_L[:, None] * L_LL
    J23 = np.zeros((nL, nG))

    # omega_G dot
    J31 = -invM_G[:, None] * L_GG
    J32 = -invM_G[:, None] * L_GL
    J33 = -np.diag(invM_G * D_G)

    # --- assemble ---
    top = np.hstack([J11, J12, J13])
    mid = np.hstack([J21, J22, J23])
    bot = np.hstack([J31, J32, J33])

    J = np.vstack([top, mid, bot])

    return J

def build_sparse_partitioned_swing(theta_star, edges, nodes):

    M = nodes['inertia'].values
    D = (nodes['load_damping'] + nodes['gen_damping']).values
    N = len(theta_star)

    gen_idx = np.where(M > 0)[0]
    load_idx = np.where(M == 0)[0]

    nG = len(gen_idx)
    nL = len(load_idx)

    i = edges[:,0].astype(int)
    j = edges[:,1].astype(int)
    b = edges[:,2]

    delta = theta_star[j] - theta_star[i]
    cos_terms = b * np.cos(delta)

    # Build sparse Laplacian
    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([j, i, i, j])
    data = np.concatenate([
        -cos_terms,
        -cos_terms,
        cos_terms,
        cos_terms
    ])

    L = coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()

    # Extract blocks
    L_GG = L[gen_idx][:, gen_idx]
    L_GL = L[gen_idx][:, load_idx]
    L_LG = L[load_idx][:, gen_idx]
    L_LL = L[load_idx][:, load_idx]

    M_G = M[gen_idx]
    D_G = D[gen_idx]
    D_L = D[load_idx]

    invM_G = 1.0 / M_G
    invD_L = 1.0 / D_L

    from scipy.sparse import diags, hstack, vstack, identity

    # Blocks
    J11 = csr_matrix((nG, nG))
    J12 = csr_matrix((nG, nL))
    J13 = identity(nG)

    J21 = -diags(invD_L) @ L_LG
    J22 = -diags(invD_L) @ L_LL
    J23 = csr_matrix((nL, nG))

    J31 = -diags(invM_G) @ L_GG
    J32 = -diags(invM_G) @ L_GL
    J33 = -diags(invM_G * D_G)

    top = hstack([J11, J12, J13])
    mid = hstack([J21, J22, J23])
    bot = hstack([J31, J32, J33])

    J = vstack([top, mid, bot]).tocsr()

    return J

def swing_stability_analysis_sparse_partitioned(theta_star: np.ndarray,
                                 nodes: pd.DataFrame,
                                 edges: np.ndarray,
                                 k: int = 100,
                                 sigma: float = 1e-8,
                                 tol: float = 0,
                                 maxiter: int = 50000,
                                 ):
    """
    High-precision eigenvalue computation using shift-invert ARPACK.

    Parameters
    ----------
    theta_star : ndarray (N,)
    edges      : ndarray (n_edges, 3)
    nodes      : DataFrame
    M          : ndarray (N,)
    D          : ndarray (N,)
    k          : number of eigenvalues (e.g., 200)
    sigma      : shift (0.0 targets stability boundary)
    tol        : ARPACK tolerance
    maxiter    : maximum Arnoldi iterations

    Returns
    -------
    eigvals : ndarray (k,)
    eigvecs : ndarray (2N, k)
    """

    # --- Build sparse Jacobian ---
    J = build_sparse_partitioned_swing(theta_star, edges, nodes)
    # J = csr_matrix(J)

    eigvals, eigvecs = spla.eigs(
        J,
        k=k,
        sigma=sigma,        # shift-invert handled internally
        tol=tol,
        maxiter=maxiter
    )

    return eigvals, eigvecs

def check_eigen_residuals(J: csr_matrix,
                          eigvals: np.ndarray,
                          eigvecs: np.ndarray):
    """
    Verify eigenpair residuals for precision diagnostics.
    """

    residuals = []
    for i in range(len(eigvals)):
        r = np.linalg.norm(J @ eigvecs[:, i] - eigvals[i] * eigvecs[:, i])
        residuals.append(r)

    return np.array(residuals)

def swing_stability_analysis(theta_star, edges, M, D):
    J = build_swing_jacobian(theta_star, edges, M, D)
    eigvals, eigvecs = np.linalg.eig(J)
    return eigvals, eigvecs

def swing_stability_analysis_partitioned(theta_star, edges, nodes):
    J = build_swing_jacobian_partitioned(theta_star, edges, nodes)
    eigvals, eigvecs = np.linalg.eig(J)
    return eigvals, eigvecs

def select_eigs(eigs, N, mode, return_indices=False, tol = 1e-8):
    """
    Function to display the first 'N' eigenvalues according to 'mode'

    Args:
        eigs: array of eigenvalues
        N: number of eigenvalues to select
        mode: selection mode (e.g., 'LM', 'SM', 'LR', 'SR', 'LI', 'SI', 'RealOnly', 'ImagOnly')
        return_indices: if True, also return the indices of the selected eigenvalues
        tol: tolerance for determining purely real or imaginary eigenvalues

    Notes:
        Modes:
            - LM: Largest magnitude
            - SM: Smallest magnitude
            - SMSI: Smallest magnitude, Smallest Nonzero Imaginary
            - LR: Largest real part
            - SR: Smallest real part
            - LI: Largest imaginary part
            - SI: Smallest imaginary part
            - ALI: Largest absolute imaginary part
            - ASI: Smallest absolute imaginary part
            - RealOnly: Only purely real eigenvalues
            - ImagOnly: Only purely imaginary eigenvalues
    """
    if mode == 'LM':
        key = np.abs(eigs)
        idx = np.argsort(-key)
    elif mode == 'SM':
        key = np.abs(eigs)
        idx = np.argsort(key)
    elif mode == 'SMSNI':
        mask = np.abs(np.imag(eigs)) > tol
        key = np.abs(eigs[mask])
        idx = np.argsort(key)
        idx = np.where(mask)[0][idx]  # map back to original indices
    elif mode == 'LR':
        key = np.real(eigs)
        idx = np.argsort(-key)
    elif mode == 'SR':
        key = np.real(eigs)
        idx = np.argsort(key)
    elif mode == 'LI':
        key = np.imag(eigs)
        idx = np.argsort(-key)
    elif mode == 'SI':
        key = np.imag(eigs)
        idx = np.argsort(key)
    elif mode == 'ALI':
        key = np.abs(np.imag(eigs))
        idx = np.argsort(-key)
    elif mode == 'ASI':
        key = np.abs(np.imag(eigs))
        idx = np.argsort(key)
    elif mode == 'RealOnly':
        mask = np.abs(np.imag(eigs)) <= tol
        idx = np.where(mask)[0]

        if len(idx) == 0:
            print("Warning: No purely real eigenvalues found.")
            if return_indices:
                return None, None
            return None

        # optional: sort them (e.g. by real part descending)
        idx = idx[np.argsort(-np.real(eigs[idx]))]

    elif mode == 'ImagOnly':
        mask = np.abs(np.real(eigs)) <= tol
        idx = np.where(mask)[0]

        if len(idx) == 0:
            print("Warning: No purely imaginary eigenvalues found.")
            if return_indices:
                return None, None
            return None

        # optional: sort them (e.g. by imaginary magnitude descending)
        idx = idx[np.argsort(-np.abs(np.imag(eigs[idx])))]
    else:
        raise ValueError("Unknown mode")

    if return_indices:
        return eigs[idx[:N]], idx[:N]
    else:
        return eigs[idx[:N]]