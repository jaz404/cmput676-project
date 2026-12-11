from __future__ import annotations

import numpy as np
from scipy.linalg import eigh as sp_eigh


def solve_trust_region_max(P: np.ndarray, p: np.ndarray, radius: float) -> np.ndarray:
    """
    Solve the non-convex trust-region quadratic program:
        max_{||m||_2 <= radius}  m^T P m + p^T m
    via eigendecomposition and safeguarded 1D secular root finding (More-Sorensen / Hazan-Koren).
    """
    d = len(p)
    if radius <= 0.0 or d == 0:
        return np.zeros(d, dtype=float)

    P_sym = 0.5 * (P + P.T)
    # Convert max (m^T P m + p^T m) -> min (0.5 m^T H m + g^T m)
    H = -2.0 * P_sym
    g = -np.asarray(p, dtype=float)

    evals, evecs = sp_eigh(H, driver="evd", check_finite=False)
    g_tilde = evecs.T @ g
    lam_min = float(evals[0])

    # Case 1: Positive definite H with unconstrained optimum inside the ball
    if lam_min > 1e-10:
        z_unc = -g_tilde / evals
        if np.linalg.norm(z_unc) <= radius:
            return evecs @ z_unc

    # Secular function phi(sigma) = sum_i (g_tilde[i] / (evals[i] + sigma))^2
    sigma_lower = max(0.0, -lam_min)

    # Check hard case (g_tilde vanishes on the lam_min eigenspace)
    min_mask = np.abs(evals - lam_min) <= 1e-9 * max(1.0, abs(lam_min))
    if np.linalg.norm(g_tilde[min_mask]) <= 1e-11 * max(1.0, float(np.linalg.norm(g_tilde))):
        # Evaluate at sigma = sigma_lower on non-minimal subspace
        rest_mask = ~min_mask
        z = np.zeros(d, dtype=float)
        if np.any(rest_mask):
            denom = evals[rest_mask] + sigma_lower
            if np.all(denom > 1e-12):
                z[rest_mask] = -g_tilde[rest_mask] / denom
        norm_rest = float(np.linalg.norm(z))
        if norm_rest <= radius:
            # Pad along first lam_min eigenvector to hit boundary
            rem = float(np.sqrt(max(0.0, radius**2 - norm_rest**2)))
            first_min_idx = int(np.argmax(min_mask))
            z[first_min_idx] += rem
            return evecs @ z

    # Bracket sigma in (sigma_lower, sigma_hi]
    g_norm = float(np.linalg.norm(g_tilde))
    if g_norm < 1e-14:
        # Pure quadratic with P >= 0 (lam_min <= 0): align with top eigenvector of P (first of H)
        z = np.zeros(d, dtype=float)
        z[0] = radius
        return evecs @ z

    sigma_lo = sigma_lower + 1e-12 * max(1.0, abs(lam_min))
    # Ensure f(sigma_lo) > radius (step closer to sigma_lower if needed)
    for _ in range(30):
        norm_lo = float(np.linalg.norm(g_tilde / (evals + sigma_lo)))
        if norm_lo >= radius:
            break
        sigma_lo = sigma_lower + 0.1 * (sigma_lo - sigma_lower)

    sigma_hi = max(sigma_lo * 2.0, -lam_min + g_norm / radius + 1.0)
    while float(np.linalg.norm(g_tilde / (evals + sigma_hi))) > radius:
        sigma_hi *= 2.0

    # Safeguarded Newton on psi(sigma) = 1 / ||z(sigma)|| - 1 / radius = 0
    sigma = 0.5 * (sigma_lo + sigma_hi)
    inv_r = 1.0 / radius
    for _ in range(60):
        denom = evals + sigma
        z = -g_tilde / denom
        z_norm = float(np.linalg.norm(z))
        if abs(z_norm - radius) <= 1e-10 * radius or (sigma_hi - sigma_lo) <= 1e-13 * max(1.0, sigma):
            break
        psi = (1.0 / z_norm) - inv_r
        if z_norm > radius:
            sigma_lo = max(sigma_lo, sigma)
        else:
            sigma_hi = min(sigma_hi, sigma)

        # Derivative of 1/||z|| = (sum z_i^2 / denom_i) / ||z||^3
        w_sum = float(np.sum((z**2) / denom))
        dpsi = w_sum / (z_norm**3) if z_norm > 1e-15 else 0.0
        if dpsi > 1e-15:
            sigma_new = sigma - psi / dpsi
        else:
            sigma_new = 0.5 * (sigma_lo + sigma_hi)
        if sigma_new <= sigma_lo or sigma_new >= sigma_hi:
            sigma = 0.5 * (sigma_lo + sigma_hi)
        else:
            sigma = sigma_new

    z_opt = -g_tilde / (evals + sigma)
    # Enforce exact norm <= radius against floating-point rounding
    zn = float(np.linalg.norm(z_opt))
    if zn > radius:
        z_opt = z_opt * (radius / zn)
    return evecs @ z_opt
