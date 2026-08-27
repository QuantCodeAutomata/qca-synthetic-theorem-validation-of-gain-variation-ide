"""Spectral-radius recovery methods for the network transmission matrix."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Spectral radius
# ---------------------------------------------------------------------------

def perron_root(A: np.ndarray) -> float:
    """Spectral radius rho(A) = max |eigenvalue| of A."""
    return float(np.max(np.abs(np.linalg.eigvals(A))))


# ---------------------------------------------------------------------------
# Naive plug-in estimator
# ---------------------------------------------------------------------------

def naive_plugin(
    Phi_hat: np.ndarray,
) -> float:
    """Naive plug-in spectral radius rho(Phi_hat).

    In finite samples the plug-in estimate is upward-biased: estimation noise
    inflates the spectral radius above the true value.
    """
    return perron_root(Phi_hat)


# ---------------------------------------------------------------------------
# SVD slab (rank-r approximation)
# ---------------------------------------------------------------------------

def svd_slab(
    M: np.ndarray,
    rank: int = 1,
) -> np.ndarray:
    """Return the best rank-*rank* approximation of M via truncated SVD."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    s_trunc = np.zeros_like(s)
    s_trunc[:rank] = s[:rank]
    return U @ np.diag(s_trunc) @ Vt


# ---------------------------------------------------------------------------
# Moving-block bootstrap
# ---------------------------------------------------------------------------

def _block_resample(
    arrays: List[np.ndarray],
    block_len: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Non-overlapping block bootstrap for aligned arrays."""
    T = len(arrays[0])
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, max(1, T - block_len + 1), size=n_blocks)
    idx = np.concatenate([(s + np.arange(block_len)) for s in starts])[:T]
    return [a[idx] for a in arrays]


def moving_block_bootstrap(
    gains: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    Phi_hat: np.ndarray,
    B: int = 199,
    block_len: int = 20,
    seed: int = 0,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Block-bootstrap confidence interval for rho(Phi_hat).

    Uses a basic (reverse-percentile) bootstrap CI.

    Returns
    -------
    dict with keys:
        rho_hat   : float – spectral radius of Phi_hat on the original data.
        ci_basic  : (lo, hi) tuple – (1-alpha) basic bootstrap CI.
        boot_rhos : np.ndarray – B bootstrap spectral radii.
    """
    rng = np.random.default_rng(seed)
    rho_hat = perron_root(Phi_hat)

    boot_rhos = np.empty(B)
    for b in range(B):
        gains_b, r1_b, r2_b = _block_resample([gains, r1, r2], block_len, rng)
        # Recompute a naive spectral-radius estimate on the bootstrap sample
        T, n = gains_b.shape
        Phi_b = np.zeros((n, n))
        for j in range(n):
            sd_j = float(np.std(gains_b[:, j]))
            if sd_j < 1e-10:
                continue
            gj = gains_b[:, j] - gains_b[:, j].mean()
            for i in range(n):
                if i == j:
                    continue
                d = float(-np.mean(gj * r1_b[:, j] * r2_b[:, i]))
                Phi_b[i, j] = max(-d / (sd_j ** 2), 0.0)
        boot_rhos[b] = perron_root(Phi_b)

    q_lo = float(np.percentile(boot_rhos, 100 * alpha / 2))
    q_hi = float(np.percentile(boot_rhos, 100 * (1 - alpha / 2)))
    # Basic (pivotal) CI: reflect around the point estimate
    ci_lo = max(2 * rho_hat - q_hi, 0.0)
    ci_hi = 2 * rho_hat - q_lo
    ci_basic: Tuple[float, float] = (ci_lo, ci_hi)

    return {"rho_hat": rho_hat, "ci_basic": ci_basic, "boot_rhos": boot_rhos}


# ---------------------------------------------------------------------------
# Root finder
# ---------------------------------------------------------------------------

def root(c_l: float) -> Dict[str, Any]:
    """Find the nonneg root x of  x² = c_l.

    When c_l < 0 no real solution exists; root_success is set to False.

    Returns
    -------
    dict with keys ``root_success`` (bool) and ``value`` (float or NaN).
    """
    if c_l < 0.0:
        return {"root_success": False, "value": float("nan")}
    return {"root_success": True, "value": float(np.sqrt(c_l))}


# ---------------------------------------------------------------------------
# Heuristic inversion
# ---------------------------------------------------------------------------

def heuristic_inversion(
    Phi_structure: np.ndarray,
    rho_hat: float,
) -> np.ndarray:
    """Scale Phi_structure so its spectral radius matches rho_hat, then clip to ≥ 0.

    Returns
    -------
    phi_hat_2 : (n, n) nonneg matrix with rho(phi_hat_2) ≈ rho_hat.
    """
    rho_struct = perron_root(Phi_structure)
    if rho_struct < 1e-12 or rho_hat <= 0.0:
        return np.maximum(Phi_structure, 0.0)
    scaled = Phi_structure * (rho_hat / rho_struct)
    return np.maximum(scaled, 0.0)
