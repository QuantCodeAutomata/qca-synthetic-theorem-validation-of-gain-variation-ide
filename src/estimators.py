"""Estimators for the sparse network model with time-varying gains."""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Core estimating formula
# ---------------------------------------------------------------------------

def _d_hat_single(
    r2_i: np.ndarray,
    r1_j: np.ndarray,
    gamma_j: np.ndarray,
) -> float:
    """Signed moment: d_hat_ij = –(1/T) mean[(gamma_j – ĝ_j) r1_j r2_i].

    The negative sign is a convention so that
    phi_hat_ij = –d_hat_ij / (theta * sd_gamma_j) is positive when Phi_ij > 0.
    """
    gamma_dm = gamma_j - gamma_j.mean()
    return float(-np.mean(gamma_dm * r1_j * r2_i))


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------

def algorithm1(
    data: Dict[str, Any],
    theta: Optional[float] = None,
    gain_threshold: float = 1e-6,
    detect_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Estimate Phi and detect edges via gain-interaction moments.

    For each ordered pair (i, j) with i ≠ j:
      d_hat_ij = –(1/T) mean[(gamma_j – ĝ_j) r1_j r2_i]
      phi_hat_ij = –d_hat_ij / (theta_j * sd_gamma_j)

    where theta_j = sd(gamma_j) by default.  Sender j is marked
    *unidentified* when sd(gamma_j) < gain_threshold (constant gains).

    Parameters
    ----------
    data:
        Dict with keys ``gains`` (T×n), ``r1`` (T×n), ``r2`` (T×n).
        An optional ``Phi`` key (n×n true network) may be present but is unused.
    theta:
        Scaling constant.  None → use sd(gamma_j) per sender so that
        phi_hat_ij ≈ Phi_ij in expectation.
    gain_threshold:
        Minimum sd(gamma_j) to consider sender j identified.
    detect_threshold:
        phi_hat_ij > detect_threshold flags edge (i, j).

    Returns
    -------
    dict with keys:
        phi_hat            : (n, n) estimate; diagonal and unidentified entries are 0.
        d_hat              : (n, n) raw moments.
        detected_edges     : set of (i, j) tuples.
        unidentified_senders : set of j indices.
    """
    gains: np.ndarray = data["gains"]
    r1: np.ndarray = data["r1"]
    r2: np.ndarray = data["r2"]
    T, n = gains.shape

    phi_hat = np.zeros((n, n))
    d_hat = np.zeros((n, n))
    unidentified: Set[int] = set()

    for j in range(n):
        sd_j = float(np.std(gains[:, j]))
        if sd_j < gain_threshold:
            unidentified.add(j)
            continue
        theta_j = sd_j if theta is None else float(theta)
        for i in range(n):
            if i == j:
                continue
            d = _d_hat_single(r2[:, i], r1[:, j], gains[:, j])
            d_hat[i, j] = d
            phi_hat[i, j] = -d / (theta_j * sd_j)

    detected: Set[Tuple[int, int]] = {
        (i, j)
        for i in range(n)
        for j in range(n)
        if i != j and j not in unidentified and phi_hat[i, j] > detect_threshold
    }

    return {
        "phi_hat": phi_hat,
        "d_hat": d_hat,
        "detected_edges": detected,
        "unidentified_senders": unidentified,
    }


# ---------------------------------------------------------------------------
# OLS with HC3 robust standard errors
# ---------------------------------------------------------------------------

def run_ols_robust(
    Y: np.ndarray,
    X: np.ndarray,
) -> Dict[str, np.ndarray]:
    """OLS with HC3 heteroskedasticity-robust standard errors.

    Parameters
    ----------
    Y : (T, m) response matrix.
    X : (T, k) regressor matrix (include a constant column if desired).

    Returns
    -------
    dict with:
        beta   : (k, m) coefficient matrix.
        se     : (k, m) robust standard errors.
        fitted : (T, m) fitted values.
        resid  : (T, m) residuals.
    """
    T, k = X.shape
    _, m = Y.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y                   # (k, m)
    fitted = X @ beta                            # (T, m)
    resid = Y - fitted                           # (T, m)
    hat = X @ XtX_inv @ X.T                     # (T, T) hat matrix
    h = np.diag(hat)                             # (T,) leverage

    # HC3 sandwich: Avar = (X'X)^{-1} X' diag(e_t^2/(1-h_t)^2) X (X'X)^{-1}
    se = np.zeros((k, m))
    for col in range(m):
        e = resid[:, col]
        w = (e / (1.0 - np.clip(h, 0, 1 - 1e-8))) ** 2
        meat = (X * w[:, None]).T @ X
        vcov = XtX_inv @ meat @ XtX_inv
        se[:, col] = np.sqrt(np.maximum(np.diag(vcov), 0.0))

    return {"beta": beta, "se": se, "fitted": fitted, "resid": resid}


# ---------------------------------------------------------------------------
# Full interaction regression
# ---------------------------------------------------------------------------

def full_interaction_regression(
    r2: np.ndarray,
    r1: np.ndarray,
    gains: np.ndarray,
) -> np.ndarray:
    """Estimate a (n, n, n) tensor of triple-interaction coefficients.

    delta[i, j, k] is the OLS coefficient from regressing r2[:, i]
    on the interaction r1[:, j] * gains[:, k] (a simple bilinear instrument).

    Parameters
    ----------
    r2    : (T, n) equilibrium returns.
    r1    : (T, n) fundamental shocks.
    gains : (T, n) time-varying gain process.

    Returns
    -------
    delta : (n, n, n) tensor.
    """
    T, n = r2.shape
    delta = np.zeros((n, n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                x = r1[:, j] * gains[:, k]
                denom = float(x @ x)
                if denom < 1e-12:
                    delta[i, j, k] = 0.0
                else:
                    delta[i, j, k] = float(x @ r2[:, i]) / denom
    return delta
