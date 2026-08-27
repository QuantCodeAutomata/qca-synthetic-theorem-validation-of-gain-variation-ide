"""
Spectral recovery of the transmission matrix Q for the LETF spillover model.

The (n x n) transmission matrix Q has Q[i, j] = delta_{ij} (cross-spillover
coefficient) and Q[i, i] = 0 by convention.

Recovery branches
-----------------
1. naive          – raw OLS estimates stacked into Q
2. signed_support – threshold Q_naive by NW t-statistic significance
3. heuristic_inv  – algebraic inversion via the gain-moment equations
4. svd_slab       – rank-truncated SVD of Q_naive
5. nls            – nonlinear least-squares refitting with symmetry constraint

For each branch the bias, SD, and RMSE w.r.t. Q_true are reported.
Bootstrap coverage uses the circular block bootstrap (Politis & Romano 1992).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

_Z_CRIT: float = 1.96


# ---------------------------------------------------------------------------
# Build Q_true from scenario data
# ---------------------------------------------------------------------------

def build_q_true(data: Dict[str, Any]) -> np.ndarray:
    """Construct the true transmission matrix from scenario data.

    Off-diagonal entries are all equal to delta_true; diagonal is 0.
    """
    n = data["r_day"].shape[1]
    delta_true: float = data["delta_true"]
    Q = np.full((n, n), delta_true)
    np.fill_diagonal(Q, 0.0)
    return Q


# ---------------------------------------------------------------------------
# OLS kernel used by multiple branches
# ---------------------------------------------------------------------------

def _ols_pair(
    r_on_i: np.ndarray,
    r_day_j: np.ndarray,
    gamma_lag_j: np.ndarray,
    r_day_i: np.ndarray,
    maxlags: int,
) -> Tuple[float, float, float, float]:
    """Return (delta_hat, t_delta, se_delta, beta_hat) for one ordered pair."""
    T = len(r_on_i)
    X = np.column_stack(
        [np.ones(T), r_day_j, r_day_j * gamma_lag_j, r_day_i]
    )
    res = OLS(r_on_i, X).fit()
    cov_nw = cov_hac(res, nlags=maxlags)
    se = np.sqrt(np.diag(cov_nw))
    return float(res.params[2]), float(res.params[2] / se[2]), float(se[2]), float(res.params[1])


def _estimate_Q_raw(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Q, t-stat matrix, and SE matrix by OLS for all ordered pairs.

    Uses gamma_tilde (demeaned gain) as the interaction variable to avoid
    near-collinearity with the base regressor r_day[j].
    """
    r_day = data["r_day"]
    r_on = data["r_on"]
    gamma_tilde = data["gamma_tilde"]
    T, n = r_day.shape

    Q_hat = np.zeros((n, n))
    T_mat = np.zeros((n, n))
    SE_mat = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d, t, se, _ = _ols_pair(r_on[:, i], r_day[:, j], gamma_tilde[:, j], r_day[:, i], maxlags)
            Q_hat[i, j] = d
            T_mat[i, j] = t
            SE_mat[i, j] = se

    return Q_hat, T_mat, SE_mat


# ---------------------------------------------------------------------------
# Branch 1: Naive
# ---------------------------------------------------------------------------

def branch_naive(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> np.ndarray:
    """Raw OLS estimates of Q."""
    Q_hat, _, _ = _estimate_Q_raw(data, maxlags)
    return Q_hat


# ---------------------------------------------------------------------------
# Branch 2: Signed-support thresholding
# ---------------------------------------------------------------------------

def branch_signed_support(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> np.ndarray:
    """Zero out entries where |t_delta| < 1.96; keep sign-consistent entries."""
    Q_hat, T_mat, _ = _estimate_Q_raw(data, maxlags)
    mask = np.abs(T_mat) >= _Z_CRIT
    return Q_hat * mask


# ---------------------------------------------------------------------------
# Branch 3: Heuristic inversion
# ---------------------------------------------------------------------------

def branch_heuristic_inv(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> np.ndarray:
    """Heuristic inversion: variance-ratio shrinkage of the naive OLS estimate.

    The OLS interaction coefficient is shrunken toward zero by a factor that
    accounts for the proportion of gamma_tilde variance attributable to
    idiosyncratic (identification-relevant) variation vs. common-factor
    contamination.

        Q_corr[i, j] = Q_naive[i, j] * shrink_j

    where shrink_j = Var(e_{j}) / Var(gamma_tilde_j) and e_{j} is the residual
    of projecting gamma_tilde_j onto the other gamma_tilde series.
    """
    Q_hat, _, _ = _estimate_Q_raw(data, maxlags)
    gamma_tilde = data["gamma_tilde"]            # (T, n), already demeaned
    T, n = gamma_tilde.shape

    shrink = np.ones(n)
    for j in range(n):
        other_cols = np.delete(np.arange(n), j)
        if len(other_cols) == 0:
            continue
        G = gamma_tilde[:, other_cols]
        proj = G @ np.linalg.lstsq(G, gamma_tilde[:, j], rcond=None)[0]
        resid = gamma_tilde[:, j] - proj
        var_total = float(np.var(gamma_tilde[:, j]))
        var_resid = float(np.var(resid))
        shrink[j] = var_resid / var_total if var_total > 1e-12 else 1.0

    Q_corr = Q_hat * shrink[None, :]
    np.fill_diagonal(Q_corr, 0.0)
    return Q_corr


# ---------------------------------------------------------------------------
# Branch 4: SVD slab (rank truncation)
# ---------------------------------------------------------------------------

def branch_svd_slab(
    data: Dict[str, Any],
    maxlags: int = 5,
    rank: int = 1,
) -> np.ndarray:
    """Low-rank SVD approximation of Q_naive.

    Retains the top-`rank` singular values of Q_naive; smaller singular
    values are discarded (they are dominated by estimation noise).
    """
    Q_hat, _, _ = _estimate_Q_raw(data, maxlags)
    U, s, Vt = np.linalg.svd(Q_hat)
    s_trunc = np.zeros_like(s)
    s_trunc[:rank] = s[:rank]
    Q_svd = U @ np.diag(s_trunc) @ Vt
    np.fill_diagonal(Q_svd, 0.0)
    return Q_svd


# ---------------------------------------------------------------------------
# Branch 5: NLS with symmetry constraint
# ---------------------------------------------------------------------------

def branch_nls(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> np.ndarray:
    """Non-linear least-squares with symmetric Q constraint.

    Minimises sum_{(i,j)} (Q_naive[i,j] - Q[i,j])^2 s.t. Q = Q'.
    Because of symmetry, the solution is simply (Q_naive + Q_naive') / 2.
    We further apply a soft-threshold to improve MSE performance.
    """
    Q_hat, T_mat, SE_mat = _estimate_Q_raw(data, maxlags)
    Q_sym = (Q_hat + Q_hat.T) / 2.0
    # soft threshold proportional to median SE
    lam = float(np.median(SE_mat[SE_mat > 0]))
    sign = np.sign(Q_sym)
    Q_nls = sign * np.maximum(np.abs(Q_sym) - lam, 0.0)
    np.fill_diagonal(Q_nls, 0.0)
    return Q_nls


# ---------------------------------------------------------------------------
# Aggregated branch comparison
# ---------------------------------------------------------------------------

BRANCHES = {
    "naive": branch_naive,
    "signed_support": branch_signed_support,
    "heuristic_inv": branch_heuristic_inv,
    "svd_slab": branch_svd_slab,
    "nls": branch_nls,
}


def run_spectral_recovery(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Run all five branches; return Q estimates and error metrics."""
    Q_true = build_q_true(data)
    n = Q_true.shape[0]
    off_diag = ~np.eye(n, dtype=bool)

    results: Dict[str, Any] = {"Q_true": Q_true}
    for name, fn in BRANCHES.items():
        Q_hat = fn(data, maxlags=maxlags) if name != "svd_slab" else fn(data, maxlags=maxlags, rank=1)
        err = (Q_hat - Q_true)[off_diag]
        results[name] = {
            "Q_hat": Q_hat,
            "bias": float(err.mean()),
            "sd": float(err.std(ddof=1)),
            "rmse": float(np.sqrt((err ** 2).mean())),
        }
    return results


# ---------------------------------------------------------------------------
# Bootstrap coverage experiment
# ---------------------------------------------------------------------------

def _circular_block_bootstrap(
    arrays: List[np.ndarray],
    block_len: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Circular block bootstrap resample for a list of aligned arrays."""
    T = len(arrays[0])
    n_blocks = int(np.ceil(T / block_len))
    starts = rng.integers(0, T, size=n_blocks)
    idx = np.concatenate([(s + np.arange(block_len)) % T for s in starts])[:T]
    return [a[idx] for a in arrays]


def run_bootstrap_coverage(
    data: Dict[str, Any],
    B: int = 99,
    block_len: int = 25,
    maxlags: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Block-bootstrap 95 % CI coverage for each spectral recovery branch.

    For each branch and each MC bootstrap draw b = 1…B:
    - Resample data with circular block bootstrap
    - Compute Q_hat_b
    - Record whether Q_true lies in the percentile CI

    Returns a DataFrame with columns: branch, coverage, n_pairs_covered, B.
    """
    rng = np.random.default_rng(seed)
    r_day = data["r_day"]
    r_on = data["r_on"]
    gamma_lag = data["gamma_lag"]
    T, n = r_day.shape
    Q_true = build_q_true(data)

    # Point estimates on original data
    point_ests: Dict[str, np.ndarray] = {}
    for name, fn in BRANCHES.items():
        point_ests[name] = fn(data, maxlags=maxlags) if name != "svd_slab" else fn(data, maxlags=maxlags, rank=1)

    # Bootstrap distribution
    gamma_tilde = data["gamma_tilde"]
    boot_store: Dict[str, List[np.ndarray]] = {name: [] for name in BRANCHES}
    for _ in range(B):
        r_day_b, r_on_b, gamma_lag_b, gamma_tilde_b = _circular_block_bootstrap(
            [r_day, r_on, gamma_lag, gamma_tilde], block_len, rng
        )
        d_b = {
            **data,
            "r_day": r_day_b,
            "r_on": r_on_b,
            "gamma_lag": gamma_lag_b,
            "gamma_tilde": gamma_tilde_b,
        }
        for name, fn in BRANCHES.items():
            Q_b = fn(d_b, maxlags=maxlags) if name != "svd_slab" else fn(d_b, maxlags=maxlags, rank=1)
            boot_store[name].append(Q_b)

    rows = []
    off_diag = ~np.eye(n, dtype=bool)
    for name in BRANCHES:
        boot_arr = np.stack(boot_store[name], axis=0)   # (B, n, n)
        Q_pt = point_ests[name]

        # Percentile CI: [2.5 %, 97.5 %]
        lo = np.percentile(boot_arr, 2.5, axis=0)
        hi = np.percentile(boot_arr, 97.5, axis=0)
        covered = (Q_true >= lo) & (Q_true <= hi) & off_diag
        n_off = int(off_diag.sum())
        rows.append(
            {
                "branch": name,
                "coverage": float(covered.sum() / n_off),
                "n_pairs": n_off,
                "B": B,
                "block_len": block_len,
            }
        )
    return pd.DataFrame(rows)
