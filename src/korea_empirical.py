"""
Korean empirical study module (Experiment 4).

Note
----
Real Korean LETF data is not publicly available.  This module implements the
methodology with **synthetic proxy data** that mirrors the Korean case-study
structure: a 2-asset system (Samsung proxy, SK Hynix proxy) whose LETFs were
launched at T // 2, so that pre-launch data has zero gain variation and the
post-launch period exhibits the interaction effect that the directional
regression is designed to identify.

Public API
----------
generate_korea_proxy_data
generate_placebo_universe
run_directional_regression
run_launch_break_test
run_placebo_ranking
run_rolling_korea
run_full_korea_analysis
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_LEVERAGE_MULTIPLES: List[int] = [2, 3]   # one 2× and one 3× fund per asset
_DELTA_TRUE: float = 0.45                 # true cross-spillover (synthetic)
_BETA_TRUE: float = 0.06                  # own-asset overnight sensitivity
_Z_CRIT: float = 1.96


# ---------------------------------------------------------------------------
# 1. Korea proxy data generator
# ---------------------------------------------------------------------------

def generate_korea_proxy_data(
    T: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate synthetic daily data mimicking the Korean LETF case study.

    The sample spans T trading days.  The launch date is T // 2; before that
    date all fund AUM = 0, so K_t = 0 and gamma_t = 0.  After launch, fund
    AUM grows following an AR(1) path so that K_t > 0.

    Parameters
    ----------
    T:
        Total number of trading days.
    seed:
        NumPy RNG seed.

    Returns
    -------
    dict with keys:
        r_day       : (T, 2)  intraday log-returns [Samsung, SK Hynix]
        r_on        : (T, 2)  overnight log-returns
        K_t         : (T, 2)  rebalancing gain   K_{j,t} = Σ_f A_{f,t}(m_f²-m_f)
        gamma_t     : (T, 2)  normalised gain     γ_{j,t} = K_{j,t} / ADV_j
        gamma_tilde : (T, 2)  one-period lagged gamma_t
        ADV         : (2,)    average daily volume (normalised)
        launch_idx  : int     first day with K_t > 0  (= T // 2)
        delta_true  : float   true cross-spillover coefficient
        n_placebo   : int     14
    """
    rng = np.random.default_rng(seed)
    launch_idx: int = T // 2
    n: int = 2

    # ------------------------------------------------------------------
    # Intraday returns — common factor + idiosyncratic
    # ------------------------------------------------------------------
    sigma_F: float = 0.013
    F = rng.standard_normal(T) * sigma_F
    loads = np.array([0.82, 0.71])
    sigma_idio: float = 0.014
    r_day = F[:, None] * loads[None, :] + rng.standard_normal((T, n)) * sigma_idio

    # ------------------------------------------------------------------
    # ADV (normalised)
    # ------------------------------------------------------------------
    ADV = np.array([1.0, 0.80])

    # ------------------------------------------------------------------
    # Fund AUM per leverage multiple (2 funds per asset: m=2 and m=3)
    # ------------------------------------------------------------------
    gain_factors = np.array([m ** 2 - m for m in _LEVERAGE_MULTIPLES], dtype=float)
    # shape (T, n, n_funds): AUM_{asset j, fund f, t}
    n_funds: int = len(_LEVERAGE_MULTIPLES)
    A = np.zeros((T, n, n_funds))

    # Post-launch: AR(1) AUM growth
    phi_aum: float = 0.97
    sigma_aum: float = 0.02
    aum_0 = np.array([0.10, 0.08])   # initial post-launch AUM per fund (normalised)
    for f in range(n_funds):
        for j in range(n):
            val = aum_0[j] * (0.8 + 0.4 * rng.random())
            for t in range(launch_idx, T):
                if t == launch_idx:
                    A[t, j, f] = val
                else:
                    A[t, j, f] = max(
                        phi_aum * A[t - 1, j, f] + rng.standard_normal() * sigma_aum,
                        1e-4,
                    )

    # K_{j,t} = Σ_f  A_{f,t,j} * (m_f² − m_f)
    K_t = np.einsum("tjf,f->tj", A, gain_factors)   # (T, 2)
    gamma_t = K_t / ADV[None, :]                     # (T, 2)

    # One-period lag
    gamma_tilde = np.zeros_like(gamma_t)
    gamma_tilde[1:] = gamma_t[:-1]

    # ------------------------------------------------------------------
    # Overnight returns
    # r_on[i,t] = alpha + beta_own*r_day[i,t]
    #           + delta*r_day[j,t]*gamma_tilde[j,t]  (j = 1-i, cross)
    #           + eta[i,t]
    # ------------------------------------------------------------------
    sigma_eta: float = 0.007
    eta = rng.standard_normal((T, n)) * sigma_eta

    r_on = np.empty((T, n))
    for i in range(n):
        j = 1 - i
        r_on[:, i] = (
            0.0005
            + _BETA_TRUE * r_day[:, i]
            + _DELTA_TRUE * r_day[:, j] * gamma_tilde[:, j]
            + eta[:, i]
        )

    return {
        "r_day": r_day,
        "r_on": r_on,
        "K_t": K_t,
        "gamma_t": gamma_t,
        "gamma_tilde": gamma_tilde,
        "ADV": ADV,
        "launch_idx": launch_idx,
        "delta_true": _DELTA_TRUE,
        "n_placebo": 14,
        "T": T,
    }


# ---------------------------------------------------------------------------
# 2. Placebo universe generator
# ---------------------------------------------------------------------------

def generate_placebo_universe(
    n_placebo: int = 14,
    T: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Generate n_placebo non-treated assets with no gain variation.

    These assets follow the same factor model for intraday returns but have
    K_t = 0 throughout (no associated LETFs), so gamma_t = 0 identically.

    Returns
    -------
    dict with keys:
        r_day_placebo : (T, n_placebo) intraday returns
        r_on_placebo  : (T, n_placebo) overnight returns
        gamma_placebo : (T, n_placebo) all-zeros gain matrix
    """
    rng = np.random.default_rng(seed)

    sigma_F: float = 0.013
    F = rng.standard_normal(T) * sigma_F
    loads = rng.uniform(0.50, 0.85, size=n_placebo)
    sigma_idio: float = 0.015
    r_day_p = F[:, None] * loads[None, :] + rng.standard_normal((T, n_placebo)) * sigma_idio

    sigma_eta: float = 0.008
    beta_own = rng.uniform(0.03, 0.08, size=n_placebo)
    r_on_p = (
        0.0003
        + r_day_p * beta_own[None, :]
        + rng.standard_normal((T, n_placebo)) * sigma_eta
    )

    return {
        "r_day_placebo": r_day_p,
        "r_on_placebo": r_on_p,
        "gamma_placebo": np.zeros((T, n_placebo)),
        "n_placebo": n_placebo,
        "T": T,
    }


# ---------------------------------------------------------------------------
# 3. Directional regression
# ---------------------------------------------------------------------------

def run_directional_regression(
    r_on_i: np.ndarray,
    r_sender_j: np.ndarray,
    gamma_tilde_j: np.ndarray,
    controls: Optional[np.ndarray] = None,
    maxlags: int = 5,
) -> Dict[str, Any]:
    """OLS directional regression with Newey-West HAC standard errors.

    Model
    -----
    r_on_i = alpha + beta * r_sender_j
                   + delta * r_sender_j * gamma_tilde_j
                   + [controls]
                   + eps

    Parameters
    ----------
    r_on_i:
        (T,) overnight return of the receiver asset.
    r_sender_j:
        (T,) intraday return of the sender asset.
    gamma_tilde_j:
        (T,) one-period lagged normalised gain of the sender.
    controls:
        Optional (T, k) matrix of additional regressors (e.g. market returns).
    maxlags:
        Newey-West bandwidth (number of lags).

    Returns
    -------
    dict with: coef_beta, coef_delta, t_beta, t_delta, nobs,
               ci_delta_lo, ci_delta_hi, pval_delta.
    """
    T = len(r_on_i)
    cols = [np.ones(T), r_sender_j, r_sender_j * gamma_tilde_j]
    if controls is not None:
        ctrl = np.atleast_2d(controls)
        if ctrl.ndim == 1:
            ctrl = ctrl[:, None]
        cols.append(ctrl)
    X = np.column_stack(cols)

    res = OLS(r_on_i, X).fit()
    cov_nw = cov_hac(res, nlags=maxlags)
    se = np.sqrt(np.diag(cov_nw))

    coef_beta = float(res.params[1])
    coef_delta = float(res.params[2])
    t_beta = float(res.params[1] / se[1]) if se[1] > 0 else 0.0
    t_delta = float(res.params[2] / se[2]) if se[2] > 0 else 0.0

    # 95 % Wald CI for delta
    ci_delta_lo = coef_delta - _Z_CRIT * float(se[2])
    ci_delta_hi = coef_delta + _Z_CRIT * float(se[2])

    # Two-sided p-value (normal approximation)
    from scipy.stats import norm as _norm
    pval_delta = float(2.0 * _norm.sf(abs(t_delta)))

    return {
        "coef_beta": coef_beta,
        "coef_delta": coef_delta,
        "t_beta": t_beta,
        "t_delta": t_delta,
        "nobs": T,
        "ci_delta_lo": ci_delta_lo,
        "ci_delta_hi": ci_delta_hi,
        "pval_delta": pval_delta,
    }


# ---------------------------------------------------------------------------
# 4. Launch-date structural-break test
# ---------------------------------------------------------------------------

def run_launch_break_test(
    r_on_i: np.ndarray,
    r_sender_j: np.ndarray,
    gamma_tilde_j: np.ndarray,
    launch_idx: int,
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Chow-style structural-break test at the LETF launch date.

    Estimates the directional regression separately on the pre- and
    post-launch sub-samples, then computes a NW-adjusted z-statistic for
    the difference in delta coefficients (Δdelta = delta_post − delta_pre).

    Parameters
    ----------
    r_on_i:
        (T,) overnight return of the receiver.
    r_sender_j:
        (T,) intraday return of the sender.
    gamma_tilde_j:
        (T,) one-period lagged gain (zero for pre-launch).
    launch_idx:
        Index of first post-launch observation.
    maxlags:
        NW bandwidth.

    Returns
    -------
    dict with: delta_pre, delta_post, delta_diff, se_pre, se_post,
               z_break, pval_break, t_pre, t_post.
    """
    # Pre-launch sub-sample
    pre = run_directional_regression(
        r_on_i[:launch_idx],
        r_sender_j[:launch_idx],
        gamma_tilde_j[:launch_idx],
        maxlags=maxlags,
    )
    # Post-launch sub-sample
    post = run_directional_regression(
        r_on_i[launch_idx:],
        r_sender_j[launch_idx:],
        gamma_tilde_j[launch_idx:],
        maxlags=maxlags,
    )

    delta_pre = pre["coef_delta"]
    delta_post = post["coef_delta"]
    se_pre = (pre["ci_delta_hi"] - pre["ci_delta_lo"]) / (2 * _Z_CRIT)
    se_post = (post["ci_delta_hi"] - post["ci_delta_lo"]) / (2 * _Z_CRIT)

    delta_diff = delta_post - delta_pre
    se_diff = float(np.sqrt(se_pre ** 2 + se_post ** 2))
    z_break = delta_diff / se_diff if se_diff > 0 else 0.0

    from scipy.stats import norm as _norm
    pval_break = float(2.0 * _norm.sf(abs(z_break)))

    return {
        "delta_pre": delta_pre,
        "delta_post": delta_post,
        "delta_diff": delta_diff,
        "se_pre": se_pre,
        "se_post": se_post,
        "z_break": z_break,
        "pval_break": pval_break,
        "t_pre": pre["t_delta"],
        "t_post": post["t_delta"],
        "nobs_pre": launch_idx,
        "nobs_post": len(r_on_i) - launch_idx,
    }


# ---------------------------------------------------------------------------
# 5. Placebo ranking
# ---------------------------------------------------------------------------

def run_placebo_ranking(
    treated_z: float,
    placebo_assets_r: Dict[str, np.ndarray],
    gamma_t: np.ndarray,
    launch_idx: int,
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Rank treated_z among all 183 break-test z-statistics (1 treated + 182 placebo).

    For each of the 182 ordered pairs (i, j) among the 14 placebo assets
    the same break test is run using the treated sender's gamma_t as the
    gain series.  The treated z-statistic is then ranked against the
    resulting empirical distribution.

    Parameters
    ----------
    treated_z:
        Break z-statistic for the treated pair.
    placebo_assets_r:
        Dict with 'r_on_placebo' (T, n_placebo) and 'r_day_placebo' (T, n_placebo).
    gamma_t:
        (T,) gamma_tilde of the treated sender asset.
    launch_idx:
        Launch-date index.
    maxlags:
        NW bandwidth.

    Returns
    -------
    dict with: placebo_z_stats (182,), rank (1-based, lower = more extreme),
               n_total, empirical_pvalue.
    """
    r_on_p = placebo_assets_r["r_on_placebo"]    # (T, n_placebo)
    r_day_p = placebo_assets_r["r_day_placebo"]  # (T, n_placebo)
    T, n_p = r_on_p.shape

    gamma_tilde = np.zeros(T)
    gamma_tilde[1:] = gamma_t[:-1]

    placebo_z: List[float] = []
    for i in range(n_p):
        for j in range(n_p):
            if i == j:
                continue
            res = run_launch_break_test(
                r_on_p[:, i],
                r_day_p[:, j],
                gamma_tilde,
                launch_idx=launch_idx,
                maxlags=maxlags,
            )
            placebo_z.append(res["z_break"])

    all_z = np.array([treated_z] + placebo_z)
    n_total = len(all_z)

    # Rank by |z| (descending); treated rank = position of treated_z
    abs_z = np.abs(all_z)
    rank = int(np.sum(abs_z >= abs(treated_z)))       # 1-based count of >= treated
    empirical_pvalue = float(rank / n_total)

    return {
        "placebo_z_stats": np.array(placebo_z),
        "treated_z": treated_z,
        "rank": rank,
        "n_total": n_total,
        "empirical_pvalue": empirical_pvalue,
    }


# ---------------------------------------------------------------------------
# 6. Rolling Korea estimation
# ---------------------------------------------------------------------------

def run_rolling_korea(
    r_on: np.ndarray,
    r_sender: np.ndarray,
    gamma_t: np.ndarray,
    W: int = 40,
    maxlags: int = 5,
) -> pd.DataFrame:
    """Rolling directional regression with 40-day window.

    For each window ending at t computes delta_hat, t_delta, and the
    condition number kappa_G of the gain Gram matrix.

    Parameters
    ----------
    r_on:
        (T,) overnight returns of the receiver.
    r_sender:
        (T,) intraday returns of the sender.
    gamma_t:
        (T,) one-period lagged normalised gain of the sender.
    W:
        Window length (days).
    maxlags:
        NW bandwidth.

    Returns
    -------
    DataFrame with columns: t_end, delta_hat, t_delta, kappa_G.
    """
    T = len(r_on)
    records = []

    for t_end in range(W, T + 1):
        sl = slice(t_end - W, t_end)
        y = r_on[sl]
        x1 = r_sender[sl]
        x2 = x1 * gamma_t[sl]
        X = np.column_stack([np.ones(W), x1, x2])

        try:
            res = OLS(y, X).fit()
            cov_nw = cov_hac(res, nlags=maxlags)
            se = float(np.sqrt(np.diag(cov_nw)[2]))
            delta_hat = float(res.params[2])
            t_delta = delta_hat / se if se > 0 else 0.0
        except Exception:
            delta_hat, t_delta = 0.0, 0.0

        # kappa_G: condition number of gamma Gram matrix in this window
        g_win = gamma_t[sl]
        g2 = float(np.mean(g_win ** 2))
        kappa_G = 1.0 / g2 if g2 > 1e-10 else np.inf

        records.append({"t_end": t_end, "delta_hat": delta_hat, "t_delta": t_delta, "kappa_G": kappa_G})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 7. Full orchestration
# ---------------------------------------------------------------------------

def run_full_korea_analysis(seed: int = 42) -> Dict[str, Any]:
    """Orchestrate the complete Korean empirical analysis for Experiment 4.

    Steps
    -----
    1. Generate Korea proxy data.
    2. Generate placebo universe (14 assets).
    3. Run directional regression (full sample) for both cross-pairs.
    4. Run launch-date break test for both cross-pairs.
    5. Run placebo ranking (using pair 0→1 break z).
    6. Run rolling estimation for pair 0→1.

    Returns
    -------
    dict with all sub-results needed by exp/run_exp4.py.
    """
    # Step 1 — Korea proxy data
    korea = generate_korea_proxy_data(T=500, seed=seed)
    r_day = korea["r_day"]
    r_on = korea["r_on"]
    gamma_tilde = korea["gamma_tilde"]
    launch_idx = korea["launch_idx"]
    T = korea["T"]

    # Step 2 — Placebo universe
    placebo = generate_placebo_universe(n_placebo=14, T=T, seed=seed + 1)

    # Step 3 — Directional regressions (both cross-pairs)
    reg_01 = run_directional_regression(
        r_on[:, 0], r_day[:, 1], gamma_tilde[:, 1], maxlags=5
    )
    reg_10 = run_directional_regression(
        r_on[:, 1], r_day[:, 0], gamma_tilde[:, 0], maxlags=5
    )

    # Step 4 — Launch break tests
    break_01 = run_launch_break_test(
        r_on[:, 0], r_day[:, 1], gamma_tilde[:, 1], launch_idx=launch_idx, maxlags=5
    )
    break_10 = run_launch_break_test(
        r_on[:, 1], r_day[:, 0], gamma_tilde[:, 0], launch_idx=launch_idx, maxlags=5
    )

    # Step 5 — Placebo ranking (use pair 0→1 break z-stat)
    placebo_rank = run_placebo_ranking(
        treated_z=break_01["z_break"],
        placebo_assets_r=placebo,
        gamma_t=gamma_tilde[:, 1],
        launch_idx=launch_idx,
        maxlags=5,
    )

    # Step 6 — Rolling estimation for pair 0→1
    rolling_df = run_rolling_korea(
        r_on=r_on[:, 0],
        r_sender=r_day[:, 1],
        gamma_t=gamma_tilde[:, 1],
        W=40,
        maxlags=5,
    )

    return {
        "korea_data": korea,
        "placebo_data": placebo,
        "regression_01": reg_01,
        "regression_10": reg_10,
        "break_01": break_01,
        "break_10": break_10,
        "placebo_ranking": placebo_rank,
        "rolling_df": rolling_df,
        "launch_idx": launch_idx,
        "T": T,
    }
