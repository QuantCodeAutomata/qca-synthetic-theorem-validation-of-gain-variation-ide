"""
US empirical study module (Experiment 5).

Note
----
Real US LETF data (MSTR, TSLA, NVDA, etc.) is not available for scripted
reproduction.  This module implements the methodology with **synthetic proxy
data** that mirrors the US panel structure: two three-asset complexes with
high intra-complex gain correlations (0.81–0.91), leverage multiples {2, 3},
a QQQ market-control series, and a leave-out control basket.

Public API
----------
generate_us_proxy_data
compute_gain_correlation
run_us_ordered_pair_regression
run_multiplicity_adjustment
compute_rolling_gram_condition
run_full_us_analysis
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Two complexes; assets within a complex share a common LETF-complex factor.
_COMPLEX_LABELS: List[List[str]] = [
    ["MSTR_proxy", "BTC_proxy", "COIN_proxy"],    # complex 1
    ["TSLA_proxy", "NVDA_proxy", "AAPL_proxy"],   # complex 2
]
_LEVERAGES: List[int] = [2, 3]   # one 2× and one 3× fund per asset
_TARGET_INTRA_CORR: float = 0.86  # target intra-complex gain correlation
_DELTA_TRUE: float = 0.40         # true within-complex cross-spillover
_Z_CRIT: float = 1.96


# ---------------------------------------------------------------------------
# 1. US proxy data generator
# ---------------------------------------------------------------------------

def generate_us_proxy_data(
    T: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate synthetic daily data for the US two-complex panel.

    Complex structure
    -----------------
    - Complex 1 (MSTR/BTC/COIN proxy): 3 assets, leverage {2, 3}
    - Complex 2 (TSLA/NVDA/AAPL proxy): 3 assets, leverage {2, 3}

    Gain correlations within each complex are set to ~0.86 (range 0.81–0.91).
    Cross-complex gain correlations are lower (~0.30).

    Parameters
    ----------
    T:
        Number of trading days.
    seed:
        RNG seed.

    Returns
    -------
    dict with keys:
        r_day       : (T, 6) intraday log-returns
        r_on        : (T, 6) overnight log-returns
        K_t         : (T, 6) raw rebalancing gains
        gamma_t     : (T, 6) normalised gains  γ = K / ADV
        gamma_lag   : (T, 6) one-period lagged gamma
        ADV         : (6,)   average daily volume (normalised)
        qqq         : (T,)   QQQ market-control series
        leave_out   : (T,)   leave-out basket (GOOGL/MSFT/AMZN proxy)
        asset_labels: list of str
        complex_ids : (6,) array of complex membership {0, 1}
        delta_true  : float
        gain_corr   : (6, 6) pairwise gain-correlation matrix
    """
    rng = np.random.default_rng(seed)
    n: int = 6

    asset_labels = _COMPLEX_LABELS[0] + _COMPLEX_LABELS[1]
    complex_ids = np.array([0, 0, 0, 1, 1, 1])

    # ------------------------------------------------------------------
    # Market factor (QQQ proxy)
    # ------------------------------------------------------------------
    sigma_mkt: float = 0.011
    mkt_factor = rng.standard_normal(T) * sigma_mkt

    # ------------------------------------------------------------------
    # Complex-specific factors
    # ------------------------------------------------------------------
    sigma_cpx: float = 0.010
    cpx_factor = rng.standard_normal((T, 2)) * sigma_cpx  # (T, 2 complexes)

    # ------------------------------------------------------------------
    # Intraday returns
    # ------------------------------------------------------------------
    sigma_idio: float = 0.018
    beta_mkt = np.array([1.4, 1.5, 1.3, 1.1, 1.2, 1.0])    # market betas
    beta_cpx = np.array([0.70, 0.65, 0.72, 0.60, 0.68, 0.55])  # complex betas

    r_day = np.empty((T, n))
    for k in range(n):
        c = complex_ids[k]
        r_day[:, k] = (
            beta_mkt[k] * mkt_factor
            + beta_cpx[k] * cpx_factor[:, c]
            + rng.standard_normal(T) * sigma_idio
        )

    # ------------------------------------------------------------------
    # ADV (normalised)
    # ------------------------------------------------------------------
    ADV = np.array([1.00, 0.85, 0.90, 1.10, 1.20, 1.05])

    # ------------------------------------------------------------------
    # Gain γ_{j,t} — direct AR(1) with intra-complex correlation
    # ------------------------------------------------------------------
    # Target: intra-complex corr(γ_j, γ_k) ≈ 0.86 (range 0.81–0.91).
    # We achieve this by decomposing γ into a shared complex component and
    # an idiosyncratic component; the relative weights set the correlation.
    #
    # The gain is scaled to be O(0.5) so that the product r_day * γ_tilde
    # has a comparable magnitude to the noise in r_on (≈ 0.007), giving
    # a detectable SNR without requiring enormous T.
    # ------------------------------------------------------------------
    mu_gamma: float = 0.50        # mean level of γ
    phi_gamma: float = 0.92       # AR(1) persistence

    # σ_cpx / σ_total determines intra-complex correlation ≈ (σ_cpx/σ_total)²
    # For ρ_target = 0.86 → σ_cpx/σ_total = sqrt(0.86) ≈ 0.927
    sigma_total: float = 0.18
    sigma_cpx: float = 0.927 * sigma_total      # shared within complex
    sigma_idio: float = float(np.sqrt(max(sigma_total**2 - sigma_cpx**2, 1e-8)))

    # Complex-level factor (shared within each complex)
    cpx_factor = np.zeros((T, 2))
    cpx_factor[0] = mu_gamma
    for t in range(1, T):
        cpx_factor[t] = (
            phi_gamma * cpx_factor[t - 1]
            + (1 - phi_gamma) * mu_gamma
            + rng.standard_normal(2) * sigma_cpx
        )

    # Per-asset idiosyncratic factor
    idio_factor = np.zeros((T, n))
    idio_factor[0] = 0.0
    for t in range(1, T):
        idio_factor[t] = phi_gamma * idio_factor[t - 1] + rng.standard_normal(n) * sigma_idio

    # Combine: γ_j = complex_j + idio_j (leverage scale via multiplier)
    leverage_scale = np.array([1.5, 1.0, 1.2, 1.5, 1.0, 1.2])  # per-asset
    gamma_t = np.empty((T, n))
    for k in range(n):
        c = int(complex_ids[k])
        gamma_t[:, k] = np.maximum(
            (cpx_factor[:, c] + idio_factor[:, k]) * leverage_scale[k],
            1e-4,
        )

    # K_t back-derived from normalised gain
    K_t = gamma_t * ADV[None, :]

    gamma_lag = np.zeros_like(gamma_t)
    gamma_lag[1:] = gamma_t[:-1]

    # Time-demean γ_lag per asset (removes collinearity in ordered-pair regressions)
    gamma_tilde_lag = gamma_lag - gamma_lag.mean(axis=0)[None, :]

    # ------------------------------------------------------------------
    # Leave-out control (GOOGL/MSFT/AMZN basket proxy)
    # ------------------------------------------------------------------
    sigma_ctrl: float = 0.009
    leave_out = 0.6 * mkt_factor + rng.standard_normal(T) * sigma_ctrl

    # QQQ
    qqq = mkt_factor + rng.standard_normal(T) * 0.003

    # ------------------------------------------------------------------
    # Overnight returns
    # r_on[i] = alpha + beta_own*r_day[i]
    #         + delta*r_day[j]*gamma_lag[j]  (j in same complex, j≠i)
    #         + market control
    #         + eta
    # ------------------------------------------------------------------
    sigma_eta: float = 0.007
    beta_mkt_on: float = 0.04
    beta_own: float = 0.05
    eta = rng.standard_normal((T, n)) * sigma_eta

    r_on = np.empty((T, n))
    for i in range(n):
        ci = complex_ids[i]
        cross = np.zeros(T)
        for j in range(n):
            if j != i and complex_ids[j] == ci:
                # Use demeaned gain so the structural SNR is well-defined
                cross += _DELTA_TRUE * r_day[:, j] * gamma_tilde_lag[:, j]
        r_on[:, i] = (
            0.0003
            + beta_own * r_day[:, i]
            + cross
            + beta_mkt_on * qqq
            + eta[:, i]
        )

    # Gain correlations reported on the raw (undemeaned) γ_lag series
    gain_corr = compute_gain_correlation(gamma_lag)

    return {
        "r_day": r_day,
        "r_on": r_on,
        "K_t": K_t,
        "gamma_t": gamma_t,
        "gamma_lag": gamma_lag,
        "gamma_tilde_lag": gamma_tilde_lag,
        "ADV": ADV,
        "qqq": qqq,
        "leave_out": leave_out,
        "asset_labels": asset_labels,
        "complex_ids": complex_ids,
        "delta_true": _DELTA_TRUE,
        "gain_corr": gain_corr,
        "T": T,
    }


# ---------------------------------------------------------------------------
# 2. Gain-correlation matrix
# ---------------------------------------------------------------------------

def compute_gain_correlation(gamma_t: np.ndarray) -> np.ndarray:
    """Return the pairwise Pearson correlation matrix of the gain series.

    Parameters
    ----------
    gamma_t:
        (T, n) normalised gain matrix.

    Returns
    -------
    (n, n) numpy array of correlations.
    """
    return np.corrcoef(gamma_t.T)


# ---------------------------------------------------------------------------
# 3. Ordered-pair regression
# ---------------------------------------------------------------------------

def run_us_ordered_pair_regression(
    r_receiver: np.ndarray,
    r_sender: np.ndarray,
    gamma_tilde_sender: np.ndarray,
    controls: np.ndarray,
    maxlags: int = 5,
) -> Dict[str, Any]:
    """OLS with HAC for one ordered (receiver, sender) pair.

    Model
    -----
    r_receiver = alpha + beta * r_sender
                       + delta * r_sender * gamma_tilde_sender
                       + controls @ gamma_ctrl
                       + eps

    Parameters
    ----------
    r_receiver:
        (T,) overnight return of the receiver.
    r_sender:
        (T,) intraday return of the sender.
    gamma_tilde_sender:
        (T,) one-period lagged normalised gain of the sender.
    controls:
        (T, k) control regressors (e.g. QQQ, leave-out basket).
    maxlags:
        NW bandwidth.

    Returns
    -------
    dict with coef_*, t_*, se_*, pval_delta, reject_delta.
    """
    T = len(r_receiver)
    ctrl = np.atleast_2d(controls)
    if ctrl.ndim == 1:
        ctrl = ctrl[:, None]

    X = np.column_stack(
        [np.ones(T), r_sender, r_sender * gamma_tilde_sender, ctrl]
    )

    res = OLS(r_receiver, X).fit()
    cov_nw = cov_hac(res, nlags=maxlags)
    se = np.sqrt(np.diag(cov_nw))

    coef_alpha = float(res.params[0])
    coef_beta = float(res.params[1])
    coef_delta = float(res.params[2])
    t_alpha = float(res.params[0] / se[0]) if se[0] > 0 else 0.0
    t_beta = float(res.params[1] / se[1]) if se[1] > 0 else 0.0
    t_delta = float(res.params[2] / se[2]) if se[2] > 0 else 0.0
    se_delta = float(se[2])
    pval_delta = float(2.0 * _norm.sf(abs(t_delta)))

    return {
        "coef_alpha": coef_alpha,
        "coef_beta": coef_beta,
        "coef_delta": coef_delta,
        "t_alpha": t_alpha,
        "t_beta": t_beta,
        "t_delta": t_delta,
        "se_delta": se_delta,
        "pval_delta": pval_delta,
        "reject_delta": bool(abs(t_delta) > _Z_CRIT),
        "nobs": T,
    }


# ---------------------------------------------------------------------------
# 4. Multiplicity adjustment
# ---------------------------------------------------------------------------

def run_multiplicity_adjustment(
    pvalues_dict: Dict[str, float],
    method: str = "bh",
) -> Dict[str, Any]:
    """Benjamini-Hochberg (BH) or Holm multiple-testing correction.

    Parameters
    ----------
    pvalues_dict:
        Mapping from pair label to raw p-value.
    method:
        'bh' for Benjamini-Hochberg FDR, 'holm' for Holm-Bonferroni FWER.

    Returns
    -------
    dict with keys: adjusted_pvalues (dict), rejected (dict), method, n_tests.
    """
    labels = list(pvalues_dict.keys())
    pvals = np.array([pvalues_dict[lbl] for lbl in labels])
    n = len(pvals)

    if method == "bh":
        # Benjamini-Hochberg
        order = np.argsort(pvals)
        ranks = np.arange(1, n + 1)
        adj = np.empty(n)
        adj[order] = pvals[order] * n / ranks
        # Enforce monotonicity (min from right)
        for k in range(n - 2, -1, -1):
            adj[order[k]] = min(adj[order[k]], adj[order[k + 1]])
        adj = np.minimum(adj, 1.0)
    elif method == "holm":
        # Holm-Bonferroni
        order = np.argsort(pvals)
        adj = np.empty(n)
        running_max = 0.0
        for rank, idx in enumerate(order):
            p_adj = pvals[idx] * (n - rank)
            running_max = max(running_max, p_adj)
            adj[idx] = min(running_max, 1.0)
    else:
        raise ValueError(f"method must be 'bh' or 'holm', got '{method}'.")

    alpha: float = 0.05
    rejected = {lbl: bool(adj[k] < alpha) for k, lbl in enumerate(labels)}
    adjusted_pvalues = {lbl: float(adj[k]) for k, lbl in enumerate(labels)}

    return {
        "adjusted_pvalues": adjusted_pvalues,
        "rejected": rejected,
        "method": method,
        "n_tests": n,
        "n_rejected": int(sum(rejected.values())),
    }


# ---------------------------------------------------------------------------
# 5. Rolling Gram-matrix condition number
# ---------------------------------------------------------------------------

def compute_rolling_gram_condition(
    gamma_t: np.ndarray,
    W: int = 250,
) -> pd.Series:
    """Rolling condition number of the gain Gram matrix G = Γ'Γ / W.

    Parameters
    ----------
    gamma_t:
        (T, n) normalised gain matrix.
    W:
        Rolling window length.

    Returns
    -------
    pd.Series indexed 0…T-1 (NaN for t < W-1).
    """
    T, n = gamma_t.shape
    kappa = np.full(T, np.nan)

    for t in range(W - 1, T):
        G_win = gamma_t[t - W + 1 : t + 1]   # (W, n)
        G = G_win.T @ G_win / W
        sv = np.linalg.svd(G, compute_uv=False)
        sv = sv[sv > 1e-12]
        kappa[t] = sv[0] / sv[-1] if len(sv) > 1 else 1.0

    return pd.Series(kappa, name="kappa_G")


# ---------------------------------------------------------------------------
# 6. Full orchestration
# ---------------------------------------------------------------------------

def run_full_us_analysis(seed: int = 42) -> Dict[str, Any]:
    """Orchestrate the complete US panel analysis for Experiment 5.

    Steps
    -----
    1. Generate US proxy data.
    2. Compute gain-correlation matrix.
    3. Run ordered-pair regressions for all within-complex pairs.
    4. Collect raw p-values and apply BH and Holm corrections.
    5. Compute rolling kappa(G) series.

    Returns
    -------
    dict with all sub-results needed by exp/run_exp5.py.
    """
    # Step 1 — US proxy data
    us = generate_us_proxy_data(T=500, seed=seed)
    r_day = us["r_day"]
    r_on = us["r_on"]
    gamma_lag = us["gamma_lag"]
    gamma_tilde_lag = us["gamma_tilde_lag"]  # demeaned gain for regressions
    qqq = us["qqq"]
    leave_out = us["leave_out"]
    complex_ids = us["complex_ids"]
    asset_labels = us["asset_labels"]
    T = us["T"]

    # Step 2 — Gain correlations (on raw γ_lag to reflect true intra-complex ρ)
    gain_corr = us["gain_corr"]

    # Step 3 — Within-complex ordered-pair regressions (demeaned gain)
    n = r_day.shape[1]
    controls = np.column_stack([qqq, leave_out])  # (T, 2)
    pair_results: Dict[str, Any] = {}
    pvalues_raw: Dict[str, float] = {}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if complex_ids[i] != complex_ids[j]:
                continue   # only within-complex pairs
            lbl = f"{asset_labels[i]}_recv_{asset_labels[j]}_send"
            res = run_us_ordered_pair_regression(
                r_on[:, i],
                r_day[:, j],
                gamma_tilde_lag[:, j],   # demeaned gain for identification
                controls,
                maxlags=5,
            )
            pair_results[lbl] = res
            pvalues_raw[lbl] = res["pval_delta"]

    # Step 4 — Multiplicity adjustment
    bh_results = run_multiplicity_adjustment(pvalues_raw, method="bh")
    holm_results = run_multiplicity_adjustment(pvalues_raw, method="holm")

    # Step 5 — Rolling kappa(G) on demeaned gains
    rolling_kappa = compute_rolling_gram_condition(gamma_tilde_lag, W=250)

    return {
        "us_data": us,
        "gain_corr": gain_corr,
        "pair_results": pair_results,
        "pvalues_raw": pvalues_raw,
        "bh_adjustment": bh_results,
        "holm_adjustment": holm_results,
        "rolling_kappa": rolling_kappa,
        "T": T,
    }
