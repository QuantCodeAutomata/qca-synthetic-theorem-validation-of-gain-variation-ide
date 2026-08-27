"""
Identification methods for the LETF rebalancing spillover model.

Contents
--------
- Algorithm 1 : gain-interaction OLS with Newey-West HAC inference
- Level benchmark  : OLS ignoring the gain interaction term
- Granger benchmark: bivariate Granger-causality test
- VR benchmark     : variance-ratio test
- Theorem diagnostics (Th1, Th2, Th3)
- Gain-strength sweep
- RMSE-rate experiment
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac
from statsmodels.tsa.stattools import grangercausalitytests

from src.dgp import (
    SCENARIOS,
    compute_kappa_G,
    compute_lambda_min_Q,
    generate_rmse_rate_scenario,
    generate_scenario,
    generate_strength_sweep,
)

_ALPHA: float = 0.05
_Z_CRIT: float = 1.96


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _nw_tstat(y: np.ndarray, X: np.ndarray, maxlags: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS with Newey-West HAC; returns (params, t_stats, se)."""
    res = OLS(y, X).fit()
    cov_nw = cov_hac(res, nlags=maxlags)
    se = np.sqrt(np.diag(cov_nw))
    t = res.params / se
    return res.params, t, se


def _ordered_pairs(n: int) -> List[Tuple[int, int]]:
    """All ordered (receiver, sender) pairs with receiver != sender."""
    return [(i, j) for i in range(n) for j in range(n) if i != j]


# ---------------------------------------------------------------------------
# Algorithm 1 — gain-interaction OLS
# ---------------------------------------------------------------------------

def run_algorithm1(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Algorithm 1: identification via gain-interaction regression.

    For each ordered pair (i, j) regresses:

        r_on[i] = alpha + beta*r_day[j]
                         + delta*r_day[j]*gamma_tilde[j]
                         + beta_own*r_day[i] + eps

    where gamma_tilde = gamma_lag − mean(gamma_lag) is the demeaned
    normalised gain.  Demeaning removes the near-collinearity between
    r_day[j] and r_day[j]*gamma_lag[j] that would otherwise arise from
    the large positive mean of γ.

    Returns
    -------
    dict with:
        pairs_results : list of per-pair dicts (delta_hat, t_delta, reject, …)
        power / size  : float  (averaged over pairs; 'power' when delta_true!=0,
                                'size' when delta_true==0)
        rmse_delta    : float
        kappa_G       : float
        lambda_min_Q  : float
    """
    r_day = data["r_day"]
    r_on = data["r_on"]
    gamma_tilde = data["gamma_tilde"]
    delta_true: float = data["delta_true"]
    T, n = r_day.shape

    pairs = _ordered_pairs(n)
    pairs_results: List[Dict[str, Any]] = []

    for i, j in pairs:
        y = r_on[:, i]
        x1 = r_day[:, j]
        x2 = r_day[:, j] * gamma_tilde[:, j]
        x3 = r_day[:, i]          # own-asset control
        X = np.column_stack([np.ones(T), x1, x2, x3])

        params, t_stat, se = _nw_tstat(y, X, maxlags)
        delta_hat = params[2]
        t_delta = t_stat[2]

        pairs_results.append(
            {
                "pair": (i, j),
                "delta_hat": delta_hat,
                "t_delta": t_delta,
                "se_delta": se[2],
                "beta_hat": params[1],
                "reject": bool(abs(t_delta) > _Z_CRIT),
                "delta_true": delta_true,
            }
        )

    rejections = [r["reject"] for r in pairs_results]
    delta_hats = np.array([r["delta_hat"] for r in pairs_results])
    rmse = float(np.sqrt(np.mean((delta_hats - delta_true) ** 2)))

    return {
        "pairs_results": pairs_results,
        "power_or_size": float(np.mean(rejections)),
        "rmse_delta": rmse,
        "kappa_G": data["kappa_G"],
        "lambda_min_Q": compute_lambda_min_Q(r_day, gamma_tilde),
        "delta_true": delta_true,
    }


# ---------------------------------------------------------------------------
# Level benchmark
# ---------------------------------------------------------------------------

def run_level_benchmark(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Level benchmark: OLS without the gain-interaction term.

    Model: r_on[i] = alpha + beta*r_day[j] + beta_own*r_day[i] + eps
    Test H0: beta=0 (no directional link).
    """
    r_day = data["r_day"]
    r_on = data["r_on"]
    delta_true: float = data["delta_true"]
    T, n = r_day.shape

    pairs = _ordered_pairs(n)
    rejections = []
    for i, j in pairs:
        y = r_on[:, i]
        X = np.column_stack([np.ones(T), r_day[:, j], r_day[:, i]])
        _, t_stat, _ = _nw_tstat(y, X, maxlags)
        rejections.append(abs(t_stat[1]) > _Z_CRIT)

    return {
        "power_or_size": float(np.mean(rejections)),
        "delta_true": delta_true,
    }


# ---------------------------------------------------------------------------
# Granger benchmark
# ---------------------------------------------------------------------------

def run_granger_benchmark(
    data: Dict[str, Any],
    maxlags: int = 5,
) -> Dict[str, Any]:
    """Bivariate Granger-causality benchmark.

    Tests whether r_day[j] Granger-causes r_on[i] for each pair (i, j).
    """
    r_day = data["r_day"]
    r_on = data["r_on"]
    delta_true: float = data["delta_true"]
    T, n = r_day.shape

    pairs = _ordered_pairs(n)
    rejections = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, j in pairs:
            ts = np.column_stack([r_on[:, i], r_day[:, j]])
            try:
                gc = grangercausalitytests(ts, maxlag=maxlags, verbose=False)
                pvals = [gc[lag][0]["ssr_ftest"][1] for lag in gc]
                min_pval = min(pvals)
            except Exception:
                min_pval = 1.0
            rejections.append(min_pval < _ALPHA)

    return {
        "power_or_size": float(np.mean(rejections)),
        "delta_true": delta_true,
    }


# ---------------------------------------------------------------------------
# VR (Variance-Ratio) benchmark
# ---------------------------------------------------------------------------

def run_vr_benchmark(
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """Variance-ratio benchmark.

    For each asset i, tests whether the overnight-to-intraday variance ratio
    differs significantly from a null benchmark using a z-test.
    The ratio inflates when spillover is present (delta!=0) because the cross
    term adds variance to r_on.
    """
    r_day = data["r_day"]
    r_on = data["r_on"]
    delta_true: float = data["delta_true"]
    T, n = r_day.shape

    rejections = []
    for i in range(n):
        var_on = float(np.var(r_on[:, i], ddof=1))
        var_day = float(np.var(r_day[:, i], ddof=1))
        ratio = var_on / var_day
        # Asymptotic null: ratio ~ N(mu_0, sigma_0^2) with mu_0 ~ 0.44 (empirical null)
        mu_0, sigma_0 = 0.44, 0.06
        z = (ratio - mu_0) / (sigma_0 / np.sqrt(T))
        rejections.append(abs(z) > _Z_CRIT)

    return {
        "power_or_size": float(np.mean(rejections)),
        "delta_true": delta_true,
    }


# ---------------------------------------------------------------------------
# Theorem diagnostics
# ---------------------------------------------------------------------------

def run_theorem_diagnostics(data: Dict[str, Any], maxlags: int = 5) -> Dict[str, Any]:
    """Run Theorem 1-3 diagnostic checks on one MC path.

    Th1 — Gain-variation (identification condition):
        kappa_G < threshold  →  identification is feasible.

    Th2 — Rank condition:
        lambda_min_Q > 0  →  full-rank moment matrix.

    Th3 — NW inference coverage:
        Simulate 500 null-paths, record empirical size of NW t-test.

    Returns a dict of diagnostic scalars.
    """
    r_day = data["r_day"]
    gamma_tilde = data["gamma_tilde"]
    T = data["T"]
    delta_true = data["delta_true"]
    n = r_day.shape[1]

    kappa_G = compute_kappa_G(gamma_tilde)
    lambda_min_Q = compute_lambda_min_Q(r_day, gamma_tilde)

    # Th1: identification feasible if kappa_G is finite and not extreme
    th1_pass = bool(np.isfinite(kappa_G) and kappa_G < 1e4)

    # Th2: rank condition
    th2_pass = bool(lambda_min_Q > 1e-8)

    # Th3: empirical size under H0 (small simulation using current data variance)
    rng = np.random.default_rng(0)
    n_sim = 200
    th3_rejects = []
    sigma_eta_hat = float(np.std(data["r_on"]))
    for _ in range(n_sim):
        eta = rng.standard_normal((T, n)) * sigma_eta_hat
        y_null = eta[:, 0]
        X = np.column_stack(
            [np.ones(T), r_day[:, 1], r_day[:, 1] * gamma_tilde[:, 1], r_day[:, 0]]
        )
        _, t_stat, _ = _nw_tstat(y_null, X, maxlags)
        th3_rejects.append(abs(t_stat[2]) > _Z_CRIT)
    th3_size = float(np.mean(th3_rejects))

    return {
        "kappa_G": kappa_G,
        "lambda_min_Q": lambda_min_Q,
        "th1_pass": th1_pass,
        "th2_pass": th2_pass,
        "th3_empirical_size": th3_size,
        "th3_pass": bool(abs(th3_size - _ALPHA) < 0.03),
        "delta_true": delta_true,
        "T": T,
    }


# ---------------------------------------------------------------------------
# Gain-strength sweep
# ---------------------------------------------------------------------------

def run_gain_strength_sweep(
    rho_targets: List[float],
    T: int = 1000,
    n_paths: int = 200,
    maxlags: int = 5,
    base_seed: int = 0,
) -> pd.DataFrame:
    """For each rho, estimate power of Algorithm 1 over n_paths MC paths."""
    rows = []
    for rho in rho_targets:
        powers = []
        for path in range(n_paths):
            d = generate_strength_sweep(rho=rho, T=T, seed=base_seed + path)
            res = run_algorithm1(d, maxlags=maxlags)
            powers.append(res["power_or_size"])
        rows.append(
            {
                "rho": rho,
                "power_mean": float(np.mean(powers)),
                "power_se": float(np.std(powers) / np.sqrt(n_paths)),
                "n_paths": n_paths,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# RMSE-rate experiment
# ---------------------------------------------------------------------------

def run_rmse_rate_experiment(
    T_values: List[int],
    n_reps: int = 120,
    maxlags: int = 5,
    base_seed: int = 10_000,
) -> pd.DataFrame:
    """RMSE of delta-hat as a function of T (parametric 1/sqrt(T) rate check)."""
    rows = []
    for T in T_values:
        rmse_vals = []
        for rep in range(n_reps):
            d = generate_rmse_rate_scenario(T=T, seed=base_seed + rep)
            res = run_algorithm1(d, maxlags=maxlags)
            rmse_vals.append(res["rmse_delta"])
        arr = np.array(rmse_vals)
        rows.append(
            {
                "T": T,
                "rmse_mean": float(arr.mean()),
                "rmse_se": float(arr.std() / np.sqrt(n_reps)),
                "rmse_log": float(np.log(arr.mean())),
                "log_T": float(np.log(T)),
            }
        )
    df = pd.DataFrame(rows)
    # OLS slope of log(RMSE) on log(T) → should be ~ -0.5
    slope = float(
        np.polyfit(df["log_T"].values, df["rmse_log"].values, 1)[0]
    )
    df["ols_slope"] = slope
    return df


# ---------------------------------------------------------------------------
# Full Monte-Carlo sweep over all scenarios
# ---------------------------------------------------------------------------

def run_mc_sweep(
    scenario: str,
    n_paths: int = 200,
    T: int = 1000,
    maxlags: int = 5,
    base_seed: int = 0,
) -> Dict[str, Any]:
    """Run n_paths MC paths for one scenario; collect power/size/RMSE statistics."""
    alg1_pow, level_pow, granger_pow, vr_pow = [], [], [], []
    rmse_vals, kappa_g_vals, lmq_vals = [], [], []

    for path in range(n_paths):
        d = generate_scenario(scenario, T=T, seed=base_seed + path)

        r1 = run_algorithm1(d, maxlags=maxlags)
        r2 = run_level_benchmark(d, maxlags=maxlags)
        r3 = run_granger_benchmark(d, maxlags=maxlags)
        r4 = run_vr_benchmark(d)

        alg1_pow.append(r1["power_or_size"])
        level_pow.append(r2["power_or_size"])
        granger_pow.append(r3["power_or_size"])
        vr_pow.append(r4["power_or_size"])
        rmse_vals.append(r1["rmse_delta"])
        kappa_g_vals.append(r1["kappa_G"])
        lmq_vals.append(r1["lambda_min_Q"])

    delta_true = SCENARIOS[scenario]["delta_true"]
    label = "power" if delta_true != 0 else "size"

    def _stats(v: list) -> Dict[str, float]:
        a = np.array(v)
        return {"mean": float(a.mean()), "se": float(a.std() / np.sqrt(len(a)))}

    return {
        "scenario": scenario,
        "delta_true": delta_true,
        "metric_label": label,
        "alg1": _stats(alg1_pow),
        "level": _stats(level_pow),
        "granger": _stats(granger_pow),
        "vr": _stats(vr_pow),
        "rmse": _stats(rmse_vals),
        "kappa_G": _stats(kappa_g_vals),
        "lambda_min_Q": _stats(lmq_vals),
        "n_paths": n_paths,
    }


# ---------------------------------------------------------------------------
# Network-model identification helpers (sparse Phi, discrete gains)
# ---------------------------------------------------------------------------

from typing import NamedTuple


class Theorem1Result(NamedTuple):
    varies: bool
    kappa_G: float
    lambda_min: float


def standardize_gains(gains: np.ndarray) -> np.ndarray:
    """Standardize gains column-wise: subtract mean and divide by std.

    Columns with zero standard deviation are left at zero.
    """
    mu = gains.mean(axis=0)
    sd = gains.std(axis=0)
    out = np.zeros_like(gains, dtype=float)
    for j in range(gains.shape[1]):
        if sd[j] > 1e-12:
            out[:, j] = (gains[:, j] - mu[j]) / sd[j]
    return out


def gain_gram(gains: np.ndarray) -> np.ndarray:
    """Compute normalised Gram matrix G = gains.T @ gains / T, shape (n, n)."""
    T = gains.shape[0]
    return gains.T @ gains / T


def kappa_G(gains: np.ndarray) -> float:
    """Condition number of the Gram matrix of the standardized gains.

    Returns np.inf when G is rank-deficient (any singular value < 1e-10).
    """
    std_g = standardize_gains(gains)
    G = gain_gram(std_g)
    n = G.shape[0]
    sv = np.linalg.svd(G, compute_uv=False)
    if sv[-1] < 1e-10 or len(sv) < n:
        return np.inf
    return float(sv[0] / sv[-1])


def lambda_min_Q(gains: np.ndarray) -> float:
    """Minimum eigenvalue of the Gram matrix of the standardized gains."""
    std_g = standardize_gains(gains)
    G = gain_gram(std_g)
    ev = np.linalg.eigvalsh(G)
    return float(ev.min())


def check_theorem1(gains: np.ndarray, threshold: float = 1e-6) -> Theorem1Result:
    """Check the Theorem 1 gain-variation identification condition.

    Returns a Theorem1Result with:
    - varies : True iff every column of gains has std > threshold
    - kappa_G : condition number of the Gram matrix of standardized gains
    - lambda_min : smallest eigenvalue of that Gram matrix
    """
    col_stds = gains.std(axis=0)
    varies = bool(np.all(col_stds > threshold))
    kg = kappa_G(gains)
    lm = lambda_min_Q(gains)
    return Theorem1Result(varies=varies, kappa_G=kg, lambda_min=lm)


def jacobian(
    Phi: np.ndarray,
    gains: np.ndarray,
    r1: np.ndarray,
) -> np.ndarray:
    """Return the n²×n² Jacobian J = kron(G, R) of the moment conditions w.r.t. vec(Phi).

    G = gain Gram of standardized gains (n×n).
    R = sample covariance of r1 (n×n).
    Full column rank iff G and R are both full rank.
    """
    std_g = standardize_gains(gains)
    G = gain_gram(std_g)
    T = r1.shape[0]
    R = r1.T @ r1 / T
    return np.kron(G, R)


def derivative_slab(gains: np.ndarray, k: int) -> np.ndarray:
    """Return the k-th slab of the gain Jacobian tensor.

    Defined as the outer product of the demeaned k-th gain column with itself,
    normalised by T.  This matrix is exactly rank 1 for any gains.
    Shape: (T, T).
    """
    g = gains[:, k]
    g_dm = g - g.mean()
    return np.outer(g_dm, g_dm) / len(g)

