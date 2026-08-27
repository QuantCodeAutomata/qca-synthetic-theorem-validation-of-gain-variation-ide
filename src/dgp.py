"""
Data generating process (DGP) for LETF rebalancing spillover experiments.

Model overview
--------------
- r_day[j, t]  : intraday log-return of asset j on day t
- r_on[i, t]   : overnight log-return of asset i on day t
- K_j[t]       : cumulative gain from LETF rebalancing linked to asset j
                  K_{j,t} = sum_f  A_{f,t} * (m_f^2 - m_f)
- gamma_j[t]   : normalised gain  gamma_{j,t} = K_{j,t} / ADV_j

Transmission model
------------------
r_on[i, t] = alpha_i
            + beta_own * r_day[i, t]
            + sum_{j != i} (delta * r_day[j, t] * gamma_lag[j, t])
            + eta_i[t]

where gamma_lag[j, t] = gamma[j, t-1].
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Scenario catalogue
# ---------------------------------------------------------------------------

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "A":  {"leverages": [2, 3, 2, 3], "rho": 0.30, "delta_true": 0.50, "spillover": True},
    "A2": {"leverages": [2, 2, 2, 2], "rho": 0.30, "delta_true": 0.50, "spillover": True},
    "B":  {"leverages": [3, 3, 3, 3], "rho": 0.30, "delta_true": 0.50, "spillover": True},
    "C":  {"leverages": [2, 3, 2, 3], "rho": 0.15, "delta_true": 0.50, "spillover": True},
    "D":  {"leverages": [2, 3, 2, 3], "rho": 0.30, "delta_true": 0.00, "spillover": False},
}


# ---------------------------------------------------------------------------
# Core DGP
# ---------------------------------------------------------------------------

def generate_scenario(
    name: str,
    T: int = 1000,
    seed: Optional[int] = None,
    **overrides: Any,
) -> Dict[str, Any]:
    """Generate one Monte Carlo path for the named scenario.

    Parameters
    ----------
    name:
        One of 'A', 'A2', 'B', 'C', 'D'.
    T:
        Number of trading days.
    seed:
        RNG seed for reproducibility.
    **overrides:
        Override any scenario parameter (e.g. ``rho=0.15``, ``delta_true=0``).

    Returns
    -------
    dict with keys:
        r_day      : (T, n) intraday log-returns
        r_on       : (T, n) overnight log-returns
        K_t        : (T, n) raw rebalancing gain
        gamma_t    : (T, n) gain-to-ADV ratio
        gamma_lag  : (T, n) one-period lagged gamma
        ADV        : (n,) average daily volume (normalised)
        beta_true  : scalar own-asset coefficient
        delta_true : scalar cross-asset spillover coefficient
        leverages  : list of leverage multiples
        rho        : gain-strength parameter
        kappa_G    : condition number of gain Gram matrix
        scenario   : scenario name
        T          : sample size
    """
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Choose from {list(SCENARIOS)}.")

    params: Dict[str, Any] = {**SCENARIOS[name], **overrides}
    leverages: List[int] = params["leverages"]
    rho: float = params["rho"]
    delta_true: float = params["delta_true"]
    n: int = len(leverages)

    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Common factor → intraday returns
    # ------------------------------------------------------------------
    sigma_F: float = 0.012
    F = rng.standard_normal(T) * sigma_F

    loads = np.linspace(0.75, 0.55, n)           # factor loadings
    sigma_idio: float = 0.015
    eps_day = rng.standard_normal((T, n)) * sigma_idio
    r_day = F[:, None] * loads[None, :] + eps_day   # (T, n)

    # ------------------------------------------------------------------
    # 2. Average daily volume (normalised units)
    # ------------------------------------------------------------------
    ADV = np.array([1.0, 1.2, 0.9, 1.1][:n])

    # ------------------------------------------------------------------
    # 3. Normalised gain  γ_{j,t}  — direct AR(1) parametrisation
    #
    # The true gain from LETF rebalancing is positive and persistent.
    # We parametrise it directly as an AR(1) so that its scale is
    # controlled by rho (gain-strength parameter) rather than the tiny
    # product (AUM × realised-variance).
    #
    # Leverage multiples enter via a leverage_scale factor: assets with a
    # 3× LETF have (3²−3)/(2²−2) = 3 times the base gain.
    # ------------------------------------------------------------------
    gain_factors = np.array([m ** 2 - m for m in leverages], dtype=float)
    base_gain: float = float(min(gain_factors))                # normalise to min
    leverage_scale = gain_factors / base_gain                  # (n,)

    mu_gamma: float = 0.40                  # baseline mean level of γ
    phi_gamma: float = 0.85                 # AR(1) persistence
    sigma_gamma_innov: float = max(rho, 0.05)  # innovation σ = gain-strength

    gamma_t = np.empty((T, n))
    gamma_t[0] = mu_gamma * leverage_scale
    for t in range(1, T):
        innov = rng.standard_normal(n) * sigma_gamma_innov
        gamma_t[t] = (
            phi_gamma * gamma_t[t - 1]
            + (1.0 - phi_gamma) * mu_gamma * leverage_scale
            + innov
        )
    gamma_t = np.maximum(gamma_t, 1e-6)    # keep γ positive

    # K_t is back-derived from the normalised gain
    K_t = gamma_t * ADV[None, :]           # (T, n)

    # One-period lag
    gamma_lag = np.zeros_like(gamma_t)
    gamma_lag[1:] = gamma_t[:-1]

    # Time-demean γ_lag per asset — removes collinearity between r_day
    # and r_day*γ when γ has a large non-zero mean.
    gamma_tilde = gamma_lag - gamma_lag.mean(axis=0)[None, :]  # (T, n)

    # ------------------------------------------------------------------
    # 4. Overnight returns — use demeaned gain in the structural model
    # ------------------------------------------------------------------
    beta_own: float = 0.05
    sigma_eta: float = 0.008
    eta = rng.standard_normal((T, n)) * sigma_eta

    r_on = np.empty((T, n))
    for i in range(n):
        cross_effect = np.zeros(T)
        for j in range(n):
            if j != i:
                cross_effect += delta_true * r_day[:, j] * gamma_tilde[:, j]
        r_on[:, i] = 0.001 + beta_own * r_day[:, i] + cross_effect + eta[:, i]

    # ------------------------------------------------------------------
    # 5. Gram-matrix condition number of demeaned gains
    # ------------------------------------------------------------------
    kappa_G = _gram_condition_number(gamma_tilde)

    return {
        "r_day": r_day,
        "r_on": r_on,
        "K_t": K_t,
        "gamma_t": gamma_t,
        "gamma_lag": gamma_lag,
        "gamma_tilde": gamma_tilde,
        "ADV": ADV,
        "beta_true": beta_own,
        "delta_true": delta_true,
        "leverages": leverages,
        "rho": rho,
        "kappa_G": kappa_G,
        "scenario": name,
        "T": T,
    }


# ---------------------------------------------------------------------------
# RMSE-rate experiment helper
# ---------------------------------------------------------------------------

def generate_rmse_rate_scenario(
    T: int,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Scenario A data at a custom sample size T (for RMSE-rate experiment)."""
    return generate_scenario("A", T=T, seed=seed)


# ---------------------------------------------------------------------------
# Gain-strength sweep helper
# ---------------------------------------------------------------------------

def generate_strength_sweep(
    rho: float,
    T: int = 1000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Scenario A data at a custom gain-strength rho."""
    return generate_scenario("A", T=T, seed=seed, rho=rho)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _gram_condition_number(gamma: np.ndarray) -> float:
    """Condition number of the normalised Gram matrix G = gamma' gamma / T."""
    T = gamma.shape[0]
    G = gamma.T @ gamma / T
    sv = np.linalg.svd(G, compute_uv=False)
    sv = sv[sv > 1e-12]
    if len(sv) == 0:
        return np.inf
    return float(sv[0] / sv[-1])


def compute_kappa_G(gamma: np.ndarray) -> float:
    """Public alias for the Gram-matrix condition number."""
    return _gram_condition_number(gamma)


def compute_lambda_min_Q(r_day: np.ndarray, gamma_tilde: np.ndarray) -> float:
    """Minimum eigenvalue of the stacked regressor moment matrix.

    The regressor matrix X has columns [r_day_j, r_day_j * gamma_tilde_j] for
    every asset j; lambda_min(X'X / T) controls the identification strength.
    Uses the demeaned gain gamma_tilde to avoid near-singularity from the
    constant level of γ.
    """
    T, n = r_day.shape
    cols = []
    for j in range(n):
        cols.append(r_day[:, j])
        cols.append(r_day[:, j] * gamma_tilde[:, j])
    X = np.column_stack(cols)
    ev = np.linalg.eigvalsh(X.T @ X / T)
    return float(ev.min())


# ---------------------------------------------------------------------------
# Network-model DGP (sparse Phi, discrete gains in {0.5, 1.0, 1.5})
# ---------------------------------------------------------------------------

GAIN_VALUES: np.ndarray = np.array([0.5, 1.0, 1.5])
_NETWORK_SCENARIOS: tuple = ("A", "A2", "B", "C", "D")


def build_sparse_phi_structure(
    n: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Return n×n nonneg Phi with diagonal=0 and exactly min(4, n*(n-1)) nonzero
    off-diagonal entries, scaled so rho(Phi)*max(GAIN_VALUES) < 0.9.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    Phi = np.zeros((n, n))
    off_diag = [(i, j) for i in range(n) for j in range(n) if i != j]
    if not off_diag:
        return Phi
    n_fill = min(4, len(off_diag))
    chosen = rng.choice(len(off_diag), size=n_fill, replace=False)
    for k in chosen:
        i, j = off_diag[k]
        Phi[i, j] = rng.uniform(0.1, 0.3)
    # Guarantee rho(Phi @ diag(g)) < 1 for all g in GAIN_VALUES using the
    # L-infinity norm bound: rho(A) <= max_row_sum(A).
    # Target: max_row_sum(Phi) * max(GAIN_VALUES) <= 0.75.
    target_row_max = 0.75 / float(GAIN_VALUES.max())   # 0.5 for gains up to 1.5
    row_sums = Phi.sum(axis=1)
    max_row = float(row_sums.max())
    if max_row > target_row_max:
        Phi = Phi * (target_row_max / max_row)
    return Phi


def generate_gains_scenarios(
    scenario: str,
    n: int = 3,
    T: int = 200,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Return T×n gains matrix; every entry ∈ GAIN_VALUES = {0.5, 1.0, 1.5}.

    Scenarios
    ---------
    A  : all nodes share the same draw each period (perfectly correlated columns)
    A2 : each node draws independently (independent columns)
    B  : constant gains — all 1.0
    C  : two nodes vary together; remaining are constant at 1.0
    D  : independent draws biased toward 1.0 (probs 0.1/0.8/0.1)
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if scenario == "A":
        common = rng.choice(GAIN_VALUES, size=T)
        return np.tile(common[:, None], (1, n))
    if scenario == "A2":
        return rng.choice(GAIN_VALUES, size=(T, n))
    if scenario == "B":
        return np.ones((T, n))
    if scenario == "C":
        gains = np.ones((T, n))
        common = rng.choice(GAIN_VALUES, size=T)
        gains[:, 0] = common
        if n > 1:
            gains[:, 1] = common
        return gains
    if scenario == "D":
        return rng.choice(GAIN_VALUES, size=(T, n), p=np.array([0.1, 0.8, 0.1]))
    raise ValueError(f"Unknown network scenario {scenario!r}; choose from {_NETWORK_SCENARIOS}")


def generate_r1(
    n: int,
    T: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate fundamental shocks r1 with shape (T, n) ~ N(0, I)."""
    if rng is None:
        rng = np.random.default_rng(0)
    return rng.standard_normal((T, n))


def generate_network_path(
    scenario: str,
    n: int = 3,
    T: int = 200,
    Phi: Optional[np.ndarray] = None,
    sigma_v: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Generate one equilibrium path in the sparse network model.

    Equilibrium:  r2_t = (I - L_t)^{-1} (L_t r1_t + v_t),
    where L_t = Phi @ diag(gains_t).

    Returns
    -------
    dict with keys: gains, r1, r2, v, Phi.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if Phi is None:
        Phi = build_sparse_phi_structure(
            n, rng=np.random.default_rng(int(rng.integers(10_000)))
        )
    gains = generate_gains_scenarios(scenario, n, T, rng)
    r1 = rng.standard_normal((T, n))
    v = rng.standard_normal((T, n)) * sigma_v
    r2 = np.zeros((T, n))
    eye = np.eye(n)
    for t in range(T):
        L_t = Phi @ np.diag(gains[t])
        r2[t] = np.linalg.solve(eye - L_t, L_t @ r1[t] + v[t])
    return {"gains": gains, "r1": r1, "r2": r2, "v": v, "Phi": Phi}


def rate_experiment_data(
    n: int = 3,
    T_vals: tuple = (100, 200, 500),
    reps: int = 10,
    scenario: str = "A",
    rng: Optional[np.random.Generator] = None,
) -> Dict[int, List[Dict[str, Any]]]:
    """Return dict[T → list of *reps* generate_network_path results] for rate experiments."""
    if rng is None:
        rng = np.random.default_rng(0)
    return {
        T: [generate_network_path(scenario, n=n, T=T, rng=rng) for _ in range(reps)]
        for T in T_vals
    }

