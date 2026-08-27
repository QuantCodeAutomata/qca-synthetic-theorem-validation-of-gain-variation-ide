"""
Rolling sequential monitor for LETF spillover structural-break detection.

The monitor maintains a rolling window of W days, re-estimates the delta
coefficient at each step, and triggers an alarm when the Newey-West t-statistic
exceeds a threshold for k consecutive evaluation steps.

Alarm rules
-----------
Each alarm rule is a (threshold c, consecutive count k) pair.
Alarm fires at step s if |z_t| > c for all steps in {s-k+1, …, s}.

Arm definitions
---------------
- Null arm   : delta = 0 throughout [0, T)
- Treated arm: delta = 0 for t in [0, tau) and delta_alt for t in [tau, T)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.sandwich_covariance import cov_hac

from src.dgp import generate_scenario

# ---------------------------------------------------------------------------
# Alarm-rule type
# ---------------------------------------------------------------------------
AlarmRule = Tuple[float, int]   # (threshold c, consecutive steps k)

DEFAULT_ALARM_RULES: List[AlarmRule] = [
    (2.576, 2),
    (3.09,  2),
    (3.09,  4),
    (3.72,  2),
    (3.72,  3),
]


# ---------------------------------------------------------------------------
# Data generation for monitor
# ---------------------------------------------------------------------------

def generate_monitor_data(
    T: int,
    tau: int,
    delta_alt: float,
    arm: str,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Generate one path for the rolling monitor experiment.

    Parameters
    ----------
    T:
        Total sample size.
    tau:
        Change-point index (0-based). Only relevant for 'treated' arm.
    delta_alt:
        Post-change delta value for the treated arm.
    arm:
        'null' or 'treated'.
    seed:
        RNG seed.

    Returns
    -------
    dict with r_day (T, n), r_on (T, n), gamma_lag (T, n).
    """
    if arm not in ("null", "treated"):
        raise ValueError("arm must be 'null' or 'treated'.")

    delta_true = 0.0 if arm == "null" else delta_alt

    # Use scenario A as the structural base; overlay delta as needed.
    # delta_true=0 so the base r_on does not include any spillover.
    base = generate_scenario("A", T=T, seed=seed, delta_true=0.0)
    r_day = base["r_day"]
    gamma_tilde = base["gamma_tilde"]   # demeaned gain — used for identification
    n = r_day.shape[1]

    rng = np.random.default_rng(seed if seed is not None else 0)
    sigma_eta = 0.008
    eta = rng.standard_normal((T, n)) * sigma_eta

    # Build r_on with delta shifting at tau for treated arm
    r_on = np.empty((T, n))
    for t in range(T):
        delta_t = 0.0
        if arm == "treated" and t >= tau:
            delta_t = delta_alt
        for i in range(n):
            cross = sum(delta_t * r_day[t, j] * gamma_tilde[t, j] for j in range(n) if j != i)
            r_on[t, i] = 0.001 + 0.05 * r_day[t, i] + cross + eta[t, i]

    return {
        "r_day": r_day,
        "r_on": r_on,
        "gamma_tilde": gamma_tilde,
        "arm": arm,
        "tau": tau,
        "T": T,
        "delta_alt": delta_alt,
    }


# ---------------------------------------------------------------------------
# Rolling estimation
# ---------------------------------------------------------------------------

def rolling_z_series(
    r_on: np.ndarray,
    r_day: np.ndarray,
    gamma_tilde: np.ndarray,
    W: int = 250,
    step: int = 5,
    maxlags: int = 5,
    pair: Tuple[int, int] = (0, 1),
) -> pd.DataFrame:
    """Compute rolling Newey-West t-statistic for the delta coefficient.

    Uses ordered pair (receiver i, sender j); scans t from W to T with
    step size `step`.  gamma_tilde is the demeaned normalised gain.

    Returns
    -------
    DataFrame with columns: t_end, delta_hat, t_stat, se_delta.
    """
    i, j = pair
    T = len(r_on)
    records = []

    for t_end in range(W, T + 1, step):
        t_start = t_end - W
        y = r_on[t_start:t_end, i]
        x1 = r_day[t_start:t_end, j]
        x2 = x1 * gamma_tilde[t_start:t_end, j]
        x3 = r_day[t_start:t_end, i]
        X = np.column_stack([np.ones(W), x1, x2, x3])

        try:
            res = OLS(y, X).fit()
            cov_nw = cov_hac(res, nlags=maxlags)
            se = float(np.sqrt(np.diag(cov_nw)[2]))
            delta_hat = float(res.params[2])
            t_stat = delta_hat / se if se > 0 else 0.0
        except Exception:
            delta_hat, t_stat, se = 0.0, 0.0, np.nan

        records.append({"t_end": t_end, "delta_hat": delta_hat, "t_stat": t_stat, "se_delta": se})

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Alarm detection
# ---------------------------------------------------------------------------

def detect_alarm(
    z_series: np.ndarray,
    alarm_rule: AlarmRule,
) -> Optional[int]:
    """Return the first index in z_series where the alarm rule fires, or None.

    The rule fires at index s if |z_series[t]| > c for all t in [s-k+1, s].
    """
    c, k = alarm_rule
    n = len(z_series)
    for s in range(k - 1, n):
        window = z_series[s - k + 1 : s + 1]
        if np.all(np.abs(window) > c):
            return s
    return None


# ---------------------------------------------------------------------------
# Single-path monitor run
# ---------------------------------------------------------------------------

def run_monitor_path(
    data: Dict[str, Any],
    alarm_rules: List[AlarmRule] = DEFAULT_ALARM_RULES,
    W: int = 250,
    step: int = 5,
    maxlags: int = 5,
    pair: Tuple[int, int] = (0, 1),
) -> Dict[str, Any]:
    """Run rolling monitor on one data path; return alarm times per rule."""
    z_df = rolling_z_series(
        data["r_on"], data["r_day"], data["gamma_tilde"],
        W=W, step=step, maxlags=maxlags, pair=pair,
    )
    z_arr = z_df["t_stat"].values
    tau = data["tau"]
    arm = data["arm"]
    T = data["T"]

    alarm_times: Dict[str, Optional[int]] = {}
    detection_lags: Dict[str, Optional[int]] = {}

    # Map step-index alarm to calendar time
    step_to_t = z_df["t_end"].values

    for rule in alarm_rules:
        key = f"c{rule[0]}_k{rule[1]}"
        idx = detect_alarm(z_arr, rule)
        if idx is None:
            alarm_times[key] = None
            detection_lags[key] = None
        else:
            t_alarm = int(step_to_t[idx])
            alarm_times[key] = t_alarm
            lag = t_alarm - tau if (arm == "treated" and t_alarm >= tau) else None
            detection_lags[key] = lag

    return {
        "arm": arm,
        "alarm_times": alarm_times,
        "detection_lags": detection_lags,
        "z_series": z_df,
        "tau": tau,
        "T": T,
        "W": W,
    }


# ---------------------------------------------------------------------------
# Full monitor experiment
# ---------------------------------------------------------------------------

def run_monitor_experiment(
    n_paths: int = 40,
    T: int = 1000,
    tau: int = 600,
    delta_alt: float = 0.50,
    W: int = 250,
    step: int = 5,
    alarm_rules: List[AlarmRule] = DEFAULT_ALARM_RULES,
    maxlags: int = 5,
    base_seed: int = 0,
) -> Dict[str, Any]:
    """Run the full monitor experiment over null and treated arms.

    Returns
    -------
    dict with:
        null_results   : list of per-path dicts for null arm
        treated_results: list of per-path dicts for treated arm
        summary_table  : DataFrame with FAR, power, mean detection lag per rule
        alarm_traces   : list of (arm, path, z_series DataFrame) for plotting
    """
    null_results, treated_results, traces = [], [], []

    for path in range(n_paths):
        for arm in ("null", "treated"):
            seed = base_seed + path * 2 + (0 if arm == "null" else 1)
            d = generate_monitor_data(T=T, tau=tau, delta_alt=delta_alt, arm=arm, seed=seed)
            r = run_monitor_path(d, alarm_rules=alarm_rules, W=W, step=step, maxlags=maxlags)
            if arm == "null":
                null_results.append(r)
            else:
                treated_results.append(r)
            if path < 3:            # keep first 3 traces per arm for plotting
                traces.append((arm, path, r["z_series"]))

    # Summary table
    rows = []
    for rule in alarm_rules:
        key = f"c{rule[0]}_k{rule[1]}"

        # False alarm rate (null arm): proportion of paths where alarm fires
        far = float(np.mean([r["alarm_times"][key] is not None for r in null_results]))

        # Power (treated arm): alarm fires after tau
        powered = [
            r["alarm_times"][key] is not None
            and r["alarm_times"][key] >= tau
            for r in treated_results
        ]
        power = float(np.mean(powered))

        # Mean detection lag
        lags = [
            r["detection_lags"][key]
            for r in treated_results
            if r["detection_lags"][key] is not None
        ]
        mean_lag = float(np.mean(lags)) if lags else np.nan

        rows.append(
            {
                "rule": key,
                "threshold": rule[0],
                "consec_steps": rule[1],
                "FAR": far,
                "power": power,
                "mean_detection_lag": mean_lag,
                "n_paths": n_paths,
            }
        )

    return {
        "null_results": null_results,
        "treated_results": treated_results,
        "summary_table": pd.DataFrame(rows),
        "alarm_traces": traces,
    }
