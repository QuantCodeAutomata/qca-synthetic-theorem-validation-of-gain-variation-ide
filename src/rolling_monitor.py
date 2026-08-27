"""Rolling sequential monitor for structural-break detection in the network model."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Window endpoints
# ---------------------------------------------------------------------------

def window_endpoints(W: int, T: int, step: int = 1) -> np.ndarray:
    """Return the calendar-time endpoints of rolling windows.

    Window k uses observations [t_end - W, t_end) where t_end = W + k*step.

    Parameters
    ----------
    W    : window width (minimum endpoint is W).
    T    : total sample length (maximum endpoint is T).
    step : stride between successive evaluation points.

    Returns
    -------
    1-D array of integers: W, W+step, …, T  (inclusive when T reachable).

    Examples
    --------
    >>> window_endpoints(250, 1000, 5).shape[0]
    151
    >>> window_endpoints(250, 1000, 5)[[0, -1]]
    array([ 250, 1000])
    """
    return np.arange(W, T + 1, step)


# ---------------------------------------------------------------------------
# Null arm generator (Phi = 0)
# ---------------------------------------------------------------------------

def generate_null_arm(
    n: int,
    T: int,
    sigma_v: float = 0.01,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Generate data with no network coupling (Phi = 0).

    Since L_t = 0 the equilibrium is r2_t = v_t (small noise).

    Returns
    -------
    dict with keys: r1, r2, v, gains, Phi.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    r1 = rng.standard_normal((T, n))
    v = rng.standard_normal((T, n)) * sigma_v
    r2 = v.copy()          # r2 = (I-0)^{-1}(0*r1 + v) = v
    gains = rng.choice(np.array([0.5, 1.0, 1.5]), size=(T, n))
    return {"r1": r1, "r2": r2, "v": v, "gains": gains, "Phi": np.zeros((n, n))}


# ---------------------------------------------------------------------------
# Single-window detector
# ---------------------------------------------------------------------------

def estimate_window_detector(
    r2: np.ndarray,
    r1: np.ndarray,
    gains: np.ndarray,
    t_end: int,
    W: int,
    pair: Tuple[int, int] = (0, 1),
) -> Dict[str, Any]:
    """Estimate a test statistic S for the gain-interaction moment in one window.

    Uses observations [t_end - W, t_end).  S is the normalised sample moment:
      S = mean[(gamma_j - ĝ_j) r1_j r2_i] / sd(gamma_j)

    A large |S| suggests a significant network link (i, j).

    Parameters
    ----------
    r2, r1, gains : arrays of shape (T_total, n).
    t_end         : right endpoint (exclusive slice index), satisfying t_end >= W.
    W             : window width.
    pair          : (receiver i, sender j).

    Returns
    -------
    dict with keys: S (float), t_end (int), t_start (int), pair.
    """
    i, j = pair
    t_start = t_end - W
    r2_w = r2[t_start:t_end, i]
    r1_w = r1[t_start:t_end, j]
    g_w = gains[t_start:t_end, j]

    g_dm = g_w - g_w.mean()
    sd_g = float(np.std(g_w))
    moment = float(np.mean(g_dm * r1_w * r2_w))
    S = moment / (sd_g + 1e-10)

    return {"S": S, "t_end": t_end, "t_start": t_start, "pair": pair}


# ---------------------------------------------------------------------------
# Consecutive-exceedance alarm rule
# ---------------------------------------------------------------------------

def consecutive_exceedance(
    S_series: np.ndarray,
    threshold: float,
    count: int,
) -> Optional[int]:
    """Return the first index where |S| > threshold for *count* consecutive steps.

    Parameters
    ----------
    S_series  : 1-D array of test statistics.
    threshold : positive alarm threshold.
    count     : number of consecutive exceedances required.

    Returns
    -------
    int index of first alarm, or None if the rule never fires.

    Examples
    --------
    >>> S = np.array([0, 0, 4.0, 4.0, 4.0, 0])
    >>> consecutive_exceedance(S, threshold=3.0, count=3)
    4
    """
    n = len(S_series)
    for s in range(count - 1, n):
        window = S_series[s - count + 1 : s + 1]
        if np.all(np.abs(window) > threshold):
            return s
    return None


# ---------------------------------------------------------------------------
# Convenience: count alarms across a full series
# ---------------------------------------------------------------------------

def count_alarms(
    S_series: np.ndarray,
    alarm_rule: Tuple[float, int],
) -> int:
    """Count how many non-overlapping alarms fire in S_series under alarm_rule.

    Once an alarm fires at index s, the counter resets and search resumes from
    s + 1.
    """
    threshold, k = alarm_rule
    idx = 0
    alarms = 0
    arr = np.asarray(S_series)
    while idx < len(arr):
        first = consecutive_exceedance(arr[idx:], threshold, k)
        if first is None:
            break
        alarms += 1
        idx += first + 1
    return alarms
