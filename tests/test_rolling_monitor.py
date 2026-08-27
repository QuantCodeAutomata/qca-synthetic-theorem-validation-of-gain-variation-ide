"""Tests for src.rolling_monitor — rolling sequential monitor."""

import sys
from typing import Optional

import numpy as np
import pytest

sys.path.insert(0, "/workspace/project")

from src.rolling_monitor import (
    consecutive_exceedance,
    count_alarms,
    estimate_window_detector,
    generate_null_arm,
    window_endpoints,
)

# ---------------------------------------------------------------------------
# Constants for the standard spec
# ---------------------------------------------------------------------------

W_SPEC = 250
T_SPEC = 1000
STEP_SPEC = 5
EXPECTED_COUNT = 151   # ((1000 - 250) // 5) + 1

# ---------------------------------------------------------------------------
# window_endpoints
# ---------------------------------------------------------------------------


def test_window_endpoints_count() -> None:
    """W=250, T=1000, step=5 should yield exactly 151 endpoints."""
    eps = window_endpoints(W_SPEC, T_SPEC, STEP_SPEC)
    assert len(eps) == EXPECTED_COUNT, (
        f"Expected {EXPECTED_COUNT} endpoints, got {len(eps)}"
    )


def test_window_endpoints_range() -> None:
    """First endpoint must be W=250; last must be T=1000."""
    eps = window_endpoints(W_SPEC, T_SPEC, STEP_SPEC)
    assert int(eps[0]) == W_SPEC, f"First endpoint should be {W_SPEC}, got {eps[0]}"
    assert int(eps[-1]) == T_SPEC, f"Last endpoint should be {T_SPEC}, got {eps[-1]}"


def test_window_endpoints_step_1() -> None:
    """Default step=1 should return every integer from W to T inclusive."""
    eps = window_endpoints(5, 10, step=1)
    np.testing.assert_array_equal(eps, np.arange(5, 11))


# ---------------------------------------------------------------------------
# generate_null_arm
# ---------------------------------------------------------------------------


def test_null_arm_no_coupling() -> None:
    """Null arm (Phi=0) should produce r2 with very small magnitude."""
    sigma_v = 0.01
    data = generate_null_arm(3, T=200, sigma_v=sigma_v, rng=np.random.default_rng(0))

    assert "r2" in data
    assert np.all(data["Phi"] == 0.0), "Null arm Phi should be zero"
    # r2 = v (iid N(0, sigma_v^2)); with sigma_v=0.01, max|r2| should be small
    assert float(np.max(np.abs(data["r2"]))) < 0.2, (
        f"Null arm r2 unexpectedly large: max|r2|={np.max(np.abs(data['r2'])):.4f}"
    )


# ---------------------------------------------------------------------------
# estimate_window_detector
# ---------------------------------------------------------------------------


def test_detector_runs_without_error() -> None:
    """estimate_window_detector should return a dict containing the 'S' key."""
    data = generate_null_arm(3, T=100, rng=np.random.default_rng(5))
    result = estimate_window_detector(
        data["r2"], data["r1"], data["gains"],
        t_end=100, W=100, pair=(0, 1)
    )

    assert isinstance(result, dict), "Detector must return a dict"
    assert "S" in result, "Result must have 'S' key"
    assert isinstance(result["S"], float)


def test_detector_all_keys_present() -> None:
    """estimate_window_detector result must contain S, t_end, t_start, pair."""
    data = generate_null_arm(3, T=100, rng=np.random.default_rng(0))
    result = estimate_window_detector(
        data["r2"], data["r1"], data["gains"],
        t_end=100, W=100, pair=(1, 2)
    )
    for key in ("S", "t_end", "t_start", "pair"):
        assert key in result, f"Missing key '{key}' in detector output"


# ---------------------------------------------------------------------------
# Alarm rule: stricter rules give fewer alarms
# ---------------------------------------------------------------------------


def _make_S_series(n_calm: int, n_active: int, active_level: float) -> np.ndarray:
    """Construct [zeros(n_calm) | active_level(n_active) | zeros(n_calm)]."""
    return np.concatenate([
        np.zeros(n_calm),
        np.full(n_active, active_level),
        np.zeros(n_calm),
    ])


def test_alarm_rule_stricter_fewer_alarms() -> None:
    """Strict rule (3.72, 3) should have <= alarms than lenient rule (2.576, 2)."""
    S = _make_S_series(n_calm=10, n_active=15, active_level=4.0)

    strict = count_alarms(S, alarm_rule=(3.72, 3))
    lenient = count_alarms(S, alarm_rule=(2.576, 2))

    assert strict <= lenient, (
        f"Strict rule fired {strict} alarms, lenient fired {lenient}; "
        f"expected strict <= lenient"
    )


def test_miss_increases_with_stricter_rule() -> None:
    """A stricter rule misses more structural breaks than a lenient rule.

    'Miss' = no alarm within a segment where S is active.
    We use a weak signal (2.8) that clears the lenient threshold but not strict.
    """
    weak_level = 2.8
    # Pattern: [calm | weak active | calm]
    # Lenient (2.576, 2) catches it; strict (3.72, 3) misses it.
    S = _make_S_series(n_calm=5, n_active=5, active_level=weak_level)

    lenient_alarm = consecutive_exceedance(S, threshold=2.576, count=2)
    strict_alarm = consecutive_exceedance(S, threshold=3.72, count=3)

    # Lenient should fire (within the active segment), strict should not
    assert lenient_alarm is not None, (
        f"Lenient rule should detect weak signal (level={weak_level})"
    )
    assert strict_alarm is None, (
        f"Strict rule should miss weak signal (level={weak_level})"
    )


# ---------------------------------------------------------------------------
# consecutive_exceedance logic
# ---------------------------------------------------------------------------


def test_consecutive_exceedance_logic() -> None:
    """Hand-crafted S series with known exceedance pattern — verify alarm at correct index."""
    # S = [0, 0, 4, 4, 4, 0, 4, 4, 0]  — first run of 3 consecutive: indices 2, 3, 4
    S = np.array([0.0, 0.0, 4.0, 4.0, 4.0, 0.0, 4.0, 4.0, 0.0])
    alarm_idx = consecutive_exceedance(S, threshold=3.0, count=3)
    assert alarm_idx == 4, (
        f"Expected first alarm at index 4, got {alarm_idx}"
    )


def test_consecutive_exceedance_no_alarm() -> None:
    """When no consecutive run is long enough, return None."""
    S = np.array([4.0, 0.0, 4.0, 0.0, 4.0])   # runs of 1 only
    result = consecutive_exceedance(S, threshold=3.0, count=2)
    assert result is None, f"Expected None, got {result}"


def test_consecutive_exceedance_exactly_at_boundary() -> None:
    """Alarm fires exactly at the end of the minimum consecutive run."""
    S = np.array([0.0, 4.0, 4.0])   # run of 2 starting at index 1, ends at index 2
    result = consecutive_exceedance(S, threshold=3.0, count=2)
    assert result == 2, f"Expected alarm at index 2, got {result}"
