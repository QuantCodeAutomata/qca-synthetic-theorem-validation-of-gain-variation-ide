"""Tests for src.metrics — evaluation metrics."""

import sys
from typing import Set, Tuple

import numpy as np
import pytest

sys.path.insert(0, "/workspace/project")

from src.metrics import (
    classify_zero_edges,
    compute_power,
    compute_size,
    reachability_unreachable_rate,
    rmse,
    rmse_rate_shrink_factors,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

N = 3


def _all_off_diag(n: int) -> Set[Tuple[int, int]]:
    return {(i, j) for i in range(n) for j in range(n) if i != j}


# ---------------------------------------------------------------------------
# compute_power
# ---------------------------------------------------------------------------


def test_compute_power_all_detected() -> None:
    """Power == 1.0 when every true edge is flagged."""
    true_edges: Set[Tuple[int, int]] = {(0, 1), (1, 2)}
    assert compute_power(true_edges, true_edges) == pytest.approx(1.0)


def test_compute_power_none_detected() -> None:
    """Power == 0.0 when no edge is flagged."""
    true_edges: Set[Tuple[int, int]] = {(0, 1), (1, 2)}
    assert compute_power(set(), true_edges) == pytest.approx(0.0)


def test_power_between_0_and_1() -> None:
    """Power must lie in [0, 1] for arbitrary detected / true sets."""
    rng = np.random.default_rng(0)
    all_e = list(_all_off_diag(N))
    for _ in range(20):
        n_true = rng.integers(1, len(all_e) + 1)
        n_det = rng.integers(0, len(all_e) + 1)
        true_e = set(map(tuple, rng.choice(all_e, size=n_true, replace=False).tolist()))
        det_e = set(map(tuple, rng.choice(all_e, size=n_det, replace=False).tolist()))
        p = compute_power(det_e, true_e)
        assert 0.0 <= p <= 1.0, f"power = {p} out of [0, 1]"


# ---------------------------------------------------------------------------
# compute_size
# ---------------------------------------------------------------------------


def test_compute_size_no_false_alarms() -> None:
    """Size == 0.0 when only true edges are flagged (no false positives)."""
    true_edges: Set[Tuple[int, int]] = {(0, 1), (1, 2)}
    assert compute_size(true_edges, true_edges, N) == pytest.approx(0.0)


def test_size_between_0_and_1() -> None:
    """Size must lie in [0, 1] for arbitrary detected / true sets."""
    rng = np.random.default_rng(1)
    all_e = list(_all_off_diag(N))
    for _ in range(20):
        n_true = rng.integers(1, len(all_e))
        n_det = rng.integers(0, len(all_e) + 1)
        true_e = set(map(tuple, rng.choice(all_e, size=n_true, replace=False).tolist()))
        det_e = set(map(tuple, rng.choice(all_e, size=n_det, replace=False).tolist()))
        s = compute_size(det_e, true_e, N)
        assert 0.0 <= s <= 1.0, f"size = {s} out of [0, 1]"


# ---------------------------------------------------------------------------
# rmse
# ---------------------------------------------------------------------------


def test_rmse_zero_perfect() -> None:
    """RMSE == 0 when phi_hat equals the true Phi exactly."""
    Phi = np.array([[0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.1, 0.0, 0.0]])
    assert rmse(Phi, Phi) == pytest.approx(0.0)


def test_rmse_known_value() -> None:
    """RMSE matches manual calculation for a simple 2×2 case."""
    Phi_true = np.array([[0.0, 0.0], [0.0, 0.0]])
    Phi_hat = np.array([[0.0, 2.0], [0.0, 0.0]])
    # RMSE = sqrt(mean([0, 4, 0, 0])) = sqrt(1) = 1
    assert rmse(Phi_hat, Phi_true) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# classify_zero_edges
# ---------------------------------------------------------------------------


def test_classify_zero_edges_returns_dict() -> None:
    """classify_zero_edges must return a dict with 'reachable' and 'unreachable' keys."""
    Phi = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    result = classify_zero_edges(Phi)

    assert isinstance(result, dict)
    assert "reachable" in result, "Missing 'reachable' key"
    assert "unreachable" in result, "Missing 'unreachable' key"


def test_classify_zero_edges_partition() -> None:
    """Every off-diagonal zero entry must appear in exactly one of the two sets."""
    Phi = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
    result = classify_zero_edges(Phi)
    reachable = result["reachable"]
    unreachable = result["unreachable"]

    # They must be disjoint
    assert reachable.isdisjoint(unreachable), "reachable and unreachable overlap"

    # Their union must be all off-diag zero entries
    zero_off_diag = {
        (i, j) for i in range(N) for j in range(N)
        if i != j and abs(Phi[i, j]) < 1e-12
    }
    assert reachable | unreachable == zero_off_diag


# ---------------------------------------------------------------------------
# reachability_unreachable_rate
# ---------------------------------------------------------------------------


def test_reachability_unreachable_rate_zero() -> None:
    """For a disconnected graph (Phi=0) and phi_hat=0, the unreachable rate == 0."""
    Phi_true = np.zeros((N, N))
    phi_hat = np.zeros((N, N))

    rate = reachability_unreachable_rate(phi_hat, Phi_true)
    assert rate == pytest.approx(0.0), (
        f"Expected unreachable rate 0.0 for zero phi_hat on zero Phi, got {rate}"
    )


def test_reachability_unreachable_rate_full_false_alarms() -> None:
    """All unreachable zeros flagged → rate == 1.0."""
    Phi_true = np.zeros((N, N))
    phi_hat = np.ones((N, N)) * 0.5   # flag everything above threshold=1e-6

    rate = reachability_unreachable_rate(phi_hat, Phi_true, threshold=1e-6)
    assert rate == pytest.approx(1.0), (
        f"Expected unreachable rate 1.0 when all zeros flagged, got {rate}"
    )


# ---------------------------------------------------------------------------
# rmse_rate_shrink_factors
# ---------------------------------------------------------------------------


def test_rmse_rate_shrink_factors() -> None:
    """Shrink factors computed correctly for a known sequence."""
    # RMSE halves each step → factor = 2.0
    rmse_seq = [0.8, 0.4, 0.2, 0.1]
    factors = rmse_rate_shrink_factors(rmse_seq)

    np.testing.assert_allclose(factors, [2.0, 2.0, 2.0], rtol=1e-10)


def test_rmse_rate_shrink_factors_length() -> None:
    """Output length is len(rmse_sequence) - 1."""
    seq = [1.0, 0.5, 0.25]
    factors = rmse_rate_shrink_factors(seq)
    assert len(factors) == len(seq) - 1
