"""Tests for src.estimators — network-model estimators."""

import sys
from typing import Dict, Set, Tuple

import numpy as np
import pytest

sys.path.insert(0, "/workspace/project")

from src.dgp import build_sparse_phi_structure, generate_network_path
from src.estimators import algorithm1, full_interaction_regression, run_ols_robust
from src.metrics import compute_power

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N = 3
T_LARGE = 800      # large enough for consistent estimation
T_SMALL = 50

# Deterministic Phi and data for formula tests
_PHI_SEED = 7
_DATA_SEED = 42


def _make_data(n: int = N, T: int = T_LARGE, scenario: str = "A",
               phi_seed: int = _PHI_SEED, data_seed: int = _DATA_SEED) -> Dict:
    Phi = build_sparse_phi_structure(n, rng=np.random.default_rng(phi_seed))
    return generate_network_path(scenario, n=n, T=T, Phi=Phi,
                                 rng=np.random.default_rng(data_seed))


def _true_edges(Phi: np.ndarray) -> Set[Tuple[int, int]]:
    n = Phi.shape[0]
    return {(i, j) for i in range(n) for j in range(n) if i != j and Phi[i, j] > 0}


# ---------------------------------------------------------------------------
# test_algorithm1_identifies_true_edges
# ---------------------------------------------------------------------------


def test_algorithm1_identifies_true_edges() -> None:
    """On scenario A data with large T, power should exceed 0.5."""
    data = _make_data(scenario="A", T=T_LARGE)
    true_e = _true_edges(data["Phi"])

    result = algorithm1(data)
    power = compute_power(result["detected_edges"], true_e)

    assert power > 0.5, (
        f"Expected power > 0.5 on scenario A, got {power:.3f}. "
        f"True edges: {true_e}, Detected: {result['detected_edges']}"
    )


# ---------------------------------------------------------------------------
# test_algorithm1_constant_gains_unidentified
# ---------------------------------------------------------------------------


def test_algorithm1_constant_gains_unidentified() -> None:
    """On scenario B (constant gains), all senders should be marked unidentified."""
    data = _make_data(scenario="B", T=T_LARGE)
    n = data["Phi"].shape[0]

    result = algorithm1(data)

    assert result["unidentified_senders"] == set(range(n)), (
        f"Expected all senders unidentified for scenario B, "
        f"got {result['unidentified_senders']}"
    )


# ---------------------------------------------------------------------------
# test_algorithm1_sign
# ---------------------------------------------------------------------------


def test_algorithm1_sign() -> None:
    """phi_hat at true edge positions should be nonneg for a nonneg true Phi."""
    data = _make_data(scenario="A", T=T_LARGE)
    true_e = _true_edges(data["Phi"])

    result = algorithm1(data)
    phi_hat = result["phi_hat"]

    for i, j in true_e:
        assert phi_hat[i, j] >= 0.0, (
            f"phi_hat[{i},{j}] = {phi_hat[i,j]:.4f} < 0 for true edge with Phi > 0"
        )


# ---------------------------------------------------------------------------
# test_phi_hat_formula
# ---------------------------------------------------------------------------


def test_phi_hat_formula() -> None:
    """phi_hat_ij == -d_hat_ij / (sd_gamma_j)^2 numerically for all identified pairs."""
    data = _make_data(scenario="A2", T=T_LARGE)
    gains = data["gains"]
    result = algorithm1(data, theta=None)   # theta=None → use sd_gamma_j per sender

    phi_hat = result["phi_hat"]
    d_hat = result["d_hat"]
    n = gains.shape[1]

    for j in range(n):
        sd_j = float(np.std(gains[:, j]))
        if sd_j < 1e-6:
            continue   # unidentified sender
        for i in range(n):
            if i == j:
                continue
            expected = -d_hat[i, j] / (sd_j * sd_j)
            assert phi_hat[i, j] == pytest.approx(expected, abs=1e-12), (
                f"Formula violation at ({i},{j}): "
                f"phi_hat={phi_hat[i,j]:.6e}, expected={expected:.6e}"
            )


# ---------------------------------------------------------------------------
# test_run_ols_robust_shapes
# ---------------------------------------------------------------------------


def test_run_ols_robust_shapes() -> None:
    """run_ols_robust output shapes must match inputs."""
    rng = np.random.default_rng(0)
    T_test, k, m = 80, 4, 2
    X = rng.standard_normal((T_test, k))
    Y = rng.standard_normal((T_test, m))

    out = run_ols_robust(Y, X)

    assert out["beta"].shape == (k, m), f"beta shape: {out['beta'].shape}"
    assert out["se"].shape == (k, m), f"se shape: {out['se'].shape}"
    assert out["fitted"].shape == (T_test, m), f"fitted shape: {out['fitted'].shape}"
    assert out["resid"].shape == (T_test, m), f"resid shape: {out['resid'].shape}"


# ---------------------------------------------------------------------------
# test_full_interaction_regression_shape
# ---------------------------------------------------------------------------


def test_full_interaction_regression_shape() -> None:
    """full_interaction_regression should return delta tensor of shape (n, n, n)."""
    data = _make_data(n=N, T=T_SMALL)
    delta = full_interaction_regression(data["r2"], data["r1"], data["gains"])
    assert delta.shape == (N, N, N), (
        f"Expected delta shape ({N}, {N}, {N}), got {delta.shape}"
    )


# ---------------------------------------------------------------------------
# test_edge_cases_single_sender
# ---------------------------------------------------------------------------


def test_edge_cases_single_sender() -> None:
    """n=2, T=50 should not crash and return reasonable output."""
    n = 2
    data = _make_data(n=n, T=T_SMALL, scenario="A2")

    result = algorithm1(data)

    assert "phi_hat" in result
    assert result["phi_hat"].shape == (n, n)
    assert "detected_edges" in result
    assert "unidentified_senders" in result
