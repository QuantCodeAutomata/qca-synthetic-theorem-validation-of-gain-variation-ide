"""Tests for src.spectral_recovery — spectral-radius estimation and recovery."""

import sys

import numpy as np
import pytest
from scipy.linalg import eigvals as scipy_eigvals

sys.path.insert(0, "/workspace/project")

from src.dgp import build_sparse_phi_structure, generate_network_path
from src.estimators import algorithm1
from src.spectral_recovery import (
    heuristic_inversion,
    moving_block_bootstrap,
    naive_plugin,
    perron_root,
    root,
    svd_slab,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N = 3
T = 200

# ---------------------------------------------------------------------------
# perron_root
# ---------------------------------------------------------------------------


def test_perron_root_positive() -> None:
    """perron_root should match scipy's max(|eigenvalues|) for a known matrix."""
    A = np.array([[0.4, 0.2, 0.0],
                  [0.1, 0.3, 0.1],
                  [0.0, 0.05, 0.2]])
    rho_mine = perron_root(A)
    rho_scipy = float(np.max(np.abs(scipy_eigvals(A))))

    assert rho_mine == pytest.approx(rho_scipy, rel=1e-10), (
        f"perron_root mismatch: mine={rho_mine}, scipy={rho_scipy}"
    )


def test_perron_root_zero_matrix() -> None:
    """perron_root of the zero matrix should be 0."""
    assert perron_root(np.zeros((4, 4))) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# naive_plugin bias
# ---------------------------------------------------------------------------


def test_naive_plugin_bias_direction() -> None:
    """Mean naive plug-in rho_hat should exceed the true rho (upward bias)."""
    rng = np.random.default_rng(0)
    Phi_zero = np.zeros((N, N))
    true_rho = perron_root(Phi_zero)   # = 0.0

    rho_hats = []
    for _ in range(60):
        data = generate_network_path("A2", n=N, T=T, Phi=Phi_zero, rng=rng)
        est = algorithm1(data)
        rho_hats.append(naive_plugin(est["phi_hat"]))

    mean_rho_hat = float(np.mean(rho_hats))
    assert mean_rho_hat > true_rho, (
        f"Expected naive plug-in to overstate rho; true={true_rho}, "
        f"mean estimated={mean_rho_hat:.6f}"
    )


# ---------------------------------------------------------------------------
# svd_slab
# ---------------------------------------------------------------------------


def test_svd_slab_rank_one_recovery() -> None:
    """SVD slab of an exact rank-1 matrix should have near-zero relative error."""
    u = np.array([1.0, 2.0, 3.0, 0.5])
    v = np.array([0.5, 1.0, 0.3])
    M = np.outer(u, v)   # exact rank-1

    M_approx = svd_slab(M, rank=1)

    denom = np.linalg.norm(M)
    rel_err = float(np.linalg.norm(M - M_approx) / denom)
    assert rel_err < 1e-10, (
        f"SVD rank-1 approximation of exact rank-1 matrix: rel_error={rel_err:.2e}"
    )


def test_svd_slab_shape_preserved() -> None:
    """svd_slab output should have the same shape as input."""
    rng = np.random.default_rng(0)
    M = rng.standard_normal((5, 7))
    assert svd_slab(M, rank=2).shape == M.shape


# ---------------------------------------------------------------------------
# moving_block_bootstrap
# ---------------------------------------------------------------------------


def test_moving_block_bootstrap_runs() -> None:
    """Bootstrap should complete and return a dict with the ci_basic key."""
    rng = np.random.default_rng(1)
    data = generate_network_path("A2", n=N, T=T, rng=rng)
    est = algorithm1(data)

    result = moving_block_bootstrap(
        data["gains"], data["r1"], data["r2"], est["phi_hat"],
        B=50, block_len=20, seed=0
    )

    assert isinstance(result, dict), "Bootstrap should return a dict"
    assert "ci_basic" in result, "Bootstrap result must have 'ci_basic' key"
    assert "boot_rhos" in result


def test_bootstrap_coverage_shape() -> None:
    """Bootstrap CI should satisfy lo < hi."""
    rng = np.random.default_rng(2)
    data = generate_network_path("A2", n=N, T=T, rng=rng)
    est = algorithm1(data)

    result = moving_block_bootstrap(
        data["gains"], data["r1"], data["r2"], est["phi_hat"],
        B=99, block_len=20, seed=7
    )

    lo, hi = result["ci_basic"]
    assert lo < hi, f"Bootstrap CI has lo={lo:.4f} >= hi={hi:.4f}"


# ---------------------------------------------------------------------------
# root
# ---------------------------------------------------------------------------


def test_root_failure_negative_c() -> None:
    """root() should return root_success=False when c_l < 0."""
    result = root(-1.0)
    assert result["root_success"] is False
    assert np.isnan(result["value"])


def test_root_success_positive_c() -> None:
    """root() should return the correct nonneg square root for c_l >= 0."""
    result = root(9.0)
    assert result["root_success"] is True
    assert result["value"] == pytest.approx(3.0)


def test_root_zero() -> None:
    """root(0) should return value=0."""
    result = root(0.0)
    assert result["root_success"] is True
    assert result["value"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# heuristic_inversion
# ---------------------------------------------------------------------------


def test_heuristic_inversion_nonneg() -> None:
    """heuristic_inversion output phi_hat_2 should be >= 0 everywhere."""
    rng = np.random.default_rng(0)
    Phi = build_sparse_phi_structure(N, rng=rng)

    phi_hat_2 = heuristic_inversion(Phi, rho_hat=0.35)

    assert np.all(phi_hat_2 >= 0.0), (
        f"heuristic_inversion produced negative entries: {phi_hat_2[phi_hat_2 < 0]}"
    )


def test_heuristic_inversion_target_rho() -> None:
    """After heuristic inversion, spectral radius should be near the target."""
    rng = np.random.default_rng(0)
    Phi = build_sparse_phi_structure(N, rng=rng)
    target = 0.3

    phi_hat_2 = heuristic_inversion(Phi, rho_hat=target)
    rho_out = perron_root(phi_hat_2)

    assert rho_out == pytest.approx(target, rel=1e-8), (
        f"Expected rho={target}, got {rho_out:.6f}"
    )
