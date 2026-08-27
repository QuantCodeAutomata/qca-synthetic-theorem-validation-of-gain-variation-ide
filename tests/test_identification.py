"""Tests for src.identification — network identification helpers."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace/project")

from src.dgp import build_sparse_phi_structure, generate_gains_scenarios, generate_r1
from src.identification import (
    Theorem1Result,
    check_theorem1,
    derivative_slab,
    gain_gram,
    jacobian,
    kappa_G,
    lambda_min_Q,
    standardize_gains,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N = 3
T = 300
RNG = np.random.default_rng(7)


@pytest.fixture(scope="module")
def gains_A() -> np.ndarray:
    return generate_gains_scenarios("A", n=N, T=T, rng=np.random.default_rng(42))


@pytest.fixture(scope="module")
def gains_A2() -> np.ndarray:
    return generate_gains_scenarios("A2", n=N, T=T, rng=np.random.default_rng(42))


@pytest.fixture(scope="module")
def gains_B() -> np.ndarray:
    return generate_gains_scenarios("B", n=N, T=T, rng=np.random.default_rng(42))


# ---------------------------------------------------------------------------
# Standardize gains
# ---------------------------------------------------------------------------


def test_standardize_gains_zero_mean(gains_A2: np.ndarray) -> None:
    """Standardized gains must have column means near 0."""
    std_g = standardize_gains(gains_A2)
    col_means = std_g.mean(axis=0)
    np.testing.assert_allclose(col_means, 0.0, atol=1e-10,
                               err_msg="Standardized gains should have zero mean")


def test_standardize_gains_unit_std(gains_A2: np.ndarray) -> None:
    """Standardized gains must have column stds near 1."""
    std_g = standardize_gains(gains_A2)
    col_stds = std_g.std(axis=0)
    np.testing.assert_allclose(col_stds, 1.0, atol=1e-10,
                               err_msg="Standardized gains should have unit std")


# ---------------------------------------------------------------------------
# Gram matrix
# ---------------------------------------------------------------------------


def test_gain_gram_psd(gains_A2: np.ndarray) -> None:
    """Gain Gram matrix G must be positive semi-definite."""
    std_g = standardize_gains(gains_A2)
    G = gain_gram(std_g)
    eigvals = np.linalg.eigvalsh(G)
    assert np.all(eigvals >= -1e-10), (
        f"Gram matrix has negative eigenvalues: {eigvals[eigvals < 0]}"
    )


# ---------------------------------------------------------------------------
# kappa_G
# ---------------------------------------------------------------------------


def test_kappa_G_scenario_A_high(gains_A: np.ndarray) -> None:
    """kappa(G) should be large (>100 or inf) for scenario A (rank-1 Gram)."""
    k = kappa_G(gains_A)
    assert k > 100 or k == np.inf, (
        f"Expected kappa(G) > 100 for scenario A, got {k}"
    )


def test_kappa_G_scenario_A2_low(gains_A2: np.ndarray) -> None:
    """kappa(G) should be small (<50) for scenario A2 (independent gains)."""
    k = kappa_G(gains_A2)
    assert k < 50, f"Expected kappa(G) < 50 for scenario A2, got {k}"


# ---------------------------------------------------------------------------
# lambda_min_Q
# ---------------------------------------------------------------------------


def test_lambda_min_Q_varying_gains(gains_A2: np.ndarray) -> None:
    """lambda_min(G) should be positive for scenario A2 (full-rank Gram)."""
    lm = lambda_min_Q(gains_A2)
    assert lm > 0.0, f"Expected lambda_min > 0 for scenario A2, got {lm}"


# ---------------------------------------------------------------------------
# check_theorem1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["A", "A2"])
def test_theorem1_varying_passes(scenario: str) -> None:
    """check_theorem1 returns varies=True for scenarios with column variation."""
    gains = generate_gains_scenarios(scenario, n=N, T=T, rng=np.random.default_rng(99))
    result = check_theorem1(gains)
    assert isinstance(result, Theorem1Result)
    assert result.varies is True, (
        f"Expected varies=True for scenario {scenario}, got {result.varies}"
    )


def test_theorem1_constant_fails(gains_B: np.ndarray) -> None:
    """check_theorem1 returns varies=False for scenario B (constant gains)."""
    result = check_theorem1(gains_B)
    assert result.varies is False, (
        f"Expected varies=False for constant gains, got {result.varies}"
    )


# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


def test_jacobian_rank_varying(gains_A2: np.ndarray) -> None:
    """Jacobian J should be full column rank (n²×n²) for scenario A2."""
    rng = np.random.default_rng(0)
    r1 = generate_r1(N, T, rng=rng)
    Phi = build_sparse_phi_structure(N, rng=rng)

    J = jacobian(Phi, gains_A2, r1)
    assert J.shape == (N ** 2, N ** 2)

    rank = int(np.linalg.matrix_rank(J, tol=1e-8))
    assert rank == N ** 2, (
        f"Expected rank {N**2} for scenario A2 Jacobian, got {rank}"
    )


def test_jacobian_rank_constant(gains_B: np.ndarray) -> None:
    """Jacobian J should be degenerate (rank 0 or less than n²) for constant gains."""
    rng = np.random.default_rng(0)
    r1 = generate_r1(N, T, rng=rng)
    Phi = build_sparse_phi_structure(N, rng=rng)

    J = jacobian(Phi, gains_B, r1)
    # Standardized constant gains → G = 0 → kron(0, R) = 0
    rank = int(np.linalg.matrix_rank(J, tol=1e-8))
    assert rank == 0, (
        f"Expected rank 0 for constant-gains Jacobian, got {rank}"
    )


# ---------------------------------------------------------------------------
# derivative_slab
# ---------------------------------------------------------------------------


def test_derivative_slab_rank_one(gains_A2: np.ndarray) -> None:
    """derivative_slab returns an exactly-rank-1 matrix; rank-1 SVD approximation
    should have relative error < 0.01."""
    k = 0
    S = derivative_slab(gains_A2, k)
    assert S.shape == (T, T)

    # S = outer(z, z)/T is exactly rank 1; verify via SVD
    sv = np.linalg.svd(S, compute_uv=False)
    # Leading singular value captures all energy
    energy_ratio = sv[0] / (np.sum(sv) + 1e-14)
    assert energy_ratio > 0.999, (
        f"Expected derivative_slab to be rank-1; energy ratio = {energy_ratio:.6f}"
    )

    # Rank-1 SVD approximation should recover S exactly (rel error near 0)
    U, s, Vt = np.linalg.svd(S, full_matrices=False)
    S_rank1 = U[:, :1] * s[0] @ Vt[:1, :]
    denom = np.linalg.norm(S)
    if denom > 1e-14:
        rel_error = float(np.linalg.norm(S - S_rank1) / denom)
        assert rel_error < 0.01, (
            f"Rank-1 approximation relative error {rel_error:.4f} >= 0.01"
        )
