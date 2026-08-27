"""Tests for src.dgp — network-model data-generating process."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "/workspace/project")

from src.dgp import (
    GAIN_VALUES,
    _NETWORK_SCENARIOS,
    build_sparse_phi_structure,
    generate_gains_scenarios,
    generate_network_path,
    generate_r1,
    rate_experiment_data,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N = 3
T = 100
RNG_SEED = 42


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(RNG_SEED)


@pytest.fixture
def phi(rng: np.random.Generator) -> np.ndarray:
    return build_sparse_phi_structure(N, rng=rng)


# ---------------------------------------------------------------------------
# test_generate_gains_scenarios
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", list(_NETWORK_SCENARIOS))
def test_generate_gains_scenarios(scenario: str, rng: np.random.Generator) -> None:
    """Gains take values only in GAIN_VALUES and output has correct shape."""
    gains = generate_gains_scenarios(scenario, n=N, T=T, rng=rng)

    assert gains.shape == (T, N), f"{scenario}: expected shape ({T}, {N}), got {gains.shape}"

    gain_set = set(GAIN_VALUES.tolist())
    unique_vals = set(np.unique(gains).tolist())
    assert unique_vals <= gain_set, (
        f"{scenario}: gains contained values not in GAIN_VALUES: {unique_vals - gain_set}"
    )


# ---------------------------------------------------------------------------
# test_scenario_B_constant_gains
# ---------------------------------------------------------------------------


def test_scenario_B_constant_gains(rng: np.random.Generator) -> None:
    """Scenario B must be all-constant (std identically zero)."""
    gains = generate_gains_scenarios("B", n=N, T=T, rng=rng)
    assert float(np.std(gains)) == pytest.approx(0.0), (
        "Scenario B gains should be constant (std == 0)"
    )


# ---------------------------------------------------------------------------
# test_build_sparse_phi_structure
# ---------------------------------------------------------------------------


def test_build_sparse_phi_structure(rng: np.random.Generator) -> None:
    """Phi has exactly 4 nonzero off-diagonals, zero diagonal, and is nonneg."""
    Phi = build_sparse_phi_structure(N, rng=rng)

    # diagonal = 0
    assert np.all(np.diag(Phi) == 0.0), "Diagonal of Phi should be zero"

    # all entries nonneg
    assert np.all(Phi >= 0.0), "All entries of Phi should be nonneg"

    # exactly min(4, n*(n-1)) nonzero off-diag entries
    off_diag_mask = ~np.eye(N, dtype=bool)
    n_nonzero = int(np.count_nonzero(Phi[off_diag_mask]))
    expected = min(4, N * (N - 1))
    assert n_nonzero == expected, (
        f"Expected {expected} nonzero off-diagonal entries, found {n_nonzero}"
    )


# ---------------------------------------------------------------------------
# test_spectral_radius_constraint
# ---------------------------------------------------------------------------


def test_spectral_radius_constraint(phi: np.ndarray, rng: np.random.Generator) -> None:
    """rho(L_t) = rho(Phi @ diag(gains_t)) < 1 for every t in scenario A."""
    gains = generate_gains_scenarios("A", n=N, T=T, rng=rng)
    for t in range(T):
        L_t = phi @ np.diag(gains[t])
        rho_t = float(np.max(np.abs(np.linalg.eigvals(L_t))))
        assert rho_t < 1.0, f"rho(L_{t}) = {rho_t:.4f} >= 1, stability violated"


# ---------------------------------------------------------------------------
# test_generate_r1_shape
# ---------------------------------------------------------------------------


def test_generate_r1_shape(rng: np.random.Generator) -> None:
    """generate_r1 returns array with shape (T, n)."""
    r1 = generate_r1(N, T, rng=rng)
    assert r1.shape == (T, N)


# ---------------------------------------------------------------------------
# test_fixed_point_solution
# ---------------------------------------------------------------------------


def test_fixed_point_solution(phi: np.ndarray, rng: np.random.Generator) -> None:
    """r2_t == (I - L_t)^{-1}(L_t r1_t + v_t) to numerical precision 1e-8."""
    data = generate_network_path("A2", n=N, T=T, Phi=phi, rng=rng)
    gains = data["gains"]
    r1 = data["r1"]
    r2 = data["r2"]
    v = data["v"]
    eye = np.eye(N)

    for t in range(T):
        L_t = phi @ np.diag(gains[t])
        r2_expected = np.linalg.solve(eye - L_t, L_t @ r1[t] + v[t])
        np.testing.assert_allclose(
            r2[t], r2_expected, atol=1e-8,
            err_msg=f"Fixed-point equation violated at t={t}",
        )


# ---------------------------------------------------------------------------
# test_generate_scenario_all_scenarios  (smoke test)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", list(_NETWORK_SCENARIOS))
def test_generate_scenario_all_scenarios(scenario: str) -> None:
    """generate_network_path completes without error for every scenario."""
    data = generate_network_path(scenario, n=N, T=50, rng=np.random.default_rng(0))
    assert isinstance(data, dict)
    for key in ("gains", "r1", "r2", "v", "Phi"):
        assert key in data, f"Key '{key}' missing from returned dict"


# ---------------------------------------------------------------------------
# test_rate_experiment_data
# ---------------------------------------------------------------------------


def test_rate_experiment_data() -> None:
    """rate_experiment_data returns dict with T keys, each containing reps entries."""
    T_vals = (100, 200)
    reps = 3
    result = rate_experiment_data(n=N, T_vals=T_vals, reps=reps, rng=np.random.default_rng(0))

    assert set(result.keys()) == set(T_vals), (
        f"Expected keys {set(T_vals)}, got {set(result.keys())}"
    )
    for T_val in T_vals:
        assert len(result[T_val]) == reps, (
            f"Expected {reps} reps for T={T_val}, got {len(result[T_val])}"
        )
        for sample in result[T_val]:
            assert sample["r1"].shape == (T_val, N)
            assert sample["r2"].shape == (T_val, N)


# ---------------------------------------------------------------------------
# test_edge_cases
# ---------------------------------------------------------------------------


def test_edge_cases_n1_T10() -> None:
    """Single asset n=1 and minimal T=10 should not crash."""
    r1 = generate_r1(1, 10, rng=np.random.default_rng(0))
    assert r1.shape == (10, 1)

    data = generate_network_path("B", n=1, T=10, rng=np.random.default_rng(1))
    assert data["r2"].shape == (10, 1)
    assert data["Phi"].shape == (1, 1)
    assert float(data["Phi"][0, 0]) == pytest.approx(0.0)  # only off-diag filled, n=1 has none
