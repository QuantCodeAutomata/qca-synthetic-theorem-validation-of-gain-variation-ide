# AGENTS.md — Repository Knowledge Base

## Project Overview

Quantitative finance experiment repository studying **LETF (Leveraged ETF)
rebalancing spillover** from intraday to overnight returns.

**Research question**: Does the daily rebalancing demand of LETFs create a
gain-mediated transmission channel from daytime price moves to the next
overnight return of correlated assets?

---

## Directory Structure

```
/workspace/project/
├── src/                    # Core library modules
│   ├── dgp.py              # Data generating process + scenario catalogue
│   ├── identification.py   # Algorithm 1, benchmarks, theorem diagnostics
│   ├── spectral.py         # Spectral recovery of transmission matrix Q
│   ├── monitor.py          # Rolling sequential monitor / alarm rules
│   ├── korea_empirical.py  # Korean LETF case study (synthetic proxy)
│   └── us_empirical.py     # US panel LETF study (synthetic proxy)
├── exp/                    # Experiment runner scripts
│   ├── __init__.py
│   ├── run_exp1.py         # Scenario MC sweep + theorem validation
│   ├── run_exp2.py         # Spectral recovery + bootstrap coverage
│   ├── run_exp3.py         # Rolling sequential monitor
│   ├── run_exp4.py         # Korean empirical analysis
│   └── run_exp5.py         # US panel empirical analysis
├── results/                # All CSV outputs and PNG plots (git-ignored)
├── tests/                  # Test suite
└── data/                   # Raw / processed data (not checked in)
```

---

## Environment

| Package      | Version |
|-------------|---------|
| Python       | 3.12    |
| numpy        | 1.26.4  |
| pandas       | 2.2.2   |
| scipy        | 1.14.1  |
| statsmodels  | 0.14.2  |
| matplotlib   | 3.11.1  |

No additional packages needed; do **not** add seaborn.

---

## Econometric Model

### Transmission equation (nighttime returns)

```
r_on[i,t] = α_i
           + β_own · r_day[i,t]
           + Σ_{j≠i} δ · r_day[j,t] · γ̃_lag[j,t]
           + η_i[t]
```

where

* `r_day[j,t]` — intraday log-return of asset j
* `γ̃_lag[j,t]` = `γ_lag[j,t] − mean_t(γ_lag[j,·])` — **demeaned** lagged gain-to-ADV ratio (critical: use demeaned version as interaction term to avoid collinearity with `r_day`)
* `δ` — spillover coefficient (identified from gain variation)
* Gain `γ_{j,t} = K_{j,t} / ADV_j`; `K_{j,t} = Σ_f A_{f,t}(m_f² − m_f)` — LETF rebalancing pressure

### Key identification condition

Theorem 1 requires `kappa_G = λ_max(G) / λ_min(G) < ∞` where `G = (1/T) Σ_t γ̃_t γ̃_t'` (gain Gram matrix). λ_min(Q) > 0 is the moment condition for consistent estimation of δ.

---

## Core Module API

### `src/dgp.py`

```python
generate_scenario(name, T=1000, seed=None, **overrides) -> dict
```
Returns dict with keys:
- `r_day`       : (T, n) intraday returns
- `r_on`        : (T, n) overnight returns
- `K_t`         : (T, n) raw LETF rebalancing gain
- `gamma_t`     : (T, n) normalised gain (K/ADV)
- `gamma_lag`   : (T, n) one-period lag of gamma_t
- `gamma_tilde` : (T, n) **demeaned** gamma_lag — use as interaction regressor
- `ADV`         : (n,) average daily volume
- `beta_true`, `delta_true`, `leverages`, `rho`, `kappa_G`, `scenario`, `T`

Scenario catalogue: `A`, `A2`, `B`, `C`, `D`  
(A=mixed leverage 2/3, A2=all-2, B=all-3, C=low rho, D=null δ=0)

```python
compute_lambda_min_Q(r_day, gamma_tilde) -> float
compute_kappa_G(gamma) -> float
```

### `src/identification.py`

```python
run_algorithm1(data, maxlags=5, alpha=0.05) -> dict
# Returns: pairs_results (list of per-pair dicts), power_or_size, rmse_delta,
#           kappa_G, lambda_min_Q, delta_true
# Per-pair dict keys: pair, delta_hat, t_delta, se_delta, beta_hat, reject, delta_true
# Uses data["gamma_tilde"] as interaction term

run_level_benchmark(data, maxlags=5, alpha=0.05) -> dict
run_granger_benchmark(data, maxlags=5, alpha=0.05) -> dict
run_vr_benchmark(data, alpha=0.05) -> dict

run_theorem_diagnostics(data, maxlags=5) -> dict
# Returns: kappa_G, lambda_min_Q, th1_pass, th2_pass, th3_pass,
#          delta_hat, delta_true, rmse, t_stat

run_mc_sweep(scenario, n_paths, T, seed_start) -> dict
run_gain_strength_sweep(rho_targets, T, n_paths, seed_start) -> dict
run_rmse_rate_experiment(T_grid, n_paths, seed_start) -> dict
```

### `src/spectral.py`

Spectral recovery of the full n×n transmission matrix Q.

```python
run_spectral_recovery(data, maxlags=5) -> dict
# branches: naive, signed_support, heuristic_inv, svd_slab, nls
# Returns Q_hat per branch + RMSE vs Q_true

run_bootstrap_coverage(data, B=99, block_len=25, maxlags=5, alpha=0.05) -> dict
# Block bootstrap CI coverage for each spectral branch
```

### `src/monitor.py`

```python
generate_monitor_data(T, tau, delta_alt, arm, seed=None) -> dict
# arm = 'null' or 'treated'; tau = changepoint index; delta_alt = post-change delta
# Returns: r_day (T,n), r_on (T,n), gamma_tilde (T,n) — pass gamma_tilde to rolling_z_series

rolling_z_series(r_on, r_day, gamma_tilde, W=250, step=5, maxlags=5) -> pd.DataFrame
# Rolling W-day windows; returns DataFrame with columns: t_end, delta_hat, t_stat, se_delta

detect_alarm(z_series, threshold, consec_steps) -> int | None
# Returns first alarm index or None

run_monitor_path(data, W, step, threshold, consec_steps, maxlags) -> dict
run_monitor_experiment(n_paths_null, n_paths_treated, T, tau, W, step,
                        alarm_rules, seed_start) -> pd.DataFrame
```

### `src/korea_empirical.py`

```python
generate_korea_proxy_data(T, seed) -> dict
# Synthetic Korean LETF proxy (Samsung + SK Hynix, 2 assets)
# Keys: r_day (T,2), r_on (T,2), K_t (T,2), gamma_t (T,2),
#       gamma_tilde (T,2), launch_idx, n_placebo=14

generate_placebo_universe(n_placebo, T, seed) -> dict
# 14 non-treated assets, no gain variation

run_directional_regression(r_on_i, r_sender_j, gamma_tilde_j,
                           controls=None, maxlags=5) -> dict
# OLS + NW HAC; returns coef_beta, coef_delta, t_beta, t_delta,
#                        nobs, ci_delta_lo, ci_delta_hi, pval_delta

run_launch_break_test(r_on_i, r_sender_j, gamma_tilde_j,
                      launch_idx, maxlags=5) -> dict
# Pre/post split; Chow-style NW z-stat
# Returns delta_pre, delta_post, delta_diff, z_break, pval_break,
#         t_pre, t_post, nobs_pre, nobs_post

run_placebo_ranking(treated_z, placebo_assets_r, gamma_t,
                    launch_idx, maxlags=5) -> dict
# 182 ordered placebo pairs; returns rank, empirical_pvalue

run_rolling_korea(r_on, r_sender, gamma_t, W=40, maxlags=5) -> pd.DataFrame
# 40-day rolling delta and t-stat

run_full_korea_analysis(seed=42) -> dict
```

### `src/us_empirical.py`

```python
generate_us_proxy_data(T=500, seed=42) -> dict
# Two complexes: MSTR/BTC/COIN (complex 0) + TSLA/NVDA/AAPL (complex 1)
# Keys: r_day (T,6), r_on (T,6), K_t (T,6), gamma_lag (T,6),
#       gamma_tilde_lag (T,6),  ← use this as interaction regressor
#       qqq (T,), leave_out (T,), complex_ids (6,), asset_labels,
#       gain_corr (6,6), kappa_G, T

compute_gain_correlation(gamma_t) -> np.ndarray  # pairwise corr matrix
compute_rolling_gram_condition(gamma_t, W=250) -> pd.Series  # kappa(G) series

run_us_ordered_pair_regression(r_receiver, r_sender, gamma_tilde_sender,
                               controls, maxlags=5) -> dict
# Returns coef_alpha/beta/delta, t_alpha/beta/delta, se_delta, pval_delta,
#         reject_delta, nobs

run_multiplicity_adjustment(pvalues_dict, method='bh') -> dict
# method: 'bh' (Benjamini-Hochberg) or 'holm'
# Returns adjusted_pvalues, rejected, n_rejected, method

run_full_us_analysis(seed=42) -> dict
```

---

## Critical Design Decisions

### ⚠️ gamma_tilde vs gamma_lag

**Always use `gamma_tilde` (demeaned) as the interaction regressor**, not raw `gamma_lag`.

Reason: `gamma_lag` is near-constant over short windows → collinear with `r_day` in the OLS X matrix → near-singular normal equations → inflated standard errors and unstable t-stats.

Fix applied in every module:
```python
gamma_tilde = gamma_lag - gamma_lag.mean(axis=0)  # demean per asset
```

- `dgp.py`: `generate_scenario()` returns `data["gamma_tilde"]`
- `identification.py`: `run_algorithm1(data)` reads `data["gamma_tilde"]`
- `spectral.py`: `_estimate_Q_raw()` uses `gamma_tilde`
- `monitor.py`: `rolling_z_series(r_on, r_day, gamma_tilde, ...)` — caller passes demeaned
- `korea_empirical.py`: `run_directional_regression()` uses `gamma_tilde_j` param
- `us_empirical.py`: `run_full_us_analysis()` passes `gamma_tilde_lag[:, j]`

### NW HAC inference

All regressions use `statsmodels.regression.linear_model.OLS.fit(cov_type='HAC', cov_kwds={'maxlags': maxlags})` for Newey-West standard errors. Default `maxlags=5`.

### Gain process

AR(1): `γ_t = φ·γ_{t-1} + ε_t`, `φ=0.92`, innovation sd tuned so `std(γ)=rho`.  
Long-run variance = `σ_innov² / (1-φ²)` → `σ_innov = rho * sqrt(1-φ²)`.

---

## Experiment Runners

| Script           | Key parameters                              | Key outputs                                        |
|-----------------|--------------------------------------------|----------------------------------------------------|
| `run_exp1.py`    | 200 paths × 5 scenarios, T=1000            | scenario_table, theorem_diagnostics, rmse_rate     |
| `run_exp2.py`    | 60 bias paths + 10 bootstrap outer paths   | spectral_bias_table, coverage_table                |
| `run_exp3.py`    | 40 paths × 2 arms, T=1000, τ=600           | monitor_table, alarm_traces                        |
| `run_exp4.py`    | Korea proxy, T=500, 14 placebos            | korea_regression_table, launch_break_table         |
| `run_exp5.py`    | US proxy, T=500, 12 within-complex pairs   | us_table, rolling_kappa                            |

Run from project root:
```bash
cd /workspace/project
python exp/run_exp1.py   # ~8 min
python exp/run_exp2.py   # ~3 min
python exp/run_exp3.py   # ~30 sec
python exp/run_exp4.py   # ~5 sec
python exp/run_exp5.py   # ~5 sec
```

All outputs land in `results/`. Both CSV tables and PNG plots are saved.

---

## Verified Benchmark Results (seed=42, T=1000)

### Exp 1 — Scenario A (power test)
- Algorithm 1 power: **1.000** (200/200 paths reject at 5%)
- Level benchmark power: **~1.2%** (no power — as expected)
- Granger power: **~12.6%**
- VR power: **93.8%**
- RMSE(δ): **0.039** (true δ=0.50)
- kappa_G: **1.96**

### Exp 1 — Scenario D (size test, δ=0)
- Algorithm 1 size: **5.9%** (close to nominal 5%)
- VR size: **100%** (not a valid size-controlled test)

### Exp 1 — RMSE rate
- OLS slope log(RMSE) on log(T): **−0.517** (theory predicts −0.5) ✓

### Exp 3 — Monitor (W=250, step=5, τ=600)
| Rule (c, k) | FAR  | Power | Avg lag |
|------------|------|-------|---------|
| (2.576, 2)  | 32.5% | 90.0% | 119     |
| (3.09, 2)   | 17.5% | 95.0% | 135     |
| (3.09, 4)   | 12.5% | 97.5% | 146     |
| (3.72, 2)   | 10.0% | 97.5% | 156     |
| (3.72, 3)   | 7.5%  | 97.5% | 161     |

### Exp 4 — Korea (T=500)
- Samsung→SK Hynix: δ̂=0.571, t=15.35 (p≈3.6×10⁻⁵³)
- Post-break δ̂=0.642; placebo rank 1/183, p=0.0055

### Exp 5 — US (T=500)
- 12/12 within-complex pairs significant after BH and Holm correction
- t-stats range 11–20 across all pairs

---

## Common Pitfalls

1. **Do not use `gamma_lag` directly as regressor** — always demean first.
2. **`generate_scenario()` returns `gamma_tilde` (not `gamma`)** — use `data["gamma_tilde"]` in identification/spectral/monitor calls.
3. **Korea module**: `run_directional_regression` expects raw `gamma_tilde` values, not a lagged slice — the function itself does no further lagging.
4. **US module**: `generate_us_proxy_data` returns both `gamma_lag` (raw, for gain correlations) and `gamma_tilde_lag` (demeaned, for regressions). Always use `gamma_tilde_lag` in pair regressions.
5. **Spectral branches**: `svd_slab` has large bias (−0.12) and poor bootstrap coverage (13%) due to rank truncation. `naive`/`signed_support` have near-zero bias and ~93% coverage.
6. **Monitor**: `rolling_z_series` caller must pass the already-demeaned `gamma_tilde` array; the function does not demean internally.
7. **Results directory**: scripts use relative path `../results/` from `exp/`. Always run from `/workspace/project` root, or the path resolution will break.

---

## Network-Model Extension (Sparse Phi, Discrete Gains)

A second-layer network model was added to support identification tests with
a sparse transmission matrix Phi and discrete gains in {0.5, 1.0, 1.5}.

### New source modules

| Module | Purpose |
|--------|---------|
| `src/estimators.py` | `algorithm1`, `run_ols_robust` (HC3), `full_interaction_regression` |
| `src/metrics.py` | `compute_power`, `compute_size`, `rmse`, `classify_zero_edges`, `reachability_unreachable_rate`, `rmse_rate_shrink_factors` |
| `src/spectral_recovery.py` | `perron_root`, `naive_plugin`, `svd_slab`, `moving_block_bootstrap`, `root`, `heuristic_inversion` |
| `src/rolling_monitor.py` | `window_endpoints`, `generate_null_arm`, `estimate_window_detector`, `consecutive_exceedance`, `count_alarms` |

### Network-model DGP API (`src/dgp.py` extension)

```python
GAIN_VALUES = np.array([0.5, 1.0, 1.5])
_NETWORK_SCENARIOS = ("A", "A2", "B", "C", "D")

build_sparse_phi_structure(n, rng=None) -> np.ndarray
# Returns n×n nonneg Phi, diag=0, exactly min(4, n*(n-1)) nonzero off-diag,
# scaled so max_row_sum(Phi) * max(GAIN_VALUES) <= 0.75 (guarantees rho(L_t)<1)

generate_gains_scenarios(scenario, n=3, T=200, rng=None) -> np.ndarray  # (T, n)
# A=common draw, A2=independent draws, B=constant 1.0, C=two-node common, D=biased

generate_r1(n, T, rng=None) -> np.ndarray  # (T, n) ~ N(0, I)

generate_network_path(scenario, n=3, T=200, Phi=None, sigma_v=0.05, rng=None) -> dict
# Returns: gains (T,n), r1 (T,n), r2 (T,n), v (T,n), Phi (n,n)
# Equilibrium: r2_t = (I - Phi@diag(gains_t))^{-1}(Phi@diag(gains_t) r1_t + v_t)

rate_experiment_data(n=3, T_vals=(100,200,500), reps=10, scenario="A", rng=None)
# -> dict[int, list[dict]]  (T -> list of generate_network_path results)
```

### Identification helpers API (`src/identification.py` extension)

```python
standardize_gains(gains) -> np.ndarray   # col-wise (mean 0, std 1); zeros for const cols
gain_gram(gains) -> np.ndarray           # gains.T @ gains / T
kappa_G(gains) -> float                  # cond(G); inf when G is rank-deficient
lambda_min_Q(gains) -> float             # min eigenvalue of G
check_theorem1(gains, threshold=1e-6) -> Theorem1Result(varies, kappa_G, lambda_min)
jacobian(Phi, gains, r1) -> np.ndarray   # kron(G, R), shape (n², n²)
derivative_slab(gains, k) -> np.ndarray  # outer(demeaned_col_k, demeaned_col_k)/T; rank-1
```

### Stability guarantee note

`build_sparse_phi_structure` scales by **max_row_sum**, not spectral radius.
The L∞ norm bound `rho(Phi @ diag(g)) ≤ max_row_sum(Phi) * max(g)` ensures
`rho(L_t) < 1` for all t. A spectral-radius-based scaling alone does NOT
guarantee this because `rho(Phi @ diag(g)) ≠ rho(Phi) * max(g)` in general.

### `kappa_G` returns inf for rank-1 Gram matrix (Scenario A)

Scenario A (all nodes share one draw) makes G = ones-matrix (rank 1).
The function filters out singular values < 1e-10 and returns `inf` when fewer
than n singular values remain, signalling rank deficiency.

---

## Test Suite

Run all 72 tests (≈1 s) from the project root:

```bash
cd /workspace/project
python -m pytest tests/ -v
```

| Test file | # tests | What it covers |
|-----------|---------|----------------|
| `tests/test_dgp.py` | 17 | gains values/shapes, Phi structure, spectral stability, fixed-point, rate experiment, edge cases |
| `tests/test_identification.py` | 11 | standardization, Gram PSD, kappa_G scenarios, Theorem 1, Jacobian rank, derivative slab |
| `tests/test_estimators.py` | 7 | Algorithm 1 power/sign, formula check, OLS shapes, interaction tensor, edge cases |
| `tests/test_metrics.py` | 10 | power/size [0,1], RMSE, zero-edge classification, reachability rate, shrink factors |
| `tests/test_spectral_recovery.py` | 10 | perron_root, plug-in bias, SVD slab, bootstrap CI, root function, heuristic inversion |
| `tests/test_rolling_monitor.py` | 10 | window endpoints, null arm, detector output, alarm rules, consecutive-exceedance logic |

---

## Adding New Experiments

1. Add the DGP variant or scenario parameter override in `src/dgp.py`.
2. Add the estimator/benchmark in `src/identification.py` or a new module.
3. Create `exp/run_expN.py` following the existing pattern:
   - Print a header banner
   - Call `run_full_*_analysis()` or the MC sweep function
   - Save CSV to `results/expN_*.csv` using `RESULTS_DIR = Path(__file__).parent.parent / "results"`
   - Save PNG plots to same directory
   - Print "Experiment N complete." at the end
4. Update this file with the new benchmark results.
