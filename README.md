# QCA: Synthetic Theorem-Validation of Gain-Variation Identification

A Python research repository implementing and validating the gain-variation identification
framework for feedback coupling in fixed-point structural models. The experiments cover
synthetic Monte Carlo validation, spectral recovery, rolling sequential monitoring, and
empirical case studies (Korea LETF spillover and U.S. placebo panels).

## Repository Structure

```
.
├── data/              # Data directory (synthetic only; no raw market data committed)
├── src/               # Core library modules
│   ├── dgp.py                  # Data-generating process (all scenarios A–D)
│   ├── identification.py       # G, Q, Jacobian, derivative-slab diagnostics
│   ├── estimators.py           # Algorithm 1, full-interaction regression, benchmarks
│   ├── spectral.py             # Spectral recovery branches (naive, SVD, NLS, bootstrap)
│   ├── monitor.py              # Rolling sequential monitor
│   ├── metrics.py              # Power, size, RMSE, reachability
│   ├── korea_empirical.py      # Korea LETF gain/regression module
│   └── us_empirical.py         # U.S. panel gain/regression module
├── exp/               # Experiment runners
│   ├── run_exp1.py             # Exp 1: Theorem validation & Algorithm 1
│   ├── run_exp2.py             # Exp 2: Spectral recovery & inference
│   ├── run_exp3.py             # Exp 3: Rolling monitoring
│   ├── run_exp4.py             # Exp 4: Korea empirical case study
│   └── run_exp5.py             # Exp 5: U.S. placebo panel
├── tests/             # pytest test suite (72 tests)
├── results/           # Output tables, plots, and RESULTS.md
└── AGENTS.md          # Repository-specific persistent memory
```

## Installation

All required packages are pre-installed in the environment. Core dependencies:

```
numpy, scipy, pandas, statsmodels, networkx, matplotlib, seaborn, joblib
```

## Running Experiments

Run each experiment individually:

```bash
python exp/run_exp1.py   # ~2 min — Theorem validation, Algorithm 1 Monte Carlo
python exp/run_exp2.py   # ~1 min — Spectral recovery bias & bootstrap coverage
python exp/run_exp3.py   # ~1 min — Rolling sequential monitor
python exp/run_exp4.py   # ~30 s  — Korea LETF empirical (synthetic proxy)
python exp/run_exp5.py   # ~30 s  — U.S. panel (synthetic proxy)
```

All outputs (CSV tables and PNG plots) are saved to `results/`.

## Running Tests

```bash
pytest tests/ -v
```

72 tests covering DGP, identification, estimators, spectral recovery, rolling monitor,
and metrics modules.

## Experiment Summaries

### Exp 1 — Synthetic Theorem Validation
Validates Theorems 1–3 via Monte Carlo across scenarios A (staircase gains), A2 (regime
switching), B (constant gains → non-identification), C (exclusion violation), and D
(size/false-alarm benchmark). Also runs RMSE rate experiment over `T ∈ {250,750,2250}`.

### Exp 2 — Spectral Recovery
Compares naive plug-in, heuristic inversion, SVD slab, and NLS branches for recovering
the spectral radius ρ(L). Also evaluates interval coverage via block bootstrap vs delta
method.

### Exp 3 — Rolling Sequential Monitor
Implements an online alarm system with 151 overlapping windows (W=250, step=5) and five
threshold/persistence rules. Reports FAR, detection power, and delay distributions.

### Exp 4 — Korea LETF Case Study
Empirical screening for the Samsung Electronics / SK Hynix cross-effect with launch-break
contrast and 182-pair placebo ranking. (Synthetic proxy since live Korean data requires
a licensed vendor.)

### Exp 5 — U.S. Placebo Panel
Tests gain-interaction coefficients for MSTR/BTC/COIN and TSLA/NVDA/AAPL complexes,
with multiplicity-adjusted inference and rolling Gram condition-number diagnostics.

## Key Results

See [`results/RESULTS.md`](results/RESULTS.md) for full tables and commentary.

## Design Choices

* All DGPs are **constraint-matched**: exact paper parameters are underspecified, so
  we choose values that satisfy the stated spectral-radius and conditioning targets.
* Scenario B (constant gains) is correctly detected as unidentified at the gain-
  standardization stage before estimation.
* Random seeds are fixed per path for reproducibility; each experiment logs realized
  κ(G), λ_min(Q̂), and spectral radii.
* Korea and U.S. empirical experiments use synthetic proxies; live data requires a
  licensed market-data vendor (see `src/korea_empirical.py` and `src/us_empirical.py`).
