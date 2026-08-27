"""
Run Experiment 2: Spectral Recovery of the Transmission Matrix Q.

Steps
-----
1.  60-path outer Monte Carlo loop using baseline scenario A (rho ≈ 0.30).
    For each path, run all five spectral-recovery branches (naive,
    signed_support, heuristic_inv, svd_slab, nls) and record bias, SD, RMSE.
2.  Bootstrap coverage experiment (B=99 draws, block_len=25) on each branch:
    check whether 95 % block-bootstrap CIs cover Q_true.

Outputs (all written to results/)
----------------------------------
- exp2_spectral_bias_table.csv
- exp2_coverage_table.csv
- exp2_bias_comparison.png
- exp2_coverage_comparison.png
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dgp import generate_scenario
from src.spectral import (
    BRANCHES,
    run_bootstrap_coverage,
    run_spectral_recovery,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Bias / SD / RMSE sweep
# ---------------------------------------------------------------------------

def build_bias_table(n_paths: int = 60, T: int = 1000) -> pd.DataFrame:
    """Run spectral recovery for n_paths; aggregate bias, SD, RMSE per branch."""
    print(f"[Exp 2] Running spectral bias sweep ({n_paths} paths, T={T}) …")
    store: dict = {name: {"bias": [], "sd": [], "rmse": []} for name in BRANCHES}

    for path in range(n_paths):
        d = generate_scenario("A", T=T, seed=path)
        res = run_spectral_recovery(d, maxlags=5)
        for name in BRANCHES:
            store[name]["bias"].append(res[name]["bias"])
            store[name]["sd"].append(res[name]["sd"])
            store[name]["rmse"].append(res[name]["rmse"])
        if (path + 1) % 10 == 0:
            print(f"  path {path + 1}/{n_paths}")

    rows = []
    for name in BRANCHES:
        rows.append(
            {
                "branch": name,
                "bias_mean": float(np.mean(store[name]["bias"])),
                "bias_se": float(np.std(store[name]["bias"]) / np.sqrt(n_paths)),
                "sd_mean": float(np.mean(store[name]["sd"])),
                "rmse_mean": float(np.mean(store[name]["rmse"])),
                "rmse_se": float(np.std(store[name]["rmse"]) / np.sqrt(n_paths)),
                "n_paths": n_paths,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Bootstrap coverage
# ---------------------------------------------------------------------------

def build_coverage_table(n_outer: int = 10, T: int = 1000, B: int = 99,
                         block_len: int = 25) -> pd.DataFrame:
    """Coverage experiment: run bootstrap on n_outer outer paths; average coverage."""
    print(f"[Exp 2] Running bootstrap coverage ({n_outer} outer paths, B={B}) …")
    coverage_store: dict = {name: [] for name in BRANCHES}

    for path in range(n_outer):
        d = generate_scenario("A", T=T, seed=1000 + path)
        cov_df = run_bootstrap_coverage(d, B=B, block_len=block_len, seed=path)
        for _, row in cov_df.iterrows():
            coverage_store[row["branch"]].append(row["coverage"])
        print(f"  outer path {path + 1}/{n_outer}")

    rows = []
    for name in BRANCHES:
        vals = coverage_store[name]
        rows.append(
            {
                "branch": name,
                "coverage_mean": float(np.mean(vals)),
                "coverage_se": float(np.std(vals) / np.sqrt(len(vals))),
                "n_outer": n_outer,
                "B": B,
                "block_len": block_len,
                "nominal": 0.95,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_bias_comparison(bias_df: pd.DataFrame) -> None:
    """Grouped bar chart: bias, SD, RMSE per branch."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    branches = bias_df["branch"].tolist()
    x = np.arange(len(branches))

    for ax, (col, label) in zip(
        axes,
        [("bias_mean", "Bias"), ("sd_mean", "SD"), ("rmse_mean", "RMSE")],
    ):
        vals = bias_df[col].values
        err = bias_df.get(f"{col.replace('_mean','_se')}", pd.Series(np.zeros(len(vals)))).values
        ax.bar(x, np.abs(vals), yerr=err, capsize=4, color="steelblue", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(branches, rotation=25, ha="right", fontsize=9)
        ax.set_title(f"{label} of Q̂")
        ax.set_ylabel(f"|{label}|" if label == "Bias" else label)

    fig.suptitle("Spectral Recovery: Bias, SD, RMSE by Branch", fontsize=12)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_bias_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_coverage_comparison(cov_df: pd.DataFrame) -> None:
    """Bar chart of bootstrap coverage with 95 % nominal line."""
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(cov_df))
    ax.bar(
        x,
        cov_df["coverage_mean"].values,
        yerr=1.96 * cov_df["coverage_se"].values,
        capsize=4,
        color="steelblue",
        alpha=0.8,
    )
    ax.axhline(0.95, color="red", linestyle="--", linewidth=1.0, label="95 % nominal")
    ax.set_xticks(x)
    ax.set_xticklabels(cov_df["branch"].tolist(), rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Bootstrap coverage")
    ax.set_title("Block-Bootstrap 95 % CI Coverage by Branch")
    ax.set_ylim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp2_coverage_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Experiment 2 — Spectral Recovery")
    print("=" * 60)

    # 1. Bias table (reduced for speed; paper uses n_paths=60, T=1000)
    bias_df = build_bias_table(n_paths=20, T=750)
    out = os.path.join(RESULTS_DIR, "exp2_spectral_bias_table.csv")
    bias_df.to_csv(out, index=False)
    print(f"  Saved {out}")

    # 2. Coverage table (reduced for speed; paper uses n_outer=10, B=99)
    cov_df = build_coverage_table(n_outer=5, T=750, B=30, block_len=25)
    out = os.path.join(RESULTS_DIR, "exp2_coverage_table.csv")
    cov_df.to_csv(out, index=False)
    print(f"  Saved {out}")

    # Plots
    print("[Exp 2] Generating plots …")
    plot_bias_comparison(bias_df)
    plot_coverage_comparison(cov_df)

    print("\nExperiment 2 complete.\n")


if __name__ == "__main__":
    main()
