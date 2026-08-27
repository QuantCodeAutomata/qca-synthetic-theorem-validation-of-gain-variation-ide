"""
Run Experiment 4: Korean Empirical LETF Spillover Analysis.

Uses src.korea_empirical to generate proxy data and run the full Korean
case-study analysis (directional regressions, structural-break test,
placebo ranking, rolling estimation).

Outputs (all written to results/)
----------------------------------
- exp4_korea_regression_table.csv
- exp4_launch_break_table.csv
- exp4_rolling_coefficients.png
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

from src.korea_empirical import run_full_korea_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Build CSV tables
# ---------------------------------------------------------------------------

def build_regression_table(results: dict) -> pd.DataFrame:
    """Assemble directional-regression results for both cross-pairs."""
    reg_01 = results["regression_01"]
    reg_10 = results["regression_10"]
    rows = []
    for pair, reg in [("Samsung→SK Hynix (0→1)", reg_01), ("SK Hynix→Samsung (1→0)", reg_10)]:
        rows.append(
            {
                "pair": pair,
                "coef_beta": reg["coef_beta"],
                "t_beta": reg["t_beta"],
                "coef_delta": reg["coef_delta"],
                "t_delta": reg["t_delta"],
                "ci_delta_lo": reg["ci_delta_lo"],
                "ci_delta_hi": reg["ci_delta_hi"],
                "pval_delta": reg["pval_delta"],
                "nobs": reg["nobs"],
                "reject_5pct": bool(abs(reg["t_delta"]) > 1.96),
            }
        )
    return pd.DataFrame(rows)


def build_break_table(results: dict) -> pd.DataFrame:
    """Assemble launch-break test results + placebo ranking."""
    b01 = results["break_01"]
    b10 = results["break_10"]
    pr = results["placebo_ranking"]

    rows = [
        {
            "pair": "Samsung→SK Hynix (0→1)",
            "delta_pre": b01["delta_pre"],
            "delta_post": b01["delta_post"],
            "delta_diff": b01["delta_diff"],
            "z_break": b01["z_break"],
            "pval_break": b01["pval_break"],
            "nobs_pre": b01["nobs_pre"],
            "nobs_post": b01["nobs_post"],
            "placebo_rank": pr["rank"],
            "placebo_n": pr["n_total"],
            "placebo_pval": pr["empirical_pvalue"],
        },
        {
            "pair": "SK Hynix→Samsung (1→0)",
            "delta_pre": b10["delta_pre"],
            "delta_post": b10["delta_post"],
            "delta_diff": b10["delta_diff"],
            "z_break": b10["z_break"],
            "pval_break": b10["pval_break"],
            "nobs_pre": b10["nobs_pre"],
            "nobs_post": b10["nobs_post"],
            "placebo_rank": None,
            "placebo_n": None,
            "placebo_pval": None,
        },
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_rolling_coefficients(results: dict) -> None:
    """Three-panel plot: rolling delta, t-stat, and kappa_G over time."""
    rolling_df = results["rolling_df"]
    launch_idx = results["launch_idx"]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    ax = axes[0]
    ax.plot(rolling_df["t_end"], rolling_df["delta_hat"], color="steelblue", linewidth=0.9)
    ax.axvline(launch_idx, color="black", linestyle=":", linewidth=1.2, label="Launch")
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set_ylabel("δ̂ (rolling delta)")
    ax.set_title("Rolling Directional Regression — Samsung→SK Hynix (0→1)")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(rolling_df["t_end"], rolling_df["t_delta"], color="darkorange", linewidth=0.9)
    ax.axhline(1.96, color="red", linestyle="--", linewidth=0.8, label="±1.96")
    ax.axhline(-1.96, color="red", linestyle="--", linewidth=0.8)
    ax.axvline(launch_idx, color="black", linestyle=":", linewidth=1.2, label="Launch")
    ax.set_ylabel("NW t-statistic for δ")
    ax.legend(fontsize=9)

    ax = axes[2]
    kappa = rolling_df["kappa_G"].replace([np.inf, -np.inf], np.nan)
    ax.plot(rolling_df["t_end"], kappa, color="green", linewidth=0.9)
    ax.axvline(launch_idx, color="black", linestyle=":", linewidth=1.2, label="Launch")
    ax.set_ylabel("κ(G) — Gram condition number")
    ax.set_xlabel("t (day index)")
    ax.legend(fontsize=9)

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp4_rolling_coefficients.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Experiment 4 — Korean Empirical LETF Spillover Analysis")
    print("=" * 60)

    print("[Exp 4] Running full Korea analysis …")
    results = run_full_korea_analysis(seed=42)

    # Regression table
    reg_df = build_regression_table(results)
    out = os.path.join(RESULTS_DIR, "exp4_korea_regression_table.csv")
    reg_df.to_csv(out, index=False)
    print(f"  Saved {out}")
    print(reg_df.to_string(index=False))

    # Break table
    break_df = build_break_table(results)
    out = os.path.join(RESULTS_DIR, "exp4_launch_break_table.csv")
    break_df.to_csv(out, index=False)
    print(f"  Saved {out}")
    print(break_df.to_string(index=False))

    # Placebo summary
    pr = results["placebo_ranking"]
    print(
        f"\n  Placebo ranking: treated z = {pr['treated_z']:.3f}, "
        f"rank = {pr['rank']} / {pr['n_total']}, "
        f"empirical p-value = {pr['empirical_pvalue']:.4f}"
    )

    # Plot
    print("[Exp 4] Generating plots …")
    plot_rolling_coefficients(results)

    print("\nExperiment 4 complete.\n")


if __name__ == "__main__":
    main()
