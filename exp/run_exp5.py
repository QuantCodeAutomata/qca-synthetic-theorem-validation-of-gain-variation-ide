"""
Run Experiment 5: US Panel LETF Spillover Analysis.

Uses src.us_empirical to generate proxy panel data for two three-asset
complexes (MSTR/BTC/COIN and TSLA/NVDA/AAPL), run ordered-pair
regressions with multiplicity correction, and compute rolling κ(G).

Outputs (all written to results/)
----------------------------------
- exp5_us_table.csv
- exp5_rolling_kappa.csv
- exp5_gain_correlations.png
- exp5_rolling_kappa.png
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

from src.us_empirical import run_full_us_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Build US result table
# ---------------------------------------------------------------------------

def build_us_table(results: dict) -> pd.DataFrame:
    """Compile ordered-pair regression results with BH-adjusted p-values."""
    pair_results = results["pair_results"]
    bh = results["bh_adjustment"]
    holm = results["holm_adjustment"]

    rows = []
    for lbl, res in pair_results.items():
        rows.append(
            {
                "pair": lbl,
                "coef_beta": res["coef_beta"],
                "t_beta": res["t_beta"],
                "coef_delta": res["coef_delta"],
                "t_delta": res["t_delta"],
                "se_delta": res["se_delta"],
                "pval_delta_raw": res["pval_delta"],
                "pval_bh": bh["adjusted_pvalues"][lbl],
                "rejected_bh": bh["rejected"][lbl],
                "pval_holm": holm["adjusted_pvalues"][lbl],
                "rejected_holm": holm["rejected"][lbl],
                "nobs": res["nobs"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_gain_correlations(results: dict) -> None:
    """Heatmap of pairwise gain correlations across all 6 assets."""
    gain_corr = results["gain_corr"]
    labels = results["us_data"]["asset_labels"]
    n = len(labels)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(gain_corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(
                j, i, f"{gain_corr[i, j]:.2f}",
                ha="center", va="center", fontsize=8,
                color="white" if abs(gain_corr[i, j]) > 0.5 else "black",
            )

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Pearson correlation")
    ax.set_title("Pairwise Gain (γ) Correlations — US Panel")
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp5_gain_correlations.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_rolling_kappa(results: dict) -> None:
    """Line plot of rolling κ(G) with W=250 window over the full sample."""
    kappa = results["rolling_kappa"]
    T = results["T"]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(kappa.index, kappa.values, color="steelblue", linewidth=0.9, label="κ(G)")
    ax.set_xlabel("t (day index)")
    ax.set_ylabel("Condition number κ(G)")
    ax.set_title("Rolling Gram-Matrix Condition Number — US Panel (W=250)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp5_rolling_kappa.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Experiment 5 — US Panel LETF Spillover Analysis")
    print("=" * 60)

    print("[Exp 5] Running full US analysis …")
    results = run_full_us_analysis(seed=42)

    # US regression table
    us_df = build_us_table(results)
    out = os.path.join(RESULTS_DIR, "exp5_us_table.csv")
    us_df.to_csv(out, index=False)
    print(f"  Saved {out}")
    print(us_df.to_string(index=False))

    # Rolling kappa CSV
    kappa_df = results["rolling_kappa"].to_frame()
    out = os.path.join(RESULTS_DIR, "exp5_rolling_kappa.csv")
    kappa_df.to_csv(out)
    print(f"  Saved {out}")

    # Multiplicity summary
    bh = results["bh_adjustment"]
    holm = results["holm_adjustment"]
    print(
        f"\n  BH correction : {bh['n_rejected']} / {bh['n_tests']} pairs rejected at 5 % FDR"
    )
    print(
        f"  Holm correction: {holm['n_rejected']} / {holm['n_tests']} pairs rejected at 5 % FWER"
    )

    # Gain-correlation summary
    gc = results["gain_corr"]
    n = gc.shape[0]
    off = gc[~np.eye(n, dtype=bool)]
    print(f"\n  Gain correlation range: [{off.min():.3f}, {off.max():.3f}]")
    print(f"  Mean gain correlation : {off.mean():.3f}")

    # Plots
    print("[Exp 5] Generating plots …")
    plot_gain_correlations(results)
    plot_rolling_kappa(results)

    print("\nExperiment 5 complete.\n")


if __name__ == "__main__":
    main()
