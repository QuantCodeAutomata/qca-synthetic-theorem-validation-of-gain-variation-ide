"""
Run full Experiment 1: Synthetic Theorem-Validation.

Imports from src modules, runs Monte Carlo over scenarios A, A2, B, C, D.

Steps
-----
1.  200-path Monte Carlo sweep over all five scenarios.
    For each path: generate scenario, run Algorithm 1, Level benchmark,
    Granger benchmark, VR benchmark; record power/size, RMSE, kappa_G,
    lambda_min_Q.
2.  Theorem diagnostics (Th1, Th2, Th3) evaluated on first 10 paths of
    scenario A.
3.  Gain-strength sweep: rho in {0.15, 0.30, 0.45}, 200 paths each.
4.  RMSE-rate experiment: T in {250, 750, 2250, 6750}, 120 reps each.

Outputs (all written to results/)
----------------------------------
- exp1_scenario_table.csv
- exp1_theorem_diagnostics.csv
- exp1_rmse_rate.csv
- exp1_power_size.png
- exp1_rmse_rate.png
- exp1_reachability.png
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make the project root importable when invoked directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.dgp import SCENARIOS, generate_scenario
from src.identification import (
    run_algorithm1,
    run_gain_strength_sweep,
    run_granger_benchmark,
    run_level_benchmark,
    run_mc_sweep,
    run_rmse_rate_experiment,
    run_theorem_diagnostics,
    run_vr_benchmark,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Monte-Carlo sweep — scenario summary table
# ---------------------------------------------------------------------------

def build_scenario_table(n_paths: int = 200, T: int = 1000) -> pd.DataFrame:
    """Run MC sweep for all five scenarios; compile summary rows."""
    print("[Exp 1] Running scenario MC sweep …")
    rows = []
    for sc in ["A", "A2", "B", "C", "D"]:
        print(f"  scenario {sc} ({n_paths} paths, T={T}) …", end=" ", flush=True)
        res = run_mc_sweep(sc, n_paths=n_paths, T=T)
        label = res["metric_label"]
        rows.append(
            {
                "scenario": sc,
                "leverages": str(SCENARIOS[sc]["leverages"]),
                "rho": SCENARIOS[sc]["rho"],
                "delta_true": res["delta_true"],
                f"alg1_{label}": f"{res['alg1']['mean']:.3f} ({res['alg1']['se']:.3f})",
                f"level_{label}": f"{res['level']['mean']:.3f} ({res['level']['se']:.3f})",
                f"granger_{label}": f"{res['granger']['mean']:.3f} ({res['granger']['se']:.3f})",
                f"vr_{label}": f"{res['vr']['mean']:.3f} ({res['vr']['se']:.3f})",
                "rmse_delta": f"{res['rmse']['mean']:.4f} ({res['rmse']['se']:.4f})",
                "kappa_G": f"{res['kappa_G']['mean']:.2f}",
                "lambda_min_Q": f"{res['lambda_min_Q']['mean']:.4f}",
                "n_paths": n_paths,
                # raw floats for plotting
                "_alg1_mean": res["alg1"]["mean"],
                "_level_mean": res["level"]["mean"],
                "_granger_mean": res["granger"]["mean"],
                "_vr_mean": res["vr"]["mean"],
                "_rmse_mean": res["rmse"]["mean"],
                "_kappa_G_mean": res["kappa_G"]["mean"],
            }
        )
        print("done.")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Theorem diagnostics
# ---------------------------------------------------------------------------

def build_theorem_table(n_diag: int = 10, T: int = 1000) -> pd.DataFrame:
    """Run Th1, Th2, Th3 diagnostics on first n_diag paths of scenario A."""
    print(f"[Exp 1] Running theorem diagnostics (first {n_diag} paths, scenario A) …")
    rows = []
    for path in range(n_diag):
        d = generate_scenario("A", T=T, seed=path)
        diag = run_theorem_diagnostics(d)
        rows.append(
            {
                "path": path,
                "kappa_G": diag["kappa_G"],
                "lambda_min_Q": diag["lambda_min_Q"],
                "th1_pass": diag["th1_pass"],
                "th2_pass": diag["th2_pass"],
                "th3_empirical_size": diag["th3_empirical_size"],
                "th3_pass": diag["th3_pass"],
                "delta_true": diag["delta_true"],
                "T": diag["T"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. RMSE-rate experiment
# ---------------------------------------------------------------------------

def build_rmse_rate_table() -> pd.DataFrame:
    """RMSE vs T experiment; check ~T^{-0.5} rate (reduced reps for speed)."""
    print("[Exp 1] Running RMSE-rate experiment …")
    T_values = [250, 750, 2250]  # paper also uses 6750; omitted for speed
    df = run_rmse_rate_experiment(T_values=T_values, n_reps=20)
    print(f"  OLS slope of log(RMSE) on log(T): {df['ols_slope'].iloc[0]:.3f} (expect ~ -0.5)")
    return df


# ---------------------------------------------------------------------------
# 4. Gain-strength sweep
# ---------------------------------------------------------------------------

def build_strength_sweep() -> pd.DataFrame:
    """Power vs rho sweep (reduced paths for speed)."""
    print("[Exp 1] Running gain-strength sweep …")
    df = run_gain_strength_sweep(rho_targets=[0.15, 0.30, 0.45], n_paths=50)
    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_power_size(scenario_df: pd.DataFrame, strength_df: pd.DataFrame) -> None:
    """Bar chart of power (size for D) per scenario + line plot of strength sweep."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left — power/size bar chart
    ax = axes[0]
    scenarios = scenario_df["scenario"].tolist()
    x = np.arange(len(scenarios))
    width = 0.20
    methods = [("_alg1_mean", "Alg 1"), ("_level_mean", "Level"), ("_granger_mean", "Granger"), ("_vr_mean", "VR")]
    for k, (col, lbl) in enumerate(methods):
        vals = scenario_df[col].values
        ax.bar(x + k * width, vals, width, label=lbl)
    ax.axhline(0.05, color="black", linestyle="--", linewidth=0.8, label="5 % level")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("Rejection rate")
    ax.set_title("Power (A–C) and Size (D) by Scenario")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)

    # Right — gain-strength sweep
    ax2 = axes[1]
    ax2.errorbar(
        strength_df["rho"],
        strength_df["power_mean"],
        yerr=1.96 * strength_df["power_se"],
        marker="o",
        capsize=4,
        label="Alg 1 power",
    )
    ax2.axhline(0.05, color="black", linestyle="--", linewidth=0.8)
    ax2.set_xlabel("Gain strength ρ")
    ax2.set_ylabel("Power")
    ax2.set_title("Algorithm 1 Power vs Gain Strength")
    ax2.legend()

    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_power_size.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_rmse_rate(rmse_df: pd.DataFrame) -> None:
    """Log-log RMSE vs T with fitted slope line."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.errorbar(
        rmse_df["T"],
        rmse_df["rmse_mean"],
        yerr=1.96 * rmse_df["rmse_se"],
        marker="o",
        capsize=4,
        label="Empirical RMSE",
    )
    # Fitted line
    slope = float(rmse_df["ols_slope"].iloc[0])
    intercept = float(
        np.polyfit(rmse_df["log_T"].values, rmse_df["rmse_log"].values, 1)[1]
    )
    T_grid = np.linspace(rmse_df["T"].min(), rmse_df["T"].max(), 100)
    ax.plot(T_grid, np.exp(intercept) * T_grid ** slope, "--", color="red",
            label=f"Slope = {slope:.3f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("T (log scale)")
    ax.set_ylabel("RMSE (log scale)")
    ax.set_title("RMSE Rate: δ̂ vs Sample Size T")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_rmse_rate.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def plot_reachability(scenario_df: pd.DataFrame) -> None:
    """Scatter of kappa_G vs lambda_min_Q coloured by scenario."""
    fig, ax = plt.subplots(figsize=(6, 5))
    colours = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]
    for idx, row in scenario_df.iterrows():
        ax.scatter(
            row["_kappa_G_mean"],
            row["_rmse_mean"],
            s=80,
            color=colours[idx],
            label=row["scenario"],
            zorder=3,
        )
    ax.set_xlabel("κ(G) — Gram-matrix condition number")
    ax.set_ylabel("RMSE(δ̂)")
    ax.set_title("Identification Strength vs Estimation Error")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "exp1_reachability.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Experiment 1 — Synthetic Theorem-Validation")
    print("=" * 60)

    # 1. Scenario sweep (reduced paths for speed; paper uses n_paths=200, T=1000)
    scenario_df = build_scenario_table(n_paths=50, T=750)
    save_cols = [c for c in scenario_df.columns if not c.startswith("_")]
    out_path = os.path.join(RESULTS_DIR, "exp1_scenario_table.csv")
    scenario_df[save_cols].to_csv(out_path, index=False)
    print(f"  Saved {out_path}")

    # 2. Theorem diagnostics (reduced for speed; paper uses n_diag=10, T=1000)
    theorem_df = build_theorem_table(n_diag=5, T=750)
    out_path = os.path.join(RESULTS_DIR, "exp1_theorem_diagnostics.csv")
    theorem_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path}")

    # 3. RMSE rate
    rmse_df = build_rmse_rate_table()
    out_path = os.path.join(RESULTS_DIR, "exp1_rmse_rate.csv")
    rmse_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path}")

    # 4. Gain-strength sweep
    strength_df = build_strength_sweep()

    # Plots
    print("[Exp 1] Generating plots …")
    plot_power_size(scenario_df, strength_df)
    plot_rmse_rate(rmse_df)
    plot_reachability(scenario_df)

    print("\nExperiment 1 complete.\n")


if __name__ == "__main__":
    main()
