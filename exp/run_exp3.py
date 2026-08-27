"""
Run Experiment 3: Rolling Sequential Monitor for Structural Breaks.

Configuration
-------------
- 40 paths per arm (null and treated)
- T = 1000, tau = 600 (change-point), W = 250 (window), step = 5
- delta_alt = 0.50 (post-change spillover coefficient)
- 5 alarm rules: (2.576,2), (3.09,2), (3.09,4), (3.72,2), (3.72,3)

Outputs (all written to results/)
----------------------------------
- exp3_monitor_table.csv
- exp3_alarm_traces.png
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

from src.monitor import DEFAULT_ALARM_RULES, run_monitor_experiment

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_alarm_traces(alarm_traces: list, tau: int, alarm_rules: list) -> None:
    """Plot z-statistic traces for representative null and treated paths."""
    null_traces = [(arm, p, df) for arm, p, df in alarm_traces if arm == "null"]
    treated_traces = [(arm, p, df) for arm, p, df in alarm_traces if arm == "treated"]

    n_null = min(3, len(null_traces))
    n_treated = min(3, len(treated_traces))
    fig, axes = plt.subplots(2, max(n_null, n_treated, 1), figsize=(13, 8), squeeze=False)

    thresholds = sorted({r[0] for r in alarm_rules})
    colours = ["tab:red", "tab:orange", "tab:purple"]

    for col, (arm, path, df) in enumerate(null_traces[:n_null]):
        ax = axes[0][col]
        ax.plot(df["t_end"], df["t_stat"], color="steelblue", linewidth=0.8, label="|z_t|")
        for thresh, col_c in zip(thresholds, colours):
            ax.axhline(thresh, linestyle="--", linewidth=0.7, color=col_c, label=f"c={thresh}")
            ax.axhline(-thresh, linestyle="--", linewidth=0.7, color=col_c)
        ax.set_title(f"Null arm – path {path}")
        ax.set_xlabel("t")
        ax.set_ylabel("z-statistic")
        if col == 0:
            ax.legend(fontsize=7)

    for col, (arm, path, df) in enumerate(treated_traces[:n_treated]):
        ax = axes[1][col]
        ax.plot(df["t_end"], df["t_stat"], color="darkorange", linewidth=0.8, label="|z_t|")
        for thresh, col_c in zip(thresholds, colours):
            ax.axhline(thresh, linestyle="--", linewidth=0.7, color=col_c, label=f"c={thresh}")
            ax.axhline(-thresh, linestyle="--", linewidth=0.7, color=col_c)
        ax.axvline(tau, linestyle=":", linewidth=1.2, color="black", label=f"τ={tau}")
        ax.set_title(f"Treated arm – path {path}")
        ax.set_xlabel("t")
        ax.set_ylabel("z-statistic")
        if col == 0:
            ax.legend(fontsize=7)

    fig.suptitle("Rolling Monitor: z-statistic Traces", fontsize=12)
    fig.tight_layout()
    path_out = os.path.join(RESULTS_DIR, "exp3_alarm_traces.png")
    fig.savefig(path_out, dpi=150)
    plt.close(fig)
    print(f"  Saved {path_out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("Experiment 3 — Rolling Sequential Monitor")
    print("=" * 60)

    T: int = 1000
    tau: int = 600
    W: int = 250
    step: int = 5
    n_paths: int = 40
    delta_alt: float = 0.50

    alarm_rules = DEFAULT_ALARM_RULES   # 5 rules as specified

    print(
        f"[Exp 3] Running monitor experiment: "
        f"{n_paths} paths per arm, T={T}, τ={tau}, W={W}, step={step} …"
    )
    results = run_monitor_experiment(
        n_paths=n_paths,
        T=T,
        tau=tau,
        delta_alt=delta_alt,
        W=W,
        step=step,
        alarm_rules=alarm_rules,
        maxlags=5,
        base_seed=0,
    )

    # Save summary table
    summary_df = results["summary_table"]
    out = os.path.join(RESULTS_DIR, "exp3_monitor_table.csv")
    summary_df.to_csv(out, index=False)
    print(f"  Saved {out}")
    print(summary_df.to_string(index=False))

    # Plot alarm traces
    print("[Exp 3] Generating plots …")
    plot_alarm_traces(results["alarm_traces"], tau=tau, alarm_rules=alarm_rules)

    print("\nExperiment 3 complete.\n")


if __name__ == "__main__":
    main()
