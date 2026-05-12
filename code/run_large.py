"""
run_large.py — Example 3: Large Portfolio (100 Stocks, K=15)
=============================================================
Same structure as run_small.py but with 100 stocks and K=15.
This is the most computationally intensive run (~1000 iterations).

Usage:
  python run_large.py
"""

import numpy as np
import pandas as pd
import os

from config import PSO_PARAMS, INVESTMENT_PARAMS, DATASET_CONFIGS, LAMBDA_VALUES
from data_loader import load_dataset, TICKERS_LARGE, SECTORS_LARGE
from pso_portfolio import run_efficient_frontier
from visualize import save_all_plots

# Reuse print/export functions from run_small
from run_small import print_results, export_results_csv


def main():
    print("\n" + "=" * 60)
    print("  LARGE PORTFOLIO — 100 Stocks, K=15")
    print("=" * 60)

    # --- Configuration ---
    ds = DATASET_CONFIGS["large"]
    K = ds["K"]
    epsilon = INVESTMENT_PARAMS["epsilon"]
    delta = ds["delta_default"]
    transaction_cost = INVESTMENT_PARAMS["transaction_cost"]
    sector_limits = ds["sector_limits"]
    pso_params = {**PSO_PARAMS, "max_iterations": ds["max_iterations"]}

    # --- Load Data ---
    print("\n📊 Loading market data...")
    data = load_dataset(TICKERS_LARGE, SECTORS_LARGE)

    # --- Run PSO ---
    print(f"\n🚀 Running Enhanced PSO (K={K}, {len(LAMBDA_VALUES)} λ values)...")
    print("  ⚠️  This may take several minutes (100 stocks × 1000 iterations)...")
    frontier_results = run_efficient_frontier(
        mean_returns=data["mean_returns"],
        cov_matrix=data["cov_matrix"],
        lambda_values=LAMBDA_VALUES,
        K=K, epsilon=epsilon, delta=delta,
        sector_map=data["sector_map"],
        sector_limits=sector_limits,
        default_sector_limit=ds["default_sector_limit"],
        transaction_cost=transaction_cost,
        pso_params=pso_params, verbose=True,
    )

    # --- Print Results ---
    print_results(frontier_results, data["tickers"], data["sector_map"], ds)

    # --- Save Plots & CSV ---
    output_dir = os.path.join(os.path.dirname(__file__), "..", "output", "large")
    save_all_plots(frontier_results, data["tickers"], data["mean_returns"],
                   data["cov_matrix"], data["sector_map"], sector_limits,
                   output_dir, ds["name"])
    export_results_csv(frontier_results, output_dir)

    print("\n✅ Large dataset complete!\n")


if __name__ == "__main__":
    main()
