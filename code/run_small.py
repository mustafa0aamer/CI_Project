"""
run_small.py — Example 1: Small Portfolio (10 Stocks, K=4)
==========================================================
Runs the Enhanced PSO on 10 US large-cap stocks.
Downloads data, runs the optimizer, prints results, saves plots.

Usage:
  python run_small.py
"""

import numpy as np
import pandas as pd
import os
import sys

# --- Import our modules ---
from config import PSO_PARAMS, INVESTMENT_PARAMS, DATASET_CONFIGS, LAMBDA_VALUES
from data_loader import load_dataset, TICKERS_SMALL, SECTORS_SMALL
from pso_portfolio import run_efficient_frontier
from fitness import compute_portfolio_metrics
from visualize import save_all_plots


def print_results(frontier_results, tickers, sector_map, dataset_config):
    """Print a formatted summary of the best portfolio found."""
    # Find max Sharpe portfolio
    best = max(frontier_results, key=lambda r: r["sharpe"])

    print("\n" + "=" * 60)
    print(f"  PSO PORTFOLIO OPTIMIZATION — RESULTS")
    print(f"  Dataset: {dataset_config['name']}")
    print(f"  λ = {best['lambda']:.2f}")
    print("=" * 60)

    # Optimal portfolio
    print("\n  ── Optimal Portfolio ──────────────────────────")
    selected = [(tickers[i], best["weights"][i], sector_map[i])
                for i in range(len(tickers)) if best["weights"][i] > 0.001]
    selected.sort(key=lambda x: x[1], reverse=True)

    for name, weight, sector in selected:
        print(f"    {name:6s}  {weight * 100:5.1f}%  [{sector}]")
    print(f"    {'Total':6s}  {sum(w for _, w, _ in selected) * 100:5.1f}%"
          f"  ({len(selected)} assets)")

    # Metrics
    print("\n  ── Performance Metrics ────────────────────────")
    print(f"    Expected Return:   {best['return'] * 100:6.2f}%")
    print(f"    Portfolio Std Dev: {best['std_dev'] * 100:6.2f}%")
    print(f"    Variance:          {best['variance']:.6f}")
    print(f"    Sharpe Ratio:      {best['sharpe']:.3f}")
    print(f"    Sortino Ratio:     {best['sortino']:.3f}")
    print(f"    Transaction Cost:  {best['transaction_cost'] * 100:.2f}%")
    print(f"    Net Return:        {best['net_return'] * 100:6.2f}%")

    # Constraint verification
    print("\n  ── Constraint Verification ────────────────────")
    w = best["weights"]
    print(f"    Budget (Σw=1):      {'✅' if abs(sum(w) - 1.0) < 0.01 else '❌'}"
          f"  {sum(w):.4f}")
    print(f"    No Short-Selling:   {'✅' if all(w >= -0.001) else '❌'}")
    print(f"    Cardinality (K={dataset_config['K']}):  "
          f"{'✅' if best['n_assets'] == dataset_config['K'] else '❌'}"
          f"  {best['n_assets']} assets")
    print("=" * 60)


def export_results_csv(frontier_results, output_dir):
    """Export frontier results to CSV file."""
    rows = []
    for r in frontier_results:
        rows.append({
            "Lambda": r["lambda"],
            "Variance": r["variance"],
            "Return": r["return"],
            "Std_Dev": r["std_dev"],
            "Sharpe": r["sharpe"],
            "Sortino": r["sortino"],
            "N_Assets": r["n_assets"],
            "Trans_Cost": r["transaction_cost"],
            "Net_Return": r["net_return"],
            "Iterations": r["iterations"],
        })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, "results_table.csv")
    df.to_csv(csv_path, index=False, float_format="%.6f")
    print(f"  ✅ Results saved to {csv_path}")


def main():
    print("\n" + "=" * 60)
    print("  SMALL PORTFOLIO — 10 Stocks, K=4")
    print("=" * 60)

    # --- Configuration ---
    ds = DATASET_CONFIGS["small"]
    K = ds["K"]
    epsilon = INVESTMENT_PARAMS["epsilon"]
    delta = ds["delta_default"]
    transaction_cost = INVESTMENT_PARAMS["transaction_cost"]
    sector_limits = ds["sector_limits"]

    # Merge PSO params with dataset-specific max_iterations
    pso_params = {**PSO_PARAMS, "max_iterations": ds["max_iterations"]}

    # --- Load Data ---
    print("\n📊 Loading market data...")
    data = load_dataset(TICKERS_SMALL, SECTORS_SMALL)

    # --- Run PSO ---
    print(f"\n🚀 Running Enhanced PSO (K={K}, {len(LAMBDA_VALUES)} λ values)...")
    frontier_results = run_efficient_frontier(
        mean_returns=data["mean_returns"],
        cov_matrix=data["cov_matrix"],
        lambda_values=LAMBDA_VALUES,
        K=K,
        epsilon=epsilon,
        delta=delta,
        sector_map=data["sector_map"],
        sector_limits=sector_limits,
        default_sector_limit=ds["default_sector_limit"],
        transaction_cost=transaction_cost,
        pso_params=pso_params,
        verbose=True,
    )

    # --- Print Results ---
    print_results(frontier_results, data["tickers"], data["sector_map"], ds)

    # --- Save Plots ---
    output_dir = os.path.join(os.path.dirname(__file__), "..", "output", "small")
    save_all_plots(
        frontier_results=frontier_results,
        tickers=data["tickers"],
        mean_returns=data["mean_returns"],
        cov_matrix=data["cov_matrix"],
        sector_map=data["sector_map"],
        sector_limits=sector_limits,
        output_dir=output_dir,
        dataset_name=ds["name"],
    )

    # --- Export CSV ---
    export_results_csv(frontier_results, output_dir)

    print("\n✅ Small dataset complete!\n")


if __name__ == "__main__":
    main()
