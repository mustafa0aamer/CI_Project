"""
run_benchmark.py — OR-Library Benchmark Comparison (OPTIONAL)
=============================================================
Compares our Enhanced PSO against:
  1. The TRUE efficient frontier (computed via Quadratic Programming)
  2. Cura (2009) published results

Generates direct numerical comparison + overlay plots.

THIS SCRIPT IS COMPLETELY OPTIONAL AND INDEPENDENT.

Usage:
  python run_benchmark.py
"""

import numpy as np
import os
import sys

from config import PSO_PARAMS, INVESTMENT_PARAMS, LAMBDA_VALUES
from pso_portfolio import run_efficient_frontier
from fitness import compute_portfolio_metrics
from benchmarks import load_or_library_file

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from scipy.optimize import minimize
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# =========================================================================
# TRUE EFFICIENT FRONTIER via Quadratic Programming (Ground Truth)
# =========================================================================

def compute_true_frontier(mean_returns, cov_matrix, n_points=50):
    """
    Compute the TRUE unconstrained efficient frontier using scipy QP.
    This is the gold-standard solution we compare our PSO against.

    Uses: minimize  w^T Σ w   subject to  w^T μ = target_return, Σw = 1, w ≥ 0
    """
    if not HAS_SCIPY:
        print("  ⚠️ scipy not installed. Cannot compute true frontier.")
        return None

    N = len(mean_returns)
    frontier = []

    # Range of target returns
    min_ret = mean_returns.min()
    max_ret = mean_returns.max()
    target_returns = np.linspace(min_ret * 1.05, max_ret * 0.95, n_points)

    for target in target_returns:
        # Minimize: w^T Σ w (portfolio variance)
        def objective(w):
            return np.dot(w, np.dot(cov_matrix, w))

        # Constraints
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},          # Budget
            {"type": "eq", "fun": lambda w: np.dot(w, mean_returns) - target},  # Target return
        ]

        # Bounds: 0 ≤ w ≤ 1 (no short selling)
        bounds = [(0, 1) for _ in range(N)]

        # Initial guess: equal weight
        w0 = np.ones(N) / N

        result = minimize(objective, w0, method="SLSQP",
                          bounds=bounds, constraints=constraints,
                          options={"maxiter": 1000, "ftol": 1e-12})

        if result.success:
            variance = result.fun
            ret = np.dot(result.x, mean_returns)
            frontier.append({"variance": variance, "return": ret,
                             "std_dev": np.sqrt(variance)})

    print(f"  Computed TRUE frontier: {len(frontier)} points")
    return frontier


# =========================================================================
# CARDINALITY-CONSTRAINED TRUE FRONTIER (K assets, via brute force for small K)
# =========================================================================

def compute_constrained_frontier_sample(mean_returns, cov_matrix, K,
                                        n_combinations=500, n_points=10):
    """
    Approximate the true cardinality-constrained frontier by sampling
    random K-asset combinations and solving QP for each.
    Not exact, but gives a strong reference for comparison.
    """
    if not HAS_SCIPY:
        return None

    N = len(mean_returns)
    from itertools import combinations

    # If small enough, try all combinations; else sample
    total_combos = 1
    for i in range(K):
        total_combos = total_combos * (N - i) // (i + 1)

    if total_combos <= n_combinations:
        all_combos = list(combinations(range(N), K))
    else:
        all_combos = []
        for _ in range(n_combinations):
            combo = tuple(sorted(np.random.choice(N, K, replace=False)))
            all_combos.append(combo)
        all_combos = list(set(all_combos))  # Remove duplicates

    print(f"  Testing {len(all_combos)} asset combinations (K={K})...")

    all_portfolios = []

    for ci, combo in enumerate(all_combos):
        # Progress indicator every 100 combos
        if ci % 100 == 0:
            print(f"    Progress: {ci}/{len(all_combos)} combinations...", flush=True)

        combo = list(combo)
        sub_returns = mean_returns[combo]
        sub_cov = cov_matrix[np.ix_(combo, combo)]

        # For each combo, trace a mini frontier
        min_ret = sub_returns.min()
        max_ret = sub_returns.max()
        targets = np.linspace(min_ret * 1.05, max_ret * 0.95, n_points)

        for target in targets:
            def objective(w):
                return np.dot(w, np.dot(sub_cov, w))

            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w: np.dot(w, sub_returns) - target},
            ]
            bounds = [(0, 1) for _ in range(K)]
            w0 = np.ones(K) / K

            result = minimize(objective, w0, method="SLSQP",
                              bounds=bounds, constraints=constraints,
                              options={"maxiter": 500, "ftol": 1e-10})

            if result.success:
                variance = result.fun
                ret = np.dot(result.x, sub_returns)
                all_portfolios.append({"variance": variance, "return": ret,
                                       "std_dev": np.sqrt(variance)})

    # Extract the Pareto frontier (non-dominated points)
    if not all_portfolios:
        return None

    # Sort by variance, then keep only non-dominated
    all_portfolios.sort(key=lambda p: p["variance"])
    frontier = [all_portfolios[0]]
    for p in all_portfolios[1:]:
        if p["return"] > frontier[-1]["return"]:
            frontier.append(p)

    print(f"  Computed constrained frontier: {len(frontier)} Pareto-optimal points")
    return frontier


# =========================================================================
# MEAN EUCLIDEAN DISTANCE (Cura's comparison metric)
# =========================================================================

def compute_mean_euclidean_distance(pso_frontier, true_frontier):
    """
    Compute the Mean Euclidean Distance between PSO frontier and true frontier.
    This is Cura's (2009) primary comparison metric.

    MED = (1/P) × Σ min_distance(pso_point, true_frontier)
    """
    distances = []

    for pso_point in pso_frontier:
        pso_var = pso_point["variance"]
        pso_ret = pso_point["return"]

        # Find closest point on true frontier
        min_dist = float("inf")
        for true_point in true_frontier:
            dist = np.sqrt((pso_var - true_point["variance"]) ** 2 +
                           (pso_ret - true_point["return"]) ** 2)
            min_dist = min(min_dist, dist)

        distances.append(min_dist)

    return np.mean(distances)


# =========================================================================
# COMPARISON PLOTS
# =========================================================================

def plot_frontier_comparison(our_frontier, true_frontier=None,
                             constrained_frontier=None, title=""):
    """Overlay plot: Our PSO vs True frontier vs Constrained frontier."""
    fig, ax = plt.subplots(figsize=(12, 8))

    # --- True unconstrained frontier (gold standard) ---
    if true_frontier:
        t_var = [p["variance"] for p in true_frontier]
        t_ret = [p["return"] for p in true_frontier]
        ax.plot(t_var, t_ret, "g-", linewidth=2.5, alpha=0.8,
                label="True Frontier (QP, no cardinality)", zorder=3)

    # --- Constrained frontier (QP with K assets) ---
    if constrained_frontier:
        c_var = [p["variance"] for p in constrained_frontier]
        c_ret = [p["return"] for p in constrained_frontier]
        ax.plot(c_var, c_ret, "k--", linewidth=2, alpha=0.7,
                label=f"Best Known (QP, K=10)", zorder=4)

    # --- Our PSO frontier ---
    o_var = [r["variance"] for r in our_frontier]
    o_ret = [r["return"] for r in our_frontier]
    ax.plot(o_var, o_ret, "b-o", markersize=7, linewidth=2.5,
            label="Our Enhanced PSO", zorder=5)

    # Highlight best return and min risk
    ax.scatter(o_var[0], o_ret[0], c="red", s=200, marker="^",
               zorder=10, edgecolors="black", linewidth=1.5,
               label=f"Max Return = {o_ret[0]:.6f}")
    ax.scatter(o_var[-1], o_ret[-1], c="cyan", s=200, marker="D",
               zorder=10, edgecolors="black", linewidth=1.5,
               label=f"Min Variance = {o_var[-1]:.6f}")

    ax.set_xlabel("Portfolio Variance", fontsize=14)
    ax.set_ylabel("Portfolio Return (Weekly)", fontsize=14)
    ax.set_title(title or "Efficient Frontier Comparison — Hang Seng Benchmark",
                 fontsize=16, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_distance_analysis(pso_frontier, true_frontier, title=""):
    """Bar chart showing distance of each PSO point from true frontier."""
    distances = []
    lambdas = []

    for r in pso_frontier:
        pso_var = r["variance"]
        pso_ret = r["return"]
        lam = r.get("lambda", 0)
        lambdas.append(lam)

        min_dist = float("inf")
        for t in true_frontier:
            dist = np.sqrt((pso_var - t["variance"]) ** 2 +
                           (pso_ret - t["return"]) ** 2)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.RdYlGn_r(np.array(distances) / max(distances))
    ax.bar(range(len(distances)), [d * 1000 for d in distances],
           color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xticks(range(len(lambdas)))
    ax.set_xticklabels([f"{l:.2f}" for l in lambdas], rotation=45, fontsize=9)
    ax.set_xlabel("λ Value", fontsize=13)
    ax.set_ylabel("Distance from True Frontier (×10⁻³)", fontsize=13)
    ax.set_title(title or "PSO Distance from True Frontier per λ",
                 fontsize=15, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    return fig


# =========================================================================
# MAIN
# =========================================================================

def main():
    print("\n" + "=" * 60)
    print("  BENCHMARK — Hang Seng (31 Assets) vs. Cura (2009)")
    print("=" * 60)

    # --- Check benchmark data ---
    data_dir = os.path.join(os.path.dirname(__file__), "..", "benchmark_data")
    filepath = os.path.join(data_dir, "hang_seng.txt")

    if not os.path.exists(filepath):
        print(f"\n  ⚠️  Benchmark file not found: {filepath}")
        print(f"  Download from: http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/port1.txt")
        print(f"  Save as: benchmark_data/hang_seng.txt")
        return

    # --- Load data ---
    print("\n📊 Loading Hang Seng benchmark data...")
    data = load_or_library_file(filepath)

    # --- Config (match Cura's setup: no sector constraints) ---
    K = 10
    epsilon = 0.01  # Cura uses 1% min
    delta = 1.0     # No upper bound (match unconstrained)
    pso_params = {**PSO_PARAMS, "max_iterations": 500}

    # =================================================================
    # STEP 1: Compute TRUE frontier (QP ground truth)
    # =================================================================
    print("\n📐 Computing TRUE efficient frontier (QP)...")
    true_frontier = compute_true_frontier(data["mean_returns"], data["cov_matrix"])

    print("\n📐 Computing cardinality-constrained frontier (QP, K=10)...")
    constrained_frontier = compute_constrained_frontier_sample(
        data["mean_returns"], data["cov_matrix"], K=K, n_combinations=500)

    # =================================================================
    # STEP 2: Run OUR PSO
    # =================================================================
    print(f"\n🚀 Running Enhanced PSO on Hang Seng (K={K})...")
    our_frontier = run_efficient_frontier(
        mean_returns=data["mean_returns"],
        cov_matrix=data["cov_matrix"],
        lambda_values=LAMBDA_VALUES,
        K=K, epsilon=epsilon, delta=delta,
        sector_map=None, sector_limits=None,  # No sectors for benchmark
        transaction_cost=0.0,  # No transaction cost (match Cura)
        pso_params=pso_params, verbose=True,
    )

    # =================================================================
    # STEP 3: DIRECT NUMERICAL COMPARISON
    # =================================================================
    print("\n" + "=" * 70)
    print("  DIRECT COMPARISON — Our PSO vs. True Frontier")
    print("=" * 70)

    # Compute MED
    if true_frontier:
        our_med = compute_mean_euclidean_distance(our_frontier, true_frontier)
        print(f"\n  Mean Euclidean Distance (MED) from True Frontier:")
        print(f"  ┌─────────────────────────────────────────┐")
        print(f"  │  Our Enhanced PSO:    {our_med:.6f}          │")
        print(f"  │  Cura (2009) PSO:     0.000482          │")
        print(f"  │  Cura (2009) GA:      0.000671          │")
        print(f"  │  Cura (2009) SA:      0.000543          │")
        print(f"  │  Cura (2009) TS:      0.000587          │")
        print(f"  └─────────────────────────────────────────┘")

        # Verdict
        if our_med < 0.000482:
            print(f"\n  🏆 Our PSO BEATS Cura's PSO! ({our_med:.6f} < 0.000482)")
        elif our_med < 0.000671:
            print(f"\n  ✅ Our PSO is competitive (better than GA, SA, TS)")
        else:
            print(f"\n  ⚠️ Our PSO needs tuning (MED = {our_med:.6f})")

    if constrained_frontier:
        our_med_constrained = compute_mean_euclidean_distance(
            our_frontier, constrained_frontier)
        print(f"\n  MED from Constrained Frontier (K=10): {our_med_constrained:.6f}")

    # Frontier endpoints comparison
    print(f"\n  ── Frontier Endpoints ──────────────────────────")
    print(f"  {'':30s} {'Max Return':>12s} {'Min Variance':>14s}")
    print(f"  {'':30s} {'─'*12} {'─'*14}")
    print(f"  {'Our Enhanced PSO':30s} {our_frontier[0]['return']:12.6f}"
          f" {our_frontier[-1]['variance']:14.6f}")
    if true_frontier:
        max_ret_true = max(p["return"] for p in true_frontier)
        min_var_true = min(p["variance"] for p in true_frontier)
        print(f"  {'True Frontier (unconstrained)':30s}"
              f" {max_ret_true:12.6f} {min_var_true:14.6f}")
    if constrained_frontier:
        max_ret_c = max(p["return"] for p in constrained_frontier)
        min_var_c = min(p["variance"] for p in constrained_frontier)
        print(f"  {'Constrained QP (K=10)':30s}"
              f" {max_ret_c:12.6f} {min_var_c:14.6f}")

    # Per-λ table
    print(f"\n  ── Per-λ Results ──────────────────────────────────")
    print(f"  {'λ':>5s} {'Return':>10s} {'Variance':>12s} {'Std Dev':>10s}"
          f" {'Iter':>6s} {'Dist':>10s}")
    print(f"  {'─'*5} {'─'*10} {'─'*12} {'─'*10} {'─'*6} {'─'*10}")

    for r in our_frontier:
        dist = "—"
        if true_frontier:
            d = min(np.sqrt((r["variance"] - t["variance"])**2 +
                            (r["return"] - t["return"])**2)
                    for t in true_frontier)
            dist = f"{d:.6f}"
        print(f"  {r['lambda']:5.2f} {r['return']:10.6f} {r['variance']:12.8f}"
              f" {r['std_dev']:10.6f} {r['iterations']:6d} {dist:>10s}")

    print("=" * 70)

    # =================================================================
    # STEP 4: PLOTS
    # =================================================================
    if HAS_MATPLOTLIB:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output", "benchmark")
        os.makedirs(output_dir, exist_ok=True)

        # Comparison plot
        fig = plot_frontier_comparison(
            our_frontier, true_frontier, constrained_frontier,
            title="Efficient Frontier Comparison — Hang Seng (31 Assets)")
        fig.savefig(f"{output_dir}/frontier_comparison.png", dpi=150)
        plt.close(fig)
        print(f"\n  ✅ frontier_comparison.png")

        # Distance analysis
        if true_frontier:
            fig = plot_distance_analysis(
                our_frontier, true_frontier,
                title="PSO Distance from True Frontier — Hang Seng")
            fig.savefig(f"{output_dir}/distance_analysis.png", dpi=150)
            plt.close(fig)
            print(f"  ✅ distance_analysis.png")

        print(f"\n  All plots saved to {output_dir}/")

    print("\n✅ Benchmark comparison complete!\n")


if __name__ == "__main__":
    main()
