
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


def compute_true_frontier(mean_returns, cov_matrix, n_points=50):
    if not HAS_SCIPY:
        print("  ⚠️ scipy not installed. Cannot compute true frontier.")
        return None

    N = len(mean_returns)
    frontier = []

    min_ret = mean_returns.min()
    max_ret = mean_returns.max()
    target_returns = np.linspace(min_ret * 1.05, max_ret * 0.95, n_points)

    for target in target_returns:
        def objective(w):
            return np.dot(w, np.dot(cov_matrix, w))

        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w: np.dot(w, mean_returns) - target},
        ]

        bounds = [(0, 1) for _ in range(N)]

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


def compute_constrained_frontier_sample(mean_returns, cov_matrix, K,
                                        n_combinations=500, n_points=10):
    if not HAS_SCIPY:
        return None

    N = len(mean_returns)
    from itertools import combinations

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
        all_combos = list(set(all_combos))

    print(f"  Testing {len(all_combos)} asset combinations (K={K})...")

    all_portfolios = []

    for ci, combo in enumerate(all_combos):
        if ci % 100 == 0:
            print(f"    Progress: {ci}/{len(all_combos)} combinations...", flush=True)

        combo = list(combo)
        sub_returns = mean_returns[combo]
        sub_cov = cov_matrix[np.ix_(combo, combo)]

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

    if not all_portfolios:
        return None

    all_portfolios.sort(key=lambda p: p["variance"])
    frontier = [all_portfolios[0]]
    for p in all_portfolios[1:]:
        if p["return"] > frontier[-1]["return"]:
            frontier.append(p)

    print(f"  Computed constrained frontier: {len(frontier)} Pareto-optimal points")
    return frontier


def compute_mean_euclidean_distance(pso_frontier, true_frontier):
    distances = []

    for pso_point in pso_frontier:
        pso_var = pso_point["variance"]
        pso_ret = pso_point["return"]

        min_dist = float("inf")
        for true_point in true_frontier:
            dist = np.sqrt((pso_var - true_point["variance"]) ** 2 +
                           (pso_ret - true_point["return"]) ** 2)
            min_dist = min(min_dist, dist)

        distances.append(min_dist)

    return np.mean(distances)


def plot_frontier_comparison(our_frontier, true_frontier=None,
                             constrained_frontier=None, title=""):
    fig, ax = plt.subplots(figsize=(12, 8))

    if true_frontier:
        t_var = [p["variance"] for p in true_frontier]
        t_ret = [p["return"] for p in true_frontier]
        ax.plot(t_var, t_ret, "g-", linewidth=2.5, alpha=0.8,
                label="True Frontier (QP, no cardinality)", zorder=3)

    if constrained_frontier:
        c_var = [p["variance"] for p in constrained_frontier]
        c_ret = [p["return"] for p in constrained_frontier]
        ax.plot(c_var, c_ret, "k--", linewidth=2, alpha=0.7,
                label=f"Best Known (QP, K=10)", zorder=4)

    o_var = [r["variance"] for r in our_frontier]
    o_ret = [r["return"] for r in our_frontier]
    ax.plot(o_var, o_ret, "b-o", markersize=7, linewidth=2.5,
            label="Our Enhanced PSO", zorder=5)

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


def main():
    print("\n" + "=" * 60)
    print("  BENCHMARK — Hang Seng (31 Assets) vs. Cura (2009)")
    print("=" * 60)

    data_dir = os.path.join(os.path.dirname(__file__), "..", "benchmark_data")
    filepath = os.path.join(data_dir, "hang_seng.txt")

    if not os.path.exists(filepath):
        print(f"\n  ⚠️  Benchmark file not found: {filepath}")
        print(f"  Download from: http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/port1.txt")
        print(f"  Save as: benchmark_data/hang_seng.txt")
        return

    print("\n📊 Loading Hang Seng benchmark data...")
    data = load_or_library_file(filepath)

    K = 10
    epsilon = 0.01
    delta = 1.0
    pso_params = {**PSO_PARAMS, "max_iterations": 500}

    print("\n📐 Computing TRUE efficient frontier (QP)...")
    true_frontier = compute_true_frontier(data["mean_returns"], data["cov_matrix"])

    print("\n📐 Computing cardinality-constrained frontier (QP, K=10)...")
    constrained_frontier = compute_constrained_frontier_sample(
        data["mean_returns"], data["cov_matrix"], K=K, n_combinations=500)

    print(f"\n🚀 Running Enhanced PSO on Hang Seng (K={K})...")
    our_frontier = run_efficient_frontier(
        mean_returns=data["mean_returns"],
        cov_matrix=data["cov_matrix"],
        lambda_values=LAMBDA_VALUES,
        K=K, epsilon=epsilon, delta=delta,
        sector_map=None, sector_limits=None,
        transaction_cost=0.0,
        pso_params=pso_params, verbose=True,
    )

    print("\n" + "=" * 70)
    print("  DIRECT COMPARISON — Our PSO vs. True Frontier")
    print("=" * 70)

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

    if HAS_MATPLOTLIB:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "output", "benchmark")
        os.makedirs(output_dir, exist_ok=True)

        fig = plot_frontier_comparison(
            our_frontier, true_frontier, constrained_frontier,
            title="Efficient Frontier Comparison — Hang Seng (31 Assets)")
        fig.savefig(f"{output_dir}/frontier_comparison.png", dpi=150)
        plt.close(fig)
        print(f"\n  ✅ frontier_comparison.png")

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
