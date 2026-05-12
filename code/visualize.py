"""
visualize.py — Visualization Functions for Portfolio PSO Results
================================================================
All plotting functions in one place. Each function creates ONE figure.
Functions are independent — you can call any subset without errors.

Plots generated (per dataset):
  1. Efficient Frontier (risk vs. return, colored by Sharpe)
  2. Convergence Curve (fitness vs. iteration)
  3. Multi-λ Convergence (all λ curves overlaid)
  4. Portfolio Weights (horizontal bar chart)
  5. Portfolio Pie Chart
  6. Sector Allocation (actual vs. limit)
  7. Asset Risk-Return Scatter
  8. Correlation Heatmap

Dependencies: matplotlib, numpy, (optional) seaborn for heatmap
"""

import numpy as np
import matplotlib.pyplot as plt
import os


def _setup_style():
    """Apply a clean, professional plot style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "figure.dpi": 100,
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
    })


def plot_efficient_frontier(frontier_results, tickers=None,
                            mean_returns=None, cov_matrix=None,
                            title="Efficient Frontier"):
    """
    Plot the efficient frontier: risk (x) vs. return (y), colored by Sharpe.

    Parameters
    ----------
    frontier_results : list of dict
        Output from run_efficient_frontier(). Each dict has:
        'variance', 'return', 'sharpe', 'std_dev'.
    tickers, mean_returns, cov_matrix : optional
        If provided, individual assets are plotted as gray dots.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(12, 8))

    # Extract frontier data
    risks = [r["std_dev"] for r in frontier_results]
    returns = [r["return"] for r in frontier_results]
    sharpes = [r["sharpe"] for r in frontier_results]

    # Plot frontier points, colored by Sharpe ratio
    scatter = ax.scatter(risks, returns, c=sharpes, cmap="RdYlGn",
                         s=100, zorder=5, edgecolors="black", linewidth=0.5)
    ax.plot(risks, returns, "b--", alpha=0.4, linewidth=1.5)

    # Highlight max Sharpe portfolio (gold star)
    best_idx = np.argmax(sharpes)
    ax.scatter(risks[best_idx], returns[best_idx], c="gold", s=350,
               marker="*", zorder=10, edgecolors="black", linewidth=1.5,
               label=f"Max Sharpe = {sharpes[best_idx]:.3f}")

    # Highlight min risk portfolio (diamond)
    min_risk_idx = np.argmin(risks)
    ax.scatter(risks[min_risk_idx], returns[min_risk_idx], c="cyan", s=200,
               marker="D", zorder=10, edgecolors="black", linewidth=1.5,
               label=f"Min Risk = {risks[min_risk_idx]:.4f}")

    # Plot individual assets as gray dots (if provided)
    if mean_returns is not None and cov_matrix is not None:
        asset_risks = np.sqrt(np.diag(cov_matrix))
        ax.scatter(asset_risks, mean_returns, c="gray", s=30, alpha=0.5,
                   label="Individual Assets", zorder=3)
        if tickers is not None:
            for i, name in enumerate(tickers):
                if i % max(1, len(tickers) // 15) == 0:  # Label subset
                    ax.annotate(name, (asset_risks[i], mean_returns[i]),
                                fontsize=7, alpha=0.6,
                                xytext=(4, 4), textcoords="offset points")

    plt.colorbar(scatter, ax=ax, label="Sharpe Ratio")
    ax.set_xlabel("Portfolio Risk (Std. Deviation)")
    ax.set_ylabel("Portfolio Expected Return")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()
    return fig


def plot_convergence(history, title="PSO Convergence"):
    """Plot best fitness value over iterations."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 6))

    iterations = range(len(history))
    ax.plot(iterations, history, "b-", linewidth=2, label="Best Fitness")

    # Smoothed trend
    window = min(20, max(1, len(history) // 5))
    if window > 1:
        smoothed = np.convolve(history, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(history)), smoothed,
                "r--", linewidth=1.5, alpha=0.7, label=f"Smoothed (w={window})")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness Value")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_convergence_multi_lambda(frontier_results, title="Convergence Across λ Values"):
    """Overlay convergence curves for all λ values."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(12, 7))

    n = len(frontier_results)
    colors = plt.cm.coolwarm(np.linspace(0, 1, n))

    for result, color in zip(frontier_results, colors):
        history = result["history"]
        lam = result["lambda"]
        ax.plot(range(len(history)), history, color=color,
                linewidth=1.5, alpha=0.8, label=f"λ={lam:.2f}")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Fitness")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8, ncol=4, loc="upper right")
    plt.tight_layout()
    return fig


def plot_portfolio_weights(weights, tickers, title="Optimal Portfolio Allocation"):
    """Horizontal bar chart of portfolio weights."""
    _setup_style()

    # Filter to selected assets only
    selected = [(t, w * 100) for t, w in zip(tickers, weights) if w > 0.1]
    selected.sort(key=lambda x: x[1], reverse=True)

    if not selected:
        print("  WARNING: No assets selected (all weights are 0).")
        return plt.figure()

    names = [s[0] for s in selected]
    vals = [s[1] for s in selected]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.5)))

    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    bars = ax.barh(names, vals, color=colors, edgecolor="black", linewidth=0.5)

    # Percentage labels on bars
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")

    ax.set_xlabel("Weight (%)")
    ax.set_title(title, fontweight="bold")
    ax.invert_yaxis()
    plt.tight_layout()
    return fig


def plot_portfolio_pie(weights, tickers, title="Portfolio Distribution"):
    """Pie chart of portfolio allocation."""
    _setup_style()

    selected = [(t, w) for t, w in zip(tickers, weights) if w > 0.1 / 100]
    selected.sort(key=lambda x: x[1], reverse=True)

    if not selected:
        return plt.figure()

    names = [s[0] for s in selected]
    vals = [s[1] for s in selected]

    fig, ax = plt.subplots(figsize=(9, 9))
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))

    wedges, texts, autotexts = ax.pie(
        vals, labels=names, autopct="%1.1f%%", colors=colors,
        startangle=90, pctdistance=0.85,
        wedgeprops=dict(edgecolor="black", linewidth=0.5))

    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")

    ax.set_title(title, fontweight="bold", pad=20)
    plt.tight_layout()
    return fig


def plot_sector_allocation(weights, tickers, sector_map, sector_limits,
                           title="Sector Allocation vs. Limits"):
    """Side-by-side bar chart: actual sector allocation vs. max limit."""
    _setup_style()

    # Aggregate weights by sector
    sector_weights = {}
    for i, (ticker, w) in enumerate(zip(tickers, weights)):
        sector = sector_map[i] if i < len(sector_map) else "Other"
        sector_weights[sector] = sector_weights.get(sector, 0) + w

    # Only show sectors with allocation
    sectors = [s for s, w in sector_weights.items() if w > 0.001]
    actual = [sector_weights[s] * 100 for s in sectors]
    limits = [sector_limits.get(s, 0.20) * 100 for s in sectors]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(sectors))
    width = 0.35

    bars1 = ax.bar(x - width / 2, actual, width, label="Actual",
                   color="steelblue", edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, limits, width, label="Max Limit",
                   color="lightcoral", edgecolor="black", linewidth=0.5, alpha=0.7)

    # Value labels
    for bar, val in zip(bars1, actual):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(sectors, rotation=30, ha="right")
    ax.set_ylabel("Allocation (%)")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_asset_scatter(mean_returns, cov_matrix, tickers, frontier_results,
                       title="Asset Universe & Efficient Frontier"):
    """Individual assets + efficient frontier on the same risk-return plane."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(12, 8))

    # Individual assets
    asset_std = np.sqrt(np.diag(cov_matrix))
    ax.scatter(asset_std, mean_returns, c="gray", s=50, alpha=0.6,
               label="Individual Assets", zorder=3)

    for i, name in enumerate(tickers):
        if i % max(1, len(tickers) // 20) == 0:
            ax.annotate(name, (asset_std[i], mean_returns[i]),
                        fontsize=7, alpha=0.6,
                        xytext=(4, 4), textcoords="offset points")

    # Efficient frontier
    f_std = [r["std_dev"] for r in frontier_results]
    f_ret = [r["return"] for r in frontier_results]
    ax.plot(f_std, f_ret, "b-o", markersize=5, linewidth=2,
            label="Efficient Frontier", zorder=5)

    # Max Sharpe star
    sharpes = [r["sharpe"] for r in frontier_results]
    best_idx = np.argmax(sharpes)
    ax.scatter(f_std[best_idx], f_ret[best_idx], c="gold", s=400,
               marker="*", zorder=10, edgecolors="black", linewidth=2,
               label=f"Optimal (Sharpe={sharpes[best_idx]:.3f})")

    ax.set_xlabel("Risk (Std. Deviation)")
    ax.set_ylabel("Expected Return")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    return fig


def plot_correlation_heatmap(cov_matrix, tickers,
                             title="Asset Correlation Matrix"):
    """Heatmap of asset correlations."""
    _setup_style()

    # Convert covariance → correlation
    std = np.sqrt(np.diag(cov_matrix))
    # Avoid division by zero
    std[std < 1e-10] = 1e-10
    corr = cov_matrix / np.outer(std, std)

    fig, ax = plt.subplots(figsize=(min(14, len(tickers) * 0.5 + 2),
                                    min(12, len(tickers) * 0.5 + 1)))

    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    # Tick labels (only if not too many)
    if len(tickers) <= 30:
        ax.set_xticks(range(len(tickers)))
        ax.set_xticklabels(tickers, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(tickers)))
        ax.set_yticklabels(tickers, fontsize=8)

    plt.colorbar(im, ax=ax, label="Correlation")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    return fig


def save_all_plots(frontier_results, tickers, mean_returns, cov_matrix,
                   sector_map, sector_limits, output_dir, dataset_name):
    """
    Generate and save ALL plots for one dataset.

    Parameters
    ----------
    frontier_results : list of dict
        Output from run_efficient_frontier().
    output_dir : str
        Directory to save plots (created if doesn't exist).
    dataset_name : str
        Name for plot titles (e.g., "Small Portfolio (10 Stocks)").
    """
    os.makedirs(output_dir, exist_ok=True)

    # Find the best portfolio (max Sharpe)
    best = max(frontier_results, key=lambda r: r["sharpe"])

    print(f"\n  Generating plots for {dataset_name}...")

    # 1. Efficient Frontier
    fig = plot_efficient_frontier(frontier_results, tickers,
                                 mean_returns, cov_matrix,
                                 title=f"Efficient Frontier — {dataset_name}")
    fig.savefig(f"{output_dir}/efficient_frontier.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ efficient_frontier.png")

    # 2. Convergence (for max-Sharpe λ)
    fig = plot_convergence(best["history"],
                           title=f"Convergence (λ={best['lambda']:.2f}) — {dataset_name}")
    fig.savefig(f"{output_dir}/convergence_curve.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ convergence_curve.png")

    # 3. Multi-λ convergence
    fig = plot_convergence_multi_lambda(frontier_results,
                                       title=f"Convergence Across λ — {dataset_name}")
    fig.savefig(f"{output_dir}/convergence_multi_lambda.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ convergence_multi_lambda.png")

    # 4. Portfolio weights bar
    fig = plot_portfolio_weights(best["weights"], tickers,
                                title=f"Optimal Portfolio — {dataset_name}")
    fig.savefig(f"{output_dir}/portfolio_weights.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ portfolio_weights.png")

    # 5. Portfolio pie
    fig = plot_portfolio_pie(best["weights"], tickers,
                             title=f"Portfolio Distribution — {dataset_name}")
    fig.savefig(f"{output_dir}/portfolio_pie.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ portfolio_pie.png")

    # 6. Sector allocation
    fig = plot_sector_allocation(best["weights"], tickers, sector_map,
                                sector_limits,
                                title=f"Sector Allocation — {dataset_name}")
    fig.savefig(f"{output_dir}/sector_allocation.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ sector_allocation.png")

    # 7. Asset scatter
    fig = plot_asset_scatter(mean_returns, cov_matrix, tickers,
                             frontier_results,
                             title=f"Assets & Frontier — {dataset_name}")
    fig.savefig(f"{output_dir}/asset_scatter.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ asset_scatter.png")

    # 8. Correlation heatmap
    fig = plot_correlation_heatmap(cov_matrix, tickers,
                                  title=f"Correlation — {dataset_name}")
    fig.savefig(f"{output_dir}/correlation_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"    ✅ correlation_heatmap.png")

    print(f"  All plots saved to {output_dir}/")
