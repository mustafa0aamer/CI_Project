# Output & Visualization Plan

## Overview: What the Code Should Produce

For each dataset (Small/Medium/Large/Benchmark), the code should generate:

```
output/
├── small/
│   ├── efficient_frontier.png          # The classic risk vs return curve
│   ├── convergence_curve.png           # Fitness over iterations (for one λ)
│   ├── convergence_multi_lambda.png    # Multiple λ convergence curves overlaid
│   ├── portfolio_weights.png           # Bar chart of optimal weights
│   ├── portfolio_pie.png               # Pie chart of allocation
│   ├── sector_allocation.png           # Sector breakdown pie/bar
│   ├── asset_scatter.png               # Individual assets + portfolio on risk-return plane
│   ├── correlation_heatmap.png         # Asset correlation matrix
│   ├── results_table.csv               # Numerical results
│   └── summary.txt                     # Console-style summary
├── medium/
│   └── (same structure)
├── large/
│   └── (same structure)
├── benchmark/
│   ├── (same structure)
│   └── comparison_with_cura.png        # Our frontier vs Cura's published results
└── comparison_across_datasets.png      # All 3 frontiers on one plot
```

---

## Visualization 1: Efficient Frontier (THE Most Important Plot)

**What:** The curve showing the optimal risk-return trade-off. Each point is the best portfolio for one λ value.

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_efficient_frontier(frontier_results, individual_assets=None, title="Efficient Frontier"):
    """
    frontier_results: list of dicts with keys 'risk', 'return', 'lambda', 'sharpe'
    individual_assets: optional dict with 'risks' and 'returns' arrays
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    risks = [r['risk'] for r in frontier_results]
    returns = [r['return'] for r in frontier_results]
    sharpes = [r['sharpe'] for r in frontier_results]
    
    # Plot the frontier as a gradient-colored line
    scatter = ax.scatter(risks, returns, c=sharpes, cmap='RdYlGn', 
                         s=100, zorder=5, edgecolors='black', linewidth=0.5)
    ax.plot(risks, returns, 'b--', alpha=0.5, linewidth=1.5)
    
    # Highlight the max Sharpe ratio portfolio
    best_idx = np.argmax(sharpes)
    ax.scatter(risks[best_idx], returns[best_idx], c='gold', s=300, 
               marker='*', zorder=10, edgecolors='black', linewidth=1.5,
               label=f'Max Sharpe ({sharpes[best_idx]:.3f})')
    
    # Highlight min-risk portfolio
    min_risk_idx = np.argmin(risks)
    ax.scatter(risks[min_risk_idx], returns[min_risk_idx], c='cyan', s=200,
               marker='D', zorder=10, edgecolors='black', linewidth=1.5,
               label=f'Min Risk ({risks[min_risk_idx]:.4f})')
    
    # Plot individual assets (if provided)
    if individual_assets:
        ax.scatter(individual_assets['risks'], individual_assets['returns'],
                   c='gray', s=30, alpha=0.5, label='Individual Assets')
        # Label some assets
        for i, name in enumerate(individual_assets.get('names', [])):
            if i % 3 == 0:  # Label every 3rd to avoid clutter
                ax.annotate(name, (individual_assets['risks'][i], 
                           individual_assets['returns'][i]),
                           fontsize=7, alpha=0.7)
    
    # Colorbar for Sharpe ratio
    cbar = plt.colorbar(scatter, ax=ax, label='Sharpe Ratio')
    
    ax.set_xlabel('Portfolio Risk (Variance)', fontsize=14)
    ax.set_ylabel('Portfolio Expected Return', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
```

**Key features:**
- Points colored by **Sharpe ratio** (green = good, red = bad)
- Gold star marks the **maximum Sharpe portfolio** (tangency portfolio)
- Diamond marks the **minimum risk portfolio**
- Gray dots show individual assets (proves the frontier dominates)

---

## Visualization 2: Convergence Curve

**What:** Shows how fitness improves over iterations — proves the algorithm converges.

```python
def plot_convergence(history, title="PSO Convergence"):
    """history: list of best fitness values per iteration"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    iterations = range(1, len(history) + 1)
    ax.plot(iterations, history, 'b-', linewidth=2, label='Best Fitness')
    
    # Add a smoothed trend line
    window = min(20, len(history) // 5)
    if window > 1:
        smoothed = pd.Series(history).rolling(window=window).mean()
        ax.plot(iterations, smoothed, 'r--', linewidth=1.5, alpha=0.7, 
                label=f'Smoothed (window={window})')
    
    # Mark where convergence happened
    final = history[-1]
    first_close = next((i for i, h in enumerate(history) 
                        if abs(h - final) / abs(final) < 0.01), len(history))
    ax.axvline(x=first_close, color='green', linestyle=':', alpha=0.7,
               label=f'~Converged at iter {first_close}')
    
    ax.set_xlabel('Iteration', fontsize=13)
    ax.set_ylabel('Best Fitness Value', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_convergence_multi_lambda(all_histories, lambda_values):
    """Overlay convergence curves for multiple λ values."""
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = plt.cm.coolwarm(np.linspace(0, 1, len(lambda_values)))
    
    for history, lam, color in zip(all_histories, lambda_values, colors):
        ax.plot(range(1, len(history)+1), history, color=color, 
                linewidth=1.5, alpha=0.8, label=f'λ={lam:.1f}')
    
    ax.set_xlabel('Iteration', fontsize=13)
    ax.set_ylabel('Best Fitness', fontsize=13)
    ax.set_title('Convergence Across λ Values', fontsize=15, fontweight='bold')
    ax.legend(fontsize=9, ncol=3, loc='upper right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
```

---

## Visualization 3: Portfolio Composition (Bar Chart)

**What:** Shows exactly which assets were selected and their weights.

```python
def plot_portfolio_weights(weights, tickers, title="Optimal Portfolio Allocation"):
    """weights: array, tickers: list of stock names"""
    # Filter to selected assets only (w > 0)
    selected = [(t, w) for t, w in zip(tickers, weights) if w > 0.001]
    selected.sort(key=lambda x: x[1], reverse=True)
    
    names = [s[0] for s in selected]
    vals = [s[1] * 100 for s in selected]  # Convert to percentages
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    bars = ax.barh(names, vals, color=colors, edgecolor='black', linewidth=0.5)
    
    # Add percentage labels on bars
    for bar, val in zip(bars, vals):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=11, fontweight='bold')
    
    # Add constraint annotations
    ax.axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Min bound (2%)')
    ax.axvline(x=20, color='orange', linestyle='--', alpha=0.5, label='Max bound (20%)')
    
    ax.set_xlabel('Weight (%)', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=10)
    ax.invert_yaxis()
    
    plt.tight_layout()
    return fig
```

---

## Visualization 4: Portfolio Pie Chart

```python
def plot_portfolio_pie(weights, tickers, title="Portfolio Distribution"):
    selected = [(t, w) for t, w in zip(tickers, weights) if w > 0.001]
    selected.sort(key=lambda x: x[1], reverse=True)
    
    names = [s[0] for s in selected]
    vals = [s[1] for s in selected]
    
    fig, ax = plt.subplots(figsize=(9, 9))
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    wedges, texts, autotexts = ax.pie(
        vals, labels=names, autopct='%1.1f%%',
        colors=colors, startangle=90,
        pctdistance=0.85, wedgeprops=dict(edgecolor='black', linewidth=0.5)
    )
    
    for text in autotexts:
        text.set_fontsize(10)
        text.set_fontweight('bold')
    
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
    plt.tight_layout()
    return fig
```

---

## Visualization 5: Sector Allocation

```python
def plot_sector_allocation(weights, tickers, sector_map, sector_limits, 
                           title="Sector Allocation vs. Limits"):
    # Aggregate weights by sector
    sector_weights = {}
    for ticker, w in zip(tickers, weights):
        sector = sector_map.get(ticker, "Other")
        sector_weights[sector] = sector_weights.get(sector, 0) + w
    
    # Only show sectors with non-zero allocation
    sectors = [s for s, w in sector_weights.items() if w > 0.001]
    actual = [sector_weights[s] * 100 for s in sectors]
    limits = [sector_limits.get(s, 0.20) * 100 for s in sectors]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(sectors))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, actual, width, label='Actual Allocation',
                   color='steelblue', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, limits, width, label='Max Limit',
                   color='lightcoral', edgecolor='black', linewidth=0.5, alpha=0.7)
    
    # Color bars red if they exceed the limit
    for bar_a, bar_l, act, lim in zip(bars1, bars2, actual, limits):
        if act > lim:
            bar_a.set_color('red')
    
    # Add value labels
    for bar, val in zip(bars1, actual):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{val:.1f}%', ha='center', fontsize=10, fontweight='bold')
    
    ax.set_xticks(x)
    ax.set_xticklabels(sectors, rotation=30, ha='right', fontsize=11)
    ax.set_ylabel('Allocation (%)', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    return fig
```

---

## Visualization 6: Asset Risk-Return Scatter

**What:** Plot each individual asset as a dot, then overlay the efficient frontier and the chosen portfolio. Shows that PSO finds portfolios that dominate individual assets.

```python
def plot_asset_scatter(mean_returns, cov_matrix, tickers, 
                       frontier_results, best_portfolio):
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Individual assets
    asset_risks = np.sqrt(np.diag(cov_matrix))  # Std dev
    asset_returns = mean_returns.values
    
    ax.scatter(asset_risks, asset_returns, c='gray', s=50, alpha=0.6, 
               label='Individual Assets', zorder=3)
    
    # Label assets
    for i, name in enumerate(tickers):
        ax.annotate(name, (asset_risks[i], asset_returns[i]),
                   fontsize=7, alpha=0.6, 
                   xytext=(5, 5), textcoords='offset points')
    
    # Efficient frontier
    f_risks = [np.sqrt(r['risk']) for r in frontier_results]  # Convert var to std
    f_returns = [r['return'] for r in frontier_results]
    ax.plot(f_risks, f_returns, 'b-o', markersize=6, linewidth=2,
            label='Efficient Frontier (PSO)', zorder=5)
    
    # Highlight optimal portfolio (max Sharpe)
    sharpes = [r['sharpe'] for r in frontier_results]
    best_idx = np.argmax(sharpes)
    ax.scatter(f_risks[best_idx], f_returns[best_idx], c='gold', s=400,
               marker='*', zorder=10, edgecolors='black', linewidth=2,
               label=f'Optimal (Sharpe={sharpes[best_idx]:.3f})')
    
    ax.set_xlabel('Risk (Std. Deviation)', fontsize=14)
    ax.set_ylabel('Expected Return', fontsize=14)
    ax.set_title('Asset Universe & Efficient Frontier', fontsize=16, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
```

---

## Visualization 7: Correlation Heatmap

```python
import seaborn as sns

def plot_correlation_heatmap(cov_matrix, tickers, title="Asset Correlation Matrix"):
    # Convert covariance to correlation
    std_devs = np.sqrt(np.diag(cov_matrix))
    corr_matrix = cov_matrix / np.outer(std_devs, std_devs)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    sns.heatmap(corr_matrix, annot=(len(tickers) <= 20),  # Only annotate if small
                fmt='.2f', cmap='RdBu_r', center=0,
                xticklabels=tickers, yticklabels=tickers,
                square=True, linewidths=0.5, ax=ax,
                vmin=-1, vmax=1)
    
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(fontsize=9)
    
    plt.tight_layout()
    return fig
```

---

## Visualization 8: Benchmark Comparison (OR-Library)

```python
def plot_benchmark_comparison(our_frontier, cura_frontier, title="PSO Comparison: Ours vs. Cura (2009)"):
    """
    our_frontier: list of (risk, return) tuples
    cura_frontier: list of (risk, return) tuples from published paper
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Cura's results
    c_risks = [p[0] for p in cura_frontier]
    c_returns = [p[1] for p in cura_frontier]
    ax.plot(c_risks, c_returns, 'r--o', markersize=5, linewidth=2,
            label='Cura (2009) PSO', alpha=0.8)
    
    # Our results
    o_risks = [p[0] for p in our_frontier]
    o_returns = [p[1] for p in our_frontier]
    ax.plot(o_risks, o_returns, 'b-s', markersize=6, linewidth=2,
            label='Our Enhanced PSO')
    
    # Shade the area where we dominate
    ax.fill_between(o_risks, o_returns, alpha=0.1, color='blue')
    
    ax.set_xlabel('Portfolio Risk (Variance)', fontsize=14)
    ax.set_ylabel('Portfolio Return', fontsize=14)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
```

---

## Console Output Format

Every run should print a clean summary:

```
════════════════════════════════════════════════════════
  PSO PORTFOLIO OPTIMIZATION — RESULTS
  Dataset: S&P 500 Subset (N=100, K=15)
  λ = 0.50
════════════════════════════════════════════════════════

  PSO Parameters:
    Swarm Size:     50
    Max Iterations: 500
    Converged at:   iteration 287
    w: 0.9→0.4 (LDW), c₁: 2.5→0.5, c₂: 0.5→2.5 (TVAC)

  ── Optimal Portfolio ──────────────────────────────
    AAPL    18.2%  [Technology]
    MSFT    15.7%  [Technology]
    JNJ     12.3%  [Healthcare]
    JPM      9.8%  [Financial Services]
    XOM      8.1%  [Energy]
    ...      ...
    Total:  100.0%  (15 assets selected)

  ── Performance Metrics ────────────────────────────
    Expected Return:    14.23%
    Portfolio Variance:  0.0187
    Portfolio Std Dev:  13.67%
    Sharpe Ratio:        0.842
    Sortino Ratio:       1.127
    Transaction Cost:    0.10%
    Net Return:         14.13%

  ── Constraint Verification ────────────────────────
    Budget (Σw=1):      ✅ 1.0000
    No Short-Selling:   ✅ All w ≥ 0
    Bounds (ε ≤ w ≤ δ): ✅ All within [0.02, δᵢ]
    Cardinality:        ✅ 15 assets (K=15)
    Sector Limits:      ✅ Tech=33.9% ≤ 40%, Health=12.3% ≤ 30%

════════════════════════════════════════════════════════
```

---

## Results Table (CSV Export)

```python
def export_results_table(frontier_results, filename):
    """Export frontier results to CSV for the report."""
    df = pd.DataFrame(frontier_results)
    df = df[['lambda', 'risk', 'return', 'std_dev', 'sharpe', 
             'sortino', 'n_assets', 'transaction_cost', 'net_return']]
    df.columns = ['Lambda', 'Variance', 'Return', 'Std Dev', 'Sharpe',
                  'Sortino', 'Assets Selected', 'Trans. Cost', 'Net Return']
    df.to_csv(filename, index=False, float_format='%.6f')
    return df
```

Example output table:

| λ | Variance | Return | Std Dev | Sharpe | Sortino | Assets | Net Return |
|---|----------|--------|---------|--------|---------|--------|------------|
| 0.0 | 0.0892 | 0.2341 | 0.2987 | 0.784 | 1.021 | 15 | 0.2331 |
| 0.1 | 0.0654 | 0.2103 | 0.2557 | 0.822 | 1.089 | 15 | 0.2093 |
| 0.2 | 0.0487 | 0.1876 | 0.2207 | 0.850 | 1.134 | 15 | 0.1866 |
| ... | ... | ... | ... | ... | ... | ... | ... |
| 1.0 | 0.0123 | 0.0892 | 0.1109 | 0.804 | 0.987 | 15 | 0.0882 |

---

## Complete Output Pipeline

```python
def generate_all_outputs(dataset_name, tickers, mean_returns, cov_matrix,
                         frontier_results, sector_map, sector_limits, config):
    """Generate all plots and tables for one dataset."""
    import os
    
    out_dir = f"output/{dataset_name}"
    os.makedirs(out_dir, exist_ok=True)
    
    # Get the max-Sharpe portfolio for detailed plots
    best = max(frontier_results, key=lambda r: r['sharpe'])
    
    # 1. Efficient Frontier
    fig = plot_efficient_frontier(frontier_results,
          individual_assets={'risks': np.sqrt(np.diag(cov_matrix)),
                            'returns': mean_returns.values,
                            'names': tickers},
          title=f"Efficient Frontier — {dataset_name}")
    fig.savefig(f"{out_dir}/efficient_frontier.png", dpi=150)
    
    # 2. Convergence (for the max-Sharpe λ)
    fig = plot_convergence(best['history'],
          title=f"Convergence (λ={best['lambda']:.1f}) — {dataset_name}")
    fig.savefig(f"{out_dir}/convergence_curve.png", dpi=150)
    
    # 3. Multi-λ convergence
    fig = plot_convergence_multi_lambda(
          [r['history'] for r in frontier_results],
          [r['lambda'] for r in frontier_results])
    fig.savefig(f"{out_dir}/convergence_multi_lambda.png", dpi=150)
    
    # 4. Portfolio weights (bar)
    fig = plot_portfolio_weights(best['weights'], tickers,
          title=f"Optimal Portfolio (Sharpe={best['sharpe']:.3f}) — {dataset_name}")
    fig.savefig(f"{out_dir}/portfolio_weights.png", dpi=150)
    
    # 5. Portfolio pie
    fig = plot_portfolio_pie(best['weights'], tickers,
          title=f"Portfolio Distribution — {dataset_name}")
    fig.savefig(f"{out_dir}/portfolio_pie.png", dpi=150)
    
    # 6. Sector allocation
    fig = plot_sector_allocation(best['weights'], tickers,
          sector_map, sector_limits,
          title=f"Sector Allocation — {dataset_name}")
    fig.savefig(f"{out_dir}/sector_allocation.png", dpi=150)
    
    # 7. Asset scatter
    fig = plot_asset_scatter(mean_returns, cov_matrix, tickers,
          frontier_results, best,)
    fig.savefig(f"{out_dir}/asset_scatter.png", dpi=150)
    
    # 8. Correlation heatmap
    fig = plot_correlation_heatmap(cov_matrix.values, tickers,
          title=f"Correlation Matrix — {dataset_name}")
    fig.savefig(f"{out_dir}/correlation_heatmap.png", dpi=150)
    
    # 9. Results table
    export_results_table(frontier_results, f"{out_dir}/results_table.csv")
    
    plt.close('all')
    print(f"✅ All outputs saved to {out_dir}/")
```

---

## Summary: 8 Visualizations Per Dataset

| # | Plot | What It Shows | Professor Impact |
|---|------|--------------|------------------|
| 1 | **Efficient Frontier** | Risk-return trade-off curve with Sharpe coloring | 🔥 THE key plot |
| 2 | **Convergence Curve** | Algorithm converges → proves correctness | ✅ Required |
| 3 | **Multi-λ Convergence** | Shows all 21 runs at once | 💎 Impressive |
| 4 | **Portfolio Weights Bar** | Which stocks, how much, with bound lines | ✅ Required |
| 5 | **Portfolio Pie** | Visual allocation breakdown | 👀 Easy to read |
| 6 | **Sector Allocation** | Actual vs. limit (proves constraint works) | 🔥 Validates model |
| 7 | **Asset Scatter** | PSO frontier dominates individual assets | 💎 Impressive |
| 8 | **Correlation Heatmap** | Shows diversification in the data | 👀 Context |
| 9 | **Benchmark Comparison** | Our PSO vs. Cura's published results | 🔥🔥 Competitive edge |
