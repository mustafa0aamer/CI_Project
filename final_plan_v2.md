# Final Plan V2: Constrained Portfolio Optimization using Enhanced PSO

> **This is the single, self-contained reference for the entire project.**
> Every decision, formula, parameter, and strategy is documented here.

---

## 1. Problem Statement

An investor must distribute a fixed budget across $N$ available stocks to achieve the best trade-off between **expected return** and **risk**. The classical Markowitz (1952) mean-variance model becomes NP-hard when real-world constraints (cardinality limits, sector diversification, transaction costs) are added, making exact solvers impractical.

We apply **Particle Swarm Optimization (PSO)** — a population-based metaheuristic — because it:
- Requires no gradient information (our constraints make the landscape non-smooth)
- Handles high-dimensional search spaces (10–100 stocks)
- Is straightforward to implement and tune in Python

---

## 2. Literature Selection

### 2.1 Survey: 7 Papers Evaluated

| # | Paper | Year | Verdict |
|---|-------|------|---------|
| 1 | Cura — *PSO Approach to Portfolio Optimization* | 2009 | ✅ Selected |
| 2 | Golmakani & Fazel — *Constrained Portfolio Selection using PSO* | 2011 | ✅ Selected |
| 3 | Kuo & Hong — *Integration of GA and PSO* | 2013 | ❌ Excluded (DEA focus) |
| 4 | Liang & Qu — *Large-Scale Portfolio Optimization* | 2013 | Optional (5-paper review) |
| 5 | Kamali — *Portfolio Optimization using PSO and GA* | 2014 | ❌ Excluded (too basic) |
| 6 | Erwin & Engelbrecht — *Improved Set-based PSO* | 2020 | Optional (5-paper review) |
| 7 | Chen, Huang & Yeh — *PSO Approach to Portfolio Construction* | 2021 | ✅ Selected |

### 2.2 Three Selected Papers — Role Assignment

| Paper | Role in Our Project |
|-------|--------------------|
| **Golmakani & Fazel (2011)** | **Mathematical model** — richest constraint formulation (adapted to continuous fractions) |
| **Cura (2009)** | **Algorithm mechanics** — Arrangement Algorithm for constraint repair + PSO flow |
| **Chen et al. (2021)** | **Implementation** — Python relevance, PSO parameters, Sortino ratio, SciPy comparison |

### 2.3 Synthesis Approach

We do **not** implement any single paper exactly. We synthesize the best component from each paper into one coherent system. This is valid because each component operates at a different layer:

- **Model layer** (what to optimize) → Golmakani (2011), adapted
- **Algorithm layer** (how to search) → Chen (2021), enhanced
- **Constraint layer** (how to repair) → Cura (2009), extended

> **Report note:** State explicitly that we adapted Golmakani's sector constraints into continuous fractional space and dropped integer transaction lots, keeping the model complex but implementable.

---

## 3. Mathematical Model

### 3.1 Notation

| Symbol | Meaning |
|--------|---------|
| $N$ | Total available assets |
| $K$ | Number of assets to select (cardinality) |
| $w_i$ | Weight (fraction of budget) in asset $i$, $w_i \in [0, 1]$ |
| $z_i$ | Binary: $z_i = 1$ if asset $i$ selected, else 0. **Derived implicitly:** $z_i = 1 \iff w_i > 0$ |
| $\mu_i$ | Expected return of asset $i$ |
| $\sigma_{ij}$ | Covariance between assets $i$ and $j$ |
| $\epsilon_i$ | Minimum weight if selected (e.g., 0.02) |
| $\delta_i$ | Maximum weight if selected (e.g., 0.10–0.25, liquidity-adjusted) |
| $\mathcal{I}_s$ | Set of asset indices in sector $s$ |
| $U_s$ | Maximum total allocation in sector $s$ |
| $c_i$ | Transaction cost rate (e.g., 0.001) |
| $\lambda$ | Risk aversion parameter, $\lambda \in [0, 1]$ |

> **Implementation note:** We do NOT store $z_i$ as a separate vector. In the code, $z_i$ is implied by the repaired weight vector: if $w_i > 0$ then the asset is selected. This simplifies encoding to a single N-dimensional real vector.

### 3.2 Objective Function

$$\min \quad f(\mathbf{w}) = \lambda \cdot \underbrace{\sum_{i=1}^{N} \sum_{j=1}^{N} w_i w_j \sigma_{ij}}_{\text{Portfolio Risk}} \;-\; (1 - \lambda) \cdot \underbrace{\left( \sum_{i=1}^{N} w_i \mu_i - \sum_{i=1}^{N} c_i w_i \right)}_{\text{Net Return (after costs)}}$$

- $\lambda = 1$: pure risk minimization
- $\lambda = 0$: pure return maximization
- Efficient frontier: vary $\lambda$ from 0 to 1

### 3.3 Constraints

| # | Name | Formula | Purpose |
|---|------|---------|---------|
| C1 | Budget | $\sum_{i=1}^{N} w_i = 1$ | Full investment |
| C2 | No Short-Selling | $w_i \geq 0, \;\forall i$ | No borrowing |
| C3 | Bounds | $\epsilon_i z_i \leq w_i \leq \delta_i z_i, \;\forall i$ | Min/max per asset (liquidity-adjusted) |
| C4 | Cardinality | $\sum_{i=1}^{N} z_i = K$ | Exactly K assets (makes problem NP-hard) |
| C5 | Sector Limits | $\sum_{i \in \mathcal{I}_s} w_i \leq U_s, \;\forall s$ | Diversification |

**Complexity justification:** 5 constraint types, quadratic objective, mixed continuous-discrete variables ($w_i$ continuous, $z_i$ binary), transaction costs, NP-hard. This is NOT a simple model.

### 3.4 Liquidity-Adjusted Bounds (δᵢ)

The upper bound $\delta_i$ varies by asset based on trading volume:

| Asset Liquidity | Volume Percentile | $\delta_i$ |
|----------------|-------------------|------------|
| High (large-cap) | ≥ 75th | 0.25 |
| Medium (mid-cap) | 25th–75th | 0.15 |
| Low (small-cap) | < 25th | 0.10 |

> **Implementation decision:** If volume data is unavailable or unreliable for a dataset, use a **fixed default** $\delta_i = 0.20$ for all assets and state this simplification in the report.

---

## 4. Enhanced PSO Algorithm

### 4.1 Particle Encoding

```
Particle = [w₁, w₂, ..., wₙ]    (N-dimensional real vector)
```
- Each dimension = weight of one asset
- $z_i$ derived implicitly: asset $i$ is "selected" if $w_i > 0$ after repair
- Velocity = same dimensionality as position

### 4.2 Algorithm Configuration

| Component | Choice | Parameters |
|-----------|--------|------------|
| Topology | **Star (gbest)** | All particles see global best |
| Inertia Weight | **Linear Decreasing (LDW)** | $w$: 0.9 → 0.4 over iterations |
| Coefficients | **Time-Varying (TVAC)** | $c_1$: 2.5 → 0.5, $c_2$: 0.5 → 2.5 |
| Velocity Clamp | **Fixed** | $V_{max} = 0.3$ |
| Boundary Handling | **Delegated to repair** | — |
| Mutation | **Cauchy + Worst Reset** | $p_{mut} = 0.05$, reset worst 20% every 50 iter |
| Constraints | **Repair (Arrangement Algorithm)** | Extended from Cura (2009) |
| Stopping | **Combined** | max_iter=500 OR stagnation=50 |
| Swarm size | **50 particles** | Standard for portfolio |

### 4.3 Initialization

| Portion | Strategy | Purpose |
|---------|----------|---------|
| 80% | Random feasible (pick K assets, random weights, repair) | Diverse coverage |
| 10% | Equal-weight ($1/K$ for K random assets) | Balanced baseline |
| 10% | Max-return heuristic (weight toward highest $\mu_i$) | Greedy seed |

### 4.4 Main Loop — Adaptive Parameters

```python
progress = t / max_iterations

w  = 0.9 - 0.5 * progress          # Inertia: 0.9 → 0.4
c1 = 2.5 - 2.0 * progress          # Cognitive: 2.5 → 0.5
c2 = 0.5 + 2.0 * progress          # Social: 0.5 → 2.5
```

**Rationale:**
- **Early** (high w, high c₁, low c₂): Particles explore independently, discovering different K-asset combinations
- **Late** (low w, low c₁, high c₂): Particles converge to the best-found portfolio, fine-tuning weights

### 4.5 Velocity & Position Update

```
vᵢ = w·vᵢ + c₁·r₁·(pBestᵢ - xᵢ) + c₂·r₂·(gBest - xᵢ)
vᵢ = clip(vᵢ, -0.3, 0.3)
xᵢ = xᵢ + vᵢ
```

### 4.6 Cauchy Mutation

```python
if random() < 0.05:                             # 5% probability
    dims = random_choice(active_dims, size=3)    # Mutate 3 dimensions
    for d in dims:
        particle[d] += cauchy(loc=0, scale=0.1)  # Heavy-tailed perturbation
    repair(particle)
```

**Why Cauchy:** Heavy tails (vs. Gaussian) allow occasional large jumps between different K-asset combinations — critical because cardinality creates discrete islands in the search space.

### 4.7 Worst Particle Reset

```python
if t % 50 == 0:
    worst_20pct = argsort(fitness)[-int(0.2 * swarm_size):]
    for idx in worst_20pct:
        particles[idx] = random_feasible_particle()
        repair(particles[idx])
        velocities[idx] = zeros(N)
        # Keep their pBest (preserve memory)
```

### 4.8 Constraint Repair Function

```
REPAIR(w, K, ε, δ, sector_map, sector_limits):

  1. CLIP NEGATIVES:     wᵢ = max(0, wᵢ) for all i
  2. FIX CARDINALITY:
     - If active > K: zero out lowest-weight assets until active == K
     - If active < K: activate random assets with weight = εᵢ
  3. APPLY BOUNDS:        wᵢ = clip(wᵢ, εᵢ, δᵢ) for active assets
  4. NORMALIZE:           wᵢ = wᵢ / Σwᵢ
  5. RE-CLIP + RE-NORM:   Repeat steps 3-4 (2-3 times until stable)
  6. FIX SECTOR LIMITS:
     - For each sector s: if Σ(wᵢ ∈ s) > Uₛ → scale down proportionally
     - Re-normalize

  Return repaired w
```

### 4.9 Complete Flowchart

```
START
  │
  ▼
INIT SWARM (80% random feasible + 10% equal + 10% max-return)
  │── Repair each particle
  │── Evaluate fitness
  │── Set pBest = initial, gBest = best
  │
  ▼
FOR t = 1 to max_iter:
  │
  ├── Compute w, c₁, c₂ (adaptive, based on t/max_iter)
  │
  ├── FOR each particle i:
  │     ├── Update velocity (w·v + c₁·r₁·(pBest-x) + c₂·r₂·(gBest-x))
  │     ├── Clamp velocity [-0.3, 0.3]
  │     ├── Update position (x = x + v)
  │     ├── Cauchy mutation (5% chance)
  │     ├── REPAIR constraints
  │     ├── Evaluate fitness
  │     ├── Update pBest (if improved)
  │     └── Update gBest (if improved)
  │
  ├── IF t % 50 == 0: Reset worst 20% of particles
  │
  ├── IF stagnation >= 50: BREAK
  │
  └── Record convergence_history[t]
  │
  ▼
OUTPUT: gBest weights, return, risk, Sharpe ratio
```

---

## 5. Data Strategy

### 5.1 What the Algorithm Needs

| Data Type | Source | Method |
|-----------|--------|--------|
| **Prices & Returns** | Market | `yfinance` API (automatic download) |
| **Covariance Matrix** | Computed | `returns.cov() * 252` |
| **Trading Volume** | Market | `yfinance` API (for liquidity bounds) |
| **Sector Mapping** | Manual | Hard-coded Python dictionary (Google each stock) |
| **Constraint Params** (K, ε, δ, Uₛ, c) | Your policy | Hard-coded in `config.py` |
| **OR-Library Benchmarks** | File | Downloaded `.txt` files |

### 5.2 Policy Parameters (You Set These)

```python
CONFIG = {
    "K": 10,                    # Cardinality
    "epsilon": 0.02,            # Min 2% per asset
    "delta_default": 0.20,      # Max 20% (if no volume data)
    "transaction_cost": 0.001,  # 0.1% broker fee
    "sector_limits": {
        "Technology": 0.40, "Healthcare": 0.30,
        "Financial Services": 0.30, "Energy": 0.25,
    },
    "default_sector_limit": 0.20,
    # PSO
    "swarm_size": 50, "max_iterations": 500,
    "w_max": 0.9, "w_min": 0.4,
    "c1_max": 2.5, "c1_min": 0.5,
    "c2_min": 0.5, "c2_max": 2.5,
    "v_max": 0.3, "p_mutation": 0.05,
    "reset_interval": 50, "reset_fraction": 0.20,
    "stagnation_limit": 50,
}
```

> **These are investment policy decisions, not data.** You choose them and justify in the report. This is standard practice in every portfolio paper.

### 5.3 Three Required Datasets

| Dataset | N | K | Tickers | Fallback |
|---------|---|---|---------|----------|
| **Small** | 10 | 4 | EGX 30 Egyptian stocks | S&P 10 large-caps if EGX tickers fail on yfinance |
| **Medium** | 30 | 10 | Dow Jones 30 or S&P sector ETFs | Well-supported on yfinance |
| **Large** | 100 | 15 | S&P 500 subset | Well-supported on yfinance |

> **EGX 30 fallback:** Test `yfinance` for Egyptian tickers early. If the API has issues (missing data, delisted tickers), switch to well-known US stocks and note this in the report.

### 5.4 Data Pipeline

```python
import yfinance as yf
import pandas as pd, numpy as np

# Download
prices = yf.download(tickers, start="2023-01-01", end="2025-12-31")["Adj Close"]

# Returns + Covariance
returns = prices.pct_change().dropna()
mean_returns = returns.mean() * 252        # Annualized
cov_matrix   = returns.cov() * 252         # Annualized

# Sector map (manual)
sector_map = {"AAPL": "Technology", "JNJ": "Healthcare", ...}

# Liquidity bounds (from volume, or use fixed default)
volume = yf.download(tickers, start="2023-01-01", end="2025-12-31")["Volume"]
avg_vol = volume.mean()
delta = {t: 0.25 if avg_vol[t] >= avg_vol.quantile(0.75)
         else 0.15 if avg_vol[t] >= avg_vol.quantile(0.25)
         else 0.10 for t in tickers}
```

### 5.5 Parameter Configuration Per Dataset

Parameters fall into two categories: **fixed** (algorithm-level, same for all datasets) and **variable** (problem-level, changes per dataset).

**Fixed parameters (never change):**

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `epsilon` | 0.02 (2%) | Minimum meaningful investment per asset |
| `transaction_cost` | 0.001 (0.1%) | Typical online broker fee |
| `swarm_size` | 50 | Standard for portfolio problems |
| `w_max/w_min` | 0.9 → 0.4 | PSO theory (Shi & Eberhart, 1998) |
| `c1/c2` | 2.5→0.5 / 0.5→2.5 | PSO theory (Ratnaweera, 2004) |
| `v_max` | 0.3 | Max 30% weight shift per iteration |
| `p_mutation` | 0.05 | 5% mutation rate |
| `reset_interval` | 50 iter | Reset worst particles every 50 iterations |
| `reset_fraction` | 0.20 | Reset worst 20% |
| `stagnation_limit` | 50 | Stop if no improvement for 50 iterations |

**Variable parameters (change per dataset):**

| Parameter | Small (N=10) | Medium (N=30) | Large (N=100) | Reasoning |
|-----------|:------------:|:--------------:|:-------------:|-----------|
| **K** | 4 | 10 | 15 | ~30-40% of N (small), ~10-15% (large) |
| **delta_default** | 0.30 | 0.20 | 0.15 | Fewer stocks → each needs higher max weight |
| **max_iterations** | 300 | 500 | 1000 | Larger search space needs more iterations |

**Sector limits (change per dataset based on available sectors):**

```python
# Small (10 stocks, ~3-4 sectors)
sector_limits_small = {
    "Technology": 0.50, "Healthcare": 0.30,
    "Financial Services": 0.30, "Energy": 0.30,
}

# Medium (30 stocks, ~5-6 sectors)
sector_limits_medium = {
    "Technology": 0.40, "Healthcare": 0.30,
    "Financial Services": 0.30, "Energy": 0.25,
    "Consumer Discretionary": 0.25,
    # default for unlisted: 0.20
}

# Large (100 stocks, many sectors)
sector_limits_large = {
    "Technology": 0.35, "Healthcare": 0.25,
    "Financial Services": 0.25, "Energy": 0.20,
    "Consumer Discretionary": 0.20,
    # default for unlisted: 0.15
}
```

**Logic:** More stocks → more diversification options → tighter sector limits.



## 6. Benchmarking (Competitive Edge)

### 6.1 OR-Library Comparison

Cura (2009) published exact results on 5 standard benchmarks. We use the **Hang Seng (31 assets)** dataset to compare.

| Source | URL |
|--------|-----|
| OR-Library | http://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html |

**Strategy:**
1. Run our PSO on Hang Seng **without** sector/transaction constraints (to match Cura's setup)
2. Compare efficient frontier with Cura's published GA, SA, TS, PSO results
3. Then run **with** our extra constraints to show the impact of our richer model

### 6.2 Metrics to Compare

| Metric | Description |
|--------|-------------|
| Mean Euclidean Distance | Distance from true efficient frontier |
| Portfolio Return | At various risk levels |
| Portfolio Variance | At various return targets |
| Computation Time | Seconds per run |

---

## 7. Results to Present (Per Dataset)

1. **Convergence curve** — fitness vs. iteration
2. **Optimal portfolio table** — selected assets + weights
3. **Efficient frontier plot** — return vs. risk (21 λ values)
4. **Performance metrics** — return, variance, Sharpe ratio, Sortino ratio
5. **Constraint satisfaction** — verify all 5 constraints hold
6. **Comparison across datasets** — how PSO scales with problem size

---

## 8. Report Structure

```
REPORT
├── Cover Page
├── Table of Contents
│
├── Req A: Literature Review (≥ 2000 words)
│   ├── Cura (2009) — CCMV model, arrangement algorithm
│   ├── Golmakani & Fazel (2011) — 4-constraint model, CBIPSO
│   ├── Chen et al. (2021) — Sortino ratio, Python, parameters
│   └── Synthesis: How we combined insights into our model
│
├── Req B: Mathematical Model
│   ├── Notation table
│   ├── Objective function (with transaction costs)
│   ├── 5 constraints with formulas + explanations
│   └── Complexity justification
│
├── Req C: Code Implementation
│   ├── Encoding (particle = weight vector, z_i implicit)
│   ├── Enhanced PSO (LDW + TVAC + Cauchy + Reset)
│   ├── Constraint repair (step-by-step)
│   ├── Parameter table with sources
│   ├── Flowchart
│   ├── Dataset 1: Small (10 stocks)
│   ├── Dataset 2: Medium (30 stocks)
│   ├── Dataset 3: Large (100 stocks)
│   └── Bonus: OR-Library benchmark vs. Cura (2009)
│
├── Conclusions
└── References
```

## 9. Code Structure

```
code/
├── config.py              # All parameters in one place
├── data_loader.py         # yfinance download + preprocessing
├── benchmarks.py          # OR-Library file parser
├── pso_portfolio.py       # Enhanced PSO (main algorithm)
├── repair.py              # Constraint repair function
├── fitness.py             # Objective function evaluation
├── visualize.py           # Convergence, efficient frontier plots
├── run_small.py           # Example 1: 10 stocks
├── run_medium.py          # Example 2: 30 stocks
├── run_large.py           # Example 3: 100 stocks
└── run_benchmark.py       # OR-Library comparison
```

---

## 10. Output & Visualizations

### 10.1 Output Folder Structure

```
output/
├── small/
│   ├── efficient_frontier.png
│   ├── convergence_curve.png
│   ├── convergence_multi_lambda.png
│   ├── portfolio_weights.png
│   ├── portfolio_pie.png
│   ├── sector_allocation.png
│   ├── asset_scatter.png
│   ├── correlation_heatmap.png
│   ├── results_table.csv
│   └── summary.txt
├── medium/   (same structure)
├── large/    (same structure)
├── benchmark/
│   ├── (same structure)
│   └── comparison_with_cura.png
└── comparison_across_datasets.png
```

### 10.2 Visualizations Per Dataset

| # | Plot | Description | Purpose |
|---|------|-------------|---------|
| 1 | **Efficient Frontier** | Risk vs. return curve, points colored by Sharpe ratio, gold star on max-Sharpe portfolio, diamond on min-risk portfolio, gray dots for individual assets | THE signature plot of the project |
| 2 | **Convergence Curve** | Best fitness vs. iteration for one λ, with smoothed trend line and convergence marker | Proves algorithm works |
| 3 | **Multi-λ Convergence** | All 21 λ convergence curves overlaid, colored from blue (λ=0) to red (λ=1) | Shows algorithm behavior across trade-offs |
| 4 | **Portfolio Weights Bar** | Horizontal bar chart of selected assets' weights (%), with red/orange dashed lines for min/max bounds | Shows exact allocation |
| 5 | **Portfolio Pie Chart** | Pie chart of the optimal portfolio distribution | Quick visual of allocation |
| 6 | **Sector Allocation** | Side-by-side bars: actual sector allocation vs. max limit | **Proves sector constraint is satisfied** |
| 7 | **Asset Risk-Return Scatter** | Individual assets as gray dots + efficient frontier curve + optimal portfolio star | Proves PSO portfolios dominate individual assets |
| 8 | **Correlation Heatmap** | N×N heatmap of asset correlations (blue=negative, red=positive) | Shows diversification in the data |
| 9 | **Benchmark Comparison** | Our efficient frontier vs. Cura's published frontier on same plot (OR-Library only) | Competitive edge |

### 10.3 Console Output Format

Each run prints a formatted summary:

```
════════════════════════════════════════════════════════
  PSO PORTFOLIO OPTIMIZATION — RESULTS
  Dataset: S&P 500 Subset (N=100, K=15)
  λ = 0.50
════════════════════════════════════════════════════════

  PSO Parameters:
    Swarm Size: 50, Converged at: iter 287
    w: 0.9→0.4 (LDW), c₁: 2.5→0.5, c₂: 0.5→2.5 (TVAC)

  ── Optimal Portfolio ──────────────────────────────
    AAPL    18.2%  [Technology]
    MSFT    15.7%  [Technology]
    JNJ     12.3%  [Healthcare]
    ...
    Total: 100.0%  (15 assets selected)

  ── Performance Metrics ────────────────────────────
    Expected Return:   14.23%    Sharpe Ratio:  0.842
    Portfolio Std Dev:  13.67%    Sortino Ratio: 1.127
    Transaction Cost:   0.10%    Net Return:   14.13%

  ── Constraint Verification ────────────────────────
    Budget (Σw=1):      ✅    Cardinality (K=15): ✅
    No Short-Selling:   ✅    Bounds (ε ≤ w ≤ δ): ✅
    Sector Limits:      ✅ Tech=33.9%≤40%, Health=12.3%≤30%
════════════════════════════════════════════════════════
```

### 10.4 Results Table (CSV)

Exported for each dataset — one row per λ value:

| λ | Variance | Return | Std Dev | Sharpe | Sortino | Assets | Net Return |
|---|----------|--------|---------|--------|---------|--------|------------|
| 0.0 | 0.0892 | 0.2341 | 0.2987 | 0.784 | 1.021 | 15 | 0.2331 |
| 0.5 | 0.0354 | 0.1654 | 0.1881 | 0.879 | 1.187 | 15 | 0.1644 |
| 1.0 | 0.0123 | 0.0892 | 0.1109 | 0.804 | 0.987 | 15 | 0.0882 |

### 10.5 Comparison Across Datasets

A final plot overlaying the efficient frontiers from all 3 datasets on one figure, showing how problem size affects the frontier shape and PSO performance.

---

## 11. Summary Table

| Aspect | Decision |
|--------|----------|
| Topic | Portfolio Optimization |
| Algorithm | Enhanced PSO (LDW + TVAC + Cauchy mutation + worst reset) |
| Papers | Cura 2009 + Golmakani 2011 + Chen 2021 |
| Model Type | Continuous fractions (NOT integer batches) |
| Objective | $\lambda \cdot \text{Variance} - (1-\lambda) \cdot (\text{Return} - \text{Costs})$ |
| Constraints | 5: Budget, No-short, Bounds, Cardinality, Sector |
| Encoding | Single real vector $[w_1, \ldots, w_N]$; $z_i$ implicit |
| Bounds $\delta_i$ | Liquidity-adjusted (volume-based) OR fixed default 0.20 |
| Constraint handling | Repair function (extended Cura arrangement algorithm) |
| Initialization | 80% random feasible + 10% equal-weight + 10% max-return |
| Inertia | LDW: 0.9 → 0.4 |
| Coefficients | TVAC: c₁ 2.5→0.5, c₂ 0.5→2.5 |
| Mutation | Cauchy (p=0.05) + reset worst 20% every 50 iter |
| Datasets | 3 real (yfinance: 10/30/100 stocks) + 1 benchmark (OR-Library) |
| Benchmarking | Compare with Cura's published GA/SA/TS/PSO on Hang Seng |
| Output | 9 visualizations + console summary + CSV per dataset |
| Language | Python |
