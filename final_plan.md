# Final Project Blueprint: Constrained Portfolio Optimization using Particle Swarm Optimization

---

## 1. Problem Statement

Portfolio optimization is one of the fundamental problems in computational finance. An investor holds a fixed budget and must decide **how to distribute** that budget across a universe of $N$ available assets (stocks) to achieve the best possible trade-off between **expected return** and **risk**.

The classical formulation, introduced by Markowitz (1952), models this as a quadratic programming problem: minimize portfolio variance (risk) subject to a target expected return. However, the real-world problem includes additional constraints — cardinality limits, sector diversification rules, transaction costs, and minimum/maximum investment thresholds — that transform the problem into an **NP-hard mixed-integer nonlinear program** for which no efficient exact algorithm exists.

This project applies **Particle Swarm Optimization (PSO)**, a population-based metaheuristic inspired by the social behavior of bird flocking, to solve a **multi-constrained portfolio optimization problem**. PSO is particularly well-suited because it:
- Does not require gradient information (important when constraints make the objective non-differentiable)
- Handles high-dimensional search spaces efficiently
- Is straightforward to implement and tune

---

## 2. Literature Search & Paper Selection

### 2.1 Search Process

We surveyed 7 papers on PSO-based portfolio optimization, published between 2009 and 2021:

| # | Paper | Year | Key Contribution |
|---|-------|------|-----------------|
| 1 | Cura — *PSO Approach to Portfolio Optimization* | 2009 | CCMV model + Arrangement Algorithm for constraint repair |
| 2 | Golmakani & Fazel — *Constrained Portfolio Selection using PSO* | 2011 | 4-constraint model (bounds, cardinality, min lots, sector cap) |
| 3 | Kuo & Hong — *Integration of GA and PSO* | 2013 | DEA + hybrid GA-PSO (excluded: DEA focus) |
| 4 | Liang & Qu — *Large-Scale Portfolio Optimization* | 2013 | Multi-objective DMS-PSO for 500 stocks |
| 5 | Kamali — *Portfolio Optimization using PSO and GA* | 2014 | Basic Markowitz (excluded: too simple) |
| 6 | Erwin & Engelbrecht — *Improved Set-based PSO* | 2020 | Bi-stage set-based PSO for asset selection |
| 7 | Chen, Huang & Yeh — *PSO Approach to Portfolio Construction* | 2021 | Sortino ratio + Python + SciPy comparison |

### 2.2 Selected Papers (3 Core)

After evaluation, we selected **3 complementary papers**, each contributing a different layer:

| Paper | Contribution to Our Model |
|-------|--------------------------|
| **Golmakani & Fazel (2011)** | **Mathematical model** — provides the richest constraint formulation |
| **Cura (2009)** | **Algorithm mechanics** — provides the constraint repair mechanism and PSO flow |
| **Chen et al. (2021)** | **Implementation guidance** — provides Python-relevant parameters, speed analysis, and Sortino ratio |

### 2.3 Our Approach: A Synthesized Model

Rather than implementing any single paper exactly, we **synthesize** the strengths of all three into an original, coherent system:

- The **problem formulation** (objective function + constraints) is adapted from **Golmakani (2011)**, but converted to continuous fractions (no integer batches) and enriched with transaction costs.
- The **PSO engine** (velocity/position updates, parameters) follows **Chen et al. (2021)**.
- The **constraint handling** (repair function) is based on the Arrangement Algorithm from **Cura (2009)**, extended to handle sector limits and transaction costs.

This synthesis is valid because each component operates at a different layer of the optimization pipeline (see Section 4).

---

## 3. Mathematical Model (Our Original Formulation)

### 3.1 Notation

| Symbol | Meaning |
|--------|---------|
| $N$ | Total number of available assets in the market |
| $K$ | Number of assets to include in the portfolio (cardinality) |
| $w_i$ | Weight (fraction of budget) invested in asset $i$, where $w_i \in [0, 1]$ |
| $z_i$ | Binary selection variable: $z_i = 1$ if asset $i$ is selected, $z_i = 0$ otherwise |
| $\mu_i$ | Expected (mean) return of asset $i$ |
| $\sigma_{ij}$ | Covariance between returns of assets $i$ and $j$ |
| $\sigma_P^2$ | Portfolio variance (total risk) |
| $\mu_P$ | Portfolio expected return |
| $\epsilon_i$ | Minimum weight for asset $i$ if selected (e.g., 0.01 or 0.02) |
| $\delta_i$ | Maximum weight for asset $i$ if selected (liquidity-adjusted, e.g., 0.10–0.25) |
| $S$ | Number of sectors |
| $\mathcal{I}_s$ | Set of asset indices belonging to sector $s$ |
| $U_s$ | Maximum total weight allowed in sector $s$ |
| $c_i$ | Transaction cost rate for asset $i$ (e.g., 0.001) |
| $\lambda$ | Risk aversion parameter, $\lambda \in [0, 1]$ |

### 3.2 Objective Function

We use the Markowitz mean-variance framework with a risk aversion parameter $\lambda$ that trades off risk and return:

$$\min \quad f(\mathbf{w}) = \lambda \cdot \sigma_P^2 - (1 - \lambda) \cdot (\mu_P - TC)$$

Where:

**Portfolio Risk (Variance):**
$$\sigma_P^2 = \sum_{i=1}^{N} \sum_{j=1}^{N} w_i \cdot w_j \cdot \sigma_{ij}$$

**Portfolio Expected Return:**
$$\mu_P = \sum_{i=1}^{N} w_i \cdot \mu_i$$

**Transaction Costs:**
$$TC = \sum_{i=1}^{N} c_i \cdot w_i$$

When $\lambda = 1$: pure risk minimization (ignore return).
When $\lambda = 0$: pure return maximization (ignore risk).
The efficient frontier is traced by varying $\lambda$ from 0 to 1.

### 3.3 Constraints

#### Constraint 1 — Budget (Full Investment)

All available capital must be fully invested:

$$\sum_{i=1}^{N} w_i = 1$$

#### Constraint 2 — No Short-Selling

No borrowing of assets allowed:

$$w_i \geq 0, \quad \forall i = 1, \ldots, N$$

#### Constraint 3 — Bounds on Holdings (Liquidity-Adjusted)

If asset $i$ is selected ($z_i = 1$), its weight must lie within asset-specific bounds. The upper bound $\delta_i$ is set proportionally to the asset's average daily trading volume, reflecting **liquidity constraints** in real markets:

$$\epsilon_i \cdot z_i \leq w_i \leq \delta_i \cdot z_i, \quad \forall i = 1, \ldots, N$$

- If $z_i = 1$: $\epsilon_i \leq w_i \leq \delta_i$
- If $z_i = 0$: $w_i = 0$

**Liquidity justification:** Large-cap stocks (high daily volume) → higher $\delta_i$ (e.g., 0.25). Small-cap stocks (low volume) → lower $\delta_i$ (e.g., 0.10). This prevents the optimizer from over-concentrating in illiquid assets.

#### Constraint 4 — Cardinality

The portfolio must contain exactly $K$ assets out of $N$ available:

$$\sum_{i=1}^{N} z_i = K, \quad z_i \in \{0, 1\}$$

This constraint alone makes the problem NP-hard, justifying the use of a metaheuristic (PSO).

#### Constraint 5 — Sector Allocation Limits

The total investment in any single sector must not exceed a predefined cap, enforcing diversification:

$$\sum_{i \in \mathcal{I}_s} w_i \leq U_s, \quad \forall s = 1, \ldots, S$$

Example: Technology sector ≤ 40%, Healthcare ≤ 30%, Energy ≤ 25%.

### 3.4 Complete Formulation Summary

$$\min \quad \lambda \sum_{i=1}^{N} \sum_{j=1}^{N} w_i w_j \sigma_{ij} \;-\; (1 - \lambda) \left( \sum_{i=1}^{N} w_i \mu_i - \sum_{i=1}^{N} c_i w_i \right)$$

Subject to:
1. $\sum_{i=1}^{N} w_i = 1$
2. $w_i \geq 0, \quad \forall i$
3. $\epsilon_i z_i \leq w_i \leq \delta_i z_i, \quad \forall i$
4. $\sum_{i=1}^{N} z_i = K$
5. $\sum_{i \in \mathcal{I}_s} w_i \leq U_s, \quad \forall s$

**Why this model is "complex" (professor's criterion):**
- 5 distinct constraint types (budget, non-negativity, bounds, cardinality, sector)
- Quadratic objective function
- Mixed continuous-discrete decision variables ($w_i$ continuous, $z_i$ binary)
- Transaction costs in the objective
- Liquidity-adjusted bounds
- NP-hard due to cardinality constraint

---

## 4. Algorithm: PSO with Constraint Repair

### 4.1 Particle Encoding

Each particle represents a candidate portfolio:

```
Particle = [w₁, w₂, w₃, ..., wₙ]   (N-dimensional real-valued vector)
```

Where $w_i$ is the fraction of budget allocated to asset $i$. The binary selection vector $z_i$ is derived implicitly: $z_i = 1$ if $w_i > 0$, else $z_i = 0$.

### 4.2 Velocity and Position Update

We use the standard PSO with inertia weight (parameters from Chen et al., 2021):

**Velocity update:**
$$v_i^{t+1} = w \cdot v_i^t + c_1 \cdot r_1 \cdot (pbest_i - x_i^t) + c_2 \cdot r_2 \cdot (gbest - x_i^t)$$

**Position update:**
$$x_i^{t+1} = x_i^t + v_i^{t+1}$$

**Parameters:**

| Parameter | Value | Source |
|-----------|-------|--------|
| Inertia weight $w$ | 0.7298 | van den Bergh & Engelbrecht (2006), used by Chen (2021) |
| Cognitive coefficient $c_1$ | 1.49618 | Same source |
| Social coefficient $c_2$ | 1.49618 | Same source |
| Swarm size | 50 particles | Standard for portfolio problems |
| Max iterations | 500–1000 | Varies by problem size |
| Velocity clamping | $[-V_{max}, V_{max}]$ where $V_{max} = 0.5$ | Prevents explosion |

### 4.3 Constraint Repair Function (Arrangement Algorithm)

After every position update, particles will violate constraints. The repair function (based on Cura, 2009, Section 3.3, extended) fixes them:

```
REPAIR_PARTICLE(w, K, ε, δ, sectors, sector_limits):

  Step 1: CLIP NEGATIVES
    For each i: if wᵢ < 0 → set wᵢ = 0

  Step 2: FIX CARDINALITY
    Count active assets (wᵢ > 0)
    If active > K:
      Remove lowest-weight assets until active == K
      (Alternative: remove lowest c-value assets, see Cura Eq. 18-22)
    If active < K:
      Add random inactive assets with weight = εᵢ

  Step 3: APPLY BOUNDS
    For each active asset i:
      wᵢ = max(εᵢ, min(wᵢ, δᵢ))

  Step 4: NORMALIZE (Budget Constraint)
    wᵢ = wᵢ / Σwᵢ  (so weights sum to 1)

  Step 5: RE-APPLY BOUNDS + RE-NORMALIZE
    (Normalization may push weights outside bounds)
    Repeat Steps 3-4 until convergence (usually 2-3 iterations)

  Step 6: FIX SECTOR LIMITS
    For each sector s:
      If Σ(wᵢ for i ∈ sector s) > Uₛ:
        Scale down proportionally: wᵢ *= Uₛ / sector_total
    Re-normalize all weights

  Return repaired w
```

### 4.4 Algorithm Flowchart

```
┌───────────────────────────────────┐
│         START                     │
└──────────────┬────────────────────┘
               ▼
┌───────────────────────────────────┐
│  Initialize Swarm                 │
│  - N particles with random w      │
│  - Repair each particle           │
│  - Evaluate fitness               │
│  - Set pBest = initial position   │
│  - Set gBest = best particle      │
└──────────────┬────────────────────┘
               ▼
┌───────────────────────────────────┐
│  FOR t = 1 to MAX_ITERATIONS:     │
│                                   │
│  ┌─────────────────────────────┐  │
│  │ For each particle i:        │  │
│  │                             │  │
│  │  1. Update velocity vᵢ     │  │
│  │  2. Update position xᵢ     │  │
│  │  3. Clamp velocity          │  │
│  │  4. REPAIR particle         │  │
│  │  5. Evaluate fitness f(xᵢ)  │  │
│  │  6. If f(xᵢ) < f(pBestᵢ): │  │
│  │       pBestᵢ = xᵢ          │  │
│  │  7. If f(xᵢ) < f(gBest):  │  │
│  │       gBest = xᵢ           │  │
│  └─────────────────────────────┘  │
│                                   │
│  Check convergence / max iter     │
└──────────────┬────────────────────┘
               ▼
┌───────────────────────────────────┐
│  OUTPUT: gBest (optimal weights)  │
│  - Portfolio composition          │
│  - Expected return                │
│  - Risk (variance)                │
│  - Sharpe/Sortino ratio           │
└───────────────────────────────────┘
```

---

## 5. Experimental Design: Three Datasets

The project requires **three examples with different problem sizes**. We use real market data via the `yfinance` Python library.

### 5.1 Dataset Specifications

| Dataset | Name | # Stocks (N) | Cardinality (K) | Data Period | Source |
|---------|------|-------------|-----------------|-------------|--------|
| **Small** | Egyptian EGX 30 | 10 | 4 | Last 2 years | `yfinance` (Cairo Stock Exchange) |
| **Medium** | S&P Sector ETFs | 30 | 10 | Last 3 years | `yfinance` (US ETFs) |
| **Large** | S&P 500 subset | 100 | 15 | Last 3 years | `yfinance` (US stocks) |

### 5.2 Data Preparation Pipeline

```python
import yfinance as yf
import numpy as np
import pandas as pd

# 1. Download historical prices
tickers = ["AAPL", "MSFT", "GOOGL", ...]  # N stocks
data = yf.download(tickers, start="2023-01-01", end="2025-12-31")["Adj Close"]

# 2. Calculate daily returns
returns = data.pct_change().dropna()

# 3. Compute mean returns and covariance matrix
mean_returns = returns.mean() * 252      # Annualized
cov_matrix = returns.cov() * 252          # Annualized

# 4. Assign sectors (for sector constraint)
sector_map = {
    "AAPL": "Technology", "MSFT": "Technology",
    "JNJ": "Healthcare", "PFE": "Healthcare",
    "XOM": "Energy", "CVX": "Energy",
    ...
}

# 5. Set liquidity-adjusted bounds
delta = {}
for ticker in tickers:
    avg_volume = data[ticker].mean()  # proxy
    if avg_volume > threshold_high:
        delta[ticker] = 0.25    # Large-cap: up to 25%
    elif avg_volume > threshold_mid:
        delta[ticker] = 0.15    # Mid-cap: up to 15%
    else:
        delta[ticker] = 0.10    # Small-cap: up to 10%
```

### 5.3 Sector Limits (Example for Medium Dataset)

| Sector | Max Allocation ($U_s$) |
|--------|----------------------|
| Technology | 40% |
| Healthcare | 30% |
| Financial Services | 30% |
| Energy | 25% |
| Consumer Discretionary | 25% |
| Other sectors | 20% each |

### 5.4 Results to Present

For each dataset, present:
1. **Convergence curve** — fitness value vs. iteration number
2. **Optimal portfolio** — table of selected assets + their weights
3. **Efficient frontier** — plot of return vs. risk for different λ values
4. **Performance metrics** — portfolio return, variance, Sharpe ratio, Sortino ratio
5. **Comparison table** — PSO results across all 3 datasets

---

## 6. Benchmarking Against Published Results (The Competitive Edge)

### 6.1 The Idea

Cura (2009) tested PSO on **5 standard benchmark datasets** from the OR-Library and published exact numerical results (Table 1 in the paper). These benchmarks are publicly available.

**You can test your model on the SAME data and directly compare your results with the published PSO, GA, SA, and TS results.**

### 6.2 The Benchmark Datasets

The OR-Library portfolio benchmarks are available at:
> http://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html

| Benchmark | Region | # Assets | Published by |
|-----------|--------|----------|--------------|
| **Hang Seng** | Hong Kong | 31 | Chang et al. (2000) |
| **DAX 100** | Germany | 85 | Chang et al. (2000) |
| **FTSE 100** | UK | 89 | Chang et al. (2000) |
| **S&P 100** | USA | 98 | Chang et al. (2000) |
| **Nikkei 225** | Japan | 225 | Chang et al. (2000) |

Each dataset contains:
- Number of assets
- Mean return per asset
- Standard deviation per asset
- Correlation matrix between all pairs

### 6.3 What to Compare

Cura (2009) published these metrics for each benchmark:

| Metric | GA | TS | SA | PSO (Cura) | **PSO (Ours)** |
|--------|----|----|----|-----------:|---------------:|
| Mean Euclidean Distance | ✓ | ✓ | ✓ | ✓ | ? |
| Contribution % | ✓ | ✓ | ✓ | ✓ | ? |
| Variance Error % | ✓ | ✓ | ✓ | ✓ | ? |
| Mean Return Error % | ✓ | ✓ | ✓ | ✓ | ? |
| Time (seconds) | ✓ | ✓ | ✓ | ✓ | ? |

### 6.4 How This Helps Your Grade

By including an OR-Library benchmark comparison, you demonstrate:
1. **Scientific rigor** — reproducing published experiments
2. **Your model adds value** — your 5-constraint model with sector limits and transaction costs produces more realistic (and potentially better risk-adjusted) portfolios than the basic models in the literature
3. **You beat the baselines** — if your PSO achieves competitive Mean Euclidean Distance from the true efficient frontier, you prove your implementation is correct and effective

### 6.5 Strategy: Use OR-Library as a 4th "Bonus" Example

| Dataset | Purpose |
|---------|---------|
| Small (10 stocks, yfinance) | Required Example 1 |
| Medium (30 stocks, yfinance) | Required Example 2 |
| Large (100 stocks, yfinance) | Required Example 3 |
| **Hang Seng (31 stocks, OR-Library)** | **Bonus: Direct comparison with Cura's published results** |

For the Hang Seng benchmark, run your PSO **without** sector/transaction constraints (to match Cura's setup), and compare your efficient frontier with his. Then run it **with** your additional constraints to show the impact.

---

## 7. Project Deliverables Checklist

### Report Structure

```
REPORT
├── Cover Page (CU + FCAI logos, course, group members)
├── Table of Contents
│
├── Requirement A: Literature Review (≥ 2000 words)
│   ├── Paper 1: Cura (2009) — CCMV model, arrangement algorithm
│   ├── Paper 2: Golmakani & Fazel (2011) — 4-constraint model, CBIPSO
│   ├── Paper 3: Chen et al. (2021) — Sortino ratio, Python, parameters
│   └── Summary: How we synthesized our model from these papers
│
├── Requirement B: Mathematical Model
│   ├── Objective function (Eq. from Section 3.2)
│   ├── All 5 constraints with explanation
│   ├── Notation table
│   └── Justification: Why this model is complex and realistic
│
├── Requirement C: Code Implementation
│   ├── Encoding: Particle = weight vector
│   ├── Operators: Velocity update (standard PSO with inertia)
│   ├── Constraint Handling: Repair function (explained step-by-step)
│   ├── Parameter Justification (w, c₁, c₂ from Chen 2021)
│   ├── Flowchart (Section 4.4)
│   ├── Results — Dataset 1 (Small, 10 stocks)
│   ├── Results — Dataset 2 (Medium, 30 stocks)
│   ├── Results — Dataset 3 (Large, 100 stocks)
│   └── (Bonus) Benchmark comparison with Cura (2009) on OR-Library
│
├── Conclusions
└── References
```

### Code Structure

```
code/
├── pso_portfolio.py          # Main PSO algorithm
├── repair.py                 # Constraint repair function
├── fitness.py                # Objective function evaluation
├── data_loader.py            # yfinance data download + preprocessing
├── benchmarks.py             # OR-Library data loader
├── visualize.py              # Plots: convergence, efficient frontier
├── run_small.py              # Example 1: 10 stocks
├── run_medium.py             # Example 2: 30 stocks
├── run_large.py              # Example 3: 100 stocks
└── run_benchmark.py          # Bonus: OR-Library comparison
```

---

## 8. Summary

| Aspect | Our Approach |
|--------|-------------|
| **Topic** | Portfolio / Wealth Optimization |
| **Algorithm** | Particle Swarm Optimization (continuous, with inertia weight) |
| **Model Origin** | Synthesized from Golmakani (2011) + Cura (2009) + Chen (2021) |
| **Model Type** | Continuous fractions (NOT integer batches) |
| **Objective** | Minimize: λ · Variance − (1−λ) · (Return − Transaction Costs) |
| **# Constraints** | 5 (budget, non-negativity, bounds, cardinality, sector limits) |
| **Constraint Handling** | Repair function (Arrangement Algorithm, extended) |
| **Parameters** | w=0.7298, c₁=c₂=1.49618 |
| **Datasets** | 3 real-world (yfinance) + 1 benchmark (OR-Library) |
| **Competitive Edge** | Direct comparison with Cura (2009) published results |
| **Language** | Python |
