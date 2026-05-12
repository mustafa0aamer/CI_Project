# [COVER PAGE — Insert CU and FCAI logos, course code DS313/DS351, course name, problem title, group members here]

---

\newpage

# Table of Contents

1. **Requirement A: Literature Review**
   - 1.1 Introduction and Survey Overview
   - 1.2 Paper 1 — Cura (2009)
   - 1.3 Paper 2 — Golmakani & Fazel (2011)
   - 1.4 Paper 3 — Chen, Huang & Yeh (2021)
   - 1.5 Comparative Discussion
2. **Requirement B: Mathematical Model**
   - 2.1 Decision Variables
   - 2.2 Input Data
   - 2.3 Objective Function
   - 2.4 Constraints (C1–C5)
   - 2.5 Model Complexity Justification
3. **Requirement C: Implementation** *(see Part 2)*
4. **References** *(see Part 2)*

---

\newpage

# Requirement A — Literature Review

## PSO-Based Portfolio Optimization

---

## 1. Introduction and Survey Overview

For this project, we conducted a structured survey of seven published papers that deal with applying Particle Swarm Optimization (PSO) to the portfolio optimization problem. The goal was to find papers that together would give us a solid mathematical foundation, a clear understanding of the PSO algorithm mechanics, and practical guidance for implementing the solution in Python.

The seven papers that were evaluated are summarized in the table below:

| # | Paper | Year | Verdict |
|---|-------|------|---------|
| 1 | Cura — *PSO Approach to Portfolio Optimization* | 2009 | ✅ Selected |
| 2 | Golmakani & Fazel — *Constrained Portfolio Selection using PSO* | 2011 | ✅ Selected |
| 3 | Kuo & Hong — *Integration of GA and PSO* | 2013 | ❌ Excluded (DEA focus) |
| 4 | Liang & Qu — *Large-Scale Portfolio Optimization* | 2013 | Optional |
| 5 | Kamali — *Portfolio Optimization using PSO and GA* | 2014 | ❌ Excluded (too basic) |
| 6 | Erwin & Engelbrecht — *Improved Set-based PSO* | 2020 | Optional |
| 7 | Chen, Huang & Yeh — *PSO Approach to Portfolio Construction* | 2021 | ✅ Selected |

Papers #3 and #5 were excluded: Kuo & Hong (2013) focused primarily on Data Envelopment Analysis (DEA) rather than PSO-specific contributions, which does not fit our assigned algorithm, while Kamali (2014) used a very basic constraint formulation that would not satisfy the project's requirement for a rich and detailed model. Papers #4 and #6 were optional candidates for a five-paper review but were not needed. The three selected papers were chosen because they complement each other perfectly: Golmakani & Fazel (2011) provides the richest mathematical model, Cura (2009) provides the clearest description of the PSO algorithm flow and constraint repair mechanism, and Chen et al. (2021) provides the most up-to-date implementation guidance including Python-specific considerations and the Sortino ratio objective.

---

## 2. Paper 1 — Cura (2009): PSO Approach to Portfolio Optimization

**Full reference:** Cura, T. (2009). Particle swarm optimization approach to portfolio optimization. *Nonlinear Analysis: Real World Applications*, 10, 2396–2406.

### 2.1 Problem and Motivation

Cura (2009) was one of the first papers to apply PSO directly to the portfolio selection problem. The paper was motivated by the observation that although many heuristic methods had been used for portfolio optimization — including Genetic Algorithms (GA), Tabu Search (TS), and Simulated Annealing (SA) — almost none of the existing literature applied PSO to this problem. The author used the well-known cardinality-constrained mean–variance (CCMV) model and tested it on five real-world benchmark datasets: the Hang Seng (Hong Kong), DAX 100 (Germany), FTSE 100 (UK), S&P 100 (USA), and Nikkei 225 (Japan), with 31, 85, 89, 98, and 225 assets respectively.

### 2.2 Mathematical Model

The starting point is the classical Markowitz mean–variance model. In standard form, the objective is:

$$\min \sum_{i=1}^{N} \sum_{j=1}^{N} x_i x_j \sigma_{ij}$$

subject to:

$$\sum_{i=1}^{N} x_i \mu_i = R^*, \quad \sum_{i=1}^{N} x_i = 1, \quad 0 \leq x_i \leq 1$$

where *N* is the number of assets, *x_i* is the weight of asset *i*, *σ_ij* is the covariance between assets *i* and *j*, *μ_i* is the expected return of asset *i*, and *R** is a target return level.

Cura introduced a risk-aversion parameter λ ∈ [0,1] to combine both objectives into a single fitness function:

$$\min f = \lambda \left[\sum_{i=1}^{N} \sum_{j=1}^{N} z_i x_i z_j x_j \sigma_{ij}\right] - (1-\lambda) \left[\sum_{i=1}^{N} z_i x_i \mu_i\right]$$

The model extends the standard Markowitz formulation by adding a **cardinality constraint** (CCMV model) through binary decision variables *z_i* ∈ {0,1}:

$$\sum_{i=1}^{N} z_i = K, \quad \varepsilon_i z_i \leq x_i \leq \delta_i z_i, \quad z_i \in \{0,1\}$$

where *K* is the fixed number of assets to include in the portfolio, and *ε_i*, *δ_i* are lower and upper bounds on the weight of each selected asset. This makes the problem a **mixed quadratic and integer programming problem**, for which no efficient exact algorithm exists — which justifies the use of a heuristic like PSO.

### 2.3 PSO Algorithm and Constraint Repair

Each particle in the swarm represents a candidate portfolio with two types of variables per asset: a continuous weight *x_pi* and a binary selection variable *z_pi*. The particle has 2N dimensions in total.

The most important contribution of Cura (2009) for our project is the **Arrangement Algorithm** — a constraint repair procedure that guarantees feasibility after every position update. The core idea is:

1. **Cardinality repair:** If a particle selects too few assets (*K*_p < K*), add assets either randomly or by selecting the one with the highest c-value. If too many (*K*_p > K*), remove the one with the lowest c-value.

2. **Budget normalization:** After fixing cardinality, rescale all selected weights so they sum to 1.

3. **Bound correction:** If any weight violates its lower or upper bound, redistribute the excess proportionally among the other selected assets.

### 2.4 Results

The PSO was compared to GA, TS, and SA. The results showed that no single heuristic dominates across all cases. However, PSO performed notably better when the investor's target was a **low-risk portfolio**, making it a suitable choice for risk-averse investors. The paper confirms that PSO is a competitive and valid approach for the portfolio problem.

**Role in our project:** This paper provides the backbone of our PSO algorithm design — specifically the arrangement algorithm for constraint handling and the overall structure of the PSO loop.

---

## 3. Paper 2 — Golmakani & Fazel (2011): Constrained Portfolio Selection using PSO

**Full reference:** Golmakani, H. R., & Fazel, M. (2011). Constrained portfolio selection using particle swarm optimization. *Expert Systems with Applications*, 38, 8327–8335.

### 3.1 Problem and Motivation

Golmakani and Fazel (2011) tackled a significantly more complex and realistic version of the portfolio selection problem. While Cura (2009) used only cardinality and bounding constraints, this paper added two more sets of constraints: **minimum transaction lots** and **sector capitalization constraints**. The result is a model that much more closely reflects how real financial markets operate. The paper proposes a new hybrid PSO algorithm called CBIPSO (Combined Binary and Improved PSO) and compares it against the Genetic Algorithm proposed by Soleimani (2007) using three datasets of 9, 30, and 150 stocks.

### 3.2 Mathematical Model

The objective remains portfolio risk minimization:

$$\min \sigma^2_{R_p} = \sum_{i=1}^{N} \sum_{j=1}^{N} w_i w_j \text{Cov}(R_i, R_j)$$

The full set of constraints is:

- **Return constraint:** The portfolio's expected return must meet a minimum threshold.
- **Budget constraint:** Total investment cannot exceed the available budget.
- **Holdings bounds:** Each asset's investment is bounded: *0 ≤ BLow_i ≤ x_i·c_i ≤ BUp_i ≤ B*
- **Cardinality constraint:** Exactly *M* assets are selected: *Σz_i = M, z_i ∈ {0,1}*
- **Sector capitalization constraint:** If two sectors *s* and *s'* are both represented in the portfolio, and sector *s* has higher market capitalization than sector *s'*, then the total proportion invested in sector *s* must be greater than in sector *s'*. This reflects a rational investor's preference to weight higher-capitalization sectors more heavily.

This four-constraint formulation makes the model a **quadratic mixed-integer programming problem** of considerable complexity.

### 3.3 The CBIPSO Algorithm

CBIPSO combines two PSO variants: **Binary PSO** (Kennedy & Eberhart, 1997) for the selection sub-vector (z_i variables), and a modified version of **Improved PSO (IPSO)** for the integer investment sub-vector (x_i variables). A **dynamic mutation operator** is applied to both sub-vectors to prevent premature convergence. The inertia weight also decreases dynamically based on feasibility progress.

### 3.4 Results

CBIPSO outperforms GA across all test cases, achieving better (lower) variance — sometimes by nearly 100% — and doing so in less computation time, especially as the problem size grows. For the 150-stock dataset with portfolio size 4, CBIPSO improved the best variance by 100% while being 39.84% faster on average.

**Role in our project:** This paper provides the richest and most detailed constraint formulation. We adopt the multi-constraint structure including sector allocation limits.

---

## 4. Paper 3 — Chen, Huang & Yeh (2021): PSO Approach to Portfolio Construction

**Full reference:** Chen, R.-R., Huang, W. K., & Yeh, S.-K. (2021). Particle swarm optimization approach to portfolio construction. *Intelligent Systems in Accounting, Finance and Management*, 28(3), 182–194.

### 4.1 Problem and Motivation

Chen et al. (2021) studied the portfolio construction problem from a high-dimensional, practical perspective. Their key motivation was that previous PSO portfolio papers either used too few stocks (under 50) or tested only on simulated data. This paper demonstrated PSO's capability on portfolios drawn from the real S&P 500 index with up to 500 stocks. More importantly, the paper introduced PSO for optimizing the **Sortino ratio** — something that had not been done in the literature before. The paper also provided a direct comparison between PSO and **SciPy-SLSQP**, making it directly relevant to our Python implementation.

### 4.2 Mathematical Model

The paper uses **ratio-based** single-objective functions. The **Sharpe ratio** is the baseline:

$$I_{Sharpe} = \frac{\mu_P - R_f}{\sigma_P}$$

The key contribution is the **Sortino ratio**, which uses only downside returns to measure risk:

$$I_{Sortino} = \frac{\mu^*_P - R_f}{\sigma^*_P}$$

where *μ*_P* and *σ*_P* are computed only over returns that fall below the risk-free rate *R_f*. This asymmetric treatment of risk is more realistic because investors typically only care about losses, not about upside volatility.

### 4.3 PSO Variants and Parameter Settings

The paper tested standard PSO, PSOCM (with Center of Mass), and linear decreasing coefficient versions. The recommended parameters for stable convergence are *w* = 0.7298 and *c1* = *c2* = 1.49618 (consistent with van den Bergh & Engelbrecht, 2006).

### 4.4 Key Findings: PSO vs. SciPy

For the **Sharpe ratio** (smooth, differentiable objective), SciPy-SLSQP outperforms PSO. However, for the **Sortino ratio** (non-smooth, discontinuous objective), PSO performs as well as or better than SciPy in solution quality and dramatically faster. For 500 stocks, SciPy required over 13 minutes while PSO required only about 4 seconds. **PSO's advantage appears precisely when the objective function is non-differentiable or discontinuous.**

**Role in our project:** This paper validates that Python PSO is feasible and superior for non-smooth objectives, confirms parameter settings, and introduces the Sortino ratio.

---

## 5. Comparative Discussion

The three papers form a progression in complexity and practical relevance:

| Aspect | Cura (2009) | Golmakani & Fazel (2011) | Chen et al. (2021) |
|--------|-------------|--------------------------|---------------------|
| **Constraints** | Cardinality + Bounds | + Transaction lots + Sector | Bounds only |
| **Objective** | λ-weighted sum | Min variance | Sharpe / Sortino ratio |
| **PSO Type** | Standard | CBIPSO (hybrid) | Standard + variants |
| **Constraint Handling** | Repair (arrangement) | Penalty-based | Repair (arrangement) |
| **Max Assets Tested** | 225 | 150 | 500 |
| **Key Contribution** | Arrangement algorithm | Richest constraint model | Sortino ratio + Python |

**Our approach combines:**
- The **arrangement algorithm** from Cura (2009) for constraint repair
- The **rich constraint set** from Golmakani & Fazel (2011) including sector allocation
- The **practical insights** from Chen et al. (2021) including Python implementation and the Sortino ratio

All three papers agree that **repair mechanisms** are superior to penalty functions for constraint handling in portfolio PSO.

---

\newpage

# Requirement B — Mathematical Model

## 1. Decision Variables

The decision variable is a **weight vector**:

$$\mathbf{w} = [w_1, w_2, \ldots, w_N]$$

where:
- *N* = total number of available assets
- *w_i* = fraction of total budget invested in asset *i*
- *w_i* ∈ [0, 1] for all *i*

## 2. Input Data

| Symbol | Meaning | Source |
|--------|---------|--------|
| **μ** (mu) | Expected return per asset (annualized) | Historical daily prices from Yahoo Finance, mean daily return × 252 |
| **Σ** (Sigma) | Covariance matrix between assets (annualized) | Daily returns covariance × 252 |
| *K* | Number of assets to select | Set per dataset: 4, 10, or 15 |
| *ε* (epsilon) | Minimum weight per selected asset | 0.02 (2%) |
| *δ_i* (delta) | Maximum weight per asset | 0.30, 0.20, or 0.15 per dataset |
| *c_i* | Transaction cost rate | 0.001 (0.1%) |
| *λ* (lambda) | Risk-return trade-off parameter | Swept from 0 to 1 in steps of 0.05 |

## 3. Objective Function

We use the **weighted-sum scalarization** to convert the bi-objective problem (minimize risk, maximize return) into a single minimization objective:

$$\text{MINIMIZE: } f(\mathbf{w}) = \lambda \cdot \sigma^2_p - (1 - \lambda) \cdot (r_p - TC)$$

where:

$$\sigma^2_p = \mathbf{w}^T \cdot \Sigma \cdot \mathbf{w} \quad \text{(portfolio variance — RISK)}$$

$$r_p = \mathbf{w}^T \cdot \boldsymbol{\mu} \quad \text{(portfolio expected return)}$$

$$TC = \sum_{i=1}^{N} c_i \cdot |w_i| \quad \text{(total transaction costs)}$$

**Interpretation:**
- When **λ = 0**: *f = −(r_p − TC)* → minimizing the negative of net return = **maximizing return**
- When **λ = 1**: *f = σ²_p* → **minimizing risk** (variance)
- When **0 < λ < 1**: balances both objectives

By sweeping λ from 0 to 1 in 21 steps (0.00, 0.05, 0.10, ..., 1.00), we trace the entire **Efficient Frontier** — the set of Pareto-optimal portfolios where no portfolio can improve return without increasing risk.

## 4. Constraints

We consider **5 constraints**, which is more comprehensive than most published work (typically 3-4):

### Constraint C1: Budget Constraint

$$\sum_{i=1}^{N} w_i = 1$$

All money must be invested. No cash left idle.

### Constraint C2: No Short-Selling

$$w_i \geq 0 \quad \forall i$$

Cannot sell stocks you do not own. Standard in practical portfolio management.

### Constraint C3: Asset Bounds (Floor and Ceiling)

$$\varepsilon \leq w_i \leq \delta_i \quad \text{for all selected assets } i$$

- **Floor (ε = 2%):** If you invest in a stock, invest at least 2%. Prevents "dust" positions that cost more in fees than they contribute.
- **Ceiling (δ_i):** No single stock can dominate the portfolio. Prevents concentration risk.

### Constraint C4: Cardinality Constraint

$$|\{i : w_i > 0\}| = K$$

Exactly *K* stocks must be selected. **This is what makes the problem NP-hard.**

Without this constraint, the Markowitz model is a smooth convex optimization problem solvable in polynomial time. With cardinality, the search space becomes combinatorial:

| Dataset | N | K | C(N,K) possible subsets |
|---------|---|---|------------------------|
| Small | 10 | 4 | 210 |
| Medium | 30 | 10 | 30,045,015 |
| Large | 100 | 15 | ~253 billion |

No exact solver can handle the large case → metaheuristics like PSO are necessary.

### Constraint C5: Sector Allocation

$$\sum_{i \in S_j} w_i \leq L_j \quad \text{for each sector } j$$

Total investment in any single sector cannot exceed its limit *L_j*. Prevents over-concentration in one industry (e.g., all tech stocks).

## 5. Model Complexity Justification

The assignment states: *"If you consider a simple model, you will lose marks."*

Our model has **5 constraints** (Budget + No-Shorting + Bounds + Cardinality + Sector) plus **Transaction Costs** in the objective function. This is more comprehensive than most published papers:

| Model | # Constraints | Transaction Costs | Sector Limits |
|-------|:------------:|:-----------------:|:-------------:|
| Cura (2009) | 3 | ❌ | ❌ |
| Chen et al. (2021) | 2 | ❌ | ❌ |
| **Our Model** | **5** | **✅** | **✅** |
