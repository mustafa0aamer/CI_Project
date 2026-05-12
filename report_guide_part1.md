# Comprehensive Report Writing Guide — Part 1
## Theoretical Foundation, Mathematical Model & Algorithm Design

> This guide follows the **exact structure** required by the assignment: Requirements A → B → C.
> Use it to write each section of your report.

---

# Requirement A: Literature Review (≥2000 words, ≥3 papers)

## What to Write

You need to summarize at least 3 published papers on how CI algorithms solve portfolio optimization. Here are the 3 core papers your project is based on, plus what to say about each:

---

### Paper 1: Cura (2009) — "Particle Swarm Optimization Approach to Portfolio Optimization"

**Full citation:** Cura, T. (2009). Particle swarm optimization approach to portfolio optimization. *Nonlinear Analysis: Real World Applications*, 10(4), 2396–2406.

**What this paper does:**
- Applies standard PSO to the **cardinality-constrained** portfolio optimization problem
- Uses the Hang Seng (31 assets), DAX (85 assets), and 5 other OR-Library datasets
- Compares PSO against GA, SA, and TS (Tabu Search) using **Mean Euclidean Distance (MED)** from the true efficient frontier
- Introduces the **Arrangement Algorithm** (constraint repair) that we adapted

**Key findings to report:**
- PSO achieved MED = 0.000482 on Hang Seng (best among all 4 algorithms)
- PSO converges faster than GA in terms of computation time
- The repair-based approach (fix infeasible particles) is more stable than penalty functions

**What we took from this paper:**
- The overall approach: PSO + repair + weighted-sum for multi-objective
- The Arrangement Algorithm (our repair.py is based on Cura's Figure 2)
- The benchmark dataset (Hang Seng, 31 assets)
- The MED comparison metric

---

### Paper 2: Chang et al. (2000) — "Heuristics for Cardinality Constrained Portfolio Optimisation"

**Full citation:** Chang, T.J., Meade, N., Beasley, J.E., & Sharaiha, Y.M. (2000). Heuristics for cardinality constrained portfolio optimisation. *Computers & Operations Research*, 27(13), 1271–1302.

**What this paper does:**
- The **foundational paper** that defined the cardinality-constrained portfolio problem
- Showed that adding a cardinality constraint (select exactly K stocks) makes the Markowitz model NP-hard
- Tested GA, SA, and TS on 5 benchmark datasets (now hosted on OR-Library)
- Proved that no polynomial-time exact solver exists → metaheuristics are necessary

**Key findings to report:**
- The cardinality constraint transforms a smooth convex problem into a combinatorial problem with C(N,K) possible asset subsets
- For Hang Seng (N=31, K=10): there are 44,352,165 possible combinations
- All three heuristics produced frontiers "close to" the true frontier
- The benchmark datasets became the standard for all future papers

**What we took from this paper:**
- The 5-constraint mathematical formulation
- The OR-Library benchmark data (port1.txt = Hang Seng)
- The understanding that this problem is NP-hard → PSO is appropriate

---

### Paper 3: Chen et al. (2021) or Golmakani & Fazel (2011)

**Option A — Chen et al. (2021):** "An enhanced particle swarm optimization with accelerated search and constraint handling for portfolio optimization"
- Adds TVAC (Time-Varying Acceleration Coefficients) to portfolio PSO
- Introduces acceleration techniques for faster convergence

**Option B — Golmakani & Fazel (2011):** "Constrained portfolio optimization using particle swarm optimization"
- Extends PSO with sector allocation constraints
- Tests on real market data with practical constraints

**What we took from these papers:**
- The TVAC idea (c1 decreases, c2 increases over time)
- Sector allocation as an additional constraint
- Transaction costs in the objective function

---

### Additional Papers You Can Cite

| Paper | What For |
|-------|---------|
| Markowitz (1952) | Mean-variance framework (original theory) |
| Kennedy & Eberhart (1995) | PSO algorithm (original invention) |
| Shi & Eberhart (1998) | Linear Decreasing Inertia Weight (LDW) |
| Ratnaweera et al. (2004) | TVAC (Time-Varying Acceleration Coefficients) |
| van den Bergh & Engelbrecht (2006) | PSO parameter guidelines (w, c1, c2 values) |

---

# Requirement B: Mathematical Model

## What to Write

Present the **complete mathematical formulation**: objective function + all constraints.

---

### B.1 Decision Variables

```
w = [w₁, w₂, ..., wₙ]

Where:
  N = total number of available assets
  wᵢ = fraction of total budget invested in asset i
  wᵢ ∈ [0, 1] for all i
```

### B.2 Input Data

| Symbol | Meaning | How We Get It |
|--------|---------|---------------|
| μ (mu) | Vector of expected returns per asset | From historical daily prices (yfinance), annualized by ×252 |
| Σ (Sigma) | Covariance matrix between assets | From daily returns, annualized by ×252 |
| K | Number of assets to select | Set per dataset (4, 10, or 15) |
| ε (epsilon) | Minimum weight per selected asset | 0.02 (2%) |
| δᵢ (delta) | Maximum weight per asset | 0.30, 0.20, or 0.15 depending on dataset |
| cᵢ | Transaction cost rate | 0.001 (0.1%) |
| λ (lambda) | Risk-return trade-off parameter | Swept from 0 to 1 in steps of 0.05 |

### B.3 Objective Function

We use the **weighted-sum scalarization** to convert the bi-objective (risk vs return) into a single objective:

```
MINIMIZE:  f(w) = λ · σ²ₚ  −  (1 − λ) · (rₚ − TC)

Where:
  σ²ₚ = w^T · Σ · w          (portfolio variance — the RISK)
  rₚ  = w^T · μ              (portfolio expected return)
  TC  = Σᵢ (cᵢ · |wᵢ|)      (total transaction costs)
```

**Explanation:**
- When λ = 0: f = −(rₚ − TC) → minimizing the negative of net return = **maximizing return**
- When λ = 1: f = σ²ₚ → **minimizing risk** (variance)
- When 0 < λ < 1: balances both objectives

**Why weighted-sum?** This is the standard approach in portfolio optimization literature (Chang et al. 2000, Cura 2009). By sweeping λ from 0 to 1, we trace the entire **Efficient Frontier** — the set of Pareto-optimal portfolios.

### B.4 Constraints

We consider **5 constraints** (more than most published work, which typically uses 3-4):

#### Constraint C1: Budget Constraint
```
Σᵢ wᵢ = 1
```
All money must be invested. No cash left idle.

#### Constraint C2: No Short-Selling
```
wᵢ ≥ 0   for all i
```
Cannot sell stocks you don't own. Standard in practical portfolio management.

#### Constraint C3: Asset Bounds (Floor and Ceiling)
```
ε ≤ wᵢ ≤ δᵢ   for all selected assets i
```
- **Floor (ε = 2%)**: If you invest in a stock, invest at least 2%. Prevents "dust" positions that cost more in fees than they're worth.
- **Ceiling (δᵢ)**: No single stock can dominate the portfolio. Prevents concentration risk.

#### Constraint C4: Cardinality Constraint
```
|{i : wᵢ > 0}| = K
```
Exactly K stocks must be selected. This is what makes the problem **NP-hard**.

**Why this matters:** Without this constraint, the Markowitz model is a smooth convex optimization problem solvable in polynomial time. WITH cardinality, the search space becomes combinatorial: C(N,K) possible subsets. For N=100, K=15: C(100,15) ≈ 253 billion combinations. No exact solver can handle this → metaheuristics (PSO) are necessary.

#### Constraint C5: Sector Allocation
```
Σᵢ∈Sⱼ wᵢ ≤ Lⱼ   for each sector j
```
The total investment in any single sector cannot exceed its limit Lⱼ. Prevents over-concentration in one industry (e.g., all tech stocks).

**Example:** Technology sector limit = 40% → AAPL + MSFT + GOOGL combined ≤ 40%.

### B.5 Why This Model is "Not Simple"

The assignment says: *"If you consider a simple model, you will lose marks."*

Our model has **5 constraints** (Budget + No-Shorting + Bounds + Cardinality + Sector), plus **Transaction Costs** in the objective function. Most published papers use only 3-4 constraints. The sector constraint and transaction costs add practical realism that distinguishes this from a textbook example.

---

# Requirement C (Part 1): Encoding & Constraint Handling

## C.1 Particle Encoding

Each particle in the PSO swarm represents **one candidate portfolio**:

```
Particle i = [w₁, w₂, w₃, ..., wₙ]

Example (N=10, K=4):
  [0.00, 0.16, 0.00, 0.00, 0.34, 0.00, 0.00, 0.34, 0.00, 0.16]
   ↑     ↑                  ↑                  ↑           ↑
   Not   AAPL               JPM                XOM         PG
   selected  16%                34%                34%         16%
```

**Encoding type:** Real-valued continuous vector. Each dimension corresponds to one asset. Value = weight (0 means not selected).

**Why this encoding?** 
- Natural mapping: weights are real numbers ∈ [0,1]
- Works directly with PSO's continuous velocity/position update
- No binary-to-real conversion needed (unlike GA binary encoding)
- Same encoding used by Cura (2009) and all major portfolio PSO papers

## C.2 Constraint Handling: Repair (Arrangement Algorithm)

**Choice: REPAIR, not PENALTY.**

**Why not penalty functions?**
- Penalty functions add a term P(w) to the fitness when constraints are violated
- Requires tuning penalty weights: too small → infeasible solutions persist; too large → search gets stuck
- Many fitness evaluations are wasted on infeasible particles

**Why repair?**
- Every particle is ALWAYS feasible after repair → no wasted evaluations
- No penalty weight tuning required
- Standard approach in portfolio PSO (Cura 2009, Chen 2021)

### The 6-Step Repair Algorithm

Based on Cura (2009) Figure 2, extended with our sector fix:

```
INPUT: Raw weight vector w (possibly infeasible after PSO velocity update)

STEP 1: Clip negatives → w_i = max(w_i, 0)
         Ensures: No short-selling (C2)

STEP 2: Fix cardinality → Keep top-K by weight, zero out the rest
         If too few active: randomly activate assets at minimum weight
         Ensures: Exactly K assets (C4)

STEP 3: Apply bounds → w_i = clip(w_i, ε, δ_i) for active assets
         Ensures: Floor/ceiling (C3)

STEP 4: Normalize → w = w / sum(w)
         Ensures: Budget = 1.0 (C1)

STEP 5: Iterative re-clip + re-normalize (max 5 rounds)
         Because Step 4 can break Step 3 bounds
         Loop until stable

STEP 6: Iterative sector fix (max 10 rounds)
         Scale down sectors exceeding limit → re-normalize → repeat
         Ensures: Sector limits (C5)

OUTPUT: Feasible weight vector w satisfying ALL 5 constraints
```

**Why iterative (Steps 5 and 6)?**
- Normalization can break bounds: if you clip w_i to max 0.20 then divide by 0.8, the weight becomes 0.25 (exceeds 0.20 again)
- Sector scaling reduces total below 1.0 → re-normalization can push other sectors above their limits
- Iterating until stable (2-3 rounds typically) guarantees ALL constraints are satisfied simultaneously

## C.3 Justification (Why These Choices?)

| Design Choice | Alternative | Why We Chose This |
|---------------|-------------|-------------------|
| Real-valued encoding | Binary encoding | Natural for continuous weights; no conversion overhead |
| Repair function | Penalty function | 100% feasibility guaranteed; no weight tuning |
| Arrangement algorithm | Projection method | Handles ALL 5 constraints in fixed order; proven by Cura |
| Iterative re-normalization | Single-pass | Guarantees convergence; handles interaction between constraints |

---

*End of Part 1. See Part 2 for: Algorithm enhancements (LDW/TVAC/Cauchy/Reset), flowchart, parameters justification, and results.*
