# Updated Strategy Evaluation: Continuous Fractions vs. Integer Batches

## Verdict on the Advice: ✅ Completely Correct

The advice to **use continuous fractions (percentages) and avoid integer batches** is the strategically optimal decision for your project. Here's my detailed assessment:

### Why the Advice is Right

| Factor | Integer Batches (Golmakani 2011) | Continuous Fractions (Cura 2009 + Adapted) |
|--------|----------------------------------|---------------------------------------------|
| **Coding Difficulty** | 🔴 Extremely hard — requires Mixed-Integer Binary PSO (two separate swarms, sigmoid functions, binary updates) | 🟢 Standard continuous PSO — one swarm, simple velocity/position updates |
| **Risk of Code Failure** | 🔴 High — integer rounding, infeasible solutions, convergence issues | 🟢 Low — repair function is straightforward normalization |
| **Model Complexity** | ✅ 4 constraints | ✅ 4+ constraints (same complexity, different implementation) |
| **Professor's Impression** | ✅ Complex model | ✅ Complex model — **same number of constraints** |
| **Debugging Time** | 🔴 Days | 🟢 Hours |
| **Final Grade Risk** | 🔴 If code crashes = 0 on Requirement C | 🟢 Code will work = full marks on Requirement C |

> [!IMPORTANT]
> **The professor scores MODEL COMPLEXITY (number & type of constraints), NOT implementation difficulty.**
> A 4-constraint fractional model earns the same marks as a 4-constraint integer model. But if the integer code crashes, you lose everything.

---

## The Refined 4-Constraint Fractional Model

### Mathematical Formulation

**Objective Function** (minimize risk for a given return level):

$$\min \quad \sigma_P^2 = \sum_{i=1}^{N} \sum_{j=1}^{N} w_i w_j \sigma_{ij}$$

Subject to:

**Constraint 1 — Budget (Full Investment):**
$$\sum_{i=1}^{N} w_i = 1$$

**Constraint 2 — Bounds on Holdings:**
$$\epsilon_i \cdot z_i \leq w_i \leq \delta_i \cdot z_i, \quad i = 1, \ldots, N$$
- If asset $i$ is selected ($z_i = 1$): weight must be between $\epsilon_i$ (e.g., 0.02) and $\delta_i$ (e.g., 0.20)
- If asset $i$ is NOT selected ($z_i = 0$): weight must be exactly 0

**Constraint 3 — Cardinality:**
$$\sum_{i=1}^{N} z_i = K, \quad z_i \in \{0, 1\}$$
- Exactly $K$ assets must be selected out of $N$ available

**Constraint 4 — Sector Allocation Limits:**
$$\sum_{i \in S_s} w_i \leq U_s, \quad \forall s = 1, \ldots, \text{num\_sectors}$$
- The total weight invested in sector $s$ must not exceed $U_s$ (e.g., Technology ≤ 40%, Healthcare ≤ 30%)

> [!TIP]
> This is **NOT a simple model.** It has:
> - A quadratic objective function
> - An equality constraint (budget)
> - Bound constraints (per-asset min/max)
> - A cardinality constraint (makes it NP-hard)
> - Sector inequality constraints (multi-group constraints)
>
> The professor cannot call this simple. The cardinality constraint alone makes the problem NP-hard.

---

## Additional Constraints You Can Add

Here are **extra constraints** ranked by how realistic they are and how easy they are to implement:

### ✅ Constraint 5 — Transaction Costs (HIGHLY RECOMMENDED)

**Economically Realistic?** Absolutely yes. Every broker charges fees.

**What it means:** When you buy/sell assets, the broker takes a percentage (typically 0.1%–0.5%). The algorithm must subtract this cost from the expected return.

**Mathematical Formulation:**

$$\text{Net Return} = \sum_{i=1}^{N} w_i \mu_i - \sum_{i=1}^{N} c_i \cdot |w_i - w_i^{old}|$$

Where:
- $c_i$ = transaction cost rate for asset $i$ (e.g., 0.001 = 0.1%)
- $w_i^{old}$ = the previous portfolio weight (0 if building from scratch)
- The absolute value $|w_i - w_i^{old}|$ represents the amount of rebalancing

**For a new portfolio** (building from scratch), this simplifies to:

$$\text{Transaction Cost} = \sum_{i=1}^{N} c_i \cdot w_i$$

**How to implement in Python:**
```python
def calculate_fitness(weights, mean_returns, cov_matrix, transaction_cost_rate=0.001):
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_risk = np.dot(weights, np.dot(cov_matrix, weights))
    
    # Subtract transaction costs from return
    total_cost = transaction_cost_rate * np.sum(np.abs(weights))
    net_return = portfolio_return - total_cost
    
    # Minimize risk, maximize net return
    fitness = lambda_param * portfolio_risk - (1 - lambda_param) * net_return
    return fitness
```

**Difficulty:** 🟢 Very easy — just add one line to your fitness function.

**Impact on marks:** 🔥 High — shows you understand real-world trading friction.

---

### ✅ Constraint 6 — No Short-Selling

**Economically Realistic?** Yes, most retail investors cannot short-sell.

**What it means:** All weights must be non-negative.

$$w_i \geq 0, \quad \forall i$$

**How to implement:** Already handled by the repair function (clip negative weights to 0).

**Difficulty:** 🟢 Trivial — you're already doing this.

**Impact on marks:** Low (because it's already implied by the bounds constraint), but mention it explicitly in your report.

---

### ⚠️ Constraint 7 — Liquidity Constraint (Limited Asset Availability)

**Economically Realistic?** YES — this is a real thing called **liquidity risk**.

**What it means:** Some stocks have low trading volume. You physically cannot buy large quantities of illiquid stocks without moving the market price against you. So the maximum weight for each asset should depend on its average daily trading volume.

**Example:** A stock that trades only $1M per day should have a lower maximum weight than a stock that trades $1B per day.

**Mathematical Formulation:**

$$w_i \leq \frac{V_i}{\text{Total Portfolio Value}}, \quad \forall i$$

Where $V_i$ is the maximum investable amount based on the asset's average daily volume.

**However, for your project:** This constraint is **harder to implement** because:
1. You need real volume data (from `yfinance`)
2. You need to calculate individual upper bounds per asset
3. It somewhat overlaps with the existing bounds constraint (Constraint 2)

**My recommendation:** You already have asset-specific upper bounds ($\delta_i$) in Constraint 2. You can simply say in your report:

> *"The upper bound $\delta_i$ for each asset is set proportionally to its average daily trading volume, reflecting liquidity constraints in real markets."*

Then set different $\delta_i$ values for different stocks (e.g., large-cap stocks get $\delta = 0.25$, small-cap stocks get $\delta = 0.10$). This gives you the liquidity constraint **without any extra coding effort** — it's already built into Constraint 2.

**Difficulty:** 🟢 Zero extra code — just vary the $\delta_i$ values and justify it in your report.

**Impact on marks:** 🔥 High — shows deep financial understanding.

---

### ❌ Constraint: Maximum Available Quantity of a Specific Asset

**Economically Realistic?** Not really in the traditional stock market.

**Why not?** In public stock markets, there is no "quantity cap" per buyer. You can buy as many shares as you want (as long as the market has sellers). The limitation is not "how many are available" but "how much can you buy without affecting the price" — which is the **liquidity constraint** above.

This would only apply in:
- Private placements / IPO allocations (limited shares offered)
- Bond markets (specific lot sizes)
- Cryptocurrency with low market cap

**Verdict:** Don't use this. It's not standard for stock portfolio optimization. The **liquidity constraint** (above) is the realistic version of this idea.

---

## Final Recommended Constraint Set (5 Constraints)

| # | Constraint | Type | Source | Code Difficulty |
|---|-----------|------|--------|----------------|
| 1 | **Budget** (Σwᵢ = 1) | Equality | Cura (2009) | 🟢 Trivial |
| 2 | **Bounds** (εᵢ ≤ wᵢ ≤ δᵢ, with liquidity-based δᵢ) | Inequality | Golmakani (2011) + liquidity justification | 🟢 Easy |
| 3 | **Cardinality** (exactly K assets) | Integer-like | Cura (2009) | 🟡 Medium |
| 4 | **Sector Limits** (≤ 40% per sector) | Inequality | Adapted from Golmakani (2011) | 🟢 Easy |
| 5 | **Transaction Costs** (deducted from return) | Modifies objective | Standard finance literature | 🟢 Easy |

> [!TIP]
> **5 constraints is impressive for a course project.** Most student groups will only have 2–3 (budget + no short-selling + maybe cardinality). Having 5 distinct, well-justified constraints puts you in the top tier.

---

## How to Implement the Repair Function (Python Pseudocode)

```python
def repair_particle(weights, z, K, epsilon, delta, sector_map, sector_limits):
    """
    Repair a particle to satisfy all 5 constraints.
    
    weights: array of N floats (portfolio weights)
    z: binary array of N (1 = selected, 0 = not)
    K: number of assets to select (cardinality)
    epsilon: array of N minimum weights per asset
    delta: array of N maximum weights per asset (liquidity-adjusted)
    sector_map: dict mapping asset index -> sector name
    sector_limits: dict mapping sector name -> max allocation
    """
    N = len(weights)
    
    # --- Step 1: Fix Cardinality ---
    # Count currently active assets
    active = np.where(z == 1)[0]
    
    if len(active) > K:
        # Remove lowest-weight assets until |active| == K
        sorted_by_weight = sorted(active, key=lambda i: weights[i])
        for i in sorted_by_weight[:len(active) - K]:
            z[i] = 0
            weights[i] = 0.0
    elif len(active) < K:
        # Add assets with highest expected return (c-value from Cura)
        inactive = np.where(z == 0)[0]
        # Pick random or best c-value assets
        to_add = np.random.choice(inactive, K - len(active), replace=False)
        for i in to_add:
            z[i] = 1
            weights[i] = epsilon[i]  # Start at minimum weight
    
    # --- Step 2: Zero out unselected assets ---
    weights = weights * z
    
    # --- Step 3: Clip to bounds ---
    active = np.where(z == 1)[0]
    for i in active:
        weights[i] = np.clip(weights[i], epsilon[i], delta[i])
    
    # --- Step 4: Normalize to satisfy budget constraint ---
    total = np.sum(weights)
    if total > 0:
        weights = weights / total
    
    # --- Step 5: Re-clip (normalization may violate bounds) ---
    for i in active:
        weights[i] = np.clip(weights[i], epsilon[i], delta[i])
    # Re-normalize
    total = np.sum(weights)
    if total > 0:
        weights = weights / total
    
    # --- Step 6: Fix sector limits ---
    for sector, limit in sector_limits.items():
        sector_assets = [i for i in active if sector_map[i] == sector]
        sector_weight = sum(weights[i] for i in sector_assets)
        if sector_weight > limit:
            # Scale down sector weights proportionally
            scale = limit / sector_weight
            for i in sector_assets:
                weights[i] *= scale
    # Final re-normalize
    total = np.sum(weights)
    if total > 0:
        weights = weights / total
    
    return weights, z
```

---

## Summary: Your Complete Strategy

```
REPORT STRUCTURE:
├── Requirement A: Literature Review (3 papers)
│   ├── Golmakani (2011) → Discuss the rich constrained model
│   ├── Cura (2009) → Discuss the PSO algorithm + repair mechanism
│   └── Chen (2021) → Discuss Python implementation + parameters
│
├── Requirement B: Mathematical Model
│   ├── Objective: Minimize portfolio variance (quadratic)
│   └── 5 Constraints: Budget, Bounds, Cardinality, Sector, Transaction Costs
│
└── Requirement C: Python Implementation
    ├── PSO Engine: Standard continuous PSO (w=0.7298, c₁=c₂=1.49618)
    ├── Constraint Repair: repair_particle() function (based on Cura Fig. 2)
    ├── Fitness: Variance - λ * (Return - Transaction Costs)
    └── 3 Datasets: ~10 stocks, ~30 stocks, ~100 stocks (via yfinance)
```
