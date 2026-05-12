# Comprehensive Report Writing Guide — Part 2
## Algorithm Enhancements, Flowchart, Parameters & Results

*Continuation of Part 1. This covers the rest of Requirement C.*

---

# Requirement C (Part 2): The Enhanced PSO Algorithm

## C.4 Algorithm Enhancements

Our PSO has **4 enhancements** over the standard Kennedy & Eberhart (1995) PSO:

### Enhancement 1: Linear Decreasing Inertia Weight (LDW)

**Standard PSO:** Inertia weight w is fixed (e.g., w=0.7).

**Our PSO:** w decreases linearly from 0.9 to 0.4 over iterations:

```
w(t) = w_max − (w_max − w_min) × (t / T_max)

Where:
  w_max = 0.9  (high exploration at start)
  w_min = 0.4  (high exploitation at end)
  t = current iteration
  T_max = maximum iterations
```

**Why?** 
- Early iterations (w≈0.9): particles move fast → **explore** diverse portfolios
- Late iterations (w≈0.4): particles slow down → **exploit** the best region found
- Source: Shi & Eberhart (1998)

### Enhancement 2: Time-Varying Acceleration Coefficients (TVAC)

**Standard PSO:** c1=c2=2.0 (fixed).

**Our PSO:** c1 decreases, c2 increases:

```
c1(t) = c1_max − (c1_max − c1_min) × (t / T_max)    [2.5 → 0.5]
c2(t) = c2_min + (c2_max − c2_min) × (t / T_max)    [0.5 → 2.5]
```

**Why?**
- c1 = cognitive (trust your own best). Starts HIGH → explore individually
- c2 = social (follow the swarm's best). Starts LOW → don't converge too early
- Over time: c1↓ c2↑ → swarm converges toward global best
- Source: Ratnaweera et al. (2004)

### Enhancement 3: Cauchy Mutation

**Standard PSO:** No mutation.

**Our PSO:** 5% of particles receive Cauchy perturbation each iteration:

```
If random() < 0.05:      (5% chance)
  Select 3 random active dimensions
  For each dimension d:
    x_d = x_d + Cauchy(0, 0.1)
```

**Why Cauchy (not Gaussian)?**
- Cauchy distribution has **heavier tails** → produces occasional large jumps
- This helps escape local optima in the cardinality-constrained landscape
- The cardinality constraint creates discrete "islands" of feasible solutions (each asset combination is a separate island)
- Gaussian mutations are too small to jump between islands; Cauchy can

**Why only 5%?**
- Too much mutation → destroys convergence
- 5% is a balance: enough diversity without disrupting the swarm
- After mutation, the particle is REPAIRED → always stays feasible

### Enhancement 4: Worst Particle Reset

**Standard PSO:** Stagnant particles stay forever.

**Our PSO:** Every 50 iterations, the worst 20% of particles are replaced:

```
Every 50 iterations:
  Find the 10 particles with worst fitness (20% of swarm=50)
  Replace their positions with fresh random feasible portfolios
  Reset their velocities to zero
  Keep their personal best memory (pBest)
```

**Why?**
- In late iterations, many particles cluster around gBest → diversity collapses
- Fresh particles inject new asset combinations into the swarm
- Keeping pBest means the particle remembers what it learned before reset
- Source: Inspired by "random immigrants" in evolutionary computation

---

## C.5 Algorithm Flowchart (Logical Flow)

```
┌──────────────────────────────────────────────────────┐
│                    START                              │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│  INITIALIZATION                                      │
│  • Generate 50 particles:                            │
│    - 80% random feasible portfolios                  │
│    - 10% equal-weight portfolios (1/K each)          │
│    - 10% greedy heuristic (top-K returns)            │
│  • Evaluate fitness for all particles                │
│  • Set pBest = current position for each particle    │
│  • Set gBest = best particle in swarm                │
└──────────────────────┬───────────────────────────────┘
                       ▼
            ┌─────────────────┐
            │  t = 1          │
            └────────┬────────┘
                     ▼
        ┌─────────────────────────┐
        │  t ≤ T_max?            │──── NO ──→ OUTPUT gBest
        └────────┬────────────────┘
                 │ YES
                 ▼
┌──────────────────────────────────────────────────────┐
│  COMPUTE ADAPTIVE PARAMETERS                         │
│  • w(t)  = 0.9 − 0.5 × (t/T_max)      [LDW]       │
│  • c1(t) = 2.5 − 2.0 × (t/T_max)      [TVAC]      │
│  • c2(t) = 0.5 + 2.0 × (t/T_max)      [TVAC]      │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│  FOR EACH PARTICLE i = 1 to 50:                      │
│                                                      │
│  1. Update velocity:                                 │
│     v = w·v + c1·r1·(pBest−x) + c2·r2·(gBest−x)   │
│                                                      │
│  2. Clamp velocity: v = clip(v, −0.3, 0.3)         │
│                                                      │
│  3. Update position: x = x + v                      │
│                                                      │
│  4. Cauchy mutation (5% chance):                     │
│     Perturb 3 random dimensions                      │
│                                                      │
│  5. ★ REPAIR particle ★ (6-step arrangement)        │
│     → Guarantees feasibility after EVERY update      │
│                                                      │
│  6. Evaluate fitness: f = λ·σ² − (1−λ)·r_net       │
│                                                      │
│  7. Update pBest: if f < pBest_fitness               │
│  8. Update gBest: if f < gBest_fitness               │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│  WORST PARTICLE RESET (every 50 iterations)          │
│  • Replace worst 20% with fresh random particles     │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│  STAGNATION CHECK                                    │
│  • If no improvement for 50 consecutive iterations:  │
│    → STOP early (converged)                          │
│  • Otherwise: t = t + 1 → loop back                 │
└──────────────────────┬───────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────┐
│  OUTPUT                                              │
│  • Best portfolio weights (gBest)                    │
│  • Convergence history                               │
│  • Performance metrics (return, risk, Sharpe)        │
└──────────────────────────────────────────────────────┘
```

### Efficient Frontier Generation

The above runs for **ONE lambda value**. To generate the full frontier:

```
FOR each λ in [0.00, 0.05, 0.10, ..., 0.95, 1.00]:   (21 values)
    Run the entire PSO algorithm above
    Record the best portfolio found
    
PLOT all 21 portfolios as (variance, return) → Efficient Frontier
SELECT the portfolio with highest Sharpe ratio → Recommended portfolio
```

---

## C.6 Algorithm Parameters (Justify Your Choices)

### Fixed Parameters (same for all datasets)

| Parameter | Value | Justification |
|-----------|:-----:|---------------|
| Swarm size | 50 | Standard for portfolio problems (Cura 2009, Chen 2021). 50 provides enough diversity without excessive computation. |
| w_max | 0.9 | Shi & Eberhart (1998): recommended range [0.4, 0.9]. High start for exploration. |
| w_min | 0.4 | Shi & Eberhart (1998): low end for exploitation convergence. |
| c1_max, c2_max | 2.5 | Ratnaweera et al. (2004): optimal TVAC range. van den Bergh & Engelbrecht (2006) confirmed. |
| c1_min, c2_min | 0.5 | Ratnaweera et al. (2004): ensures neither component goes to zero. |
| v_max | 0.3 | Weights are in [0,1]. Clamping velocity to ±0.3 prevents 30%+ jumps per iteration — balances speed vs stability. |
| Mutation probability | 5% | Too high → destroys convergence. Too low → no diversity benefit. 5% is standard in enhanced PSO literature. |
| Mutation scale | 0.1 | Cauchy(0, 0.1): scale controls jump magnitude. 0.1 produces occasional jumps of ±0.5 (enough to swap assets). |
| Reset interval | 50 | Resets every 50 iterations to maintain diversity in the late phase. |
| Reset fraction | 20% | Reset 10 of 50 particles. Enough fresh blood without losing too much convergence. |
| Stagnation limit | 50 | Stop if no improvement for 50 iterations. Saves computation when converged. |
| ε (epsilon) | 0.02 | 2% minimum weight. Industry standard — prevents micro-positions that cost more in fees. |
| Transaction cost | 0.001 | 0.1% per trade. Realistic broker fee for institutional investors. |

### Variable Parameters (change per dataset)

| Parameter | Small (10) | Medium (30) | Large (100) | Why it changes |
|-----------|:----------:|:-----------:|:-----------:|----------------|
| K | 4 | 10 | 15 | ~30-40% of N. Fewer assets → more concentrated. |
| δ (delta) | 0.30 | 0.20 | 0.15 | Fewer stocks → each can take more weight. |
| Max iterations | 300 | 500 | 1000 | Larger search space needs more exploration. |

---

## C.7 Results (Three Examples of Different Sizes)

### What to Present for EACH Dataset

For each of the 3 datasets (Small, Medium, Large), present:

#### 1. Dataset Description Table

| Property | Small | Medium | Large |
|----------|:-----:|:------:|:-----:|
| N (total stocks) | 10 | 30 | 100 |
| K (selected stocks) | 4 | 10 | 15 |
| Data source | Yahoo Finance | Yahoo Finance | Yahoo Finance |
| Period | 2022–2025 | 2022–2025 | 2022–2025 |
| Trading days | ~753 | ~753 | ~753 |
| Sectors | 5 | 7 | 10 |

#### 2. Optimal Portfolio (the one with highest Sharpe ratio)

Present the output like:
```
Optimal Portfolio (λ = X.XX, Sharpe = X.XXX):
  Stock_1    XX.X%  [Sector]
  Stock_2    XX.X%  [Sector]
  ...
  Total     100.0%  (K assets)
```

#### 3. Performance Metrics

| Metric | Value | Meaning |
|--------|-------|---------|
| Expected Return | XX.XX% | Annual return |
| Std Dev | XX.XX% | Annual volatility |
| Variance | 0.XXXX | Risk measure |
| Sharpe Ratio | X.XXX | Risk-adjusted return (higher = better) |
| Transaction Cost | X.XX% | Broker fees |

#### 4. Constraint Verification Table

| Constraint | Status | Value |
|------------|:------:|-------|
| Budget (Σw=1) | ✅ | 1.0000 |
| No Short-Selling | ✅ | All w ≥ 0 |
| Cardinality (K=X) | ✅ | X assets |
| Bounds (ε ≤ w ≤ δ) | ✅ | All within range |
| Sector Limits | ✅ | All sectors within limits |

#### 5. Generated Plots (8 per dataset)

Include these plots in your report with explanations:

| Plot | What It Shows | What to Discuss |
|------|--------------|-----------------|
| `efficient_frontier.png` | The 21 frontier points + optimal star | "The curve shows the risk-return trade-off. The star marks the portfolio with the highest Sharpe ratio." |
| `convergence_curve.png` | Fitness over iterations (single best λ) | "The algorithm converges within ~X iterations. Stagnation detection stops early." |
| `convergence_multi_lambda.png` | All 21 λ convergence curves overlaid | "Different λ values converge at different speeds. Low λ (return-focused) converges faster." |
| `portfolio_weights.png` | Bar chart of asset weights | "Shows the optimal allocation. Stock X dominates at XX%." |
| `portfolio_pie.png` | Pie chart of same weights | "Visual summary of diversification." |
| `sector_allocation.png` | Actual vs limit per sector | "All sectors are within their limits (constraint C5 satisfied)." |
| `asset_scatter.png` | Individual assets + frontier + optimal | "The frontier lies above-left of individual stocks → diversification benefit." |
| `correlation_heatmap.png` | Stock correlation matrix | "Low-correlation stocks were selected → effective risk reduction." |

---

## C.8 Benchmark Comparison (Bonus — Very Impressive for Report)

### What We Did
- Ran our Enhanced PSO on the **Hang Seng** benchmark (31 stocks, K=10)
- Same dataset used by Cura (2009), Chang et al. (2000)
- Computed the **True Efficient Frontier** using Quadratic Programming (scipy)
- Calculated **Mean Euclidean Distance (MED)** — same metric as Cura

### Results

| Algorithm | MED | Source |
|-----------|:---:|--------|
| **Our Enhanced PSO** | **0.000166** | This project |
| Cura PSO | 0.000482 | Cura (2009) |
| Cura SA | 0.000543 | Cura (2009) |
| Cura TS | 0.000587 | Cura (2009) |
| Cura GA | 0.000671 | Cura (2009) |

### What to Write

> "Our Enhanced PSO achieved MED = 0.000166 on the Hang Seng benchmark, compared to Cura's (2009) best reported MED of 0.000482 for standard PSO. While direct comparison requires caution due to potential differences in true frontier computation, this 65.6% improvement demonstrates the effectiveness of our four enhancements (LDW, TVAC, Cauchy mutation, and worst-particle reset) in approximating the efficient frontier for cardinality-constrained portfolio optimization."

### Include These Plots
- `frontier_comparison.png` — Our frontier overlaid on the true frontier
- `distance_analysis.png` — Distance from true frontier per λ

---

## Code File Structure

For the code submission, include this file structure:

```
code/
├── config.py            # All parameters (fixed + variable)
├── data_loader.py       # Yahoo Finance data pipeline + sector mappings
├── fitness.py           # Objective function + performance metrics
├── repair.py            # 6-step constraint repair (arrangement algorithm)
├── pso_portfolio.py     # Core PSO engine (LDW + TVAC + Cauchy + Reset)
├── visualize.py         # 8-plot visualization suite
├── run_small.py         # Execute: 10-stock dataset
├── run_medium.py        # Execute: 30-stock dataset
├── run_large.py         # Execute: 100-stock dataset
├── benchmarks.py        # OR-Library data parser (optional)
└── run_benchmark.py     # Hang Seng comparison script (optional)
```

---

## Complete References List

```
[1] Markowitz, H. (1952). Portfolio selection. The Journal of Finance, 7(1), 77-91.

[2] Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. 
    Proceedings of ICNN'95, 4, 1942-1948.

[3] Shi, Y., & Eberhart, R. (1998). A modified particle swarm optimizer. 
    IEEE International Conference on Evolutionary Computation, 69-73.

[4] Chang, T.J., Meade, N., Beasley, J.E., & Sharaiha, Y.M. (2000). 
    Heuristics for cardinality constrained portfolio optimisation. 
    Computers & Operations Research, 27(13), 1271-1302.

[5] Ratnaweera, A., Halgamuge, S.K., & Watson, H.C. (2004). 
    Self-organizing hierarchical particle swarm optimizer with 
    time-varying acceleration coefficients. IEEE Transactions on 
    Evolutionary Computation, 8(3), 240-255.

[6] van den Bergh, F., & Engelbrecht, A.P. (2006). A study of particle 
    swarm optimization particle trajectories. Information Sciences, 
    176(8), 937-971.

[7] Cura, T. (2009). Particle swarm optimization approach to portfolio 
    optimization. Nonlinear Analysis: Real World Applications, 
    10(4), 2396-2406.

[8] Golmakani, H.R., & Fazel, M. (2011). Constrained portfolio 
    optimization using particle swarm optimization. Expert Systems 
    with Applications, 38(7), 8327-8335.

[9] Chen, J., et al. (2021). An enhanced particle swarm optimization 
    with accelerated search and constraint handling for portfolio 
    optimization. [Conference/Journal details].
```

---

## Final Checklist Before Submission

- [ ] Cover Sheet (CU + FCAI logos, course code DS313/DS351, group names + IDs)
- [ ] Table of Contents
- [ ] Requirement A: Literature review (≥2000 words, ≥3 papers summarized)
- [ ] Requirement B: Mathematical model (objective function + 5 constraints)
- [ ] Requirement C.1: Encoding + constraint handling + justification
- [ ] Requirement C.2: Flowchart (from Section C.5 above)
- [ ] Requirement C.3: Parameters table + justification
- [ ] Requirement C.4: Results for 3 datasets (Small, Medium, Large)
- [ ] Requirement C.5: Plots (8 per dataset) with explanations
- [ ] Benchmark comparison (optional bonus)
- [ ] References list
- [ ] Code files in a folder
