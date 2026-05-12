# CI Project Paper Evaluation — Portfolio Optimization with PSO

## Project Requirements Recap

| Req | Description | Key Scoring Criteria |
|-----|-------------|---------------------|
| **A** | Literature review — summarize ≥ 3 papers (≥ 2000 words) | Breadth, relevance, quality of sources |
| **B** | Mathematical model — objective function + constraints | **Complex model = more marks**; simple model = penalty |
| **C** | Python code — encoding, operators, constraint handling, flowchart, parameters, 3 examples of different sizes | Correctness, justification, experiments |

> [!IMPORTANT]
> The professor explicitly warns: *"If you consider a simple model (small number of decision variables and constraints), then you will lose marks."*

---

## Individual Paper Evaluation

### Paper 1 — Cura (2009): *PSO Approach to Portfolio Optimization*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐⭐ | Directly applies PSO to portfolio optimization |
| Mathematical Model | ⭐⭐⭐⭐ | CCMV model with cardinality + bounding constraints |
| Algorithm Detail | ⭐⭐⭐⭐⭐ | Clear "Arrangement Algorithm" (Fig. 2) for constraint repair; full PSO heuristic (Fig. 3) |
| Constraint Handling | ⭐⭐⭐⭐⭐ | Best paper for this — explicit normalization + bound repair logic |
| Experimental Rigor | ⭐⭐⭐⭐⭐ | 5 benchmark datasets (31–225 assets); compared with GA, SA, TS |
| Implementability | ⭐⭐⭐⭐⭐ | Pseudocode-level detail; directly translatable to Python |
| Publication Venue | ⭐⭐⭐⭐ | *Nonlinear Analysis: Real World Applications* (Elsevier) |

**Verdict:** 🟢 **Essential.** The single best paper for understanding *how* to implement PSO for portfolios. The arrangement algorithm is exactly the `repair_particle()` function you need.

---

### Paper 2 — Golmakani & Fazel (2011): *Constrained Portfolio Selection using PSO*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐⭐ | Directly applies PSO to constrained portfolio selection |
| Mathematical Model | ⭐⭐⭐⭐⭐ | **Richest model of all 7 papers** — 4 constraint sets: bounds, cardinality, min transaction lots, sector capitalization |
| Algorithm Detail | ⭐⭐⭐⭐⭐ | Novel CBIPSO: Binary PSO (asset selection) + Modified IPSO (weight optimization) with mutation |
| Constraint Handling | ⭐⭐⭐⭐ | Dual-vector approach (PSUBV1 + PSUBV2); penalty function |
| Experimental Rigor | ⭐⭐⭐⭐ | 3 test problems from Soleimani (2007); compared with GA |
| Implementability | ⭐⭐⭐⭐ | Detailed but more complex than Cura; needs careful translation |
| Publication Venue | ⭐⭐⭐⭐⭐ | *Expert Systems with Applications* (Elsevier, top-tier applied AI journal) |

**Verdict:** 🟢 **Essential.** The single best paper for the **mathematical model** (Req B). Adopting its 4-constraint formulation (Eqs. 5–12) guarantees maximum marks on model complexity.

---

### Paper 3 — Chen, Huang & Yeh (2021): *PSO Approach to Portfolio Construction*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐⭐ | PSO for portfolio construction; modern and practical |
| Mathematical Model | ⭐⭐⭐⭐ | Standard Markowitz + **Sortino Ratio** (downside risk, non-differentiable objective) |
| Algorithm Detail | ⭐⭐⭐⭐ | Basic PSO + PSOCM + Linear Decreasing coefficients; clean parameter discussion |
| Constraint Handling | ⭐⭐⭐⭐ | Uses Cura's arrangement algorithm; short-selling constraint |
| Experimental Rigor | ⭐⭐⭐⭐⭐ | **S&P 500** (500 stocks!); compared PSO vs SciPy-SLSQP; speed analysis |
| Implementability | ⭐⭐⭐⭐⭐ | Discusses **Python** implementation; mentions SciPy; directly relevant to your code |
| Publication Venue | ⭐⭐⭐⭐ | *Intelligent Systems in Accounting, Finance & Management* (Wiley) |

**Verdict:** 🟢 **Essential.** Best for justifying parameter choices and demonstrating why PSO beats gradient-based solvers (Sortino ratio is non-differentiable). The Python + SciPy comparison is gold for your report.

---

### Paper 4 — Kuo & Hong (2013): *Integration of GA and PSO for Investment Portfolio Optimization*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐ | Portfolio optimization, but primary focus is on DEA (fund selection), not PSO |
| Mathematical Model | ⭐⭐⭐ | Simple Sharpe ratio maximization (Eq. 9); basic weight constraints |
| Algorithm Detail | ⭐⭐⭐ | Hybrid GA-PSO, but the GA component dominates; PSO is secondary |
| Constraint Handling | ⭐⭐ | Just weight normalization — no advanced constraint handling |
| Experimental Rigor | ⭐⭐⭐ | Taiwanese equity funds; limited stock universe |
| Implementability | ⭐⭐ | Heavy DEA dependency; distracts from your assigned PSO topic |
| Publication Venue | ⭐⭐⭐ | *Applied Mathematics & Information Sciences* |

**Verdict:** 🔴 **Exclude.** The DEA (Data Envelopment Analysis) focus is a distraction. Your project is about PSO, not fund selection via DEA. Including this paper would dilute your report and confuse the reader.

---

### Paper 5 — Kamali (2014): *Portfolio Optimization using PSO and GA*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐ | Directly PSO + portfolio |
| Mathematical Model | ⭐⭐ | **Very basic Markowitz** — only the standard model with no additional constraints |
| Algorithm Detail | ⭐⭐ | Textbook PSO with no novelty; GA comparison is shallow |
| Constraint Handling | ⭐ | Not discussed in any meaningful way |
| Experimental Rigor | ⭐⭐ | Only 9 and 50 stocks; suspicious results (best variance = 0.00E+00 multiple times) |
| Implementability | ⭐⭐ | Too simplistic to be useful; no pseudocode or repair mechanisms |
| Publication Venue | ⭐⭐ | *J. Math. Computer Sci.* (low-impact journal) |

**Verdict:** 🔴 **Exclude.** Too basic. Using this paper's model would trigger the professor's penalty for a "simple model." The experimental results are also questionable. It adds no value beyond what Cura (2009) already covers.

---

### Paper 6 — Erwin & Engelbrecht (2020): *Improved Set-based PSO for Portfolio Optimization*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐⭐ | Directly PSO + portfolio; novel set-based approach |
| Mathematical Model | ⭐⭐⭐ | Standard mean-variance with λ trade-off; no extra constraints |
| Algorithm Detail | ⭐⭐⭐⭐⭐ | Innovative **bi-stage** approach: set-based PSO selects assets → standard PSO optimizes weights; 5 design improvements |
| Constraint Handling | ⭐⭐⭐⭐ | Normalization for budget constraint; zero-weight asset removal |
| Experimental Rigor | ⭐⭐⭐⭐⭐ | 5 benchmarks (31–255 assets); GD, IGD, HV metrics; statistical tests |
| Implementability | ⭐⭐⭐ | Complex set-theoretic operators; harder to implement in Python |
| Publication Venue | ⭐⭐⭐⭐ | IEEE conference paper |

**Verdict:** 🟡 **Good for literature review (if summarizing 5 papers).** Introduces a unique perspective (discrete asset selection as a set problem). Great to discuss how PSO handles the "which stocks to pick" sub-problem, but the set-based operators are complex and hard to implement.

---

### Paper 7 — Liang & Qu (2013): *Large-Scale Portfolio Optimization Using Multi-objective DMS-PSO*

| Criterion | Score | Notes |
|-----------|-------|-------|
| Relevance to Topic | ⭐⭐⭐⭐⭐ | Directly PSO + portfolio; addresses scalability |
| Mathematical Model | ⭐⭐⭐ | Standard bi-objective Markowitz (min risk, max return); no extra constraints |
| Algorithm Detail | ⭐⭐⭐⭐⭐ | Multi-objective Dynamic Multi-Swarm PSO with external archive, regrouping, Pci self-learning |
| Constraint Handling | ⭐⭐⭐ | Basic weight normalization |
| Experimental Rigor | ⭐⭐⭐⭐⭐ | **500 stocks** (Chinese market); compared with NSGA-II, MOPSO, MODE |
| Implementability | ⭐⭐⭐ | Complex multi-swarm architecture; difficult to code from scratch |
| Publication Venue | ⭐⭐⭐⭐ | *IEEE Symposium on Swarm Intelligence* |

**Verdict:** 🟡 **Good for literature review (if summarizing 5 papers).** Shows why multi-swarm PSO matters for large portfolios (500+ stocks). Excellent to mention in your lit review to show awareness of scalability, but the algorithm is too complex to implement for your project.

---

## Recommendation Summary

### 🏆 Best 3 Papers (for Requirement A — Literature Review)

These are the same 3 you already chose in `Literature Review 3/`. **Your selection is optimal.**

| Rank | Paper | Primary Role in Your Report |
|------|-------|-----------------------------|
| **1** | **Golmakani & Fazel (2011)** | Provides the **complex mathematical model** (4 constraints) |
| **2** | **Cura (2009)** | Provides the **algorithm logic & constraint repair** mechanism |
| **3** | **Chen et al. (2021)** | Provides **Python relevance**, Sortino ratio, parameter justification, speed analysis |

> [!TIP]
> These 3 papers are perfectly complementary — each one fills a gap the others leave:
> - **Golmakani** → Heavy math (model)
> - **Cura** → Heavy algorithm (implementation flow)
> - **Chen** → Modern + practical (Python, performance)

---

### 🏆 Best 5 Papers (for a more comprehensive literature review)

Add these 2 to the top 3:

| Rank | Paper | What It Adds |
|------|-------|--------------|
| **4** | **Erwin & Engelbrecht (2020)** | Unique perspective: set-based PSO for discrete asset selection; discusses convergence improvements |
| **5** | **Liang & Qu (2013)** | Scalability: multi-objective PSO for 500 stocks; shows limitations of single-swarm PSO |

> [!NOTE]
> **Excluded papers:**
> - **Kamali (2014)** — Too basic; adds nothing new; suspicious experimental results
> - **Kuo & Hong (2013)** — Too focused on DEA and GA; distracts from your PSO topic

---

### 🎯 Best Paper per Requirement

| Requirement | Best Paper | Why |
|-------------|-----------|-----|
| **A — Literature Review** | All 3 (or 5) together | Each covers a different angle |
| **B — Mathematical Model** | **Golmakani & Fazel (2011)** | Copy Eqs. 5–12: objective function + 4 constraint sets (bounds, cardinality, min lots, sector cap). This is the richest model and directly prevents the "simple model" penalty. |
| **C — Code Implementation** | **Cura (2009)** + **Chen et al. (2021)** | **Cura** for the `repair_particle()` constraint handling logic (the "Arrangement Algorithm" in Fig. 2). **Chen** for parameter choices (c₁=1.49618, c₂=1.49618, w=0.7298), PSO vs SciPy benchmarking, and Sortino ratio as alternative objective. |

---

## What to Use in Your Python Code

Based on the papers, here is the recommended mapping for your implementation:

| Code Component | Source Paper | Details |
|----------------|-------------|---------|
| **Encoding** | Cura (2009) | Each particle = vector of N weights (one per stock). Dimension = number of available assets. |
| **Objective Function** | Golmakani (2011) + Chen (2021) | Primary: Minimize portfolio variance for target return (Golmakani Eq. 5). Alternative: Maximize Sharpe or Sortino ratio (Chen Eqs. 13, 16). |
| **Constraints** | Golmakani (2011) | 4 constraints: (1) Budget: Σwᵢ = 1, (2) Bounds: BLow ≤ xᵢcᵢ ≤ BUp, (3) Cardinality: Σzᵢ = M, (4) Sector capitalization |
| **Constraint Repair** | Cura (2009), Sec. 3.3 | Normalize weights → fix bound violations → adjust cardinality using c-value heuristic |
| **Velocity Update** | Chen (2021) | Standard PSO with inertia weight: v = w·v + c₁r₁(pbest-x) + c₂r₂(gbest-x) |
| **Parameters** | Chen (2021) | w=0.7298, c₁=c₂=1.49618 (from van den Bergh & Engelbrecht, 2006) |
| **Datasets** | Use `yfinance` | 3 sizes: ~10 stocks, ~30 stocks, ~100 stocks (from real market data) |
| **Flowchart** | Cura (2009), Fig. 3 | Init Swarm → Evaluate Fitness → Update pBest/gBest → Update Velocity → Update Position → **Repair Constraints** → Loop |

---

## Evaluation of Your Current Selection

> [!TIP]
> **Your chosen 3 papers (in `Literature Review 3/`) are the best possible combination.** They perfectly cover all three project requirements without any overlap or gaps. No changes needed.

If you decide to expand to 5 papers, add Erwin & Engelbrecht (2020) and Liang & Qu (2013) — they are already in your `Literature Review 5/` folder, which also confirms this is the right call.
