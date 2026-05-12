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
| 4 | Liang & Qu — *Large-Scale Portfolio Optimization* | 2013 | Optional (5-paper review) |
| 5 | Kamali — *Portfolio Optimization using PSO and GA* | 2014 | ❌ Excluded (too basic) |
| 6 | Erwin & Engelbrecht — *Improved Set-based PSO* | 2020 | Optional (5-paper review) |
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

where $N$ is the number of assets, $x_i$ is the weight (proportion) of asset $i$, $\sigma_{ij}$ is the covariance between assets $i$ and $j$, $\mu_i$ is the expected return of asset $i$, and $R^*$ is a target return level.

Cura introduced a risk-aversion parameter $\lambda \in [0,1]$ to combine both objectives into a single fitness function:

$$\min f = \lambda \left[\sum_{i=1}^{N} \sum_{j=1}^{N} z_i x_i z_j x_j \sigma_{ij}\right] - (1-\lambda) \left[\sum_{i=1}^{N} z_i x_i \mu_i\right]$$

The model extends the standard Markowitz formulation by adding a **cardinality constraint** (CCMV model) through binary decision variables $z_i \in \{0,1\}$:

$$\sum_{i=1}^{N} z_i = K, \quad \varepsilon_i z_i \leq x_i \leq \delta_i z_i, \quad z_i \in \{0,1\}$$

where $K$ is the fixed number of assets to include in the portfolio, and $\varepsilon_i$, $\delta_i$ are lower and upper bounds on the weight of each selected asset. This makes the problem a **mixed quadratic and integer programming problem**, for which no efficient exact algorithm exists — which justifies the use of a heuristic like PSO.

### 2.3 PSO Algorithm and Constraint Repair

Each particle in the swarm represents a candidate portfolio with two types of variables per asset: a continuous weight $x_{pi}$ and a binary selection variable $z_{pi}$. The particle has $2N$ dimensions in total. The velocity update for each dimension follows the standard PSO rule, and position is updated accordingly.

The most important contribution of Cura (2009) for our project is the **Arrangement Algorithm** — a constraint repair procedure that guarantees feasibility after every position update. The core idea is:

1. **Cardinality repair:** If a particle selects too few assets ($K^*_p < K$), add assets either randomly or by selecting the one with the highest **c-value**. If too many ($K^*_p > K$), remove the one with the lowest c-value. The c-value for asset $i$ is:

$$c_i = \frac{\theta_i + \Omega}{\rho_i + \Psi}$$

where $\theta_i = 1 + (1-\lambda)\mu_i$ and $\rho_i = 1 + \lambda \frac{\sum_j \sigma_{ij}}{N}$ capture the asset's return attractiveness and risk contribution respectively, and $\Omega$, $\Psi$ are offsets to ensure non-negative values.

2. **Budget normalization:** After fixing cardinality, rescale all selected weights so they sum to 1: $x_{pi} \leftarrow x_{pi} / \chi$, where $\chi = \sum_{i \in Q} x_{pi}$.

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

where the actual weight $w_i$ is not simply $x_i$ but is computed from integer decision variables that account for minimum transaction lots:

$$w_i = \frac{x_i c_i z_i}{\sum_{j=1}^{N} x_j c_j z_j}$$

Here, $c_i$ is the **minimum transaction lot** for asset $i$ (the minimum number of units that can be purchased), $x_i$ is the number of lots purchased (a positive integer), and $z_i \in \{0,1\}$ is the binary selection variable. This formulation ensures that portfolio weights are always multiples of the minimum lot size, which is a real-world requirement not captured by simpler models.

The full set of constraints is:

**Return constraint:**
$$\sum_{i=1}^{N} x_i c_i z_i R_i \geq BR$$

**Budget constraint:**
$$\sum_{i=1}^{N} x_i c_i z_i \leq B$$

**Holdings bounds:**
$$0 \leq BLow_i \leq x_i c_i \leq BUp_i \leq B, \quad \forall i$$

**Cardinality constraint:**
$$\sum_{i=1}^{N} z_i = M \leq N, \quad z_i \in \{0,1\}$$

**Sector capitalization constraint:**
$$\sum_{i \in s} W_{is} \geq \sum_{i \in s'} W_{is'}, \quad \forall y_s, y_{s'} \neq 0, \; s < s'$$

The sector capitalization constraint is the most unique feature of this model. It requires that if two sectors $s$ and $s'$ are both represented in the portfolio, and sector $s$ has higher market capitalization than sector $s'$, then the total proportion invested in sector $s$ must be greater than in sector $s'$. This reflects a rational investor's preference to weight higher-capitalization (lower-risk) sectors more heavily. The binary indicator $y_s = 1$ if sector $s$ has at least one selected asset, and 0 otherwise.

This four-constraint formulation makes the model a **quadratic mixed-integer programming problem** of considerable complexity, especially for large N.

### 3.3 The CBIPSO Algorithm

The proposed CBIPSO algorithm combines two PSO variants: **Binary PSO** (Kennedy & Eberhart, 1997) for the selection sub-vector ($z_i$ variables), and a modified version of **Improved PSO (IPSO)** (Zheng et al., 2007) for the integer investment sub-vector ($x_i$ variables). Each particle has a position vector of length $2N$, split into:

- **PSUBV1** (integer part): investment factors $x_1, \ldots, x_N$
- **PSUBV2** (binary part): selection indicators $z_1, \ldots, z_N$

The velocity update for the binary part follows standard Binary PSO rules with a sigmoid function, while the integer part uses the IPSO update with rounding to maintain integer feasibility. A **dynamic mutation operator** is applied to both sub-vectors to prevent premature convergence. The mutation rate decreases over time as:

$$p_{\text{mutation}} = 0.5 \left(1 - \frac{\text{NoOfFeasiblePositions}}{\text{MaxFeasiblePositions}}\right)^2$$

The **inertia weight** $w$ also decreases dynamically based on how many feasible solutions have been found so far, rather than simply decreasing with iteration count:

$$w = w_{\max} - \frac{\text{NoOfFeasiblePositions}}{\text{MaxFeasiblePositions}}(w_{\max} - w_{\min})$$

Infeasible particles are handled by a penalty-based fitness function that measures the degree of constraint violation, with the penalty large enough to always prefer feasible solutions.

### 3.4 Results

The CBIPSO was tested on three datasets (9, 30, and 150 stocks) under various portfolio sizes and return targets. The results clearly show that CBIPSO outperforms GA across all test cases, achieving better (lower) variance in most configurations — sometimes by nearly 100% — and doing so in less computation time, especially as the problem size grows. For the 150-stock dataset with a portfolio size of 4, CBIPSO improved the best variance by 100% while being 39.84% faster on average.

**Role in our project:** This paper provides the richest and most detailed constraint formulation. We adopt the four-constraint structure (bounds, cardinality, minimum lots, sector capitalization) as the mathematical model for our implementation, adapted to continuous fractions where needed.

---

## 4. Paper 3 — Chen, Huang & Yeh (2021): PSO Approach to Portfolio Construction

**Full reference:** Chen, R.-R., Huang, W. K., & Yeh, S.-K. (2021). Particle swarm optimization approach to portfolio construction. *Intelligent Systems in Accounting, Finance and Management*, 28(3), 182–194.

### 4.1 Problem and Motivation

Chen et al. (2021) studied the portfolio construction problem from a high-dimensional, practical perspective. Their key motivation was that previous PSO portfolio papers either used too few stocks (under 50) or tested only on simulated data. This paper demonstrated PSO's capability on portfolios drawn from the real S&P 500 index with up to 500 stocks. More importantly, the paper introduced PSO for optimizing the **Sortino ratio** — something that had not been done in the literature before.

The paper also provided a direct comparison between PSO and **SciPy-SLSQP**, a widely-used Python optimization library, making it directly relevant to our Python implementation.

### 4.2 Mathematical Model

The paper builds on the Markowitz framework but uses **ratio-based** single-objective functions instead of the bi-objective mean-variance approach. The **Sharpe ratio** is used as the baseline:

$$I_{\text{Sharpe}} = \frac{\mu_P - R_f}{\sigma_P}$$

where $\mu_P = \frac{1}{T}\sum_{t=1}^{T} R_{P,t}$ is the portfolio mean return, $\sigma_P$ is the portfolio return standard deviation, and $R_f$ is the risk-free rate.

The key contribution is the **Sortino ratio**, which uses only downside returns to measure risk:

$$I_{\text{Sortino}} = \frac{\mu^*_P - R_f}{\sigma^*_P}$$

where $\mu^*_P$ and $\sigma^*_P$ are the mean and standard deviation computed **only over returns that fall below the risk-free rate** $R_f$. Formally:

$$\sigma^*_P = \sqrt{\sum_{t=1}^{T} \left(R^*_{P,t} - \mu^*_P\right)^2}$$

and $R^*_{P,t}$ is $R_{P,t}$ when $R_{P,t} < R_f$, and excluded otherwise. This asymmetric treatment of risk is more realistic because investors typically only care about losses, not about upside volatility.

The budget and no-short-selling constraints remain:

$$\sum_{i=1}^{N} x_i = 1, \quad \ell_i \leq x_i \leq u_i$$

where $\ell_i \geq 0$ (no short selling) and $u_i$ is a maximum weight per asset.

The constraint repair method used is the same arrangement algorithm from Cura (2009), which the authors explicitly cite and adopt for feasibility enforcement.

### 4.3 PSO Variants and Parameter Settings

The paper tested three PSO configurations: the standard PSO, a Particle Swarm with Center of Mass (PSOCM), and linear decreasing coefficient versions of both. The center-of-mass variant adds a new virtual particle:

$$X_{cm} = \frac{\sum_{k=1}^{n_S} F(X_k) \sum_{k=1}^{n_S} \frac{1}{F(X_k)} \otimes X_k}{\cdot}$$

and modifies the velocity update to attract particles toward the center of mass in addition to personal and global bests, helping avoid local optima. However, the paper's results showed that the linear decreasing technique and the center-of-mass variant did not significantly improve results over the basic PSO. The recommended parameters for stable convergence are:

- $w = 0.7298$ (inertia weight, consistent with van den Bergh & Engelbrecht, 2006)
- $c_1 = c_2 = 1.49618$ (cognitive and social acceleration coefficients)

For the experimental runs, a simpler setting of $c_1 = c_2 = 0.25$, $w = 0.9$ was used and found to be effective.

### 4.4 Key Findings: PSO vs. SciPy

For the **Sharpe ratio** (a smooth, differentiable objective), SciPy-SLSQP outperforms PSO significantly in terms of solution quality, because gradient-based methods converge efficiently when the objective is differentiable. However, SciPy's computational time grows exponentially with the number of assets.

For the **Sortino ratio** (a non-smooth, discontinuous objective due to the filtering of returns), PSO performs as well as or better than SciPy in terms of solution quality, and dramatically faster. For 500 stocks, SciPy required over 13 minutes on average while PSO required only about 4 seconds. This is the key insight of the paper: **PSO's advantage appears precisely when the objective function is non-differentiable or discontinuous**, which is a natural consequence of real-world financial constraints.

**Role in our project:** This paper informs our choice of the Sortino ratio as the optimization objective, confirms the parameter settings we will use, and validates that a Python implementation using PSO is not only feasible but superior to SciPy for this type of problem.

---

## 5. Comparative Discussion

The three papers form a progression in complexity and practical relevance, and together they cover the full scope of what our project requires.

### 5.1 Problem Formulation

Cura (2009) started with the CCMV model — a solid but moderately complex formulation with cardinality and bounding constraints. Golmakani & Fazel (2011) significantly extended this by adding minimum transaction lots and sector capitalization constraints, producing a model that genuinely reflects how institutional investors operate. Chen et al. (2021) moved away from the efficient frontier formulation and instead adopted a ratio-based single-objective approach using the Sortino ratio, which is more practical for portfolio managers who need a single, interpretable performance metric. Our project will draw the constraint set from Golmakani & Fazel (2011) and the objective function from Chen et al. (2021), combining the richest constraint structure with the most informative risk-adjusted return measure.

### 5.2 PSO Algorithm Design

All three papers use the same conceptual PSO framework originated by Kennedy & Eberhart (1995), but differ in how they handle the mixed-integer and constrained nature of the problem. Cura (2009) handled integer variables explicitly through a separate binary dimension and used the arrangement algorithm for repair. Golmakani & Fazel (2011) took a hybrid approach, separating the particle into binary and integer sub-vectors and applying different PSO rules to each. Chen et al. (2021) simplified the PSO to work only on continuous weights with the constraint that weights must sum to one and remain within bounds, using Cura's arrangement algorithm for feasibility. For our implementation, we will follow Chen et al.'s simpler but effective approach, while incorporating the richer constraint structure of Golmakani & Fazel.

### 5.3 Constraint Handling

All three papers agree on the fundamental approach: rather than using penalty functions that allow infeasible solutions into the swarm, they enforce feasibility through **repair mechanisms** after every position update. This deterministic repair approach is more reliable than soft penalty methods because it guarantees that every particle always represents a valid portfolio. The arrangement algorithm from Cura (2009) — adopted and cited by Chen et al. (2021) — is the cornerstone of this approach and will be the primary constraint-handling technique in our implementation.

### 5.4 Performance and Scalability

The three papers collectively show that PSO scales well to high-dimensional portfolio problems (up to 500 assets in Chen et al., 2021), particularly when the objective function is non-smooth. The Sortino ratio, which is the objective we plan to implement, is precisely the type of discontinuous function where PSO has a clear advantage over gradient-based methods. The CBIPSO of Golmakani & Fazel (2011) demonstrated that PSO outperforms GA in terms of both solution quality and computation time as problem size grows.

---

## 6. References

1. Cura, T. (2009). Particle swarm optimization approach to portfolio optimization. *Nonlinear Analysis: Real World Applications*, 10, 2396–2406. https://doi.org/10.1016/j.nonrwa.2008.04.023

2. Golmakani, H. R., & Fazel, M. (2011). Constrained portfolio selection using particle swarm optimization. *Expert Systems with Applications*, 38, 8327–8335. https://doi.org/10.1016/j.eswa.2011.01.020

3. Chen, R.-R., Huang, W. K., & Yeh, S.-K. (2021). Particle swarm optimization approach to portfolio construction. *Intelligent Systems in Accounting, Finance and Management*, 28(3), 182–194. https://doi.org/10.1002/isaf.1498

4. Kennedy, J., & Eberhart, R. (1995). Particle Swarm Optimization. In *Proceedings of ICNN'95 — International Conference on Neural Networks* (Vol. 4, pp. 1942–1948). IEEE Press.

5. Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7, 77–91.

6. Sortino, F. A. (1994). Performance measurement in a downside risk framework. *Journal of Investing*, 3, 59–64.

7. van den Bergh, F., & Engelbrecht, A. P. (2006). A study of particle swarm optimization particle trajectories. *Information Sciences*, 176(8), 937–971.

8. Soleimani, H., Golmakani, H. R., & Salimi, M. H. (2009). Markowitz-based portfolio selection with minimum transaction lots, cardinality constraints and regarding sector capitalization using genetic algorithm. *Expert Systems with Applications*, 36(3), 5058–5063.
