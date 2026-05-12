

### 1. The Best 3 Papers to Summarize (Requirement A)
If you are required to summarize exactly 3 papers, these are the best choices because they perfectly cover the complex mathematical modeling, the PSO algorithm, and the constraint-handling techniques you need to document:

**1. Golmakani & Fazel (2011): *Constrained Portfolio Selection using Particle Swarm Optimization***
*   **Why choose it:** This is the most important paper for your project. It extends the standard Markowitz model by adding four realistic constraints: bounds on holdings, cardinality, minimum transaction lots, and sector capitalization. 
*   **Role in your report:** Use this paper to build your heavy, complex mathematical model to guarantee you do not lose marks.

**2. Cura (2009): *Particle swarm optimization approach to portfolio optimization***
*   **Why choose it:** This paper provides a very clean, easy-to-understand explanation of the Cardinality Constrained Mean-Variance (CCMV) model. More importantly, it provides a very clear "Arrangement Algorithm" (Figure 2 in the paper) which explains exactly how to fix a particle when it violates portfolio constraints (e.g., when the weights don't sum up to 1). 
*   **Role in your report:** Use this to explain your algorithm's logical flow and constraint-handling techniques.

**3. Chen, Huang, & Yeh (2021): *Particle swarm optimization approach to portfolio construction***
*   **Why choose it:** This is a modern paper that discusses Python implementation (SciPy vs. PSO), which perfectly aligns with your programming requirement. Furthermore, instead of just using standard variance, it introduces the **Sortino Ratio** (downside risk), which makes the objective function non-differentiable and justifies *why* PSO is better than standard math solvers.
*   **Role in your report:** Use this to justify your parameter choices, algorithm speed/performance analysis, and alternative objective functions.

---

### 2. Best Papers for Specific Project Requirements

#### A. Best Paper for the Mathematical Model (Requirement B)
**Winner: Golmakani & Fazel (2011)**
*   **Why:** Your professor explicitly stated you will lose marks for a simple model. The basic Markowitz model only has two constraints (weights sum to 1, no negative weights). Golmakani provides a model with:
    1.  **Budget/Weight bounds:** Setting a min/max percentage for each stock.
    2.  **Cardinality constraint:** The portfolio can only contain exactly $K$ assets out of $N$ total available assets in the market.
    3.  **Minimum transaction lots:** You can't buy fractional shares; you must buy in batches.
    4.  **Sector Capitalization:** Forcing the algorithm to favor sectors with higher market caps.
*   *Advice:* Copy the mathematical formulation from this paper (Equations 5 through 12). Explain the objective function and all 4 constraints in your report.

#### B. Best Paper for the Algorithm & Code Implementation (Requirement C)
**Winner: Cura (2009) & Chen et al. (2021)**
*   **Encoding:** In PSO, a particle represents a portfolio. The dimensions of the particle ($D$) equal the number of available stocks. The position value of the particle ($X$) represents the weight (percentage of money) invested in that stock.
*   **Constraint Handling (Crucial):** In PSO, when particles update their velocities, their positions (weights) will almost always violate the rule that $\sum Weights = 1$. **Cura (2009)** provides the exact logic on how to "repair" these particles by normalizing the weights so they sum to 1 again (Check Section 3.3 in Cura's paper).
*   **Parameters:** **Chen et al. (2021)** provides great justification for parameters. E.g., cognitive coefficient $c_1$ and social coefficient $c_2$, and how to use a linearly decreasing inertia weight $w$ to balance exploration and exploitation.

---

### 3. If You Want to Summarize 5 Papers
If you decide to summarize 5 papers to make your literature review more comprehensive (aiming for over 2000 words), add these two:

**4. Erwin & Engelbrecht (2020): *Improved Set-based Particle Swarm Optimization for Portfolio Optimization***
*   **What to summarize:** Discuss how traditional PSO struggles with discrete choices (like picking *which* assets to include). Summarize how they used "Set-based" PSO to first select the assets, and then standard PSO to optimize the weights.

**5. Liang & Qu (2013): *Large-scale Portfolio Optimization Using Multi-objective Dynamic Multi-Swarm PSO***
*   **What to summarize:** Discuss how real-world portfolios are "Multi-objective" (you want to maximize return AND minimize risk simultaneously, rather than combining them into one equation). Summarize how "Multi-Swarm" approaches prevent the algorithm from getting stuck in local optima when dealing with a massive number of stocks (e.g., 500 stocks).

*(Note: I excluded Kamali (2014) because it is too basic and will not impress your professor, and I excluded Kuo & Hong (2013) because it focuses too heavily on Data Envelopment Analysis (DEA) and Genetic Algorithms, which distracts from your assigned PSO topic).*

---

### 💡 Final Advice for Your Python Implementation
To get a full mark on the coding section, here is how you should structure your Python code:
1.  **Data:** Download historical stock prices for 3 datasets (e.g., 10 stocks, 30 stocks, and 100 stocks) from Yahoo Finance using the `yfinance` Python library. These will act as your "three examples with different sizes" required by the prompt.
2.  **Objective Function:** Calculate the Mean Return and the Covariance Matrix of the stocks. Your objective function should be to **Minimize Risk (Variance) for a target Return** OR **Maximize the Sharpe Ratio**.
3.  **Constraint Handling:** Write a specific Python function called `repair_particle(particle)` that checks if a particle has negative weights or violates the cardinality constraint, and resets them, finally normalizing the array so `sum(particle) == 1`. 
4.  **Flowchart:** Draw a flowchart showing: *Initialize Swarm -> Evaluate Fitness -> Update pBest/gBest -> Update Velocity/Position -> Repair Constraints -> Loop.*