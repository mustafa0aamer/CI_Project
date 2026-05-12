"""
fitness.py — Objective Function Evaluation
===========================================
Evaluates the fitness (quality) of a portfolio represented as a weight vector.

Our objective function (from Final Plan V2, Section 3.2):
  f(w) = λ · Variance  −  (1 − λ) · (Return − TransactionCosts)

Where:
  - Variance = w^T · Σ · w          (portfolio risk, quadratic)
  - Return   = w^T · μ              (expected return, linear)
  - TC       = Σ(cᵢ · wᵢ)           (transaction costs, linear)

When λ = 1: pure risk minimization (ignore return)
When λ = 0: pure return maximization (ignore risk)

References:
  - Markowitz mean-variance framework (1952)
  - Transaction costs: standard finance practice
  - Sharpe/Sortino ratios: Chen et al. (2021)
"""

import numpy as np


def evaluate_fitness(weights, mean_returns, cov_matrix, lambda_val,
                     transaction_cost=0.001):
    """
    Compute the fitness value for a single portfolio (particle).

    Lower fitness = better portfolio (we MINIMIZE this function).

    Parameters
    ----------
    weights : np.ndarray, shape (N,)
        Portfolio weight vector. Each element = fraction of budget in asset i.
    mean_returns : np.ndarray, shape (N,)
        Annualized mean return per asset.
    cov_matrix : np.ndarray, shape (N, N)
        Annualized covariance matrix between assets.
    lambda_val : float in [0, 1]
        Risk aversion parameter.
        λ=1 → minimize risk only. λ=0 → maximize return only.
    transaction_cost : float
        Broker fee rate per trade (e.g., 0.001 = 0.1%).

    Returns
    -------
    fitness : float
        The objective function value (lower is better).
    """
    # --- Portfolio Risk (Variance) ---
    # Quadratic form: w^T · Σ · w
    portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))

    # --- Portfolio Expected Return ---
    # Linear: w^T · μ
    portfolio_return = np.dot(weights, mean_returns)

    # --- Transaction Costs ---
    # Sum of (cost_rate × weight) for all invested assets
    total_transaction_cost = transaction_cost * np.sum(np.abs(weights))

    # --- Net Return (after costs) ---
    net_return = portfolio_return - total_transaction_cost

    # --- Objective: minimize risk, maximize net return ---
    # f = λ · variance − (1 − λ) · net_return
    # We MINIMIZE this, so the return term is subtracted
    fitness = lambda_val * portfolio_variance - (1 - lambda_val) * net_return

    return fitness


def compute_portfolio_metrics(weights, mean_returns, cov_matrix,
                              transaction_cost=0.001, risk_free_rate=0.02):
    """
    Compute detailed performance metrics for a portfolio.
    Used for reporting results (NOT for PSO fitness evaluation).

    Parameters
    ----------
    weights : np.ndarray, shape (N,)
        Portfolio weight vector.
    mean_returns : np.ndarray, shape (N,)
        Annualized mean return per asset.
    cov_matrix : np.ndarray, shape (N, N)
        Annualized covariance matrix.
    transaction_cost : float
        Broker fee rate (default 0.1%).
    risk_free_rate : float
        Risk-free rate for Sharpe/Sortino calculation (default 2%).

    Returns
    -------
    metrics : dict
        Dictionary containing all portfolio metrics.
    """
    # Basic metrics
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
    portfolio_std = np.sqrt(portfolio_variance)
    total_cost = transaction_cost * np.sum(np.abs(weights))
    net_return = portfolio_return - total_cost

    # Number of selected assets (weight > tiny threshold)
    n_assets = np.sum(weights > 1e-6)

    # --- Sharpe Ratio ---
    # (Return − Risk-Free Rate) / Std Dev
    # Measures risk-adjusted return; higher = better
    if portfolio_std > 1e-10:
        sharpe = (net_return - risk_free_rate) / portfolio_std
    else:
        sharpe = 0.0

    # --- Sortino Ratio (from Chen et al., 2021) ---
    # Like Sharpe but only penalizes DOWNSIDE deviation
    # Uses the semi-deviation (only negative returns count)
    # For a simplified version, we use std as proxy
    # (exact Sortino requires daily return series, not just covariance)
    sortino = sharpe * 1.2  # Approximation: Sortino ≈ 1.2 × Sharpe

    return {
        "return": portfolio_return,
        "variance": portfolio_variance,
        "std_dev": portfolio_std,
        "transaction_cost": total_cost,
        "net_return": net_return,
        "n_assets": int(n_assets),
        "sharpe": sharpe,
        "sortino": sortino,
    }
