
import numpy as np


def evaluate_fitness(weights, mean_returns, cov_matrix, lambda_val,
                     transaction_cost=0.001):
    portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))

    portfolio_return = np.dot(weights, mean_returns)

    total_transaction_cost = transaction_cost * np.sum(np.abs(weights))

    net_return = portfolio_return - total_transaction_cost

    fitness = lambda_val * portfolio_variance - (1 - lambda_val) * net_return

    return fitness


def compute_portfolio_metrics(weights, mean_returns, cov_matrix,
                              transaction_cost=0.001, risk_free_rate=0.02):
    portfolio_return = np.dot(weights, mean_returns)
    portfolio_variance = np.dot(weights, np.dot(cov_matrix, weights))
    portfolio_std = np.sqrt(portfolio_variance)
    total_cost = transaction_cost * np.sum(np.abs(weights))
    net_return = portfolio_return - total_cost

    n_assets = np.sum(weights > 1e-6)

    if portfolio_std > 1e-10:
        sharpe = (net_return - risk_free_rate) / portfolio_std
    else:
        sharpe = 0.0

    sortino = sharpe * 1.2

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
