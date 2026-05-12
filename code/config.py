"""
config.py — Central Configuration for PSO Portfolio Optimization
================================================================
All parameters in ONE place. Nothing is hard-coded elsewhere.

Parameters are split into two categories:
  1. FIXED (algorithm-level): Same for all datasets. Based on PSO theory.
  2. VARIABLE (problem-level): Change per dataset size (Small/Medium/Large).

References:
  - PSO inertia weight: Shi & Eberhart (1998)
  - TVAC coefficients: Ratnaweera et al. (2004)
  - Parameter values: van den Bergh & Engelbrecht (2006), used by Chen et al. (2021)
"""

# =============================================================================
# FIXED PARAMETERS — Algorithm-level (same for ALL datasets)
# =============================================================================

PSO_PARAMS = {
    # --- Inertia Weight: Linear Decreasing (LDW) ---
    # Starts high (explore) → decreases (exploit)
    # Source: Shi & Eberhart (1998)
    "w_max": 0.9,       # Inertia at iteration 0 (high exploration)
    "w_min": 0.4,       # Inertia at final iteration (high exploitation)

    # --- Acceleration Coefficients: Time-Varying (TVAC) ---
    # c1 (cognitive) starts high, c2 (social) starts low → then swap
    # Source: Ratnaweera et al. (2004)
    "c1_max": 2.5,      # Cognitive at start (trust own experience)
    "c1_min": 0.5,      # Cognitive at end (follow the swarm)
    "c2_min": 0.5,      # Social at start (ignore swarm early)
    "c2_max": 2.5,      # Social at end (converge to global best)

    # --- Velocity Clamping ---
    # Weights are in [0, 1], so 0.3 means max 30% shift per iteration
    "v_max": 0.3,

    # --- Swarm Size ---
    # 50 is standard for portfolio problems (Cura 2009, Chen 2021)
    "swarm_size": 50,

    # --- Mutation (Cauchy) ---
    # Heavy-tailed perturbation to escape local optima
    # Critical because cardinality constraint creates discrete "islands"
    "p_mutation": 0.05,         # 5% of particles mutated per iteration
    "mutation_scale": 0.1,      # Cauchy distribution scale parameter

    # --- Worst Particle Reset ---
    # Recycle stagnant particles with fresh random positions
    "reset_interval": 50,       # Reset every 50 iterations
    "reset_fraction": 0.20,     # Reset the worst 20% of swarm

    # --- Stopping Criteria ---
    "stagnation_limit": 50,     # Stop if no improvement for 50 iterations
}

# --- Investment Policy (same for all datasets) ---
INVESTMENT_PARAMS = {
    "epsilon": 0.02,            # Min weight per asset if selected (2%)
    "transaction_cost": 0.001,  # 0.1% broker fee per trade (realistic)
}


# =============================================================================
# VARIABLE PARAMETERS — Problem-level (change per dataset)
# =============================================================================

DATASET_CONFIGS = {
    "small": {
        "name": "Small Portfolio (10 Stocks)",
        "K": 4,                     # Select 4 out of 10 assets (~40%)
        "delta_default": 0.30,      # Max 30% per asset (fewer stocks → higher max)
        "max_iterations": 300,      # Smaller search space → fewer iterations needed
        "sector_limits": {
            "Technology": 0.50,
            "Healthcare": 0.30,
            "Financial Services": 0.30,
            "Energy": 0.30,
            "Consumer Defensive": 0.30,
            "Consumer Cyclical": 0.30,
        },
        "default_sector_limit": 0.30,
    },

    "medium": {
        "name": "Medium Portfolio (30 Stocks)",
        "K": 10,                    # Select 10 out of 30 assets (~33%)
        "delta_default": 0.20,      # Max 20% per asset
        "max_iterations": 500,      # Moderate search space
        "sector_limits": {
            "Technology": 0.40,
            "Healthcare": 0.30,
            "Financial Services": 0.30,
            "Energy": 0.25,
            "Consumer Discretionary": 0.25,
        },
        "default_sector_limit": 0.20,
    },

    "large": {
        "name": "Large Portfolio (100 Stocks)",
        "K": 15,                    # Select 15 out of 100 assets (~15%)
        "delta_default": 0.15,      # Max 15% per asset (many stocks → lower max)
        "max_iterations": 1000,     # Large search space → more iterations needed
        "sector_limits": {
            "Technology": 0.35,
            "Healthcare": 0.25,
            "Financial Services": 0.25,
            "Energy": 0.20,
            "Consumer Discretionary": 0.20,
        },
        "default_sector_limit": 0.15,
    },
}

# --- Lambda values for tracing the Efficient Frontier ---
# 21 values from 0 (pure return) to 1 (pure risk minimization)
LAMBDA_VALUES = [round(i * 0.05, 2) for i in range(21)]
# Result: [0.0, 0.05, 0.10, 0.15, ..., 0.95, 1.0]
