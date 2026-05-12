

PSO_PARAMS = {
    "w_max": 0.9,
    "w_min": 0.4,

    "c1_max": 2.5,
    "c1_min": 0.5,
    "c2_min": 0.5,
    "c2_max": 2.5,

    "v_max": 0.3,

    "swarm_size": 50,

    "p_mutation": 0.05,
    "mutation_scale": 0.1,

    "reset_interval": 50,
    "reset_fraction": 0.20,

    "stagnation_limit": 50,
}

INVESTMENT_PARAMS = {
    "epsilon": 0.02,
    "transaction_cost": 0.001,
}


DATASET_CONFIGS = {
    "small": {
        "name": "Small Portfolio (10 Stocks)",
        "K": 4,
        "delta_default": 0.30,
        "max_iterations": 300,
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
        "K": 10,
        "delta_default": 0.20,
        "max_iterations": 500,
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
        "K": 15,
        "delta_default": 0.15,
        "max_iterations": 1000,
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

LAMBDA_VALUES = [round(i * 0.05, 2) for i in range(21)]
