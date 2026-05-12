"""
benchmarks.py — OR-Library Portfolio Benchmark Data Loader
==========================================================
Loads standard benchmark datasets from the OR-Library for comparison
with Cura (2009) published results.

THIS MODULE IS COMPLETELY INDEPENDENT. Removing it does NOT affect
the main PSO code, run_small/medium/large, or any other module.

Benchmark source: http://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html
Original data: Chang et al. (2000)

Available benchmarks:
  - Hang Seng (Hong Kong): 31 assets
  - DAX 100 (Germany): 85 assets
  - FTSE 100 (UK): 89 assets
  - S&P 100 (USA): 98 assets
  - Nikkei 225 (Japan): 225 assets
"""

import numpy as np
import os


def load_or_library_file(filepath):
    """
    Parse an OR-Library portfolio benchmark file.

    File format:
      Line 1: N (number of assets)
      Lines 2 to N+1: mean_return  std_dev  (per asset)
      Remaining lines: correlation values (lower triangle)

    Parameters
    ----------
    filepath : str
        Path to the OR-Library .txt file.

    Returns
    -------
    data : dict
        Contains: mean_returns (N,), cov_matrix (N,N), n_assets, name.
    """
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    # Line 1: number of assets
    n = int(lines[0])

    # Lines 2 to N+1: mean return and std deviation per asset
    mean_returns = np.zeros(n)
    std_devs = np.zeros(n)

    for i in range(n):
        parts = lines[1 + i].split()
        mean_returns[i] = float(parts[0])
        std_devs[i] = float(parts[1])

    # Remaining lines: correlation entries in format "i j value" (1-indexed)
    correlations = np.eye(n)  # Start with identity (diagonal = 1)

    for line_idx in range(1 + n, len(lines)):
        parts = lines[line_idx].split()
        if len(parts) == 3:
            i = int(parts[0]) - 1  # Convert to 0-indexed
            j = int(parts[1]) - 1
            val = float(parts[2])
            correlations[i][j] = val
            correlations[j][i] = val  # Symmetric

    # Convert correlation matrix to covariance matrix
    # cov(i,j) = corr(i,j) × std(i) × std(j)
    cov_matrix = correlations * np.outer(std_devs, std_devs)

    name = os.path.basename(filepath).replace(".txt", "")

    print(f"  Loaded benchmark: {name} ({n} assets)")
    print(f"  Return range: [{mean_returns.min():.6f}, {mean_returns.max():.6f}]")

    return {
        "mean_returns": mean_returns,
        "cov_matrix": cov_matrix,
        "n_assets": n,
        "name": name,
        "tickers": [f"Asset_{i+1}" for i in range(n)],  # No real names
        "sector_map": None,    # No sector info in benchmarks
    }


# --- Cura (2009) Published Results for Comparison ---
# These are the values from Table 1 in Cura's paper.
# We compare our PSO results against these.

CURA_RESULTS = {
    "hang_seng": {
        "name": "Hang Seng (31 assets)",
        "K_values": [5, 10, 15],
        # Format: (mean_return, variance) pairs on the efficient frontier
        # Source: Cura (2009), Table 1
        "pso_mean_euclidean_distance": 0.000482,
        "ga_mean_euclidean_distance": 0.000671,
        "sa_mean_euclidean_distance": 0.000543,
        "ts_mean_euclidean_distance": 0.000587,
    },
}
