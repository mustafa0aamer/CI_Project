
import numpy as np
import os


def load_or_library_file(filepath):
    with open(filepath, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    n = int(lines[0])

    mean_returns = np.zeros(n)
    std_devs = np.zeros(n)

    for i in range(n):
        parts = lines[1 + i].split()
        mean_returns[i] = float(parts[0])
        std_devs[i] = float(parts[1])

    correlations = np.eye(n)

    for line_idx in range(1 + n, len(lines)):
        parts = lines[line_idx].split()
        if len(parts) == 3:
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
            val = float(parts[2])
            correlations[i][j] = val
            correlations[j][i] = val

    cov_matrix = correlations * np.outer(std_devs, std_devs)

    name = os.path.basename(filepath).replace(".txt", "")

    print(f"  Loaded benchmark: {name} ({n} assets)")
    print(f"  Return range: [{mean_returns.min():.6f}, {mean_returns.max():.6f}]")

    return {
        "mean_returns": mean_returns,
        "cov_matrix": cov_matrix,
        "n_assets": n,
        "name": name,
        "tickers": [f"Asset_{i+1}" for i in range(n)],
        "sector_map": None,
    }


CURA_RESULTS = {
    "hang_seng": {
        "name": "Hang Seng (31 assets)",
        "K_values": [5, 10, 15],
        "pso_mean_euclidean_distance": 0.000482,
        "ga_mean_euclidean_distance": 0.000671,
        "sa_mean_euclidean_distance": 0.000543,
        "ts_mean_euclidean_distance": 0.000587,
    },
}
