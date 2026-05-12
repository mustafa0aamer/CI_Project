
import numpy as np


def repair_particle(weights, K, epsilon, delta, sector_map=None,
                    sector_limits=None, default_sector_limit=0.20):
    N = len(weights)
    weights = weights.copy()

    if isinstance(delta, (int, float)):
        delta = np.full(N, delta)

    weights = np.maximum(weights, 0.0)

    active_indices = np.where(weights > 1e-10)[0]
    n_active = len(active_indices)

    if n_active > K:
        sorted_by_weight = sorted(active_indices, key=lambda i: weights[i])
        assets_to_remove = sorted_by_weight[:n_active - K]
        for i in assets_to_remove:
            weights[i] = 0.0

    elif n_active < K:
        inactive_indices = np.where(weights <= 1e-10)[0]
        n_to_add = K - n_active
        if len(inactive_indices) >= n_to_add:
            new_assets = np.random.choice(inactive_indices, size=n_to_add,
                                          replace=False)
            for i in new_assets:
                weights[i] = epsilon

    active_indices = np.where(weights > 1e-10)[0]
    for i in active_indices:
        weights[i] = np.clip(weights[i], epsilon, delta[i])

    total = np.sum(weights)
    if total > 1e-10:
        weights = weights / total
    else:
        active_indices = np.random.choice(N, size=K, replace=False)
        weights = np.zeros(N)
        for i in active_indices:
            weights[i] = 1.0 / K

    for _ in range(5):
        active_indices = np.where(weights > 1e-10)[0]
        changed = False

        for i in active_indices:
            old_w = weights[i]
            weights[i] = np.clip(weights[i], epsilon, delta[i])
            if abs(weights[i] - old_w) > 1e-10:
                changed = True

        total = np.sum(weights)
        if total > 1e-10:
            weights = weights / total

        if not changed:
            break

    if sector_map is not None and sector_limits is not None:
        for _ in range(10):
            active_indices = np.where(weights > 1e-10)[0]
            any_violation = False

            for sector_name, limit in sector_limits.items():
                sector_assets = [i for i in active_indices
                                 if sector_map[i] == sector_name]

                if not sector_assets:
                    continue

                sector_total = sum(weights[i] for i in sector_assets)

                if sector_total > limit + 1e-6:
                    scale_factor = limit / sector_total
                    for i in sector_assets:
                        weights[i] *= scale_factor
                    any_violation = True

            total = np.sum(weights)
            if total > 1e-10:
                weights = weights / total

            if not any_violation:
                break

    return weights


def generate_random_feasible(N, K, epsilon, delta, sector_map=None,
                             sector_limits=None, default_sector_limit=0.20):
    weights = np.zeros(N)

    selected = np.random.choice(N, size=K, replace=False)

    for i in selected:
        weights[i] = np.random.uniform(0.1, 1.0)

    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)

    return weights


def generate_equal_weight(N, K, epsilon, delta, sector_map=None,
                          sector_limits=None, default_sector_limit=0.20):
    weights = np.zeros(N)
    selected = np.random.choice(N, size=K, replace=False)

    for i in selected:
        weights[i] = 1.0 / K

    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)
    return weights


def generate_max_return(N, K, epsilon, delta, mean_returns, sector_map=None,
                        sector_limits=None, default_sector_limit=0.20):
    weights = np.zeros(N)

    top_k = np.argsort(mean_returns)[-K:]

    for i in top_k:
        weights[i] = mean_returns[i]

    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)
    return weights
