"""
repair.py — Constraint Repair Function (Arrangement Algorithm)
===============================================================
After each PSO position update, particles will violate constraints.
This function "repairs" them so every evaluated particle is a VALID portfolio.

Based on: Cura (2009), Section 3.3, Figure 2 — extended with sector limits.

The repair follows 6 steps (in order):
  1. Clip negatives to 0          → satisfies no-short-selling (C2)
  2. Fix cardinality              → satisfies exactly K assets (C4)
  3. Apply per-asset bounds       → satisfies min/max bounds (C3)
  4. Normalize to sum = 1         → satisfies budget constraint (C1)
  5. Re-clip + re-normalize       → fix any bounds broken by step 4
  6. Fix sector limits            → satisfies sector allocation (C5)

Why REPAIR instead of PENALTY?
  - Every evaluated particle is a valid portfolio → no wasted fitness evaluations
  - Penalty functions require tuning penalty weights (hard to get right)
  - Repair is standard in portfolio PSO literature (Cura 2009, Chen 2021)
"""

import numpy as np


def repair_particle(weights, K, epsilon, delta, sector_map=None,
                    sector_limits=None, default_sector_limit=0.20):
    """
    Repair a particle's weight vector to satisfy ALL 5 constraints.

    Parameters
    ----------
    weights : np.ndarray, shape (N,)
        Raw weight vector (may violate constraints after PSO update).
    K : int
        Number of assets to select (cardinality constraint).
    epsilon : float
        Minimum weight for any selected asset (e.g., 0.02 = 2%).
    delta : np.ndarray or float
        Maximum weight per asset. Can be:
        - A single float (same limit for all assets, e.g., 0.20)
        - An array of floats (liquidity-adjusted, per-asset limits)
    sector_map : list of str or None, optional
        sector_map[i] = sector name for asset i (e.g., "Technology").
        If None, sector constraint is skipped.
    sector_limits : dict or None, optional
        {sector_name: max_allocation}. E.g., {"Technology": 0.40}.
    default_sector_limit : float
        Max allocation for sectors not in sector_limits dict.

    Returns
    -------
    weights : np.ndarray, shape (N,)
        Repaired weight vector that satisfies all constraints.
    """
    N = len(weights)
    weights = weights.copy()  # Don't modify the original

    # Convert delta to array if it's a single value
    if isinstance(delta, (int, float)):
        delta = np.full(N, delta)

    # =========================================================================
    # STEP 1: Clip negatives → No short-selling (Constraint C2)
    # =========================================================================
    # Any negative weight means "shorting" the asset, which we don't allow
    weights = np.maximum(weights, 0.0)

    # =========================================================================
    # STEP 2: Fix cardinality → Exactly K assets (Constraint C4)
    # =========================================================================
    # Count how many assets currently have non-zero weight
    active_indices = np.where(weights > 1e-10)[0]
    n_active = len(active_indices)

    if n_active > K:
        # Too many assets selected → remove the ones with lowest weight
        # This preserves the "best" assets that PSO found
        sorted_by_weight = sorted(active_indices, key=lambda i: weights[i])
        assets_to_remove = sorted_by_weight[:n_active - K]
        for i in assets_to_remove:
            weights[i] = 0.0

    elif n_active < K:
        # Too few assets selected → add random inactive assets
        inactive_indices = np.where(weights <= 1e-10)[0]
        n_to_add = K - n_active
        if len(inactive_indices) >= n_to_add:
            # Randomly pick assets to activate
            new_assets = np.random.choice(inactive_indices, size=n_to_add,
                                          replace=False)
            for i in new_assets:
                weights[i] = epsilon  # Start at minimum weight

    # =========================================================================
    # STEP 3: Apply per-asset bounds (Constraint C3)
    # =========================================================================
    # For each active asset: epsilon ≤ weight ≤ delta
    active_indices = np.where(weights > 1e-10)[0]
    for i in active_indices:
        weights[i] = np.clip(weights[i], epsilon, delta[i])

    # =========================================================================
    # STEP 4: Normalize to sum = 1 (Constraint C1: Budget)
    # =========================================================================
    total = np.sum(weights)
    if total > 1e-10:
        weights = weights / total
    else:
        # Edge case: all weights are zero → distribute equally among K random
        active_indices = np.random.choice(N, size=K, replace=False)
        weights = np.zeros(N)
        for i in active_indices:
            weights[i] = 1.0 / K

    # =========================================================================
    # STEP 5: Re-clip + Re-normalize (iterative fix)
    # =========================================================================
    # Normalization in step 4 may push weights outside [epsilon, delta].
    # We iterate clip → normalize until stable (usually 2-3 rounds).
    for _ in range(5):  # Max 5 iterations (always converges faster)
        active_indices = np.where(weights > 1e-10)[0]
        changed = False

        for i in active_indices:
            old_w = weights[i]
            weights[i] = np.clip(weights[i], epsilon, delta[i])
            if abs(weights[i] - old_w) > 1e-10:
                changed = True

        # Re-normalize after clipping
        total = np.sum(weights)
        if total > 1e-10:
            weights = weights / total

        # If nothing changed, bounds are satisfied → stop early
        if not changed:
            break

    # =========================================================================
    # STEP 6: Fix sector limits (Constraint C5)
    # =========================================================================
    # If sector mapping is provided, ensure no sector exceeds its limit.
    # BUG FIX: After scaling down one sector, re-normalization can push
    # OTHER sectors back above their limits. So we iterate until stable.
    if sector_map is not None and sector_limits is not None:
        for _ in range(10):  # Max 10 iterations (converges in 2-3)
            active_indices = np.where(weights > 1e-10)[0]
            any_violation = False

            for sector_name, limit in sector_limits.items():
                # Find all active assets in this sector
                sector_assets = [i for i in active_indices
                                 if sector_map[i] == sector_name]

                if not sector_assets:
                    continue

                sector_total = sum(weights[i] for i in sector_assets)

                if sector_total > limit + 1e-6:  # Small tolerance
                    # Scale down proportionally
                    scale_factor = limit / sector_total
                    for i in sector_assets:
                        weights[i] *= scale_factor
                    any_violation = True

            # Re-normalize (sector scaling reduces total below 1)
            total = np.sum(weights)
            if total > 1e-10:
                weights = weights / total

            # If no sector was violated, we're done
            if not any_violation:
                break

    return weights


def generate_random_feasible(N, K, epsilon, delta, sector_map=None,
                             sector_limits=None, default_sector_limit=0.20):
    """
    Generate a random particle that already satisfies all constraints.
    Used for initialization and for resetting stagnant particles.

    Parameters
    ----------
    N : int
        Total number of available assets.
    K : int
        Number of assets to select.
    epsilon : float
        Minimum weight per selected asset.
    delta : np.ndarray or float
        Maximum weight per asset.
    sector_map, sector_limits, default_sector_limit : same as repair_particle

    Returns
    -------
    weights : np.ndarray, shape (N,)
        A feasible random portfolio.
    """
    weights = np.zeros(N)

    # Randomly select K assets
    selected = np.random.choice(N, size=K, replace=False)

    # Assign random weights to selected assets
    for i in selected:
        weights[i] = np.random.uniform(0.1, 1.0)

    # Repair to ensure all constraints are met
    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)

    return weights


def generate_equal_weight(N, K, epsilon, delta, sector_map=None,
                          sector_limits=None, default_sector_limit=0.20):
    """
    Generate an equal-weight portfolio (1/K per selected asset).
    Used to seed 10% of the initial swarm.
    """
    weights = np.zeros(N)
    selected = np.random.choice(N, size=K, replace=False)

    for i in selected:
        weights[i] = 1.0 / K  # Equal distribution

    # Repair (should barely change anything, but ensures all constraints hold)
    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)
    return weights


def generate_max_return(N, K, epsilon, delta, mean_returns, sector_map=None,
                        sector_limits=None, default_sector_limit=0.20):
    """
    Generate a portfolio biased toward highest-return assets.
    Used to seed 10% of the initial swarm (greedy heuristic).
    """
    weights = np.zeros(N)

    # Select K assets with highest expected return
    top_k = np.argsort(mean_returns)[-K:]  # Indices of K highest-return assets

    for i in top_k:
        weights[i] = mean_returns[i]  # Weight proportional to return

    # Repair (normalizes + enforces all constraints)
    weights = repair_particle(weights, K, epsilon, delta,
                              sector_map, sector_limits,
                              default_sector_limit)
    return weights
