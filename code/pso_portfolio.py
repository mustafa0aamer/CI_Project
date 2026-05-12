"""
pso_portfolio.py — Enhanced PSO for Constrained Portfolio Optimization
=======================================================================
The main algorithm engine. Implements PSO with 4 enhancements:
  1. Linear Decreasing Inertia Weight (LDW)
  2. Time-Varying Acceleration Coefficients (TVAC)
  3. Cauchy Mutation (5% probability)
  4. Worst Particle Reset (every 50 iterations)

Algorithm Flow (from Final Plan V2, Section 4.9):
  INIT → [FOR each iteration: Update Velocity → Update Position →
           Mutate (5%) → REPAIR → Evaluate → Update pBest/gBest →
           Reset worst (every 50 iter)] → OUTPUT gBest

References:
  - Standard PSO: Kennedy & Eberhart (1995)
  - LDW: Shi & Eberhart (1998)
  - TVAC: Ratnaweera et al. (2004)
  - Parameters: van den Bergh & Engelbrecht (2006), used by Chen (2021)
  - Constraint repair: Cura (2009), Section 3.3
"""

import numpy as np
from repair import (repair_particle, generate_random_feasible,
                    generate_equal_weight, generate_max_return)
from fitness import evaluate_fitness


def run_pso(mean_returns, cov_matrix, lambda_val, K, epsilon, delta,
            sector_map=None, sector_limits=None, default_sector_limit=0.20,
            transaction_cost=0.001, pso_params=None):
    """
    Run the Enhanced PSO algorithm for a SINGLE lambda value.

    To trace the efficient frontier, call this function multiple times
    with different lambda_val values (e.g., 0.0, 0.05, ..., 1.0).

    Parameters
    ----------
    mean_returns : np.ndarray, shape (N,)
        Annualized mean return per asset.
    cov_matrix : np.ndarray, shape (N, N)
        Annualized covariance matrix.
    lambda_val : float in [0, 1]
        Risk aversion. 0 = max return, 1 = min risk.
    K : int
        Number of assets to select (cardinality).
    epsilon : float
        Minimum weight per asset if selected.
    delta : np.ndarray or float
        Maximum weight per asset (can be per-asset array or single value).
    sector_map : list of str or None
        sector_map[i] = sector name for asset i.
    sector_limits : dict or None
        {sector_name: max_fraction}.
    default_sector_limit : float
        Default max for sectors not in sector_limits.
    transaction_cost : float
        Broker fee rate.
    pso_params : dict or None
        PSO hyperparameters. If None, uses defaults from config.py.

    Returns
    -------
    result : dict
        Contains: best weights, fitness, metrics, convergence history.
    """
    N = len(mean_returns)

    # --- Load PSO parameters (use defaults if not provided) ---
    if pso_params is None:
        from config import PSO_PARAMS
        pso_params = PSO_PARAMS

    swarm_size      = pso_params.get("swarm_size", 50)
    max_iterations  = pso_params.get("max_iterations", 500)
    w_max           = pso_params.get("w_max", 0.9)
    w_min           = pso_params.get("w_min", 0.4)
    c1_max          = pso_params.get("c1_max", 2.5)
    c1_min          = pso_params.get("c1_min", 0.5)
    c2_min          = pso_params.get("c2_min", 0.5)
    c2_max          = pso_params.get("c2_max", 2.5)
    v_max           = pso_params.get("v_max", 0.3)
    p_mutation      = pso_params.get("p_mutation", 0.05)
    mutation_scale  = pso_params.get("mutation_scale", 0.1)
    reset_interval  = pso_params.get("reset_interval", 50)
    reset_fraction  = pso_params.get("reset_fraction", 0.20)
    stagnation_limit = pso_params.get("stagnation_limit", 50)

    # --- Repair helper (shortcut to avoid repeating all arguments) ---
    def repair(w):
        return repair_particle(w, K, epsilon, delta,
                               sector_map, sector_limits,
                               default_sector_limit)

    # =====================================================================
    # PHASE 1: INITIALIZATION (Section 4.3 of Final Plan V2)
    # =====================================================================
    # 80% random feasible + 10% equal-weight + 10% max-return heuristic
    particles = np.zeros((swarm_size, N))
    velocities = np.zeros((swarm_size, N))

    n_random = int(0.80 * swarm_size)   # 40 particles (if swarm=50)
    n_equal  = int(0.10 * swarm_size)   # 5 particles
    n_greedy = swarm_size - n_random - n_equal  # 5 particles

    # --- 80% Random feasible ---
    for i in range(n_random):
        particles[i] = generate_random_feasible(
            N, K, epsilon, delta, sector_map, sector_limits,
            default_sector_limit)

    # --- 10% Equal weight ---
    for i in range(n_random, n_random + n_equal):
        particles[i] = generate_equal_weight(
            N, K, epsilon, delta, sector_map, sector_limits,
            default_sector_limit)

    # --- 10% Max return heuristic ---
    for i in range(n_random + n_equal, swarm_size):
        particles[i] = generate_max_return(
            N, K, epsilon, delta, mean_returns, sector_map,
            sector_limits, default_sector_limit)

    # --- Evaluate initial fitness ---
    fitness_values = np.array([
        evaluate_fitness(particles[i], mean_returns, cov_matrix,
                         lambda_val, transaction_cost)
        for i in range(swarm_size)
    ])

    # --- Initialize personal bests ---
    pbest = particles.copy()
    pbest_fitness = fitness_values.copy()

    # --- Initialize global best ---
    gbest_idx = np.argmin(fitness_values)
    gbest = particles[gbest_idx].copy()
    gbest_fitness = fitness_values[gbest_idx]

    # --- Convergence tracking ---
    convergence_history = [gbest_fitness]
    stagnation_counter = 0

    # =====================================================================
    # PHASE 2: MAIN LOOP (Section 4.4–4.7 of Final Plan V2)
    # =====================================================================
    for t in range(1, max_iterations + 1):

        # --- Compute adaptive parameters (LDW + TVAC) ---
        progress = t / max_iterations  # 0.0 → 1.0

        # Inertia weight: decreases linearly (explore early, exploit late)
        w = w_max - (w_max - w_min) * progress

        # Cognitive coefficient: decreases (trust own experience less over time)
        c1 = c1_max - (c1_max - c1_min) * progress

        # Social coefficient: increases (follow the swarm more over time)
        c2 = c2_min + (c2_max - c2_min) * progress

        # --- Update each particle ---
        for i in range(swarm_size):

            # --- Velocity Update ---
            # v = w·v + c1·r1·(pBest − x) + c2·r2·(gBest − x)
            r1 = np.random.random(N)  # Random vector [0, 1] per dimension
            r2 = np.random.random(N)

            velocities[i] = (w * velocities[i]
                             + c1 * r1 * (pbest[i] - particles[i])
                             + c2 * r2 * (gbest - particles[i]))

            # --- Velocity Clamping ---
            # Prevent particles from moving too fast
            velocities[i] = np.clip(velocities[i], -v_max, v_max)

            # --- Position Update ---
            particles[i] = particles[i] + velocities[i]

            # --- Cauchy Mutation (5% probability) ---
            # Heavy-tailed perturbation to escape local optima
            # Critical for cardinality constraint (discrete search islands)
            if np.random.random() < p_mutation:
                active = np.where(particles[i] > 1e-10)[0]
                if len(active) >= 3:
                    dims = np.random.choice(active, size=3, replace=False)
                else:
                    dims = active
                for d in dims:
                    # Cauchy distribution has heavier tails than Gaussian
                    # → occasional large jumps between asset combinations
                    particles[i][d] += np.random.standard_cauchy() * mutation_scale

            # --- REPAIR CONSTRAINTS ---
            # This is the core of the algorithm: after every update,
            # fix the particle so it represents a valid portfolio
            particles[i] = repair(particles[i])

            # --- Evaluate Fitness ---
            fitness_values[i] = evaluate_fitness(
                particles[i], mean_returns, cov_matrix,
                lambda_val, transaction_cost)

            # --- Update Personal Best ---
            if fitness_values[i] < pbest_fitness[i]:
                pbest[i] = particles[i].copy()
                pbest_fitness[i] = fitness_values[i]

            # --- Update Global Best ---
            if fitness_values[i] < gbest_fitness:
                gbest = particles[i].copy()
                gbest_fitness = fitness_values[i]
                stagnation_counter = 0  # Reset: we found improvement

        # --- Worst Particle Reset (every reset_interval iterations) ---
        # Recycle stagnant particles with fresh random ones
        if t % reset_interval == 0:
            n_reset = int(reset_fraction * swarm_size)
            # Find the worst-performing particles
            worst_indices = np.argsort(fitness_values)[-n_reset:]

            for idx in worst_indices:
                particles[idx] = generate_random_feasible(
                    N, K, epsilon, delta, sector_map, sector_limits,
                    default_sector_limit)
                velocities[idx] = np.zeros(N)
                fitness_values[idx] = evaluate_fitness(
                    particles[idx], mean_returns, cov_matrix,
                    lambda_val, transaction_cost)
                # NOTE: We do NOT reset pBest — the particle keeps its
                # memory of the best position it ever visited

        # --- Track convergence ---
        convergence_history.append(gbest_fitness)
        stagnation_counter += 1

        # --- Check stagnation stopping criterion ---
        if stagnation_counter >= stagnation_limit:
            break

    # =====================================================================
    # PHASE 3: OUTPUT
    # =====================================================================
    return {
        "weights": gbest,
        "fitness": gbest_fitness,
        "lambda": lambda_val,
        "iterations": t,
        "history": convergence_history,
    }


def run_efficient_frontier(mean_returns, cov_matrix, lambda_values, K,
                           epsilon, delta, sector_map=None,
                           sector_limits=None, default_sector_limit=0.20,
                           transaction_cost=0.001, pso_params=None,
                           verbose=True):
    """
    Trace the Efficient Frontier by running PSO for multiple lambda values.

    Parameters
    ----------
    lambda_values : list of float
        List of λ values (e.g., [0.0, 0.05, 0.10, ..., 1.0]).
    verbose : bool
        If True, print progress.
    (other parameters: same as run_pso)

    Returns
    -------
    frontier_results : list of dict
        One result dict per lambda value, each containing weights,
        fitness, metrics, and convergence history.
    """
    from fitness import compute_portfolio_metrics

    frontier_results = []

    for idx, lam in enumerate(lambda_values):
        if verbose:
            print(f"  Running λ = {lam:.2f}  ({idx + 1}/{len(lambda_values)})...",
                  end="", flush=True)

        # Run PSO for this lambda
        result = run_pso(
            mean_returns, cov_matrix, lam, K, epsilon, delta,
            sector_map, sector_limits, default_sector_limit,
            transaction_cost, pso_params)

        # Compute detailed metrics for the best portfolio found
        metrics = compute_portfolio_metrics(
            result["weights"], mean_returns, cov_matrix,
            transaction_cost)

        # Merge result + metrics into one dict
        result.update(metrics)

        frontier_results.append(result)

        if verbose:
            print(f"  done (iter={result['iterations']}, "
                  f"return={metrics['return']:.4f}, "
                  f"risk={metrics['variance']:.6f}, "
                  f"sharpe={metrics['sharpe']:.3f})")

    return frontier_results
