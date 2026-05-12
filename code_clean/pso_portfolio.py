
import numpy as np
from repair import (repair_particle, generate_random_feasible,
                    generate_equal_weight, generate_max_return)
from fitness import evaluate_fitness


def run_pso(mean_returns, cov_matrix, lambda_val, K, epsilon, delta,
            sector_map=None, sector_limits=None, default_sector_limit=0.20,
            transaction_cost=0.001, pso_params=None):
    N = len(mean_returns)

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

    def repair(w):
        return repair_particle(w, K, epsilon, delta,
                               sector_map, sector_limits,
                               default_sector_limit)

    particles = np.zeros((swarm_size, N))
    velocities = np.zeros((swarm_size, N))

    n_random = int(0.80 * swarm_size)
    n_equal  = int(0.10 * swarm_size)
    n_greedy = swarm_size - n_random - n_equal

    for i in range(n_random):
        particles[i] = generate_random_feasible(
            N, K, epsilon, delta, sector_map, sector_limits,
            default_sector_limit)

    for i in range(n_random, n_random + n_equal):
        particles[i] = generate_equal_weight(
            N, K, epsilon, delta, sector_map, sector_limits,
            default_sector_limit)

    for i in range(n_random + n_equal, swarm_size):
        particles[i] = generate_max_return(
            N, K, epsilon, delta, mean_returns, sector_map,
            sector_limits, default_sector_limit)

    fitness_values = np.array([
        evaluate_fitness(particles[i], mean_returns, cov_matrix,
                         lambda_val, transaction_cost)
        for i in range(swarm_size)
    ])

    pbest = particles.copy()
    pbest_fitness = fitness_values.copy()

    gbest_idx = np.argmin(fitness_values)
    gbest = particles[gbest_idx].copy()
    gbest_fitness = fitness_values[gbest_idx]

    convergence_history = [gbest_fitness]
    stagnation_counter = 0

    for t in range(1, max_iterations + 1):

        progress = t / max_iterations

        w = w_max - (w_max - w_min) * progress

        c1 = c1_max - (c1_max - c1_min) * progress

        c2 = c2_min + (c2_max - c2_min) * progress

        for i in range(swarm_size):

            r1 = np.random.random(N)
            r2 = np.random.random(N)

            velocities[i] = (w * velocities[i]
                             + c1 * r1 * (pbest[i] - particles[i])
                             + c2 * r2 * (gbest - particles[i]))

            velocities[i] = np.clip(velocities[i], -v_max, v_max)

            particles[i] = particles[i] + velocities[i]

            if np.random.random() < p_mutation:
                active = np.where(particles[i] > 1e-10)[0]
                if len(active) >= 3:
                    dims = np.random.choice(active, size=3, replace=False)
                else:
                    dims = active
                for d in dims:
                    particles[i][d] += np.random.standard_cauchy() * mutation_scale

            particles[i] = repair(particles[i])

            fitness_values[i] = evaluate_fitness(
                particles[i], mean_returns, cov_matrix,
                lambda_val, transaction_cost)

            if fitness_values[i] < pbest_fitness[i]:
                pbest[i] = particles[i].copy()
                pbest_fitness[i] = fitness_values[i]

            if fitness_values[i] < gbest_fitness:
                gbest = particles[i].copy()
                gbest_fitness = fitness_values[i]
                stagnation_counter = 0

        if t % reset_interval == 0:
            n_reset = int(reset_fraction * swarm_size)
            worst_indices = np.argsort(fitness_values)[-n_reset:]

            for idx in worst_indices:
                particles[idx] = generate_random_feasible(
                    N, K, epsilon, delta, sector_map, sector_limits,
                    default_sector_limit)
                velocities[idx] = np.zeros(N)
                fitness_values[idx] = evaluate_fitness(
                    particles[idx], mean_returns, cov_matrix,
                    lambda_val, transaction_cost)

        convergence_history.append(gbest_fitness)
        stagnation_counter += 1

        if stagnation_counter >= stagnation_limit:
            break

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
    from fitness import compute_portfolio_metrics

    frontier_results = []

    for idx, lam in enumerate(lambda_values):
        if verbose:
            print(f"  Running λ = {lam:.2f}  ({idx + 1}/{len(lambda_values)})...",
                  end="", flush=True)

        result = run_pso(
            mean_returns, cov_matrix, lam, K, epsilon, delta,
            sector_map, sector_limits, default_sector_limit,
            transaction_cost, pso_params)

        metrics = compute_portfolio_metrics(
            result["weights"], mean_returns, cov_matrix,
            transaction_cost)

        result.update(metrics)

        frontier_results.append(result)

        if verbose:
            print(f"  done (iter={result['iterations']}, "
                  f"return={metrics['return']:.4f}, "
                  f"risk={metrics['variance']:.6f}, "
                  f"sharpe={metrics['sharpe']:.3f})")

    return frontier_results
