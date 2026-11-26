import time
import math
from typing import Optional, List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult
from src.problems.tsp import TSPProblem


class SimulatedAnnealing(BaseOptimizer):
    """Simulated Annealing (SA) optimizer supporting both combinatorial (TSP) and continuous problems.
    
    Supports 3 cooling schedules:
    - Geometric: T_{k+1} = alpha * T_k
    - Logarithmic: T_k = T_0 / ln(k + e)
    - Adaptive: T_{k+1} = T_k * (1 + (T_k * ln(1 + delta)) / (3 * sigma))^(-1)
    
    Supports 3 TSP move operators: 2-opt (with O(1) delta evaluation), swap, insertion.
    """

    def __init__(
        self,
        name: str = "SimulatedAnnealing",
        initial_temp: float = 1000.0,
        min_temp: float = 1e-4,
        cooling_rate: float = 0.95,
        cooling_schedule: str = "geometric",
        markov_chain_length: int = 100,
        operator: str = "2-opt"
    ):
        super().__init__(name=name)
        self.initial_temp = initial_temp
        self.min_temp = min_temp
        self.cooling_rate = cooling_rate
        self.cooling_schedule = cooling_schedule.lower()
        self.markov_chain_length = markov_chain_length
        self.operator = operator.lower()

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        is_tsp = isinstance(problem, TSPProblem)
        history: List[Tuple[int, float]] = []

        # 1. Initialize solution
        if is_tsp:
            current_sol = rng.permutation(problem.dimension)
            current_fitness = problem.evaluate(current_sol)
        else:
            lb, ub = problem.bounds
            current_sol = rng.uniform(lb, ub)
            current_fitness = problem.evaluate(current_sol)

        best_sol = current_sol.copy()
        best_fitness = current_fitness
        history.append((problem.nfe, best_fitness))

        t = self.initial_temp
        k = 1

        while t > self.min_temp and problem.nfe < max_nfe:
            chain_costs = []

            for _ in range(self.markov_chain_length):
                if problem.nfe >= max_nfe:
                    break

                if is_tsp:
                    # Combinatorial Move Generation
                    n = problem.dimension
                    i, j = sorted(rng.choice(n, size=2, replace=False))

                    if self.operator == "2-opt":
                        delta_f = problem.delta_cost_2opt(current_sol, i, j)
                        # Metropolis criterion
                        if delta_f <= 0.0 or rng.uniform(0.0, 1.0) < math.exp(-delta_f / max(t, 1e-12)):
                            current_sol = problem.apply_2opt(current_sol, i, j)
                            current_fitness += delta_f
                            # Count NFE for neighbor candidate evaluation
                            problem.nfe += 1
                        else:
                            problem.nfe += 1
                    elif self.operator == "swap":
                        delta_f = problem.delta_cost_swap(current_sol, i, j)
                        if delta_f <= 0.0 or rng.uniform(0.0, 1.0) < math.exp(-delta_f / max(t, 1e-12)):
                            current_sol = problem.apply_swap(current_sol, i, j)
                            current_fitness += delta_f
                            problem.nfe += 1
                        else:
                            problem.nfe += 1
                    else:  # insertion
                        new_sol = problem.apply_insertion(current_sol, i, j)
                        new_fitness = problem.evaluate(new_sol)
                        delta_f = new_fitness - current_fitness
                        if delta_f <= 0.0 or rng.uniform(0.0, 1.0) < math.exp(-delta_f / max(t, 1e-12)):
                            current_sol = new_sol
                            current_fitness = new_fitness
                else:
                    # Continuous Move Generation
                    lb, ub = problem.bounds
                    step_size = (ub - lb) * 0.05 * (t / self.initial_temp)
                    noise = rng.normal(0.0, step_size, size=problem.dimension)
                    candidate = np.clip(current_sol + noise, lb, ub)
                    new_fitness = problem.evaluate(candidate)
                    delta_f = new_fitness - current_fitness

                    if delta_f <= 0.0 or rng.uniform(0.0, 1.0) < math.exp(-delta_f / max(t, 1e-12)):
                        current_sol = candidate
                        current_fitness = new_fitness

                chain_costs.append(current_fitness)

                if current_fitness < best_fitness:
                    best_fitness = current_fitness
                    best_sol = current_sol.copy()

                if problem.nfe % 100 == 0 or problem.nfe >= max_nfe:
                    history.append((problem.nfe, best_fitness))

            # Temperature reduction schedule
            k += 1
            if self.cooling_schedule == "geometric":
                t *= self.cooling_rate
            elif self.cooling_schedule == "logarithmic":
                t = self.initial_temp / math.log(k + math.e)
            elif self.cooling_schedule == "adaptive":
                sigma = np.std(chain_costs) if len(chain_costs) > 1 else 1.0
                sigma = max(sigma, 1e-4)
                delta = 0.1
                factor = 1.0 + (t * math.log(1.0 + delta)) / (3.0 * sigma)
                t = t / factor
            else:
                t *= self.cooling_rate

        history.append((problem.nfe, best_fitness))
        cpu_time = time.perf_counter() - start_time

        return OptimizationResult(
            algorithm_name=self.name,
            problem_name=problem.name,
            best_solution=best_sol,
            best_fitness=float(best_fitness),
            history=history,
            nfe_used=problem.nfe,
            cpu_time_sec=cpu_time,
            seed=seed
        )
