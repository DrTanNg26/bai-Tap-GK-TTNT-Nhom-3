import time
from typing import List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult
from src.problems.tsp import TSPProblem


class HillClimbing(BaseOptimizer):
    """Hill Climbing (Stochastic Local Search) baseline algorithm.
    Only accepts non-worsening moves (greedy improvement). Easily traps in local minima.
    """

    def __init__(self, name: str = "HillClimbing", operator: str = "2-opt"):
        super().__init__(name=name)
        self.operator = operator.lower()

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        is_tsp = isinstance(problem, TSPProblem)
        history: List[Tuple[int, float]] = []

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

        while problem.nfe < max_nfe:
            if is_tsp:
                n = problem.dimension
                i, j = sorted(rng.choice(n, size=2, replace=False))

                if self.operator == "2-opt":
                    delta_f = problem.delta_cost_2opt(current_sol, i, j)
                    problem.nfe += 1
                    if delta_f < 0.0:  # Only accept strictly improving move
                        current_sol = problem.apply_2opt(current_sol, i, j)
                        current_fitness += delta_f
                elif self.operator == "swap":
                    delta_f = problem.delta_cost_swap(current_sol, i, j)
                    problem.nfe += 1
                    if delta_f < 0.0:
                        current_sol = problem.apply_swap(current_sol, i, j)
                        current_fitness += delta_f
                else:  # insertion
                    new_sol = problem.apply_insertion(current_sol, i, j)
                    new_fitness = problem.evaluate(new_sol)
                    if new_fitness < current_fitness:
                        current_sol = new_sol
                        current_fitness = new_fitness
            else:
                lb, ub = problem.bounds
                step = (ub - lb) * 0.01
                noise = rng.normal(0.0, step, size=problem.dimension)
                candidate = np.clip(current_sol + noise, lb, ub)
                new_fitness = problem.evaluate(candidate)
                if new_fitness < current_fitness:
                    current_sol = candidate
                    current_fitness = new_fitness

            if current_fitness < best_fitness:
                best_fitness = current_fitness
                best_sol = current_sol.copy()

            if problem.nfe % 100 == 0 or problem.nfe >= max_nfe:
                history.append((problem.nfe, best_fitness))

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
