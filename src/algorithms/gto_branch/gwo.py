import time
from typing import List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult


class GWO(BaseOptimizer):
    """Grey Wolf Optimizer (GWO) baseline algorithm.
    Ref: Mirjalili, Mirjalili, & Lewis (2014). Advances in Engineering Software.
    """

    def __init__(self, name: str = "GWO", population_size: int = 30):
        super().__init__(name=name)
        self.pop_size = population_size

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        d = problem.dimension
        lb, ub = problem.bounds
        n = self.pop_size

        history: List[Tuple[int, float]] = []

        # Population
        X = rng.uniform(lb, ub, size=(n, d))
        fitness = np.zeros(n, dtype=np.float64)

        for i in range(n):
            fitness[i] = problem.evaluate(X[i])
            if problem.nfe >= max_nfe:
                break

        # Alpha, Beta, Delta leaders
        sorted_indices = np.argsort(fitness)
        alpha_pos = X[sorted_indices[0]].copy()
        alpha_score = float(fitness[sorted_indices[0]])
        beta_pos = X[sorted_indices[1]].copy()
        beta_score = float(fitness[sorted_indices[1]])
        delta_pos = X[sorted_indices[2]].copy()
        delta_score = float(fitness[sorted_indices[2]])

        history.append((problem.nfe, alpha_score))
        max_iter = max(1, max_nfe // n)
        current_iter = 0

        while problem.nfe < max_nfe:
            current_iter += 1
            a = 2.0 - 2.0 * (current_iter / max_iter)  # linearly decreases from 2 to 0

            for i in range(n):
                r1, r2 = rng.uniform(0.0, 1.0, size=d), rng.uniform(0.0, 1.0, size=d)
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = np.abs(C1 * alpha_pos - X[i])
                X1 = alpha_pos - A1 * D_alpha

                r1, r2 = rng.uniform(0.0, 1.0, size=d), rng.uniform(0.0, 1.0, size=d)
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = np.abs(C2 * beta_pos - X[i])
                X2 = beta_pos - A2 * D_beta

                r1, r2 = rng.uniform(0.0, 1.0, size=d), rng.uniform(0.0, 1.0, size=d)
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = np.abs(C3 * delta_pos - X[i])
                X3 = delta_pos - A3 * D_delta

                X[i] = np.clip((X1 + X2 + X3) / 3.0, lb, ub)

            for i in range(n):
                if problem.nfe >= max_nfe:
                    break
                fit = problem.evaluate(X[i])
                fitness[i] = fit

                if fit < alpha_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()
                    beta_score = alpha_score
                    beta_pos = alpha_pos.copy()
                    alpha_score = float(fit)
                    alpha_pos = X[i].copy()
                elif fit < beta_score:
                    delta_score = beta_score
                    delta_pos = beta_pos.copy()
                    beta_score = float(fit)
                    beta_pos = X[i].copy()
                elif fit < delta_score:
                    delta_score = float(fit)
                    delta_pos = X[i].copy()

            history.append((problem.nfe, alpha_score))

        history.append((problem.nfe, alpha_score))
        cpu_time = time.perf_counter() - start_time

        return OptimizationResult(
            algorithm_name=self.name,
            problem_name=problem.name,
            best_solution=alpha_pos,
            best_fitness=alpha_score,
            history=history,
            nfe_used=problem.nfe,
            cpu_time_sec=cpu_time,
            seed=seed
        )
