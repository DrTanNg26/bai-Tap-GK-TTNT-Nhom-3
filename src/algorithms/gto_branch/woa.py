import time
from typing import List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult


class WOA(BaseOptimizer):
    """Whale Optimization Algorithm (WOA) baseline algorithm.
    Ref: Mirjalili & Lewis (2016). Advances in Engineering Software.
    """

    def __init__(self, name: str = "WOA", population_size: int = 30, b: float = 1.0):
        super().__init__(name=name)
        self.pop_size = population_size
        self.b = b

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        d = problem.dimension
        lb, ub = problem.bounds
        n = self.pop_size

        history: List[Tuple[int, float]] = []

        X = rng.uniform(lb, ub, size=(n, d))
        fitness = np.zeros(n, dtype=np.float64)

        for i in range(n):
            fitness[i] = problem.evaluate(X[i])
            if problem.nfe >= max_nfe:
                break

        best_idx = np.argmin(fitness)
        leader_pos = X[best_idx].copy()
        leader_score = float(fitness[best_idx])
        history.append((problem.nfe, leader_score))

        max_iter = max(1, max_nfe // n)
        current_iter = 0

        while problem.nfe < max_nfe:
            current_iter += 1
            a = 2.0 - 2.0 * (current_iter / max_iter)  # linearly decreases from 2 to 0

            for i in range(n):
                r1 = rng.uniform(0.0, 1.0, size=d)
                r2 = rng.uniform(0.0, 1.0, size=d)
                A = 2.0 * a * r1 - a
                C = 2.0 * r2

                p = rng.uniform(0.0, 1.0)
                l = rng.uniform(-1.0, 1.0)

                if p < 0.5:
                    if np.linalg.norm(A) < 1.0:
                        D = np.abs(C * leader_pos - X[i])
                        X[i] = leader_pos - A * D
                    else:
                        rand_idx = rng.integers(0, n)
                        X_rand = X[rand_idx]
                        D = np.abs(C * X_rand - X[i])
                        X[i] = X_rand - A * D
                else:
                    distance_to_leader = np.abs(leader_pos - X[i])
                    X[i] = distance_to_leader * np.exp(self.b * l) * np.cos(2.0 * np.pi * l) + leader_pos

                X[i] = np.clip(X[i], lb, ub)

            for i in range(n):
                if problem.nfe >= max_nfe:
                    break
                fit = problem.evaluate(X[i])
                if fit < leader_score:
                    leader_score = float(fit)
                    leader_pos = X[i].copy()

            history.append((problem.nfe, leader_score))

        history.append((problem.nfe, leader_score))
        cpu_time = time.perf_counter() - start_time

        return OptimizationResult(
            algorithm_name=self.name,
            problem_name=problem.name,
            best_solution=leader_pos,
            best_fitness=leader_score,
            history=history,
            nfe_used=problem.nfe,
            cpu_time_sec=cpu_time,
            seed=seed
        )
