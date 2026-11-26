import time
from typing import List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult


class PSO(BaseOptimizer):
    """Particle Swarm Optimization (PSO) baseline algorithm."""

    def __init__(
        self,
        name: str = "PSO",
        population_size: int = 30,
        w: float = 0.729,
        c1: float = 1.49445,
        c2: float = 1.49445
    ):
        super().__init__(name=name)
        self.pop_size = population_size
        self.w = w
        self.c1 = c1
        self.c2 = c2

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        d = problem.dimension
        lb, ub = problem.bounds
        n = self.pop_size

        history: List[Tuple[int, float]] = []

        X = rng.uniform(lb, ub, size=(n, d))
        V = rng.uniform(-(ub - lb) * 0.1, (ub - lb) * 0.1, size=(n, d))

        pbest = X.copy()
        pbest_fit = np.full(n, np.inf, dtype=np.float64)

        for i in range(n):
            pbest_fit[i] = problem.evaluate(X[i])
            if problem.nfe >= max_nfe:
                break

        gbest_idx = np.argmin(pbest_fit)
        gbest = pbest[gbest_idx].copy()
        gbest_fit = float(pbest_fit[gbest_idx])
        history.append((problem.nfe, gbest_fit))

        while problem.nfe < max_nfe:
            r1 = rng.uniform(0.0, 1.0, size=(n, d))
            r2 = rng.uniform(0.0, 1.0, size=(n, d))

            # Velocity update
            V = self.w * V + self.c1 * r1 * (pbest - X) + self.c2 * r2 * (gbest - X)
            # Velocity clamping
            v_max = (ub - lb) * 0.2
            V = np.clip(V, -v_max, v_max)

            # Position update
            X = np.clip(X + V, lb, ub)

            for i in range(n):
                if problem.nfe >= max_nfe:
                    break
                fit = problem.evaluate(X[i])
                if fit < pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest[i] = X[i].copy()
                    if fit < gbest_fit:
                        gbest_fit = float(fit)
                        gbest = X[i].copy()

            history.append((problem.nfe, gbest_fit))

        history.append((problem.nfe, gbest_fit))
        cpu_time = time.perf_counter() - start_time

        return OptimizationResult(
            algorithm_name=self.name,
            problem_name=problem.name,
            best_solution=gbest,
            best_fitness=gbest_fit,
            history=history,
            nfe_used=problem.nfe,
            cpu_time_sec=cpu_time,
            seed=seed
        )
