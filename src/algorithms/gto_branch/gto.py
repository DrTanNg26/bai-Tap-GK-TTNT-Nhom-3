import time
from typing import List, Tuple
import numpy as np

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult


class GorillaTroopsOptimizer(BaseOptimizer):
    """Artificial Gorilla Troops Optimizer (GTO).
    
    Ref: Abdollahzadeh, Gharehchopogh, & Mirjalili (2021).
         'Artificial gorilla troops optimizer: a new nature-inspired metaheuristic approach
          for global optimization.' International Journal of Intelligent Systems, 36(10).
    """

    def __init__(
        self,
        name: str = "GTO",
        population_size: int = 30,
        p: float = 0.03,
        beta: float = 3.0,
        w: float = 0.8
    ):
        super().__init__(name=name)
        self.pop_size = population_size
        self.p = p
        self.beta = beta
        self.w = w

    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        start_time = time.perf_counter()
        rng = np.random.default_rng(seed)
        problem.reset_nfe()

        d = problem.dimension
        lb, ub = problem.bounds
        n = self.pop_size

        history: List[Tuple[int, float]] = []

        # Initialize population
        X = rng.uniform(lb, ub, size=(n, d))
        fitness = np.zeros(n, dtype=np.float64)

        for i in range(n):
            fitness[i] = problem.evaluate(X[i])
            if problem.nfe >= max_nfe:
                break

        best_idx = np.argmin(fitness)
        silverback = X[best_idx].copy()
        best_fitness = float(fitness[best_idx])
        history.append((problem.nfe, best_fitness))

        # Estimate maximum iterations from NFE budget (each iteration evaluates ~2*N candidates)
        max_iter = max(1, max_nfe // (2 * n))
        current_iter = 0

        while problem.nfe < max_nfe:
            current_iter += 1
            progress = min(1.0, current_iter / max_iter)

            # Parameter C calculation (always non-negative)
            r1 = rng.uniform(0.0, 1.0)
            F = np.cos(2.0 * r1) + 1.0
            C = max(0.0, F * (1.0 - progress))

            # Parameter L calculation
            l = rng.uniform(-1.0, 1.0)
            L = C * l

            # ==============================================================
            # PHASE 1: EXPLORATION
            # ==============================================================
            GX = np.zeros_like(X)

            for i in range(n):
                rand_val = rng.uniform(0.0, 1.0)

                if rand_val < self.p:
                    # Strategy 1: Migrate to unknown location
                    GX[i] = rng.uniform(lb, ub)
                elif rand_val >= 0.5:
                    # Strategy 2: Movement toward another gorilla
                    r_idx = rng.integers(0, n)
                    if C > 1e-12:
                        Z = rng.uniform(-C, C, size=d)
                    else:
                        Z = np.zeros(d, dtype=np.float64)
                    H = Z * X[i]
                    r2 = rng.uniform(0.0, 1.0)
                    GX[i] = (r2 - C) * X[r_idx] + L * H
                else:
                    # Strategy 3: Migrate to known location
                    r3 = rng.uniform(0.0, 1.0)
                    r_idx = rng.integers(0, n)
                    GX[i] = X[i] - L * (L * (X[i] - X[r_idx]) + r3 * (X[i] - X[r_idx]))

                # Boundary clamping
                GX[i] = np.clip(GX[i], lb, ub)

            # Evaluate Exploration Candidates
            for i in range(n):
                if problem.nfe >= max_nfe:
                    break
                f_candidate = problem.evaluate(GX[i])
                if f_candidate < fitness[i]:
                    fitness[i] = f_candidate
                    X[i] = GX[i].copy()

            # Update Silverback
            min_idx = np.argmin(fitness)
            if fitness[min_idx] < best_fitness:
                best_fitness = float(fitness[min_idx])
                silverback = X[min_idx].copy()

            history.append((problem.nfe, best_fitness))
            if problem.nfe >= max_nfe:
                break

            # ==============================================================
            # PHASE 2: EXPLOITATION
            # ==============================================================
            GX = np.zeros_like(X)

            if C >= self.w:
                # Strategy 1: Follow the silverback
                g = 2.0**L
                mean_pos = np.mean(X, axis=0)
                M = np.abs(mean_pos)**g
                for i in range(n):
                    GX[i] = L * M * (X[i] - silverback) + X[i]
                    GX[i] = np.clip(GX[i], lb, ub)
            else:
                # Strategy 2: Compete for adult females
                for i in range(n):
                    Q = 2.0 * rng.uniform(0.0, 1.0) - 1.0
                    r4 = rng.uniform(0.0, 1.0)
                    if r4 >= 0.5:
                        E = rng.standard_normal(size=d)
                    else:
                        E = rng.uniform(0.0, 1.0, size=d)
                    A = self.beta * E
                    GX[i] = silverback - (silverback * Q - X[i] * Q) * A
                    GX[i] = np.clip(GX[i], lb, ub)

            # Evaluate Exploitation Candidates
            for i in range(n):
                if problem.nfe >= max_nfe:
                    break
                f_candidate = problem.evaluate(GX[i])
                if f_candidate < fitness[i]:
                    fitness[i] = f_candidate
                    X[i] = GX[i].copy()

            # Update Silverback
            min_idx = np.argmin(fitness)
            if fitness[min_idx] < best_fitness:
                best_fitness = float(fitness[min_idx])
                silverback = X[min_idx].copy()

            history.append((problem.nfe, best_fitness))

        history.append((problem.nfe, best_fitness))
        cpu_time = time.perf_counter() - start_time

        return OptimizationResult(
            algorithm_name=self.name,
            problem_name=problem.name,
            best_solution=silverback,
            best_fitness=best_fitness,
            history=history,
            nfe_used=problem.nfe,
            cpu_time_sec=cpu_time,
            seed=seed
        )
