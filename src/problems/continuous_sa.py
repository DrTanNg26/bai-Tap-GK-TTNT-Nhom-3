import numpy as np
from src.core.base_problem import BaseProblem


class RastriginProblem(BaseProblem):
    """Rastrigin function: highly multimodal with many regular local minima.
    f(x) = 10*D + sum(x_i^2 - 10*cos(2*pi*x_i)), x_i in [-5.12, 5.12], f(x*) = 0 at x* = 0.
    """

    def __init__(self, dimension: int = 10):
        lb = np.full(dimension, -5.12, dtype=np.float64)
        ub = np.full(dimension, 5.12, dtype=np.float64)
        super().__init__(name="Rastrigin", dimension=dimension, bounds=(lb, ub), bks=0.0)

    def _evaluate(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        d = len(x)
        return float(10.0 * d + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


class SphereProblem(BaseProblem):
    """Sphere function: smooth, convex, unimodal function.
    f(x) = sum(x_i^2), x_i in [-100, 100], f(x*) = 0 at x* = 0.
    """

    def __init__(self, dimension: int = 10):
        lb = np.full(dimension, -100.0, dtype=np.float64)
        ub = np.full(dimension, 100.0, dtype=np.float64)
        super().__init__(name="Sphere", dimension=dimension, bounds=(lb, ub), bks=0.0)

    def _evaluate(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(np.sum(x**2))
