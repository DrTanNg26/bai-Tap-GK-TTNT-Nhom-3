import numpy as np
from typing import Dict, Any, Tuple
from src.core.base_problem import BaseProblem


class BenchmarkFunction(BaseProblem):
    """Encapsulates any of the classical 23 benchmark functions (F1-F23)."""

    def __init__(self, func_id: str, dimension: int = 30):
        self.func_id = func_id.upper()
        meta = BENCHMARK_METADATA.get(self.func_id)
        if not meta:
            raise ValueError(f"Unknown benchmark function: {func_id}")

        dim = meta["fixed_dim"] if meta["fixed_dim"] is not None else dimension
        lb_val, ub_val = meta["bounds"]
        if isinstance(lb_val, (list, tuple, np.ndarray)):
            lb = np.array(lb_val, dtype=np.float64)
            ub = np.array(ub_val, dtype=np.float64)
        else:
            lb = np.full(dim, lb_val, dtype=np.float64)
            ub = np.full(dim, ub_val, dtype=np.float64)

        super().__init__(
            name=f"{self.func_id}_{meta['name']}",
            dimension=dim,
            bounds=(lb, ub),
            bks=meta.get("bks", 0.0)
        )
        self.category = meta["category"]
        self._fn = meta["func"]

    def _evaluate(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float64)
        return float(self._fn(x))


# ==============================================================================
# 23 BENCHMARK FUNCTION FORMULATIONS
# ==============================================================================

def f1(x):  # Sphere
    return np.sum(x**2)

def f2(x):  # Schwefel 2.22
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def f3(x):  # Schwefel 1.2
    return np.sum(np.cumsum(x)**2)

def f4(x):  # Schwefel 2.21
    return np.max(np.abs(x))

def f5(x):  # Rosenbrock
    return np.sum(100.0 * (x[1:] - x[:-1]**2)**2 + (x[:-1] - 1.0)**2)

def f6(x):  # Step
    return np.sum(np.floor(x + 0.5)**2)

def f7(x):  # Quartic with noise
    d = len(x)
    i = np.arange(1, d + 1)
    return np.sum(i * (x**4)) + np.random.uniform(0.0, 1.0)

def f8(x):  # Schwefel 2.26
    return np.sum(-x * np.sin(np.sqrt(np.abs(x))))

def f9(x):  # Rastrigin
    return np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0)

def f10(x): # Ackley
    d = len(x)
    return -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / d)) - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / d) + 20.0 + np.e

def f11(x): # Griewank
    d = len(x)
    i = np.arange(1, d + 1)
    return np.sum(x**2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0

def _u(x, a, k, m):
    res = np.zeros_like(x)
    c1 = x > a
    c2 = x < -a
    res[c1] = k * (x[c1] - a)**m
    res[c2] = k * (-x[c2] - a)**m
    return res

def f12(x): # Generalized Penalized 1
    d = len(x)
    y = 1.0 + (x + 1.0) / 4.0
    term1 = 10.0 * (np.sin(np.pi * y[0]))**2
    term2 = np.sum((y[:-1] - 1.0)**2 * (1.0 + 10.0 * (np.sin(np.pi * y[1:]))**2))
    term3 = (y[-1] - 1.0)**2
    return (np.pi / d) * (term1 + term2 + term3) + np.sum(_u(x, 10.0, 100.0, 4.0))

def f13(x): # Generalized Penalized 2
    d = len(x)
    term1 = (np.sin(3.0 * np.pi * x[0]))**2
    term2 = np.sum((x[:-1] - 1.0)**2 * (1.0 + (np.sin(3.0 * np.pi * x[1:]))**2))
    term3 = (x[-1] - 1.0)**2 * (1.0 + (np.sin(2.0 * np.pi * x[-1]))**2)
    return 0.1 * (term1 + term2 + term3) + np.sum(_u(x, 5.0, 100.0, 4.0))

# F14 - Shekel's Foxholes (2D)
A_14 = np.array([
    [-32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32, -32, -16, 0, 16, 32],
    [-32, -32, -32, -32, -32, -16, -16, -16, -16, -16, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32]
])
def f14(x):
    j = np.arange(1, 26)
    diff = x[:2, np.newaxis] - A_14
    denom = j + np.sum(diff**6, axis=0)
    return float(1.0 / (0.002 + np.sum(1.0 / denom)))

# F15 - Kowalik (4D)
A_15 = np.array([0.1957, 0.1947, 0.1735, 0.1600, 0.0844, 0.0627, 0.0456, 0.0342, 0.0323, 0.0235, 0.0246])
B_15 = 1.0 / np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
def f15(x):
    return float(np.sum((A_15 - (x[0] * (B_15**2 + B_15 * x[1])) / (B_15**2 + B_15 * x[2] + x[3]))**2))

def f16(x): # Six-Hump Camel (2D)
    x1, x2 = x[0], x[1]
    return float(4.0 * x1**2 - 2.1 * x1**4 + (x1**6) / 3.0 + x1 * x2 - 4.0 * x2**2 + 4.0 * x2**4)

def f17(x): # Branin (2D)
    x1, x2 = x[0], x[1]
    term1 = (x2 - (5.1 / (4.0 * np.pi**2)) * x1**2 + (5.0 / np.pi) * x1 - 6.0)**2
    term2 = 10.0 * (1.0 - 1.0 / (8.0 * np.pi)) * np.cos(x1) + 10.0
    return float(term1 + term2)

def f18(x): # Goldstein-Price (2D)
    x1, x2 = x[0], x[1]
    term1 = 1.0 + (x1 + x2 + 1.0)**2 * (19.0 - 14.0 * x1 + 3.0 * x1**2 - 14.0 * x2 + 6.0 * x1 * x2 + 3.0 * x2**2)
    term2 = 30.0 + (2.0 * x1 - 3.0 * x2)**2 * (18.0 - 32.0 * x1 + 12.0 * x1**2 + 48.0 * x2 - 36.0 * x1 * x2 + 27.0 * x2**2)
    return float(term1 * term2)

# F19 - Hartman 3D
A_19 = np.array([[3.0, 10.0, 30.0], [0.1, 10.0, 35.0], [3.0, 10.0, 30.0], [0.1, 10.0, 35.0]])
C_19 = np.array([1.0, 1.2, 3.0, 3.2])
P_19 = np.array([[0.3689, 0.1170, 0.2673], [0.4699, 0.4387, 0.7470], [0.1091, 0.8732, 0.5547], [0.03815, 0.5743, 0.8828]])
def f19(x):
    diff = x - P_19
    inner = np.sum(A_19 * (diff**2), axis=1)
    return float(-np.sum(C_19 * np.exp(-inner)))

# F20 - Hartman 6D
A_20 = np.array([
    [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
    [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
    [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
    [17.0, 8.0, 0.05, 10.0, 0.1, 14.0]
])
C_20 = np.array([1.0, 1.2, 3.0, 3.2])
P_20 = np.array([
    [0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886],
    [0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991],
    [0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650],
    [0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381]
])
def f20(x):
    diff = x - P_20
    inner = np.sum(A_20 * (diff**2), axis=1)
    return float(-np.sum(C_20 * np.exp(-inner)))

# Shekel functions F21, F22, F23 (4D)
A_shekel = np.array([
    [4.0, 4.0, 4.0, 4.0],
    [1.0, 1.0, 1.0, 1.0],
    [8.0, 8.0, 8.0, 8.0],
    [6.0, 6.0, 6.0, 6.0],
    [3.0, 7.0, 3.0, 7.0],
    [2.0, 9.0, 2.0, 9.0],
    [5.0, 5.0, 3.0, 3.0],
    [8.0, 1.0, 8.0, 1.0],
    [6.0, 2.0, 6.0, 2.0],
    [7.0, 3.6, 7.0, 3.6]
])
C_shekel = np.array([0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5])

def _shekel(x, m):
    diff = x - A_shekel[:m]
    denom = np.sum(diff**2, axis=1) + C_shekel[:m]
    return float(-np.sum(1.0 / denom))

def f21(x): return _shekel(x, 5)   # Shekel 5
def f22(x): return _shekel(x, 7)   # Shekel 7
def f23(x): return _shekel(x, 10)  # Shekel 10


BENCHMARK_METADATA: Dict[str, Dict[str, Any]] = {
    "F1": {"name": "Sphere", "category": "Unimodal", "bounds": (-100.0, 100.0), "fixed_dim": None, "bks": 0.0, "func": f1},
    "F2": {"name": "Schwefel_2_22", "category": "Unimodal", "bounds": (-10.0, 10.0), "fixed_dim": None, "bks": 0.0, "func": f2},
    "F3": {"name": "Schwefel_1_2", "category": "Unimodal", "bounds": (-100.0, 100.0), "fixed_dim": None, "bks": 0.0, "func": f3},
    "F4": {"name": "Schwefel_2_21", "category": "Unimodal", "bounds": (-100.0, 100.0), "fixed_dim": None, "bks": 0.0, "func": f4},
    "F5": {"name": "Rosenbrock", "category": "Unimodal", "bounds": (-30.0, 30.0), "fixed_dim": None, "bks": 0.0, "func": f5},
    "F6": {"name": "Step", "category": "Unimodal", "bounds": (-100.0, 100.0), "fixed_dim": None, "bks": 0.0, "func": f6},
    "F7": {"name": "Quartic_Noise", "category": "Unimodal", "bounds": (-1.28, 1.28), "fixed_dim": None, "bks": 0.0, "func": f7},
    "F8": {"name": "Schwefel_2_26", "category": "Multimodal", "bounds": (-500.0, 500.0), "fixed_dim": None, "bks": -418.9829 * 30, "func": f8},
    "F9": {"name": "Rastrigin", "category": "Multimodal", "bounds": (-5.12, 5.12), "fixed_dim": None, "bks": 0.0, "func": f9},
    "F10": {"name": "Ackley", "category": "Multimodal", "bounds": (-32.0, 32.0), "fixed_dim": None, "bks": 0.0, "func": f10},
    "F11": {"name": "Griewank", "category": "Multimodal", "bounds": (-600.0, 600.0), "fixed_dim": None, "bks": 0.0, "func": f11},
    "F12": {"name": "Penalized_1", "category": "Multimodal", "bounds": (-50.0, 50.0), "fixed_dim": None, "bks": 0.0, "func": f12},
    "F13": {"name": "Penalized_2", "category": "Multimodal", "bounds": (-50.0, 50.0), "fixed_dim": None, "bks": 0.0, "func": f13},
    "F14": {"name": "Foxholes", "category": "Fixed_Multimodal", "bounds": (-65.536, 65.536), "fixed_dim": 2, "bks": 0.998, "func": f14},
    "F15": {"name": "Kowalik", "category": "Fixed_Multimodal", "bounds": (-5.0, 5.0), "fixed_dim": 4, "bks": 0.000307, "func": f15},
    "F16": {"name": "Six_Hump_Camel", "category": "Fixed_Multimodal", "bounds": (-5.0, 5.0), "fixed_dim": 2, "bks": -1.0316, "func": f16},
    "F17": {"name": "Branin", "category": "Fixed_Multimodal", "bounds": ([-5.0, 0.0], [10.0, 15.0]), "fixed_dim": 2, "bks": 0.397887, "func": f17},
    "F18": {"name": "Goldstein_Price", "category": "Fixed_Multimodal", "bounds": (-2.0, 2.0), "fixed_dim": 2, "bks": 3.0, "func": f18},
    "F19": {"name": "Hartman_3D", "category": "Fixed_Multimodal", "bounds": (0.0, 1.0), "fixed_dim": 3, "bks": -3.86278, "func": f19},
    "F20": {"name": "Hartman_6D", "category": "Fixed_Multimodal", "bounds": (0.0, 1.0), "fixed_dim": 6, "bks": -3.32237, "func": f20},
    "F21": {"name": "Shekel_5", "category": "Fixed_Multimodal", "bounds": (0.0, 10.0), "fixed_dim": 4, "bks": -10.1532, "func": f21},
    "F22": {"name": "Shekel_7", "category": "Fixed_Multimodal", "bounds": (0.0, 10.0), "fixed_dim": 4, "bks": -10.4029, "func": f22},
    "F23": {"name": "Shekel_10", "category": "Fixed_Multimodal", "bounds": (0.0, 10.0), "fixed_dim": 4, "bks": -10.5364, "func": f23},
}


def get_benchmark_function(func_id: str, dimension: int = 30) -> BenchmarkFunction:
    """Helper factory function to instantiate a benchmark problem."""
    return BenchmarkFunction(func_id=func_id, dimension=dimension)
