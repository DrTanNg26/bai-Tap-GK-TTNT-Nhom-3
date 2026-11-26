import pytest
import numpy as np
from pathlib import Path

from src.problems.tsp import TSPProblem
from src.problems.benchmark_23 import get_benchmark_function
from src.algorithms.sa_branch.sa import SimulatedAnnealing
from src.algorithms.sa_branch.hill_climbing import HillClimbing
from src.algorithms.gto_branch.gto import GorillaTroopsOptimizer
from src.algorithms.gto_branch.pso import PSO
from src.algorithms.gto_branch.gwo import GWO
from src.algorithms.gto_branch.woa import WOA

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tsplib"


def test_sa_budget_and_reproducibility():
    tsp = TSPProblem(DATA_DIR / "eil51.tsp", bks=426.0)
    sa = SimulatedAnnealing(operator="2-opt", cooling_schedule="geometric")

    res1 = sa.optimize(tsp, max_nfe=1000, seed=42)
    assert res1.nfe_used <= 1200
    assert len(res1.best_solution) == 51

    # Reproducibility check: same seed gives identical best fitness
    res2 = sa.optimize(tsp, max_nfe=1000, seed=42)
    assert abs(res1.best_fitness - res2.best_fitness) < 1e-9


def test_gto_boundary_enforcement():
    f1 = get_benchmark_function("F1", dimension=10)
    lb, ub = f1.bounds
    gto = GorillaTroopsOptimizer(population_size=15)

    res = gto.optimize(f1, max_nfe=500, seed=42)
    # Check that best solution is strictly within bounds
    assert np.all(res.best_solution >= lb - 1e-9)
    assert np.all(res.best_solution <= ub + 1e-9)
    assert res.best_fitness >= 0.0


def test_baselines_execution():
    f10 = get_benchmark_function("F10", dimension=5)
    lb, ub = f10.bounds

    pso = PSO(population_size=10)
    gwo = GWO(population_size=10)
    woa = WOA(population_size=10)

    for opt in [pso, gwo, woa]:
        res = opt.optimize(f10, max_nfe=300, seed=77)
        assert res.best_fitness is not None
        assert np.all(res.best_solution >= lb - 1e-9)
        assert np.all(res.best_solution <= ub + 1e-9)
