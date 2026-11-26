import pytest
import numpy as np
from pathlib import Path

from src.problems.tsp import TSPProblem
from src.problems.continuous_sa import RastriginProblem, SphereProblem
from src.problems.benchmark_23 import get_benchmark_function, BENCHMARK_METADATA
from src.problems.fm_sound import FMSoundProblem

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "tsplib"


def test_tsplib_loading():
    tsp_path = DATA_DIR / "eil51.tsp"
    problem = TSPProblem(tsp_path, bks=426.0)
    assert problem.dimension == 51
    assert problem.dist_matrix.shape == (51, 51)
    # Check symmetry and zero diagonal
    assert np.allclose(problem.dist_matrix, problem.dist_matrix.T)
    assert np.allclose(np.diag(problem.dist_matrix), 0.0)


def test_delta_evaluation_2opt_accuracy():
    """Verifies that O(1) delta_cost_2opt exactly matches full O(N) evaluation difference."""
    tsp_path = DATA_DIR / "eil51.tsp"
    problem = TSPProblem(tsp_path)
    rng = np.random.default_rng(42)
    tour = rng.permutation(problem.dimension)
    base_cost = problem._evaluate(tour)

    # Test 200 random pairs (i, j)
    for _ in range(200):
        i, j = sorted(rng.choice(problem.dimension, size=2, replace=False))
        delta_fast = problem.delta_cost_2opt(tour, i, j)
        new_tour = problem.apply_2opt(tour, i, j)
        delta_full = problem._evaluate(new_tour) - base_cost

        assert abs(delta_fast - delta_full) < 1e-9, f"2-opt Delta mismatch at ({i}, {j}): fast={delta_fast}, full={delta_full}"


def test_delta_evaluation_swap_accuracy():
    """Verifies that O(1) delta_cost_swap exactly matches full O(N) evaluation difference."""
    tsp_path = DATA_DIR / "eil51.tsp"
    problem = TSPProblem(tsp_path)
    rng = np.random.default_rng(101)
    tour = rng.permutation(problem.dimension)
    base_cost = problem._evaluate(tour)

    for _ in range(200):
        i, j = sorted(rng.choice(problem.dimension, size=2, replace=False))
        delta_fast = problem.delta_cost_swap(tour, i, j)
        new_tour = problem.apply_swap(tour, i, j)
        delta_full = problem._evaluate(new_tour) - base_cost

        assert abs(delta_fast - delta_full) < 1e-9, f"Swap Delta mismatch at ({i}, {j}): fast={delta_fast}, full={delta_full}"


def test_fm_sound_optimum():
    """Verifies that FM sound problem evaluates to 0.0 at target parameter."""
    fm = FMSoundProblem()
    assert fm.dimension == 6
    target_theta = np.array([1.0, 5.0, 1.5, 4.8, 2.0, 4.9], dtype=np.float64)
    cost = fm.evaluate(target_theta)
    assert abs(cost - 0.0) < 1e-12
    assert fm.nfe == 1


def test_benchmark_23_evaluations():
    """Verifies basic evaluation on all 23 functions."""
    for fid in BENCHMARK_METADATA.keys():
        prob = get_benchmark_function(fid, dimension=10)
        lb, ub = prob.bounds
        mid = (lb + ub) / 2.0
        val = prob.evaluate(mid)
        assert np.isfinite(val), f"Function {fid} returned non-finite value: {val}"
        assert prob.nfe == 1
