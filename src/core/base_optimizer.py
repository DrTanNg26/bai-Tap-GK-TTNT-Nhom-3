from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Tuple
from src.core.base_problem import BaseProblem


@dataclass
class OptimizationResult:
    """Standardized output structure for all optimization runs."""
    algorithm_name: str
    problem_name: str
    best_solution: Any
    best_fitness: float
    history: List[Tuple[int, float]] = field(default_factory=list)  # (NFE, best_so_far)
    nfe_used: int = 0
    cpu_time_sec: float = 0.0
    seed: int = 42


class BaseOptimizer(ABC):
    """Abstract base class for all metaheuristic optimization algorithms."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def optimize(self, problem: BaseProblem, max_nfe: int, seed: int) -> OptimizationResult:
        """Runs the optimization algorithm within the given NFE budget and seed."""
        pass
