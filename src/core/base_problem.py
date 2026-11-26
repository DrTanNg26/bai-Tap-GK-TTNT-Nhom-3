from abc import ABC, abstractmethod
from typing import Optional, Tuple, Any
import numpy as np


class BaseProblem(ABC):
    """Abstract base class for all optimization problems."""

    def __init__(
        self,
        name: str,
        dimension: int,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        bks: Optional[float] = None
    ):
        self.name = name
        self.dimension = dimension
        self.bounds = bounds
        self.bks = bks
        self.nfe: int = 0  # Number of Function Evaluations counter

    def reset_nfe(self) -> None:
        """Reset the evaluation counter."""
        self.nfe = 0

    def evaluate(self, solution: Any) -> float:
        """Evaluates a solution and automatically increments the NFE counter."""
        self.nfe += 1
        return self._evaluate(solution)

    @abstractmethod
    def _evaluate(self, solution: Any) -> float:
        """Internal evaluation logic to be implemented by concrete problems."""
        pass
