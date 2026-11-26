import math
from pathlib import Path
from typing import List, Tuple, Optional, Union
import numpy as np

from src.core.base_problem import BaseProblem


class TSPProblem(BaseProblem):
    """Traveling Salesperson Problem (TSP) with TSPLIB parser and O(1) delta evaluation."""

    def __init__(self, filepath_or_coords: Union[str, Path, List[Tuple[float, float]]], name: str = "TSP", bks: Optional[float] = None):
        if isinstance(filepath_or_coords, (str, Path)):
            self.filepath = Path(filepath_or_coords)
            self.coords, parsed_name = self._parse_tsplib(self.filepath)
            name = parsed_name or name
        else:
            self.filepath = None
            self.coords = np.array(filepath_or_coords, dtype=np.float64)

        num_cities = len(self.coords)
        super().__init__(name=name, dimension=num_cities, bounds=None, bks=bks)

        # Precompute distance matrix O(N^2)
        self.dist_matrix = np.zeros((num_cities, num_cities), dtype=np.float64)
        for i in range(num_cities):
            for j in range(i + 1, num_cities):
                d = math.hypot(self.coords[i, 0] - self.coords[j, 0], self.coords[i, 1] - self.coords[j, 1])
                self.dist_matrix[i, j] = d
                self.dist_matrix[j, i] = d

    def _parse_tsplib(self, path: Path) -> Tuple[np.ndarray, str]:
        coords = []
        name = path.stem
        reading_coords = False

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line == "EOF":
                    break
                if line.startswith("NAME"):
                    parts = line.split(":")
                    if len(parts) > 1:
                        name = parts[1].strip()
                elif line.startswith("NODE_COORD_SECTION"):
                    reading_coords = True
                    continue
                elif reading_coords:
                    parts = line.split()
                    if len(parts) >= 3:
                        x, y = float(parts[1]), float(parts[2])
                        coords.append((x, y))

        return np.array(coords, dtype=np.float64), name

    def _evaluate(self, tour: Union[List[int], np.ndarray]) -> float:
        """Calculates total tour length in O(N)."""
        n = self.dimension
        total_dist = 0.0
        for i in range(n):
            u = tour[i]
            v = tour[(i + 1) % n]
            total_dist += self.dist_matrix[u, v]
        return total_dist

    def delta_cost_2opt(self, tour: Union[List[int], np.ndarray], i: int, j: int) -> float:
        """Computes change in tour length if subsegment [i, j] is reversed (2-opt move) in O(1).
        
        Assumes 0 <= i < j < n.
        """
        n = self.dimension
        if i == 0 and j == n - 1:
            return 0.0

        u1 = tour[(i - 1) % n]
        u2 = tour[i]
        v1 = tour[j]
        v2 = tour[(j + 1) % n]

        # Removed edges: (u1, u2) and (v1, v2)
        # Added edges: (u1, v1) and (u2, v2)
        delta = (
            self.dist_matrix[u1, v1] + self.dist_matrix[u2, v2]
            - self.dist_matrix[u1, u2] - self.dist_matrix[v1, v2]
        )
        return float(delta)

    def apply_2opt(self, tour: np.ndarray, i: int, j: int) -> np.ndarray:
        """Returns new tour with subsegment [i, j] reversed."""
        new_tour = tour.copy()
        new_tour[i:j + 1] = new_tour[i:j + 1][::-1]
        return new_tour

    def delta_cost_swap(self, tour: Union[List[int], np.ndarray], i: int, j: int) -> float:
        """Computes change in tour length if cities at i and j are swapped in O(1)."""
        if i == j:
            return 0.0
        if i > j:
            i, j = j, i
            
        n = self.dimension
        # If exchanging only 2 cities in whole tour
        if n <= 3:
            # Full eval for tiny tours
            new_tour = list(tour)
            new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
            return self._evaluate(new_tour) - self._evaluate(tour)

        prev_i, next_i = (i - 1) % n, (i + 1) % n
        prev_j, next_j = (j - 1) % n, (j + 1) % n

        # Special case: adjacent elements
        if next_i == j:
            # tour: ... prev_i -> i -> j -> next_j ...
            old_edges = (
                self.dist_matrix[tour[prev_i], tour[i]]
                + self.dist_matrix[tour[i], tour[j]]
                + self.dist_matrix[tour[j], tour[next_j]]
            )
            new_edges = (
                self.dist_matrix[tour[prev_i], tour[j]]
                + self.dist_matrix[tour[j], tour[i]]
                + self.dist_matrix[tour[i], tour[next_j]]
            )
            return float(new_edges - old_edges)
        elif next_j == i:
            # wrap-around adjacent (i=0, j=n-1)
            old_edges = (
                self.dist_matrix[tour[prev_j], tour[j]]
                + self.dist_matrix[tour[j], tour[i]]
                + self.dist_matrix[tour[i], tour[next_i]]
            )
            new_edges = (
                self.dist_matrix[tour[prev_j], tour[i]]
                + self.dist_matrix[tour[i], tour[j]]
                + self.dist_matrix[tour[j], tour[next_i]]
            )
            return float(new_edges - old_edges)
        else:
            # Non-adjacent elements
            old_edges = (
                self.dist_matrix[tour[prev_i], tour[i]]
                + self.dist_matrix[tour[i], tour[next_i]]
                + self.dist_matrix[tour[prev_j], tour[j]]
                + self.dist_matrix[tour[j], tour[next_j]]
            )
            new_edges = (
                self.dist_matrix[tour[prev_i], tour[j]]
                + self.dist_matrix[tour[j], tour[next_i]]
                + self.dist_matrix[tour[prev_j], tour[i]]
                + self.dist_matrix[tour[i], tour[next_j]]
            )
            return float(new_edges - old_edges)

    def apply_swap(self, tour: np.ndarray, i: int, j: int) -> np.ndarray:
        """Returns new tour with cities at i and j swapped."""
        new_tour = tour.copy()
        new_tour[i], new_tour[j] = new_tour[j], new_tour[i]
        return new_tour

    def apply_insertion(self, tour: np.ndarray, i: int, j: int) -> np.ndarray:
        """Removes city at i and inserts it at position j."""
        new_tour = list(tour)
        val = new_tour.pop(i)
        new_tour.insert(j, val)
        return np.array(new_tour, dtype=int)
