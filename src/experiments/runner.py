import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import yaml

from src.core.base_problem import BaseProblem
from src.core.base_optimizer import BaseOptimizer, OptimizationResult


def load_seeds(config_path: Optional[Path] = None) -> List[int]:
    """Loads 30 seeds from YAML configuration."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent.parent / "config" / "seeds.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("seeds", [42])


class ExperimentRunner:
    """Orchestrates independent stochastic runs and logs raw histories."""

    def __init__(self, output_dir: Optional[Path] = None):
        if output_dir is None:
            self.output_dir = Path(__file__).resolve().parent.parent.parent / "results" / "raw_logs"
        else:
            self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_single(
        self,
        optimizer: BaseOptimizer,
        problem: BaseProblem,
        max_nfe: int,
        seed: int
    ) -> OptimizationResult:
        """Executes a single run of an optimizer on a problem."""
        return optimizer.optimize(problem, max_nfe, seed)

    def run_suite(
        self,
        optimizers: List[BaseOptimizer],
        problems: List[BaseProblem],
        max_nfe: int,
        seeds: List[int],
        save_logs: bool = True
    ) -> Dict[str, Dict[str, List[OptimizationResult]]]:
        """Runs all optimizers on all problems across all seeds.
        
        Returns:
            results[prob_name][opt_name] = [result_seed_1, result_seed_2, ...]
        """
        results: Dict[str, Dict[str, List[OptimizationResult]]] = {}

        for prob in problems:
            results[prob.name] = {}
            for opt in optimizers:
                results[prob.name][opt.name] = []
                for seed in seeds:
                    res = self.run_single(opt, prob, max_nfe, seed)
                    results[prob.name][opt.name].append(res)

                    if save_logs:
                        log_file = self.output_dir / f"{prob.name}_{opt.name}_seed{seed}.json"
                        log_data = {
                            "algorithm": res.algorithm_name,
                            "problem": res.problem_name,
                            "best_fitness": res.best_fitness,
                            "nfe_used": res.nfe_used,
                            "cpu_time_sec": res.cpu_time_sec,
                            "seed": res.seed,
                            "history": res.history
                        }
                        with open(log_file, "w", encoding="utf-8") as f:
                            json.dump(log_data, f, indent=2)

        return results
