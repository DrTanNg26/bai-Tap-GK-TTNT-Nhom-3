from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy import stats

from src.core.base_optimizer import OptimizationResult


def compute_statistics(
    results: List[OptimizationResult],
    bks: Optional[float] = None
) -> Dict[str, Any]:
    """Computes descriptive statistics for a list of runs."""
    fitnesses = [r.best_fitness for r in results]
    times = [r.cpu_time_sec for r in results]
    nfes = [r.nfe_used for r in results]

    best_val = float(np.min(fitnesses))
    mean_val = float(np.mean(fitnesses))
    worst_val = float(np.max(fitnesses))
    std_val = float(np.std(fitnesses))
    avg_time = float(np.mean(times))
    avg_nfe = float(np.mean(nfes))

    gap_pct = None
    if bks is not None and bks != 0.0:
        gap_pct = float(((mean_val - bks) / abs(bks)) * 100.0)
    elif bks == 0.0:
        gap_pct = float(mean_val)

    return {
        "best": best_val,
        "mean": mean_val,
        "worst": worst_val,
        "std": std_val,
        "avg_time_sec": avg_time,
        "avg_nfe": avg_nfe,
        "gap_pct": gap_pct
    }


def compare_wilcoxon(
    results_a: List[OptimizationResult],
    results_b: List[OptimizationResult]
) -> Dict[str, Any]:
    """Performs Wilcoxon rank-sum (Mann-Whitney U) test between two sets of runs."""
    vals_a = [r.best_fitness for r in results_a]
    vals_b = [r.best_fitness for r in results_b]

    # Handle identical lists
    if np.allclose(vals_a, vals_b):
        return {"stat": 0.0, "p_value": 1.0, "significant": False}

    try:
        stat, p_val = stats.ranksums(vals_a, vals_b)
        return {
            "stat": float(stat),
            "p_value": float(p_val),
            "significant": bool(p_val < 0.05)
        }
    except Exception:
        return {"stat": 0.0, "p_value": 1.0, "significant": False}


def build_summary_table(
    suite_results: Dict[str, Dict[str, List[OptimizationResult]]],
    bks_dict: Optional[Dict[str, float]] = None,
    export_csv: Optional[Path] = None,
    export_excel: Optional[Path] = None
) -> pd.DataFrame:
    """Builds a comprehensive summary table across problems and algorithms."""
    rows = []
    bks_dict = bks_dict or {}

    for prob_name, opt_dict in suite_results.items():
        bks = bks_dict.get(prob_name)
        for opt_name, run_list in opt_dict.items():
            stats_dict = compute_statistics(run_list, bks=bks)
            row = {
                "Problem": prob_name,
                "Algorithm": opt_name,
                "Runs": len(run_list),
                "Best": stats_dict["best"],
                "Mean": stats_dict["mean"],
                "Worst": stats_dict["worst"],
                "Std": stats_dict["std"],
                "Gap %": stats_dict["gap_pct"] if stats_dict["gap_pct"] is not None else "N/A",
                "Avg Time (s)": round(stats_dict["avg_time_sec"], 3),
                "Avg NFE": stats_dict["avg_nfe"]
            }
            rows.append(row)

    df = pd.DataFrame(rows)

    if export_csv:
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(export_csv, index=False, encoding="utf-8-sig")

    if export_excel:
        export_excel.parent.mkdir(parents=True, exist_ok=True)
        df.to_excel(export_excel, index=False)

    return df
