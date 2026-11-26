from pathlib import Path
from typing import List, Dict, Optional, Union
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.core.base_optimizer import OptimizationResult
from src.problems.tsp import TSPProblem

# Coherent scientific palette aligned with UI/UX Pro Max Cobalt Blue & Amber system
CHART_PALETTE = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED"]


def setup_plot_style():
    """Sets clean, publication-grade chart aesthetics."""
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.alpha": 0.7,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 10,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF"
    })


def plot_convergence_curves(
    results_by_algo: Dict[str, List[OptimizationResult]],
    problem_name: str,
    log_scale: bool = False,
    save_path: Optional[Path] = None,
    dpi: int = 300
) -> plt.Figure:
    """Plots mean convergence curves with std shade across multiple runs."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    for idx, (algo_name, runs) in enumerate(results_by_algo.items()):
        color = CHART_PALETTE[idx % len(CHART_PALETTE)]
        all_nfes = []
        for r in runs:
            all_nfes.extend([pt[0] for pt in r.history])
        min_nfe, max_nfe = min(all_nfes), max(all_nfes)
        common_grid = np.linspace(min_nfe, max_nfe, 150)

        interpolated_runs = []
        for r in runs:
            x_pts = [pt[0] for pt in r.history]
            y_pts = [pt[1] for pt in r.history]
            x_uniq, idxs = np.unique(x_pts, return_index=True)
            y_uniq = np.array(y_pts)[idxs]
            interp_y = np.interp(common_grid, x_uniq, y_uniq)
            interpolated_runs.append(interp_y)

        interpolated_runs = np.array(interpolated_runs)
        mean_curve = np.mean(interpolated_runs, axis=0)
        std_curve = np.std(interpolated_runs, axis=0)

        ax.plot(common_grid, mean_curve, label=algo_name, color=color, linewidth=2.2)
        if len(runs) > 1:
            ax.fill_between(common_grid, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.14)

    ax.set_title(f"Đường cong hội tụ trên {problem_name}", fontweight="bold", pad=10, color="#0F172A")
    ax.set_xlabel("Số lần đánh giá hàm mục tiêu (NFE)", color="#334155")
    ax.set_ylabel("Giá trị tốt nhất", color="#334155")
    if log_scale:
        ax.set_yscale("log")
    ax.legend(loc="best", frameon=True, edgecolor="#E2E8F0", facecolor="#FFFFFF")
    sns.despine(ax=ax)
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig


def plot_boxplot(
    results_by_algo: Dict[str, List[OptimizationResult]],
    problem_name: str,
    log_scale: bool = False,
    save_path: Optional[Path] = None,
    dpi: int = 300
) -> plt.Figure:
    """Plots boxplot comparing final solution distributions across independent runs."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.8))

    data = []
    labels = []
    for algo_name, runs in results_by_algo.items():
        data.append([r.best_fitness for r in runs])
        labels.append(algo_name)

    box = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        medianprops={"color": "#0F172A", "linewidth": 1.6},
        meanprops={"marker": "o", "markerfacecolor": "#DC2626", "markeredgecolor": "#FFFFFF", "markersize": 6}
    )

    for idx, patch in enumerate(box["boxes"]):
        color = CHART_PALETTE[idx % len(CHART_PALETTE)]
        patch.set_facecolor(color)
        patch.set_alpha(0.32)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4)

    ax.set_title(f"Phân bố nghiệm trên {problem_name}", fontweight="bold", pad=10, color="#0F172A")
    ax.set_ylabel("Giá trị hàm mục tiêu", color="#334155")
    if log_scale:
        ax.set_yscale("log")
    sns.despine(ax=ax)
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig


def plot_tsp_tour(
    tsp_problem: TSPProblem,
    tour: Union[List[int], np.ndarray],
    title: str = "Lộ trình TSP",
    tour_cost: Optional[float] = None,
    save_path: Optional[Path] = None,
    dpi: int = 300
) -> plt.Figure:
    """Plots a 2D closed polygon tour of the TSP solution."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    coords = tsp_problem.coords
    tour_coords = coords[list(tour) + [tour[0]]]

    ax.plot(tour_coords[:, 0], tour_coords[:, 1], color="#2563EB", linewidth=1.7, linestyle="-", zorder=2, label="Lộ trình")
    ax.scatter(coords[:, 0], coords[:, 1], color="#1E3A8A", s=36, zorder=3, label="Thành phố")
    ax.scatter(coords[tour[0], 0], coords[tour[0], 1], color="#D97706", s=95, marker="D", edgecolor="#FFFFFF", linewidth=1.0, zorder=4, label="Điểm xuất phát")

    display_title = title
    if tour_cost is not None:
        display_title += f" (Chi phí: {tour_cost:.2f}"
        if tsp_problem.bks is not None:
            gap = ((tour_cost - tsp_problem.bks) / tsp_problem.bks) * 100.0
            display_title += f" | Gap: {gap:.2f}%"
        display_title += ")"

    ax.set_title(display_title, fontweight="bold", pad=10, color="#0F172A")
    ax.set_xlabel("Tọa độ X", color="#334155")
    ax.set_ylabel("Tọa độ Y", color="#334155")
    ax.legend(loc="best", frameon=True, edgecolor="#E2E8F0", facecolor="#FFFFFF")
    sns.despine(ax=ax)
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig
