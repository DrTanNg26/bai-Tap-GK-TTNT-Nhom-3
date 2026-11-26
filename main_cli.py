import argparse
import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.problems.tsp import TSPProblem
from src.problems.continuous_sa import RastriginProblem, SphereProblem
from src.problems.benchmark_23 import get_benchmark_function
from src.problems.fm_sound import FMSoundProblem

from src.algorithms.sa_branch.sa import SimulatedAnnealing
from src.algorithms.sa_branch.hill_climbing import HillClimbing
from src.algorithms.gto_branch.gto import GorillaTroopsOptimizer
from src.algorithms.gto_branch.pso import PSO
from src.algorithms.gto_branch.gwo import GWO
from src.algorithms.gto_branch.woa import WOA

from src.experiments.runner import ExperimentRunner, load_seeds
from src.experiments.statistics import build_summary_table
from src.experiments.visualizer import plot_convergence_curves, plot_boxplot, plot_tsp_tour


def run_cli():
    parser = argparse.ArgumentParser(description="MetaOpt-Bench Batch Experiment Runner")
    parser.add_argument("--branch", choices=["sa", "gto", "all"], default="all", help="Experiment branch to execute")
    parser.add_argument("--runs", type=int, default=5, help="Number of independent runs (default: 5 for quick check, 30 for full benchmark)")
    parser.add_argument("--max-nfe", type=int, default=20000, help="Max Number of Function Evaluations budget")
    args = parser.parse_args()

    print("=" * 70)
    print("METAOPT-BENCH: HỆ THỐNG ĐỐI CHUẨN THUẬT TOÁN TỐI ƯU HÓA")
    print(f"Nhóm 3 - 75DCTT26 | Branch: {args.branch.upper()} | Runs: {args.runs} | Max NFE: {args.max_nfe}")
    print("=" * 70)

    all_seeds = load_seeds()
    seeds = all_seeds[:args.runs]
    runner = ExperimentRunner()
    results_dir = ROOT_DIR / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run SA Branch
    if args.branch in ["sa", "all"]:
        print("\n>>> ĐANG CHẠY NHÁNH SIMULATED ANNEALING (ĐỀ TÀI 23)...")
        tsp_eil51 = TSPProblem(ROOT_DIR / "data" / "tsplib" / "eil51.tsp", bks=426.0)
        tsp_berlin52 = TSPProblem(ROOT_DIR / "data" / "tsplib" / "berlin52.tsp", bks=7542.0)
        rastrigin = RastriginProblem(dimension=10)

        sa_opt = SimulatedAnnealing(
            name="SimulatedAnnealing",
            initial_temp=200.0,
            cooling_rate=0.98,
            markov_chain_length=50,
            cooling_schedule="geometric",
            operator="2-opt"
        )
        hc_opt = HillClimbing(name="HillClimbing", operator="2-opt")

        sa_problems = [tsp_eil51, tsp_berlin52, rastrigin]
        sa_optimizers = [sa_opt, hc_opt]

        sa_results = runner.run_suite(sa_optimizers, sa_problems, max_nfe=args.max_nfe, seeds=seeds)

        # Plot figures for SA
        for prob in sa_problems:
            fig_conv = plot_convergence_curves(sa_results[prob.name], prob.name, save_path=figures_dir / f"conv_{prob.name}.png")
            fig_box = plot_boxplot(sa_results[prob.name], prob.name, save_path=figures_dir / f"box_{prob.name}.png")

        # Plot best tour for eil51
        best_sa_res = min(sa_results["eil51"]["SimulatedAnnealing"], key=lambda r: r.best_fitness)
        fig_tour = plot_tsp_tour(tsp_eil51, best_sa_res.best_solution, "Best eil51 Tour (SA)", best_sa_res.best_fitness, save_path=figures_dir / "tour_eil51.png")

        bks_dict = {"eil51": 426.0, "berlin52": 7542.0, "Rastrigin": 0.0}
        df_sa = build_summary_table(sa_results, bks_dict, export_csv=tables_dir / "summary_sa.csv")
        print("\n[BẢNG KẾT QUẢ THỐNG KÊ NHÁNH SA]")
        print(df_sa.to_string(index=False))

    # 2. Run GTO Branch
    if args.branch in ["gto", "all"]:
        print("\n>>> ĐANG CHẠY NHÁNH GORILLA TROOPS OPTIMIZER (ĐỀ TÀI 39)...")
        f1 = get_benchmark_function("F1", dimension=30)
        f10 = get_benchmark_function("F10", dimension=30)
        fm = FMSoundProblem()

        gto_opt = GorillaTroopsOptimizer(name="GTO", population_size=30)
        pso_opt = PSO(name="PSO", population_size=30)
        gwo_opt = GWO(name="GWO", population_size=30)

        gto_problems = [f1, f10, fm]
        gto_optimizers = [gto_opt, pso_opt, gwo_opt]

        gto_results = runner.run_suite(gto_optimizers, gto_problems, max_nfe=args.max_nfe, seeds=seeds)

        for prob in gto_problems:
            fig_conv = plot_convergence_curves(gto_results[prob.name], prob.name, log_scale=True, save_path=figures_dir / f"conv_{prob.name}.png")
            fig_box = plot_boxplot(gto_results[prob.name], prob.name, log_scale=True, save_path=figures_dir / f"box_{prob.name}.png")

        bks_dict_gto = {f1.name: 0.0, f10.name: 0.0, fm.name: 0.0}
        df_gto = build_summary_table(gto_results, bks_dict_gto, export_csv=tables_dir / "summary_gto.csv")
        print("\n[BẢNG KẾT QUẢ THỐNG KÊ NHÁNH GTO]")
        print(df_gto.to_string(index=False))

    print("\n" + "=" * 70)
    print("HOÀN TẤT THỰC NGHIỆM! DỮ LIỆU ĐÃ LƯU TẠI:")
    print(f"- Bảng thống kê CSV: {tables_dir}")
    print(f"- Biểu đồ PNG 300 DPI: {figures_dir}")
    print("=" * 70)


if __name__ == "__main__":
    run_cli()
