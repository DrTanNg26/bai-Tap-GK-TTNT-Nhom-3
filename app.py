import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.problems.tsp import TSPProblem
from src.problems.benchmark_23 import get_benchmark_function, BENCHMARK_METADATA
from src.problems.fm_sound import FMSoundProblem

from src.algorithms.sa_branch.sa import SimulatedAnnealing
from src.algorithms.sa_branch.hill_climbing import HillClimbing
from src.algorithms.gto_branch.gto import GorillaTroopsOptimizer
from src.algorithms.gto_branch.pso import PSO
from src.algorithms.gto_branch.gwo import GWO
from src.algorithms.gto_branch.woa import WOA

from src.experiments.visualizer import plot_tsp_tour, plot_convergence_curves


st.set_page_config(
    page_title="MetaOpt-Bench | Nhóm 3",
    layout="wide",
    initial_sidebar_state="collapsed"
)


def format_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
    """Formats floating-point columns cleanly (scientific for tiny values, 2 decimals for large)."""
    formatted = df.copy()
    for col in ["Best", "Mean", "Worst", "Std", "Gap %"]:
        if col in formatted.columns:
            def _fmt(v):
                if isinstance(v, str):
                    return v
                try:
                    f = float(v)
                except (TypeError, ValueError):
                    return v
                if f == 0.0:
                    return "0.00"
                if abs(f) < 1e-3 or abs(f) >= 1e6:
                    return f"{f:.3e}"
                return f"{f:.2f}"
            formatted[col] = formatted[col].apply(_fmt)
    return formatted


# UI/UX Pro Max Design System: Data-Dense Scientific Dashboard
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

    :root {
        --opt-primary: #2563EB;
        --opt-primary-hover: #1D4ED8;
        --opt-border: rgba(148, 163, 184, 0.24);
        --opt-surface: rgba(148, 163, 184, 0.06);
        --opt-surface-hover: rgba(59, 130, 246, 0.08);
    }

    [data-testid="stSidebar"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }

    html, body, [class*="css"] {
        font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 4.5rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    .app-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-end;
        gap: 1rem;
        border-bottom: 1px solid var(--opt-border);
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }

    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }

    .app-meta {
        font-size: 0.9rem;
        opacity: 0.78;
        margin: 0;
    }

    .header-badges {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }

    .tech-badge {
        font-family: 'Fira Code', monospace;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 0.28rem 0.65rem;
        border-radius: 6px;
        border: 1px solid var(--opt-border);
        background: var(--opt-surface);
        letter-spacing: 0.01em;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricDelta"],
    table,
    [data-testid="stDataFrame"],
    code {
        font-family: 'Fira Code', monospace !important;
        font-variant-numeric: tabular-nums;
    }

    [data-testid="stMetric"] {
        background: var(--opt-surface);
        border: 1px solid var(--opt-border);
        border-radius: 10px;
        padding: 0.85rem 1rem;
        height: 100%;
        transition: border-color 180ms ease, background-color 180ms ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: rgba(59, 130, 246, 0.45);
        background: var(--opt-surface-hover);
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        font-weight: 500;
        opacity: 0.82;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.45rem;
        font-weight: 600;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid var(--opt-border);
    }

    .stTabs [data-baseweb="tab"] {
        cursor: pointer;
        padding: 0.65rem 1.1rem;
        font-weight: 500;
        border-radius: 6px 6px 0 0;
        transition: background-color 160ms ease, color 160ms ease;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background-color: var(--opt-surface);
    }

    .stButton > button {
        cursor: pointer;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.55rem 1rem;
        transition: transform 120ms ease, box-shadow 180ms ease, background-color 180ms ease;
    }

    .stButton > button[kind="primary"] {
        background-color: var(--opt-primary);
        border: 1px solid var(--opt-primary);
        color: #FFFFFF;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: var(--opt-primary-hover);
        border-color: var(--opt-primary-hover);
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }

    .stButton > button:focus-visible,
    [data-baseweb="select"]:focus-within {
        outline: 2px solid #3B82F6;
        outline-offset: 2px;
    }

    .analysis-note {
        border: 1px solid rgba(59, 130, 246, 0.35);
        background: rgba(59, 130, 246, 0.07);
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-top: 0.85rem;
        font-size: 0.93rem;
        line-height: 1.55;
    }

    .empty-state {
        border: 1px dashed var(--opt-border);
        background: var(--opt-surface);
        border-radius: 10px;
        padding: 3.5rem 2rem;
        text-align: center;
        margin-top: 0.25rem;
    }

    .empty-state-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }

    .empty-state-desc {
        font-size: 0.9rem;
        opacity: 0.78;
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.5;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            transition: none !important;
        }
    }
</style>
""", unsafe_allow_html=True)

# Clean Header
st.markdown("""
<div class="app-header">
    <div>
        <div class="app-title">MetaOpt-Bench</div>
        <p class="app-meta">
            Hệ thống Thực nghiệm &amp; Đối chuẩn Thuật toán Tối ưu &middot;
            Trí tuệ nhân tạo &middot; Lớp 75DCTT26 &ndash; Nhóm 3 &middot;
            GVHD: ThS. Đỗ Bảo Sơn
        </p>
    </div>
    <div class="header-badges">
        <span class="tech-badge">Đề tài 23: SA</span>
        <span class="tech-badge">Đề tài 39: GTO</span>
        <span class="tech-badge">Python 3 &middot; NumPy &middot; SciPy</span>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "Nhánh SA (Tối ưu Tổ hợp & TSP)",
    "Nhánh GTO (Tối ưu Bầy đàn & Liên tục)",
    "Bảng Thống kê & Báo cáo"
])


# ==============================================================================
# TAB 1: SIMULATED ANNEALING & TSP
# ==============================================================================
with tab1:
    st.subheader("Phân tích Thuật toán Simulated Annealing (Đề tài 23)")
    st.markdown(
        "Mô phỏng quá trình ủ nhiệt luyện kim, chấp nhận nghiệm xấu hơn theo tiêu chuẩn Metropolis "
        "($P = \\exp(-\\Delta f / T)$) để vượt khỏi cực tiểu địa phương, kết hợp kỹ thuật vi phân gia số "
        "$\\mathcal{O}(1)$ Delta Evaluation."
    )

    col1, col2 = st.columns([1.05, 2.15], gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("**Cấu hình thử nghiệm**")
            data_choice = st.selectbox(
                "Bài toán TSP (TSPLIB)",
                ["eil51 (51 thành phố, BKS = 426)", "berlin52 (52 thành phố, BKS = 7542)", "st70 (70 thành phố, BKS = 675)"]
            )
            map_key = data_choice.split()[0]
            tsp_path = ROOT_DIR / "data" / "tsplib" / f"{map_key}.tsp"
            bks_dict = {"eil51": 426.0, "berlin52": 7542.0, "st70": 675.0}

            cooling_sched = st.selectbox("Lịch làm nguội", ["geometric", "logarithmic", "adaptive"])
            operator = st.selectbox("Toán tử lân cận", ["2-opt", "swap", "insertion"])

            t0 = st.number_input("Nhiệt độ đầu (T0)", min_value=10.0, max_value=10000.0, value=200.0, step=50.0)
            alpha = st.slider("Hệ số hạ nhiệt (alpha)", min_value=0.80, max_value=0.99, value=0.98, step=0.01)
            markov_l = st.number_input("Độ dài chuỗi Markov (L)", min_value=10, max_value=500, value=50, step=10)
            seed = st.number_input("Hạt giống ngẫu nhiên (Seed)", min_value=1, max_value=99999, value=42)

            max_nfe_sa = st.slider("Ngân sách đánh giá (Max NFE)", min_value=5000, max_value=100000, value=30000, step=5000)
            compare_hc = st.checkbox("Chạy đối chuẩn với Hill Climbing", value=True)

            run_sa_btn = st.button("Chạy tối ưu hóa (SA)", type="primary", width="stretch")

    with col2:
        if run_sa_btn:
            tsp_problem = TSPProblem(tsp_path, bks=bks_dict.get(map_key))
            sa = SimulatedAnnealing(
                initial_temp=t0,
                cooling_rate=alpha,
                cooling_schedule=cooling_sched,
                markov_chain_length=markov_l,
                operator=operator
            )

            with st.spinner("Đang thực thi Simulated Annealing..."):
                sa_result = sa.optimize(tsp_problem, max_nfe=max_nfe_sa, seed=seed)

            results_dict = {"Simulated Annealing": [sa_result]}
            hc_result = None

            if compare_hc:
                with st.spinner("Đang thực thi đối chứng Hill Climbing..."):
                    hc = HillClimbing(operator=operator)
                    hc_result = hc.optimize(tsp_problem, max_nfe=max_nfe_sa, seed=seed)
                    results_dict["Hill Climbing"] = [hc_result]

            st.session_state["sa_state"] = {
                "tsp_problem": tsp_problem,
                "map_key": map_key,
                "bks_val": bks_dict[map_key],
                "sa_result": sa_result,
                "hc_result": hc_result,
                "results_dict": results_dict
            }

        sa_state = st.session_state.get("sa_state")
        if sa_state is not None:
            tsp_problem = sa_state["tsp_problem"]
            map_key_s = sa_state["map_key"]
            bks_val = sa_state["bks_val"]
            sa_result = sa_state["sa_result"]
            hc_result = sa_state["hc_result"]
            results_dict = sa_state["results_dict"]

            gap_sa = ((sa_result.best_fitness - bks_val) / bks_val) * 100.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Chi phí SA", f"{sa_result.best_fitness:.2f}")
            m2.metric(f"Sai số Gap (BKS {bks_val:.0f})", f"{gap_sa:.2f}%")
            m3.metric("NFE sử dụng", f"{sa_result.nfe_used:,}")
            m4.metric("Thời gian CPU", f"{sa_result.cpu_time_sec:.3f} s")

            p_col1, p_col2 = st.columns(2, gap="medium")
            with p_col1:
                with st.container(border=True):
                    fig_tour = plot_tsp_tour(
                        tsp_problem,
                        sa_result.best_solution,
                        title=f"Lộ trình {map_key_s} (SA)",
                        tour_cost=sa_result.best_fitness
                    )
                    st.pyplot(fig_tour)
                    plt.close(fig_tour)

            with p_col2:
                with st.container(border=True):
                    fig_conv = plot_convergence_curves(
                        results_dict,
                        problem_name=map_key_s,
                        log_scale=False
                    )
                    st.pyplot(fig_conv)
                    plt.close(fig_conv)

            if hc_result is not None:
                gap_hc = ((hc_result.best_fitness - bks_val) / bks_val) * 100.0
                st.markdown(
                    f'<div class="analysis-note">'
                    f'<strong>Kết luận đối chuẩn:</strong> Hill Climbing đạt chi phí <strong>{hc_result.best_fitness:.2f}</strong> '
                    f'(Gap: {gap_hc:.2f}%), mắc kẹt sớm tại cực tiểu địa phương. '
                    f'Simulated Annealing đạt <strong>{sa_result.best_fitness:.2f}</strong> (Gap: {gap_sa:.2f}%).'
                    f'</div>',
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                '<div class="empty-state">'
                '<div class="empty-state-title">Sẵn sàng chạy mô phỏng Simulated Annealing</div>'
                '<div class="empty-state-desc">'
                'Chọn tập dữ liệu TSPLIB, lịch làm nguội và toán tử lân cận ở bảng cấu hình bên trái, '
                'sau đó nhấn <strong>Chạy tối ưu hóa (SA)</strong> để xem lộ trình và đường cong hội tụ.'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )


# ==============================================================================
# TAB 2: ARTIFICIAL GORILLA TROOPS OPTIMIZER & CONTINUOUS BENCHMARKS
# ==============================================================================
with tab2:
    st.subheader("Phân tích Thuật toán Artificial Gorilla Troops Optimizer (Đề tài 39)")
    st.markdown(
        "Thuật toán tối ưu bầy đàn mô phỏng tập tính đàn khỉ đột (Abdollahzadeh et al., 2021), "
        "gồm Pha Khám phá (tham số $p$) và Pha Khai thác (ngưỡng $W$, hệ số cạnh tranh $\\beta$)."
    )

    col1, col2 = st.columns([1.05, 2.15], gap="large")

    with col1:
        with st.container(border=True):
            st.markdown("**Cấu hình thử nghiệm**")
            problem_type = st.radio("Nhóm bài toán", ["Bộ 23 Hàm Chuẩn (F1–F23)", "Ước lượng Sóng FM (CEC 2011)"])

            if problem_type.startswith("Bộ"):
                func_options = [f"{fid} - {meta['name']} ({meta['category']})" for fid, meta in BENCHMARK_METADATA.items()]
                func_choice = st.selectbox("Hàm thử nghiệm", func_options)
                fid = func_choice.split()[0]
                meta = BENCHMARK_METADATA[fid]

                if meta["fixed_dim"] is not None:
                    dim = meta["fixed_dim"]
                    st.caption(f"Số chiều cố định: D = {dim}")
                else:
                    dim = st.select_slider("Số chiều không gian (D)", options=[10, 30, 50, 100], value=30)

                target_problem = get_benchmark_function(fid, dimension=dim)
            else:
                target_problem = FMSoundProblem()
                st.caption("Ước lượng 6 tham số [a1, w1, a2, w2, a3, w3] trong [-6.4, 6.35]^6")

            pop_size = st.number_input("Kích thước đàn (N)", min_value=10, max_value=100, value=30, step=5)
            p_val = st.slider("Xác suất khám phá (p)", min_value=0.01, max_value=0.20, value=0.03, step=0.01)
            beta_val = st.slider("Hệ số cạnh tranh (beta)", min_value=1.0, max_value=5.0, value=3.0, step=0.5)
            w_val = st.slider("Ngưỡng khai thác (W)", min_value=0.5, max_value=1.0, value=0.8, step=0.05)

            max_nfe_gto = st.slider("Ngân sách đánh giá (Max NFE)", min_value=5000, max_value=50000, value=20000, step=5000, key="nfe_gto")
            seed_gto = st.number_input("Hạt giống ngẫu nhiên (Seed)", min_value=1, max_value=99999, value=42, key="seed_gto")

            selected_baselines = st.multiselect(
                "Thuật toán đối chứng",
                ["PSO", "GWO", "WOA"],
                default=["PSO", "GWO"]
            )

            use_log = st.checkbox("Hiển thị trục tung thang Logarit", value=True)
            run_gto_btn = st.button("Chạy tối ưu hóa (GTO)", type="primary", width="stretch")

    with col2:
        if run_gto_btn:
            gto = GorillaTroopsOptimizer(
                population_size=pop_size,
                p=p_val,
                beta=beta_val,
                w=w_val
            )

            with st.spinner("Đang thực thi Artificial Gorilla Troops Optimizer..."):
                gto_result = gto.optimize(target_problem, max_nfe=max_nfe_gto, seed=seed_gto)

            all_results = {"GTO": [gto_result]}

            if "PSO" in selected_baselines:
                with st.spinner("Đang chạy đối chứng PSO..."):
                    all_results["PSO"] = [PSO(population_size=pop_size).optimize(target_problem, max_nfe=max_nfe_gto, seed=seed_gto)]

            if "GWO" in selected_baselines:
                with st.spinner("Đang chạy đối chứng GWO..."):
                    all_results["GWO"] = [GWO(population_size=pop_size).optimize(target_problem, max_nfe=max_nfe_gto, seed=seed_gto)]

            if "WOA" in selected_baselines:
                with st.spinner("Đang chạy đối chứng WOA..."):
                    all_results["WOA"] = [WOA(population_size=pop_size).optimize(target_problem, max_nfe=max_nfe_gto, seed=seed_gto)]

            st.session_state["gto_state"] = {
                "target_problem": target_problem,
                "gto_result": gto_result,
                "all_results": all_results,
                "use_log": use_log
            }

        gto_state = st.session_state.get("gto_state")
        if gto_state is not None:
            target_prob_s = gto_state["target_problem"]
            gto_result = gto_state["gto_result"]
            all_results = gto_state["all_results"]
            use_log_s = gto_state["use_log"]

            g1, g2, g3 = st.columns(3)
            gto_best_str = f"{gto_result.best_fitness:.4e}" if abs(gto_result.best_fitness) < 1e-2 else f"{gto_result.best_fitness:.6f}"
            g1.metric("GTO Best Fitness", gto_best_str)
            g2.metric("NFE sử dụng", f"{gto_result.nfe_used:,}")
            g3.metric("Thời gian CPU", f"{gto_result.cpu_time_sec:.3f} s")

            with st.container(border=True):
                st.markdown("**Bảng so sánh hiệu năng**")
                res_rows = []
                for alg_name, res_list in all_results.items():
                    r = res_list[0]
                    res_rows.append({
                        "Thuật toán": alg_name,
                        "Giá trị tốt nhất (Best)": f"{r.best_fitness:.6e}" if abs(r.best_fitness) < 1e-2 else f"{r.best_fitness:.6f}",
                        "NFE đã dùng": r.nfe_used,
                        "Thời gian CPU (s)": round(r.cpu_time_sec, 3)
                    })
                st.dataframe(pd.DataFrame(res_rows), width="stretch", hide_index=True)

            with st.container(border=True):
                fig_gto_conv = plot_convergence_curves(
                    all_results,
                    problem_name=target_prob_s.name,
                    log_scale=use_log_s
                )
                st.pyplot(fig_gto_conv)
                plt.close(fig_gto_conv)
        else:
            st.markdown(
                '<div class="empty-state">'
                '<div class="empty-state-title">Sẵn sàng chạy mô phỏng GTO &amp; Đối chứng</div>'
                '<div class="empty-state-desc">'
                'Chọn hàm benchmark (F1–F23) hoặc bài toán sóng FM, điều chỉnh siêu tham số ở bảng bên trái '
                'và nhấn <strong>Chạy tối ưu hóa (GTO)</strong> để đối chuẩn.'
                '</div>'
                '</div>',
                unsafe_allow_html=True
            )


# ==============================================================================
# TAB 3: BENCHMARK SUITE & EXPORT TABLES
# ==============================================================================
with tab3:
    st.subheader("Tổng hợp Số liệu Thực nghiệm")
    st.markdown(
        "Dữ liệu đối chuẩn thu thập từ các lần chạy thực nghiệm độc lập với bộ random seeds cố định "
        "và cùng ngân sách đánh giá NFE trong từng nhánh."
    )

    sa_csv_path = ROOT_DIR / "results" / "tables" / "summary_sa.csv"
    gto_csv_path = ROOT_DIR / "results" / "tables" / "summary_gto.csv"
    figures_dir = ROOT_DIR / "results" / "figures"

    if sa_csv_path.exists() or gto_csv_path.exists():
        # Stack tables vertically at full width to prevent column clipping
        if sa_csv_path.exists():
            with st.container(border=True):
                st.markdown("**Bảng thống kê Nhánh SA (`results/tables/summary_sa.csv`)**")
                df_sa_raw = pd.read_csv(sa_csv_path)
                st.dataframe(format_numeric_df(df_sa_raw), width="stretch", hide_index=True)
                st.download_button(
                    label="Tải xuống bảng thống kê SA (CSV)",
                    data=df_sa_raw.to_csv(index=False).encode("utf-8-sig"),
                    file_name="summary_sa.csv",
                    mime="text/csv"
                )

        if gto_csv_path.exists():
            with st.container(border=True):
                st.markdown("**Bảng thống kê Nhánh GTO (`results/tables/summary_gto.csv`)**")
                df_gto_raw = pd.read_csv(gto_csv_path)
                st.dataframe(format_numeric_df(df_gto_raw), width="stretch", hide_index=True)
                st.download_button(
                    label="Tải xuống bảng thống kê GTO (CSV)",
                    data=df_gto_raw.to_csv(index=False).encode("utf-8-sig"),
                    file_name="summary_gto.csv",
                    mime="text/csv"
                )

        # Group figures by category (tour, conv, box) so each row has uniform aspect ratios
        if figures_dir.exists():
            conv_files = sorted(figures_dir.glob("conv_*.png"))
            box_files = sorted(figures_dir.glob("box_*.png"))
            tour_files = sorted(figures_dir.glob("tour_*.png"))
            ordered_files = tour_files + conv_files + box_files

            if ordered_files:
                st.markdown("**Biểu đồ kết quả đã xuất (300 DPI)**")
                fig_cols = st.columns(3, gap="medium")
                for idx, png_path in enumerate(ordered_files):
                    stem = png_path.stem
                    if stem.startswith("conv_"):
                        caption = f"Hội tụ: {stem[5:].replace('_', ' ')}"
                    elif stem.startswith("box_"):
                        caption = f"Phân bố: {stem[4:].replace('_', ' ')}"
                    elif stem.startswith("tour_"):
                        caption = f"Lộ trình: {stem[5:].replace('_', ' ')}"
                    else:
                        caption = stem.replace("_", " ")
                    with fig_cols[idx % 3]:
                        with st.container(border=True):
                            st.image(str(png_path), caption=caption, width="stretch")
    else:
        st.markdown(
            '<div class="empty-state">'
            '<div class="empty-state-title">Chưa có dữ liệu thực nghiệm hàng loạt</div>'
            '<div class="empty-state-desc">'
            'Hãy chạy file <code>run_experiments.bat</code> hoặc lệnh <code>python main_cli.py --branch all --runs 30</code> '
            'để sinh bảng tổng hợp CSV và biểu đồ báo cáo.'
            '</div>'
            '</div>',
            unsafe_allow_html=True
        )
