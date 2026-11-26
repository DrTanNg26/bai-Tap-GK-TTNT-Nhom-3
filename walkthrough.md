# Báo cáo Nghiệm thu Hệ thống MetaOpt-Bench (Báo cáo Giữa kỳ)

Hệ thống **MetaOpt-Bench** phục vụ điểm giữa kỳ môn Trí tuệ nhân tạo (Nhóm 3 - 75DCTT26) đã được xây dựng hoàn chỉnh.

---

## 1. Các thành phần đã triển khai

| Thành phần | Đường dẫn | Chi tiết kỹ thuật |
| :--- | :--- | :--- |
| **Lớp Cơ sở** | `src/core/` | `BaseProblem` (tự động đếm ngân sách NFE), `BaseOptimizer`, `OptimizationResult` |
| **Bài toán TSP** | `src/problems/tsp.py` | Bộ nạp TSPLIB chuẩn, ma trận khoảng cách đối xứng $\mathcal{O}(N^2)$, **kỹ thuật vi phân gia số $\mathcal{O}(1)$ Delta Evaluation** cho 2-opt và Swap |
| **Hàm Benchmark SA** | `src/problems/continuous_sa.py` | Hàm kiểm thử phi tuyến đa cực trị `Rastrigin` và đơn đỉnh `Sphere` |
| **Bộ 23 hàm GTO** | `src/problems/benchmark_23.py` | Đầy đủ 23 hàm kinh điển $F_1 - F_{23}$ (Unimodal, Multimodal $D=30, 100$, Fixed-dimension) |
| **Bài toán thực tế** | `src/problems/fm_sound.py` | Ước lượng 6 tham số sóng âm điều tần (**FM Sound Waves - CEC 2011**) |
| **Thuật toán SA** | `src/algorithms/sa_branch/sa.py` | 3 lịch làm nguội (Geometric, Logarithmic, Adaptive) + 3 toán tử (2-opt, Swap, Insertion) |
| **Đối chứng SA** | `src/algorithms/sa_branch/hill_climbing.py` | Leo đồi (Hill Climbing) greedy minh chứng hiện tượng mắc kẹt tại cực tiểu địa phương |
| **Thuật toán GTO** | `src/algorithms/gto_branch/gto.py` | Pha Khám phá (3 cơ chế) + Pha Khai thác (2 cơ chế), cá thể Silverback, xử lý kẹp biên an toàn |
| **Đối chứng GTO** | `src/algorithms/gto_branch/` | Đầy đủ 3 thuật toán kinh điển chuẩn quốc tế: `PSO`, `GWO`, `WOA` |
| **Khung Thực nghiệm** | `src/experiments/runner.py` | Quản lý 30 lần chạy độc lập bằng 30 random seeds cố định, ghi raw logs JSON |
| **Thống kê & Đối chuẩn** | `src/experiments/statistics.py` | Tính Best, Mean, Worst, Std, Gap %, Wilcoxon rank-sum test, tự động xuất file CSV/Excel |
| **Trực quan hóa** | `src/experiments/visualizer.py` | Vẽ biểu đồ hội tụ (Convergence curve), biểu đồ phân bố (Boxplot), bản đồ hành trình TSP (300 DPI) |
| **Web Dashboard** | `app.py` | Ứng dụng Web tương tác Streamlit (3 tabs đầy đủ tính năng) để demo trực tiếp trước giảng viên |
| **Script Chạy Nhanh** | `run_app.bat`, `run_experiments.bat` | File kích hoạt 1-click trên Windows |
| **Kiểm thử tự động** | `tests/` | 8 Unit test kiểm thử toán học, delta cost và tính tái lập |

---

## 2. Kết quả Kiểm thử & Nghiệm thu (Verification Results)

### A. Kiểm thử Tự động (Automated Unit Tests)
Chạy lệnh kiểm thử:
```powershell
uv run pytest tests/ -v
```
**Kết quả: 8/8 test cases PASSED (0.27s):**
1. `test_sa_budget_and_reproducibility`: Đảm bảo SA tuân thủ nghiêm ngặt ngân sách NFE và tính tái lập (cùng seed cho kết quả giống nhau tuyệt đối).
2. `test_gto_boundary_enforcement`: Đảm bảo mọi cá thể khỉ đột luôn nằm nghiêm ngặt trong miền $[lb, ub]$.
3. `test_baselines_execution`: Kiểm tra PSO, GWO, WOA hoạt động ổn định.
4. `test_tsplib_loading`: Kiểm tra đọc đúng tọa độ và ma trận khoảng cách đối xứng.
5. `test_delta_evaluation_2opt_accuracy`: **Chứng minh toán học: trên 200 cặp hoán vị ngẫu nhiên, sai số giữa Delta Evaluation $\mathcal{O}(1)$ và tính lại toàn bộ hành trình bằng 0 tuyệt đối ($< 10^{-9}$)**.
6. `test_delta_evaluation_swap_accuracy`: Kiểm tra độ chính xác tuyệt đối của Swap Delta Cost.
7. `test_fm_sound_optimum`: Kiểm tra hàm sóng FM đạt giá trị 0.0 tại nghiệm tối ưu lý thuyết $\theta_0$.
8. `test_benchmark_23_evaluations`: Kiểm tra khả năng đánh giá hữu hạn của toàn bộ 23 hàm $F_1 - F_{23}$.

### B. Chạy Thực nghiệm Thực tế Mẫu (Sample Benchmark Run)
Đã chạy thử nghiệm tự động qua `main_cli.py`:
* **Nhánh SA (TSP eil51, berlin52, Rastrigin):**
  * Với 30.000 NFE (chỉ mất 0.26s CPU), SA đạt chi phí 448.42 trên `eil51` (Sai số Gap chỉ 5.26% so với nghiệm tối ưu toàn cục BKS = 426).
  * Hill Climbing bị dừng sớm ở mức chi phí cao hơn rõ rệt (Gap > 13 - 25%), minh chứng rõ nét cho bẫy cực tiểu địa phương.
* **Nhánh GTO (F1 Sphere, F10 Ackley, FM Sound):**
  * Trên $F_1$ (Sphere): GTO đạt mức cực tiểu $10^{-67}$ (vượt trội hoàn toàn so với PSO ở mức $3.24$ và GWO ở mức $10^{-8}$).
  * Trên $F_{10}$ (Ackley): GTO đạt giới hạn chính xác số học máy tính $4.44 \times 10^{-16}$ (trong khi PSO chỉ đạt $2.65$).
  * Kết quả đã được lưu tự động thành file bảng biểu `results/tables/summary_sa.csv`, `summary_gto.csv` và các biểu đồ PNG 300 DPI tại `results/figures/`.

---

## 3. Hướng dẫn Nhóm 3 sử dụng để Báo cáo Giữa kỳ

### Cách 1: Khởi động Web Demo để Thuyết trình trực tiếp
* Trong thư mục repo, bạn chỉ cần **click đúp chuột vào file `run_app.bat`**.
* Trình duyệt sẽ mở giao diện Web tại `http://localhost:8501`.
* Khi giảng viên yêu cầu demo:
  * **Tab 1:** Bạn chọn bản đồ TSP (`eil51`), chọn lịch làm nguội `geometric`, bấm **"Bắt đầu Tối ưu hóa (SA)"** $\to$ đồ thị lộ trình đường đi và đường cong so sánh với Leo đồi sẽ hiện ra trực quan ngay lập tức.
  * **Tab 2:** Bạn chọn hàm $F_{10}$ (Ackley) hoặc bài toán sóng FM, bấm **"Bắt đầu Tối ưu hóa (GTO)"** $\to$ xem đồ thị đối đầu GTO vs PSO/GWO/WOA.
  * **Tab 3:** Bấm nút tải file CSV để chiếu bảng số liệu thống kê.

### Cách 2: Chạy Thực nghiệm Xuất số liệu Báo cáo
* Click đúp chuột vào file **`run_experiments.bat`** để chạy thực nghiệm tự động và cập nhật lại bảng số liệu trong thư mục `results/`.
