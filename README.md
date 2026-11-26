# MetaOpt-Bench | Bài tập Giữa kỳ Môn Trí tuệ Nhân tạo - Nhóm 3

**Trường Đại học Công nghệ Giao thông Vận tải (UTT)**  
**Khoa:** Công nghệ thông tin | **Lớp:** 75DCTT26 | **Nhóm:** 3  
**Giảng viên hướng dẫn:** ThS. Đỗ Bảo Sơn  

### Thành viên thực hiện:
1. **Nguyễn Duy Tân** (Nhóm trưởng) - MSV: `75DCTT21506`
2. **Nguyễn Bá Thắng** - MSV: `75DCTT21520`
3. **Nguyễn Phạm Dân** - MSV: `75DCTT21259`
4. **La Minh Vũ** - MSV: `75DCTT21593`

---

## Giới thiệu Đề tài
Hệ thống **MetaOpt-Bench** là phần mềm thực nghiệm, đối chuẩn khoa học và trình diễn trực quan cho 2 đề tài nghiên cứu:
* **Đề tài 23: Simulated Annealing (SA) - Tối ưu hóa mô phỏng luyện kim:**
  * Giải quyết bài toán tối ưu hóa tổ hợp Người du lịch (TSP) trên dữ liệu chuẩn TSPLIB (`eil51`, `berlin52`, `st70`).
  * Tích hợp 3 lịch làm nguội: Hình học (Geometric), Logarit (Logarithmic), Thích nghi nhiệt (Adaptive).
  * Hỗ trợ 3 toán tử biến đổi lân cận: `2-opt`, `Swap`, `Insertion`.
  * **Kỹ thuật tối ưu hóa $\mathcal{O}(1)$ Delta Evaluation:** Chỉ tính lượng chênh lệch của các cạnh bị cắt/nối thay vì tính lại toàn bộ hành trình $\mathcal{O}(N)$, giúp thuật toán chạy nhanh gấp hàng trăm lần.
  * Đối chuẩn trực tiếp với thuật toán **Hill Climbing (Leo đồi)** để chứng minh năng lực vượt bẫy cực tiểu địa phương.
* **Đề tài 39: Artificial Gorilla Troops Optimizer (GTO) - Tối ưu đàn khỉ đột nhân tạo:**
  * Giải quyết bài toán tối ưu liên tục nhiều biến, đa cực trị dựa trên mô phỏng tập tính bầy đàn (Abdollahzadeh et al., 2021).
  * Đầy đủ 2 pha: Khám phá (Exploration - 3 cơ chế theo tham số $p$) và Khai thác (Exploitation - 2 cơ chế theo ngưỡng $W$ và tham số $\beta$).
  * Kiểm thử trên trọn bộ 23 hàm toán học chuẩn ($F_1 - F_{23}$) và bài toán thực tế **ước lượng tham số sóng âm điều tần (FM Sound Waves - CEC 2011)**.
  * Đối chuẩn trực tiếp với 3 thuật toán metaheuristic kinh điển: **PSO**, **GWO**, **WOA**.

---

## Hướng dẫn Chạy Nhanh (1-Click trên Windows)

### 1. Khởi động Giao diện Web Demo (Streamlit)
* Click đúp chuột vào file: **`run_app.bat`**
* Trình duyệt sẽ tự động mở tại địa chỉ: `http://localhost:8501`
* Thao tác trực tiếp chọn bản đồ TSP, xem lộ trình tối ưu và đồ thị hội tụ theo thời gian thực; so sánh đối đầu GTO vs PSO, GWO, WOA.

### 2. Chạy Thực nghiệm Hàng loạt & Xuất Dữ liệu Báo cáo
* Click đúp chuột vào file: **`run_experiments.bat`**
* Kết quả thống kê (`summary_sa.csv`, `summary_gto.csv`) sẽ được lưu tại `results/tables/`.
* Các biểu đồ độ phân giải cao (300 DPI) sẽ được lưu tại `results/figures/`.

---

## Hướng dẫn Chạy qua Dòng lệnh (CLI)

### Chạy kiểm thử tự động (Unit Tests)
```powershell
uv run pytest tests/ -v
```

### Chạy thực nghiệm tùy biến qua lệnh
```powershell
# Chạy nhánh SA
python main_cli.py --branch sa --runs 10 --max-nfe 30000

# Chạy nhánh GTO
python main_cli.py --branch gto --runs 10 --max-nfe 30000

# Chạy toàn bộ hệ thống
python main_cli.py --branch all --runs 30 --max-nfe 30000
```

---

## Cấu trúc Thư mục Dự án

```text
bai-Tap-GK-TTNT-Nhom-3/
├── config/                         # File cấu hình tham số & 30 random seeds
│   ├── sa_config.yaml              # Cấu hình SA (T0, alpha, L, toán tử)
│   ├── gto_config.yaml             # Cấu hình GTO (N, p, beta, W, Max NFE)
│   └── seeds.yaml                  # 30 hạt giống ngẫu nhiên cố định
├── data/tsplib/                    # Dữ liệu chuẩn TSPLIB (eil51, berlin52, st70) & BKS.json
├── src/
│   ├── core/                       # Lớp trừu tượng BaseProblem, BaseOptimizer, OptimizationResult
│   ├── problems/                   # TSP (Delta Evaluation O(1)), Continuous SA, F1-F23, Sóng FM
│   ├── algorithms/
│   │   ├── sa_branch/              # Simulated Annealing, Hill Climbing
│   │   └── gto_branch/             # GTO, PSO, GWO, WOA
│   └── experiments/                # Runner (30 runs), Statistics (Wilcoxon, Gap%), Visualizer
├── tests/                          # 8 Unit test kiểm thử toán học & tính tái lập
├── results/                        # Dữ liệu đầu ra: raw_logs/, tables/, figures/
├── app.py                          # Giao diện Web Dashboard (Streamlit)
├── main_cli.py                     # Script chạy thực nghiệm hàng loạt
├── run_app.bat                     # File kích hoạt Web App 1-click
├── run_experiments.bat             # File chạy thực nghiệm 1-click
└── requirements.txt                # Khai báo thư viện phụ thuộc
```

---

## Bản quyền
Dự án được phát hành theo giấy phép [MIT License](LICENSE).
