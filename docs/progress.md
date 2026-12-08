# Nhật ký tiến độ đồ án (Progress Log)

## 2026-11-28 — Khởi tạo cấu trúc dự án và lập kế hoạch
- **Đã làm**: Tạo cấu trúc thư mục và khung mã nguồn trong `code/` (`src/config.py`, `src/data_loader.py`, khung `kmeans.py`, `evaluation.py`, `visualize.py`, `tests/test_kmeans.py`) và lập `docs/PLAN.md`.
- **Kết quả**: Kiểm tra cú pháp AST và import sạch sẽ; `ROOT` của cấu hình trỏ đúng về `code/`.
- **Vấn đề**: Thiếu bộ tài liệu nền, skill/workflow và công cụ kiểm tra `verify_project.py`.
- **Việc tiếp theo**: Rà soát và hoàn thiện `PLAN.md`.

## 2026-11-29 — Điều chỉnh kế hoạch chi tiết (`PLAN.md`)
- **Đã làm**: Cập nhật `code/docs/PLAN.md` theo 9 điểm điều chỉnh (`K = 2..10`, thêm `T22`, tăng giờ viết báo cáo `T16+T17+T20 = 25.0h`, thêm quy trình Git hàng tuần).
- **Kết quả**: Tổng ngân sách 78,0h chính (85,0h gồm Mở rộng) nằm trong trần 123,0h.
- **Vấn đề**: Cần chuẩn bị `verify_project.py` và làm rõ vài thông tin đầu vào trước khi bắt đầu `T01`.
- **Việc tiếp theo**: Tạo `verify_project.py` để kiểm tra dự án.

## 2026-11-30 — Tạo `verify_project.py` và bản tóm tắt rà soát kế hoạch
- **Đã làm**: Tạo `code/verify_project.py` và `code/docs/PLAN_REVIEW_SUMMARY.md`.
- **Kết quả**:
  - `python verify_project.py --no-tests`: `10 OK, 8 WARN, 11 FAIL` (11 mục FAIL là tài liệu và skill thuộc `T01`).
  - `python verify_project.py`: `11 OK, 7 WARN, 11 FAIL` (`pytest`: `5 skipped in 0.12s`).
- **Vấn đề**: Chưa có `data/raw/uci697_full.csv`, `docs/*.md`, 4 skill và `code/.gitignore`.
- **Việc tiếp theo**: Thực hiện `T01`.

## 2026-12-01 — Thực hiện `T01` và thiết lập Git/GitHub (`main` + `feature/t01-baseline-docs`)
- **Đã làm**:
  - Chạy `load_uci697()` đúng 1 lần tải dữ liệu UCI #697 vào `code/data/raw/uci697_full.csv`.
  - Tạo 6 tài liệu nền trong `docs/` (`PROJECT_BRIEF.md`, `data_dictionary.md`, `decisions.md`, `progress.md`, `ai_usage_log.md` nội bộ, `figure_notes.md`).
  - Tạo 4 skill cục bộ dưới `.agents/skills/` và cập nhật `.gitignore` loại trừ `.agents/`, `verify_project.py`, `test_import.py`, `docs/PLAN_REVIEW_SUMMARY.md`, `docs/ai_usage_log.md`, dữ liệu thô và `.venv/`.
  - Bổ sung `README.md` và `requirements.txt` vào `code/`.
- **Kết quả**:
  - Dữ liệu `uci697_full.csv` khớp 100%: **4.424 dòng × 37 cột**, nhãn `Target` gồm `Graduate: 2209, Dropout: 1421, Enrolled: 794`, toàn bộ 36 tên cột đặc trưng khớp chính xác (kể cả `Nacionality`).
  - `python verify_project.py --no-tests`: **25 OK, 7 WARN, 0 FAIL** (ExitCode=0).
  - `python verify_project.py`: **26 OK, 6 WARN, 0 FAIL** (`pytest`: `5 skipped in 0.12s`, ExitCode=0).
- **Vấn đề**: Không.
- **Việc tiếp theo**: Khởi tạo Git, đẩy `main` và nhánh `feature/t01-baseline-docs` lên GitHub chờ duyệt, sau đó thực hiện `T02` (`src/features.py` + `tests/test_features.py`).


## 2026-12-01 (tiếp) — Thực hiện `T02`: Pipeline tiền xử lý (`src/features.py`) và kiểm thử đơn vị
- **Đã làm**:
  - Cài đặt `src/features.py` (thuần NumPy/pandas, không import `sklearn`): hằng số `FEATURE_COLS_MAIN`, `PROFILE_COLS`, `FORBIDDEN_IN_X` (22 cột cấm), hàm `build_features`, `select_X`, và hai lớp chuẩn hóa `ZScoreScaler`, `MinMaxScaler`.
  - Viết 6 test đơn vị trong `tests/test_features.py` trên dữ liệu tổng hợp nhỏ, đối chiếu `sklearn.preprocessing.StandardScaler` và `MinMaxScaler`.
- **Kết quả**:
  - `python -m pytest tests/test_features.py -v`: **6 passed in 7.05s**.
  - `python -m pytest -q`: **6 passed, 5 skipped in 1.81s** (`test_kmeans.py` vẫn giữ 5 test TODO skip).
  - `python verify_project.py`: **27 OK, 5 WARN, 0 FAIL** (`no_sklearn_in_src: OK`).
- **Vấn đề**: Không.
- **Việc tiếp theo**: Đẩy nhánh `feature/t02-preprocessing` lên GitHub chờ duyệt để gộp vào `main`, sau đó trình bày kế hoạch ngắn cho `T03` (`src/run_eda.py`).


## 2026-12-01 (tiếp) — Thực hiện `T03`: Phân tích khám phá dữ liệu (`src/run_eda.py`)
- **Đã làm**:
  - Cài đặt `src/run_eda.py` (không import `sklearn`) và 4 unit test cho các hàm tính `eta^2`, IQR, lọc tương quan cao và nhóm điểm 0 trong `tests/test_eda.py`.
  - Chạy `python -m src.run_eda` sinh đủ 7 CSV trong `data/processed/`, 5 biểu đồ PNG trong `figures/`, `docs/eda_summary.md` và cập nhật `docs/figure_notes.md`.
- **Kết quả**:
  - Lọc dòng: trước = **4.424**, sau = **4.244**, loại = **180** (4,07%).
  - `python -m pytest -q`: **10 passed, 5 skipped** (`test_features.py` + `test_eda.py` đạt 100%).
  - `verify_project.py`: 0 FAIL (`no_sklearn_in_src: OK`, `processed_data: OK`, `figures: OK`).
- **Vấn đề**: Không; phát hiện đáng chú ý: `noeval_2nd` có giá trị max = `2.0` (2 trường hợp có `without evaluations > enrolled`), và có 5 cặp tương quan Pearson `|r| > 0.8`.
- **Việc tiếp theo**: Đẩy nhánh `feature/t03-eda` lên GitHub chờ bạn duyệt và chốt các cổng quyết định `D003`, `D004`, `D_FEAT` (`T04`).


## 2026-12-01 (tiếp) — Thực hiện `T04`: Chốt ma trận đặc trưng `X` (`D003`, `D004`, `D_FEAT`)
- **Đã làm**:
  - Ghi nhận lựa chọn đã chốt của sinh viên vào `docs/decisions.md`: `D003` Phương án A (giữ nguyên `grade == 0`), `D004` Phương án A (giữ cả 17 ngành), `D_FEAT` Phương án A (giữ đủ 7 đặc trưng `FEATURE_COLS_MAIN`).
  - Kiểm tra lại tính sạch của ma trận `X` qua `select_X`, `python -m pytest -q` và `python verify_project.py`.
- **Kết quả**:
  - Ma trận `X` (`features_zscore.csv`, `features_minmax.csv`) kích thước `(4244, 7)` sạch 100%, 0 `NaN`/`inf`, giữ tách biệt cột `Target`.
  - `python -m pytest -q`: **10 passed, 5 skipped**.
  - `python verify_project.py`: **30 OK, 2 WARN, 0 FAIL**.
- **Vấn đề**: Không.
- **Việc tiếp theo**: Đẩy nhánh `feature/t04-finalize-features` lên GitHub và trình bày kế hoạch ngắn cho `T05` (`KMeansScratch`).


## 2026-12-01 (tiếp) — Thực hiện `T05`: Tự cài đặt `KMeansScratch` (NumPy) và kiểm thử đối chiếu `sklearn`
- **Đã làm**:
  - Cài đặt đầy đủ `KMeansScratch` trong `src/kmeans.py` (thuần NumPy, không import `sklearn`): khởi tạo `random` và `kmeans++` (hoặc mảng tâm cho trước), gán cụm vector hóa, xử lý cụm rỗng (lấy điểm có sai số bình phương lớn nhất), lưu `inertia_history_` qua từng vòng lặp, điều kiện dừng theo nhãn không đổi / `tol` / `max_iter`, chọn kết quả J nhỏ nhất trong `n_init` lần chạy.
  - Hoàn thiện 6 test trong `tests/test_kmeans.py` (gỡ bỏ toàn bộ skip TODO).
- **Kết quả**:
  - `python -m pytest -q`: **16 passed in 2.53s** (toàn bộ `test_features.py`, `test_eda.py`, `test_kmeans.py` xanh 100%).
  - Đối chiếu trên `data/processed/features_zscore.csv` (`K = 4`, `RANDOM_STATE = 42`):
    - Cùng tâm khởi tạo (`n_init=1`, `tol=1e-12`, `max_iter=1000`): `ARI = 1.000000`, `J_scratch = 9521.906771`, `J_sklearn = 9521.906771` (`rel_diff = 0.000e+00`).
    - Nhiều khởi tạo (`n_init=10`): `ARI = 0.999844`, `J_scratch = 9513.505486`, `J_sklearn = 9513.402989` (`rel_diff = 1.077e-05`).
  - `python verify_project.py`: **30 OK, 2 WARN, 0 FAIL** (`skeleton_modules` chỉ còn `evaluation.py` và `visualize.py`).
- **Vấn đề**: Không.
- **Việc tiếp theo**: Đẩy nhánh `feature/t05-kmeans-scratch` lên GitHub chờ duyệt để gộp vào `main`, sau đó trình bày kế hoạch ngắn cho `T06` (`src/evaluation.py` + bộ dữ liệu mô phỏng).


## 2026-12-06 — Đồng bộ `PLAN.md`, gắn tag `v0.1` và hoàn thiện `T06` (`src/evaluation.py` + `src/synthetic_data.py`)
- **Đã làm**:
  - Rà soát và đồng bộ `docs/PLAN.md` cùng `docs/decisions.md` theo hiện trạng thực tế sau `T01`–`T05`, phản ánh lịch bảo vệ linh hoạt theo mốc chất lượng, ưu tiên hoàn thiện Slide Beamer (`report/slides/`) trước Báo cáo LaTeX, và gắn tag `v0.1` trên `main` (`06f4e24`).
  - Cài đặt đầy đủ `src/evaluation.py` thuần NumPy (không import `sklearn`): `adjusted_rand_index` (số nguyên chính xác trên bảng ngẫu nhiên), `elbow`, `silhouette` (dịch tâm chống triệt tiêu + tính theo lô `batch_size=512`), `davies_bouldin`, `calinski_harabasz`, `stability_ari` (nhiều seed) và `subsample_stability_ari` (subsampling không hoàn lại 80%/20% + `predict()`).
  - Cài đặt `src/synthetic_data.py` sinh dữ liệu mô phỏng có kiểm soát với tâm cụm cách đều xoay trực giao ngẫu nhiên ($K^* = 4, d = 7, n = 600$) và đánh giá khôi phục $K^*$.
  - Viết 8 unit test trong `tests/test_evaluation.py` đối chiếu trực tiếp `sklearn.metrics` và kiểm tra hiệu năng cỡ UCI #697.
- **Kết quả**:
  - `python -m pytest -q`: **24 passed in 3.13s** (0 skipped).
  - `python -m src.synthetic_data` ($n = 600, d = 7, K^* = 4, \text{RANDOM\_STATE} = 42$): cả 3 chỉ số chọn đúng $K^* = 4$ (`Silhouette = 0.6068`, `DBI = 0.5612`, `CH = 912.50`, `ARI@K* = 1.000000`).
  - Đối chiếu trên `data/processed/features_zscore.csv` ($n = 4.244, d = 7, K = 4$): `silhouette` chạy hết **`0.282s`**, chênh lệch so với `sklearn`: `sil_diff = 1.546e-09`, `dbi_diff = 1.110e-16`, `ch_diff = 0.000e+00`.
  - `python verify_project.py`: **30 OK, 2 WARN, 0 FAIL** (`no_sklearn_in_src: OK`; khung TODO chỉ còn `src/visualize.py`).
- **Vấn đề**: Không.
- **Việc tiếp theo**: Đẩy tag `v0.1` và nhánh `feature/t06-evaluation-and-synthetic` lên GitHub chờ duyệt để gộp vào `main`, sau đó thực hiện `T07` (`docs/math_proofs.md`).


## 2026-12-06 (tiếp) — Hoàn thiện `T07`: Cơ sở toán học của K-means & K-means++ (`docs/math_proofs.md`)
- **Đã làm**:
  - Gộp `feature/t06-evaluation-and-synthetic` vào `main` (`c20bd01`), đẩy lên `origin/main` và mở nhánh `feature/t07-math-foundations`.
  - Soạn thảo đầy đủ `docs/math_proofs.md`: phát biểu hình thức bài toán phân hoạch $J(\mathcal{P}, M)$ ($n = 4.244, d = 7$), chứng minh Bổ đề 1 (bằng cả đại số lẫn Hessian $2|C|I_d \succ 0$), Định lý 1 ($J^{(t,\text{update})} \le J^{(t,\text{assign})} \le J^{(t-1)}$ kèm trường hợp xử lý cụm rỗng của `src/kmeans.py`), Định lý 2 (hội tụ sau hữu hạn bước $\le K^n$ về cực tiểu địa phương), phản ví dụ hình chữ nhật $4 \times 2$ ($J^* = 4$ vs $J_{\text{local}} = 16$), phân tích phân phối $D(x)^2$ & chặn kỳ vọng $O(\log K)$ của K-means++ (Arthur & Vassilvitskii, 2007), dàn ý trình bày trên bảng và ánh xạ 1-1 sang mã nguồn.
  - Chạy kiểm chứng `KMeansScratch` trên ví dụ $4 \times 2$ và `data/processed/features_zscore.csv` ($K = 4$, `RANDOM_STATE = 42`, `tol = 1e-9`) đối chiếu trực tiếp chuỗi `inertia_history_`.
- **Kết quả**:
  - Cả 4 cấu hình trên UCI #697 đều giảm nghiêm ngặt ở mọi vòng lặp ($\max_t (J^{(t)} - J^{(t-1)}) \le -6{,}780 \times 10^{-3} < 0$), với `kmeans++, n_init=10` đạt `J = 9513.505486`.
  - `python -m pytest -q`: xanh 100% (`24 passed`).
  - `python verify_project.py`: 0 FAIL (`no_sklearn_in_src: OK`).
- **Vấn đề**: Không.
- **Việc tiếp theo**: Đẩy nhánh `feature/t07-math-foundations` lên GitHub chờ duyệt để gộp vào `main`, sau đó xác nhận `T22` (`docs/references.md`) / `T08` (`PhieuGiaoNhiemVu_KMeans_v4.xlsx`) để khóa mốc `v0.2` hoặc chuyển sang `T09` (thực nghiệm $K = 2..10$).


## 2026-12-07 — Hoàn thiện `T09`: Thực nghiệm chọn `K = 2..10` trên UCI #697 (mặc định `z-score`)
- **Đã làm**:
  - Gộp `feature/t07-math-foundations` vào `main` (`dd241cf`), đẩy lên `origin/main` và mở nhánh `feature/t09-k-selection`.
  - Cài đặt bảng màu `OKABE_ITO`, `plot_elbow` và `plot_k_selection_metrics` trong `src/visualize.py` đúng chuẩn `report-figure-style`.
  - Tạo `src/run_experiments.py` (thuần NumPy/pandas/matplotlib, không import `sklearn`) khảo sát $K = 2..10$ trên `data/processed/features_zscore.csv` (`4.244 × 7`, `kmeans++`, `n_init = 10`, `RANDOM_STATE = 42`).
  - Viết 4 unit test trong `tests/test_experiments.py`, kiểm tra trực quan 2 hình PNG mới và cập nhật `docs/figure_notes.md`.
- **Kết quả**:
  - `python -m src.run_experiments` sinh đủ `data/processed/k_selection_metrics.csv`, `figures/k_selection_elbow.png` và `figures/k_selection_metrics.png`:
    - $K = 2$: `J = 16726.67`, `Silhouette = 0.6716`, `DBI = 0.8370`, `CH = 3292.16` (CH max), cỡ cụm `723 / 3521`.
    - $K = 3$: `J = 12808.45` (`-23.42%`), `Silhouette = 0.7133`, `DBI = 0.6237` (DBI min), `CH = 2797.80`, cỡ cụm `195 / 3509`.
    - $K = 4$: `J = 9513.51` (`-25.72%`), `Silhouette = 0.7206` (Silhouette max), `DBI = 0.9136`, `CH = 3000.11`, cỡ cụm `126 / 3443`.
    - Từ $K = 5..10$: Silhouette giảm mạnh xuống `0.3544–0.5014`, cụm nhỏ nhất còn `18–87` mẫu.
  - `python -m pytest -v`: **28 passed** (0 skipped).
  - `python verify_project.py`: 0 FAIL (`no_sklearn_in_src: OK`).
- **Vấn đề**: Các chỉ số gợi ý khác nhau (`CH -> K=2`, `DBI -> K=3`, `Silhouette -> K=4`) và xuất hiện cụm nhỏ (`126–195` mẫu) có thể chịu ảnh hưởng từ `z-score` / `noeval_2nd` / `grade == 0`; chưa chốt `D005` trước khi chạy `T10` và `T11`.
- **Việc tiếp theo**: Đẩy nhánh `feature/t09-k-selection` lên GitHub chờ duyệt để gộp vào `main`, sau đó thực hiện `T10` (phân tích độ nhạy `z-score` vs `min-max` và `random` vs `kmeans++`).


## 2026-12-08 — Hoàn thiện `T10`: Phân tích độ nhạy chuẩn hóa và khởi tạo (`src/run_sensitivity.py`)
- **Đã làm**:
  - Gộp `feature/t09-k-selection` vào `main` (`52d48c2`), đẩy lên `origin/main` và mở nhánh `feature/t10-scaler-init-sensitivity`.
  - Tạo `src/run_sensitivity.py` (thuần NumPy/pandas/matplotlib, không import `sklearn`) thực hiện: (1) so sánh `z-score` vs `min-max` trên `K = 2..10` kèm `ARI(z, mm)`, (2) kiểm tra hồ sơ cụm nhỏ nhất tại `K = 3, 4` (`noeval_*` và `grade == 0`), và (3) so sánh `random` vs `kmeans++` (`n_init = 1` qua 10 seed cố định và `n_init = 10` trên `K = 2..6`) cho cả hai phép chuẩn hóa.
  - Bổ sung 3 unit test vào `tests/test_experiments.py`, kiểm tra trực quan `figures/init_comparison.png` và cập nhật `docs/figure_notes.md`.
- **Kết quả**:
  - `python -m src.run_sensitivity` xuất `data/processed/scaler_init_comparison.csv` (58 dòng) và `figures/init_comparison.png`:
    - **So sánh chuẩn hóa**: Tại $K = 2$, `z-score` và `min-max` đồng thuận rất cao (`ARI = 0.9037`, `Sil = 0.6716` vs `0.6989`). Từ $K = 3..10$, `ARI` giảm còn `0.4421–0.6158` do `z-score` phóng đại phương sai chuẩn hóa của biến lệch `noeval_*` (`max = 2.0`), tách cụm nhỏ `126` mẫu tại `K = 4` (`noeval_2nd` TB `0.599`, `max = 2.000`) và `195` mẫu rớt điểm kỳ 2 tại `K = 3` (`grade_1st = 11.86 -> grade_2nd = 0.05`); trong khi `min-max` nén `noeval_2nd` về `[0, 1]` và giữ cụm chính cân bằng hơn (`MinSz = 695` tại `K = 3`, `194` tại `K = 4`).
    - **So sánh khởi tạo (`z-score`, `K = 4..6`, `n_init = 1`)**: `kmeans++` đạt $J$ trung bình thấp hơn rõ rệt (`K=4`: `10193.2` vs `11171.2`; `K=5`: `8394.6` vs `9768.4`; `K=6`: `6754.7` vs `7947.9`) và hội tụ ít vòng lặp hơn (`10.6–13.5` vs `14.2–38.1`); riêng với `n_init = 1` ở `K = 2, 3`, 1 seed kém may mắn khiến `J_std` của `kmeans++` cao hơn (`4092.7` và `2254.4`), khẳng định lý do cần chạy `n_init = 10`.
  - `python -m pytest -v`: **31 passed** (0 skipped).
  - `python verify_project.py`: 0 FAIL (`no_sklearn_in_src: OK`).
- **Vấn đề**: Kết quả `K >= 3` nhạy đáng kể với việc chọn `z-score` hay `min-max` (`ARI ~ 0.48–0.62`); chờ bạn xác nhận giữ `z-score` hay chuyển `min-max` (hoặc khảo sát tiếp cả hai trong `T11`) trước khi khóa `D005`.
- **Việc tiếp theo**: Đẩy nhánh `feature/t10-scaler-init-sensitivity` lên GitHub chờ duyệt để gộp vào `main`, xác nhận cấu hình chuẩn hóa cho `T11` (độ ổn định ARI nhiều seed & subsampling 80%/20%).


## 2026-12-08 (tiếp) — Hoàn thiện `T11`: Đánh giá độ ổn định ARI và chuẩn bị căn cứ Cổng `D005`
- **Đã làm**:
  - Gộp `feature/t10-scaler-init-sensitivity` vào `main` (`3940b74`), đẩy lên `origin/main` và mở nhánh `feature/t11-stability-ari`.
  - Tạo `src/run_stability.py` (thuần NumPy/pandas/matplotlib, không import `sklearn`) chạy kiểm định `multi_seed` (`10` seed, `K = 2..10`) và `subsample_80_20` (`20` lượt 80%/20% + `predict()`, `K = 2..6`) cho cả `z-score` và `min-max`, kèm xem trước hồ sơ thang gốc ở `K = 3, 4`.
  - Bổ sung 2 unit test vào `tests/test_experiments.py`, kiểm tra trực quan `figures/stability_ari.png` và cập nhật `docs/figure_notes.md`.
- **Kết quả**:
  - `python -m src.run_stability` xuất `data/processed/stability_ari.csv` (28 dòng) và `figures/stability_ari.png`:
    - **Qua 10 seed (`n_init = 10`)**: `z-score` đạt `ARI = 1.0000` (`K=2, 3`), `0.9995 ± 0.0005` (`K=4`), giảm còn `0.8941 ± 0.1858` ở `K=5`; `min-max` đạt **`1.0000 ± 0.0000` ở cả `K = 2, 3, 4`** và `0.9978 ± 0.0043` ở `K = 5`.
    - **Subsampling 80%/20% + `predict()` (20 lượt)**: `K = 4` ổn định rất cao ở cả hai phép chuẩn hóa — `z-score` đạt `0.9922 ± 0.0082` (`heldout = 0.9898`), `min-max` đạt **`0.9935 ± 0.0070` (`heldout = 0.9953`)**; riêng `K = 5` trên `z-score` tụt mạnh xuống `0.6143 ± 0.1824`.
    - **Xem trước hồ sơ cụm (`K = 4`)**: `z-score` gom `81.1%` (`3.443` SV) vào cụm chính và tách `126` SV `noeval` cao (`ne2 = 0.60`), trong khi `min-max` tách cân bằng 4 hồ sơ rõ rệt (`62.3%` đạt cao `13.04/13.06`; `20.6%` trung bình khá `11.82/11.81`; `4.6%` rớt kỳ 2 `11.84 -> 0.00`; `12.6%` yếu ngay kỳ 1 `0.00/0.83`).
  - `python -m pytest -v`: **33 passed** (0 skipped).
  - `python verify_project.py`: 0 FAIL (`no_sklearn_in_src: OK`).
- **Vấn đề**: Chưa chốt `D005` — chờ sinh viên chọn cấu hình cuối (`scaler` và `K`) trước khi sang `T12`.
- **Việc tiếp theo**: Đẩy nhánh `feature/t11-stability-ari` lên GitHub chờ duyệt, sinh viên tự chốt Cổng `D005` vào `docs/decisions.md` và chuyển sang `T12` (trực quan hóa PCA 2D, tâm cụm và đặt tên hồ sơ học tập).


## 2026-12-08 (tiếp) — Chốt Cổng `D005` (`min-max`, `K = 4`) và hoàn thiện `T12` (`src/visualize.py`, `src/run_profiling.py`)
- **Đã làm**:
  - Gộp `feature/t11-stability-ari` vào `main` (`9d9ff0d`), đẩy lên `origin/main` và mở nhánh `feature/t12-cluster-profiling`.
  - Ghi nhận quyết định của sinh viên tại Cổng `D005` và `D_FEAT` vào `docs/decisions.md`: chọn **`K = 4`** với chuẩn hóa **`min-max`** (`kmeans++`, `n_init = 10`, `RANDOM_STATE = 42`).
  - Hoàn thiện hoàn toàn `src/visualize.py` (gỡ bỏ mọi khung `NotImplementedError`): `compute_pca_2d` (NumPy SVD với quy ước dấu xác định), `plot_pca_2d`, `plot_cluster_centers` (heatmap kèm giá trị thang gốc).
  - Tạo `src/run_profiling.py` xuất `data/processed/cluster_assignments.csv` (`4.244` dòng), `data/processed/cluster_profiles.csv`, `figures/pca_2d.png`, `figures/cluster_centers.png`; soạn `docs/cluster_interpretation.md`; bổ sung 3 test đối chiếu `sklearn.decomposition.PCA` vào `tests/test_visualize.py`.
- **Kết quả**:
  - Mô hình chốt `D005`: `J = 257.1760`, `n_iter = 16`, `Silhouette = 0.5497`, `DBI = 0.7288`, `CH = 7862.44`.
  - PCA 2D giữ lại **`89.63%` phương sai** (`PC1 = 82.45%`, `PC2 = 7.18%`, `PC7 = 0.00%` do `grade_delta = grade_2nd - grade_1st`).
  - Bốn cụm tách rõ (`n = 4.244`): Cụm 0 (`2.642`, `62.3%`, đạt cao `0.93/0.93`, điểm `13.04/13.06`), Cụm 1 (`874`, `20.6%`, tiến độ TB `0.61/0.52`, điểm `11.82/11.81`), Cụm 2 (`534`, `12.6%`, trì trệ từ kỳ 1 `0.00/0.83`, `100%` điểm 0 kỳ 1), Cụm 3 (`194`, `4.6%`, đứt gãy kỳ 2 `11.84 -> 0.00`, `delta = -11.84`).
  - `python -m pytest -v`: **36 passed** (0 skipped); `python verify_project.py`: **31 OK, 1 WARN, 0 FAIL** (`skeleton_modules: OK`, `no_sklearn_in_src: OK`).
- **Vấn đề**: Không; đã đề xuất 4 tên hồ sơ học tập trong `docs/cluster_interpretation.md` để sinh viên duyệt/chỉnh trước `T13`.
- **Việc tiếp theo**: Đẩy nhánh `feature/t12-cluster-profiling` lên GitHub chờ duyệt để gộp vào `main`, sau đó thực hiện `T13` (kiểm chứng hậu nghiệm với `Target`, `PROFILE_COLS` và xếp loại điểm).
