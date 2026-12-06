# Kế hoạch hoàn thiện đồ án: Ứng dụng K-means phân cụm sinh viên

- **Đề tài**: Ứng dụng thuật toán K-means trong phân cụm dữ liệu sinh viên dựa trên kết quả học tập (Đồ án tốt nghiệp Toán-Tin, HUST, học kỳ 2026.1).
- **Dữ liệu chính**: UCI #697 (4.424 sinh viên; Realinho et al., 2021, DOI `10.24432/C5MC89`) + bộ dữ liệu mô phỏng có kiểm soát để kiểm chứng thuật toán và chỉ số chọn $K$.
- **Lập kế hoạch**: 28/11/2026 | **Cập nhật gần nhất**: 06/12/2026 (đồng bộ sau khi xong `T01`–`T05`).
- **Nguyên tắc tiến độ (chốt ngày 06/12/2026)**: **Ưu tiên chất lượng và độ chặt chẽ học thuật theo từng mốc (milestone-driven)**; lịch bảo vệ linh hoạt — hoàn thiện sạch toàn bộ mã nguồn, thực nghiệm, slide và báo cáo rồi mới bảo vệ. Tuy nhiên vẫn duy trì kỷ luật **đóng băng thực nghiệm trước pha viết báo cáo/slide** và **ưu tiên hoàn thiện Slide thuyết trình trước Báo cáo LaTeX chi tiết**.

---

## 1. Hiện trạng thực tế (cập nhật 06/12/2026)

### 1.1. Tài liệu quy tắc, cấu hình, công cụ kiểm tra và GitHub
- **Repo Git & GitHub**: Thư mục mã nguồn `code/` đã kết nối `origin` (`Minha-make/kmeans-student-clustering`); làm việc theo quy trình nhánh `feature/tXX-...` + commit nhỏ + chờ duyệt trước khi gộp `main`. Đã gắn mốc **`v0.1`** cho giai đoạn `T01`–`T05`.
- **Quy tắc & kỹ năng cục bộ (không đẩy GitHub)**: `code/.agents/rules/AGENTS.md` (`trigger: always_on`), 5 skill dưới `code/.agents/skills/` (`kmeans-implementation-review`, `clustering-evaluation-protocol`, `report-figure-style`, `check`, `progress`) và `code/verify_project.py` đang hoạt động ổn định.
- **Tài liệu nền trong `code/docs/`**: Đã có `PROJECT_BRIEF.md`, `data_dictionary.md`, `decisions.md`, `progress.md`, `figure_notes.md`, `eda_summary.md`, `PLAN.md` (và `ai_usage_log.md` nội bộ). Còn thiếu `references.md` (`T22`) và `math_proofs.md` (`T07`).
- **Môi trường Python**: `code/.venv/` (Python 3.12.10; `numpy 2.5.5`, `pandas 3.1.1`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`, `ucimlrepo 0.0.7`, `pytest 9.2.0`, `scipy 1.18.1`).
- **Kiểm tra tự động gần nhất**: `pytest -q` đạt **16 passed** (0 skipped); `verify_project.py --no-tests` đạt **29 OK, 3 WARN, 0 FAIL** (`no_sklearn_in_src: OK`).

### 1.2. Hiện trạng từng hạng mục sản phẩm
| Hạng mục | Trạng thái | Ghi chú thực tế trên đĩa |
| :--- | :--- | :--- |
| `code/src/config.py`, `src/data_loader.py` | **HOÀN THÀNH** | Đã tải cache `code/data/raw/uci697_full.csv` (4.424 × 37, loại trừ khỏi Git) |
| `code/src/features.py`, `tests/test_features.py` | **HOÀN THÀNH (`T02`)** | Thuần NumPy/pandas, 22 cột `FORBIDDEN_IN_X`, 6 test khớp `sklearn` `< 1e-12` |
| `code/src/run_eda.py`, `tests/test_eda.py` | **HOÀN THÀNH (`T03`)** | 7 CSV trong `data/processed/`, 5 PNG trong `figures/`, `docs/eda_summary.md`, 4 test xanh |
| Chốt `X` (`D003`, `D004`, `D_FEAT`) | **HOÀN THÀNH (`T04`)** | 4.244 dòng × 7 đặc trưng `FEATURE_COLS_MAIN`, sạch `NaN/inf`, tách biệt `Target` |
| `code/src/kmeans.py`, `tests/test_kmeans.py` | **HOÀN THÀNH (`T05`)** | `KMeansScratch` thuần NumPy, 6 test xanh; cùng tâm khởi tạo $K=4$ khớp `sklearn` `ARI = 1.0`, `rel_diff_J = 0` |
| `code/src/evaluation.py`, `src/synthetic_data.py` | **ĐANG LÀM (`T06`)** | Nhánh `feature/t06-evaluation-and-synthetic` |
| `code/docs/math_proofs.md` | **CHƯA LÀM (`T07`)** | Tiếp theo sau `T06` |
| `code/src/visualize.py` | **KHUNG TODO (`T12`)** | 3 hàm vẽ chờ giai đoạn trực quan hóa cụm |
| `code/docs/references.md` | **CHỜ XÁC NHẬN (`T22`)** | `report/slides/refs.bib` đã có 6 nguồn; chờ bạn xác nhận đã đọc & bổ sung nguồn gốc chỉ số |
| `report/slides/` (Slide Beamer) | **ĐÃ CÓ KHUNG + PHẦN 1–4** | `slides_progress.tex`, `slides_defense.tex`, `sections/01–05`, `refs.bib`, `KichBan_ThuyetTrinh_KMeans_Slides.docx` (LuaLaTeX HUST theme, chờ điền Phần 5 sau thực nghiệm) |
| Báo cáo LaTeX (`report/`) | **CHƯA LÀM (`T16`, `T17`)** | Làm bằng LaTeX sau khi chốt Slide (`T19`); chờ template LaTeX báo cáo của Khoa/GVHD |
| `PhieuGiaoNhiemVu_KMeans_v4.xlsx` | **CHỜ CẬP NHẬT (`T08`)** | Hiện tại gốc dự án đang có bản `v3` |

---

## 2. Cổng quyết định (Decision Gates)

| Mã | Câu hỏi quyết định | Trạng thái | Lựa chọn / Căn cứ | Việc liên quan |
| :--- | :--- | :--- | :--- | :--- |
| **D000** | Bộ tài liệu nền, skill và `verify_project.py` | **Đã chốt (`T01`)** | Tạo đủ `docs/*.md`, 5 skill, `verify_project.py`, giữ `.agents/rules/AGENTS.md` | Xong |
| **D003** | Xử lý các dòng có `grade == 0` | **Đã chốt — PA A (`T04`)** | Giữ nguyên `grade == 0` trên cả 4.244 dòng + giữ cờ `grade_zero_1st/2nd` (732 dòng điểm 0 chứa 674 `Dropout`) | Xong (`T09`–`T15`) |
| **D004** | Xử lý biến ngành học (`Course`) | **Đã chốt — PA A (`T04`)** | Giữ cả 17 ngành sau lọc ($\max \eta^2 = 0{,}0796 < 8\%$); giữ `Course` ở `PROFILE_COLS` | Xong (`T09`–`T15`) |
| **D_FEAT** | Tập đặc trưng cuối trong `X` & chuẩn hóa chính | **Chốt đặc trưng PA A; chuẩn hóa mặc định `z-score`** | Giữ đủ 7 đặc trưng `FEATURE_COLS_MAIN`. Chạy `T09` mặc định bằng `z-score`, sau đó đối chiếu độ nhạy với `min-max` ở `T10` (chỉ đổi mặc định nếu `z-score` lộ bất thường nghiêm trọng, đặc biệt liên quan `noeval_2nd`) | `T09`, `T10` |
| **D_FMT** | Định dạng báo cáo, ưu tiên slide & mốc bảo vệ | **Đã chốt hướng; lịch linh hoạt** | Báo cáo **LaTeX** (chờ template); **ưu tiên hoàn thiện Slide Beamer trước** báo cáo; lịch nộp/bảo vệ linh hoạt theo tiến độ hoàn thiện | `T19`, `T16`, `T17` |
| **D_T05** | Ngưỡng đối chiếu `KMeansScratch` vs `sklearn` | **Đạt thực tế; chờ GVHD xác nhận** | Đạt `ARI = 1.0`, `rel_diff_J = 0` khi cùng tâm khởi tạo (`K = 4`) | `T08` |
| **D_SCOPE** | Quy tắc hạng mục Mở rộng (`T14`, `T18`) | **Đã chốt** | Ưu tiên hoàn thành sạch toàn bộ Bắt buộc + Nên có trước; `T14` và `T18` làm thêm nếu muốn mở rộng trước khi khóa mốc | `T14`, `T18` |
| **D005** | Chọn số cụm $K$ chính thức ($K \in \{2,\dots,10\}$) | **Chờ thực nghiệm (`T09`–`T11`)** | Đồng thuận Elbow ($J$), Silhouette, DBI, CH + độ nhạy `T10` + độ ổn định ARI `T11` + diễn giải hồ sơ học tập | `T12`–`T21` |

---

## 3. Danh sách công việc chi tiết (`T01`–`T22`)

> Quy ước chung theo `code/.agents/rules/AGENTS.md`: không bịa số liệu hay tài liệu tham khảo; thuật toán và chỉ số lõi trong `code/src/` chỉ dùng **NumPy** (`sklearn` chỉ dùng đối chiếu trong `tests/`); `Target`, biến phân loại mã hóa số và biến kinh tế vĩ mô không bao giờ vào `X`; `RANDOM_STATE = 42` lấy từ `src/config.py`; ghi mọi lần dùng AI đáng kể vào `code/docs/ai_usage_log.md` (nội bộ, không đẩy GitHub); làm việc theo nhánh `feature/tXX-...` với commit nhỏ và **dừng chờ duyệt trước khi gộp `main`**.

### Giai đoạn 1 — Nền tảng, Tiền xử lý, EDA và K-means lõi (`T01`–`T05`, **ĐÃ HOÀN THÀNH — Tag `v0.1`**)
- **`T01` (Đã xong — `157aed0`)**: Khởi tạo tài liệu nền `docs/*.md`, 5 skill cục bộ, `.gitignore`, `README.md`, `requirements.txt`, tải cache UCI #697 (4.424 × 37).
- **`T02` (Đã xong — `8d2cd0e`)**: Cài đặt `src/features.py` (`build_features`, `select_X`, `ZScoreScaler`, `MinMaxScaler`, 22 cột `FORBIDDEN_IN_X`) và 6 test trong `tests/test_features.py`.
- **`T03` (Đã xong — `1795be4`)**: Cài đặt `src/run_eda.py` + `tests/test_eda.py`; sinh 7 CSV, 5 hình PNG, `docs/eda_summary.md`, cập nhật `docs/figure_notes.md`. Phát hiện cần theo dõi ở Giai đoạn 3: `noeval_2nd` có `max = 2.0` (`without evaluations > enrolled`, >93% bằng 0) và có 5 cặp tương quan Pearson $|r| > 0{,}8$ (max `0.8593`).
- **`T04` (Đã xong — `b9201d9`)**: Chốt `D003` (PA A), `D004` (PA A), `D_FEAT` (PA A — 7 đặc trưng trên 4.244 dòng sạch `NaN/inf`).
- **`T05` (Đã xong — `06f4e24`)**: Cài đặt `KMeansScratch` thuần NumPy trong `src/kmeans.py`, 6 test trong `tests/test_kmeans.py`; đối chiếu `sklearn` trên `features_zscore.csv` ($K=4$): cùng tâm đạt `ARI = 1.0`, `rel_diff_J = 0`; `n_init=10` đạt `ARI = 0.999844`, `rel_diff_J = 1.077e-5`.

---

### Giai đoạn 2 — Chỉ số đánh giá, Dữ liệu mô phỏng, Cơ sở toán học và TLTK (`T06`–`T08`, `T22` — Mốc Tag `v0.2`)

### T06. Bộ dữ liệu mô phỏng có kiểm soát và chỉ số đánh giá (`src/evaluation.py`)
- **Tầng / Giờ ước lượng**: Bắt buộc | 5,0h | **Phụ thuộc**: T05 | **Nhánh Git**: `feature/t06-evaluation-and-synthetic`
- **File**: `code/src/evaluation.py`, `code/src/synthetic_data.py`, `code/tests/test_evaluation.py`
- **Tiêu chí hoàn thành**:
  - Tự cài thuần NumPy các hàm `adjusted_rand_index`, `elbow`, `silhouette` (vector hóa theo lô chạy `< 5s` trên 4.244 dòng), `davies_bouldin`, `calinski_harabasz`, `stability_ari` và `subsample_stability_ari` (80%/20% không hoàn lại + `predict()`).
  - Các chỉ số khớp `sklearn.metrics` sai số `< 1e-8` (không import `sklearn` trong `src/`).
  - Trên bộ dữ liệu mô phỏng biết trước $K^*$ (chiều $d = 7$), các chỉ số nội chọn đúng $K^*$ và `ARI >= 0.95` so với nhãn thật; `pytest` và `verify_project.py` xanh.
- **Cách kiểm tra**: `python -m pytest -q`; `python -m src.synthetic_data`; `python verify_project.py`.
- **Phần bạn tự làm/hiểu**: Nắm rõ công thức, miền giá trị, ý nghĩa hình học của Silhouette, DBI, CH và bảng ngẫu nhiên của ARI.

### T07. Phần Toán học: phát biểu hình thức, chứng minh $J$ không tăng và K-means++
- **Tầng / Giờ ước lượng**: Bắt buộc | 3,5h | **Phụ thuộc**: T05, T06 | **Nhánh Git**: `feature/t07-math-foundations`
- **File**: `code/docs/math_proofs.md`
- **Tiêu chí hoàn thành**: Đủ 3 phần: (1) phát biểu hình thức bài toán phân hoạch $X \in \mathbb{R}^{n\times d}$; (2) chứng minh $J^{(t,\text{assign})} \le J^{(t-1)}$ và $J^{(t,\text{update})} \le J^{(t,\text{assign})}$ kèm lập luận hữu hạn $\le K^n$ phân hoạch nên hội tụ về cực tiểu địa phương sau hữu hạn bước (có ví dụ nhỏ minh họa cực tiểu địa phương vs toàn cục); (3) phân tích phân phối chọn tâm $D(x)^2$ của K-means++ và ý nghĩa chặn kỳ vọng $O(\log K)$ (đối chiếu Arthur & Vassilvitskii, 2007).
- **Cách kiểm tra**: Soát từng bước đại số và đối chiếu với đường giảm `inertia_history_` thực tế từ `KMeansScratch`.
- **Phần bạn tự làm/hiểu**: **Tự hiểu và trình bày trôi chảy chứng minh hội tụ trên bảng** khi hội đồng hỏi.

### T08. Cập nhật Phiếu giao nhiệm vụ lên v4 và trao đổi GVHD *(Bạn tự làm)*
- **Tầng / Giờ ước lượng**: Bắt buộc | 1,5h | **Phụ thuộc**: T04, T07 | **Nhánh Git**: Không (file `.xlsx` ngoài repo)
- **File**: `PhieuGiaoNhiemVu_KMeans_v4.xlsx` (tại gốc `paper_making/`)
- **Tiêu chí hoàn thành**: Cập nhật đúng dữ liệu UCI #697, bộ 7 đặc trưng đã chốt, phân tầng Mở rộng, tiêu chí đối chiếu `T05` và gửi GVHD xác nhận; ghi phản hồi vào `code/docs/decisions.md`.
- **Phần bạn tự làm/hiểu**: **100% bạn tự soạn và trao đổi trực tiếp với GVHD**.

### T22. Chốt danh mục tài liệu tham khảo đã đọc (`code/docs/references.md`) *(Bạn xác nhận nguồn)*
- **Tầng / Giờ ước lượng**: Bắt buộc | 1,5h | **Phụ thuộc**: T01 | **Nhánh Git**: `feature/t22-references`
- **File**: `code/docs/references.md` (đồng bộ với `report/slides/refs.bib`)
- **Tiêu chí hoàn thành**: Danh sách **6–10 nguồn thật do bạn xác nhận đã đọc** (khởi đầu từ 6 nguồn đã xác minh trong `report/slides/refs.bib`, cân nhắc bổ sung bài gốc các chỉ số Silhouette — Rousseeuw 1987, Davies-Bouldin 1979, Calinski-Harabasz 1974, ARI — Hubert & Arabie 1985 sau khi bạn tự đọc/kiểm tra); **agent tuyệt đối không tự bịa nguồn**.
- **Phần bạn tự làm/hiểu**: **100% bạn tự đọc và xác nhận danh sách nguồn trích dẫn**.

---

### Giai đoạn 3 — Thực nghiệm trên UCI #697 và Đóng băng kết quả (`T09`–`T15` — Mốc Tag `v0.5`)

### T09. Thực nghiệm chọn $K$ trên UCI #697 (`K = 2..10`, mặc định `z-score`)
- **Tầng / Giờ ước lượng**: Bắt buộc | 3,5h | **Phụ thuộc**: T04, T06 | **Nhánh Git**: `feature/t09-k-selection`
- **File**: `code/src/run_experiments.py`, `code/data/processed/k_selection_metrics.csv`, `code/figures/k_selection_*.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: `python -m src.run_experiments` chạy một lệnh với `RANDOM_STATE = 42`, mặc định `z-score`; xuất đủ bảng $J$, Silhouette, DBI, CH cho mọi $K \in [2, 10]$ và biểu đồ Elbow/đa chỉ số đúng chuẩn `report-figure-style`.
- **Phần bạn tự làm/hiểu**: Đọc hiểu sự đánh đổi giữa 4 chỉ số trên toàn dải $K = 2..10$.

### T10. Phân tích độ nhạy chuẩn hóa (`z-score` vs `min-max`) và khởi tạo (`random` vs `kmeans++`)
- **Tầng / Giờ ước lượng**: Nên có | 2,0h | **Phụ thuộc**: T09 | **Nhánh Git**: `feature/t10-scaler-init-sensitivity`
- **File**: `code/data/processed/scaler_init_comparison.csv`, `code/figures/init_comparison.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: So sánh `z-score` vs `min-max` (lưu ý kiểm tra riêng ảnh hưởng ngoại lai `noeval_2nd max = 2.0` dưới `z-score`) và `random` vs `kmeans++` gồm $J$ cuối, số vòng lặp hội tụ, Silhouette và `ARI` qua tập seed cố định từ `RANDOM_STATE`; xác nhận giữ nguyên hay điều chỉnh chuẩn hóa chính trong `decisions.md`.
- **Phần bạn tự làm/hiểu**: Giải thích vì sao chuẩn hóa ảnh hưởng khoảng cách Euclid và lợi thế thực nghiệm của K-means++.

### T11. Đánh giá độ ổn định ARI (nhiều seed & subsampling 80%/20%) và chốt Cổng `D005`
- **Tầng / Giờ ước lượng**: Nên có *(riêng chốt D005 là Bắt buộc)* | 3,0h | **Phụ thuộc**: T09, T10 | **Nhánh Git**: `feature/t11-stability-ari`
- **File**: `code/data/processed/stability_ari.csv`, `code/docs/decisions.md`
- **Tiêu chí hoàn thành**: Cho các $K$ ứng viên trong dải `2..10`, tính: (1) độ ổn định qua 10 seed khác nhau (`stability_ari`); (2) **subsampling không hoàn lại 80%/20%** (`subsample_stability_ari`): huấn luyện trên 80% mẫu, gán 20% mẫu còn lại về tâm gần nhất bằng `predict()`, rồi so ARI với phân hoạch trên toàn bộ dữ liệu (kèm thống kê `mean_ari`, `std_ari`, `min_ari`). Bạn tự chốt số cụm $K$ cuối (`D005`) vào `decisions.md`.
- **Phần bạn tự làm/hiểu**: **Tự quyết định số cụm $K$ cuối (`D005`)** theo đồng thuận chỉ số, độ ổn định và ý nghĩa hồ sơ học tập.

### T12. Trực quan hóa cụm cuối (PCA 2D, tâm cụm), diễn giải & đặt tên "hồ sơ học tập"
- **Tầng / Giờ ước lượng**: Bắt buộc | 4,0h | **Phụ thuộc**: T11 (`D005`) | **Nhánh Git**: `feature/t12-cluster-profiling`
- **File**: `code/src/visualize.py`, `code/data/processed/{cluster_assignments.csv,cluster_profiles.csv}`, `code/figures/{pca_2d.png,cluster_centers.png}`, `code/docs/{cluster_interpretation.md,figure_notes.md}`
- **Tiêu chí hoàn thành**: Cài đặt hoàn chỉnh `src/visualize.py` (`plot_elbow`, `plot_pca_2d` thuần NumPy SVD in rõ % phương sai giữ lại, `plot_cluster_centers`); xuất bảng quy mô, tâm cụm ở cả thang chuẩn hóa và thang gốc; phân tích rõ ảnh hưởng của nhóm `grade == 0`, `noeval_*` và 5 cặp tương quan cao $|r| > 0{,}8$ lên cấu trúc cụm; bạn đặt tên "hồ sơ học tập" cho từng cụm.
- **Phần bạn tự làm/hiểu**: **Tự đặt tên cụm và viết mô tả hồ sơ học tập** (không gán nhãn máy móc Giỏi/Khá/TB/Yếu).

### T13. Kiểm chứng hậu nghiệm với `Target`, `PROFILE_COLS` và so sánh với xếp loại theo điểm
- **Tầng / Giờ ước lượng**: Bắt buộc | 3,0h | **Phụ thuộc**: T12 | **Nhánh Git**: `feature/t13-target-grade-validation`
- **File**: `code/data/processed/{cluster_vs_target_all.csv,cluster_vs_target_binary.csv,cluster_vs_grade_band.csv}`, `code/figures/cluster_vs_target.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: Đúng quy trình skill `clustering-evaluation-protocol`: xuất **2 bảng chéo** giữa cụm và `Target` — **(1) chỉ 2 lớp `Dropout` vs `Graduate`** và **(2) đủ 3 lớp** (số lượng và %); xuất bảng chéo và `ARI` giữa cụm với xếp loại theo điểm trung bình (chỉ rõ các trường hợp cùng mức điểm nhưng khác cụm do `noeval` hoặc `grade_delta`); đối chiếu thêm `PROFILE_COLS` (`Debtor`, `Scholarship holder`, `Tuition fees up to date`, `Course`).
- **Phần bạn tự làm/hiểu**: Diễn giải giá trị tăng thêm của phân cụm đa chiều so với xếp loại điểm một chiều.

### T14. *(Tùy chọn / Mở rộng)* So sánh K-means với GMM, Hierarchical (và DBSCAN)
- **Tầng / Giờ ước lượng**: Mở rộng | 3,5h | **Phụ thuộc**: T13 | **Nhánh Git**: `feature/t14-compare-algorithms`
- **File**: `code/src/run_benchmark.py` *(chỉ chạy đối chiếu, cân nhắc đặt trong script benchmark riêng theo quy tắc `no_sklearn_in_src`)*, `code/data/processed/algorithm_comparison.csv`
- **Lưu ý kỹ thuật**: Do `verify_project.py` cấm import `sklearn` trong `code/src/`, nếu thực hiện `T14` cần thống nhất vị trí script (ví dụ `code/benchmarks/run_benchmark.py`) hoặc cập nhật quy tắc trước khi làm. Có thể bỏ qua mà không ảnh hưởng cốt lõi đồ án.

### T15. Đóng băng toàn bộ kết quả thực nghiệm (Mốc Tag `v0.5`)
- **Tầng / Giờ ước lượng**: Bắt buộc | 2,0h | **Phụ thuộc**: T13 (và T14 nếu làm) | **Nhánh Git**: `feature/t15-freeze-results`
- **File**: `code/docs/results_manifest.md`, `code/docs/progress.md`
- **Tiêu chí hoàn thành**: Chạy lại toàn bộ chuỗi script từ dữ liệu cache đến biểu đồ cuối trong một lượt sạch (`pytest -q` xanh 100%, `verify_project.py` đạt 0 FAIL); ghi rõ mọi lệnh, seed và tên file kết quả; sau mốc này **không thay đổi số liệu thực nghiệm** trong lúc làm Slide và Báo cáo.

---

### Giai đoạn 4 — Ưu tiên hoàn thiện Slide thuyết trình (`T19`), sau đó viết Báo cáo LaTeX & Tập dượt (`T16`–`T21` — Tag `v0.8`, `v1.0`)

### T19. Hoàn thiện Slide bảo vệ HUST Beamer và kịch bản thuyết trình *(Ưu tiên trước Báo cáo)*
- **Tầng / Giờ ước lượng**: Bắt buộc | 4,0h | **Phụ thuộc**: T07, T15 | **Nhánh Git**: `feature/t19-slides-defense` *(hoặc cập nhật tại `report/slides/`)*
- **File**: `report/slides/slides_defense.tex`, `report/slides/sections/05_defense_placeholders.tex` (và các section liên quan), `report/slides/refs.bib`, `report/slides/slides_defense.pdf`, `report/KichBan_ThuyetTrinh_KMeans_Slides.docx`
- **Tiêu chí hoàn thành**: Tận dụng khung HUST Beamer sẵn có (Phần 1–4 đã dựng), điền đầy đủ kết quả đã đóng băng (`T15`) vào Phần 5 (chọn $K$, độ nhạy, ổn định ARI, hồ sơ cụm, đối chiếu `Target`/xếp loại điểm, kết luận & hạn chế) + 4–5 slide phụ Q&A; biên dịch `LuaLaTeX + Biber` sạch 0 lỗi / 0 `Overfull`; đồng bộ 100% số liệu với `results_manifest.md` và cập nhật kịch bản thuyết trình.
- **Phần bạn tự làm/hiểu**: Tự sắp xếp mạch nói và kiểm soát mật độ chữ trên từng slide.

### T16. Viết Báo cáo LaTeX Phần 1 (Chương 1–3: Mở đầu, Cơ sở toán học, Dữ liệu & Tiền xử lý)
- **Tầng / Giờ ước lượng**: Bắt buộc | 8,5h | **Phụ thuộc**: T07, T15, T19, T22, D_FMT (template LaTeX) | **Nhánh Git**: `feature/t16-report-ch1-3`
- **File**: `report/` (mã nguồn LaTeX theo template Khoa/GVHD)
- **Tiêu chí hoàn thành**: Đủ 3 chương đầu theo mẫu LaTeX; tích hợp đầy đủ chứng minh từ `T07`; trích dẫn 100% khớp `code/docs/references.md` (`T22`); toàn bộ số liệu Chương 3 khớp `eda_summary.md` và `filter_log.csv`.
- **Phần bạn tự làm/hiểu**: **Tự biên tập văn phong học thuật, rà chứng minh toán và xác thực TLTK**.

### T17. Viết Báo cáo LaTeX Phần 2 + chuẩn hóa hình in (Chương 4–6: Thực nghiệm, Phân tích cụm, Kết luận & TLTK)
- **Tầng / Giờ ước lượng**: Bắt buộc | 10,0h | **Phụ thuộc**: T15, T16 | **Nhánh Git**: `feature/t17-report-ch4-6`
- **File**: `report/`, tinh chỉnh trình bày hình trong `code/figures/` (nếu cần, không đổi số liệu), `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: Đủ Chương Thực nghiệm, Phân tích hồ sơ cụm, Đối chiếu `Target`/điểm, Hạn chế & Kết luận, Danh mục TLTK; 100% số liệu khớp `results_manifest.md`.
- **Phần bạn tự làm/hiểu**: **Tự viết và thẩm định phần đánh giá hạn chế, ý nghĩa thực tiễn và Kết luận**.

### T18. *(Tùy chọn / Mở rộng)* Dashboard Streamlit minh họa
- **Tầng / Giờ ước lượng**: Mở rộng | 3,5h | **Phụ thuộc**: T15, T17 | **Nhánh Git**: `feature/t18-streamlit-dashboard`
- **File**: `code/src/app_dashboard.py` (chỉ thêm `streamlit` vào `requirements.txt` nếu bạn duyệt làm)
- **Tiêu chí hoàn thành**: Đọc kết quả đã đóng băng (`cluster_assignments.csv`, `cluster_profiles.csv`) để minh họa trực quan các cụm mà không chạy thí nghiệm mới.

### T20. Rà soát toàn văn Báo cáo LaTeX và chốt Slide bản cuối (Mốc Tag `v1.0`)
- **Tầng / Giờ ước lượng**: Bắt buộc | 5,0h | **Phụ thuộc**: T17, T19 | **Nhánh Git**: `feature/t20-final-polish`
- **File**: `report/` (bản PDF cuối của báo cáo & slide), `code/docs/{progress.md,ai_usage_log.md}`
- **Tiêu chí hoàn thành**: Đánh số hình/bảng/mục lục/trích dẫn chính xác; `python -m pytest -q` và `python verify_project.py` xanh 100%; toàn bộ số liệu báo cáo và slide khớp tuyệt đối `results_manifest.md`.

### T21. Tập dượt bảo vệ bấm giờ và luyện Q&A phản biện *(Bạn tự làm)*
- **Tầng / Giờ ước lượng**: Bắt buộc | 4,0h | **Phụ thuộc**: T20 | **Nhánh Git**: Không
- **File**: `report/qa_notes.md` (tùy chọn)
- **Tiêu chí hoàn thành**: Thuyết trình bấm giờ tối thiểu 2 lượt đúng khung thời gian; trả lời trôi chảy 8–10 câu hỏi cốt lõi (chứng minh hội tụ $J$, K-means++, điểm `0`, ngoại lai `noeval`, tương quan cao, chọn $K$, cụm vs điểm trung bình).

---

## 4. Lộ trình theo giai đoạn (linh hoạt theo chất lượng, không ép hạn cứng)

> Sau trao đổi ngày `06/12/2026`, tiến độ chạy theo **thứ tự mốc hoàn thiện** (*xong sạch từng bước rồi mới bảo vệ*), vẫn ưu tiên giữ nhẹ khi bạn có BTL môn khác (`15/12–22/12`) và giữ nguyên thứ tự **Đóng băng thực nghiệm → Slide trước → Báo cáo LaTeX sau**.

| Giai đoạn | Các mã việc | Khối lượng chính | Mốc / Tag Git | Tiêu chí chuyển giai đoạn |
| :--- | :--- | ---: | :---: | :--- |
| **GĐ 1** *(Đã xong)* | `T01`, `T02`, `T03`, `T04`, `T05` | 15,0h *(xong)* | **`v0.1`** | `16 passed`, `KMeansScratch` khớp `sklearn` `ARI = 1.0` |
| **GĐ 2** *(Hiện tại)* | `T06`, `T07`, `T08` *(bạn)*, `T22` *(bạn)* | 11,5h | **`v0.2`** | `test_evaluation.py` xanh `< 1e-8`, mô phỏng chọn đúng $K^*$ (`ARI >= 0.95`), xong `math_proofs.md` và `references.md` |
| **GĐ 3** *(Thực nghiệm)* | `T09`, `T10`, `T11` (`D005`), `T12`, `T13`, `T15` *(+ `T14` tùy chọn)* | 17,5h *(+3,5h)* | **`v0.5`** | **Đóng băng thực nghiệm**: chạy lại 1 lượt sạch từ cache, `verify_project.py` 0 FAIL, chốt `results_manifest.md` |
| **GĐ 4A** *(Slide trước)* | `T19` | 4,0h | **`v0.7`** | Biên dịch sạch `slides_defense.pdf` + slide Q&A + kịch bản khớp `results_manifest.md` |
| **GĐ 4B** *(Báo cáo & Tập dượt)* | `T16`, `T17`, `T20`, `T21` *(+ `T18` tùy chọn)* | 27,5h *(+3,5h)* | **`v0.8` → `v1.0`** | Báo cáo LaTeX + Slide bản nộp cuối khớp 100% nguồn dữ liệu; luyện tập dượt xong |
| **Tổng còn lại** | `T06`–`T22` (không gồm Mở rộng) | **60,5h** | — | Hoàn thiện trọn vẹn, không đánh đổi chất lượng |

---

## 5. Cổng chất lượng theo từng mốc Tag

- **Mốc `v0.1` (`T01`–`T05`, đã đạt)**:
  - [x] `pytest -q` đạt `16 passed`; `verify_project.py` 0 FAIL; `KMeansScratch` khớp `sklearn` (`ARI = 1.0`).
  - [x] Đẩy nhánh lên GitHub, gộp vào `main`, gắn tag `v0.1`.
- **Mốc `v0.2` (Xong Giai đoạn 2: `T06`, `T07`, `T08`, `T22`)**:
  - [ ] `pytest -q` xanh toàn bộ (`features`, `eda`, `kmeans`, `evaluation`); `verify_project.py` 0 FAIL (không còn cảnh báo thiếu `references.md` và khung `evaluation.py`).
  - [ ] Hoàn thành `code/docs/math_proofs.md` và `code/docs/references.md`.
  - [ ] Gộp vào `main` và gắn tag `v0.2`.
- **Mốc `v0.5` (Đóng băng thực nghiệm: `T09`–`T15`)**:
  - [ ] `D005` đã chốt trong `decisions.md`; toàn bộ CSV & PNG tái lập từ 1 lượt chạy sạch; `verify_project.py` đạt 0 FAIL, 0 WARN khung TODO.
  - [ ] Hoàn thành `code/docs/results_manifest.md` và `code/docs/cluster_interpretation.md`.
  - [ ] Gộp vào `main` và gắn tag `v0.5`.
- **Mốc `v0.7` / `v0.8` (Slide & Nháp Báo cáo: `T19`, `T16`, `T17`)**:
  - [ ] `slides_defense.pdf` biên dịch sạch, không lỗi tràn dòng, 100% số liệu khớp `results_manifest.md`.
  - [ ] Bản nháp toàn văn Báo cáo LaTeX khớp CSV nguồn và `references.md`.
- **Mốc `v1.0` (Bản nộp & bảo vệ cuối: `T20`, `T21`)**:
  - [ ] `pytest -q` và `verify_project.py` xanh 100%; báo cáo LaTeX + Slide cuối hoàn chỉnh; cập nhật `progress.md` và `ai_usage_log.md`.

---

## 6. Sổ rủi ro (đã cập nhật 06/12/2026)

| Rủi ro | Mức độ | Cách kiểm soát & xử lý |
| :--- | :---: | :--- |
| **R1**: Các chỉ số chọn $K$ (`2..10`) gợi ý $K$ khác nhau | Trung bình | Không chọn theo 1 chỉ số; xét đồng thuận 4 chỉ số + độ nhạy (`T10`) + độ ổn định ARI (`T11`) + diễn giải hồ sơ tại cổng `D005`. |
| **R2**: Ngoại lai `noeval_2nd = 2.0` và 5 cặp tương quan $\|r\| > 0{,}8$ kéo méo khoảng cách Euclid dưới `z-score` | Cao | Kiểm chứng trực tiếp ở `T10` (`z-score` vs `min-max`) và phân tích rõ tác động lên tâm cụm & phần Hạn chế ở `T12`. |
| **R3**: Thay đổi thí nghiệm sau khi đã bắt đầu viết Slide/Báo cáo gây lệch số liệu | Cao | Khóa cứng số liệu ở mốc `T15` (`v0.5`) kèm `results_manifest.md`; chỉ chỉnh bố cục hình (không đổi dữ liệu) ở GĐ 4. |
| **R4**: Nhầm lẫn thuật ngữ kỹ thuật khi phản biện (ví dụ subsampling 80%/20% vs bootstrap, cực tiểu địa phương vs toàn cục) | Trung bình | Dùng thuật ngữ chính xác ngay trong code, `math_proofs.md` và slide; luyện phản biện kỹ ở `T21`. |
| **R5**: Thư mục `report/` nằm ngoài repo Git `code/` dễ thất lạc phiên bản báo cáo/slide | Trung bình | Sao lưu định kỳ hoặc thống nhất có đưa tài liệu LaTeX gọn vào repo/Overleaf sau khi xong `T15`. |

---

## 7. Cách thực thi kế hoạch

1. Làm tuần tự từng mã việc (`T06` → `T07` → ...). Trước mỗi việc lớn, trình bày ngắn gọn phạm vi và kiểm tra kỹ ràng buộc trong `AGENTS.md`.
2. Trên mỗi mã việc: tạo/làm trên nhánh `feature/tXX-...` trong `code/`, chia commit nhỏ có ý nghĩa (`feat`, `test`, `docs`), chạy `python -m pytest -q` và `python verify_project.py` đạt 0 FAIL.
3. Đẩy nhánh lên GitHub (`origin`) và **dừng chờ bạn duyệt** trước khi gộp vào `main` hoặc chuyển sang mã việc tiếp theo. Không đẩy `.agents/`, `verify_project.py`, `docs/ai_usage_log.md`, dữ liệu thô `.csv` hay file `.xlsx`.
