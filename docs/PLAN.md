# Kế hoạch hoàn thiện đồ án: Ứng dụng K-means phân cụm sinh viên

- **Đề tài**: Ứng dụng thuật toán K-means trong phân cụm dữ liệu sinh viên dựa trên kết quả học tập (Đồ án tốt nghiệp Toán-Tin, học kỳ 2026.1).
- **Dữ liệu chính**: UCI #697 (4.424 sinh viên; Realinho et al., 2021, DOI `10.24432/C5MC89`) + bộ dữ liệu mô phỏng có kiểm soát để kiểm chứng thuật toán.
- **Thời gian lập kế hoạch**: 28/11/2026 (cập nhật 29/11/2026) | **Hạn cuối đồ án**: 29/12/2026 (29/12 là ngày dự phòng, không xếp việc chính) | **Mốc đóng băng thực nghiệm**: cuối ngày 14/12/2026.

---

## 1. Hiện trạng (khảo sát thực tế)

### 1.1. Tài liệu quy tắc, cấu hình và công cụ kiểm tra
- `AGENTS.md`: Hiện nằm ở `code/.agents/rules/AGENTS.md`, **CHƯA nằm ở đúng vị trí `code/AGENTS.md`** (không phải `code/.agents/rules/`). Agent giữ nguyên vị trí hiện tại để bạn tự chuyển sang `code/AGENTS.md`.
- `docs/{PROJECT_BRIEF,data_dictionary,decisions,progress,ai_usage_log,figure_notes,references}.md`: **CHƯA CÓ** (trong `docs/` và `code/docs/` mới có `.gitkeep` và `code/docs/PLAN.md`).
- `.agents/skills/`: **ĐÃ CÓ** `code/.agents/skills/kmeans-implementation-review/SKILL.md`; chưa có `report-figure-style` và `clustering-evaluation-protocol`.
- `.agents/workflows/`: **CHƯA CÓ** (chưa có `check.md` và `progress.md` ở gốc lẫn `code/`).
- `verify_project.py`: **CHƯA CÓ** (file này **do bạn tự đặt vào `code/`** từ bản đã kiểm thử; agent KHÔNG được tự viết). Khi chạy `python verify_project.py --no-tests` trả về lỗi `Errno 2: No such file or directory`; do đó số mục `OK / WARN / FAIL` **không xác minh được**.
- Tài liệu và môi trường gốc hiện có: `PhieuGiaoNhiemVu_KMeans_v3.xlsx` (tại gốc `paper_making/`), `code/.venv/` (đã cài `numpy 2.5.5`, `pandas 3.1.1`, `matplotlib 3.11.2`, `scikit-learn 1.9.1`, `ucimlrepo 0.0.7`, `pytest 9.2.0`), `code/test_import.py`.

### 1.2. Hiện trạng từng hạng mục sản phẩm
| Hạng mục | Trạng thái | Ghi chú thực tế trên đĩa |
| :--- | :--- | :--- |
| `src/config.py`, `src/data_loader.py` | **ĐÃ CÓ** | Tại `code/src/` (`ROOT` trỏ về `code/`); chưa tải cache `code/data/raw/uci697_full.csv` |
| `src/features.py` | **CHƯA CÓ** | Chưa tạo |
| `src/run_eda.py` | **CHƯA CÓ** | Chưa tạo |
| `src/kmeans.py` | **CHỈ CÓ KHUNG** | `code/src/kmeans.py`: lớp `KMeansScratch` mới có chữ ký hàm và `NotImplementedError` |
| `src/evaluation.py` | **CHỈ CÓ KHUNG** | `code/src/evaluation.py`: 5 hàm chỉ số mới là khung `NotImplementedError` |
| `src/visualize.py` | **CHỈ CÓ KHUNG** | `code/src/visualize.py`: 3 hàm vẽ mới là khung `NotImplementedError` |
| Bộ dữ liệu mô phỏng | **CHƯA CÓ** | Chưa có hàm/script sinh dữ liệu mô phỏng |
| `tests/` | **CHỈ CÓ KHUNG** | Mới có `code/tests/test_kmeans.py` gồm 5 test `@pytest.mark.skip(reason="TODO")`; chưa có `test_features.py` |
| Dữ liệu trong `data/processed/` | **CHƯA CÓ** | Mới có `.gitkeep` ở `data/processed/` và `code/data/processed/` |
| Hình trong `figures/` | **CHƯA CÓ** | Mới có `.gitkeep` ở `figures/` và `code/figures/` |
| Báo cáo & Slide | **CHƯA CÓ** | `report/` mới có `.gitkeep` (mới có `PhieuGiaoNhiemVu_KMeans_v3.xlsx` ở gốc) |

- **Mục không xác minh được**: Phân tầng chi tiết từ `docs/PROJECT_BRIEF.md` không xác minh được do tệp chưa tồn tại; kế hoạch dưới đây dùng phân tầng trong nhiệm vụ (Dashboard và so sánh GMM/Hierarchical/DBSCAN thuộc tầng **Mở rộng**) kết hợp nội dung tham khảo từ `PhieuGiaoNhiemVu_KMeans_v3.xlsx`.

---

## 2. Cổng quyết định (Cần bạn chốt trước các việc phụ thuộc)

| Mã | Câu hỏi quyết định | Các phương án | Số liệu / căn cứ cần có | Hạn chốt | Việc bị chặn |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D000** | Tạo bộ tài liệu nền (`docs/*.md`), 2 skill (`report-figure-style`, `clustering-evaluation-protocol`) và 2 workflow (`check.md`, `progress.md`) ở `T01`? | (A) Tạo đầy đủ ở `T01`; (B) Chỉ tạo `data_dictionary` + `decisions` | Bạn tự đặt `code/verify_project.py` và chuyển `code/AGENTS.md` | **28/11** | `T02`, `T03`, cổng kiểm tra |
| **D003** | Xử lý các dòng có `grade == 0` ở kỳ 1 hoặc kỳ 2 như thế nào? | (A) Giữ nguyên `grade == 0`; (B) Dùng `grade_mean_eval` (TB kỳ có đánh giá); (C) Loại bỏ dòng điểm 0 | Số dòng và tỷ lệ `grade == 0`; số ca `evaluations == 0` / `approved == 0`; phân bố `Target`; số `NaN` của `grade_mean_eval` | **30/11** | `T04`, `T09`–`T15` |
| **D004** | Xử lý yếu tố ngành học (`Course`) như thế nào? | (A) Giữ mọi ngành sau lọc; (B) Chỉ xét top ngành đông nhất; (C) Chuẩn hóa điểm theo từng ngành | Top 10 ngành (số lượng, %); hệ số $\eta^2 = SS_{\text{between}}/SS_{\text{total}}$ theo từng đặc trưng; TB `grade_1st`, `approve_1st` của 5 ngành đầu | **30/11** | `T04`, `T09`–`T15` |
| **D_FEAT** | Chốt tập đặc trưng cuối trong `X` và phép chuẩn hóa chính? | (A) Giữ 7 đặc trưng dự kiến; (B) Loại/gộp biến có `\|r\| > 0.8`; Chọn chuẩn hóa chính (`z-score` mặc định vs `min-max`) | Ma trận tương quan Pearson & Spearman; danh sách cặp `\|r\| > 0.8`; số ngoại lai IQR từ EDA | **01/12** *(đặc trưng)* / **07/12** *(chuẩn hóa chính)* | `T04`, `T09`–`T15` |
| **D_FMT** | Định dạng soạn thảo báo cáo chính thức là gì? | (A) Word (`.docx`); (B) LaTeX (`.tex`/`.pdf`) | Quy định mẫu biểu của Khoa Toán-Tin / GVHD | **06/12** | `T16`, `T17` |
| **D005** | Chọn số cụm $K$ chính thức cho bài toán hồ sơ học tập? | Khảo sát $K \in \{2,3,\dots,10\}$; chọn $K$ theo đồng thuận chỉ số + độ ổn định + diễn giải | Đường cong Elbow ($J$), Silhouette, DBI, CH (`T09`), độ nhạy (`T10`), ARI ổn định (`T11`), tâm cụm và phân bố `Target` | **11/12** | `T12`, `T13`, `T15`–`T21` |

---

## 3. Danh sách công việc chi tiết (`T01`–`T22`)

> Quy ước chung theo `AGENTS.md`: không bịa số liệu hay tài liệu tham khảo; thuật toán lõi chỉ dùng NumPy; `Target`, biến phân loại mã hóa số và cột vĩ mô không vào `X`; `RANDOM_STATE = 42` lấy từ `src/config.py`; ghi mọi lần dùng AI đáng kể vào `docs/ai_usage_log.md`; không tự `git commit`/`git push`.

### T01. Khởi tạo tài liệu nền, skill và workflow
- **Tầng / Hạn / Giờ**: Bắt buộc | 28/11 | 2.5h | **Phụ thuộc**: D000 | **Nhánh Git**: `feature/project-docs-baseline`
- **File**: `code/docs/{PROJECT_BRIEF.md,data_dictionary.md,decisions.md,progress.md,ai_usage_log.md,figure_notes.md}`, `code/.agents/skills/{report-figure-style,clustering-evaluation-protocol}/SKILL.md`, `code/.agents/workflows/{check.md,progress.md}`. *(KHÔNG tạo `code/verify_project.py`; bạn tự đặt vào `code/`.)*
- **Tiêu chí hoàn thành**: Tạo đủ 6 file `docs/*.md`, 2 skill và 2 workflow trên; **kiểm tra vị trí `AGENTS.md` phải nằm ở `code/AGENTS.md` (không phải `code/.agents/rules/`) — nếu đang ở chỗ khác thì ghi rõ báo bạn tự chuyển**; sau khi bạn đặt `verify_project.py` và chuyển `AGENTS.md`, chạy `python verify_project.py --no-tests` đạt 0 FAIL.
- **Cách kiểm tra**: Kiểm tra danh sách file, vị trí `code/AGENTS.md`, và chạy `python verify_project.py --no-tests` (khi bạn đã đặt file).
- **Rủi ro & lùi**: Chưa có đặc tả chi tiết của 2 skill/workflow -> tạo bản gọn đúng chuẩn dự án để bạn duyệt và chỉnh sửa.
- **Phần bạn tự làm/hiểu**: Tự chuyển `AGENTS.md` về `code/AGENTS.md`, tự đặt `code/verify_project.py` và rà phạm vi `PROJECT_BRIEF.md`.

### T02. Pipeline tiền xử lý (`src/features.py`) và kiểm thử đơn vị
- **Tầng / Hạn / Giờ**: Bắt buộc | 29/11 | 3.5h | **Phụ thuộc**: T01 | **Nhánh Git**: `feature/preprocessing-pipeline`
- **File**: `code/src/features.py`, `code/tests/test_features.py`
- **Tiêu chí hoàn thành**: `python -m pytest tests/test_features.py -q` xanh 100%; `ZScoreScaler` và `MinMaxScaler` thuần NumPy khớp `sklearn` (sai số `< 1e-10`); `src/features.py` không import `sklearn`; `select_X` chặn `FORBIDDEN_IN_X` và `NaN/inf`.
- **Cách kiểm tra**: `python -m pytest tests/test_features.py -q`; `python verify_project.py --no-tests`.
- **Rủi ro & lùi**: Tên cột UCI #697 sai lệch ký tự -> kiểm tra cột thực tế từ `load_uci697()` và báo bạn trước khi sửa.
- **Phần bạn tự làm/hiểu**: Nắm công thức `ZScoreScaler`, `MinMaxScaler`, xử lý cột hằng số và lý do loại biến phân loại mã hóa số/vĩ mô.

### T03. Tải cache UCI #697 và chạy EDA (`src/run_eda.py`)
- **Tầng / Hạn / Giờ**: Bắt buộc | 30/11 | 3.0h | **Phụ thuộc**: T02 | **Nhánh Git**: `feature/eda-pipeline`
- **File**: `code/src/run_eda.py`, `code/data/raw/uci697_full.csv`, 7 file CSV trong `code/data/processed/`, 5 ảnh PNG trong `code/figures/`, `code/docs/eda_summary.md`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: `python -m src.run_eda` chạy hết không lỗi; sinh đủ 7 CSV (`features_raw`, `features_zscore`, `features_minmax`, `filter_log`, `describe`, `corr_pearson`, `corr_spearman`), 5 hình, `eda_summary.md` và `figure_notes.md` 100% từ code.
- **Cách kiểm tra**: `python -m src.run_eda`; kiểm tra hình theo skill `report-figure-style`.
- **Rủi ro & lùi**: Mạng UCI gián đoạn -> tải CSV thủ công từ UCI #697 vào `code/data/raw/uci697_full.csv` đúng định dạng.
- **Phần bạn tự làm/hiểu**: Đọc `eda_summary.md` và 5 biểu đồ để thu thập căn cứ quyết định `D003`, `D004`, `D_FEAT`.

### T04. Chốt ma trận đặc trưng `X` qua cổng `D003`, `D004`, `D_FEAT`
- **Tầng / Hạn / Giờ**: Bắt buộc | 01/12 *(chuẩn hóa chính chậm nhất 07/12)* | 1.5h | **Phụ thuộc**: T03, D003, D004, D_FEAT | **Nhánh Git**: `feature/finalize-features`
- **File**: `code/docs/decisions.md`, `code/src/features.py` (nếu đổi lọc/biến), `code/data/processed/`
- **Tiêu chí hoàn thành**: `D003`, `D004`, `D_FEAT` (tập đặc trưng cuối và phép chuẩn hóa chính chậm nhất `07/12`) ghi rõ lựa chọn kèm số liệu căn cứ trong `decisions.md`; chạy lại pipeline sạch `NaN/inf`, `pytest` xanh.
- **Cách kiểm tra**: `python -m pytest -q`; đối chiếu `code/docs/decisions.md`.
- **Rủi ro & lùi**: Lưỡng lự giữa hai phương án đặc trưng -> chọn 1 phương án chính sạch nhất, lưu phương án còn lại để kiểm chứng phụ.
- **Phần bạn tự làm/hiểu**: **Tự quyết định** phương án cho `D003`, `D004`, `D_FEAT` và bảo vệ được lý do lựa chọn.

### T05. Tự cài `KMeansScratch` bằng NumPy và đối chiếu `sklearn`
- **Tầng / Hạn / Giờ**: Bắt buộc | 02/12 | 4.5h | **Phụ thuộc**: T01 | **Nhánh Git**: `feature/kmeans-scratch`
- **File**: `code/src/kmeans.py`, `code/tests/test_kmeans.py`
- **Tiêu chí hoàn thành**: `python -m pytest tests/test_kmeans.py -q` xanh 100% (không còn test skip); `inertia_history_` không tăng (sai số `<= 1e-9`); xử lý cụm rỗng; tái lập theo `RANDOM_STATE`. Đối chiếu `sklearn.cluster.KMeans`: (1) với **cùng tâm khởi tạo** (truyền mảng tâm vào `sklearn`, `n_init=1`) thì nhãn gần như trùng khít (`ARI = 1.0`, sai khác chỉ do điểm đúng biên khoảng cách trong ngưỡng nhỏ định nghĩa sẵn ví dụ `ARI >= 0.999`) và `|J_scratch - J_sklearn| < 1e-6`; (2) với **nhiều lần khởi tạo ngẫu nhiên** (`n_init >= 10`) thì so giá trị $J$ nhỏ nhất. Ngưỡng cuối bạn chốt cùng thầy.
- **Cách kiểm tra**: `python -m pytest tests/test_kmeans.py -q`; rà soát bằng skill `kmeans-implementation-review`.
- **Rủi ro & lùi**: Khác biệt tie-breaking ở điểm nằm đúng giữa hai tâm -> kiểm tra bằng dữ liệu liên tục không trùng biên và ghi rõ ngưỡng sai khác.
- **Phần bạn tự làm/hiểu**: Hiểu rõ từng bước vector hóa NumPy, chọn tâm $D(x)^2$ của K-means++ và xử lý cụm rỗng.

### T06. Bộ dữ liệu mô phỏng có kiểm soát và chỉ số đánh giá (`src/evaluation.py`)
- **Tầng / Hạn / Giờ**: Bắt buộc | 05/12 | 5.0h | **Phụ thuộc**: T05 | **Nhánh Git**: `feature/evaluation-and-synthetic`
- **File**: `code/src/evaluation.py`, `code/src/synthetic_data.py`, `code/tests/test_evaluation.py`
- **Tiêu chí hoàn thành**: 5 hàm (`elbow`, `silhouette`, `davies_bouldin`, `calinski_harabasz`, `stability_ari`) thuần NumPy khớp `sklearn.metrics` (chênh lệch `< 1e-8`); trên dữ liệu mô phỏng biết trước $K^*$, các chỉ số chọn đúng $K^*$ và `ARI >= 0.95` so với nhãn gốc; `pytest` xanh.
- **Cách kiểm tra**: `python -m pytest tests/test_evaluation.py -q`; `python -m src.synthetic_data`.
- **Rủi ro & lùi**: Tính Silhouette $O(n^2)$ trên 4.424 dòng chậm -> vector hóa theo lô (batch) trên `float64` để chạy nhanh dưới 5 giây.
- **Phần bạn tự làm/hiểu**: Hiểu công thức, miền giá trị và ý nghĩa hình học của Silhouette, DBI, CH và ARI.

### T07. Phần Toán học: phát biểu hình thức, chứng minh $J$ không tăng và K-means++
- **Tầng / Hạn / Giờ**: Bắt buộc | 06/12 | 3.5h | **Phụ thuộc**: T05 | **Nhánh Git**: `feature/math-foundations`
- **File**: `code/docs/math_proofs.md`
- **Tiêu chí hoàn thành**: Đủ 3 phần: phát biểu hình thức bài toán phân hoạch $X \in \mathbb{R}^{n\times d}$; chứng minh $J^{(t,\text{assign})} \le J^{(t-1)}$ và $J^{(t,\text{update})} \le J^{(t,\text{assign})}$ kèm lập luận hữu hạn $\le K^n$ phân hoạch nên hội tụ về cực tiểu địa phương; phân tích phân phối $D(x)^2$ của K-means++ (đối chiếu nguồn từ `T22`).
- **Cách kiểm tra**: Kiểm tra từng bước biến đổi đại số và đối chiếu đường giảm $J$ thực tế từ `KMeansScratch.inertia_history_`.
- **Rủi ro & lùi**: Nhầm cực tiểu địa phương thành toàn cục -> bổ sung ví dụ nhỏ minh họa phụ thuộc điểm khởi tạo.
- **Phần bạn tự làm/hiểu**: **Tự hiểu và trình bày trôi chảy chứng minh hội tụ trên bảng** khi hội đồng hỏi.

### T08. Cập nhật Phiếu giao nhiệm vụ lên v4 và gửi thầy xác nhận *(Mốc tự làm)*
- **Tầng / Hạn / Giờ**: Bắt buộc | 06/12 | 1.5h | **Phụ thuộc**: T04, T07 | **Nhánh Git**: Không
- **File**: `PhieuGiaoNhiemVu_KMeans_v4.xlsx` (tại gốc dự án, do bạn cập nhật từ v3)
- **Tiêu chí hoàn thành**: Cập nhật đúng dữ liệu UCI #697, bộ đặc trưng đã chốt, phân tầng phần mở rộng và gửi GVHD xác nhận; ghi phản hồi vào `decisions.md`.
- **Cách kiểm tra**: Bạn tự xác nhận đã gửi và nhận phản hồi từ GVHD.
- **Rủi ro & lùi**: Thầy góp ý đổi đặc trưng/chỉ số -> điều chỉnh trước ngày 08/12 (trước khi chạy thực nghiệm Tuần 12).
- **Phần bạn tự làm/hiểu**: **100% bạn tự soạn và trao đổi trực tiếp với GVHD**.

### T09. Thực nghiệm chọn $K$ trên UCI #697 (`K = 2..10`, mặc định `z-score`)
- **Tầng / Hạn / Giờ**: Bắt buộc | 09/12 | 3.5h | **Phụ thuộc**: T04, T06, D_FEAT | **Nhánh Git**: `feature/k-selection`
- **File**: `code/src/run_experiments.py`, `code/data/processed/k_selection_metrics.csv`, `code/figures/k_selection_*.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: `python -m src.run_experiments` chạy một lệnh với `RANDOM_STATE = 42`, **dùng `z-score` làm mặc định**; xuất đủ bảng $J$, Silhouette, DBI, CH cho mọi $K \in [2,10]$ và hình Elbow/chỉ số vào `figures/`.
- **Cách kiểm tra**: `python -m src.run_experiments`; kiểm tra theo skill `clustering-evaluation-protocol` và `figure_notes.md`.
- **Rủi ro & lùi**: Các chỉ số gợi ý $K$ khác nhau -> lưu toàn bộ bảng chỉ số để xét đồng thuận cùng `T11` và diễn giải ở `D005`.
- **Phần bạn tự làm/hiểu**: Đọc hiểu sự đánh đổi giữa các chỉ số khi $K$ chạy từ `2..10`.

### T10. Phân tích độ nhạy chuẩn hóa (`z-score` vs `min-max`) và khởi tạo (`random` vs `kmeans++`)
- **Tầng / Hạn / Giờ**: Nên có | 09/12 *(chạy sau T09)* | 2.0h | **Phụ thuộc**: T09 | **Nhánh Git**: `feature/scaler-init-sensitivity`
- **File**: `code/data/processed/scaler_init_comparison.csv`, `code/figures/init_comparison.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: Chạy sau `T09`; xuất bảng phân tích độ nhạy giữa `z-score` và `min-max` (cùng `random` vs `kmeans++`) gồm $J$ cuối, số vòng hội tụ, Silhouette và `ARI` qua cùng tập seed cố định từ `RANDOM_STATE` cho các $K \in [2,10]$ trọng tâm.
- **Cách kiểm tra**: Chạy script độ nhạy tái lập; đối chiếu bảng CSV.
- **Rủi ro & lùi**: Chạy trên đủ `2..10` lâu -> tập trung vào các ứng viên $K$ nổi bật từ `T09` (vẫn nằm trong `2..10`).
- **Phần bạn tự làm/hiểu**: Giải thích mức độ nhạy của phân cụm khi đổi `z-score` sang `min-max` và lý do giữ/đổi cấu hình mặc định.

### T11. Đánh giá độ ổn định ARI (nhiều seed & bootstrap) và chốt Cổng `D005` (`K = 2..10`)
- **Tầng / Hạn / Giờ**: Nên có *(riêng chốt D005 là Bắt buộc)* | 10/12 | 3.0h | **Phụ thuộc**: T09, T10, D005 | **Nhánh Git**: `feature/stability-ari`
- **File**: `code/data/processed/stability_ari.csv`, `code/docs/decisions.md`
- **Tiêu chí hoàn thành**: Cho các $K$ ứng viên trong dải `2..10`, tính: (1) độ ổn định qua 10 seed khác nhau; (2) **bootstrap**: mỗi lần lặp lấy **80% mẫu** để huấn luyện, **gán 20% điểm còn lại về tâm gần nhất bằng `predict()`**, rồi **so ARI với phân hoạch trên toàn bộ dữ liệu**; ghi `mean_ari`, `std_ari`, `min_ari` và chốt $K$ cuối (`D005`) vào `decisions.md`.
- **Cách kiểm tra**: Chạy script kiểm định ổn định; kiểm tra mục `D005` trong `decisions.md`.
- **Rủi ro & lùi**: Chạy đủ cả `2..10` với nhiều vòng bootstrap tốn thời gian -> ưu tiên chạy đủ `2..10` với 10 seed trước, chạy bootstrap kỹ cho top 3–4 giá trị $K$ ứng viên.
- **Phần bạn tự làm/hiểu**: **Tự quyết định số cụm $K$ cuối (`D005`)** dựa trên chỉ số, độ ổn định và ý nghĩa giáo dục.

### T12. Trực quan hóa cụm cuối (PCA 2D, tâm cụm), diễn giải & đặt tên "hồ sơ học tập"
- **Tầng / Hạn / Giờ**: Bắt buộc | 12/12 | 4.0h | **Phụ thuộc**: T11 (`D005`) | **Nhánh Git**: `feature/cluster-profiling`
- **File**: `code/src/visualize.py`, `code/data/processed/{cluster_assignments.csv,cluster_profiles.csv}`, `code/figures/{pca_2d.png,cluster_centers.png}`, `code/docs/{cluster_interpretation.md,figure_notes.md}`
- **Tiêu chí hoàn thành**: `plot_pca_2d` (PCA thuần NumPy SVD, in % phương sai giữ lại) và `plot_cluster_centers` chạy không lỗi; có bảng quy mô, tâm cụm ở cả thang chuẩn hóa và thang gốc, và tên hồ sơ học tập cho từng cụm.
- **Cách kiểm tra**: Chạy script trực quan hóa; đối chiếu hình theo `report-figure-style`.
- **Rủi ro & lùi**: 2 thành phần PCA giải thích ít phương sai (< 60%) -> dùng biểu đồ tâm cụm đa chiều làm bằng chứng chính, ghi rõ hạn chế chiếu 2D.
- **Phần bạn tự làm/hiểu**: **Tự đặt tên cụm và viết mô tả hồ sơ học tập** (không gán nhãn máy móc Giỏi/Khá/TB/Yếu).

### T13. Kiểm chứng hậu nghiệm với `Target` và so sánh cụm với xếp loại theo điểm
- **Tầng / Hạn / Giờ**: Bắt buộc | 12/12 | 3.0h | **Phụ thuộc**: T12 | **Nhánh Git**: `feature/target-grade-validation`
- **File**: `code/data/processed/{cluster_vs_target.csv,cluster_vs_grade_band.csv}`, `code/figures/cluster_vs_target.png`, `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: Xuất bảng chéo (số lượng và %) giữa cụm với `Target` (`Graduate/Dropout/Enrolled`) và với các mức điểm truyền thống; chỉ ra trường hợp cùng mức điểm nhưng khác cụm (do `noeval` hoặc `grade_delta`).
- **Cách kiểm tra**: Chạy script đối chiếu; kiểm tra code bảo đảm `Target` chưa từng đưa vào `X`.
- **Rủi ro & lùi**: Một cụm chứa hỗn hợp `Target` -> phân tích thêm `PROFILE_COLS` (`Debtor`, `Scholarship holder`, `Tuition fees up to date`) để giải thích.
- **Phần bạn tự làm/hiểu**: Diễn giải giá trị thông tin tăng thêm so với xếp loại điểm một chiều.

### T14. *(Mở rộng)* So sánh K-means với GMM, Hierarchical (và DBSCAN)
- **Tầng / Hạn / Giờ**: Mở rộng | 13/12 *(hạn cứng 14/12)* | 3.5h | **Phụ thuộc**: T13 | **Nhánh Git**: `feature/compare-algorithms`
- **File**: `code/src/run_benchmark.py`, `code/data/processed/algorithm_comparison.csv`
- **Tiêu chí hoàn thành**: Chạy trước 14/12 trên cùng ma trận `X`, ghi bảng `Silhouette`, `DBI`, `CH`, thời gian chạy và `ARI` so với `KMeansScratch`.
- **Cách kiểm tra**: `python -m src.run_benchmark`; đối chiếu `algorithm_comparison.csv`.
- **Rủi ro & lùi**: Không đủ giờ trước mốc 14/12 -> **CẮT BỎ** phần thực nghiệm này, dùng ngày 13/12 để phác Chương 4 và 5 (`T17`).
- **Phần bạn tự làm/hiểu**: Giải thích ưu/nhược điểm thực nghiệm khi so sánh K-means với GMM/Hierarchical.

### T15. Đóng băng toàn bộ kết quả thực nghiệm (Mốc cuối Tuần 12)
- **Tầng / Hạn / Giờ**: Bắt buộc | 14/12 | 2.0h | **Phụ thuộc**: T13 (và T14 nếu làm) | **Nhánh Git**: `feature/freeze-results`
- **File**: `code/docs/results_manifest.md`, `code/docs/progress.md`
- **Tiêu chí hoàn thành**: Chạy lại toàn bộ chuỗi script từ dữ liệu cache đến biểu đồ cuối trong một lượt sạch (`pytest` xanh 100%, `verify_project.py` 0 FAIL); ghi rõ mọi lệnh, seed và tên file kết quả; sau 14/12 **không chạy thêm thí nghiệm mới**.
- **Cách kiểm tra**: Chạy tuần tự toàn bộ pipeline + `python -m pytest -q` + `python verify_project.py`.
- **Rủi ro & lùi**: Phát hiện sai sót ở phút chót ngày 14/12 -> cắt `T14` để dành thời gian chạy lại pipeline chính sạch sẽ.
- **Phần bạn tự làm/hiểu**: Kiểm tra lại từng bảng CSV và hình ảnh trước khi bước vào giai đoạn viết báo cáo.

### T16. Viết báo cáo Phần 1 (Chương 1–3: Mở đầu, Cơ sở lý thuyết & Toán học, Dữ liệu & Tiền xử lý)
- **Tầng / Hạn / Giờ**: Bắt buộc | 18/12 | 8.5h *(khung Chương 2–3 từ Tuần 12: 2.5h; hoàn thiện nhẹ Tuần 13: 6.0h)* | **Phụ thuộc**: T07, T15, T22, D_FMT | **Nhánh Git**: `feature/report-ch1-3`
- **File**: `report/` (tài liệu `.docx` hoặc `.tex`), `code/docs/ai_usage_log.md`
- **Tiêu chí hoàn thành**: Đủ 3 chương đầu theo định dạng `D_FMT`; tích hợp chứng minh `T07`, trích dẫn đúng các nguồn đã đọc từ `code/docs/references.md` (`T22`) và UCI #697 (DOI `10.24432/C5MC89`); toàn bộ số liệu Chương 3 khớp 100% với `eda_summary.md` và `filter_log.csv`.
- **Cách kiểm tra**: Đối chiếu chéo từng số liệu và kiểm tra 100% trích dẫn khớp `code/docs/references.md`.
- **Rủi ro & lùi**: Quá tải do BTL môn khác (15–22/12) -> tận dụng khung Chương 2–3 đã dựng ở Tuần 12, ưu tiên hoàn chỉnh Chương 2–3 trước Chương 1.
- **Phần bạn tự làm/hiểu**: **Tự biên tập văn phong học thuật, rà chứng minh toán và xác thực tài liệu tham khảo**.

### T17. Phác và viết báo cáo Phần 2 + chuẩn hóa hình (Chương 4–6: Thực nghiệm, Phân tích cụm, Kết luận & TLTK)
- **Tầng / Hạn / Giờ**: Bắt buộc | 24/12 | 11.0h *(phác Chương 4–5 ngày 13/12: 3.5h; chỉnh hình & viết tiếp 19–24/12: 7.5h)* | **Phụ thuộc**: T15, T16 | **Nhánh Git**: `feature/report-ch4-6`
- **File**: `report/`, cập nhật trình bày hình trong `code/figures/` (không đổi dữ liệu), `code/docs/figure_notes.md`
- **Tiêu chí hoàn thành**: Đủ Chương Thực nghiệm, Phân tích cụm, Kết luận & Hạn chế, Danh mục TLTK; 100% số liệu khớp `results_manifest.md`; mọi hình ảnh rõ chữ khi in/chèn trang.
- **Cách kiểm tra**: Soát 1-1 bảng/hình với `code/data/processed/*.csv` và `figure_notes.md`.
- **Rủi ro & lùi**: Nếu chọn làm `T14` vào 13/12 thì đẩy 3.5h phác Chương 4–5 sang Tuần 14 (cắt `T18` Dashboard để giữ đủ giờ).
- **Phần bạn tự làm/hiểu**: **Tự viết và thẩm định phần đánh giá hạn chế, ý nghĩa thực tiễn và Kết luận**.

### T18. *(Mở rộng)* Xây dựng Dashboard Streamlit minh họa
- **Tầng / Hạn / Giờ**: Mở rộng | 26/12 | 3.5h | **Phụ thuộc**: T15, T17 | **Nhánh Git**: `feature/streamlit-dashboard`
- **File**: `code/src/app_dashboard.py` (chỉ tạo nếu được bạn đồng ý thêm `streamlit` vào `requirements.txt`)
- **Tiêu chí hoàn thành**: Chạy cục bộ hiển thị bộ dữ liệu, cho phép xem cụm và hồ sơ tâm cụm từ dữ liệu đã chốt (không tự chạy thí nghiệm mới).
- **Cách kiểm tra**: Khởi chạy cục bộ và kiểm tra số hiển thị khớp `cluster_profiles.csv`.
- **Rủi ro & lùi**: Cần thêm thư viện ngoài và dễ tốn thời gian UI -> **ưu tiên cắt đầu tiên** nếu Tuần 14 sát giờ hoặc cần bù giờ cho `T17`.
- **Phần bạn tự làm/hiểu**: Tự chạy thử kịch bản minh họa ngắn (nếu làm).

### T19. Lập dàn ý (~15 slide + slide phụ) và dựng bản nháp Slide bảo vệ
- **Tầng / Hạn / Giờ**: Bắt buộc | 25/12 | 4.5h | **Phụ thuộc**: T15, T16 | **Nhánh Git**: `feature/slides-draft`
- **File**: `report/slides_draft.pptx` (hoặc tương đương)
- **Tiêu chí hoàn thành**: Đủ ~15 slide chính (bài toán, toán học/J, dữ liệu/EDA, cài đặt & kiểm chứng, chọn K `2..10`, hồ sơ cụm & Target/CPA, kết luận/hạn chế) + 4–5 slide phụ phản biện; dùng hình/bảng từ `code/figures/` và `results_manifest.md`.
- **Cách kiểm tra**: Đếm số slide, soát độ rõ chữ và đối chiếu 100% số liệu trên slide.
- **Rủi ro & lùi**: Slide quá nhiều chữ -> rút về ý chính + biểu đồ lớn, đưa bảng phụ sang slide dự phòng.
- **Phần bạn tự làm/hiểu**: Tự sắp xếp mạch thuyết trình logic theo thời gian bảo vệ.

### T20. Chỉnh sửa toàn văn Báo cáo và hoàn thiện Slide bản cuối
- **Tầng / Hạn / Giờ**: Bắt buộc | 27/12 | 5.5h | **Phụ thuộc**: T17, T19 | **Nhánh Git**: `feature/final-polish`
- **File**: `report/` (báo cáo & slide bản cuối), `code/docs/{ai_usage_log.md,progress.md}`
- **Tiêu chí hoàn thành**: Đánh số hình/bảng/mục lục chính xác; đối chiếu đủ TLTK từ `references.md`; `docs/ai_usage_log.md` cập nhật đến ngày cuối; `python -m pytest -q` và `python verify_project.py` xanh 100%.
- **Cách kiểm tra**: `python -m pytest -q`; `python verify_project.py`; đọc rà soát toàn bộ file nộp.
- **Rủi ro & lùi**: Lỗi định dạng trang/trích dẫn cuối kỳ -> dành trọn `T20` ngày 25–27/12 xử lý dứt điểm trước ngày tập dượt cuối.
- **Phần bạn tự làm/hiểu**: Đọc soát toàn bộ báo cáo với tư cách người phản biện.

### T21. Tập dượt bảo vệ có bấm giờ và luyện trả lời câu hỏi phản biện *(Bạn tự làm)*
- **Tầng / Hạn / Giờ**: Bắt buộc | 28/12 | 4.0h | **Phụ thuộc**: T20 | **Nhánh Git**: Không
- **File**: `report/qa_notes.md` (ghi chú Q&A nếu cần)
- **Tiêu chí hoàn thành**: Tập thuyết trình bấm giờ đạt tối thiểu 2 lượt đúng khung thời gian quy định; trả lời trôi chảy tối thiểu 8–10 câu hỏi phản biện cốt lõi (hội tụ J, K-means++, điểm 0, chọn K, cụm vs CPA).
- **Cách kiểm tra**: Bấm giờ thực tế và tự kiểm tra lại mục "Phần bạn tự làm/hiểu" từ `T04` đến `T13`.
- **Rủi ro & lùi**: Quá giờ nói -> giảm diễn giải dài trên slide chính, chuyển chi tiết sang slide phụ.
- **Phần bạn tự làm/hiểu**: **100% bạn tự luyện nói và bảo vệ**.

### T22. Thu thập và đọc tài liệu tham khảo
- **Tầng / Hạn / Giờ**: Bắt buộc | 07/12 | 2.0h | **Phụ thuộc**: T01 | **Nhánh Git**: `feature/references`
- **File**: `code/docs/references.md`
- **Tiêu chí hoàn thành**: Danh sách **6 đến 8 nguồn thật do bạn cung cấp và đã đọc**, ghi đầy đủ thông tin trích dẫn vào `code/docs/references.md`; **agent KHÔNG được tự thêm hay bịa nguồn**.
- **Cách kiểm tra**: Kiểm tra `code/docs/references.md` có đủ 6–8 nguồn đã đọc, khớp các trích dẫn dự kiến dùng ở `T07` và `T16`.
- **Rủi ro & lùi**: Chưa đọc kịp đủ 8 nguồn trước 07/12 -> chốt trước 6 nguồn cốt lõi (K-means, K-means++, Silhouette/DB/CH, dữ liệu UCI #697) và bổ sung trước khi hoàn thiện TLTK ở `T17`.
- **Phần bạn tự làm/hiểu**: **100% bạn tự tìm, đọc và cung cấp danh sách nguồn chính xác**.

---

## 4. Lịch theo tuần và theo ngày (28/11/2026 – 29/12/2026)

> Ngân sách giả định: **3h/ngày thường**, **6h/ngày cuối tuần**. Khoảng **15/12 – 22/12** có hạn nộp BTL môn khác nên giữ nhẹ, **chỉ viết báo cáo, sửa hình, dựng slide nháp** (không code/chạy thí nghiệm lớn). Mốc **14/12** chốt toàn bộ thực nghiệm. Ngày **29/12** dự phòng, không xếp việc chính. Tổng giờ viết báo cáo `T16 + T17 + T20 = 8.5 + 11.0 + 5.5 = 25.0h`.

### 4.1. Tổng hợp ngân sách giờ theo tuần
| Giai đoạn | Khoảng ngày | Ngân sách trần | Bắt buộc + Nên có | Mở rộng (tùy chọn) | Trạng thái ngân sách |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Khởi động | 28/11 – 30/11 | 15.0h | 10.0h | 0.0h | Đạt (dư 5.0h) |
| Tuần 11 | 01/12 – 07/12 | 27.0h | 17.0h | 0.0h | Đạt (dư 10.0h; 07/12 giữ 1.0h đệm) |
| Tuần 12 | 08/12 – 14/12 | 27.0h | 23.5h | 3.5h (`T14` thay `T17` ở 13/12) | Đạt (`23.5h / 27.0h` cả 2 phương án; nếu làm `T14` thì chuyển `3.5h` `T17` sang Tuần 14) |
| Tuần 13 *(nhẹ - BTL)* | 15/12 – 21/12 | 27.0h | 11.0h | 0.0h | Đạt (nhẹ 40.7% ngân sách nhường BTL môn khác) |
| Tuần 14 | 22/12 – 28/12 | 27.0h | 16.5h | 3.5h (`T18` hoặc bù `T17`) | Đạt (tối đa `20.0h / 27.0h`; nếu bù `T17` thì cắt `T18`) |
| Dự phòng | 29/12 | 3.0h | 0.0h | 0.0h | Ngày dự phòng nộp/rà soát phút chót |
| **Tổng cộng (đến 28/12)** | **31 ngày** | **123.0h** | **78.0h** | **7.0h** | **78.0h chính (85.0h gồm Mở rộng) <= 123.0h** |

### 4.2. Lịch chi tiết từng ngày
| Ngày | Thứ | Tuần | Mã việc & giờ phân bổ | Tổng / Trần | Ghi chú / Cổng / Nghỉ đệm |
| :--- | :--- | :--- | :--- | ---: | :--- |
| 28/11 | T7 | Tiền T11 | `T01` (2.5h) | 2.5h / 6h | Khởi động; xác nhận `D000` |
| 29/11 | CN | Tiền T11 | `T02` (3.5h), `T03` (1.5h) | 5.0h / 6h | Chừa 1.0h nghỉ đệm |
| 30/11 | T2 | Tiền T11 | `T03` (1.5h), `T04` (1.0h) | 2.5h / 3h | **Cổng `D003`, `D004`** cuối ngày |
| 01/12 | T3 | Tuần 11 | `T04` (0.5h), `T05` (2.0h) | 2.5h / 3h | Chốt tập đặc trưng `D_FEAT` sơ bộ |
| 02/12 | T4 | Tuần 11 | `T05` (2.5h) | 2.5h / 3h | Hoàn thiện `KMeansScratch` + đối chiếu `sklearn` |
| 03/12 | T5 | Tuần 11 | **Nghỉ đệm** | 0.0h / 3h | Dự phòng kỹ thuật nếu `T05` kéo dài |
| 04/12 | T6 | Tuần 11 | `T06` (2.5h) | 2.5h / 3h | Cài chỉ số đánh giá bằng NumPy |
| 05/12 | T7 | Tuần 11 | `T06` (2.5h), `T07` (2.0h) | 4.5h / 6h | Bộ mô phỏng + khởi đầu chứng minh toán |
| 06/12 | CN | Tuần 11 | `T07` (1.5h), `T08` (1.5h) | 3.0h / 6h | **Mốc gửi Phiếu v4** + chốt `D_FMT` |
| 07/12 | T2 | Tuần 11 | `T22` (2.0h) + **1.0h đệm** | 2.0h / 3h | Đọc/ghi `references.md`, **chốt chuẩn hóa `D_FEAT`**, **Cổng Tuần 11** |
| 08/12 | T3 | Tuần 12 | `T09` (3.0h) | 3.0h / 3h | Chọn $K = 2..10$ với `z-score` mặc định |
| 09/12 | T4 | Tuần 12 | `T09` (0.5h), `T10` (2.0h), `T16` (0.5h) | 3.0h / 3h | Xong `T09` -> chạy độ nhạy `T10`; bắt đầu khung Chương 2 |
| 10/12 | T5 | Tuần 12 | `T11` (3.0h) | 3.0h / 3h | Ổn định ARI (seed + bootstrap 80%/`predict`); **Cổng `D005`** |
| 11/12 | T6 | Tuần 12 | `T12` (2.5h), `T16` (0.5h) | 3.0h / 3h | Vẽ PCA 2D, tâm cụm; khung Chương 3 |
| 12/12 | T7 | Tuần 12 | `T12` (1.5h), `T13` (3.0h), `T16` (1.5h) | 6.0h / 6h | Đặt tên cụm, đối chiếu `Target`/điểm; hoàn chỉnh khung Chương 2–3 |
| 13/12 | CN | Tuần 12 | `T17` (3.5h) *(hoặc đổi sang `T14` 3.5h)* | 3.5h / 6h | Mặc định không làm `T14`: phác Chương 4 & 5 (chừa 2.5h đệm) |
| 14/12 | T2 | Tuần 12 | `T15` (2.0h) | 2.0h / 3h | **ĐÓNG BĂNG THỰC NGHIỆM** + **Cổng Tuần 12** |
| 15/12 | T3 | Tuần 13 | `T16` (1.5h) | 1.5h / 3h | *Giai đoạn nhẹ BTL*: viết Chương 1 (Mở đầu) |
| 16/12 | T4 | Tuần 13 | `T16` (2.0h) | 2.0h / 3h | *Nhẹ*: viết hoàn chỉnh Chương 2 (Toán học) |
| 17/12 | T5 | Tuần 13 | **Nghỉ đệm** | 0.0h / 3h | Dành trọn ngày cho BTL môn khác |
| 18/12 | T6 | Tuần 13 | `T16` (2.5h) | 2.5h / 3h | *Nhẹ*: hoàn thành Chương 3 (Dữ liệu & EDA) |
| 19/12 | T7 | Tuần 13 | `T17` (2.5h) | 2.5h / 6h | *Nhẹ*: sửa bố cục hình & viết tiếp Chương 4 |
| 20/12 | CN | Tuần 13 | `T19` (2.5h) | 2.5h / 6h | *Nhẹ*: dàn ý ~15 slide + slide phụ phản biện |
| 21/12 | T2 | Tuần 13 | **Nghỉ đệm** | 0.0h / 3h | Dành cho BTL + **Cổng Tuần 13** |
| 22/12 | T3 | Tuần 14 | `T17` (1.0h) | 1.0h / 3h | *Nhẹ*: ngày hạn nộp BTL môn khác |
| 23/12 | T4 | Tuần 14 | `T17` (2.5h) | 2.5h / 3h | Viết hoàn chỉnh Chương 5 (Phân tích cụm) |
| 24/12 | T5 | Tuần 14 | `T17` (1.5h) | 1.5h / 3h | Viết Chương 6 (Kết luận, hạn chế) & TLTK |
| 25/12 | T6 | Tuần 14 | `T19` (2.0h), `T20` (1.0h) | 3.0h / 3h | Hoàn thiện nháp Slide; bắt đầu rà soát Chương 1–3 |
| 26/12 | T7 | Tuần 14 | `T20` (2.5h) *(+ tùy chọn `T18` 3.5h)* | 2.5h / 6h | Rà soát Chương 4–6 & TLTK (tối đa 6.0h nếu làm `T18`) |
| 27/12 | CN | Tuần 14 | `T20` (2.0h), `T21` (2.0h) | 4.0h / 6h | Chốt Báo cáo & Slide cuối + tập dượt lượt 1 |
| 28/12 | T2 | Tuần 14 | `T21` (2.0h) | 2.0h / 3h | Tập dượt bấm giờ lượt 2 + **Cổng Tuần 14** |
| 29/12 | T3 | Dự phòng | **Ngày dự phòng (0h việc chính)** | 0.0h / 3h | Nộp bài / xử lý sự cố phát sinh |

---

## 5. Cổng chất lượng cuối mỗi tuần

- **Cổng cuối Tuần 11 (07/12)**:
  - [ ] `python verify_project.py --no-tests` đạt 0 FAIL; `python -m pytest -q` xanh phần đã cài (`T02`, `T05`, `T06`).
  - [ ] Cập nhật `code/docs/{progress.md,decisions.md,ai_usage_log.md,references.md}` và `D_FEAT` chuẩn hóa chính.
  - [ ] Đẩy nhánh lên GitHub, gộp Pull Request, đặt tag (v0.1 đến v1.0) theo kế hoạch Git.
- **Cổng cuối Tuần 12 (14/12 — Đóng băng thực nghiệm)**:
  - [ ] `python verify_project.py` đạt 0 FAIL; `python -m pytest -q` xanh 100%; `D005` đã chốt.
  - [ ] Mọi hình mới đã ghi vào `code/docs/figure_notes.md`; mọi số liệu chốt trong `results_manifest.md` từ code chạy thật; cập nhật `ai_usage_log.md`.
  - [ ] Đẩy nhánh lên GitHub, gộp Pull Request, đặt tag (v0.1 đến v1.0) theo kế hoạch Git.
- **Cổng cuối Tuần 13 (21/12)**:
  - [ ] `python verify_project.py` đạt 0 FAIL; `python -m pytest -q` xanh 100% (không sửa code thí nghiệm sau 14/12).
  - [ ] Hình đã chỉnh bố cục đều cập nhật `code/docs/figure_notes.md`; Chương 1–3 trong `report/` khớp CSV nguồn; cập nhật `ai_usage_log.md`.
  - [ ] Đẩy nhánh lên GitHub, gộp Pull Request, đặt tag (v0.1 đến v1.0) theo kế hoạch Git.
- **Cổng cuối Tuần 14 (28/12)**:
  - [ ] `python verify_project.py` đạt 0 FAIL; `python -m pytest -q` xanh 100%.
  - [ ] Toàn bộ số liệu, hình, TLTK trong báo cáo và slide cuối khớp 100% `results_manifest.md`, `figure_notes.md`, `references.md`; cập nhật `ai_usage_log.md`.
  - [ ] Đẩy nhánh lên GitHub, gộp Pull Request, đặt tag (v0.1 đến v1.0) theo kế hoạch Git.

---

## 6. Sổ rủi ro

| Rủi ro | Xác suất | Ảnh hưởng | Cách giảm thiểu & xử lý |
| :--- | :---: | :---: | :--- |
| **R1**: Trùng lịch BTL môn khác (15–22/12) gây trễ tiến độ viết | Cao | Trung bình | Soạn khung Chương 2–3 từ Tuần 12, phác Chương 4–5 ngày 13/12; giữ Tuần 13 nhẹ `11.0h` (2 ngày nghỉ đệm). |
| **R2**: Thiếu tài liệu nền, skill/workflow hoặc chưa đặt `verify_project.py` & chuyển `code/AGENTS.md` | Cao | Cao | Làm `T01` đầu tiên; bạn tự chuyển `code/AGENTS.md` và đặt `code/verify_project.py` bản đã kiểm thử. |
| **R3**: Các chỉ số chọn $K$ (`2..10`) cho gợi ý khác nhau | Trung bình | Trung bình | Xét đồng thuận cùng độ nhạy (`T10`), ổn định ARI (`T11`) và diễn giải chuyên môn tại cổng `D005`; không ép $K$. |
| **R4**: Ảnh hưởng của nhóm `grade == 0` (`D003`) hoặc khác biệt ngành (`D004`) làm nhiễu cụm | Trung bình | Cao | Dựa hoàn toàn trên số liệu EDA (`T03`) để chốt cổng trước khi chạy thực nghiệm chính; ghi rõ giới hạn. |
| **R5**: Lệch vị trí thư mục (`code/` vs gốc `paper_making/`, vị trí `AGENTS.md`) | Trung bình | Trung bình | Thống nhất `code/` là gốc chạy code/pytest; kiểm tra rõ vị trí `code/AGENTS.md` ở `T01`. |
| **R6**: Phát sinh muốn thêm thí nghiệm hoặc Dashboard sau mốc 14/12 | Trung bình | Cao | Khóa cứng thực nghiệm sau `T15` (14/12); cắt thẳng `T14`, `T18` nếu thiếu giờ. |
| **R7**: Kết quả `KMeansScratch` lệch `sklearn` ở điểm biên hoặc bootstrap chậm trên `2..10` | Thấp | Trung bình | Dùng cùng tâm khởi tạo (`n_init=1`) kiểm tra $J$ lệch `< 1e-6`; vector hóa NumPy khi bootstrap. |

---

## 7. Các câu hỏi bạn cần trả lời trước khi bắt đầu

1. Hạn nộp báo cáo và ngày bảo vệ thực tế là ngày nào, và nộp ở hình thức nào?
2. Bạn đã tự đặt `verify_project.py` vào `code/` và chuyển `AGENTS.md` từ `code/.agents/rules/AGENTS.md` ra `code/AGENTS.md` chưa, hay sẽ làm sau khi chạy `T01`?
3. Bạn đồng ý triển khai `T01` (tạo 6 file `docs/*.md`, 2 skill và 2 workflow) làm việc đầu tiên chứ?
4. Bạn chọn định dạng báo cáo chính thức là Word (`.docx`) hay LaTeX (`.tex`/`.pdf`), và Khoa/GVHD có mẫu quy định riêng không?
5. Với `T05` khi dùng cùng tâm khởi tạo (`n_init=1`), bạn muốn chốt ngưỡng sai khác nhãn bao nhiêu (ví dụ `ARI >= 0.999` hay `ARI = 1.0`) và mức `|J_scratch - J_sklearn| < 1e-6` đã phù hợp để trình GVHD chưa?
6. Bạn cho phép chạy `load_uci697()` tải dữ liệu UCI #697 một lần qua mạng để lưu cache ở bước `T03` chứ?
7. Bạn đồng ý mặc định bỏ qua `T14` ở ngày 13/12 để phác Chương 4–5 (và cắt `T18` nếu Tuần 14 sát giờ) chứ?
8. Thời lượng thuyết trình tối đa trước hội đồng của Khoa Toán-Tin là bao nhiêu phút để căn bài tập dượt ở `T21`?

---

## 8. Cách thực thi kế hoạch

1. Mỗi lần bạn giao đúng **một mã việc** (ví dụ: `"làm T02"`).
2. Khi nhận mã việc, agent đọc mục tương ứng trong `code/docs/PLAN.md` và các tệp nền theo `AGENTS.md`. Nếu là việc lớn, agent trình bày **kế hoạch ngắn** và **chờ bạn đồng ý** trước khi viết code.
3. Trong quá trình làm: tuân thủ tuyệt đối `AGENTS.md` (core chỉ NumPy, `Target` không vào `X`, không bịa số liệu/TLTK, ghi `docs/ai_usage_log.md`, không tự `git commit`/`git push`).
4. Sau khi hoàn tất kiểm tra (chạy lệnh cụ thể, `pytest`, `verify_project.py`), agent báo cáo kết quả thực tế và **chỉ cập nhật trạng thái hoàn thành của mã việc đó khi bạn xác nhận đồng ý**.
