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
