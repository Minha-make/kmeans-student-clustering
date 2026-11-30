# Mô tả dự án: Ứng dụng K-means phân cụm sinh viên

## 1. Thông tin chung
- **Đề tài**: Ứng dụng thuật toán K-means trong phân cụm dữ liệu sinh viên dựa trên kết quả học tập (Đồ án tốt nghiệp hệ cử nhân ngành Toán-Tin, Đại học Bách khoa Hà Nội, học kỳ 2026.1).
- **Dữ liệu chính**: Bộ dữ liệu **UCI #697** (*Predict Students' Dropout and Academic Success*, Realinho, Vieira Martins, Machado, Baptista, 2021, DOI `10.24432/C5MC89`) gồm **4.424 sinh viên** và **37 cột** (36 đặc trưng + cột `Target`).
- **Dữ liệu kiểm chứng bổ sung**: Bộ dữ liệu mô phỏng có kiểm soát (biết trước nhãn cụm thật) để kiểm chứng cài đặt thuật toán và các chỉ số chọn số cụm $K$.
- **Lịch và định dạng đầu ra**:
  - Mốc đóng băng thực nghiệm: **14/12/2026**; ngày dự phòng cuối: **29/12/2026**.
  - Giai đoạn **15/12 – 22/12/2026**: giữ nhẹ khối lượng đồ án do trùng hạn nộp bài tập lớn môn khác.
  - Định dạng báo cáo chính thức: **LaTeX** (chờ template từ sinh viên).
  - Thứ tự ưu tiên tài liệu trình bày: **ưu tiên hoàn thiện Slide thuyết trình trước báo cáo chi tiết**.
  - Các mốc hạn nộp báo cáo, ngày bảo vệ, thời lượng trình bày tối đa và hình thức nộp: **TBD** (hạn hỏi GVHD: `06/12/2026`).

## 2. Mục tiêu khoa học và kỹ thuật
1. Phát biểu bài toán phân cụm hồ sơ học tập đa chiều (khác với xếp loại học lực đơn chiều dựa trên điểm trung bình).
2. Chứng minh cơ sở toán học của thuật toán K-means: hàm mục tiêu tổng bình phương khoảng cách trong cụm $J$ không tăng qua từng vòng lặp và hội tụ về cực tiểu địa phương sau hữu hạn bước; phân tích cơ chế khởi tạo K-means++.
3. Tự cài đặt thuật toán **K-means**, khởi tạo **K-means++** và các chỉ số đánh giá (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz, độ ổn định ARI) hoàn toàn bằng **NumPy**; đối chiếu `KMeansScratch` với `scikit-learn`.
4. Khảo sát số cụm $K \in [2, 10]$ trên dữ liệu UCI #697 (cụm là **"hồ sơ học tập"**, không áp đặt trước số cụm hay tên xếp loại Giỏi/Khá/TB/Yếu), diễn giải đặc điểm từng cụm, kiểm chứng hậu nghiệm với `Target` và so sánh với xếp loại theo điểm.

## 3. Phân tầng ưu tiên
- **Bắt buộc**:
  - Bộ tài liệu nền, pipeline tiền xử lý & EDA (`src/features.py`, `src/run_eda.py`).
  - Tự cài đặt K-means & K-means++ bằng NumPy (`src/kmeans.py`) và kiểm thử đối chiếu `scikit-learn`.
  - Bộ dữ liệu mô phỏng và các chỉ số chọn K (`src/evaluation.py`).
  - Chứng minh toán học (J không tăng, K-means++).
  - Thực nghiệm chọn $K \in [2, 10]$, trực quan hóa (`src/visualize.py`), đặt tên hồ sơ học tập, đối chiếu `Target` và xếp loại theo điểm.
  - Cập nhật Phiếu giao nhiệm vụ v4 (sinh viên tự làm), Slide thuyết trình, Báo cáo LaTeX và tập dượt bảo vệ.
- **Nên có**:
  - Phân tích độ nhạy giữa chuẩn hóa `z-score` và `min-max`, giữa khởi tạo `random` và `kmeans++`.
  - Đánh giá độ ổn định phân cụm bằng ARI qua nhiều seed và bootstrap (80% mẫu + `predict()`).
- **Mở rộng (chỉ thực hiện nếu còn thời gian, cắt nếu sát hạn)**:
  - So sánh K-means với GMM / Hierarchical / DBSCAN (trước `14/12`).
  - Dashboard Streamlit minh họa (trước `26/12`).

## 4. Nguyên tắc bắt buộc
- Không đưa `Target`, biến phân loại mã hóa số nguyên (`Course`, `Application mode`, nghề nghiệp/trình độ cha mẹ...) và biến kinh tế vĩ mô (`Unemployment rate`, `Inflation rate`, `GDP`) vào ma trận đặc trưng `X`.
- Thuật toán lõi trong `src/` chỉ dùng NumPy (`scikit-learn` chỉ dùng để đối chiếu trong `tests/`).
- Mọi số liệu, bảng và biểu đồ phải sinh từ code chạy thật với seed cố định từ `src/config.py` (`RANDOM_STATE = 42`).
