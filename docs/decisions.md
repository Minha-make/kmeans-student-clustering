# Nhật ký quyết định thiết kế (Decision Log)

Tài liệu này ghi nhận toàn bộ các quyết định kiến trúc, dữ liệu, mô hình và báo cáo của đồ án. Các mục chưa đủ căn cứ được đánh dấu **Chờ quyết định** hoặc **TBD** kèm hạn chốt.

---

## D001 — Nguồn dữ liệu chính và dữ liệu kiểm chứng
- **Trạng thái**: **Đã chốt** (30/11/2026)
- **Quyết định**: Dùng bộ dữ liệu công khai **UCI #697** (4.424 sinh viên; Realinho et al., 2021, DOI `10.24432/C5MC89`) làm dữ liệu thực nghiệm chính, lưu cache cục bộ tại `data/raw/uci697_full.csv`. Bổ sung bộ dữ liệu mô phỏng có kiểm soát (biết trước nhãn cụm thật) để kiểm chứng cài đặt K-means và phương pháp chọn $K$.
- **Lý do**: Dữ liệu thực ẩn danh chưa có sẵn; UCI #697 đầy đủ các biến học tập 2 học kỳ, thông tin tài chính-học vụ và nhãn đối chiếu `Target`.

## D002 — Phạm vi đặc trưng đầu vào ma trận `X`
- **Trạng thái**: **Đã chốt** (30/11/2026)
- **Quyết định**: Cụm được định nghĩa là **"hồ sơ học tập"** dựa trên kết quả học tập 2 học kỳ. Không đưa `Target`, các biến phân loại mã hóa số nguyên (`Course`, `Application mode`, nghề nghiệp/trình độ cha mẹ...) và các biến kinh tế vĩ mô (`Unemployment rate`, `Inflation rate`, `GDP`) vào ma trận `X`.
- **Lý do**: Khoảng cách Euclid trong K-means không có ý nghĩa trên mã số phân loại rời rạc; `Target` chỉ dùng kiểm chứng ngoài sau phân cụm để tránh rò rỉ nhãn.

## D003 — Xử lý các quan sát có điểm bằng 0 (`grade == 0`)
- **Trạng thái**: **Chờ số liệu EDA (`T03`)** | **Hạn chốt**: 01/12/2026 (sau `T03`)
- **Câu hỏi**: Trong UCI #697, điểm bằng 0 ở kỳ 1 hoặc kỳ 2 có thể phản ánh trường hợp không có bài đánh giá (`evaluations == 0`) hoặc không đạt môn nào (`approved == 0`). Cần xử lý như thế nào khi đưa vào `X`?
- **Các phương án**:
  - (A) Giữ nguyên `grade == 0`.
  - (B) Dùng biến phụ `grade_mean_eval` (trung bình điểm trên các kỳ có `evaluations > 0`, cần quy ước xử lý `NaN` nếu cả 2 kỳ đều không đánh giá).
  - (C) Loại bỏ các dòng có `grade == 0`.
- **Số liệu cần có để quyết**: Tỷ lệ và số dòng `grade == 0` từng kỳ, giao với `evaluations == 0` và `approved == 0`, phân bố `Target` của nhóm điểm 0, số dòng `grade_mean_eval` bị `NaN`.

## D004 — Ảnh hưởng của biến ngành học (`Course`)
- **Trạng thái**: **Chờ số liệu EDA (`T03`)** | **Hạn chốt**: 01/12/2026 (sau `T03`)
- **Câu hỏi**: Sự khác biệt giữa các ngành học ảnh hưởng tới điểm và tỷ lệ đạt như thế nào, và có cần thu hẹp hoặc chuẩn hóa theo ngành không?
- **Các phương án**:
  - (A) Giữ toàn bộ các ngành sau bước lọc `enrolled > 0`.
  - (B) Chỉ xét nhóm top ngành đông sinh viên nhất.
  - (C) Chuẩn hóa đặc trưng học tập theo từng ngành (within-course z-score).
- **Số liệu cần có để quyết**: Top 10 ngành theo số lượng và %, hệ số $\eta^2 = SS_{\text{between}}/SS_{\text{total}}$ của `Course` lên từng đặc trưng, giá trị trung bình của 5 ngành đông nhất.

## D_FEAT — Danh sách đặc trưng cuối và phép chuẩn hóa chính
- **Trạng thái**: **Chờ EDA (`T03`)** | **Hạn chốt**: 01/12/2026 (tập đặc trưng sơ bộ) / **07/12/2026** (phép chuẩn hóa chính)
- **Quyết định tạm thời**:
  - Tập đặc trưng dự kiến ban đầu (`FEATURE_COLS_MAIN`): `approve_1st`, `approve_2nd`, `noeval_1st`, `noeval_2nd`, `grade_1st`, `grade_2nd`, `grade_delta`.
  - Khi chạy thực nghiệm chọn $K$ (`T09`), dùng `z-score` làm cấu hình mặc định, sau đó chạy `T10` để phân tích độ nhạy giữa `z-score` và `min-max`.
- **Điểm cần chốt**: Kiểm tra các cặp có tương quan cao `|r| > 0.8` từ EDA trước khi chốt danh sách đặc trưng cuối ở `T04`.

## D_FMT — Định dạng báo cáo, ưu tiên slide và lịch trình nộp/bảo vệ
- **Trạng thái**: **Chốt một phần (30/11/2026)** | **Hạn chốt các mục TBD**: **06/12/2026**
- **Đã chốt**:
  - Báo cáo chính thức viết bằng **LaTeX** (đang chờ template từ sinh viên).
  - **Ưu tiên làm Slide thuyết trình trước** báo cáo chi tiết.
- **Các mục TBD (hạn sinh viên hỏi GVHD: 06/12/2026)**:
  - Hạn nộp báo cáo thực tế: **TBD**
  - Ngày bảo vệ thực tế: **TBD**
  - Thời lượng trình bày tối đa (phút): **TBD**
  - Hình thức nộp (bản cứng / file PDF / hệ thống): **TBD**

## D005 — Lựa chọn số cụm $K$ cuối cùng
- **Trạng thái**: **Chờ thực nghiệm Tuần 12 (`T09`–`T11`)** | **Hạn chốt**: 10–11/12/2026
- **Câu hỏi**: Số cụm $K \in [2, 10]$ nào phản ánh tốt nhất cấu trúc hồ sơ học tập trên dữ liệu UCI #697?
- **Căn cứ sẽ dùng**: Bảng đa chỉ số (`J`/Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz), độ nhạy chuẩn hóa/khởi tạo (`T10`), độ ổn định ARI qua nhiều seed và bootstrap 80%/`predict()` (`T11`), và khả năng diễn giải hồ sơ cụm.

## D_T05 — Tiêu chí kiểm thử đối chiếu `KMeansScratch` với `scikit-learn`
- **Trạng thái**: **Tạm chốt chờ GVHD xác nhận** (hạn hỏi thầy: **06/12/2026**)
- **Tiêu chí**:
  - Khi dùng **cùng tâm khởi tạo**: truyền mảng tâm vào `sklearn.cluster.KMeans(init=<mảng tâm>, n_init=1, algorithm="lloyd", tol=<rất nhỏ>, max_iter=<lớn>)` với `tol` và `max_iter` tương ứng ở `KMeansScratch`; yêu cầu `ARI >= 0.999` (mục tiêu `1.0`) và độ chênh $J$ tương đối `< 1e-6`.
  - Khi chạy với **nhiều lần khởi tạo ngẫu nhiên**: đối chiếu giá trị hàm mục tiêu $J$ nhỏ nhất.

## D_SCOPE — Quy tắc cắt giảm phần Mở rộng nếu sát hạn
- **Trạng thái**: **Đã chốt** (30/11/2026)
- **Quyết định**: Sẵn sàng cắt bỏ `T14` (so sánh GMM/Hierarchical/DBSCAN) nếu sát mốc đóng băng thực nghiệm `14/12/2026`, và cắt `T18` (Dashboard Streamlit) nếu sát mốc `26/12/2026`, nhằm bảo vệ chất lượng các hạng mục Bắt buộc.
