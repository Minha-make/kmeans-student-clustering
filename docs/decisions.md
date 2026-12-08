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
- **Trạng thái**: **Đã chốt — Phương án A** (01/12/2026)
- **Quyết định**: Giữ nguyên giá trị `grade == 0` trên toàn bộ **4.244** dòng sau lọc (không thay bằng `grade_mean_eval` và không loại bỏ dòng điểm 0); giữ hai cột cờ `grade_zero_1st`, `grade_zero_2nd` để đối chiếu và diễn giải cụm sau này.
- **Căn cứ số liệu (`docs/eda_summary.md`)**: Kỳ 1 có `538` dòng `grade_1st == 0` (`12.68%`, `Dropout=493`); kỳ 2 có `690` dòng `grade_2nd == 0` (`16.26%`, `Dropout=650`); tổng cộng `732` dòng (`17.25%`) có ít nhất một kỳ điểm 0, chứa tới `674` ca `Dropout`; còn `grade_mean_eval` bị `NaN` ở `164` dòng (`100%` là `Dropout`). Giữ nguyên nhóm này giúp bảo toàn cấu trúc nguy cơ bỏ học thực tế; tác động khoảng cách lớn giữa điểm `0` và dải điểm `10–18` sẽ được phân tích rõ trong phần diễn giải cụm và hạn chế.

## D004 — Ảnh hưởng của biến ngành học (`Course`)
- **Trạng thái**: **Đã chốt — Phương án A** (01/12/2026)
- **Quyết định**: Giữ toàn bộ **17** mã ngành sau bước lọc `enrolled > 0` (không thu hẹp về top ngành và không chuẩn hóa đặc trưng theo từng ngành trong ma trận chính `X`); giữ `Course` trong `PROFILE_COLS` để kiểm tra cơ cấu ngành của các cụm sau phân cụm.
- **Căn cứ số liệu (`docs/eda_summary.md`)**: Hệ số $\eta^2 = SS_{\text{between}}/SS_{\text{total}}$ của `Course` lên cả 7 đặc trưng đều dưới `8%` (cao nhất `0.0796` ở `approve_2nd`, `0.0783` ở `approve_1st`, `0.0620` ở `grade_1st`, `0.0493` ở `grade_2nd`), cho thấy khác biệt giữa các ngành không chi phối mạnh phương sai tổng thể của bộ đặc trưng.

## D_FEAT — Danh sách đặc trưng cuối và phép chuẩn hóa chính
- **Trạng thái**: **Đã chốt toàn phần — 7 đặc trưng (01/12/2026), chuẩn hóa `min-max` (08/12/2026)**
- **Quyết định tập đặc trưng**: Giữ đủ **7 đặc trưng** `FEATURE_COLS_MAIN`: `approve_1st`, `approve_2nd`, `noeval_1st`, `noeval_2nd`, `grade_1st`, `grade_2nd`, `grade_delta` (trên `4.244` dòng, 0 `NaN`/`inf`).
- **Căn cứ & lưu ý (`docs/eda_summary.md`)**: Theo Spearman không có cặp nào `|r| > 0.8`; theo Pearson có 5 cặp `|r| > 0.8` (`approve_2nd–grade_2nd = 0.8593`, `approve_1st–approve_2nd = 0.8530`, `approve_1st–grade_1st = 0.8395`, `approve_1st–grade_2nd = 0.8047`, `grade_1st–grade_2nd = 0.8021`). Giữ đủ 7 đặc trưng giúp bảo toàn thông tin tiến độ cả hai học kỳ và biến động `grade_delta`; ảnh hưởng trọng số hình học của các cặp tương quan cao và ngoại lai `noeval_2nd = 2.0` trong khoảng cách Euclid được phân tích rõ trong `T10`–`T12`.
- **Phép chuẩn hóa chính**: **Đã chốt chuyển sang `min-max` (`features_minmax.csv`)** từ bằng chứng `T10`/`T11`: dưới `z-score`, các biến lệch phải mạnh (`noeval_*` với >93% bằng `0`, `max = 2.0`) bị khuếch đại và kéo `81.1%` sinh viên dồn vào một cụm chính tại `K = 4`, trong khi `min-max` nén ngoại lai vào `[0, 1]`, tránh méo khoảng cách Euclid và đạt độ ổn định `10-seed ARI = 1.0000`.

## D_FMT — Định dạng báo cáo, ưu tiên slide và lịch trình nộp/bảo vệ
- **Trạng thái**: **Đã chốt hướng (30/11/2026); xác nhận lịch linh hoạt (06/12/2026)**
- **Đã chốt**:
  - Báo cáo chính thức viết bằng **LaTeX** (chờ template báo cáo từ sinh viên).
  - **Ưu tiên hoàn thiện Slide thuyết trình trước** báo cáo chi tiết (đã có sẵn khung LuaLaTeX HUST Beamer trong `report/slides/`).
  - **Lịch trình linh hoạt**: ưu tiên hoàn thiện sạch toàn bộ mã nguồn, thực nghiệm, slide và báo cáo theo từng mốc chất lượng (`v0.1`–`v1.0`), hoàn thành xong sẽ bảo vệ (không ép cắt giảm chất lượng vì ngày cứng).
- **Các mục TBD (bổ sung khi có thông báo chính thức từ Khoa/GVHD)**:
  - Hạn nộp báo cáo thực tế: **TBD**
  - Ngày bảo vệ thực tế: **TBD**
  - Thời lượng trình bày tối đa (phút): **TBD**
  - Hình thức nộp (bản cứng / file PDF / hệ thống): **TBD**

## D005 — Lựa chọn số cụm $K$ cuối cùng
- **Trạng thái**: **Đã chốt — `K = 4` với chuẩn hóa `min-max`** (08/12/2026)
- **Quyết định**: Chọn số cụm chính thức **$K = 4$**, chạy `KMeansScratch(n_clusters=4, init="kmeans++", n_init=10, max_iter=300, tol=1e-4, random_state=42)` trên ma trận `min-max` (`4.244 × 7`).
- **Căn cứ số liệu (`T09`–`T11`)**:
  - Chỉ số nội tại `min-max, K = 4`: `J = 257.18`, `Silhouette = 0.5497`, `Davies-Bouldin = 0.7288` (giảm tốt hơn hẳn `K = 3` là `0.8223` và `K = 5` là `0.9424`), `Calinski-Harabasz = 7862.44`.
  - Độ ổn định ARI: **`10-seed ARI = 1.0000 ± 0.0000`** (`min = 1.000`), **`80%/20% subsampling + predict() ARI = 0.9935 ± 0.0070`** (`heldout = 0.9953`).
  - Khả năng diễn giải hồ sơ học tập: tách rõ 4 nhóm cân bằng và có ý nghĩa sư phạm (`62.3%` tiến độ cao ổn định, `20.6%` tiến độ trung bình, `4.6%` tụt dốc mạnh sang điểm `0` ở kỳ 2, `12.6%` trì trệ/điểm `0` ngay từ kỳ 1), khắc phục tình trạng dồn `81.1%` mẫu vào một cụm của `z-score`.

## D_T05 — Tiêu chí kiểm thử đối chiếu `KMeansScratch` với `scikit-learn`
- **Trạng thái**: **Đạt thực nghiệm trên `T05` (`ARI = 1.0`, `rel_diff_J = 0`); chờ GVHD xác nhận kèm `T08`**
- **Tiêu chí**:
  - Khi dùng **cùng tâm khởi tạo**: truyền mảng tâm vào `sklearn.cluster.KMeans(init=<mảng tâm>, n_init=1, algorithm="lloyd", tol=<rất nhỏ>, max_iter=<lớn>)` với `tol` và `max_iter` tương ứng ở `KMeansScratch`; yêu cầu `ARI >= 0.999` (mục tiêu `1.0`) và độ chênh $J$ tương đối `< 1e-6`.
  - Khi chạy với **nhiều lần khởi tạo ngẫu nhiên**: đối chiếu giá trị hàm mục tiêu $J$ nhỏ nhất.

## D_SCOPE — Quy tắc mở rộng (`T14`, `T18`)
- **Trạng thái**: **Đã chốt** (30/11/2026; cập nhật 06/12/2026)
- **Quyết định**: Ưu tiên hoàn thiện sạch toàn bộ hạng mục Bắt buộc và Nên có trước; hai hạng mục Mở rộng (`T14` so sánh GMM/Hierarchical/DBSCAN và `T18` Dashboard Streamlit) là tùy chọn bổ sung nếu muốn mở rộng trước khi khóa mốc `v0.5` / `v1.0`.
