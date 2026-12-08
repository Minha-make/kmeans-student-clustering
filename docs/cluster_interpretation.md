# Diễn giải và đặt tên "Hồ sơ học tập" cho mô hình chính thức (`D005`: `K = 4`, `min-max`)

Tài liệu này tổng hợp hồ sơ của **4 cụm sinh viên** thu được từ mô hình đã chốt tại Cổng `D005` (`KMeansScratch`, `n_clusters = 4`, `scaler = min-max`, `init = "kmeans++"`, `n_init = 10`, `RANDOM_STATE = 42`) trên ma trận sạch **4.244 sinh viên × 7 đặc trưng** (không chứa `Target` hay biến phân loại/vĩ mô). Toàn bộ số liệu sinh trực tiếp từ `python -m src.run_profiling` (`data/processed/cluster_profiles.csv`, `data/processed/cluster_assignments.csv`).

---

## 1. Tóm tắt mô hình và chất lượng chiếu trực quan PCA 2D

- **Chỉ số nội tại (`min-max`, `K = 4`)**: `J = 257.1760`, hội tụ sau `16` vòng lặp, `Silhouette = 0.5497`, `DBI = 0.7288`, `CH = 7862.44`.
- **Độ ổn định đã kiểm chứng ở `T11`**: `10-seed ARI = 1.0000 ± 0.0000` (`min = 1.000`), `80%/20% subsampling + predict() ARI = 0.9935 ± 0.0070` (`heldout = 0.9953`).
- **Phân tích thành phần chính (PCA thuần NumPy SVD)**:
  - Tỷ lệ phương sai giải thích trên 7 trục: `PC1 = 82.45%`, `PC2 = 7.18%`, `PC3 = 4.15%`, `PC4 = 2.97%`, `PC5 = 2.51%`, `PC6 = 0.73%`, `PC7 = 0.00%`.
  - **Tổng phương sai giữ lại trên mặt phẳng PCA 2D đạt `89.63%`** (rất cao, vượt xa ngưỡng `60%`), phản ánh tốt cấu trúc phân tách trong không gian 7 chiều. *(Lưu ý toán học: `PC7 = 0.00%` vì `grade_delta = grade_2nd - grade_1st` là tổ hợp tuyến tính đúng của `grade_1st` và `grade_2nd`, nên ma trận dữ liệu có hạng hiệu dụng bằng 6 dù gồm 7 cột.)*

---

## 2. Bảng quy mô và tâm cụm (thang gốc & thang `min-max`)

| Cụm | Quy mô (`n`, `%`) | `approve_1st` | `approve_2nd` | `noeval_1st` | `noeval_2nd` | `grade_1st` | `grade_2nd` | `grade_delta` | `grade_1st==0` | `grade_2nd==0` | `noeval_2nd>0` |
| :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | **2.642** (`62.3%`) | 0.93 *(0.93)* | 0.93 *(0.93)* | 0.012 *(0.01)* | 0.012 *(0.01)* | 13.04 *(0.69)* | 13.06 *(0.70)* | +0.02 *(0.50)* | 0.0% | 0.0% | 4.4% |
| **1** | **874** (`20.6%`) | 0.61 *(0.61)* | 0.52 *(0.52)* | 0.030 *(0.03)* | 0.039 *(0.02)* | 11.82 *(0.63)* | 11.81 *(0.64)* | -0.02 *(0.50)* | 0.5% | 0.0% | 11.6% |
| **2** | **534** (`12.6%`) | 0.00 *(0.00)* | 0.02 *(0.02)* | 0.059 *(0.06)* | 0.055 *(0.03)* | 0.00 *(0.00)* | 0.83 *(0.04)* | +0.83 *(0.53)* | **100.0%** | **92.9%** | 8.2% |
| **3** | **194** (`4.6%`) | 0.44 *(0.44)* | 0.00 *(0.00)* | 0.034 *(0.03)* | 0.067 *(0.03)* | 11.84 *(0.63)* | 0.00 *(0.00)* | **-11.84** *(0.13)* | 0.0% | **100.0%** | 10.3% |

*(Trong ngoặc đơn là giá trị tâm cụm trên thang `min-max [0, 1]`; bên ngoài là trung bình thang gốc của từng cụm trong `cluster_profiles.csv`.)*

---

## 3. Phân tích vai trò các biến đặc thù (`grade == 0`, `noeval_*`, 5 cặp tương quan cao)

1. **Vai trò quyết định của nhóm `grade == 0` (`D003`)**:
   - Quyết định giữ nguyên `grade == 0` ở `D003` giúp thuật toán tự nhiên tách ra **hai kiểu nguy cơ học vụ hoàn toàn khác nhau**:
     - **Cụm 2 (`534` SV, `12.6%`)**: `100.0%` có điểm kỳ 1 bằng `0` và `92.9%` tiếp tục bằng `0` ở kỳ 2 (`approve_1st = 0.00`, `approve_2nd = 0.02`) — mất kết nối học tập ngay từ đầu năm.
     - **Cụm 3 (`194` SV, `4.6%`)**: **không có ai (`0.0%`) điểm 0 ở kỳ 1** (`grade_1st = 11.84`, đạt `44%` học phần), nhưng **`100.0%` rơi về `0` ở kỳ 2** (`grade_delta = -11.84`). Nếu dùng trung bình điểm đơn thuần hoặc loại bỏ dòng điểm 0, nhóm chuyển trạng thái đột ngột này sẽ bị che khuất.
2. **Ảnh hưởng của `noeval_*` (`noeval_2nd max = 2.0`) dưới `min-max`**:
   - Khác với `z-score` (tách riêng 1 cụm 126 SV dựa trên `noeval` cao), chuẩn hóa `min-max` nén biến lệch `noeval_*` vào `[0, 1]` khiến tâm cụm `noeval_2nd` ở cả 4 cụm đều nhỏ (`0.012–0.067`, thang `min-max` `0.01–0.03`). Tuy vậy, tỷ lệ sinh viên có `noeval_2nd > 0` ở **Cụm 1 (`11.6%`)** và **Cụm 3 (`10.3%`)** cao hơn gấp đôi so với **Cụm 0 (`4.4%`)**, đóng góp thêm tín hiệu về việc bỏ đánh giá/thi cuối kỳ.
3. **Tác động của 5 cặp tương quan Pearson `|r| > 0.8` và trục `PC1`**:
   - Nhóm biến tiến độ (`approve_1st`, `approve_2nd`) và điểm số (`grade_1st`, `grade_2nd`) có tương quan cao (`0.8021–0.8593`), tạo thành **trục chính `PC1` (`82.45%` phương sai)** phân tách rõ **Cụm 0 (`0.93 / 13.05`)**, **Cụm 1 (`0.57 / 11.81`)** và **Cụm 2 (`0.01 / 0.41`)**.
   - Trong khi đó, trục trực giao **`PC2` (`7.18%` phương sai)** phản ánh chủ yếu biến động giữa hai học kỳ (`grade_delta = -11.84`), đẩy **Cụm 3** lên góc trên-trái (`PC2 ~ +0.55`) tách biệt hoàn toàn trên hình `figures/pca_2d.png`.

---

## 4. Đề xuất đặt tên "Hồ sơ học tập" cho từng cụm *(Chờ sinh viên duyệt / chỉnh sửa)*

> Theo nguyên tắc thiết kế trong `PLAN.md` và `PROJECT_BRIEF.md`, tên cụm phản ánh **hồ sơ học tập đa chiều qua hai học kỳ**, không gán nhãn đơn chiều máy móc *Giỏi / Khá / TB / Yếu*.

| Cụm | Quy mô | Đề xuất tên hồ sơ học tập *(chờ bạn duyệt)* | Mô tả đặc điểm nhận diện |
| :---: | :---: | :--- | :--- |
| **Cụm 0** | `2.642` (`62.3%`) | **Hoàn thành cao và ổn định hai học kỳ** | Đạt trung bình `93%` số học phần đăng ký ở cả hai kỳ, điểm trung bình `13.04 -> 13.06`, biến động gần `0`, ít bỏ đánh giá (`4.4%`). |
| **Cụm 1** | `874` (`20.6%`) | **Tiến độ trung bình và có dấu hiệu suy giảm tỷ lệ đạt** | Điểm trung bình đạt ngưỡng qua môn (`11.82 -> 11.81`) nhưng tỷ lệ tích lũy chỉ đạt `61% -> 52%` (giảm nhẹ ở kỳ 2), tỷ lệ có học phần không đánh giá cao nhất (`11.6%`). |
| **Cụm 2** | `534` (`12.6%`) | **Trì trệ học vụ ngay từ học kỳ 1** | `100%` điểm kỳ 1 bằng `0` (`approve_1st = 0.00`), hầu như không tích lũy học phần ở cả hai kỳ (`92.9%` tiếp tục `grade_2nd = 0`). |
| **Cụm 3** | `194` (`4.6%`) | **Đạt kỳ 1 nhưng đứt gãy đột ngột ở học kỳ 2** | Kỳ 1 vẫn đạt `44%` học phần với điểm TB `11.84` (tương đương Cụm 1 về điểm), nhưng sang kỳ 2 `100%` tụt về `grade_2nd = 0.00` (`grade_delta = -11.84`). |
