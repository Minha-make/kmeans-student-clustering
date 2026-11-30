# Từ điển dữ liệu UCI #697

- **Nguồn dữ liệu**: *Predict Students' Dropout and Academic Success* (UCI Machine Learning Repository ID #697; Realinho, Vieira Martins, Machado, Baptista, 2021; DOI `10.24432/C5MC89`).
- **Tệp cache cục bộ**: `data/raw/uci697_full.csv` (không đưa vào Git).
- **Kích thước thực tế đã kiểm tra**: **4.424 dòng** × **37 cột** (36 đặc trưng gốc + cột `Target`).
- **Phân bố nhãn `Target` trên tập gốc**: `Graduate`: **2.209** | `Dropout`: **1.421** | `Enrolled`: **794**.

---

## 1. Đặc trưng dự kiến dùng để phân cụm (`FEATURE_COLS_MAIN`)

Được dẫn xuất từ các cột kết quả học tập 2 học kỳ trong `src/features.py` (sau khi lọc giữ các dòng có `Curricular units 1st sem (enrolled) > 0` VÀ `Curricular units 2nd sem (enrolled) > 0`):

| Tên đặc trưng | Công thức dẫn xuất | Ý nghĩa |
| :--- | :--- | :--- |
| `approve_1st` | `Curricular units 1st sem (approved) / Curricular units 1st sem (enrolled)` | Tỷ lệ môn đạt học kỳ 1 |
| `approve_2nd` | `Curricular units 2nd sem (approved) / Curricular units 2nd sem (enrolled)` | Tỷ lệ môn đạt học kỳ 2 |
| `noeval_1st` | `Curricular units 1st sem (without evaluations) / Curricular units 1st sem (enrolled)` | Tỷ lệ môn không có đánh giá học kỳ 1 |
| `noeval_2nd` | `Curricular units 2nd sem (without evaluations) / Curricular units 2nd sem (enrolled)` | Tỷ lệ môn không có đánh giá học kỳ 2 |
| `grade_1st` | `Curricular units 1st sem (grade)` | Điểm trung bình học kỳ 1 |
| `grade_2nd` | `Curricular units 2nd sem (grade)` | Điểm trung bình học kỳ 2 |
| `grade_delta` | `grade_2nd - grade_1st` | Độ biến động điểm từ kỳ 1 sang kỳ 2 |

**Biến cờ và biến phụ tham khảo (không nằm trong `FEATURE_COLS_MAIN` mặc định)**:
- `grade_zero_1st`, `grade_zero_2nd`: Cờ boolean (`True` nếu điểm trung bình kỳ tương ứng bằng 0), phục vụ phân tích `D003`.
- `grade_mean_eval`: Trung bình điểm chỉ tính trên các kỳ có `(evaluations) > 0` (`NaN` nếu cả hai kỳ đều có `evaluations == 0`), là phương án tham khảo cho `D003`.

---

## 2. Cột chỉ dùng để mô tả cụm (`PROFILE_COLS`)

Các cột được giữ lại kèm theo bảng đặc trưng đã xử lý để phân tích đặc điểm, nhân khẩu học, hoàn cảnh tài chính và đối chiếu hậu nghiệm sau khi phân cụm — **KHÔNG đưa vào ma trận đặc trưng `X`**:

| Tên cột gốc | Kiểu thực tế | Vai trò sau phân cụm |
| :--- | :--- | :--- |
| `Scholarship holder` | `int64` | Mô tả tỷ lệ sinh viên có học bổng trong từng cụm |
| `Debtor` | `int64` | Mô tả tỷ lệ sinh viên đang nợ học phí trong từng cụm |
| `Tuition fees up to date` | `int64` | Mô tả tình trạng đóng học phí đúng hạn của cụm |
| `Gender` | `int64` | Mô tả cơ cấu giới tính theo cụm |
| `Age at enrollment` | `int64` | Mô tả độ tuổi nhập học trung bình/phân vị theo cụm |
| `Course` | `int64` | Phân tích cơ cấu ngành học theo cụm và cổng `D004` |
| `Target` | `str` | Đối chiếu hậu nghiệm với kết cục (`Graduate`, `Dropout`, `Enrolled`) |

---

## 3. Cột không dùng để phân cụm (`FORBIDDEN_IN_X`)

Theo quy tắc dự án trong `AGENTS.md`, các nhóm cột sau **tuyệt đối không được phép đưa vào ma trận đặc trưng `X`**:

1. **Nhãn đối chiếu hậu nghiệm**:
   - `Target`
2. **Các biến kinh tế vĩ mô (cấp bối cảnh quốc gia/chu kỳ, không phản ánh hồ sơ học tập cá nhân)**:
   - `Unemployment rate`
   - `Inflation rate`
   - `GDP`
3. **Các biến phân loại mã hóa số nguyên / nhị phân / thứ tự rời rạc (không có thang đo khoảng cách Euclid hợp lệ)**:
   - `Marital Status`, `Application mode`, `Application order`, `Course`, `Daytime/evening attendance`, `Previous qualification`, `Nacionality` *(giữ nguyên chính tả gốc từ UCI)*, `Mother's qualification`, `Father's qualification`, `Mother's occupation`, `Father's occupation`, `Displaced`, `Educational special needs`, `Debtor`, `Tuition fees up to date`, `Gender`, `Scholarship holder`, `International`.

*(Ghi chú: Các cột số đầu vào trước đại học/nhân khẩu học như `Previous qualification (grade)`, `Admission grade`, `Age at enrollment` và số tín chỉ được công nhận `Curricular units 1st/2nd sem (credited)` cũng không thuộc tập đặc trưng hồ sơ học tập 2 học kỳ `FEATURE_COLS_MAIN`; trong đó `Age at enrollment` nằm trong `PROFILE_COLS`.)*

---

## 4. Danh mục đầy đủ 37 cột gốc của `data/raw/uci697_full.csv`

| STT | Tên cột gốc (chính xác) | Kiểu dữ liệu | Nhóm / Quy định sử dụng |
| ---: | :--- | :--- | :--- |
| 1 | `Marital Status` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 2 | `Application mode` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 3 | `Application order` | `int64` | Cấm vào `X` (thứ tự nguyện vọng mã hóa số) |
| 4 | `Course` | `int64` | Cấm vào `X` (phân loại mã hóa số; có trong `PROFILE_COLS`) |
| 5 | `Daytime/evening attendance` | `int64` | Cấm vào `X` (nhị phân mã hóa số) |
| 6 | `Previous qualification` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 7 | `Previous qualification (grade)` | `float64` | Đầu vào trước đại học (không thuộc `FEATURE_COLS_MAIN`) |
| 8 | `Nacionality` | `int64` | Cấm vào `X` (phân loại mã hóa số; giữ nguyên chính tả gốc) |
| 9 | `Mother's qualification` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 10 | `Father's qualification` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 11 | `Mother's occupation` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 12 | `Father's occupation` | `int64` | Cấm vào `X` (phân loại mã hóa số) |
| 13 | `Admission grade` | `float64` | Đầu vào tuyển sinh (không thuộc `FEATURE_COLS_MAIN`) |
| 14 | `Displaced` | `int64` | Cấm vào `X` (nhị phân mã hóa số) |
| 15 | `Educational special needs` | `int64` | Cấm vào `X` (nhị phân mã hóa số) |
| 16 | `Debtor` | `int64` | Cấm vào `X` (nhị phân mã hóa số; có trong `PROFILE_COLS`) |
| 17 | `Tuition fees up to date` | `int64` | Cấm vào `X` (nhị phân mã hóa số; có trong `PROFILE_COLS`) |
| 18 | `Gender` | `int64` | Cấm vào `X` (nhị phân mã hóa số; có trong `PROFILE_COLS`) |
| 19 | `Scholarship holder` | `int64` | Cấm vào `X` (nhị phân mã hóa số; có trong `PROFILE_COLS`) |
| 20 | `Age at enrollment` | `int64` | Chỉ mô tả cụm (`PROFILE_COLS`, không thuộc `FEATURE_COLS_MAIN`) |
| 21 | `International` | `int64` | Cấm vào `X` (nhị phân mã hóa số) |
| 22 | `Curricular units 1st sem (credited)` | `int64` | Cột học vụ gốc (không thuộc `FEATURE_COLS_MAIN`) |
| 23 | `Curricular units 1st sem (enrolled)` | `int64` | Điều kiện lọc dòng (`> 0`) và mẫu số tính `approve_1st`, `noeval_1st` |
| 24 | `Curricular units 1st sem (evaluations)` | `int64` | Điều kiện tính biến phụ `grade_mean_eval` và kiểm tra `D003` |
| 25 | `Curricular units 1st sem (approved)` | `int64` | Tử số tính `approve_1st` |
| 26 | `Curricular units 1st sem (grade)` | `float64` | Nguồn trực tiếp của `grade_1st` và `grade_delta` |
| 27 | `Curricular units 1st sem (without evaluations)` | `int64` | Tử số tính `noeval_1st` |
| 28 | `Curricular units 2nd sem (credited)` | `int64` | Cột học vụ gốc (không thuộc `FEATURE_COLS_MAIN`) |
| 29 | `Curricular units 2nd sem (enrolled)` | `int64` | Điều kiện lọc dòng (`> 0`) và mẫu số tính `approve_2nd`, `noeval_2nd` |
| 30 | `Curricular units 2nd sem (evaluations)` | `int64` | Điều kiện tính biến phụ `grade_mean_eval` và kiểm tra `D003` |
| 31 | `Curricular units 2nd sem (approved)` | `int64` | Tử số tính `approve_2nd` |
| 32 | `Curricular units 2nd sem (grade)` | `float64` | Nguồn trực tiếp của `grade_2nd` và `grade_delta` |
| 33 | `Curricular units 2nd sem (without evaluations)` | `int64` | Tử số tính `noeval_2nd` |
| 34 | `Unemployment rate` | `float64` | Cấm vào `X` (biến kinh tế vĩ mô) |
| 35 | `Inflation rate` | `float64` | Cấm vào `X` (biến kinh tế vĩ mô) |
| 36 | `GDP` | `float64` | Cấm vào `X` (biến kinh tế vĩ mô) |
| 37 | `Target` | `str` | Cấm vào `X` (chỉ đối chiếu sau phân cụm; có trong `PROFILE_COLS`) |
