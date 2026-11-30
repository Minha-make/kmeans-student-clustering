# Ứng dụng K-means phân cụm sinh viên

Đồ án tốt nghiệp ngành Toán-Tin, Đại học Bách khoa Hà Nội (học kỳ 2026.1).

## Mục tiêu
- Tự cài đặt thuật toán K-means và khởi tạo K-means++ hoàn toàn bằng NumPy (`src/kmeans.py`).
- Tự cài đặt các chỉ số đánh giá (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz, độ ổn định ARI) và kiểm chứng trên bộ dữ liệu mô phỏng có kiểm soát (`src/evaluation.py`).
- Phân cụm hồ sơ học tập sinh viên trên bộ dữ liệu UCI #697 (4.424 sinh viên), chọn số cụm $K \in [2, 10]$, diễn giải đặc điểm cụm và đối chiếu hậu nghiệm với nhãn `Target` cũng như xếp loại theo điểm.

## Cấu trúc thư mục
```text
.
├── README.md
├── requirements.txt
├── pytest.ini
├── .gitignore
├── data/
│   ├── raw/              # Dữ liệu thô tải về cục bộ (không đưa CSV lên GitHub)
│   └── processed/        # Dữ liệu sau tiền xử lý và bảng kết quả
├── docs/                 # Kế hoạch, mô tả dự án, từ điển dữ liệu, quyết định, tiến độ
├── figures/              # Biểu đồ phân tích và kết quả
├── src/                  # Mã nguồn chính
│   ├── __init__.py
│   ├── config.py         # Đường dẫn chuẩn và RANDOM_STATE = 42
│   ├── data_loader.py    # Tải và kiểm tra tính hợp lệ dữ liệu UCI #697
│   ├── kmeans.py         # KMeansScratch thuần NumPy (đang triển khai)
│   ├── evaluation.py     # Các chỉ số đánh giá phân cụm (đang triển khai)
│   └── visualize.py      # Hàm vẽ biểu đồ trực quan hóa (đang triển khai)
└── tests/                # Kiểm thử tự động bằng pytest
    ├── __init__.py
    └── test_kmeans.py
```

## Cài đặt môi trường
Tạo và kích hoạt môi trường ảo tại thư mục gốc repository, sau đó cài thư viện:

```bash
python -m venv .venv
```

Kích hoạt trên Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Hoặc trên Linux/macOS:

```bash
source .venv/bin/activate
```

Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

## Chạy kiểm thử
```bash
python -m pytest -q
```

## Dữ liệu và trích dẫn
- Dữ liệu thô không được lưu trên repository (`data/raw/*.csv` được loại trừ trong `.gitignore`).
  Khi gọi `load_uci697()` trong `src/data_loader.py`, hệ thống sẽ tải dữ liệu từ UCI Machine Learning Repository và lưu cache cục bộ tại `data/raw/uci697_full.csv`.
- Nguồn dữ liệu: Predict Students' Dropout and Academic Success (UCI #697).
- Trích dẫn: Realinho, Vieira Martins, Machado, Baptista (2021), UCI Machine Learning Repository, DOI `10.24432/C5MC89`.
