# Ghi chú biểu đồ (Figure Notes)

Theo quy ước trong skill `report-figure-style`, mọi biểu đồ lưu vào `figures/` phải được ghi lại đầy đủ tên file, nội dung, hàm hoặc lệnh sinh ra và seed đã dùng.

| Tên file | Nội dung mô tả | Hàm / Lệnh sinh ra | Seed (`RANDOM_STATE`) | Ghi chú |
| :--- | :--- | :--- | :---: | :--- |
| `hist_features.png` | Lưới histogram phân phối 7 đặc trưng học tập sau lọc | `python -m src.run_eda` | 42 | EDA (T03), lưới 2x4, dpi 300 |
| `corr_heatmap_pearson.png` | Heatmap ma trận tương quan Pearson của 7 đặc trưng | `python -m src.run_eda` | 42 | EDA (T03), khổ 6.4x4.0, dpi 300 |
| `box_features_by_target.png` | Boxplot 7 đặc trưng chính phân theo nhóm Target | `python -m src.run_eda` | 42 | EDA (T03), bảng màu Okabe-Ito, dpi 300 |
| `course_top10_counts.png` | Biểu đồ cột ngang top 10 mã ngành đông sinh viên nhất | `python -m src.run_eda` | 42 | EDA (T03, D004), khổ 6.4x4.0, dpi 300 |
| `grade_zero_by_target.png` | Phân bố Target của nhóm điểm bằng 0 ở kỳ 1 và kỳ 2 | `python -m src.run_eda` | 42 | EDA (T03, D003), khổ 6.4x4.0, dpi 300 |
| `k_selection_elbow.png` | Đường cong Elbow hàm mục tiêu J (WCSS) theo K = 2..10 (z-score) | `python -m src.run_experiments` | 42 | T09, khổ 6.4x4.0, bảng màu Okabe-Ito, dpi 300 |
| `k_selection_metrics.png` | Lưới 1x3 chỉ số Silhouette, DBI và Calinski-Harabasz theo K = 2..10 (z-score) | `python -m src.run_experiments` | 42 | T09, lưới 1x3, đánh dấu K tốt nhất từng chỉ số, dpi 300 |
| `init_comparison.png` | Lưới 1x3 so sánh z-score vs min-max (Silhouette, ARI) và random vs kmeans++ (J TB ± ĐLC) | `python -m src.run_sensitivity` | 42 | T10, lưới 1x3, bảng màu Okabe-Ito, dpi 300 |
| `stability_ari.png` | Lưới 1x2 độ ổn định ARI qua 10 seed (K=2..10) và subsampling 80%/20% + predict() (K=2..6) | `python -m src.run_stability` | 42 | T11, z-score vs min-max, bảng màu Okabe-Ito, dpi 300 |
| `pca_2d.png` | Phân bố 4.244 sinh viên và 4 tâm cụm K=4 (min-max) chiếu trên PCA 2D thuần NumPy SVD | `python -m src.run_profiling` | 42 | T12, giữ lại 89.6% phương sai (PC1=82.5%, PC2=7.2%), Okabe-Ito, dpi 300 |
| `cluster_centers.png` | Heatmap hồ sơ tâm cụm K=4 (min-max) kèm trung bình thang gốc trên 7 đặc trưng | `python -m src.run_profiling` | 42 | T12, đối chiếu tâm chuẩn hóa và thang gốc, dpi 300 |
