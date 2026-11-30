# Tóm tắt phân tích khám phá dữ liệu (EDA) — UCI #697

- **Lệnh sinh báo cáo**: `python -m src.run_eda` | **Seed (`RANDOM_STATE`)**: `42`
- **Số dòng trước lọc**: **4424** | **Sau lọc** (`enrolled > 0` ở cả 2 kỳ): **4244** | **Số dòng loại**: **180** (4.07%)

## 1. Bảng nhật ký lọc dòng (`filter_log.csv`)
| step | rows_before | rows_after | rows_removed |
| --- | --- | --- | --- |
| filter_enrolled_both_semesters_gt_0 | 4424 | 4244 | 180 |

## 2. Thống kê mô tả và ngoại lai IQR (chỉ đếm, không loại dòng)
| feature | count | mean | std | min | 25% | 50% | 75% | max | iqr | iqr_lower | iqr_upper | iqr_outlier_count | iqr_outlier_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| approve_1st | 4244 | 0.7275 | 0.3428 | 0.0000 | 0.6000 | 0.8571 | 1.0000 | 1.0000 | 0.4000 | -0.0000 | 1.6000 | 0 | 0.0000 |
| approve_2nd | 4244 | 0.6884 | 0.3655 | 0.0000 | 0.5000 | 0.8333 | 1.0000 | 1.0000 | 0.5000 | -0.2500 | 1.7500 | 0 | 0.0000 |
| noeval_1st | 4244 | 0.0227 | 0.1053 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 294 | 6.9274 |
| noeval_2nd | 4244 | 0.0256 | 0.1253 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2.0000 | 0.0000 | 0.0000 | 0.0000 | 282 | 6.6447 |
| grade_1st | 4244 | 11.0921 | 4.4101 | 0.0000 | 11.2500 | 12.3333 | 13.4286 | 18.8750 | 2.1786 | 7.9821 | 16.6964 | 556 | 13.1008 |
| grade_2nd | 4244 | 10.6641 | 4.8658 | 0.0000 | 11.0000 | 12.3333 | 13.4164 | 18.5714 | 2.4164 | 7.3755 | 17.0409 | 698 | 16.4467 |
| grade_delta | 4244 | -0.4280 | 2.9498 | -16.1429 | -0.6667 | 0.0000 | 0.5000 | 16.0000 | 1.1667 | -2.4167 | 2.2500 | 385 | 9.0716 |

## 3. Kiểm tra giá trị bất thường ở các biến tỷ lệ
| feature | count_gt_1 | nan_count | inf_count | min | max |
| --- | --- | --- | --- | --- | --- |
| approve_1st | 0 | 0 | 0 | 0.0000 | 1.0000 |
| approve_2nd | 0 | 0 | 0 | 0.0000 | 1.0000 |
| noeval_1st | NaN | 0 | 0 | 0.0000 | 1.0000 |
| noeval_2nd | NaN | 0 | 0 | 0.0000 | 2.0000 |

## 4. Phân tích nhóm điểm bằng 0 (D003)
| Nhom | So_dong | Ty_le_% | evaluations_==_0 | approved_==_0 | Graduate | Enrolled | Dropout |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ky 1 (grade == 0) | 538 | 12.68 | 169 | 538 | 2 | 43 | 493 |
| Ky 2 (grade == 0) | 690 | 16.26 | 221 | 690 | 0 | 40 | 650 |
| It nhat 1 ky (grade == 0) | 732 | 17.25 | NaN | NaN | 2 | 56 | 674 |
| Ca 2 ky (grade == 0) | 496 | 11.69 | NaN | NaN | 0 | 27 | 469 |

- Số dòng có `grade_mean_eval` là `NaN` (cả hai kỳ đều `evaluations == 0`): **164** (3.86%), phân bố Target: `Graduate=0`, `Enrolled=0`, `Dropout=164`.

## 5. Ma trận tương quan Pearson và Spearman
### 5.1. Tương quan Pearson
| feature | approve_1st | approve_2nd | noeval_1st | noeval_2nd | grade_1st | grade_2nd | grade_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| approve_1st | 1.0000 | 0.8530 | -0.1749 | -0.1511 | 0.8395 | 0.8047 | 0.0723 |
| approve_2nd | 0.8530 | 1.0000 | -0.1229 | -0.1375 | 0.7364 | 0.8593 | 0.3164 |
| noeval_1st | -0.1749 | -0.1229 | 1.0000 | 0.4291 | -0.1386 | -0.1170 | 0.0142 |
| noeval_2nd | -0.1511 | -0.1375 | 0.4291 | 1.0000 | -0.1016 | -0.1130 | -0.0345 |
| grade_1st | 0.8395 | 0.7364 | -0.1386 | -0.1016 | 1.0000 | 0.8021 | -0.1720 |
| grade_2nd | 0.8047 | 0.8593 | -0.1170 | -0.1130 | 0.8021 | 1.0000 | 0.4504 |
| grade_delta | 0.0723 | 0.3164 | 0.0142 | -0.0345 | -0.1720 | 0.4504 | 1.0000 |

### 5.2. Tương quan Spearman
| feature | approve_1st | approve_2nd | noeval_1st | noeval_2nd | grade_1st | grade_2nd | grade_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| approve_1st | 1.0000 | 0.7730 | -0.1278 | -0.1289 | 0.6144 | 0.6382 | 0.0704 |
| approve_2nd | 0.7730 | 1.0000 | -0.0807 | -0.1140 | 0.5995 | 0.6631 | 0.1327 |
| noeval_1st | -0.1278 | -0.0807 | 1.0000 | 0.3766 | -0.0358 | -0.0603 | -0.0323 |
| noeval_2nd | -0.1289 | -0.1140 | 0.3766 | 1.0000 | -0.0666 | -0.0712 | -0.0115 |
| grade_1st | 0.6144 | 0.5995 | -0.0358 | -0.0666 | 1.0000 | 0.7366 | -0.2381 |
| grade_2nd | 0.6382 | 0.6631 | -0.0603 | -0.0712 | 0.7366 | 1.0000 | 0.4013 |
| grade_delta | 0.0704 | 0.1327 | -0.0323 | -0.0115 | -0.2381 | 0.4013 | 1.0000 |

### 5.3. Các cặp có `|r| > 0.8` (Pearson)
| feature_1 | feature_2 | correlation | abs_correlation |
| --- | --- | --- | --- |
| approve_2nd | grade_2nd | 0.8593 | 0.8593 |
| approve_1st | approve_2nd | 0.8530 | 0.8530 |
| approve_1st | grade_1st | 0.8395 | 0.8395 |
| approve_1st | grade_2nd | 0.8047 | 0.8047 |
| grade_1st | grade_2nd | 0.8021 | 0.8021 |

### 5.4. Các cặp có `|r| > 0.8` (Spearman)
Không có cặp đặc trưng nào có `|r| > 0.8`.

## 6. Phân tích yếu tố ngành học (`Course`, D004)
- Tổng số mã ngành phân biệt sau lọc: **17**. Top 10 ngành chiếm **80.07%** tổng số sinh viên sau lọc.
### 6.1. Top 10 ngành theo số lượng sinh viên
| Course | count | pct |
| --- | --- | --- |
| 9500 | 766 | 18.05 |
| 9147 | 380 | 8.95 |
| 9238 | 355 | 8.36 |
| 9085 | 337 | 7.94 |
| 9773 | 331 | 7.80 |
| 9991 | 268 | 6.31 |
| 9670 | 268 | 6.31 |
| 9254 | 252 | 5.94 |
| 9070 | 226 | 5.33 |
| 8014 | 215 | 5.07 |

### 6.2. Hệ số eta bình phương (`SS_between / SS_total`) của `Course` theo từng đặc trưng
| feature | eta_squared | pct_variance |
| --- | --- | --- |
| approve_2nd | 0.0796 | 7.9646 |
| approve_1st | 0.0783 | 7.8347 |
| noeval_1st | 0.0693 | 6.9319 |
| grade_1st | 0.0620 | 6.1978 |
| grade_2nd | 0.0493 | 4.9299 |
| noeval_2nd | 0.0316 | 3.1599 |
| grade_delta | 0.0134 | 1.3439 |

### 6.3. Trung bình `grade_1st` và `approve_1st` của 5 ngành đông nhất
| Course | count | mean_grade_1st | mean_approve_1st | pct |
| --- | --- | --- | --- | --- |
| 9500 | 766 | 12.4648 | 0.8253 | 18.0490 |
| 9147 | 380 | 10.1209 | 0.6485 | 8.9538 |
| 9238 | 355 | 11.2375 | 0.7978 | 8.3648 |
| 9085 | 337 | 11.8594 | 0.7354 | 7.9406 |
| 9773 | 331 | 11.6945 | 0.8029 | 7.7992 |

## 7. Phân bố `Target` sau lọc và trung bình đặc trưng theo `Target`
### 7.1. Phân bố `Target`
| Target | count | pct |
| --- | --- | --- |
| Graduate | 2134 | 50.28 |
| Enrolled | 766 | 18.05 |
| Dropout | 1344 | 31.67 |

### 7.2. Trung bình từng đặc trưng chính theo `Target`
| Target | approve_1st | approve_2nd | noeval_1st | noeval_2nd | grade_1st | grade_2nd | grade_delta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Graduate | 0.9350 | 0.9321 | 0.0117 | 0.0122 | 13.0880 | 13.1435 | 0.0555 |
| Enrolled | 0.7135 | 0.6731 | 0.0303 | 0.0321 | 11.5319 | 11.5237 | -0.0082 |
| Dropout | 0.4060 | 0.3101 | 0.0358 | 0.0433 | 7.6724 | 6.2373 | -1.4351 |

## 8. Danh sách tệp đã tạo
- `data/processed/features_raw.csv`
- `data/processed/features_zscore.csv`
- `data/processed/features_minmax.csv`
- `data/processed/filter_log.csv`
- `data/processed/describe.csv`
- `data/processed/corr_pearson.csv`
- `data/processed/corr_spearman.csv`
- `figures/hist_features.png`
- `figures/corr_heatmap_pearson.png`
- `figures/box_features_by_target.png`
- `figures/course_top10_counts.png`
- `figures/grade_zero_by_target.png`
- `docs/figure_notes.md`
- `docs/eda_summary.md`

## 9. Các lựa chọn cần tôi quyết định (không tự kết luận)
### D003 — Xử lý điểm bằng 0
- **Số liệu quan sát**: Kỳ 1 có **538** dòng `grade_1st == 0` (12.68%, trong đó `169` ca `evaluations == 0` và `538` ca `approved == 0`, Dropout=493); Kỳ 2 có **690** dòng `grade_2nd == 0` (16.26%, trong đó `221` ca `evaluations == 0` và `690` ca `approved == 0`, Dropout=650); nhóm có ít nhất 1 kỳ bằng 0 gồm **732** dòng (17.25%), `grade_mean_eval` bị `NaN` ở **164** dòng.
- **Phương án A (Giữ nguyên `grade == 0`)**: Bảo toàn toàn bộ mẫu sau lọc và phân biệt trực tiếp với nhóm có điểm, nhưng khoảng cách từ điểm 0 tới các điểm đạt (~10–14) rất lớn nên có thể chi phối K-means.
- **Phương án B (Dùng `grade_mean_eval`)**: Giảm nhiễu khi sinh viên chỉ vắng đánh giá 1 kỳ, nhưng vẫn phát sinh **164** dòng `NaN` (cần quy ước loại hoặc điền giá trị).
- **Phương án C (Loại bỏ dòng điểm 0)**: Loại bỏ **732** dòng để cụm phản ánh phân hóa trong nhóm có điểm, nhưng sẽ mất phần lớn nhóm có tỷ lệ bỏ học cao nhất (`Dropout=674`).

### D004 — Xử lý yếu tố ngành học (`Course`)
- **Số liệu quan sát**: Có **17** ngành; ngành đông nhất (`Course=9500`) chiếm **18.05%** (`766` sinh viên). Hệ số $\eta^2$ cao nhất thuộc về `approve_2nd` (`eta^2 = 0.0796`, giải thích **7.96%** phương sai).
- **Phương án A (Giữ mọi ngành sau lọc)**: Giữ đủ cỡ mẫu và tính khái quát toàn trường, chấp nhận phần phương sai khác biệt giữa các ngành nằm trong cụm.
- **Phương án B (Chỉ xét nhóm top ngành đông nhất)**: Giảm độ dị biệt từ các ngành rất nhỏ (top 10 ngành chiếm **80.07%** mẫu), nhưng thu hẹp phạm vi dữ liệu.
- **Phương án C (Chuẩn hóa điểm/đặc trưng theo từng ngành)**: Loại trừ sai lệch độ khó/thang chấm giữa các ngành, nhưng đánh mất thông tin chênh lệch tuyệt đối giữa các ngành (và cần cân nhắc các ngành cỡ mẫu nhỏ).

### Danh sách đặc trưng — Tương quan cao và hệ quả với khoảng cách Euclid
- **Số liệu quan sát**: Có **5** cặp có `|r| > 0.8` theo Pearson và **0** cặp có `|r| > 0.8` theo Spearman (chi tiết tại Mục 5.3 và 5.4).
- **Phương án A (Giữ đủ 7 đặc trưng `FEATURE_COLS_MAIN`)**: Bảo toàn cả hai học kỳ và biến động `grade_delta`; tuy nhiên các cặp tương quan rất cao (nếu giữ đồng thời) sẽ làm tăng trọng số ngầm của nhóm biến đó trong khoảng cách Euclid bình phương.
- **Phương án B (Loại bớt biến dư thừa trong các cặp `|r| > 0.8`)**: Giảm đa cộng tuyến hình học trong khoảng cách Euclid (ví dụ chỉ giữ một đại diện học kỳ hoặc tách riêng `grade_delta`), nhưng có thể mất chi tiết so sánh giữa kỳ 1 và kỳ 2.
