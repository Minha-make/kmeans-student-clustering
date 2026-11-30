"""Kiểm thử đơn vị cho các hàm tính toán phân tích trong ``src/run_eda.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_features
from src.run_eda import (
    analyze_zero_grades,
    compute_describe_with_iqr,
    compute_eta_squared,
    find_high_corr_pairs,
)


def test_compute_eta_squared_known_cases() -> None:
    """Kiểm tra công thức eta^2 = SS_between / SS_total trên dữ liệu nhỏ tính tay."""
    # Trường hợp phân tách hoàn toàn theo nhóm -> eta^2 = 1.0
    values_perfect = np.array([1.0, 1.0, 5.0, 5.0])
    groups_two = np.array([10, 10, 20, 20])
    assert compute_eta_squared(values_perfect, groups_two) == pytest.approx(1.0)

    # Trường hợp trung bình các nhóm bằng nhau -> eta^2 = 0.0
    values_zero_between = np.array([1.0, 3.0, 0.0, 4.0])
    assert compute_eta_squared(values_zero_between, groups_two) == pytest.approx(0.0)

    # Trường hợp hằng số (SS_total == 0) -> trả về 0.0 không lỗi chia 0
    assert compute_eta_squared(np.array([2.0, 2.0, 2.0]), np.array([1, 2, 2])) == 0.0

    # Trường hợp tổng quát: nhóm A=[0, 2] (mean=1), nhóm B=[4, 6] (mean=5) -> grand=3
    # SS_between = 2*(1-3)^2 + 2*(5-3)^2 = 16; SS_total = 9 + 1 + 1 + 9 = 20 -> eta^2 = 0.8
    values_mixed = np.array([0.0, 2.0, 4.0, 6.0])
    assert compute_eta_squared(values_mixed, groups_two) == pytest.approx(0.8)


def test_compute_describe_with_iqr_counts_outliers_correctly() -> None:
    """Kiểm tra đếm ngoại lai 1.5 x IQR trên mảng có đúng 1 ngoại lai trên."""
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 100.0]})
    desc = compute_describe_with_iqr(df, ["x"])
    row = desc.iloc[0]
    assert row["count"] == 8
    assert row["iqr_outlier_count"] == 1
    assert row["iqr_outlier_pct"] == pytest.approx(12.5)


def test_find_high_corr_pairs_filters_by_abs_threshold() -> None:
    """Kiểm tra lọc các cặp tương quan |r| > 0.8 không trùng lặp và bỏ đường chéo."""
    corr = pd.DataFrame(
        [
            [1.0, 0.85, -0.90],
            [0.85, 1.0, 0.30],
            [-0.90, 0.30, 1.0],
        ],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    high = find_high_corr_pairs(corr, threshold=0.8)
    assert len(high) == 2
    assert high.iloc[0]["feature_1"] == "a"
    assert high.iloc[0]["feature_2"] == "c"
    assert high.iloc[0]["correlation"] == pytest.approx(-0.90)
    assert high.iloc[1]["feature_1"] == "a"
    assert high.iloc[1]["feature_2"] == "b"


def test_analyze_zero_grades_counts_eval_approved_and_nan() -> None:
    """Kiểm tra đếm điểm 0 giao với evaluations == 0, approved == 0 và grade_mean_eval NaN."""
    raw_df = pd.DataFrame(
        {
            "Curricular units 1st sem (enrolled)": [4, 2, 2],
            "Curricular units 1st sem (evaluations)": [4, 0, 2],
            "Curricular units 1st sem (approved)": [3, 0, 0],
            "Curricular units 1st sem (grade)": [12.0, 0.0, 0.0],
            "Curricular units 1st sem (without evaluations)": [0, 2, 0],
            "Curricular units 2nd sem (enrolled)": [4, 2, 3],
            "Curricular units 2nd sem (evaluations)": [4, 0, 3],
            "Curricular units 2nd sem (approved)": [4, 0, 2],
            "Curricular units 2nd sem (grade)": [14.0, 0.0, 11.0],
            "Curricular units 2nd sem (without evaluations)": [0, 2, 0],
            "Scholarship holder": [1, 0, 0],
            "Debtor": [0, 1, 0],
            "Tuition fees up to date": [1, 0, 1],
            "Gender": [0, 1, 1],
            "Age at enrollment": [19, 20, 21],
            "Course": [9500, 9119, 9500],
            "Target": ["Graduate", "Dropout", "Enrolled"],
        }
    )
    features_df, _ = build_features(raw_df)
    stats = analyze_zero_grades(raw_df, features_df)

    assert stats["n_total"] == 3
    assert stats["sem1"]["grade_zero_count"] == 2
    assert stats["sem1"]["with_eval_zero"] == 1
    assert stats["sem1"]["with_approved_zero"] == 2
    assert stats["sem1"]["target_dist"] == {"Graduate": 0, "Enrolled": 1, "Dropout": 1}
    assert stats["sem2"]["grade_zero_count"] == 1
    assert stats["sem2"]["with_eval_zero"] == 1
    assert stats["sem2"]["with_approved_zero"] == 1
    assert stats["grade_mean_eval_nan_count"] == 1
    assert stats["grade_mean_eval_nan_target_dist"] == {
        "Graduate": 0,
        "Enrolled": 0,
        "Dropout": 1,
    }
