"""Kiểm thử đơn vị cho pipeline tiền xử lý, chọn đặc trưng và các bộ chuẩn hóa NumPy."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler as SklearnMinMaxScaler
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from src.features import (
    FEATURE_COLS_MAIN,
    FORBIDDEN_IN_X,
    PROFILE_COLS,
    MinMaxScaler,
    ZScoreScaler,
    build_features,
    select_X,
)


def _make_sample_raw_df() -> pd.DataFrame:
    """Tạo DataFrame tổng hợp nhỏ mô phỏng cấu trúc các cột cần thiết của UCI #697."""
    return pd.DataFrame(
        {
            "Curricular units 1st sem (enrolled)": [4, 2, 2, 0, 3],
            "Curricular units 1st sem (evaluations)": [4, 0, 0, 0, 3],
            "Curricular units 1st sem (approved)": [3, 0, 0, 0, 3],
            "Curricular units 1st sem (grade)": [12.0, 0.0, 0.0, 0.0, 15.0],
            "Curricular units 1st sem (without evaluations)": [1, 2, 2, 0, 0],
            "Curricular units 2nd sem (enrolled)": [5, 4, 2, 4, 0],
            "Curricular units 2nd sem (evaluations)": [5, 4, 0, 4, 0],
            "Curricular units 2nd sem (approved)": [5, 2, 0, 2, 0],
            "Curricular units 2nd sem (grade)": [14.0, 10.0, 0.0, 11.0, 0.0],
            "Curricular units 2nd sem (without evaluations)": [0, 0, 2, 0, 0],
            "Scholarship holder": [1, 0, 0, 0, 1],
            "Debtor": [0, 1, 0, 0, 0],
            "Tuition fees up to date": [1, 0, 1, 1, 1],
            "Gender": [0, 1, 1, 0, 1],
            "Age at enrollment": [19, 21, 20, 18, 22],
            "Course": [9500, 9119, 9238, 9500, 9119],
            "Application mode": [1, 17, 1, 1, 1],
            "Unemployment rate": [10.8, 13.9, 9.4, 10.8, 12.4],
            "Inflation rate": [1.4, -0.3, 0.8, 1.4, 0.5],
            "GDP": [1.74, 0.79, -1.7, 1.74, 0.32],
            "Target": ["Graduate", "Dropout", "Enrolled", "Dropout", "Graduate"],
        }
    )


def test_build_features_computes_exact_values_and_filters_enrolled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Kiểm tra lọc dòng có enrolled = 0, tính đúng 7 đặc trưng chính, cờ và grade_mean_eval."""
    raw_df = _make_sample_raw_df()
    features_df, filter_log_df = build_features(raw_df)

    captured = capsys.readouterr().out
    assert "5" in captured and "3" in captured

    assert list(filter_log_df.columns) == [
        "step",
        "rows_before",
        "rows_after",
        "rows_removed",
    ]
    assert filter_log_df.iloc[0]["rows_before"] == 5
    assert filter_log_df.iloc[0]["rows_after"] == 3
    assert filter_log_df.iloc[0]["rows_removed"] == 2

    assert len(features_df) == 3
    for col in FEATURE_COLS_MAIN + PROFILE_COLS:
        assert col in features_df.columns

    row0 = features_df.iloc[0]
    assert row0["approve_1st"] == pytest.approx(0.75)
    assert row0["approve_2nd"] == pytest.approx(1.0)
    assert row0["noeval_1st"] == pytest.approx(0.25)
    assert row0["noeval_2nd"] == pytest.approx(0.0)
    assert row0["grade_1st"] == pytest.approx(12.0)
    assert row0["grade_2nd"] == pytest.approx(14.0)
    assert row0["grade_delta"] == pytest.approx(2.0)
    assert bool(row0["grade_zero_1st"]) is False
    assert bool(row0["grade_zero_2nd"]) is False
    assert row0["grade_mean_eval"] == pytest.approx(13.0)

    row1 = features_df.iloc[1]
    assert bool(row1["grade_zero_1st"]) is True
    assert bool(row1["grade_zero_2nd"]) is False
    assert row1["grade_mean_eval"] == pytest.approx(10.0)

    row2 = features_df.iloc[2]
    assert bool(row2["grade_zero_1st"]) is True
    assert bool(row2["grade_zero_2nd"]) is True
    assert np.isnan(row2["grade_mean_eval"])


def test_build_features_raises_when_missing_required_column() -> None:
    """Kiểm tra build_features báo lỗi rõ ràng khi thiếu cột bắt buộc."""
    raw_df = _make_sample_raw_df().drop(columns=["Curricular units 2nd sem (grade)"])
    with pytest.raises(ValueError, match="Thiếu các cột bắt buộc"):
        build_features(raw_df)


def test_select_x_rejects_forbidden_and_nonfinite_values() -> None:
    """Kiểm tra select_X từ chối cột cấm, NaN/inf và trích xuất đúng ma trận hợp lệ."""
    raw_df = _make_sample_raw_df()
    features_df, _ = build_features(raw_df)

    X = select_X(features_df, FEATURE_COLS_MAIN)
    assert isinstance(X, np.ndarray)
    assert X.dtype == np.float64
    assert X.shape == (3, len(FEATURE_COLS_MAIN))

    forbidden_samples = [
        "Target",
        "GDP",
        "Unemployment rate",
        "Inflation rate",
        "Course",
        "Application mode",
        "Nacionality",
    ]
    for col in forbidden_samples:
        assert col in FORBIDDEN_IN_X
        df_with_col = features_df.copy()
        if col not in df_with_col.columns:
            df_with_col[col] = 1
        with pytest.raises(ValueError, match="bị cấm"):
            select_X(df_with_col, ["approve_1st", col])

    with pytest.raises(ValueError, match="NaN"):
        select_X(features_df, ["approve_1st", "grade_mean_eval"])

    df_with_inf = features_df.copy()
    df_with_inf.loc[0, "approve_1st"] = np.inf
    with pytest.raises(ValueError, match="inf"):
        select_X(df_with_inf, FEATURE_COLS_MAIN)


def test_zscore_scaler_matches_sklearn_and_handles_constant_column() -> None:
    """Kiểm tra ZScoreScaler khớp StandardScaler, khôi phục ngược và xử lý cột hằng số."""
    X = np.array(
        [
            [1.0, 10.0, 5.0],
            [2.0, 20.0, 5.0],
            [4.0, 35.0, 5.0],
            [5.0, 55.0, 5.0],
        ],
        dtype=np.float64,
    )

    scratch = ZScoreScaler()
    sk_scaler = SklearnStandardScaler()

    X_scratch = scratch.fit_transform(X)
    X_sklearn = sk_scaler.fit_transform(X)

    assert np.allclose(X_scratch, X_sklearn, atol=1e-12)
    assert np.allclose(X_scratch[:, 2], 0.0, atol=1e-12)
    assert np.allclose(scratch.inverse_transform(X_scratch), X, atol=1e-12)


def test_minmax_scaler_matches_sklearn_and_handles_constant_column() -> None:
    """Kiểm tra MinMaxScaler khớp sklearn MinMaxScaler, khôi phục ngược và xử lý cột hằng số."""
    X = np.array(
        [
            [-2.0, 0.0, 7.0],
            [0.0, 5.0, 7.0],
            [2.0, 10.0, 7.0],
            [6.0, 20.0, 7.0],
        ],
        dtype=np.float64,
    )

    scratch = MinMaxScaler()
    sk_scaler = SklearnMinMaxScaler()

    X_scratch = scratch.fit_transform(X)
    X_sklearn = sk_scaler.fit_transform(X)

    assert np.allclose(X_scratch, X_sklearn, atol=1e-12)
    assert np.allclose(X_scratch[:, 2], 0.0, atol=1e-12)
    assert np.allclose(scratch.inverse_transform(X_scratch), X, atol=1e-12)


def test_scalers_validate_state_and_dimensions() -> None:
    """Kiểm tra các trường hợp gọi trước fit hoặc sai kích thước đầu vào."""
    z_scaler = ZScoreScaler()
    mm_scaler = MinMaxScaler()

    with pytest.raises(ValueError, match="chưa được fit"):
        z_scaler.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="chưa được fit"):
        mm_scaler.inverse_transform(np.ones((2, 2)))

    z_scaler.fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
    with pytest.raises(ValueError, match="Số cột không khớp"):
        z_scaler.transform(np.ones((2, 3)))
    with pytest.raises(ValueError, match="mảng 2 chiều"):
        mm_scaler.fit(np.array([1.0, 2.0]))
