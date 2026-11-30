"""Pipeline xây dựng đặc trưng, chọn ma trận X an toàn và chuẩn hóa dữ liệu bằng NumPy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

FEATURE_COLS_MAIN: list[str] = [
    "approve_1st",
    "approve_2nd",
    "noeval_1st",
    "noeval_2nd",
    "grade_1st",
    "grade_2nd",
    "grade_delta",
]

PROFILE_COLS: list[str] = [
    "Scholarship holder",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Age at enrollment",
    "Course",
    "Target",
]

FORBIDDEN_IN_X: frozenset[str] = frozenset(
    {
        "Target",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
        "Marital Status",
        "Application mode",
        "Application order",
        "Course",
        "Daytime/evening attendance",
        "Previous qualification",
        "Nacionality",
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        "Displaced",
        "Educational special needs",
        "Debtor",
        "Tuition fees up to date",
        "Gender",
        "Scholarship holder",
        "International",
    }
)

_SEM1_ENROLLED = "Curricular units 1st sem (enrolled)"
_SEM1_EVALUATIONS = "Curricular units 1st sem (evaluations)"
_SEM1_APPROVED = "Curricular units 1st sem (approved)"
_SEM1_GRADE = "Curricular units 1st sem (grade)"
_SEM1_WITHOUT_EVAL = "Curricular units 1st sem (without evaluations)"

_SEM2_ENROLLED = "Curricular units 2nd sem (enrolled)"
_SEM2_EVALUATIONS = "Curricular units 2nd sem (evaluations)"
_SEM2_APPROVED = "Curricular units 2nd sem (approved)"
_SEM2_GRADE = "Curricular units 2nd sem (grade)"
_SEM2_WITHOUT_EVAL = "Curricular units 2nd sem (without evaluations)"

_REQUIRED_ACADEMIC_COLS: tuple[str, ...] = (
    _SEM1_ENROLLED,
    _SEM1_EVALUATIONS,
    _SEM1_APPROVED,
    _SEM1_GRADE,
    _SEM1_WITHOUT_EVAL,
    _SEM2_ENROLLED,
    _SEM2_EVALUATIONS,
    _SEM2_APPROVED,
    _SEM2_GRADE,
    _SEM2_WITHOUT_EVAL,
)

_AUX_FEATURE_COLS: list[str] = [
    "grade_zero_1st",
    "grade_zero_2nd",
    "grade_mean_eval",
]


def _validate_2d_float_array(X: np.ndarray) -> np.ndarray:
    """Kiểm tra và chuyển đầu vào thành mảng 2 chiều kiểu ``float64`` hữu hạn."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Kỳ vọng mảng 2 chiều (n_samples, n_features), nhận ndim={arr.ndim}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Mảng đầu vào không được rỗng, nhận shape={arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Mảng đầu vào chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lọc sinh viên có đăng ký cả hai học kỳ và tạo bộ đặc trưng phân cụm cùng cột mô tả.

    Đầu vào:
        df: DataFrame thô của UCI #697 chứa các cột học tập 2 kỳ và ``PROFILE_COLS``.

    Đầu ra:
        Bộ đôi ``(features_df, filter_log_df)``:
        - ``features_df``: Bảng gồm ``FEATURE_COLS_MAIN``, các cột cờ/phụ
          (``grade_zero_1st``, ``grade_zero_2nd``, ``grade_mean_eval``) và ``PROFILE_COLS``.
        - ``filter_log_df``: Nhật ký lọc dòng gồm các cột
          ``step``, ``rows_before``, ``rows_after``, ``rows_removed``.

    Ngoại lệ:
        ValueError: Khi thiếu bất kỳ cột bắt buộc nào trong ``df``.
    """
    required_cols = list(_REQUIRED_ACADEMIC_COLS) + [
        col for col in PROFILE_COLS if col not in _REQUIRED_ACADEMIC_COLS
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Thiếu các cột bắt buộc trong dữ liệu đầu vào: {missing_cols}")

    rows_before = int(len(df))
    enrolled_mask = (df[_SEM1_ENROLLED] > 0) & (df[_SEM2_ENROLLED] > 0)
    filtered = df.loc[enrolled_mask].reset_index(drop=True)
    rows_after = int(len(filtered))
    rows_removed = rows_before - rows_after

    print(
        f"[Lọc dữ liệu] Giữ dòng có enrolled kỳ 1 > 0 và kỳ 2 > 0: "
        f"trước = {rows_before}, sau = {rows_after}, loại = {rows_removed}"
    )

    filter_log_df = pd.DataFrame(
        [
            {
                "step": "filter_enrolled_both_semesters_gt_0",
                "rows_before": rows_before,
                "rows_after": rows_after,
                "rows_removed": rows_removed,
            }
        ]
    )

    enrolled_1st = filtered[_SEM1_ENROLLED].to_numpy(dtype=np.float64)
    enrolled_2nd = filtered[_SEM2_ENROLLED].to_numpy(dtype=np.float64)
    grade_1st = filtered[_SEM1_GRADE].to_numpy(dtype=np.float64)
    grade_2nd = filtered[_SEM2_GRADE].to_numpy(dtype=np.float64)
    eval_1st = filtered[_SEM1_EVALUATIONS].to_numpy(dtype=np.float64)
    eval_2nd = filtered[_SEM2_EVALUATIONS].to_numpy(dtype=np.float64)

    has_eval_1st = eval_1st > 0
    has_eval_2nd = eval_2nd > 0
    eval_count = has_eval_1st.astype(np.int64) + has_eval_2nd.astype(np.int64)
    eval_grade_sum = np.where(has_eval_1st, grade_1st, 0.0) + np.where(
        has_eval_2nd, grade_2nd, 0.0
    )
    safe_eval_count = np.where(eval_count > 0, eval_count, 1)
    grade_mean_eval = np.where(eval_count > 0, eval_grade_sum / safe_eval_count, np.nan)

    features_data: dict[str, np.ndarray | pd.Series] = {
        "approve_1st": filtered[_SEM1_APPROVED].to_numpy(dtype=np.float64) / enrolled_1st,
        "approve_2nd": filtered[_SEM2_APPROVED].to_numpy(dtype=np.float64) / enrolled_2nd,
        "noeval_1st": filtered[_SEM1_WITHOUT_EVAL].to_numpy(dtype=np.float64) / enrolled_1st,
        "noeval_2nd": filtered[_SEM2_WITHOUT_EVAL].to_numpy(dtype=np.float64) / enrolled_2nd,
        "grade_1st": grade_1st,
        "grade_2nd": grade_2nd,
        "grade_delta": grade_2nd - grade_1st,
        "grade_zero_1st": grade_1st == 0.0,
        "grade_zero_2nd": grade_2nd == 0.0,
        "grade_mean_eval": grade_mean_eval,
    }
    for col in PROFILE_COLS:
        features_data[col] = filtered[col]

    ordered_cols = FEATURE_COLS_MAIN + _AUX_FEATURE_COLS + PROFILE_COLS
    features_df = pd.DataFrame(features_data)[ordered_cols]
    return features_df, filter_log_df


def select_X(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    """Trích xuất ma trận đặc trưng ``X`` kiểu ``float64`` với kiểm tra an toàn cột và giá trị.

    Đầu vào:
        df: DataFrame chứa các cột đặc trưng đã xử lý.
        cols: Danh sách tên cột dự kiến đưa vào ma trận phân cụm ``X``.

    Đầu ra:
        Mảng NumPy 2 chiều kích thước ``(n_samples, len(cols))`` kiểu ``float64``.

    Ngoại lệ:
        ValueError: Nếu ``cols`` rỗng, chứa cột trong ``FORBIDDEN_IN_X``, thiếu cột trong ``df``,
            không chuyển được sang số thực, hoặc chứa ``NaN``/``inf``.
    """
    col_list = list(cols)
    if not col_list:
        raise ValueError("Danh sách cột đầu vào 'cols' không được rỗng.")

    forbidden_hits = [col for col in col_list if col in FORBIDDEN_IN_X]
    if forbidden_hits:
        raise ValueError(
            f"Các cột sau bị cấm đưa vào ma trận đặc trưng X: {forbidden_hits}"
        )

    missing_cols = [col for col in col_list if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Không tìm thấy cột trong DataFrame: {missing_cols}")

    try:
        X = df.loc[:, col_list].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Không thể chuyển các cột {col_list} sang số thực: {exc}") from exc

    if not np.isfinite(X).all():
        raise ValueError("Ma trận đặc trưng X chứa giá trị NaN hoặc vô cực (inf).")

    return X


class ZScoreScaler:
    """Bộ chuẩn hóa Z-score tự cài đặt bằng NumPy.

    Công thức chuẩn hóa cho từng đặc trưng (theo cột, ``ddof=0``):
        ``z = (x - mu) / sigma``
    trong đó ``mu = mean(x)`` và ``sigma = std(x, ddof=0)``. Nếu ``sigma == 0`` (cột hằng số),
    đặt ``scale_ = 1.0`` để không chia cho 0 (giá trị sau biến đổi bằng ``0.0``), và phép biến
    đổi ngược ``x = z * scale_ + mu`` khôi phục đúng giá trị gốc.
    """

    def __init__(self) -> None:
        """Khởi tạo bộ chuẩn hóa Z-score ở trạng thái chưa huấn luyện."""
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ZScoreScaler:
        """Tính trung bình và độ lệch chuẩn theo từng cột của ma trận ``X``."""
        arr = _validate_2d_float_array(X)
        self.mean_ = np.mean(arr, axis=0)
        std = np.std(arr, axis=0, ddof=0)
        self.scale_ = np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa ``X`` bằng các tham số ``mean_`` và ``scale_`` đã học."""
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("ZScoreScaler chưa được fit trước khi gọi transform.")
        arr = _validate_2d_float_array(X)
        if arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Số cột không khớp: kỳ vọng {self.mean_.shape[0]}, nhận {arr.shape[1]}."
            )
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Huấn luyện tham số trên ``X`` và trả về dữ liệu đã chuẩn hóa Z-score."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Khôi phục dữ liệu từ thang Z-score về thang đo ban đầu."""
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("ZScoreScaler chưa được fit trước khi gọi inverse_transform.")
        arr = _validate_2d_float_array(X)
        if arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Số cột không khớp: kỳ vọng {self.mean_.shape[0]}, nhận {arr.shape[1]}."
            )
        return arr * self.scale_ + self.mean_


class MinMaxScaler:
    """Bộ chuẩn hóa Min-Max tự cài đặt bằng NumPy đưa mỗi cột về đoạn ``[0, 1]``.

    Công thức chuẩn hóa cho từng đặc trưng (theo cột):
        ``x_scaled = (x - x_min) / (x_max - x_min)``
    Nếu ``x_max == x_min`` (cột hằng số), đặt ``data_range_ = 1.0`` để không chia cho 0
    (giá trị sau biến đổi bằng ``0.0``), và phép biến đổi ngược ``x = x_scaled * data_range_ + x_min``
    khôi phục đúng giá trị gốc.
    """

    def __init__(self) -> None:
        """Khởi tạo bộ chuẩn hóa Min-Max ở trạng thái chưa huấn luyện."""
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.data_range_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> MinMaxScaler:
        """Tính giá trị nhỏ nhất, lớn nhất và biên độ theo từng cột của ``X``."""
        arr = _validate_2d_float_array(X)
        self.data_min_ = np.min(arr, axis=0)
        self.data_max_ = np.max(arr, axis=0)
        raw_range = self.data_max_ - self.data_min_
        self.data_range_ = np.where(raw_range == 0.0, 1.0, raw_range)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Chuẩn hóa ``X`` về đoạn ``[0, 1]`` dựa trên tham số đã học."""
        if self.data_min_ is None or self.data_range_ is None:
            raise ValueError("MinMaxScaler chưa được fit trước khi gọi transform.")
        arr = _validate_2d_float_array(X)
        if arr.shape[1] != self.data_min_.shape[0]:
            raise ValueError(
                f"Số cột không khớp: kỳ vọng {self.data_min_.shape[0]}, nhận {arr.shape[1]}."
            )
        return (arr - self.data_min_) / self.data_range_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Huấn luyện tham số trên ``X`` và trả về dữ liệu đã chuẩn hóa Min-Max."""
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Khôi phục dữ liệu từ đoạn ``[0, 1]`` về thang đo ban đầu."""
        if self.data_min_ is None or self.data_range_ is None:
            raise ValueError("MinMaxScaler chưa được fit trước khi gọi inverse_transform.")
        arr = _validate_2d_float_array(X)
        if arr.shape[1] != self.data_min_.shape[0]:
            raise ValueError(
                f"Số cột không khớp: kỳ vọng {self.data_min_.shape[0]}, nhận {arr.shape[1]}."
            )
        return arr * self.data_range_ + self.data_min_
