"""Tải và kiểm tra tính hợp lệ của dữ liệu UCI #697 (sinh viên bỏ học và tốt nghiệp)."""

from pathlib import Path
from typing import Final

import pandas as pd

from src.config import DATA_RAW, UCI_ID

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:  # pragma: no cover
    fetch_ucirepo = None

CACHE_FILENAME: Final[str] = "uci697_full.csv"
EXPECTED_ROW_COUNT: Final[int] = 4424
VALID_TARGETS: Final[set[str]] = {"Graduate", "Dropout", "Enrolled"}


def _validate_uci697_dataframe(df: pd.DataFrame) -> None:
    """Kiểm tra cấu trúc và giá trị hợp lệ của dữ liệu UCI #697.

    Đầu vào:
        df: DataFrame chứa đặc trưng và cột nhãn đối chiếu ``Target``.

    Ngoại lệ:
        ValueError: Khi số dòng khác 4424, thiếu cột ``Target``, hoặc ``Target``
            chứa giá trị ngoài tập {Graduate, Dropout, Enrolled}.
    """
    if "Target" not in df.columns:
        raise ValueError("Dữ liệu thiếu cột bắt buộc 'Target'.")

    if len(df) != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Số dòng dữ liệu không hợp lệ: kỳ vọng {EXPECTED_ROW_COUNT}, nhận được {len(df)}."
        )

    if df["Target"].isna().any():
        raise ValueError("Cột 'Target' không được chứa giá trị NaN.")

    actual_targets = set(df["Target"].unique())
    invalid_targets = actual_targets - VALID_TARGETS
    if invalid_targets:
        raise ValueError(
            f"Cột 'Target' chứa giá trị không hợp lệ: {sorted(map(str, invalid_targets))}."
        )


def load_uci697(force_download: bool = False) -> pd.DataFrame:
    """Tải dữ liệu UCI #697 từ cache cục bộ hoặc từ UCI Machine Learning Repository.

    Nếu tệp ``data/raw/uci697_full.csv`` đã tồn tại và ``force_download`` là ``False``
    thì đọc trực tiếp từ cache; ngược lại tải qua ``ucimlrepo.fetch_ucirepo``, ghép
    ``data.features`` với ``data.targets`` thành một DataFrame có cột ``Target`` và lưu cache.

    Đầu vào:
        force_download: Nếu ``True``, luôn tải lại từ UCI dù đã có file cache.

    Đầu ra:
        DataFrame có đúng 4424 dòng và cột ``Target`` chỉ gồm các nhãn
        ``Graduate``, ``Dropout``, ``Enrolled``.

    Ngoại lệ:
        ImportError: Nếu cần tải từ UCI nhưng chưa cài đặt ``ucimlrepo``.
        ValueError: Nếu dữ liệu đọc được không thỏa mãn các điều kiện kiểm tra.
    """
    cache_path: Path = DATA_RAW / CACHE_FILENAME

    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path)
        _validate_uci697_dataframe(df)
        return df

    if fetch_ucirepo is None:
        raise ImportError(
            "Không thể import 'fetch_ucirepo' từ 'ucimlrepo'. Hãy cài đặt thư viện trong requirements.txt."
        )

    dataset = fetch_ucirepo(id=UCI_ID)
    features_df = dataset.data.features.copy()
    targets_data = dataset.data.targets

    if isinstance(targets_data, pd.DataFrame):
        if "Target" in targets_data.columns:
            target_series = targets_data["Target"]
        else:
            target_series = targets_data.iloc[:, 0]
    else:
        target_series = pd.Series(targets_data, index=features_df.index)

    df = features_df.copy()
    df["Target"] = target_series.to_numpy()
    _validate_uci697_dataframe(df)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df
