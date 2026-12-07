"""Thực nghiệm chọn số cụm K = 2..10 trên tập dữ liệu UCI #697 (mặc định z-score).

Chạy từ thư mục ``code/`` bằng lệnh:
    python -m src.run_experiments
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES_DIR, RANDOM_STATE
from src.evaluation import (
    calinski_harabasz,
    davies_bouldin,
    silhouette,
)
from src.features import FEATURE_COLS_MAIN, select_X
from src.kmeans import KMeansScratch
from src.visualize import plot_elbow, plot_k_selection_metrics


def load_scaled_X(
    scaler: str = "zscore",
    data_dir: Path = DATA_PROCESSED,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Đọc tệp đặc trưng đã chuẩn hóa và trích xuất an toàn ma trận 7 đặc trưng ``X``.

    Đầu vào:
        scaler: Tên phép chuẩn hóa (``'zscore'`` hoặc ``'minmax'``).
        data_dir: Thư mục chứa tệp CSV đã tiền xử lý.

    Đầu ra:
        Bộ đôi ``(X, df)`` gồm ma trận ``float64`` kích thước ``(n_samples, 7)``
        chỉ chứa 7 cột ``FEATURE_COLS_MAIN`` và DataFrame gốc đầy đủ cột đối chiếu.
    """
    if scaler not in {"zscore", "minmax"}:
        raise ValueError(f"scaler phải là 'zscore' hoặc 'minmax', nhận '{scaler}'.")

    csv_path = Path(data_dir) / f"features_{scaler}.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp '{csv_path}'. Hãy chạy 'python -m src.run_eda' trước."
        )

    df = pd.read_csv(csv_path)
    X = select_X(df, FEATURE_COLS_MAIN)
    return X, df


def evaluate_k_range(
    X: np.ndarray,
    k_values: Sequence[int] = range(2, 11),
    init: str = "kmeans++",
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> pd.DataFrame:
    """Chạy ``KMeansScratch`` trên dải ``k_values`` và tính các chỉ số đánh giá nội.

    Đầu vào:
        X: Ma trận đặc trưng đã chuẩn hóa kích thước ``(n_samples, n_features)``.
        k_values: Dải giá trị K cần khảo sát (mặc định ``2..10``).
        init: Phương pháp khởi tạo tâm (``'kmeans++'`` hoặc ``'random'``).
        n_init: Số lần khởi tạo lại cho mỗi K.
        max_iter: Số vòng lặp tối đa trong mỗi lần chạy.
        tol: Ngưỡng dừng sớm theo mức giảm hàm mục tiêu J.
        random_state: Seed ngẫu nhiên lấy từ ``src.config.RANDOM_STATE``.

    Đầu ra:
        DataFrame chứa ``k``, ``inertia``, ``inertia_drop_pct``, ``silhouette``,
        ``davies_bouldin``, ``calinski_harabasz``, ``n_iter`` và thống kê cỡ cụm.
    """
    k_list = [int(k) for k in k_values]
    if not k_list:
        raise ValueError("k_values không được rỗng.")

    n_samples = X.shape[0]
    rows: list[dict[str, float | int]] = []
    prev_inertia: float | None = None

    for k in k_list:
        model = KMeansScratch(
            n_clusters=k,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        ).fit(X)
        assert model.labels_ is not None
        assert model.inertia_ is not None

        inertia = float(model.inertia_)
        if prev_inertia is None or prev_inertia == 0.0:
            drop_pct = float("nan")
        else:
            drop_pct = float((prev_inertia - inertia) / prev_inertia * 100.0)
        prev_inertia = inertia

        _, counts = np.unique(model.labels_, return_counts=True)
        min_size = int(np.min(counts))
        max_size = int(np.max(counts))

        rows.append(
            {
                "k": k,
                "inertia": inertia,
                "inertia_drop_pct": drop_pct,
                "silhouette": silhouette(X, model.labels_),
                "davies_bouldin": davies_bouldin(X, model.labels_),
                "calinski_harabasz": calinski_harabasz(X, model.labels_),
                "n_iter": int(model.n_iter_),
                "min_cluster_size": min_size,
                "max_cluster_size": max_size,
                "min_cluster_pct": float(min_size / n_samples * 100.0),
                "max_cluster_pct": float(max_size / n_samples * 100.0),
            }
        )

    return pd.DataFrame(rows)


def run_k_selection(
    scaler: str = "zscore",
    k_values: Sequence[int] = range(2, 11),
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
    data_dir: Path = DATA_PROCESSED,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    """Thực thi toàn bộ pipeline chọn K = 2..10, lưu bảng CSV và 2 biểu đồ PNG.

    Đầu vào:
        scaler: Phép chuẩn hóa dùng cho thực nghiệm chính (mặc định ``'zscore'``).
        k_values: Dải số cụm K khảo sát.
        n_init: Số lần khởi tạo K-means++.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed tái lập.
        data_dir: Thư mục lưu ``k_selection_metrics.csv``.
        figures_dir: Thư mục lưu ``k_selection_elbow.png`` và ``k_selection_metrics.png``.

    Đầu ra:
        DataFrame kết quả đánh giá theo từng K.
    """
    X, _ = load_scaled_X(scaler=scaler, data_dir=data_dir)
    results_df = evaluate_k_range(
        X,
        k_values=k_values,
        init="kmeans++",
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )

    out_data_dir = Path(data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_data_dir / "k_selection_metrics.csv"
    results_df.to_csv(csv_path, index=False, float_format="%.6f")

    out_fig_dir = Path(figures_dir)
    plot_elbow(
        results_df["k"].to_numpy(),
        results_df["inertia"].to_numpy(),
        output_path=out_fig_dir / "k_selection_elbow.png",
        title=f"Đường cong Elbow trên UCI #697 ({scaler})",
    )
    plot_k_selection_metrics(
        results_df["k"].to_numpy(),
        results_df["silhouette"].to_numpy(),
        results_df["davies_bouldin"].to_numpy(),
        results_df["calinski_harabasz"].to_numpy(),
        output_path=out_fig_dir / "k_selection_metrics.png",
        title=f"Các chỉ số đánh giá chọn số cụm K = 2..10 ({scaler})",
    )
    return results_df


def main() -> int:
    """Chạy thực nghiệm T09 chọn K = 2..10 trên UCI #697 và in bảng kết quả."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df = run_k_selection(scaler="zscore", random_state=RANDOM_STATE)
    print(
        f"Thuc nghiem T09 chon K = 2..10 tren UCI #697 "
        f"(z-score, kmeans++, n_init=10, RANDOM_STATE={RANDOM_STATE})"
    )
    print(
        f"{'K':>2} | {'J (WCSS)':>10} | {'Giam J %':>8} | {'Silhouette':>10} | "
        f"{'DBI':>7} | {'CH':>9} | {'Iter':>4} | {'Min/Max cum':>15}"
    )
    print("-" * 86)
    for _, row in df.iterrows():
        drop_str = f"{row['inertia_drop_pct']:>7.2f}%" if np.isfinite(row["inertia_drop_pct"]) else "     ---"
        size_str = f"{int(row['min_cluster_size'])} / {int(row['max_cluster_size'])}"
        print(
            f"{int(row['k']):>2d} | {row['inertia']:>10.2f} | {drop_str:>8} | "
            f"{row['silhouette']:>10.4f} | {row['davies_bouldin']:>7.4f} | "
            f"{row['calinski_harabasz']:>9.2f} | {int(row['n_iter']):>4d} | {size_str:>15}"
        )
    print("-" * 86)

    best_sil_k = int(df.loc[df["silhouette"].idxmax(), "k"])
    best_dbi_k = int(df.loc[df["davies_bouldin"].idxmin(), "k"])
    best_ch_k = int(df.loc[df["calinski_harabasz"].idxmax(), "k"])
    print(
        f"Goi y theo tung chi so don le: Silhouette -> K={best_sil_k}, "
        f"DBI -> K={best_dbi_k}, CH -> K={best_ch_k}."
    )
    print("Luu y: Chua chot D005 truoc khi hoan tat phan tich do nhay (T10) va do on dinh ARI (T11).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
