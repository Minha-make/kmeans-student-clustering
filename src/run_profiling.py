"""Huấn luyện mô hình K=4 (min-max), trực quan hóa PCA 2D, tâm cụm và lập bảng hồ sơ cụm (T12).

Chạy từ thư mục ``code/`` bằng lệnh:
    python -m src.run_profiling
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES_DIR, RANDOM_STATE
from src.evaluation import (
    calinski_harabasz,
    davies_bouldin,
    silhouette,
)
from src.features import FEATURE_COLS_MAIN, PROFILE_COLS
from src.kmeans import KMeansScratch
from src.run_experiments import load_scaled_X
from src.visualize import compute_pca_2d, plot_cluster_centers, plot_pca_2d


def order_clusters_deterministically(
    labels: np.ndarray,
    centers: np.ndarray,
    df_raw: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Sắp xếp lại chỉ số cụm ``0..K-1`` theo thứ tự giảm dần tiến độ học tập.

    Tiêu chí sắp xếp: ``approve_2nd_mean + grade_2nd_mean / 20.0`` giảm dần
    (nếu bằng nhau thì ưu tiên cụm đông hơn và chỉ số gốc nhỏ hơn), bảo toàn
    tuyệt đối phân hoạch (``ARI = 1.0``).

    Đầu vào:
        labels: Mảng nhãn cụm gốc kích thước ``(n_samples,)``.
        centers: Ma trận tâm cụm gốc kích thước ``(K, n_features)``.
        df_raw: DataFrame ở thang đo ban đầu (chứa ``approve_2nd``, ``grade_2nd``).

    Đầu ra:
        Bộ ba ``(ordered_labels, ordered_centers, old_to_new_map)``.
    """
    unique_ids = [int(cid) for cid in np.unique(labels)]
    ranking_items: list[tuple[float, int, int]] = []
    for cid in unique_ids:
        mask = labels == cid
        size = int(np.sum(mask))
        app2_mean = float(df_raw.loc[mask, "approve_2nd"].mean())
        gr2_mean = float(df_raw.loc[mask, "grade_2nd"].mean())
        score = app2_mean + gr2_mean / 20.0
        ranking_items.append((-score, -size, cid))

    ranking_items.sort()
    old_to_new: dict[int, int] = {
        old_id: new_id for new_id, (_, _, old_id) in enumerate(ranking_items)
    }

    ordered_labels = np.array([old_to_new[int(cid)] for cid in labels], dtype=np.int64)
    perm_old = [old_id for _, _, old_id in ranking_items]
    ordered_centers = centers[perm_old].copy()
    return ordered_labels, ordered_centers, old_to_new


def build_cluster_profiles_table(
    ordered_labels: np.ndarray,
    ordered_centers: np.ndarray,
    df_raw: pd.DataFrame,
) -> pd.DataFrame:
    """Tổng hợp quy mô, tâm cụm thang chuẩn hóa và thống kê thang gốc cho từng cụm.

    Đầu vào:
        ordered_labels: Mảng nhãn cụm đã sắp xếp ``0..K-1``.
        ordered_centers: Ma trận tâm cụm ở thang ``min-max`` kích thước ``(K, 7)``.
        df_raw: DataFrame thang gốc gồm 7 đặc trưng chính và cờ ``grade_zero_*``.

    Đầu ra:
        DataFrame hồ sơ từng cụm phục vụ lưu ``cluster_profiles.csv`` và diễn giải.
    """
    n_total = len(df_raw)
    n_clusters = ordered_centers.shape[0]
    rows: list[dict[str, float | int]] = []

    for cid in range(n_clusters):
        mask = ordered_labels == cid
        sub = df_raw.loc[mask]
        size = int(np.sum(mask))

        row: dict[str, float | int] = {
            "cluster_id": cid,
            "size": size,
            "pct": float(size / n_total * 100.0),
        }
        for col_idx, col_name in enumerate(FEATURE_COLS_MAIN):
            row[f"{col_name}_minmax"] = float(ordered_centers[cid, col_idx])
            row[f"{col_name}_mean"] = float(sub[col_name].mean())
            row[f"{col_name}_median"] = float(sub[col_name].median())

        row["grade_zero_1st_pct"] = float((sub["grade_1st"] == 0.0).mean() * 100.0)
        row["grade_zero_2nd_pct"] = float((sub["grade_2nd"] == 0.0).mean() * 100.0)
        row["noeval_2nd_gt0_pct"] = float((sub["noeval_2nd"] > 0.0).mean() * 100.0)
        rows.append(row)

    return pd.DataFrame(rows)


def run_profiling(
    scaler: str = "minmax",
    n_clusters: int = 4,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
    data_dir: Path = DATA_PROCESSED,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, float]]:
    """Chạy mô hình chốt D005, xuất ``cluster_assignments.csv``, ``cluster_profiles.csv`` và 2 PNG.

    Đầu vào:
        scaler: Phép chuẩn hóa đã chốt (``'minmax'`` theo Cổng D005).
        n_clusters: Số cụm K chính thức (``4`` theo Cổng D005).
        n_init: Số lần khởi tạo K-means++.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed tái lập.
        data_dir: Thư mục dữ liệu đã xử lý.
        figures_dir: Thư mục lưu hình ảnh.

    Đầu ra:
        Bộ bốn ``(assignments_df, profiles_df, explained_ratio, summary_metrics)``.
    """
    X, df_scaled = load_scaled_X(scaler=scaler, data_dir=data_dir)
    raw_path = Path(data_dir) / "features_raw.csv"
    df_raw = pd.read_csv(raw_path) if raw_path.is_file() else df_scaled

    model = KMeansScratch(
        n_clusters=n_clusters,
        init="kmeans++",
        n_init=n_init,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    ).fit(X)
    assert model.labels_ is not None
    assert model.cluster_centers_ is not None
    assert model.inertia_ is not None

    ordered_labels, ordered_centers, _ = order_clusters_deterministically(
        model.labels_,
        model.cluster_centers_,
        df_raw,
    )
    X_pca, _, explained_ratio = compute_pca_2d(X, centers=ordered_centers)

    # Dựng bảng gán cụm đầy đủ 4.244 dòng ở thang gốc kèm cột đối chiếu và tọa độ PCA 2D
    assignments_cols = list(FEATURE_COLS_MAIN)
    for aux_col in ("grade_zero_1st", "grade_zero_2nd", "grade_mean_eval"):
        if aux_col in df_raw.columns:
            assignments_cols.append(aux_col)
    for prof_col in PROFILE_COLS:
        if prof_col in df_raw.columns:
            assignments_cols.append(prof_col)

    assignments_df = df_raw.loc[:, assignments_cols].copy()
    assignments_df["cluster_id"] = ordered_labels
    assignments_df["pc1"] = X_pca[:, 0]
    assignments_df["pc2"] = X_pca[:, 1]

    profiles_df = build_cluster_profiles_table(ordered_labels, ordered_centers, df_raw)

    out_data_dir = Path(data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    assignments_df.to_csv(
        out_data_dir / "cluster_assignments.csv",
        index=False,
        float_format="%.6f",
    )
    profiles_df.to_csv(
        out_data_dir / "cluster_profiles.csv",
        index=False,
        float_format="%.6f",
    )

    row_labels = [
        f"Cụm {int(r['cluster_id'])} (n={int(r['size'])}, {r['pct']:.1f}%)"
        for _, r in profiles_df.iterrows()
    ]
    raw_centers_mat = profiles_df[[f"{col}_mean" for col in FEATURE_COLS_MAIN]].to_numpy(
        dtype=np.float64
    )

    out_fig_dir = Path(figures_dir)
    plot_pca_2d(
        X,
        ordered_labels,
        centers=ordered_centers,
        output_path=out_fig_dir / "pca_2d.png",
        cluster_labels=[f"Cụm {i}" for i in range(n_clusters)],
        title=f"Phân bố K={n_clusters} cụm ({scaler}) trong không gian PCA 2D",
    )
    plot_cluster_centers(
        ordered_centers,
        FEATURE_COLS_MAIN,
        output_path=out_fig_dir / "cluster_centers.png",
        raw_annotations=raw_centers_mat,
        cluster_labels=row_labels,
        title=f"Hồ sơ tâm cụm K={n_clusters} ({scaler}) và trung bình thang gốc",
    )

    metrics = {
        "inertia": float(model.inertia_),
        "n_iter": float(model.n_iter_),
        "silhouette": silhouette(X, ordered_labels),
        "davies_bouldin": davies_bouldin(X, ordered_labels),
        "calinski_harabasz": calinski_harabasz(X, ordered_labels),
    }
    return assignments_df, profiles_df, explained_ratio, metrics


def main() -> int:
    """Chạy trực quan hóa và lập hồ sơ cụm T12 cho mô hình chốt D005 (K=4, min-max)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    assignments_df, profiles_df, explained_ratio, metrics = run_profiling(
        scaler="minmax",
        n_clusters=4,
        random_state=RANDOM_STATE,
    )

    print(
        f"Mo hinh chot D005: K=4, scaler=minmax, kmeans++, n_init=10, "
        f"RANDOM_STATE={RANDOM_STATE} (n={len(assignments_df)})"
    )
    print(
        f"Chi so noi tai: J={metrics['inertia']:.4f}, n_iter={int(metrics['n_iter'])}, "
        f"Silhouette={metrics['silhouette']:.4f}, DBI={metrics['davies_bouldin']:.4f}, "
        f"CH={metrics['calinski_harabasz']:.2f}"
    )

    pca_pcts = [f"PC{i + 1}={val * 100.0:.2f}%" for i, val in enumerate(explained_ratio)]
    cum2d = float(np.sum(explained_ratio[:2]) * 100.0)
    print(f"PCA ty le phuong sai giai thich: {', '.join(pca_pcts)} | Tong 2D = {cum2d:.2f}%")

    print("\n=== HO SO TAM CUM THANG GOC VA THANG MIN-MAX ===")
    print(
        f"{'Cum':>3} | {'Size (pct%)':>13} | {'app1':>5} {'app2':>5} {'ne1':>5} {'ne2':>5} | "
        f"{'gr1':>5} {'gr2':>5} {'delta':>6} | {'g1=0%':>6} {'g2=0%':>6} {'ne2>0%':>6}"
    )
    print("-" * 92)
    for _, r in profiles_df.iterrows():
        sz = f"{int(r['size'])} ({r['pct']:.1f}%)"
        print(
            f"{int(r['cluster_id']):>3d} | {sz:>13} | "
            f"{r['approve_1st_mean']:>5.2f} {r['approve_2nd_mean']:>5.2f} "
            f"{r['noeval_1st_mean']:>5.3f} {r['noeval_2nd_mean']:>5.3f} | "
            f"{r['grade_1st_mean']:>5.2f} {r['grade_2nd_mean']:>5.2f} {r['grade_delta_mean']:>+6.2f} | "
            f"{r['grade_zero_1st_pct']:>5.1f}% {r['grade_zero_2nd_pct']:>5.1f}% {r['noeval_2nd_gt0_pct']:>5.1f}%"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
