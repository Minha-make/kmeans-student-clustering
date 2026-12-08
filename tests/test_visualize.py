"""Kiểm thử đơn vị cho các hàm trực quan hóa và PCA 2D thuần NumPy (T12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import adjusted_rand_score

from src.config import RANDOM_STATE
from src.features import FEATURE_COLS_MAIN
from src.run_profiling import build_cluster_profiles_table, order_clusters_deterministically
from src.synthetic_data import generate_synthetic_clusters
from src.visualize import compute_pca_2d, plot_cluster_centers, plot_pca_2d


def test_compute_pca_2d_matches_sklearn_pca() -> None:
    """Đối chiếu compute_pca_2d thuần NumPy SVD với sklearn.decomposition.PCA."""
    X, _, centers = generate_synthetic_clusters(
        n_samples_per_cluster=40,
        n_clusters=4,
        n_features=7,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    X_pca, centers_pca, var_ratio = compute_pca_2d(X, centers=centers)
    assert centers_pca is not None

    sk_pca = SklearnPCA(n_components=7, svd_solver="full")
    sk_X_pca = sk_pca.fit_transform(X)[:, :2]
    sk_centers_pca = sk_pca.transform(centers)[:, :2]

    assert np.allclose(var_ratio, sk_pca.explained_variance_ratio_, atol=1e-10)
    assert X_pca.shape == (160, 2)
    assert centers_pca.shape == (4, 2)
    # Kiểm tra tọa độ chiếu khớp với sklearn (cho phép sai khác dấu ở trường hợp gần suy biến)
    for col in range(2):
        same_sign = np.allclose(X_pca[:, col], sk_X_pca[:, col], atol=1e-8)
        flip_sign = np.allclose(X_pca[:, col], -sk_X_pca[:, col], atol=1e-8)
        assert same_sign or flip_sign
        if same_sign:
            assert np.allclose(centers_pca[:, col], sk_centers_pca[:, col], atol=1e-8)
        else:
            assert np.allclose(centers_pca[:, col], -sk_centers_pca[:, col], atol=1e-8)


def test_plot_pca_2d_and_cluster_centers_save_pngs(tmp_path: Path) -> None:
    """Kiểm tra plot_pca_2d và plot_cluster_centers lưu được ảnh PNG hợp lệ."""
    X, labels, centers = generate_synthetic_clusters(
        n_samples_per_cluster=25,
        n_clusters=3,
        n_features=7,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    pca_path = tmp_path / "pca_2d_test.png"
    centers_path = tmp_path / "cluster_centers_test.png"

    ratio = plot_pca_2d(X, labels, centers=centers, output_path=pca_path)
    plot_cluster_centers(
        centers,
        FEATURE_COLS_MAIN,
        output_path=centers_path,
        raw_annotations=centers * 2.0,
    )

    assert len(ratio) == 7
    assert pytest.approx(float(np.sum(ratio)), abs=1e-10) == 1.0
    assert pca_path.is_file() and pca_path.stat().st_size > 1000
    assert centers_path.is_file() and centers_path.stat().st_size > 1000


def test_order_clusters_preserves_partition_and_profiles() -> None:
    """Kiểm tra sắp xếp lại nhãn cụm giữ nguyên ARI=1.0 và tính đúng quy mô hồ sơ."""
    df_raw = pd.DataFrame(
        {
            "approve_1st": [0.1, 0.1, 0.9, 0.9, 0.5, 0.5],
            "approve_2nd": [0.0, 0.0, 0.9, 0.9, 0.5, 0.5],
            "noeval_1st": [0.0] * 6,
            "noeval_2nd": [0.0] * 6,
            "grade_1st": [0.0, 0.0, 14.0, 14.0, 11.0, 11.0],
            "grade_2nd": [0.0, 0.0, 14.0, 14.0, 11.0, 11.0],
            "grade_delta": [0.0] * 6,
        }
    )
    raw_labels = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    centers = np.array(
        [
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.9, 0.9, 0.0, 0.0, 0.8, 0.8, 0.5],
            [0.5, 0.5, 0.0, 0.0, 0.6, 0.6, 0.5],
        ],
        dtype=np.float64,
    )

    ord_labels, ord_centers, mapping = order_clusters_deterministically(
        raw_labels, centers, df_raw
    )
    assert adjusted_rand_score(raw_labels, ord_labels) == pytest.approx(1.0)
    # Cụm 1 (cao nhất) -> 0, cụm 2 (trung bình) -> 1, cụm 0 (thấp nhất) -> 2
    assert mapping == {1: 0, 2: 1, 0: 2}
    assert np.allclose(ord_centers[0], centers[1])

    profiles = build_cluster_profiles_table(ord_labels, ord_centers, df_raw)
    assert profiles["size"].tolist() == [2, 2, 2]
    assert profiles.loc[0, "grade_2nd_mean"] == pytest.approx(14.0)
    assert profiles.loc[2, "grade_zero_1st_pct"] == pytest.approx(100.0)
