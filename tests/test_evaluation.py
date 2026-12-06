"""Kiểm thử đơn vị cho các chỉ số đánh giá phân cụm thuần NumPy và dữ liệu mô phỏng."""

from __future__ import annotations

import time

import numpy as np
import pytest
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import RANDOM_STATE
from src.evaluation import (
    adjusted_rand_index,
    calinski_harabasz,
    davies_bouldin,
    elbow,
    silhouette,
    stability_ari,
    subsample_stability_ari,
)
from src.kmeans import KMeansScratch
from src.synthetic_data import evaluate_synthetic_recovery, generate_synthetic_clusters


def test_silhouette_matches_sklearn() -> None:
    """Đối chiếu Silhouette thuần NumPy với sklearn.metrics.silhouette_score (< 1e-8)."""
    X, y_true, _ = generate_synthetic_clusters(
        n_samples_per_cluster=45,
        n_clusters=4,
        n_features=7,
        cluster_std=1.1,
        random_state=RANDOM_STATE,
    )
    model = KMeansScratch(n_clusters=4, n_init=5, random_state=RANDOM_STATE).fit(X)
    assert model.labels_ is not None

    for labels in (y_true, model.labels_):
        val_scratch = silhouette(X, labels, batch_size=37)
        val_sklearn = float(silhouette_score(X, labels))
        assert abs(val_scratch - val_sklearn) < 1e-8

    # Kiểm tra cụm đơn lẻ (singleton) khớp sklearn và bất biến khi dịch tọa độ lớn (+1e5)
    labels_singleton = y_true.copy()
    labels_singleton[0] = 99
    val_singleton = silhouette(X, labels_singleton, batch_size=50)
    val_sk_singleton = float(silhouette_score(X, labels_singleton))
    assert abs(val_singleton - val_sk_singleton) < 1e-8

    val_shift = silhouette(X + 1e5, labels_singleton, batch_size=50)
    assert abs(val_shift - val_singleton) < 1e-10


def test_davies_bouldin_matches_sklearn() -> None:
    """Đối chiếu Davies-Bouldin thuần NumPy với sklearn.metrics.davies_bouldin_score (< 1e-8)."""
    X, y_true, _ = generate_synthetic_clusters(
        n_samples_per_cluster=40,
        n_clusters=5,
        n_features=6,
        cluster_std=1.2,
        random_state=RANDOM_STATE,
    )
    model = KMeansScratch(n_clusters=5, n_init=5, random_state=RANDOM_STATE).fit(X)
    assert model.labels_ is not None

    for labels in (y_true, model.labels_):
        val_scratch = davies_bouldin(X, labels)
        val_sklearn = float(davies_bouldin_score(X, labels))
        assert abs(val_scratch - val_sklearn) < 1e-8


def test_calinski_harabasz_matches_sklearn() -> None:
    """Đối chiếu Calinski-Harabasz thuần NumPy với sklearn.metrics.calinski_harabasz_score (< 1e-8)."""
    X, y_true, _ = generate_synthetic_clusters(
        n_samples_per_cluster=40,
        n_clusters=4,
        n_features=7,
        cluster_std=1.0,
        random_state=RANDOM_STATE,
    )
    model = KMeansScratch(n_clusters=4, n_init=5, random_state=RANDOM_STATE).fit(X)
    assert model.labels_ is not None

    for labels in (y_true, model.labels_):
        val_scratch = calinski_harabasz(X, labels)
        val_sklearn = float(calinski_harabasz_score(X, labels))
        assert abs(val_scratch - val_sklearn) < 1e-8


def test_adjusted_rand_index_matches_sklearn() -> None:
    """Đối chiếu ARI thuần NumPy với sklearn.metrics.adjusted_rand_score (< 1e-10)."""
    rng = np.random.default_rng(RANDOM_STATE)
    cases = [
        (np.array([0, 0, 1, 1, 2, 2]), np.array([2, 2, 0, 0, 1, 1])),
        (np.array([0, 0, 0, 0]), np.array([5, 5, 5, 5])),
        (np.array([0, 1, 2, 3]), np.array([10, 20, 30, 40])),
        (np.array([0, 0, 0, 0]), np.array([0, 1, 2, 3])),
        (rng.integers(0, 4, size=300), rng.integers(0, 5, size=300)),
        (rng.integers(0, 6, size=500), rng.integers(0, 6, size=500)),
    ]
    for y_true, y_pred in cases:
        val_scratch = adjusted_rand_index(y_true, y_pred)
        val_sklearn = float(adjusted_rand_score(y_true, y_pred))
        assert abs(val_scratch - val_sklearn) < 1e-10


def test_elbow_decreasing_and_reproducible() -> None:
    """Kiểm tra đường cong Elbow giảm theo K và tái lập theo random_state."""
    X, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=40,
        n_clusters=4,
        n_features=5,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    k_values = [1, 2, 3, 4, 5, 6]
    e1 = elbow(X, k_values, n_init=5, random_state=RANDOM_STATE)
    e2 = elbow(X, k_values, n_init=5, random_state=RANDOM_STATE)

    assert list(e1.keys()) == k_values
    for k in k_values:
        assert e1[k] == pytest.approx(e2[k], abs=1e-9)
    for k_prev, k_next in zip(k_values[:-1], k_values[1:]):
        assert e1[k_next] <= e1[k_prev] + 1e-6


def test_stability_ari_and_subsample_stability() -> None:
    """Kiểm tra độ ổn định nhiều seed và subsampling 80%/20% trên dữ liệu tách cụm rõ."""
    X, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=50,
        n_clusters=4,
        n_features=7,
        cluster_std=0.65,
        random_state=RANDOM_STATE,
    )
    seed_stats_1 = stability_ari(X, n_clusters=4, n_runs=6, n_init=5, random_state=RANDOM_STATE)
    seed_stats_2 = stability_ari(X, n_clusters=4, n_runs=6, n_init=5, random_state=RANDOM_STATE)
    assert seed_stats_1["mean_ari"] >= 0.95
    assert seed_stats_1["min_ari"] >= 0.95
    assert seed_stats_1["n_pairs"] == pytest.approx(15.0)
    assert seed_stats_1["mean_ari"] == pytest.approx(seed_stats_2["mean_ari"], abs=1e-12)

    sub_stats = subsample_stability_ari(
        X,
        n_clusters=4,
        n_subsamples=8,
        subsample_frac=0.8,
        n_init=5,
        random_state=RANDOM_STATE,
    )
    assert sub_stats["mean_ari"] >= 0.95
    assert sub_stats["heldout_mean_ari"] >= 0.95
    assert sub_stats["std_ari"] >= 0.0
    assert sub_stats["n_subsamples"] == pytest.approx(8.0)


def test_synthetic_data_recovers_true_k_and_high_ari() -> None:
    """Trên dữ liệu mô phỏng biết trước K*=4, các chỉ số nội chọn đúng K* và ARI >= 0.95."""
    X, y_true, true_centers = generate_synthetic_clusters(
        n_samples_per_cluster=150,
        n_clusters=4,
        n_features=7,
        cluster_std=0.65,
        min_center_dist=6.0,
        random_state=RANDOM_STATE,
    )
    assert X.shape == (600, 7)
    assert y_true.shape == (600,)
    assert true_centers.shape == (4, 7)

    summary = evaluate_synthetic_recovery(
        X,
        y_true,
        k_values=range(2, 9),
        n_init=10,
        random_state=RANDOM_STATE,
    )
    assert summary["true_k"] == 4
    assert summary["best_k_silhouette"] == 4
    assert summary["best_k_dbi"] == 4
    assert summary["best_k_ch"] == 4
    assert float(summary["ari_at_true_k"]) >= 0.95


def test_evaluation_validation_and_large_n_runtime() -> None:
    """Kiểm tra ngoại lệ đầu vào và hiệu năng Silhouette theo lô trên cỡ dữ liệu ~4.244 dòng."""
    X_small = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="Số cụm hợp lệ"):
        silhouette(X_small, np.array([0, 0, 0]))
    with pytest.raises(ValueError, match="Số cụm hợp lệ"):
        davies_bouldin(X_small, np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="Độ dài labels"):
        calinski_harabasz(X_small, np.array([0, 1]))
    with pytest.raises(ValueError, match="NaN"):
        silhouette(np.array([[0.0, np.nan], [1.0, 1.0], [2.0, 2.0]]), np.array([0, 0, 1]))
    with pytest.raises(ValueError, match="n_runs"):
        stability_ari(X_small, n_clusters=2, n_runs=1)
    with pytest.raises(ValueError, match="subsample_frac"):
        subsample_stability_ari(X_small, n_clusters=2, subsample_frac=1.0)

    # Kiểm tra hiệu năng Silhouette trên đúng cỡ UCI #697 sau lọc (4.244 x 7) phải < 5 giây
    rng = np.random.default_rng(RANDOM_STATE)
    X_large = rng.normal(0.0, 1.0, size=(4244, 7))
    labels_large = rng.integers(0, 5, size=4244)
    t0 = time.perf_counter()
    sil_val = silhouette(X_large, labels_large, batch_size=512)
    elapsed = time.perf_counter() - t0

    assert -1.0 <= sil_val <= 1.0
    assert elapsed < 5.0
