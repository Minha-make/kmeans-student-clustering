"""Kiểm thử đơn vị cho bản tự cài đặt K-means bằng NumPy và đối chiếu scikit-learn."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.metrics import adjusted_rand_score

from src.config import RANDOM_STATE
from src.kmeans import KMeansScratch


def _make_blobs_numpy(
    n_per_cluster: int = 40,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Tạo dữ liệu tổng hợp gồm 3 cụm tách biệt bằng NumPy để kiểm thử."""
    rng = np.random.default_rng(seed)
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [6.0, 6.0, 0.0],
            [-6.0, 5.0, 6.0],
        ],
        dtype=np.float64,
    )
    parts = [center + rng.normal(0.0, 0.7, size=(n_per_cluster, 3)) for center in centers]
    X = np.vstack(parts)
    y_true = np.repeat(np.arange(len(centers)), n_per_cluster)
    return X, y_true


def test_kmeans_inertia_monotonic_and_convergence() -> None:
    """Kiểm tra hàm mục tiêu J được lưu sau mỗi vòng lặp và không tăng (<= 1e-9)."""
    X, _ = _make_blobs_numpy(n_per_cluster=35, seed=RANDOM_STATE)
    model = KMeansScratch(
        n_clusters=3,
        init="random",
        n_init=1,
        max_iter=100,
        tol=1e-9,
        random_state=RANDOM_STATE,
    ).fit(X)

    assert len(model.inertia_history_) >= 1
    assert model.n_iter_ >= 1
    assert model.cluster_centers_ is not None
    assert model.labels_ is not None
    assert model.inertia_ is not None

    for prev_j, curr_j in zip(model.inertia_history_[:-1], model.inertia_history_[1:]):
        assert curr_j <= prev_j + 1e-9

    assert model.inertia_ == pytest.approx(model.inertia_history_[-1], abs=1e-9)
    assert np.array_equal(model.predict(X), model.labels_)


def test_kmeans_empty_cluster_handling() -> None:
    """Kiểm tra xử lý cụm rỗng khi tâm khởi tạo ban đầu nằm xa toàn bộ điểm dữ liệu."""
    X = np.array(
        [
            [0.0, 0.0],
            [0.2, -0.1],
            [5.0, 5.0],
            [5.1, 4.9],
            [10.0, 0.0],
            [10.2, 0.1],
        ],
        dtype=np.float64,
    )
    # Hai tâm cuối cố tình đặt quá xa nên bị rỗng ngay ở vòng gán đầu tiên
    bad_init = np.array(
        [
            [0.1, 0.0],
            [1000.0, 1000.0],
            [2000.0, 2000.0],
        ],
        dtype=np.float64,
    )
    model = KMeansScratch(
        n_clusters=3,
        init=bad_init,
        n_init=1,
        max_iter=50,
        tol=1e-9,
        random_state=RANDOM_STATE,
    ).fit(X)

    assert model.cluster_centers_ is not None
    assert model.labels_ is not None
    assert model.inertia_ is not None
    assert np.isfinite(model.cluster_centers_).all()
    assert np.isfinite(model.inertia_)
    assert len(np.unique(model.labels_)) == 3
    for prev_j, curr_j in zip(model.inertia_history_[:-1], model.inertia_history_[1:]):
        assert curr_j <= prev_j + 1e-9


def test_kmeanspp_initialization_and_d2_probability() -> None:
    """Kiểm tra khởi tạo K-means++ ưu tiên xác suất tỉ lệ D(x)^2 trên dữ liệu nhỏ."""
    # Ba điểm: sau khi cố định 1 tâm ở [0,0], điểm [10,0] (D^2=100) phải được chọn nhiều hơn [1,0] (D^2=1)
    X_small = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    model_small = KMeansScratch(n_clusters=2, init="kmeans++", random_state=RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)
    picked_far = 0
    n_trials = 200
    for _ in range(n_trials):
        centers = model_small._init_kmeanspp(X_small, rng)
        assert centers.shape == (2, 2)
        if np.any(np.all(centers == np.array([10.0, 0.0]), axis=1)):
            picked_far += 1
    assert picked_far > 120

    # Trên 3 cụm tách biệt, K-means++ chọn được 3 tâm nằm gần 3 cụm khác nhau
    X_blobs, _ = _make_blobs_numpy(n_per_cluster=30, seed=RANDOM_STATE)
    model_blobs = KMeansScratch(n_clusters=3, init="kmeans++", random_state=RANDOM_STATE)
    init_centers = model_blobs._init_kmeanspp(X_blobs, np.random.default_rng(RANDOM_STATE))
    assert init_centers.shape == (3, 3)
    pairwise_sq = np.sum((init_centers[:, None, :] - init_centers[None, :, :]) ** 2, axis=2)
    off_diag = pairwise_sq[~np.eye(3, dtype=bool)]
    assert np.all(off_diag > 10.0)


def test_kmeans_reproducibility_and_n_init() -> None:
    """Kiểm tra tái lập theo random_state và n_init giữ lần chạy có J nhỏ nhất."""
    X, _ = _make_blobs_numpy(n_per_cluster=30, seed=RANDOM_STATE)
    m1 = KMeansScratch(
        n_clusters=3, init="kmeans++", n_init=10, random_state=RANDOM_STATE
    ).fit(X)
    m2 = KMeansScratch(
        n_clusters=3, init="kmeans++", n_init=10, random_state=RANDOM_STATE
    ).fit(X)

    assert np.array_equal(m1.labels_, m2.labels_)
    assert np.allclose(m1.cluster_centers_, m2.cluster_centers_)
    assert m1.inertia_ == pytest.approx(m2.inertia_, abs=1e-12)
    assert m1.inertia_history_ == pytest.approx(m2.inertia_history_, abs=1e-12)

    # Kiểm tra n_init > 1 có J không lớn hơn từng lần chạy đơn lẻ
    rng = np.random.default_rng(RANDOM_STATE)
    single_inertias = []
    for _ in range(10):
        seed_i = int(rng.integers(0, 2**31 - 1))
        single = KMeansScratch(
            n_clusters=3, init="random", n_init=1, random_state=seed_i
        ).fit(X)
        assert single.inertia_ is not None
        single_inertias.append(single.inertia_)

    multi = KMeansScratch(n_clusters=3, init="random", n_init=10, random_state=RANDOM_STATE).fit(X)
    assert multi.inertia_ == pytest.approx(min(single_inertias), abs=1e-9)


def test_kmeans_matches_sklearn_same_init_and_multi_init() -> None:
    """Đối chiếu với sklearn.cluster.KMeans khi dùng cùng tâm khởi tạo và nhiều lần khởi tạo."""
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.normal(0.0, 1.0, size=(180, 5))
    # Dịch các nhóm để tạo cấu trúc cụm rõ và ít điểm nằm đúng ranh giới
    X[:60] += np.array([2.5, -1.5, 0.5, 0.0, 1.0])
    X[60:120] += np.array([-2.0, 2.0, -1.0, 1.5, -0.5])
    X[120:] += np.array([0.0, -2.5, 2.5, -2.0, 0.0])

    init_centers = X[[0, 60, 120]].copy()

    scratch_same = KMeansScratch(
        n_clusters=3,
        init=init_centers,
        n_init=1,
        max_iter=1000,
        tol=1e-12,
        random_state=RANDOM_STATE,
    ).fit(X)
    sk_same = SklearnKMeans(
        n_clusters=3,
        init=init_centers,
        n_init=1,
        algorithm="lloyd",
        max_iter=1000,
        tol=1e-12,
        random_state=RANDOM_STATE,
    ).fit(X)

    assert scratch_same.labels_ is not None
    assert scratch_same.inertia_ is not None
    ari_same = adjusted_rand_score(scratch_same.labels_, sk_same.labels_)
    rel_diff_j = abs(scratch_same.inertia_ - sk_same.inertia_) / max(sk_same.inertia_, 1e-12)
    assert ari_same >= 0.999
    assert rel_diff_j < 1e-6

    # Đối chiếu nhiều lần khởi tạo ngẫu nhiên: so J nhỏ nhất
    scratch_multi = KMeansScratch(
        n_clusters=3,
        init="kmeans++",
        n_init=10,
        max_iter=1000,
        tol=1e-12,
        random_state=RANDOM_STATE,
    ).fit(X)
    sk_multi = SklearnKMeans(
        n_clusters=3,
        init="k-means++",
        n_init=10,
        algorithm="lloyd",
        max_iter=1000,
        tol=1e-12,
        random_state=RANDOM_STATE,
    ).fit(X)
    assert scratch_multi.inertia_ is not None
    rel_diff_multi = abs(scratch_multi.inertia_ - sk_multi.inertia_) / max(sk_multi.inertia_, 1e-12)
    assert rel_diff_multi < 1e-6


def test_kmeans_validation_errors() -> None:
    """Kiểm tra xử lý ngoại lệ đầu vào và gọi predict trước khi fit."""
    model = KMeansScratch(n_clusters=3)
    with pytest.raises(ValueError, match="chưa được fit"):
        model.predict(np.ones((4, 2)))

    with pytest.raises(ValueError, match="n_clusters"):
        KMeansScratch(n_clusters=0)
    with pytest.raises(ValueError, match="init="):
        KMeansScratch(init="invalid")

    X = np.ones((2, 3))
    with pytest.raises(ValueError, match="vượt quá số mẫu"):
        KMeansScratch(n_clusters=4).fit(X)

    X_nan = np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]])
    with pytest.raises(ValueError, match="NaN"):
        KMeansScratch(n_clusters=2).fit(X_nan)
