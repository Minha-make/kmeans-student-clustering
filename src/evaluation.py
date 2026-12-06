"""Các hàm đánh giá chất lượng phân cụm, chọn số cụm K và kiểm tra độ ổn định thuần NumPy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.config import RANDOM_STATE
from src.kmeans import KMeansScratch


def _validate_X(X: np.ndarray) -> np.ndarray:
    """Kiểm tra và chuyển ma trận đặc trưng ``X`` sang mảng ``float64`` 2 chiều hữu hạn."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"X phải là mảng 2 chiều, nhận ndim={arr.ndim}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"X không được rỗng, nhận shape={arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("X chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _validate_labels(
    labels: np.ndarray,
    n_samples: int,
    require_multi_cluster: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm tra mảng nhãn cụm 1 chiều và trả về nhãn duy nhất, chỉ số ánh xạ và cỡ cụm."""
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"labels phải là mảng 1 chiều, nhận ndim={arr.ndim}.")
    if arr.shape[0] != n_samples:
        raise ValueError(
            f"Độ dài labels ({arr.shape[0]}) không khớp số mẫu của X ({n_samples})."
        )
    unique_labels, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    n_clusters = len(unique_labels)
    if require_multi_cluster and not (2 <= n_clusters <= n_samples - 1):
        raise ValueError(
            f"Số cụm hợp lệ phải nằm trong [2, n_samples - 1] = [2, {n_samples - 1}], "
            f"nhận {n_clusters}."
        )
    return unique_labels, inverse, counts


def _sum_comb2_int(values: np.ndarray) -> int:
    """Tính tổng tổ hợp chập 2 chính xác bằng số nguyên Python để tránh tràn số."""
    total = 0
    for val in values.ravel():
        v = int(val)
        if v > 1:
            total += v * (v - 1) // 2
    return total


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Tính chỉ số Adjusted Rand Index (ARI) giữa hai phân hoạch bằng bảng ngẫu nhiên trên NumPy.

    Đầu vào:
        labels_true: Mảng nhãn tham chiếu kích thước ``(n_samples,)``.
        labels_pred: Mảng nhãn dự đoán kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị ARI trong ``[-1.0, 1.0]`` (``1.0`` khi hai phân hoạch trùng khớp hoàn toàn,
        xấp xỉ ``0.0`` khi tương đương gán nhãn ngẫu nhiên).
    """
    y_true = np.asarray(labels_true)
    y_pred = np.asarray(labels_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("labels_true và labels_pred đều phải là mảng 1 chiều.")
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"Độ dài nhãn không khớp: labels_true={y_true.shape[0]}, labels_pred={y_pred.shape[0]}."
        )

    n_samples = y_true.shape[0]
    if n_samples == 0:
        return 1.0

    _, inv_true = np.unique(y_true, return_inverse=True)
    _, inv_pred = np.unique(y_pred, return_inverse=True)
    n_classes = int(inv_true.max()) + 1
    n_clusters = int(inv_pred.max()) + 1

    if (n_classes == 1 and n_clusters == 1) or (n_classes == n_samples and n_clusters == n_samples):
        return 1.0

    contingency = np.bincount(
        inv_true * n_clusters + inv_pred,
        minlength=n_classes * n_clusters,
    ).reshape(n_classes, n_clusters)

    row_sums = contingency.sum(axis=1)
    col_sums = contingency.sum(axis=0)

    sum_comb_r = _sum_comb2_int(row_sums)
    sum_comb_c = _sum_comb2_int(col_sums)
    sum_comb = _sum_comb2_int(contingency)
    total_pairs = n_samples * (n_samples - 1) // 2

    # Nhân cả tử và mẫu với 2 * C(n, 2) để tính hoàn toàn chính xác trên số nguyên
    prod_comb = sum_comb_r * sum_comb_c
    numerator = 2 * total_pairs * sum_comb - 2 * prod_comb
    denominator = total_pairs * (sum_comb_r + sum_comb_c) - 2 * prod_comb

    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return float(numerator / denominator)


def elbow(
    X: np.ndarray,
    k_values: Sequence[int],
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
    init: str = "kmeans++",
) -> dict[int, float]:
    """Tính giá trị hàm mục tiêu J (WCSS) ứng với từng số cụm K để phân tích Elbow.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        k_values: Danh sách các giá trị K cần khảo sát.
        n_init: Số lần khởi tạo lại cho mỗi K.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed ngẫu nhiên phục vụ tái lập.
        init: Phương pháp khởi tạo (``'kmeans++'`` hoặc ``'random'``).

    Đầu ra:
        Từ điển ánh xạ từng giá trị ``k`` tới giá trị J nhỏ nhất tương ứng.
    """
    arr = _validate_X(X)
    if len(k_values) == 0:
        raise ValueError("k_values không được rỗng.")

    inertias: dict[int, float] = {}
    for k in k_values:
        k_int = int(k)
        if k_int < 1 or k_int > arr.shape[0]:
            raise ValueError(
                f"Mỗi giá trị K phải nằm trong [1, {arr.shape[0]}], nhận {k_int}."
            )
        model = KMeansScratch(
            n_clusters=k_int,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(arr)
        assert model.inertia_ is not None
        inertias[k_int] = float(model.inertia_)
    return inertias


def silhouette(X: np.ndarray, labels: np.ndarray, batch_size: int = 512) -> float:
    """Tính hệ số Silhouette trung bình của kết quả phân cụm bằng NumPy theo lô (batch).

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.
        batch_size: Kích thước lô điểm khi tính ma trận khoảng cách Euclid nhằm tiết kiệm RAM.

    Đầu ra:
        Giá trị Silhouette trung bình nằm trong đoạn ``[-1.0, 1.0]``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size phải >= 1, nhận {batch_size}.")

    arr = _validate_X(X)
    n_samples = arr.shape[0]
    unique_labels, inverse, counts = _validate_labels(labels, n_samples, require_multi_cluster=True)
    n_clusters = len(unique_labels)

    # Dịch tâm tọa độ về gốc giúp tránh triệt tiêu số học khi tọa độ X có độ lớn lớn
    x_centered = arr - np.mean(arr, axis=0, keepdims=True)

    # Sắp xếp mẫu theo cụm để mỗi cụm nằm trên một lát cắt liên tiếp trong bộ nhớ
    order = np.argsort(inverse, kind="mergesort")
    x_sorted = x_centered[order]
    inv_sorted = inverse[order]

    offsets = np.zeros(n_clusters + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    norms_sq = np.einsum("ij,ij->i", x_sorted, x_sorted)

    sil_samples = np.empty(n_samples, dtype=np.float64)
    counts_float = counts.astype(np.float64)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        b_len = end - start
        x_batch = x_sorted[start:end]

        dists_sq = norms_sq[start:end, None] + norms_sq[None, :] - 2.0 * (x_batch @ x_sorted.T)
        np.maximum(dists_sq, 0.0, out=dists_sq)
        batch_rows = np.arange(b_len)
        dists_sq[batch_rows, start + batch_rows] = 0.0
        dists = np.sqrt(dists_sq)

        cluster_sums = np.empty((b_len, n_clusters), dtype=np.float64)
        for c_idx in range(n_clusters):
            cluster_sums[:, c_idx] = np.sum(
                dists[:, offsets[c_idx] : offsets[c_idx + 1]],
                axis=1,
            )

        own_clusters = inv_sorted[start:end]
        own_counts = counts[own_clusters]

        # Khoảng cách nội cụm trung bình a(i); với cụm đơn lẻ đặt a(i) = 0 và s(i) = 0
        own_sums = cluster_sums[batch_rows, own_clusters]
        safe_denom_a = np.where(own_counts > 1, own_counts - 1, 1).astype(np.float64)
        a_vals = np.where(own_counts > 1, own_sums / safe_denom_a, 0.0)

        # Khoảng cách trung bình tới cụm lân cận gần nhất b(i)
        mean_dists = cluster_sums / counts_float[None, :]
        mean_dists[batch_rows, own_clusters] = np.inf
        b_vals = np.min(mean_dists, axis=1)

        max_ab = np.maximum(a_vals, b_vals)
        safe_max = np.where(max_ab > 0.0, max_ab, 1.0)
        s_batch = np.where(
            (own_counts == 1) | (max_ab == 0.0),
            0.0,
            (b_vals - a_vals) / safe_max,
        )
        sil_samples[start:end] = s_batch

    return float(np.mean(sil_samples))


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính chỉ số Davies-Bouldin (DBI) bằng NumPy.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị Davies-Bouldin (>= 0, giá trị nhỏ hơn biểu thị phân cụm tách biệt hơn).
    """
    arr = _validate_X(X)
    n_samples, n_features = arr.shape
    unique_labels, inverse, _ = _validate_labels(labels, n_samples, require_multi_cluster=True)
    n_clusters = len(unique_labels)

    centroids = np.empty((n_clusters, n_features), dtype=np.float64)
    intra_dists = np.empty(n_clusters, dtype=np.float64)

    for c_idx in range(n_clusters):
        cluster_points = arr[inverse == c_idx]
        centroid = np.mean(cluster_points, axis=0)
        centroids[c_idx] = centroid
        intra_dists[c_idx] = float(np.mean(np.linalg.norm(cluster_points - centroid, axis=1)))

    diff = centroids[:, None, :] - centroids[None, :, :]
    centroid_dists = np.linalg.norm(diff, axis=2)

    if np.allclose(centroid_dists, 0.0) or np.allclose(intra_dists, 0.0):
        return 0.0

    numerator = intra_dists[:, None] + intra_dists[None, :]
    ratios = np.full((n_clusters, n_clusters), np.inf, dtype=np.float64)
    non_zero_dist = centroid_dists > 0.0
    ratios[non_zero_dist] = numerator[non_zero_dist] / centroid_dists[non_zero_dist]
    ratios[(centroid_dists == 0.0) & (numerator == 0.0)] = 0.0
    np.fill_diagonal(ratios, -np.inf)

    return float(np.mean(np.max(ratios, axis=1)))


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính chỉ số Calinski-Harabasz (CH) bằng NumPy.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị Calinski-Harabasz (>= 0, giá trị lớn hơn biểu thị phân cụm tốt hơn).
    """
    arr = _validate_X(X)
    n_samples = arr.shape[0]
    unique_labels, inverse, _ = _validate_labels(labels, n_samples, require_multi_cluster=True)
    n_clusters = len(unique_labels)

    overall_mean = np.mean(arr, axis=0)
    between_disp = 0.0
    within_disp = 0.0

    for c_idx in range(n_clusters):
        cluster_points = arr[inverse == c_idx]
        centroid = np.mean(cluster_points, axis=0)
        diff_between = centroid - overall_mean
        between_disp += cluster_points.shape[0] * float(np.dot(diff_between, diff_between))
        diff_within = cluster_points - centroid
        within_disp += float(np.sum(diff_within * diff_within))

    if within_disp == 0.0:
        return 1.0

    return float((between_disp / (n_clusters - 1)) / (within_disp / (n_samples - n_clusters)))


def stability_ari(
    X: np.ndarray,
    n_clusters: int,
    n_runs: int = 10,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
    init: str = "kmeans++",
) -> dict[str, float]:
    """Đánh giá độ ổn định phân cụm qua nhiều lần chạy với các seed khác nhau bằng ARI.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        n_clusters: Số cụm K cần đánh giá độ ổn định.
        n_runs: Số lần chạy độc lập (>= 2) để so sánh từng cặp phân hoạch.
        n_init: Số lần khởi tạo trong mỗi lần chạy K-means.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed gốc để sinh các seed tái lập cho từng lần chạy.
        init: Phương pháp khởi tạo (``'kmeans++'`` hoặc ``'random'``).

    Đầu ra:
        Từ điển thống kê ARI giữa mọi cặp lần chạy: ``mean_ari``, ``std_ari``,
        ``min_ari``, ``max_ari``, ``n_pairs``.
    """
    arr = _validate_X(X)
    if n_runs < 2:
        raise ValueError(f"n_runs phải >= 2 để so sánh cặp phân hoạch, nhận {n_runs}.")
    if n_clusters < 1 or n_clusters > arr.shape[0]:
        raise ValueError(f"n_clusters phải nằm trong [1, {arr.shape[0]}], nhận {n_clusters}.")

    master_rng = np.random.default_rng(random_state)
    labels_list: list[np.ndarray] = []
    for _ in range(n_runs):
        run_seed = int(master_rng.integers(0, 2**31 - 1))
        model = KMeansScratch(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=run_seed,
        ).fit(arr)
        assert model.labels_ is not None
        labels_list.append(model.labels_)

    pair_aris: list[float] = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            pair_aris.append(adjusted_rand_index(labels_list[i], labels_list[j]))

    ari_arr = np.asarray(pair_aris, dtype=np.float64)
    return {
        "mean_ari": float(np.mean(ari_arr)),
        "std_ari": float(np.std(ari_arr, ddof=0)),
        "min_ari": float(np.min(ari_arr)),
        "max_ari": float(np.max(ari_arr)),
        "n_pairs": float(len(pair_aris)),
    }


def subsample_stability_ari(
    X: np.ndarray,
    n_clusters: int,
    n_subsamples: int = 20,
    subsample_frac: float = 0.8,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
    init: str = "kmeans++",
    reference_labels: np.ndarray | None = None,
) -> dict[str, float]:
    """Đánh giá độ ổn định phân cụm bằng subsampling không hoàn lại (mặc định 80%/20%).

    Mỗi lượt chọn ngẫu nhiên không hoàn lại ``subsample_frac`` mẫu để huấn luyện
    ``KMeansScratch``, gán phần mẫu còn lại về tâm gần nhất bằng ``predict()``, rồi
    so ARI giữa phân hoạch ghép trên toàn bộ tập dữ liệu với phân hoạch chuẩn toàn tập.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        n_clusters: Số cụm K cần đánh giá.
        n_subsamples: Số lần lấy mẫu con lặp lại (>= 1).
        subsample_frac: Tỷ lệ mẫu huấn luyện nằm trong ``(0, 1)`` (mặc định ``0.8``).
        n_init: Số lần khởi tạo cho mỗi lượt huấn luyện K-means.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed gốc phục vụ tái lập.
        init: Phương pháp khởi tạo (``'kmeans++'`` hoặc ``'random'``).
        reference_labels: Nhãn phân hoạch toàn tập có sẵn (nếu ``None`` sẽ tự huấn luyện).

    Đầu ra:
        Từ điển thống kê ARI trên toàn tập (``mean_ari``, ``std_ari``, ``min_ari``, ``max_ari``)
        và riêng phần mẫu kiểm tra 20% (``heldout_mean_ari``, ``heldout_std_ari``).
    """
    arr = _validate_X(X)
    n_samples = arr.shape[0]
    if n_subsamples < 1:
        raise ValueError(f"n_subsamples phải >= 1, nhận {n_subsamples}.")
    if not (0.0 < subsample_frac < 1.0):
        raise ValueError(f"subsample_frac phải nằm trong (0, 1), nhận {subsample_frac}.")

    n_train = int(round(subsample_frac * n_samples))
    if n_train < n_clusters or n_train >= n_samples:
        raise ValueError(
            f"Số mẫu huấn luyện ({n_train}) phải nằm trong [{n_clusters}, {n_samples - 1}]."
        )

    master_rng = np.random.default_rng(random_state)
    if reference_labels is None:
        ref_model = KMeansScratch(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(arr)
        assert ref_model.labels_ is not None
        ref_labels = ref_model.labels_
    else:
        ref_labels = np.asarray(reference_labels)
        if ref_labels.ndim != 1 or ref_labels.shape[0] != n_samples:
            raise ValueError("reference_labels phải là mảng 1 chiều cùng số mẫu với X.")

    full_aris: list[float] = []
    heldout_aris: list[float] = []

    for _ in range(n_subsamples):
        train_idx = master_rng.choice(n_samples, size=n_train, replace=False)
        train_mask = np.zeros(n_samples, dtype=bool)
        train_mask[train_idx] = True
        test_idx = np.flatnonzero(~train_mask)

        sub_seed = int(master_rng.integers(0, 2**31 - 1))
        sub_model = KMeansScratch(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=sub_seed,
        ).fit(arr[train_idx])
        assert sub_model.labels_ is not None

        pred_test = sub_model.predict(arr[test_idx])
        combined_labels = np.empty(n_samples, dtype=np.int64)
        combined_labels[train_idx] = sub_model.labels_
        combined_labels[test_idx] = pred_test

        full_aris.append(adjusted_rand_index(ref_labels, combined_labels))
        heldout_aris.append(adjusted_rand_index(ref_labels[test_idx], pred_test))

    full_arr = np.asarray(full_aris, dtype=np.float64)
    heldout_arr = np.asarray(heldout_aris, dtype=np.float64)
    return {
        "mean_ari": float(np.mean(full_arr)),
        "std_ari": float(np.std(full_arr, ddof=0)),
        "min_ari": float(np.min(full_arr)),
        "max_ari": float(np.max(full_arr)),
        "heldout_mean_ari": float(np.mean(heldout_arr)),
        "heldout_std_ari": float(np.std(heldout_arr, ddof=0)),
        "n_subsamples": float(n_subsamples),
    }
