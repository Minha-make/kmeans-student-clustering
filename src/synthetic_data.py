"""Sinh bộ dữ liệu mô phỏng có kiểm soát và kiểm chứng khôi phục số cụm K* thuần NumPy."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import numpy as np

from src.config import RANDOM_STATE
from src.evaluation import (
    adjusted_rand_index,
    calinski_harabasz,
    davies_bouldin,
    silhouette,
)
from src.kmeans import KMeansScratch


def generate_synthetic_clusters(
    n_samples_per_cluster: int = 150,
    n_clusters: int = 4,
    n_features: int = 7,
    cluster_std: float = 0.65,
    min_center_dist: float = 6.0,
    center_bound: float = 6.0,
    random_state: int | None = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sinh dữ liệu Gaussian đẳng hướng có nhãn gốc ``y_true`` để kiểm chứng K-means và chọn K.

    Khi ``n_clusters <= n_features``, các tâm cụm thật được đặt cách đều nhau từng đôi một
    (khoảng cách đúng bằng ``min_center_dist``) rồi xoay bằng ma trận trực giao ngẫu nhiên
    trong :math:`\\mathbb{R}^d` nhằm tránh hình thành siêu cụm ngẫu nhiên.

    Đầu vào:
        n_samples_per_cluster: Số điểm mỗi cụm (>= 2).
        n_clusters: Số cụm thật K* (>= 2).
        n_features: Số chiều đặc trưng (>= 1, mặc định 7 giống ma trận X của UCI #697).
        cluster_std: Độ lệch chuẩn nhiễu Gaussian quanh tâm cụm (> 0).
        min_center_dist: Khoảng cách Euclid giữa các tâm cụm thật (> 0).
        center_bound: Biên hộp sinh tâm dùng cho trường hợp ``n_clusters > n_features``.
        random_state: Seed ngẫu nhiên phục vụ tái lập.

    Đầu ra:
        Bộ ba ``(X, y_true, true_centers)`` gồm ma trận đặc trưng ``float64``,
        nhãn cụm gốc đã trộn thứ tự và ma trận tâm cụm thật.
    """
    if n_samples_per_cluster < 2:
        raise ValueError(f"n_samples_per_cluster phải >= 2, nhận {n_samples_per_cluster}.")
    if n_clusters < 2:
        raise ValueError(f"n_clusters phải >= 2, nhận {n_clusters}.")
    if n_features < 1:
        raise ValueError(f"n_features phải >= 1, nhận {n_features}.")
    if cluster_std <= 0.0:
        raise ValueError(f"cluster_std phải > 0, nhận {cluster_std}.")
    if min_center_dist <= 0.0:
        raise ValueError(f"min_center_dist phải > 0, nhận {min_center_dist}.")
    if center_bound <= 0.0:
        raise ValueError(f"center_bound phải > 0, nhận {center_bound}.")

    rng = np.random.default_rng(random_state)

    if n_clusters <= n_features:
        # Đặt tâm cụm cách đều từng đôi một bằng d = min_center_dist rồi xoay trực giao ngẫu nhiên
        radius = min_center_dist / np.sqrt(2.0)
        base_centers = np.zeros((n_clusters, n_features), dtype=np.float64)
        for idx in range(n_clusters):
            base_centers[idx, idx] = radius
        base_centers -= np.mean(base_centers, axis=0, keepdims=True)
        q_mat, _ = np.linalg.qr(rng.normal(size=(n_features, n_features)))
        true_centers = (base_centers @ q_mat).astype(np.float64)
    else:
        centers_list: list[np.ndarray] = []
        bound = float(center_bound)
        for _ in range(n_clusters):
            placed = False
            for _ in range(1000):
                candidate = rng.uniform(-bound, bound, size=n_features)
                if not centers_list:
                    centers_list.append(candidate)
                    placed = True
                    break
                dists = [float(np.linalg.norm(candidate - existing)) for existing in centers_list]
                if min(dists) >= min_center_dist:
                    centers_list.append(candidate)
                    placed = True
                    break
            if not placed:
                bound *= 1.5
                centers_list.append(rng.uniform(-bound, bound, size=n_features))
        true_centers = np.vstack(centers_list).astype(np.float64)
    blocks = [
        center + rng.normal(0.0, cluster_std, size=(n_samples_per_cluster, n_features))
        for center in true_centers
    ]
    X = np.vstack(blocks).astype(np.float64)
    y_true = np.repeat(np.arange(n_clusters, dtype=np.int64), n_samples_per_cluster)

    perm = rng.permutation(X.shape[0])
    return X[perm], y_true[perm], true_centers


def evaluate_synthetic_recovery(
    X: np.ndarray,
    y_true: np.ndarray,
    k_values: Sequence[int] = range(2, 9),
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
    init: str = "kmeans++",
) -> dict[str, object]:
    """Chạy K-means trên dải ``k_values`` và kiểm tra khả năng khôi phục đúng số cụm K*.

    Đầu vào:
        X: Ma trận dữ liệu mô phỏng kích thước ``(n_samples, n_features)``.
        y_true: Mảng nhãn cụm thật kích thước ``(n_samples,)``.
        k_values: Dải giá trị K cần khảo sát (mặc định ``2..8``).
        n_init: Số lần khởi tạo lại cho mỗi K.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed ngẫu nhiên phục vụ tái lập.
        init: Phương pháp khởi tạo (``'kmeans++'`` hoặc ``'random'``).

    Đầu ra:
        Từ điển tổng hợp gồm ``true_k``, ``metrics_by_k``, ``best_k_silhouette``,
        ``best_k_dbi``, ``best_k_ch`` và ``ari_at_true_k``.
    """
    true_k = int(len(np.unique(y_true)))
    metrics_by_k: dict[int, dict[str, float]] = {}

    for k in k_values:
        k_int = int(k)
        model = KMeansScratch(
            n_clusters=k_int,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        ).fit(X)
        assert model.labels_ is not None
        assert model.inertia_ is not None

        metrics_by_k[k_int] = {
            "inertia": float(model.inertia_),
            "silhouette": silhouette(X, model.labels_),
            "davies_bouldin": davies_bouldin(X, model.labels_),
            "calinski_harabasz": calinski_harabasz(X, model.labels_),
            "ari_vs_true": adjusted_rand_index(y_true, model.labels_),
        }

    if not metrics_by_k:
        raise ValueError("k_values không được rỗng.")

    best_k_silhouette = max(metrics_by_k, key=lambda k_val: metrics_by_k[k_val]["silhouette"])
    best_k_dbi = min(metrics_by_k, key=lambda k_val: metrics_by_k[k_val]["davies_bouldin"])
    best_k_ch = max(metrics_by_k, key=lambda k_val: metrics_by_k[k_val]["calinski_harabasz"])
    ari_at_true_k = (
        metrics_by_k[true_k]["ari_vs_true"] if true_k in metrics_by_k else float("nan")
    )

    return {
        "true_k": true_k,
        "metrics_by_k": metrics_by_k,
        "best_k_silhouette": best_k_silhouette,
        "best_k_dbi": best_k_dbi,
        "best_k_ch": best_k_ch,
        "ari_at_true_k": ari_at_true_k,
    }


def main() -> int:
    """Chạy kiểm chứng bộ dữ liệu mô phỏng có kiểm soát từ dòng lệnh."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    X, y_true, _ = generate_synthetic_clusters(
        n_samples_per_cluster=150,
        n_clusters=4,
        n_features=7,
        cluster_std=0.65,
        min_center_dist=6.0,
        random_state=RANDOM_STATE,
    )
    summary = evaluate_synthetic_recovery(
        X,
        y_true,
        k_values=range(2, 9),
        n_init=10,
        random_state=RANDOM_STATE,
    )
    metrics_by_k = summary["metrics_by_k"]
    assert isinstance(metrics_by_k, dict)

    print(
        f"Kiem chung du lieu mo phong (n={X.shape[0]}, d={X.shape[1]}, "
        f"K*={summary['true_k']}, RANDOM_STATE={RANDOM_STATE})"
    )
    print(
        f"{'K':>3} | {'J (WCSS)':>12} | {'Silhouette':>10} | "
        f"{'DBI':>10} | {'CH':>12} | {'ARI vs y_true':>13}"
    )
    print("-" * 74)
    for k_val, row in metrics_by_k.items():
        print(
            f"{k_val:>3d} | {row['inertia']:>12.2f} | {row['silhouette']:>10.4f} | "
            f"{row['davies_bouldin']:>10.4f} | {row['calinski_harabasz']:>12.2f} | "
            f"{row['ari_vs_true']:>13.6f}"
        )
    print("-" * 74)
    print(
        f"K chon theo chi so: Silhouette={summary['best_k_silhouette']}, "
        f"DBI={summary['best_k_dbi']}, CH={summary['best_k_ch']} "
        f"(K*={summary['true_k']}, ARI@K*={summary['ari_at_true_k']:.6f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
