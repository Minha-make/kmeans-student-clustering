"""Khung các hàm đánh giá chất lượng phân cụm và chọn số cụm K bằng NumPy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.config import RANDOM_STATE


def elbow(
    X: np.ndarray,
    k_values: Sequence[int],
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
) -> dict[int, float]:
    """Tính giá trị hàm mục tiêu J (WCSS) ứng với từng số cụm K để phân tích Elbow.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        k_values: Danh sách các giá trị K cần khảo sát.
        n_init: Số lần khởi tạo lại cho mỗi K.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed ngẫu nhiên phục vụ tái lập.

    Đầu ra:
        Từ điển ánh xạ từng giá trị ``k`` tới giá trị J nhỏ nhất tương ứng.

    TODO:
        Huấn luyện ``KMeansScratch`` cho từng K trong ``k_values`` và thu thập ``inertia_``.
    """
    raise NotImplementedError("TODO: Cài đặt hàm tính đường cong Elbow.")


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính hệ số Silhouette trung bình của kết quả phân cụm bằng NumPy.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị Silhouette trung bình nằm trong đoạn ``[-1.0, 1.0]``.

    TODO:
        Tính khoảng cách trong cụm trung bình ``a(i)`` và khoảng cách cụm lân cận gần nhất
        ``b(i)`` cho từng điểm bằng NumPy, không dùng scikit-learn.
    """
    raise NotImplementedError("TODO: Cài đặt chỉ số Silhouette bằng NumPy.")


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính chỉ số Davies-Bouldin (DBI) bằng NumPy.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị Davies-Bouldin (>= 0, giá trị nhỏ hơn biểu thị phân cụm tách biệt hơn).

    TODO:
        Tính độ phân tán nội cụm ``S_i`` và khoảng cách giữa tâm cụm ``M_ij`` bằng NumPy.
    """
    raise NotImplementedError("TODO: Cài đặt chỉ số Davies-Bouldin bằng NumPy.")


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Tính chỉ số Calinski-Harabasz (CH) bằng NumPy.

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.

    Đầu ra:
        Giá trị Calinski-Harabasz (>= 0, giá trị lớn hơn biểu thị phân cụm tốt hơn).

    TODO:
        Tính tỷ số phân tán giữa các cụm và trong cụm chuẩn hóa theo bậc tự do bằng NumPy.
    """
    raise NotImplementedError("TODO: Cài đặt chỉ số Calinski-Harabasz bằng NumPy.")


def stability_ari(
    X: np.ndarray,
    n_clusters: int,
    n_runs: int = 10,
    n_init: int = 10,
    max_iter: int = 300,
    random_state: int | None = RANDOM_STATE,
) -> dict[str, float]:
    """Đánh giá độ ổn định phân cụm qua nhiều lần chạy bằng Adjusted Rand Index (ARI).

    Đầu vào:
        X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.
        n_clusters: Số cụm K cần đánh giá độ ổn định.
        n_runs: Số lần chạy độc lập để so sánh từng cặp phân hoạch.
        n_init: Số lần khởi tạo trong mỗi lần chạy K-means.
        max_iter: Số vòng lặp tối đa của K-means.
        random_state: Seed gốc để sinh các seed cho từng lần chạy.

    Đầu ra:
        Từ điển thống kê ARI giữa các cặp lần chạy (ví dụ ``mean_ari``, ``std_ari``, ``min_ari``).

    TODO:
        Tự cài công thức ARI bằng bảng ngẫu nhiên (contingency table) trên NumPy và tính
        thống kê qua mọi cặp lần chạy.
    """
    raise NotImplementedError("TODO: Cài đặt đánh giá độ ổn định ARI bằng NumPy.")
