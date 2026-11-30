"""Khung các hàm vẽ biểu đồ phân tích và trực quan hóa kết quả phân cụm."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


def plot_elbow(
    k_values: Sequence[int],
    inertias: Sequence[float],
    output_path: Path | None = None,
) -> None:
    """Vẽ biểu đồ đường cong Elbow thể hiện hàm mục tiêu J theo số cụm K.

    Đầu vào:
        k_values: Danh sách các giá trị số cụm K đã khảo sát.
        inertias: Danh sách giá trị hàm mục tiêu J tương ứng với từng K.
        output_path: Đường dẫn file ảnh đầu ra; nếu ``None`` thì chỉ hiển thị hoặc trả về figure.

    Đầu ra:
        Không trả về giá trị (hoặc lưu hình ảnh tới ``output_path`` khi cài đặt hoàn chỉnh).

    TODO:
        Vẽ đường cong J theo K bằng matplotlib, định dạng nhãn trục, tiêu đề và lưu file nếu có ``output_path``.
    """
    raise NotImplementedError("TODO: Cài đặt hàm vẽ đường cong Elbow.")


def plot_pca_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray | None = None,
    output_path: Path | None = None,
) -> None:
    """Chiếu dữ liệu lên 2 thành phần chính (PCA 2D) và vẽ phân bố các cụm.

    Đầu vào:
        X: Ma trận đặc trưng đã chuẩn hóa kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.
        centers: Mảng tâm cụm kích thước ``(n_clusters, n_features)`` (tùy chọn).
        output_path: Đường dẫn file ảnh đầu ra nếu cần lưu.

    Đầu ra:
        Không trả về giá trị (lưu biểu đồ phân tán PCA 2D tới ``output_path``).

    TODO:
        Tính 2 thành phần chính bằng phân rã SVD/eigen trên NumPy, vẽ các điểm theo cụm
        và đánh dấu tâm cụm (nếu có).
    """
    raise NotImplementedError("TODO: Cài đặt hàm vẽ biểu đồ PCA 2D.")


def plot_cluster_centers(
    centers: np.ndarray,
    feature_names: Sequence[str],
    output_path: Path | None = None,
) -> None:
    """Vẽ biểu đồ so sánh giá trị tâm cụm trên từng đặc trưng để diễn giải cụm.

    Đầu vào:
        centers: Ma trận tâm cụm kích thước ``(n_clusters, n_features)``.
        feature_names: Danh sách tên các đặc trưng tương ứng theo cột.
        output_path: Đường dẫn file ảnh đầu ra nếu cần lưu.

    Đầu ra:
        Không trả về giá trị (lưu biểu đồ tâm cụm tới ``output_path``).

    TODO:
        Vẽ heatmap hoặc parallel/grouped bar chart thể hiện hồ sơ từng cụm theo ``feature_names``.
    """
    raise NotImplementedError("TODO: Cài đặt hàm vẽ biểu đồ tâm cụm.")
