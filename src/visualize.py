"""Các hàm vẽ biểu đồ phân tích và trực quan hóa kết quả phân cụm thuần NumPy và matplotlib."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Bảng màu Okabe-Ito thân thiện với người mù màu, thống nhất với src/run_eda.py
OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "black": "#000000",
}

CLUSTER_PALETTE: tuple[str, ...] = (
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["bluish_green"],
    OKABE_ITO["orange"],
    OKABE_ITO["reddish_purple"],
    OKABE_ITO["sky_blue"],
    OKABE_ITO["yellow"],
    OKABE_ITO["black"],
)

CLUSTER_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")


def configure_matplotlib_style() -> None:
    """Thiết lập cấu hình chung của matplotlib đảm bảo cỡ chữ >= 11 và tiếng Việt rõ nét."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save_or_close(fig: plt.Figure, output_path: Path | None) -> None:
    """Lưu hình ra tệp PNG 300 dpi nếu có ``output_path`` và giải phóng figure."""
    try:
        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_elbow(
    k_values: Sequence[int],
    inertias: Sequence[float],
    output_path: Path | None = None,
    title: str = "Đường cong Elbow trên UCI #697 (z-score)",
) -> None:
    """Vẽ biểu đồ đường cong Elbow thể hiện hàm mục tiêu J theo số cụm K.

    Đầu vào:
        k_values: Danh sách các giá trị số cụm K đã khảo sát.
        inertias: Danh sách giá trị hàm mục tiêu J tương ứng với từng K.
        output_path: Đường dẫn file ảnh đầu ra; nếu ``None`` thì chỉ đóng figure sau khi dựng.
        title: Tiêu đề hiển thị phía trên biểu đồ.

    Đầu ra:
        Không trả về giá trị (lưu ảnh PNG 300 dpi nếu có ``output_path``).
    """
    k_arr = np.asarray(list(k_values), dtype=np.int64)
    j_arr = np.asarray(list(inertias), dtype=np.float64)
    if k_arr.ndim != 1 or k_arr.size == 0 or k_arr.shape != j_arr.shape:
        raise ValueError("k_values và inertias phải là dãy 1 chiều khác rỗng cùng độ dài.")
    if not np.isfinite(j_arr).all():
        raise ValueError("inertias chứa giá trị không hữu hạn (NaN/inf).")

    configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    ax.plot(
        k_arr,
        j_arr,
        color=OKABE_ITO["blue"],
        marker="o",
        linewidth=2.0,
        markersize=6.5,
        label="Tổng bình phương trong cụm J",
    )
    ax.set_xticks(k_arr)
    ax.set_xlabel("Số cụm K")
    ax.set_ylabel("Hàm mục tiêu J (WCSS)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    _save_or_close(fig, output_path)


def plot_k_selection_metrics(
    k_values: Sequence[int],
    silhouettes: Sequence[float],
    dbis: Sequence[float],
    chs: Sequence[float],
    output_path: Path | None = None,
    title: str = "Các chỉ số đánh giá chọn số cụm K = 2..10 (z-score)",
) -> None:
    """Vẽ lưới 1x3 các chỉ số nội Silhouette, Davies-Bouldin và Calinski-Harabasz theo K.

    Đầu vào:
        k_values: Danh sách số cụm K đã khảo sát.
        silhouettes: Giá trị Silhouette trung bình ứng với từng K (lớn hơn tốt hơn).
        dbis: Giá trị Davies-Bouldin ứng với từng K (nhỏ hơn tốt hơn).
        chs: Giá trị Calinski-Harabasz ứng với từng K (lớn hơn tốt hơn).
        output_path: Đường dẫn file ảnh PNG đầu ra (tùy chọn).
        title: Tiêu đề chung của lưới 3 biểu đồ.

    Đầu ra:
        Không trả về giá trị (lưu ảnh PNG 300 dpi nếu có ``output_path``).
    """
    k_arr = np.asarray(list(k_values), dtype=np.int64)
    sil_arr = np.asarray(list(silhouettes), dtype=np.float64)
    dbi_arr = np.asarray(list(dbis), dtype=np.float64)
    ch_arr = np.asarray(list(chs), dtype=np.float64)

    if k_arr.ndim != 1 or k_arr.size == 0:
        raise ValueError("k_values phải là dãy 1 chiều khác rỗng.")
    for name, arr in (("silhouettes", sil_arr), ("dbis", dbi_arr), ("chs", ch_arr)):
        if arr.shape != k_arr.shape:
            raise ValueError(f"Độ dài {name} ({arr.shape}) không khớp k_values ({k_arr.shape}).")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} chứa giá trị không hữu hạn (NaN/inf).")

    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), dpi=300)

    specs = (
        (
            axes[0],
            sil_arr,
            "Silhouette trung bình",
            "Silhouette (lớn hơn là tốt)",
            OKABE_ITO["blue"],
            "o",
            int(np.argmax(sil_arr)),
        ),
        (
            axes[1],
            dbi_arr,
            "Davies-Bouldin (DBI)",
            "DBI (nhỏ hơn là tốt)",
            OKABE_ITO["vermilion"],
            "s",
            int(np.argmin(dbi_arr)),
        ),
        (
            axes[2],
            ch_arr,
            "Calinski-Harabasz (CH)",
            "CH (lớn hơn là tốt)",
            OKABE_ITO["bluish_green"],
            "^",
            int(np.argmax(ch_arr)),
        ),
    )

    for ax, values, ylabel, panel_title, color, marker, best_idx in specs:
        best_k = int(k_arr[best_idx])
        best_val = float(values[best_idx])
        ax.plot(k_arr, values, color=color, marker=marker, linewidth=2.0, markersize=6.0)
        ax.axvline(best_k, color=OKABE_ITO["black"], linestyle="--", linewidth=1.2, alpha=0.75)
        ax.scatter(
            [best_k],
            [best_val],
            color=OKABE_ITO["orange"],
            edgecolor=OKABE_ITO["black"],
            s=85,
            zorder=5,
            label=f"Tốt nhất: K={best_k} ({best_val:.3f})",
        )
        ax.set_xticks(k_arr)
        ax.set_xlabel("Số cụm K")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="best", frameon=True)

    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    _save_or_close(fig, output_path)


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
