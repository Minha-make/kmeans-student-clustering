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


def compute_pca_2d(
    X: np.ndarray,
    centers: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Tính PCA 2 chiều bằng phân rã SVD trên NumPy và tỷ lệ phương sai giải thích.

    Đầu vào:
        X: Ma trận đặc trưng đã chuẩn hóa kích thước ``(n_samples, n_features)`` (``n_features >= 2``).
        centers: Ma trận tâm cụm tùy chọn kích thước ``(n_clusters, n_features)``.

    Đầu ra:
        Bộ ba ``(X_pca, centers_pca, explained_variance_ratio)`` gồm tọa độ chiếu 2D của ``X``,
        tọa độ chiếu 2D của ``centers`` (hoặc ``None``) và vector tỷ lệ phương sai toàn bộ các trục.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(
            f"X phải là mảng 2 chiều với >= 2 mẫu và >= 2 đặc trưng, nhận shape={arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("X chứa giá trị NaN hoặc vô cực (inf).")

    mean_vec = np.mean(arr, axis=0, keepdims=True)
    X_centered = arr - mean_vec

    _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
    # Quy ước dấu xác định (khớp svd_flip của scikit-learn) để tọa độ không bị đảo dấu ngẫu nhiên
    max_abs_cols = np.argmax(np.abs(vt), axis=1)
    signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_cols])
    signs[signs == 0.0] = 1.0
    vt_flipped = vt * signs[:, None]

    components_2d = vt_flipped[:2].T
    X_pca = X_centered @ components_2d

    centers_pca: np.ndarray | None = None
    if centers is not None:
        c_arr = np.asarray(centers, dtype=np.float64)
        if c_arr.ndim != 2 or c_arr.shape[1] != arr.shape[1]:
            raise ValueError(
                f"centers phải có shape=(K, {arr.shape[1]}), nhận {c_arr.shape}."
            )
        if not np.isfinite(c_arr).all():
            raise ValueError("centers chứa giá trị NaN hoặc vô cực (inf).")
        centers_pca = (c_arr - mean_vec) @ components_2d

    variances = (singular_values ** 2) / (arr.shape[0] - 1)
    total_var = float(np.sum(variances))
    if total_var > 0.0:
        explained_ratio = variances / total_var
    else:
        explained_ratio = np.zeros_like(variances)

    return X_pca, centers_pca, explained_ratio


def plot_pca_2d(
    X: np.ndarray,
    labels: np.ndarray,
    centers: np.ndarray | None = None,
    output_path: Path | None = None,
    cluster_labels: Sequence[str] | None = None,
    title: str = "Phân bố các cụm trong không gian PCA 2D",
) -> np.ndarray:
    """Chiếu dữ liệu lên 2 thành phần chính (PCA 2D) bằng NumPy SVD và vẽ phân bố cụm.

    Đầu vào:
        X: Ma trận đặc trưng đã chuẩn hóa kích thước ``(n_samples, n_features)``.
        labels: Mảng nhãn cụm kích thước ``(n_samples,)``.
        centers: Mảng tâm cụm kích thước ``(n_clusters, n_features)`` (tùy chọn).
        output_path: Đường dẫn file ảnh PNG đầu ra (tùy chọn).
        cluster_labels: Nhãn chú giải cho từng cụm (tùy chọn).
        title: Tiêu đề cơ sở của biểu đồ.

    Đầu ra:
        Mảng ``explained_variance_ratio`` toàn bộ các thành phần chính.
    """
    lbl_arr = np.asarray(labels)
    if lbl_arr.ndim != 1 or lbl_arr.shape[0] != X.shape[0]:
        raise ValueError("labels phải là mảng 1 chiều cùng số mẫu với X.")

    X_pca, centers_pca, explained_ratio = compute_pca_2d(X, centers=centers)
    var_pc1 = float(explained_ratio[0] * 100.0)
    var_pc2 = float(explained_ratio[1] * 100.0)
    var_2d = var_pc1 + var_pc2

    unique_ids = np.unique(lbl_arr)
    configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=300)

    for idx, cid in enumerate(unique_ids):
        mask = lbl_arr == cid
        count = int(np.sum(mask))
        pct = count / X.shape[0] * 100.0
        color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
        marker = CLUSTER_MARKERS[idx % len(CLUSTER_MARKERS)]
        label_name = (
            cluster_labels[idx]
            if cluster_labels is not None and idx < len(cluster_labels)
            else f"Cụm {int(cid)}"
        )
        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=18,
            alpha=0.55,
            color=color,
            marker=marker,
            edgecolors="none",
            label=f"{label_name} (n={count}, {pct:.1f}%)",
        )

    if centers_pca is not None:
        for idx in range(centers_pca.shape[0]):
            color = CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)]
            cx = float(centers_pca[idx, 0])
            cy = float(centers_pca[idx, 1])
            ax.scatter(
                [cx],
                [cy],
                s=230,
                color=color,
                marker="*",
                edgecolors=OKABE_ITO["black"],
                linewidths=1.1,
                zorder=6,
            )
            ax.annotate(
                f"C{idx}",
                (cx, cy),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=10.5,
                fontweight="bold",
                color=OKABE_ITO["black"],
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "alpha": 0.82, "edgecolor": "none"},
                zorder=7,
            )

    ax.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.axvline(0.0, color="#999999", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlabel(f"Thành phần chính 1 - PC1 ({var_pc1:.1f}% phương sai)")
    ax.set_ylabel(f"Thành phần chính 2 - PC2 ({var_pc2:.1f}% phương sai)")
    ax.set_title(f"{title} (tổng {var_2d:.1f}% phương sai)")
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="best", frameon=True, markerscale=1.35)
    fig.tight_layout()
    _save_or_close(fig, output_path)
    return explained_ratio


def plot_cluster_centers(
    centers: np.ndarray,
    feature_names: Sequence[str],
    output_path: Path | None = None,
    raw_annotations: np.ndarray | None = None,
    cluster_labels: Sequence[str] | None = None,
    title: str = "Hồ sơ tâm cụm theo 7 đặc trưng (thang min-max và thang gốc)",
) -> None:
    """Vẽ heatmap so sánh giá trị tâm cụm trên từng đặc trưng để diễn giải cụm.

    Đầu vào:
        centers: Ma trận tâm cụm đã chuẩn hóa kích thước ``(n_clusters, n_features)``.
        feature_names: Danh sách tên các đặc trưng tương ứng theo cột.
        output_path: Đường dẫn file ảnh PNG đầu ra (tùy chọn).
        raw_annotations: Ma trận giá trị trung bình ở thang gốc cùng shape để hiển thị kèm trong ô.
        cluster_labels: Danh sách tên hàng theo cụm (tùy chọn).
        title: Tiêu đề biểu đồ.

    Đầu ra:
        Không trả về giá trị (lưu biểu đồ heatmap tới ``output_path``).
    """
    c_arr = np.asarray(centers, dtype=np.float64)
    feat_list = list(feature_names)
    if c_arr.ndim != 2 or c_arr.shape[0] == 0 or c_arr.shape[1] != len(feat_list):
        raise ValueError(
            f"Kích thước centers {c_arr.shape} không khớp độ dài feature_names ({len(feat_list)})."
        )
    if not np.isfinite(c_arr).all():
        raise ValueError("centers chứa giá trị NaN hoặc vô cực (inf).")

    raw_arr: np.ndarray | None = None
    if raw_annotations is not None:
        raw_arr = np.asarray(raw_annotations, dtype=np.float64)
        if raw_arr.shape != c_arr.shape:
            raise ValueError(
                f"raw_annotations shape {raw_arr.shape} không khớp centers {c_arr.shape}."
            )

    n_clusters, n_features = c_arr.shape
    row_names = (
        list(cluster_labels)
        if cluster_labels is not None and len(cluster_labels) == n_clusters
        else [f"Cụm {idx}" for idx in range(n_clusters)]
    )

    configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(9.0, 4.5), dpi=300)
    vmin = float(min(0.0, np.min(c_arr)))
    vmax = float(max(1.0, np.max(c_arr)))
    im = ax.imshow(c_arr, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Giá trị tâm cụm (thang min-max)", fontsize=10.5)

    ax.set_xticks(np.arange(n_features))
    ax.set_xticklabels(feat_list, rotation=20, ha="right")
    ax.set_yticks(np.arange(n_clusters))
    ax.set_yticklabels(row_names)
    ax.set_title(title, pad=12)

    # Vẽ khung phân cách nhẹ giữa các ô và ẩn spine ngoài
    ax.set_xticks(np.arange(-0.5, n_features, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_clusters, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    mid_val = 0.58 * (vmin + vmax)
    for row_idx in range(n_clusters):
        for col_idx in range(n_features):
            val = float(c_arr[row_idx, col_idx])
            txt_color = "white" if val >= mid_val else OKABE_ITO["black"]
            if raw_arr is not None:
                raw_val = float(raw_arr[row_idx, col_idx])
                cell_text = f"{val:.2f}\n({raw_val:.2f})"
            else:
                cell_text = f"{val:.2f}"
            ax.text(
                col_idx,
                row_idx,
                cell_text,
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.8,
                fontweight="normal",
            )

    fig.tight_layout()
    _save_or_close(fig, output_path)
