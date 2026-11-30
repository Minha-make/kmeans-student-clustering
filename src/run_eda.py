"""Pipeline phân tích khám phá dữ liệu (EDA) cho tập dữ liệu UCI #697.

Chạy từ thư mục ``code/`` bằng lệnh:
    python -m src.run_eda
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, DOCS_DIR, FIGURES_DIR, RANDOM_STATE
from src.data_loader import load_uci697
from src.features import (
    FEATURE_COLS_MAIN,
    MinMaxScaler,
    ZScoreScaler,
    build_features,
    select_X,
)

# Bảng màu Okabe-Ito thân thiện với người mù màu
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

TARGET_ORDER: tuple[str, ...] = ("Graduate", "Enrolled", "Dropout")
TARGET_LABELS_VI: dict[str, str] = {
    "Graduate": "Tốt nghiệp (Graduate)",
    "Enrolled": "Đang học (Enrolled)",
    "Dropout": "Bỏ học (Dropout)",
}
TARGET_COLORS: dict[str, str] = {
    "Graduate": OKABE_ITO["blue"],
    "Enrolled": OKABE_ITO["orange"],
    "Dropout": OKABE_ITO["vermilion"],
}

FEATURE_LABELS_VI: dict[str, str] = {
    "approve_1st": "Tỷ lệ đạt kỳ 1 (tỷ lệ)",
    "approve_2nd": "Tỷ lệ đạt kỳ 2 (tỷ lệ)",
    "noeval_1st": "Tỷ lệ không đánh giá kỳ 1 (tỷ lệ)",
    "noeval_2nd": "Tỷ lệ không đánh giá kỳ 2 (tỷ lệ)",
    "grade_1st": "Điểm TB kỳ 1 (điểm)",
    "grade_2nd": "Điểm TB kỳ 2 (điểm)",
    "grade_delta": "Biến động điểm kỳ 2 - kỳ 1 (điểm)",
}

FEATURE_SHORT_LABELS: dict[str, str] = {
    "approve_1st": "approve_1st",
    "approve_2nd": "approve_2nd",
    "noeval_1st": "noeval_1st",
    "noeval_2nd": "noeval_2nd",
    "grade_1st": "grade_1st",
    "grade_2nd": "grade_2nd",
    "grade_delta": "grade_delta",
}

_SEM1_ENROLLED = "Curricular units 1st sem (enrolled)"
_SEM1_EVAL = "Curricular units 1st sem (evaluations)"
_SEM1_APPROVED = "Curricular units 1st sem (approved)"
_SEM2_ENROLLED = "Curricular units 2nd sem (enrolled)"
_SEM2_EVAL = "Curricular units 2nd sem (evaluations)"
_SEM2_APPROVED = "Curricular units 2nd sem (approved)"


def _configure_matplotlib_style() -> None:
    """Thiết lập cấu hình chung của matplotlib đảm bảo cỡ chữ >= 11 và tiếng Việt rõ nét."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def compute_describe_with_iqr(df: pd.DataFrame, cols: Sequence[str]) -> pd.DataFrame:
    """Tính thống kê mô tả và đếm số ngoại lai ngoài khoảng 1.5 x IQR cho từng đặc trưng.

    Lưu ý: Chỉ đếm số lượng ngoại lai, tuyệt đối không loại bỏ dòng nào.
    """
    n_rows = len(df)
    rows: list[dict[str, Any]] = []
    for col in cols:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        median = float(series.quantile(0.50))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (series < lower_bound) | (series > upper_bound)
        outlier_count = int(outlier_mask.sum())
        rows.append(
            {
                "feature": col,
                "count": int(series.count()),
                "mean": float(series.mean()),
                "std": float(series.std(ddof=1)),
                "min": float(series.min()),
                "25%": q1,
                "50%": median,
                "75%": q3,
                "max": float(series.max()),
                "iqr": iqr,
                "iqr_lower": lower_bound,
                "iqr_upper": upper_bound,
                "iqr_outlier_count": outlier_count,
                "iqr_outlier_pct": (100.0 * outlier_count / n_rows) if n_rows else 0.0,
            }
        )
    return pd.DataFrame(rows)


def check_ratio_anomalies(features_df: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra giá trị > 1 ở ``approve_*`` và sự xuất hiện ``NaN``/``inf`` ở các tỷ lệ."""
    cols = ["approve_1st", "approve_2nd", "noeval_1st", "noeval_2nd"]
    rows: list[dict[str, Any]] = []
    for col in cols:
        values = features_df[col].to_numpy(dtype=np.float64)
        gt_one = int(np.sum(values > 1.0)) if col.startswith("approve_") else 0
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        rows.append(
            {
                "feature": col,
                "count_gt_1": gt_one if col.startswith("approve_") else None,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )
    return pd.DataFrame(rows)


def analyze_zero_grades(
    raw_filtered_df: pd.DataFrame,
    features_df: pd.DataFrame,
) -> dict[str, Any]:
    """Phân tích nhóm quan sát có điểm trung bình bằng 0 (phục vụ quyết định D003)."""
    n_total = len(features_df)
    g1_zero = features_df["grade_zero_1st"].to_numpy(dtype=bool)
    g2_zero = features_df["grade_zero_2nd"].to_numpy(dtype=bool)
    any_zero = g1_zero | g2_zero
    both_zero = g1_zero & g2_zero

    eval_1_zero = raw_filtered_df[_SEM1_EVAL].to_numpy(dtype=np.float64) == 0
    appr_1_zero = raw_filtered_df[_SEM1_APPROVED].to_numpy(dtype=np.float64) == 0
    eval_2_zero = raw_filtered_df[_SEM2_EVAL].to_numpy(dtype=np.float64) == 0
    appr_2_zero = raw_filtered_df[_SEM2_APPROVED].to_numpy(dtype=np.float64) == 0

    targets = features_df["Target"].astype(str)

    def _target_dist(mask: np.ndarray) -> dict[str, int]:
        sub = targets.iloc[mask]
        counts = sub.value_counts().to_dict()
        return {name: int(counts.get(name, 0)) for name in TARGET_ORDER}

    mean_eval_nan_mask = features_df["grade_mean_eval"].isna().to_numpy(dtype=bool)

    return {
        "n_total": int(n_total),
        "sem1": {
            "grade_zero_count": int(g1_zero.sum()),
            "grade_zero_pct": 100.0 * float(g1_zero.sum()) / n_total if n_total else 0.0,
            "with_eval_zero": int((g1_zero & eval_1_zero).sum()),
            "with_approved_zero": int((g1_zero & appr_1_zero).sum()),
            "target_dist": _target_dist(g1_zero),
        },
        "sem2": {
            "grade_zero_count": int(g2_zero.sum()),
            "grade_zero_pct": 100.0 * float(g2_zero.sum()) / n_total if n_total else 0.0,
            "with_eval_zero": int((g2_zero & eval_2_zero).sum()),
            "with_approved_zero": int((g2_zero & appr_2_zero).sum()),
            "target_dist": _target_dist(g2_zero),
        },
        "any_sem": {
            "grade_zero_count": int(any_zero.sum()),
            "grade_zero_pct": 100.0 * float(any_zero.sum()) / n_total if n_total else 0.0,
            "target_dist": _target_dist(any_zero),
        },
        "both_sem": {
            "grade_zero_count": int(both_zero.sum()),
            "grade_zero_pct": 100.0 * float(both_zero.sum()) / n_total if n_total else 0.0,
            "target_dist": _target_dist(both_zero),
        },
        "grade_mean_eval_nan_count": int(mean_eval_nan_mask.sum()),
        "grade_mean_eval_nan_pct": (
            100.0 * float(mean_eval_nan_mask.sum()) / n_total if n_total else 0.0
        ),
        "grade_mean_eval_nan_target_dist": _target_dist(mean_eval_nan_mask),
    }


def find_high_corr_pairs(
    corr_df: pd.DataFrame,
    threshold: float = 0.8,
) -> pd.DataFrame:
    """Liệt kê các cặp đặc trưng khác nhau có hệ số tương quan ``|r| > threshold``."""
    cols = list(corr_df.columns)
    rows: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_df.iloc[i, j])
            if abs(val) > threshold:
                rows.append(
                    {
                        "feature_1": cols[i],
                        "feature_2": cols[j],
                        "correlation": val,
                        "abs_correlation": abs(val),
                    }
                )
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values("abs_correlation", ascending=False).reset_index(drop=True)
    return result


def compute_eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Tính hệ số eta bình phương ``SS_between / SS_total`` thuần NumPy.

    Đầu vào:
        values: Mảng 1 chiều giá trị số thực của một đặc trưng.
        groups: Mảng 1 chiều mã nhóm (ví dụ mã ngành ``Course``) cùng độ dài với ``values``.

    Đầu ra:
        Giá trị ``eta^2`` trong ``[0.0, 1.0]`` đo tỷ lệ phương sai được giải thích bởi ``groups``.
    """
    y = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    if y.ndim != 1 or g.ndim != 1 or y.shape[0] != g.shape[0]:
        raise ValueError("values và groups phải là mảng 1 chiều cùng độ dài.")
    if y.shape[0] == 0:
        return 0.0

    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))
    if ss_total == 0.0:
        return 0.0

    _, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
    group_sums = np.bincount(inverse, weights=y)
    group_means = group_sums / counts
    ss_between = float(np.sum(counts * (group_means - grand_mean) ** 2))
    return float(np.clip(ss_between / ss_total, 0.0, 1.0))


def analyze_courses(features_df: pd.DataFrame, feature_cols: Sequence[str]) -> dict[str, Any]:
    """Phân tích top 10 ngành, hệ số eta bình phương của ``Course`` và top 5 ngành (D004)."""
    n_total = len(features_df)
    course_counts = features_df["Course"].value_counts()
    top10_df = pd.DataFrame(
        {
            "Course": course_counts.head(10).index.astype(int),
            "count": course_counts.head(10).to_numpy(dtype=int),
            "pct": 100.0 * course_counts.head(10).to_numpy(dtype=float) / n_total,
        }
    )

    courses_arr = features_df["Course"].to_numpy()
    eta_rows: list[dict[str, Any]] = []
    for col in feature_cols:
        eta2 = compute_eta_squared(features_df[col].to_numpy(dtype=np.float64), courses_arr)
        eta_rows.append({"feature": col, "eta_squared": eta2, "pct_variance": 100.0 * eta2})
    eta_df = pd.DataFrame(eta_rows).sort_values("eta_squared", ascending=False).reset_index(
        drop=True
    )

    top5_codes = list(top10_df["Course"].head(5))
    top5_sub = features_df[features_df["Course"].isin(top5_codes)]
    top5_stats = (
        top5_sub.groupby("Course", as_index=False)
        .agg(
            count=("Course", "size"),
            mean_grade_1st=("grade_1st", "mean"),
            mean_approve_1st=("approve_1st", "mean"),
        )
    )
    top5_stats["pct"] = 100.0 * top5_stats["count"] / n_total
    top5_stats = top5_stats.sort_values("count", ascending=False).reset_index(drop=True)

    return {
        "n_unique_courses": int(features_df["Course"].nunique()),
        "top10_df": top10_df,
        "eta_df": eta_df,
        "top5_stats_df": top5_stats,
    }


def analyze_targets(features_df: pd.DataFrame, feature_cols: Sequence[str]) -> dict[str, Any]:
    """Thống kê phân bố ``Target`` sau lọc và trung bình từng đặc trưng theo ``Target``."""
    n_total = len(features_df)
    counts = features_df["Target"].value_counts()
    dist_rows: list[dict[str, Any]] = []
    for label in TARGET_ORDER:
        cnt = int(counts.get(label, 0))
        dist_rows.append(
            {
                "Target": label,
                "count": cnt,
                "pct": (100.0 * cnt / n_total) if n_total else 0.0,
            }
        )
    dist_df = pd.DataFrame(dist_rows)

    means_df = (
        features_df.groupby("Target")[list(feature_cols)]
        .mean()
        .reindex(list(TARGET_ORDER))
        .reset_index()
    )
    return {"dist_df": dist_df, "means_df": means_df}


def plot_hist_features(
    features_df: pd.DataFrame,
    cols: Sequence[str],
    output_path: Path,
) -> None:
    """Vẽ lưới histogram cho các đặc trưng chính vào ``figures/hist_features.png``."""
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 7.2), dpi=300)
    axes_flat = axes.ravel()
    for idx, col in enumerate(cols):
        ax = axes_flat[idx]
        vals = features_df[col].to_numpy(dtype=np.float64)
        ax.hist(vals, bins=25, color=OKABE_ITO["blue"], edgecolor="white", alpha=0.9)
        ax.set_title(col, fontsize=11)
        ax.set_xlabel(FEATURE_LABELS_VI.get(col, col), fontsize=10)
        ax.set_ylabel("Số sinh viên", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    for idx in range(len(cols), len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"Phân phối 7 đặc trưng học tập sau lọc (n = {len(features_df)})", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_corr_heatmap(corr_df: pd.DataFrame, output_path: Path) -> None:
    """Vẽ heatmap tương quan Pearson cho các đặc trưng chính (khổ 6.4 x 4.0 inch)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    mat = corr_df.to_numpy(dtype=np.float64)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    labels = [FEATURE_SHORT_LABELS.get(c, c) for c in corr_df.columns]
    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            text_color = "white" if abs(val) >= 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Hệ số Pearson r", fontsize=11)
    ax.set_title("Ma trận tương quan Pearson (7 đặc trưng)", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_box_by_target(
    features_df: pd.DataFrame,
    cols: Sequence[str],
    output_path: Path,
) -> None:
    """Vẽ lưới boxplot các đặc trưng chính phân theo nhãn ``Target``."""
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.6), dpi=300)
    axes_flat = axes.ravel()
    short_targets = ["Tốt nghiệp", "Đang học", "Bỏ học"]
    colors = [TARGET_COLORS[t] for t in TARGET_ORDER]
    flier_style = {
        "marker": "o",
        "markersize": 2.5,
        "alpha": 0.35,
        "markerfacecolor": "#666666",
        "markeredgecolor": "none",
    }

    for idx, col in enumerate(cols):
        ax = axes_flat[idx]
        grouped = [
            features_df.loc[features_df["Target"] == t, col].to_numpy(dtype=np.float64)
            for t in TARGET_ORDER
        ]
        bp = ax.boxplot(
            grouped,
            tick_labels=short_targets,
            patch_artist=True,
            showfliers=True,
            flierprops=flier_style,
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median in bp["medians"]:
            median.set_color("black")
            median.set_linewidth(1.5)
        ax.set_title(col, fontsize=11)
        ax.set_ylabel(FEATURE_LABELS_VI.get(col, col), fontsize=10)
        ax.tick_params(axis="x", labelsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    axes_flat[-1].axis("off")
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=TARGET_COLORS[t], alpha=0.75)
        for t in TARGET_ORDER
    ]
    axes_flat[-1].legend(
        handles,
        [TARGET_LABELS_VI[t] for t in TARGET_ORDER],
        loc="center",
        frameon=False,
        fontsize=11,
        title="Nhóm Target",
    )

    fig.suptitle("Phân bố các đặc trưng học tập theo nhóm Target", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_course_top10(top10_df: pd.DataFrame, output_path: Path) -> None:
    """Vẽ biểu đồ cột ngang top 10 ngành học đông sinh viên nhất (khổ 6.4 x 4.0 inch)."""
    df_sorted = top10_df.sort_values("count", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    y_pos = np.arange(len(df_sorted))
    bars = ax.barh(
        y_pos,
        df_sorted["count"].to_numpy(),
        color=OKABE_ITO["sky_blue"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.6,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Ngành {c}" for c in df_sorted["Course"]], fontsize=11)
    ax.set_xlabel("Số sinh viên (người)", fontsize=11)
    ax.set_title("Top 10 mã ngành đông nhất sau lọc", fontsize=12)
    max_val = int(df_sorted["count"].max())
    ax.set_xlim(0, max_val * 1.25)

    for bar, (_, row) in zip(bars, df_sorted.iterrows()):
        ax.text(
            bar.get_width() + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(row['count'])} ({row['pct']:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
        )

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_grade_zero_by_target(zero_stats: dict[str, Any], output_path: Path) -> None:
    """Vẽ biểu đồ phân bố Target của nhóm điểm bằng 0 ở kỳ 1 và kỳ 2 (khổ 6.4 x 4.0 inch)."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    groups = ["Kỳ 1 (grade == 0)", "Kỳ 2 (grade == 0)"]
    x = np.arange(len(groups))
    width = 0.24
    hatches = ["", "//", ".."]

    for idx, target in enumerate(TARGET_ORDER):
        counts = [
            zero_stats["sem1"]["target_dist"][target],
            zero_stats["sem2"]["target_dist"][target],
        ]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            counts,
            width=width,
            label=TARGET_LABELS_VI[target],
            color=TARGET_COLORS[target],
            edgecolor=OKABE_ITO["black"],
            linewidth=0.6,
            hatch=hatches[idx],
        )
        for bar, cnt in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 6,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=10,
            )

    max_height = max(
        max(zero_stats["sem1"]["target_dist"].values()),
        max(zero_stats["sem2"]["target_dist"].values()),
    )
    ax.set_ylim(0, max_height * 1.25)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylabel("Số sinh viên (người)", fontsize=11)
    ax.set_title("Phân bố Target của nhóm sinh viên có điểm bằng 0", fontsize=12)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _df_to_markdown(
    df: pd.DataFrame,
    float_fmt: str = ".4f",
    int_cols: set[str] | None = None,
) -> str:
    """Chuyển DataFrame thành bảng Markdown thuần không phụ thuộc ``tabulate``."""
    int_col_set = int_cols or set()
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        cells: list[str] = []
        for col_name, val in zip(headers, row):
            if pd.isna(val):
                cells.append("NaN")
            elif col_name in int_col_set and isinstance(val, (int, float, np.integer, np.floating)):
                cells.append(str(int(round(float(val)))))
            elif isinstance(val, (float, np.floating)):
                cells.append(format(float(val), float_fmt))
            elif isinstance(val, (int, np.integer)):
                cells.append(str(int(val)))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_figure_notes(figure_entries: list[dict[str, str]], notes_path: Path) -> None:
    """Cập nhật bảng ghi chú biểu đồ trong ``docs/figure_notes.md`` (không trùng dòng)."""
    header = (
        "# Ghi chú biểu đồ (Figure Notes)\n\n"
        "Theo quy ước trong skill `report-figure-style`, mọi biểu đồ lưu vào `figures/` "
        "phải được ghi lại đầy đủ tên file, nội dung, hàm hoặc lệnh sinh ra và seed đã dùng.\n\n"
        "| Tên file | Nội dung mô tả | Hàm / Lệnh sinh ra | Seed (`RANDOM_STATE`) | Ghi chú |\n"
        "| :--- | :--- | :--- | :---: | :--- |\n"
    )
    existing_rows: list[dict[str, str]] = []
    if notes_path.is_file():
        for raw_line in notes_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line.startswith("|") or line.startswith("| Tên file") or line.startswith("| :---"):
                continue
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) < 5 or "Chưa có biểu đồ" in parts[0]:
                continue
            existing_rows.append(
                {
                    "file": parts[0],
                    "desc": parts[1],
                    "cmd": parts[2],
                    "seed": parts[3],
                    "note": parts[4],
                }
            )

    by_file = {row["file"]: row for row in existing_rows}
    for entry in figure_entries:
        by_file[entry["file"]] = entry

    ordered = list(by_file.values())
    body = "\n".join(
        f"| {row['file']} | {row['desc']} | {row['cmd']} | {row['seed']} | {row['note']} |"
        for row in ordered
    )
    notes_path.write_text(header + body + "\n", encoding="utf-8")


def render_eda_summary(
    filter_log_df: pd.DataFrame,
    describe_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    zero_stats: dict[str, Any],
    corr_pearson_df: pd.DataFrame,
    corr_spearman_df: pd.DataFrame,
    high_pearson_df: pd.DataFrame,
    high_spearman_df: pd.DataFrame,
    course_info: dict[str, Any],
    target_info: dict[str, Any],
    generated_files: list[str],
) -> str:
    """Sinh toàn bộ nội dung báo cáo ``docs/eda_summary.md`` từ số liệu tính bằng code."""
    f_row = filter_log_df.iloc[0]
    rows_before = int(f_row["rows_before"])
    rows_after = int(f_row["rows_after"])
    rows_removed = int(f_row["rows_removed"])

    zero_table = pd.DataFrame(
        [
            {
                "Nhom": "Ky 1 (grade == 0)",
                "So_dong": zero_stats["sem1"]["grade_zero_count"],
                "Ty_le_%": zero_stats["sem1"]["grade_zero_pct"],
                "evaluations_==_0": zero_stats["sem1"]["with_eval_zero"],
                "approved_==_0": zero_stats["sem1"]["with_approved_zero"],
                "Graduate": zero_stats["sem1"]["target_dist"]["Graduate"],
                "Enrolled": zero_stats["sem1"]["target_dist"]["Enrolled"],
                "Dropout": zero_stats["sem1"]["target_dist"]["Dropout"],
            },
            {
                "Nhom": "Ky 2 (grade == 0)",
                "So_dong": zero_stats["sem2"]["grade_zero_count"],
                "Ty_le_%": zero_stats["sem2"]["grade_zero_pct"],
                "evaluations_==_0": zero_stats["sem2"]["with_eval_zero"],
                "approved_==_0": zero_stats["sem2"]["with_approved_zero"],
                "Graduate": zero_stats["sem2"]["target_dist"]["Graduate"],
                "Enrolled": zero_stats["sem2"]["target_dist"]["Enrolled"],
                "Dropout": zero_stats["sem2"]["target_dist"]["Dropout"],
            },
            {
                "Nhom": "It nhat 1 ky (grade == 0)",
                "So_dong": zero_stats["any_sem"]["grade_zero_count"],
                "Ty_le_%": zero_stats["any_sem"]["grade_zero_pct"],
                "evaluations_==_0": None,
                "approved_==_0": None,
                "Graduate": zero_stats["any_sem"]["target_dist"]["Graduate"],
                "Enrolled": zero_stats["any_sem"]["target_dist"]["Enrolled"],
                "Dropout": zero_stats["any_sem"]["target_dist"]["Dropout"],
            },
            {
                "Nhom": "Ca 2 ky (grade == 0)",
                "So_dong": zero_stats["both_sem"]["grade_zero_count"],
                "Ty_le_%": zero_stats["both_sem"]["grade_zero_pct"],
                "evaluations_==_0": None,
                "approved_==_0": None,
                "Graduate": zero_stats["both_sem"]["target_dist"]["Graduate"],
                "Enrolled": zero_stats["both_sem"]["target_dist"]["Enrolled"],
                "Dropout": zero_stats["both_sem"]["target_dist"]["Dropout"],
            },
        ]
    )

    pearson_tbl = corr_pearson_df.reset_index().rename(columns={"index": "feature"})
    spearman_tbl = corr_spearman_df.reset_index().rename(columns={"index": "feature"})

    high_pearson_md = (
        _df_to_markdown(high_pearson_df)
        if not high_pearson_df.empty
        else "Không có cặp đặc trưng nào có `|r| > 0.8`."
    )
    high_spearman_md = (
        _df_to_markdown(high_spearman_df)
        if not high_spearman_df.empty
        else "Không có cặp đặc trưng nào có `|r| > 0.8`."
    )

    eta_max_row = course_info["eta_df"].iloc[0]
    top_course_row = course_info["top10_df"].iloc[0]
    top10_cum_pct = float(course_info["top10_df"]["pct"].sum())
    nan_t = zero_stats["grade_mean_eval_nan_target_dist"]

    files_md = "\n".join(f"- `{path}`" for path in generated_files)

    int_cols_common = {
        "Course",
        "count",
        "rows_before",
        "rows_after",
        "rows_removed",
        "iqr_outlier_count",
        "count_gt_1",
        "nan_count",
        "inf_count",
        "So_dong",
        "evaluations_==_0",
        "approved_==_0",
        "Graduate",
        "Enrolled",
        "Dropout",
    }
    sections = [
        "# Tóm tắt phân tích khám phá dữ liệu (EDA) — UCI #697",
        "",
        f"- **Lệnh sinh báo cáo**: `python -m src.run_eda` | **Seed (`RANDOM_STATE`)**: `{RANDOM_STATE}`",
        f"- **Số dòng trước lọc**: **{rows_before}** | **Sau lọc** (`enrolled > 0` ở cả 2 kỳ): **{rows_after}** | **Số dòng loại**: **{rows_removed}** ({100.0 * rows_removed / rows_before:.2f}%)",
        "",
        "## 1. Bảng nhật ký lọc dòng (`filter_log.csv`)",
        _df_to_markdown(filter_log_df, float_fmt=".0f", int_cols=int_cols_common),
        "",
        "## 2. Thống kê mô tả và ngoại lai IQR (chỉ đếm, không loại dòng)",
        _df_to_markdown(describe_df, float_fmt=".4f", int_cols=int_cols_common),
        "",
        "## 3. Kiểm tra giá trị bất thường ở các biến tỷ lệ",
        _df_to_markdown(anomalies_df, float_fmt=".4f", int_cols=int_cols_common),
        "",
        "## 4. Phân tích nhóm điểm bằng 0 (D003)",
        _df_to_markdown(zero_table, float_fmt=".2f", int_cols=int_cols_common),
        "",
        (
            f"- Số dòng có `grade_mean_eval` là `NaN` (cả hai kỳ đều `evaluations == 0`): "
            f"**{zero_stats['grade_mean_eval_nan_count']}** ({zero_stats['grade_mean_eval_nan_pct']:.2f}%), "
            f"phân bố Target: `Graduate={nan_t['Graduate']}`, `Enrolled={nan_t['Enrolled']}`, `Dropout={nan_t['Dropout']}`."
        ),
        "",
        "## 5. Ma trận tương quan Pearson và Spearman",
        "### 5.1. Tương quan Pearson",
        _df_to_markdown(pearson_tbl, float_fmt=".4f"),
        "",
        "### 5.2. Tương quan Spearman",
        _df_to_markdown(spearman_tbl, float_fmt=".4f"),
        "",
        "### 5.3. Các cặp có `|r| > 0.8` (Pearson)",
        high_pearson_md,
        "",
        "### 5.4. Các cặp có `|r| > 0.8` (Spearman)",
        high_spearman_md,
        "",
        "## 6. Phân tích yếu tố ngành học (`Course`, D004)",
        f"- Tổng số mã ngành phân biệt sau lọc: **{course_info['n_unique_courses']}**. Top 10 ngành chiếm **{top10_cum_pct:.2f}%** tổng số sinh viên sau lọc.",
        "### 6.1. Top 10 ngành theo số lượng sinh viên",
        _df_to_markdown(course_info["top10_df"], float_fmt=".2f", int_cols=int_cols_common),
        "",
        "### 6.2. Hệ số eta bình phương (`SS_between / SS_total`) của `Course` theo từng đặc trưng",
        _df_to_markdown(course_info["eta_df"], float_fmt=".4f"),
        "",
        "### 6.3. Trung bình `grade_1st` và `approve_1st` của 5 ngành đông nhất",
        _df_to_markdown(course_info["top5_stats_df"], float_fmt=".4f", int_cols=int_cols_common),
        "",
        "## 7. Phân bố `Target` sau lọc và trung bình đặc trưng theo `Target`",
        "### 7.1. Phân bố `Target`",
        _df_to_markdown(target_info["dist_df"], float_fmt=".2f", int_cols=int_cols_common),
        "",
        "### 7.2. Trung bình từng đặc trưng chính theo `Target`",
        _df_to_markdown(target_info["means_df"], float_fmt=".4f"),
        "",
        "## 8. Danh sách tệp đã tạo",
        files_md,
        "",
        "## 9. Các lựa chọn cần tôi quyết định (không tự kết luận)",
        "### D003 — Xử lý điểm bằng 0",
        (
            f"- **Số liệu quan sát**: Kỳ 1 có **{zero_stats['sem1']['grade_zero_count']}** dòng `grade_1st == 0` "
            f"({zero_stats['sem1']['grade_zero_pct']:.2f}%, trong đó `{zero_stats['sem1']['with_eval_zero']}` ca `evaluations == 0` và "
            f"`{zero_stats['sem1']['with_approved_zero']}` ca `approved == 0`, Dropout={zero_stats['sem1']['target_dist']['Dropout']}); "
            f"Kỳ 2 có **{zero_stats['sem2']['grade_zero_count']}** dòng `grade_2nd == 0` "
            f"({zero_stats['sem2']['grade_zero_pct']:.2f}%, trong đó `{zero_stats['sem2']['with_eval_zero']}` ca `evaluations == 0` và "
            f"`{zero_stats['sem2']['with_approved_zero']}` ca `approved == 0`, Dropout={zero_stats['sem2']['target_dist']['Dropout']}); "
            f"nhóm có ít nhất 1 kỳ bằng 0 gồm **{zero_stats['any_sem']['grade_zero_count']}** dòng ({zero_stats['any_sem']['grade_zero_pct']:.2f}%), "
            f"`grade_mean_eval` bị `NaN` ở **{zero_stats['grade_mean_eval_nan_count']}** dòng."
        ),
        "- **Phương án A (Giữ nguyên `grade == 0`)**: Bảo toàn toàn bộ mẫu sau lọc và phân biệt trực tiếp với nhóm có điểm, nhưng khoảng cách từ điểm 0 tới các điểm đạt (~10–14) rất lớn nên có thể chi phối K-means.",
        f"- **Phương án B (Dùng `grade_mean_eval`)**: Giảm nhiễu khi sinh viên chỉ vắng đánh giá 1 kỳ, nhưng vẫn phát sinh **{zero_stats['grade_mean_eval_nan_count']}** dòng `NaN` (cần quy ước loại hoặc điền giá trị).",
        f"- **Phương án C (Loại bỏ dòng điểm 0)**: Loại bỏ **{zero_stats['any_sem']['grade_zero_count']}** dòng để cụm phản ánh phân hóa trong nhóm có điểm, nhưng sẽ mất phần lớn nhóm có tỷ lệ bỏ học cao nhất (`Dropout={zero_stats['any_sem']['target_dist']['Dropout']}`).",
        "",
        "### D004 — Xử lý yếu tố ngành học (`Course`)",
        (
            f"- **Số liệu quan sát**: Có **{course_info['n_unique_courses']}** ngành; ngành đông nhất (`Course={int(top_course_row['Course'])}`) "
            f"chiếm **{top_course_row['pct']:.2f}%** (`{int(top_course_row['count'])}` sinh viên). "
            f"Hệ số $\\eta^2$ cao nhất thuộc về `{eta_max_row['feature']}` (`eta^2 = {eta_max_row['eta_squared']:.4f}`, giải thích **{eta_max_row['pct_variance']:.2f}%** phương sai)."
        ),
        "- **Phương án A (Giữ mọi ngành sau lọc)**: Giữ đủ cỡ mẫu và tính khái quát toàn trường, chấp nhận phần phương sai khác biệt giữa các ngành nằm trong cụm.",
        f"- **Phương án B (Chỉ xét nhóm top ngành đông nhất)**: Giảm độ dị biệt từ các ngành rất nhỏ (top 10 ngành chiếm **{top10_cum_pct:.2f}%** mẫu), nhưng thu hẹp phạm vi dữ liệu.",
        "- **Phương án C (Chuẩn hóa điểm/đặc trưng theo từng ngành)**: Loại trừ sai lệch độ khó/thang chấm giữa các ngành, nhưng đánh mất thông tin chênh lệch tuyệt đối giữa các ngành (và cần cân nhắc các ngành cỡ mẫu nhỏ).",
        "",
        "### Danh sách đặc trưng — Tương quan cao và hệ quả với khoảng cách Euclid",
        (
            f"- **Số liệu quan sát**: Có **{len(high_pearson_df)}** cặp có `|r| > 0.8` theo Pearson và "
            f"**{len(high_spearman_df)}** cặp có `|r| > 0.8` theo Spearman "
            "(chi tiết tại Mục 5.3 và 5.4)."
        ),
        "- **Phương án A (Giữ đủ 7 đặc trưng `FEATURE_COLS_MAIN`)**: Bảo toàn cả hai học kỳ và biến động `grade_delta`; tuy nhiên các cặp tương quan rất cao (nếu giữ đồng thời) sẽ làm tăng trọng số ngầm của nhóm biến đó trong khoảng cách Euclid bình phương.",
        "- **Phương án B (Loại bớt biến dư thừa trong các cặp `|r| > 0.8`)**: Giảm đa cộng tuyến hình học trong khoảng cách Euclid (ví dụ chỉ giữ một đại diện học kỳ hoặc tách riêng `grade_delta`), nhưng có thể mất chi tiết so sánh giữa kỳ 1 và kỳ 2.",
        "",
    ]
    return "\n".join(sections)


def run_eda() -> None:
    """Thực thi toàn bộ pipeline EDA và ghi kết quả vào ``data/processed/``, ``figures/``, ``docs/``."""
    _configure_matplotlib_style()
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_uci697(force_download=False)
    features_df, filter_log_df = build_features(raw_df)
    print("\n=== FILTER LOG ===")
    print(filter_log_df.to_string(index=False))

    raw_filtered_mask = (raw_df[_SEM1_ENROLLED] > 0) & (raw_df[_SEM2_ENROLLED] > 0)
    raw_filtered_df = raw_df.loc[raw_filtered_mask].reset_index(drop=True)

    X_raw = select_X(features_df, FEATURE_COLS_MAIN)
    X_zscore = ZScoreScaler().fit_transform(X_raw)
    X_minmax = MinMaxScaler().fit_transform(X_raw)

    zscore_df = pd.DataFrame(X_zscore, columns=FEATURE_COLS_MAIN)
    zscore_df["Target"] = features_df["Target"].to_numpy()
    minmax_df = pd.DataFrame(X_minmax, columns=FEATURE_COLS_MAIN)
    minmax_df["Target"] = features_df["Target"].to_numpy()

    describe_df = compute_describe_with_iqr(features_df, FEATURE_COLS_MAIN)
    anomalies_df = check_ratio_anomalies(features_df)
    zero_stats = analyze_zero_grades(raw_filtered_df, features_df)

    corr_pearson_df = features_df[FEATURE_COLS_MAIN].corr(method="pearson")
    corr_spearman_df = features_df[FEATURE_COLS_MAIN].corr(method="spearman")
    high_pearson_df = find_high_corr_pairs(corr_pearson_df, threshold=0.8)
    high_spearman_df = find_high_corr_pairs(corr_spearman_df, threshold=0.8)

    course_info = analyze_courses(features_df, FEATURE_COLS_MAIN)
    target_info = analyze_targets(features_df, FEATURE_COLS_MAIN)

    # Ghi các tệp CSV vào data/processed/
    features_df.to_csv(DATA_PROCESSED / "features_raw.csv", index=False)
    zscore_df.to_csv(DATA_PROCESSED / "features_zscore.csv", index=False)
    minmax_df.to_csv(DATA_PROCESSED / "features_minmax.csv", index=False)
    filter_log_df.to_csv(DATA_PROCESSED / "filter_log.csv", index=False)
    describe_df.to_csv(DATA_PROCESSED / "describe.csv", index=False)
    corr_pearson_df.to_csv(DATA_PROCESSED / "corr_pearson.csv", index=True, index_label="feature")
    corr_spearman_df.to_csv(DATA_PROCESSED / "corr_spearman.csv", index=True, index_label="feature")

    # Sinh 5 biểu đồ matplotlib
    plot_hist_features(features_df, FEATURE_COLS_MAIN, FIGURES_DIR / "hist_features.png")
    plot_corr_heatmap(corr_pearson_df, FIGURES_DIR / "corr_heatmap_pearson.png")
    plot_box_by_target(features_df, FEATURE_COLS_MAIN, FIGURES_DIR / "box_features_by_target.png")
    plot_course_top10(course_info["top10_df"], FIGURES_DIR / "course_top10_counts.png")
    plot_grade_zero_by_target(zero_stats, FIGURES_DIR / "grade_zero_by_target.png")

    # Cập nhật docs/figure_notes.md
    cmd = "`python -m src.run_eda`"
    seed_str = str(RANDOM_STATE)
    figure_entries = [
        {
            "file": "`hist_features.png`",
            "desc": "Lưới histogram phân phối 7 đặc trưng học tập sau lọc",
            "cmd": cmd,
            "seed": seed_str,
            "note": "EDA (T03), lưới 2x4, dpi 300",
        },
        {
            "file": "`corr_heatmap_pearson.png`",
            "desc": "Heatmap ma trận tương quan Pearson của 7 đặc trưng",
            "cmd": cmd,
            "seed": seed_str,
            "note": "EDA (T03), khổ 6.4x4.0, dpi 300",
        },
        {
            "file": "`box_features_by_target.png`",
            "desc": "Boxplot 7 đặc trưng chính phân theo nhóm Target",
            "cmd": cmd,
            "seed": seed_str,
            "note": "EDA (T03), bảng màu Okabe-Ito, dpi 300",
        },
        {
            "file": "`course_top10_counts.png`",
            "desc": "Biểu đồ cột ngang top 10 mã ngành đông sinh viên nhất",
            "cmd": cmd,
            "seed": seed_str,
            "note": "EDA (T03, D004), khổ 6.4x4.0, dpi 300",
        },
        {
            "file": "`grade_zero_by_target.png`",
            "desc": "Phân bố Target của nhóm điểm bằng 0 ở kỳ 1 và kỳ 2",
            "cmd": cmd,
            "seed": seed_str,
            "note": "EDA (T03, D003), khổ 6.4x4.0, dpi 300",
        },
    ]
    update_figure_notes(figure_entries, DOCS_DIR / "figure_notes.md")

    generated_files = [
        "data/processed/features_raw.csv",
        "data/processed/features_zscore.csv",
        "data/processed/features_minmax.csv",
        "data/processed/filter_log.csv",
        "data/processed/describe.csv",
        "data/processed/corr_pearson.csv",
        "data/processed/corr_spearman.csv",
        "figures/hist_features.png",
        "figures/corr_heatmap_pearson.png",
        "figures/box_features_by_target.png",
        "figures/course_top10_counts.png",
        "figures/grade_zero_by_target.png",
        "docs/figure_notes.md",
        "docs/eda_summary.md",
    ]
    summary_md = render_eda_summary(
        filter_log_df=filter_log_df,
        describe_df=describe_df,
        anomalies_df=anomalies_df,
        zero_stats=zero_stats,
        corr_pearson_df=corr_pearson_df,
        corr_spearman_df=corr_spearman_df,
        high_pearson_df=high_pearson_df,
        high_spearman_df=high_spearman_df,
        course_info=course_info,
        target_info=target_info,
        generated_files=generated_files,
    )
    (DOCS_DIR / "eda_summary.md").write_text(summary_md, encoding="utf-8")
    print(f"[Hoàn tất EDA] Đã ghi {len(generated_files)} tệp vào data/processed/, figures/ và docs/.")


if __name__ == "__main__":
    run_eda()
