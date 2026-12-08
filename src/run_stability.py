"""Đánh giá độ ổn định phân cụm bằng ARI (nhiều seed và subsampling 80%/20%).

Chạy từ thư mục ``code/`` bằng lệnh:
    python -m src.run_stability
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, FIGURES_DIR, RANDOM_STATE
from src.evaluation import stability_ari, subsample_stability_ari
from src.kmeans import KMeansScratch
from src.run_experiments import load_scaled_X
from src.visualize import OKABE_ITO, _save_or_close, configure_matplotlib_style

STABILITY_COLUMNS: tuple[str, ...] = (
    "method",
    "scaler",
    "k",
    "n_trials",
    "n_init",
    "mean_ari",
    "std_ari",
    "min_ari",
    "max_ari",
    "heldout_mean_ari",
    "heldout_std_ari",
)


def evaluate_stability(
    X_zscore: np.ndarray,
    X_minmax: np.ndarray,
    k_seed_values: Sequence[int] = range(2, 11),
    k_sub_values: Sequence[int] = (2, 3, 4, 5, 6),
    n_runs: int = 10,
    n_subsamples: int = 20,
    subsample_frac: float = 0.8,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> pd.DataFrame:
    """Đo độ ổn định phân hoạch bằng ``stability_ari`` (nhiều seed) và ``subsample_stability_ari``.

    Đầu vào:
        X_zscore: Ma trận đặc trưng chuẩn hóa Z-score kích thước ``(n_samples, d)``.
        X_minmax: Ma trận đặc trưng chuẩn hóa Min-Max kích thước ``(n_samples, d)``.
        k_seed_values: Dải K khảo sát qua nhiều seed (mặc định ``2..10``).
        k_sub_values: Các giá trị K ứng viên khảo sát subsampling 80%/20% (mặc định ``2..6``).
        n_runs: Số seed độc lập cho ``multi_seed``.
        n_subsamples: Số lần lấy mẫu con không hoàn lại 80%/20%.
        subsample_frac: Tỷ lệ mẫu huấn luyện (mặc định ``0.8``).
        n_init: Số lần khởi tạo K-means++ trong mỗi lần fit.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed gốc lấy từ ``src.config.RANDOM_STATE``.

    Đầu ra:
        DataFrame chứa đầy đủ ``mean_ari``, ``std_ari``, ``min_ari``, ``max_ari``
        và ``heldout_mean_ari``, ``heldout_std_ari`` cho cả hai phép chuẩn hóa.
    """
    if X_zscore.shape != X_minmax.shape:
        raise ValueError(
            f"Kích thước X_zscore {X_zscore.shape} không khớp X_minmax {X_minmax.shape}."
        )

    rows: list[dict[str, object]] = []
    for scaler_name, X_mat in (("zscore", X_zscore), ("minmax", X_minmax)):
        for k in k_seed_values:
            k_int = int(k)
            stats = stability_ari(
                X_mat,
                n_clusters=k_int,
                n_runs=n_runs,
                n_init=n_init,
                max_iter=max_iter,
                random_state=random_state,
                init="kmeans++",
            )
            rows.append(
                {
                    "method": "multi_seed",
                    "scaler": scaler_name,
                    "k": k_int,
                    "n_trials": int(n_runs),
                    "n_init": int(n_init),
                    "mean_ari": float(stats["mean_ari"]),
                    "std_ari": float(stats["std_ari"]),
                    "min_ari": float(stats["min_ari"]),
                    "max_ari": float(stats["max_ari"]),
                    "heldout_mean_ari": np.nan,
                    "heldout_std_ari": np.nan,
                }
            )

        for k in k_sub_values:
            k_int = int(k)
            ref_model = KMeansScratch(
                n_clusters=k_int,
                init="kmeans++",
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
            ).fit(X_mat)
            sub_stats = subsample_stability_ari(
                X_mat,
                n_clusters=k_int,
                n_subsamples=n_subsamples,
                subsample_frac=subsample_frac,
                n_init=n_init,
                max_iter=max_iter,
                random_state=random_state,
                init="kmeans++",
                reference_labels=ref_model.labels_,
            )
            rows.append(
                {
                    "method": "subsample_80_20",
                    "scaler": scaler_name,
                    "k": k_int,
                    "n_trials": int(n_subsamples),
                    "n_init": int(n_init),
                    "mean_ari": float(sub_stats["mean_ari"]),
                    "std_ari": float(sub_stats["std_ari"]),
                    "min_ari": float(sub_stats["min_ari"]),
                    "max_ari": float(sub_stats["max_ari"]),
                    "heldout_mean_ari": float(sub_stats["heldout_mean_ari"]),
                    "heldout_std_ari": float(sub_stats["heldout_std_ari"]),
                }
            )

    return pd.DataFrame(rows, columns=STABILITY_COLUMNS)


def preview_candidate_profiles(
    X_zscore: np.ndarray,
    X_minmax: np.ndarray,
    df_raw: pd.DataFrame,
    candidates: Sequence[tuple[str, int]] = (
        ("zscore", 3),
        ("zscore", 4),
        ("minmax", 3),
        ("minmax", 4),
    ),
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> list[dict[str, object]]:
    """Tính bảng xem trước quy mô và tâm cụm thang gốc của các ứng viên hỗ trợ chốt ``D005``.

    Đầu vào:
        X_zscore: Ma trận đặc trưng Z-score.
        X_minmax: Ma trận đặc trưng Min-Max.
        df_raw: DataFrame gốc ở thang đo ban đầu (không đưa ``Target`` vào ``X``).
        candidates: Danh sách cặp ``(scaler, k)`` cần xem trước hồ sơ.
        n_init: Số lần khởi tạo K-means++.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed tái lập.

    Đầu ra:
        Danh sách các bản ghi tóm tắt từng cụm của mỗi cấu hình ứng viên.
    """
    n_total = len(df_raw)
    matrices = {"zscore": X_zscore, "minmax": X_minmax}
    summaries: list[dict[str, object]] = []

    for scaler_name, k_int in candidates:
        X_mat = matrices[scaler_name]
        model = KMeansScratch(
            n_clusters=int(k_int),
            init="kmeans++",
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        ).fit(X_mat)
        assert model.labels_ is not None

        for cid in range(int(k_int)):
            mask = model.labels_ == cid
            sub = df_raw.loc[mask]
            size = int(np.sum(mask))
            summaries.append(
                {
                    "scaler": scaler_name,
                    "k": int(k_int),
                    "cluster_id": cid,
                    "size": size,
                    "pct": float(size / n_total * 100.0),
                    "approve_1st_mean": float(sub["approve_1st"].mean()),
                    "approve_2nd_mean": float(sub["approve_2nd"].mean()),
                    "noeval_2nd_mean": float(sub["noeval_2nd"].mean()),
                    "grade_1st_mean": float(sub["grade_1st"].mean()),
                    "grade_2nd_mean": float(sub["grade_2nd"].mean()),
                    "grade_delta_mean": float(sub["grade_delta"].mean()),
                }
            )

    return summaries


def plot_stability_ari(
    df_stability: pd.DataFrame,
    output_path: Path | None = FIGURES_DIR / "stability_ari.png",
) -> None:
    """Vẽ lưới 1x2 biểu đồ độ ổn định ARI qua nhiều seed và subsampling 80%/20%.

    Đầu vào:
        df_stability: DataFrame đầu ra từ ``evaluate_stability``.
        output_path: Đường dẫn tệp PNG đầu ra (mặc định ``figures/stability_ari.png``).

    Đầu ra:
        Không trả về giá trị (lưu ảnh PNG 300 dpi nếu có ``output_path``).
    """
    seed_df = df_stability[df_stability["method"] == "multi_seed"].copy()
    sub_df = df_stability[df_stability["method"] == "subsample_80_20"].copy()
    if seed_df.empty or sub_df.empty:
        raise ValueError("df_stability thiếu dữ liệu 'multi_seed' hoặc 'subsample_80_20'.")

    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=300)

    panels = (
        (
            axes[0],
            seed_df,
            "Ổn định qua 10 seed khác nhau (K = 2..10)",
            "ARI trung bình giữa các cặp seed",
        ),
        (
            axes[1],
            sub_df,
            "Ổn định subsampling 80%/20% + predict() (20 lượt)",
            "ARI trung bình so với toàn tập",
        ),
    )

    for ax, panel_df, panel_title, ylabel in panels:
        z_sub = panel_df[panel_df["scaler"] == "zscore"].sort_values("k")
        m_sub = panel_df[panel_df["scaler"] == "minmax"].sort_values("k")
        k_z = z_sub["k"].to_numpy(dtype=np.float64)
        k_m = m_sub["k"].to_numpy(dtype=np.float64)

        ax.errorbar(
            k_z - 0.06,
            z_sub["mean_ari"].to_numpy(dtype=np.float64),
            yerr=z_sub["std_ari"].to_numpy(dtype=np.float64),
            color=OKABE_ITO["blue"],
            marker="o",
            linewidth=2.0,
            markersize=5.5,
            capsize=4,
            label="z-score (TB ± ĐLC)",
        )
        ax.errorbar(
            k_m + 0.06,
            m_sub["mean_ari"].to_numpy(dtype=np.float64),
            yerr=m_sub["std_ari"].to_numpy(dtype=np.float64),
            color=OKABE_ITO["vermilion"],
            marker="s",
            linewidth=2.0,
            markersize=5.5,
            capsize=4,
            label="min-max (TB ± ĐLC)",
        )
        all_k = np.unique(np.concatenate([k_z, k_m]).astype(np.int64))
        ax.axhline(1.0, color="#777777", linestyle=":", linewidth=1.0, alpha=0.65)
        ax.set_xticks(all_k)
        ax.set_ylim(0.0, 1.12)
        ax.set_xlabel("Số cụm K")
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower left", frameon=True)

    fig.suptitle(
        "Độ ổn định phân cụm ARI theo số cụm K và phép chuẩn hóa (UCI #697)",
        y=1.02,
    )
    fig.tight_layout()
    _save_or_close(fig, output_path)


def run_stability(
    k_seed_values: Sequence[int] = range(2, 11),
    k_sub_values: Sequence[int] = (2, 3, 4, 5, 6),
    n_runs: int = 10,
    n_subsamples: int = 20,
    n_init: int = 10,
    random_state: int | None = RANDOM_STATE,
    data_dir: Path = DATA_PROCESSED,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Thực thi toàn bộ kiểm định ổn định T11, lưu CSV và biểu đồ ``stability_ari.png``.

    Đầu vào:
        k_seed_values: Dải K khảo sát qua nhiều seed.
        k_sub_values: Các giá trị K khảo sát subsampling 80%/20%.
        n_runs: Số seed cho ``multi_seed``.
        n_subsamples: Số lần lấy mẫu con 80%/20%.
        n_init: Số lần khởi tạo K-means++.
        random_state: Seed tái lập.
        data_dir: Thư mục lưu ``stability_ari.csv``.
        figures_dir: Thư mục lưu ``stability_ari.png``.

    Đầu ra:
        Bộ đôi ``(df_stability, candidate_profiles)``.
    """
    X_zscore, _ = load_scaled_X("zscore", data_dir=data_dir)
    X_minmax, df_raw = load_scaled_X("minmax", data_dir=data_dir)
    raw_path = Path(data_dir) / "features_raw.csv"
    if raw_path.is_file():
        df_raw = pd.read_csv(raw_path)

    df_stability = evaluate_stability(
        X_zscore,
        X_minmax,
        k_seed_values=k_seed_values,
        k_sub_values=k_sub_values,
        n_runs=n_runs,
        n_subsamples=n_subsamples,
        subsample_frac=0.8,
        n_init=n_init,
        random_state=random_state,
    )
    candidate_profiles = preview_candidate_profiles(
        X_zscore,
        X_minmax,
        df_raw,
        candidates=(("zscore", 3), ("zscore", 4), ("minmax", 3), ("minmax", 4)),
        n_init=n_init,
        random_state=random_state,
    )

    out_data_dir = Path(data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    df_stability.to_csv(
        out_data_dir / "stability_ari.csv",
        index=False,
        float_format="%.6f",
    )
    plot_stability_ari(
        df_stability,
        output_path=Path(figures_dir) / "stability_ari.png",
    )
    return df_stability, candidate_profiles


def main() -> int:
    """Chạy thực nghiệm ổn định T11 và in bảng tổng hợp phục vụ chốt Cổng D005."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df_stab, profiles = run_stability(random_state=RANDOM_STATE)

    print(f"=== T11A. DO ON DINH QUA 10 SEED (multi_seed, n_init=10, RANDOM_STATE={RANDOM_STATE}) ===")
    seed_df = df_stab[df_stab["method"] == "multi_seed"]
    print(
        f"{'K':>2} | {'z-score mean+-std (min)':>24} | {'min-max mean+-std (min)':>24}"
    )
    print("-" * 58)
    for k_val in sorted(seed_df["k"].unique()):
        rz = seed_df[(seed_df["k"] == k_val) & (seed_df["scaler"] == "zscore")].iloc[0]
        rm = seed_df[(seed_df["k"] == k_val) & (seed_df["scaler"] == "minmax")].iloc[0]
        z_str = f"{rz['mean_ari']:.4f} +- {rz['std_ari']:.4f} ({rz['min_ari']:.3f})"
        m_str = f"{rm['mean_ari']:.4f} +- {rm['std_ari']:.4f} ({rm['min_ari']:.3f})"
        print(f"{int(k_val):>2d} | {z_str:>24} | {m_str:>24}")

    print("\n=== T11B. DO ON DINH SUBSAMPLING KHONG HOAN LAI 80%/20% + predict() (20 luot) ===")
    sub_df = df_stab[df_stab["method"] == "subsample_80_20"]
    print(
        f"{'K':>2} | {'z-score full / heldout':>26} | {'min-max full / heldout':>26}"
    )
    print("-" * 62)
    for k_val in sorted(sub_df["k"].unique()):
        rz = sub_df[(sub_df["k"] == k_val) & (sub_df["scaler"] == "zscore")].iloc[0]
        rm = sub_df[(sub_df["k"] == k_val) & (sub_df["scaler"] == "minmax")].iloc[0]
        z_str = f"{rz['mean_ari']:.4f}+-{rz['std_ari']:.4f} / {rz['heldout_mean_ari']:.4f}"
        m_str = f"{rm['mean_ari']:.4f}+-{rm['std_ari']:.4f} / {rm['heldout_mean_ari']:.4f}"
        print(f"{int(k_val):>2d} | {z_str:>26} | {m_str:>26}")

    print("\n=== T11C. XEM TRUOC HO SO CUM THANG GOC CHO UNG VIEN K=3, 4 (PHUC VU CONG D005) ===")
    print(
        f"{'Scaler':>6} {'K':>2} {'C':>2} | {'Size (pct%)':>13} | {'app1':>5} {'app2':>5} "
        f"{'ne2':>5} | {'gr1':>5} {'gr2':>5} {'delta':>6}"
    )
    print("-" * 74)
    for row in profiles:
        sz_str = f"{row['size']} ({row['pct']:.1f}%)"
        print(
            f"{str(row['scaler']):>6} {int(row['k']):>2d} {int(row['cluster_id']):>2d} | {sz_str:>13} | "
            f"{row['approve_1st_mean']:>5.2f} {row['approve_2nd_mean']:>5.2f} {row['noeval_2nd_mean']:>5.2f} | "
            f"{row['grade_1st_mean']:>5.2f} {row['grade_2nd_mean']:>5.2f} {row['grade_delta_mean']:>+6.2f}"
        )

    print("\nLuu y: Chua chot D005 trong decisions.md; sinh vien chon chuan hoa va K cuoi truoc T12.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
