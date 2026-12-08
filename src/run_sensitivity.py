"""Phân tích độ nhạy chuẩn hóa (z-score vs min-max) và khởi tạo (random vs kmeans++).

Chạy từ thư mục ``code/`` bằng lệnh:
    python -m src.run_sensitivity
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
from src.evaluation import (
    adjusted_rand_index,
    calinski_harabasz,
    davies_bouldin,
    silhouette,
)
from src.kmeans import KMeansScratch
from src.run_experiments import load_scaled_X
from src.visualize import OKABE_ITO, _save_or_close, configure_matplotlib_style

CSV_COLUMNS: tuple[str, ...] = (
    "experiment_type",
    "scaler",
    "k",
    "init",
    "n_init",
    "inertia",
    "inertia_mean",
    "inertia_std",
    "inertia_min",
    "inertia_max",
    "n_iter",
    "n_iter_mean",
    "n_iter_std",
    "silhouette",
    "silhouette_mean",
    "silhouette_min",
    "davies_bouldin",
    "calinski_harabasz",
    "min_cluster_size",
    "max_cluster_size",
    "ari_vs_other",
)


def _empty_row(experiment_type: str, scaler: str, k: int, init: str, n_init: int) -> dict[str, object]:
    """Tạo khung từ điển chuẩn một dòng kết quả với giá trị mặc định NaN."""
    row: dict[str, object] = {col: np.nan for col in CSV_COLUMNS}
    row["experiment_type"] = experiment_type
    row["scaler"] = scaler
    row["k"] = int(k)
    row["init"] = init
    row["n_init"] = int(n_init)
    return row


def compare_scalers(
    X_zscore: np.ndarray,
    X_minmax: np.ndarray,
    k_values: Sequence[int] = range(2, 11),
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> pd.DataFrame:
    """So sánh kết quả phân cụm giữa ``z-score`` và ``min-max`` trên dải ``k_values``.

    Đầu vào:
        X_zscore: Ma trận đặc trưng chuẩn hóa Z-score kích thước ``(n_samples, d)``.
        X_minmax: Ma trận đặc trưng chuẩn hóa Min-Max kích thước ``(n_samples, d)``.
        k_values: Dải số cụm K cần khảo sát (mặc định ``2..10``).
        n_init: Số lần khởi tạo K-means++.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed tái lập từ ``src.config.RANDOM_STATE``.

    Đầu ra:
        DataFrame ghi các chỉ số nội, cỡ cụm và ``ari_vs_other`` giữa hai phép chuẩn hóa.
    """
    if X_zscore.shape != X_minmax.shape:
        raise ValueError(
            f"Kích thước X_zscore {X_zscore.shape} không khớp X_minmax {X_minmax.shape}."
        )

    rows: list[dict[str, object]] = []
    for k in k_values:
        k_int = int(k)
        models: dict[str, KMeansScratch] = {}
        for scaler_name, X_mat in (("zscore", X_zscore), ("minmax", X_minmax)):
            model = KMeansScratch(
                n_clusters=k_int,
                init="kmeans++",
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
            ).fit(X_mat)
            models[scaler_name] = model

        labels_z = models["zscore"].labels_
        labels_m = models["minmax"].labels_
        assert labels_z is not None and labels_m is not None
        ari_pair = adjusted_rand_index(labels_z, labels_m)

        for scaler_name, X_mat in (("zscore", X_zscore), ("minmax", X_minmax)):
            model = models[scaler_name]
            labels = model.labels_
            assert labels is not None and model.inertia_ is not None
            _, counts = np.unique(labels, return_counts=True)

            row = _empty_row("scaler_comparison", scaler_name, k_int, "kmeans++", n_init)
            row["inertia"] = float(model.inertia_)
            row["n_iter"] = int(model.n_iter_)
            row["silhouette"] = silhouette(X_mat, labels)
            row["davies_bouldin"] = davies_bouldin(X_mat, labels)
            row["calinski_harabasz"] = calinski_harabasz(X_mat, labels)
            row["min_cluster_size"] = int(np.min(counts))
            row["max_cluster_size"] = int(np.max(counts))
            row["ari_vs_other"] = float(ari_pair)
            rows.append(row)

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def compare_inits(
    X: np.ndarray,
    scaler_name: str,
    k_values: Sequence[int] = (2, 3, 4, 5, 6),
    n_seeds: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> pd.DataFrame:
    """So sánh ``random`` và ``kmeans++`` với ``n_init=1`` (10 seed) và ``n_init=10``.

    Đầu vào:
        X: Ma trận đặc trưng đã chuẩn hóa kích thước ``(n_samples, d)``.
        scaler_name: Tên phép chuẩn hóa (``'zscore'`` hoặc ``'minmax'``).
        k_values: Các giá trị K trọng tâm cần so sánh (mặc định ``2..6``).
        n_seeds: Số seed cố định dùng cho lần chạy đơn lẻ ``n_init=1``.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng dừng sớm.
        random_state: Seed gốc để sinh dãy seed cố định.

    Đầu ra:
        DataFrame gồm thống kê ``init_comparison_n1`` (10 seed) và ``init_comparison_n10``.
    """
    if n_seeds < 2:
        raise ValueError(f"n_seeds phải >= 2, nhận {n_seeds}.")

    seed_rng = np.random.default_rng(random_state)
    seeds = [int(seed_rng.integers(0, 2**31 - 1)) for _ in range(n_seeds)]

    rows: list[dict[str, object]] = []
    for k in k_values:
        k_int = int(k)

        # 1. Chế độ n_init=1 qua n_seeds seed cố định
        best_labels_n1: dict[str, np.ndarray] = {}
        stats_n1: dict[str, dict[str, float]] = {}
        for init_name in ("random", "kmeans++"):
            inertias: list[float] = []
            iters: list[int] = []
            sils: list[float] = []
            best_j = np.inf
            best_lbl: np.ndarray | None = None

            for seed_val in seeds:
                model = KMeansScratch(
                    n_clusters=k_int,
                    init=init_name,
                    n_init=1,
                    max_iter=max_iter,
                    tol=tol,
                    random_state=seed_val,
                ).fit(X)
                assert model.labels_ is not None and model.inertia_ is not None
                j_val = float(model.inertia_)
                inertias.append(j_val)
                iters.append(int(model.n_iter_))
                sils.append(silhouette(X, model.labels_))
                if j_val < best_j:
                    best_j = j_val
                    best_lbl = model.labels_.copy()

            assert best_lbl is not None
            best_labels_n1[init_name] = best_lbl
            j_arr = np.asarray(inertias, dtype=np.float64)
            it_arr = np.asarray(iters, dtype=np.float64)
            sil_arr = np.asarray(sils, dtype=np.float64)
            stats_n1[init_name] = {
                "inertia_mean": float(np.mean(j_arr)),
                "inertia_std": float(np.std(j_arr, ddof=0)),
                "inertia_min": float(np.min(j_arr)),
                "inertia_max": float(np.max(j_arr)),
                "n_iter_mean": float(np.mean(it_arr)),
                "n_iter_std": float(np.std(it_arr, ddof=0)),
                "silhouette_mean": float(np.mean(sil_arr)),
                "silhouette_min": float(np.min(sil_arr)),
            }

        ari_n1_best = adjusted_rand_index(best_labels_n1["random"], best_labels_n1["kmeans++"])
        for init_name in ("random", "kmeans++"):
            row = _empty_row("init_comparison_n1", scaler_name, k_int, init_name, 1)
            row.update(stats_n1[init_name])
            row["ari_vs_other"] = float(ari_n1_best)
            rows.append(row)

        # 2. Chế độ n_init=10 với random_state chuẩn dự án
        models_n10: dict[str, KMeansScratch] = {}
        for init_name in ("random", "kmeans++"):
            models_n10[init_name] = KMeansScratch(
                n_clusters=k_int,
                init=init_name,
                n_init=10,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
            ).fit(X)

        assert models_n10["random"].labels_ is not None
        assert models_n10["kmeans++"].labels_ is not None
        ari_n10 = adjusted_rand_index(models_n10["random"].labels_, models_n10["kmeans++"].labels_)

        for init_name in ("random", "kmeans++"):
            model = models_n10[init_name]
            labels = model.labels_
            assert labels is not None and model.inertia_ is not None
            _, counts = np.unique(labels, return_counts=True)

            row = _empty_row("init_comparison_n10", scaler_name, k_int, init_name, 10)
            row["inertia"] = float(model.inertia_)
            row["n_iter"] = int(model.n_iter_)
            row["silhouette"] = silhouette(X, labels)
            row["davies_bouldin"] = davies_bouldin(X, labels)
            row["calinski_harabasz"] = calinski_harabasz(X, labels)
            row["min_cluster_size"] = int(np.min(counts))
            row["max_cluster_size"] = int(np.max(counts))
            row["ari_vs_other"] = float(ari_n10)
            rows.append(row)

    return pd.DataFrame(rows, columns=CSV_COLUMNS)


def inspect_small_cluster_drivers(
    X_zscore: np.ndarray,
    X_minmax: np.ndarray,
    df_raw: pd.DataFrame,
    k_candidates: Sequence[int] = (3, 4),
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    random_state: int | None = RANDOM_STATE,
) -> pd.DataFrame:
    """Kiểm tra hồ sơ cụm nhỏ nhất của ``z-score`` và ``min-max`` tại ``K=3, 4``.

    Đầu vào:
        X_zscore: Ma trận đã chuẩn hóa Z-score.
        X_minmax: Ma trận đã chuẩn hóa Min-Max.
        df_raw: DataFrame gốc (thang gốc chưa chuẩn hóa) lấy từ ``features_raw.csv``.
        k_candidates: Các giá trị K cần soi nguyên nhân tạo cụm nhỏ (mặc định ``(3, 4)``).
        n_init: Số lần khởi tạo K-means++.
        max_iter: Số vòng lặp tối đa.
        tol: Ngưỡng hội tụ.
        random_state: Seed tái lập.

    Đầu ra:
        DataFrame thống kê cỡ cụm, tỷ lệ ``%``, giá trị trung bình/cực đại của ``noeval_*``
        và tỷ lệ ``grade == 0`` trong cụm nhỏ nhất.
    """
    rows: list[dict[str, object]] = []
    n_total = len(df_raw)

    for k in k_candidates:
        k_int = int(k)
        for scaler_name, X_mat in (("zscore", X_zscore), ("minmax", X_minmax)):
            model = KMeansScratch(
                n_clusters=k_int,
                init="kmeans++",
                n_init=n_init,
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
            ).fit(X_mat)
            assert model.labels_ is not None

            uniq, counts = np.unique(model.labels_, return_counts=True)
            smallest_id = int(uniq[int(np.argmin(counts))])
            mask = model.labels_ == smallest_id
            sub = df_raw.loc[mask]

            rows.append(
                {
                    "k": k_int,
                    "scaler": scaler_name,
                    "smallest_cluster_id": smallest_id,
                    "size": int(np.sum(mask)),
                    "pct": float(np.sum(mask) / n_total * 100.0),
                    "noeval_1st_mean": float(sub["noeval_1st"].mean()),
                    "noeval_2nd_mean": float(sub["noeval_2nd"].mean()),
                    "noeval_2nd_max": float(sub["noeval_2nd"].max()),
                    "grade_1st_mean": float(sub["grade_1st"].mean()),
                    "grade_2nd_mean": float(sub["grade_2nd"].mean()),
                    "grade_zero_1st_pct": float((sub["grade_1st"] == 0.0).mean() * 100.0),
                    "grade_zero_2nd_pct": float((sub["grade_2nd"] == 0.0).mean() * 100.0),
                }
            )

    return pd.DataFrame(rows)


def plot_init_and_scaler_comparison(
    df_all: pd.DataFrame,
    output_path: Path | None = FIGURES_DIR / "init_comparison.png",
) -> None:
    """Vẽ lưới 1x3 so sánh độ nhạy chuẩn hóa (z-score vs min-max) và khởi tạo (random vs kmeans++).

    Đầu vào:
        df_all: DataFrame tổng hợp từ ``compare_scalers`` và ``compare_inits``.
        output_path: Đường dẫn lưu ảnh PNG 300 dpi (mặc định ``figures/init_comparison.png``).

    Đầu ra:
        Không trả về giá trị (lưu ảnh PNG nếu có ``output_path``).
    """
    scaler_df = df_all[df_all["experiment_type"] == "scaler_comparison"].copy()
    init_n1_df = df_all[
        (df_all["experiment_type"] == "init_comparison_n1")
        & (df_all["scaler"] == "zscore")
    ].copy()
    if scaler_df.empty or init_n1_df.empty:
        raise ValueError("df_all thiếu dữ liệu 'scaler_comparison' hoặc 'init_comparison_n1'.")

    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), dpi=300)

    # Panel 1: Silhouette theo K của z-score vs min-max
    ax1 = axes[0]
    z_df = scaler_df[scaler_df["scaler"] == "zscore"].sort_values("k")
    m_df = scaler_df[scaler_df["scaler"] == "minmax"].sort_values("k")
    k_all = z_df["k"].to_numpy(dtype=np.int64)

    ax1.plot(
        k_all,
        z_df["silhouette"].to_numpy(dtype=np.float64),
        color=OKABE_ITO["blue"],
        marker="o",
        linewidth=2.0,
        markersize=5.5,
        label="z-score",
    )
    ax1.plot(
        k_all,
        m_df["silhouette"].to_numpy(dtype=np.float64),
        color=OKABE_ITO["vermilion"],
        marker="s",
        linewidth=2.0,
        markersize=5.5,
        label="min-max",
    )
    ax1.set_xticks(k_all)
    ax1.set_xlabel("Số cụm K")
    ax1.set_ylabel("Silhouette trung bình")
    ax1.set_title("Silhouette: z-score vs min-max")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="best", frameon=True)

    # Panel 2: ARI giữa phân hoạch z-score và min-max theo K
    ax2 = axes[1]
    aris = z_df["ari_vs_other"].to_numpy(dtype=np.float64)
    bars = ax2.bar(
        k_all,
        aris,
        color=OKABE_ITO["bluish_green"],
        edgecolor=OKABE_ITO["black"],
        linewidth=0.7,
        width=0.62,
    )
    for bar, ari_val in zip(bars, aris):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            ari_val + 0.02,
            f"{ari_val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax2.set_xticks(k_all)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel("Số cụm K")
    ax2.set_ylabel("ARI giữa z-score và min-max")
    ax2.set_title("Mức đồng thuận phân hoạch (ARI)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)

    # Panel 3: Khởi tạo random vs kmeans++ (n_init=1, 10 seed trên z-score)
    ax3 = axes[2]
    rand_df = init_n1_df[init_n1_df["init"] == "random"].sort_values("k")
    kpp_df = init_n1_df[init_n1_df["init"] == "kmeans++"].sort_values("k")
    k_init = rand_df["k"].to_numpy(dtype=np.float64)

    ax3.errorbar(
        k_init - 0.08,
        rand_df["inertia_mean"].to_numpy(dtype=np.float64),
        yerr=rand_df["inertia_std"].to_numpy(dtype=np.float64),
        color=OKABE_ITO["orange"],
        marker="^",
        linewidth=1.8,
        markersize=6.0,
        capsize=4,
        label="random (10 seed, n_init=1)",
    )
    ax3.errorbar(
        k_init + 0.08,
        kpp_df["inertia_mean"].to_numpy(dtype=np.float64),
        yerr=kpp_df["inertia_std"].to_numpy(dtype=np.float64),
        color=OKABE_ITO["blue"],
        marker="o",
        linewidth=1.8,
        markersize=5.5,
        capsize=4,
        label="kmeans++ (10 seed, n_init=1)",
    )
    ax3.set_xticks(k_init.astype(np.int64))
    ax3.set_xlabel("Số cụm K")
    ax3.set_ylabel("Hàm mục tiêu J (TB ± ĐLC)")
    ax3.set_title("Độ nhạy khởi tạo (z-score, n_init=1)")
    ax3.grid(True, linestyle="--", alpha=0.3)
    ax3.legend(loc="best", frameon=True)

    fig.suptitle(
        "Độ nhạy theo phép chuẩn hóa và phương pháp khởi tạo (UCI #697)",
        y=1.02,
    )
    fig.tight_layout()
    _save_or_close(fig, output_path)


def run_sensitivity(
    k_scaler_values: Sequence[int] = range(2, 11),
    k_init_values: Sequence[int] = (2, 3, 4, 5, 6),
    n_seeds: int = 10,
    random_state: int | None = RANDOM_STATE,
    data_dir: Path = DATA_PROCESSED,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chạy toàn bộ thực nghiệm độ nhạy T10, xuất CSV và biểu đồ ``init_comparison.png``.

    Đầu vào:
        k_scaler_values: Dải K so sánh ``z-score`` vs ``min-max``.
        k_init_values: Dải K so sánh ``random`` vs ``kmeans++``.
        n_seeds: Số seed cố định cho phần ``n_init=1``.
        random_state: Seed tái lập.
        data_dir: Thư mục chứa dữ liệu đã xử lý.
        figures_dir: Thư mục lưu hình ảnh.

    Đầu ra:
        Bộ đôi DataFrame ``(df_all, df_drivers)``.
    """
    X_zscore, _ = load_scaled_X("zscore", data_dir=data_dir)
    X_minmax, df_raw = load_scaled_X("minmax", data_dir=data_dir)
    raw_path = Path(data_dir) / "features_raw.csv"
    if raw_path.is_file():
        df_raw = pd.read_csv(raw_path)

    df_scalers = compare_scalers(
        X_zscore,
        X_minmax,
        k_values=k_scaler_values,
        n_init=10,
        random_state=random_state,
    )
    df_init_z = compare_inits(
        X_zscore,
        "zscore",
        k_values=k_init_values,
        n_seeds=n_seeds,
        random_state=random_state,
    )
    df_init_m = compare_inits(
        X_minmax,
        "minmax",
        k_values=k_init_values,
        n_seeds=n_seeds,
        random_state=random_state,
    )
    df_all = pd.concat([df_scalers, df_init_z, df_init_m], ignore_index=True)

    df_drivers = inspect_small_cluster_drivers(
        X_zscore,
        X_minmax,
        df_raw,
        k_candidates=(3, 4),
        n_init=10,
        random_state=random_state,
    )

    out_data_dir = Path(data_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(
        out_data_dir / "scaler_init_comparison.csv",
        index=False,
        float_format="%.6f",
    )
    plot_init_and_scaler_comparison(
        df_all,
        output_path=Path(figures_dir) / "init_comparison.png",
    )
    return df_all, df_drivers


def main() -> int:
    """Chạy thực nghiệm T10 và in đầy đủ bảng đối chiếu ra màn hình."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    df_all, df_drivers = run_sensitivity(random_state=RANDOM_STATE)

    print(f"=== T10A. SO SANH CHUAN HOA z-score VS min-max (K=2..10, RANDOM_STATE={RANDOM_STATE}) ===")
    sc_df = df_all[df_all["experiment_type"] == "scaler_comparison"]
    print(f"{'K':>2} | {'Sil(z)':>7} {'Sil(mm)':>8} | {'DBI(z)':>7} {'DBI(mm)':>8} | {'MinSz(z/mm)':>13} | {'ARI(z,mm)':>9}")
    print("-" * 70)
    for k_val in sorted(sc_df["k"].unique()):
        rz = sc_df[(sc_df["k"] == k_val) & (sc_df["scaler"] == "zscore")].iloc[0]
        rm = sc_df[(sc_df["k"] == k_val) & (sc_df["scaler"] == "minmax")].iloc[0]
        min_pair = f"{int(rz['min_cluster_size'])} / {int(rm['min_cluster_size'])}"
        print(
            f"{int(k_val):>2d} | {rz['silhouette']:>7.4f} {rm['silhouette']:>8.4f} | "
            f"{rz['davies_bouldin']:>7.4f} {rm['davies_bouldin']:>8.4f} | "
            f"{min_pair:>13} | {rz['ari_vs_other']:>9.4f}"
        )

    print("\n=== T10B. HO SO CUM NHO NHAT TAI K=3, 4 (KIEM TRA noeval_2nd & grade==0) ===")
    print(
        f"{'K':>2} {'Scaler':>7} | {'Size (pct%)':>13} | {'noeval1':>7} {'noeval2':>7} {'max_ne2':>7} | "
        f"{'gr1_mu':>6} {'gr2_mu':>6} | {'g1==0%':>6} {'g2==0%':>6}"
    )
    print("-" * 86)
    for _, r in df_drivers.iterrows():
        sz_str = f"{int(r['size'])} ({r['pct']:.2f}%)"
        print(
            f"{int(r['k']):>2d} {r['scaler']:>7} | {sz_str:>13} | "
            f"{r['noeval_1st_mean']:>7.3f} {r['noeval_2nd_mean']:>7.3f} {r['noeval_2nd_max']:>7.3f} | "
            f"{r['grade_1st_mean']:>6.2f} {r['grade_2nd_mean']:>6.2f} | "
            f"{r['grade_zero_1st_pct']:>5.1f}% {r['grade_zero_2nd_pct']:>5.1f}%"
        )

    print("\n=== T10C. SO SANH KHOI TAO random VS kmeans++ (z-score, K=2..6) ===")
    n1_df = df_all[(df_all["experiment_type"] == "init_comparison_n1") & (df_all["scaler"] == "zscore")]
    n10_df = df_all[(df_all["experiment_type"] == "init_comparison_n10") & (df_all["scaler"] == "zscore")]
    print(
        f"{'K':>2} | {'J_mean+-std (rand, n1)':>22} | {'J_mean+-std (k++, n1)':>22} | "
        f"{'Iter(r/k++)':>11} | {'ARI(n10)':>8}"
    )
    print("-" * 78)
    for k_val in sorted(n1_df["k"].unique()):
        rr = n1_df[(n1_df["k"] == k_val) & (n1_df["init"] == "random")].iloc[0]
        rk = n1_df[(n1_df["k"] == k_val) & (n1_df["init"] == "kmeans++")].iloc[0]
        r10 = n10_df[(n10_df["k"] == k_val) & (n10_df["init"] == "kmeans++")].iloc[0]
        j_rand = f"{rr['inertia_mean']:.1f} +- {rr['inertia_std']:.1f}"
        j_kpp = f"{rk['inertia_mean']:.1f} +- {rk['inertia_std']:.1f}"
        it_str = f"{rr['n_iter_mean']:.1f}/{rk['n_iter_mean']:.1f}"
        print(f"{int(k_val):>2d} | {j_rand:>22} | {j_kpp:>22} | {it_str:>11} | {r10['ari_vs_other']:>8.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
