"""Kiểm thử đơn vị cho pipeline thực nghiệm chọn số cụm K (T09)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import RANDOM_STATE
from src.features import FEATURE_COLS_MAIN, MinMaxScaler, ZScoreScaler
from src.run_experiments import evaluate_k_range, load_scaled_X
from src.run_sensitivity import (
    compare_inits,
    compare_scalers,
    plot_init_and_scaler_comparison,
)
from src.run_stability import evaluate_stability, plot_stability_ari
from src.synthetic_data import generate_synthetic_clusters
from src.visualize import plot_elbow, plot_k_selection_metrics


def test_evaluate_k_range_returns_expected_columns_and_valid_metrics() -> None:
    """Kiểm tra evaluate_k_range xuất đủ cột, J không tăng và các chỉ số hợp lệ."""
    X, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=35,
        n_clusters=3,
        n_features=7,
        cluster_std=0.7,
        random_state=RANDOM_STATE,
    )
    df = evaluate_k_range(
        X,
        k_values=range(2, 6),
        init="kmeans++",
        n_init=5,
        random_state=RANDOM_STATE,
    )

    expected_cols = {
        "k",
        "inertia",
        "inertia_drop_pct",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "n_iter",
        "min_cluster_size",
        "max_cluster_size",
        "min_cluster_pct",
        "max_cluster_pct",
    }
    assert expected_cols.issubset(df.columns)
    assert df["k"].tolist() == [2, 3, 4, 5]
    assert np.isnan(df.loc[0, "inertia_drop_pct"])

    inertias = df["inertia"].to_numpy()
    assert np.all(inertias[1:] <= inertias[:-1] + 1e-6)
    assert np.all((df["silhouette"] >= -1.0) & (df["silhouette"] <= 1.0))
    assert np.all(df["davies_bouldin"] >= 0.0)
    assert np.all(df["calinski_harabasz"] >= 0.0)
    assert np.all(df["min_cluster_size"] >= 1)
    assert np.all(df["max_cluster_size"] <= X.shape[0])
    assert df.loc[df["silhouette"].idxmax(), "k"] == 3


def test_evaluate_k_range_reproducible() -> None:
    """Kiểm tra cùng RANDOM_STATE cho bảng kết quả giống hệt nhau."""
    X, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=30,
        n_clusters=3,
        n_features=7,
        cluster_std=0.75,
        random_state=RANDOM_STATE,
    )
    df1 = evaluate_k_range(X, k_values=range(2, 5), n_init=5, random_state=RANDOM_STATE)
    df2 = evaluate_k_range(X, k_values=range(2, 5), n_init=5, random_state=RANDOM_STATE)
    pd.testing.assert_frame_equal(df1, df2)


def test_plot_elbow_and_metrics_save_nonempty_pngs(tmp_path: Path) -> None:
    """Kiểm tra plot_elbow và plot_k_selection_metrics lưu được ảnh PNG hợp lệ."""
    k_vals = [2, 3, 4, 5]
    inertias = [1200.0, 520.0, 410.0, 360.0]
    silhouettes = [0.45, 0.62, 0.50, 0.41]
    dbis = [0.95, 0.58, 0.88, 1.12]
    chs = [180.0, 490.0, 380.0, 310.0]

    elbow_path = tmp_path / "elbow_test.png"
    metrics_path = tmp_path / "metrics_test.png"

    plot_elbow(k_vals, inertias, output_path=elbow_path)
    plot_k_selection_metrics(k_vals, silhouettes, dbis, chs, output_path=metrics_path)

    assert elbow_path.is_file() and elbow_path.stat().st_size > 1000
    assert metrics_path.is_file() and metrics_path.stat().st_size > 1000


def test_load_scaled_x_excludes_target_and_uses_7_features(tmp_path: Path) -> None:
    """Kiểm tra load_scaled_X chỉ lấy đúng 7 đặc trưng FEATURE_COLS_MAIN và loại bỏ Target."""
    rng = np.random.default_rng(RANDOM_STATE)
    data = {col: rng.normal(0.0, 1.0, size=12) for col in FEATURE_COLS_MAIN}
    data["Target"] = ["Graduate", "Dropout", "Enrolled"] * 4
    data["Course"] = [9500] * 12
    csv_path = tmp_path / "features_zscore.csv"
    pd.DataFrame(data).to_csv(csv_path, index=False)

    X, df = load_scaled_X(scaler="zscore", data_dir=tmp_path)
    assert X.shape == (12, 7)
    assert X.dtype == np.float64
    assert np.isfinite(X).all()
    assert "Target" in df.columns

    with pytest.raises(ValueError, match="scaler"):
        load_scaled_X(scaler="robust", data_dir=tmp_path)


def test_compare_scalers_returns_ari_and_metrics() -> None:
    """Kiểm tra compare_scalers trả về đủ dòng cho z-score/min-max và ARI hợp lệ."""
    X_raw, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=30,
        n_clusters=3,
        n_features=7,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    X_z = ZScoreScaler().fit_transform(X_raw)
    X_mm = MinMaxScaler().fit_transform(X_raw)

    df = compare_scalers(X_z, X_mm, k_values=(2, 3, 4), n_init=4, random_state=RANDOM_STATE)
    assert len(df) == 6
    assert set(df["experiment_type"]) == {"scaler_comparison"}
    assert set(df["scaler"]) == {"zscore", "minmax"}
    assert np.all((df["ari_vs_other"] >= -1.0) & (df["ari_vs_other"] <= 1.0))
    for k_val in (2, 3, 4):
        sub = df[df["k"] == k_val]
        assert sub["ari_vs_other"].nunique() == 1


def test_compare_inits_returns_random_and_kmeanspp_stats() -> None:
    """Kiểm tra compare_inits tính đủ thống kê n_init=1 (nhiều seed) và n_init=10."""
    X_raw, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=25,
        n_clusters=3,
        n_features=7,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    X_z = ZScoreScaler().fit_transform(X_raw)

    df = compare_inits(
        X_z,
        scaler_name="zscore",
        k_values=(2, 3),
        n_seeds=4,
        random_state=RANDOM_STATE,
    )
    assert len(df) == 8
    assert set(df["experiment_type"]) == {"init_comparison_n1", "init_comparison_n10"}
    n1_rows = df[df["experiment_type"] == "init_comparison_n1"]
    assert np.all(n1_rows["inertia_min"] <= n1_rows["inertia_mean"] + 1e-9)
    assert np.all(n1_rows["inertia_mean"] <= n1_rows["inertia_max"] + 1e-9)
    assert np.all(n1_rows["inertia_std"] >= 0.0)


def test_plot_init_and_scaler_comparison_saves_png(tmp_path: Path) -> None:
    """Kiểm tra hàm vẽ biểu đồ độ nhạy T10 lưu được tệp PNG hợp lệ."""
    X_raw, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=25,
        n_clusters=3,
        n_features=7,
        cluster_std=0.8,
        random_state=RANDOM_STATE,
    )
    X_z = ZScoreScaler().fit_transform(X_raw)
    X_mm = MinMaxScaler().fit_transform(X_raw)

    df_s = compare_scalers(X_z, X_mm, k_values=(2, 3, 4), n_init=4, random_state=RANDOM_STATE)
    df_i = compare_inits(X_z, "zscore", k_values=(2, 3), n_seeds=3, random_state=RANDOM_STATE)
    df_all = pd.concat([df_s, df_i], ignore_index=True)

    out_png = tmp_path / "init_comparison_test.png"
    plot_init_and_scaler_comparison(df_all, output_path=out_png)
    assert out_png.is_file() and out_png.stat().st_size > 1000


def test_evaluate_stability_returns_expected_methods_and_bounds() -> None:
    """Kiểm tra evaluate_stability tính đủ multi_seed và subsample_80_20 trong miền hợp lệ."""
    X_raw, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=25,
        n_clusters=3,
        n_features=7,
        cluster_std=0.75,
        random_state=RANDOM_STATE,
    )
    X_z = ZScoreScaler().fit_transform(X_raw)
    X_mm = MinMaxScaler().fit_transform(X_raw)

    df = evaluate_stability(
        X_z,
        X_mm,
        k_seed_values=(2, 3),
        k_sub_values=(2, 3),
        n_runs=3,
        n_subsamples=3,
        n_init=3,
        random_state=RANDOM_STATE,
    )
    assert len(df) == 8
    assert set(df["method"]) == {"multi_seed", "subsample_80_20"}
    assert set(df["scaler"]) == {"zscore", "minmax"}
    assert np.all((df["mean_ari"] >= -1.0) & (df["mean_ari"] <= 1.0))
    assert np.all(df["min_ari"] <= df["mean_ari"] + 1e-12)
    assert np.all(df["mean_ari"] <= df["max_ari"] + 1e-12)
    assert np.all(df["std_ari"] >= 0.0)


def test_plot_stability_ari_saves_png(tmp_path: Path) -> None:
    """Kiểm tra hàm vẽ biểu đồ độ ổn định T11 lưu được tệp PNG hợp lệ."""
    X_raw, _, _ = generate_synthetic_clusters(
        n_samples_per_cluster=25,
        n_clusters=3,
        n_features=7,
        cluster_std=0.75,
        random_state=RANDOM_STATE,
    )
    X_z = ZScoreScaler().fit_transform(X_raw)
    X_mm = MinMaxScaler().fit_transform(X_raw)

    df_stab = evaluate_stability(
        X_z,
        X_mm,
        k_seed_values=(2, 3),
        k_sub_values=(2, 3),
        n_runs=3,
        n_subsamples=3,
        n_init=3,
        random_state=RANDOM_STATE,
    )
    out_png = tmp_path / "stability_ari_test.png"
    plot_stability_ari(df_stab, output_path=out_png)
    assert out_png.is_file() and out_png.stat().st_size > 1000
