"""Cài đặt thuật toán phân cụm K-means và khởi tạo K-means++ thuần NumPy."""

from __future__ import annotations

import numpy as np

from src.config import RANDOM_STATE


def _validate_2d_float_array(X: np.ndarray, name: str = "X") -> np.ndarray:
    """Kiểm tra và chuyển mảng đầu vào sang kiểu ``float64`` 2 chiều hữu hạn."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} phải là mảng 2 chiều, nhận ndim={arr.ndim}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} không được rỗng, nhận shape={arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _squared_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Tính ma trận bình phương khoảng cách Euclid giữa từng điểm trong ``X`` và từng tâm."""
    diff = X[:, None, :] - centers[None, :, :]
    return np.einsum("ijk,ijk->ij", diff, diff)


class KMeansScratch:
    """Mô hình phân cụm K-means tự cài đặt thuần NumPy.

    Thuộc tính chính sau khi huấn luyện:
        cluster_centers_: Mảng tâm cụm kích thước ``(n_clusters, n_features)``.
        labels_: Mảng nhãn cụm kích thước ``(n_samples,)``.
        inertia_: Giá trị hàm mục tiêu J nhỏ nhất trong ``n_init`` lần chạy.
        inertia_history_: Danh sách giá trị hàm mục tiêu J qua từng vòng lặp của lần chạy tốt nhất.
        n_iter_: Số vòng lặp thực tế đến khi hội tụ ở lần chạy tốt nhất.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        init: str | np.ndarray = "kmeans++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = RANDOM_STATE,
    ) -> None:
        """Khởi tạo siêu tham số cho mô hình K-means.

        Đầu vào:
            n_clusters: Số cụm K cần phân chia (>= 1).
            init: ``'random'``, ``'kmeans++'``, hoặc mảng tâm khởi tạo
                kích thước ``(n_clusters, n_features)``.
            n_init: Số lần chạy độc lập với khởi tạo khác nhau để chọn J nhỏ nhất.
            max_iter: Số vòng lặp tối đa trong mỗi lần chạy (>= 1).
            tol: Ngưỡng giảm tối thiểu của hàm mục tiêu J để dừng sớm (>= 0).
            random_state: Seed ngẫu nhiên phục vụ tái lập kết quả.
        """
        if n_clusters < 1:
            raise ValueError(f"n_clusters phải >= 1, nhận {n_clusters}.")
        if n_init < 1:
            raise ValueError(f"n_init phải >= 1, nhận {n_init}.")
        if max_iter < 1:
            raise ValueError(f"max_iter phải >= 1, nhận {max_iter}.")
        if tol < 0.0:
            raise ValueError(f"tol phải >= 0, nhận {tol}.")
        if isinstance(init, str) and init not in {"random", "kmeans++"}:
            raise ValueError(f"init='{init}' không hợp lệ; chỉ hỗ trợ 'random', 'kmeans++' hoặc ndarray.")

        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.inertia_history_: list[float] = []
        self.n_iter_: int = 0

    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Khởi tạo ngẫu nhiên ``n_clusters`` tâm cụm không hoàn lại từ ``X``."""
        indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[indices].copy()

    def _init_kmeanspp(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Khởi tạo tâm cụm theo K-means++ với xác suất tỉ lệ ``D(x)^2``."""
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=np.float64)

        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]

        diff0 = X - centers[0]
        closest_dist_sq = np.einsum("ij,ij->i", diff0, diff0)

        for k in range(1, self.n_clusters):
            total_dist_sq = float(np.sum(closest_dist_sq))
            if total_dist_sq > 0.0:
                probs = closest_dist_sq / total_dist_sq
                next_idx = int(rng.choice(n_samples, p=probs))
            else:
                next_idx = int(rng.integers(0, n_samples))

            centers[k] = X[next_idx]
            diff_k = X - centers[k]
            dist_sq_k = np.einsum("ij,ij->i", diff_k, diff_k)
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq_k)

        return centers

    def _assign_clusters(
        self,
        X: np.ndarray,
        centers: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Gán mỗi mẫu về tâm gần nhất và tính tổng bình phương khoảng cách J."""
        dists_sq = _squared_distances(X, centers)
        labels = np.argmin(dists_sq, axis=1).astype(np.int64)
        min_dists_sq = dists_sq[np.arange(X.shape[0]), labels]
        inertia = float(np.sum(min_dists_sq))
        return labels, min_dists_sq, inertia

    def _update_centers(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        min_dists_sq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Cập nhật tâm cụm theo trung bình mẫu trong cụm và xử lý cụm rỗng.

        Nếu cụm ``k`` không có điểm nào, chọn điểm đang có sai số bình phương
        tới tâm hiện tại lớn nhất làm tâm mới và gán điểm đó vào cụm ``k`` để
        đảm bảo hàm mục tiêu J không tăng.
        """
        n_features = X.shape[1]
        effective_labels = labels.copy()
        available_scores = min_dists_sq.copy()

        for k in range(self.n_clusters):
            if not np.any(effective_labels == k):
                farthest_idx = int(np.argmax(available_scores))
                available_scores[farthest_idx] = -1.0
                effective_labels[farthest_idx] = k

        new_centers = np.empty((self.n_clusters, n_features), dtype=np.float64)
        for k in range(self.n_clusters):
            mask = effective_labels == k
            if np.any(mask):
                new_centers[k] = np.mean(X[mask], axis=0)
            else:
                # Dự phòng khi số điểm phân biệt ít hơn n_clusters
                fallback_idx = int(np.argmax(min_dists_sq))
                new_centers[k] = X[fallback_idx]

        return new_centers, effective_labels

    def _run_single_init(
        self,
        X: np.ndarray,
        init_centers: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, list[float], int]:
        """Thực thi một lần chạy thuật toán Lloyd từ tâm khởi tạo cho trước."""
        centers = init_centers.copy()
        prev_labels: np.ndarray | None = None
        prev_j: float | None = None
        history: list[float] = []
        n_iter = 0

        for step in range(1, self.max_iter + 1):
            labels, min_dists_sq, _ = self._assign_clusters(X, centers)
            if prev_labels is not None and np.array_equal(labels, prev_labels):
                break

            n_iter = step
            new_centers, effective_labels = self._update_centers(X, labels, min_dists_sq)
            diff_update = X - new_centers[effective_labels]
            j_update = float(np.sum(diff_update * diff_update))
            history.append(j_update)

            centers = new_centers
            prev_labels = effective_labels

            if prev_j is not None and (prev_j - j_update) <= self.tol:
                break
            prev_j = j_update

        final_labels, _, final_j = self._assign_clusters(X, centers)
        if not history:
            history.append(final_j)
        elif not np.array_equal(final_labels, prev_labels):
            history.append(final_j)

        return centers, final_labels, final_j, history, n_iter

    def fit(self, X: np.ndarray) -> KMeansScratch:
        """Huấn luyện K-means trên ma trận đặc trưng ``X`` và lưu lịch sử hàm mục tiêu J.

        Đầu vào:
            X: Ma trận đặc trưng số thực kích thước ``(n_samples, n_features)``.

        Đầu ra:
            Chính đối tượng ``self`` đã cập nhật ``cluster_centers_``, ``labels_``,
            ``inertia_``, ``inertia_history_`` và ``n_iter_``.
        """
        arr = _validate_2d_float_array(X, name="X")
        n_samples, n_features = arr.shape
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) không được vượt quá số mẫu ({n_samples})."
            )

        custom_centers: np.ndarray | None = None
        if not isinstance(self.init, str):
            custom_centers = _validate_2d_float_array(self.init, name="init")
            if custom_centers.shape != (self.n_clusters, n_features):
                raise ValueError(
                    f"Mảng init phải có shape={(self.n_clusters, n_features)}, "
                    f"nhận {custom_centers.shape}."
                )

        effective_n_init = 1 if custom_centers is not None else self.n_init
        master_rng = np.random.default_rng(self.random_state)

        best_inertia = np.inf
        best_centers: np.ndarray | None = None
        best_labels: np.ndarray | None = None
        best_history: list[float] = []
        best_n_iter = 0

        for _ in range(effective_n_init):
            if custom_centers is not None:
                init_centers = custom_centers.copy()
            else:
                run_seed = int(master_rng.integers(0, 2**31 - 1))
                run_rng = np.random.default_rng(run_seed)
                if self.init == "kmeans++":
                    init_centers = self._init_kmeanspp(arr, run_rng)
                else:
                    init_centers = self._init_random(arr, run_rng)

            centers, labels, inertia, history, n_iter = self._run_single_init(arr, init_centers)
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
                best_labels = labels
                best_history = history
                best_n_iter = n_iter

        self.cluster_centers_ = best_centers
        self.labels_ = best_labels
        self.inertia_ = float(best_inertia)
        self.inertia_history_ = best_history
        self.n_iter_ = best_n_iter
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Gán nhãn cụm gần nhất cho từng mẫu trong ``X`` theo khoảng cách Euclid bình phương.

        Đầu vào:
            X: Ma trận đặc trưng kích thước ``(n_samples, n_features)``.

        Đầu ra:
            Mảng nhãn cụm số nguyên kích thước ``(n_samples,)``.
        """
        if self.cluster_centers_ is None:
            raise ValueError("KMeansScratch chưa được fit trước khi gọi predict.")
        arr = _validate_2d_float_array(X, name="X")
        if arr.shape[1] != self.cluster_centers_.shape[1]:
            raise ValueError(
                f"Số đặc trưng không khớp: kỳ vọng {self.cluster_centers_.shape[1]}, "
                f"nhận {arr.shape[1]}."
            )
        labels, _, _ = self._assign_clusters(arr, self.cluster_centers_)
        return labels
