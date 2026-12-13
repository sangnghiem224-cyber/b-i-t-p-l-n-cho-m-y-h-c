"""Phần C1: mini-pipeline nối các chương thành một luồng ML nhỏ.

Dữ liệu (Ch4, Cholesky Ch2) -> chuẩn hóa (Ch6, chỉ fit trên tập huấn luyện)
-> PCA (Ch2, Jacobi) -> hồi quy logistic bằng gradient descent (Ch3 + Ch5)
-> ước lượng tham số MLE (lam = 0) và MAP (tiên nghiệm Gauss) -> độ chính xác
kèm khoảng tin cậy cho tỷ lệ (Ch6).

Chạy demo từ thư mục gốc: python -m integration.pipeline
"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from chapters.ch2_vector_spaces.src.vector_spaces import pca
from chapters.ch3_matrix_calculus.src.matrix_calculus import logistic_gradient, logistic_loss
from chapters.ch4_probability.src.probability import sample_multivariate_normal
from chapters.ch5_optimization.src.optimization import gradient_descent
from chapters.ch6_estimation.src.estimation import proportion_interval, vector_summary

Array = NDArray[np.float64]

# Hai lớp chuẩn cùng ma trận hiệp phương sai, 4 đặc trưng có tương quan và thang đo khác nhau.
MU0 = np.array([0.0, 0.0, 0.0, 0.0])
MU1 = np.array([1.2, 2.0, 0.0, 30.0])
SCALE = np.array([1.0, 2.0, 0.5, 40.0])                 # độ lệch chuẩn từng đặc trưng
CORR = np.array([[1.0, 0.5, 0.2, 0.0],
                 [0.5, 1.0, 0.3, 0.1],
                 [0.2, 0.3, 1.0, 0.0],
                 [0.0, 0.1, 0.0, 1.0]])
COV = CORR * np.outer(SCALE, SCALE)


def make_dataset(n_per_class: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Sinh n_per_class điểm mỗi lớp bằng bộ sinh chuẩn nhiều chiều của Chương 4."""
    X0 = sample_multivariate_normal(MU0, COV, n_per_class, rng)
    X1 = sample_multivariate_normal(MU1, COV, n_per_class, rng)
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(n_per_class), np.ones(n_per_class)]
    order = rng.permutation(len(y))
    return X[order], y[order]


def bayes_accuracy() -> float:
    """Độ chính xác tốt nhất có thể: Φ(Δ/2), Δ là khoảng cách Mahalanobis giữa hai tâm."""
    diff = MU1 - MU0
    delta = np.sqrt(diff @ np.linalg.solve(COV, diff))
    return float(norm.cdf(delta / 2))


@dataclass(frozen=True)
class Standardizer:
    mean: Array
    std: Array

    def transform(self, X: Array) -> Array:
        return (np.asarray(X, dtype=float) - self.mean) / self.std


def fit_standardizer(X_train: Array) -> Standardizer:
    """Trung bình và độ lệch chuẩn hiệu chỉnh (S') của Chương 6, chỉ tính trên tập huấn luyện."""
    mean, cov = vector_summary(X_train, corrected=True)
    std = np.sqrt(np.diag(cov))
    if np.any(std == 0):
        raise ValueError("Có đặc trưng không đổi trên tập huấn luyện, không chuẩn hóa được")
    return Standardizer(mean, std)


@dataclass(frozen=True)
class FittedPipeline:
    scaler: Standardizer
    pca_mean: Array
    components: Array            # (d, k)
    explained_ratio: Array       # (k,) tỉ lệ phương sai giải thích
    w: Array                     # (k + 1,) hệ số chặn + hệ số
    iterations: int
    converged: bool

    def features(self, X: Array) -> Array:
        scores = (self.scaler.transform(X) - self.pca_mean) @ self.components
        return np.column_stack([np.ones(len(scores)), scores])

    def predict(self, X: Array) -> Array:
        return (self.features(X) @ self.w > 0).astype(float)


def fit_pipeline(X_train: Array, y_train: Array, k: int = 2, lam: float = 0.0,
                 tolerance: float = 1e-8) -> FittedPipeline:
    """Fit chuẩn hóa -> PCA -> logistic (lam = 0: MLE, lam > 0: MAP với w ~ N(0, I/(n lam)))."""
    scaler = fit_standardizer(X_train)
    Z = scaler.transform(X_train)
    result = pca(Z, k)
    total = np.trace(np.cov(Z, rowvar=False))
    F = np.column_stack([np.ones(len(Z)), result.scores])
    opt = gradient_descent(lambda w: logistic_loss(w, F, y_train, lam),
                           lambda w: logistic_gradient(w, F, y_train, lam),
                           np.zeros(k + 1), schedule="backtracking",
                           tolerance=tolerance, max_iter=20_000)
    return FittedPipeline(scaler, result.mean, result.components,
                          result.explained_variance / total, opt.x, opt.iterations, opt.converged)


def evaluate(model: FittedPipeline, X: Array, y: Array) -> tuple[int, int]:
    """Trả (số dự đoán đúng, số mẫu)."""
    return int(np.sum(model.predict(X) == y)), len(y)


def split(X: Array, y: Array, test_fraction: float, rng: np.random.Generator):
    idx = rng.permutation(len(y))
    n_test = int(round(test_fraction * len(y)))
    test, train = idx[:n_test], idx[n_test:]
    return X[train], y[train], X[test], y[test]


def run(seed: int = 2026, n_per_class: int = 150, k: int = 2, lam_map: float = 0.05,
        fresh: int = 200_000) -> dict:
    rng = np.random.default_rng(seed)
    X, y = make_dataset(n_per_class, rng)
    X_tr, y_tr, X_te, y_te = split(X, y, 0.3, rng)
    out = {"n_train": len(y_tr), "n_test": len(y_te), "bayes": bayes_accuracy()}
    for name, lam in (("mle", 0.0), ("map", lam_map)):
        model = fit_pipeline(X_tr, y_tr, k, lam)
        correct, n = evaluate(model, X_te, y_te)
        X_big, y_big = make_dataset(fresh // 2, np.random.default_rng(seed + 1))
        out[name] = {
            "w": model.w, "iterations": model.iterations, "converged": model.converged,
            "explained": model.explained_ratio,
            "train_acc": evaluate(model, X_tr, y_tr)[0] / len(y_tr),
            "test_correct": correct, "test_n": n,
            "wilson": proportion_interval(correct, n, method="wilson"),
            "wald": proportion_interval(correct, n, method="wald"),
            "true_acc": evaluate(model, X_big, y_big)[0] / len(y_big),
        }
    return out


def coverage(repeats: int = 200, seed: int = 7, n_per_class: int = 150) -> tuple[float, float]:
    """Tỉ lệ lần khoảng 95% (Wilson, Wald) chứa độ chính xác thật của mô hình đã huấn luyện."""
    hits = np.zeros(2)
    big_X, big_y = make_dataset(50_000, np.random.default_rng(seed - 1))
    for r in range(repeats):
        rng = np.random.default_rng(seed + 1000 + r)
        X, y = make_dataset(n_per_class, rng)
        X_tr, y_tr, X_te, y_te = split(X, y, 0.3, rng)
        model = fit_pipeline(X_tr, y_tr, 2, 0.0, tolerance=1e-6)
        truth = evaluate(model, big_X, big_y)[0] / len(big_y)
        correct, n = evaluate(model, X_te, y_te)
        for j, method in enumerate(("wilson", "wald")):
            lo, hi = proportion_interval(correct, n, method=method)
            hits[j] += lo <= truth <= hi
    return tuple(hits / repeats)


if __name__ == "__main__":
    from pathlib import Path

    import matplotlib.pyplot as plt

    res = run()
    print(f"Tập huấn luyện {res['n_train']} điểm, tập kiểm tra {res['n_test']} điểm")
    print(f"Độ chính xác Bayes (giới hạn lý thuyết): {res['bayes']:.4f}")
    for name in ("mle", "map"):
        r = res[name]
        print(f"[{name.upper()}] w = {np.round(r['w'], 5)}, {r['iterations']} vòng GD, hội tụ {r['converged']}")
        print(f"    PCA giữ {np.round(r['explained'], 4)} phương sai, tổng {r['explained'].sum():.4f}")
        print(f"    train {r['train_acc']:.4f}; test {r['test_correct']}/{r['test_n']} = "
              f"{r['test_correct'] / r['test_n']:.4f}")
        print(f"    KTC 95% Wilson ({r['wilson'][0]:.4f}; {r['wilson'][1]:.4f}), "
              f"Wald ({r['wald'][0]:.4f}; {r['wald'][1]:.4f})")
        print(f"    Độ chính xác thật trên 200.000 điểm mới: {r['true_acc']:.4f}")
    cw, cd = coverage()
    print(f"Độ phủ KTC 95% qua 200 lần lặp: Wilson {cw:.3f}, Wald {cd:.3f}")

    rng = np.random.default_rng(2026)
    X, y = make_dataset(150, rng)
    X_tr, y_tr, X_te, y_te = split(X, y, 0.3, rng)
    model = fit_pipeline(X_tr, y_tr, 2, 0.0)
    F = model.features(X_tr)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for c, mk in ((0, "o"), (1, "^")):
        ax.scatter(F[y_tr == c, 1], F[y_tr == c, 2], s=14, marker=mk, alpha=0.7, label=f"lớp {c}")
    xs = np.linspace(F[:, 1].min(), F[:, 1].max(), 50)
    w = model.w
    ax.plot(xs, -(w[0] + w[1] * xs) / w[2], "k-", lw=1.5, label="biên quyết định (MLE)")
    ax.set(xlabel="PC1", ylabel="PC2", title="Dữ liệu huấn luyện sau chuẩn hóa và PCA")
    ax.legend()
    ax.set_ylim(F[:, 2].min() - 0.5, F[:, 2].max() + 0.5)
    out = Path("outputs/integration"); out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out / "pipeline.png", dpi=150)
    print("Đã lưu", out / "pipeline.png")
