from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chapters.ch1_linear_algebra.src.linear_algebra import matmul
from chapters.ch2_vector_spaces.src.vector_spaces import pca
from chapters.ch3_matrix_calculus.src.matrix_calculus import (
    logistic_gradient,
    logistic_hessian,
    logistic_loss,
)
from chapters.ch5_optimization.src.optimization import gradient_descent, newton
from chapters.ch6_estimation.src.estimation import (
    beta_bernoulli_map,
    mean_interval,
    proportion_interval,
    vector_summary,
)

FEATURES = ("exam_score", "study_hours", "family_income", "absences")


def make_data(n: int = 400, seed: int = 2026) -> tuple[np.ndarray, np.ndarray]:
    if n < 20:
        raise ValueError("at least 20 observations required")
    rng = np.random.default_rng(seed)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    score = 60 + 12 * (0.9 * z1 + 0.3 * rng.standard_normal(n))
    hours = 20 + 5 * (0.8 * z1 + 0.5 * rng.standard_normal(n))
    income = 1.5e7 + 4e6 * (0.9 * z2 + 0.4 * rng.standard_normal(n))
    absences = 5 - 2 * (0.7 * z2 + 0.6 * rng.standard_normal(n))
    X = np.column_stack([score, hours, income, absences])
    p = 1.0 / (1.0 + np.exp(-(0.3 + 1.2 * z1 - 0.8 * z2)))
    y = (rng.random(n) < p).astype(float)
    return X, y


def train_test_split(X: np.ndarray, y: np.ndarray, test_fraction: float = 0.3,
                     seed: int = 7) -> tuple[np.ndarray, ...]:
    if not 0 < test_fraction < 1 or len(X) != len(y):
        raise ValueError("test_fraction must be in (0, 1) and X, y must have the same length")
    order = np.random.default_rng(seed).permutation(len(X))
    n_test = int(round(test_fraction * len(X)))
    test, train = order[:n_test], order[n_test:]
    return X[train], X[test], y[train], y[test]


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean) / self.std


def fit_standardizer(X_train: np.ndarray) -> Standardizer:
    mean, cov = vector_summary(X_train)
    std = np.sqrt(np.diag(cov))
    if np.any(std <= 0):
        raise ValueError("constant feature found, cannot standardize")
    return Standardizer(mean, std)


def choose_k(Z_train: np.ndarray, target: float = 0.80) -> tuple[int, np.ndarray]:
    d = Z_train.shape[1]
    ratio = pca(Z_train, d).explained_variance / d
    k = int(np.searchsorted(np.cumsum(ratio), target) + 1)
    return min(k, d), ratio


def project(Z: np.ndarray, fit) -> np.ndarray:
    return matmul(np.asarray(Z, dtype=float) - fit.mean, fit.components)


def add_intercept(S: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(S)), S])


def fit_logistic(S: np.ndarray, y: np.ndarray, lam: float = 0.0, method: str = "newton"):
    A = add_intercept(S)
    f = lambda w: logistic_loss(w, A, y, lam)
    g = lambda w: logistic_gradient(w, A, y, lam)
    h = lambda w: logistic_hessian(w, A, y, lam)
    w0 = np.zeros(A.shape[1])
    if method == "newton":
        return newton(f, g, h, w0, tolerance=1e-9)
    if method == "gd":
        return gradient_descent(f, g, w0, "backtracking", momentum=0.5,
                                tolerance=1e-7, max_iter=20_000)
    raise ValueError("method must be 'newton' or 'gd'")


def predict_proba(S: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = add_intercept(S) @ w
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def per_sample_log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


@dataclass(frozen=True)
class PipelineResult:
    k: int
    explained_ratio: np.ndarray
    w_mle: np.ndarray
    w_map: np.ndarray
    converged_newton: bool
    converged_gd: bool
    iterations_newton: int
    iterations_gd: int
    prior_mle: float
    prior_map: float
    accuracy_mle: float
    accuracy_map: float
    accuracy_ci_map: tuple[float, float]
    baseline_accuracy: float
    log_loss_mle: float
    log_loss_map: float
    log_loss_ci_map: tuple[float, float]
    n_train: int
    n_test: int


def run_pipeline(n: int = 400, seed: int = 2026, lam_map: float = 0.05,
                 variance_target: float = 0.80, confidence: float = 0.95) -> PipelineResult:
    X, y = make_data(n, seed)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)

    scaler = fit_standardizer(X_tr)
    Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)

    k, ratio = choose_k(Z_tr, variance_target)
    fit = pca(Z_tr, k)
    S_tr, S_te = fit.scores, project(Z_te, fit)

    mle_newton = fit_logistic(S_tr, y_tr, 0.0, "newton")
    mle_gd = fit_logistic(S_tr, y_tr, 0.0, "gd")
    map_newton = fit_logistic(S_tr, y_tr, lam_map, "newton")
    w_mle, w_map = mle_newton.x, map_newton.x

    successes = int(y_tr.sum())
    prior_mle = successes / len(y_tr)
    (prior_map,) = beta_bernoulli_map(successes, len(y_tr), 2.0, 2.0)

    p_mle, p_map = predict_proba(S_te, w_mle), predict_proba(S_te, w_map)
    correct_mle = int(np.sum((p_mle >= 0.5) == (y_te == 1)))
    correct_map = int(np.sum((p_map >= 0.5) == (y_te == 1)))
    ci_acc = proportion_interval(correct_map, len(y_te), confidence)
    loss_map = per_sample_log_loss(p_map, y_te)
    ci_loss = mean_interval(loss_map, confidence)
    baseline = max(y_te.mean(), 1 - y_te.mean())

    return PipelineResult(
        k=k, explained_ratio=ratio, w_mle=w_mle, w_map=w_map,
        converged_newton=mle_newton.converged, converged_gd=mle_gd.converged,
        iterations_newton=len(mle_newton.path) - 1, iterations_gd=len(mle_gd.path) - 1,
        prior_mle=prior_mle, prior_map=float(prior_map),
        accuracy_mle=correct_mle / len(y_te), accuracy_map=correct_map / len(y_te),
        accuracy_ci_map=ci_acc, baseline_accuracy=float(baseline),
        log_loss_mle=float(per_sample_log_loss(p_mle, y_te).mean()),
        log_loss_map=float(loss_map.mean()), log_loss_ci_map=ci_loss,
        n_train=len(y_tr), n_test=len(y_te),
    )


def main() -> None:
    r = run_pipeline()
    f = lambda a: np.array2string(np.asarray(a), precision=4, suppress_small=True)
    print(f"Train/test: {r.n_train}/{r.n_test} observations")
    print(f"PCA: explained variance ratio = {f(r.explained_ratio)}; selected k = {r.k}")
    print(f"Newton: {r.iterations_newton} iters (converged={r.converged_newton}); "
          f"GD momentum: {r.iterations_gd} iters (converged={r.converged_gd})")
    print(f"w_MLE = {f(r.w_mle)}   ||w|| = {np.linalg.norm(r.w_mle):.4f}")
    print(f"w_MAP = {f(r.w_map)}   ||w|| = {np.linalg.norm(r.w_map):.4f}")
    print(f"Class 1 ratio: MLE = {r.prior_mle:.4f}, MAP Beta(2,2) = {r.prior_map:.4f}")
    lo, hi = r.accuracy_ci_map
    print(f"Test accuracy: MLE = {r.accuracy_mle:.3f}, MAP = {r.accuracy_map:.3f}; "
          f"95% Wilson CI (MAP) = [{lo:.3f}, {hi:.3f}]; baseline = {r.baseline_accuracy:.3f}")
    lo, hi = r.log_loss_ci_map
    print(f"Test log-loss: MLE = {r.log_loss_mle:.4f}, MAP = {r.log_loss_map:.4f}; "
          f"95% Student CI (MAP) = [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
cite: 1