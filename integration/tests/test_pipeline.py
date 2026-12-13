"""Kiểm thử mini-pipeline C1: mỗi khâu đối chiếu với một đường tính độc lập."""
import numpy as np
import pytest
from scipy.optimize import minimize

from integration.pipeline import (
    COV,
    MU0,
    MU1,
    bayes_accuracy,
    evaluate,
    fit_pipeline,
    fit_standardizer,
    make_dataset,
    run,
    split,
)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(2026)
    X, y = make_dataset(150, rng)
    return split(X, y, 0.3, rng)


def test_dataset_has_requested_moments():
    X, y = make_dataset(40_000, np.random.default_rng(3))
    for c, mu in ((0, MU0), (1, MU1)):
        part = X[y == c]
        assert np.allclose(part.mean(axis=0), mu, atol=0.05 * np.sqrt(np.diag(COV)).max())
        # So tương quan (không thứ nguyên) và phương sai theo sai số tương đối: hiệp phương sai giữa
        # đặc trưng σ = 1 và σ = 40 có sai số mẫu cỡ 40/√n ≈ 0,2 nên không dùng atol chung được.
        sd = np.sqrt(np.diag(COV))
        assert np.allclose(np.corrcoef(part, rowvar=False), COV / np.outer(sd, sd), atol=0.03)
        assert np.allclose(part.var(axis=0, ddof=1), sd**2, rtol=0.05)


def test_standardizer_uses_training_set_only(data):
    X_tr, _, X_te, _ = data
    scaler = fit_standardizer(X_tr)
    assert np.allclose(scaler.mean, X_tr.mean(axis=0))
    assert np.allclose(scaler.std, X_tr.std(axis=0, ddof=1))
    Z = scaler.transform(X_tr)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(Z.std(axis=0, ddof=1), 1)
    # Thay đổi tập kiểm tra không được làm thay đổi tham số đã fit (không rò rỉ dữ liệu, R6).
    model_a = fit_pipeline(X_tr, data[1])
    assert np.array_equal(model_a.scaler.mean, fit_standardizer(X_tr).mean)
    assert X_te.shape[1] == X_tr.shape[1]


def test_constant_feature_rejected():
    X = np.ones((10, 3))
    X[:, 0] = np.arange(10)
    with pytest.raises(ValueError):
        fit_standardizer(X)


def test_pca_matches_numpy_eigh(data):
    X_tr, y_tr, _, _ = data
    model = fit_pipeline(X_tr, y_tr, k=2)
    Z = model.scaler.transform(X_tr)
    values, vectors = np.linalg.eigh(np.cov(Z, rowvar=False))
    top = vectors[:, ::-1][:, :2]
    assert np.allclose(np.abs(np.sum(top * model.components, axis=0)), 1, atol=1e-8)
    assert np.allclose(model.explained_ratio, values[::-1][:2] / values.sum(), atol=1e-10)


@pytest.mark.parametrize("lam", [0.0, 0.05])
def test_logistic_weights_match_scipy(data, lam):
    X_tr, y_tr, _, _ = data
    model = fit_pipeline(X_tr, y_tr, k=2, lam=lam)
    assert model.converged
    F = model.features(X_tr)

    def nll(w):
        z = F @ w
        return np.mean(np.logaddexp(0, z) - y_tr * z) + 0.5 * lam * w @ w

    reference = minimize(nll, np.zeros(3), method="BFGS", options={"gtol": 1e-10}).x
    assert np.allclose(model.w, reference, atol=1e-5)


def test_map_shrinks_weights(data):
    X_tr, y_tr, _, _ = data
    w_mle = fit_pipeline(X_tr, y_tr, lam=0.0).w
    w_map = fit_pipeline(X_tr, y_tr, lam=0.05).w
    assert np.linalg.norm(w_map) < np.linalg.norm(w_mle)


def test_bayes_accuracy_matches_monte_carlo():
    X, y = make_dataset(100_000, np.random.default_rng(11))
    w = np.linalg.solve(COV, MU1 - MU0)
    rule = ((X - (MU0 + MU1) / 2) @ w > 0).astype(float)
    assert abs(np.mean(rule == y) - bayes_accuracy()) < 0.005


def test_pipeline_approaches_bayes_with_large_training_set():
    X, y = make_dataset(10_000, np.random.default_rng(1))
    X_big, y_big = make_dataset(50_000, np.random.default_rng(2))
    model = fit_pipeline(X, y, k=4, tolerance=1e-6)
    accuracy = evaluate(model, X_big, y_big)[0] / len(y_big)
    assert bayes_accuracy() - 0.01 < accuracy <= bayes_accuracy() + 0.005


def test_run_reports_intervals_containing_true_accuracy():
    res = run(fresh=40_000)
    for name in ("mle", "map"):
        r = res[name]
        lo, hi = r["wilson"]
        assert lo <= r["test_correct"] / r["test_n"] <= hi
        assert lo <= r["true_acc"] <= hi
        assert r["true_acc"] <= res["bayes"] + 0.005
