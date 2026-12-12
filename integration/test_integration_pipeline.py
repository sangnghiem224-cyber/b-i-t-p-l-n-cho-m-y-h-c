import numpy as np
import pytest
from scipy.optimize import minimize

from integration.pipeline import (
    add_intercept,
    choose_k,
    fit_logistic,
    fit_standardizer,
    make_data,
    per_sample_log_loss,
    predict_proba,
    project,
    run_pipeline,
    train_test_split,
)
from chapters.ch2_vector_spaces.src.vector_spaces import pca


@pytest.fixture(scope="module")
def result():
    return run_pipeline()


def _scipy_logistic(S, y, lam):
    A = add_intercept(S)

    def loss(w):
        z = A @ w
        return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * (w @ w)

    return minimize(loss, np.zeros(A.shape[1]), method="BFGS", tol=1e-12).x


def _prepared():
    X, y = make_data()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y)
    sc = fit_standardizer(X_tr)
    Z_tr = sc.transform(X_tr)
    return Z_tr, y_tr, sc, X_te, y_te


def test_reproducible():
    a, b = run_pipeline(), run_pipeline()
    assert np.array_equal(a.w_mle, b.w_mle) and a.accuracy_map == b.accuracy_map


def test_split_is_disjoint_and_sized():
    X, y = make_data(100)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, 0.3)
    assert len(X_te) == 30 and len(X_tr) == 70
    rows_tr = {tuple(r) for r in X_tr}
    assert not any(tuple(r) in rows_tr for r in X_te)      # không rò rỉ


def test_standardizer_uses_train_statistics_only():
    Z_tr, _, sc, X_te, _ = _prepared()
    assert Z_tr.mean(axis=0) == pytest.approx(0, abs=1e-12)
    assert Z_tr.std(axis=0, ddof=1) == pytest.approx(1, abs=1e-12)
    assert abs(sc.transform(X_te).mean()) > 1e-6            # test KHÔNG có trung bình đúng 0


def test_pca_choose_k_meets_target():
    Z_tr, *_ = _prepared()
    k, ratio = choose_k(Z_tr, 0.80)
    assert ratio.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.cumsum(ratio)[k - 1] >= 0.80
    assert k == 1 or np.cumsum(ratio)[k - 2] < 0.80          # k nhỏ nhất


def test_project_train_equals_pca_scores():
    Z_tr, *_ = _prepared()
    fit = pca(Z_tr, 2)
    assert project(Z_tr, fit) == pytest.approx(fit.scores, abs=1e-10)


@pytest.mark.parametrize("lam", [0.0, 0.05])
def test_newton_and_gd_match_scipy_oracle(lam):
    Z_tr, y_tr, *_ = _prepared()
    S = pca(Z_tr, 2).scores
    oracle = _scipy_logistic(S, y_tr, lam)
    newton_fit = fit_logistic(S, y_tr, lam, "newton")
    gd_fit = fit_logistic(S, y_tr, lam, "gd")
    assert newton_fit.converged and gd_fit.converged
    assert newton_fit.x == pytest.approx(oracle, abs=1e-6)
    assert gd_fit.x == pytest.approx(oracle, abs=1e-4)


def test_map_shrinks_weights(result):
    assert np.linalg.norm(result.w_map[1:]) < np.linalg.norm(result.w_mle[1:])


def test_class_prior_map_between_mle_and_half(result):
    lo, hi = sorted((result.prior_mle, 0.5))
    assert lo <= result.prior_map <= hi


def test_model_beats_majority_baseline(result):
    lower, upper = result.accuracy_ci_map
    assert lower > result.baseline_accuracy                  # khoảng tin cậy loại trừ cơ sở
    assert lower <= result.accuracy_map <= upper


def test_log_loss_ci_contains_mean(result):
    lo, hi = result.log_loss_ci_map
    assert lo < result.log_loss_map < hi
    assert result.log_loss_map < np.log(2)                   # tốt hơn đoán 0,5


def test_probabilities_are_valid_and_stable():
    p = predict_proba(np.array([[1e6, -1e6]]), np.array([0.0, 1.0, 1.0]))
    assert np.all(np.isfinite(p)) and 0 <= p[0] <= 1
    assert per_sample_log_loss(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == pytest.approx(
        [27.631021, 27.631021], rel=1e-6)                    # được cắt, không ra inf


def test_invalid_inputs():
    with pytest.raises(ValueError):
        make_data(5)
    with pytest.raises(ValueError):
        train_test_split(*make_data(50), test_fraction=1.5)
    with pytest.raises(ValueError):
        fit_standardizer(np.column_stack([np.ones(10), np.arange(10.0)]))
    with pytest.raises(ValueError):
        fit_logistic(np.zeros((4, 1)), np.zeros(4), 0.0, "bfgs")
