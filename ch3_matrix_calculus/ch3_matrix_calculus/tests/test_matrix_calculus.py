"""Kiểm thử Chương 3: (a) tính tay và SymPy, (b) đối chiếu NumPy và các chương khác,
(c) tính chất toán học, (d) ca biên.

Oracle (sympy, np.linalg) chỉ dùng trong file này.
"""
import numpy as np
import pytest
import sympy as sp

from chapters.ch3_matrix_calculus.demo import (
    BASIC_A,
    BASIC_X0,
    BASIC_a,
    BASIC_b,
    RIDGE_LAMBDA,
    basic_matrix_function,
    basic_matrix_gradient,
    lecture_chain_rule,
    lecture_product_rule,
    lecture_quadratic,
    lecture_vector_map,
    lecture_vector_map_gradient,
    ridge_problem,
    smooth_function,
    taylor_errors,
)
from chapters.ch3_matrix_calculus.src.matrix_calculus import (
    DERIVATIVE_TABLE,
    chain_rule,
    grad_det,
    gradient_error_curve,
    hessian_certificate,
    linear_map_gradient,
    logistic_gradient,
    logistic_hessian,
    logistic_loss,
    numerical_gradient,
    numerical_hessian,
    numerical_jacobian,
    product_rule,
    relative_error,
    ridge_gradient,
    ridge_hessian,
    ridge_loss,
    taylor_approximation,
)
from chapters.ch5_optimization.demo import logistic_problem
from chapters.ch6_estimation.demo import regression_example

RNG = np.random.default_rng(42)
LOGISTIC_X = np.array([[-2, 0], [-1, -1], [0, -1], [0, 1], [1, 1], [2, 0]], dtype=float)
LOGISTIC_Y = np.array([0, 0, 1, 0, 1, 1], dtype=float)


# (a) Đề mẫu bài giảng, đối chiếu tính tay và SymPy -------------------------------
def test_lecture_vd7_gradient_hessian_against_sympy():
    x1, x2 = sp.symbols("x1 x2")
    expr = x1**2 - 2 * x1 * x2 + 2 * x2**2
    f, gradient, H = lecture_quadratic()
    for point in ([1.0, 2.0], [-3.0, 0.5], [0.0, 0.0]):
        subs = dict(zip((x1, x2), point))
        exact = np.array([float(sp.diff(expr, v).subs(subs)) for v in (x1, x2)])
        np.testing.assert_allclose(gradient(np.array(point)), exact)
        np.testing.assert_allclose(numerical_gradient(f, point), exact, atol=1e-9)
    np.testing.assert_allclose(np.array(sp.hessian(expr, (x1, x2)), dtype=float), H)
    np.testing.assert_allclose(numerical_hessian(f, [1.0, 2.0]), H, atol=1e-6)
    assert hessian_certificate(H)[0] == "positive_definite"


def test_lecture_vd9_vector_gradient_is_transposed_jacobian():
    x = np.array([1.5, -2.0])
    expected = lecture_vector_map_gradient(x)
    assert expected.shape == (2, 3)                                   # (n, m) theo (3.9)
    np.testing.assert_allclose(numerical_jacobian(lecture_vector_map, x).T, expected, atol=1e-9)


def test_lecture_vd10_product_rule():
    f, grad_f, g, grad_g = lecture_product_rule()
    for x in RNG.normal(size=(5, 2)):
        np.testing.assert_allclose(product_rule(f, grad_f, g, grad_g, x), [4 * x[0], 0.0], atol=1e-12)
        np.testing.assert_allclose(numerical_gradient(lambda v: f(v) @ g(v), x), [4 * x[0], 0.0], atol=1e-8)


def test_lecture_vd11_chain_rule_and_order_matters():
    f, grad_f, g, grad_g = lecture_chain_rule()
    x = np.array([1.0, 2.0, 3.0])
    expected = np.array([[1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(chain_rule(f, grad_f, grad_g, x), expected)
    np.testing.assert_allclose(numerical_jacobian(lambda v: g(f(v)), x).T, expected, atol=1e-9)
    with pytest.raises(ValueError):                                    # ∇g·∇f: (3, 2)·(3, 3) sai chiều
        grad_g(f(x)) @ grad_f(x)


def test_lecture_least_squares_and_frobenius():
    A, b, x = RNG.normal(size=(5, 3)), RNG.normal(size=5), RNG.normal(size=3)
    assert relative_error(numerical_gradient(lambda z: np.sum((A @ z - b) ** 2), x),
                          2 * A.T @ (A @ x - b)) < 1e-6
    X = RNG.normal(size=(3, 4))
    assert relative_error(numerical_gradient(lambda Z: np.sum(Z**2), X), 2 * X) < 1e-6


def test_basic_problem_against_sympy():
    symbols = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"x{i}{j}"))
    A, a, b = sp.Matrix(BASIC_A), sp.Matrix(BASIC_a), sp.Matrix(BASIC_b)
    expr = (symbols.T * A * symbols).trace() + (a.T * symbols * b)[0, 0] + symbols.det()
    subs = {symbols[i, j]: BASIC_X0[i, j] for i in range(3) for j in range(3)}
    exact = np.array([[float(sp.diff(expr, symbols[i, j]).subs(subs)) for j in range(3)]
                      for i in range(3)])
    assert float(expr.subs(subs)) == pytest.approx(basic_matrix_function(BASIC_X0))
    np.testing.assert_allclose(basic_matrix_gradient(BASIC_X0), exact, atol=1e-12)
    np.testing.assert_allclose(exact, [[10, 7, 3], [1, 5, 3], [9, -2, 6]])


# (b) Bảng đạo hàm: công thức đóng so với gradient số; đối chiếu NumPy và Chương 5, 6
@pytest.mark.parametrize("rule", DERIVATIVE_TABLE, ids=lambda r: r.name)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_derivative_table_against_numerical_gradient(rule, seed):
    f, exact, x = rule.instance(np.random.default_rng(seed))
    assert exact.shape == x.shape
    assert relative_error(numerical_gradient(f, x), exact) < 1e-6


def test_table_has_at_least_eight_rules():
    assert len(DERIVATIVE_TABLE) >= 8


def test_grad_det_matches_inverse_formula_and_singular_case():
    X = RNG.normal(size=(4, 4)) + 4 * np.eye(4)
    np.testing.assert_allclose(grad_det(X), np.linalg.det(X) * np.linalg.inv(X).T, rtol=1e-10)
    singular = np.diag([1.0, 0.0])                                    # det = 0 nhưng ∇ det ≠ 0
    np.testing.assert_allclose(grad_det(singular), [[0.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(numerical_gradient(np.linalg.det, singular), grad_det(singular), atol=1e-9)


def test_lecture_det_formula_needs_transpose():
    X = np.array([[1.0, 1.0], [0.0, 1.0]])                           # det X = 1, X không đối xứng
    numeric = numerical_gradient(np.linalg.det, X)
    np.testing.assert_allclose(numeric, [[1.0, 0.0], [-1.0, 1.0]], atol=1e-9)
    np.testing.assert_allclose(grad_det(X), numeric, atol=1e-9)
    assert not np.allclose(numeric, np.linalg.inv(X), atol=1e-3)     # (det X)·X⁻¹ như bài giảng ghi là sai


def test_linear_map_gradient_is_transpose():
    A, x = RNG.normal(size=(4, 3)), RNG.normal(size=3)
    np.testing.assert_allclose(numerical_jacobian(lambda z: A @ z, x), A, atol=1e-9)
    np.testing.assert_allclose(linear_map_gradient(A), A.T)


def test_logistic_matches_chapter5_and_numerical():
    objective, gradient5, hessian5 = logistic_problem()
    for w in ([-2.0, 2.0], [0.3, -0.7], [0.960593, -0.210939]):
        w = np.array(w)
        assert logistic_loss(w, LOGISTIC_X, LOGISTIC_Y, 0.2) == pytest.approx(objective(w))
        np.testing.assert_allclose(logistic_gradient(w, LOGISTIC_X, LOGISTIC_Y, 0.2), gradient5(w))
        np.testing.assert_allclose(logistic_hessian(w, LOGISTIC_X, LOGISTIC_Y, 0.2), hessian5(w))
        assert relative_error(numerical_gradient(objective, w),
                              logistic_gradient(w, LOGISTIC_X, LOGISTIC_Y, 0.2), abs(objective(w))) < 1e-6
        assert relative_error(numerical_hessian(objective, w),
                              logistic_hessian(w, LOGISTIC_X, LOGISTIC_Y, 0.2)) < 1e-6


def test_logistic_extreme_logits_stay_finite():
    w = np.array([500.0, -500.0])
    assert np.isfinite(logistic_loss(w, LOGISTIC_X, LOGISTIC_Y))
    assert np.all(np.isfinite(logistic_gradient(w, LOGISTIC_X, LOGISTIC_Y)))


def test_ols_stationarity_of_chapter6():
    design, y, _, w_mle, _, stationarity = regression_example()
    np.testing.assert_allclose(ridge_gradient(w_mle, design, y), 2 * stationarity)
    assert np.sqrt(np.sum(ridge_gradient(w_mle, design, y) ** 2)) < 1e-10


def test_ridge_problem_gradient_hessian_and_solution():
    X, y, w_star = ridge_problem()
    loss = lambda w: ridge_loss(w, X, y, RIDGE_LAMBDA)                 # noqa: E731
    for w in (np.zeros(3), w_star, RNG.normal(size=3) * 0.1):
        assert relative_error(numerical_gradient(loss, w), ridge_gradient(w, X, y, RIDGE_LAMBDA),
                              abs(loss(w))) < 1e-6
    H = ridge_hessian(X, RIDGE_LAMBDA)
    assert relative_error(numerical_hessian(loss, w_star), H) < 1e-6
    label, L = hessian_certificate(H)
    assert label == "positive_definite"
    np.testing.assert_allclose(L @ L.T, H, rtol=1e-12)
    assert np.all(np.linalg.eigvalsh(H) > 0)
    np.testing.assert_allclose(w_star, np.linalg.solve(X.T @ X + RIDGE_LAMBDA * np.eye(3), X.T @ y),
                               rtol=1e-10)
    assert np.sqrt(np.sum(ridge_gradient(w_star, X, y, RIDGE_LAMBDA) ** 2)) < 1e-9


# (c) Tính chất: bậc sai số theo δ và theo bán kính Taylor -----------------------
def _slope(xs, ys):
    return np.polyfit(np.log(xs), np.log(ys), 1)[0]


def test_error_order_forward_central():
    f, gradient, _, x0 = smooth_function()
    deltas = np.logspace(-4, -2, 5)                                   # vùng sai số cắt cụt chiếm ưu thế
    forward = gradient_error_curve(f, gradient(x0), x0, deltas, "forward")
    central = gradient_error_curve(f, gradient(x0), x0, deltas, "central")
    assert _slope(deltas, forward) == pytest.approx(1.0, abs=0.1)
    assert _slope(deltas, central) == pytest.approx(2.0, abs=0.1)


def test_relative_error_floor_at_stationary_point():
    X, y, w_star = ridge_problem()
    loss = lambda w: ridge_loss(w, X, y, RIDGE_LAMBDA)                 # noqa: E731
    numeric, exact = numerical_gradient(loss, w_star), ridge_gradient(w_star, X, y, RIDGE_LAMBDA)
    assert relative_error(numeric, exact) > 0.5                       # không sàn: chỉ còn nhiễu / nhiễu
    assert relative_error(numeric, exact, abs(loss(w_star))) < 1e-8
    with pytest.raises(ValueError):
        relative_error(numeric, exact, -1.0)


def test_too_small_delta_increases_error():
    f, gradient, _, x0 = smooth_function()
    tiny, good = gradient_error_curve(f, gradient(x0), x0, [1e-13, 1e-5], "central")
    assert good < 1e-9 < tiny


def test_taylor_error_orders():
    rows = taylor_errors(np.logspace(-2.5, -1, 7))
    assert _slope(rows[:, 0], rows[:, 1]) == pytest.approx(2.0, abs=0.15)
    assert _slope(rows[:, 0], rows[:, 2]) == pytest.approx(3.0, abs=0.15)


def test_taylor_exact_for_quadratic():
    f, gradient, H = lecture_quadratic()
    x0, points = np.array([1.0, 2.0]), RNG.normal(size=(6, 2)) * 3
    approx = taylor_approximation(f(x0), gradient(x0), H, x0, points, order=2)
    np.testing.assert_allclose(approx, [f(p) for p in points], atol=1e-12)


def test_numerical_hessian_is_symmetric():
    f, _, hessian, x0 = smooth_function()
    H = numerical_hessian(f, x0)
    np.testing.assert_array_equal(H, H.T)
    assert relative_error(H, hessian(x0)) < 1e-6


# (d) Ca biên -------------------------------------------------------------------
def test_scalar_input_and_int_valued_function():
    np.testing.assert_allclose(numerical_gradient(lambda x: x[0] ** 3, [2.0]), [12.0], rtol=1e-9)
    np.testing.assert_allclose(numerical_gradient(lambda x: int(np.sum(x)) * 0 + 7, [1.0, 2.0]), [0.0, 0.0])


def test_input_not_modified_even_if_f_mutates_its_argument():
    x = np.array([1.0, 0.0, -1.0])
    original = x.copy()

    def nasty(z):
        value = float(z @ z)
        z[:] = 100.0                                                    # f cố tình sửa đối số
        return value

    np.testing.assert_allclose(numerical_gradient(nasty, x), 2 * original, atol=1e-8)
    np.testing.assert_array_equal(x, original)


@pytest.mark.parametrize("bad", [[], [np.nan, 1.0], [np.inf]])
def test_invalid_points_raise(bad):
    with pytest.raises(ValueError):
        numerical_gradient(lambda x: 0.0, bad)


@pytest.mark.parametrize("delta,method", [(0.0, "central"), (-1e-5, "central"), (np.nan, "forward"),
                                          (1e-5, "backward")])
def test_invalid_step_or_method_raise(delta, method):
    with pytest.raises(ValueError):
        numerical_gradient(lambda x: float(x @ x), [1.0], delta, method)


def test_shape_errors():
    with pytest.raises(ValueError):
        numerical_hessian(lambda X: 0.0, np.eye(2))
    with pytest.raises(ValueError):
        ridge_gradient(np.zeros(2), np.ones((4, 3)), np.ones(4))
    with pytest.raises(ValueError):
        relative_error(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError):
        taylor_approximation(0.0, [0.0], None, [0.0], [[1.0]], order=2)


def test_indefinite_hessian_has_no_cholesky():
    label, L = hessian_certificate(np.diag([2.0, -2.0]))               # hàm yên ngựa x² − y²
    assert label == "indefinite" and L is None
