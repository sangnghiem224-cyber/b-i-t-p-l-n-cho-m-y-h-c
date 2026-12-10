"""Kiểm thử Chương 4: (a) tính tay và đề mẫu, (b) đối chiếu scipy.stats, math và Chương 6,
(c) tính chất và mô phỏng, (d) ca biên.

Oracle (scipy.stats, math.comb, np.cov) chỉ dùng trong file này.
"""
import math
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
from scipy import stats

from chapters.ch4_probability.demo import (
    BOND_Y,
    FACTORY_DEFECT,
    FACTORY_SHARES,
    PROJECT_A,
    PROJECT_B,
    QUIZ_P,
    QUIZ_QUESTIONS,
    STOCK_BOND,
    STOCK_X,
    STUDENT_QUERY,
    bound_comparison,
    chebyshev_tight,
    medical_test,
    monte_carlo_errors,
    student_data,
    zero_covariance_dependent,
)
from chapters.ch4_probability.src.probability import (
    arrangements,
    bayes_posterior,
    binomial_cdf,
    binomial_pmf,
    chebyshev_bound,
    combinations,
    discrete_summary,
    exponential_cdf,
    exponential_pdf,
    fit_naive_bayes,
    hypergeom_pmf,
    joint_summary,
    leave_one_out_accuracy,
    log_combinations,
    markov_bound,
    min_variance_share,
    mixture_variance,
    most_probable_binomial,
    naive_bayes_posterior,
    normal_cdf,
    normal_pdf,
    permutations,
    poisson_cdf,
    poisson_pmf,
    probability_where,
    running_mean,
    sample_exponential,
    sample_means,
    sample_multivariate_normal,
    sample_uniform,
    simulate_bayes,
    total_probability,
    uniform_cdf,
    uniform_pdf,
)
from chapters.ch6_estimation.src.estimation import vector_summary


# (a) Tính tay và đề mẫu bài giảng --------------------------------------------------
def test_counting_against_math():
    for n in range(0, 25):
        assert permutations(n) == math.factorial(n)
        for k in range(n + 1):
            assert combinations(n, k) == math.comb(n, k)
            assert arrangements(n, k) == math.perm(n, k)
    assert combinations(1000, 500) == math.comb(1000, 500)              # 300 chữ số, không tràn
    assert log_combinations(1000, 500) == pytest.approx(math.log(math.comb(1000, 500)), rel=1e-12)


def test_lecture_vd2_factories():
    evidence = total_probability(FACTORY_SHARES, FACTORY_DEFECT)
    assert evidence == pytest.approx(4.1 / 13)
    posterior = bayes_posterior(FACTORY_SHARES, FACTORY_DEFECT)
    np.testing.assert_allclose(posterior, [1.6 / 4.1, 1.5 / 4.1, 1.0 / 4.1])
    assert np.argmax(posterior) == 0                                   # phân xưởng 1


def test_lecture_vd3_quiz():
    assert most_probable_binomial(QUIZ_QUESTIONS, QUIZ_P) == (2,)
    pmf = binomial_pmf(np.arange(11), QUIZ_QUESTIONS, QUIZ_P)
    assert np.argmax(pmf) == 2
    assert 10 * 2 - 2 * 8 == 4
    assert most_probable_binomial(9, 0.5) == (4, 5)                    # (n + 1)p nguyên: hai giá trị


def test_lecture_vd5_project_and_comparison():
    a, b = discrete_summary(*PROJECT_A), discrete_summary(*PROJECT_B)
    assert a.mean == pytest.approx(13.25) and a.variance == pytest.approx(135.6875)
    assert a.modes == (20.0,) and a.median == (20.0, 20.0)
    assert probability_where(*PROJECT_A, lambda v: v >= 20) == pytest.approx(0.55)
    assert probability_where(*PROJECT_A, lambda v: v < 0) == pytest.approx(0.10)
    assert b.mean == pytest.approx(a.mean) and b.variance == pytest.approx(25.6875)
    assert b.variance < a.variance


def test_lecture_vd16_stock_bond():
    js = joint_summary(STOCK_X, BOND_Y, STOCK_BOND)
    assert (js.mean_x, js.var_x) == (pytest.approx(9.0), pytest.approx(89.0))
    assert (js.mean_y, js.var_y) == (pytest.approx(8.0), pytest.approx(1.6))
    assert np.sqrt(js.var_y) == pytest.approx(1.2649, abs=1e-4)        # bài giảng ghi 24,3311
    assert js.covariance == pytest.approx(64 - 9 * 8)
    np.testing.assert_allclose(js.conditional_mean_y, [10, 9, 7.5, 22 / 3])
    s = min_variance_share(js)
    assert s == pytest.approx(48 / 533)
    assert mixture_variance(s, js) == pytest.approx(1.6 - 19.2**2 / (4 * 106.6))
    grid = np.linspace(0, 1, 100_001)
    assert grid[np.argmin(mixture_variance(grid, js))] == pytest.approx(s, abs=1e-5)


def test_lecture_vd7_vd8():
    assert 1 - binomial_cdf(3, 5, 0.6) == pytest.approx(0.33696)
    np.testing.assert_allclose(hypergeom_pmf(np.arange(4), 4, 3, 10),
                               np.array([35, 105, 63, 7]) / 210)


def test_medical_test_hand_values():
    evidence, posterior = medical_test()
    assert evidence == pytest.approx(0.02 * 0.95 + 0.98 * 0.10)
    assert posterior == pytest.approx(0.019 / 0.117)
    assert medical_test(posterior)[1] == pytest.approx(0.6481, abs=1e-4)


def test_naive_bayes_hand_computed_with_laplace():
    X, y, K = student_data()
    model = fit_naive_bayes(X, y, K, alpha=1.0)
    score0 = Fraction(6, 14) * Fraction(6, 8) * Fraction(6, 8) * Fraction(1, 9)
    score1 = Fraction(8, 14) * Fraction(3, 10) * Fraction(3, 10) * Fraction(4, 11)
    expected = [float(score0 / (score0 + score1)), float(score1 / (score0 + score1))]
    np.testing.assert_allclose(naive_bayes_posterior(model, STUDENT_QUERY)[0], expected, rtol=1e-12)
    np.testing.assert_allclose(naive_bayes_posterior(fit_naive_bayes(X, y, K, 0.0), STUDENT_QUERY)[0], [0, 1])


# (b) Đối chiếu scipy.stats và cách đếm độc lập --------------------------------------
@pytest.mark.parametrize("n,p", [(10, 0.2), (50, 0.73), (1500, 0.4), (7, 0.0), (7, 1.0)])
def test_binomial_against_scipy(n, p):
    k = np.arange(-1, n + 2)
    np.testing.assert_allclose(binomial_pmf(k, n, p), stats.binom.pmf(k, n, p), rtol=1e-9, atol=1e-300)
    assert binomial_cdf(n // 3, n, p) == pytest.approx(stats.binom.cdf(n // 3, n, p), rel=1e-9, abs=1e-300)


def test_hypergeom_and_poisson_against_scipy():
    k = np.arange(-1, 12)
    np.testing.assert_allclose(hypergeom_pmf(k, 10, 7, 20), stats.hypergeom.pmf(k, 20, 7, 10), atol=1e-14)
    for lam in (0.3, 6.0, 250.0):
        k = np.arange(0, 400)
        np.testing.assert_allclose(poisson_pmf(k, lam), stats.poisson.pmf(k, lam), rtol=1e-9, atol=1e-300)
        assert poisson_cdf(lam, lam) == pytest.approx(stats.poisson.cdf(lam, lam), rel=1e-9)


def test_continuous_against_scipy():
    x = np.linspace(-4, 6, 101)
    np.testing.assert_allclose(normal_pdf(x, 1, 2), stats.norm.pdf(x, 1, 2), rtol=1e-12)
    np.testing.assert_allclose(normal_cdf(x, 1, 2), stats.norm.cdf(x, 1, 2), atol=1e-15)
    np.testing.assert_allclose(uniform_pdf(x, -1, 3), stats.uniform.pdf(x, -1, 4))
    np.testing.assert_allclose(uniform_cdf(x, -1, 3), stats.uniform.cdf(x, -1, 4))
    np.testing.assert_allclose(exponential_pdf(x, 1.5), stats.expon.pdf(x, scale=1 / 1.5), rtol=1e-12)
    np.testing.assert_allclose(exponential_cdf(x, 1.5), stats.expon.cdf(x, scale=1 / 1.5), rtol=1e-12)
    assert exponential_cdf(1e-20, 1.0) == pytest.approx(1e-20, rel=1e-12)   # expm1 giữ chữ số


def test_inverse_transform_samplers_pass_ks_test():
    rng = np.random.default_rng(42)
    assert stats.kstest(sample_uniform(-1, 3, 20_000, rng), stats.uniform(-1, 4).cdf).pvalue > 0.01
    assert stats.kstest(sample_exponential(1.5, 20_000, rng), stats.expon(scale=1 / 1.5).cdf).pvalue > 0.01


def test_naive_bayes_tables_against_counting():
    X, y, K = student_data()
    model = fit_naive_bayes(X, y, K, alpha=1.0)
    for c_index, c in enumerate(model.classes):
        rows = [tuple(r) for r, label in zip(X.tolist(), y) if label == c]
        assert math.exp(model.log_prior[c_index]) == pytest.approx(len(rows) / len(y))
        for j, k in enumerate(K):
            counts = Counter(r[j] for r in rows)
            expected = [(counts[v] + 1) / (len(rows) + k) for v in range(k)]
            np.testing.assert_allclose(np.exp(model.log_likelihood[j][c_index]), expected)


def test_multivariate_normal_recovered_by_chapter6():
    mu = np.array([1.0, -2.0, 0.5])
    covariance = np.array([[2.0, 0.8, 0.1], [0.8, 1.0, -0.3], [0.1, -0.3, 0.5]])
    sample = sample_multivariate_normal(mu, covariance, 100_000, np.random.default_rng(42))
    mean_hat, cov_hat = vector_summary(sample)
    np.testing.assert_allclose(mean_hat, mu, atol=0.02)
    np.testing.assert_allclose(cov_hat, covariance, atol=0.03)
    np.testing.assert_allclose(cov_hat, np.cov(sample, rowvar=False))


# (c) Tính chất và mô phỏng -----------------------------------------------------------
def test_probabilities_sum_to_one():
    assert binomial_pmf(np.arange(31), 30, 0.37).sum() == pytest.approx(1.0)
    assert hypergeom_pmf(np.arange(11), 10, 7, 20).sum() == pytest.approx(1.0)
    assert poisson_pmf(np.arange(200), 12.5).sum() == pytest.approx(1.0)
    assert bayes_posterior([0.2, 0.3, 0.5], [0.1, 0.9, 0.4]).sum() == pytest.approx(1.0)


def test_bayes_simulation_matches_formula():
    rng = np.random.default_rng(42)
    n = 400_000
    evidence, posterior = simulate_bayes(FACTORY_SHARES, FACTORY_DEFECT, n, rng)
    exact = total_probability(FACTORY_SHARES, FACTORY_DEFECT)
    assert abs(evidence - exact) < 4 * np.sqrt(exact * (1 - exact) / n)
    np.testing.assert_allclose(posterior, bayes_posterior(FACTORY_SHARES, FACTORY_DEFECT), atol=0.005)


def test_monte_carlo_error_follows_inverse_sqrt():
    rows = monte_carlo_errors(trials=(10**2, 10**3, 10**4), repetitions=200)
    for _, rmse, theory in rows:
        assert rmse == pytest.approx(theory, rel=0.25)
    slope = np.polyfit(np.log([r[0] for r in rows]), np.log([r[1] for r in rows]), 1)[0]
    assert slope == pytest.approx(-0.5, abs=0.1)


def test_bounds_hold_and_are_loose():
    for t, tail, exact, markov, deviation, chebyshev in bound_comparison():
        assert tail == pytest.approx(exact, abs=0.005)
        assert tail <= markov and deviation <= chebyshev
    xs, ps = chebyshev_tight()
    assert probability_where(xs, ps, lambda v: np.abs(v) >= 2) == pytest.approx(
        chebyshev_bound(discrete_summary(xs, ps).variance, 2.0))


def test_zero_covariance_but_dependent():
    x, y, table = zero_covariance_dependent()
    js = joint_summary(x, y, table)
    assert js.covariance == pytest.approx(0.0, abs=1e-15)
    assert not np.allclose(table, np.outer(js.px, js.py))


def test_lln_and_clt():
    rng = np.random.default_rng(42)
    path = running_mean(sample_exponential(2.0, 100_000, rng))
    assert abs(path[-1] - 0.5) < 0.01 and abs(path[9] - 0.5) > abs(path[-1] - 0.5)
    means = sample_means(lambda size, g: sample_exponential(1.0, size, g), 30, 20_000, rng)
    assert means.mean() == pytest.approx(1.0, abs=0.01)
    assert means.var() == pytest.approx(1 / 30, rel=0.05)


def test_discrete_summary_against_numpy_and_median_interval():
    rng = np.random.default_rng(42)
    x, p = rng.normal(size=6), rng.dirichlet(np.ones(6))
    s = discrete_summary(x, p)
    assert s.mean == pytest.approx(np.average(x, weights=p))
    assert s.variance == pytest.approx(np.average((x - s.mean) ** 2, weights=p))
    assert discrete_summary([1, 2, 3, 4], [0.25] * 4).median == (2.0, 3.0)   # F(2) = 0,5 đúng bằng
    big = discrete_summary(np.array([1e9, 1e9 + 1]), [0.5, 0.5])                # tránh EX² − (EX)²
    assert big.variance == pytest.approx(0.25)


def test_leave_one_out_does_not_use_held_out_row():
    X, y, K = student_data()
    accuracy = leave_one_out_accuracy(X, y, K)
    assert 0 <= accuracy <= 1
    model = fit_naive_bayes(X, y, K)
    resubstitution = np.mean(model.classes[np.argmax(naive_bayes_posterior(model, X), axis=1)] == y)
    assert accuracy <= resubstitution


# (d) Ca biên ----------------------------------------------------------------------------
@pytest.mark.parametrize("n,k", [(3, 4), (-1, 0), (5, -1), (2.5, 1)])
def test_counting_invalid(n, k):
    with pytest.raises(ValueError):
        combinations(n, k)


@pytest.mark.parametrize("call", [
    lambda: binomial_pmf(1, 5, 1.2),
    lambda: poisson_pmf(1, 0.0),
    lambda: normal_pdf(0.0, 0.0, -1.0),
    lambda: uniform_cdf(0.0, 2.0, 1.0),
    lambda: sample_exponential(-1.0, 3, np.random.default_rng(0)),
    lambda: bayes_posterior([0.5, 0.6], [0.1, 0.2]),
    lambda: bayes_posterior([0.5, 0.5], [0.0, 0.0]),
    lambda: discrete_summary([1, 1], [0.5, 0.5]),
    lambda: joint_summary([0, 1], [0, 1], [[0.5, 0.5], [0.5, 0.5]]),
    lambda: markov_bound(1.0, 0.0),
    lambda: sample_multivariate_normal([0, 0], [[1, 2], [2, 1]], 5, np.random.default_rng(0)),
    lambda: fit_naive_bayes([[0, 3]], [1], [2, 3]),
])
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()


def test_naive_bayes_without_smoothing_can_zero_out_every_class():
    X, y, K = student_data()
    keep = np.setdiff1d(np.arange(len(y)), [3, 6])                       # lớp "đạt" không còn chuyên cần thấp
    model = fit_naive_bayes(X[keep], y[keep], K, alpha=0.0)
    # Lớp "đạt": P(chuyên cần thấp) = 0; lớp "không đạt": P(tự học nhiều) = 0.
    with pytest.raises(ValueError):
        naive_bayes_posterior(model, STUDENT_QUERY)
    assert np.all(np.isfinite(naive_bayes_posterior(fit_naive_bayes(X[keep], y[keep], K, 1.0), STUDENT_QUERY)))
