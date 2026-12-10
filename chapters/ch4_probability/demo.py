"""Run from the repository root with python -m chapters.ch4_probability.demo."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chapters.ch6_estimation.src.estimation import vector_summary

from .src.probability import (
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
    markov_bound,
    min_variance_share,
    mixture_variance,
    most_probable_binomial,
    naive_bayes_posterior,
    normal_pdf,
    poisson_pmf,
    probability_where,
    running_mean,
    sample_exponential,
    sample_means,
    sample_multivariate_normal,
    sample_uniform,
    simulate_bayes,
    total_probability,
)

# Đề mẫu từ bài giảng Chương 4 ----------------------------------------------------
FACTORY_SHARES = np.array([4, 5, 4]) / 13            # VD2: sản lượng 4:5:4
FACTORY_DEFECT = 1 - np.array([0.6, 0.7, 0.75])      # không đạt loại 1

QUIZ_QUESTIONS, QUIZ_P = 10, 1 / 5                   # VD3: 10 câu, 5 phương án

PROJECT_A = ([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1])   # VD5 (triệu đồng)
PROJECT_B = ([5, 10, 15, 20], [0.15, 0.3, 0.3, 0.25])                         # nhóm bổ sung: EY = EX

STOCK_X = np.array([-10.0, 0.0, 10.0, 20.0])          # Vd16: lãi suất cổ phiếu (%)
BOND_Y = np.array([6.0, 8.0, 10.0])                   # lãi suất trái phiếu (%)
STOCK_BOND = np.array([[0.0, 0.0, 0.1],
                       [0.0, 0.1, 0.1],
                       [0.1, 0.3, 0.0],
                       [0.1, 0.2, 0.0]])

# Bài cơ bản tự đặt: xét nghiệm bệnh ------------------------------------------------
PREVALENCE, SENSITIVITY, SPECIFICITY = 0.02, 0.95, 0.90


def medical_test(prior=PREVALENCE):
    """Hệ đầy đủ {bệnh, không bệnh}; A = "dương tính".  Trả P(A) và P(bệnh | A)."""
    priors = [prior, 1 - prior]
    likelihoods = [SENSITIVITY, 1 - SPECIFICITY]
    return total_probability(priors, likelihoods), bayes_posterior(priors, likelihoods)[0]


def monte_carlo_errors(trials=(10**2, 10**3, 10**4, 10**5), repetitions=200, seed=4):
    """Căn sai số bình phương trung bình (RMSE) của ước lượng mô phỏng P(bệnh | dương tính),
    lấy trên `repetitions` lần lặp độc lập cho mỗi N, kèm độ lệch chuẩn lý thuyết.

    Trong N lần thử có khoảng N·P(A) lần dương tính, nên tần suất có độ lệch chuẩn xấp xỉ
    sqrt(p(1 − p)/(N·P(A))) với p = P(bệnh | dương tính), tức tỉ lệ với 1/√N.
    """
    rng = np.random.default_rng(seed)
    evidence, exact = medical_test()
    priors, likelihoods = [PREVALENCE, 1 - PREVALENCE], [SENSITIVITY, 1 - SPECIFICITY]
    rows = []
    for n in trials:
        estimates = np.array([simulate_bayes(priors, likelihoods, n, rng)[1][0] for _ in range(repetitions)])
        rows.append((n, float(np.sqrt(np.mean((estimates - exact) ** 2))),
                     float(np.sqrt(exact * (1 - exact) / (n * evidence)))))
    return rows


# Bài ứng dụng ML tự đặt: Naive Bayes categorical -----------------------------------
def student_data():
    """14 sinh viên.  Cột: chuyên cần (0 thấp, 1 cao), làm bài tập (0 không, 1 có),
    giờ tự học mỗi tuần (0 ít, 1 vừa, 2 nhiều).  Nhãn: 1 đạt, 0 không đạt."""
    X = np.array([[1, 1, 2], [1, 1, 1], [1, 0, 1], [0, 1, 2], [1, 1, 0], [1, 0, 2], [0, 1, 1],
                  [1, 1, 1], [0, 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 1]])
    y = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    return X, y, np.array([2, 2, 3])


STUDENT_QUERY = np.array([0, 0, 2])                  # chuyên cần thấp, không làm bài, tự học nhiều


# Câu hỏi phản biện --------------------------------------------------------------------
def zero_covariance_dependent():
    """X đều trên {−1, 0, 1}, Y = X²: cov(X, Y) = 0 nhưng P(X=0, Y=0) = 1/3 ≠ P(X=0)P(Y=0) = 1/9."""
    table = np.array([[0.0, 1 / 3], [1 / 3, 0.0], [0.0, 1 / 3]])          # hàng X, cột Y ∈ {0, 1}
    return np.array([-1.0, 0.0, 1.0]), np.array([0.0, 1.0]), table


def chebyshev_tight(k=2.0):
    """X nhận −k, 0, k với xác suất 1/(2k²), 1 − 1/k², 1/(2k²): EX = 0, DX = 1 và
    P(|X| ≥ k) = 1/k² đúng bằng cận Chebyshev."""
    return [-k, 0.0, k], [1 / (2 * k**2), 1 - 1 / k**2, 1 / (2 * k**2)]


def bound_comparison(seed=8, size=200_000):
    """X ~ Exp(1): EX = DX = 1.  So P(X ≥ a) thực nghiệm với cận Markov 1/a
    và P(|X − 1| ≥ ε) với cận Chebyshev 1/ε²."""
    x = sample_exponential(1.0, size, np.random.default_rng(seed))
    rows = []
    for t in (1.5, 2.0, 3.0, 4.0):
        rows.append((t, float(np.mean(x >= t)), float(np.exp(-t)), markov_bound(1.0, t),
                     float(np.mean(np.abs(x - 1) >= t)), chebyshev_bound(1.0, t)))
    return rows


def main():
    output = Path("outputs/ch4")
    output.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=5, suppress=True)
    rng = np.random.default_rng(2024)

    print("C(52, 5) =", combinations(52, 5), "| C(1000, 500) có", len(str(combinations(1000, 500))), "chữ số")
    print("VD7 bài giảng: P(X ≥ 4), X ~ B(5; 0,6) =", 1 - binomial_cdf(3, 5, 0.6))
    values = np.arange(4)
    lot = hypergeom_pmf(values, 4, 3, 10)                 # số sản phẩm loại B trong 4 sản phẩm
    print("VD8 bài giảng: X = tổng giá trị", 400 - 20 * values, "P =", lot,
          "| P(X ≥ 370) =", lot[:2].sum())

    print("\nVD2: P(phế phẩm) =", total_probability(FACTORY_SHARES, FACTORY_DEFECT),
          "| P(xưởng | phế phẩm) =", bayes_posterior(FACTORY_SHARES, FACTORY_DEFECT),
          "| mô phỏng 10⁶ lần:", simulate_bayes(FACTORY_SHARES, FACTORY_DEFECT, 10**6, rng))
    k_star = most_probable_binomial(QUIZ_QUESTIONS, QUIZ_P)
    pmf = binomial_pmf(np.arange(QUIZ_QUESTIONS + 1), QUIZ_QUESTIONS, QUIZ_P)
    print("VD3: k* =", k_star, "| argmax pmf =", int(np.argmax(pmf)),
          "| điểm có khả năng nhất =", [10 * k - 2 * (QUIZ_QUESTIONS - k) for k in k_star])

    for name, (x, p) in {"Dự án A": PROJECT_A, "Dự án B": PROJECT_B}.items():
        s = discrete_summary(x, p)
        print(f"{name}: EX={s.mean:.4f} DX={s.variance:.4f} σ={s.std:.4f} Mod={s.modes} Med={s.median}",
              f"P(lỗ)={probability_where(x, p, lambda v: v < 0):.2f}",
              f"P(lãi ≥ 20)={probability_where(x, p, lambda v: v >= 20):.2f}")

    js = joint_summary(STOCK_X, BOND_Y, STOCK_BOND)
    s_star = min_variance_share(js)
    print(f"Vd16: EX={js.mean_x:.4f} σX={np.sqrt(js.var_x):.4f} EY={js.mean_y:.4f} σY={np.sqrt(js.var_y):.4f}",
          f"cov={js.covariance:.4f} ρ={js.correlation:.4f}\n      E(Y | X = x) =", js.conditional_mean_y,
          f"\n      s* = {s_star:.5f} (48/533 = {48 / 533:.5f}), Var nhỏ nhất = {mixture_variance(s_star, js):.5f}")

    print("\nBài cơ bản: P(dương tính) = %.4f, P(bệnh | dương tính) = %.4f" % medical_test())
    print("  sau hai lần dương tính độc lập: %.4f" % medical_test(medical_test()[1])[1])
    errors = monte_carlo_errors()
    for n, rmse, theory in errors:
        print(f"  N = {n:>6}: RMSE mô phỏng {rmse:.2e}, độ lệch chuẩn lý thuyết {theory:.2e}")

    X, y, K = student_data()
    for alpha in (0.0, 1.0):
        model = fit_naive_bayes(X, y, K, alpha)
        print(f"Naive Bayes α = {alpha}: P(không đạt, đạt | x = {STUDENT_QUERY.tolist()}) =",
              naive_bayes_posterior(model, STUDENT_QUERY)[0])
    print("  độ chính xác bỏ-một (α = 1):", leave_one_out_accuracy(X, y, K, 1.0))

    print("\nSo sánh với cận (X ~ Exp(1)): t, P(X≥t), e^(−t), Markov, P(|X−1|≥t), Chebyshev")
    for row in bound_comparison():
        print("  ", np.round(row, 4))
    xs, ps = chebyshev_tight()
    print("Chebyshev chặt: P(|X| ≥ 2) =", probability_where(xs, ps, lambda v: np.abs(v) >= 2),
          "= cận", chebyshev_bound(discrete_summary(xs, ps).variance, 2.0))
    zx, zy, zt = zero_covariance_dependent()
    zs = joint_summary(zx, zy, zt)
    print("cov(X, X²) =", zs.covariance, "| P(X=0, Y=0) =", zt[1, 0], "≠ P(X=0)P(Y=0) =", zs.px[1] * zs.py[0])

    mu = np.array([1.0, -2.0])
    covariance = np.array([[2.0, 0.8], [0.8, 1.0]])
    sample = sample_multivariate_normal(mu, covariance, 50_000, rng)
    mean_hat, cov_hat = vector_summary(sample)
    print("\nN(μ, Λ): μ̂ =", mean_hat, "\nΛ̂ =\n", cov_hat)

    # Hình 1: histogram mẫu tự sinh và mật độ/khối lượng tự cài.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    u = sample_uniform(-1, 3, 20_000, rng)
    axes[0, 0].hist(u, bins=40, density=True, alpha=0.5)
    axes[0, 0].plot([-1, -1, 3, 3], [0, 0.25, 0.25, 0], color="red")
    axes[0, 0].set_title("U(−1, 3), biến đổi ngược")
    e = sample_exponential(1.5, 20_000, rng)
    grid = np.linspace(0, 4, 200)
    axes[0, 1].hist(e, bins=60, density=True, alpha=0.5)
    axes[0, 1].plot(grid, exponential_pdf(grid, 1.5), color="red")
    axes[0, 1].set_title("Exp(1,5), biến đổi ngược")
    k = np.arange(0, 16)
    axes[1, 0].bar(k - 0.2, binomial_pmf(k, 20, 0.3), width=0.4, label="B(20; 0,3)")
    axes[1, 0].bar(k + 0.2, poisson_pmf(k, 6.0), width=0.4, label="Poisson(6)")
    axes[1, 0].legend()
    axes[1, 0].set_title("Hàm khối lượng xác suất")
    means = sample_means(lambda size, g: sample_exponential(1.0, size, g), 30, 20_000, rng)
    grid = np.linspace(0.3, 1.8, 200)
    axes[1, 1].hist(means, bins=60, density=True, alpha=0.5)
    axes[1, 1].plot(grid, normal_pdf(grid, 1.0, 1 / np.sqrt(30)), color="red")
    axes[1, 1].set_title("X̄₃₀ của Exp(1) và N(1, 1/30)")
    fig.savefig(output / "distributions.png")
    plt.close(fig)
    print("max |F_n(x) − F(x)| giữa hàm phân phối thực nghiệm và F của Exp(1,5):",
          np.max(np.abs(np.arange(1, e.size + 1) / e.size - exponential_cdf(np.sort(e), 1.5))))

    # Hình 2: luật số lớn và sai số Monte Carlo.
    fig, (lln, mc) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    path = running_mean(sample_exponential(1.0, 10_000, rng))
    lln.semilogx(np.arange(1, path.size + 1), path)
    lln.axhline(1.0, color="red", linestyle="--")
    lln.set(xlabel="n", ylabel="trung bình mẫu", title="Luật số lớn, Exp(1)")
    n_values, rmse, theory = zip(*errors)
    mc.loglog(n_values, rmse, marker="o", label="RMSE mô phỏng (200 lần lặp)")
    mc.loglog(n_values, theory, "--", label="sqrt(p(1 − p)/(N·P(A))) ∝ 1/√N")
    mc.set(xlabel="N", title="Bayes: P(bệnh | dương tính)")
    mc.legend()
    fig.savefig(output / "monte_carlo.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
