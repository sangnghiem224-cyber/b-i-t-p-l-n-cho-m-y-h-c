"""Chương 4. Tổ hợp và xác suất.

Phần tự cài chỉ dùng NumPy và module math (lgamma, erf); scipy.stats chỉ là oracle trong tests/.
Phép nhân ma trận dùng @ theo ngoại lệ có điều kiện của RULES.md mục 3.  Sinh mẫu chuẩn nhiều
chiều dùng khai triển Cholesky của Chương 2.
"""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from chapters.ch2_vector_spaces.src.vector_spaces import cholesky

Array = NDArray[np.float64]
_EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. Công thức đếm
# ---------------------------------------------------------------------------
def _check_counts(n: int, k: int) -> None:
    if int(n) != n or int(k) != k or n < 0 or k < 0 or k > n:
        raise ValueError(f"Cần số nguyên 0 ≤ k ≤ n, nhận n={n}, k={k}")


def arrangements(n: int, k: int) -> int:
    """Chỉnh hợp A(n, k) = n!/(n − k)! = tích k số nguyên liên tiếp từ n − k + 1 đến n.

    Dùng số nguyên Python nên không tràn số.  O(k).
    """
    _check_counts(n, k)
    result = 1
    for i in range(int(n) - int(k) + 1, int(n) + 1):
        result *= i
    return result


def permutations(n: int) -> int:
    """Hoán vị P(n) = n! = A(n, n)."""
    return arrangements(n, n)


def combinations(n: int, k: int) -> int:
    """Tổ hợp C(n, k) theo truy hồi C(n, i) = C(n, i − 1)·(n − i + 1)/i, chia hết ở mọi bước.

    Dùng k ← min(k, n − k) nên chỉ O(min(k, n − k)) phép nhân số nguyên.
    """
    _check_counts(n, k)
    n, k = int(n), int(min(k, n - k))
    result = 1
    for i in range(1, k + 1):
        result = result * (n - k + i) // i
    return result


def log_combinations(n: ArrayLike, k: ArrayLike) -> Array:
    """log C(n, k) = lgamma(n + 1) − lgamma(k + 1) − lgamma(n − k + 1), dùng khi C(n, k) quá lớn."""
    lgamma = np.vectorize(math.lgamma, otypes=[float])
    n, k = np.asarray(n, dtype=float), np.asarray(k, dtype=float)
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def _xlogy(x: Array, y: float) -> Array:
    """x·log y với quy ước 0·log 0 = 0; khi y = 0 và x > 0 kết quả là −∞ (xác suất bằng 0).

    Cần cho p = 0 hoặc p = 1: P(X = 0) = 1 khi p = 0 nhưng P(X = k) = 0 với mọi k > 0.
    """
    x = np.asarray(x, dtype=float)
    if y > 0:
        return x * math.log(y)
    return np.where(x == 0, 0.0, -np.inf)


# ---------------------------------------------------------------------------
# 2. Phân phối rời rạc: nhị thức, siêu bội, Poisson
# ---------------------------------------------------------------------------
def binomial_pmf(k: ArrayLike, n: int, p: float) -> Array:
    """P(X = k) = C(n, k)·pᵏ·(1 − p)ⁿ⁻ᵏ tính qua log để không tràn số khi n lớn; 0 ngoài {0..n}."""
    if int(n) != n or n < 0 or not 0 <= p <= 1:
        raise ValueError(f"Cần n nguyên ≥ 0 và 0 ≤ p ≤ 1, nhận n={n}, p={p}")
    k = np.asarray(k, dtype=float)
    inside = (k >= 0) & (k <= n) & (k == np.floor(k))
    kk = np.where(inside, k, 0.0)
    log_pmf = log_combinations(n, kk) + _xlogy(kk, p) + _xlogy(n - kk, 1 - p)
    return np.where(inside, np.exp(log_pmf), 0.0)


def binomial_cdf(k: float, n: int, p: float) -> float:
    """F(k) = P(X ≤ k) = Σ_{i ≤ k} P(X = i)."""
    return float(np.sum(binomial_pmf(np.arange(0, int(np.floor(min(k, n))) + 1), n, p))) if k >= 0 else 0.0


def most_probable_binomial(n: int, p: float) -> tuple[int, ...]:
    """Số thành công có khả năng nhất (mệnh đề trong bài giảng): k* = ⌊(n + 1)p⌋,
    và có hai giá trị (n + 1)p − 1, (n + 1)p khi (n + 1)p nguyên."""
    if int(n) != n or n < 1 or not 0 < p < 1:
        raise ValueError(f"Cần n ≥ 1 nguyên và 0 < p < 1, nhận n={n}, p={p}")
    m = (n + 1) * p
    if abs(m - round(m)) < 1e-9:
        return (int(round(m)) - 1, int(round(m)))
    return (int(math.floor(m)),)


def hypergeom_pmf(k: ArrayLike, n: int, M: int, N: int) -> Array:
    """X ~ H(n, M, N): lấy không hoàn lại n phần tử từ N phần tử có M phần tử tính chất A.

    P(X = k) = C(M, k)·C(N − M, n − k)/C(N, n) với max(0, n + M − N) ≤ k ≤ min(n, M).
    """
    if not (0 <= M <= N and 0 <= n <= N) or any(int(v) != v for v in (n, M, N)):
        raise ValueError(f"Cần 0 ≤ M ≤ N, 0 ≤ n ≤ N nguyên, nhận n={n}, M={M}, N={N}")
    k = np.asarray(k, dtype=float)
    inside = (k >= max(0, n + M - N)) & (k <= min(n, M)) & (k == np.floor(k))
    kk = np.where(inside, k, max(0, n + M - N))
    log_pmf = log_combinations(M, kk) + log_combinations(N - M, n - kk) - log_combinations(N, n)
    return np.where(inside, np.exp(log_pmf), 0.0)


def poisson_pmf(k: ArrayLike, lam: float) -> Array:
    """P(X = k) = e^(−λ)·λᵏ/k! = exp(k·log λ − λ − lgamma(k + 1)), lam (λ) > 0."""
    if not (np.isfinite(lam) and lam > 0):
        raise ValueError(f"Tham số Poisson λ phải dương, nhận {lam}")
    k = np.asarray(k, dtype=float)
    inside = (k >= 0) & (k == np.floor(k))
    kk = np.where(inside, k, 0.0)
    lgamma = np.vectorize(math.lgamma, otypes=[float])
    return np.where(inside, np.exp(kk * math.log(lam) - lam - lgamma(kk + 1)), 0.0)


def poisson_cdf(k: float, lam: float) -> float:
    return float(np.sum(poisson_pmf(np.arange(0, int(np.floor(k)) + 1), lam))) if k >= 0 else 0.0


# ---------------------------------------------------------------------------
# 3. Phân phối liên tục: chuẩn, đều, mũ và bộ sinh mẫu biến đổi ngược
# ---------------------------------------------------------------------------
def normal_pdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> Array:
    """f(x) = exp(−(x − μ)²/(2σ²)) / (σ√(2π))."""
    if not sigma > 0:
        raise ValueError(f"σ phải dương, nhận {sigma}")
    z = (np.asarray(x, dtype=float) - mu) / sigma
    return np.exp(-0.5 * z**2) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> Array:
    """Φ((x − μ)/σ) = ½[1 + erf((x − μ)/(σ√2))], erf lấy từ module math."""
    if not sigma > 0:
        raise ValueError(f"σ phải dương, nhận {sigma}")
    erf = np.vectorize(math.erf, otypes=[float])
    return 0.5 * (1 + erf((np.asarray(x, dtype=float) - mu) / (sigma * math.sqrt(2))))


def uniform_pdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> Array:
    if not a < b:
        raise ValueError(f"Cần a < b, nhận a={a}, b={b}")
    x = np.asarray(x, dtype=float)
    return np.where((x >= a) & (x <= b), 1 / (b - a), 0.0)


def uniform_cdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> Array:
    if not a < b:
        raise ValueError(f"Cần a < b, nhận a={a}, b={b}")
    return np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)


def exponential_pdf(x: ArrayLike, lam: float = 1.0) -> Array:
    """f(x) = λe^(−λx) với x ≥ 0, lam (λ) > 0."""
    if not lam > 0:
        raise ValueError(f"λ phải dương, nhận {lam}")
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, lam * np.exp(-lam * np.maximum(x, 0.0)), 0.0)


def exponential_cdf(x: ArrayLike, lam: float = 1.0) -> Array:
    """F(x) = 1 − e^(−λx) = −expm1(−λx) với x ≥ 0 (expm1 giữ chính xác khi λx nhỏ)."""
    if not lam > 0:
        raise ValueError(f"λ phải dương, nhận {lam}")
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, -np.expm1(-lam * np.maximum(x, 0.0)), 0.0)


def sample_uniform(a: float, b: float, size: int, rng: np.random.Generator) -> Array:
    """Biến đổi ngược của F(x) = (x − a)/(b − a): X = a + (b − a)·U với U ~ U(0, 1)."""
    if not a < b:
        raise ValueError(f"Cần a < b, nhận a={a}, b={b}")
    return a + (b - a) * rng.random(size)


def sample_exponential(lam: float, size: int, rng: np.random.Generator) -> Array:
    """Biến đổi ngược của F(x) = 1 − e^(−λx): X = −log(1 − U)/λ = −log1p(−U)/λ, U ∈ [0, 1)."""
    if not lam > 0:
        raise ValueError(f"λ phải dương, nhận {lam}")
    return -np.log1p(-rng.random(size)) / lam


# ---------------------------------------------------------------------------
# 4. Xác suất đầy đủ, Bayes và mô phỏng Monte Carlo
# ---------------------------------------------------------------------------
def _check_partition(priors: ArrayLike, likelihoods: ArrayLike) -> tuple[Array, Array]:
    p, q = np.asarray(priors, dtype=float), np.asarray(likelihoods, dtype=float)
    if p.ndim != 1 or p.shape != q.shape or p.size == 0:
        raise ValueError(f"priors và likelihoods phải là hai vector cùng độ dài, nhận {p.shape}, {q.shape}")
    if np.any(p < 0) or np.any(q < 0) or np.any(q > 1) or abs(p.sum() - 1) > 1e-9:
        raise ValueError("P(A_j) phải không âm, có tổng 1 và P(A | A_j) nằm trong [0, 1]")
    return p, q


def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float:
    """P(A) = Σ_j P(A_j)·P(A | A_j) với {A_j} là hệ đầy đủ (công thức 7)."""
    p, q = _check_partition(priors, likelihoods)
    return float(p @ q)


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> Array:
    """P(A_k | A) = P(A_k)·P(A | A_k) / P(A) (công thức 8); báo lỗi nếu P(A) = 0."""
    p, q = _check_partition(priors, likelihoods)
    evidence = p @ q
    if evidence == 0:
        raise ValueError("P(A) = 0 nên không áp dụng được công thức Bayes")
    return p * q / evidence


def simulate_bayes(priors: ArrayLike, likelihoods: ArrayLike, trials: int,
                   rng: np.random.Generator) -> tuple[float, Array]:
    """Mô phỏng: chọn nhóm j theo P(A_j) (biến đổi ngược trên hàm phân phối rời rạc),
    rồi cho A xảy ra với xác suất P(A | A_j).  Trả (tần suất của A, tần suất nhóm trong các lần A xảy ra)."""
    p, q = _check_partition(priors, likelihoods)
    if trials < 1:
        raise ValueError("Cần ít nhất một lần thử")
    group = np.minimum(np.searchsorted(np.cumsum(p), rng.random(trials), side="right"), p.size - 1)
    event = rng.random(trials) < q[group]
    hits = event.sum()
    posterior = np.bincount(group[event], minlength=p.size) / hits if hits else np.full(p.size, np.nan)
    return float(hits / trials), posterior


# ---------------------------------------------------------------------------
# 5. Đặc trưng của biến ngẫu nhiên rời rạc
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DiscreteSummary:
    mean: float
    variance: float
    std: float
    modes: tuple[float, ...]
    median: tuple[float, float]          # (thấp, cao): mọi q trong đoạn này là trung vị


def _check_distribution(values: ArrayLike, probs: ArrayLike) -> tuple[Array, Array]:
    x, p = np.asarray(values, dtype=float), np.asarray(probs, dtype=float)
    if x.ndim != 1 or x.shape != p.shape or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("values và probs phải là hai vector hữu hạn cùng độ dài")
    if np.any(p < 0) or abs(p.sum() - 1) > 1e-9:
        raise ValueError(f"Xác suất phải không âm và có tổng 1, nhận tổng {p.sum()}")
    order = np.argsort(x)
    if np.any(np.diff(x[order]) == 0):
        raise ValueError("Các giá trị của X phải khác nhau")
    return x[order], p[order]


def discrete_summary(values: ArrayLike, probs: ArrayLike) -> DiscreteSummary:
    """EX = Σ p_j x_j; DX = Σ p_j (x_j − EX)² (tính hai lượt, không dùng EX² − (EX)²);
    ModX là giá trị có xác suất lớn nhất; MedX là q với F(q − 0) ≤ 0,5 ≤ F(q) (công thức 5)."""
    x, p = _check_distribution(values, probs)
    mean = float(p @ x)
    variance = float(p @ (x - mean) ** 2)
    modes = tuple(float(v) for v in x[p >= p.max() - _EPS])
    cdf = np.cumsum(p)
    j = int(np.argmax(cdf >= 0.5 - _EPS))
    median = (float(x[j]), float(x[j + 1])) if abs(cdf[j] - 0.5) <= _EPS and j + 1 < x.size else (float(x[j]),) * 2
    return DiscreteSummary(mean, variance, math.sqrt(variance), modes, median)


def probability_where(values: ArrayLike, probs: ArrayLike, condition: Callable[[Array], Array]) -> float:
    """P(X ∈ B) = Σ_{x_j ∈ B} p_j, với B cho bởi điều kiện trên giá trị, ví dụ lambda x: x < 0."""
    x, p = _check_distribution(values, probs)
    return float(p[np.asarray(condition(x), dtype=bool)].sum())


# ---------------------------------------------------------------------------
# 6. Bất đẳng thức Markov, Chebyshev; luật số lớn và xấp xỉ chuẩn
# ---------------------------------------------------------------------------
def markov_bound(mean: float, a: float) -> float:
    """P(X ≥ a) ≤ EX/a với X ≥ 0 và a > 0 (cận được cắt ở 1)."""
    if not (a > 0 and mean >= 0):
        raise ValueError(f"Markov cần a > 0 và EX ≥ 0, nhận a={a}, EX={mean}")
    return min(1.0, mean / a)


def chebyshev_bound(variance: float, eps: float) -> float:
    """P(|X − EX| ≥ ε) ≤ DX/ε² với ε > 0 (cận được cắt ở 1)."""
    if not (eps > 0 and variance >= 0):
        raise ValueError(f"Chebyshev cần ε > 0 và DX ≥ 0, nhận ε={eps}, DX={variance}")
    return min(1.0, variance / eps**2)


def running_mean(sample: ArrayLike) -> Array:
    """X̄_k = (tổng k giá trị đầu)/k với k = 1..n, minh họa luật số lớn."""
    x = np.asarray(sample, dtype=float)
    return np.cumsum(x) / np.arange(1, x.size + 1)


def sample_means(sampler: Callable[[int, np.random.Generator], Array], n: int, repetitions: int,
                 rng: np.random.Generator) -> Array:
    """repetitions giá trị của X̄_n; theo định lý giới hạn trung tâm X̄_n ≈ N(μ, σ²/n)."""
    if n < 1 or repetitions < 1:
        raise ValueError("n và repetitions phải ≥ 1")
    return sampler(n * repetitions, rng).reshape(repetitions, n).mean(axis=1)


# ---------------------------------------------------------------------------
# 7. Vector ngẫu nhiên hai chiều rời rạc
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointSummary:
    px: Array
    py: Array
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    covariance: float
    correlation: float
    conditional_mean_y: Array            # E(Y | X = x_i), NaN khi P(X = x_i) = 0


def joint_summary(x_values: ArrayLike, y_values: ArrayLike, table: ArrayLike) -> JointSummary:
    """Từ bảng p_ij = P(X = x_i, Y = y_j), table shape (len(x), len(y)):
    p_i* = Σ_j p_ij, p_*j = Σ_i p_ij; cov(X, Y) = Σ_ij p_ij (x_i − EX)(y_j − EY);
    ρ = cov/(σ_X σ_Y); E(Y | X = x_i) = Σ_j y_j p_ij / p_i*."""
    x, y = np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)
    P = np.asarray(table, dtype=float)
    if P.shape != (x.size, y.size) or np.any(P < 0) or abs(P.sum() - 1) > 1e-9:
        raise ValueError(f"Bảng phân phối đồng thời phải có shape {(x.size, y.size)}, không âm, tổng 1")
    px, py = P.sum(axis=1), P.sum(axis=0)
    mean_x, mean_y = float(px @ x), float(py @ y)
    dx, dy = x - mean_x, y - mean_y
    var_x, var_y = float(px @ dx**2), float(py @ dy**2)
    covariance = float(dx @ P @ dy)
    denominator = math.sqrt(var_x * var_y)
    correlation = covariance / denominator if denominator > 0 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        conditional = np.where(px > 0, (P @ y) / px, np.nan)
    return JointSummary(px, py, mean_x, mean_y, var_x, var_y, covariance, correlation, conditional)


def mixture_variance(s: ArrayLike, summary: JointSummary) -> Array:
    """Var(sX + (1 − s)Y) = s²DX + (1 − s)²DY + 2s(1 − s)cov(X, Y)."""
    s = np.asarray(s, dtype=float)
    return s**2 * summary.var_x + (1 - s) ** 2 * summary.var_y + 2 * s * (1 - s) * summary.covariance


def min_variance_share(summary: JointSummary) -> float:
    """s ∈ [0, 1] làm Var(sX + (1 − s)Y) nhỏ nhất.  Đạo hàm theo s bằng 0 cho
    s* = (DY − cov)/(DX + DY − 2cov); mẫu số = Var(X − Y) ≥ 0.  Kết quả được chiếu vào [0, 1]."""
    curvature = summary.var_x + summary.var_y - 2 * summary.covariance
    if curvature <= _EPS:
        return 0.0                                   # Var(X − Y) = 0: mọi s cho cùng phương sai
    return float(np.clip((summary.var_y - summary.covariance) / curvature, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 8. Phân phối chuẩn nhiều chiều
# ---------------------------------------------------------------------------
def sample_multivariate_normal(mu: ArrayLike, covariance: ArrayLike, size: int,
                               rng: np.random.Generator) -> Array:
    """X = μ + L·Z với Λ = L·Lᵀ (Cholesky của Chương 2), Z ~ N(0, I).  Trả shape (size, d).

    Cov(X) = L·Cov(Z)·Lᵀ = L·Lᵀ = Λ.  Λ phải đối xứng xác định dương.
    """
    m = np.asarray(mu, dtype=float)
    L = np.real(cholesky(covariance))
    if m.ndim != 1 or L.shape != (m.size, m.size):
        raise ValueError(f"μ phải là vector (d,) và Λ là ma trận (d, d), nhận {m.shape}, {L.shape}")
    Z = rng.standard_normal((size, m.size))
    return m + Z @ L.T                               # mỗi hàng: μ + L·z


# ---------------------------------------------------------------------------
# 9. Bộ phân loại Naive Bayes cho dữ liệu categorical (bài ứng dụng ML)
# ---------------------------------------------------------------------------
def _logsumexp(a: Array, axis: int = -1) -> Array:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


@dataclass(frozen=True)
class NaiveBayesModel:
    classes: Array                       # (c,)
    log_prior: Array                     # (c,) log P(y = c)
    log_likelihood: tuple[Array, ...]    # mỗi đặc trưng j: (c, K_j) log P(x_j = v | y = c)


def fit_naive_bayes(X: ArrayLike, y: ArrayLike, n_categories: ArrayLike, alpha: float = 1.0) -> NaiveBayesModel:
    """Ước lượng Naive Bayes categorical có làm trơn Laplace.

    X (n, d) chứa mã nguyên 0..K_j − 1 ở cột j; y (n,) nhãn lớp.
    P(y = c) = n_c/n;  P(x_j = v | y = c) = (n_{c,j,v} + α)/(n_c + α·K_j).
    α = 0 là MLE thuần: xác suất bằng 0 khi một giá trị chưa xuất hiện trong lớp.
    """
    X, y = np.asarray(X), np.asarray(y)
    K = np.asarray(n_categories, dtype=int)
    if X.ndim != 2 or y.shape != (X.shape[0],) or K.shape != (X.shape[1],) or X.shape[0] == 0:
        raise ValueError(f"Cần X (n, d), y (n,), n_categories (d,), nhận {X.shape}, {y.shape}, {K.shape}")
    if alpha < 0 or np.any(X < 0) or np.any(X >= K) or np.any(X != np.floor(X)):
        raise ValueError("Cần α ≥ 0 và X[:, j] là mã nguyên trong 0..K_j − 1")
    classes, y_index = np.unique(y, return_inverse=True)
    class_counts = np.bincount(y_index).astype(float)
    with np.errstate(divide="ignore"):
        log_prior = np.log(class_counts / class_counts.sum())
        tables = []
        for j, k in enumerate(K):
            counts = np.zeros((classes.size, k))
            np.add.at(counts, (y_index, X[:, j].astype(int)), 1.0)
            tables.append(np.log((counts + alpha) / (class_counts[:, None] + alpha * k)))
    return NaiveBayesModel(classes, log_prior, tuple(tables))


def naive_bayes_posterior(model: NaiveBayesModel, X: ArrayLike) -> Array:
    """P(y = c | x) ∝ P(y = c)·Π_j P(x_j | y = c); tính bằng tổng log rồi chuẩn hóa qua log-sum-exp.
    Trả shape (n, c).  Nếu mọi lớp đều có xác suất 0 (α = 0) thì báo lỗi."""
    X = np.atleast_2d(np.asarray(X, dtype=int))
    scores = np.tile(model.log_prior, (X.shape[0], 1))
    for j, table in enumerate(model.log_likelihood):
        scores = scores + table[:, X[:, j]].T
    if np.any(np.all(np.isneginf(scores), axis=1)):
        raise ValueError("Mọi lớp có xác suất 0; cần làm trơn (α > 0)")
    return np.exp(scores - _logsumexp(scores)[:, None])


def leave_one_out_accuracy(X: ArrayLike, y: ArrayLike, n_categories: ArrayLike, alpha: float = 1.0) -> float:
    """Độ chính xác kiểm định chéo bỏ-một: mỗi lần ước lượng mô hình trên n − 1 mẫu còn lại,
    nên mẫu được dự đoán không tham gia vào ước lượng (tránh rò rỉ dữ liệu, risks.md R6)."""
    X, y = np.asarray(X), np.asarray(y)
    correct = 0
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        model = fit_naive_bayes(X[keep], y[keep], n_categories, alpha)
        correct += model.classes[np.argmax(naive_bayes_posterior(model, X[i])[0])] == y[i]
    return correct / len(y)
