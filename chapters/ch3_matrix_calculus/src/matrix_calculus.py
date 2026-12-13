"""Chương 3. Giải tích ma trận.

Quy ước bố trí đạo hàm lấy theo bài giảng (mục 3.3, 3.4):
  f: Rⁿ → R          ∇f(x) là vector cột, shape (n,).
  f: R^{m×n} → R     ∇_X f(X) cùng shape (m, n) với X, phần tử (i, j) là ∂f/∂x_ij.
  f: Rⁿ → Rᵐ         ∇f(x) shape (n, m), cột j là ∇f_j(x).  Ma trận Jacobi J = ∇f(x)ᵀ, shape (m, n).
Với quy ước này: quy tắc tích (3.11) ∇(fᵀg) = ∇f·g + ∇g·f, quy tắc chuỗi (3.13) ∇(g∘f) = ∇f·∇g(f).

Phép nhân ma trận dùng toán tử @ theo ngoại lệ có điều kiện của RULES.md mục 3
(Chương 1 đã tự cài và kiểm chứng matmul).  Mã không dùng np.linalg, scipy hay sympy;
định thức, phần phụ đại số và giải hệ lấy từ Chương 1, kiểm tra xác định dương lấy từ Chương 2.
"""
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from chapters.ch1_linear_algebra.src.linear_algebra import adjugate, det_gauss, gauss_jordan_solve
from chapters.ch2_vector_spaces.src.vector_spaces import classify_definiteness, cholesky

Array = NDArray[np.float64]
ScalarFn = Callable[[Array], float]
VectorFn = Callable[[Array], ArrayLike]
Method = Literal["central", "forward"]


# ---------------------------------------------------------------------------
# 1. Đạo hàm bằng số
# ---------------------------------------------------------------------------
def _as_point(x: ArrayLike) -> Array:
    """Bản sao float64 của điểm tính đạo hàm; báo lỗi nếu rỗng hoặc chứa NaN/vô cực."""
    point = np.array(x, dtype=float)
    if point.size == 0 or not np.all(np.isfinite(point)):
        raise ValueError(f"Điểm tính đạo hàm phải khác rỗng và hữu hạn, nhận shape={point.shape}")
    return point


def _check_step(delta: float, method: str) -> None:
    if not (np.isfinite(delta) and delta > 0):
        raise ValueError(f"Bước sai phân δ phải dương và hữu hạn, nhận {delta}")
    if method not in ("central", "forward"):
        raise ValueError(f"method phải là 'central' hoặc 'forward', nhận {method!r}")


def numerical_gradient(f: ScalarFn, x: ArrayLike, delta: float = 1e-5,
                       method: Method = "central") -> Array:
    """Xấp xỉ gradient của f: R^{shape} → R bằng sai phân (công thức 3.16 và 3.18).

    Sai phân trung tâm: ∂f/∂x_i ≈ [f(x + δe_i) − f(x − δe_i)] / (2δ), sai số O(δ²).
    Sai phân tiến:      ∂f/∂x_i ≈ [f(x + δe_i) − f(x)] / δ,           sai số O(δ).
    x có thể là vector (n,) hoặc ma trận (m, n); kết quả cùng shape với x, nên hàm
    dùng được cho cả đạo hàm theo ma trận (3.8).  Mẫu số lấy đúng khoảng cách giữa hai
    điểm sau khi làm tròn, (x_i + δ) − (x_i − δ), thay vì 2δ.
    Không sửa x truyền vào; f nhận bản sao nên cũng không sửa được điểm đang xét.
    Số lần gọi f: 2N (trung tâm) hoặc N + 1 (tiến), N = x.size.
    """
    point = _as_point(x)
    _check_step(delta, method)
    flat = point.reshape(-1)                         # view: sửa flat là sửa point
    grad = np.empty(flat.size)
    base = float(f(point.copy())) if method == "forward" else 0.0
    for i in range(flat.size):
        old = flat[i]
        flat[i] = up = old + delta
        plus = float(f(point.copy()))
        if method == "central":
            flat[i] = down = old - delta
            grad[i] = (plus - float(f(point.copy()))) / (up - down)
        else:
            grad[i] = (plus - base) / (up - old)
        flat[i] = old
    return grad.reshape(point.shape)


def numerical_jacobian(f: VectorFn, x: ArrayLike, delta: float = 1e-5,
                       method: Method = "central") -> Array:
    """Ma trận Jacobi J (m, n), J_ij = ∂f_i/∂x_j, của f: Rⁿ → Rᵐ bằng sai phân theo từng cột.

    Gradient theo bài giảng (3.9) là ∇f(x) = Jᵀ, shape (n, m).
    Số lần gọi f: 2n (trung tâm) hoặc n + 1 (tiến).
    """
    point = _as_point(x)
    if point.ndim != 1:
        raise ValueError(f"numerical_jacobian cần x là vector (n,), nhận shape={point.shape}")
    _check_step(delta, method)
    base = np.atleast_1d(np.asarray(f(point.copy()), dtype=float))
    J = np.empty((base.size, point.size))
    for j in range(point.size):
        up, down = point.copy(), point.copy()
        up[j] += delta
        if method == "central":
            down[j] -= delta
            J[:, j] = (np.atleast_1d(f(up)) - np.atleast_1d(f(down))) / (up[j] - down[j])
        else:
            J[:, j] = (np.atleast_1d(f(up)) - base) / (up[j] - point[j])
    return J


def numerical_hessian(f: ScalarFn, x: ArrayLike, delta: float = 1e-4) -> Array:
    """Ma trận Hessian (n, n) của f: Rⁿ → R bằng sai phân trung tâm bậc hai.

    H_ij ≈ [f(x+δe_i+δe_j) − f(x+δe_i−δe_j) − f(x−δe_i+δe_j) + f(x−δe_i−δe_j)] / (4δ²).
    Công thức đối xứng theo (i, j) nên H trả về đối xứng; sai số cắt cụt O(δ²), sai số
    làm tròn cỡ eps·|f|/δ², vì vậy δ mặc định là 1e-4 ≈ eps^(1/4) chứ không phải 1e-5.
    Số lần gọi f: 2n(n + 1).
    """
    point = _as_point(x)
    if point.ndim != 1:
        raise ValueError(f"numerical_hessian cần x là vector (n,), nhận shape={point.shape}")
    _check_step(delta, "central")
    n = point.size
    H = np.empty((n, n))
    shift = np.eye(n) * delta
    for i in range(n):
        for j in range(i, n):
            H[i, j] = H[j, i] = (float(f(point + shift[i] + shift[j]))
                                 - float(f(point + shift[i] - shift[j]))
                                 - float(f(point - shift[i] + shift[j]))
                                 + float(f(point - shift[i] - shift[j]))) / (4 * delta**2)
    return H


def relative_error(approx: ArrayLike, exact: ArrayLike, floor: float = 0.0) -> float:
    """‖approx − exact‖_F / max(‖approx‖_F, ‖exact‖_F, floor); bằng 0 khi mẫu số bằng 0.

    Tại điểm dừng ∇f ≈ 0 nên sai số tương đối thuần túy chỉ còn là tỉ số hai nhiễu làm tròn.
    Khi kiểm tra gradient ở điểm như vậy, truyền floor = |f(x)|: sai số làm tròn của sai phân
    trung tâm cỡ eps·|f(x)|/δ, nên phép chia cho |f(x)| giữ đúng thang đo của bài toán.
    """
    a, b = np.asarray(approx, dtype=float), np.asarray(exact, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Hai mảng khác shape: {a.shape} và {b.shape}")
    if not floor >= 0:
        raise ValueError(f"floor phải không âm, nhận {floor}")
    scale = max(np.sqrt(np.sum(a**2)), np.sqrt(np.sum(b**2)), floor)
    return 0.0 if scale == 0 else float(np.sqrt(np.sum((a - b) ** 2)) / scale)


def gradient_error_curve(f: ScalarFn, gradient: Array, x: ArrayLike, deltas: ArrayLike,
                         method: Method = "central") -> Array:
    """Sai số tương đối của numerical_gradient so với gradient giải tích, với từng δ."""
    return np.array([relative_error(numerical_gradient(f, x, d, method), gradient)
                     for d in np.asarray(deltas, dtype=float)])


# ---------------------------------------------------------------------------
# 2. Bảng đạo hàm giải tích (mục 3.6 và bảng đạo hàm cơ bản của bài giảng)
# ---------------------------------------------------------------------------
def grad_det(X: ArrayLike) -> Array:
    """∇ det X = ma trận phần phụ đại số = adj(X)ᵀ; khi X khả nghịch bằng det(X)·X⁻ᵀ (3.6.10).

    Công thức phần phụ đại số đúng cả khi det X = 0, ví dụ X = diag(1, 0) cho ∇ det X = diag(0, 1).
    Dùng adjugate của Chương 1, độ phức tạp O(n⁵), đủ cho n nhỏ.
    """
    return np.asarray(adjugate(X), dtype=float).T + 0.0        # + 0.0 đổi −0.0 thành 0.0 khi in


@dataclass(frozen=True)
class DerivativeRule:
    """Một dòng của bảng đạo hàm: f(tham số, x) và ∇f theo công thức đóng.

    sample(rng) sinh bộ (tham số..., x) có shape cố ý không vuông khi được,
    để test bắt được lỗi nhầm A với Aᵀ hoặc nhầm chiều.
    """

    name: str
    formula: str
    value: Callable[..., float]
    gradient: Callable[..., Array]
    sample: Callable[[np.random.Generator], tuple]

    def instance(self, rng: np.random.Generator) -> tuple[ScalarFn, Array, Array]:
        """Trả (hàm một biến x ↦ f, gradient giải tích tại x₀, điểm x₀)."""
        *params, x = self.sample(rng)
        return (lambda z: self.value(*params, z)), self.gradient(*params, x), x


def _invertible(rng: np.random.Generator, n: int) -> Array:
    return rng.normal(size=(n, n)) + n * np.eye(n)


DERIVATIVE_TABLE: tuple[DerivativeRule, ...] = (
    DerivativeRule("aᵀx", "a",
                   lambda a, x: a @ x, lambda a, x: a.copy(),
                   lambda r: (r.normal(size=4), r.normal(size=4))),
    DerivativeRule("xᵀx = ‖x‖²", "2x",
                   lambda x: x @ x, lambda x: 2 * x,
                   lambda r: (r.normal(size=4),)),
    DerivativeRule("xᵀAx", "(A + Aᵀ)x",
                   lambda A, x: x @ A @ x, lambda A, x: (A + A.T) @ x,
                   lambda r: (r.normal(size=(4, 4)), r.normal(size=4))),
    DerivativeRule("‖Ax − b‖²", "2Aᵀ(Ax − b)",
                   lambda A, b, x: np.sum((A @ x - b) ** 2),
                   lambda A, b, x: 2 * A.T @ (A @ x - b),
                   lambda r: (r.normal(size=(5, 3)), r.normal(size=5), r.normal(size=3))),
    DerivativeRule("aᵀx·xᵀb", "(abᵀ + baᵀ)x",
                   lambda a, b, x: (a @ x) * (x @ b),
                   lambda a, b, x: (np.outer(a, b) + np.outer(b, a)) @ x,
                   lambda r: (r.normal(size=4), r.normal(size=4), r.normal(size=4))),
    DerivativeRule("trace(X)", "I",
                   lambda X: np.trace(X), lambda X: np.eye(len(X)),
                   lambda r: (r.normal(size=(3, 3)),)),
    DerivativeRule("trace(AX)", "Aᵀ",
                   lambda A, X: np.trace(A @ X), lambda A, X: A.T.copy(),
                   lambda r: (r.normal(size=(2, 3)), r.normal(size=(3, 2)))),
    DerivativeRule("trace(XᵀAX)", "(A + Aᵀ)X",
                   lambda A, X: np.trace(X.T @ A @ X), lambda A, X: (A + A.T) @ X,
                   lambda r: (r.normal(size=(3, 3)), r.normal(size=(3, 2)))),
    DerivativeRule("aᵀXb", "abᵀ",
                   lambda a, b, X: a @ X @ b, lambda a, b, X: np.outer(a, b),
                   lambda r: (r.normal(size=3), r.normal(size=2), r.normal(size=(3, 2)))),
    DerivativeRule("‖X‖_F²", "2X",
                   lambda X: np.sum(X**2), lambda X: 2 * X,
                   lambda r: (r.normal(size=(2, 3)),)),
    DerivativeRule("‖AX − B‖_F²", "2Aᵀ(AX − B)",
                   lambda A, B, X: np.sum((A @ X - B) ** 2),
                   lambda A, B, X: 2 * A.T @ (A @ X - B),
                   lambda r: (r.normal(size=(4, 3)), r.normal(size=(4, 2)), r.normal(size=(3, 2)))),
    DerivativeRule("trace(AᵀXB)", "ABᵀ",
                   lambda A, B, X: np.trace(A.T @ X @ B), lambda A, B, X: A @ B.T,
                   lambda r: (r.normal(size=(3, 2)), r.normal(size=(4, 2)), r.normal(size=(3, 4)))),
    DerivativeRule("det X", "det(X)·X⁻ᵀ = adj(X)ᵀ",
                   lambda X: det_gauss(X), lambda X: grad_det(X),
                   lambda r: (_invertible(r, 3),)),
)


def linear_map_gradient(A: ArrayLike) -> Array:
    """f(x) = Ax với A (m, n): theo (3.9) ∇f = Aᵀ, shape (n, m); Jacobi J = A (mục 3.6.2)."""
    return np.asarray(A, dtype=float).T.copy()


# ---------------------------------------------------------------------------
# 3. Quy tắc tích và quy tắc chuỗi
# ---------------------------------------------------------------------------
def product_rule(f: VectorFn, grad_f: Callable[[Array], Array],
                 g: VectorFn, grad_g: Callable[[Array], Array], x: ArrayLike) -> Array:
    """∇(f(x)ᵀg(x)) = ∇f(x)·g(x) + ∇g(x)·f(x) (3.11); ∇f, ∇g shape (n, m), f, g shape (m,).

    Hai số hạng không đổi chỗ được thừa số: g·∇f có shape (m,)·(n, m), không nhân được khi n ≠ m.
    """
    point = _as_point(x)
    return grad_f(point) @ np.asarray(g(point)) + grad_g(point) @ np.asarray(f(point))


def chain_rule(f: VectorFn, grad_f: Callable[[Array], Array],
               grad_g: Callable[[Array], Array], x: ArrayLike) -> Array:
    """∇(g∘f)(x) = ∇f(x)·∇g(f(x)) (3.13); ∇f shape (n, m), ∇g shape (m, k), kết quả (n, k).

    Thứ tự nhân cố định: hàm trong trước, hàm ngoài sau (ngược với J_{g∘f} = J_g·J_f).
    """
    point = _as_point(x)
    return grad_f(point) @ grad_g(np.asarray(f(point), dtype=float))


# ---------------------------------------------------------------------------
# 4. Khai triển Taylor nhiều biến (3.19), (3.20)
# ---------------------------------------------------------------------------
def taylor_approximation(value: float, gradient: ArrayLike, hessian: ArrayLike | None,
                         center: ArrayLike, points: ArrayLike, order: Literal[1, 2] = 2) -> Array:
    """Giá trị xấp xỉ Taylor tại các điểm, points shape (k, n) hoặc (n,).

    Bậc 1: f(x₀) + ∇f(x₀)ᵀd;  bậc 2: thêm ½·dᵀ∇²f(x₀)d, với d = x − x₀.
    Sai số cỡ ‖d‖² (bậc 1) và ‖d‖³ (bậc 2) khi f đủ trơn.
    """
    if order not in (1, 2):
        raise ValueError(f"order phải là 1 hoặc 2, nhận {order}")
    x0 = _as_point(center)
    d = np.atleast_2d(np.asarray(points, dtype=float)) - x0          # (k, n)
    approx = value + d @ np.asarray(gradient, dtype=float)
    if order == 2:
        if hessian is None:
            raise ValueError("Khai triển bậc 2 cần Hessian")
        approx = approx + 0.5 * np.sum((d @ np.asarray(hessian, dtype=float)) * d, axis=1)
    return approx


# ---------------------------------------------------------------------------
# 5. Hàm mất mát của bài ứng dụng ML
# ---------------------------------------------------------------------------
def _design(X: ArrayLike, y: ArrayLike, w: ArrayLike) -> tuple[Array, Array, Array]:
    X, y, w = (np.asarray(v, dtype=float) for v in (X, y, w))
    if X.ndim != 2 or y.shape != (X.shape[0],) or w.shape != (X.shape[1],):
        raise ValueError(f"Cần X (n, d), y (n,), w (d,); nhận {X.shape}, {y.shape}, {w.shape}")
    return X, y, w


def ridge_loss(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> float:
    """L(w) = ‖Xw − y‖² + lam·‖w‖², với lam (λ) ≥ 0 là hệ số chính quy hóa."""
    X, y, w = _design(X, y, w)
    return float(np.sum((X @ w - y) ** 2) + lam * (w @ w))


def ridge_gradient(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> Array:
    """∇L(w) = 2Xᵀ(Xw − y) + 2·lam·w (dòng ‖Ax − b‖² và xᵀx của bảng đạo hàm)."""
    X, y, w = _design(X, y, w)
    return 2 * X.T @ (X @ w - y) + 2 * lam * w


def ridge_hessian(X: ArrayLike, lam: float = 0.0) -> Array:
    """∇²L = 2(XᵀX + lam·I), không phụ thuộc w; xác định dương khi lam > 0 hoặc X có hạng đủ cột."""
    X = np.asarray(X, dtype=float)
    return 2 * (X.T @ X + lam * np.eye(X.shape[1]))


def ridge_solution(X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> Array:
    """Nghiệm ∇L(w) = 0, tức (XᵀX + lam·I)w = Xᵀy, giải bằng gauss_jordan_solve của Chương 1."""
    X, y, _ = _design(X, y, np.zeros(np.shape(X)[1]))
    return gauss_jordan_solve(X.T @ X + lam * np.eye(X.shape[1]), (X.T @ y)[:, None])[:, 0]


def _sigmoid(z: Array) -> Array:
    """σ(z) = 1/(1 + e^(−z)) = exp(−log(1 + e^(−z))), dùng logaddexp để không tràn số."""
    return np.exp(-np.logaddexp(0.0, -z))


def logistic_loss(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> float:
    """L(w) = (1/n)Σ[log(1 + e^{x_iᵀw}) − y_i·x_iᵀw] + (lam/2)‖w‖², cùng dạng với Chương 5."""
    X, y, w = _design(X, y, w)
    z = X @ w
    return float(np.mean(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * (w @ w))


def logistic_gradient(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> Array:
    """∇L(w) = Xᵀ(σ(Xw) − y)/n + lam·w."""
    X, y, w = _design(X, y, w)
    return X.T @ (_sigmoid(X @ w) - y) / len(y) + lam * w


def logistic_hessian(w: ArrayLike, X: ArrayLike, y: ArrayLike, lam: float = 0.0) -> Array:
    """∇²L(w) = XᵀDX/n + lam·I với D = diag(σ_i(1 − σ_i)); y không xuất hiện trong Hessian."""
    X, y, w = _design(X, y, w)
    s = _sigmoid(X @ w)
    return X.T @ ((s * (1 - s))[:, None] * X) / len(y) + lam * np.eye(X.shape[1])


def hessian_certificate(H: ArrayLike) -> tuple[str, Array | None]:
    """Phân loại Hessian bằng tiêu chuẩn Sylvester (Chương 2); nếu xác định dương thì kèm L của Cholesky."""
    label = classify_definiteness(H)
    return label, (cholesky(H) if label == "positive_definite" else None)
