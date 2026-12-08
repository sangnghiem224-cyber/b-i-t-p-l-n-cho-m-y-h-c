"""Run from the repository root with python -m chapters.ch3_matrix_calculus.demo."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chapters.ch1_linear_algebra.demo import housing_data
from chapters.ch1_linear_algebra.src.linear_algebra import det_gauss
from chapters.ch5_optimization.demo import logistic_problem

from .src.matrix_calculus import (
    DERIVATIVE_TABLE,
    chain_rule,
    grad_det,
    gradient_error_curve,
    hessian_certificate,
    linear_map_gradient,
    logistic_gradient,
    logistic_hessian,
    numerical_gradient,
    numerical_hessian,
    numerical_jacobian,
    product_rule,
    relative_error,
    ridge_gradient,
    ridge_hessian,
    ridge_loss,
    ridge_solution,
    taylor_approximation,
)


# Đề mẫu từ bài giảng Chương 3 ------------------------------------------------
def lecture_quadratic():
    """VD7: f(x₁, x₂) = x₁² − 2x₁x₂ + 2x₂², ∇f = (2x₁ − 2x₂, 4x₂ − 2x₁), ∇²f = [[2, −2], [−2, 4]]."""
    def f(x):
        return x[0] ** 2 - 2 * x[0] * x[1] + 2 * x[1] ** 2

    def gradient(x):
        return np.array([2 * x[0] - 2 * x[1], 4 * x[1] - 2 * x[0]])

    return f, gradient, np.array([[2.0, -2.0], [-2.0, 4.0]])


def lecture_vector_map(x):
    """VD9: f(x, y) = (x + y, xy, x − y), ∇f = [[1, y, 1], [1, x, −1]] shape (2, 3)."""
    return np.array([x[0] + x[1], x[0] * x[1], x[0] - x[1]])


def lecture_vector_map_gradient(x):
    return np.array([[1.0, x[1], 1.0], [1.0, x[0], -1.0]])


def lecture_product_rule():
    """VD10: f = (x, x + y, y), g = (x, x − y, y); fᵀg = 2x² nên ∇(fᵀg) = (4x, 0)."""
    def f(v):
        return np.array([v[0], v[0] + v[1], v[1]])

    def g(v):
        return np.array([v[0], v[0] - v[1], v[1]])

    grad_f = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])          # (2, 3), theo (3.9)
    grad_g = np.array([[1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
    return f, (lambda v: grad_f), g, (lambda v: grad_g)


def lecture_chain_rule():
    """VD11: f(x, y, z) = (y, z, x), g(u) = (u₁ + u₃, u₂ − u₃); ∇(g∘f) = [[1, −1], [1, 0], [0, 1]]."""
    def f(v):
        return np.array([v[1], v[2], v[0]])

    def g(u):
        return np.array([u[0] + u[2], u[1] - u[2]])

    grad_f = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    grad_g = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    return f, (lambda v: grad_f), g, (lambda u: grad_g)


# Hàm dùng cho đồ thị sai số theo δ và khai triển Taylor -------------------------
def smooth_function():
    """f(x, y) = eˣ·cos y + x·y², có đạo hàm bậc ba khác 0 nên thấy rõ bậc sai số."""
    def f(v):
        return np.exp(v[0]) * np.cos(v[1]) + v[0] * v[1] ** 2

    def gradient(v):
        return np.array([np.exp(v[0]) * np.cos(v[1]) + v[1] ** 2,
                         -np.exp(v[0]) * np.sin(v[1]) + 2 * v[0] * v[1]])

    def hessian(v):
        return np.array([[np.exp(v[0]) * np.cos(v[1]), -np.exp(v[0]) * np.sin(v[1]) + 2 * v[1]],
                         [-np.exp(v[0]) * np.sin(v[1]) + 2 * v[1], -np.exp(v[0]) * np.cos(v[1]) + 2 * v[0]]])

    return f, gradient, hessian, np.array([0.5, 1.0])


def taylor_errors(radii=np.logspace(-3, 0, 13)):
    """Sai số |f − T₁| và |f − T₂| lớn nhất trên 16 hướng, ứng với từng bán kính r = ‖x − x₀‖."""
    f, gradient, hessian, x0 = smooth_function()
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    rows = []
    for r in radii:
        points = x0 + r * directions
        exact = np.array([f(p) for p in points])
        errors = [np.max(np.abs(exact - taylor_approximation(f(x0), gradient(x0), hessian(x0),
                                                             x0, points, order)))
                  for order in (1, 2)]
        rows.append((r, *errors))
    return np.array(rows)


# Bài cơ bản tự đặt -------------------------------------------------------------
BASIC_A = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 3.0]])
BASIC_a = np.array([1.0, 0.0, -1.0])
BASIC_b = np.array([0.0, 1.0, 2.0])
BASIC_X0 = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])


def basic_matrix_function(X):
    """f(X) = trace(XᵀAX) + aᵀXb + det X với X là ma trận 3×3."""
    return np.trace(X.T @ BASIC_A @ X) + BASIC_a @ X @ BASIC_b + det_gauss(X)


def basic_matrix_gradient(X):
    """Cộng ba dòng của bảng đạo hàm: (A + Aᵀ)X + abᵀ + det(X)·X⁻ᵀ."""
    return (BASIC_A + BASIC_A.T) @ X + np.outer(BASIC_a, BASIC_b) + grad_det(X)


# Bài ứng dụng ML tự đặt ----------------------------------------------------------
RIDGE_LAMBDA = 0.5


def ridge_problem():
    """Dữ liệu giá căn hộ của Chương 1, L(w) = ‖Xw − y‖² + λ‖w‖² với λ = 0,5."""
    X, y = housing_data()
    w_star = ridge_solution(X, y, RIDGE_LAMBDA)
    return X, y, w_star


def main():
    output = Path("outputs/ch3")
    output.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=6, suppress=True)
    x = np.array([1.0, 2.0])

    f, gradient, hessian = lecture_quadratic()
    print("VD7 ∇f(1, 2):", gradient(x), "| số:", numerical_gradient(f, x),
          "\n    ∇²f số:\n", numerical_hessian(f, x), "\n    Sylvester:", hessian_certificate(hessian)[0])
    print("VD9 ∇f (n×m):\n", lecture_vector_map_gradient(x),
          "\n    Jᵀ số:\n", numerical_jacobian(lecture_vector_map, x).T)
    f, grad_f, g, grad_g = lecture_product_rule()
    print("VD10 quy tắc tích:", product_rule(f, grad_f, g, grad_g, x),
          "| số:", numerical_gradient(lambda v: f(v) @ g(v), x))
    f, grad_f, g, grad_g = lecture_chain_rule()
    point = np.array([1.0, 2.0, 3.0])
    print("VD11 quy tắc chuỗi:\n", chain_rule(f, grad_f, grad_g, point),
          "\n    Jᵀ số:\n", numerical_jacobian(lambda v: g(f(v)), point).T)

    rng = np.random.default_rng(3)
    A, b, v = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=3)
    print("∇‖Ax − b‖² sai số tương đối:",
          relative_error(numerical_gradient(lambda z: np.sum((A @ z - b) ** 2), v), 2 * A.T @ (A @ v - b)))
    X = rng.normal(size=(2, 3))
    print("∇‖X‖_F² sai số tương đối:", relative_error(numerical_gradient(lambda Z: np.sum(Z**2), X), 2 * X))
    print("∇(Ax) = Aᵀ:", relative_error(numerical_jacobian(lambda z: A @ z, v).T, linear_map_gradient(A)))

    print("\nBảng đạo hàm (sai phân trung tâm, δ = 1e-5):")
    table_rng = np.random.default_rng(42)
    for rule in DERIVATIVE_TABLE:
        f_rule, exact, point = rule.instance(table_rng)
        print(f"  {rule.name:<14} ∇ = {rule.formula:<22} sai số {relative_error(numerical_gradient(f_rule, point), exact):.1e}")
    singular = np.diag([1.0, 0.0])
    print("∇ det tại diag(1, 0):", grad_det(singular).tolist(),
          "| số:", numerical_gradient(det_gauss, singular).tolist())

    f, gradient, hessian, x0 = smooth_function()
    deltas = np.logspace(-14, -1, 53)
    curves = {method: gradient_error_curve(f, gradient(x0), x0, deltas, method)
              for method in ("forward", "central")}
    for method, errors in curves.items():
        best = np.argmin(errors)
        print(f"{method}: δ tốt nhất ≈ {deltas[best]:.1e}, sai số {errors[best]:.1e}")
    fig, ax = plt.subplots()
    for method, errors in curves.items():
        ax.loglog(deltas, errors, marker=".", label=f"sai phân {'tiến' if method == 'forward' else 'trung tâm'}")
    ax.loglog(deltas, deltas, "--", color="gray", label="O(δ)")
    ax.loglog(deltas, deltas**2, ":", color="gray", label="O(δ²)")
    ax.set(xlabel="δ", ylabel="sai số tương đối", ylim=(1e-13, 1), title="Sai số gradient số theo δ")
    ax.legend()
    fig.savefig(output / "gradient_error.png")
    plt.close(fig)

    rows = taylor_errors()
    print("Taylor (r, sai số bậc 1, sai số bậc 2):\n", rows[::3])
    fig, ax = plt.subplots()
    ax.loglog(rows[:, 0], rows[:, 1], marker="o", label="bậc 1")
    ax.loglog(rows[:, 0], rows[:, 2], marker="s", label="bậc 2")
    ax.loglog(rows[:, 0], rows[:, 0] ** 2, "--", color="gray", label="r²")
    ax.loglog(rows[:, 0], rows[:, 0] ** 3, ":", color="gray", label="r³")
    ax.set(xlabel="r = ‖x − x₀‖", ylabel="sai số lớn nhất", title="Sai số khai triển Taylor tại (0,5; 1)")
    ax.legend()
    fig.savefig(output / "taylor_error.png")
    plt.close(fig)

    exact = basic_matrix_gradient(BASIC_X0)
    print("\nBài cơ bản: f(X₀) =", basic_matrix_function(BASIC_X0), "\n∇f(X₀):\n", exact,
          "\nsai số so với gradient số:", relative_error(numerical_gradient(basic_matrix_function, BASIC_X0), exact))

    X, y, w_star = ridge_problem()
    H = ridge_hessian(X, RIDGE_LAMBDA)
    label, L = hessian_certificate(H)
    w = np.zeros(3)
    print("\nRidge: ∇L(0) giải tích", ridge_gradient(w, X, y, RIDGE_LAMBDA),
          "| sai số so với số", relative_error(numerical_gradient(lambda z: ridge_loss(z, X, y, RIDGE_LAMBDA), w),
                                               ridge_gradient(w, X, y, RIDGE_LAMBDA)))
    print("Hessian 2(XᵀX + λI):\n", H, "\nSylvester:", label, "| L của Cholesky:\n", L,
          "\nsai số Hessian số:", relative_error(numerical_hessian(lambda z: ridge_loss(z, X, y, RIDGE_LAMBDA), w), H))
    print("w* =", w_star, "| ‖∇L(w*)‖ =", np.sqrt(np.sum(ridge_gradient(w_star, X, y, RIDGE_LAMBDA) ** 2)))

    objective, gradient5, hessian5 = logistic_problem()
    data = np.array([[-2, 0], [-1, -1], [0, -1], [0, 1], [1, 1], [2, 0]], dtype=float)
    labels = np.array([0, 0, 1, 0, 1, 1], dtype=float)
    w0 = np.array([-2.0, 2.0])
    print("\nLogistic (dữ liệu Chương 5) tại w₀ = (−2, 2):",
          "\n  ∇ Chương 3", logistic_gradient(w0, data, labels, 0.2), "| Chương 5", gradient5(w0),
          "\n  sai số so với gradient số", relative_error(numerical_gradient(objective, w0),
                                                       logistic_gradient(w0, data, labels, 0.2)),
          "\n  Hessian:", hessian_certificate(logistic_hessian(w0, data, labels, 0.2))[0],
          "| sai số so với Chương 5", relative_error(logistic_hessian(w0, data, labels, 0.2), hessian5(w0)))


if __name__ == "__main__":
    main()
