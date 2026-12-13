"""Run from the repository root with python -m chapters.ch1_linear_algebra.demo."""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from .src.linear_algebra import (
    det_gauss,
    det_laplace,
    gauss_jordan_solve,
    inverse_adjugate,
    inverse_gauss_jordan,
    matmul,
    matrix_power,
    rank,
    row_echelon,
    solve_linear_system,
    transpose,
)

# Đề mẫu từ bài giảng Chương 1, mục 1.3 và 1.4.
LECTURE_A3 = np.array([[1, 2, -1], [1, 2, 1], [2, 3, 0]], dtype=float)      # det = 2
LECTURE_RANK = np.array([[1, 2, 3, 1, 2], [2, 3, 1, 2, 3],
                         [3, 1, 2, 3, 1], [3, 5, 4, 3, 5]], dtype=float)    # Vd2, hạng 3
LECTURE_A4 = np.array([[-1, 0, 1, -1], [2, 1, -3, 4],
                       [1, 2, -2, 8], [-2, 0, 2, 1]], dtype=float)          # Vd1, ma trận A
LECTURE_B4 = np.array([[1, 1, 1, 1], [2, 2, 3, 5],
                       [3, 3, 4, 5], [1, 1, 1, 2]], dtype=float)            # Vd1, ma trận B


def parameter_m_condition():
    """Vd6: det A(m) bằng Laplace trên ma trận ký hiệu, rồi giải det = 0."""
    m = sp.symbols("m")
    A = np.array([[m + 1, 1, 3], [2, m + 2, 0], [2 * m, 1, 3]], dtype=object)
    determinant = sp.factor(sp.expand(det_laplace(A)))
    return m, determinant, sorted(sp.solve(determinant, m))


def matrix_equation(A, B):
    """Vd2: (X − A)·Aᵀ = B ⇒ X = A + B·(Aᵀ)⁻¹, cần A khả nghịch."""
    return np.asarray(A, dtype=float) + matmul(B, inverse_gauss_jordan(transpose(A)))


def parametric_system(m):
    """Bài cơ bản tự đặt: mx+y+z = x+my+z = x+y+mz = 1; det = (m−1)²(m+2)."""
    A = np.array([[m, 1, 1], [1, m, 1], [1, 1, m]], dtype=float)
    return solve_linear_system(A, np.ones(3))


def housing_data():
    """Bài ứng dụng ML tự đặt: giá căn hộ (tỷ đồng) theo diện tích (m²) và số phòng."""
    area = np.array([30, 45, 50, 60, 72, 80, 95, 110], dtype=float)
    rooms = np.array([1, 2, 2, 2, 3, 3, 3, 4], dtype=float)
    price = np.array([1.5, 2.1, 2.4, 2.8, 3.5, 3.7, 4.3, 5.0])
    X = np.column_stack((np.ones_like(area), area, rooms))                 # (8, 3)
    return X, price


def normal_equation(X, y):
    """Giải (XᵀX)w = Xᵀy bằng Gauss-Jordan tự cài (không nghịch đảo tường minh)."""
    Xt = transpose(X)                                                       # (d, n)
    return gauss_jordan_solve(matmul(Xt, X), matmul(Xt, np.asarray(y)[:, None])[:, 0])


def determinant_timing(sizes=range(2, 9), seed=42):
    """Đo thời gian Laplace O(n!) và khử Gauss O(n³) trên cùng ma trận ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        A = rng.normal(size=(n, n))
        t0 = time.perf_counter(); d_laplace = det_laplace(A)
        t1 = time.perf_counter(); d_gauss = det_gauss(A)
        t2 = time.perf_counter()
        rows.append((n, t1 - t0, t2 - t1, abs(d_laplace - d_gauss)))
    return rows


def hilbert(n):
    i = np.arange(n)
    return 1.0 / (i[:, None] + i[None, :] + 1)


def conditioning_experiment(sizes=range(2, 12)):
    """Sai số ‖A·A⁻¹ − I‖∞ của Gauss-Jordan trên ma trận Hilbert so với số điều kiện."""
    rows = []
    for n in sizes:
        H = hilbert(n)
        try:
            residual = np.max(np.abs(matmul(H, inverse_gauss_jordan(H)) - np.eye(n)))
        except ValueError:
            residual = np.nan                                               # bị báo suy biến
        rows.append((n, np.linalg.cond(H), residual))
    return rows


def main():
    output = Path("outputs/ch1")
    output.mkdir(parents=True, exist_ok=True)

    print("det A (Laplace, Gauss):", det_laplace(LECTURE_A3), det_gauss(LECTURE_A3))
    print("A^-1 (Gauss-Jordan):\n", inverse_gauss_jordan(LECTURE_A3))
    print("A^-1 (adj/det):\n", inverse_adjugate(LECTURE_A3))
    print("rank 4x5:", rank(LECTURE_RANK), "| rank 3x5 (3 hàng đầu):", rank(LECTURE_RANK[:3]))
    print("Bậc thang:\n", row_echelon(LECTURE_RANK))
    m, determinant, roots = parameter_m_condition()
    print(f"det A(m) = {determinant}; khả nghịch khi m ∉ {roots}")
    print("Vd2, X:\n", matrix_equation(LECTURE_A4, LECTURE_B4))
    print("diag(2,-1,3)^5:\n", matrix_power(np.diag([2.0, -1.0, 3.0]), 5))
    for value in (0, 1, -2):
        solution = parametric_system(value)
        print(f"m={value}: {solution.status}, x_p={solution.particular}, "
              f"Ker={solution.null_basis.T.tolist()}")

    X, y = housing_data()
    w = normal_equation(X, y)
    print("w (Gauss-Jordan):", w, "| lstsq:", np.linalg.lstsq(X, y, rcond=None)[0])
    print("cond(X) =", np.linalg.cond(X), "cond(XᵀX) =", np.linalg.cond(X.T @ X))

    timing = determinant_timing()
    for n, t_laplace, t_gauss, diff in timing:
        print(f"n={n}: Laplace {t_laplace:.2e}s, Gauss {t_gauss:.2e}s, |chênh lệch| {diff:.1e}")
    fig, ax = plt.subplots()
    sizes = [row[0] for row in timing]
    ax.semilogy(sizes, [row[1] for row in timing], "o-", label="Laplace O(n!)")
    ax.semilogy(sizes, [row[2] for row in timing], "s-", label="Gauss O(n³)")
    ax.set(xlabel="n", ylabel="Thời gian (s)", title="Thời gian tính định thức")
    ax.legend()
    fig.savefig(output / "det_timing.png")
    plt.close(fig)

    conditioning = conditioning_experiment()
    for n, cond, residual in conditioning:
        print(f"Hilbert n={n}: cond={cond:.1e}, ‖HH⁻¹−I‖∞={residual:.1e}")
    fig, ax = plt.subplots()
    ax.loglog([row[1] for row in conditioning], [row[2] for row in conditioning], "o-",
              label="‖HH⁻¹ − I‖∞")
    ax.loglog([row[1] for row in conditioning],
              [row[1] * np.finfo(float).eps for row in conditioning], "--", label="cond·eps")
    ax.set(xlabel="Số điều kiện", ylabel="Sai số", title="Gauss-Jordan trên ma trận Hilbert")
    ax.legend()
    fig.savefig(output / "conditioning.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
