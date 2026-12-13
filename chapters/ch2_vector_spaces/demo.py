"""Run from the repository root with python -m chapters.ch2_vector_spaces.demo."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chapters.ch1_linear_algebra.src.linear_algebra import matmul, transpose

from .src.vector_spaces import (
    characteristic_polynomial,
    cholesky,
    classify_definiteness,
    coordinates,
    eigenspace,
    extract_basis,
    gram_schmidt,
    image_kernel,
    is_linearly_independent,
    leading_principal_minors,
    matrix_of_linear_map,
    norm_p,
    orthogonal_diagonalize,
    pca,
    polynomial_roots,
    power_by_diagonalization,
    similar_matrix,
    span_dimension,
    system_rank,
    trace,
    transition_matrix,
)

# Đề mẫu từ bài giảng Chương 2.
GS_SYSTEM = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1]], dtype=float)
R3_B = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=float)          # VD2
R3_S = np.array([[1, 2, 3], [0, 1, 0], [0, 0, 1]], dtype=float)
R4_B = np.array([[1, 1, 1, 1], [0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1]], dtype=float)  # VD3
R4_S = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 0]], dtype=float)
RANK_SYSTEM = np.array([[1, 0, 2, 1], [2, 2, 1, 2], [0, 2, 0, 1], [-1, 0, 1, 0]], dtype=float)
EIGEN_B = np.array([[3, -2, 0], [-2, 3, 0], [0, 0, 5]], dtype=float)
DEFINITENESS = {                                                          # VD6, VD7
    "VD6 A": [[2, 1], [1, 2]], "VD6 B": [[1, -1], [-1, 1]], "VD6 C": [[1, 1], [1, 1]],
    "VD7 A": [[5, 2, -1], [2, 1, -1], [-1, -1, 3]],
    "VD7 C": [[-5, -2, 1], [-2, -1, 1], [1, 1, -3]],
}
LECTURE_D = np.array([[1, 1 - 1j], [1j, -1], [0, 1]])                     # VD7: U = Dᴴ·D


def lecture_map(v):
    """VD8: f(x, y, z) = (2x, x + y, x − y, x + z)."""
    x, y, z = v
    return np.array([2 * x, x + y, x - y, x + z])


def lecture_change_of_basis():
    """VD2: P(B→S) và [u]_B với u = 2s₁ − 3s₂ + 5s₃, tức [u]_S = (2, −3, 5)."""
    A = transition_matrix(R3_B, R3_S)
    u_S = np.array([2.0, -3.0, 5.0])
    return A, matmul(A, u_S[:, None])[:, 0], matmul(transpose(R3_S), u_S[:, None])[:, 0]


def derivative_map_p3():
    """Bài cơ bản tự đặt: D(p) = p′ trên P₃[x].

    Cơ sở chính tắc E = {1, x, x², x³}; cơ sở mới B = {1, 1+x, 1+x+x², 1+x+x²+x³}.
    Trả ma trận D trong E, Im/Ker, P = P(E→B) (cột = tọa độ vector của B trong E),
    ma trận trong B là D_B = P⁻¹·D·P.
    """
    def derivative(coefficients):                    # (a₀, a₁, a₂, a₃) ↦ (a₁, 2a₂, 3a₃, 0)
        a0, a1, a2, a3 = coefficients
        return np.array([a1, 2 * a2, 3 * a3, 0.0])

    D = matrix_of_linear_map(derivative, 4)
    P = transpose(np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], float))
    return D, image_kernel(D), P, similar_matrix(D, P)


def exam_scores():
    """Bài ứng dụng ML tự đặt: điểm Toán, Lý, Văn của 10 học sinh, PCA k = 2."""
    return np.array([[8.0, 7.5, 6.0], [6.5, 6.0, 7.5], [9.0, 8.5, 5.5], [5.0, 5.5, 8.0],
                     [7.0, 7.0, 6.5], [8.5, 9.0, 6.0], [6.0, 5.0, 7.0], [7.5, 8.0, 7.0],
                     [9.5, 9.0, 5.0], [5.5, 6.0, 8.5]])


def orthogonality_loss(sizes=range(2, 13)):
    """‖QᵀQ − I‖∞ của Gram-Schmidt cổ điển và cải tiến trên các cột của ma trận Hilbert."""
    rows = []
    for n in sizes:
        i = np.arange(n)
        H = 1.0 / (i[:, None] + i[None, :] + 1)
        losses = []
        for modified in (False, True):
            try:
                Q = gram_schmidt(H, modified=modified)   # các hàng của H (đối xứng) là vector
                losses.append(np.max(np.abs(Q.T @ Q - np.eye(n))))
            except ValueError:                           # mất chính xác tới mức bị coi là phụ thuộc
                losses.append(np.nan)
        rows.append((n, np.linalg.cond(H), *losses))
    return rows


def main():
    output = Path("outputs/ch2")
    output.mkdir(parents=True, exist_ok=True)
    np.set_printoptions(precision=5, suppress=True)

    print("Hạng hệ VD1:", system_rank(RANK_SYSTEM),
          "| độc lập:", is_linearly_independent(RANK_SYSTEM),
          "| chỉ số cơ sở:", extract_basis(RANK_SYSTEM)[0],
          "| số chiều span:", span_dimension(RANK_SYSTEM))
    Q = gram_schmidt(GS_SYSTEM)
    print("Gram-Schmidt Q (cột):\n", Q, "\nQᵀQ:\n", Q.T @ Q)
    A, u_B, u = lecture_change_of_basis()
    print("P(B→S):\n", A, "\n[u]_B =", u_B, "| u =", u, "| giải trực tiếp:", coordinates(u, R3_B))
    print("R⁴: P(B→S):\n", transition_matrix(R4_B, R4_S),
          "\n[u]_B với [u]_S=(1,−2,3,−4):", transition_matrix(R4_B, R4_S) @ [1, -2, 3, -4])

    M = matrix_of_linear_map(lecture_map, 3)
    parts = image_kernel(M)
    print("Ma trận của f:\n", M, "\nCơ sở Im f (cột):\n", parts.image,
          "\nCơ sở Ker f:", parts.kernel.T.tolist(),
          "\ndim Im =", parts.rank, "dim Ker =", parts.nullity)

    print("det(B − λI):", characteristic_polynomial(EIGEN_B), "| λ:", polynomial_roots(
        characteristic_polynomial(EIGEN_B)))
    for lam in (1.0, 5.0):
        print(f"N_{lam:g}:\n", eigenspace(EIGEN_B, lam))
    P, D = orthogonal_diagonalize(EIGEN_B)
    print("P:\n", P, "\nD:\n", D, "\nB³ = P·D³·Pᵀ:\n", power_by_diagonalization(EIGEN_B, 3))
    print("trace B =", trace(EIGEN_B), "= Σλ =", np.trace(D))

    for name, matrix in DEFINITENESS.items():
        print(name, leading_principal_minors(matrix), classify_definiteness(matrix))
    U = LECTURE_D.conj().T @ LECTURE_D
    print("U = DᴴD:\n", U, classify_definiteness(U), "\nL (Cholesky của U):\n", cholesky(U))
    print("L (Cholesky của VD7 A):\n", cholesky(DEFINITENESS["VD7 A"]))

    D3, parts3, P3, D3_new = derivative_map_p3()
    print("D trên P₃[x]:\n", D3, "\ndim Im =", parts3.rank, "dim Ker =", parts3.nullity,
          "\nKer:", parts3.kernel.T, "\nD trong cơ sở B:\n", D3_new)

    scores = exam_scores()
    result = pca(scores, 2)
    print("PCA: trị riêng", result.explained_variance, "| tỉ lệ phương sai:",
          result.explained_variance / np.trace(np.cov(scores, rowvar=False)),
          "\nThành phần chính:\n", result.components)

    for n, cond, classical, modified in orthogonality_loss():
        print(f"Hilbert n={n}: cond={cond:.1e}, CGS {classical:.1e}, MGS {modified:.1e}")

    theta = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(5, 5))
    for p in (1, 1.5, 2, 4, np.inf):
        directions = np.column_stack((np.cos(theta), np.sin(theta)))
        ball = np.array([d / norm_p(d, p) for d in directions])       # điểm có ‖x‖ₚ = 1
        ax.plot(*ball.T, label="p = ∞" if p == np.inf else f"p = {p:g}")
    ax.set(aspect="equal", title="Hình cầu đơn vị ‖x‖ₚ = 1 trong R²")
    ax.legend()
    fig.savefig(output / "unit_balls.png")
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.scatter(*result.scores.T)
    for index, (x, y) in enumerate(result.scores):
        ax.annotate(str(index + 1), (x, y))
    ax.set(xlabel="PC1", ylabel="PC2", title="Điểm thi chiếu lên 2 thành phần chính")
    fig.savefig(output / "pca.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
