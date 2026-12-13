"""Chương 2. Không gian vector và ánh xạ tuyến tính, cài đặt tự viết.

Dùng lại API Chương 1 (matmul, transpose, rank, rref, null_space,
gauss_jordan_solve, inverse_gauss_jordan, det_gauss) thay cho toán tử chuẩn;
không dùng `@`, `np.dot`, `np.linalg.*` (RULES.md mục 3, quét bằng
chapters/ch1_linear_algebra/tests/test_no_forbidden_calls.py).

Quy ước: một hệ vector được truyền dưới dạng mảng (k, n), mỗi HÀNG là một vector
của Rⁿ (giống cách bài giảng liệt kê u₁, u₂, ...).  Ma trận liên kết B* có các
vector đó là CỘT.  Kết quả dạng "cơ sở" trả về ma trận có các vector là cột.
"""
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from chapters.ch1_linear_algebra.src.linear_algebra import (
    _as_matrix,
    det_gauss,
    gauss_jordan_solve,
    inverse_gauss_jordan,
    is_hermitian,
    is_symmetric,
    matmul,
    null_space,
    rank,
    rref,
    transpose,
)

Vector = NDArray
Matrix = NDArray


def _system(vectors: ArrayLike) -> Matrix:
    """Hệ k vector của Rⁿ (k hàng) → ma trận liên kết (n, k) có các vector là cột."""
    return transpose(_as_matrix(vectors))


def _inner(u: Vector, v: Vector) -> complex | float:
    """Tích vô hướng ⟨u, v⟩ = Σ conj(u_i)·v_i (với số thực là Σ u_i v_i)."""
    return np.sum(np.conj(u) * v)


# ---------------------------------------------------------------------------
# 1. Độc lập tuyến tính, hạng hệ vector, cơ sở, số chiều
# ---------------------------------------------------------------------------
def system_rank(vectors: ArrayLike) -> int:
    """rank(B) = rank(B*) (định lý: hạng hệ vector = hạng ma trận liên kết)."""
    return rank(_system(vectors))


def is_linearly_independent(vectors: ArrayLike) -> bool:
    """Hệ k vector độc lập tuyến tính ⇔ rank = k."""
    M = _as_matrix(vectors)
    return system_rank(M) == M.shape[0]


def extract_basis(vectors: ArrayLike) -> tuple[list[int], Matrix]:
    """Trích cơ sở của span từ hệ sinh: các vector ứng với cột pivot của RREF(B*).

    Trả (chỉ số các vector được giữ, ma trận (n, r) có các vector cơ sở là cột).
    Số chiều của span = r = len(chỉ số).
    """
    B = _system(vectors)
    _, pivots = rref(B)
    return pivots, B[:, pivots]


def span_dimension(vectors: ArrayLike) -> int:
    """dim span(B) = số vector của một cơ sở trích từ B = rank(B*)."""
    return len(extract_basis(vectors)[0])


# ---------------------------------------------------------------------------
# 2. Chuẩn
# ---------------------------------------------------------------------------
def norm_p(x: ArrayLike, p: float = 2) -> float:
    """‖x‖ₚ = (Σ|x_i|ᵖ)^(1/p) với p ≥ 1; ‖x‖∞ = max|x_i| khi p = np.inf.

    Chia trước cho max|x_i| để tránh tràn số khi |x_i|ᵖ quá lớn hoặc quá nhỏ:
    ‖x‖ₚ = s·(Σ|x_i/s|ᵖ)^(1/p), s = max|x_i|.  O(n).
    """
    a = np.abs(np.asarray(x, dtype=complex if np.iscomplexobj(x) else float)).ravel()
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError("Cần vector khác rỗng, không chứa NaN/vô cực")
    if not (p == np.inf or p >= 1):
        raise ValueError(f"Chuẩn ℓp cần p ≥ 1, nhận p={p}")
    s = float(np.max(a))
    if p == np.inf or s == 0:
        return s
    return s * float(np.sum((a / s) ** p) ** (1 / p))


def frobenius_norm(A: ArrayLike) -> float:
    """‖A‖_F = sqrt(Σ_ij |a_ij|²) = sqrt(trace(AᴴA))."""
    return norm_p(_as_matrix(A).ravel(), 2)


def trace(A: ArrayLike) -> float | complex:
    """trace(A) = Σ a_ii (ma trận vuông)."""
    M = _as_matrix(A, square=True)
    return np.sum(np.diag(M))


# ---------------------------------------------------------------------------
# 3. Tọa độ và đổi cơ sở
# ---------------------------------------------------------------------------
def coordinates(u: ArrayLike, basis: ArrayLike) -> Vector:
    """Tọa độ [u]_B: giải B*·[u]_B = u (B* có các vector của B là cột)."""
    B = _system(basis)
    if B.shape[0] != B.shape[1]:
        raise ValueError(f"Cơ sở của Rⁿ cần đúng n vector, nhận ma trận liên kết {B.shape}")
    return gauss_jordan_solve(B, np.asarray(u))


def transition_matrix(B: ArrayLike, S: ArrayLike) -> Matrix:
    """Ma trận chuyển P(B→S) theo bài giảng: (B* | S*) → (I | A), P(B→S) = A.

    Cột j của A là tọa độ của s_j trong cơ sở B, nên [u]_B = A·[u]_S.
    Raise ValueError nếu B hoặc S không phải cơ sở của Rⁿ.
    """
    Bs, Ss = _system(B), _system(S)
    n = Bs.shape[0]
    if Bs.shape != (n, n) or Ss.shape != (n, n):
        raise ValueError("B và S phải gồm đúng n vector của Rⁿ")
    if rank(Ss) < n:
        raise ValueError("S không phải là cơ sở (phụ thuộc tuyến tính)")
    try:
        return gauss_jordan_solve(Bs, Ss)                    # (B* | S*) → (I | A)
    except ValueError as error:
        raise ValueError("B không phải là cơ sở (phụ thuộc tuyến tính)") from error


# ---------------------------------------------------------------------------
# 4. Gram-Schmidt
# ---------------------------------------------------------------------------
def gram_schmidt(vectors: ArrayLike, modified: bool = True,
                 tol: float = 1e-12) -> Matrix:
    """Trực chuẩn hóa hệ độc lập tuyến tính, trả Q: (n, k) có các cột trực chuẩn.

    Cổ điển (modified=False): w_j = v_j − Σ_{i<j} ⟨q_i, v_j⟩ q_i, hệ số tính từ
    v_j gốc.  Cải tiến (modified=True): trừ lần lượt, hệ số tính từ w hiện tại
    ⟨q_i, w⟩, ít mất trực giao hơn khi các vector gần phụ thuộc.
    Raise ValueError khi ‖w_j‖ ≤ tol·‖v_j‖ (hệ phụ thuộc tuyến tính).  O(n·k²).
    """
    V = _system(vectors)                                     # (n, k), cột = vector
    n, k = V.shape
    Q = np.zeros((n, k), dtype=V.dtype)
    for j in range(k):
        v = V[:, j]
        w = v.copy()
        for i in range(j):
            coefficient = _inner(Q[:, i], w if modified else v)
            w = w - coefficient * Q[:, i]
        length = norm_p(w, 2)
        if length <= tol * max(norm_p(v, 2), np.finfo(float).tiny):
            raise ValueError(f"Hệ phụ thuộc tuyến tính: vector thứ {j + 1} nằm trong span các vector trước")
        Q[:, j] = w / length
    return Q


# ---------------------------------------------------------------------------
# 5. Ánh xạ tuyến tính
# ---------------------------------------------------------------------------
def matrix_of_linear_map(f: Callable[[Vector], ArrayLike], n: int) -> Matrix:
    """Ma trận chính tắc của f: Rⁿ → Rᵐ: cột j là f(e_j).  Kết quả (m, n)."""
    if n < 1:
        raise ValueError("Số chiều không gian nguồn phải ≥ 1")
    identity = np.eye(n)
    return transpose(np.array([np.asarray(f(identity[j]), dtype=float) for j in range(n)]))


@dataclass(frozen=True)
class ImageKernel:
    """Cơ sở của Im f (cột, trong Rᵐ) và Ker f (cột, trong Rⁿ)."""

    image: Matrix
    kernel: Matrix

    @property
    def rank(self) -> int:
        return self.image.shape[1]

    @property
    def nullity(self) -> int:
        return self.kernel.shape[1]


def image_kernel(A: ArrayLike) -> ImageKernel:
    """Im f = span các cột của A → cơ sở là các cột pivot; Ker f = null_space(A)."""
    M = _as_matrix(A)
    _, pivots = rref(M)
    return ImageKernel(M[:, pivots], null_space(M))


def similar_matrix(A: ArrayLike, P: ArrayLike) -> Matrix:
    """Ma trận của phép biến đổi trong cơ sở mới: A' = P⁻¹·A·P (P khả nghịch)."""
    return matmul(inverse_gauss_jordan(P), matmul(A, P))


# ---------------------------------------------------------------------------
# 6. Trị riêng, vector riêng, chéo hóa
# ---------------------------------------------------------------------------
def characteristic_polynomial(A: ArrayLike) -> Vector:
    """Hệ số của det(A − λI), bậc cao trước, bằng thuật toán Faddeev-LeVerrier.

    det(λI − A) = λⁿ + c₁λⁿ⁻¹ + … + cₙ với M₀ = 0, c₀ = 1,
    M_k = A·M_{k−1} + c_{k−1}·I,  c_k = −trace(A·M_k)/k.
    det(A − λI) = (−1)ⁿ·det(λI − A).  O(n⁴) (n phép nhân ma trận).
    """
    M_A = _as_matrix(A, square=True)
    n = M_A.shape[0]
    identity = np.eye(n)
    coefficients = [1.0]
    M = np.zeros((n, n), dtype=M_A.dtype)
    for k in range(1, n + 1):
        M = matmul(M_A, M) + coefficients[-1] * identity
        coefficients.append(-trace(matmul(M_A, M)) / k)
    return (-1) ** n * np.array(coefficients)


def polynomial_roots(coefficients: ArrayLike, tol: float = 1e-14,
                     max_iter: int = 2000) -> Vector:
    """Mọi nghiệm phức của đa thức (bậc cao trước) bằng lặp Durand-Kerner.

    z_i ← z_i − p(z_i) / Π_{j≠i}(z_i − z_j)  (đa thức đã chuẩn hóa hệ số đầu = 1).
    Durand-Kerner hội tụ bậc hai với nghiệm đơn nhưng chỉ chính xác cỡ
    eps^(1/m) với nghiệm bội m.  Vì vậy các nghiệm gần nhau (≤ 1e-5·R) được gom
    thành một cụm m phần tử và làm mịn bằng Newton trên đạo hàm cấp m − 1:
    nghiệm bội m của p là nghiệm ĐƠN của p⁽ᵐ⁻¹⁾.  Trả mảng thực nếu mọi
    phần ảo ≈ 0.
    """
    a = np.asarray(coefficients, dtype=complex)
    if a.ndim != 1 or a.size < 2 or a[0] == 0:
        raise ValueError("Cần đa thức bậc ≥ 1 với hệ số đầu khác 0")
    a = a / a[0]
    degree = a.size - 1
    radius = 1 + np.max(np.abs(a[1:]))                        # cận Cauchy cho |nghiệm|
    z = radius * np.exp(2j * np.pi * (np.arange(degree) + 0.25) / degree) * 0.5

    def evaluate(c, x):
        value = np.zeros_like(x)
        for coefficient in c:                                 # lược đồ Horner
            value = value * x + coefficient
        return value

    def derivative(c):
        powers = np.arange(c.size - 1, 0, -1)
        return c[:-1] * powers

    for _ in range(max_iter):
        differences = z[:, None] - z[None, :]
        np.fill_diagonal(differences, 1)
        step = evaluate(a, z) / np.prod(differences, axis=1)
        z = z - step
        if np.max(np.abs(step)) <= tol * radius:
            break

    unassigned = list(range(degree))
    while unassigned:                                         # gom cụm nghiệm bội
        cluster = [i for i in unassigned if abs(z[i] - z[unassigned[0]]) <= 1e-5 * radius]
        unassigned = [i for i in unassigned if i not in cluster]
        if len(cluster) == 1:
            continue
        c = a
        for _ in range(len(cluster) - 1):
            c = derivative(c)                                 # p⁽ᵐ⁻¹⁾
        dc = derivative(c)
        root = np.mean(z[cluster])
        for _ in range(50):                                   # Newton trên p⁽ᵐ⁻¹⁾
            slope = evaluate(dc, np.array([root]))[0]
            if slope == 0:
                break
            update = evaluate(c, np.array([root]))[0] / slope
            root -= update
            if abs(update) <= np.finfo(float).eps * radius:
                break
        z[cluster] = root
    if np.all(np.abs(z.imag) <= 1e-9 * radius):
        return np.sort(z.real)
    return z


def eigenspace(A: ArrayLike, lam: complex, tol: float = 1e-8) -> Matrix:
    """Cơ sở của không gian riêng N_λ = Ker(A − λI), các cột là vector riêng.

    `lam` (λ) thường là nghiệm số có sai số; ngưỡng pivot tương đối `tol` cho
    phép bỏ qua sai số đó.  Trả ma trận (n, 0) nếu λ không phải trị riêng.
    """
    M = _as_matrix(A, square=True)
    shifted = M - lam * np.eye(M.shape[0])
    scale = max(float(np.max(np.abs(M))), 1.0)
    return null_space(shifted, tol=tol * scale)


def jacobi_eigen(A: ArrayLike, tol: float = 1e-14, max_sweeps: int = 100) -> tuple[Vector, Matrix]:
    """Trị riêng và vector riêng trực chuẩn của ma trận đối xứng thực (phương pháp Jacobi).

    Mỗi phép quay Givens J(p, q, θ) làm triệt tiêu a_pq: A ← JᵀAJ, P ← P·J.
    Lặp các vòng quét đến khi tổng bình phương ngoài đường chéo ≤ tol²·‖A‖_F².
    Tổng này được cộng trực tiếp từ các phần tử ngoài đường chéo; lấy
    ‖D‖_F² − Σd_ii² sẽ triệt tiêu số học (prompts.md mục 3).
    Kết quả: λ tăng dần (n,), P trực giao (n, n) với A = P·diag(λ)·Pᵀ.  O(n³)/vòng.
    """
    M = _as_matrix(A, square=True)
    if np.iscomplexobj(M) or not is_symmetric(M, atol=1e-12 * max(1.0, np.max(np.abs(M)))):
        raise ValueError("Phương pháp Jacobi cần ma trận đối xứng thực")
    D = M.copy()
    n = D.shape[0]
    P = np.eye(n)
    threshold = (tol * frobenius_norm(M)) ** 2
    for _ in range(max_sweeps):
        off = 2 * np.sum(np.triu(D, 1) ** 2)                   # tính trực tiếp, không lấy hiệu
        if off <= threshold:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if D[p, q] == 0:
                    continue
                theta = (D[q, q] - D[p, p]) / (2 * D[p, q])
                t = np.sign(theta) / (abs(theta) + np.hypot(theta, 1)) if theta else 1.0
                c = 1 / np.sqrt(t ** 2 + 1)
                s = t * c
                col_p, col_q = D[:, p].copy(), D[:, q].copy()  # D ← D·J (cột p, q)
                D[:, p], D[:, q] = c * col_p - s * col_q, s * col_p + c * col_q
                row_p, row_q = D[p, :].copy(), D[q, :].copy()  # D ← Jᵀ·D (hàng p, q)
                D[p, :], D[q, :] = c * row_p - s * row_q, s * row_p + c * row_q
                vec_p, vec_q = P[:, p].copy(), P[:, q].copy()  # P ← P·J
                P[:, p], P[:, q] = c * vec_p - s * vec_q, s * vec_p + c * vec_q
    else:
        raise ArithmeticError("Jacobi chưa hội tụ sau số vòng quét tối đa")
    order = np.argsort(np.diag(D))
    return np.diag(D)[order], P[:, order]


def orthogonal_diagonalize(A: ArrayLike) -> tuple[Matrix, Matrix]:
    """Chéo hóa trực giao ma trận đối xứng: trả (P, D) với Pᵀ·A·P = D, PᵀP = I."""
    eigenvalues, P = jacobi_eigen(A)
    return P, np.diag(eigenvalues)


def power_by_diagonalization(A: ArrayLike, k: int) -> Matrix:
    """Aᵏ = P·Dᵏ·P⁻¹ = P·Dᵏ·Pᵀ (P trực giao) cho ma trận đối xứng, k nguyên ≥ 0."""
    if int(k) != k or k < 0:
        raise ValueError(f"Số mũ phải là số nguyên không âm, nhận k={k}")
    P, D = orthogonal_diagonalize(A)
    return matmul(P * np.diag(D) ** int(k), transpose(P))   # P·Dᵏ = nhân cột j với λ_jᵏ


# ---------------------------------------------------------------------------
# 7. Ma trận xác định dương: Sylvester và Cholesky
# ---------------------------------------------------------------------------
Definiteness = Literal["positive_definite", "negative_definite", "positive_semidefinite",
                       "negative_semidefinite", "indefinite"]


def leading_principal_minors(A: ArrayLike) -> Vector:
    """Các định thức con góc trái D_k = det(A[:k, :k]), k = 1..n."""
    M = _as_matrix(A, square=True)
    return np.array([det_gauss(M[:k, :k]) for k in range(1, M.shape[0] + 1)])


def classify_definiteness(A: ArrayLike, tol: float = 1e-10) -> Definiteness:
    """Phân loại dấu của ma trận đối xứng/Hermitian theo tiêu chuẩn Sylvester.

    Xác định dương ⇔ D_k > 0 ∀k; xác định âm ⇔ (−1)ᵏ·D_k > 0 ∀k (định thức góc trái).
    Bán xác định dương ⇔ MỌI định thức con chính (mọi tập chỉ số I, không chỉ
    góc trái) ≥ 0; tương tự (−1)^|I|·Δ_I ≥ 0 cho bán xác định âm.
    Ma trận được chia cho max|a_ij| trước để `tol` mang nghĩa tương đối.
    Kiểm tra bán xác định duyệt 2ⁿ − 1 tập con: O(2ⁿ·n³), chỉ hợp với n nhỏ.
    """
    M = _as_matrix(A, square=True)
    if not is_hermitian(M, atol=1e-12 * max(1.0, float(np.max(np.abs(M))))):
        raise ValueError("Tiêu chuẩn Sylvester chỉ áp dụng cho ma trận đối xứng/Hermitian")
    scale = float(np.max(np.abs(M)))
    if scale == 0:
        return "positive_semidefinite"                    # ma trận 0: cả bán dương lẫn bán âm
    M = M / scale
    n = M.shape[0]
    leading = np.real(leading_principal_minors(M))
    signs = (-1.0) ** np.arange(1, n + 1)
    if np.all(leading > tol):
        return "positive_definite"
    if np.all(signs * leading > tol):
        return "negative_definite"
    minors = [(len(index), np.real(det_gauss(M[np.ix_(index, index)])))
              for size in range(1, n + 1) for index in combinations(range(n), size)]
    if all(value >= -tol for _, value in minors):
        return "positive_semidefinite"
    if all((-1) ** size * value >= -tol for size, value in minors):
        return "negative_semidefinite"
    return "indefinite"


def cholesky(A: ArrayLike) -> Matrix:
    """Khai triển Cholesky A = L·Lᴴ cho ma trận Hermitian xác định dương.

    l_jj = sqrt(a_jj − Σ_{k<j} |l_jk|²),
    l_ij = (a_ij − Σ_{k<j} l_ik·conj(l_jk)) / l_jj,  i > j.   O(n³/3).
    Raise ValueError nếu A không Hermitian hoặc không xác định dương
    (biểu thức dưới căn ≤ 0).
    """
    M = _as_matrix(A, square=True)
    if not is_hermitian(M, atol=1e-12 * max(1.0, float(np.max(np.abs(M))))):
        raise ValueError("Cholesky cần ma trận Hermitian (đối xứng nếu là số thực)")
    n = M.shape[0]
    L = np.zeros_like(M)
    for j in range(n):
        pivot = np.real(M[j, j] - np.sum(np.abs(L[j, :j]) ** 2))
        if pivot <= 0:
            raise ValueError(f"Ma trận không xác định dương (pivot thứ {j + 1} = {pivot:.3g})")
        L[j, j] = np.sqrt(pivot)
        for i in range(j + 1, n):
            L[i, j] = (M[i, j] - np.sum(L[i, :j] * np.conj(L[j, :j]))) / L[j, j]
    return L


# ---------------------------------------------------------------------------
# 8. Ứng dụng ML: PCA từ đầu
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PCAResult:
    mean: Vector                 # (d,)
    components: Matrix           # (d, k), cột là thành phần chính, trực chuẩn
    explained_variance: Vector   # (k,), trị riêng của ma trận hiệp phương sai
    scores: Matrix               # (n, k), dữ liệu chiếu lên k thành phần


def pca(X: ArrayLike, k: int) -> PCAResult:
    """PCA: C = (X − X̄)ᵀ(X − X̄)/(n − 1), chéo hóa trực giao C, chiếu lên k vector riêng lớn nhất.

    X: (n, d) mỗi hàng là một quan sát; 1 ≤ k ≤ d; cần n ≥ 2.
    """
    data = _as_matrix(X)
    n, d = data.shape
    if n < 2 or not 1 <= k <= d:
        raise ValueError(f"Cần n ≥ 2 và 1 ≤ k ≤ d; nhận n={n}, d={d}, k={k}")
    mean = np.sum(data, axis=0) / n
    centered = data - mean                                    # (n, d)
    covariance = matmul(transpose(centered), centered) / (n - 1)   # (d, d)
    eigenvalues, P = jacobi_eigen(covariance)
    order = np.argsort(eigenvalues)[::-1][:k]                 # k trị riêng lớn nhất
    components = P[:, order]
    for j in range(k):                                        # cố định dấu: phần tử lớn nhất dương
        if components[np.argmax(np.abs(components[:, j])), j] < 0:
            components[:, j] = -components[:, j]
    return PCAResult(mean, components, eigenvalues[order], matmul(centered, components))
