"""Chương 1. Ma trận và định thức, cài đặt tự viết.

Toàn bộ file chỉ dùng NumPy ở mức mảng (tạo mảng, slicing, abs, sum, phép
nhân từng phần tử) và vòng lặp. Không dùng `@`, `np.dot`, `np.matmul`,
`np.linalg.*` (RULES.md mục 3). Các hàm thư viện đó chỉ xuất hiện trong
`tests/` để làm oracle.

Ngưỡng pivot dùng chung: tol = eps · max(m, n) · ‖A‖∞, cùng quy ước với
`_gauss_jordan_inverse` của Chương 6 để hai chương báo suy biến giống nhau.
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Matrix = NDArray  # float64, complex128, hoặc object (biểu thức SymPy) với det_laplace


# ---------------------------------------------------------------------------
# Hàm phụ kiểm tra đầu vào
# ---------------------------------------------------------------------------
def _as_matrix(A: ArrayLike, *, square: bool = False, allow_object: bool = False) -> Matrix:
    """Chuyển đầu vào thành mảng 2 chiều float64 / complex128 (bản sao, không sửa tại chỗ)."""
    arr = np.asarray(A)
    if arr.dtype == object and allow_object:
        M = arr.copy()
    elif np.iscomplexobj(arr):
        M = arr.astype(np.complex128)
    else:
        M = arr.astype(np.float64)
    if M.ndim != 2 or 0 in M.shape:
        raise ValueError(f"Cần ma trận 2 chiều khác rỗng, nhận shape={arr.shape}")
    if M.dtype != object and not np.all(np.isfinite(M)):
        raise ValueError("Ma trận chứa NaN hoặc vô cực")
    if square and M.shape[0] != M.shape[1]:
        raise ValueError(f"Ma trận không vuông: shape={M.shape}")
    return M


def _pivot_tol(M: Matrix) -> float:
    """tol = eps · max(m, n) · ‖M‖∞ (chuẩn hàng lớn nhất)."""
    norm_inf = float(np.max(np.sum(np.abs(M), axis=1)))
    return np.finfo(float).eps * max(M.shape) * norm_inf


# ---------------------------------------------------------------------------
# 1. Phép toán ma trận
# ---------------------------------------------------------------------------
def transpose(A: ArrayLike) -> Matrix:
    """Chuyển vị: B = Aᵀ, b_ji = a_ij.  A: (m, n) → (n, m).  O(mn)."""
    M = _as_matrix(A)
    m, n = M.shape
    B = np.empty((n, m), dtype=M.dtype)
    for i in range(m):
        B[:, i] = M[i, :]          # hàng i của A thành cột i của Aᵀ
    return B


def conj_transpose(A: ArrayLike) -> Matrix:
    """Chuyển vị liên hợp: Aᴴ = conj(A)ᵀ.  Với ma trận thực Aᴴ = Aᵀ.  O(mn)."""
    return np.conj(transpose(A))


def add(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Cộng ma trận: c_ij = a_ij + b_ij.  A, B: (m, n).  Raise ValueError nếu khác cỡ."""
    X, Y = _as_matrix(A), _as_matrix(B)
    if X.shape != Y.shape:
        raise ValueError(f"Không cộng được hai ma trận khác cỡ: {X.shape} và {Y.shape}")
    return X + Y


def matmul(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Nhân ma trận theo định nghĩa c_ij = Σ_k a_ik · b_kj.

    A: (m, p), B: (p, n) → C: (m, n).  Tổng theo k được viết bằng
    np.sum(A[i, :] * B[:, j]), vẫn đúng công thức, chỉ gom vòng lặp k
    vào một phép nhân từng phần tử cho nhanh.  Độ phức tạp O(m·p·n).
    Raise ValueError khi số cột của A khác số hàng của B.
    """
    X, Y = _as_matrix(A), _as_matrix(B)
    if X.shape[1] != Y.shape[0]:
        raise ValueError(f"Không nhân được: A có {X.shape[1]} cột, B có {Y.shape[0]} hàng")
    m, n = X.shape[0], Y.shape[1]
    C = np.zeros((m, n), dtype=np.result_type(X, Y))
    for i in range(m):
        for j in range(n):
            C[i, j] = np.sum(X[i, :] * Y[:, j])        # c_ij = Σ_k a_ik b_kj
    return C


def matrix_power(A: ArrayLike, k: int) -> Matrix:
    """Lũy thừa Aᵏ (k nguyên ≥ 0) bằng bình phương liên tiếp.

    A⁰ = I.  Viết k dưới dạng nhị phân, chỉ cần O(log k) phép matmul thay vì
    k − 1 phép, tổng O(n³ log k).  Raise ValueError nếu A không vuông hoặc k < 0.
    """
    M = _as_matrix(A, square=True)
    if int(k) != k or k < 0:
        raise ValueError(f"Số mũ phải là số nguyên không âm, nhận k={k}")
    result = np.eye(M.shape[0], dtype=M.dtype)
    base, k = M, int(k)
    while k:
        if k & 1:
            result = matmul(result, base)
        base = matmul(base, base)
        k >>= 1
    return result


# ---------------------------------------------------------------------------
# 2. Nhận dạng ma trận đặc biệt (dung sai atol cho số thực)
# ---------------------------------------------------------------------------
def is_upper_triangular(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Tam giác trên: a_ij = 0 với mọi i > j (ma trận vuông)."""
    M = _as_matrix(A, square=True)
    return bool(np.all(np.abs(np.tril(M, -1)) <= atol))


def is_lower_triangular(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Tam giác dưới: a_ij = 0 với mọi i < j (ma trận vuông)."""
    M = _as_matrix(A, square=True)
    return bool(np.all(np.abs(np.triu(M, 1)) <= atol))


def is_diagonal(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Ma trận chéo: vừa tam giác trên vừa tam giác dưới."""
    return is_upper_triangular(A, atol) and is_lower_triangular(A, atol)


def is_symmetric(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Đối xứng: A = Aᵀ (ma trận vuông)."""
    M = _as_matrix(A, square=True)
    return bool(np.all(np.abs(M - transpose(M)) <= atol))


def is_hermitian(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Hermitian: A = Aᴴ.  Ma trận thực Hermitian ⇔ đối xứng."""
    M = _as_matrix(A, square=True)
    return bool(np.all(np.abs(M - conj_transpose(M)) <= atol))


def is_row_echelon(A: ArrayLike, atol: float = 1e-12) -> bool:
    """Dạng bậc thang theo hàng.

    (1) các hàng 0 nằm dưới cùng; (2) phần tử khác 0 đầu tiên (pivot) của hàng
    dưới nằm bên phải pivot của hàng trên.  A: (m, n), O(mn).
    """
    M = _as_matrix(A)
    last_pivot = -1
    seen_zero_row = False
    for row in M:
        nonzero = np.flatnonzero(np.abs(row) > atol)
        if nonzero.size == 0:
            seen_zero_row = True
            continue
        if seen_zero_row or nonzero[0] <= last_pivot:
            return False
        last_pivot = nonzero[0]
    return True


# ---------------------------------------------------------------------------
# 3. Định thức
# ---------------------------------------------------------------------------
def det_laplace(A: ArrayLike) -> float | object:
    """Định thức bằng khai triển Laplace đệ quy theo hàng 1.

    det A = Σ_j (−1)^(1+j) · a_1j · det M_1j, M_1j bỏ hàng 1 và cột j.
    Bỏ qua phần tử a_1j = 0 (không đổi kết quả, bớt nhánh đệ quy).
    Chấp nhận mảng dtype=object để tính định thức có tham số bằng SymPy.
    Độ phức tạp O(n!), nên chỉ dùng cho n nhỏ.
    """
    M = _as_matrix(A, square=True, allow_object=True)
    n = M.shape[0]
    if n == 1:
        return M[0, 0]
    if n == 2:
        return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    total = 0
    for j in range(n):
        if M[0, j] == 0:
            continue
        minor = np.delete(M[1:], j, axis=1)                 # (n−1, n−1)
        total = total + (-1) ** j * M[0, j] * det_laplace(minor)
    return total


def det_gauss(A: ArrayLike) -> float | complex:
    """Định thức bằng đưa về tam giác trên (khử Gauss, chọn pivot từng phần).

    Mỗi lần đổi chỗ hai hàng đổi dấu định thức; phép cộng bội một hàng vào
    hàng khác giữ nguyên định thức.  det A = (dấu) · Π u_kk.
    Nếu cả cột pivot đều ≤ tol thì trả đúng 0 (ma trận suy biến).
    Độ phức tạp O(n³).
    """
    U = _as_matrix(A, square=True)
    n = U.shape[0]
    tol = _pivot_tol(U)
    sign = 1.0
    for k in range(n):
        p = k + int(np.argmax(np.abs(U[k:, k])))            # hàng có |pivot| lớn nhất
        if abs(U[p, k]) <= tol:
            return 0.0
        if p != k:
            U[[k, p]] = U[[p, k]]
            sign = -sign                                     # đổi chỗ hai hàng → đổi dấu
        factors = U[k + 1:, k] / U[k, k]                     # (n−k−1,)
        U[k + 1:, k:] -= factors[:, None] * U[k, k:]         # khử phía dưới pivot
    result = sign * np.prod(np.diag(U))
    return complex(result) if np.iscomplexobj(U) else float(result)


# ---------------------------------------------------------------------------
# 4. Khử Gauss-Jordan dùng chung: bậc thang, bậc thang rút gọn, hạng
# ---------------------------------------------------------------------------
def _eliminate(M: Matrix, reduced: bool, n_pivot_cols: int | None = None,
               tol: float | None = None) -> tuple[Matrix, list[int]]:
    """Khử theo hàng có chọn pivot từng phần, trả (ma trận sau khử, các cột pivot).

    reduced=False → dạng bậc thang; reduced=True → bậc thang rút gọn (RREF).
    n_pivot_cols giới hạn cột được chọn pivot (dùng cho ma trận ghép [A | B]).
    """
    R = M.copy()
    m, n = R.shape
    cols = n if n_pivot_cols is None else n_pivot_cols
    tol = _pivot_tol(R) if tol is None else tol
    pivots: list[int] = []
    row = 0
    for col in range(cols):
        if row == m:
            break
        p = row + int(np.argmax(np.abs(R[row:, col])))
        if abs(R[p, col]) <= tol:
            R[row:, col] = 0                                 # cột này không có pivot
            continue
        R[[row, p]] = R[[p, row]]
        if reduced:
            R[row] = R[row] / R[row, col]                    # pivot = 1
            targets = np.r_[0:row, row + 1:m]                # khử cả trên lẫn dưới
        else:
            targets = np.arange(row + 1, m)                  # chỉ khử phía dưới
        factors = R[targets, col] / R[row, col]              # (len(targets),)
        R[targets] -= factors[:, None] * R[row]              # hàng_r ← hàng_r − f·hàng_pivot
        pivots.append(col)
        row += 1
    block = R[:, :cols]
    block[np.abs(block) <= tol] = 0                          # làm sạch nhiễu ở phần hệ số
    return R, pivots


def row_echelon(A: ArrayLike) -> Matrix:
    """Đưa A: (m, n) về dạng bậc thang bằng biến đổi sơ cấp theo hàng.  O(m·n·min(m,n))."""
    return _eliminate(_as_matrix(A), reduced=False)[0]


def rref(A: ArrayLike, tol: float | None = None) -> tuple[Matrix, list[int]]:
    """Dạng bậc thang rút gọn và danh sách cột pivot.  Dùng lại ở Chương 2.

    tol mặc định = eps·max(m, n)·‖A‖∞; truyền tol lớn hơn khi A chứa sai số đã biết.
    """
    return _eliminate(_as_matrix(A), reduced=True, tol=tol)


def rank(A: ArrayLike) -> int:
    """Hạng = số hàng khác 0 của dạng bậc thang (= số pivot).  O(m·n·min(m,n))."""
    return len(_eliminate(_as_matrix(A), reduced=False)[1])


def null_space(A: ArrayLike, tol: float | None = None) -> Matrix:
    """Cơ sở của Ker A = {x : Ax = 0}, trả ma trận (n, n − rank) có các cột là vector cơ sở.

    Từ RREF: mỗi biến tự do x_f = 1 (các biến tự do khác bằng 0) cho một
    vector cơ sở, biến pivot x_p = −R[hàng của p, f].
    """
    R, pivots = rref(A, tol)
    n = R.shape[1]
    free = [c for c in range(n) if c not in pivots]
    basis = np.zeros((n, len(free)), dtype=R.dtype)
    for k, f in enumerate(free):
        basis[f, k] = 1
        for r, p in enumerate(pivots):
            basis[p, k] = -R[r, f]
    return basis


# ---------------------------------------------------------------------------
# 5. Giải hệ và nghịch đảo
# ---------------------------------------------------------------------------
def gauss_jordan_solve(A: ArrayLike, B: ArrayLike) -> Matrix:
    """Giải AX = B (A vuông khả nghịch) bằng Gauss-Jordan trên [A | B] → [I | X].

    A: (n, n), B: (n,) hoặc (n, k).  Chọn pivot từng phần.  O(n²(n + k)).
    Raise ValueError("... không khả nghịch ...") khi có cột không tìm được
    pivot vượt ngưỡng tol (ma trận suy biến hoặc gần suy biến).
    """
    M = _as_matrix(A, square=True)
    rhs = np.asarray(B)
    vector = rhs.ndim == 1
    rhs = _as_matrix(rhs[:, None] if vector else rhs)
    n = M.shape[0]
    if rhs.shape[0] != n:
        raise ValueError(f"Vế phải có {rhs.shape[0]} hàng, cần {n}")
    R, pivots = _eliminate(np.hstack((M, rhs)), reduced=True,
                           n_pivot_cols=n, tol=_pivot_tol(M))
    if len(pivots) < n:
        raise ValueError("Ma trận không khả nghịch (suy biến hoặc gần suy biến)")
    X = R[:, n:] + 0.0                                       # bỏ số −0.0 cho dễ đọc
    return X[:, 0] if vector else X


def inverse_gauss_jordan(A: ArrayLike) -> Matrix:
    """A⁻¹ bằng Gauss-Jordan trên (A | I) → (I | A⁻¹), có chọn pivot.  O(n³)."""
    M = _as_matrix(A, square=True)
    return gauss_jordan_solve(M, np.eye(M.shape[0], dtype=M.dtype))


def adjugate(A: ArrayLike) -> Matrix:
    """Ma trận phụ hợp adj(A) = Cᵀ, C_ij = (−1)^(i+j) · det M_ij.  n² định thức → O(n⁵)."""
    M = _as_matrix(A, square=True)
    n = M.shape[0]
    if n == 1:
        return np.ones((1, 1), dtype=M.dtype)
    C = np.empty_like(M)
    for i in range(n):
        for j in range(n):
            minor = np.delete(np.delete(M, i, axis=0), j, axis=1)
            C[i, j] = (-1) ** (i + j) * det_gauss(minor)
    return transpose(C)


def inverse_adjugate(A: ArrayLike) -> Matrix:
    """A⁻¹ = adj(A) / det(A).  Raise ValueError khi det(A) = 0 (theo det_gauss)."""
    M = _as_matrix(A, square=True)
    d = det_gauss(M)
    if d == 0:
        raise ValueError("Ma trận không khả nghịch: det(A) = 0")
    return adjugate(M) / d


@dataclass(frozen=True)
class LinearSystemSolution:
    """Kết quả hệ Ax = b.  particular = None khi vô nghiệm; null_basis có các cột là cơ sở Ker A."""

    status: Literal["unique", "infinite", "none"]
    particular: NDArray | None
    null_basis: NDArray


def solve_linear_system(A: ArrayLike, b: ArrayLike) -> LinearSystemSolution:
    """Phân loại và giải hệ Ax = b (A: (m, n), b: (m,)) theo định lý Kronecker-Capelli.

    rank A < rank [A|b] → vô nghiệm; rank A = rank [A|b] = n → nghiệm duy nhất;
    rank A = rank [A|b] < n → vô số nghiệm x = x_p + Σ t_k v_k.
    """
    M = _as_matrix(A)
    rhs = np.asarray(b, dtype=M.dtype)
    if rhs.shape != (M.shape[0],):
        raise ValueError(f"b phải có shape ({M.shape[0]},), nhận {rhs.shape}")
    m, n = M.shape
    tol = _pivot_tol(np.hstack((M, rhs[:, None])))
    R, pivots = _eliminate(np.hstack((M, rhs[:, None])), reduced=True, tol=tol)
    basis = null_space(M)
    if n in pivots:                                          # pivot ở cột vế phải
        return LinearSystemSolution("none", None, basis)
    x = np.zeros(n, dtype=R.dtype)
    for r, p in enumerate(pivots):
        x[p] = R[r, n]                                       # biến tự do = 0
    return LinearSystemSolution("unique" if len(pivots) == n else "infinite", x, basis)
