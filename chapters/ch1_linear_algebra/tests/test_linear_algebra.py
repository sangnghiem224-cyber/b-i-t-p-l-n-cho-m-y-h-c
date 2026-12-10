"""Kiểm thử Chương 1: (a) tính tay, (b) đối chiếu NumPy/SciPy/SymPy, (c) tính chất, (d) ca biên.

Oracle (np.linalg, scipy.linalg, sympy, toán tử @) chỉ dùng trong file này.
"""
import numpy as np
import pytest
import sympy as sp
from scipy.linalg import null_space as scipy_null_space

from chapters.ch1_linear_algebra.demo import (
    LECTURE_A3,
    LECTURE_A4,
    LECTURE_B4,
    LECTURE_RANK,
    conditioning_experiment,
    housing_data,
    matrix_equation,
    normal_equation,
    parameter_m_condition,
    parametric_system,
)
from chapters.ch1_linear_algebra.src.linear_algebra import (
    add,
    adjugate,
    conj_transpose,
    det_gauss,
    det_laplace,
    gauss_jordan_solve,
    inverse_adjugate,
    inverse_gauss_jordan,
    is_diagonal,
    is_hermitian,
    is_lower_triangular,
    is_row_echelon,
    is_symmetric,
    is_upper_triangular,
    matmul,
    matrix_power,
    null_space,
    rank,
    row_echelon,
    rref,
    solve_linear_system,
    transpose,
)

RNG = np.random.default_rng(42)
RTOL, ATOL = 1e-10, 1e-12


# (a) Ví dụ tính tay / đề mẫu bài giảng ---------------------------------------
def test_lecture_inverse_3x3():
    expected = np.array([[-1.5, -1.5, 2], [1, 1, -1], [-0.5, 0.5, 0]])      # tính tay (A | I)
    assert det_laplace(LECTURE_A3) == det_gauss(LECTURE_A3) == 2
    np.testing.assert_allclose(inverse_gauss_jordan(LECTURE_A3), expected, atol=ATOL)
    np.testing.assert_allclose(inverse_adjugate(LECTURE_A3), expected, atol=ATOL)


def test_lecture_rank_and_echelon():
    assert rank(LECTURE_RANK) == 3                       # bài giảng Vd2 (4×5)
    assert rank(LECTURE_RANK[:3]) == 3                   # biến thể 3×5 nêu trong đề
    echelon = row_echelon(LECTURE_RANK)
    assert is_row_echelon(echelon)
    assert np.count_nonzero(np.any(echelon != 0, axis=1)) == 3


def test_parameter_m_against_hand_result():
    m, determinant, roots = parameter_m_condition()
    assert sp.simplify(determinant - (-3 * (m - 1) * (m + 2))) == 0      # tính tay
    assert roots == [-2, 1]
    for value in (-2, 1):
        numeric = np.array([[value + 1, 1, 3], [2, value + 2, 0], [2 * value, 1, 3]], float)
        with pytest.raises(ValueError, match="không khả nghịch"):
            inverse_gauss_jordan(numeric)


def test_matrix_equation_and_diagonal_power():
    X = matrix_equation(LECTURE_A4, LECTURE_B4)
    np.testing.assert_allclose((X - LECTURE_A4) @ LECTURE_A4.T, LECTURE_B4, atol=1e-10)
    np.testing.assert_array_equal(matrix_power(np.diag([2.0, -1.0, 3.0]), 5),
                                  np.diag([32.0, -1.0, 243.0]))


@pytest.mark.parametrize("m, status", [(0, "unique"), (3, "unique"), (1, "infinite"), (-2, "none")])
def test_parametric_system_three_cases(m, status):
    solution = parametric_system(m)
    assert solution.status == status
    A = np.array([[m, 1, 1], [1, m, 1], [1, 1, m]], float)
    if status == "unique":
        np.testing.assert_allclose(solution.particular, np.full(3, 1 / (m + 2)))
    if status == "infinite":
        np.testing.assert_allclose(A @ solution.particular, np.ones(3))
        assert solution.null_basis.shape == (3, 2)
        np.testing.assert_allclose(A @ solution.null_basis, 0, atol=ATOL)
    if status == "none":
        assert solution.particular is None
        assert np.linalg.matrix_rank(A) < np.linalg.matrix_rank(np.column_stack((A, np.ones(3))))


def test_normal_equation_against_lstsq():
    X, y = housing_data()
    np.testing.assert_allclose(normal_equation(X, y), np.linalg.lstsq(X, y, rcond=None)[0],
                               rtol=1e-9)


# (b) Đối chiếu thư viện ------------------------------------------------------
@pytest.mark.parametrize("shape", [(1, 1), (2, 3), (4, 2), (5, 5)])
def test_basic_operations_against_numpy(shape):
    A = RNG.normal(size=shape) + 1j * RNG.normal(size=shape)
    B = RNG.normal(size=(shape[1], 3))
    np.testing.assert_array_equal(transpose(A), A.T)
    np.testing.assert_array_equal(conj_transpose(A), A.conj().T)
    np.testing.assert_allclose(add(A, A), A + A)
    np.testing.assert_allclose(matmul(A, B), A @ B, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_determinants_and_inverses_against_numpy(n):
    A = RNG.normal(size=(n, n))
    expected = np.linalg.det(A)
    assert det_gauss(A) == pytest.approx(expected, rel=1e-10)
    assert det_laplace(A) == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose(inverse_gauss_jordan(A), np.linalg.inv(A), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(inverse_adjugate(A), np.linalg.inv(A), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(matrix_power(A, 6), np.linalg.matrix_power(A, 6), rtol=1e-9)


@pytest.mark.parametrize("m, n, r", [(4, 6, 2), (6, 4, 3), (5, 5, 5), (3, 7, 1)])
def test_rank_and_null_space_against_numpy_scipy(m, n, r):
    A = RNG.normal(size=(m, r)) @ RNG.normal(size=(r, n))                # hạng đúng bằng r
    assert rank(A) == np.linalg.matrix_rank(A) == r
    N = null_space(A)
    assert N.shape == scipy_null_space(A).shape == (n, n - r)
    np.testing.assert_allclose(A @ N, 0, atol=1e-9)
    if n - r:
        assert np.linalg.matrix_rank(N) == n - r                        # các cột độc lập


def test_rref_against_sympy():
    R, pivots = rref(LECTURE_RANK)
    expected, sympy_pivots = sp.Matrix(LECTURE_RANK.astype(int)).rref()
    np.testing.assert_allclose(R, np.array(expected, dtype=float), atol=1e-12)
    assert tuple(pivots) == sympy_pivots


# (c) Tính chất toán học -------------------------------------------------------
@pytest.mark.parametrize("n", [2, 4, 6])
def test_algebraic_properties(n):
    A, B = RNG.normal(size=(n, n)), RNG.normal(size=(n, n))
    assert det_gauss(matmul(A, B)) == pytest.approx(det_gauss(A) * det_gauss(B), rel=1e-9)
    assert det_gauss(transpose(A)) == pytest.approx(det_gauss(A), rel=1e-10)
    np.testing.assert_allclose(matmul(A, inverse_gauss_jordan(A)), np.eye(n), atol=1e-10)
    np.testing.assert_allclose(transpose(matmul(A, B)), matmul(transpose(B), transpose(A)),
                               atol=1e-12)
    np.testing.assert_allclose(matmul(adjugate(A), A), det_gauss(A) * np.eye(n), atol=1e-9)
    np.testing.assert_allclose(matrix_power(A, 5), matmul(matrix_power(A, 2), matrix_power(A, 3)),
                               rtol=1e-10)
    assert matrix_power(A, 0).tolist() == np.eye(n).tolist()


def test_solve_matches_definition():
    A, B = RNG.normal(size=(4, 4)), RNG.normal(size=(4, 2))
    np.testing.assert_allclose(A @ gauss_jordan_solve(A, B), B, atol=1e-12)
    np.testing.assert_allclose(gauss_jordan_solve(1e10 * np.eye(2), [1.0, 2.0]), [1e-10, 2e-10])


def test_matrix_recognizers():
    H = np.array([[2, 1 - 1j], [1 + 1j, 3]])
    assert is_hermitian(H) and not is_symmetric(H)
    assert is_symmetric([[1, 2], [2, 1]]) and is_hermitian([[1, 2], [2, 1]])
    assert is_upper_triangular([[1, 2], [0, 3]]) and not is_lower_triangular([[1, 2], [0, 3]])
    assert is_lower_triangular([[1, 0], [4, 3]]) and not is_diagonal([[1, 0], [4, 3]])
    assert is_diagonal(np.diag([1.0, 0.0, 5.0])) and is_diagonal(np.eye(1))
    assert is_row_echelon([[1, 2, 3], [0, 0, 4], [0, 0, 0]])
    assert not is_row_echelon([[0, 0, 0], [1, 2, 3]])                    # hàng 0 ở trên
    assert not is_row_echelon([[1, 2, 3], [0, 4, 5], [0, 6, 7]])          # pivot cùng cột


# (d) Ca biên ----------------------------------------------------------------
def test_pivot_zero_needs_row_swap():
    A = np.array([[0.0, 1.0], [1.0, 0.0]])
    np.testing.assert_array_equal(inverse_gauss_jordan(A), A)
    assert det_gauss(A) == -1                                             # một lần đổi hàng
    assert det_gauss([[0.0, 2.0, 1.0], [0.0, 0.0, 3.0], [4.0, 0.0, 0.0]]) == pytest.approx(24)


@pytest.mark.parametrize("singular", [
    [[1.0, 2.0], [2.0, 4.0]],
    [[0.0, 0.0], [0.0, 0.0]],
    [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
    [[1.0, 1.0], [1.0, 1.0 + 1e-17]],                                     # bằng nhau trong float64
])
def test_singular_matrices_are_rejected(singular):
    assert det_gauss(singular) == 0
    with pytest.raises(ValueError, match="không khả nghịch"):
        inverse_gauss_jordan(singular)
    with pytest.raises(ValueError, match="không khả nghịch"):
        inverse_adjugate(singular)


def test_one_by_one_and_invalid_inputs():
    assert det_laplace([[5.0]]) == det_gauss([[5.0]]) == 5
    np.testing.assert_array_equal(inverse_gauss_jordan([[4.0]]), [[0.25]])
    assert rank([[0.0]]) == 0 and rank([[3.0]]) == 1
    for bad in ([], [[]], [1.0, 2.0], [[1.0, np.nan], [0.0, 1.0]], [[np.inf]]):
        with pytest.raises(ValueError):
            det_gauss(bad)
    with pytest.raises(ValueError, match="không vuông"):
        det_laplace([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with pytest.raises(ValueError, match="Không nhân được"):
        matmul(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="khác cỡ"):
        add(np.ones((2, 2)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="không âm"):
        matrix_power(np.eye(2), -1)
    with pytest.raises(ValueError):
        solve_linear_system(np.eye(2), [1.0, 2.0, 3.0])


def test_input_is_not_modified():
    A = np.array([[0.0, 2.0], [3.0, 4.0]])
    before = A.copy()
    det_gauss(A); inverse_gauss_jordan(A); rref(A)
    np.testing.assert_array_equal(A, before)


def test_ill_conditioned_error_grows_with_condition_number():
    rows = conditioning_experiment(range(2, 11))
    for _, cond, residual in rows:
        assert residual <= 100 * cond * np.finfo(float).eps               # cận sai số thực nghiệm
    residuals = [row[2] for row in rows]
    assert residuals[-1] > 1e6 * max(residuals[1], 1e-16)                  # sai số tăng theo cond
