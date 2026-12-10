"""Kiểm thử Chương 2: (a) tính tay, (b) đối chiếu NumPy/SciPy, (c) tính chất, (d) ca biên.

Oracle (np.linalg, scipy.linalg, toán tử @) chỉ dùng trong file này.
"""
import numpy as np
import pytest
from scipy.linalg import null_space as scipy_null_space

from chapters.ch2_vector_spaces.demo import (
    DEFINITENESS,
    EIGEN_B,
    GS_SYSTEM,
    LECTURE_D,
    R3_B,
    R4_B,
    R4_S,
    RANK_SYSTEM,
    derivative_map_p3,
    exam_scores,
    lecture_change_of_basis,
    lecture_map,
    orthogonality_loss,
)
from chapters.ch2_vector_spaces.src.vector_spaces import (
    characteristic_polynomial,
    cholesky,
    classify_definiteness,
    coordinates,
    eigenspace,
    extract_basis,
    frobenius_norm,
    gram_schmidt,
    image_kernel,
    is_linearly_independent,
    jacobi_eigen,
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

RNG = np.random.default_rng(42)


def random_spd(n):
    M = RNG.normal(size=(n, n))
    return M @ M.T + n * np.eye(n)


def same_columns_up_to_sign(X, Y, atol):
    signs = np.sign(np.sum(X * Y, axis=0))
    np.testing.assert_allclose(X * signs, Y, atol=atol)


# (a) Ví dụ tính tay / đề mẫu bài giảng ---------------------------------------
def test_lecture_gram_schmidt():
    expected = np.column_stack(([1, 1, 1] / np.sqrt(3), [1, 1, -2] / np.sqrt(6),
                                [-1, 1, 0] / np.sqrt(2)))
    for modified in (False, True):
        np.testing.assert_allclose(gram_schmidt(GS_SYSTEM, modified), expected, atol=1e-14)


def test_lecture_change_of_basis():
    A, u_B, u = lecture_change_of_basis()
    np.testing.assert_allclose(A, [[1, -0.5, 0.5], [0, 0.5, -0.5], [2, 0.5, 0.5]])  # bài giảng VD2
    np.testing.assert_allclose(u_B, [6, -4, 5])          # bài giảng ghi (6, −4, 1): sai ở tọa độ thứ 3
    np.testing.assert_allclose(R3_B.T @ u_B, u)           # 6v₁ − 4v₂ + 5v₃ = u = (2, 1, 11)
    np.testing.assert_allclose(u, [2, 1, 11])


def test_lecture_rank_and_linear_map():
    assert system_rank(RANK_SYSTEM) == span_dimension(RANK_SYSTEM) == 3
    assert not is_linearly_independent(RANK_SYSTEM)
    assert span_dimension(np.eye(4)) == 4 and span_dimension([[0.0, 0.0]]) == 0
    M = matrix_of_linear_map(lecture_map, 3)
    np.testing.assert_array_equal(M, [[2, 0, 0], [1, 1, 0], [1, -1, 0], [1, 0, 1]])
    parts = image_kernel(M)
    assert (parts.rank, parts.nullity) == (3, 0)
    np.testing.assert_array_equal(parts.image, M)                     # 3 cột độc lập ⇒ Im f = span cột
    u, v, a, b = RNG.normal(size=3), RNG.normal(size=3), 2.5, -1.5
    np.testing.assert_allclose(lecture_map(a * u + b * v), a * lecture_map(u) + b * lecture_map(v))


def test_lecture_eigen_and_diagonalization():
    np.testing.assert_allclose(characteristic_polynomial(EIGEN_B), [-1, 11, -35, 25])
    np.testing.assert_allclose(polynomial_roots(characteristic_polynomial(EIGEN_B)), [1, 5, 5],
                               atol=1e-12)
    assert eigenspace(EIGEN_B, 1).shape == (3, 1) and eigenspace(EIGEN_B, 5).shape == (3, 2)
    P, D = orthogonal_diagonalize(EIGEN_B)
    np.testing.assert_allclose(np.diag(D), [1, 5, 5], atol=1e-12)
    np.testing.assert_allclose(P.T @ EIGEN_B @ P, D, atol=1e-12)


@pytest.mark.parametrize("name, expected", [
    ("VD6 A", "positive_definite"), ("VD6 B", "positive_semidefinite"),
    ("VD6 C", "positive_semidefinite"),     # bài giảng ghi "không bán xác định dương"; trị riêng 0 và 2
    ("VD7 A", "positive_definite"), ("VD7 C", "negative_definite"),
])
def test_lecture_definiteness(name, expected):
    assert classify_definiteness(DEFINITENESS[name]) == expected
    eigenvalues = np.linalg.eigvalsh(DEFINITENESS[name])
    assert (eigenvalues.min() > 1e-12) == (expected == "positive_definite")


def test_lecture_cholesky_and_minors():
    U = LECTURE_D.conj().T @ LECTURE_D
    np.testing.assert_allclose(U, [[2, 1], [1, 4]])
    np.testing.assert_allclose(cholesky(U), [[np.sqrt(2), 0], [1 / np.sqrt(2), np.sqrt(3.5)]])
    np.testing.assert_allclose(leading_principal_minors(DEFINITENESS["VD7 A"]), [5, 1, 1])


def test_derivative_map_on_polynomials():
    D, parts, P, D_B = derivative_map_p3()
    assert (parts.rank, parts.nullity) == (3, 1)                     # 3 + 1 = dim P₃ = 4
    np.testing.assert_allclose(parts.kernel[:, 0], [1, 0, 0, 0])     # Ker D = hằng số
    p = np.array([2.0, -1.0, 3.0, 1.0])                              # 2 − x + 3x² + x³
    p_B, dp_B = coordinates(p, P.T), coordinates(D @ p, P.T)
    np.testing.assert_allclose(D_B @ p_B, dp_B)                      # [p′]_B = D_B·[p]_B
    np.testing.assert_allclose(D_B, [[0, 1, -1, -1], [0, 0, 2, -1], [0, 0, 0, 3], [0, 0, 0, 0]])


def test_pca_on_exam_scores_against_numpy():
    X = exam_scores()
    result = pca(X, 2)
    values, vectors = np.linalg.eigh(np.cov(X, rowvar=False))
    np.testing.assert_allclose(result.explained_variance, values[::-1][:2], rtol=1e-12)
    same_columns_up_to_sign(result.components, vectors[:, ::-1][:, :2], atol=1e-10)
    covariance_of_scores = np.cov(result.scores, rowvar=False)
    np.testing.assert_allclose(covariance_of_scores, np.diag(result.explained_variance), atol=1e-12)


# (b) Đối chiếu thư viện ------------------------------------------------------
@pytest.mark.parametrize("p", [1, 1.5, 2, 3, np.inf])
def test_norms_against_numpy(p):
    x = RNG.normal(size=7)
    assert norm_p(x, p) == pytest.approx(np.linalg.norm(x, p), rel=1e-13)
    A = RNG.normal(size=(3, 4))
    assert frobenius_norm(A) == pytest.approx(np.linalg.norm(A, "fro"), rel=1e-13)


@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_jacobi_and_cholesky_against_numpy(n):
    S = random_spd(n)
    values, vectors = jacobi_eigen(S)
    expected_values, expected_vectors = np.linalg.eigh(S)
    np.testing.assert_allclose(values, expected_values, rtol=1e-12)
    same_columns_up_to_sign(vectors, expected_vectors, atol=1e-8)
    np.testing.assert_allclose(cholesky(S), np.linalg.cholesky(S), rtol=1e-12, atol=1e-12)
    H = S + 1j * (lambda K: K - K.T)(RNG.normal(size=(n, n)))       # Hermitian xác định dương
    np.testing.assert_allclose(cholesky(H), np.linalg.cholesky(H), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n, k", [(3, 3), (5, 3), (6, 1)])
def test_gram_schmidt_against_qr(n, k):
    V = RNG.normal(size=(k, n))                                      # k vector trong Rⁿ (hàng)
    Q, _ = np.linalg.qr(V.T)
    same_columns_up_to_sign(gram_schmidt(V), Q, atol=1e-12)


def test_polynomial_kernel_rank_against_numpy_scipy():
    A = RNG.normal(size=(5, 5))
    np.testing.assert_allclose(characteristic_polynomial(A), -np.poly(A), rtol=1e-9)
    roots, expected = polynomial_roots(np.poly(A)), np.roots(np.poly(A))
    distances = np.abs(roots[:, None] - expected[None, :])           # ghép nghiệm gần nhất
    assert np.all(distances.min(axis=1) < 1e-9) and np.all(distances.min(axis=0) < 1e-9)
    M = RNG.normal(size=(4, 2)) @ RNG.normal(size=(2, 6))
    assert image_kernel(M).nullity == scipy_null_space(M).shape[1] == 4
    assert len(extract_basis(M.T)[0]) == np.linalg.matrix_rank(M) == 2


# (c) Tính chất toán học -------------------------------------------------------
def test_eigen_properties_on_random_symmetric():
    A = RNG.normal(size=(5, 5)); A = A + A.T
    values, P = jacobi_eigen(A)
    np.testing.assert_allclose(A @ P, P * values, atol=1e-10)                  # A·v = λ·v
    np.testing.assert_allclose(P.T @ P, np.eye(5), atol=1e-12)
    assert np.sum(values) == pytest.approx(trace(A), abs=1e-10)               # Σλ = trace
    assert np.prod(values) == pytest.approx(np.linalg.det(A), rel=1e-9)       # Πλ = det
    np.testing.assert_allclose(power_by_diagonalization(A, 4),
                               np.linalg.matrix_power(A, 4), rtol=1e-10)


def test_change_of_basis_properties():
    B, S = RNG.normal(size=(4, 4)), RNG.normal(size=(4, 4))
    A = transition_matrix(B, S)
    np.testing.assert_allclose(B.T @ A, S.T, atol=1e-12)                       # s_j = Σ a_ij u_i
    np.testing.assert_allclose(transition_matrix(S, B) @ A, np.eye(4), atol=1e-10)  # P(S→B) = A⁻¹
    u = RNG.normal(size=4)
    np.testing.assert_allclose(coordinates(u, B), A @ coordinates(u, S), atol=1e-10)
    A4 = transition_matrix(R4_B, R4_S)
    np.testing.assert_allclose(R4_B.T @ A4, R4_S.T, atol=1e-12)


def test_similarity_and_rank_nullity():
    A, P = RNG.normal(size=(4, 4)), RNG.normal(size=(4, 4))
    A_new = similar_matrix(A, P)
    assert trace(A_new) == pytest.approx(trace(A), abs=1e-9)
    np.testing.assert_allclose(characteristic_polynomial(A_new), characteristic_polynomial(A),
                               atol=1e-8)
    for shape, r in (((3, 5), 2), ((5, 3), 3), ((4, 4), 1)):
        M = RNG.normal(size=(shape[0], r)) @ RNG.normal(size=(r, shape[1]))
        parts = image_kernel(M)
        assert parts.rank + parts.nullity == shape[1]
        np.testing.assert_allclose(M @ parts.kernel, 0, atol=1e-10)


def test_gram_schmidt_keeps_span_and_norm_axioms():
    V = RNG.normal(size=(3, 5))
    Q = gram_schmidt(V)
    assert np.linalg.matrix_rank(np.column_stack((V.T, Q))) == 3                 # span không đổi
    x, y = RNG.normal(size=6), RNG.normal(size=6)
    for p in (1, 2, 3, np.inf):
        assert norm_p(x + y, p) <= norm_p(x, p) + norm_p(y, p) + 1e-12
        assert norm_p(-3 * x, p) == pytest.approx(3 * norm_p(x, p))
    A = RNG.normal(size=(3, 4))
    assert frobenius_norm(A) ** 2 == pytest.approx(trace(A.T @ A))


def test_cholesky_reconstructs_matrix():
    S = random_spd(5)
    L = cholesky(S)
    np.testing.assert_allclose(L @ L.conj().T, S, rtol=1e-12)
    assert np.allclose(np.triu(L, 1), 0) and np.all(np.diag(L) > 0)


# (d) Ca biên -----------------------------------------------------------------
def test_sylvester_leading_minors_are_not_enough_for_semidefinite():
    counterexample = [[0.0, 0.0], [0.0, -1.0]]                           # D₁ = D₂ = 0
    assert np.all(leading_principal_minors(counterexample) >= 0)
    assert classify_definiteness(counterexample) == "negative_semidefinite"
    assert classify_definiteness([[1, 2], [2, 1]]) == "indefinite"
    assert classify_definiteness(np.zeros((3, 3))) == "positive_semidefinite"
    assert classify_definiteness([[4.0]]) == "positive_definite"


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="phụ thuộc tuyến tính"):
        gram_schmidt([[1, 2, 3], [2, 4, 6]])
    with pytest.raises(ValueError, match="không phải là cơ sở"):
        transition_matrix([[1, 0], [2, 0]], np.eye(2))
    with pytest.raises(ValueError, match="không phải là cơ sở"):
        transition_matrix(np.eye(2), [[1, 1], [1, 1]])
    with pytest.raises(ValueError, match="không xác định dương"):
        cholesky(DEFINITENESS["VD6 B"])                               # bán xác định dương, suy biến
    with pytest.raises(ValueError, match="Hermitian"):
        cholesky([[1, 2], [0, 1]])
    with pytest.raises(ValueError, match="đối xứng"):
        classify_definiteness([[1, 2], [0, 1]])
    with pytest.raises(ValueError, match="đối xứng"):
        jacobi_eigen([[1, 2], [0, 1]])
    with pytest.raises(ValueError):
        norm_p([1, 2], 0.5)
    with pytest.raises(ValueError):
        norm_p([], 2)
    with pytest.raises(ValueError):
        norm_p([1, np.nan], 2)
    with pytest.raises(ValueError):
        pca(exam_scores()[:1], 1)


def test_one_by_one_and_overflow():
    np.testing.assert_allclose(gram_schmidt([[-3.0]]), [[-1.0]])
    np.testing.assert_allclose(cholesky([[9.0]]), [[3.0]])
    assert jacobi_eigen([[7.0]])[0].tolist() == [7.0]
    assert norm_p([1e200, 1e200], 2) == pytest.approx(np.sqrt(2) * 1e200)     # không tràn số
    assert norm_p([1e-200, 1e-200], 2) == pytest.approx(np.sqrt(2) * 1e-200)  # không mất về 0
    assert eigenspace(EIGEN_B, 2.0).shape == (3, 0)                           # 2 không là trị riêng


def test_regression_double_eigenvalue_keeps_full_eigenspace():
    """Hồi quy (prompts.md mục 2): λ = 5 bội 2 từng làm mất một vector riêng."""
    roots = polynomial_roots(characteristic_polynomial(EIGEN_B))
    assert abs(roots[-1] - 5) < 1e-12
    assert eigenspace(EIGEN_B, roots[-1]).shape == (3, 2)
    np.testing.assert_allclose(polynomial_roots([1, -6, 12, -8]), [2, 2, 2], atol=1e-12)


def test_regression_jacobi_stopping_rule_without_cancellation():
    """Hồi quy (prompts.md mục 3): tiêu chí dừng từng không bao giờ đạt vì triệt tiêu số học."""
    rng = np.random.default_rng(7)
    for _ in range(200):
        M = rng.normal(size=(4, 4)) * 10.0 ** rng.integers(-3, 4)
        values, P = jacobi_eigen(M + M.T)
        np.testing.assert_allclose(values, np.linalg.eigvalsh(M + M.T),
                                   atol=1e-12 * np.abs(M).max() * 10)


def test_classical_gram_schmidt_loses_orthogonality():
    rows = {n: (classical, modified) for n, _, classical, modified in orthogonality_loss(range(4, 9))}
    assert rows[4][1] < 1e-11 and rows[8][1] < 1e-5            # MGS: cỡ cond·eps
    assert rows[8][0] > 0.1                                    # CGS: mất trực giao rõ rệt
    assert all(classical >= modified for classical, modified in rows.values())
