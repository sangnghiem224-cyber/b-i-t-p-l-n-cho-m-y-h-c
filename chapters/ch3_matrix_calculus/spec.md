# Chương 3. Đặc tả

Mã nguồn của chương nằm trong `src/matrix_calculus.py`, phần chạy minh họa nằm trong `demo.py`.

## 1. Quy ước chung

Quy ước bố trí đạo hàm được chốt theo bài giảng trước khi sinh mã (cổng G1), vì đây là chỗ dễ nhầm nhất của chương (rủi ro R8 trong `flow/risks.md`).

| Loại hàm | Đạo hàm | Shape |
|---|---|---|
| f: Rⁿ → R | ∇f(x) là vector cột (3.6) | (n,) |
| f: R^{m×n} → R | ∇_X f(X), phần tử (i, j) là ∂f/∂x_ij (3.8) | (m, n), cùng shape với X |
| f: Rⁿ → Rᵐ | ∇f(x), cột j là ∇f_j(x) (3.9) | (n, m) |

Ma trận Jacobi J trong mã là J_ij = ∂f_i/∂x_j, shape (m, n), nên ∇f(x) = Jᵀ. Với quy ước này, quy tắc tích (3.11) là ∇(fᵀg) = ∇f·g + ∇g·f và quy tắc chuỗi (3.13) là ∇(g∘f) = ∇f·∇g(f), hàm trong đứng trước, hàm ngoài đứng sau.

Về thư viện:

\- Phép nhân ma trận dùng toán tử `@` theo ngoại lệ có điều kiện ở mục 3 của RULES.md, vì Chương 1 đã tự cài và kiểm chứng `matmul`. Đối tượng chính của chương là đạo hàm nên mọi đạo hàm số và đạo hàm giải tích đều tự cài.

\- Mã không dùng `np.linalg`, `scipy` hay `sympy`. Định thức (`det_gauss`), phần phụ đại số (`adjugate`) và giải hệ (`gauss_jordan_solve`) lấy từ Chương 1; tiêu chuẩn Sylvester (`classify_definiteness`) và khai triển Cholesky lấy từ Chương 2. Test `tests/test_no_forbidden_calls_ch3_ch4.py` quét tự động thư mục `src/`.

\- SymPy và `np.linalg` chỉ xuất hiện trong `tests/` để làm đáp án đối chiếu.

Đầu vào rỗng, chứa NaN hoặc vô cực, bước δ không dương, sai shape hoặc sai tên phương pháp đều làm hàm báo `ValueError`. Hàm đạo hàm số làm việc trên bản sao nên không sửa điểm x truyền vào, kể cả khi f cố tình sửa đối số của nó.

## 2. Các nhóm hàm

| Nhóm hàm | Đầu vào và đầu ra | Đáp án đối chiếu và trường hợp biên |
|---|---|---|
| Đạo hàm số | `numerical_gradient(f, x, delta=1e-5, method)` với method là `"central"` (công thức 3.18, sai số o(δ²)) hoặc `"forward"` (3.16, sai số o(δ)). x là vector hoặc ma trận, kết quả cùng shape với x. `numerical_jacobian` trả J shape (m, n). `numerical_hessian(f, x, delta=1e-4)` dùng sai phân trung tâm bậc hai bốn điểm, kết quả đối xứng. | Ba oracle của mẫu spec trong đề: aᵀx, xᵀAx, ‖Ax − b‖². Đối chiếu SymPy trên VD7. Ca biên: n = 1, f trả kiểu int, f sửa đối số, x rỗng hoặc chứa NaN, δ ≤ 0. |
| Sai số | `relative_error(a, b, floor=0)` tính ‖a − b‖ / max(‖a‖, ‖b‖, floor). `gradient_error_curve` trả sai số theo từng δ. | Tại điểm dừng phải truyền floor = \|f(x)\| (xem mục 4). Hệ số góc trên thang log: 1 với sai phân tiến, 2 với sai phân trung tâm. |
| Bảng đạo hàm | `DERIVATIVE_TABLE` gồm 13 dòng: aᵀx, xᵀx, xᵀAx, ‖Ax − b‖², aᵀx·xᵀb, trace(X), trace(AX), trace(XᵀAX), aᵀXb, ‖X‖_F², ‖AX − B‖_F², trace(AᵀXB), det X. Mỗi dòng có hàm giá trị, công thức đạo hàm đóng và bộ sinh dữ liệu ngẫu nhiên. Thêm `linear_map_gradient(A)` cho f(x) = Ax với ∇f = Aᵀ. | Cả 13 dòng so với `numerical_gradient` trên ba seed, sai số tương đối < 10⁻⁶. Dữ liệu cố ý dùng ma trận không vuông và không đối xứng để lộ lỗi nhầm A với Aᵀ. `grad_det` so với det(X)·X⁻ᵀ của `np.linalg`. |
| Quy tắc tích, chuỗi | `product_rule(f, ∇f, g, ∇g, x)` và `chain_rule(f, ∇f, ∇g, x)` theo (3.11) và (3.13). | VD10, VD11 của bài giảng, so với Jacobi số của hàm hợp. Đổi thứ tự nhân trong quy tắc chuỗi phải gây lỗi sai chiều. |
| Taylor | `taylor_approximation(f(x₀), ∇f(x₀), ∇²f(x₀), x₀, points, order)` với order 1 hoặc 2. | Với hàm toàn phương, khai triển bậc 2 đúng tuyệt đối. Với hàm trơn, sai số bậc 1 tỉ lệ r², bậc 2 tỉ lệ r³. |
| Hàm mất mát ML | `ridge_loss`, `ridge_gradient`, `ridge_hessian`, `ridge_solution` cho L(w) = ‖Xw − y‖² + λ‖w‖²; `logistic_loss`, `logistic_gradient`, `logistic_hessian` cùng dạng với Chương 5; `hessian_certificate(H)` trả nhãn Sylvester và L của Cholesky. | Gradient, Hessian so với đạo hàm số. Logistic so với hàm viết tay trong `ch5_optimization/demo.py`. Logit ±1000 vẫn cho giá trị hữu hạn nhờ `logaddexp`. |

Về bước δ: với sai phân trung tâm, sai số cắt cụt cỡ δ² còn sai số làm tròn cỡ eps·\|f\|/δ, nên δ tối ưu cỡ eps^(1/3) ≈ 6·10⁻⁶; mặc định 10⁻⁵ theo mẫu spec của đề. Hessian chia cho δ² nên sai số làm tròn cỡ eps·\|f\|/δ², δ tối ưu cỡ eps^(1/4) ≈ 10⁻⁴. Mẫu số của sai phân lấy đúng khoảng cách (x_i + δ) − (x_i − δ) sau khi làm tròn thay cho 2δ.

## 3. Đề mẫu từ bài giảng

VD7: f(x₁, x₂) = x₁² − 2x₁x₂ + 2x₂² có ∇f = (2x₁ − 2x₂, 4x₂ − 2x₁) và ∇²f = [[2, −2], [−2, 4]]. Tại (1, 2), ∇f = (−2, 6). Hessian có D₁ = 2, D₂ = 4 nên xác định dương.

VD9: f(x, y) = (x + y, xy, x − y) có ∇f = [[1, y, 1], [1, x, −1]], shape 2×3, đúng bằng chuyển vị của ma trận Jacobi.

VD10, quy tắc tích: f = (x, x + y, y), g = (x, x − y, y). Ta có ∇f·g + ∇g·f = (4x, 0), trùng với đạo hàm trực tiếp của fᵀg = 2x².

VD11, quy tắc chuỗi: f(x, y, z) = (y, z, x), g(u) = (u₁ + u₃, u₂ − u₃). Ta có ∇f·∇g(f) = [[1, −1], [1, 0], [0, 1]], trùng với đạo hàm trực tiếp của g(f(x)) = (x + y, z − x).

Hai công thức mẫu ∇‖Ax − b‖² = 2Aᵀ(Ax − b) và ∇‖X‖_F² = 2X được kiểm tra với A cỡ 5×3 và X cỡ 3×4.

## 4. Bài cơ bản tự đặt

Cho A = [[2, 1, 0], [0, 1, 0], [1, 0, 3]], a = (1, 0, −1), b = (0, 1, 2) và ma trận 3×3

X₀ = [[2, 1, 0], [0, 1, 1], [1, 0, 1]].

Xét f(X) = trace(XᵀAX) + aᵀXb + det X. Cộng ba dòng của bảng đạo hàm được

∇f(X) = (A + Aᵀ)X + abᵀ + det(X)·X⁻ᵀ.

Tại X₀ có trace(X₀ᵀAX₀) = 21, aᵀX₀b = −1, det X₀ = 3 nên f(X₀) = 23. Từng số hạng của gradient là

\- (A + Aᵀ)X₀ = [[9, 5, 2], [2, 3, 2], [8, 1, 6]];

\- abᵀ = [[0, 1, 2], [0, 0, 0], [0, −1, −2]];

\- ma trận phần phụ đại số của X₀, tức det(X₀)·X₀⁻ᵀ, là [[1, 1, −1], [−1, 2, 1], [1, −2, 2]].

Do đó ∇f(X₀) = [[10, 7, 3], [1, 5, 3], [9, −2, 6]]. Đáp số được đối chiếu bằng SymPy (đạo hàm ký hiệu theo từng x_ij) và bằng `numerical_gradient`.

## 5. Bài ứng dụng ML tự đặt

Dùng lại dữ liệu giá căn hộ của Chương 1 (8 quan sát, ma trận thiết kế X = [1, x₁, x₂] cỡ 8×3) với hàm mất mát hồi quy tuyến tính có chính quy hóa

L(w) = ‖Xw − y‖² + λ‖w‖², λ = 0,5.

Theo bảng đạo hàm, ∇L(w) = 2Xᵀ(Xw − y) + 2λw và ∇²L = 2(XᵀX + λI). Các bước:

\- So gradient và Hessian giải tích với đạo hàm số tại w = 0, tại một điểm ngẫu nhiên và tại nghiệm.

\- Xác nhận Hessian xác định dương bằng tiêu chuẩn Sylvester và khai triển Cholesky của Chương 2, đối chiếu thêm `np.linalg.eigvalsh` trong test.

\- Giải ∇L(w) = 0, tức (XᵀX + λI)w = Xᵀy, bằng `gauss_jordan_solve` của Chương 1, rồi kiểm tra ‖∇L(w*)‖ ≈ 0.

Phần thứ hai của bài dùng hàm mất mát logistic có chính quy hóa L2 trên dữ liệu 6 điểm của Chương 5: L(w) = (1/n)Σ[log(1 + e^{x_iᵀw}) − y_i·x_iᵀw] + (λ/2)‖w‖² với λ = 0,2. Ta có ∇L = Xᵀ(σ(Xw) − y)/n + λw và ∇²L = XᵀDX/n + λI với D = diag(σ_i(1 − σ_i)). Kết quả được so với hàm viết tay của Chương 5 và với đạo hàm số.

## 6. Liên hệ với các chương khác

\- Chương 1: `det_gauss`, `adjugate` (cho ∇ det X) và `gauss_jordan_solve` (cho nghiệm ridge); dữ liệu căn hộ lấy từ `housing_data`.

\- Chương 2: `classify_definiteness` và `cholesky` dùng để xác nhận Hessian xác định dương, đúng yêu cầu "bằng công cụ của Chương 2" của đề.

\- Chương 5: đặc tả Chương 5 ghi gradient và Hessian logistic được viết trực tiếp vì khi đó chưa có API Chương 3. Test `test_logistic_matches_chapter5_and_numerical` xác nhận hai bản trùng nhau, nên Chương 5 có thể thay bằng `logistic_gradient` và `logistic_hessian` mà không đổi kết quả.

\- Chương 6: điều kiện dừng Xᵀ(Xw − y) = 0 của bài hồi quy bậc hai trong Chương 6 bằng đúng một nửa `ridge_gradient` với λ = 0; test `test_ols_stationarity_of_chapter6` kiểm tra điều này.
