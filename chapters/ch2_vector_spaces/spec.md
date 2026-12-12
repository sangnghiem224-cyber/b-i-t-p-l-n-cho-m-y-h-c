# Chương 2. Đặc tả

Mã nguồn của chương nằm trong `src/vector_spaces.py`.

## 1. Quy ước chung

Các phép nhân ma trận, chuyển vị, tính hạng, đưa về bậc thang rút gọn, tìm Ker, giải hệ, nghịch đảo và tính định thức đều gọi lại API của Chương 1 (`chapters/ch1_linear_algebra/src/linear_algebra.py`). Mã không dùng `@`, `np.dot` hay `np.linalg`, và test `ch1_linear_algebra/tests/test_no_forbidden_calls.py` quét cả thư mục này. Các hàm `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky` và `scipy.linalg.null_space` mà đề gợi ý chỉ được dùng làm đáp án đối chiếu trong `tests/`.

Một hệ gồm k vector của Rⁿ được truyền vào dưới dạng mảng k hàng, n cột, mỗi hàng là một vector, giống cách bài giảng liệt kê các vector u₁, u₂, u₃ Ma trận liên kết B* nhận các vector đó làm cột, và cơ sở trả về cũng là ma trận có các vector cơ sở là cột.

Ma trận chuyển được hiểu đúng như mục 2.3.3 của bài giảng: cột thứ j của P(B→S) là tọa độ của s_j trong cơ sở B. Do đó [u]_B = P(B→S)·[u]_S và P(S→B) = P(B→S)⁻¹.

Khi đầu vào rỗng, chứa NaN hoặc vô cực, sai kích thước, khi hệ phụ thuộc trong khi cần độc lập, hoặc khi ma trận không đối xứng (không Hermitian) trong khi thuật toán đòi hỏi, hàm báo lỗi `ValueError`.

## 2. Các nhóm hàm

| Nhóm hàm | Đầu vào và đầu ra | Đáp án đối chiếu và trường hợp biên |
|---|---|---|
| Độc lập tuyến tính và cơ sở | `system_rank`, `is_linearly_independent`, `extract_basis` (trả chỉ số các vector được giữ lại và cơ sở dạng cột), `span_dimension` (số chiều của không gian sinh). | So với `np.linalg.matrix_rank` trên hệ phụ thuộc của bài giảng (bốn vector, hạng 3) và trên các ma trận có hạng biết trước. |
| Chuẩn | `norm_p(x, p)` với p ≥ 1 hoặc p = ∞, chia trước cho max\|x_i\| để tránh tràn số; `frobenius_norm`; `trace`. | So với `np.linalg.norm` ở p = 1; 1,5; 2; 3; ∞ và chuẩn Frobenius. Kiểm tra bất đẳng thức tam giác và ‖A‖_F² = trace(AᵀA). Thử p < 1, vector rỗng, NaN và vector có phần tử cỡ 10²⁰⁰. |
| Đổi cơ sở | `coordinates(u, B)` và `transition_matrix(B, S)` theo thuật toán (B* \| S*) → (I \| A). | Dùng VD2 trong R³ và VD3 trong R⁴ của bài giảng. Kiểm tra B*·A = S*, [u]_B = A·[u]_S và P(S→B)·P(B→S) = I. Báo lỗi khi B hoặc S không phải cơ sở. |
| Gram-Schmidt | `gram_schmidt(V, modified)` trả ma trận Q có các cột trực chuẩn. Hàm có cả bản cổ điển (CGS) và bản cải tiến (MGS, dùng mặc định). | So với `np.linalg.qr` (khớp tới dấu của từng cột), kiểm tra QᵀQ = I và không gian sinh không đổi. Báo lỗi với hệ phụ thuộc. So độ mất trực giao của CGS và MGS trên ma trận Hilbert. |
| Ánh xạ tuyến tính | `matrix_of_linear_map(f, n)` lấy f(e_j) làm cột thứ j. `image_kernel` trả cơ sở của Im f (các cột pivot) và của Ker f. `similar_matrix` tính A′ = P⁻¹AP. | So với `scipy.linalg.null_space`. Kiểm tra dim Im + dim Ker = n, A nhân với cơ sở Ker bằng 0, và A′ giữ nguyên vết cùng đa thức đặc trưng. |
| Trị riêng | `characteristic_polynomial` tính hệ số của det(A − λI) bằng thuật toán Faddeev-LeVerrier. `polynomial_roots` tìm nghiệm bằng phép lặp Durand-Kerner, sau đó làm mịn nghiệm bội bằng phương pháp Newton trên đạo hàm cấp m − 1. `eigenspace(A, lam)` trả cơ sở của N_λ = Ker(A − λI) với ngưỡng tương đối `tol=1e-8`. | So với `np.poly` và `np.roots`. Kiểm tra A·v = λ·v, tổng trị riêng bằng vết, tích trị riêng bằng định thức. Thử nghiệm bội 2 và bội 3. Nếu λ không phải trị riêng, hàm trả ma trận có 0 cột. |
| Chéo hóa trực giao | `jacobi_eigen` dùng phương pháp quay Jacobi cho ma trận đối xứng thực, trả trị riêng theo thứ tự tăng dần. `orthogonal_diagonalize` trả cặp (P, D). `power_by_diagonalization` tính Aᵏ = P·Dᵏ·Pᵀ. | So với `np.linalg.eigh` (khớp tới dấu) và `np.linalg.matrix_power`. Kiểm tra PᵀP = I và PᵀAP = D. Thử ma trận không đối xứng và ma trận 1×1. |
| Tính xác định dương | `leading_principal_minors`, `classify_definiteness`, và `cholesky` phân tích A = L·Lᴴ cho ma trận Hermitian xác định dương. | So dấu của trị riêng từ `np.linalg.eigvalsh` và so với `np.linalg.cholesky` cho cả ma trận thực lẫn phức. Dùng phản ví dụ [[0, 0], [0, −1]]. Ma trận bán xác định suy biến phải bị hàm Cholesky từ chối. |
| PCA | `pca(X, k)` với X cỡ n×d, 1 ≤ k ≤ d và n ≥ 2. Hàm trả vector trung bình, k thành phần chính dạng cột, phương sai giải thích được và dữ liệu sau khi chiếu (n×k). | So với `np.cov` và `np.linalg.eigh`. Kiểm tra hiệp phương sai của dữ liệu sau khi chiếu là ma trận chéo. |

## 3. Cách cài tiêu chuẩn Sylvester

Hàm `classify_definiteness` trả về một trong năm nhãn sau.

| Nhãn trong mã | Ý nghĩa | Điều kiện kiểm tra |
|---|---|---|
| `positive_definite` | xác định dương | mọi định thức con góc trái D_k > 0 |
| `negative_definite` | xác định âm | (−1)ᵏ·D_k > 0 với mọi k |
| `positive_semidefinite` | bán xác định dương | mọi định thức con chính đều ≥ 0 |
| `negative_semidefinite` | bán xác định âm | (−1)^\|I\|·Δ_I ≥ 0 với mọi định thức con chính Δ_I |
| `indefinite` | không xác định dấu | không thỏa điều kiện nào ở trên |

Với hai trường hợp bán xác định, hàm phải xét mọi định thức con chính chứ không chỉ các định thức con góc trái. Cách này tốn O(2ⁿ·n³) nên chỉ phù hợp với n nhỏ. Trước khi so với dung sai 10⁻¹⁰, ma trận được chia cho phần tử có trị tuyệt đối lớn nhất. Ma trận 0 được xếp vào nhãn `positive_semidefinite`.

## 4. Đề mẫu từ bài giảng

Trực chuẩn hóa hệ {(1, 1, 1), (1, 1, 0), (0, 1, 1)} bằng Gram-Schmidt cho q₁ = (1, 1, 1)/√3, q₂ = (1, 1, −2)/√6 và q₃ = (−1, 1, 0)/√2.

Ở bài đổi cơ sở, VD2 trong R³ có B = {(1, 0, 1), (1, 1, 0), (0, 1, 1)}, S = {(1, 2, 3), (0, 1, 0), (0, 0, 1)} và [u]_S = (2, −3, 5). VD3 trong R⁴ dùng hai cơ sở như bài giảng với [u]_S = (1, −2, 3, −4).

Ánh xạ f(x, y, z) = (2x, x + y, x − y, x + z) có ma trận chính tắc cỡ 4×3, dim Im f = 3 và Ker f = {0}. Tính tuyến tính được kiểm tra thêm bằng đẳng thức f(au + bv) = a·f(u) + b·f(v) trên các vector ngẫu nhiên.

Ma trận B = [[3, −2, 0], [−2, 3, 0], [0, 0, 5]] có det(B − λI) = −λ³ + 11λ² − 35λ + 25 = −(λ − 1)(λ − 5)², tức trị riêng đơn λ = 1 và trị riêng bội hai λ = 5. Nhóm chéo hóa trực giao B và tính B³ = P·D³·Pᵀ.

Phần tính xác định dương dùng ba ma trận 2×2 của VD6, hai ma trận 3×3 của VD7 và ma trận U = Dᴴ·D với D là ma trận phức cỡ 3×2.

## 5. Bài cơ bản tự đặt

Bài này xét ánh xạ đạo hàm D(p) = p′ trên P₃[x]. Trong cơ sở chính tắc E = {1, x, x², x³}, D là một ma trận 4×4. Ảnh của D là P₂[x] nên dim Im = 3, hạt nhân gồm các đa thức hằng nên dim Ker = 1, và 3 + 1 = 4 đúng bằng số chiều của P₃[x].

Sau đó nhóm đổi sang cơ sở B = {1, 1 + x, 1 + x + x², 1 + x + x² + x³}. Ma trận P có các cột là tọa độ của các vector trong B theo cơ sở E, và ma trận của D trong cơ sở mới là D_B = P⁻¹·D·P. Kết quả tính tay là D_B = [[0, 1, −1, −1], [0, 0, 2, −1], [0, 0, 0, 3], [0, 0, 0, 0]]. Để kiểm tra, với p = 2 − x + 3x² + x³ phải có D_B·[p]_B = [p′]_B.

## 6. Bài ứng dụng ML tự đặt

Bài này thực hiện PCA trên điểm Toán, Lý, Văn của 10 học sinh. Dữ liệu cỡ 10×3 nằm trong hàm `exam_scores` của `demo.py`.

Trước hết, nhóm lập ma trận hiệp phương sai mẫu C = (X − X̄)ᵀ(X − X̄)/(n − 1) bằng hàm `matmul` của Chương 1. Sau đó chéo hóa trực giao C bằng phương pháp Jacobi và chiếu dữ liệu lên hai thành phần chính. Trị riêng và vector riêng được đối chiếu với `np.linalg.eigh(np.cov(X))` (khớp tới dấu), và hiệp phương sai của dữ liệu sau khi chiếu phải bằng diag(λ₁, λ₂). Để kết quả ổn định, dấu của mỗi thành phần được chọn sao cho phần tử có trị tuyệt đối lớn nhất mang dấu dương.

## 7. Liên hệ với các chương khác

Chương 5 kiểm tra tính lồi bằng trị riêng nhỏ nhất của Hessian thông qua `np.linalg.eigvalsh`. Công cụ tương ứng ở chương này là `jacobi_eigen` và `classify_definiteness`.

Đề Chương 3 yêu cầu xác nhận Hessian của ‖Xw − y‖² là xác định dương "bằng công cụ của Chương 2". Hàm `hessian_certificate` của Chương 3 gọi `classify_definiteness` và `cholesky` của chương này để làm việc đó.

Đề Chương 4 yêu cầu sinh mẫu từ N(μ, Λ) bằng khai triển Cholesky. Hàm `sample_multivariate_normal` của Chương 4 dùng `cholesky` của chương này: với Λ = L·Lᴴ, mẫu được tạo bằng x = μ + L·z, z ~ N(0, I).
