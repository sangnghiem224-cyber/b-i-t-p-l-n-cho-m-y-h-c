# Chương 3. Phân tích

## 1. Kết quả

Đề mẫu khớp bài giảng: VD7 tại (1, 2) cho ∇f = (−2, 6), Hessian số khớp [[2, −2], [−2, 4]] với sai lệch dưới 10⁻⁷ và được Sylvester xếp vào loại xác định dương; VD9 cho ∇f shape 2×3 đúng bằng Jᵀ; quy tắc tích VD10 cho (4x, 0), quy tắc chuỗi VD11 cho [[1, −1], [1, 0], [0, 1]], trùng với đạo hàm trực tiếp. Cả 13 dòng của bảng đạo hàm khớp gradient số với sai số 1,6·10⁻¹² đến 2,9·10⁻¹¹. Thử đột biến bốn công thức hay sai (2Ax thay (A + Aᵀ)x, thiếu hệ số 2 ở ‖Ax − b‖², 2AX thay (A + Aᵀ)X, adj(X) thay adj(X)ᵀ) cho sai số 0,24 đến 1,36, nên test đều bắt được.

Dòng det X của bài giảng có hai chỗ cần sửa. Mục 3.6.10 viết ∇det X = (det X)·X⁻¹, đúng ra là (det X)·X⁻ᵀ: với X = [[1, 1], [0, 1]], đạo hàm số cho [[1, 0], [−1, 1]] = X⁻ᵀ, khác X⁻¹. Bảng đạo hàm ghi ∇det X = 0 khi det X = 0, nhưng với X = diag(1, 0) thì ∂det/∂x₂₂ = x₁₁ = 1. Vì vậy `grad_det` dùng ma trận phần phụ đại số, đúng với mọi X.

Bài cơ bản cho ∇f(X₀) = [[10, 7, 3], [1, 5, 3], [9, −2, 6]], khớp SymPy tuyệt đối. Bài ridge: Hessian 2(XᵀX + 0,5I) có định thức con góc trái 17; 2,44·10⁵; 5,00·10⁵ nên xác định dương, Cholesky thành công; nghiệm w* = (0,111525; 0,041872; 0,082860) có ‖∇L(w*)‖ = 9,7·10⁻¹⁴. So với nghiệm không chính quy hóa của Chương 1, hệ số chặn và hệ số số phòng bị kéo về 0. Trị riêng Hessian là 1,90; 3,16; 8,36·10⁴, số điều kiện 4,4·10⁴ do cột diện tích có thang đo lớn, nên khi chạy gradient descent ở Chương 5 cần chuẩn hóa cột. Gradient và Hessian logistic trùng với bản viết tay của Chương 5 tới mức máy.

## 2. Sai số theo δ và theo bán kính Taylor

| Phương pháp | δ tốt nhất | Sai số nhỏ nhất | Sai số tại δ = 10⁻¹³ |
|---|---:|---:|---:|
| Sai phân tiến | 1,8·10⁻⁸ | 7,1·10⁻⁹ | 8,3·10⁻⁴ |
| Sai phân trung tâm | 3,2·10⁻⁶ | 4,2·10⁻¹² | 8,4·10⁻⁴ |

Bên phải điểm tốt nhất, đường sai số song song với O(δ) và O(δ²); vị trí tốt nhất khớp lý thuyết √eps ≈ 1,5·10⁻⁸ và eps^(1/3) ≈ 6·10⁻⁶. Sai số Taylor bậc 1 xấp xỉ 0,605·r², bậc 2 xấp xỉ 0,41·r³, test đo được hệ số góc 2 và 3. Hình: `outputs/ch3/gradient_error.png`, `outputs/ch3/taylor_error.png`.

## 3. Câu hỏi phản biện

Câu 1. Trong (3.11), ∇f có shape (n, m), g có shape (m,): ∇f·g cho vector (n,), còn g·∇f không nhân được khi n ≠ m. Mỗi thừa số là ma trận nên vị trí quyết định chiều được lấy tổng; quy tắc chuỗi cũng phải là ∇f·∇g, không phải ∇g·∇f.

Câu 2. AI không nhầm vì quy ước dạng cột của bài giảng (∇f của hàm vector bằng Jᵀ) được chốt trong `spec.md` trước khi sinh mã. NumPy và SciPy dùng J, nên mã giữ hai tên riêng (`numerical_jacobian` trả J) và test VD9, VD11 so cả hai. Nhầm chuyển vị với ma trận vuông không bị kiểm tra shape phát hiện, nên phải chốt từ đầu.

Câu 3. f(x ± δ) chỉ được lưu với sai số cỡ eps·|f|, phần này không giảm theo δ nhưng bị chia cho 2δ. Tổng sai số cỡ C·δ² + eps·|f|/δ nên khi δ quá nhỏ số hạng sau chiếm ưu thế; tại δ = 10⁻¹³ sai số đã tệ hơn δ tốt nhất tới chín bậc.

## 4. Phản tư

Công thức đạo hàm AI sinh ra đúng ngay lần đầu, lỗi nằm ở cách kiểm chứng: test đầu dùng sai số tương đối thuần túy tại điểm dừng, nơi gradient bằng 0 nên phép chia chỉ còn là tỉ số hai nhiễu làm tròn (Ch3-02 trong `prompts.md`). Tiêu chí "sai số tương đối < 10⁻⁶" chỉ có nghĩa khi gradient khác 0 rõ rệt; tại nghiệm phải so với thang đo |f(x)|. Kiểm tra bằng ma trận không vuông, không đối xứng còn làm lộ hai chỗ sai của bài giảng về ∇det X.

## 5. Definition of Done

| Nhóm | Trạng thái | Bằng chứng |
|---|---|---|
| 1. Đặc tả, oracle | Đạt | `spec.md` mục 1 đến 5 |
| 2. Sinh mã, quy tắc | Đạt | `prompts.md`, `tests/test_no_forbidden_calls_ch3_ch4.py` |
| 3. Hiểu mã (G2) | Đã duyệt | ô "Người duyệt" trong `prompts.md` (Nguyễn Tấn Phát) |
| 4. Kiểm chứng | Đạt | `tests/test_matrix_calculus.py`, đối chiếu SymPy, `np.linalg`, Chương 5, 6 |
| 5. Gỡ lỗi | Đạt | Ch3-02, Ch3-03, test `test_relative_error_floor_at_stationary_point` |
| 6. Tài liệu | Đạt | `demo.py`, README, mục 3 và 4 ở trên |
