# Chương 2. Phân tích

## 1. Kết quả

Gram-Schmidt cho q₁ = (1, 1, 1)/√3, q₂ = (1, 1, −2)/√6, q₃ = (−1, 1, 0)/√2. Ánh xạ f(x, y, z) = (2x, x + y, x − y, x + z) có f(v) = M·v nên tuyến tính; M có hạng 3 nên dim Im f = 3, Ker f = {0} và 3 + 0 = dim R³. Ma trận B có đa thức đặc trưng −(λ − 1)(λ − 5)², N₁ = span{(1, 1, 0)}, N₅ = span{(−1, 1, 0), (0, 0, 1)}; phương pháp Jacobi cho PᵀBP = diag(1, 5, 5) và trace B = 11 = Σλ. Ở VD7, A xác định dương (D = 5, 1, 1) và U = DᴴD có Cholesky L = [[√2, 0], [1/√2, √3,5]].

Khi đối chiếu, nhóm thấy bài giảng có ba chỗ cần sửa:

\- VD2 ghi [u]_B = (6, −4, 1), chương trình cho (6, −4, 5); kiểm tra lại 6v₁ − 4v₂ + 5v₃ = (2, 1, 11) = 2s₁ − 3s₂ + 5s₃ nên (6, −4, 5) mới đúng.

\- VD6 kết luận C = [[1, 1], [1, 1]] không bán xác định dương, nhưng xᵀCx = (x₁ + x₂)² ≥ 0.

\- Tiêu chuẩn "bán xác định dương khi mọi định thức con góc trái không âm" chưa đủ: [[0, 0], [0, −1]] có D₁ = D₂ = 0 nhưng không bán xác định dương, nên mã xét mọi định thức con chính.

Bài tự đặt: ánh xạ đạo hàm trên P₃[x] có dim Im = 3, dim Ker = 1 và D_B = P⁻¹DP thỏa D_B·[p]_B = [p′]_B như tính tay. PCA trên điểm Toán, Lý, Văn cho trị riêng 5,328; 0,330; 0,036. Thành phần chính thứ nhất (0,651; 0,613; −0,448) giải thích 93,6% phương sai và tách học sinh thiên tự nhiên với thiên xã hội; hai thành phần đầu giữ 99,4%.

## 2. Kiểm chứng số học

| Hilbert cấp n | cond(H) | ‖QᵀQ − I‖ với CGS | ‖QᵀQ − I‖ với MGS |
|---:|---:|---:|---:|
| 4 | 1,6·10⁴ | 3,8·10⁻¹¹ | 2,8·10⁻¹³ |
| 7 | 4,8·10⁸ | 0,68 | 1,9·10⁻⁸ |
| 10 | 1,6·10¹³ | 1,0 | 2,0·10⁻⁴ |

Hình: `outputs/ch2/unit_balls.png` (hình cầu đơn vị các chuẩn ℓp) và `outputs/ch2/pca.png`.

## 3. Câu hỏi phản biện

Câu 1. Gram-Schmidt cổ điển mất trực giao khi các vector gần phụ thuộc (số điều kiện lớn), vì mọi hệ số chiếu đều tính từ vector gốc nên sai số của các q_i trước cộng dồn, cỡ cond²·eps; bản cải tiến chiếu lên phần dư hiện tại nên chỉ cỡ cond·eps. Bảng trên cho thấy ở cấp 7, CGS sai 0,68 còn MGS sai 1,9·10⁻⁸. Nhận biết bằng cách tính ‖QᵀQ − I‖.

Câu 2. Ma trận đối xứng thực có mọi trị riêng thực (λ‖v‖² = v̄ᵀAv là số thực), các vector riêng ứng với trị riêng khác nhau thì trực giao (λ₁⟨v₁, v₂⟩ = ⟨Av₁, v₂⟩ = ⟨v₁, Av₂⟩ = λ₂⟨v₁, v₂⟩), và phần bù trực giao của một vector riêng bất biến dưới A nên quy nạp cho một cơ sở trực chuẩn gồm toàn vector riêng, kể cả khi có trị riêng bội.

Câu 3. AI không nhầm P(B→S) với P(S→B), vì quy ước của bài giảng (cột j là [s_j]_B, [u]_B = P·[u]_S) đã được chốt trong `spec.md` trước khi sinh mã, và test kiểm tra đồng thời B*·P = S* và P(S→B)·P(B→S) = I.

## 4. Phản tư

AI sai hai lần, đều là lỗi số học (Ch2-02, Ch2-03 trong `prompts.md`): mất một vector riêng khi trị riêng là nghiệm bội, và tiêu chí dừng của Jacobi bị triệt tiêu số học. Ví dụ trong bài giảng gần như không làm lộ hai lỗi này; chỉ nghiệm bội và ma trận ngẫu nhiên ở nhiều thang đo mới làm lộ. Việc đối chiếu độc lập còn phát hiện ba chỗ sai của bài giảng (rủi ro R12): mọi khẳng định đều phải kiểm chứng, dù đến từ AI hay tài liệu.

## 5. Definition of Done

| Nhóm | Trạng thái | Bằng chứng |
|---|---|---|
| 1. Đặc tả, oracle | Đạt | `spec.md` mục 1 đến 6 |
| 2. Sinh mã, quy tắc | Đạt | `prompts.md`, quét tĩnh của Chương 1 áp dụng cho `src/` |
| 3. Hiểu mã (G2) | Đã duyệt | ô "Người duyệt" trong `prompts.md` (Phan Đặng Thăng Bình) |
| 4. Kiểm chứng | Đạt | `tests/test_vector_spaces.py`, đối chiếu `np.linalg`, SciPy |
| 5. Gỡ lỗi | Đạt | Ch2-02, Ch2-03 và hai test hồi quy `test_regression_*` |
| 6. Tài liệu | Đạt | `demo.py`, README, mục 3 và 4 ở trên |
