# Chương 2. Phân tích

## 1. Kết quả đề mẫu

Phần lớn kết quả khớp với bài giảng:

\- Gram-Schmidt cho q₁ = (1, 1, 1)/√3, q₂ = (1, 1, −2)/√6 và q₃ = (−1, 1, 0)/√2.

\- Ở VD2, ma trận chuyển P(B→S) trùng với bài giảng.

\- Ánh xạ f(x, y, z) = (2x, x + y, x − y, x + z) là tuyến tính vì f(v) = M·v với M = [[2, 0, 0], [1, 1, 0], [1, −1, 0], [1, 0, 1]], do đó f(au + bv) = a·f(u) + b·f(v). M có hạng 3 nên Im f là không gian sinh bởi ba cột của M, còn Ker f = {0}; ta có 3 + 0 = 3, đúng bằng số chiều của R³.

\- Ma trận B có đa thức đặc trưng −(λ − 1)(λ − 5)², với N₁ = span{(1, 1, 0)} và N₅ = span{(−1, 1, 0), (0, 0, 1)}. Phương pháp Jacobi cho PᵀBP = diag(1, 5, 5), và trace B = 11 đúng bằng tổng các trị riêng.

\- Ở VD7, A xác định dương với các định thức con góc trái 5, 1, 1, còn C = −A xác định âm. Ma trận U = DᴴD có khai triển Cholesky L = [[√2, 0], [1/√2, √3,5]].

Tuy nhiên, khi đối chiếu, nhóm thấy bài giảng có ba chỗ cần xem lại:

\- VD2: bài giảng ghi [u]_B = (6, −4, 1), nhưng chương trình cho (6, −4, 5). Kiểm tra lại: 6v₁ − 4v₂ + 5v₃ = (2, 1, 11) = 2s₁ − 3s₂ + 5s₃, nên đáp số đúng là (6, −4, 5).

\- VD6: bài giảng kết luận C = [[1, 1], [1, 1]] không bán xác định dương. Thực ra xᵀCx = (x₁ + x₂)² ≥ 0 nên C bán xác định dương.

\- Tiêu chuẩn Sylvester: phát biểu "bán xác định dương khi và chỉ khi mọi định thức con góc trái không âm" là chưa đủ. Ma trận [[0, 0], [0, −1]] có D₁ = D₂ = 0 nhưng không bán xác định dương, vì vậy chương trình xét mọi định thức con chính.

## 2. Kết quả bài tự đặt

Với ánh xạ đạo hàm trên P₃[x], chương trình cho dim Im D = 3 và dim Ker D = 1 (các đa thức hằng). Ma trận D_B = P⁻¹DP thỏa D_B·[p]_B = [p′]_B, đúng như kết quả tính tay.

Bài PCA cho các kết quả sau:

\- Ma trận hiệp phương sai của điểm thi có các trị riêng 5,328; 0,330 và 0,036.

\- Thành phần chính thứ nhất (0,651; 0,613; −0,448) giải thích 93,6% phương sai. Toán và Lý cùng dấu, ngược dấu với Văn, nên trục này phân biệt học sinh thiên về tự nhiên với học sinh thiên về xã hội.

\- Hai thành phần đầu giữ lại 99,4% phương sai, và dữ liệu sau khi chiếu có ma trận hiệp phương sai là ma trận chéo.

## 3. Kiểm chứng số học

| Ma trận Hilbert cấp n | cond(H) | ‖QᵀQ − I‖ với CGS | ‖QᵀQ − I‖ với MGS |
|---:|---:|---:|---:|
| 4 | 1,6·10⁴ | 3,8·10⁻¹¹ | 2,8·10⁻¹³ |
| 7 | 4,8·10⁸ | 0,68 | 1,9·10⁻⁸ |
| 10 | 1,6·10¹³ | 1,0 | 2,0·10⁻⁴ |

Hình cầu đơn vị của các chuẩn ℓp trong R² được vẽ trong `outputs/ch2/unit_balls.png`; dữ liệu điểm thi sau khi chiếu lên hai thành phần chính nằm trong `outputs/ch2/pca.png`.

## 4. Câu hỏi phản biện

Câu 1. Gram-Schmidt cổ điển mất tính trực giao khi nào và nhận biết bằng cách nào?

Hiện tượng này xảy ra khi các vector gần phụ thuộc tuyến tính, tức là số điều kiện lớn. Bản cổ điển tính mọi hệ số chiếu từ vector gốc v_j, nên sai số của các q_i trước đó bị cộng dồn, cỡ cond²·eps. Bản cải tiến chiếu lần lượt lên phần dư hiện tại nên sai số chỉ cỡ cond·eps. Bảng ở mục 3 cho thấy rõ điều đó: với ma trận Hilbert cấp 7, bản cổ điển đã sai tới 0,68 trong khi bản cải tiến chỉ sai 1,9·10⁻⁸. Cách nhận biết là tính ‖QᵀQ − I‖ sau khi trực chuẩn hóa.

Câu 2. Vì sao ma trận đối xứng thực luôn chéo hóa trực giao được?

Lập luận gồm ba bước:

\- Mọi trị riêng đều là số thực, vì λ‖v‖² = v̄ᵀAv là một số thực.

\- Hai vector riêng ứng với hai trị riêng khác nhau thì trực giao, vì λ₁⟨v₁, v₂⟩ = ⟨Av₁, v₂⟩ = ⟨v₁, Av₂⟩ = λ₂⟨v₁, v₂⟩.

\- Nếu q là một vector riêng đơn vị thì phần bù trực giao của q bất biến dưới A. Quy nạp trên phần bù đó cho một cơ sở trực chuẩn gồm toàn vector riêng, kể cả khi có trị riêng bội.

Câu 3. AI có nhầm P(B→S) với P(S→B) không?

Không. Quy ước của bài giảng, theo đó cột j là [s_j]_B và [u]_B = P·[u]_S, đã được chốt trong `spec.md` trước khi sinh mã. Test kiểm tra đồng thời B*·P = S* và P(S→B)·P(B→S) = I, nên nếu bị đổi chiều thì test sẽ báo lỗi.

## 5. Phản tư

Ở chương này AI sai hai lần, đều là lỗi số học (xem mục Ch2-02 và Ch2-03 trong `prompts.md`):

\- làm mất một vector riêng khi trị riêng là nghiệm bội;

\- tiêu chí dừng của phương pháp Jacobi bị triệt tiêu số học.

Các ví dụ trong bài giảng gần như không làm lộ hai lỗi này; chỉ trường hợp nghiệm bội và các ma trận ngẫu nhiên ở nhiều thang đo mới làm lộ chúng. Việc đối chiếu bằng cách tính độc lập còn giúp nhóm phát hiện ba chỗ sai hoặc thiếu trong bài giảng, đúng với rủi ro R12. Bài học là mọi khẳng định đều phải được kiểm chứng, dù nó đến từ AI hay từ tài liệu.
