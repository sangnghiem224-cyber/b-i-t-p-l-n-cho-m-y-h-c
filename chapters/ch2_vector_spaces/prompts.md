# Nhật ký prompt Chương 2

Nhóm dùng Claude Code, model Claude Opus 5.5 (mã `claude-opus-5-5`), trong phiên làm việc ngày 08/12/2026, chung phiên với Chương 1. Mỗi mục ghi theo các trường của mẫu trong `flow/prompt_templates.md` và chép lại đúng lỗi quan sát được cùng cách sửa trong phiên. Ô "Người duyệt" để thành viên trong nhóm điền sau khi đã tự giải thích được mã (cổng G2).

## Ch2-01. Sinh API Chương 2 dựa trên API Chương 1

\- Mục tiêu: viết các hàm về độc lập tuyến tính, chuẩn, đổi cơ sở, Gram-Schmidt, ánh xạ tuyến tính, trị riêng, chéo hóa, tiêu chuẩn Sylvester, khai triển Cholesky và PCA.

\- Mẫu prompt dùng: T1 (sinh hàm mới), với ràng buộc dùng lại Chương 1 thay cho `@` và `np.linalg`.

\- Prompt: cùng yêu cầu như mục Ch1-01. Yêu cầu chi tiết được trích nguyên văn từ đề: "Đổi cơ sở: tìm ma trận chuyển P(B→S) bằng thuật toán (B* | S*) → (I | A), kiểm tra [u]_B = A·[u]_S (lược bớt) Trị riêng và vector riêng: lập đa thức đặc trưng det(A − λI), tìm không gian riêng N_λ; chéo hóa trực giao ma trận đối xứng (lược bớt) Ma trận xác định dương: kiểm tra bằng tiêu chuẩn Sylvester và tự cài khai triển Cholesky A = L·Lᴴ."

\- Quyết định trước khi sinh mã (cổng G1): nhóm chốt quy ước P(B→S) theo mục 2.3.3 của bài giảng. Khi đọc tính chất 3 của bài giảng, nhóm thấy tiêu chuẩn Sylvester cho trường hợp bán xác định chỉ dùng định thức con góc trái, trong khi phản ví dụ [[0, 0], [0, −1]] cho thấy như vậy là chưa đủ. Vì thế nhóm chọn kiểm tra mọi định thức con chính và ghi rõ vào `spec.md`.

\- Kết quả AI: file `src/vector_spaces.py`. Trị riêng của ma trận tổng quát được tìm bằng đa thức đặc trưng (thuật toán Faddeev-LeVerrier) kết hợp phép lặp Durand-Kerner. Ma trận đối xứng được chéo hóa trực giao bằng phương pháp quay Jacobi.

\- Kiểm chứng: chạy các đề mẫu của bài giảng và bộ test; kết quả ghi ở hai mục Ch2-02 và Ch2-03.

\- Đúng ngay lần đầu? Không, có hai lỗi số học (mục Ch2-02 và Ch2-03).

\- Người duyệt: **☑** Phan Đặng Thăng Bình

## Ch2-02. Lỗi mất một vector riêng khi trị riêng là nghiệm bội

\- Mục tiêu: hàm `eigenspace` phải cho đủ số chiều của không gian riêng khi λ được lấy từ `polynomial_roots`.

\- Mẫu prompt dùng: T3 (gỡ lỗi).

\- Kết quả AI: chưa tốt. Với B = [[3, −2, 0], [−2, 3, 0], [0, 0, 5]], lời gọi `eigenspace(B, 5.0)` cho đúng hai vector. Nhưng khi λ được lấy từ `polynomial_roots` thì hàm chỉ trả một vector, nghĩa là N₅ bị báo sai số chiều.

\- Kiểm chứng: nghiệm Durand-Kerner của −λ³ + 11λ² − 35λ + 25 là (5,00000004; 1; 4,99999999), tức nghiệm bội có sai số 3,9·10⁻⁸.

\- Đúng ngay lần đầu? Không.

\- Nguyên nhân lỗi: phép lặp Durand-Kerner hội tụ bậc hai với nghiệm đơn nhưng chỉ hội tụ tuyến tính với nghiệm bội m, nên độ chính xác chỉ đạt cỡ eps^(1/m), khoảng 10⁻⁸. Khi λ lệch chừng 10⁻⁸, khối 2×2 của B − λI có pivot cỡ 10⁻⁸, lớn hơn ngưỡng pivot tương đối, nên khối này bị xem là có hạng 2.

\- Phát hiện ở bước nào của flow: Bước 6 (kiểm chứng), khi chạy đề mẫu B và so số chiều của N₅ với kết quả tính tay (bội hình học bằng 2). Lúc đó chưa có test tự động cho trường hợp này.

\- Prompt sửa lỗi: không có prompt riêng; AI sửa trong cùng phiên theo mẫu T3. Cách sửa dựa trên tính chất nghiệm bội m của p là nghiệm đơn của đạo hàm cấp m − 1. Sau bước Durand-Kerner, các nghiệm cách nhau không quá 10⁻⁵·R được gom thành một cụm. Giá trị trung bình của cụm làm điểm xuất phát cho phương pháp Newton trên p⁽ᵐ⁻¹⁾. Ngoài ra, hàm trả về mảng số thực khi mọi phần ảo xấp xỉ 0.

\- Kết quả cuối: λ = (1, 5, 5) chính xác tới mức máy và N₅ đủ hai chiều. Test hồi quy `test_regression_double_eigenvalue_keeps_full_eigenspace` kiểm tra λ = 5 chính xác tới 10⁻¹², N₅ có hai vector và nghiệm bội ba của (λ − 2)³ được tìm đúng.

\- Bài học: trị riêng bội là trường hợp biên bắt buộc phải thử ở chương này. Ngưỡng làm tròn phải được kiểm chứng với chính sai số của phương pháp đứng trước nó.

\- Người duyệt: **☑** Phan Đặng Thăng Bình

## Ch2-03. Lỗi phương pháp Jacobi không dừng vì triệt tiêu số học

\- Mục tiêu: hàm `jacobi_eigen` phải hội tụ trên mọi ma trận đối xứng, ở mọi thang đo.

\- Mẫu prompt dùng: T3 (gỡ lỗi).

\- Kết quả AI: chưa tốt. Lần chạy `pytest` đầu tiên của Chương 2 báo `test_jacobi_and_cholesky_against_numpy[4]` lỗi `ArithmeticError: Jacobi chưa hội tụ`, kèm cảnh báo `overflow encountered in scalar power`.

\- Kiểm chứng: dùng pytest và đối chiếu với `np.linalg.eigh`.

\- Đúng ngay lần đầu? Không.

\- Nguyên nhân lỗi: tiêu chí dừng tính tổng bình phương các phần tử ngoài đường chéo bằng `np.sum(D**2) − np.sum(diag(D)**2)`. Đây là hiệu của hai số cỡ ‖A‖_F², nên sai số tuyệt đối khoảng ‖A‖_F²·eps, tức chừng 10⁻¹³, và không bao giờ xuống được tới ngưỡng (10⁻¹⁴·‖A‖_F)², khoảng 10⁻²⁶. Thuật toán thực ra đã hội tụ, nhưng phép đo không nhận ra. Ngoài ra còn một lỗi phụ: `theta**2` bị tràn số khi phần tử ngoài đường chéo cực nhỏ. Đây là rủi ro R3 trong `flow/risks.md`, giống lỗi E[X²] − (E[X])² ở phần pilot.

\- Phát hiện ở bước nào của flow: Bước 6 (kiểm chứng).

\- Prompt sửa lỗi: không có prompt riêng; AI sửa trong cùng phiên theo mẫu T3. Tổng bình phương các phần tử ngoài đường chéo được cộng trực tiếp (`2·Σ triu(D, 1)²`), và √(θ² + 1) được tính bằng `np.hypot` để không tràn số.

\- Kết quả cuối: test hồi quy `test_regression_jacobi_stopping_rule_without_cancellation` chạy trên 200 ma trận đối xứng 4×4 với thang đo từ 10⁻³ đến 10³. Nhóm đã thử đột biến: khi đặt lại công thức cũ thì test này báo lỗi, còn với công thức mới thì toàn bộ test đều qua.

\- Ghi chú trung thực: cùng lượt chạy `pytest` đó còn một test báo lỗi do chính test viết sai, không phải do mã. Hàm `np.sort_complex` sắp cặp nghiệm liên hợp theo thứ tự khác nhau khi phần thực lệch nhau ở chữ số cuối, nên test đã được sửa thành ghép mỗi nghiệm với nghiệm gần nó nhất.

\- Bài học: mọi phép "tổng trừ tổng" trên số thực đều cần nghi ngờ triệt tiêu số học. Một ma trận 3×3 trong bài giảng là chưa đủ để kiểm tra; cần thêm các ma trận ngẫu nhiên với nhiều kích thước và thang đo.

\- Người duyệt: **☑** Phan Đặng Thăng Bình
