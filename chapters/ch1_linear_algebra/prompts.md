# Nhật ký prompt Chương 1

Nhóm dùng Claude Code, model Claude Opus 5.5 (mã `claude-opus-5-5`), trong phiên làm việc ngày 08/12/2026; Chương 1 và Chương 2 được làm chung trong phiên này. Mỗi mục bên dưới ghi theo mẫu trong `flow/prompt_templates.md` và chép lại đúng những gì đã xảy ra, gồm yêu cầu, mã AI sinh ra, lỗi quan sát được và cách sửa. Đây không phải bản dựng mẫu. Ô "Người duyệt" để thành viên trong nhóm điền sau khi đã tự giải thích được mã (cổng G2).

## Ch1-01. Sinh API Chương 1 theo mục "Cài đặt bắt buộc"

\- Mục tiêu: viết các hàm phép toán, nhận dạng, định thức, hạng và nghịch đảo của Chương 1, kèm đề mẫu và hai bài tự đặt.

\- Mẫu prompt dùng: T1 (sinh hàm mới), kèm đề bài và RULES.md.

\- Prompt (tóm tắt, có đính kèm file đề): "Đọc kỹ toàn bộ đề bài, đặc biệt là mục Sản phẩm nộp, cùng các file FLOW và báo cáo Chương 5, 6 (lược bớt) xây dựng hoàn chỉnh Chương 1 và Chương 2, bảo đảm thống nhất với nội dung và định hướng của các chương còn lại."

\- Yêu cầu chi tiết trích từ đề: "Phép toán ma trận tự viết (bản tự cài không dùng @ hay np.dot, chỉ dùng để đối chiếu): chuyển vị, chuyển vị liên hợp, cộng, nhân theo công thức c_ij = Σ a_ik·b_kj, lũy thừa Aᵏ (lược bớt) Định thức bằng hai cách (lược bớt) Ma trận nghịch đảo bằng Gauss–Jordan trên (A | I) có chọn pivot, và bằng công thức A⁻¹ = adj(A)/det(A)."

\- Kết quả AI: file `src/linear_algebra.py` với một hàm khử dùng chung `_eliminate`, phục vụ dạng bậc thang, bậc thang rút gọn, hạng, Ker, giải hệ và nghịch đảo. Ngưỡng pivot lấy theo Chương 6. Kèm theo là `demo.py` và thư mục `tests/`.

\- Kiểm chứng:

  \+ Chạy thử các đề mẫu, kết quả khớp tính tay (det = 2, hạng 3, det A(m) = −3(m − 1)(m + 2)).

  \+ Lần chạy `pytest` đầu tiên qua 38/39 test. Test hỏng duy nhất là bộ quét hàm cấm báo thư mục `ch2_vector_spaces/src` chưa có mã. Đó là cơ chế chống "xanh giả" hoạt động đúng, không phải lỗi của Chương 1.

\- Đúng ngay lần đầu? Không, bản đầu có lỗi xóa nghiệm nhỏ (mục Ch1-02).

\- Phát hiện ở bước nào của flow: Bước 5 (đọc lại mã), trước khi chạy test.

\- Người duyệt: **☑** Phan Đặng Thăng Bình

## Ch1-02. Lỗi hàm khử xóa cả những nghiệm có giá trị nhỏ

\- Mục tiêu: sửa hàm `_eliminate` để giải đúng những hệ có thang đo lớn.

\- Mẫu prompt dùng: T3 (gỡ lỗi, nêu nguyên nhân gốc trước khi sửa).

\- Kết quả AI: chưa tốt. Ở cuối `_eliminate`, bản đầu gán `R[np.abs(R) <= tol] = 0` trên toàn bộ ma trận ghép [A | B] để làm sạch nhiễu làm tròn, trong khi ngưỡng tol = eps·n·‖A‖∞ chỉ được tính theo phần hệ số A.

\- Kiểm chứng: đầu vào tối thiểu tái hiện lỗi là A = 10¹⁰·I₂ và b = (1, 2), nghiệm đúng là x = (10⁻¹⁰; 2·10⁻¹⁰). Ngưỡng tol khi đó khoảng 4,4·10⁻⁶ nên bản đầu xóa cả hai nghiệm thành 0.

\- Đúng ngay lần đầu? Không.

\- Nguyên nhân lỗi: phép làm sạch áp dụng cả lên các cột vế phải, tức là lên chính nghiệm. Ngưỡng chỉ có ý nghĩa với cột hệ số; nghiệm hoàn toàn có thể nhỏ hơn ‖A‖ rất nhiều mà vẫn đúng.

\- Phát hiện ở bước nào của flow: Bước 5 (đọc và hiểu mã).

\- Prompt sửa lỗi: không có prompt riêng. AI tự phát hiện trong cùng phiên và sửa theo mẫu T3:

  \+ chỉ làm sạch các cột được chọn pivot (`R[:, :cols]`);

  \+ trong cùng lượt sửa, vector hóa phép trừ hàng và bỏ một dòng import thừa.

\- Kết quả cuối:

  \+ Test hồi quy `test_solve_matches_definition` kiểm tra `gauss_jordan_solve(1e10·I, [1, 2])` phải bằng `[1e-10, 2e-10]`; toàn bộ test Chương 1 đều qua.

  \+ Sửa thêm chỗ hiển thị số −0,0 trong A⁻¹ bằng cách cộng 0,0 vào kết quả, giá trị không thay đổi.

\- Bài học: mọi ngưỡng "coi như bằng 0" phải gắn với đại lượng có cùng thang đo. Test chỉ dùng các số cỡ 1 sẽ không bắt được loại lỗi này (rủi ro R3 và R9 trong `flow/risks.md`).

\- Người duyệt: **☑** Phan Đặng Thăng Bình
