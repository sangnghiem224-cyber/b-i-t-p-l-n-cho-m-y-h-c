# Nhật ký prompt Chương 3

Nhóm dùng Claude Code, model Claude Opus 5.5 (mã `claude-opus-5-5`), trong phiên làm việc ngày 08/12/2026; Chương 3 và Chương 4 được làm chung trong phiên này. Mỗi mục ghi theo mẫu trong `flow/prompt_templates.md` và chép lại đúng những gì đã xảy ra, gồm yêu cầu, kết quả AI, lỗi quan sát được và cách sửa. Ô "Người duyệt" để thành viên trong nhóm điền sau khi đã tự giải thích được mã (cổng G2).

## Ch3-01. Sinh API Chương 3 theo mục "Cài đặt bắt buộc"

\- Mục tiêu: viết đạo hàm số (gradient, Jacobi, Hessian), bảng đạo hàm giải tích, quy tắc tích và chuỗi, khai triển Taylor, kèm đề mẫu và hai bài tự đặt.

\- Mẫu prompt dùng: T1 (sinh hàm mới), kèm đề bài, các file trong `flow/` và mã, báo cáo của Chương 1, 2, 5, 6.

\- Prompt (tóm tắt, có đính kèm file đề): "Đọc kỹ toàn bộ đề bài, đặc biệt là mục Sản phẩm nộp, cùng các file FLOW và báo cáo Chương 5, 6 do nhóm đã thực hiện. Dựa trên đó, xây dựng hoàn chỉnh Chương 3 và Chương 4, bảo đảm thống nhất với nội dung và định hướng của các chương còn lại."

\- Yêu cầu chi tiết trích từ đề: "numerical_gradient bằng sai phân tiến và sai phân trung tâm; vẽ sai số theo δ trên thang log để thấy bậc sai số o(δ) và o(δ²). Jacobian và Hessian tính bằng số cho hàm nhiều biến. Cài đặt công thức giải tích cho ít nhất 8 hàm trong danh sách trên, kiểm tra tất cả bằng đạo hàm số; gom thành một bảng đạo hàm có test tự động."

\- Quyết định trước khi sinh mã (cổng G1):

  \+ chốt quy ước bố trí đạo hàm theo (3.6), (3.8), (3.9) của bài giảng, tức ∇f của hàm vector là Jᵀ, và ghi vào `spec.md`;

  \+ chọn δ = 10⁻⁴ cho Hessian thay vì 10⁻⁵, vì Hessian chia cho δ² nên sai số làm tròn lớn hơn gradient;

  \+ dữ liệu của bảng đạo hàm dùng ma trận không vuông, không đối xứng để lộ lỗi nhầm A với Aᵀ.

\- Kết quả AI: file `src/matrix_calculus.py` với 13 dòng bảng đạo hàm, `demo.py` và `tests/`. Mã dùng lại `adjugate`, `det_gauss`, `gauss_jordan_solve` của Chương 1 và `classify_definiteness`, `cholesky` của Chương 2.

\- Kiểm chứng: lần chạy thử đầu, cả 13 dòng khớp đạo hàm số với sai số dưới 3·10⁻¹¹; VD7, VD9, VD10, VD11 khớp lời giải của bài giảng.

\- Đúng ngay lần đầu? Công thức đạo hàm đúng ngay lần đầu, nhưng bộ test đầu có lỗi (mục Ch3-02 và Ch3-03).

\- Ghi chú trung thực: lần chạy thử đầu tiên dừng vì `UnicodeEncodeError` khi in ký hiệu ᵀ ra cửa sổ dòng lệnh Windows (bảng mã cp1252). Đây là lỗi môi trường, không phải lỗi mã; chạy lại với biến môi trường `PYTHONIOENCODING=utf-8` thì hết. Ma trận ∇ det X lúc đầu in ra −0,0 ở các ô bằng 0; nhóm cộng thêm 0,0 như cách Chương 1 đã làm, giá trị không đổi.

\- Phát hiện ở bước nào của flow: Bước 6 (kiểm chứng).

\- Người duyệt: **☑** Nguyễn Tấn Phát 

## Ch3-02. Tiêu chí sai số tương đối mất ý nghĩa tại điểm dừng

\- Mục tiêu: kiểm tra gradient của hàm mất mát ridge và logistic tại nhiều điểm, trong đó có nghiệm tối ưu.

\- Mẫu prompt dùng: T3 (gỡ lỗi, nêu nguyên nhân gốc trước khi sửa).

\- Kết quả AI: chưa tốt. Test do AI viết dùng điều kiện `relative_error(numerical, exact) < 1e-6` ở mọi điểm. Lần chạy `pytest` đầu báo hai test lỗi:

  \+ tại nghiệm ridge w*, sai số tương đối bằng 1,009, với gradient số cỡ 9·10⁻¹² và gradient giải tích cỡ 10⁻¹³;

  \+ tại nghiệm logistic (0,960593; −0,210939) của Chương 5, sai số tương đối bằng 2,3·10⁻⁵.

\- Kiểm chứng: hai gradient đều đúng. Đầu vào tối thiểu tái hiện lỗi là chính w* của bài ridge.

\- Đúng ngay lần đầu? Không.

\- Nguyên nhân lỗi: tại điểm dừng gradient đúng bằng 0, nên mẫu số ‖∇f‖ chỉ còn là nhiễu làm tròn. Sai số làm tròn của sai phân trung tâm cỡ eps·|f(x)|/δ, khoảng 10⁻¹² ở bài này, nên tỉ số giữa hai nhiễu có thể là bất kỳ số nào. Lỗi nằm ở tiêu chí kiểm tra, không nằm ở công thức đạo hàm.

\- Phát hiện ở bước nào của flow: Bước 6 (kiểm chứng).

\- Prompt sửa lỗi: không có prompt riêng; AI sửa trong cùng phiên theo mẫu T3. Hàm `relative_error` có thêm tham số `floor`, mẫu số đổi thành max(‖a‖, ‖b‖, floor). Khi kiểm tra gradient tại điểm có thể là điểm dừng, test truyền floor = |f(x)| để so với thang đo của hàm mục tiêu.

\- Kết quả cuối: sai số tại w* còn 2,6·10⁻¹⁰, tại nghiệm logistic còn 6,6·10⁻¹². Test hồi quy `test_relative_error_floor_at_stationary_point` kiểm tra cả hai chiều: không có sàn thì sai số lớn hơn 0,5, có sàn thì nhỏ hơn 10⁻⁸.

\- Bài học: tiêu chí sai số tương đối của đề chỉ dùng được khi gradient khác 0 rõ rệt. Test tự sinh cần được đọc lại xem nó có còn ý nghĩa ở mọi điểm thử hay không (rủi ro R5).

\- Người duyệt: **☑** Nguyễn Tấn Phát

## Ch3-03. Trùng tên file test giữa hai chương

\- Mục tiêu: chạy toàn bộ kho bằng một lệnh `python -m pytest -q chapters`.

\- Mẫu prompt dùng: T3 (gỡ lỗi).

\- Kết quả AI: chưa tốt. File quét tĩnh của Chương 3 được AI đặt tên `test_no_forbidden_calls.py`, trùng tên với file của Chương 1. Chạy riêng từng chương thì qua, nhưng chạy cả kho thì pytest báo `import file mismatch` và dừng trước khi chạy test nào.

\- Nguyên nhân lỗi: các thư mục `tests/` không có `__init__.py`, nên pytest nạp hai file cùng tên thành cùng một module.

\- Phát hiện ở bước nào của flow: Bước 6, khi chạy lệnh kiểm thử chung ghi trong README.

\- Cách sửa: đổi tên thành `test_no_forbidden_calls_ch3_ch4.py`. Sau khi sửa, toàn kho qua 217/217 test.

\- Bài học: phải chạy đúng lệnh kiểm thử một lệnh của cả kho (cổng G3), không chỉ chạy riêng thư mục của chương mình.

\- Người duyệt: **☑** Nguyễn Tấn Phát
