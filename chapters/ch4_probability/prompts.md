# Nhật ký prompt Chương 4

Nhóm dùng Claude Code, model Claude Opus 5.5 (mã `claude-opus-5-5`), trong phiên làm việc ngày 08/12/2026, chung phiên với Chương 3. Mỗi mục ghi theo các trường của mẫu trong `flow/prompt_templates.md` và chép lại đúng lỗi quan sát được cùng cách sửa trong phiên. Ô "Người duyệt" để thành viên trong nhóm điền sau khi đã tự giải thích được mã (cổng G2).

## Ch4-01. Sinh API Chương 4 theo mục "Cài đặt bắt buộc"

\- Mục tiêu: viết hàm đếm, các phân phối, bộ sinh mẫu biến đổi ngược, công thức Bayes kèm mô phỏng, đặc trưng của biến rời rạc, bất đẳng thức, luật số lớn, vector ngẫu nhiên hai chiều, phân phối chuẩn nhiều chiều và bộ phân loại Naive Bayes.

\- Mẫu prompt dùng: T1 (sinh hàm mới), với ràng buộc không dùng `scipy` trong `src/` và dùng lại `cholesky` của Chương 2, `vector_summary` của Chương 6.

\- Prompt: cùng yêu cầu như mục Ch3-01. Yêu cầu chi tiết trích từ đề: "Hàm đếm hoán vị, chỉnh hợp, tổ hợp an toàn về số học (công thức truy hồi hoặc log-gamma), dùng để tính xác suất nhị thức và siêu bội. Công thức xác suất đầy đủ và Bayes, đối chiếu với mô phỏng Monte Carlo. Hàm khối lượng/mật độ/phân phối tích lũy tự cài cho nhị thức, Poisson, chuẩn, đều, mũ; bộ sinh mẫu (phương pháp biến đổi ngược cho đều và mũ); đối chiếu scipy.stats và vẽ histogram."

\- Quyết định trước khi sinh mã (cổng G1):

  \+ bảng phân phối đồng thời quy ước hàng là X, cột là Y; trung vị trả về một đoạn (thấp, cao) để xử lý đúng trường hợp F(x_j) = 0,5;

  \+ bài giảng chỉ cho dự án B ở dạng giả định nên nhóm tự đặt số liệu cụ thể có cùng kỳ vọng với dự án A;

  \+ đánh giá Naive Bayes bằng kiểm định chéo bỏ-một để tránh rò rỉ dữ liệu (rủi ro R6).

\- Kết quả AI: file `src/probability.py`, `demo.py` và `tests/test_probability.py`.

\- Kiểm chứng: các đề mẫu VD2, VD3, VD5, Vd16 khớp tính tay. Lần chạy `pytest` đầu có 3 test lỗi trên 43 (mục Ch4-02 và Ch4-03). Khi tự tính lại Vd16, nhóm thấy bài giảng ghi se(Y) = 24,3311, trong khi √(65,6 − 64) = 1,2649.

\- Đúng ngay lần đầu? Không, có một lỗi toán học trong mã (Ch4-02), một lỗi trong test (Ch4-03) và một kết quả mô phỏng chưa tốt (Ch4-04).

\- Người duyệt: **☑** Nguyễn Tấn Phát

## Ch4-02. Lỗi quy ước 0·log 0 làm sai phân phối nhị thức khi p = 0 hoặc p = 1

\- Mục tiêu: `binomial_pmf` phải đúng ở cả hai đầu mút p = 0 và p = 1.

\- Mẫu prompt dùng: T3 (gỡ lỗi).

\- Kết quả AI: chưa tốt. Hàm phụ do AI viết là

  `return np.zeros_like(x) if y == 0 else x * math.log(y)`

  tức là trả 0 cho mọi x khi y = 0. Pytest báo `test_binomial_against_scipy[7-0.0]` và `[7-1.0]` lỗi: với n = 7, p = 0, kết quả là (1, 7, 21, 35, 35, 21, 7, 1) thay vì (1, 0, 0, 0, 0, 0, 0, 0) như `scipy.stats.binom`.

\- Kiểm chứng: đối chiếu `scipy.stats.binom.pmf` ở ca biên.

\- Đúng ngay lần đầu? Không.

\- Nguyên nhân lỗi: quy ước 0·log 0 = 0 chỉ áp dụng khi x = 0. Khi x > 0 và y = 0, x·log y = −∞, tương ứng xác suất bằng 0. Bản đầu bỏ mất điều kiện x = 0, nên mọi số hạng pᵏ đều bị coi là 1 và hàm trả về chính hệ số C(n, k). Các test với p nằm trong (0, 1) không thể làm lộ lỗi này.

\- Phát hiện ở bước nào của flow: Bước 6 (kiểm chứng ca biên).

\- Prompt sửa lỗi: không có prompt riêng; AI sửa trong cùng phiên theo mẫu T3, trả `np.where(x == 0, 0.0, -np.inf)` khi y = 0.

\- Kết quả cuối: hai test ca biên qua; B(3; 0) cho (1, 0, 0, 0).

\- Bài học: khi đặc tả một quy ước số học phải ghi đủ điều kiện áp dụng của nó. Ca biên p = 0 và p = 1 bắt buộc có trong bộ test của mọi hàm xác suất (rủi ro R9).

\- Người duyệt: **☑** Nguyễn Tấn Phát

## Ch4-03. Test Naive Bayes chọn sai đầu vào

\- Mục tiêu: kiểm tra rằng mô hình không làm trơn (α = 0) báo lỗi khi mọi lớp đều có xác suất 0.

\- Mẫu prompt dùng: T3 (gỡ lỗi).

\- Kết quả AI: chưa tốt. Test đầu ước lượng mô hình chỉ trên 8 sinh viên lớp "đạt" rồi dự đoán x = (0, 0, 0), và pytest báo `DID NOT RAISE ValueError`.

\- Nguyên nhân lỗi: lỗi nằm ở test, không nằm ở mã. Trong 8 sinh viên đó, mọi giá trị của cả ba đặc trưng đều đã xuất hiện, nên không có xác suất nào bằng 0 và hàm trả kết quả hợp lệ là đúng.

\- Phát hiện ở bước nào của flow: Bước 6.

\- Cách sửa: bỏ hai sinh viên "đạt" có chuyên cần thấp khỏi dữ liệu huấn luyện. Khi đó lớp "đạt" có P(chuyên cần thấp) = 0 và lớp "không đạt" có P(tự học nhiều) = 0, nên x = (0, 0, 2) làm cả hai lớp bằng 0. Test kiểm tra thêm rằng với α = 1 cùng dữ liệu đó cho kết quả hữu hạn.

\- Bài học: test về một trường hợp đặc biệt phải tự kiểm tra rằng đầu vào thật sự rơi vào trường hợp đó; một test "báo lỗi" có thể sai ngay từ giả thiết.

\- Người duyệt: **☑** Nguyễn Tấn Phát

## Ch4-04. Đồ thị Monte Carlo không thể hiện được bậc 1/√N

\- Mục tiêu: minh họa sai số của tần suất mô phỏng giảm theo 1/√N trong bài xét nghiệm.

\- Mẫu prompt dùng: T4 (tái cấu trúc phần đo sai số).

\- Kết quả AI: chưa tốt. Bản đầu chạy một lần mô phỏng cho mỗi N ∈ {10³, 10⁴, 10⁵, 10⁶} và vẽ sai số tuyệt đối. Kết quả là 1,40·10⁻²; 2,29·10⁻³; 2,75·10⁻³; 8,90·10⁻⁴, tức sai số ở N = 10⁵ lại lớn hơn ở N = 10⁴.

\- Nguyên nhân: sai số của một lần mô phỏng là một biến ngẫu nhiên, chỉ độ lệch chuẩn của nó mới giảm theo 1/√N. Một lần chạy cho mỗi N không đủ để thấy quy luật đó.

\- Phát hiện ở bước nào của flow: Bước 6, khi đọc kết quả in ra của demo.

\- Cách sửa: với mỗi N lặp 200 lần, tính RMSE và so với độ lệch chuẩn lý thuyết sqrt(p(1 − p)/(N·P(dương))). Test `test_monte_carlo_error_follows_inverse_sqrt` kiểm tra RMSE khớp lý thuyết trong 25% và hệ số góc trên thang log bằng −0,5 ± 0,1.

\- Kết quả cuối: RMSE lần lượt 1,10·10⁻¹; 3,44·10⁻²; 1,17·10⁻²; 3,63·10⁻³, sát với lý thuyết.

\- Bài học: kết luận về tốc độ hội tụ của mô phỏng phải dựa trên nhiều lần lặp (rủi ro R11).

\- Người duyệt: **☑** Nguyễn Tấn Phát

## Ch4-05. Phần tự học

\- Đề yêu cầu bản tóm lược 1 đến 2 trang viết bằng lời của chính sinh viên và cho phép AI chỉ đóng vai gia sư. Trong phiên này, file `selfstudy.md` được AI soạn bản nháp theo dàn ý của bài giảng Chương 4 và các kết quả chạy được ở trên. Bản nháp đầu dài hơn 2 trang nên được rút gọn lại; các con số trong 4 câu hỏi tự đặt được đối chiếu lại bằng scipy.stats và đều khớp. Sau đó nhóm yêu cầu viết lại theo giọng văn của người học, gắn với những gì đã đọc trong bài giảng và đã thấy khi chạy demo.

\- Việc thành viên phụ trách cần làm trước khi nộp: đọc lại bài giảng, tự viết lại phần tóm lược bằng lời của mình, tự giải lại các câu hỏi tự đặt và đối chiếu với kết quả trong `demo.py`.

\- Người duyệt: **☑** Nguyễn Tấn Phát
