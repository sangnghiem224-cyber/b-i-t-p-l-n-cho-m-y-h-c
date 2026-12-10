# Chương 4. Bản tóm lược tự học: Tổ hợp và xác suất

## 1. Tóm lược

### 1.1. Đếm và xác suất cổ điển

Qua những gì em đọc trong bài giảng thì muốn tính xác suất theo kiểu cổ điển phải đếm được trước, lấy số kết cục thuận lợi chia cho số kết cục đồng khả năng. Hoán vị n! là số cách xếp n phần tử, chỉnh hợp A(n, k) là chọn k phần tử mà có để ý thứ tự, còn tổ hợp C(n, k) thì không quan tâm thứ tự nên bằng A(n, k) chia k!. Em nhận ra cái khó nhất ở phần này không phải công thức mà là xác định đề có quan tâm thứ tự hay không. Ngoài ra khi kết cục nằm trong một miền liên tục thì dùng xác suất hình học, còn khi không có đối xứng gì để dựa vào thì xác suất được hiểu là tần suất khi làm thử thật nhiều lần.

### 1.2. Xác suất có điều kiện và Bayes

Xác suất có điều kiện P(A | B) bằng P(AB) chia P(B), từ đó suy ra công thức nhân. Nếu có một hệ đầy đủ các nhóm A₁ đến A_k thì xác suất của A tính bằng cách đi qua từng nhóm rồi cộng lại, đó là công thức xác suất đầy đủ. Bayes thì đi ngược lại, biết A đã xảy ra rồi hỏi nó đến từ nhóm nào. Điều em thấy bất ngờ nhất là P(A | B) với P(B | A) có thể khác nhau rất xa khi tỉ lệ nền nhỏ, như bài xét nghiệm nhóm em tự đặt có độ nhạy 95% mà người dương tính chỉ khoảng 16% là thật sự mắc bệnh. Lược đồ Bernoulli là làm n phép thử độc lập cùng xác suất p, số lần thành công có phân phối nhị thức và giá trị có khả năng nhất là phần nguyên của (n + 1)p.

### 1.3. Biến ngẫu nhiên và các đặc trưng

Biến ngẫu nhiên gán cho mỗi kết cục một con số, và hàm phân phối F(x) = P(X ≤ x) cho biết đầy đủ về nó. Biến rời rạc thì cho bằng bảng, biến liên tục thì cho bằng hàm mật độ. Kỳ vọng là trung bình có trọng số, còn phương sai đo độ phân tán quanh kỳ vọng. Em nghĩ ý hay nhất của phần này là phương sai được dùng làm thước đo rủi ro, hai dự án cùng lãi bình quân thì dự án nào phương sai nhỏ hơn sẽ an toàn hơn. Trung vị chia đôi khối xác suất còn mốt là giá trị hay xảy ra nhất. Lúc lập trình em còn nhận ra nên tính phương sai theo hai lượt vì công thức EX² trừ (EX)² dễ bị mất chữ số khi giá trị lớn.

### 1.4. Các phân phối quan trọng

Nhị thức dùng khi lấy có hoàn lại, còn lấy không hoàn lại từ một tập nhỏ thì phải dùng siêu bội. Categorical là Bernoulli mở rộng cho nhiều kết cục, gặp rất nhiều trong bài toán phân loại. Poisson có kỳ vọng bằng phương sai bằng λ, dùng cho sự kiện hiếm và xấp xỉ tốt nhị thức khi n lớn p nhỏ. Phân phối đều cho mọi điểm trên đoạn khả năng như nhau, phân phối mũ mô tả thời gian chờ và có tính không nhớ. Phân phối chuẩn xuất hiện ở khắp nơi nhờ định lý giới hạn trung tâm. Theo em hiểu thì χ² và Student sẽ dùng lại ở Chương 6 khi làm khoảng tin cậy, còn Beta và Dirichlet là tiên nghiệm liên hợp cho Bernoulli và categorical.

### 1.5. Luật số lớn và các bất đẳng thức

Luật số lớn nói trung bình mẫu sẽ tiến về kỳ vọng khi n tăng, đây chính là lý do phương pháp Monte Carlo dùng được. Định lý giới hạn trung tâm còn cho biết trung bình mẫu gần như có phân phối chuẩn với phương sai σ² chia n, nên sai số Monte Carlo giảm theo 1/√N, và em thấy đúng như vậy khi chạy mô phỏng trong demo. Markov và Chebyshev cho cận mà không cần biết dạng phân phối nhưng thường khá lỏng. Chernoff dùng hàm sinh mômen nên giảm theo hàm mũ và chặt hơn nhiều khi cộng các biến độc lập. Bất đẳng thức Jensen với hàm lồi thì em gặp lại khá nhiều trong các chứng minh ở ML.

### 1.6. Vector ngẫu nhiên

Từ bảng phân phối đồng thời của (X, Y) em cộng theo hàng và theo cột để ra phân phối biên, chia một hàng cho tổng của hàng đó để ra phân phối có điều kiện. Hiệp phương sai và hệ số tương quan đo quan hệ tuyến tính giữa hai biến, nhưng tương quan bằng 0 chưa chắc là độc lập. Ở bài đầu tư cổ phiếu và trái phiếu em nhận ra khi hiệp phương sai âm thì có thể chia vốn sao cho rủi ro thấp hơn cả từng loại riêng lẻ. Phân phối chuẩn nhiều chiều được xác định bởi vector kỳ vọng μ và ma trận hiệp phương sai Λ, và nếu tách Λ = L·Lᵀ bằng Cholesky ở Chương 2 thì lấy μ + L·Z với Z chuẩn tắc là sinh được mẫu đúng phân phối này.

## 2. Câu hỏi tự đặt và trả lời

### Câu 1

Lô 10 sản phẩm có 7 loại A và 3 loại B, lấy ra 4 sản phẩm giống VD8 trong bài giảng. Nếu em tính nhầm bằng nhị thức B(4; 0,7) thay cho siêu bội thì xác suất có ít nhất 3 sản phẩm loại A sai bao nhiêu?

Trả lời. Vì lấy không hoàn lại từ lô nhỏ nên đúng phải dùng siêu bội, P = [C(7, 4) + C(7, 3)·C(3, 1)]/C(10, 4) = (35 + 105)/210 = 2/3 ≈ 0,667. Nếu dùng nhị thức thì ra 4·0,7³·0,3 + 0,7⁴ ≈ 0,652, lệch khoảng 0,015. Em hiểu là mỗi lần lấy ra một sản phẩm loại A thì tỉ lệ loại A còn lại giảm xuống nên hai cách khác nhau. Chỉ nên thay siêu bội bằng nhị thức khi số lấy ra không quá 5% cả lô, ở đây là 40% nên không thay được.

### Câu 2

Một hệ thống nhận 1.000 yêu cầu mỗi ngày, mỗi yêu cầu bị lỗi độc lập với xác suất 0,002. Tính xác suất trong ngày không có yêu cầu nào lỗi bằng nhị thức và bằng xấp xỉ Poisson.

Trả lời. Theo nhị thức thì P(X = 0) = 0,998¹⁰⁰⁰ ≈ 0,13506. Lấy λ = np = 2 thì Poisson cho e⁻² ≈ 0,13534, chỉ lệch khoảng 3·10⁻⁴. Em thử thêm P(X = 1) thì cả hai cách đều ra khoảng 0,2707. Em nghĩ xấp xỉ tốt vì n lớn mà p nhỏ, và Poisson chỉ cần một tham số nên tính nhanh hơn nhiều.

### Câu 3

Tung 100 lần một đồng xu cân đối. So sánh xác suất thực P(X ≥ 70) với cận Chebyshev và cận Chernoff dạng Hoeffding P(X − np ≥ nt) ≤ e^(−2nt²).

Trả lời. X có phân phối B(100; 0,5) nên EX = 50 và DX = 25, tính trực tiếp được P(X ≥ 70) ≈ 3,9·10⁻⁵. Chebyshev chỉ cho P(|X − 50| ≥ 20) ≤ 25/400 = 0,0625. Chernoff với t = 0,2 cho e⁻⁸ ≈ 3,4·10⁻⁴. Em nhận ra Chernoff vẫn lớn hơn giá trị thật khoảng 9 lần nhưng chặt hơn Chebyshev gần 200 lần, vì Chernoff dùng được tính độc lập của các lần tung còn Chebyshev chỉ biết mỗi phương sai.

### Câu 4

Dùng bất đẳng thức Jensen chứng minh DX ≥ 0, và giải thích vì sao trong ML người ta hay tối ưu log-hợp lý thay cho hợp lý.

Trả lời. Hàm x² lồi nên theo Jensen có E(X²) ≥ (EX)², tức là DX ≥ 0, dấu bằng khi X là hằng số. Còn về log-hợp lý thì hàm log tăng nên cực đại của hợp lý và của log-hợp lý là một, nhưng log biến tích của n mật độ thành tổng nên không bị tràn số khi n lớn và lấy đạo hàm cũng dễ hơn. Theo em đọc thêm thì log là hàm lõm nên Jensen cho E log Y ≤ log EY, và đây là cơ sở để xây dựng cận dưới của log-hợp lý trong thuật toán EM.
