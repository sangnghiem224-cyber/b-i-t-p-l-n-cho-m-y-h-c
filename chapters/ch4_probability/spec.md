# Chương 4. Đặc tả

Mã nguồn của chương nằm trong `src/probability.py`, phần chạy minh họa nằm trong `demo.py`. Bản tóm lược tự học và các câu hỏi tự đặt nằm trong `selfstudy.md`.

## 1. Quy ước chung

\- Thư viện: phần tự cài chỉ dùng NumPy và module `math` (`lgamma`, `erf`, `log`). Mã không nhập `scipy` hay `sympy`; `scipy.stats`, `math.comb` và `np.cov` chỉ xuất hiện trong `tests/` để làm đáp án đối chiếu. Test `ch3_matrix_calculus/tests/test_no_forbidden_calls_ch3_ch4.py` quét tự động thư mục `src/` của chương này.

\- Phép nhân ma trận dùng `@` theo ngoại lệ có điều kiện ở mục 3 của RULES.md. Sinh mẫu chuẩn nhiều chiều dùng `cholesky` của Chương 2; ước lượng lại μ, Λ dùng `vector_summary` của Chương 6.

\- Nguồn ngẫu nhiên cơ sở là `np.random.Generator` có seed cố định: `rng.random()` cho U(0, 1) và `rng.standard_normal()` cho N(0, 1). Các phân phối đều và mũ được sinh bằng phương pháp biến đổi ngược tự cài.

\- Bảng phân phối được truyền vào dưới dạng hai vector cùng độ dài: các giá trị x_j (phải khác nhau) và các xác suất p_j (không âm, tổng bằng 1 với dung sai 10⁻⁹). Bảng phân phối đồng thời của (X, Y) là ma trận p_ij với hàng ứng với x_i, cột ứng với y_j.

\- Đầu vào không hợp lệ (xác suất âm hoặc tổng khác 1, tham số ngoài miền, k > n, P(A) = 0 trong công thức Bayes, ma trận hiệp phương sai không xác định dương) làm hàm báo `ValueError`.

## 2. Các nhóm hàm

| Nhóm hàm | Đầu vào và đầu ra | Đáp án đối chiếu và trường hợp biên |
|---|---|---|
| Đếm | `permutations(n)`, `arrangements(n, k)`, `combinations(n, k)` trả số nguyên Python chính xác; `combinations` dùng truy hồi C(n, i) = C(n, i − 1)·(n − i + 1)/i. `log_combinations` dùng log-gamma cho n lớn. | `math.factorial`, `math.perm`, `math.comb` với n ≤ 24 và C(1000, 500) (300 chữ số). Thử k > n, n âm, n không nguyên. |
| Phân phối rời rạc | `binomial_pmf`, `binomial_cdf`, `hypergeom_pmf`, `poisson_pmf`, `poisson_cdf`, tính qua log rồi lấy mũ. `most_probable_binomial` theo mệnh đề về số thành công có khả năng nhất. | `scipy.stats.binom`, `hypergeom`, `poisson`, kể cả n = 1500, λ = 250, p = 0 và p = 1. Tổng xác suất bằng 1. |
| Phân phối liên tục | `normal_pdf`, `normal_cdf` (qua `math.erf`), `uniform_pdf`, `uniform_cdf`, `exponential_pdf`, `exponential_cdf` (qua `expm1`). | `scipy.stats.norm`, `uniform`, `expon` trên lưới điểm. F(10⁻²⁰) của Exp(1) phải bằng 10⁻²⁰ chứ không bị làm tròn về 0. |
| Sinh mẫu | `sample_uniform`: X = a + (b − a)U. `sample_exponential`: X = −log(1 − U)/λ. | Kiểm định Kolmogorov-Smirnov của `scipy.stats.kstest` với 20.000 mẫu, p-value > 0,01. Histogram so với mật độ. |
| Bayes | `total_probability(priors, likelihoods)` theo công thức (7), `bayes_posterior` theo (8), `simulate_bayes` mô phỏng hai bước. | Tính tay VD2 của bài giảng. Tần suất mô phỏng nằm trong 4 độ lệch chuẩn của xác suất đúng; RMSE giảm theo 1/√N. |
| Đặc trưng rời rạc | `discrete_summary(values, probs)` trả EX, DX (tính hai lượt), σ, ModX và MedX dưới dạng đoạn (thấp, cao) theo định nghĩa F(q − 0) ≤ 0,5 ≤ F(q). `probability_where` tính P(X ∈ B). | `np.average` có trọng số. Trường hợp F(x_j) = 0,5 đúng bằng (trung vị là cả một đoạn) và dữ liệu cỡ 10⁹ (công thức EX² − (EX)² sẽ mất chữ số). |
| Bất đẳng thức, luật số lớn | `markov_bound`, `chebyshev_bound`, `running_mean`, `sample_means`. | So với xác suất thực nghiệm của Exp(1). Phân phối ba điểm làm cận Chebyshev xảy ra dấu bằng. Trung bình của 20.000 giá trị X̄₃₀ có phương sai gần 1/30. |
| Vector ngẫu nhiên | `joint_summary(x, y, P)` trả phân phối biên, EX, EY, DX, DY, cov, ρ, E(Y \| X = x_i). `mixture_variance(s)` và `min_variance_share` cho s* = (DY − cov)/(DX + DY − 2cov), chiếu vào [0, 1]. | Tính tay Vd16 của bài giảng, s* = 48/533. Tìm lưới trên [0, 1] với bước 10⁻⁵. Bảng có tổng khác 1 phải báo lỗi. |
| Chuẩn nhiều chiều | `sample_multivariate_normal(μ, Λ, size, rng)` trả X = μ + L·Z với Λ = L·Lᵀ. | Ước lượng lại μ, Λ từ 100.000 mẫu bằng Chương 6, sai lệch dưới 0,03. Λ không xác định dương phải báo lỗi. |
| Naive Bayes | `fit_naive_bayes(X, y, K, α)` với X chứa mã nguyên 0..K_j − 1, `naive_bayes_posterior` (log-sum-exp), `leave_one_out_accuracy`. | Bảng xác suất so với cách đếm bằng `collections.Counter`; xác suất hậu nghiệm so với tính tay bằng phân số. α = 0 làm mọi lớp có xác suất 0 thì báo lỗi. |

## 3. Đề mẫu từ bài giảng

VD2 (ba phân xưởng): sản lượng theo tỉ lệ 4 : 5 : 4, tỉ lệ sản phẩm loại 1 là 0,6; 0,7; 0,75. Biến cố A là "sản phẩm không đạt loại 1". Ta có P(A) = (4·0,4 + 5·0,3 + 4·0,25)/13 = 4,1/13 ≈ 0,3154 và P(xưởng | A) = (1,6; 1,5; 1,0)/4,1 = (0,390; 0,366; 0,244), nên sản phẩm phế phẩm có nhiều khả năng nhất thuộc phân xưởng 1.

VD3 (bài trắc nghiệm): 10 câu, mỗi câu chọn ngẫu nhiên 1 trong 5 phương án nên số câu đúng X ~ B(10; 0,2). Vì (n + 1)p = 2,2 không nguyên nên k* = 2 và điểm có khả năng nhất là 10·2 − 2·8 = 4 điểm.

VD5 (dự án đầu tư): mức lãi X (triệu đồng) của dự án A nhận các giá trị −15, −10, 0, 10, 20, 30 với xác suất 0,05; 0,05; 0,1; 0,25; 0,45; 0,1. Bài giảng chỉ nêu dự án B ở dạng giả định, nên nhóm bổ sung một dự án B cụ thể có cùng kỳ vọng: Y nhận 5, 10, 15, 20 với xác suất 0,15; 0,3; 0,3; 0,25. Hai dự án được so sánh qua EX, σ, xác suất lỗ và xác suất lãi ít nhất 20 triệu.

Vd16 (cổ phiếu và trái phiếu): bảng phân phối đồng thời của lãi suất cổ phiếu X ∈ {−10, 0, 10, 20} và trái phiếu Y ∈ {6, 8, 10} lấy đúng như bài giảng. Chương trình tính kỳ vọng, độ lệch chuẩn, hiệp phương sai, hệ số tương quan, E(Y | X = x), tỉ lệ đầu tư cho kỳ vọng lớn nhất và cho phương sai nhỏ nhất.

Phần đếm còn được kiểm tra thêm bằng VD7 (P(X ≥ 4) với X ~ B(5; 0,6) bằng 0,33696) và VD8 của bài giảng (lô 10 sản phẩm gồm 7 loại A, 3 loại B, lấy 4 sản phẩm; P(tổng giá trị ≥ 370) = 140/210 = 2/3) để có ví dụ cho phân phối siêu bội.

## 4. Bài cơ bản tự đặt

Một bệnh có tỉ lệ mắc 2% trong cộng đồng. Xét nghiệm có độ nhạy P(dương | bệnh) = 0,95 và độ đặc hiệu P(âm | không bệnh) = 0,90. Một người xét nghiệm dương tính; tính xác suất người đó thực sự mắc bệnh.

Theo công thức xác suất đầy đủ, P(dương) = 0,02·0,95 + 0,98·0,10 = 0,117. Theo công thức Bayes, P(bệnh | dương) = 0,019/0,117 ≈ 0,1624. Nếu người đó làm thêm một xét nghiệm độc lập và vẫn dương tính, lấy 0,1624 làm tiên nghiệm mới thì xác suất mắc bệnh tăng lên khoảng 0,6481.

Đối chiếu bằng mô phỏng: với N = 10², 10³, 10⁴, 10⁵ lần thử, mỗi N lặp 200 lần, đo RMSE của tần suất mô phỏng và so với độ lệch chuẩn lý thuyết sqrt(p(1 − p)/(N·P(dương))), tức tỉ lệ với 1/√N.

## 5. Bài ứng dụng ML tự đặt

Bộ phân loại Naive Bayes cho dữ liệu categorical, có làm trơn Laplace. Dữ liệu gồm 14 sinh viên với ba đặc trưng: chuyên cần (0 thấp, 1 cao), làm bài tập (0 không, 1 có), giờ tự học mỗi tuần (0 ít, 1 vừa, 2 nhiều). Nhãn là đạt (1) hoặc không đạt (0); bảng dữ liệu nằm trong hàm `student_data` của `demo.py`.

Mô hình ước lượng P(y = c) = n_c/n và P(x_j = v | y = c) = (n_{c,j,v} + α)/(n_c + α·K_j). Sinh viên cần dự đoán có chuyên cần thấp, không làm bài tập và tự học nhiều, x = (0, 0, 2). Trong lớp "không đạt" chưa có sinh viên nào tự học nhiều, nên:

\- với α = 0 (MLE thuần), P(x | không đạt) = 0 và mô hình khẳng định chắc chắn "đạt" với xác suất 1;

\- với α = 1, điểm của lớp "không đạt" là 6/14 · 6/8 · 6/8 · 1/9, của lớp "đạt" là 8/14 · 3/10 · 3/10 · 4/11; chuẩn hóa được P(không đạt | x) ≈ 0,589.

Mô hình được đánh giá bằng độ chính xác kiểm định chéo bỏ-một: mỗi lần ước lượng trên 13 mẫu còn lại rồi dự đoán mẫu bị bỏ ra, để mẫu kiểm tra không tham gia vào ước lượng (rủi ro R6).

## 6. Liên hệ với các chương khác

\- Chương 2: `cholesky` dùng để sinh mẫu N(μ, Λ), đúng như mục 7 trong đặc tả Chương 2 đã ghi.

\- Chương 6: `vector_summary` dùng để ước lượng lại μ, Λ từ mẫu. Các ước lượng P(y = c) = n_c/n và P(x_j = v | y = c) = n_{c,j,v}/n_c khi α = 0 chính là MLE của phân phối categorical (λ̂ᵢ = Xᵢ/n) trong Chương 6; làm trơn Laplace với α = 1 tương ứng với MAP khi dùng tiên nghiệm Dirichlet có mọi tham số bằng 2, cùng ý tưởng với mô hình Beta-Bernoulli của Chương 6.
