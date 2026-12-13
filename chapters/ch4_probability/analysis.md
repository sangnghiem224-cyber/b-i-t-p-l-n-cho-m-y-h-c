# Chương 4. Phân tích

## 1. Kết quả

VD2: P(phế phẩm) = 4,1/13 ≈ 0,3154 và P(xưởng | phế phẩm) = (0,390; 0,366; 0,244), nên phân xưởng 1 có khả năng cao nhất; mô phỏng 10⁶ lần cho (0,390; 0,367; 0,243). VD3: k* = ⌊(n + 1)p⌋ = 2 trùng với điểm cực đại của B(10; 0,2), điểm có khả năng nhất là 4.

| Dự án | EX | DX | σ | ModX | MedX | P(lỗ) | P(lãi ≥ 20) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (VD5) | 13,25 | 135,69 | 11,65 | 20 | 20 | 0,10 | 0,55 |
| B (nhóm đặt) | 13,25 | 25,69 | 5,07 | 10 và 15 | 15 | 0 | 0,25 |

Cùng kỳ vọng nhưng B có độ lệch chuẩn chưa bằng một nửa A và không có khả năng lỗ, nên nếu đo rủi ro bằng phương sai thì chọn B.

Vd16: EX = 9%, σ_X = 9,434%, EY = 8%, σ_Y = 1,265%, cov = −8, ρ = −0,670, E(Y | X = x) = 10; 9; 7,5; 7,33. Kỳ vọng s + 8 lớn nhất khi s = 1; phương sai 106,6s² − 19,2s + 1,6 nhỏ nhất tại s* = 48/533 ≈ 0,0901, chỉ còn 0,735, nhỏ hơn cả DY nhờ tương quan âm. Bài giảng ghi se(Y) = 24,3311, nhưng chính số liệu của bài cho √(65,6 − 64) = 1,2649.

Bài xét nghiệm: P(bệnh | dương tính) chỉ 0,162 dù độ nhạy 95%, vì dương tính giả của nhóm không bệnh (0,098) gấp năm lần dương tính thật (0,019); sau hai lần dương tính độc lập tăng lên 0,648. RMSE mô phỏng (200 lần lặp) ở N = 10², 10³, 10⁴, 10⁵ là 0,110; 0,034; 0,012; 0,0036, sát độ lệch chuẩn lý thuyết và giảm √10 lần mỗi khi N tăng mười lần.

Bài Naive Bayes: với x = (0, 0, 2), không làm trơn cho P(đạt | x) = 1 chỉ vì một ô đếm bằng 0; làm trơn Laplace cho P(không đạt | x) = 0,589. Độ chính xác kiểm định chéo bỏ-một là 12/14 ≈ 85,7%.

## 2. Kiểm chứng

Các hàm khối lượng, mật độ, phân phối tích lũy tự cài khớp `scipy.stats` với sai số tương đối dưới 10⁻⁹, kể cả B(1500; 0,4) và Poisson(250). Mẫu U(−1, 3) và Exp(1,5) sinh bằng biến đổi ngược qua kiểm định Kolmogorov-Smirnov. Với X ~ Exp(1), cận Markov và Chebyshev luôn đúng nhưng lớn hơn xác suất thực từ 3 đến 14 lần. 20.000 giá trị X̄₃₀ có trung bình gần 1, phương sai gần 1/30, histogram hơi lệch phải so với N(1, 1/30). Từ 50.000 mẫu N(μ, Λ) sinh bằng Cholesky của Chương 2, Chương 6 ước lượng lại μ̂ = (1,009; −1,994), từng phần tử của Λ̂ lệch không quá 0,012. Hình: `outputs/ch4/distributions.png`, `outputs/ch4/monte_carlo.png`.

## 3. Câu hỏi phản biện

Câu 1. Trong phiên này AI không nhầm P(A | B) với P(B | A), vì đặc tả ghi rõ priors là P(A_j), likelihoods là P(A | A_j) và test so với lời giải tay của VD2. Bài xét nghiệm cho thấy hậu quả nếu nhầm: P(dương | bệnh) = 0,95 nhưng P(bệnh | dương) chỉ 0,16.

Câu 2. Hiệp phương sai bằng 0 không suy ra độc lập. Với X đều trên {−1, 0, 1} và Y = X², cov(X, Y) = E(X³) − EX·E(X²) = 0 nhưng P(X = 0, Y = 0) = 1/3 ≠ 1/9. Riêng với vector chuẩn nhiều chiều thì không tương quan tương đương độc lập.

Câu 3. Với phân phối thường gặp, cận Chebyshev khá lỏng (phân phối chuẩn: P(|X − μ| ≥ 2σ) ≈ 0,046 so với cận 0,25). Nhưng nếu chỉ biết phương sai thì không thể làm tốt hơn: X nhận −2, 0, 2 với xác suất 1/8, 3/4, 1/8 có DX = 1 và P(|X| ≥ 2) = 1/4, đúng bằng cận.

## 4. Phản tư

AI sai một lần ở mã và hai lần ở cách kiểm chứng (`prompts.md`): hàm `_xlogy` áp quy ước 0·log 0 = 0 cho mọi x nên B(n; 0) và B(n; 1) sai hoàn toàn, chỉ lộ ra ở ca biên khi đối chiếu `scipy.stats`; một test Naive Bayes chọn sai đầu vào; đồ thị Monte Carlo ban đầu chỉ chạy một lần cho mỗi N nên không thấy bậc 1/√N. Bài học: quy ước số học phải ghi đủ điều kiện áp dụng, và kết luận về tốc độ hội tụ phải dựa trên nhiều lần lặp.

## 5. Definition of Done

| Nhóm | Trạng thái | Bằng chứng |
|---|---|---|
| 1. Đặc tả, oracle | Đạt | `spec.md` mục 1 đến 5 |
| 2. Sinh mã, quy tắc | Đạt | `prompts.md`, quét tĩnh `ch3_matrix_calculus/tests/test_no_forbidden_calls_ch3_ch4.py` |
| 3. Hiểu mã (G2) | Đã duyệt, chờ viết lại `selfstudy.md` | ô "Người duyệt" trong `prompts.md` (Nguyễn Tấn Phát) |
| 4. Kiểm chứng | Đạt | `tests/test_probability.py`, đối chiếu `scipy.stats`, `math`, Chương 6 |
| 5. Gỡ lỗi | Đạt | Ch4-02 đến Ch4-04, test ca biên p = 0 và p = 1 |
| 6. Tài liệu | Đạt | `demo.py`, README, `selfstudy.md`, mục 3 và 4 ở trên |
