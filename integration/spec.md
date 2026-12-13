# Phần C1 - Đặc tả mini-pipeline

## Mục tiêu

Nối các hàm đã làm ở sáu chương thành một luồng học máy nhỏ, đúng gợi ý của đề: chuẩn hóa dữ liệu, PCA, hồi quy logistic bằng gradient descent, ước lượng tham số bằng MLE/MAP và đánh giá bằng khoảng tin cậy.

## Dữ liệu

Hai lớp chuẩn 4 chiều cùng ma trận hiệp phương sai Σ, tâm μ₀ = (0, 0, 0, 0) và μ₁ = (1,2; 2; 0; 30). Độ lệch chuẩn các đặc trưng là 1; 2; 0,5; 40 nên bắt buộc phải chuẩn hóa. Mỗi lớp 150 điểm, sinh bằng `sample_multivariate_normal` (Chương 4, dùng Cholesky của Chương 2), seed 2026. Chia 70% huấn luyện, 30% kiểm tra.

Vì biết phân phối thật nên có oracle lý thuyết: độ chính xác tốt nhất có thể (Bayes) là Φ(Δ/2), với Δ là khoảng cách Mahalanobis giữa hai tâm.

## Các khâu và hàm dùng lại

| Khâu | Hàm | Chương |
|---|---|---|
| Sinh dữ liệu | `sample_multivariate_normal` | 4 (Cholesky của 2) |
| Chuẩn hóa | `vector_summary` (trung bình, S′), **chỉ fit trên tập huấn luyện** | 6 |
| PCA, k = 2 | `pca` (quay Jacobi) | 2 |
| Logistic | `logistic_loss`, `logistic_gradient` | 3 |
| Tối ưu | `gradient_descent`, backtracking Armijo | 5 |
| MLE / MAP | λ = 0 là MLE; λ > 0 tương ứng tiên nghiệm w ~ N(0, I/(nλ)) | 6 |
| Đánh giá | `proportion_interval` (Wilson và Wald) | 6 |

Hàm mục tiêu: L(w) = (1/n)Σ[log(1 + e^{fᵢᵀw}) - yᵢfᵢᵀw] + (λ/2)‖w‖², với fᵢ = (1, PC1, PC2).

## Oracle và kiểm thử (`integration/tests/test_pipeline.py`)

1. Dữ liệu sinh ra có đúng tương quan và phương sai yêu cầu (40.000 điểm mỗi lớp).
2. Tham số chuẩn hóa khớp `np.mean`, `np.std(ddof=1)` trên tập huấn luyện; đặc trưng hằng phải báo `ValueError`.
3. Thành phần chính và tỉ lệ phương sai khớp `np.linalg.eigh`.
4. Trọng số MLE và MAP khớp `scipy.optimize.minimize` (BFGS) trong 10⁻⁵.
5. MAP co trọng số: ‖w_MAP‖ < ‖w_MLE‖.
6. Công thức Φ(Δ/2) khớp Monte Carlo của luật Bayes thật.
7. Với tập huấn luyện lớn và k = 4, độ chính xác của pipeline tiến tới giới hạn Bayes.
8. KTC Wilson chứa cả độ chính xác trên tập kiểm tra và độ chính xác thật.

## Ca biên

Đặc trưng hằng trên tập huấn luyện (chia cho 0 khi chuẩn hóa) phải báo lỗi. Tập kiểm tra không được tham gia vào bất kỳ tham số nào (rủi ro R6).
