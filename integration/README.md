# Phần C1 – Mini-pipeline tích hợp

Pipeline nối các thành phần đã làm ở Chương 1–6 thành một luồng học máy nhỏ, từ dữ liệu thô đến đánh giá bằng khoảng tin cậy. Dữ liệu là mô phỏng 400 sinh viên (hạt giống cố định), nhãn 1 = đạt.

## Luồng xử lý và chương được dùng

| Bước | Việc làm | Hàm được tái dùng |
|---|---|---|
| 1 | Sinh dữ liệu, chia train/test **trước** mọi phép ước lượng (tránh rò rỉ, R6) | `make_data`, `train_test_split` |
| 2 | Chuẩn hóa bằng trung bình, độ lệch chuẩn của tập train | `vector_summary` (Ch6) |
| 3 | PCA, chọn k nhỏ nhất giữ ≥ 80% phương sai; chiếu tập test bằng tham số của train | `pca` (Ch2), `matmul` (Ch1) |
| 4 | Hồi quy logistic: MLE (λ = 0) và MAP (λ > 0, tiên nghiệm Gaussian) bằng Newton và gradient descent có momentum | `logistic_loss/gradient/hessian` (Ch3), `newton`, `gradient_descent` (Ch5) |
| 5 | MLE và MAP của tỉ lệ lớp 1 với tiên nghiệm Beta(2, 2) | `beta_bernoulli_map` (Ch6) |
| 6 | Đánh giá trên tập test: khoảng Wilson 95% cho độ chính xác, khoảng Student 95% cho log-loss | `proportion_interval`, `mean_interval` (Ch6) |

Quan hệ MAP và ridge: hàm mất mát của Chương 3 được chia cho n, nên λ = 1/(n·τ²) ứng với tiên nghiệm w ~ N(0, τ²I).

## Cách chạy

Chạy từ **thư mục gốc của kho** (cần `pip install -r requirements.txt`):

```bash
python -m integration.pipeline          # in kết quả
python -m pytest -q integration         # 13 test của pipeline
python -m pytest -q                     # toàn kho: 217 test cũ + 13 test mới
```

## Kết quả mẫu (hạt giống mặc định)

| Đại lượng | Giá trị |
|---|---|
| Train / test | 280 / 120 quan sát |
| Phương sai giải thích (4 thành phần) | 0,455; 0,421; 0,077; 0,047, chọn k = 2 |
| Newton | 5 vòng, hội tụ |
| Gradient descent (momentum 0,5) | 43 vòng, hội tụ |
| ‖w‖ của MLE và MAP (λ = 0,05) | 1,38 và 1,03 (MAP co hệ số về 0) |
| Tỉ lệ lớp 1: MLE và MAP Beta(2, 2) | 0,6179 và 0,6170 |
| Độ chính xác test (MLE và MAP) | 0,633 và 0,633 |
| Khoảng Wilson 95% (MAP) | [0,544; 0,714], cơ sở lớp đa số = 0,500 |
| Log-loss test (MLE và MAP) | 0,656 và 0,629 |
| Khoảng Student 95% của log-loss (MAP) | [0,546; 0,711] |

Cách đọc: cận dưới của khoảng Wilson (0,544) lớn hơn độ chính xác của mô hình luôn đoán lớp đa số (0,500), nên mô hình có học được tín hiệu, dù không mạnh vì nhãn được sinh ngẫu nhiên có nhiễu lớn. Log-loss 0,629 thấp hơn log 2 ≈ 0,693 của việc đoán 0,5. Độ chính xác của MLE và MAP trùng nhau nhưng log-loss của MAP thấp hơn, đúng với tác dụng của hình phạt L2 khi dữ liệu có nhiễu.

## Các test chính (`tests/test_integration_pipeline.py`)

- Newton và gradient descent khớp nghiệm của `scipy.optimize.minimize` (oracle độc lập, chỉ có trong `tests/`) với cả λ = 0 và λ = 0,05.
- Chuẩn hóa chỉ dùng thống kê của train: train có trung bình 0, test thì không.
- Tập train và test không giao nhau; kết quả tái lập được khi chạy hai lần.
- MAP co chuẩn trọng số, tỉ lệ lớp MAP nằm giữa MLE và 0,5, khoảng tin cậy loại trừ mô hình cơ sở.
- Ca biên và lỗi đầu vào: n quá nhỏ, tỉ lệ chia sai, đặc trưng hằng số, phương pháp tối ưu không hợp lệ, logit rất lớn.

## Hạn chế

- Dữ liệu mô phỏng nên kết quả chỉ minh họa luồng, không nói gì về dữ liệu thật.
- Hệ số chặn cũng bị phạt L2 ở bước MAP (do hàm `logistic_loss` của Chương 3 phạt toàn bộ w); điều này chấp nhận được với đặc trưng đã chuẩn hóa nhưng không phải lựa chọn chuẩn.
- Một lần chia train/test duy nhất; chưa có kiểm định chéo.
