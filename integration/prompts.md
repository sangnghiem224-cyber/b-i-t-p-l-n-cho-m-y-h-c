# Nhật ký prompt - Phần C1

## C1-01. Dựng mini-pipeline

\- Công cụ: Claude Code, model Claude Opus 5.5, ngày 12/12/2026.

\- Mục tiêu: làm phần C1 theo đúng ví dụ của đề (chuẩn hóa, PCA, logistic bằng GD, MLE/MAP, khoảng tin cậy), chỉ dùng lại hàm của sáu chương.

\- Mẫu prompt: T1 (sinh hàm mới) cho `integration/pipeline.py`, T6 (sinh test từ oracle) cho `integration/tests/test_pipeline.py`.

\- Kết quả AI lần đầu: mã pipeline chạy đúng ngay, 9/10 test qua.

\- Lỗi: test kiểm tra dữ liệu sinh ra so hiệp phương sai mẫu với Σ bằng một `atol = 0,05` chung. Hiệp phương sai giữa đặc trưng có σ = 1 và đặc trưng có σ = 40 có sai số mẫu cỡ 40/√40000 ≈ 0,2, nên giá trị 0,32 (đúng ra là 0) làm test đỏ dù bộ sinh không sai.

\- Nguyên nhân gốc: ngưỡng không cùng thang đo với đại lượng được so, cùng loại với lỗi Ch1-02.

\- Cách sửa: so ma trận tương quan (không thứ nguyên) với `atol = 0,03` và so phương sai theo sai số tương đối 5%.

\- Phát hiện ở: Bước 6 (pytest).

\- Kết quả cuối: 10/10 test qua; toàn kho 250 test qua.

\- Người duyệt: [ ] (thành viên phụ trách Phần C)
