# Phần C1 - Kết quả và phân tích

Chạy: `python -m integration.pipeline` (khoảng 3 giây). Seed 2026, 210 điểm huấn luyện, 90 điểm kiểm tra.

| | MLE (λ = 0) | MAP (λ = 0,05) |
|---|---|---|
| Trọng số (chặn, PC1, PC2) | (-0,05918; 0,67067; 0,75620) | (-0,04045; 0,56204; 0,56983) |
| Số vòng GD (Armijo) | 98 | 63 |
| Độ chính xác huấn luyện | 0,7286 | 0,7238 |
| Độ chính xác kiểm tra | 67/90 = 0,7444 | 65/90 = 0,7222 |
| KTC 95% Wilson | (0,6456; 0,8233) | (0,6220; 0,8042) |
| KTC 95% Wald | (0,6543; 0,8346) | (0,6297; 0,8148) |
| Độ chính xác thật (200.000 điểm mới) | 0,7558 | 0,7562 |

Giới hạn Bayes của bài là Φ(Δ/2) = 0,7741. PCA với k = 2 giữ 73,0% phương sai (47,95% và 25,09%).

**Nhận xét.**

1. Cả hai KTC đều chứa độ chính xác thật. Lặp lại toàn bộ pipeline 200 lần với dữ liệu mới, KTC Wilson chứa độ chính xác thật 96,5% số lần, Wald 95,5%, đều sát mức 95%. Tập kiểm tra chỉ có 90 điểm nên khoảng rộng khoảng ±0,09, tức là không thể kết luận MLE tốt hơn MAP chỉ từ 67/90 và 65/90.
2. MAP co trọng số (chuẩn giảm từ 1,01 xuống 0,80) và hội tụ nhanh hơn (63 so với 98 vòng) vì hàm mục tiêu lồi mạnh hơn. Độ chính xác thật của hai mô hình gần như bằng nhau (0,7558 và 0,7562) vì dữ liệu chỉ có 3 tham số so với 210 điểm, tiên nghiệm không cần thiết lắm.
3. Khoảng cách tới giới hạn Bayes đến từ hai nguồn. Với 210 điểm huấn luyện, độ chính xác thật theo số thành phần k = 1, 2, 3, 4 là 0,7071; 0,7558; 0,7555; 0,7541 (đo trên 100.000 điểm mới). Khi tăng lên 20.000 điểm huấn luyện thì k = 4 đạt 0,7738, gần như đúng 0,7741, còn k = 2 đạt 0,7663. Như vậy PCA giữ 73% phương sai nhưng vẫn làm mất một phần thông tin phân lớp, vì PCA không nhìn nhãn: hướng có phương sai lớn chưa chắc là hướng phân biệt hai lớp.
4. Nếu bỏ bước chuẩn hóa thì đặc trưng thứ tư (σ = 40) sẽ chiếm gần hết phương sai và PC1 gần như chỉ là đặc trưng đó. Chuẩn hóa phải fit trên tập huấn luyện rồi áp lên tập kiểm tra, nếu không sẽ rò rỉ thông tin của tập kiểm tra (rủi ro R6).

## Checklist DoD

\- [x] Có spec, oracle cho từng khâu, ca biên (đặc trưng hằng).

\- [x] Chỉ dùng hàm của sáu chương, không dùng thư viện học máy.

\- [x] 10 test qua, đối chiếu NumPy, SciPy và giới hạn Bayes lý thuyết.

\- [x] Nhật ký prompt có ghi lỗi của AI (`integration/prompts.md`).
