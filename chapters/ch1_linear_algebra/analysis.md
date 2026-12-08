# Chương 1. Phân tích

## 1. Kết quả

Các đề mẫu đều khớp tính tay. Ma trận 3×3 có det A = 2 theo cả khai triển Laplace lẫn khử Gauss, và hai cách nghịch đảo (Gauss-Jordan, adj(A)/det(A)) cho cùng một A⁻¹. Ma trận 4×5 của bài giảng và bản 3×5 đều có hạng 3; dạng bậc thang của chương trình khác bài giảng vì có đổi hàng khi chọn pivot, nhưng số hàng khác 0 không đổi. Khai triển ký hiệu cho det A(m) = −3(m − 1)(m + 2), nên A khả nghịch khi và chỉ khi m ≠ 1 và m ≠ −2. Nghiệm X của (X − A)Aᵀ = B thỏa lại phương trình với sai số dưới 10⁻¹⁰.

Bài hệ có tham số được phân loại đúng ba trường hợp: m = 1 có Ker hai chiều nên vô số nghiệm, m = −2 có rank A = 2 < rank [A | b] = 3 nên vô nghiệm. Bài hồi quy cho w = (0,155797; 0,039386; 0,135317), khớp `lstsq` ở sai số 1,3·10⁻¹⁴. Tuy nhiên cond(X) ≈ 305 còn cond(XᵀX) ≈ 9,3·10⁴: lập phương trình chuẩn làm số điều kiện bị bình phương, nên với dữ liệu gần cộng tuyến thì QR hoặc `lstsq` an toàn hơn.

## 2. Kiểm chứng số học

| n | Laplace (giây) | Khử Gauss (giây) | Hilbert cấp n | cond(H) | ‖H·H⁻¹ − I‖∞ |
|---:|---:|---:|---:|---:|---:|
| 6 | 3,4·10⁻³ | 1,3·10⁻⁴ | 4 | 1,6·10⁴ | 3,4·10⁻¹³ |
| 7 | 2,4·10⁻² | 1,4·10⁻⁴ | 8 | 1,5·10¹⁰ | 3,6·10⁻⁷ |
| 8 | 1,8·10⁻¹ | 1,5·10⁻⁴ | 11 | 5,2·10¹⁴ | 1,1·10⁻¹ |

Mỗi khi n tăng thêm 1, thời gian Laplace tăng khoảng n lần, đúng bậc O(n!), còn khử Gauss gần như không đổi. Sai số nghịch đảo tăng theo cond(H)·eps; ma trận Hilbert cấp 11 vẫn được nghịch đảo dù sai tới 10%, nên kết quả phải báo kèm số điều kiện. Hình: `outputs/ch1/det_timing.png`, `outputs/ch1/conditioning.png`.

## 3. Câu hỏi phản biện

Câu 1. Mỗi lần khai triển Laplace sinh n định thức cấp n − 1, nên khối lượng cỡ n!. Với n = 20 là khoảng 2,4·10¹⁸ phép tính, trong khi khử Gauss chỉ cần khoảng n³/3 ≈ 2.700 phép.

Câu 2. Chọn pivot lớn nhất trong cột làm mọi hệ số khử a_ik/a_kk có trị tuyệt đối không quá 1, nên sai số làm tròn không bị khuếch đại khi trừ hàng. Pivot nhỏ làm các hệ số này rất lớn và mất chữ số có nghĩa, kể cả với ma trận điều kiện tốt.

Câu 3. Mã đã xử lý pivot bằng 0: luôn đổi sang hàng có phần tử lớn nhất trong cột; nếu cả cột không vượt ngưỡng tol thì `det_gauss` trả 0, hàm nghịch đảo báo `ValueError`, `rank` bỏ qua cột đó. Test dùng [[0, 1], [1, 0]], một ma trận cần đổi hàng hai lần và bốn ma trận suy biến.

## 4. Phản tư

AI sai ở bản đầu của hàm khử: phép làm sạch nhiễu xóa luôn những nghiệm nhỏ hơn ngưỡng pivot (mục Ch1-02 trong `prompts.md`). Các ví dụ có giá trị cỡ 1 không làm lộ lỗi; nó chỉ lộ ra khi đọc lại mã và thử với 10¹⁰·I. Bài học: mọi ngưỡng "coi như bằng 0" phải gắn với đại lượng cùng thang đo, và đáp án đối chiếu phải đến từ cách tính độc lập (SymPy cho bậc thang rút gọn và det A(m), `np.linalg` cho kết quả số).

## 5. Definition of Done

| Nhóm | Trạng thái | Bằng chứng |
|---|---|---|
| 1. Đặc tả, oracle | Đạt | `spec.md` mục 2 đến 5 |
| 2. Sinh mã, quy tắc | Đạt | `prompts.md`, quét tĩnh `tests/test_no_forbidden_calls.py` |
| 3. Hiểu mã (G2) | Đã duyệt | ô "Người duyệt" trong `prompts.md` (Phan Đặng Thăng Bình) |
| 4. Kiểm chứng | Đạt | `tests/test_linear_algebra.py`, đối chiếu `np.linalg`, SymPy, SciPy |
| 5. Gỡ lỗi | Đạt | Ch1-02, test hồi quy `test_solve_matches_definition` |
| 6. Tài liệu | Đạt | `demo.py`, README, mục 3 và 4 ở trên |
