# Chương 1. Phân tích

## 1. Kết quả đề mẫu

Các đề mẫu đều cho kết quả khớp với tính tay:

\- Ma trận 3×3: khai triển Laplace và khử Gauss cùng cho det A = 2; hai cách nghịch đảo (Gauss-Jordan và adj(A)/det(A)) cho cùng một A⁻¹.

\- Tìm hạng: ma trận 4×5 và bản 3×5 đều có hạng 3. Dạng bậc thang của chương trình khác bài giảng vì có đổi hàng khi chọn pivot, nhưng số hàng khác 0 vẫn là 3.

\- Tham số m: khai triển Laplace trên ma trận ký hiệu cho det A(m) = −3(m − 1)(m + 2). Khi m = 1 hoặc m = −2, hàm `inverse_gauss_jordan` báo đúng là ma trận không khả nghịch.

\- Phương trình ma trận: nghiệm X thỏa lại (X − A)Aᵀ = B với sai số dưới 10⁻¹⁰.

## 2. Kết quả bài tự đặt

Hệ có tham số được phân loại đúng cả ba trường hợp. Khi m = 1, Ker có hai vector cơ sở nên hệ vô số nghiệm; khi m = −2, rank A = 2 nhỏ hơn rank [A | b] = 3 nên hệ vô nghiệm.

Ở bài hồi quy, phương trình chuẩn cho w = (0,155797; 0,039386; 0,135317), khớp với `lstsq` ở sai số tương đối 1,3·10⁻¹⁴. Tuy vậy, cond(X) chỉ khoảng 305 còn cond(XᵀX) đã lên tới 9,3·10⁴, xấp xỉ bình phương của cond(X). Lập XᵀX làm số điều kiện bị bình phương, nên khi dữ liệu có các cột gần cộng tuyến thì dùng phân rã QR hoặc `lstsq` sẽ an toàn hơn.

## 3. Kiểm chứng số học

| n | Laplace (giây) | Khử Gauss (giây) |
|---:|---:|---:|
| 6 | 3,2·10⁻³ | 7,5·10⁻⁵ |
| 7 | 2,3·10⁻² | 1,0·10⁻⁴ |
| 8 | 1,8·10⁻¹ | 1,5·10⁻⁴ |

| Ma trận Hilbert cấp n | cond(H) | ‖H·H⁻¹ − I‖∞ |
|---:|---:|---:|
| 4 | 1,6·10⁴ | 3,4·10⁻¹³ |
| 8 | 1,5·10¹⁰ | 3,6·10⁻⁷ |
| 11 | 5,2·10¹⁴ | 1,1·10⁻¹ |

Từ hai bảng trên có thể rút ra:

\- Mỗi khi n tăng thêm 1, thời gian của khai triển Laplace tăng khoảng n lần, đúng bậc O(n!), còn khử Gauss gần như không đổi ở các kích thước này.

\- Sai số của phép nghịch đảo tăng theo cond(H) · eps.

\- Ngưỡng pivot chỉ phát hiện được ma trận suy biến ở mức độ chính xác của máy. Ma trận Hilbert cấp 11 vẫn được nghịch đảo dù sai số đã tới 10%, nên khi dùng kết quả cần báo kèm số điều kiện.

Hình minh họa nằm trong `outputs/ch1/det_timing.png` và `outputs/ch1/conditioning.png`.

## 4. Câu hỏi phản biện

Câu 1. Vì sao khai triển Laplace không dùng được khi n lớn?

Mỗi lần khai triển sinh ra n định thức cấp n − 1, nên tổng khối lượng tính toán cỡ n!. Với n = 20, con số này khoảng 2,4·10¹⁸ phép tính, trong khi khử Gauss chỉ cần khoảng n³/3, tức chừng 2.700 phép.

Câu 2. Chọn pivot lớn nhất có ý nghĩa gì đối với sai số làm tròn?

Khi pivot là phần tử lớn nhất trong cột, mọi hệ số khử a_ik/a_kk đều có trị tuyệt đối không quá 1, nên sai số làm tròn ở hàng pivot không bị khuếch đại khi trừ sang các hàng khác. Nếu pivot nhỏ, các hệ số này rất lớn và kết quả mất chữ số có nghĩa, kể cả với ma trận được điều kiện tốt.

Câu 3. Mã do AI sinh ra đã xử lý trường hợp pivot bằng 0 chưa?

Đã xử lý. Hàm luôn đổi sang hàng có phần tử lớn nhất trong cột. Nếu cả cột không vượt ngưỡng tol thì:

\- `det_gauss` trả về 0;

\- hàm nghịch đảo báo lỗi `ValueError`;

\- `rank` bỏ qua cột đó.

Nhóm kiểm tra điều này bằng ma trận [[0, 1], [1, 0]], một ma trận cần đổi hàng hai lần và bốn ma trận suy biến.

## 5. Phản tư

Lỗi của AI ở chương này nằm ở bản đầu của hàm khử: hàm xóa luôn cả những nghiệm có giá trị nhỏ hơn ngưỡng pivot (xem mục Ch1-02 trong `prompts.md`). Các ví dụ có giá trị cỡ 1 không làm lộ lỗi này; nó chỉ được phát hiện khi đọc lại mã ở Bước 5 và thử với ma trận 10¹⁰·I.

Bài học rút ra:

\- Mọi ngưỡng "coi như bằng 0" phải gắn với đại lượng có cùng thang đo.

\- Đáp án đối chiếu phải đến từ một cách tính độc lập. Ở chương này, nhóm dùng SymPy để kiểm tra dạng bậc thang rút gọn và det A(m), còn `np.linalg` để kiểm tra các kết quả số.
