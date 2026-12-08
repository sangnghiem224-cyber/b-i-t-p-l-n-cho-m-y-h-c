# Chương 1. Đặc tả

Mã nguồn của chương nằm trong `src/linear_algebra.py`.

## 1. Quy ước chung

\- Thư viện: phần tự cài chỉ dùng NumPy ở mức thao tác mảng (tạo mảng, cắt lát, `abs`, `sum`, nhân từng phần tử) và vòng lặp. Theo đề bài và mục 3 của RULES.md, mã không dùng `@`, `np.dot`, `np.matmul` hay `np.linalg`. Điều này được kiểm tra tự động bằng `tests/test_no_forbidden_calls.py`; các hàm thư viện chỉ xuất hiện trong `tests/` để làm đáp án đối chiếu.

\- Kiểu dữ liệu: ma trận là mảng hai chiều `float64`, hoặc `complex128` nếu đầu vào là số phức. Hàm làm việc trên bản sao nên không làm thay đổi dữ liệu truyền vào.

\- Đầu vào không hợp lệ (rỗng, không phải hai chiều, chứa NaN hoặc vô cực, sai kích thước): hàm báo lỗi `ValueError` kèm thông điệp rõ ràng.

\- Ngưỡng pivot: tol = eps · max(m, n) · ‖A‖∞, giống ngưỡng trong hàm `_gauss_jordan_inverse` của Chương 6. Một cột có mọi phần tử không vượt quá tol (theo trị tuyệt đối) được xem là không có pivot.

## 2. Các nhóm hàm

| Nhóm hàm | Đầu vào và đầu ra | Đáp án đối chiếu và trường hợp biên |
|---|---|---|
| Phép toán | `transpose` và `conj_transpose` biến A cỡ m×n thành ma trận n×m. `add` cộng hai ma trận cùng cỡ. `matmul` nhân ma trận m×p với p×n theo công thức c_ij = Σ_k a_ik·b_kj. `matrix_power` tính Aᵏ với k ≥ 0 bằng bình phương liên tiếp, quy ước A⁰ = I. | So với `.T`, `.conj().T`, `+`, `@` và `np.linalg.matrix_power`. Thử ma trận 1×1, ma trận phức, hai ma trận không nhân được và số mũ âm. |
| Nhận dạng | `is_row_echelon`, `is_upper_triangular`, `is_lower_triangular`, `is_diagonal`, `is_symmetric`, `is_hermitian`, dung sai `atol=1e-12`. | Mỗi dạng có ví dụ đúng và ví dụ sai, chẳng hạn hàng 0 nằm trên hàng khác 0, hai pivot cùng cột, ma trận Hermitian phức nhưng không đối xứng. |
| Định thức | `det_laplace` khai triển theo hàng đầu, độ phức tạp O(n!), nhận được cả ma trận chứa biểu thức SymPy. `det_gauss` khử Gauss về tam giác trên có chọn pivot, đổi dấu mỗi lần đổi hàng, độ phức tạp O(n³), trả đúng 0 khi ma trận suy biến. | So với `np.linalg.det` với sai số tương đối 10⁻¹⁰; kiểm tra det(AB) = det A · det B và det Aᵀ = det A. Thử pivot bằng 0 cần đổi hàng, ma trận 1×1 và ma trận không vuông. |
| Hạng | `row_echelon` đưa về dạng bậc thang, `rref` đưa về dạng bậc thang rút gọn và trả về các cột pivot, `rank` đếm số pivot, `null_space` trả cơ sở của Ker A (mỗi cột ứng với một biến tự do). | So với `np.linalg.matrix_rank`, `sympy.Matrix.rref` và `scipy.linalg.null_space` trên các ma trận có hạng biết trước, cả khi số hàng ít hơn và nhiều hơn số cột, và trên ma trận 0. |
| Nghịch đảo và giải hệ | `gauss_jordan_solve` biến đổi [A \| B] thành [I \| X]. `inverse_gauss_jordan` biến đổi (A \| I) thành (I \| A⁻¹). `inverse_adjugate` tính A⁻¹ = adj(A) / det(A). `solve_linear_system` cho biết hệ có nghiệm duy nhất, vô số nghiệm hay vô nghiệm, đồng thời trả một nghiệm riêng và cơ sở của Ker A. | So với `np.linalg.inv`; kiểm tra A·A⁻¹ ≈ I và adj(A)·A = det(A)·I. Ma trận suy biến phải bị báo "không khả nghịch". Với ma trận gần suy biến (ma trận Hilbert), so sai số với cond(A) · eps. |

## 3. Đề mẫu từ bài giảng

\- Nghịch đảo ma trận 3×3: A = [[1, 2, −1], [1, 2, 1], [2, 3, 0]] có det A = 2 và A⁻¹ = [[−1,5; −1,5; 2], [1; 1; −1], [−0,5; 0,5; 0]]. Nhóm tính bằng cả hai cách nghịch đảo.

\- Tìm hạng: bài giảng (Vd2) cho ma trận 4×5, còn đề bài ghi 3×5. Nhóm làm cả hai:

  \+ lấy ba hàng đầu cho trường hợp 3×5;

  \+ lấy đủ bốn hàng cho trường hợp 4×5.

Cả hai trường hợp đều có hạng 3.

\- Tìm m để ma trận khả nghịch (Vd6): A(m) = [[m + 1, 1, 3], [2, m + 2, 0], [2m, 1, 3]]. Khai triển theo cột thứ ba được det A = −3m² − 3m + 6 = −3(m − 1)(m + 2), nên A khả nghịch khi và chỉ khi m ≠ 1 và m ≠ −2.

\- Phương trình ma trận (Vd2) và lũy thừa (Vd4): từ (X − A)·Aᵀ = B, với A, B là hai ma trận 4×4 của Vd1, suy ra X = A + B·(Aᵀ)⁻¹. Với ma trận chéo D thì Dᵏ là ma trận chéo có các phần tử d_iiᵏ.

## 4. Bài cơ bản tự đặt

Xét hệ phương trình có tham số m:

mx + y + z = 1, x + my + z = 1, x + y + mz = 1.

Định thức của ma trận hệ số là (m − 1)²(m + 2), nên có ba trường hợp:

\- m ≠ 1 và m ≠ −2: hệ có nghiệm duy nhất x = y = z = 1/(m + 2).

\- m = 1: cả ba phương trình trùng nhau thành x + y + z = 1, hạng bằng 1, nên hệ có vô số nghiệm phụ thuộc hai tham số.

\- m = −2: cộng ba phương trình được 0 = 3. Vì rank A = 2 < rank [A | b] = 3 nên hệ vô nghiệm.

Chương trình được kiểm tra tại m = 0, 3, 1 và −2.

## 5. Bài ứng dụng ML tự đặt

Bài toán dự đoán giá căn hộ y (tỷ đồng) theo diện tích x₁ (m²) và số phòng x₂, dùng 8 quan sát sau.

| Biến | Giá trị |
|---|---|
| x₁ | 30, 45, 50, 60, 72, 80, 95, 110 |
| x₂ | 1, 2, 2, 2, 3, 3, 3, 4 |
| y | 1,5; 2,1; 2,4; 2,8; 3,5; 3,7; 4,3; 5,0 |

Cách làm:

\- Lập ma trận thiết kế X = [1, x₁, x₂] cỡ 8×3.

\- Giải phương trình chuẩn (XᵀX)w = Xᵀy bằng hàm `gauss_jordan_solve` của nhóm.

\- Đối chiếu với `np.linalg.lstsq` ở sai số tương đối 10⁻⁹, đồng thời báo cáo cond(X) và cond(XᵀX).

## 6. Liên hệ với các chương khác

\- Chương 2 dùng lại các hàm `matmul`, `transpose`, `rank`, `rref`, `null_space`, `gauss_jordan_solve`, `inverse_gauss_jordan`, `det_gauss`, `is_symmetric` và `is_hermitian` của chương này.

\- Chương 3 dùng `det_gauss` và `adjugate` cho đạo hàm ∇ det X, dùng `gauss_jordan_solve` để giải phương trình (XᵀX + λI)w = Xᵀy của bài ridge, và dùng lại dữ liệu căn hộ trong `housing_data`.

\- Chương 6 hiện có hàm riêng `_gauss_jordan_inverse` với cùng ngưỡng pivot, kèm ghi chú sẽ thay bằng API của Chương 1. Hàm thay thế phù hợp là `gauss_jordan_solve`, vì nó giải trực tiếp phương trình chuẩn mà không cần lập ma trận nghịch đảo.

\- Chương 5 giải hệ KKT và bước Newton bằng `np.linalg.solve`. Mục 3 của RULES.md cho phép làm vậy sau khi Chương 1 đã tự cài và kiểm chứng phép giải hệ.
