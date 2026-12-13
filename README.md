# Bài tập lớn: Lập trình Phương pháp toán cho Máy học bằng Python với Vibe Coding

Kho mã của Nhóm 1, gồm đủ ba phần của đề:

\- Phần A: quy trình Vibe Coding, nằm trong `flow/`.

\- Phần B: sáu chương, nằm trong `chapters/`.

\- Phần C: mini-pipeline tích hợp trong `integration/` (C1) và báo cáo phản tư `reflection.pdf` (C2).

## 1. Cấu trúc kho

| Đường dẫn | Nội dung |
|---|---|
| `README.md` | File này: giới thiệu, cài đặt, cách chạy test và demo |
| `requirements.txt`, `pytest.ini` | Thư viện cần cài và cấu hình chạy test bằng một lệnh |
| `flow/` | Phần A: sơ đồ `flow.mmd` và `flow_with_explanation.png`, `RULES.md`, `prompt_templates.md`, `checklist.md`, `risks.md`, nhật ký `prompts.md`, chạy thử flow trong `pilot/` |
| `chapters/chX_.../` | Phần B: mỗi chương có `spec.md`, `src/`, `tests/`, `demo.py`, `prompts.md`, `analysis.md` |
| `chapters/ch4_probability/selfstudy.md` | Bản tóm lược tự học Chương 4 và các câu hỏi tự đặt |
| `integration/` | Phần C1: `pipeline.py`, `tests/`, `spec.md`, `analysis.md`, `prompts.md` |
| `PROMPT_LOG.md` | Mục lục nhật ký prompt của cả kho và các phiên AI chung |
| `reflection.pdf` | Phần C2: báo cáo phản tư |
| `outputs/` | Hình do các demo sinh ra (không đưa lên Git) |

## 2. Sáu chương của Phần B

| Chương | Thư mục | Dùng lại |
|---|---|---|
| 1. Ma trận - Định thức | `chapters/ch1_linear_algebra` | |
| 2. Không gian vector, ánh xạ tuyến tính | `chapters/ch2_vector_spaces` | Chương 1 |
| 3. Giải tích ma trận | `chapters/ch3_matrix_calculus` | Chương 1, 2 |
| 4. Xác suất (tự học) | `chapters/ch4_probability` | Cholesky của Chương 2 |
| 5. Tối ưu hóa | `chapters/ch5_optimization` | Sylvester của Chương 2; Hessian số và logistic của Chương 3 |
| 6. Đặc trưng mẫu và ước lượng | `chapters/ch6_estimation` | Nghịch đảo của Chương 1; gradient của Chương 3; gradient descent của Chương 5 |

Phần C1 nối các chương thành một luồng: sinh dữ liệu (Chương 4), chuẩn hóa (Chương 6), PCA (Chương 2), hồi quy logistic bằng gradient descent (Chương 3 và 5), rồi MLE/MAP và khoảng tin cậy (Chương 6).

## 3. Cài đặt

Cần Python 3.10 trở lên. Mọi lệnh đều chạy từ thư mục gốc của kho.

```sh
python -m pip install -r requirements.txt
```

## 4. Chạy test

Toàn bộ 250 test (sáu chương, Phần C1 và pilot) chạy bằng một lệnh, cấu hình nằm trong `pytest.ini`:

```sh
python -m pytest -q
```

Chỉ chạy pilot của Phần A:

```sh
python flow/pilot/run_pilot.py
```

## 5. Chạy demo

Mỗi chương có một demo in kết quả ra màn hình và lưu hình vào `outputs/chX/`:

```sh
python -m chapters.ch1_linear_algebra.demo
python -m chapters.ch2_vector_spaces.demo
python -m chapters.ch3_matrix_calculus.demo
python -m chapters.ch4_probability.demo
python -m chapters.ch5_optimization.demo
python -m chapters.ch6_estimation.demo
```

Demo Phần C1 lưu hình vào `outputs/integration/`:

```sh
python -m integration.pipeline
```

Khi chạy trên máy không có giao diện, đặt biến môi trường `MPLBACKEND=Agg` trước khi chạy demo.

## 6. Nhật ký AI và phản tư

\- Nhật ký prompt: xem [PROMPT_LOG.md](PROMPT_LOG.md). File này có bảng dẫn tới nhật ký của từng phần.

\- Phân tích kết quả: `analysis.md` trong thư mục của từng chương và trong `integration/`.

\- Phản tư Phần C2: [reflection.pdf](reflection.pdf).
