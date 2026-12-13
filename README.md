# Phần A - Thiết lập Flow Vibe Coding & Pilot

Tài liệu này giới thiệu phần **Flow** (quy trình phát triển có hỗ trợ AI) và bộ kiểm thử thí điểm **Pilot** do mình thực hiện, đồng thời hướng dẫn cách cài đặt môi trường và chạy kiểm thử.

##  Giới thiệu phần Flow

Phần **Flow** xác định bộ quy tắc, mẫu prompt, danh sách kiểm tra và rủi ro nhằm chuẩn hóa cách làm việc với AI, hạn chế lỗi ngầm và đảm bảo mọi kết quả đều có kiểm chứng

* **Cấu trúc thư mục `flow/`:**
  * `flow.png` (hoặc `flow_with_explanation.png`): Sơ đồ luồng triển khai và giải thích các bước/cổng kiểm soát[cite: 11, 12].
  * `RULES.md`: Các quy tắc bắt buộc khi triển khai và kiểm chứng[cite: 11, 12].
  * `prompt_templates.md`: Các mẫu prompt chuẩn cho từng loại tác vụ[cite: 11, 12].
  * `checklist.md`: Danh sách kiểm tra trước khi chốt mã hoặc tài liệu[cite: 11, 12].
  * `risks.md`: Các rủi ro/lỗi thường gặp và cách phòng tránh[cite: 11, 12].
  * `prompts.md`: Nhật ký chi tiết các lượt dùng AI cho phần Flow & Pilot[cite: 10, 11].
  * `pilot/`: Mã nguồn và bộ test thí điểm (`stats_basic.py`, `test_stats_basic.py`, `run_pilot.py`).
* **Nhật ký chung:** Các mục tóm tắt của phần Flow & Pilot được ghi nối tiếp trong [`PROMPT_LOG.md`](PROMPT_LOG.md)[cite: 10, 11, 12].

