# Slide thuyết trình

Mã nguồn bộ slide thuyết trình của Nhóm 5 (34 slide, khoảng 18–20 phút).

- `deck.json`: tiêu đề, thứ tự slide, các phần và font (Be Vietnam Pro, JetBrains Mono).
- `deck.css`: màu, cỡ chữ và hiệu ứng dùng chung.
- `slides/<id>.html`: mỗi file là một slide 1920×1080 (một thẻ `<section>`). Biểu đồ vẽ bằng SVG từ số liệu trong `results/`; nguồn của từng biểu đồ ghi ở chân slide.
- Lời thoại nằm trong thẻ `<aside>` cuối mỗi slide, mở đầu bằng tên người nói. Chỗ ghi `[bấm]` là lúc bấm để hiện nhãn kết luận.

Phân người nói (chia đều, mỗi người 8–9 slide, khoảng 4,5–5 phút), theo thứ tự trình bày:

| Người nói | Slide | Nội dung |
|---|---|---|
| Đỗ Tuấn Đạt | 1–4 | Mở đầu, câu hỏi nghiên cứu, dữ liệu HIGGS |
| Lê Khắc Dương | 5–12 | Mô hình, cơ sở lý thuyết, giả thuyết, thiết kế thực nghiệm |
| Phạm Minh Tú | 13–20 | Kết quả Q1, mở đầu Q2 và giả thuyết H3 |
| Nguyễn Huy Hoàng | 21–28 | H4, H5, E8, ablation, phân tích lỗi, hiệu chuẩn xác suất |
| Phạm Minh Tú | 29 | Kiểm tra tái lập |
| Đỗ Tuấn Đạt | 30–34 | Tổng kết giả thuyết, kết luận, hạn chế, phân công |
