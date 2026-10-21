# BTL Học sâu — Chủ đề 7: Machine Learning hay Deep Learning cho dữ liệu bảng quy mô lớn?

So sánh tree-based ML (LightGBM, Random Forest) với Deep Learning (MLP, ResNet-MLP) trên bộ dữ liệu HIGGS khi kích thước tập huấn luyện tăng từ 10³ đến 10⁷ mẫu, và đo mức phụ thuộc của DL vào feature engineering.

- Thiết kế đầy đủ (câu hỏi nghiên cứu, giả thuyết, thực nghiệm, kiểm soát leakage): [PROJECT_SPEC.md](PROJECT_SPEC.md)
- Cấu hình toàn cục: [config.json](config.json)
- Nhật ký thực nghiệm: [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)

## Trạng thái

| Giai đoạn | Trạng thái |
|---|---|
| GĐ0. Đặc tả, môi trường | Đã sửa 2 High + 3 Medium của review vòng 2; chờ review |
| GĐ1. Dữ liệu | Chưa bắt đầu |
| GĐ2. Code lõi + test | Chưa bắt đầu |
| GĐ3. Tuning | Chưa bắt đầu |
| GĐ4. Thực nghiệm Q1, Q2 | Chưa bắt đầu |
| GĐ5. Ablation, probe, phân tích lỗi | Chưa bắt đầu |
| GĐ6. Báo cáo (Word) | Chưa bắt đầu |
| GĐ7. Slide (PowerPoint), vấn đáp | Chưa bắt đầu |
| GĐ8. Đóng băng, kiểm tra tái lập | Chưa bắt đầu |

## Cài đặt

Yêu cầu: **Python 3.12** (đã kiểm thử 3.12.12 trên macOS arm64; `pyproject.toml` khóa `>=3.12,<3.13`). Thư viện phụ thuộc chỉ được quản lý bằng `requirements.txt` (ghim phiên bản); gói `btl7` được cài bằng `pip install --no-deps -e .`.

```bash
make env        # tạo .venv, cài requirements.txt và gói btl7 (editable)
make env-check  # MPS matmul so với CPU và LightGBM fit, mỗi kiểm tra một tiến trình riêng
make test       # pytest
make matrix     # sinh configs/run_matrix.csv từ configs/experiments/*.json
```

Nếu `python3.12` không có trên PATH: `make env PYTHON=/đường/dẫn/python3.12`.

**Lưu ý:** trên macOS, `torch` và `lightgbm` dùng hai bản OpenMP khác nhau. Không import cả hai rồi fit LightGBM trong cùng một tiến trình (gây segfault). Code của dự án chạy mỗi run trong một tiến trình riêng (xem PROJECT_SPEC mục 14).

## Tái lập kết quả

Các lệnh tải dữ liệu, chạy thực nghiệm và sinh bảng/hình sẽ được bổ sung vào mục này và vào `Makefile` theo từng giai đoạn.

## Cấu trúc thư mục

Hiện có (GĐ0):

```
Chu_de_BTL.pdf      đề bài
PROJECT_SPEC.md     đặc tả (nguồn chân lý)
config.json         cấu hình toàn cục và các protocol
configs/models/     cấu hình + không gian tuning của 6 mô hình
configs/experiments/ định nghĩa thực nghiệm E0–E9
configs/run_matrix.csv  ma trận run sinh tự động
btl7/               gói Python (config.py, repro.py, analysis.py)
scripts/            env_check.py, build_run_matrix.py
tests/              test_configs.py, test_repro.py, test_analysis.py
docs/               EXPERIMENT_LOG.md
```

Cấu trúc đầy đủ dự kiến: [PROJECT_SPEC.md, mục 16](PROJECT_SPEC.md#16-cấu-trúc-thư-mục).
