# BTL Học sâu — Chủ đề 7: Machine Learning hay Deep Learning cho dữ liệu bảng quy mô lớn?

So sánh tree-based ML (LightGBM, Random Forest) với Deep Learning (MLP, ResNet-MLP) trên bộ dữ liệu HIGGS khi kích thước tập huấn luyện tăng từ 10³ đến 10⁷ mẫu, và đo mức phụ thuộc của DL vào feature engineering.

- Thiết kế đầy đủ (câu hỏi nghiên cứu, giả thuyết, thực nghiệm, kiểm soát leakage): [PROJECT_SPEC.md](PROJECT_SPEC.md)
- Cấu hình toàn cục: [config.json](config.json)
- Nhật ký thực nghiệm: [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)

## Trạng thái

| Giai đoạn | Trạng thái |
|---|---|
| GĐ0. Đặc tả, môi trường | Hoàn thành (review 3 vòng; C1 mở cho GĐ1–GĐ8) |
| GĐ1. Dữ liệu | Nguồn đã xác minh; audit 0 HARD FAIL; phương án C đã chốt (clean_val/clean_test); đã sửa re-review (R5); **hoàn thành**, snapshot đã commit |
| GĐ2. Code lõi + test | Hoàn thành: 104 test, E0, kiểm thử tái lập, snapshot `c3b2bf1`; E1 11/11 run (`results/tables/e1_pilot.csv`); điểm quyết định: giữ 10M, giữ giới hạn epoch/vòng |
| GĐ3. Tuning | Hoàn thành: E2 trên Colab (`94574c9`), nghiệm thu 146/146 + 6 miễn trừ ngân sách; tuning gộp vào `results/tuning/`; cắt giảm phạm vi S0 + S1; snapshot `82bd1ab` |
| GĐ4. Thực nghiệm Q1, Q2 | Đang chạy: E3–E8 (390 run) trên M2 ở worktree riêng `../BTL_Chu_de_7_RUN` @ `82bd1ab`, từ 07/11 khoảng 17:50 |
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

**Lưu ý:** trên macOS, `torch` và `lightgbm` mang hai bản OpenMP khác nhau. Trong một tiến trình đã nạp cả hai, thư viện được import **sau** bị segfault khi chạy đa luồng, với **mọi** thứ tự import. Vì vậy không bao giờ nạp cả hai trong cùng một tiến trình: mỗi run chạy trong một tiến trình con riêng, test LightGBM chạy trong subprocess (xem PROJECT_SPEC mục 14).

## Tái lập kết quả

```bash
make data    # tải HIGGS (UCI) và chuyển sang data/processed/ (xem data/DATA_CARD.md nếu tải trực tiếp thất bại)
make audit   # kiểm tra dữ liệu và leakage -> results/data_audit/
make eda     # chạy notebooks/01_eda.ipynb -> results/figures/eda_*, results/tables/eda_*
```

Chạy thực nghiệm (GĐ2; mỗi run một tiến trình con `python -I`, ghi `results/runs/...` và `results/manifest.csv`):

```bash
make smoke   # E0: 5 mô hình × n ∈ {1k, 10k} (không chính thức, chạy được khi code chưa commit)
make repro   # kiểm thử tái lập CPU (mục 10.2) -> results/env/repro_check_{dl,lightgbm}.json
make pilot   # E1: đo thời gian và RAM (chính thức: cần code sạch)
.venv/bin/python -I scripts/run_experiment.py --run-id E0/mlp/all/standard/default/n1000/seed0   # một run
.venv/bin/python -I scripts/run_experiment.py --experiment E3 --models lightgbm --max-n 100000    # lọc
```

E2 (tuning) chạy **chỉ** trên Google Colab: `notebooks/colab_e2.ipynb` (venv Python 3.12 + đúng `requirements.txt`; cần `MyDrive/btl7/btl7.bundle` tạo bằng `git bundle create btl7.bundle --all` và `MyDrive/HIGGS.csv.gz`; mọi bước dừng khi lỗi). Tải `MyDrive/btl7/results` về rồi gộp và kiểm đủ:

```bash
.venv/bin/python -I scripts/merge_results.py <thư_mục_results_tải_về> --experiment E2 --expected-commit <EXPECTED_COMMIT>
.venv/bin/python -I scripts/check_complete.py --experiment E2 --expected-commit <EXPECTED_COMMIT> --config-commit <EXPECTED_COMMIT>
.venv/bin/python -I scripts/aggregate_tuning.py --expected-commit <EXPECTED_COMMIT> --config-commit <EXPECTED_COMMIT>   # -> results/tuning/
```

`--config-commit` (bắt buộc bằng `--expected-commit`) resolve lại bằng code + config tại commit đó trong git worktree tạm; cần khi config (vd. `spec_version`) đã đổi sau commit chạy E2. Ước tính thời gian máy: `python -I scripts/bench_epoch.py mlp 1000000` rồi `python -I scripts/estimate_runtime.py`. Run E2 không hoàn tất được trên cùng runtime của nhóm được liệt kê ở `config.json` → `tuning.budget_exceptions`.

**Lưu ý artifact lớn:** `preds.npz`, `model.*`, `preprocessor.joblib` không nằm trong Git (xem PROJECT_SPEC mục 10.3, hai lớp lưu trữ). Clean checkout chỉ có metadata; muốn chạy `check_complete` cho E1 cần phục hồi các file này vào `results/runs/E1/` từ artifact store.

Các lệnh sinh bảng/hình sẽ được bổ sung theo từng giai đoạn.

## Cấu trúc thư mục

Hiện có (đến GĐ2):

```
Chu_de_BTL.pdf      đề bài
PROJECT_SPEC.md     đặc tả (nguồn chân lý)
config.json         cấu hình toàn cục và các protocol
configs/models/     cấu hình + không gian tuning của 6 mô hình
configs/experiments/ định nghĩa thực nghiệm E0–E9
configs/run_matrix.csv  ma trận run sinh tự động
btl7/               gói Python (config, repro, analysis, data, metrics, preprocessing, tuning,
                    models_ml, models_dl, trainer, runner)
scripts/            env_check.py, build_run_matrix.py, download_data.py, prepare_data.py, check_leakage.py,
                    run_experiment.py, repro_check.py
tests/              test_configs, test_repro, test_analysis, test_data, test_metrics, test_preprocessing_tuning,
                    test_models_ml (+ lightgbm_cases.py chạy trong subprocess), test_models_dl, test_runner
data/DATA_CARD.md   mô tả dữ liệu, toàn vẹn, kết quả audit, dòng trùng
notebooks/01_eda.ipynb  EDA (đã chạy)
results/            data_audit/, figures/eda_*, tables/eda_*, env/repro_check_*.json, runs/E0/, manifest.csv
docs/               EXPERIMENT_LOG.md, COMMIT_MAP.md
```

Cấu trúc đầy đủ dự kiến: [PROJECT_SPEC.md, mục 16](PROJECT_SPEC.md#16-cấu-trúc-thư-mục).
