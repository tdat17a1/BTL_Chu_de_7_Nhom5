# BTL Học sâu — Chủ đề 7: Machine Learning hay Deep Learning cho dữ liệu bảng quy mô lớn?

So sánh tree-based ML (LightGBM, Random Forest) với Deep Learning (MLP, ResNet-MLP) trên bộ dữ liệu HIGGS khi kích thước tập huấn luyện tăng từ 1.000 đến 3 triệu mẫu, và đo mức phụ thuộc của DL vào feature engineering. Mọi mô hình được huấn luyện từ đầu; hai mô hình DL tự cài đặt bằng PyTorch.

- **Báo cáo:** [report/BaoCao_ChuDe7.pdf](report/BaoCao_ChuDe7.pdf) (bản Word: [report/BaoCao_ChuDe7.docx](report/BaoCao_ChuDe7.docx))
- Thiết kế đầy đủ (câu hỏi nghiên cứu, giả thuyết, thực nghiệm, kiểm soát leakage): [PROJECT_SPEC.md](PROJECT_SPEC.md)
- Cấu hình toàn cục và các protocol: [config.json](config.json)
- Nhật ký thực nghiệm: [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)
- Đối chiếu mã commit (cũ → mới): [docs/COMMIT_MAP.md](docs/COMMIT_MAP.md)

## Kết quả chính

AUC là ROC-AUC trên `clean_test` (tập test đã loại các dòng trùng với dữ liệu huấn luyện); chi tiết và khoảng tin cậy trong báo cáo.

- **Q1, dữ liệu ít:** LightGBM tốt hơn rõ rệt. MLP kém 0,074 AUC ở n = 1k và 0,029 ở n = 10k (H1 xác nhận, t-test ghép cặp 5 seed, hiệu chỉnh Holm).
- **Q1, dữ liệu nhiều:** khoảng cách thu hẹp khoảng 0,028 AUC mỗi khi n tăng 10 lần và đổi dấu tại n* ≈ 47.000 (ResNet-MLP: ≈ 30.000). Ở 3M mẫu: ResNet-MLP 0,862, MLP 0,860, LightGBM 0,846, với thời gian huấn luyện của DL gấp 1,8–10,4 lần.
- **Q2:** bỏ 7 đặc trưng high-level làm MLP mất ít AUC hơn LightGBM, và mức mất giảm theo n (MLP: 0,092 ở 10k → 0,033 ở 1M). MLP nhạy với tiền xử lý hơn LightGBM ở n nhỏ. Linear probe (H4) không xác nhận MLP tự học được các đặc trưng high-level theo protocol đã khóa.
- Kết quả của từng giả thuyết: [results/analysis/hypotheses.json](results/analysis/hypotheses.json).

## Trạng thái

| Giai đoạn | Trạng thái |
|---|---|
| GĐ0. Đặc tả, môi trường | Hoàn thành |
| GĐ1. Dữ liệu | Hoàn thành: nguồn đã xác minh SHA256; audit dòng trùng; tập đánh giá sạch `clean_val` / `clean_test` |
| GĐ2. Code lõi + test | Hoàn thành: code lõi, runner, bộ kiểm thử tự động, E0 smoke, kiểm thử tái lập, E1 pilot (11/11 run) |
| GĐ3. Tuning | Hoàn thành: E2 trên Google Colab, 146/152 trial + 6 miễn trừ ngân sách có ghi lý do (`config.json` → `tuning.budget_exceptions`); cắt giảm phạm vi ngày 07/11 (dừng ở n = 3M) |
| GĐ4. Thực nghiệm Q1, Q2 | Hoàn thành: E3, E4, E7, E8 |
| GĐ5. Ablation, probe, phân tích lỗi | Hoàn thành: E5, E6 (ablation), E9 (linear probe), E10 (phân tích lỗi trên lựa chọn đã đóng băng trước khi đọc test). E3–E8: 390/390 run nghiệm thu ở cùng một commit sạch |
| GĐ6. Báo cáo | Hoàn thành: [report/BaoCao_ChuDe7.pdf](report/BaoCao_ChuDe7.pdf) (gồm Cơ sở lý thuyết, phân tích hiệu chuẩn E10, Phụ lục C kiểm tra tái lập) |
| GĐ7. Slide | Hoàn thành (01/12): 34 slide kèm lời thoại, mã nguồn ở [report/slides/](report/slides/) |
| GĐ8. Đóng băng, kiểm tra tái lập | Artifact lớn E1–E8 đã sao lưu ngoài Git và kiểm SHA256. Đã dựng lại từ bản clone công khai trong môi trường mới (30/11): dữ liệu, `repro_check` và hai run E3 n = 10k khớp chính xác, bộ kiểm thử đạt toàn bộ (Phụ lục C, `results/env/repro_check_independent_review_20261130.json`, `results/env/pytest_public_clone_20261130.json`); chưa kiểm tra trên phần cứng độc lập |

## Cài đặt

Yêu cầu: **Python 3.12** (đã kiểm thử 3.12.12 trên macOS arm64; `pyproject.toml` khóa `>=3.12,<3.13`). Thư viện phụ thuộc chỉ được quản lý bằng `requirements.txt` (ghim phiên bản); gói `btl7` được cài bằng `pip install --no-deps -e .`.

```bash
make env        # tạo .venv, cài requirements.txt và gói btl7 (editable)
make env-check  # MPS matmul so với CPU và LightGBM fit, mỗi kiểm tra một tiến trình riêng
make test       # pytest (test cần dữ liệu hoặc artifact lớn tự bỏ qua nếu thiếu)
make matrix     # sinh configs/run_matrix.csv từ configs/experiments/*.json
```

Nếu `python3.12` không có trên PATH: `make env PYTHON=/đường/dẫn/python3.12`. Không có `make` (Windows): chạy trực tiếp các lệnh trong [Makefile](Makefile).

**Lưu ý:** trên macOS, `torch` và `lightgbm` mang hai bản OpenMP khác nhau. Trong một tiến trình đã nạp cả hai, thư viện được import **sau** bị segfault khi chạy đa luồng, với **mọi** thứ tự import. Vì vậy không bao giờ nạp cả hai trong cùng một tiến trình: mỗi run chạy trong một tiến trình con riêng, test LightGBM chạy trong subprocess (xem PROJECT_SPEC mục 14).

## Tái lập kết quả

### Dữ liệu

```bash
make data    # tải HIGGS (UCI), kiểm SHA256 và chuyển sang data/processed/ (xem data/DATA_CARD.md nếu tải trực tiếp thất bại)
make audit   # kiểm tra dữ liệu và leakage -> results/data_audit/
make eda     # chạy notebooks/01_eda.ipynb -> results/figures/eda_*, results/tables/eda_*
```

### Thực nghiệm

Mỗi run chạy trong một tiến trình con `python -I`, ghi `results/runs/<run_id>/` và `results/manifest.csv`:

```bash
make smoke   # E0: kiểm tra pipeline (không chính thức)
make repro   # kiểm thử tái lập trên CPU (n = 10k) -> results/env/repro_check_{dl,lightgbm}*.json; chạy được trên mọi máy
make pilot   # E1: đo thời gian và RAM (chính thức: cần code sạch)
.venv/bin/python -I scripts/run_experiment.py --run-id E3/lightgbm/all/none/tuned/n10000/seed0   # một run
.venv/bin/python -I scripts/run_experiment.py --experiment E3 --models lightgbm --max-n 100000    # lọc
```

Run chính thức E1, E3–E8 chỉ chạy trên macOS Apple Silicon (DL trên MPS), theo `host_policy` trong `configs/run_matrix.csv`; run có n ≥ 3M được phép chạy trên Colab. Runner không ghi đè một run đã hoàn tất. Ước tính thời gian máy: `python -I scripts/bench_epoch.py mlp 1000000` rồi `python -I scripts/estimate_runtime.py`.

E2 (tuning) chạy **chỉ** trên Google Colab: `notebooks/colab_e2.ipynb` (venv Python 3.12 + đúng `requirements.txt`; cần `MyDrive/btl7/btl7.bundle` tạo bằng `git bundle create btl7.bundle --all` và `MyDrive/HIGGS.csv.gz`; mọi bước dừng khi lỗi). Tải `MyDrive/btl7/results` về rồi gộp và kiểm đủ:

```bash
.venv/bin/python -I scripts/merge_results.py <thư_mục_results_tải_về> --experiment E2 --expected-commit <EXPECTED_COMMIT>
.venv/bin/python -I scripts/check_complete.py --experiment E2 --expected-commit <EXPECTED_COMMIT> --config-commit <EXPECTED_COMMIT>
.venv/bin/python -I scripts/aggregate_tuning.py --expected-commit <EXPECTED_COMMIT> --config-commit <EXPECTED_COMMIT>   # -> results/tuning/
```

`--config-commit` (bắt buộc bằng `--expected-commit`) resolve lại bằng code + config tại commit đó trong git worktree tạm.

### Phân tích, hình và báo cáo

```bash
.venv/bin/python -I scripts/analyze_results.py --expected-commit <SHA_E3_E8>   # H1–H5 -> results/analysis/
.venv/bin/python -I scripts/run_probe.py --encoder-commit <SHA_E3_E8>          # E9 -> results/probe/
.venv/bin/python -I scripts/freeze_e10.py --expected-commit <SHA_E3_E8>        # E10: đóng băng lựa chọn (chỉ clean_val), commit file trước bước sau
.venv/bin/python -I scripts/run_error_analysis.py                              # E10 -> results/error_analysis/
.venv/bin/python -I scripts/make_figures.py                                    # -> results/figures/
.venv/bin/python -I scripts/plot_calibration.py                                # E10: biểu đồ hiệu chuẩn + đối chiếu ECE (chỉ đọc calibration.csv, summary.json)
npm ci --prefix report && node report/build_report.js                          # -> report/BaoCao_ChuDe7.docx (mọi số liệu đọc từ results/)
```

**Phạm vi tái lập từ một bản clone:**

- Chạy lại trực tiếp được: bộ kiểm thử, dữ liệu và audit, `repro_check`, E0, từng run riêng lẻ, `make_figures.py`, `plot_calibration.py` và `build_report.js` (ba bước cuối dùng kết quả đã commit trong `results/`). Trên một bản clone mới, bộ kiểm thử đạt toàn bộ (201 đạt, 4 bỏ qua vì cần artifact E1/E2 ngoài Git; `results/env/pytest_public_clone_20261130.json`).
- Bốn bước nghiệm thu và phân tích chính thức (`check_complete`, `analyze_results`, `run_probe`, `freeze_e10` / `run_error_analysis`) cần thêm hai thứ không có trong bản clone:
  - Các artifact lớn (`preds.npz`, `model.*`, `preprocessor.joblib`). Chúng không nằm trong Git (PROJECT_SPEC mục 10.3, hai lớp lưu trữ) mà được sao lưu riêng, kèm danh sách SHA256.
  - Các commit gốc ghi trong trường `git_head` của từng run. Lịch sử Git đã được viết lại sau khi chạy, nên mã commit trong các file kết quả là mã cũ; mã hiện tại tương ứng (cùng logic mã nguồn, chỉ khác câu chữ trong chú thích và tài liệu) nằm ở [docs/COMMIT_MAP.md](docs/COMMIT_MAP.md). Ví dụ: E3–E8 chạy ở `82bd1ab` (gốc), tương ứng `ddc9328` (hiện tại).

## Cấu trúc thư mục

```
Chu_de_BTL.pdf          đề bài
PROJECT_SPEC.md         đặc tả (nguồn chân lý)
config.json             cấu hình toàn cục và các protocol (split, seed, tuning, thống kê, lựa chọn mô hình)
configs/models/         cấu hình + không gian tuning của từng mô hình
configs/experiments/    định nghĩa thực nghiệm E0–E9
configs/run_matrix.csv  ma trận run sinh tự động
configs/legacy/         ghim các run E1 trước hợp đồng complete.json
btl7/                   gói Python: config, data, preprocessing, metrics, models_ml, models_dl, trainer, tuning,
                        runner, artifacts, repro, analysis, probe, error_analysis
scripts/                dữ liệu (download_data, prepare_data, check_leakage, verify_processed), thực nghiệm
                        (run_experiment, repro_check, merge_results, check_complete, aggregate_tuning, bench_epoch,
                        estimate_runtime), phân tích (analyze_results, run_probe, freeze_e10, run_error_analysis,
                        make_figures, plot_calibration)
tests/                  bộ kiểm thử pytest
notebooks/              01_eda.ipynb (EDA), colab_e2.ipynb (tuning E2 trên Colab)
data/DATA_CARD.md       mô tả dữ liệu, toàn vẹn, kết quả audit, dòng trùng
results/
  data_audit/           audit dữ liệu, tập đánh giá sạch, mức nhiễm test theo n
  tuning/               cấu hình tốt nhất của từng nhóm tuning (E2)
  runs/                 metadata từng run (config, metrics, nhật ký huấn luyện, SHA256 artifact)
  analysis/             bảng tổng hợp E3–E8, quyết định H1–H5 (hypotheses.json)
  probe/                linear probe E9 (protocol khóa + phân tích độ nhạy hậu nghiệm)
  frozen/               lựa chọn mô hình E10, commit trước khi đọc dự đoán test
  error_analysis/       phân tích lỗi E10
  figures/, tables/     hình và bảng của báo cáo
  env/                  kiểm thử tái lập, đo tốc độ
report/                 báo cáo (docx, pdf) và script dựng báo cáo build_report.js
docs/                   EXPERIMENT_LOG.md (nhật ký), COMMIT_MAP.md (đối chiếu mã commit)
```
