# Nhật ký thực nghiệm

Ghi theo thứ tự thời gian: lệnh đã chạy, kết quả, sự cố và mọi sai lệch so với PROJECT_SPEC.

## 21/10/2026 — GĐ0: Đặc tả và môi trường

**Phần cứng:** Apple M2, 8 GB RAM, 8 nhân; ổ đĩa trống khoảng 59 GB (86% đã dùng).

**Lệnh đã chạy:**
```bash
git init
/opt/anaconda3/envs/dev/bin/python3 -m venv .venv     # Python 3.12.12, arm64
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install numpy pandas scipy scikit-learn lightgbm torch matplotlib psutil pytest ipykernel nbconvert
make env-check
```

**Phiên bản đã cài** (ghim trong `requirements.txt`): numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.14.1, matplotlib 3.11.2, psutil 7.2.2, pytest 9.1.1, ipykernel 7.4.0, nbconvert 7.17.2. Dung lượng `.venv`: 1,1 GB.

**Kết quả kiểm tra:**
- `torch.backends.mps.is_available()` = True; phép nhân ma trận trên MPS chạy được.
- LightGBM fit được trên dữ liệu ngẫu nhiên (10 cây).

**Sự cố:** import `torch` rồi mới fit LightGBM trong cùng tiến trình gây segfault (exit 139).
- Kiểm tra từng bước:
  - import riêng từng thư viện: OK;
  - LightGBM fit một mình: OK;
  - RandomForest của sklearn sau khi đã import torch: OK;
  - import `lightgbm` trước `torch` rồi fit: OK;
  - LightGBM chạy trong tiến trình con sinh ra từ một tiến trình đã import torch: OK.
- Nguyên nhân: `lib_lightgbm.dylib` link tới `@rpath/libomp.dylib`, trong khi torch mang `torch/lib/libomp.dylib` riêng, nên hai OpenMP runtime xung đột.
- Xử lý: quy tắc thiết kế "mỗi run một tiến trình, tách import torch/lightgbm" (PROJECT_SPEC mục 14, mục 15). `make env-check` import lightgbm trước torch.

## 21/10/2026 — GĐ0: Sửa theo review vòng 1

Không có dữ liệu hay run nào, nên không có số liệu bị ảnh hưởng.

**Lệnh đã chạy:**
```bash
mv "Chủ đề BTL.pdf" Chu_de_BTL.pdf
.venv/bin/python -m pip install --no-deps -e .
make env-check     # mps ok (max|mps-cpu| = 0.00e+00); lightgbm ok; exit 0
make matrix        # 803 run (E0 10, E1 11, E2 152 + 16 tùy chọn, E3 199 + 30 tùy chọn, E4 154, E5 81, E6 18, E7 81, E8 42, E9 9)
make test          # 11 passed
git add ... && git commit   # snapshot GĐ0 (H3)
```

## 21/10/2026 — GĐ0: Sửa 2 High của review vòng 2

3 Medium chưa xử lý vì chưa có nội dung.

```bash
git clone <repo> scratchpad/clone_h1   # tái hiện V2-H1: output run 1 làm tree bẩn
make matrix        # 803 run; E6 = 18 run resnet_mlp (residual on/off × depth 2/4/8 × 3 seed)
make test          # 17 passed
```

## 21/10/2026 — GĐ0: Sửa 3 Medium của review vòng 2



```bash
# tái hiện 3 finding Medium: xác nhận cả 3 finding; CSV hiện tại khớp 803/803
make test          # 25 passed (thêm test_analysis.py: 7, test persisted matrix: 1)
make env-check     # mps ok; lightgbm ok
```

**Sự cố:** khi kiểm chứng R2-M3 trên bản sao, `build_run_matrix.py` nạp `btl7` từ bản cài editable nên ghi lại CSV của dự án gốc. Nội dung không đổi (md5 `3998a8ba…` trước và sau). Đã chạy lại với `PYTHONPATH` trỏ vào bản sao.

## 21/10/2026 — GĐ0: Sửa R3-L1 (review vòng 3)

```bash
make test          # 26 passed (thêm test_spec_version_matches_project_spec)
# kiểm tra ma trận: 803/803, exact_match = True
git commit         # snapshot trước run chính thức đầu tiên
```

## 21/10/2026 — GĐ1: Dữ liệu

**Tải dữ liệu** (server UCI không hỗ trợ Range, đã kiểm bằng request `-r 0-15`: trả về 200 và cả file):
- 16:48: `scripts/download_data.py` (link zip), khoảng 0,3–0,5 MB/s. Dừng lúc 17:23 ở 0,32 GB theo yêu cầu, để chuyển sang link `.gz`.
- 17:24: `curl --retry 5` với link `.gz`. Bị server ngắt 2 lần (`curl: (18) transfer closed with outstanding read data remaining`): lần 1 ở 2.594 MiB / khoảng 2.686 MiB sau 1 giờ 20 phút; lần 2 ở 1.537 MiB sau 1 giờ 15 phút. Dừng lúc khoảng 20:30, khi đã có file từ Colab.
- File được tải trên Colab → Google Drive → trình duyệt. Trình duyệt tự giải nén thành `data/raw/HIGGS.csv` (8.035.497.980 byte; 11.000.000 dòng; 29 trường; SHA256 `9a7cf072…8114815`). **Chờ** SHA256 đối chiếu từ Colab.

**Lệnh:**
```bash
python -I scripts/download_data.py --source-url "...HIGGS.csv.gz (Colab -> Drive -> trình duyệt giải nén)"
python -I scripts/prepare_data.py     # 50 s, RAM cao nhất 1,65 GB; 11.000.000 dòng; 5.829.123 signal; float32_cast_max_ulp 3,7e-9
python -I scripts/check_leakage.py    # 39 s, RAM cao nhất 2,0 GB; 0 HARD FAIL, 3 WARN
make eda                              # notebook 01 chạy hết, 0 cell lỗi
make test                             # 37 passed, 1 skipped (trước khi có dữ liệu thật)
```

**Sự cố và cách xử lý:**
- Chỉ số `inexact_float32_cast` đếm cả sai số ≤ 1 ulp float64 của parser pandas (test dữ liệu giả phát hiện 147/644 giá trị bị đếm, dù float32 vẫn đúng). Đã thay bằng `float32_cast_max_ulp`, kèm test chiều ngược (nguồn float64 cho kết quả > 0,25).
- Chạy thử toàn pipeline trên 30k dòng giả (bản sao trong scratchpad) phát hiện 3 lỗi hiển thị trong audit (thông báo ghi cứng "11M"/"500000"; kiểm tra "trùng trong cùng split" đếm cả nhóm trùng giữa các split). Đã sửa.
- `python -m jupyter nbconvert` gọi `jupyter-nbconvert` đầu tiên trên PATH (thuộc conda env `dev`), nên không thấy gói `btl7`. Lần chạy thử không lộ lỗi này vì có đặt `PYTHONPATH`. Đã sửa: dùng `python -m nbconvert` + kernel `btl7` cài vào `.venv` (`ipykernel install --sys-prefix`).

**Phát hiện:** 274.574 nhóm dòng trùng khít (đối chiếu văn bản raw giống hệt, tính cả nhãn), 100% nhãn background. 4,55% dòng test có bản sao trong train_pool; 4,57% dòng val cũng vậy. Cách xử lý chờ duyệt.

## 21/10/2026 — GĐ1: Đối chiếu nguồn (phần 1/2)

Output Colab (người dùng gửi): `HIGGS.csv.gz` 2.816.407.858 byte (khớp UCI), SHA256 `ea302c18…e593b698`, tải 4 phút 45 giây ở 8,44 MB/s. Đã ghi vào `config.json` → `dataset.raw_sha256`. Còn chờ SHA256 của nội dung giải nén để nối bản `.gz` với `data/raw/HIGGS.csv` local (`9a7cf072…8114815`).

## 21/10/2026 — GĐ1: Sửa theo review GĐ1

```bash
# chạy thử (bản sao scratchpad, 30k dòng giả có bộ ba/cặp/trùng trong test): tham chiếu đúng -> PASS; sai -> download dừng, prepare từ chối, audit FAIL
python -I scripts/download_data.py --source-url "..."   # CẢNH BÁO: chưa có sha256 tham chiếu cho HIGGS.csv
python -I scripts/prepare_data.py --allow-unverified    # 71 s, RAM cao nhất 1,39 GB; thêm clean_val_idx/clean_test_idx
python -I scripts/check_leakage.py                      # 65 s, RAM cao nhất 1,66 GB; HARD FAIL 1 (danh tính nguồn, đúng thiết kế), WARN 2
make eda                                                # 9 cell, 0 lỗi
make test
```
clean_val = 477.163, clean_test = 476.089; bảng nhiễm theo (n, seed) khớp số tính độc lập (kiểm chéo).

## 21/10/2026 — GĐ1: Đối chiếu nguồn (phần 2/2), cổng nghiệm thu đạt

Output Colab (người dùng gửi): `gzip -t` OK; `sha256sum HIGGS.csv.gz` = `ea302c18…e593b698`; `gunzip -c | wc -c` = 8035497980; `gunzip -c | sha256sum` = `9a7cf07203c2e348a261920a80179e42024b8c43cc6e39d4c42a7b0aa8114815`, bằng SHA256 của `data/raw/HIGGS.csv`.

```bash
python -I scripts/download_data.py --source-url "..."   # reference_sha256_verified: true
python -I scripts/prepare_data.py                       # không cần --allow-unverified
python -I scripts/check_leakage.py                      # 0 HARD FAIL, 2 WARN (dòng trùng, đã xử lý bằng phương án C)
make eda
```

## 21/10/2026 — GĐ1: Sửa theo re-review (R5)

```bash
python -I scripts/prepare_data.py     # mặc định (không cờ): 100 s, RAM cao nhất 1,32 GB; metadata.source.verified = true; feature_schema_sha256 05f7956e…
python -I scripts/check_leakage.py    # 65 s, RAM cao nhất 1,64 GB; exit 0; 0 HARD FAIL (thêm kiểm tra schema 28 cột), 2 WARN (dòng trùng)
make eda                              # 9 cell, execution_count 1-9, 0 lỗi
make test                             # 51 passed
```
SHA256 của X, y, row_hash, clean_val_idx, clean_test_idx không đổi so với các lần sinh trước.

## 22/10/2026 — GĐ1: Sửa phần sót R5-H2, commit snapshot

Sửa 4 chuỗi "val" mơ hồ trong config; thêm test quét mọi chuỗi config (`make test`: 52 passed). Commit snapshot GĐ1 sau khi reviewer xác nhận.

## 22/10/2026 — GĐ2: Code lõi, runner, test, E0 smoke, kiểm thử tái lập

**Module mới:** `btl7/metrics.py`, `preprocessing.py`, `tuning.py`, `models_ml.py`, `models_dl.py`, `trainer.py`, `runner.py`; `scripts/run_experiment.py`, `scripts/repro_check.py`. Chi tiết quyết định: PROJECT_SPEC mục 15 (22/10).

**Đính chính kết luận GĐ0 về OpenMP.** Mục "Sự cố" của GĐ0 ghi "import `lightgbm` trước `torch` rồi fit: OK". Điều đó đúng với fit LightGBM, nhưng kết luận rút ra ("import lightgbm trước là an toàn") là **sai**: khi viết test GĐ2, huấn luyện torch đa luồng bị crash trong tiến trình đã nạp lightgbm. Probe (scratchpad, mỗi tổ hợp 3 lần, mỗi lần một tiến trình `python -I`; exit code):

| Tổ hợp | Exit code |
|---|---|
| chỉ torch, huấn luyện 8 luồng | 0, 0, 0 |
| chỉ lightgbm, fit | 0, 0, 0 |
| import lightgbm → torch; huấn luyện torch 8 luồng | −11, −11, −11 |
| import torch → lightgbm; huấn luyện torch 8 luồng | 0, 0, 0 |
| import lightgbm → torch; huấn luyện torch 1 luồng | 0, 0, 0 |
| import lightgbm → torch; fit LightGBM | 0, 0, 0 |
| import torch → lightgbm; fit LightGBM | −11, −11, −11 |
| import sklearn → torch; huấn luyện torch 8 luồng | 0, 0, 0 |

Kết luận: thư viện import **sau** crash khi chạy song song OpenMP; không thứ tự nào an toàn cho cả hai. Xử lý: test LightGBM chuyển sang `tests/lightgbm_cases.py`, chạy bằng subprocess; `tests/conftest.py` làm phiên pytest thất bại nếu cả hai cùng được nạp (đã chứng minh bằng một file probe tạm import cả hai: pytest "1 passed" nhưng exit 1); test tách import theo họ module; runner import lười theo họ mô hình.

**Lệnh đã chạy:**
```bash
make test                                         # 91 passed
python -I scripts/repro_check.py lightgbm         # passed
python -I scripts/repro_check.py dl               # passed (20 epoch)
python -I scripts/run_experiment.py --experiment E0   # 10/10 ok, 3 phút 16 giây (lần chạy cuối, trên code cuối cùng)
python -I scripts/run_experiment.py --run-id E0/lightgbm/all/none/default/n1000/seed0   # status skipped (trùng config_hash)
```
E0 chạy 2 lần; lần đầu runner/config bị sửa giữa chừng (thêm kiểm tra schema, ngoại lệ tuning, `spec_version` 0.8), nên kết quả lần đầu đã bị xóa và chạy lại toàn bộ.

**Kiểm thử tái lập** (n = 10.000, seed 0, HP mặc định, đánh giá trên clean_val; `results/env/repro_check_{dl,lightgbm}.json`):

| Mô hình | CPU vs CPU: max \|Δ pred\| / \|Δ AUC\| | MPS vs MPS | MPS vs CPU: \|Δ AUC\| (best epoch) |
|---|---|---|---|
| LightGBM (best_iteration 132 cả 2 lần) | 0 / 0 | — | — |
| MLP (≤ 20 epoch) | 0 / 0 | 0 / 0 | 0,00072 (MPS 12, CPU 15) |
| ResNet-MLP (≤ 20 epoch) | 0 / 0 | 0 / 0 | 0,00107 (MPS 12, CPU 14) |

MPS vs CPU có max \|Δ pred\| 0,76–0,78 vì hai thiết bị chọn checkpoint ở epoch khác nhau; đây là độ lệch theo thiết bị, không phải giữa các lần chạy.

**E0 smoke** (không chính thức, code chưa commit; HP mặc định; seed 0; `results/runs/E0/`):

| Mô hình | n | AUC clean_val | AUC clean_test | AUC test gốc | best epoch/iter | fit (s) | RSS đỉnh (GB) | MPS đỉnh (GB) |
|---|---|---|---|---|---|---|---|---|
| logreg | 1.000 | 0,6707 | 0,6694 | 0,6698 | — | 0,1 | 0,57 | — |
| logreg | 10.000 | 0,6837 | 0,6828 | 0,6832 | — | 0,1 | 0,70 | — |
| random_forest | 1.000 | 0,7150 | 0,7150 | 0,7150 | — | 0,3 | 0,49 | — |
| random_forest | 10.000 | 0,7683 | 0,7690 | 0,7688 | — | 0,5 | 0,62 | — |
| lightgbm | 1.000 | 0,7493 | 0,7495 | 0,7492 | 86 | 3,3 | 0,45 | — |
| lightgbm | 10.000 | 0,7879 | 0,7885 | 0,7883 | 132 | 6,5 | 0,63 | — |
| mlp (MPS) | 1.000 | 0,6691 | 0,6696 | 0,6697 | 4 | 17,7 | 0,85 | 1,33 |
| mlp (MPS) | 10.000 | 0,7337 | 0,7338 | 0,7340 | 6 | 24,5 | 1,00 | 1,33 |
| resnet_mlp (MPS) | 1.000 | 0,6780 | 0,6781 | 0,6783 | 5 | 27,2 | 0,98 | 1,25 |
| resnet_mlp (MPS) | 10.000 | 0,7540 | 0,7539 | 0,7539 | 12 | 53,6 | 1,04 | 1,25 |

Kiểm tra đầu ra: AUC tính lại độc lập bằng `sklearn.metrics.roc_auc_score` từ `preds.npz` + mặt nạ khớp `metrics.json` (< 1e-9) ở cả 10 run và 3 tập; sha256 trong `artifacts.json` khớp file thật. Số E0 chỉ để kiểm tra pipeline (HP chưa tune, 1 seed), **không dùng cho kết luận**. Ghi chú: thời gian fit DL ở n nhỏ chủ yếu là đánh giá clean_val (477.163 dòng) sau mỗi epoch, đúng định nghĩa `benchmark.fit_seconds`; MLP dừng sớm (best epoch 4–6) ở n nhỏ.

## 22/10/2026 — GĐ2: Sửa theo review R6



```bash
python -O scratchpad/r6_repro.py                      # trước sửa: tái hiện H1, M1, M2; sau sửa: cả 3 bị từ chối
python -O - < lệnh tái hiện R6-H1           # exit 1, RuntimeError
python -I scripts/repro_check.py dl --max-epochs 21   # exit 2
make test                                             # 103 passed
python -I scripts/run_experiment.py --experiment E0   # 10/10 ok (config_hash đổi do determinism.repro_test.max_epochs)
python -I scripts/repro_check.py dl                   # passed; results trùng khít lần trước
python -I scripts/repro_check.py lightgbm             # passed; results trùng khít lần trước
```
E0 chạy lại: mọi metric của 10 run trùng khít lần trước (max |Δ| = 0); chỉ `selection.early_stopping_metric` và `checkpoint_rule` (mới) thay đổi.

## 23/10/2026 — GĐ2: Sửa theo re-review R7

```bash
BTL7_HOST=colab pytest -q tests/test_runner.py::test_e1_warmup_uses_rules_of_warmup_n   # trước sửa: FAILED (host)
# bản sao scratchpad không có data/processed: trước sửa 10 failed; sau sửa 102 passed, 2 skipped (BTL7_HOST=colab)
make test                                    # 104 passed
BTL7_HOST=colab .venv/bin/python -m pytest -q   # 104 passed
python -I scripts/run_experiment.py --run-id E0/{logreg,mlp}/all/standard/default/n1000/seed0   # chạy lại: metric trùng khít
```

## 23/10/2026 — GĐ2: Snapshot `c3b2bf1`, E1 pilot thời gian và RAM

Reviewer xác nhận đóng R7-L1. Commit `c3b2bf1`; `git_code_state` → `git_dirty = False`, `dirty_files = []`.

```bash
make pilot                        # 14:38:28 -> 17:26:05 (2 giờ 48 phút); 11/11 run ok, 0 lỗi; exit 0
python -I scripts/summarize_e1.py # -> results/tables/e1_pilot.csv
```
Mọi run: `host = local_m2`, `git_head = c3b2bf1`, `git_dirty = False`. HP mặc định, seed 0, F_all. Điều kiện đo: swap của máy dùng khoảng 4,2–4,8 GB trong suốt E1 (ứng dụng khác đang mở), nên thời gian ở 3M có thể bị nhiễu.

| Mô hình | n | fit median (min–max), s | dự đoán, s/100k | RSS đỉnh, GB | MPS đỉnh, GB | best / đã chạy / tối đa | AUC clean_test |
|---|---|---|---|---|---|---|---|
| LightGBM | 100k | 19,3 (19,3–19,5) | 0,64 | 1,24 | — | vòng 246 | 0,8164 |
| LightGBM | 1M | 151,8 (131,9–152,8) | 3,17 | 1,14 | — | vòng 1818 | 0,8380 |
| LightGBM | 3M | 667,7 (608,6–678,3) | 8,68 | 1,47 | — | vòng 4069 (giới hạn 5000) | 0,8466 |
| RF | 100k | 7,1 (6,7–7,6) | 0,29 | 1,59 | — | 200 cây | 0,7919 |
| RF | 1M | 110,0 (108,3–111,4) | 0,50 | 2,66 | — | 200 cây | 0,8089 |
| MLP | 100k | 64,4 (64,2–65,4) | 0,22 | 1,52 | 1,34 | 15 / 35 / 200 | 0,8116 |
| MLP | 1M | 271,6 (270,1–315,5) | 0,14 | 2,10 | 1,34 | 33 / 43 / 100 | 0,8506 |
| MLP | 3M | 622,7 (525,3–667,0) | 0,19 | 2,64 | 1,34 | **30 / 30 / 30** | 0,8627 |
| ResNet-MLP | 100k | 88,3 (87,5–94,0) | 0,27 | 1,90 | 1,26 | 15 / 35 / 200 | 0,8192 |
| ResNet-MLP | 1M | 406,0 (395,6–421,9) | 0,21 | 2,17 | 1,26 | 29 / 39 / 100 | 0,8535 |
| ResNet-MLP | 3M | 759,0 (684,3–837,2) | 0,20 | 2,68 | 1,25 | **30 / 30 / 30** | 0,8674 |

**Nhận xét (chỉ từ số đo trên):** (1) MLP và ResNet-MLP ở 3M có best epoch = `max_epochs` = 30, tức vẫn cải thiện khi bị dừng bởi giới hạn số epoch; LightGBM 3M dừng ở vòng 4069, gần `num_boost_round_max` = 5000. (2) RSS đỉnh lớn nhất 2,68 GB (ResNet-MLP 3M), dưới ngân sách 6 GB. (3) Độ lệch thời gian giữa 3 lần đo ở 3M tới 27% (MLP), 22% (ResNet-MLP). Số liệu chỉ để ra điểm quyết định, không dùng cho kết luận Q1.

## 26/10/2026 — Điểm quyết định sau E1

Người dùng chọn **(a)**: giữ nguyên `max_epochs` = 30 (DL, n > 1M) và `num_boost_round_max` = 5000 (LightGBM). Cùng với đó: giữ n_max = 10M, không cắt giảm. Ghi vào PROJECT_SPEC mục 11 và 15. Hệ quả: Q1 trình bày là so sánh dưới ngân sách huấn luyện cố định; bảng E3/E4 báo kèm số run bị giới hạn ràng buộc. Không có config nào thay đổi.

## 26/10/2026 — Chuẩn bị chạy E2 trên Colab (phương án 2)

Người dùng chọn chạy toàn bộ E2 trên Colab. Phát hiện khi chuẩn bị: `compute.local_device_preference = [mps, cpu]` và trainer không có nhánh CUDA, nên trên Colab DL sẽ chạy bằng CPU (ảnh hưởng cả phương án C cho n ≥ 3M). Thay đổi: hỗ trợ CUDA (seed, tất định, `CUBLAS_WORKSPACE_CONFIG`, đồng bộ khi đo giờ, `peak_cuda_max_allocated_gb`); `host_policy` E2 = local_or_colab (168 dòng ma trận, các thực nghiệm khác không đổi); `assert_single_host`; `--sync-dir`; `scripts/merge_results.py`, `scripts/verify_processed.py`; `results/data_audit/processed_checksums.json` (bản sao `data/processed/checksums.json`); `notebooks/colab_e2.ipynb`.

```bash
make matrix                                   # 803 run; chỉ host_policy của 168 dòng E2 đổi
python -I scripts/verify_processed.py         # local: PASS (12 file)
make test                                     # 110 passed
python -I scripts/run_experiment.py --run-id E0/{mlp/all/standard,lightgbm/all/none}/default/n1000/seed0
```
Hai run E0 chạy lại (config_hash đổi vì `determinism.torch_cuda`): metric trùng khít lần trước (max |Δ| = 0), best epoch/iteration không đổi, DL vẫn chạy trên MPS. Chưa chạy gì trên Colab.

## 26/10/2026 — Sửa theo review R8 (Colab E2)

Người dùng báo Colab chạy Python 3.13.16 → notebook dùng venv Python 3.12 + đúng `requirements.txt` (torch 2.14.1 CUDA).

```bash
make matrix                                   # E2: host_policy = colab_only (168 dòng)
make test                                     # 133 passed
python -I scripts/verify_processed.py         # PASS
python -I scripts/run_experiment.py --run-id E0/{mlp/all/standard,lightgbm/all/none}/default/n1000/seed0   # ok, rồi skipped
```
Hai run E0 cũ được chuyển ra scratchpad trước khi chạy lại (runner không tự xóa run có `metrics.json`). Metric mới trùng khít bản cũ. Một lần thử chạy lại E1 trên code bẩn bị cổng code sạch chặn (dòng `error` trong manifest); thư mục E1 không bị đụng tới.

## 26/10/2026 — Sửa theo re-review R9

```bash
python -I scripts/grandfather_legacy.py --experiment E1 --git-head c3b2bf1089149c2fb0d2e03a7f2fc6001e6d3a9b   # ghim 11 run
python -I scripts/check_complete.py --experiment E1      # 11/11 hop le
make test                                                # 145 passed
python -I scripts/run_experiment.py --run-id E0/{mlp/all/standard,lightgbm/all/none}/default/n1000/seed0      # skipped
```
Không có run nào được chạy lại; E1 không bị sửa.

## 27/10/2026 — Sửa theo re-review R10 (trước commit)

```bash
# snapshot dung theo noi dung Git se commit (git ls-files --cached --others --exclude-standard)
pytest -q   # truoc sua: 1 failed, 141 passed, 3 skipped; sau sua: 161 passed, 4 skipped
make test   # workspace day du: 165 passed
python -I scripts/check_complete.py --experiment E1                                   # 11/11
python -I scripts/run_experiment.py --run-id E0/{mlp/all/standard,lightgbm/all/none}/default/n1000/seed0   # ok, roi skipped
```
Hai run E0 (hợp đồng R8, thiếu `fingerprint_version`) được chuyển ra scratchpad và chạy lại; metric trùng khít.

## 27/10/2026 — Sao lưu E1 và sửa theo re-review R11

Tạo `E1_artifact_store.zip` (scratchpad của phiên): 27 file lớn E1 (`preds.npz`, `model.*`, `preprocessor.joblib`), 224 MB, lưu nguyên (zip `-0`), kèm `results/runs/E1_artifact_store_sha256.txt`; `unzip -t` không lỗi; giải nén thử 27/27 khớp SHA256. Upload lên `MyDrive/btl7/artifact_store/` do người dùng làm; **chưa xác nhận**.

```bash
make test                                                # 173 passed
# snapshot dung noi dung Git: 169 passed, 4 skipped
python -I scripts/check_complete.py --experiment E1      # 11/11
python -I scripts/run_experiment.py --run-id E0/{mlp/all/standard,lightgbm/all/none}/default/n1000/seed0   # skipped
```

27/10/2026: người dùng báo đã upload `E1_artifact_store.zip` lên `MyDrive/btl7/artifact_store/`. Chưa đối chiếu SHA256 của bản trên Drive (bản local đã kiểm 27/27); đối chiếu khi phục hồi bằng `results/runs/E1_artifact_store_sha256.txt` trong zip.

## 27/10/2026 — Commit snapshot GĐ3 và tạo bundle cho Colab

Reviewer xác nhận đóng R11. Commit `94574c9f9a36363ae0cdf72350648b300f771800` (109 file, không có artifact lớn); `git_code_state` → `git_dirty = False`, `dirty_files = []`.

```bash
git bundle create btl7.bundle --all     # 1,2 MB; sha256 ecfb518620c7768b0ccdb1de206f100ebd28adb0de7f75da19f749571cd0b765
git bundle verify btl7.bundle           # complete history
git clone btl7.bundle <tam> && git checkout 94574c9f…   # HEAD đúng, 0 file thay đổi, git_dirty False
pytest -q   (trên bản clone từ bundle)  # 169 passed, 4 skipped (đúng 4 skip dự kiến)
```

## 07/11/2026 — Trạng thái E2 (Colab) và cắt giảm phạm vi

**E2 trên Colab** (commit `94574c9`, T4, `--sync-dir MyDrive/btl7`; nhiều phiên do ngắt kết nối và hết Compute Units). Đọc từ output của notebook lưu trong VS Code (phiên cuối; bản có output được sao lưu ngoài repo trước khi khôi phục notebook):
- Phiên cuối: 134 run `skipped` (đã hoàn tất ở phiên trước, lấy về từ Drive), 12 run `ok` (`mlp/low/standard/n1000000` trial 02–13), 4 run lỗi, 1 run bị ngắt.
- **4 run lỗi** `E2/mlp/all/standard/trial_12..15/n1000000/seed2026`: `RuntimeError: nhom tuning da co run tren runtime/commit khac` — trial 00–11 của nhóm chạy trên runtime fingerprint `9ef500f3…`, phiên cuối có fingerprint `9d35c8c8…` (cùng commit). Cổng một-runtime-mỗi-nhóm (mục 10.3) hoạt động đúng thiết kế.
- **Bị ngắt:** `E2/mlp/low/standard/trial_14/n1000000/seed2026` (đang chạy); `trial_15` chưa chạy.
- Ước tính 146/152 run hoàn tất; **chưa xác nhận** — cần tải `MyDrive/btl7/results` về và chạy `merge_results.py` + `check_complete.py --expected-commit 94574c9f…`.

**Cắt giảm phạm vi** (người dùng quyết định; PROJECT_SPEC 0.9, mục 11): ngoại suy từ E0/E1 cho phần còn lại trên M2 khoảng 38 giờ máy nếu giữ nguyên, không kịp 10/11. Áp dụng: E3/E4 bỏ 10M; E5 chỉ baseline + optimizer + regularization; E7 bỏ 1M; E8 chuyển về 100k; không chạy phần tùy chọn. `make matrix`: 710 dòng; E3 187, E4 130, E5 51, E6 18, E7 54, E8 42, E9 9 (E0, E1, E2, E6, E9 không đổi; mọi dòng còn lại giữ nguyên nội dung — đối chiếu với bản ma trận trước khi sửa). Ngoại suy còn khoảng 16 giờ máy (E3 4,7; E4 3,9; E5 4,1; E6 2,1; E7 0,4; E8 0,6), sai số lớn vì HP tuned có thể khác HP mặc định của E1.

```bash
make matrix          # Da ghi 710 run vao configs/run_matrix.csv
make test            # 174 passed (them test override batch_norm/init ngoai ma tran)
git diff --check     # sach
```

Notebook `colab_e2.ipynb`: cell clone thêm `os.chdir("/content")` trước `rm -rf WORK` (lỗi "Unable to read current working directory" khi chạy lại cell). Không ảnh hưởng các run E2 đã có: notebook chỉ điều phối, code chạy được clone từ bundle ở commit `94574c9`.

**Ngân sách tuning thiếu** (người dùng chọn 07/11, thay vì chạy lại trọn 2 nhóm trên một runtime hoặc thử lại Colab): 6 run trên được ghi vào `config.json` → `tuning.budget_exceptions.runs` kèm lý do. `mlp/all/n1M` chọn HP trên trial 0–11 (12/16); `mlp/low/n1M` trên trial 0–13 (14/16). Thêm:
- `scripts/check_complete.py`: run miễn trừ báo riêng (`MIEN TRU`), FAIL nếu lại có thư mục; `--config-commit <sha>` resolve lại bằng `config.json` + `configs/models/*.json` tại commit đó (vì `config_hash` chứa `spec_version`, đã lên 0.9), yêu cầu file thực nghiệm và dòng ma trận của experiment giống hệt commit đó.
- `scripts/aggregate_tuning.py` + `btl7.tuning.summarize_group`: gộp E2 → `results/tuning/<model>/<fs>/n<anchor>.json`, `results/tables/e2_tuning_summary.csv`.

```bash
make test                                                     # 182 passed
python -I scripts/check_complete.py --experiment E2 --expected-commit 94574c9f… --config-commit 94574c9f…
#   -> 6 dòng MIEN TRU; "E2: 0/146 run hop le (+6 mien tru ...)" (chưa tải kết quả Colab về)
python -I scripts/aggregate_tuning.py --expected-commit 94574c9f… --config-commit 94574c9f…
#   -> "Dung: E2 chua hoan tat / khong hop le" (đúng: chưa có run), không ghi file
```

### 07/11 — Gộp E2, nghiệm thu, gộp tuning

Người dùng tải `MyDrive/btl7/results` về `~/Downloads/results` (146 thư mục run E2; manifest 166 dòng: 146 `ok` ở commit `94574c9`, 20 `error` = 4 trial `mlp/all/n1M` 12–15 × 5 phiên Colab, cùng lỗi cổng một-runtime; không có lỗi khác).

```bash
C=94574c9f9a36363ae0cdf72350648b300f771800
python -I scripts/merge_results.py ~/Downloads/results --experiment E2 --expected-commit $C
#   copied 146, rejected 0, conflicts 0, manifest_rows_added 166
python -I scripts/check_complete.py --experiment E2 --expected-commit $C --config-commit $C
#   lần 1: 100/146 — 46 run "config_hash != gia tri resolve lai"
```

Nguyên nhân 46 run lệch: HP lấy mẫu loguniform (`np.exp`/`np.log`) khác vài ulp giữa libm Linux (Colab) và macOS — chỉ ở `lambda_l2` (24), `lr` (14), `learning_rate` (12), `weight_decay` (9); sai khác tương đối tối đa 1,79e-15; 0 khác biệt nào khác (đối chiếu từng trường config đã lưu với config resolve lại). Sửa: `check_complete.py` chấp nhận khi config bằng nhau ngoại trừ số thực lệch tương đối ≤ 1e-12, báo riêng (test `test_float_tolerance_only_for_floats`).

```bash
python -I scripts/check_complete.py --experiment E2 --expected-commit $C --config-commit $C
#   E2: 146/146 run hop le (+6 mien tru, config.json -> tuning.budget_exceptions)
python -I scripts/aggregate_tuning.py --expected-commit $C --config-commit $C      # exit 0
```

`results/tables/e2_tuning_summary.csv` (clean_val AUC của trial tốt nhất):

| Mô hình | F | anchor | trial dùng | trial tốt nhất | clean_val AUC |
|---|---|---|---|---|---|
| LightGBM | all | 10k / 1M | 16/16 / 16/16 | 7 / 13 | 0,79343 / 0,83974 |
| LightGBM | low | 1M | 16/16 | 13 | 0,76936 (best iteration = 5000 = giới hạn) |
| LR | all | 10k / 1M | 4/4 / 4/4 | 3 / 3 (C = 10) | 0,68005 / 0,68467 |
| MLP | all | 10k / 1M | 16/16 / **12/16** | 9 / 4 | 0,76118 / 0,85552 |
| MLP | low | 1M | **14/16** | 4 | 0,82185 |
| RF | all | 10k / 1M | 8/8 / 8/8 | 3 / 3 | 0,77544 / 0,81559 |
| ResNet-MLP | all | 10k / 1M | 16/16 / 16/16 | 11 / 8 | 0,77168 / 0,85678 |

Báo cáo tái lập Colab (phiên cuối, runtime `9d35c8c8`) chép vào `results/env/repro_check_{dl,lightgbm}_colab.json`: passed; cpu_vs_cpu và cuda_vs_cuda = 0; cuda_vs_cpu |ΔAUC| = 0,00092 (MLP), 0,00221 (ResNet-MLP) — chỉ báo cáo.

### 07/11 — Ước tính lại thời gian và cắt giảm S1

HP tuned nặng hơn HP mặc định của E1 (trên Colab, fit trial tốt nhất / trial 0 ở anchor 1M: MLP 12×, ResNet-MLP 5,8×, RF 2,5×, LightGBM 1,8×). Đo trên M2 (script đo ngoài repo, không ghi `results/`): MLP tuned n = 1M = **32,8 giây/epoch** (2 epoch, MPS). Ngoại suy 482 run còn lại ≈ 90 giờ máy (E5 ≈ 42 giờ). Người dùng chọn **S1**: E3 seed 3–4 chỉ ở n ≤ 10k; E4 seed 0–2; E5, E6 về n = 100k → 390 run, ≈ 35 giờ máy. `make matrix`: E3 147, E4 78, E5 51, E6 18, E7 54, E8 42, E9 9; E0/E1/E2/E7/E8/E9 không đổi; E3 chỉ đổi cột `block`. `make test`: 183 passed.

### 07/11 — Sửa theo review GD3-E2

**Đính chính mục trên:** số 32,8 giây/epoch là phép đo thăm dò (2 epoch, tính cả khởi tạo, không lưu); các số 90 h / 35 h tính từ nó. Đo lại bằng `scripts/bench_epoch.py mlp 1000000` (s/epoch = (t3 − t1)/2): **45,4** và **59,3** giây/epoch (máy đang mở VS Code, R, Safari, Zalo; swap 8,7 GB; load average khoảng 7,9). `scripts/estimate_runtime.py` (tái hiện được, giả định ghi trong `results/tables/runtime_estimate_summary.json`): 390 run E3–E8 ≈ **38,5 / 41,3 / 44,2 giờ** máy (min / median / max). Phần nặng nhất: E4 MLP 1M (9 run ≈ 11,7 h), E3 MLP 3M (≈ 4,3 h), E3 MLP 1M (≈ 3,9 h).

```bash
pytest -q                                            # 190 passed
C=94574c9f9a36363ae0cdf72350648b300f771800
python -I scripts/check_complete.py --experiment E2 --expected-commit $C --config-commit $C   # 146/146 (+6 mien tru); 46 run dung sai float
python -I scripts/aggregate_tuning.py --expected-commit $C --config-commit $C                 # x2: exit 0, 13 output khong doi
make matrix                                          # trung byte
```

## 07/11/2026 — Commit GĐ3 và khởi chạy E3–E8 trên M2

Người dùng cho bắt đầu ngay (không chờ re-review bản sửa GD3-E2; re-review chạy song song). Commit `82bd1abde8fd5abfa8eb40b2bc5fd795ca388b4b` (1042 file; chỉ metadata run, không có artifact lớn); `git_code_state` → `git_dirty = False`.

**Chạy trong worktree riêng** để cây code luôn sạch suốt khoảng 40 giờ (mọi run chính thức kiểm `git_dirty`; VS Code từng tự lưu output vào `notebooks/colab_e2.ipynb`, và E9/phân tích cần viết code song song):

```bash
git worktree add --detach ../BTL_Chu_de_7_RUN 82bd1ab
ln -s <MASTER>/data/processed ../BTL_Chu_de_7_RUN/data/processed
cp -a .venv ../BTL_Chu_de_7_RUN/.venv     # sửa MAPPING của finder editable -> ../BTL_Chu_de_7_RUN/btl7
# kiểm: btl7.__file__ và ROOT trong RUN; git_dirty False; pytest trong RUN: 186 passed, 4 skipped (cần preds E1/E2)
cd ../BTL_Chu_de_7_RUN && nohup caffeinate -ims sh -c 'for e in E3 E4 E7 E8 E5 E6; do ...run_experiment.py --experiment $e; done' > run_e3_e8.log 2>&1 &
```

Bắt đầu 07/11 khoảng 17:50 (giờ máy), cắm sạc. Run đầu `E3/logreg/all/standard/tuned/n1000/seed0`: `validate_run(..., 82bd1ab)` hợp lệ; manifest `ok`, `git_dirty False`, host `local_m2`. Kết quả nằm trong `../BTL_Chu_de_7_RUN/results`; gộp về repo chính bằng `merge_results.py ../BTL_Chu_de_7_RUN/results --experiment <EX> --expected-commit 82bd1ab…` (có thể gộp từng phần khi một experiment xong). E9 (probe) chưa có code (`btl7/probe.py`), viết sau ở repo chính.

### Theo dõi 07/11/2026 18:14:50 +0700

Chạy các lệnh theo dõi trong worktree RUN (`grep '^=== '`, dòng tiến độ cuối, đếm `Traceback`, kiểm manifest và tiến trình). E3 đang chạy; lúc lấy mốc đầu là `[43/147] E3/mlp/all/standard/tuned/n10000/seed2`, sau đó log đã sang `[44/147] .../seed3`. Manifest có **43 E3 `ok`, 0 E3 non-ok**; `Traceback` = **0**. Các dòng `error` mà lệnh tổng quát in ra đều là 20 lỗi E2 lịch sử đã ghi nhận, không phải lỗi E3. Tiến trình điều phối E3 và `caffeinate` còn hoạt động.

## 09/11/2026 — Sự cố tiến trình E5 và gộp E3, E4, E7, E8

**Sự cố:** khoảng 01:10 ngày 09/11, toàn bộ nhóm tiến trình chạy (vòng lặp shell, `caffeinate`, run `E5/.../opt_momentum_lr0.01/n100000/seed1`) bị kill cùng lúc; không có Traceback trong log, máy không khởi động lại (uptime 72 ngày). Nhiều khả năng do phiên VS Code chứa tiến trình bị đóng (`nohup` chỉ chặn SIGHUP). Đã xong trước đó: E3, E4, E7, E8 (exit 0) và 13/51 run E5. Run dở để lại `.seed1.inprogress` (runner làm lại).

**Chạy lại** 09/11 khoảng 07:36, tách session (cha = launchd) để không phụ thuộc phiên editor:

```bash
cd ../BTL_Chu_de_7_RUN
perl -e 'use POSIX qw(setsid); exit 1 if fork; setsid(); exec @ARGV' /bin/sh -c 'exec nohup caffeinate -ims sh -c "for e in E5 E6; do ...run_experiment.py --experiment $e; done" >> run_e3_e8.log 2>&1 < /dev/null'
```
Code RUN vẫn sạch ở `82bd1ab` trước khi chạy lại; các run E5 đã xong được `skipped`.

**Gộp và nghiệm thu** (repo chính, `C = 82bd1ab…`):

```bash
python -I scripts/merge_results.py ../BTL_Chu_de_7_RUN/results --experiment EX --expected-commit $C
python -I scripts/check_complete.py --experiment EX --expected-commit $C --config-commit $C
# E3: copied 147, rejected 0, conflicts 0 -> 147/147 hop le
# E4: copied 78 -> 78/78; E7: copied 54 -> 54/54; E8: copied 42 -> 42/42
```

### 09/11 — Gộp và nghiệm thu E5, E6

Vòng chạy lại xong: E5 09:53 (exit 0), E6 11:15 (exit 0); 0 Traceback. Tổng E3–E8: 390/390 run hoàn tất @ `82bd1ab`.

```bash
python -I scripts/merge_results.py ../BTL_Chu_de_7_RUN/results --experiment E5 --expected-commit $C   # copied 51, rejected 0
python -I scripts/check_complete.py --experiment E5 --expected-commit $C --config-commit $C           # 51/51 hop le
# E6: copied 18 -> 18/18 hop le
```

### 09/11 — E9 linear probe: lần chạy theo protocol gốc và bản sửa

```bash
python -I scripts/run_probe.py --encoder-commit 82bd1ab… --threads 8      # code @ 603211d, 1 phút 30 giây
```
Mean R² test (7 đặc trưng high-level): trained 0,2947 / 0,2940 / 0,2957 (seed 0/1/2); random_init 0,2552 / **−0,4145** / 0,2484; raw_input 0,2336 / 0,2330 / 0,2321. H4: so raw_input d = 0,0619 [0,0582; 0,0655]; so random_init CI [−0,69; 1,22] do seed 1 → không xác nhận.

Chẩn đoán: random_init seed 1 có R² âm cả trên probe_val với mọi α (α chọn = 0,001); biểu diễn ngẫu nhiên có 171–209 cột sd = 0 và 116–129 cột khác 0 ở < 0,1% dòng probe_train (sd ~1e-6–1e-8); encoder đã huấn luyện chỉ có 10–18 cột như vậy. StandardScaler phóng các cột gần chết lên ~1e7 ở val/test. Output gốc giữ ở `results/probe/as_specified/`. Sửa `btl7/probe.py`: `informative_columns` (bỏ cột khác 0 ở < 0,1% dòng probe_train hoặc sd = 0; chỉ dựa trên probe_train; như nhau cho cả 3 biểu diễn), test `test_rarely_active_column_is_dropped_and_cannot_explode`; PROJECT_SPEC mục 6.3.

### 09/11 — Phân tích chính thức, E10

```bash
python -I scripts/analyze_results.py --expected-commit 82bd1ab…   # gate E3–E8 đạt; H1 True, H2 True, H3 xac_nhan_tham_do, H4 True, H5 True
python -I scripts/make_figures.py
python -I scripts/freeze_e10.py --expected-commit 82bd1ab…        # LightGBM vs ResNet-MLP (clean_val 0,8619 > MLP), n = 3M, seed 0; ngưỡng ensemble 0,4691
git commit results/frozen/e10_selection.json                       # 2679019, TRƯỚC khi đọc preds_test
python -I scripts/run_error_analysis.py                            # 2 phút 49 giây
```
E10 (clean_test): LightGBM AUC 0,8462, ResNet-MLP 0,8620, ensemble 0,5/0,5 0,8594; bootstrap theo dòng AUC(DL) − AUC(GBDT) = 0,0159 [0,0154; 0,0163]. Ô 2×2: cả hai đúng 344.383, chỉ GBDT 19.251, chỉ DL 26.492, cả hai sai 85.963.

## 10/11/2026 — Sao lưu artifact lớn E2–E8

Artifact lớn (`preds.npz`, `model.*`, `preprocessor.joblib`) không nằm trong Git; nén ra `../BTL7_backup/` (ngoài repo), mỗi zip kèm `<nhóm>_sha256.txt` (SHA256 từng file bên trong):

| File | Số file | SHA256 zip |
|---|---|---|
| `BTL7_artifacts_E2.zip` (1,0 GB) | 366 | `ede74896…afc25a` |
| `BTL7_artifacts_E3.zip` (1,2 GB) | 378 | `3887cd64…16bfa19be` |
| `BTL7_artifacts_E4.zip` (911 MB) | 213 | `caa4760f…3c0c4` |
| `BTL7_artifacts_E5_E6_E7_E8.zip` (881 MB) | 456 | `286c1fa3…eae6ba` |

SHA256 đầy đủ của các zip: `../BTL7_backup/ZIP_SHA256.txt`. Kiểm tra: 1.413 file lớn theo `artifacts.json` của mọi run E2–E8 = 1.413 file trong zip, 0 thiếu, 0 sai SHA256, 0 thừa; `unzip -t` không lỗi cả 4 zip. E1 đã sao lưu riêng (`E1_artifact_store.zip`, 27/10). Phục hồi: giải nén tại gốc repo (đường dẫn trong zip là `results/runs/...`), rồi `shasum -a 256 -c <nhóm>_sha256.txt`.

## 30/11/2026 — Kiểm tra tái lập trong clone và venv mới

Chạy trên cùng máy local Apple M2 của nhóm (8 CPU logic, RAM 8 GiB), macOS 27.2.1, Python 3.12.7. Đây là kiểm tra trong môi trường mới, **không phải xác minh trên phần cứng độc lập**. Clone công khai đầy đủ, không shallow, tại `../BTL7_REPRO_20261130.4SkF3u/repo`, HEAD `f54a71900e7b6d444dfa813cce8bb8ed3a1a557b`; không sửa source hoặc dùng venv/data processed của MASTER.

Lệnh chạy trong clone mới:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -I scripts/download_data.py
# Python tải UCI lỗi CERTIFICATE_VERIFY_FAILED ở cả hai URL, tổng 6 lần thử.
# curl tải UCI quá chậm nên dừng; không dùng các tệp tải dở.
# Dùng bản sao HIGGS.csv.gz trên Google Drive của nhóm (link riêng, không ghi ở đây); curl tải đủ 2.816.407.858 byte trong 214,277229 s, TLS được kiểm tra.
.venv/bin/python -I scripts/download_data.py --source-url '<link Google Drive của nhóm>'
.venv/bin/python -I scripts/prepare_data.py
.venv/bin/python -I scripts/check_leakage.py
git diff --stat results/data_audit
.venv/bin/python -m pytest -q -rs
.venv/bin/python -I scripts/repro_check.py dl
.venv/bin/python -I scripts/repro_check.py lightgbm
# Lưu metrics gốc và chuyển riêng hai thư mục run CỦA CLONE ra ngoài, không xóa hoặc sửa run MASTER.
.venv/bin/python -I scripts/run_experiment.py --run-id E3/lightgbm/all/none/tuned/n10000/seed0
.venv/bin/python -I scripts/run_experiment.py --run-id E3/mlp/all/standard/tuned/n10000/seed0
```

Kết quả thật:

- Cài đặt đúng requirements thành công; `pip check`: `No broken requirements found`.
- Pytest trước dữ liệu: **196 passed, 8 skipped in 44.64s**. Sau dữ liệu: **1 failed, 199 passed, 4 skipped in 27.09s**. Lỗi `tests/test_colab.py:436`, `test_resolve_at_runs_snapshot_code_and_config`: không đọc được `results/data_audit/processed_checksums.json` ở commit `94574c9…`; `git cat-file -t` cho cả `94574c9…` và `82bd1ab…` đều exit 128 (object không có trong clone công khai). Không tự sửa test hoặc nhập thêm lịch sử từ MASTER.
- SHA256 `.gz`: `ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698`, khớp tham chiếu. Prepare: 11.000.000 dòng, 77,0 s. Audit: **0 HARD FAIL, 2 WARN**; 274.574 nhóm trùng, clean_val 477.163, clean_test 476.089. SHA256 của **11/11 mảng `.npy`** khớp bản nhóm.
- `git diff --stat results/data_audit`: chỉ `audit_report.json`, 11 dòng thêm/11 dòng xóa. Khác thời điểm, danh tính nguồn `.gz` thay `.csv`, và checksum metadata; số liệu audit, nhóm trùng và eval_sets khớp hoàn toàn.
- CPU (n = 10k, seed 0, DL tối đa 20 epoch): AUC clean_val MLP **0.7375497476269028**, ResNet-MLP **0.7523371201474403**, LightGBM **0.7878707240291065**; chênh so bản nhóm đều **0**. Mỗi cặp lặp CPU trùng dự đoán và checkpoint; DL `passed = true`, LightGBM `passed = true`. Script DL tự kiểm MPS: lặp MPS cũng trùng; MPS so CPU khác như hồ sơ gốc.
- Hai run E3 dùng HP tuned, `git_dirty = False`: AUC clean_test LightGBM **0.7920056837638931**, MLP/MPS **0.7630546737498054**; chênh so metrics gốc đều **0**. Cả hai qua `validate_run` ở HEAD clone mới; config_hash khớp bản nhóm. Không gộp các run này vào manifest/run của MASTER.

Đầu ra: Phụ lục C của báo cáo; `results/env/repro_check_{dl,lightgbm}_reviewer_local_m2_20261130.json` (bản sao nguyên file mới sinh); `results/env/repro_check_independent_review_20261130.json` (tổng hợp, **passed = false** do lỗi snapshot Git); minh chứng/log/bản tham chiếu ở `results/env/repro_independent_20261130/` (trong `download_verified.log`, URL Google Drive đã được thay bằng mô tả; ghi chú và SHA256 trước khi lược nằm trong `evidence_sha256.json`). Dữ liệu và năm AUC đã kiểm khớp; chưa khẳng định tái lập trên máy độc lập.

Kiểm tra bổ sung về test thất bại (trên MASTER): chạy lại đúng thân `test_resolve_at_runs_snapshot_code_and_config` với mã hiện tại `002b3e8` (cùng mã nguồn với `94574c9`, xem `docs/COMMIT_MAP.md`): **đạt** — `resolve_at` đọc được `spec_version` 0.8, HP loguniform của MLP là `lr`, `weight_decay`, báo lỗi đúng khi hỏi ma trận E3, worktree tạm đã được dọn. Vậy lỗi chỉ do test ghi cứng mã commit cũ, không phải do mã nguồn hay dữ liệu.

Sửa test (commit `c262ff7`): `tests/test_colab.py` thêm `_readable_commit()`: dùng mã cũ nếu object còn trong repo, nếu không thì tra mã hiện tại trong `docs/COMMIT_MAP.md`; thêm `test_readable_commit_maps_rewritten_history` (cây `btl7/` của mã dùng được trùng `002b3e8`). Các chỗ khác dùng `E2_COMMIT` chỉ so chuỗi với metadata run nên giữ nguyên. MASTER: **205 passed**. Bản clone mới (`git clone --no-local --single-branch --branch main`, không có object `94574c9`), dùng venv của MASTER với `PYTHONPATH` trỏ vào clone (đã kiểm `btl7.__file__` và `ROOT` là của clone): không dữ liệu **197 passed, 8 skipped**; nối `data/processed` (chỉ đọc) **201 passed, 4 skipped, 0 failed** (4 skip cần artifact E1/E2 ngoài Git). Minh chứng: `results/env/pytest_public_clone_20261130.json`.

## 30/11/2026 — Biểu đồ hiệu chuẩn E10

`scripts/plot_calibration.py` (chỉ đọc `results/error_analysis/calibration.csv` và `summary.json`, không chạy lại mô hình) vẽ `results/figures/fig_e10_calibration.png` cho LightGBM, ResNet-MLP và ensemble 0,5/0,5 (n = 3M, seed 0, 15 bin đều trên clean_test) và ghi `results/error_analysis/calibration_ece_check.json`. ECE tính lại từ CSV khớp `summary.json`: LightGBM 0,019432, ResNet-MLP 0,015763, ensemble 0,019909; chênh lệch tuyệt đối tối đa 3,5·10⁻¹⁸ (dung sai 10⁻¹²). Khổ hình được thu lại (6,6 × 8,4 in) để chữ đọc được trong báo cáo; số liệu không đổi. Báo cáo: thêm mục 2 (Cơ sở lý thuyết), Hình 7 và nhận xét hiệu chuẩn ở mục 9, Phụ lục C; các mục cũ 2–11 thành 3–12.

## 30/11/2026 — Viết lại lịch sử Git lần 3

Gỡ tên công cụ review khỏi chú thích, docstring và tài liệu trong 56 phiên bản file (22 đường dẫn) ở các commit cũ; trước đây phần này được sửa bằng một commit mới (`ba350dd`), nay sửa thẳng trong lịch sử bằng cùng quy tắc (kết quả trùng bản đã sửa ở commit đó). Kiểm tra: mọi file Python có AST (bỏ qua docstring) trùng khít bản cũ, notebook chỉ khác chú thích; 37 cặp commit giữ nguyên tác giả và thời điểm; cây file ở HEAD không đổi; với 28 commit gốc, `configs/`, `config.json`, `results/`, `report/` có cùng mã băm. Không còn commit nào chứa tên công cụ. Sao lưu lịch sử trước khi viết lại: `../BTL7_backup/BTL_Chu_de_7_history_truoc_viet_lai_lan3_20261130.bundle`.

Các mã commit nhắc ở các mục ngày 30/11 phía trên là **mã trung gian**: `002b3e8` → `d90b55d`, `6afb09c` → `ddc9328`, `f54a719` → `8f11d8c`, `c262ff7` → `79f5d95` (đầy đủ ở `docs/COMMIT_MAP.md`, Bảng 2). Bộ kiểm thử trên bản clone mới được chạy lại ở mã mới; `results/env/pytest_public_clone_20261130.json` ghi kết quả lần chạy lại này.
