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
