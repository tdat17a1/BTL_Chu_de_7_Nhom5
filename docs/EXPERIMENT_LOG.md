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
