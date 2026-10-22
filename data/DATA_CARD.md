# Data card — HIGGS

> Sinh ở GĐ1 (21/10/2026), cập nhật theo review GĐ1. Số liệu lấy từ `data/processed/metadata.json`, `data/processed/checksums.json`, `results/data_audit/audit_report.json` và `results/tables/eda_*.csv`.

## 1. Nguồn và giấy phép

| Mục | Giá trị |
|---|---|
| Tên | HIGGS, UCI Machine Learning Repository, dataset 280 |
| Trang | https://archive.ics.uci.edu/dataset/280/higgs |
| DOI | 10.24432/C5V312 |
| Trích dẫn | Whiteson, D. (2014). HIGGS [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5V312 |
| Bài báo gốc | Baldi, P., Sadowski, P., Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep learning. *Nature Communications* |
| Giấy phép | CC BY 4.0 (theo trang UCI) |
| Bản chất | Dữ liệu mô phỏng Monte Carlo; phân loại nhị phân signal (quá trình sinh boson Higgs, nhãn 1) và background (nhãn 0) |

Các thông tin sau được xác minh trên trang UCI ngày 21/10/2026: 11.000.000 dòng; 28 đặc trưng thực (21 low-level, 7 high-level là hàm của 21 low-level); không có giá trị thiếu; 500.000 dòng cuối là tập test; file công bố là `HIGGS.csv.gz` dung lượng 2.816.407.858 byte.

## 2. Cách lấy file và tính toàn vẹn

1. Hai lần tải trực tiếp từ UCI về máy local (khoảng 0,3–0,7 MB/s) đều bị server ngắt sau khoảng 75–80 phút: một lần ở 96,6%, một lần ở 57%. Server không hỗ trợ tải tiếp (Range). Chi tiết ở `docs/EXPERIMENT_LOG.md`.
2. File được tải trên Google Colab từ `https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz`, chép sang Google Drive, rồi tải về máy bằng trình duyệt. Trình duyệt đã tự giải nén, nên file local là `data/raw/HIGGS.csv`.

| Kiểm tra | Kết quả |
|---|---|
| Kích thước `HIGGS.csv` | 8.035.497.980 byte |
| SHA256 `HIGGS.csv` | `9a7cf07203c2e348a261920a80179e42024b8c43cc6e39d4c42a7b0aa8114815` |
| Bản `.gz` tải trên Colab | 2.816.407.858 byte (**khớp** kích thước UCI công bố); SHA256 `ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698`; tải trong 4 phút 45 giây ở 8,44 MB/s |
| Đối chiếu `HIGGS.csv` local với nội dung `.gz` | **KHỚP.** Trên Colab: `gzip -t` OK; `gunzip -c \| wc -c` = 8.035.497.980; `gunzip -c \| sha256sum` = `9a7cf072…8114815`, đúng bằng SHA256 của file local. Đã ghi vào `config.json` → `dataset.raw_uncompressed_sha256` |
| Số dòng, số trường | 11.000.000 dòng, mỗi dòng 29 trường, kết thúc bằng newline |

## 3. Schema (thứ tự cột trong file)

| Cột | Tên | Nhóm | Ghi chú |
|---|---|---|---|
| 0 | label | — | 1 = signal, 0 = background |
| 1–21 | lepton_pT, lepton_eta, lepton_phi, missing_energy_magnitude, missing_energy_phi, jet{1..4}\_{pt, eta, phi, btag} | low-level | Động học đo bởi detector. Các cột phi nằm trong khoảng ±1,74; b-tag có đúng 3 giá trị rời rạc |
| 22–28 | m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb | high-level | Khối lượng bất biến do nhà vật lý thiết kế từ low-level |

Các giá trị đã được chuẩn hóa trong file gốc; các cột pT, năng lượng, b-tag và khối lượng đều không âm. Thống kê từng cột nằm ở `results/data_audit/feature_stats.csv`.

## 4. Dữ liệu đã xử lý (`data/processed/`, không commit)

| File | Nội dung | SHA256 |
|---|---|---|
| `X.npy` | float32 little-endian, (11.000.000, 28), giữ nguyên thứ tự dòng của file gốc | `bd19c9d3…dd6ae38` |
| `y.npy` | uint8, (11.000.000,) | `f763a609…f43e23d7` |
| `perm_seed{0,1,2,3,4,2026}.npy` | Hoán vị int32 của train_pool; tập con n = n phần tử đầu (lồng nhau) | xem `checksums.json` |
| `row_hash.npy` | BLAKE2b 8 byte của 28 đặc trưng float32 mỗi dòng | `2e384ea8…5c6f` |
| `clean_val_idx.npy` | int32, 477.163 chỉ số tuyệt đối của clean_val (PROJECT_SPEC mục 4.1) | `9451710c…e5fb8c` |
| `clean_test_idx.npy` | int32, 476.089 chỉ số tuyệt đối của clean_test | `57d0435b…d761eb` |
| `metadata.json`, `checksums.json` | Thống kê lúc chuyển đổi, `source.verified`, `feature_names` + `feature_schema_sha256`; SHA256 của mọi file | — |

- **Lệnh chính thức:** `python -I scripts/prepare_data.py` (không có cờ). Artifact hiện tại được sinh bằng lệnh này **sau khi** nguồn đã xác minh: 100 giây, RAM cao nhất 1,32 GB; `metadata.source.verified = true`.
- **Lịch sử các lần sinh** (`docs/EXPERIMENT_LOG.md`):
  1. Bản đầu, trước khi có cổng xác minh: 50 giây, 1,65 GB.
  2. Thêm mặt nạ sạch, khi chưa có tham chiếu: chạy với `--allow-unverified`, 71 giây, 1,39 GB, `verified = false`.
  3. Bản hiện tại: đã xác minh, kèm digest schema.
  X, y, row_hash và các mặt nạ có SHA256 giống nhau ở mọi lần sinh.
- `float32_cast_max_ulp` = 3,7e-9: giá trị trong file gốc vốn là float32, nên lưu ở float32 không mất thông tin.

## 5. Split

| Tập | Chỉ số dòng | Kích thước | Tỉ lệ signal |
|---|---|---|---|
| train_pool | [0, 10.000.000) | 10.000.000 | 0,5300 |
| val | [10.000.000, 10.500.000) | 500.000 | 0,5302 |
| test | [10.500.000, 11.000.000) | 500.000 | 0,5290 |

Toàn bộ dữ liệu: 5.829.123 signal / 5.170.877 background (52,99% signal). Tỉ lệ theo 22 khối 500k dòng dao động trong khoảng 0,528–0,532; tự tương quan lag-1 của nhãn là 0,00015.

## 6. Kết quả audit (`python -I scripts/check_leakage.py`)

Danh sách đầy đủ: `results/data_audit/audit_report.json`.

- **0 HARD FAIL.** Danh tính nguồn (HARD): **PASS**. Chuỗi nguồn UCI → `.gz` trên Colab → `HIGGS.csv` local được nối bằng kích thước và SHA256 (mục 2).
- **PASS:**
  - schema (dtype, shape), nhãn ∈ {0, 1}, mọi giá trị hữu hạn;
  - parser độc lập: đủ 11.000.000 dòng, mỗi dòng 29 trường, 1.010 dòng khớp chính xác với processed;
  - test là 500.000 dòng cuối của file gốc; split rời nhau và phủ kín; 6 hoán vị hợp lệ; SHA256 khớp `checksums.json`;
  - schema 28 cột (tên + thứ tự) khớp schema chuẩn `CANONICAL_FEATURES`, digest `05f7956e77f91d80…`;
  - mặt nạ sạch khớp định nghĩa, và kiểm tra độc lập bằng hash cho thấy 0 dòng sạch nào trùng với tập không được phép;
  - không có cột tương quan với số thứ tự dòng (|Spearman| tối đa 0,0023); tỉ lệ nhãn ổn định; các kiểm tra nhất quán thứ tự cột đều đạt.
- **WARN:** dòng trùng giữa các split và trong cùng split (mục 7).

## 7. Dòng trùng: hạn chế quan trọng của dữ liệu

**Định nghĩa:** một nhóm là các dòng có vector 28 đặc trưng float32 trùng khít. BLAKE2b chỉ dùng để tìm ứng viên; trùng khít được xác minh bằng so sánh bytes. Nhãn được kiểm tra riêng. Văn bản raw của các cặp mẫu được kiểm tra là giống hệt nhau, tính cả nhãn, nên đây không phải lỗi của pipeline.

Nguồn máy đọc: `audit_report.json` → `duplicates`.

| Chỉ số | Giá trị |
|---|---|
| Số nhóm / số dòng | 274.574 nhóm (270.450 cặp, 4.124 bộ ba) / 553.272 dòng |
| Nhãn của các nhóm | **100% background** (274.574 nhóm); 0 nhóm có nhãn mâu thuẫn |
| Dòng test có bản sao trong train_pool | 22.767 / 500.000 (4,55%) |
| Dòng test có bản sao trong train_pool hoặc val | 23.911 / 500.000 (4,78%) |
| Dòng val có bản sao trong train_pool | 22.837 / 500.000 (4,57%) |
| Dòng train_pool nằm trong nhóm trùng nội bộ | 458.594 / 10.000.000 (4,59%) |

**Mức nhiễm của test gốc tăng theo n** (tập train lồng nhau; `test_contamination_by_n.csv`, seed 0–2):

| n | 1k | 10k | 1M | 3M | 10M |
|---|---|---|---|---|---|
| Dòng test có bản sao trong tập train | 2–4 | 29 | 2.320–2.334 | 6.796–7.063 | 22.767 |

**Xử lý: phương án C** (PROJECT_SPEC mục 4.1; `results/data_audit/eval_sets.json`):

| Tập | Số dòng | background / signal | Tỉ lệ signal |
|---|---|---|---|
| clean_val (không trùng train_pool) | 477.163 | 212.052 / 265.111 | 0,555598 |
| clean_test (không trùng train_pool hoặc val) | 476.089 | 211.582 / 264.507 | 0,555583 |
| test gốc | 500.000 | 235.493 / 264.507 | 0,529014 |

Vì chỉ có dòng background bị loại, tỉ lệ signal của tập sạch cao hơn. Do đó mọi kết quả được báo cáo trên **cả** clean_test và test gốc.

## 8. Hạn chế khác

- Dữ liệu mô phỏng, không phải dữ liệu đo thật từ máy gia tốc; kết luận chỉ áp dụng cho phân phối mô phỏng này.
- 7 đặc trưng high-level là hàm của 21 đặc trưng low-level. Vì vậy Q2 hỏi về khả năng *học* thông tin đó, không hỏi thông tin đó có tồn tại hay không.
- Ý nghĩa vật lý chi tiết của từng cột được trình bày trong bài báo gốc; data card chỉ ghi những gì đã kiểm tra trên dữ liệu.
