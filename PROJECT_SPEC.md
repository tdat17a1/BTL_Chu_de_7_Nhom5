# PROJECT_SPEC — BTL Học sâu, Chủ đề 7

> Tài liệu này là nguồn chân lý của dự án. Mọi thay đổi thiết kế phải được ghi vào mục 15 (Nhật ký quyết định) trước khi áp dụng.
> Phiên bản: 0.9 (cắt giảm phạm vi 07/11/2026, mục 11: E3/E4 đến 3M, thu gọn E5, E7, E8, bỏ phần tùy chọn; cắt giảm S1: seed 0–2 khi giả thuyết không cần seed 3–4, E5/E6 ở n = 100k). Hạn hoàn thiện ban đầu: 07/11/2026; mục tiêu mới: 10/11/2026.
> Các tham số máy đọc được nằm ở `config.json`, `configs/models/*.json` và `configs/experiments/*.json`. Khi tài liệu này và file cấu hình khác nhau, **file cấu hình là chuẩn**.

## 1. Đầu vào được phép sử dụng

| Nguồn | Vị trí |
|---|---|
| Đề bài tập lớn | `Chu_de_BTL.pdf` (tên ASCII; bản gốc tên "Chủ đề BTL.pdf") |
| Bài 1. Giới thiệu học sâu | `docs/lectures/` (nhóm tự chép vào) |
| Bài 2. Linear và Softmax Regression | `docs/lectures/` |
| Bài 3. Multilayer Perceptron | `docs/lectures/` |
| Bài 4. Optimization | `docs/lectures/` |
| Ghi chú giảng viên | Thực nghiệm có bằng chứng; báo cáo khoảng 20 trang; không bắt buộc dùng benchmark; hạn 07/11/2026 |

Tài liệu tham khảo ngoài (bài báo về HIGGS và mô hình dữ liệu bảng) chỉ dùng để trích dẫn trong báo cáo và phải được nhóm xác minh trước khi đưa vào.

## 2. Nguyên văn đề

> **Chủ đề 7: Machine Learning hay Deep Learning phù hợp hơn cho dữ liệu bảng quy mô lớn?**
> Q1. Tree-based ML và Deep Learning khác nhau thế nào khi kích thước training set tăng?
> Q2. RQ2. Deep Learning có phu thuộc vào feature engineering hay là không?
> Benchmark: HIGGS

> **Yêu cầu chung:** 1. Tối thiểu 2 baseline. 2. Phải trả lời các câu hỏi bằng băng chứng thực nghiệm. 3. Ablation Study. 4. Phải có phân tích lỗi của các mẫu sai và rút ra kết quả. 5. Không được dùng các mô hình Pre-train, phải huấn luyện từ đầu (from scratch).

## 3. Câu hỏi nghiên cứu và giả thuyết

**Q1.** Khi số mẫu huấn luyện n tăng từ 10³ đến 10⁷, chất lượng (ROC-AUC trên test) và chi phí (thời gian, bộ nhớ) của tree-based ML và DL thay đổi ra sao? Có điểm giao nhau n\* không?

**Q2.** "Feature engineering" (FE) được tách thành hai mức:
- (a) **FE theo miền:** 7 đặc trưng high-level do nhà vật lý thiết kế từ 21 đặc trưng low-level.
- (b) **FE chung:** tiền xử lý và cách biểu diễn đầu vào (chuẩn hóa, quantile transform).

DL mất bao nhiêu hiệu năng khi bỏ FE, so với tree-based, và mức mất này thay đổi theo n thế nào?

Các giả thuyết dưới đây được đặt ra **để kiểm định**, không phải kết luận có sẵn. Kết quả trái giả thuyết vẫn được báo cáo nguyên trạng. Quy tắc quyết định chi tiết nằm ở mục 7.2.

| Mã | Giả thuyết | Thực nghiệm | Quy tắc quyết định (mục 7.2) |
|---|---|---|---|
| H1 | Ở n nhỏ, LightGBM có AUC cao hơn MLP | E3 | t-test ghép cặp một phía tại từng n ∈ {1k, 3k, 10k} (seed 0–4), Holm cho 3 p-value; xác nhận nếu cả 3 bị bác bỏ |
| H2 | ΔAUC(MLP − LightGBM) tăng theo n và có thể đổi dấu | E3 | Slope theo log₁₀ n tính riêng từng seed {0, 1, 2}; cận dưới t-CI của mean slope > 0; n\* kèm CI bootstrap theo trajectory seed hoặc "không xác định" |
| H3 | ΔFE(n) = AUC(all) − AUC(low) của MLP **giảm** theo n và giảm nhanh hơn của LightGBM | E3 + E4 | Cả hai: cận trên t-CI của mean slope_MLP < 0 **và** cận trên t-CI của mean (slope_MLP − slope_LightGBM) < 0, ghép cặp theo seed {0, 1, 2}; n ∈ {10k, 100k, 1M} (10M bỏ khi cắt giảm 07/11) |
| H4 | MLP huấn luyện chỉ trên low-level tự học được thông tin của high-level | E9 | CI theo seed của mean R²(trained) − R²(đối chứng) > 0, cho cả hai đối chứng (thăm dò, k = 3) |
| H5 | Theo biên độ AUC qua 3 pipeline {none, standard, quantile} đã định nghĩa, MLP nhạy với tiền xử lý **hơn** LightGBM (phát biểu tương đối) | E7 | Tại từng n ∈ {10k, 100k} (1M bỏ khi cắt giảm 07/11): cận dưới t-CI của mean_s (R_MLP,s − R_LightGBM,s) > 0, seed {0, 1, 2}; xác nhận nếu đúng ở cả 2 mức n. Không kết luận "LightGBM gần như không nhạy" |

**Lưu ý diễn giải:** high-level là hàm của low-level. Vì vậy Q2 hỏi về **khả năng học** thông tin đó từ dữ liệu, không hỏi thông tin có tồn tại trong dữ liệu hay không. Khi một quy tắc dựa trên 3 seed, kết luận được ghi là bằng chứng **thăm dò**.

## 4. Dữ liệu

- **HIGGS**, UCI dataset 280. Dữ liệu mô phỏng, nhãn nhị phân (tín hiệu / nền), 11.000.000 dòng × (1 nhãn + 28 đặc trưng). Các con số này sẽ được xác minh ở GĐ1.
- **Lý do chọn:** đây là benchmark đề yêu cầu; đủ lớn để vẽ learning curve 4 bậc độ lớn; có sẵn phân tách low/high-level phục vụ Q2.
- **Split cố định:**

| Tập | Chỉ số dòng | Kích thước | Mục đích |
|---|---|---|---|
| train_pool | [0, 10.000.000) | 10M | Lấy tập con huấn luyện |
| val | [10.000.000, 10.500.000) | 500k | Lựa chọn dùng **clean_val** (mục 4.1): early stopping, chọn HP, chọn ngưỡng, mọi lựa chọn khác |
| test | [10.500.000, 11.000.000) | 500k | Chỉ đánh giá cuối (theo split gốc); metric chính trên **clean_test** (mục 4.1), test gốc báo kèm |

### 4.1 Tập đánh giá sạch (phương án C, theo review GĐ1 R4-H2; `config.json` → `eval_sets`)

GĐ1 phát hiện 274.574 nhóm dòng có vector đặc trưng trùng khít, tất cả mang nhãn background. 4,55% dòng test có bản sao trong train_pool, và mức nhiễm tăng theo n. Để tập đánh giá cố định và không bị nhiễm:

| Tập | Định nghĩa | Số dòng | Tỉ lệ signal |
|---|---|---|---|
| clean_val | dòng val có vector 28 đặc trưng **không** xuất hiện ở bất kỳ đâu trong train_pool | 477.163 | 0,555598 |
| clean_test | dòng test có vector 28 đặc trưng **không** xuất hiện trong train_pool **hoặc** val | 476.089 | 0,555583 |
| test gốc | 500.000 dòng cuối | 500.000 | 0,529014 |

- **Cách lập mặt nạ:** chỉ dựa vào đặc trưng và split, không dựa vào dự đoán hay metric. Mặt nạ được sinh ở `prepare_data.py` (`clean_val_idx.npy`, `clean_test_idx.npy`), có SHA256 trong `checksums.json` và `results/data_audit/eval_sets.json`, và được **cố định trước E2**.
- **Phạm vi loại bỏ:** dòng trùng chỉ nằm bên trong val hoặc bên trong test **không** bị loại. Nếu cần, bỏ trùng bên trong test là một phân tích độ nhạy riêng.
- **Sử dụng:** clean_val cho mọi lựa chọn. clean_test là metric chính cho H1–H5. **Mọi bảng kết quả báo cả clean_test lẫn test gốc**, vì việc chỉ loại dòng background làm đổi phân phối lớp. Mức nhiễm của test gốc theo (n, seed) nằm ở `results/data_audit/test_contamination_by_n.csv`.

- **Lấy tập con lồng nhau:** với seed s, hoán vị train_pool một lần (lưu `data/processed/perm_seed<s>.npy`); tập kích thước n là n chỉ số đầu tiên. Thang n = {1k, 3k, 10k, 30k, 100k, 300k, 1M, 3M, 10M}.
- **Kiểm tra dữ liệu ở GĐ1:** xem mục 9.1.
- Dữ liệu dự phòng: SUSY (UCI 279) để lặp lại Q2 nếu còn thời gian; Covertype (UCI 31) nếu HIGGS gặp sự cố.

## 5. Mô hình

Tất cả được khởi tạo ngẫu nhiên và huấn luyện từ đầu. Không dùng trọng số pre-train hay thư viện mô hình tabular dựng sẵn; phần DL tự cài đặt bằng PyTorch.

**Cấu hình đầy đủ của từng mô hình** (kiến trúc, tham số cố định, giá trị mặc định, không gian tìm kiếm, sampler, số trial, anchor, quy tắc batch size / epoch / patience / checkpoint) nằm ở `configs/models/<model>.json`. Schema được kiểm tra bởi `btl7.config.validate_model_config` và `tests/test_configs.py`.

| Vai trò | Mô hình | n tối đa | Tóm tắt |
|---|---|---|---|
| Baseline 1 | Logistic Regression | 10M | L2, lbfgs, max_iter 1000; grid C ∈ {0.01, 0.1, 1, 10} |
| Baseline 2 | Random Forest | **1M** | 200 cây, max_samples 0.5; tìm max_depth, min_samples_leaf, max_features |
| Tree-based chính | LightGBM | 10M | gbdt, tối đa 5000 vòng, early stopping 100 vòng theo AUC trên clean_val, deterministic + force_col_wise |
| DL chính | MLP | 10M | [Linear → BatchNorm → ReLU → Dropout] × depth → Linear; BCEWithLogits; AdamW; warmup + cosine |
| DL thứ hai | ResNet-MLP | 10M | Stem + khối residual (BN → Linear → ReLU → Dropout → Linear → Dropout) + head |
| Tùy chọn | FT-Transformer | 300k | Chỉ chạy nếu còn thời gian sau GĐ5 |

**Tuning (E2):**
- Sampler: `numpy.random.default_rng(2026 + crc32(tên mô hình))`; trial 0 luôn là cấu hình `defaults`; LR dùng grid.
- Mục tiêu: ROC-AUC trên clean_val. Hòa thì chọn log-loss trên clean_val thấp hơn, rồi đến trial có chỉ số nhỏ hơn.
- Tập con tuning lấy từ hoán vị train_pool của seed 2026, F_all, tiền xử lý mặc định.
- Run có n ≤ 100k dùng cấu hình tuned ở anchor nhỏ; n > 100k dùng anchor lớn.
- Code tuning không nhận chỉ số test.
- **Gộp** (`scripts/aggregate_tuning.py`, lõi `btl7.tuning.summarize_group`): sau cổng `check_complete` E2, mỗi nhóm (mô hình, feature_set, anchor) ghi `results/tuning/<model>/<fs>/n<anchor>.json` (HP tốt nhất, mọi trial, host, fingerprint, commit, số trial dùng / kế hoạch) và `results/tables/e2_tuning_summary.csv`. Tập trial phải đúng bằng kế hoạch trừ miễn trừ (lấy từ kết quả `check_complete`); một runtime, một commit. Dựng trước nội dung **mọi** output (JSON và CSV); bất kỳ file nào đã có với nội dung khác thì không ghi file nào, exit 1.
- **Ngân sách thiếu (07/11, người dùng chấp nhận):** `config.json` → `tuning.budget_exceptions.runs` liệt kê 6 run E2 không thể hoàn tất trên cùng runtime của nhóm: `mlp/all/n1M` trial 12–15 (phiên Colab cuối có runtime khác trial 0–11, bị cổng một-runtime từ chối), `mlp/low/n1M` trial 14–15 (phiên bị ngắt khi hết Compute Units). Hai nhóm này chọn HP trên 12/16 và 14/16 trial; không chạy bù trên runtime khác. Miễn trừ gắn với commit `tuning.budget_exceptions.git_head` = `94574c9…`: chỉ áp dụng khi `--expected-commit` bằng commit đó (E2 chạy lại ở commit khác phải đủ 152). `check_complete.py` báo riêng các run này (không tính là thiếu) và FAIL nếu run miễn trừ lại xuất hiện; `run_experiment.py --experiment` mặc định không lên lịch chúng (`--include-budget-exceptions` để chạy có chủ đích). Ghi ở mục hạn chế của báo cáo.

## 6. Thực nghiệm

Ma trận đầy đủ, máy đọc được, gồm các cột (experiment, block, model, feature_set, n, seed, preprocessing, variant, hp_source, official, optional, host_policy), được sinh từ `configs/experiments/*.json` vào `configs/run_matrix.csv` bằng `make matrix`. Khi sinh, mọi run vượt `limits.n_max` của mô hình đều bị báo lỗi, nên ma trận không thể mâu thuẫn với giới hạn mô hình.

| Mã | File | Nội dung | Số run |
|---|---|---|---|
| E0 | `smoke.json` | 5 mô hình × n ∈ {1k, 10k}, seed 0, HP mặc định (không chính thức) | 10 |
| E1 | `timing_pilot.json` | LightGBM, MLP, ResNet-MLP × {100k, 1M, 3M}; RF × {100k, 1M}; protocol benchmark mục 11.1 | 11 |
| E2 | `tuning.json` | Tuning tại anchor; E2b: tune lại LightGBM, MLP trên F_low ở 1M (kiểm tra độ nhạy cho Q2) | 152 (+16 tùy chọn) |
| E3 | `q1_learning_curve.json` | LR, LightGBM, MLP, ResNet-MLP × 8 mức n (1k–3M; 10M bỏ khi cắt giảm); **RF × 7 mức n (≤ 1M)**; F_all; seed 0–4 ở n ≤ 10k, seed 0–2 ở n ≥ 30k (S1) | 147 (+30 tùy chọn, không chạy) |
| E4 | `q2_feature_sets.json` | LR, LightGBM, MLP, ResNet-MLP × {low, high} × {10k, 100k, 1M} (10M bỏ khi cắt giảm); E4s: dùng HP tune lại trên F_low; seed 0–2 (S1) | 78 |
| E5 | `ablation_mlp.json` | **Chỉ MLP**, n = 100k (S1; trước: 1M), F_all; mỗi biến thể đổi đúng một yếu tố (mục 6.1); sau cắt giảm chỉ còn baseline + optimizer + regularization (17 biến thể) | 51 |
| E6 | `residual.json` | **Ablation residual thực sự:** cùng ResNet-MLP, cùng HP tuned, width 256, n = 100k (S1; trước: 1M); chỉ bật/tắt skip connection (h = x + F(x) so với h = F(x)) ở độ sâu {2, 4, 8}; ghi chuẩn gradient từng lớp | 18 |
| E7 | `preprocessing.json` | LR, LightGBM, MLP × {none, standard, quantile} × {10k, 100k} (1M bỏ khi cắt giảm), cùng (n, seed) (H5) | 54 |
| E8 | `ablation_features_loo.json` | LightGBM, MLP; n = 100k (trước cắt giảm: 1M); bỏ lần lượt từng đặc trưng trong 7 high-level; đối chứng F_all từ E3 cùng (mô hình, 100k, seed 0–2) | 42 |
| E9 | `probe.json` | Linear probe trên encoder của E4 (mlp, low, 1M) với 2 đối chứng (mục 6.3) | 9 |
| E10 | — (không huấn luyện) | Phân tích lỗi trên dự đoán đã đóng băng (mục 6.2) | 0 |

Phần tùy chọn (FT-Transformer ở E2, E3) không chạy (cắt giảm 07/11, mục 11); các dòng vẫn nằm trong ma trận với `optional = True` và bị loại khỏi `run_experiment.py` / `check_complete.py` theo mặc định.

Seed (sau cắt giảm S1): E3 dùng 5 seed (0–4) ở n ≤ 10k và 3 seed (0–2) ở n ≥ 30k; E4–E8 dùng seed 0–2; tuning dùng seed 2026. (Thiết kế ban đầu: 5 seed khi n < 3M, 3 seed khi n ≥ 3M.) Run có n ≥ 3M được phép chạy trên Colab, trừ E1 vốn chỉ chạy trên máy M2.

### 6.1 Ablation MLP (E5), bám theo bài giảng

Baseline là cấu hình MLP đã tune; mỗi dòng dưới đây đổi đúng một yếu tố. **Sau cắt giảm 07/11 (mục 11, bước 5) chỉ chạy dòng Optimizer và Regularization**; các dòng Khởi tạo, Scheduler, Độ sâu / độ rộng, BatchNorm giữ ở đây để ghi lại thiết kế ban đầu, không có trong ma trận và được ghi ở mục hạn chế của báo cáo.

| Yếu tố | Các mức | Bài giảng |
|---|---|---|
| Khởi tạo | mặc định PyTorch, Xavier normal | Bài 3 |
| Optimizer | SGD, SGD + Momentum 0.9 (LR ∈ {0.01, 0.03, 0.1}); RMSprop, Adam (LR ∈ {3e-4, 1e-3, 3e-3}). LR tốt nhất của mỗi optimizer chọn theo mean AUC trên clean_val; weight decay giữ giá trị tuned, truyền vào tham số `weight_decay` của optimizer (L2 ghép với SGD/RMSprop/Adam; tách rời với AdamW) | Bài 4 |
| Scheduler | hằng số, cosine (không warmup); baseline là warmup + cosine | Bài 4 |
| Regularization | không có, chỉ dropout, chỉ weight decay; baseline có cả hai; early stopping tắt (chạy đủ số epoch tối đa, lấy epoch cuối) | Bài 2–3 |
| Độ sâu / độ rộng | sâu {2, 4, 8} ở width tuned; rộng {64, 256, 1024} ở depth tuned | Bài 3 |
| BatchNorm | tắt | — |

**Override của variant** (`config.json` → `experiment_overrides`, kiểm tra ở `btl7.runner.override_group`): khóa thuộc `search_space` → HP; `optimizer`, `momentum` (trong thiết kế E5 và implementation hiện tại chỉ áp dụng cho SGD: `make_optimizer` chỉ đọc momentum ở nhánh SGD, nên override momentum cho optimizer khác sẽ bị bỏ qua âm thầm), `scheduler`, `init`, `batch_norm`, `residual` (chỉ ResNet-MLP) → tham số cố định, với tập giá trị cho phép; `early_stopping` chỉ nhận `"off"`. Khóa lạ, lỗi chính tả hoặc giá trị ngoài danh sách bị từ chối ngay khi resolve (fail-closed).

Tiền xử lý (E7) liên quan đến nhiều mô hình nên được tách thành thực nghiệm riêng. Residual (E6) là ablation trên ResNet-MLP: chỉ skip connection thay đổi, nên chênh lệch quy được cho residual. So sánh MLP với ResNet-MLP (mỗi mô hình một HP tuned, khác cấu trúc khối) là **so sánh kiến trúc** ở E3, không được trình bày như ablation residual.

### 6.2 Phân tích lỗi (E10): protocol chọn mô hình chỉ dựa trên clean_val

1. **Mô hình đại diện** (cố định trước khi đọc test trong E10):
   - Tree-based: LightGBM.
   - DL: MLP hoặc ResNet-MLP, chọn mô hình có mean AUC trên **clean_val** cao hơn ở n lớn nhất của E3; hòa thì chọn MLP.
   - Seed 0; checkpoint = best epoch / best iteration theo AUC trên clean_val đã lưu trong run.
2. **Ngưỡng:** dùng ngưỡng đã chọn trên clean_val (mục 7.1).
3. **Ensemble:** trung bình xác suất với trọng số **0.5/0.5 cố định trước**, không tune.
4. **Frozen manifest** `results/frozen/e10_selection.json` ghi: run_id, config_hash, checkpoint, threshold, trọng số ensemble, sha256 của file dự đoán. File này phải được **commit trước** khi notebook E10 đọc dự đoán test.
5. Sau khi đóng băng, E10 chỉ đọc dự đoán đã lưu; không huấn luyện lại, không sửa mô hình.
   **Cài đặt:** `scripts/freeze_e10.py` (cổng `check_complete` E3; chỉ đọc `metrics.json` và `preds_val`; ngưỡng ensemble = `choose_threshold` trên clean_val) ghi manifest; `scripts/run_error_analysis.py` (lõi `btl7/error_analysis.py`) **từ chối chạy** nếu manifest không nằm trong HEAD hoặc khác HEAD, và nếu SHA256 `preds.npz` khác manifest. b-tag: một jet có b-tag khi `jet*_btag > 0,5` (giá trị rời rạc 0 / ~1,09 / ~2,17). Bootstrap theo dòng 1000 lần, rng seed 2026.
6. **Nội dung phân tích:**
   - confusion matrix;
   - bảng bất đồng 2×2 giữa GBDT và DL, kèm phân phối đặc trưng của từng ô;
   - AUC theo decile của m_bb, m_wwbb, pT jet và theo mẫu b-tag;
   - mẫu sai với độ tin cậy cao;
   - calibration curve (mục 7.1);
   - ensemble.

AUC test của mọi run trong E3–E8 vẫn được báo cáo vì là đánh giá cuối theo thiết kế, nhưng **không lựa chọn nào dùng metric test**. Code chọn mô hình chỉ đọc `eval_sets.clean_val.metrics` trong `metrics.json` (mục 10.3).

### 6.3 Protocol linear probe (E9, H4)

- **Encoder:** run E4 (mlp, F_low, n = 1M, seed s ∈ {0, 1, 2}), đóng băng, chế độ eval (BatchNorm dùng running stats, dropout tắt).
- **Biểu diễn:** đầu ra sau ReLU của lớp ẩn cuối cùng.
- **Dữ liệu probe:** lấy từ train_pool, loại trừ tập con đã huấn luyện encoder, gồm 3 tập rời nhau: probe_train 100k, probe_val 50k, probe_test 100k (seed 2026 + s). Không dùng val/test của dự án.
- **Chuẩn hóa:** StandardScaler cho biểu diễn và cho từng target, fit trên probe_train.
- **Ridge:** grid α = logspace(−3, 3, 13); chọn α riêng cho từng target theo R² trên probe_val; báo R² trên probe_test.
- **Đối chứng** (cùng split, cùng grid, cùng quy trình):
  - (a) encoder cùng kiến trúc và seed nhưng chưa huấn luyện;
  - (b) 21 đặc trưng low-level đã chuẩn hóa.
- **Báo cáo:** R² từng đặc trưng high-level, mean của 7 đặc trưng, mean ± std qua 3 seed.
- **Cài đặt** (`btl7/probe.py`, `scripts/run_probe.py`): E9 **không** dùng hợp đồng run (`metrics.json` phân loại) mà là bước phân tích trên artifact E4 đã đóng băng; 9 dòng E9 trong ma trận mô tả thiết kế, `check_complete` không áp dụng cho E9. Cổng: encoder E4 qua `check_complete` (resolve theo commit chạy E4), code sạch. Ridge giải (ZᵀZ + αI)w = ZᵀT trên probe_train đã chuẩn hóa; α chọn riêng từng target theo R² probe_val; R² probe_test chỉ để báo cáo. Encoder đối chứng chưa huấn luyện: `torch.manual_seed(s)` rồi `build_model`, đúng trình tự khởi tạo của `train_dl`. Chạy trên CPU sau khi E3–E8 xong (không chạy song song để không làm lệch số đo chi phí). Output: `results/probe/e9_probe.json`, `results/tables/e9_probe_r2.csv`.
- **Sửa 09/11 (sai khác so với protocol đã khóa):** lần chạy đầu đúng protocol (`results/probe/as_specified/`) cho encoder chưa huấn luyện seed 1 mean R² = −0,41 (seed 0, 2: khoảng +0,25), R² âm cả trên probe_val với mọi α. Nguyên nhân số học: encoder ReLU chưa huấn luyện có khoảng 120 đơn vị gần chết (khác 0 ở < 0,1% dòng probe_train, sd ~1e-7); StandardScaler phóng giá trị của chúng ở val/test lên ~1e7. Quy tắc sửa, chỉ dựa trên probe_train và áp dụng như nhau cho cả ba biểu diễn: bỏ cột khác 0 ở < 0,1% dòng probe_train hoặc sd = 0 (`btl7.probe.informative_columns`; số cột dùng ghi ở `dims_used`). Báo cáo trình bày kết quả sau sửa và nêu kết quả theo protocol gốc ở mục hạn chế.

## 7. Metric và thống kê

### 7.1 Định nghĩa metric (`config.json` → `metric_definitions`)

- **ROC-AUC:** `sklearn.metrics.roc_auc_score` trên xác suất float32 (giá trị hòa xử lý bằng hạng trung bình).
- **Ngưỡng:** tối đa hóa accuracy trên clean_val; ứng viên là mọi giá trị dự đoán duy nhất; quy tắc ŷ = 1 nếu p ≥ t; hòa thì chọn ngưỡng gần 0.5 nhất, rồi đến ngưỡng nhỏ hơn. Ngưỡng, nguồn chọn (`clean_val`) và accuracy trên clean_val được lưu trong `metrics.json`. Báo thêm accuracy@0.5 để tham chiếu.
- **Log-loss:** xác suất được cắt về [1e-7, 1 − 1e-7].
- **Brier:** mean((p − y)²).
- **ECE:** 15 bin equal-width trên [0, 1], bin k = [k/15, (k+1)/15), bin cuối gồm cả 1.0; ECE = Σ\_k (|B\_k|/N)·|mean(y) − mean(p)|, dùng xác suất lớp dương chưa hiệu chỉnh.
- **Calibration curve:** cùng 15 bin, xác suất chưa hiệu chỉnh; không fit mô hình calibration.
- **Chi phí:** xem mục 11.1.
- **Khoảng cách tổng quát hóa:** AUC trên tập con train cố định 100k dòng (hoặc toàn bộ train nếu n < 100k) trừ AUC trên clean_val.

### 7.2 Thống kê (`config.json` → `statistics`; cài đặt ở `btl7/analysis.py`, test ở `tests/test_analysis.py`)

- **Đơn vị ghép cặp:** seed. d\_s(n) = AUC\_A(n, s) − AUC\_B(n, s) trên cùng tập con (n, s); giữ pairing giữa mô hình, feature set, n và seed.
- **Đơn vị lấy mẫu lại:** **nguyên trajectory của một seed** {d\_s(n₁), …, d\_s(n\_k)}. Lý do: các tập con lồng nhau trong cùng seed nên các giá trị qua n là đo lặp có tương quan. Không bao giờ lấy lại seed độc lập ở từng n (có test chứng minh hàm bootstrap giữ nguyên hàng).
- **Tập seed:**
  - Phân tích slope (H2, H3, n\*) chỉ dùng seed {0, 1, 2}, có mặt ở mọi mức n, nên mọi mức n có trọng số bằng nhau.
  - Seed 3, 4 chỉ có ở E3, n ≤ 10k (cắt giảm S1); dùng cho H1 và đồ thị learning curve.
- **CI theo seed:** t-interval hai phía 95%, df = k − 1; k = 3 được gắn nhãn **thăm dò**.
- **CI theo dòng test:** paired bootstrap 1000 lần trên dòng test, seed 0. Báo **riêng**, không gộp với CI theo seed.
- **Mô hình DL dùng để quyết định:** MLP. ResNet-MLP được báo cáo theo cùng quy tắc như kết quả phụ.
- **H1:**
  - Tại mỗi n ∈ {1k, 3k, 10k}, d\_s = AUC\_MLP − AUC\_LightGBM với seed 0–4.
  - t-test ghép cặp **một phía** (H₀: mean d ≥ 0; H₁: mean d < 0), df = 4, cho 3 p-value.
  - **Holm step-down** với α = 0.05: xếp p tăng dần, bác bỏ p\_(i) khi p\_(i) ≤ α/(m − i) với i = 0, …, m − 1; dừng ở lần đầu không bác bỏ được.
  - H1 được xác nhận nếu cả 3 p-value bị bác bỏ. t-CI hai phía chưa hiệu chỉnh chỉ dùng để mô tả.
- **H2:** với mỗi seed s ∈ {0, 1, 2}, b\_s = OLS slope của d\_s(n) theo log₁₀ n trên 8 mức n của E3 (1k–3M; 10M bỏ khi cắt giảm 07/11). H2 được xác nhận (thăm dò) nếu cận dưới t-CI của mean b\_s > 0.
- **n\*:**
  - Điểm đổi dấu đầu tiên của đường mean\_s d\_s(n), nội suy tuyến tính theo log₁₀ n.
  - CI percentile 95% bằng trajectory bootstrap 2000 lần. Báo "không xác định" nếu đường không đổi dấu hoặc hơn 10% số lần bootstrap không đổi dấu.
  - Báo thêm n\* của từng seed. Với k = 3 chỉ có 10 tổ hợp bootstrap khác nhau, nên CI có độ phân giải thấp (thăm dò).
- **H3:**
  - Với mỗi seed s ∈ {0, 1, 2} và m ∈ {MLP, LightGBM}: slope\_m,s của ΔFE\_m,s(n) theo log₁₀ n tại n ∈ {10k, 100k, 1M} (10M bỏ khi cắt giảm 07/11; slope chỉ dựa trên 3 điểm, ghi ở mục hạn chế).
  - Được xác nhận (thăm dò) **khi và chỉ khi** đạt cả hai: (a) cận trên t-CI của mean slope\_MLP < 0, tức ΔFE của DL thực sự giảm; (b) cận trên t-CI của mean\_s (slope\_MLP,s − slope\_LightGBM,s) < 0.
  - Nếu chỉ đạt (b) thì chỉ báo "DL giảm tương đối so với GBDT", không báo H3 được xác nhận.
- **H4:** mean R² (7 đặc trưng) của encoder đã huấn luyện trừ từng đối chứng, ghép cặp theo seed 0–2. Xác nhận (thăm dò) nếu cận dưới t-CI > 0 cho cả hai đối chứng.
- **H5:**
  - Tại mỗi n ∈ {10k, 100k} (1M bỏ khi cắt giảm 07/11) và seed s ∈ {0, 1, 2}: R\_m,s = max\_p AUC − min\_p AUC qua 3 pipeline; D\_s = R\_MLP,s − R\_LightGBM,s.
  - MLP nhạy hơn tại n nếu cận dưới t-CI của mean D\_s > 0. H5 được xác nhận nếu đúng ở cả 2 mức n; nếu không thì báo theo từng mức n.
  - **Báo cáo kèm theo:** AUC từng pipeline (mean, t-CI) cho LR, LightGBM, MLP; các contrast có hướng ghép cặp theo seed (standard − none, quantile − none, quantile − standard) kèm t-CI.
  - **Không** kết luận "LightGBM/tree-based gần như không nhạy", vì không có biên tương đương được khóa trước.
- **Dữ liệu cho quyết định:** AUC trên **clean_test** (mục 4.1) của các run đã định sẵn trong `run_matrix.csv`; AUC trên test gốc báo kèm. Không có lựa chọn mô hình, ngưỡng hay HP nào dựa trên test.

## 8. Biến giữ cố định và quy tắc công bằng

- Cố định: clean_val, clean_test, test gốc, val gốc (mục 4.1); chỉ số tập con cho mỗi cặp (n, seed), dùng chung cho mọi mô hình; quy tắc early stopping; số epoch / số vòng tối đa; code metric; dtype float32; phiên bản thư viện; phần cứng (máy M2 cho mọi số đo thời gian).
- Tiền xử lý mặc định: tree-based dùng dữ liệu thô; LR, MLP, ResNet-MLP dùng standardize. Các biến thể khác chỉ xuất hiện trong E7.
- **Tham số tiền xử lý:**
  - StandardScaler(with_mean, with_std).
  - QuantileTransformer(n_quantiles = 1000, output_distribution = "normal", subsample = 1.000.000, random_state = seed của run).
  - Chỉ fit trên train của từng run; ép về float32 sau khi biến đổi.
- Ngân sách tuning theo `configs/models/*.json`; seed tuning tách khỏi seed đánh giá.
- Q2 dùng lại HP đã tune trên F_all; E2b/E4s kiểm tra độ nhạy bằng cách tune lại trên F_low.

## 9. Kiểm soát data leakage

1. Scaler / quantile transformer chỉ fit trên train của từng run; có test tự động ở GĐ2.
2. Code tuning, early stopping và chọn mô hình không nhận chỉ số test; có `assert` và test.
3. Ngưỡng, early stopping, HP, mô hình đại diện và trọng số ensemble chỉ dựa trên clean_val (mục 4.1, 6.2).
4. `scripts/check_leakage.py`: ba split rời nhau, dòng trùng trong và giữa các split, không có cột ID / thời gian, tỉ lệ nhãn theo khối.
5. Danh sách đặc trưng bỏ đi trong E8 được định trước.
6. E10 chỉ đọc dự đoán đã đóng băng theo frozen manifest.
7. Probe E9 chỉ dùng dữ liệu lấy từ train_pool, rời với tập huấn luyện encoder (mục 6.3).

### 9.1 Kiểm tra dữ liệu (GĐ1, `config.json` → `data_audit`)

- Mỗi dòng raw có đúng 29 trường số; nhãn thuộc {0, 1}; không NaN, không Inf.
- **Schema 28 cột:** `features.low_level + features.high_level` phải bằng **chính xác** `btl7.config.CANONICAL_FEATURES`, một tuple độc lập theo mô tả UCI, cả tên lẫn thứ tự. `load_project_config()` validate điều này; đổi chỗ hai tên thì báo lỗi. `metadata.json` và `audit_report.json` ghi `feature_schema_sha256`; audit kiểm tra HARD. Thống kê từng cột nằm ở `feature_stats.csv`.
- `X.npy`: float32 little-endian (`<f4`), shape (11.000.000, 28). `y.npy`: uint8, shape (11.000.000,).
- So khớp chính xác raw với processed tại các dòng cố định {0, 1, 2, 999.999, 5.000.000, 9.999.999, 10.000.000, 10.499.999, 10.500.000, 10.999.999} và 1000 dòng ngẫu nhiên (seed 2026).
- Giữ đúng thứ tự file gốc: test là 500.000 dòng cuối của raw, xác nhận trước mọi hoán vị.
- **Dòng trùng:** BLAKE2b 8 byte của vector 28 đặc trưng float32 (không gồm nhãn), chỉ dùng để tìm ứng viên; sau đó xác minh trùng khít bằng so sánh bytes. Nhãn được kiểm tra riêng để phát hiện nhóm có nhãn mâu thuẫn. So sánh văn bản raw chỉ là kiểm tra mẫu bổ sung. Số liệu đầy đủ (kèm mẫu số và tỉ lệ) nằm trong `audit_report.json` → `duplicates`.
- SHA256 của raw, `X.npy`, `y.npy`, `perm_seed*.npy` và `metadata.json`.
- **Danh tính nguồn (cổng nghiệm thu GĐ1):** hàm dùng chung `btl7.data.verify_raw_file` cho download, prepare và audit. File `.gz` phải khớp `raw_bytes` + `raw_sha256`; file `.csv` đã giải nén phải khớp `raw_uncompressed_bytes` + `raw_uncompressed_sha256`, tức SHA256 của `gunzip -c` trên đúng bản `.gz` có `raw_sha256`. **Thiếu tham chiếu hoặc lệch thì audit HARD FAIL**; `prepare_data.py` từ chối chạy trừ khi có cờ `--allow-unverified` (chỉ dùng khi phát triển, metadata ghi `verified: false`).
- **Kết quả GĐ1** (chi tiết ở `data/DATA_CARD.md`, `results/data_audit/`): mọi kiểm tra schema, split, hoán vị và mặt nạ đều PASS. Danh tính nguồn PASS: SHA256 nội dung giải nén của bản `.gz` (Colab) khớp `HIGGS.csv` local; 0 HARD FAIL. Dòng trùng được xử lý theo mục 4.1.
- **EDA** (`notebooks/01_eda.ipynb`, `config.json` → `eda`): Phần A là QA toàn tập, chỉ dùng kết quả audit (nhãn, split, dòng trùng), không đọc giá trị đặc trưng. Phần B là EDA đặc trưng, chỉ dùng mẫu 500.000 dòng của train_pool (hoán vị seed 2026). `feature_stats.csv` (toàn tập) chỉ thuộc data audit.

## 10. Tái lập kết quả và hợp đồng artifact

### 10.1 Truy vết (`config.json` → `provenance`)
- Mỗi run ghi: git HEAD, cờ dirty, danh sách file code đang thay đổi, sha256 của phần thay đổi, config_hash, data sha256, subset_digest, host, phiên bản Python và thư viện.
- **"Sạch" chỉ xét các đường dẫn code** trong `provenance.code_paths`: `btl7/`, `scripts/`, `configs/`, `tests/`, `notebooks/`, `config.json`, `requirements.txt`, `pyproject.toml`, `Makefile`. Bị coi là bẩn khi có file đã sửa hoặc file mới chưa track trong các đường dẫn này. Output của run (`results/`, `data/`) và tài liệu (`docs/`, `report/`, `slides/`, `*.md`) **không** làm bẩn, nên các run chính thức liên tiếp không tự chặn nhau.
- **Run chính thức** (official = true) bị từ chối nếu repository chưa có HEAD hoặc code chưa sạch. Cài đặt ở `btl7.repro.git_code_state` và `check_run_allowed`, có test trong `tests/test_repro.py`.
- Run dirty chỉ được phép với E0 (official = false) và được gắn nhãn dirty.
- Output của run được commit định kỳ; việc này không ảnh hưởng đến các run đang chờ chạy.

### 10.2 Tất định (`config.json` → `determinism`)
- **Python / numpy:** `random.seed`; numpy `default_rng(seed)` được truyền tường minh.
- **torch CPU:** `manual_seed`, `use_deterministic_algorithms(True)`, `set_num_threads(8)`.
- **torch CUDA (Colab):** `torch.cuda.manual_seed_all`, `use_deterministic_algorithms(True)`, `cudnn.deterministic = True`, `cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG = :4096:8` (thiếu thì trainer báo lỗi trước mọi lệnh CUDA). Thứ tự chọn thiết bị: `compute.device_preference` = cuda → mps → cpu.
- **torch MPS:** `torch.mps.manual_seed`, `use_deterministic_algorithms(True, warn_only=True)` vì MPS không đảm bảo tất định; độ lệch giữa các lần chạy được đo và báo cáo.
- **Duyệt dữ liệu:** `num_workers = 0`; xáo trộn bằng `torch.Generator().manual_seed(seed)`; không dùng `worker_init_fn`.
- **LightGBM:** `deterministic = true`, `force_col_wise = true`, `num_threads = 8`, các seed (seed, bagging_seed, feature_fraction_seed, data_random_seed) = seed của run.
- **sklearn:** `random_state = seed`.
- **Biến môi trường:** `OMP_NUM_THREADS = MKL_NUM_THREADS = 8`.
- Tất cả các cờ trên được lưu trong resolved config của run.
- **Kiểm thử tái lập (GĐ2):** chạy 2 lần trên CPU cùng seed; yêu cầu max |Δ dự đoán| ≤ 1e-6 và |Δ AUC| ≤ 1e-6 **và cùng checkpoint** (best epoch DL / best_iteration LightGBM); báo cả hai giá trị. CUDA (Colab) là cổng như CPU. Trên MPS chỉ đo và báo độ lệch (không làm FAIL); `<gpu>_vs_cpu` chỉ báo cáo. DL tối đa `repro_test.max_epochs` = 20 epoch (CLI chỉ được giảm, 1–20).

### 10.3 Artifact của mỗi run (`config.json` → `artifacts`)

Thư mục: `results/runs/<experiment>/<model>/<feature_set>/<preprocessing>/<variant>/n<N>/seed<S>/`

| File | Nội dung |
|---|---|
| `config.json` | Resolved config đầy đủ (HP sau clamp, cờ tất định, provenance) + config_hash |
| `metrics.json` | Theo schema `artifacts.metrics_schema` (bên dưới) |
| `train_log.csv`, `run.log` | Log huấn luyện |
| `preds.npz` | `preds_val` (500.000 = toàn bộ val gốc, phần tử i ↔ dòng val.start + i) và `preds_test` (500.000 = toàn bộ test gốc), dạng **float32** (nén), không hạ xuống float16 |
| `model.*` | Checkpoint: `.pt` (DL), `.txt` (LightGBM), joblib (LR) |
| `preprocessor.joblib` | Transformer đã fit (nếu có) |
| `rng_state.json` | Seed và trạng thái RNG lúc bắt đầu |
| `artifacts.json` | sha256 của mọi file lớn |
| `complete.json` | Ghi **cuối cùng** (run chính thức chỉ được bỏ qua / gộp / nghiệm thu khi `git_head` đủ 40 hex và **bằng commit nghiệm thu**: commit đang chạy ở `execute` và `--sync-dir`, `--expected-commit` ở `merge_results.py` / `check_complete.py`; nhóm tuning phải cùng (fingerprint, commit)): sha256 của **mọi** file trong thư mục run, run_id, config_hash. Run được ghi vào thư mục tạm `.<seed>.inprogress` cạnh thư mục đích và chỉ được rename thành thư mục cuối sau khi `complete.json` hợp lệ, nên thư mục cuối luôn hoặc hoàn tất hoặc là run legacy; thư mục tạm bị ngắt được xóa và chạy lại. Chỉ run có `complete.json` hợp lệ (`btl7.artifacts.validate_run`: file + sha256, run_id, config_hash, schema, preds, provenance sạch, host thỏa `host_policy`, host/fingerprint khớp giữa metrics và provenance, fingerprint tính lại được, thiết bị DL đúng host) mới được coi là xong. Run bỏ qua mà manifest thiếu dòng `ok` khớp artifact thì được thêm đúng một dòng phục hồi. Thư mục đã hoàn tất không bao giờ bị ghi đè |
| Run legacy | Run trước hợp đồng `complete.json` (E1 @ `c3b2bf1`) được ghim trong `configs/legacy/E1.json` (`scripts/grandfather_legacy.py`: kiểm nội bộ rồi ghim sha256 mọi file, config_hash gốc, git HEAD gốc; không sửa thư mục run). `check_complete.py` công nhận chúng bằng `validate_legacy_run` theo snapshot gốc, **không** resolve lại bằng config hiện tại. Runner không xóa thư mục legacy |

**Schema `metrics.json`** (`config.json` → `artifacts.metrics_schema`, phiên bản 1):
- `eval_sets` **bắt buộc** có `clean_val`, `clean_test`, `test_original`; `val_original` là tùy chọn, chỉ để tham khảo. Mỗi tập ghi: `rows`, `label_counts`, `signal_ratio`, `index_digest`, `mask_sha256` (tập gốc ghi null) và `metrics` = {roc_auc, log_loss, brier, ece, accuracy_at_threshold, accuracy_at_0.5}.
- **Quy tắc chỉ số:** metric của tập sạch tính trên `preds_split[clean_idx − split.start]`; tập gốc dùng toàn bộ `preds_split`.
- `selection`: `selection_set = "clean_val"` (bắt buộc), `early_stopping_metric` (`"clean_val roc_auc"` với LightGBM và DL bật early stopping; `"disabled"` với LR, RF và DL `early_stopping_off`), `checkpoint_rule` (`best_clean_val_auc` / `best_iteration_clean_val_auc` / `last_epoch` / `final_fit`, phải khớp với `early_stopping_metric`), `best_epoch`/`best_iteration`, `threshold` = {value, source: "clean_val", objective, clean_val_accuracy}.
- Không dùng khóa mơ hồ kiểu `val_auc` / `test_auc`.
- **Ngoại lệ cho run tuning (E2)** (`metrics_schema.tuning_exception`): run tuning không nhận chỉ số test (cổng runtime `RuntimeError` trong `eval_indices`, chạy trước khi tạo chỉ số test hay mở mặt nạ; không dùng `assert` vì `python -O` bỏ qua), nên `eval_sets` chỉ gồm `clean_val` (bắt buộc) và `val_original`; `clean_test`, `test_original` bị cấm; `preds.npz` chỉ có `preds_val`. `btl7.runner.validate_metrics` kiểm tra schema trước khi ghi `metrics.json` (có test).

- Nhãn y_val, y_test và chỉ số dòng được lưu một lần trong `data/processed` (có sha256). Mỗi run lưu split digest và `subset_digest` (sha256 của chỉ số train đã sắp xếp).
- **Ngoại lệ RF:** chỉ lưu mô hình khi n ≤ 100k hoặc khi run được chọn cho E10, vì file mô hình rất lớn. Các run khác tái tạo được từ config + seed; dự đoán vẫn lưu đầy đủ.
- `preds.npz` và `model.*` không được commit (quá lớn); sha256 của chúng nằm trong `artifacts.json` và manifest.
- **Hai lớp lưu trữ (review R10-H2):** (1) **metadata trong Git**: `config.json`, `metrics.json`, `artifacts.json`, `complete.json`, `run.log`, `train_log.csv`, `rng_state.json`, `configs/legacy/*.json`, manifest; (2) **artifact store ngoài Git**: `preds.npz`, `model.*`, `preprocessor.joblib` (`.gitignore`), nằm trên máy M2 trong `results/runs/`; bản sao lưu dự kiến ở `MyDrive/btl7/artifact_store/` (người dùng tự upload). E1: đã tạo `E1_artifact_store.zip` (27 file, 224 MB, kèm `results/runs/E1_artifact_store_sha256.txt`; giải nén thử 27/27 khớp SHA256) ngày 27/10; người dùng báo **đã upload** lên `MyDrive/btl7/artifact_store/` (27/10). SHA256 của bản trên Drive chưa được đối chiếu; khi phục hồi, chạy `shasum -a 256 -c results/runs/E1_artifact_store_sha256.txt` rồi `check_complete --experiment E1`. Clean checkout / bundle chỉ có lớp (1); muốn nghiệm thu lại một experiment (vd. `check_complete --experiment E1` = 11/11) phải phục hồi lớp (2) vào `results/runs/` trước. Kết quả "E1 11/11" là trên artifact store đầy đủ của M2, không phải tính chất tự có của bundle. Test integration E1 chỉ chạy khi đủ mọi file đã ghim; logic grandfather được kiểm bằng test tổng hợp.
- `results/manifest.csv` ghi trạng thái từng run. Run chỉ được bỏ qua khi thư mục cuối có `complete.json` hợp lệ, cùng config_hash và (run chính thức) cùng commit đang chạy; thư mục cuối chỉ có `metrics.json` (legacy) được giữ nguyên và báo dừng, không bỏ qua, không xóa.
- Bảng và hình chỉ sinh bằng script từ `results/`; số liệu trong báo cáo Word lấy từ CSV sinh tự động, không gõ tay.

## 11. Chiến lược bộ nhớ và tính toán (máy M2, 8 GB RAM)

**Phương án A (mặc định):**
- Chuyển `csv.gz` theo khối sang memmap float32 (khoảng 1,2 GB trên đĩa).
- Mỗi run chỉ nạp tập con của mình; chạy tuần tự từng job.
- RF bị giới hạn như mục 5.
- Ngân sách RAM: 6 GB (`compute.ram_budget_gb`).

**Phương án C (đã được duyệt):**
- Run có n ≥ 3M được phép chạy trên Google Colab (qua extension trong VS Code), cùng code, seed và cấu hình.
- **Ngoại lệ E2 (chốt 26/10):** toàn bộ E2 (tuning, mọi n) chạy **chỉ** trên Colab (`host_policy = colab_only`, M2 bị từ chối), vì E2 chỉ dùng để chọn HP: thời gian/RAM của E2 không dùng cho chi phí, metric E2 không báo cáo như kết quả; HP chọn xong được dùng cho E3/E4 trên M2.
- **Host và thiết bị thật:** `detect_host` chỉ dựa trên dấu hiệu runtime (macOS arm64 → `local_m2`; Linux + `/content` + biến/gói Colab → `colab`), không dựa trên biến môi trường tự khai. DL phải chạy đúng thiết bị của host (`compute.required_dl_device`: M2 → mps, Colab → cuda); không âm thầm rơi về CPU.
- **Một runtime cho mỗi nhóm tuning:** mỗi run ghi fingerprint có schema phiên bản (`fingerprint_version` = 1; validator kiểm đúng tập khóa theo thiết bị, giá trị không rỗng, `package_versions` có đúng 7 gói của `btl7.repro.PACKAGES` với phiên bản là chuỗi không rỗng, digest tính lại được, `btl7.repro.check_fingerprint_schema`) và `runtime.fingerprint_digest` (nền tảng, CPU, số CPU, Python, phiên bản gói, thiết bị; GPU, CUDA runtime, cuDNN, **driver NVIDIA** (đọc bằng `nvidia-smi`, lỗi → dừng) nếu dùng CUDA). Phiên Colab (session) được ghi để truy vết nhưng không nằm trong digest, vì hai phiên cùng phần cứng/phần mềm cho kết quả tất định như nhau. Mọi trial của cùng (mô hình, feature_set, anchor) phải cùng digest: runner từ chối chạy trial trên runtime khác với các trial đã hoàn tất của nhóm; merge và `check_complete.py` cũng kiểm; bước gộp tuning GĐ3 gọi `btl7.tuning.assert_single_host`. **Nghiệm thu E2 sau khi đổi config:** `config_hash` chứa `spec_version`, nên run E2 (tạo ở `94574c9`, spec 0.8) được resolve lại bằng **code + config + ma trận tại chính commit đó** (`check_complete.py --config-commit`, bắt buộc bằng `--expected-commit`): `resolve_at` tạo git worktree tạm ở commit, chạy resolver của snapshot trong tiến trình con (gỡ finder editable install, kiểm `btl7.__file__` nằm trong worktree), rồi xóa worktree. `data/processed` (không nằm trong Git) dùng bản hiện tại chỉ khi `checksums.json` bằng bản sao đã commit tại snapshot (`results/data_audit/processed_checksums.json`); các dòng ma trận của experiment phải giống hệt hiện tại. HP lấy mẫu loguniform (`np.exp`/`np.log`) lệch vài ulp giữa libm Linux (Colab) và macOS (đo được ≤ 1,8e-15 tương đối ở 46/146 run E2): khi `config_hash` lệch, chỉ chấp nhận nếu `config.json` đã lưu (đọc strict: từ chối `NaN`/`Infinity`) bằng config resolve lại, ngoại trừ các khóa `hp.<k>` có `dist = loguniform` trong `search_space` (LightGBM `learning_rate`, `lambda_l2`; MLP/ResNet-MLP `lr`, `weight_decay`) lệch tương đối ≤ 1e-12 và cả hai hữu hạn; mọi trường khác khớp chính xác. Số run này được báo riêng.
- **Quy trình Colab** (`notebooks/colab_e2.ipynb`): runtime Colab là Python 3.13, nên notebook tạo venv **Python 3.12** (`uv`) và cài **đúng** `requirements.txt` (cả torch 2.14.1, bản CUDA từ PyPI), cùng phiên bản với M2; mọi bước chạy qua `subprocess` và dừng khi mã thoát khác 0. Các cổng: commit đúng `EXPECTED_COMMIT` + code sạch; host = colab, thiết bị = cuda; dữ liệu theo một trong hai nhánh: (a) dựng lại từ `HIGGS.csv.gz` (kiểm `raw_sha256`) rồi kiểm SHA256 từng file với `results/data_audit/processed_checksums.json` (file này nằm trong `provenance.code_paths`), hoặc (b) dùng bản cache trên Drive **chỉ khi** `cache_provenance.json` khớp `raw_sha256` và SHA256 của file tham chiếu, rồi vẫn kiểm SHA256 từng file; nhánh (b) không phải "dựng lại từ raw trong phiên này". Tiếp theo `env_check cuda`, `repro_check` (CPU và CUDA lặp 2 lần phải trong ngưỡng, cùng best epoch; trên Colab thiếu CUDA là FAIL); chạy `run_experiment.py --experiment E2 --sync-dir <Drive>`; cuối cùng `check_complete.py` (đủ 152 run bắt buộc, hợp lệ, đúng config_hash, có dòng manifest ok, một runtime mỗi nhóm). **Thực tế (07/11):** các phiên Colab bị ngắt trước cổng này; E2 dừng ở 146/152 và quyết định ngân sách thiếu (mục 5) được áp dụng khi nghiệm thu **local** trên code mới: `check_complete.py --experiment E2 --expected-commit $C --config-commit $C` với `C = 94574c9…` → 146/146 + 6 miễn trừ. Clone `94574c9` trong notebook không biết danh sách miễn trừ, nên cổng trong notebook vẫn đòi 152 và không dùng để nghiệm thu nữa.
- **Đồng bộ và gộp** (`btl7/artifacts.py`, dùng chung cho `--sync-dir` và `scripts/merge_results.py`): chỉ nhận run có `complete.json` hợp lệ; chép qua staging rồi rename; đích đã hoàn tất thì không bao giờ ghi đè (cùng nội dung → bỏ qua; khác nội dung hoặc đích hỏng → xung đột, dừng); đích chưa có `complete.json` (dở dang) → thay; manifest gộp theo dòng, ghi file tạm rồi replace, chỉ nhập dòng `ok` khi run đã được chấp nhận và experiment/model/host/git_head/git_dirty/config_hash khớp artifact, cùng dòng `error`/`crashed` để giữ lịch sử.
- Metric chất lượng gộp chung với kết quả chạy ở máy local; metric thời gian chỉ lấy từ máy M2.
- Mỗi run ghi rõ trường `host`.

**Điểm quyết định 25/10** (sau pilot E1): nếu RAM dự báo ở 10M vượt ngân sách và Colab không khả dụng, giảm `n_max` xuống 3M (phương án B) và ghi vào mục 15.

**Kết quả điểm quyết định (E1 xong 23/10, chốt 26/10; số đo ở `results/tables/e1_pilot.csv`):**
- **Giữ `n_max` = 10M**, không dùng phương án B: RSS đỉnh lớn nhất đo được 2,68 GB (ResNet-MLP, 3M); ngoại suy tuyến tính 1M→3M cho 10M khoảng 4,5 GB (DL), 2,6 GB (LightGBM), dưới ngân sách 6 GB. Run 10M chạy khi đã đóng ứng dụng nặng, hoặc trên Colab.
- **Không cắt giảm** theo danh sách dưới: ngoại suy E2–E8 khoảng 48 giờ máy (19 giờ ở n ≥ 3M được phép chạy trên Colab).
- **Giữ nguyên giới hạn ngân sách huấn luyện** (lựa chọn (a)): DL `max_epochs` = 30 khi n > 1M, LightGBM `num_boost_round_max` = 5000. Ở E1 3M, MLP và ResNet-MLP có best epoch = 30/30, LightGBM dừng ở vòng 4069/5000, nên ở n lớn giới hạn có thể ràng buộc. Hệ quả cho báo cáo: Q1 được phát biểu là **so sánh dưới ngân sách huấn luyện cố định** (ghi trong mục hạn chế); mọi bảng E3/E4 báo kèm, cho từng (mô hình, n), số run có best epoch = `max_epochs` hoặc best iteration = `num_boost_round_max` (giới hạn ràng buộc), lấy từ `metrics.json`.

**Thứ tự cắt giảm khi thiếu thời gian:**
1. Bỏ FT-Transformer.
2. Bỏ SUSY.
3. Giảm seed ở 10M xuống 2.
4. Bỏ mốc 3M.
5. Thu gọn E5 còn optimizer + regularization.

**Cắt giảm 07/11** (hạn 07/11 không kịp; mục tiêu mới 10/11; người dùng quyết định khi E2 trên Colab dừng; số run hoàn tất xác nhận sau khi gộp là 146/152). Ngoại suy từ E0/E1 cho phần còn lại chạy tuần tự trên M2: khoảng 38 giờ máy nếu giữ nguyên (đã bỏ phần tùy chọn), không kịp. Áp dụng:
- Bước 1 (bỏ FT-Transformer): mọi dòng tùy chọn không chạy. Bước 2 (SUSY) vốn không có trong ma trận.
- **Khác thứ tự trên:** bỏ mốc **10M** ở E3 và E4, giữ 3M (người dùng chọn; thứ tự gốc là bỏ 3M trước). Q1 vì thế chỉ kết luận trên dải 1k–3M; H2 dùng 8 mức n; H3 dùng {10k, 100k, 1M}.
- Bước 5: E5 chỉ còn baseline + 12 biến thể optimizer + 4 biến thể regularization (không có, chỉ dropout, chỉ weight decay, tắt early stopping): 51 run.
- E7 bỏ n = 1M (H5 kiểm tại {10k, 100k}); E8 chuyển từ n = 1M về 100k, giữ đủ 7 đặc trưng × 2 mô hình × 3 seed.
- Kết quả: 482 run chính thức E3–E8 (E3 187, E4 130, E5 51, E6 18, E7 54, E8 42) + 9 probe E9 = 491 công việc; ước tính ban đầu khoảng 16 giờ máy trên M2 dựa trên HP **mặc định** của E1 (đã chứng tỏ quá thấp, xem S1). Các dòng E0, E1, E2, E6, E9 của ma trận không đổi; các dòng còn lại giữ nguyên nội dung.
- Mọi phần bị cắt được liệt kê ở mục hạn chế của báo cáo.

**Cắt giảm S1** (07/11, sau khi gộp tuning; người dùng chọn): HP tuned nặng hơn nhiều so với HP mặc định dùng cho ngoại suy E1. MLP tuned ở n = 1M là depth 6, width 1024, trial tốt nhất chạy 89 epoch trên Colab. Ước tính lại cho 482 run S0 bằng HP tuned: khoảng 90 giờ máy (ước tính thăm dò, phép đo epoch thăm dò khi đó không được lưu và ma trận S0 không được commit, nên số này **không tái hiện được**; chỉ dùng để quyết định cắt giảm). Áp dụng:
- E3: seed 3, 4 chỉ ở n ≤ 10k (H1 cần seed 0–4); n ≥ 30k chỉ seed 0–2 (H2, n\* chỉ dùng seed 0–2). Learning curve ở n ≥ 30k là trung bình 3 seed.
- E4 (cả E4s): chỉ seed 0–2 (H3 chỉ dùng seed 0–2).
- E5, E6 chuyển về n = 100k; baseline dùng HP tuned ở anchor nhỏ theo `anchor_rule` (n ≤ 100k). Kết luận ablation chỉ cho n = 100k.
- Kết quả: 390 run chính thức E3–E8 (E3 147, E4 78, E5 51, E6 18, E7 54, E8 42) + 9 probe E9. **Ước tính tái hiện được** (`python -I scripts/estimate_runtime.py` → `results/tables/runtime_estimate.csv`, `runtime_estimate_summary.json`; công thức và giả định trong docstring): **38,5 / 41,3 / 44,2 giờ máy** trên M2 ở min / median / max giây/epoch MLP tuned 1M đo bằng `scripts/bench_epoch.py` (`results/env/bench_epoch_mlp_n1000000_local_m2.json`: 45,4 và 59,3 giây/epoch; máy đang mở ứng dụng khác, swap 8,7 GB, nên dao động lớn; hai lần đo này không có UTC và đo trên tree bẩn ở `94574c9`, trước khi script được commit — chỉ là đầu vào ước tính lịch chạy). Phần nặng nhất: E4 MLP 1M (9 run, khoảng 11,7 giờ), E3 MLP 3M và 1M. Đây là ước tính, không phải số đo. Thứ tự chạy: E3 → E4 → E7 → E8 → E5 → E6 → E9; khi chạy phải đóng ứng dụng nặng (mục 11.1).
- E0, E1, E2, E7, E8, E9 của ma trận không đổi; E3 chỉ đổi cột `block` ở các dòng còn lại (tách block theo seed).

### 11.1 Protocol đo chi phí (`config.json` → `benchmark`)

- **Điều kiện đo:** chỉ trên máy M2; cắm sạc; đóng ứng dụng nặng; mỗi lần một job; 8 thread.
- **`fit_seconds`:** `time.perf_counter` bao quanh phần fit, **có tính** đánh giá clean_val cho early stopping, **không tính** nạp dữ liệu và tiền xử lý (hai phần này đo riêng: `load_seconds`, `preprocess_seconds`). Với MPS, gọi `torch.mps.synchronize()` trước khi bắt đầu và trước khi dừng đồng hồ.
- **`predict_seconds_per_100k`:** 1 lần warm-up + 5 lần lặp trên 100k dòng đầu của val gốc (chỉ để đo thời gian); báo median và IQR; DL dùng batch 65536.
- **E1:** trong cùng tiến trình, 1 run warm-up ở n = 10k (không tính; 10k dòng đầu của tập con đã sắp xếp, **resolve với n = 10k**, nên batch/epoch/patience theo quy tắc của 10k) rồi 3 run tính giờ ở n mục tiêu; báo median và min–max.
- **RAM:** psutil lấy mẫu RSS mỗi 0,2 s; `peak_rss_gb` = max của các mẫu và `ru_maxrss`. Bộ nhớ MPS lấy bằng `torch.mps.driver_allocated_memory()` cùng nhịp. Do bộ nhớ hợp nhất, RSS và bộ nhớ MPS có thể chồng lấn; báo cả hai.
- **Đường cong chi phí theo n:** từ các run E3 có host = M2 (median qua seed) và E1. Run chạy trên Colab không dùng cho phần chi phí.

## 12. Ánh xạ bài giảng → thực nghiệm

| Nội dung bài giảng | Dùng ở đâu |
|---|---|
| Bài 1: học máy cổ điển cần xây dựng đặc trưng thủ công; học sâu học biểu diễn | Khung lý thuyết cho Q2, E4, E7, E9 |
| Bài 2: rủi ro thực nghiệm, bias–variance, regularization L1/L2, cross-entropy | LR baseline; giải thích learning curve; weight decay |
| Bài 3: MLP, backprop, khởi tạo Xavier, vanishing/exploding gradient, inductive bias, dropout, early stopping | Kiến trúc MLP/ResNet-MLP; E5; E6; thảo luận inductive bias của cây và MLP |
| Bài 4: SGD, Momentum, AdaGrad/RMSProp/AdaDelta, Adam (bias correction), scheduler, warmup | E5 (optimizer, scheduler) |

## 13. Giai đoạn và tiêu chí nghiệm thu

| GĐ | Thời gian | Nghiệm thu |
|---|---|---|
| 0. Đặc tả, môi trường | 21–22/10 | `make env-check` chạy được (MPS matmul khớp CPU; LightGBM fit, hai tiến trình riêng); `make test` pass; `make matrix` sinh ma trận không mâu thuẫn; có commit GĐ0 |
| 1. Dữ liệu | 22–23/10 | Đạt mọi kiểm tra ở mục 9.1; tỉ lệ nhãn được ghi; báo cáo split rời nhau và dòng trùng; SHA256; `DATA_CARD.md`; notebook EDA chạy hết không lỗi |
| 2. Code lõi + test | 23–25/10 | `pytest` pass, có test leakage (transformer chỉ fit trên train; tuning không nhận test); E0 cho đủ 5 mô hình; kiểm thử tái lập CPU đạt mục 10.2; E1 có số đo thời gian và RAM |
| 3. Tuning | 25–26/10 | Ngân sách đúng config; HP lưu vào `results/tuning/`; test chưa bị dùng |
| 4. Q1 + Q2 | 26–30/10 | Manifest đủ theo `run_matrix.csv` (hoặc ghi rõ run thiếu); bảng và hình E3/E4; phân tích H1–H3 dùng `btl7/analysis.py` (đã có test giữ trajectory seed) |
| 5. Ablation, probe, lỗi | 30/10–01/11 | Bảng E5–E8, R² của E9, frozen manifest được commit trước notebook E10; notebook E10 kèm kết luận. **Thực tế (09/11):** E10 làm bằng `scripts/freeze_e10.py` + `scripts/run_error_analysis.py` thay cho notebook (manifest commit `2679019` trước kết quả `d0aa972`); kết luận nằm ở mục 8 của báo cáo |
| 6. Báo cáo Word | 01–04/11 | Khoảng 20 trang; mọi số liệu truy được về CSV; trả lời Q1/Q2 theo quy tắc ở mục 7.2; có mục hạn chế |
| 7. Slide + vấn đáp | 04–06/11 | Slide PowerPoint khoảng 15 phút; ít nhất 30 câu hỏi kèm trả lời. **Thực tế (09/11):** người dùng bỏ slide; chỉ làm 30 câu hỏi vấn đáp (`docs/QA_VAN_DAP.md`) |
| 8. Đóng băng | 06–07/11 | Tạo môi trường mới, chạy smoke, sinh lại bảng và hình khớp với bản cũ; notebook chạy lại từ đầu không lỗi |

## 14. Rủi ro chính

| Rủi ro | Giảm thiểu |
|---|---|
| RAM 8 GB | Memmap, nạp từng tập con, chạy tuần tự, giới hạn RF; dùng Colab cho n ≥ 3M |
| MPS không tất định hoặc thiếu op | Dùng float32, fallback CPU, ghi lại độ lệch. Đo ở GĐ2 (`results/env/repro_check_dl.json`, n = 10k, 20 epoch): MPS lặp 2 lần trùng khít; MPS so với CPU chọn checkpoint khác (epoch 12 so với 15), \|Δ AUC\| clean_val = 0,0007 (MLP) và 0,0011 (ResNet-MLP). Thiết bị được ghi trong mỗi run; mọi run DL local dùng cùng thiết bị (MPS) |
| Thiếu thời gian | Pilot E1, điểm quyết định 25/10, thứ tự cắt giảm ở mục 11 |
| Tuning không công bằng | Ngân sách và sampler cố định trong config; seed tuning riêng; công bố không gian tìm kiếm |
| Môi trường Colab khác máy local | Ghim phiên bản (trừ `torch`: Colab dùng bản CUDA sẵn có, phiên bản được ghi lại); ghi `host`; so sánh AUC của một run 1M chạy ở cả hai nơi |
| **Xung đột OpenMP (GĐ0; đính chính ở GĐ2):** `torch` và `lightgbm` mỗi thư viện mang một `libomp` riêng. Probe GĐ2 (mỗi tổ hợp 3 lần, mỗi lần một tiến trình): import `lightgbm` rồi `torch` → huấn luyện torch 8 luồng segfault (−11), fit LightGBM vẫn OK; import `torch` rồi `lightgbm` → fit LightGBM segfault, torch OK; torch 1 luồng hoặc sklearn + torch: OK. **Không có thứ tự import nào an toàn cho cả hai** (kết luận GĐ0 "import lightgbm trước là an toàn" là sai) | **Quy tắc thiết kế:** không bao giờ nạp cả hai trong một tiến trình. Mỗi run một tiến trình con (`scripts/run_experiment.py`); `torch` chỉ import trong `models_dl`/`trainer`, `lightgbm` chỉ import bên trong `fit_lightgbm`; `runner` import lười theo họ mô hình; test LightGBM chạy trong subprocess, `conftest.py` làm phiên pytest thất bại nếu cả hai cùng được nạp (có test). Phân tích lỗi đọc dự đoán đã lưu, không nạp lại mô hình |
| Kết luận Q2 bị khái quát quá mức | Nêu rõ high-level là hàm của low-level; dùng SUSY để lặp lại nếu kịp |
| Số seed ít (3 ở n lớn) | Gắn nhãn thăm dò; báo riêng CI theo seed và CI theo dòng test |

## 15. Nhật ký quyết định

| Ngày | Quyết định |
|---|---|
| 21/10 | Chọn HIGGS bản UCI đầy đủ (không dùng bản con trên OpenML) |
| 21/10 | Bộ nhớ: phương án A, cho phép phương án C (Colab) cho n ≥ 3M |
| 21/10 | DL chính: MLP + ResNet-MLP; FT-Transformer là tùy chọn (n ≤ 300k) |
| 21/10 | Môi trường: `.venv` trong dự án + git |
| 21/10 | Báo cáo Word (.docx), slide PowerPoint (.pptx) |
| 21/10 | Nhóm tự chép 4 bài giảng vào `docs/lectures/` |
| 21/10 | Mỗi run một tiến trình; tách import `torch` / `lightgbm` (do xung đột libomp phát hiện ở GĐ0) |
| 21/10 | Review vòng 1: đánh số lại thực nghiệm. Tách residual thành E6, tiền xử lý thành E7; LOO đặc trưng chuyển thành E8, probe thành E9, phân tích lỗi thành E10. E5 chỉ còn MLP; RF ≤ 1M trong mọi thực nghiệm; E1 bỏ RF ở 3M; dự đoán lưu dạng float32; thêm protocol chọn mô hình theo val, truy vết git, tất định, benchmark, thống kê, metric, probe, kiểm tra dữ liệu; đổi tên PDF đề sang ASCII |
| 21/10 | Review vòng 2: quy tắc sạch/bẩn chỉ xét `provenance.code_paths` (output của run không chặn run tiếp theo); E6 chuyển thành ablation residual thực sự trên ResNet-MLP (bật/tắt skip connection), so sánh MLP với ResNet-MLP chỉ còn ở E3 như so sánh kiến trúc |
| 21/10 | GĐ1: (a) nhận `HIGGS.csv` đã giải nén khi kích thước + SHA256 đối chiếu khớp, vì tải trực tiếp từ UCI bị server ngắt sau khoảng 75–80 phút, nên file được tải qua Colab → Google Drive và trình duyệt tự giải nén; (b) thay chỉ số `inexact_float32_cast` (đếm cả sai số ≤ 1 ulp float64 của parser) bằng `float32_cast_max_ulp`; (c) EDA chỉ trên train_pool; (d) notebook chạy bằng kernel `btl7` của `.venv` qua `python -m nbconvert` |
| 21/10 | Re-review GĐ1: mọi trường quyết định lựa chọn ghi rõ clean_val; khóa schema `metrics.json` (bắt buộc clean_val, clean_test, test_original); khóa schema 28 cột bằng `CANONICAL_FEATURES` + digest |
| 21/10 | Review GĐ1: **phương án C được duyệt có điều kiện** và áp dụng (mục 4.1: clean_val so với train_pool; clean_test so với train_pool + val; mặt nạ cố định trước E2; báo cả clean_test và test gốc). Danh tính nguồn thành cổng HARD; audit lưu đủ số liệu dòng trùng; EDA tách QA toàn tập / EDA train-only; mô tả hash sửa cho đúng implementation |
| 21/10 | Review vòng 2 (3 Medium): phân tích slope H2/H3/n\* dùng seed {0, 1, 2} với bootstrap theo trajectory seed; H3 đòi slope_MLP < 0 và hiệu slope < 0; H1 dùng t-test một phía + Holm step-down; H5 thu hẹp thành phát biểu tương đối (Hướng B), báo kèm các contrast có hướng; thêm test so `run_matrix.csv` với ma trận sinh lại |
| 22/10 | GĐ2: (a) `logreg` không truyền `penalty` (deprecated từ scikit-learn 1.8; L2 là mặc định, ghi ở `penalty_note`); (b) run tuning E2 chỉ có clean_val + val_original (`metrics_schema.tuning_exception`), `preds.npz` chỉ có `preds_val`; (c) đính chính quy tắc OpenMP (mục 14): không thứ tự import nào an toàn, test LightGBM chạy trong subprocess, conftest chặn phiên pytest nạp cả hai; (d) kiểm thử tái lập DL trên dữ liệu thật giới hạn 20 epoch cho nhanh (đây là kiểm thử tái lập, không phải đánh giá hiệu năng; số epoch được ghi trong file kết quả); (e) runner kiểm tra `host_policy` của ma trận (E1 và n < 3M chỉ chạy trên M2) |
| 22/10 | Review GĐ2 (R6): cổng E2 chuyển từ `assert` sang `RuntimeError`; warm-up E1 resolve với n = 10k; override fail-closed theo `experiment_overrides`; `metrics.json` ghi `early_stopping_metric = "disabled"` + `checkpoint_rule` khi không có early stopping; `repro_test.max_epochs = 20` |
| 23/10 | Re-review GĐ2 (R7-L1: test runner độc lập host và `data/processed`) đóng; snapshot GĐ2 `c3b2bf1`; E1 chạy trên snapshot sạch (11/11 ok) |
| 26/10 | Điểm quyết định sau E1 (mục 11): giữ n_max 10M, không cắt giảm, **giữ nguyên giới hạn epoch/vòng (lựa chọn (a))**; Q1 được trình bày dưới ngân sách huấn luyện cố định, báo kèm số run bị giới hạn ràng buộc |
| 26/10 | E2 chạy toàn bộ trên Colab (người dùng chọn phương án 2): thêm hỗ trợ CUDA (trước đó `local_device_preference = [mps, cpu]`, nên trên Colab DL sẽ rơi về CPU; phương án C cho n ≥ 3M cũng cần sửa này), `host_policy` của E2 = local_or_colab, ràng buộc một host cho mỗi (mô hình, anchor), notebook Colab, `--sync-dir`, `merge_results.py`, `verify_processed.py` |
| 26/10 | Review R8: E2 `colab_only`; host từ dấu hiệu runtime; DL bắt buộc đúng thiết bị; runtime fingerprint + một runtime mỗi nhóm tuning; notebook dừng khi lỗi, cổng hoàn tất `check_complete.py`; `complete.json` + validator + merge fail-closed dùng chung cho `--sync-dir`/merge; `repro_check` xét cả GPU; `CUBLAS_WORKSPACE_CONFIG` phải đúng `:4096:8`; cache dữ liệu có provenance. Colab là Python 3.13 → venv Python 3.12 + đúng `requirements.txt` (torch 2.14.1 CUDA) |
| 26/10 | Re-review R9: ghi run qua `.inprogress` + rename; phục hồi dòng manifest khi run đã hoàn tất; E1 legacy ghim theo snapshot `c3b2bf1` (`configs/legacy/E1.json`); validator kiểm host/thiết bị/fingerprint chéo, manifest `ok` phải khớp host/git; cổng tái lập: CPU + CUDA (kể cả checkpoint) là cổng, MPS chỉ báo cáo; fingerprint CUDA có driver NVIDIA; `.gitattributes` cho CSV CRLF |
| 27/10 | Re-review R10: nghiệm thu run chính thức theo commit (`expected_git_head`, `--expected-commit`), nhóm tuning cùng (fingerprint, commit); schema fingerprint có phiên bản; hai lớp lưu trữ (metadata Git / artifact store ngoài Git), test E1 integration chỉ chạy khi đủ payload + test grandfather tổng hợp; sửa mô tả resume/repro |
| 27/10 | Re-review R11: `merge_runs` tự từ chối run chính thức khi thiếu `expected_git_head`; `package_versions` phải đúng tập gói producer; sửa crash sắp xếp khóa nhóm tuning trộn commit/None; ghi đúng trạng thái sao lưu E1 (chưa xác nhận upload) |
| 07/11 | Cắt giảm phạm vi (mục 11): E3/E4 bỏ 10M, E5 thu gọn theo bước 5, E7 bỏ 1M, E8 về 100k, bỏ phần tùy chọn; H2/H3/H5 cập nhật tập n tương ứng (`config.json` → `statistics`); spec 0.9 |
| 07/11 | Ngân sách tuning thiếu cho 2 nhóm MLP n = 1M (mục 5, `tuning.budget_exceptions`); `scripts/aggregate_tuning.py`; `check_complete.py --config-commit` để nghiệm thu E2 theo config tại `94574c9` |
| 07/11 | Cắt giảm S1 (mục 11): E3 seed 3–4 chỉ ở n ≤ 10k; E4 seed 0–2; E5, E6 về n = 100k. `check_complete.py`: `config_hash` lệch chỉ do số thực ≤ 1e-12 tương đối (libm Linux/macOS khi lấy mẫu loguniform) được chấp nhận và báo riêng |
| 07/11 | Review GD3-E2: dung sai float chỉ cho `hp.<loguniform>`, hữu hạn, JSON strict; resolve theo snapshot bằng git worktree, `--config-commit` = `--expected-commit`; miễn trừ gắn commit và runner mặc định bỏ qua; gộp tuning ghi-hết-hoặc-không gồm CSV; ước tính thời gian tái hiện bằng `scripts/bench_epoch.py` + `scripts/estimate_runtime.py` |
| 09/11 | Tiến trình E5 bị kill ~01:10 (phiên editor đóng), chạy lại E5–E6 trong session riêng; E3–E8 390/390 nghiệm thu. E9 sửa `informative_columns` (lệch protocol, mục 6.3; bản gốc ở `results/probe/as_specified/`). E10 bằng script thay notebook. Bỏ slide (người dùng quyết định); giữ 30 câu hỏi vấn đáp. Code GĐ4–GĐ5 commit trước review do hạn nộp |

## 16. Cấu trúc thư mục

`✓` = đã có; `·` = sẽ tạo ở giai đoạn ghi trong ngoặc.

```
BTL_Chu_de_7_MASTER/
├── Chu_de_BTL.pdf                     ✓ đề bài
├── PROJECT_SPEC.md, README.md         ✓
├── config.json                        ✓ cấu hình toàn cục + các protocol
├── requirements.txt, pyproject.toml   ✓ thư viện ghim; gói btl7
├── Makefile, .gitignore               ✓
├── configs/
│   ├── models/*.json                  ✓ 6 mô hình (cấu hình + search space)
│   ├── experiments/*.json             ✓ E0–E9
│   └── run_matrix.csv                 ✓ sinh tự động (make matrix)
├── btl7/
│   ├── __init__.py, config.py, repro.py, analysis.py, data.py ✓
│   └── preprocessing.py, models_ml.py, models_dl.py, trainer.py,
│       metrics.py, runner.py, tuning.py,
│       plotting.py, probe.py, error_analysis.py           · (GĐ1–GĐ5)
├── scripts/
│   ├── env_check.py, build_run_matrix.py, download_data.py, prepare_data.py, check_leakage.py ✓
│   └── run_experiment.py,
│       tune.py, aggregate.py, make_figures.py, make_report_tables.py,
│       run_error_analysis.py                              · (GĐ1–GĐ6)
├── tests/test_configs.py, test_repro.py, test_analysis.py, test_data.py ✓ (thêm test dữ liệu, leakage, mô hình ở GĐ1–GĐ2)
├── data/ DATA_CARD.md ✓; raw/, processed/ (sinh ra, không commit)
├── notebooks/ 01_eda.ipynb ✓, colab_e2.ipynb ✓ (02_results, 03_error_analysis thay bằng scripts/analyze_results.py, make_figures.py, freeze_e10.py, run_error_analysis.py, run_probe.py ✓)
├── results/ data_audit/, figures/eda_*, tables/eda_* ✓; runs, tuning, frozen, env, manifest.csv · (GĐ2–GĐ5)
├── docs/
│   ├── EXPERIMENT_LOG.md                 ✓
│   ├── lectures/                                          · (nhóm chép)
│   └── QA_VAN_DAP.md (30 câu hỏi vấn đáp; RESULTS_SUMMARY thay bằng báo cáo)
├── report/ build_report.js ✓ → BaoCao_ChuDe7.docx (sinh từ results/; `node report/build_report.js`)
└── (slides: bỏ theo quyết định 09/11)
```
