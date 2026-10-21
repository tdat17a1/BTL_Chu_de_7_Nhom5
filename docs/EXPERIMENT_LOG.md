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
