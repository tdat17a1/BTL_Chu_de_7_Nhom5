# Đối chiếu mã commit

Ngày 29/11/2026, lịch sử Git của repo được viết lại để chỉnh nội dung message commit và gỡ một số tài liệu review nội bộ khỏi lịch sử. Vì vậy mã của mọi commit đã thay đổi.

Mã nguồn, cấu hình, kết quả và báo cáo ở từng commit **giữ nguyên**: với cả 31 cặp commit, cây thư mục `btl7/`, `scripts/`, `configs/`, `tests/`, `notebooks/`, `config.json`, `requirements.txt`, `pyproject.toml`, `Makefile`, `results/`, `report/`, `README.md` và `PROJECT_SPEC.md` có cùng mã băm Git; tác giả và thời điểm commit cũng giữ nguyên.

Các mã commit ghi trong kết quả (`git_head` trong `results/runs/**`, `results/analysis/hypotheses.json`, `results/frozen/e10_selection.json`), trong `config.json`, nhật ký và báo cáo là **mã cũ**. Mã mới tương ứng nằm trong bảng dưới. Ví dụ: E3–E8 chạy ở `82bd1ab` (cũ), tương ứng `6afb09c` (mới), cùng mã nguồn.

| Mã cũ | Mã mới | Nội dung commit |
|---|---|---|
| `327bd69e225aef70220b4f87498648d22c538c9b` | `ce3572e1eeb0d1bc54714bbab840a3938b663b08` | GĐ0: đặc tả, môi trường và sửa theo review vòng 1 |
| `70e712e22853771525c031f39f2fbcb36dd27a6c` | `8959e8b5e31b5493a965572cdc113ff9b1ea340d` | GĐ0: sửa 2 High + 3 Medium của review vòng 2 |
| `9e49c433c1a6ec00b22e447d99e739245453bd41` | `e91bff7cb92987f43b58339511dd718593779830` | GĐ0: sửa R3-L1, đồng bộ spec_version với PROJECT_SPEC |
| `9763aabab1044fb3fc0375436f79f5bb08bd2319` | `8e1069b1f3c325757000a67a80548377e8f1ed4c` | GĐ1: dữ liệu HIGGS, audit, tập đánh giá sạch, EDA |
| `c3b2bf1089149c2fb0d2e03a7f2fc6001e6d3a9b` | `562a02877efbfbd74e92838bc5e0909a17269ad4` | GĐ2: code lõi, runner, test, E0 smoke, kiểm thử tái lập |
| `94574c9f9a36363ae0cdf72350648b300f771800` | `002b3e8371b7d1200b5adade02ecab52e96687fb` | GĐ3 (chuẩn bị): E1 pilot, E2 chạy trên Colab, artifact fail-closed |
| `82bd1abde8fd5abfa8eb40b2bc5fd795ca388b4b` | `6afb09c836bb43ead58e4314fe1143dc21e6b316` | GĐ3: nghiệm thu E2, gộp tuning, cắt giảm phạm vi (S0 + S1) |
| `6b9e65e7c6678ad3170ea663c04582eb6d21aaf6` | `42d332f706c7e55932367576070b57e00a14a6c5` | GĐ3: sửa re-review R13 (phạm vi miễn trừ của runner, README, provenance benchmark) |
| `3acd02e1d2a95035cf17f1e4eda675e722ecaecb` | `c4d7e012d1fea0d8555ecd9297472eb435514f5c` | GĐ4: gộp và nghiệm thu E3, E4, E7, E8 (321 run @ 82bd1ab) |
| `833b9d83aa94e96d261c848f0f60f0b47a0003fb` | `d9371685a00eb16cd2857db78e0c327ce6501a31` | GĐ4: gộp và nghiệm thu E5, E6 (69 run @ 82bd1ab) |
| `603211d0b25b7585a4125a8c775f667fe8da96c7` | `93d289b7a752d8c5b62a2e7b5d4478516781172c` | GĐ4-GĐ5: code phân tích H1-H5, E9 probe, E10, hình, khung báo cáo |
| `e679639c912669a71f411d036452defe926af70a` | `636f5e7750e3187c83e3eba71db8ca6cb6d70f51` | GĐ5: E9 bỏ cột biểu diễn gần chết trước ridge; lưu kết quả theo protocol gốc |
| `d853cb17c4b48b3fccfad389d3c19fc997b4d592` | `5bcb8d4dde48444ca1c6ad6e25fde81b13bcb04c` | GĐ5: E9 linear probe (H4 xác nhận thăm dò; encoder E4 @ 82bd1ab) |
| `72c132c204276ba82584a73fdbd87301e5a27b9d` | `7d5d8d89fd8d821ef09e188c0b5520679216c59e` | GĐ4: bảng, hình và quyết định H1-H5 chính thức (E3-E8 @ 82bd1ab, E9) |
| `26790193ea67fa582bd695343d56f7dbdd1f6395` | `5c70ac07585c2b8d3c46d88998abbce0b6ee175b` | GĐ5: đóng băng lựa chọn E10 (chỉ clean_val): LightGBM vs ResNet-MLP, n = 3M, seed 0 |
| `d0aa972b84ec07b769cba02b143f4dbd946d3af4` | `1d19f225edfd15f36ed65d92bb8be047433ec73d` | GĐ5: E10 phân tích lỗi trên dự đoán đã đóng băng |
| `339fdbe406ade36b0ed21ccd75326af96400b3cc` | `0a171bd89cf143005bd975f514825220e2a6cfde` | Báo cáo: mục kết quả Q1, Q2, ablation, phân tích lỗi, thảo luận, kết luận (số liệu từ results/) |
| `131bac014ec82acf34afc9bcaa3102fa567a1102` | `b7335b3ddc2a000cead796756997bbf4f9be3a5a` | GĐ7: 33 câu hỏi vấn đáp; spec ghi bỏ slide, E10 bằng script, nhật ký 09/11 |
| `a5275f0e52989fd2ad99d30cef46220e1e29b372` | `f105900b801814637bbbc2aa6b295ee946bdf534` | GĐ5: sửa review R12 (H4 theo protocol khóa, E9 tuần tự, contrast H5, cổng code sạch) |
| `42b486ec4932163e13d8828c5876511e50817aee` | `73cabd97d582fba39544aab2bfef7dbab214ffc8` | GĐ5: E9 sinh lại bằng a5275f0 — protocol khóa (H4 không xác nhận) + độ nhạy hậu nghiệm min_active 0,001 |
| `48bf8ebaa41ce43b88ada926a60a689cbe560914` | `8d483133a60535be36a812e1fb3cf201d59a976b` | GĐ4: phân tích chính thức chạy lại bằng a5275f0 (H4 theo protocol khóa: không xác nhận; e7_contrasts) |
| `8bed79722b339f18fde39b40a863e025611ef9a5` | `9a90c494328383f9aebb4ce341c16c3e9d2d7252` | GĐ5: gỡ manifest E10 cũ để đóng băng lại với commit code phân tích (R12-M4) |
| `3f433f1b832c47c03d85cb61520f9a407c6a982b` | `569fed1e5380d3445597f7ff6e3bca87f899d909` | GĐ5: đóng băng lại E10 (lựa chọn trùng bản cũ; thêm analysis_code, code sạch) |
| `fbff0c119635feee4d76d53b1920a478defcdc15` | `30fcfe4a29b0c13063ea373faa098af19db27645` | GĐ5: E10 chạy lại ở 3f433f1 (kết quả trùng; summary ghi analysis_code); lưu review R12 |
| `7aa6e69f498b79195ffe2b245dc779b505d430aa` | `0962c2fbad984eeb7bf38040d1514a16b32c3307` | Báo cáo + QA: sửa diễn giải theo review R12/R14 (H4 không xác nhận theo protocol khóa, contrast H5, tỉ lệ chi phí theo mô hình, E10/residual thận trọng) |
| `2a17396bef3403fef14eb73964885b95f9e524b5` | `59a38f95ec0d351b2b2f0d80be879d40c2a52e7a` | Báo cáo: trang bìa thay bằng ảnh bìa của nhóm (bìa.pdf, section riêng, lề 1 cm) |
| `63441e74f80c2d83fdb577bb30f2deea506455b7` | `c95c093cc0b9a4e5b96d6ed9f6b774fae932d45c` | Review GD4: xác nhận đóng R12/R14, báo cáo đủ tin cậy để nộp |
| `b9e94aab832078b0e8aa27aabc3bc3578914fe55` | `6db6689c6386a04ca4fa1f5c738d3d3856401a22` | Báo cáo nộp: bản Word đã cập nhật mục lục và PDF xuất từ Word (23 trang A4) |
| `3ec8d6c05f83ec0acc6c7d3c1e662b824d22e52d` | `21d079cb3f06c2549a6bd6f1ba569f0bf77988aa` | Nhật ký: sao lưu artifact lớn E2-E8 (1.413 file, 4 zip, đã kiểm SHA256) |
| `e039529093e131811b98db27d79a0c3da7d63f6a` | `88375dc44f5f6f55d7029a78f10e67cf02b471d1` | Hỏi đáp: mở rộng lên 112 câu ôn vấn đáp (dữ liệu, mô hình, thống kê, Q1/Q2, ablation, E10, quy trình) + bảng số liệu cần nhớ |
| `78033940880fa5ac2a3a1002c8f42d4caaab1c67` | `7c44a50b5ec6055e5a8c5b031929bf8651e18342` | Hỏi đáp: bản Word (report/HoiDap_VanDap_ChuDe7.docx) sinh từ docs/QA_VAN_DAP.md bằng report/build_qa.js |
