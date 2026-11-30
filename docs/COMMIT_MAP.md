# Đối chiếu mã commit

Lịch sử Git của repo đã được viết lại ba lần (29–30/11/2026): chỉnh nội dung message commit, gỡ một số tài liệu nội bộ, và chỉnh câu chữ trong chú thích, tài liệu của các commit cũ. Vì vậy mã của các commit từ đầu dự án đã thay đổi so với mã được ghi lúc chạy thực nghiệm.

**Những gì giữ nguyên.** Với cả 28 cặp ở Bảng 1, `configs/`, `config.json`, `requirements.txt`, `pyproject.toml`, `Makefile`, `results/` và `report/` có cùng mã băm Git; tác giả và thời điểm commit cũng giữ nguyên. Các file khác nhau chỉ là tài liệu Markdown, chú thích và docstring: mọi file Python có cây cú pháp (AST, bỏ qua docstring) trùng khít với commit gốc, các ô code của notebook trùng khít khi bỏ chú thích. Logic mã nguồn vì vậy không đổi. Một số commit chỉ chứa tài liệu nội bộ đã được bỏ khỏi lịch sử và không có trong bảng.

**Mã nào được ghi ở đâu.** Các mã commit ghi trong kết quả (`git_head` trong `results/runs/**`, `results/analysis/hypotheses.json`, `results/frozen/e10_selection.json`, `results/error_analysis/summary.json`), trong `config.json`, nhật ký và các message commit là **mã gốc** (Bảng 1). Ví dụ: E3–E8 chạy ở `82bd1ab` (gốc), tương ứng `ddc9328` (hiện tại). Minh chứng kiểm tra tái lập ngày 30/11 trong `results/env/` ghi **mã trung gian** (dùng từ 29/11 đến 30/11), đối chiếu ở Bảng 2.

## Bảng 1. Mã gốc → mã hiện tại

| Mã gốc | Mã hiện tại | Nội dung commit |
|---|---|---|
| `327bd69e225aef70220b4f87498648d22c538c9b` | `ef909ec3fa6a57a0649e0c26159716233fd2415d` | GĐ0: đặc tả, môi trường và sửa theo review vòng 1 |
| `70e712e22853771525c031f39f2fbcb36dd27a6c` | `977c91746476eea030b897ad6ab3c1e6346471ef` | GĐ0: sửa 2 High + 3 Medium của review vòng 2 |
| `9e49c433c1a6ec00b22e447d99e739245453bd41` | `2651b4b7234598801c5b26defa0201a20e3c3f45` | GĐ0: sửa R3-L1, đồng bộ spec_version với PROJECT_SPEC |
| `9763aabab1044fb3fc0375436f79f5bb08bd2319` | `e3f74479280474c001c7dbb874910b91f4da3a06` | GĐ1: dữ liệu HIGGS, audit, tập đánh giá sạch, EDA |
| `c3b2bf1089149c2fb0d2e03a7f2fc6001e6d3a9b` | `eda7e6574d48b2fed56d69fc616fcf65e94ca6c7` | GĐ2: code lõi, runner, test, E0 smoke, kiểm thử tái lập |
| `94574c9f9a36363ae0cdf72350648b300f771800` | `d90b55d677d92d85c4d550f2fe789e2a9aa2a161` | GĐ3 (chuẩn bị): E1 pilot, E2 chạy trên Colab, artifact fail-closed |
| `82bd1abde8fd5abfa8eb40b2bc5fd795ca388b4b` | `ddc9328aa316508490a720c4b43e5bbad30f9f59` | GĐ3: nghiệm thu E2, gộp tuning, cắt giảm phạm vi (S0 + S1) |
| `6b9e65e7c6678ad3170ea663c04582eb6d21aaf6` | `9984dd5df1f3e4e993a0a2b8ed1b7f1fdd5a454b` | GĐ3: sửa re-review R13 (phạm vi miễn trừ của runner, README, provenance benchmark) |
| `3acd02e1d2a95035cf17f1e4eda675e722ecaecb` | `d1a679a18b0cd5bdb12d8d08b27da0e42343d40b` | GĐ4: gộp và nghiệm thu E3, E4, E7, E8 (321 run @ 82bd1ab) |
| `833b9d83aa94e96d261c848f0f60f0b47a0003fb` | `ab8e736da040fee8a02ecf6e194c9be9ac5e8d30` | GĐ4: gộp và nghiệm thu E5, E6 (69 run @ 82bd1ab) |
| `603211d0b25b7585a4125a8c775f667fe8da96c7` | `3974b8d17de0fb37dc69732c1a3b63cbba2e858d` | GĐ4-GĐ5: code phân tích H1-H5, E9 probe, E10, hình, khung báo cáo |
| `e679639c912669a71f411d036452defe926af70a` | `65c0b5c056105744c54d44e9e6cb62ed078f2f20` | GĐ5: E9 bỏ cột biểu diễn gần chết trước ridge; lưu kết quả theo protocol gốc |
| `d853cb17c4b48b3fccfad389d3c19fc997b4d592` | `9fd8449c51510c86fdda359409e08b7af8fecf3f` | GĐ5: E9 linear probe (H4 xác nhận thăm dò; encoder E4 @ 82bd1ab) |
| `72c132c204276ba82584a73fdbd87301e5a27b9d` | `b98487ff8ff1451b92794d17f5ca603efe49a389` | GĐ4: bảng, hình và quyết định H1-H5 chính thức (E3-E8 @ 82bd1ab, E9) |
| `26790193ea67fa582bd695343d56f7dbdd1f6395` | `c4c1e68599b862b6ae8c3ddc764b1707d18e4b08` | GĐ5: đóng băng lựa chọn E10 (chỉ clean_val): LightGBM vs ResNet-MLP, n = 3M, seed 0 |
| `d0aa972b84ec07b769cba02b143f4dbd946d3af4` | `f04113182f96e07e970f4d80f25ac23a1cd130b7` | GĐ5: E10 phân tích lỗi trên dự đoán đã đóng băng |
| `339fdbe406ade36b0ed21ccd75326af96400b3cc` | `edde98948b15cd2d85acfde0e4058e31d1026fd8` | Báo cáo: mục kết quả Q1, Q2, ablation, phân tích lỗi, thảo luận, kết luận (số liệu từ results/) |
| `131bac014ec82acf34afc9bcaa3102fa567a1102` | `03cddbfb1d9990aaa4d36aba4afbe9b79f8a25e5` | GĐ7: spec ghi bỏ slide, E10 bằng script, nhật ký 09/11 |
| `a5275f0e52989fd2ad99d30cef46220e1e29b372` | `023af58b494f0b33221835cfcc39e9595135f559` | GĐ5: sửa review R12 (H4 theo protocol khóa, E9 tuần tự, contrast H5, cổng code sạch) |
| `42b486ec4932163e13d8828c5876511e50817aee` | `368e48b530589f857f76d148ad01a10070b52774` | GĐ5: E9 sinh lại bằng a5275f0 — protocol khóa (H4 không xác nhận) + độ nhạy hậu nghiệm min_active 0,001 |
| `48bf8ebaa41ce43b88ada926a60a689cbe560914` | `3ec9bd39de708f0bc2d0fc850fa63959080e53d9` | GĐ4: phân tích chính thức chạy lại bằng a5275f0 (H4 theo protocol khóa: không xác nhận; e7_contrasts) |
| `8bed79722b339f18fde39b40a863e025611ef9a5` | `a15f11ff731c0d3c9d4ffdcffa7746b18d14c1f8` | GĐ5: gỡ manifest E10 cũ để đóng băng lại với commit code phân tích (R12-M4) |
| `3f433f1b832c47c03d85cb61520f9a407c6a982b` | `e40685f5b17277945abcd372eb1e8c3c2723e156` | GĐ5: đóng băng lại E10 (lựa chọn trùng bản cũ; thêm analysis_code, code sạch) |
| `fbff0c119635feee4d76d53b1920a478defcdc15` | `0c18c6472898f93ecef3308b6f9567f11bf4cc20` | GĐ5: E10 chạy lại ở 3f433f1 (kết quả trùng; summary ghi analysis_code); lưu review R12 |
| `7aa6e69f498b79195ffe2b245dc779b505d430aa` | `a54c23b1008803e256f97e50a5a59193806c565c` | Báo cáo: sửa diễn giải theo review R12/R14 (H4 không xác nhận theo protocol khóa, contrast H5, tỉ lệ chi phí theo mô hình, E10/residual thận trọng) |
| `2a17396bef3403fef14eb73964885b95f9e524b5` | `4216b55f155aa7e1d0a5565dfd81acfc39f873a1` | Báo cáo: trang bìa thay bằng ảnh bìa của nhóm (bìa.pdf, section riêng, lề 1 cm) |
| `b9e94aab832078b0e8aa27aabc3bc3578914fe55` | `7c4ebfbcb1b1a664da28f1e4d3a6684d8931c2bd` | Báo cáo nộp: bản Word đã cập nhật mục lục và PDF xuất từ Word (23 trang A4) |
| `3ec8d6c05f83ec0acc6c7d3c1e662b824d22e52d` | `cf43e435faae5878968d5e9ee174bde988cfc781` | Nhật ký: sao lưu artifact lớn E2-E8 (1.413 file, 4 zip, đã kiểm SHA256) |

## Bảng 2. Mã trung gian (29–30/11/2026) → mã hiện tại

| Mã trung gian | Mã hiện tại | Nội dung commit |
|---|---|---|
| `ce3572e1eeb0d1bc54714bbab840a3938b663b08` | `ef909ec3fa6a57a0649e0c26159716233fd2415d` | GĐ0: đặc tả, môi trường và sửa theo review vòng 1 |
| `8959e8b5e31b5493a965572cdc113ff9b1ea340d` | `977c91746476eea030b897ad6ab3c1e6346471ef` | GĐ0: sửa 2 High + 3 Medium của review vòng 2 |
| `e91bff7cb92987f43b58339511dd718593779830` | `2651b4b7234598801c5b26defa0201a20e3c3f45` | GĐ0: sửa R3-L1, đồng bộ spec_version với PROJECT_SPEC |
| `8e1069b1f3c325757000a67a80548377e8f1ed4c` | `e3f74479280474c001c7dbb874910b91f4da3a06` | GĐ1: dữ liệu HIGGS, audit, tập đánh giá sạch, EDA |
| `562a02877efbfbd74e92838bc5e0909a17269ad4` | `eda7e6574d48b2fed56d69fc616fcf65e94ca6c7` | GĐ2: code lõi, runner, test, E0 smoke, kiểm thử tái lập |
| `002b3e8371b7d1200b5adade02ecab52e96687fb` | `d90b55d677d92d85c4d550f2fe789e2a9aa2a161` | GĐ3 (chuẩn bị): E1 pilot, E2 chạy trên Colab, artifact fail-closed |
| `6afb09c836bb43ead58e4314fe1143dc21e6b316` | `ddc9328aa316508490a720c4b43e5bbad30f9f59` | GĐ3: nghiệm thu E2, gộp tuning, cắt giảm phạm vi (S0 + S1) |
| `42d332f706c7e55932367576070b57e00a14a6c5` | `9984dd5df1f3e4e993a0a2b8ed1b7f1fdd5a454b` | GĐ3: sửa re-review R13 (phạm vi miễn trừ của runner, README, provenance benchmark) |
| `c4d7e012d1fea0d8555ecd9297472eb435514f5c` | `d1a679a18b0cd5bdb12d8d08b27da0e42343d40b` | GĐ4: gộp và nghiệm thu E3, E4, E7, E8 (321 run @ 82bd1ab) |
| `d9371685a00eb16cd2857db78e0c327ce6501a31` | `ab8e736da040fee8a02ecf6e194c9be9ac5e8d30` | GĐ4: gộp và nghiệm thu E5, E6 (69 run @ 82bd1ab) |
| `93d289b7a752d8c5b62a2e7b5d4478516781172c` | `3974b8d17de0fb37dc69732c1a3b63cbba2e858d` | GĐ4-GĐ5: code phân tích H1-H5, E9 probe, E10, hình, khung báo cáo |
| `636f5e7750e3187c83e3eba71db8ca6cb6d70f51` | `65c0b5c056105744c54d44e9e6cb62ed078f2f20` | GĐ5: E9 bỏ cột biểu diễn gần chết trước ridge; lưu kết quả theo protocol gốc |
| `5bcb8d4dde48444ca1c6ad6e25fde81b13bcb04c` | `9fd8449c51510c86fdda359409e08b7af8fecf3f` | GĐ5: E9 linear probe (H4 xác nhận thăm dò; encoder E4 @ 82bd1ab) |
| `7d5d8d89fd8d821ef09e188c0b5520679216c59e` | `b98487ff8ff1451b92794d17f5ca603efe49a389` | GĐ4: bảng, hình và quyết định H1-H5 chính thức (E3-E8 @ 82bd1ab, E9) |
| `5c70ac07585c2b8d3c46d88998abbce0b6ee175b` | `c4c1e68599b862b6ae8c3ddc764b1707d18e4b08` | GĐ5: đóng băng lựa chọn E10 (chỉ clean_val): LightGBM vs ResNet-MLP, n = 3M, seed 0 |
| `1d19f225edfd15f36ed65d92bb8be047433ec73d` | `f04113182f96e07e970f4d80f25ac23a1cd130b7` | GĐ5: E10 phân tích lỗi trên dự đoán đã đóng băng |
| `0a171bd89cf143005bd975f514825220e2a6cfde` | `edde98948b15cd2d85acfde0e4058e31d1026fd8` | Báo cáo: mục kết quả Q1, Q2, ablation, phân tích lỗi, thảo luận, kết luận (số liệu từ results/) |
| `406e94d8eed84d0346a6b811db74a5940425fee5` | `03cddbfb1d9990aaa4d36aba4afbe9b79f8a25e5` | GĐ7: spec ghi bỏ slide, E10 bằng script, nhật ký 09/11 |
| `c38cf7eadca5d4a37293392dca3e1c5688f43237` | `023af58b494f0b33221835cfcc39e9595135f559` | GĐ5: sửa review R12 (H4 theo protocol khóa, E9 tuần tự, contrast H5, cổng code sạch) |
| `c01640f0e6fc841ee3b07e1e4f6ed56797e09462` | `368e48b530589f857f76d148ad01a10070b52774` | GĐ5: E9 sinh lại bằng a5275f0 — protocol khóa (H4 không xác nhận) + độ nhạy hậu nghiệm min_active 0,001 |
| `2a7d9b238263b920b7f3bc4d085edd80ad52e60a` | `3ec9bd39de708f0bc2d0fc850fa63959080e53d9` | GĐ4: phân tích chính thức chạy lại bằng a5275f0 (H4 theo protocol khóa: không xác nhận; e7_contrasts) |
| `3654244163e359d78e1bde75a149c68428cf7308` | `a15f11ff731c0d3c9d4ffdcffa7746b18d14c1f8` | GĐ5: gỡ manifest E10 cũ để đóng băng lại với commit code phân tích (R12-M4) |
| `b634efb44049d6a120f6d771fa863194dfad1272` | `e40685f5b17277945abcd372eb1e8c3c2723e156` | GĐ5: đóng băng lại E10 (lựa chọn trùng bản cũ; thêm analysis_code, code sạch) |
| `0547da8c6aac1d3b4cf3d6e0ced43abbab3197ed` | `0c18c6472898f93ecef3308b6f9567f11bf4cc20` | GĐ5: E10 chạy lại ở 3f433f1 (kết quả trùng; summary ghi analysis_code); lưu review R12 |
| `afb70d32ab37bcef7f53e30c5ce60a7b1b5206b1` | `a54c23b1008803e256f97e50a5a59193806c565c` | Báo cáo: sửa diễn giải theo review R12/R14 (H4 không xác nhận theo protocol khóa, contrast H5, tỉ lệ chi phí theo mô hình, E10/residual thận trọng) |
| `adc1e305c560e6685c4e1855291c5a7eafed82ac` | `4216b55f155aa7e1d0a5565dfd81acfc39f873a1` | Báo cáo: trang bìa thay bằng ảnh bìa của nhóm (bìa.pdf, section riêng, lề 1 cm) |
| `d7953ae9cd1624e56c329ccd46f347a45d0a8cd3` | `7c4ebfbcb1b1a664da28f1e4d3a6684d8931c2bd` | Báo cáo nộp: bản Word đã cập nhật mục lục và PDF xuất từ Word (23 trang A4) |
| `a89c9361a17e18577221a67608b57fe335947098` | `cf43e435faae5878968d5e9ee174bde988cfc781` | Nhật ký: sao lưu artifact lớn E2-E8 (1.413 file, 4 zip, đã kiểm SHA256) |
| `03750642b8f9d1dadebd1e67aa3b5069071c13b4` | `ba350dda761a1042408658df350fdba8895ac295` | Tài liệu: bảng đối chiếu mã commit sau khi viết lại lịch sử |
| `af9a9696fd2fe95f40fefbac8d09071fd3754abe` | `4b65e12d25d6ec1959da7a8ac6281da6ac9c3843` | Báo cáo: thêm mục phân công công việc, link GitHub và mã commit mới ở Phụ lục A; sửa tiêu đề Hình 4, dấu trừ, làm tròn Bảng 10, câu SGD; thu nhỏ hình để bỏ khoảng trắng (22 trang) |
| `f8dbc80b10bb3b30f77c4460e627f2ba9cbded9d` | `fbd78ab617d5c8fb1407c64c65686022f10c8086` | Báo cáo: phân công công việc chi tiết (trưởng nhóm bao quát toàn bộ; giao việc kiểm tra tái lập, đối chiếu số liệu, đọc soát cho các thành viên) |
| `b4692179b6f783664139a21e0855e9110683698b` | `99df2393ac92817bbeb99712bdea048ac97d3af5` | Báo cáo: viết rõ phân công: kiểm tra tái lập, kiểm định số liệu, biên tập báo cáo |
| `d7691d085487084dc5100fb7dc3229878dd2fd37` | `7dd5e11adcc78eb47337cc45e0e798050f6a5226` | README: cập nhật trạng thái (đã hoàn thành E2–E10 và báo cáo), kết quả chính, lệnh phân tích và dựng báo cáo, phạm vi tái lập, cấu trúc thư mục |
| `f54a71900e7b6d444dfa813cce8bb8ed3a1a557b` | `8f11d8c65d0ec50c14317dd59b30da787b22e8e0` | Tài liệu: cập nhật bảng đối chiếu mã commit sau khi viết lại lịch sử; chỉnh mục slide trong PROJECT_SPEC |
| `bf8f3f2ff4e851194c583e0915609124df95caee` | `746853c06d6aa8a0411d792c62cbd1d78af9fceb` | Báo cáo: thêm mục 2 Cơ sở lý thuyết, phân tích hiệu chuẩn E10 (Hình 7) và Phụ lục C kiểm tra tái lập |
| `c262ff791f550bbb3697da4b6fd723f3702eebb3` | `79f5d95fdaa4b1db268db4a591d857e61f28244a` | Test: đọc snapshot E2 bằng mã commit hiện tại khi bản clone không có mã cũ (tra docs/COMMIT_MAP.md) |
| `03da4216062e516ff9af815902db7576f20c2cb6` | `2ae4a1051138105fea9c723a77b000af57cd8048` | Báo cáo: Phụ lục C ghi kết quả bộ kiểm thử trên bản clone mới sau khi sửa test (201 đạt, 4 bỏ qua, 0 thất bại); README, nhật ký |
