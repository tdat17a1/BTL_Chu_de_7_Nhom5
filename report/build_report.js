// Dung bao cao Word tu ket qua trong repo: node report/build_report.js -> report/BaoCao_ChuDe7.docx
// Moi bang so doc truc tiep tu file ket qua (results/, configs/); cho nao chua co so lieu -> o danh dau vang
// "[CHO SO LIEU: ...]", KHONG dien so uoc doan. Chay lai sau moi lan co ket qua moi.
"use strict";
const fs = require("fs");
const path = require("path");
const {
  AlignmentType, BorderStyle, Document, Footer, HeadingLevel, ImageRun, LevelFormat, Packer, PageBreak,
  PageNumber, Paragraph, ShadingType, Table, TableCell, TableOfContents, TableRow, TextRun, WidthType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const R = (...p) => path.join(ROOT, ...p);
const exists = (p) => fs.existsSync(p);
const FONT = "Times New Roman";
const CONTENT_W = 9071;                      // A4 11906 DXA - le trai 3 cm (1701) - le phai 2 cm (1134)

// ------------------------------------------------------------------------------------------------ doc du lieu
function parseCSV(text) {
  const rows = [];
  let row = [], cur = "", q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"' && text[i + 1] === '"') { cur += '"'; i++; } else if (c === '"') q = false; else cur += c;
    } else if (c === '"') q = true;
    else if (c === ",") { row.push(cur); cur = ""; }
    else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cur); rows.push(row); row = []; cur = "";
    } else cur += c;
  }
  if (cur !== "" || row.length) { row.push(cur); rows.push(row); }
  const [head, ...body] = rows.filter((r) => r.length > 1 || r[0] !== "");
  return body.map((r) => Object.fromEntries(head.map((h, i) => [h, r[i]])));
}
const csv = (p) => (exists(p) ? parseCSV(fs.readFileSync(p, "utf8")) : null);
const json = (p) => (exists(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null);

const num = (x, d = 4) => (x === null || x === undefined || x === "" ? "—"
  : Number(x).toFixed(d).replace(".", ",").replace(/^-(0,?0*)$/, "$1").replace(/^-/, "−"));   // -0,0000 -> 0,0000;
                                                                 // dau tru that (U+2212), thong nhat voi phan chu
// thoi gian (giay): du chu so de gia tri nho khong bi lam tron ve 0
const secs = (x) => (x === null || x === undefined || x === "" ? "—"
  : num(x, +x < 1 ? 2 : +x < 10 ? 1 : 0));
const int = (x) => Number(x).toLocaleString("de-DE");          // 11.000.000
const fmtN = (n) => (n >= 1e6 ? `${n / 1e6}M` : `${n / 1e3}k`);

// ------------------------------------------------------------------------------------------------ thanh phan
const run = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
function P(parts, o = {}) {
  const children = (Array.isArray(parts) ? parts : [parts]).map((x) => (typeof x === "string" ? run(x) : x));
  return new Paragraph({ children, spacing: { after: 120, line: 312 }, alignment: AlignmentType.JUSTIFIED, ...o });
}
const B = (t) => run(t, { bold: true });
const I = (t) => run(t, { italics: true });
const pending = (what, label = "CHỜ SỐ LIỆU") => run(`[${label}: ${what}]`, { highlight: "yellow", italics: true });
const PENDING = (what) => P([pending(what)]);
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [run(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [run(t)] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [run(t)] });
const bullet = (parts) => P(parts, { numbering: { reference: "bullets", level: 0 }, spacing: { after: 60, line: 300 } });
const caption = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 },
  children: [run(t, { italics: true, size: 22 })] });
const pageBreak = () => new Paragraph({ children: [new PageBreak()] });

function table(header, rows, widths, opt = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (text, w, head, align) => new TableCell({
    width: { size: w, type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E6E1" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ alignment: align, spacing: { after: 0, line: 260 },
      children: (Array.isArray(text) ? text : [text]).map((t) => (typeof t === "string"
        ? run(t, { size: opt.size || 22, bold: head }) : t)) })],
  });
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, widths[i], true, AlignmentType.CENTER)) }),
      ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v, widths[i], false,
        i === 0 || (opt.left || []).includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER)) })),
    ],
  });
}

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figure(file, cap, what) {
  if (!exists(file)) return [PENDING(`${what} (${path.relative(ROOT, file)})`), caption(cap)];
  const { w, h } = pngSize(file);
  // ~13 cm, cao toi da 340 px (~9 cm): hinh nho hon de khong bi day sang trang sau, tranh khoang trang lon
  const width = Math.min(500, Math.round((340 * w) / h));
  return [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
      transformation: { width, height: Math.round((width * h) / w) } })] }), caption(cap)];
}

// ------------------------------------------------------------------------------------------------ du lieu repo
const audit = json(R("results/data_audit/audit_report.json"));
const evalSets = json(R("results/data_audit/eval_sets.json"));
const e1 = csv(R("results/tables/e1_pilot.csv"));
const e2 = csv(R("results/tables/e2_tuning_summary.csv"));
const matrix = csv(R("configs/run_matrix.csv"));
const runtime = json(R("results/tables/runtime_estimate_summary.json"));
const reproDL = json(R("results/env/repro_check_dl.json"));
const reproLGB = json(R("results/env/repro_check_lightgbm.json"));
const reproDLColab = json(R("results/env/repro_check_dl_colab.json"));
const config = json(R("config.json"));
// Ket qua: ban chinh thuc (results/analysis) neu co, neu khong dung ban nhap (results/analysis_partial) va ghi ro.
const ANALYSIS = exists(R("results/analysis/hypotheses.json")) ? "results/analysis"
  : exists(R("results/analysis_partial/hypotheses.json")) ? "results/analysis_partial" : null;
const DRAFT = ANALYSIS === "results/analysis_partial";
const hyp = ANALYSIS ? json(R(ANALYSIS, "hypotheses.json")).hypotheses : null;
const A = (f) => (ANALYSIS ? csv(R(ANALYSIS, f)) : null);
const FIG = (f) => R(DRAFT ? "results/figures_partial" : "results/figures", f);
const pj = (s) => JSON.parse(s);
const h1Abs = (k) => (hyp && hyp.H1.per_n ? hyp.H1.per_n[k].mean : 0);
const MODEL = { logreg: "Logistic Regression", random_forest: "Random Forest", lightgbm: "LightGBM", mlp: "MLP",
  resnet_mlp: "ResNet-MLP" };

// ------------------------------------------------------------------------------------------------ noi dung
const body = [];
const add = (...xs) => xs.flat().forEach((x) => body.push(x));

// Trang bia: anh report/assets/bia.png (render tu bia.pdf cua nhom, da cat le trang), section rieng le 1 cm, khong so trang
const COVER = R("report", "assets", "bia.png");
const coverSection = () => {
  const { w, h } = pngSize(COVER);
  const maxW = 718, maxH = 1047;                                   // A4 tru le 1 cm (px o 96 dpi)
  const scale = Math.min(maxW / w, maxH / h);
  return { properties: { page: { margin: { top: 567, bottom: 567, left: 567, right: 567 } } },
    children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(COVER),
        transformation: { width: Math.round(w * scale), height: Math.round(h * scale) } })] })] };
};
add(
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [run("MỤC LỤC", { bold: true, size: 28 })] }),
  new TableOfContents("Mục lục", { hyperlink: true, headingStyleRange: "1-2" }),
  P([I("(Trong Word: chuột phải vào mục lục → Update Field để cập nhật số trang.)")]),
  pageBreak(),
);

// Tom tat
add(H1("Tóm tắt"),
  P(["Báo cáo so sánh tree-based ML và học sâu (DL) trên dữ liệu bảng quy mô lớn, dùng benchmark HIGGS (11 triệu dòng, "
    + "28 đặc trưng). Mọi mô hình được huấn luyện từ đầu. Chúng tôi đo learning curve của năm mô hình (hai baseline "
    + "Logistic Regression và Random Forest, LightGBM, MLP, ResNet-MLP) với n từ 1.000 đến 3 triệu mẫu, tách vai trò "
    + "của feature engineering thành đặc trưng theo miền (7 đặc trưng high-level) và tiền xử lý chung, làm ablation, "
    + "linear probe và phân tích lỗi. Các giả thuyết H1–H5 và quy tắc quyết định được khóa trước khi chạy thực nghiệm; "
    + "đánh giá dùng tập test đã loại các dòng trùng với tập huấn luyện."]),
  ...(hyp ? [P(`Kết quả: ở n nhỏ LightGBM tốt hơn rõ rệt (MLP kém ${num(-h1Abs("1000"), 3)} AUC ở n = 1.000), nhưng khoảng cách thu `
    + `hẹp khoảng ${num(hyp.H2.mean, 3)} AUC mỗi khi n tăng 10 lần và hai đường giao nhau tại n* ≈ ${int(Math.round(hyp.H2.n_star.n_star / 1000) * 1000)}; `
    + "ở 1–3 triệu mẫu, MLP và ResNet-MLP vượt LightGBM khoảng 0,015 AUC, với thời gian huấn luyện dài hơn (MLP 4,6–10,4 lần, "
    + "ResNet-MLP 1,8–4,1 lần). Về feature engineering, lợi ích của 7 đặc trưng high-level giảm theo n và giảm nhanh hơn với "
    + "MLP; linear probe theo protocol đã khóa không xác nhận MLP tự học được các đặc trưng high-level (một đối chứng bị lỗi "
    + "số học ở một seed; phân tích độ nhạy hậu nghiệm gợi ý thông tin về m_bb được giữ lại); MLP nhạy với tiền xử lý hơn "
    + "LightGBM ở n nhỏ. Như vậy "
    + "câu trả lời phụ thuộc quy mô: tree-based phù hợp hơn khi dữ liệu ít hoặc ngân sách tính toán hạn chế, DL phù hợp "
    + "hơn khi có hàng trăm nghìn mẫu trở lên và ít phụ thuộc vào đặc trưng thiết kế thủ công hơn.")] : [PENDING("kết quả chính")]));

// 1. Gioi thieu
add(H1("1. Giới thiệu"),
  H2("1.1. Bối cảnh"),
  P("Với dữ liệu dạng bảng, các mô hình cây tăng cường (gradient boosted decision trees, GBDT) như LightGBM thường là "
    + "lựa chọn mặc định, trong khi DL chiếm ưu thế ở ảnh, âm thanh và văn bản. Một câu hỏi thực tế là ưu thế đó có "
    + "thay đổi khi lượng dữ liệu tăng hay không, và DL có thật sự cần các đặc trưng do chuyên gia thiết kế hay có thể "
    + "tự học chúng. HIGGS phù hợp để trả lời vì có 11 triệu mẫu (đủ để quét n trên bốn bậc độ lớn) và có sẵn hai nhóm "
    + "đặc trưng: 21 đặc trưng low-level đo bởi detector và 7 đặc trưng high-level do nhà vật lý tính từ chúng."),
  H2("1.2. Câu hỏi nghiên cứu"),
  P([B("Q1. "), "Khi số mẫu huấn luyện n tăng, chất lượng (ROC-AUC) và chi phí (thời gian, bộ nhớ) của tree-based ML "
    + "và DL thay đổi ra sao? Có điểm giao nhau n* không?"]),
  P([B("Q2. "), "DL có phụ thuộc vào feature engineering (FE) không? FE được tách thành hai mức: (a) ",
    I("FE theo miền"), " — 7 đặc trưng high-level; (b) ", I("FE chung"),
    " — tiền xử lý đầu vào (không biến đổi, chuẩn hóa, quantile transform). Câu hỏi là DL mất bao nhiêu hiệu năng khi bỏ "
    + "FE so với tree-based, và mức mất này thay đổi theo n thế nào."]),
  H2("1.3. Giả thuyết"),
  P("Các giả thuyết được đặt ra để kiểm định, không phải kết luận có sẵn; kết quả trái giả thuyết vẫn được báo cáo "
    + "nguyên trạng. Quy tắc quyết định chi tiết ở mục 4.4."),
  table(["Mã", "Giả thuyết", "Thực nghiệm"], [
    ["H1", "Ở n nhỏ (1k, 3k, 10k), LightGBM có AUC cao hơn MLP", "E3"],
    ["H2", "ΔAUC(MLP − LightGBM) tăng theo n và có thể đổi dấu (điểm n*)", "E3"],
    ["H3", "ΔFE(n) = AUC(F_all) − AUC(F_low) của MLP giảm theo n và giảm nhanh hơn của LightGBM", "E3 + E4"],
    ["H4", "MLP huấn luyện chỉ trên low-level tự học được thông tin của các đặc trưng high-level", "E9"],
    ["H5", "MLP nhạy với tiền xử lý hơn LightGBM (biên độ AUC qua 3 pipeline)", "E7"],
  ], [700, 6971, 1400]),
  caption("Bảng 1. Giả thuyết kiểm định"),
  H2("1.4. Phạm vi và cách làm"),
  bullet(["Mọi mô hình huấn luyện từ đầu; phần DL tự cài đặt bằng PyTorch, không dùng trọng số pre-train hay thư viện "
    + "mô hình tabular dựng sẵn."]),
  bullet(["Giao thức (ma trận thực nghiệm, seed, quy tắc lựa chọn và thống kê) được khóa trong file cấu hình trước khi "
    + "chạy; mọi lựa chọn (siêu tham số, checkpoint, ngưỡng, mô hình đại diện) chỉ dựa trên tập validation sạch."]),
  bullet(["Mỗi run lưu cấu hình đã resolve, commit Git, môi trường và dự đoán, để mọi con số trong báo cáo truy được "
    + "về artifact."]),
  bullet(["Vì giới hạn thời gian, phạm vi đã được cắt giảm so với thiết kế ban đầu (mục 4.6); các phần bị cắt được "
    + "liệt kê ở mục Hạn chế."]),
);

// 2. Du lieu
const sp = config.splits;
const ds = audit.duplicates;
const cv = evalSets.clean_val, ct = evalSets.clean_test, to = evalSets.test_original;
add(H1("2. Dữ liệu"),
  H2("2.1. Benchmark HIGGS"),
  P(["HIGGS (UCI Machine Learning Repository, dataset 280; Baldi, Sadowski và Whiteson, 2014) là dữ liệu mô phỏng "
    + `Monte Carlo cho bài toán phân loại nhị phân: tín hiệu (quá trình sinh boson Higgs, nhãn 1) và nền (nhãn 0). `
    + `Dữ liệu có ${int(audit.rows)} dòng, 21 đặc trưng low-level (động lượng ngang, góc, b-tag của lepton và bốn jet, `
    + "năng lượng thiếu) và 7 đặc trưng high-level (khối lượng bất biến m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb, m_wwbb) "
    + "là hàm của low-level. Không có giá trị thiếu. Danh tính file được xác minh bằng kích thước và SHA256 đối chiếu "
    + "với bản công bố trên UCI (chi tiết ở data/DATA_CARD.md)."]),
  H2("2.2. Chia tập"),
  P("Tập test là 500.000 dòng cuối, theo cách chia gốc của bộ dữ liệu. 500.000 dòng ngay trước đó làm tập validation; "
    + "10 triệu dòng đầu là kho huấn luyện (train_pool)."),
  table(["Tập", "Chỉ số dòng", "Số dòng", "Tỉ lệ tín hiệu"], [
    ["train_pool", `[0, ${int(sp.train_pool.stop)})`, int(sp.train_pool.stop - sp.train_pool.start), num(audit.label_ratio_by_split.train_pool, 4)],
    ["val", `[${int(sp.val.start)}, ${int(sp.val.stop)})`, int(sp.val.stop - sp.val.start), num(audit.label_ratio_by_split.val, 4)],
    ["test", `[${int(sp.test.start)}, ${int(sp.test.stop)})`, int(sp.test.stop - sp.test.start), num(audit.label_ratio_by_split.test, 4)],
  ], [1800, 3271, 2000, 2000]),
  caption("Bảng 2. Chia tập (nguồn: results/data_audit/audit_report.json)"),
  H2("2.3. Dòng trùng và tập đánh giá sạch"),
  P([`Kiểm tra dữ liệu phát hiện ${int(ds.groups)} nhóm dòng có vector 28 đặc trưng trùng khít (${int(ds.duplicate_rows_total)} dòng), `
    + `tất cả mang nhãn nền. ${num(ds.test_rows_with_train_duplicate.percent, 2)}% dòng test có bản sao trong train_pool, và `
    + "vì các tập con huấn luyện lồng nhau, mức nhiễm này tăng theo n. Để đánh giá không bị rò rỉ và cố định qua mọi n, "
    + "chúng tôi dùng hai tập sạch: ", B("clean_val"), " (dòng val không trùng train_pool) cho mọi lựa chọn, và ",
    B("clean_test"), " (dòng test không trùng train_pool hoặc val) cho mọi quyết định giả thuyết. AUC trên test gốc được "
    + "báo kèm."]),
  table(["Tập", "Số dòng", "Nền / tín hiệu", "Tỉ lệ tín hiệu"], [
    ["clean_val", int(cv.rows), `${int(cv.label_counts["0"])} / ${int(cv.label_counts["1"])}`, num(cv.signal_ratio, 4)],
    ["clean_test", int(ct.rows), `${int(ct.label_counts["0"])} / ${int(ct.label_counts["1"])}`, num(ct.signal_ratio, 4)],
    ["test gốc", int(to.rows), `${int(to.label_counts["0"])} / ${int(to.label_counts["1"])}`, num(to.signal_ratio, 4)],
  ], [2000, 2000, 3071, 2000]),
  caption("Bảng 3. Tập đánh giá (nguồn: results/data_audit/eval_sets.json)"),
  P("Vì chỉ dòng nền bị loại, tỉ lệ tín hiệu của tập sạch cao hơn tập gốc; ROC-AUC không phụ thuộc tỉ lệ lớp nên vẫn so "
    + "sánh được giữa hai tập."),
  H2("2.4. Tập con huấn luyện và tập đặc trưng"),
  P(["Với mỗi seed s, train_pool được hoán vị một lần; tập huấn luyện kích thước n là n chỉ số đầu của hoán vị. Do đó "
    + "các tập con ", I("lồng nhau"), " và mọi mô hình dùng cùng tập con cho cùng (n, s), cho phép so sánh ghép cặp. "
    + "Ba tập đặc trưng: F_all (28), F_low (21 low-level), F_high (7 high-level)."]),
);

// 3. Phuong phap
add(H1("3. Phương pháp"),
  H2("3.1. Mô hình"),
  table(["Vai trò", "Mô hình", "Mô tả"], [
    ["Baseline 1", "Logistic Regression", "L2, lbfgs, max_iter 1000; C ∈ {0,01; 0,1; 1; 10}"],
    ["Baseline 2", "Random Forest", "200 cây, max_samples 0,5; chỉ chạy đến n = 1M (giới hạn RAM)"],
    ["Tree-based chính", "LightGBM", "GBDT, tối đa 5000 vòng, early stopping 100 vòng theo AUC trên clean_val"],
    ["DL chính", "MLP", "[Linear → BatchNorm → ReLU → Dropout] × depth → Linear; AdamW; warmup + cosine"],
    ["DL thứ hai", "ResNet-MLP", "Stem tuyến tính + khối residual (BN → Linear → ReLU → Dropout → Linear → Dropout) + head"],
  ], [1700, 2000, 5371]),
  caption("Bảng 4. Mô hình (cấu hình đầy đủ: configs/models/*.json)"),
  P("Hai mô hình DL dùng hàm mất mát BCEWithLogits, khởi tạo mặc định của PyTorch. Kích thước batch, số epoch tối đa và "
    + "patience phụ thuộc n: batch 256 (n ≤ 30k), 1024 (n ≤ 300k), 4096; tối đa 200 epoch (n ≤ 100k), 100 (n ≤ 1M), 30 "
    + "(n > 1M); patience 20, 10, 5 tương ứng. Checkpoint là epoch có AUC trên clean_val cao nhất."),
  H2("3.2. Tiền xử lý"),
  P("Mặc định: tree-based dùng dữ liệu thô; LR, MLP, ResNet-MLP dùng chuẩn hóa (StandardScaler). Thực nghiệm E7 so sánh "
    + "ba pipeline: không biến đổi, StandardScaler, QuantileTransformer (1000 quantile, đầu ra phân phối chuẩn). Bộ biến "
    + "đổi chỉ được fit trên tập huấn luyện của từng run."),
  H2("3.3. Lựa chọn mô hình và ngưỡng"),
  P("Mọi lựa chọn chỉ dựa trên clean_val: siêu tham số, early stopping và checkpoint, ngưỡng phân loại (tối đa accuracy "
    + "trên clean_val), mô hình đại diện cho phân tích lỗi và ngưỡng của ensemble. Không lựa chọn nào dùng tập test."),
  H2("3.4. Tuning siêu tham số (E2)"),
  P(["Random search (LR: grid) trên tập con của seed 2026, F_all, tại hai anchor n = 10k và n = 1M; run có n ≤ 100k dùng "
    + "cấu hình của anchor nhỏ, n > 100k dùng anchor lớn. Trial 0 luôn là cấu hình mặc định. Mục tiêu là AUC trên "
    + "clean_val; hòa thì chọn log-loss thấp hơn, rồi trial có chỉ số nhỏ hơn. E2 chạy trên Google Colab (GPU T4) với "
    + "điều kiện mọi trial của cùng nhóm chạy trên cùng một runtime. Hai nhóm MLP ở n = 1M không hoàn tất đủ ngân sách "
    + "trên cùng runtime (phiên Colab bị ngắt); theo quyết định đã ghi, chúng chọn siêu tham số trên các trial còn lại."]),
  table(["Mô hình", "F", "Anchor", "Trial dùng", "Trial tốt nhất", "AUC clean_val"],
    (e2 || []).map((r) => [MODEL[r.model], r.feature_set, fmtN(+r.anchor), `${r.trials_used}/${r.trials_planned}`,
      r.best_trial, num(r.best_clean_val_auc, 4)]), [2100, 800, 1100, 1500, 1500, 2071]),
  caption("Bảng 5. Kết quả tuning (nguồn: results/tables/e2_tuning_summary.csv)"),
  P(["Siêu tham số chọn được ở anchor lớn nặng hơn nhiều so với cấu hình mặc định; ví dụ MLP ở n = 1M chọn ",
    I("depth"), " 6, ", I("width"), " 1024. Toàn bộ cấu hình đã chọn nằm ở results/tuning/ (Phụ lục B)."]),
);

// 4. Giao thuc
const counts = {};
(matrix || []).forEach((r) => { if (r.optional !== "True") counts[r.experiment] = (counts[r.experiment] || 0) + 1; });
add(H1("4. Giao thức thực nghiệm"),
  H2("4.1. Ma trận thực nghiệm"),
  table(["Mã", "Nội dung", "Số run"], [
    ["E0", "Kiểm tra pipeline (không dùng cho kết luận)", String(counts.E0)],
    ["E1", "Pilot thời gian và bộ nhớ (LightGBM, MLP, ResNet-MLP ở 100k/1M/3M; RF ở 100k/1M)", String(counts.E1)],
    ["E2", "Tuning tại anchor; E2b tune lại LightGBM, MLP trên F_low ở 1M", String(counts.E2)],
    ["E3", "Learning curve F_all: LR, LightGBM, MLP, ResNet-MLP × 8 mức n (1k–3M); RF × 7 mức (≤ 1M)", String(counts.E3)],
    ["E4", "Bỏ FE theo miền: 4 mô hình × {F_low, F_high} × {10k, 100k, 1M}; E4s dùng HP tune trên F_low", String(counts.E4)],
    ["E5", "Ablation MLP (n = 100k): optimizer, regularization", String(counts.E5)],
    ["E6", "Ablation residual ResNet-MLP (n = 100k): bật/tắt skip connection ở độ sâu 2, 4, 8", String(counts.E6)],
    ["E7", "Tiền xử lý: LR, LightGBM, MLP × 3 pipeline × {10k, 100k}", String(counts.E7)],
    ["E8", "Bỏ lần lượt từng đặc trưng high-level (LightGBM, MLP, n = 100k)", String(counts.E8)],
    ["E9", "Linear probe trên encoder MLP huấn luyện bằng F_low (n = 1M)", "3 seed × 3 biểu diễn"],
    ["E10", "Phân tích lỗi trên dự đoán đã đóng băng", "—"],
  ], [800, 6871, 1400]),
  caption("Bảng 6. Ma trận thực nghiệm sau cắt giảm (nguồn: configs/run_matrix.csv, không tính phần tùy chọn)"),
  H2("4.2. Seed và ghép cặp"),
  P("E3 dùng 5 seed (0–4) ở n ≤ 10k và 3 seed (0–2) ở n ≥ 30k; E4–E8 dùng seed 0–2. Đơn vị ghép cặp là seed: hiệu "
    + "d_s(n) = AUC_A(n, s) − AUC_B(n, s) được tính trên cùng tập con (n, s). Khi lấy mẫu lại, đơn vị là nguyên quỹ đạo "
    + "của một seed qua các mức n (các tập con lồng nhau nên các giá trị cùng seed tương quan)."),
  H2("4.3. Metric"),
  P("Metric chính là ROC-AUC trên clean_test. Báo kèm: AUC trên test gốc, log-loss, Brier, ECE (15 bin), accuracy tại "
    + "ngưỡng chọn trên clean_val, thời gian fit và bộ nhớ đỉnh (chỉ đo trên máy M2)."),
  H2("4.4. Thống kê và quy tắc quyết định"),
  bullet([B("H1: "), "tại mỗi n ∈ {1k, 3k, 10k}, t-test ghép cặp một phía trên seed 0–4 (H₁: mean d < 0 với "
    + "d = AUC_MLP − AUC_LightGBM); hiệu chỉnh Holm α = 0,05 trên 3 p-value; xác nhận nếu cả 3 bị bác bỏ."]),
  bullet([B("H2: "), "với mỗi seed 0–2, slope OLS của d_s(n) theo log₁₀ n trên 8 mức n; xác nhận (thăm dò) nếu cận dưới "
    + "t-CI 95% của mean slope > 0. n* là điểm đổi dấu đầu tiên của đường trung bình, CI bằng bootstrap quỹ đạo 2000 lần."]),
  bullet([B("H3: "), "ΔFE_m,s(n) = AUC(F_all) − AUC(F_low) tại n ∈ {10k, 100k, 1M}; xác nhận (thăm dò) khi và chỉ khi cận "
    + "trên t-CI của mean slope MLP < 0 và cận trên t-CI của mean (slope MLP − slope LightGBM) < 0."]),
  bullet([B("H4: "), "R² trung bình 7 đặc trưng high-level của encoder đã huấn luyện trừ từng đối chứng (encoder chưa "
    + "huấn luyện, đầu vào thô), ghép cặp theo seed; xác nhận (thăm dò) nếu cận dưới t-CI > 0 cho cả hai đối chứng."]),
  bullet([B("H5: "), "tại n ∈ {10k, 100k}, R_m,s = max − min AUC qua 3 pipeline; xác nhận (thăm dò) nếu cận dưới t-CI của "
    + "mean (R_MLP − R_LightGBM) > 0 ở cả hai mức n."]),
  P("Với k = 3 seed, các kết luận dựa trên CI theo seed được gắn nhãn thăm dò. CI theo dòng test (bootstrap ghép cặp "
    + "1000 lần) chỉ báo riêng, không gộp với CI theo seed."),
  H2("4.5. Tái lập và môi trường"),
  P(["E3–E8 chạy trên một máy Apple M2 (8 GB RAM; DL trên MPS) từ một commit Git sạch; E2 chạy trên Google Colab "
    + "(GPU T4). Mỗi run ghi cấu hình đã resolve và mã băm của nó, commit, dấu vân tay môi trường và dự đoán; một validator "
    + "từ chối run thiếu file, sai mã băm hoặc sai commit. Kiểm thử tái lập (n = 10k, 2 lần chạy cùng seed): CPU và "
    + "CUDA cho dự đoán trùng khít; MPS lặp lại trùng khít nhưng lệch so với CPU "
    + `(|ΔAUC| = ${num(reproDL.results.mlp.mps_vs_cpu.abs_auc_diff, 4)} với MLP, `
    + `${num(reproDL.results.resnet_mlp.mps_vs_cpu.abs_auc_diff, 4)} với ResNet-MLP), nên mọi run DL so sánh với nhau `
    + "đều chạy trên cùng thiết bị."]),
  H2("4.6. Ngân sách tính toán và cắt giảm phạm vi"),
  P("Pilot E1 đo chi phí của cấu hình mặc định trên M2 trước khi chạy:"),
  table(["Mô hình", "n", "Fit (giây, median)", "RSS đỉnh (GB)", "Best epoch / vòng", "AUC clean_test"],
    (e1 || []).map((r) => [MODEL[r.model], fmtN(+r.n), num(r.fit_seconds_median, 1), num(r.peak_rss_gb, 2),
      r.best_epoch_or_iteration || "—", num(r.clean_test_roc_auc, 4)]), [2000, 900, 1700, 1500, 1500, 1471]),
  caption("Bảng 7. Pilot E1, cấu hình mặc định (nguồn: results/tables/e1_pilot.csv)"),
  P(["Thiết kế ban đầu có n đến 10 triệu và ablation đầy đủ ở n = 1M. Vì hạn nộp, phạm vi được cắt hai lần: (1) E3/E4 "
    + "dừng ở 3M (bỏ 10M), E5 chỉ còn optimizer và regularization, E7 bỏ n = 1M, E8 chuyển về 100k, bỏ mô hình tùy chọn "
    + "FT-Transformer; (2) sau khi tuning cho thấy cấu hình tối ưu nặng hơn nhiều (MLP n = 1M khoảng 45–60 giây mỗi epoch "
    + "trên M2), seed 3–4 chỉ giữ ở n ≤ 10k và E5, E6 chuyển về n = 100k. "
    + `Ước tính còn lại ${runtime ? num(runtime.totals.min.hours, 1) : "—"}–${runtime ? num(runtime.totals.max.hours, 1) : "—"} `
    + "giờ máy cho 390 run (results/tables/runtime_estimate_summary.json). Các quyết định này được ghi trước khi có kết "
    + "quả E3–E8 và không phụ thuộc vào chúng."]),
);

// 5-8. Ket qua (so lieu chen tu results/analysis[_partial]; dien giai viet theo so lieu da kiem)
const h = (k) => (hyp && hyp[k] && !hyp[k].status ? hyp[k] : null);
const e3 = A("e3_summary.csv"), e4 = A("e4_summary.csv"), e7 = A("e7_summary.csv"), e8 = A("e8_summary.csv");
const e7c = A("e7_contrasts.csv");
const ci = (lo, hi, d = 4) => `[${num(lo, d)}; ${num(hi, d)}]`;
const pmHalf = (r, d = 4) => (r.ci_lo ? `${num(r.mean, d)} ± ${num((+r.ci_hi - +r.ci_lo) / 2, d)}` : num(r.mean, d));
const draftNote = () => (DRAFT ? [P([run("BẢN NHÁP: số liệu mục này lấy từ results/analysis_partial (E3, E4, E7, E8 đã "
  + "nghiệm thu đầy đủ; E5, E6, E9, E10 chưa có). Chạy lại sau khi có bản phân tích chính thức.",
  { highlight: "yellow", italics: true })])] : []);
const M3 = ["logreg", "random_forest", "lightgbm", "mlp", "resnet_mlp"];

function q1() {
  if (!e3) return [PENDING("E3")];
  const ns = [...new Set(e3.map((r) => +r.n))].sort((a, b) => a - b);
  const cell = (m, n) => e3.find((r) => r.model === m && +r.n === n);
  const auc = table(["n", ...M3.map((m) => MODEL[m])], ns.map((n) => [fmtN(n), ...M3.map((m) => {
    const r = cell(m, n);
    return r ? pmHalf(r, 3) + (+r.n_bound ? ` (${r.n_bound}*)` : "") : "—";
  })]), [900, 1634, 1634, 1634, 1634, 1635], { size: 19 });
  const maxDiff = Math.max(...e3.map((r) => Math.abs(+r.mean - +r.test_original_auc_mean)));
  const cost = table(["n", ...M3.map((m) => MODEL[m])], ns.filter((n) => [1000, 100000, 1000000, 3000000].includes(n))
    .map((n) => [fmtN(n), ...M3.map((m) => (cell(m, n) ? secs(cell(m, n).fit_seconds_median) : "—"))]),
  [900, 1634, 1634, 1634, 1634, 1635], { size: 20 });
  const h1 = h("H1"), h2 = h("H2"), h2r = h("H2_resnet_mlp_phu"), h1r = h("H1_resnet_mlp_phu");
  const d = (n, m) => +cell(m, n).mean - +cell("lightgbm", n).mean;
  const out = [...draftNote(),
    P("Bảng 8 và Hình 1 cho AUC trên clean_test theo n. Ba nhóm hành vi rõ rệt: Logistic Regression gần như bão hòa "
      + `từ n = 10k (${num(cell("logreg", 10000).mean, 3)} → ${num(cell("logreg", 3000000).mean, 3)} ở 3M), vì mô hình tuyến tính `
      + "không tận dụng được thêm dữ liệu; hai mô hình cây tăng đều theo log n; hai mô hình DL bắt đầu thấp nhất "
      + `(${num(cell("mlp", 1000).mean, 3)} ở 1k, ngang Logistic Regression) nhưng tăng nhanh nhất và vượt LightGBM trong khoảng `
      + `n = 30k–100k (mục 5.2). Ở n = 3M, MLP đạt ${num(cell("mlp", 3000000).mean, 4)} và ResNet-MLP ${num(cell("resnet_mlp", 3000000).mean, 4)}, `
      + `so với ${num(cell("lightgbm", 3000000).mean, 4)} của LightGBM. Random Forest luôn dưới LightGBM. AUC trên test gốc chênh `
      + `với clean_test tối đa ${num(maxDiff, 4)} (trung bình theo nhóm), nên kết luận không phụ thuộc vào việc loại dòng trùng.`),
    auc,
    caption("Bảng 8. AUC clean_test, trung bình ± nửa độ rộng t-CI 95% theo seed (5 seed ở n ≤ 10k, 3 seed ở n ≥ 30k); "
      + "(k*) = số run chạm giới hạn epoch / vòng. Nguồn: e3_summary.csv"),
    ...figure(FIG("fig_q1_learning_curve.png"), "Hình 1. Learning curve trên F_all (AUC clean_test)", "learning curve E3"),
    H2("5.1. Ở n nhỏ, tree-based tốt hơn (H1)"),
  ];
  if (h1) {
    out.push(table(["n", "ΔAUC MLP − LightGBM", "t-CI 95%", "p một phía", "Holm (α = 0,05)"],
      Object.entries(h1.per_n).map(([n, v]) => [fmtN(+n), num(v.mean, 4), ci(v.ci95[0], v.ci95[1]),
        v.p_one_sided.toExponential(1).replace(".", ","), v.holm_reject ? "bác bỏ H₀" : "không bác bỏ"]),
      [1000, 2300, 2271, 1700, 1800]),
    caption("Bảng 9. Kiểm định H1 (seed 0–4, ghép cặp theo seed)"),
    P([`H1 được ${h1.confirmed ? "xác nhận" : "không xác nhận"}: ở cả ba mức n, MLP kém LightGBM với độ lệch giảm dần `
      + `từ ${num(-h1.per_n["1000"].mean, 3)} (1k) xuống ${num(-h1.per_n["10000"].mean, 3)} AUC (10k), và H₀ bị bác bỏ ở cả ba `
      + `mức n sau hiệu chỉnh Holm. ResNet-MLP cho kết quả tương tự (${h1r && h1r.confirmed ? "cũng xác nhận" : "không xác nhận"}). `
      + "Ở dữ liệu ít, mô hình cây với độ thiên lệch quy nạp phù hợp dữ liệu bảng (chia ngưỡng theo từng đặc trưng) học "
      + "hiệu quả hơn mạng nơ-ron nhiều tham số."]));
  } else out.push(PENDING("H1"));
  out.push(H2("5.2. Chênh lệch theo n và điểm giao nhau (H2)"));     // chu truoc hinh: tranh khoang trang cuoi trang
  if (h2) {
    const st = h2.n_star, str = h2r && h2r.n_star;
    out.push(P([`Slope của ΔAUC(MLP − LightGBM) theo log₁₀ n (Hình 2) là ${h2.slopes.map((x) => num(x, 4)).join("; ")} (seed 0, 1, 2), `
      + `trung bình ${num(h2.mean, 4)} với t-CI 95% ${ci(h2.ci95[0], h2.ci95[1])}; cận dưới dương nên H2 được `
      + `${h2.confirmed_exploratory ? "xác nhận (thăm dò, k = 3)" : "không xác nhận"}. Nói cách khác, mỗi lần n tăng 10 lần, `
      + `MLP thu hẹp khoảng cách với LightGBM thêm khoảng ${num(h2.mean, 3)} AUC. Đường trung bình đổi dấu tại n* ≈ `
      + `${int(Math.round(st.n_star / 100) * 100)}`
      + (st.ci ? ` (CI bootstrap quỹ đạo ${int(Math.round(st.ci[0] / 100) * 100)}–${int(Math.round(st.ci[1] / 100) * 100)}; `
        + "với 3 seed chỉ có 10 tổ hợp bootstrap nên CI có độ phân giải thấp)" : "")
      + (str && str.n_star ? `; với ResNet-MLP, n* ≈ ${int(Math.round(str.n_star / 100) * 100)}.` : ".")]),
    P(`Sau điểm giao, ưu thế của DL tăng đến khoảng ${num(d(1000000, "mlp"), 3)} AUC ở 1M rồi ${num(d(3000000, "mlp"), 3)} `
      + "ở 3M. Ở 3M, mọi run DL dừng ở giới hạn 30 epoch và 2/3 run LightGBM dừng ở giới hạn 5000 vòng (Bảng 8): cả hai họ "
      + "mô hình đều bị ngân sách huấn luyện ràng buộc, nên khoảng cách ở 3M là so sánh dưới ngân sách cố định, không đủ để "
      + "kết luận xu hướng sau 1M."));
  } else out.push(PENDING("H2"));
  out.push(...figure(FIG("fig_q1_delta_auc.png"), "Hình 2. ΔAUC(DL − LightGBM) theo n; đường mảnh là từng seed", "ΔAUC theo n"));
  out.push(H2("5.3. Chi phí huấn luyện"),
    ...figure(FIG("fig_q1_cost.png"), "Hình 3. Thời gian fit theo n trên M2 (thang log)", "chi phí E3"),
    cost, caption("Bảng 10. Thời gian fit (giây, median theo seed) trên M2 với HP đã tune. Nguồn: e3_summary.csv"),
    P(`Ưu thế chất lượng của DL ở n lớn đi kèm chi phí cao hơn nhiều: ở n = 1M, MLP mất khoảng ${num(cell("mlp", 1000000).fit_seconds_median, 0)} `
      + `giây so với ${num(cell("lightgbm", 1000000).fit_seconds_median, 0)} giây của LightGBM (khoảng `
      + `${num(+cell("mlp", 1000000).fit_seconds_median / +cell("lightgbm", 1000000).fit_seconds_median, 1)} lần); ResNet-MLP gấp `
      + `${num(+cell("resnet_mlp", 1000000).fit_seconds_median / +cell("lightgbm", 1000000).fit_seconds_median, 1)} lần ở 1M và `
      + `${num(+cell("resnet_mlp", 3000000).fit_seconds_median / +cell("lightgbm", 3000000).fit_seconds_median, 1)} lần ở 3M. Thời gian `
      + "của DL ở 3M thấp hơn ở 1M vì giới hạn epoch giảm từ 100 xuống 30. Random Forest chỉ chạy đến 1M vì bộ nhớ. "
      + "Số đo thời gian lấy trên một máy có ứng dụng khác chạy song song, nên chỉ dùng để so sánh tương đối."));
  return out;
}

function probeSection() {
  const pr = json(R("results/probe/e9_probe.json"));                                   // protocol khoa
  const sn = json(R("results/probe/sensitivity_min_active_0.001/e9_probe.json"));       // do nhay hau nghiem
  if (!pr) return [PENDING("E9")];
  const C = ["trained_encoder", "random_init_encoder", "raw_input"];
  const name = { trained_encoder: "Encoder đã huấn luyện", random_init_encoder: "Encoder chưa huấn luyện",
    raw_input: "21 đặc trưng low-level" };
  const seedMean = (r, c, s) => r.per_seed[s].controls[c].mean_r2_test;
  const mean = (r, c, j) => [0, 1, 2].map((s) => (j === undefined ? seedMean(r, c, s) : r.per_seed[s].controls[c].r2_test[j]))
    .reduce((x, y) => x + y, 0) / 3;
  const hd = (h, c) => `${num(h[c].mean, 3)} ${ci(h[c].ci95[0], h[c].ci95[1], 3)}`;
  const out = [
    P("Encoder là MLP của E4 huấn luyện chỉ trên 21 đặc trưng low-level (n = 1M, seed 0–2), đóng băng; biểu diễn là đầu ra "
      + "sau ReLU của lớp ẩn cuối (1024 chiều). Ridge (α chọn trên probe_val) dự đoán từng đặc trưng high-level trên 250.000 "
      + "dòng không dùng để huấn luyện encoder (100k train, 50k val, 100k test)."),
    table(["Biểu diễn", "Seed 0", "Seed 1", "Seed 2", ...(sn ? ["Độ nhạy*: TB 3 seed"] : [])], C.map((c) => [name[c],
      ...[0, 1, 2].map((s) => num(seedMean(pr, c, s), 3)), ...(sn ? [num(mean(sn, c), 3)] : [])]),
    [2771, 1450, 1450, 1450, 1950]),
    caption("Bảng 13. R² trung bình 7 đặc trưng high-level trên probe_test. Ba cột seed: protocol đã khóa (quyết định H4). "
      + "*Phân tích độ nhạy hậu nghiệm: bỏ cột khác 0 ở dưới 0,1% dòng probe_train. Nguồn: results/probe/"),
    P([`Theo protocol đã khóa, H4 ${pr.h4.confirmed_exploratory ? "được xác nhận (thăm dò)" : "không được xác nhận"}. So với đầu vào thô, `
      + `encoder đã huấn luyện cao hơn rõ (hiệu ${hd(pr.h4, "raw_input")}), nhưng so với encoder chưa huấn luyện, CI rất rộng `
      + `(${hd(pr.h4, "random_init_encoder")}) vì ở seed 1 encoder ngẫu nhiên cho R² = ${num(seedMean(pr, "random_init_encoder", 1), 2)}, `
      + "âm cả trên probe_val với mọi α. Chẩn đoán sau đó cho thấy đây là hiện tượng số học: khoảng 120 trên 1024 đơn vị ReLU "
      + "của encoder ngẫu nhiên chỉ khác 0 ở dưới 0,1% dòng probe_train (độ lệch chuẩn cỡ 10⁻⁷), nên phép chuẩn hóa theo "
      + "probe_train phóng các giá trị của chúng ở val/test lên cỡ 10⁷."]),
  ];
  if (sn) out.push(P([`Phân tích độ nhạy hậu nghiệm (quy tắc lọc đặt ra sau khi đã thấy kết quả trên, chỉ dựa trên probe_train và `
    + `áp dụng như nhau cho cả ba biểu diễn; không dùng để quyết định H4) cho hiệu so với encoder ngẫu nhiên ${hd(sn.h4, "random_init_encoder")} `
    + `và so với đầu vào thô ${hd(sn.h4, "raw_input")}. Theo từng đặc trưng (trung bình 3 seed, bản độ nhạy), lợi thế của encoder đã `
    + `huấn luyện tập trung ở m_bb (${num(mean(sn, "trained_encoder", 4), 2)} so với ${num(mean(sn, "random_init_encoder", 4), 2)}), còn với `
    + `m_jj và m_lv lại thấp hơn encoder ngẫu nhiên (${num(mean(sn, "trained_encoder", 0), 2)} so với ${num(mean(sn, "random_init_encoder", 0), 2)}; `
    + `${num(mean(sn, "trained_encoder", 2), 2)} so với ${num(mean(sn, "random_init_encoder", 2), 2)}). Vì là phân tích hậu nghiệm, các quan sát `
    + "này chỉ gợi ý rằng biểu diễn học được giữ lại thông tin có ích cho phân loại (m_bb quan trọng nhất ở E8) hơn là tái tạo "
    + "mọi đặc trưng high-level; chúng không thay thế kết luận theo protocol ở trên."]));
  return out;
}

function q2() {
  const out = [...draftNote(), H2("6.1. Bỏ đặc trưng high-level (H3)")];
  const h3 = h("H3");
  if (e4 && h3) {
    const ns = [10000, 100000, 1000000];
    const pr = (m, fs, n, v = "tuned") => { const r = e4.find((x) => x.model === m && x.feature_set === fs && +x.n === n
      && x.variant === v); return r ? pj(r.paired_all_minus_fs) : null; };
    out.push(table(["Mô hình", ...ns.map((n) => `F_all − F_low, ${fmtN(n)}`), "F_all − F_high, 1M"],
      ["logreg", "lightgbm", "mlp", "resnet_mlp"].map((m) => [MODEL[m], ...ns.map((n) => num(pr(m, "low", n).mean, 4)),
        num(pr(m, "high", 1000000).mean, 4)]), [2100, 1750, 1750, 1750, 1721]),
    caption("Bảng 11. ΔFE: AUC mất đi khi bỏ đặc trưng (trung bình ghép cặp seed 0–2). Nguồn: e4_summary.csv"),
    ...figure(FIG("fig_q2_dfe.png"), "Hình 4. ΔFE = AUC(F_all) − AUC(F_low) theo n", "ΔFE"),
    P([`Bỏ 7 đặc trưng high-level làm mọi mô hình mất AUC, nhưng mức mất giảm theo n. Với MLP, ΔFE giảm từ `
      + `${num(pr("mlp", "low", 10000).mean, 3)} (10k) xuống ${num(pr("mlp", "low", 1000000).mean, 3)} (1M); với LightGBM từ `
      + `${num(pr("lightgbm", "low", 10000).mean, 3)} xuống ${num(pr("lightgbm", "low", 1000000).mean, 3)}. Slope ΔFE của MLP là `
      + `${num(h3.dl.mean, 4)}, t-CI ${ci(h3.dl.ci95[0], h3.dl.ci95[1])} (< 0), và hiệu slope MLP − LightGBM là ${num(h3.diff.mean, 4)}, `
      + `t-CI ${ci(h3.diff.ci95[0], h3.diff.ci95[1])} (< 0), nên H3 được ${h3.verdict === "xac_nhan_tham_do" ? "xác nhận (thăm dò)"
        : h3.verdict === "dl_giam_tuong_doi" ? "chỉ đạt điều kiện (b): DL giảm tương đối so với GBDT" : "không xác nhận"}. `
      + "Ở cả ba mức n, MLP mất ít hơn LightGBM khi bỏ đặc trưng high-level, và theo slope, mức mất của MLP giảm nhanh hơn. "
      + "Ngược lại, khi bỏ 21 đặc trưng low-level (F_high) ở 1M, MLP mất nhiều hơn LightGBM: MLP khai thác low-level tốt hơn. Logistic "
      + "Regression mất gần như hằng số (khoảng 0,088) vì không học được tương tác phi tuyến từ low-level."]),
    P(`Chiều ngược lại cũng đáng chú ý: ở n = 10k, MLP chỉ dùng 7 đặc trưng high-level đạt AUC cao hơn dùng cả 28 đặc trưng `
      + `(F_all − F_high = ${num(pr("mlp", "high", 10000).mean, 4)}): ở n = 10k và dưới cấu hình, ngân sách hiện tại, thêm 21 đặc `
      + "trưng low-level làm AUC của MLP giảm. Điều này có thể phản ánh hiệu quả mẫu hoặc độ khó tối ưu khi đầu vào nhiều chiều "
      + "hơn; thí nghiệm không đủ để kết luận các đặc trưng low-level là nhiễu. Kiểm tra độ nhạy E4s (tune lại siêu tham số trên F_low ở 1M) chọn đúng cấu hình đã chọn trên F_all cho cả "
      + "LightGBM và MLP, nên kết quả E4s trùng E4: kết luận H3 không do siêu tham số được tune trên F_all."));
  } else out.push(PENDING("H3 (E3 + E4)"));
  out.push(H2("6.2. DL có tự học được đặc trưng high-level không (H4)"), ...probeSection());
  out.push(H2("6.3. Tiền xử lý (H5)"));
  const h5 = h("H5");
  if (e7 && h5) {
    const g = (m, p, n) => e7.find((r) => r.model === m && r.preprocessing === p && +r.n === n);
    out.push(table(["Mô hình", "n", "Không biến đổi", "StandardScaler", "Quantile"],
      ["logreg", "lightgbm", "mlp"].flatMap((m) => [10000, 100000].map((n) => [MODEL[m], fmtN(n),
        ...["none", "standard", "quantile"].map((p) => pmHalf(g(m, p, n), 4))])), [2000, 900, 2057, 2057, 2057], { size: 20 }),
    caption("Bảng 12. AUC clean_test theo pipeline tiền xử lý (seed 0–2). Nguồn: e7_summary.csv"),
    P([`Biên độ AUC qua 3 pipeline của MLP lớn hơn của LightGBM ở cả hai mức n: hiệu trung bình `
      + `${num(h5.per_n["10000"].D_mean, 4)} ${ci(h5.per_n["10000"].ci95[0], h5.per_n["10000"].ci95[1])} ở 10k và `
      + `${num(h5.per_n["100000"].D_mean, 4)} ${ci(h5.per_n["100000"].ci95[0], h5.per_n["100000"].ci95[1])} ở 100k, nên H5 được `
      + `${h5.confirmed_exploratory ? "xác nhận (thăm dò)" : "không xác nhận"}. Bảng 12b cho các contrast có hướng: với MLP ở 10k, `
      + "chuẩn hóa và quantile transform đều tốt hơn không biến đổi; ở 100k chỉ StandardScaler còn hơn rõ, quantile thấp hơn "
      + "StandardScaler. Với LightGBM, các contrast quan sát được rất nhỏ và CI đều chứa 0; vì không có biên tương đương khóa "
      + "trước, điều này không cho phép kết luận LightGBM không nhạy với tiền xử lý."]),
    ...(e7c ? [table(["Mô hình", "n", "standard − none", "quantile − none", "quantile − standard"],
      ["logreg", "lightgbm", "mlp"].flatMap((m) => [10000, 100000].map((n) => [MODEL[m], fmtN(n),
        ...["standard - none", "quantile - none", "quantile - standard"].map((k) => {
          const r = e7c.find((x) => x.model === m && +x.n === n && x.contrast === k);
          return `${num(r.mean, 4)} ${ci(r.ci_lo, r.ci_hi)}`;
        })])), [1600, 700, 2257, 2257, 2257], { size: 18 }),
    caption("Bảng 12b. Contrast có hướng giữa các pipeline, ghép cặp theo seed 0–2, kèm t-CI 95%. Nguồn: e7_contrasts.csv")] : []));
  } else out.push(PENDING("H5 (E7)"));
  out.push(H2("6.4. Đóng góp của từng đặc trưng high-level (E8)"),
    ...figure(FIG("fig_e8_loo.png"), "Hình 5. AUC mất đi khi bỏ từng đặc trưng high-level (n = 100k)", "E8"));
  if (e8) {
    const top = (m) => e8.filter((r) => r.model === m).map((r) => [r.feature_set.split(":")[1], pj(r.paired_all_minus_loo).mean])
      .sort((a, b) => b[1] - a[1]);
    const tl = top("lightgbm"), tm = top("mlp");
    out.push(P(`Ở n = 100k, m_bb là đặc trưng quan trọng nhất với cả hai mô hình (bỏ đi mất ${num(tl[0][1], 3)} AUC với LightGBM, `
      + `${num(tm.find((x) => x[0] === "m_bb")[1], 3)} với MLP); các đặc trưng còn lại mỗi cái đóng góp dưới 0,012 và m_lv ít `
      + `nhất với cả hai. Thứ tự các đặc trưng ở giữa khác nhau (LightGBM: ${tl.map((x) => x[0]).join(", ")}; MLP: `
      + `${tm.map((x) => x[0]).join(", ")}). Vì hai mô hình dựa vào cùng đặc trưng chủ chốt m_bb, kết quả này gợi ý khác biệt `
      + "ở H3 đến từ khả năng bù lại thông tin high-level bằng low-level khi có nhiều dữ liệu, hơn là từ việc mỗi mô hình "
      + "dùng một tập đặc trưng khác nhau."));
  }
  return out;
}

add(H1("5. Kết quả Q1: tree-based và DL theo kích thước dữ liệu"), ...q1());
add(H1("6. Kết quả Q2: vai trò của feature engineering"), ...q2());
function ablation() {
  const e5 = A("e5_summary.csv"), e6 = A("e6_paired.csv");
  const out = [H2("7.1. MLP: optimizer và regularization (E5)"),
    P("Baseline là MLP với siêu tham số tuned ở anchor nhỏ (depth 6, width 256, AdamW, warmup + cosine, dropout và "
      + "weight decay tuned), n = 100k, seed 0–2; mỗi biến thể đổi đúng một yếu tố. Với mỗi optimizer, learning rate tốt "
      + "nhất được chọn theo AUC trung bình trên clean_val.")];
  if (!e5) return [...out, PENDING("E5")];
  const v = (name) => e5.find((r) => r.variant === name);
  const d = (r) => pj(r.paired_minus_baseline);
  const opts = { opt_sgd: "SGD", opt_momentum: "SGD + momentum 0,9", opt_rmsprop: "RMSprop", opt_adam: "Adam" };
  const best = Object.keys(opts).map((k) => e5.filter((r) => r.variant.startsWith(k + "_lr"))
    .sort((a, b) => +b.clean_val_auc_mean - +a.clean_val_auc_mean)[0]);
  const row = (label, r) => [label, num(r.clean_val_auc_mean, 4), num(r.mean, 4),
    `${num(d(r).mean, 4)} ${ci(d(r).ci_lo, d(r).ci_hi)}`, r.n_bound];
  out.push(table(["Biến thể", "AUC clean_val", "AUC clean_test", "Δ so với baseline [t-CI]", "Chạm giới hạn"], [
    row("Baseline (AdamW, tuned)", v("baseline")),
    ...best.map((r) => row(`${opts[r.variant.split("_lr")[0]]}, lr = ${r.variant.split("_lr")[1].replace(".", ",")}`, r)),
    row("Không dropout, không weight decay", v("reg_none")),
    row("Chỉ dropout (bỏ weight decay)", v("reg_dropout_only")),
    row("Chỉ weight decay (bỏ dropout)", v("reg_wd_only")),
    row("Tắt early stopping", v("early_stopping_off")),
  ], [3100, 1300, 1300, 2371, 1000], { size: 20 }),
  caption("Bảng 14. Ablation MLP (E5, n = 100k, seed 0–2); với optimizer chỉ hiện learning rate tốt nhất theo clean_val. "
    + "Nguồn: e5_summary.csv"),
  ...figure(FIG("fig_e5_ablation.png"), "Hình 6. Ablation MLP: AUC biến thể − baseline (mọi biến thể)", "E5"),
  P([`Dropout là yếu tố regularization quyết định: bỏ dropout làm AUC giảm ${num(-d(v("reg_wd_only")).mean, 3)} và mô hình dừng `
    + `sớm sau ít epoch (thời gian fit ${num(v("reg_wd_only").fit_seconds_median, 0)} giây so với ${num(v("baseline").fit_seconds_median, 0)}). `
    + "Ngược lại, bỏ weight decay không đổi kết quả: các biến thể có và không có weight decay cho AUC trùng khít. Nguyên nhân là "
    + "weight decay tuned ở anchor nhỏ chỉ khoảng 4,9·10⁻⁶; với AdamW, mỗi bước nhân trọng số với 1 − lr·wd ≈ 1 − 3·10⁻⁹, nhỏ "
    + "hơn độ phân giải của float32, nên bước decay không làm đổi trọng số. Tắt early stopping (chạy đủ 200 epoch, lấy "
    + "epoch cuối) cũng không đổi AUC, vì lịch cosine đưa learning rate về rất nhỏ ở cuối nên mô hình ổn định."]),
  P(`Về optimizer, SGD thuần kém rõ rệt ngay cả ở learning rate tốt nhất (Δ = ${num(d(best[0]).mean, 3)}); một số run SGD `
    + `(learning rate nhỏ) có best epoch đúng bằng giới hạn 200, tức chưa hội tụ. Thêm momentum 0,9 đưa SGD về gần baseline (Δ = ${num(d(best[1]).mean, 4)}); RMSprop và Adam ở `
    + "learning rate phù hợp ngang hoặc nhỉnh hơn baseline AdamW rất ít. Đúng như bài giảng về tối ưu, momentum và learning "
    + "rate thích nghi là điều kiện để MLP sâu học tốt; còn giữa các optimizer thích nghi, khác biệt nhỏ hơn nhiều so với "
    + "khác biệt do regularization.")
  );
  out.push(H2("7.2. Residual connection (E6)"));
  if (!e6) return [...out, PENDING("E6")];
  out.push(table(["Độ sâu", "Có residual", "Không residual", "Δ (có − không) [t-CI]"], e6.map((r) => {
    const q = pj(r.paired_on_minus_off);
    return [r.depth, num(r.on_mean, 4), num(r.off_mean, 4), `${num(q.mean, 4)} ${ci(q.ci_lo, q.ci_hi)}`];
  }), [1500, 2000, 2000, 3571]),
  caption("Bảng 15. ResNet-MLP width 256, n = 100k, seed 0–2: chỉ bật/tắt skip connection. Nguồn: e6_paired.csv"),
  P(`Không có skip connection, AUC giảm dần khi tăng độ sâu (${e6.map((r) => num(r.off_mean, 4)).join(" → ")}), còn có skip `
    + `connection thì AUC giữ ổn định quanh ${num(e6[1].on_mean, 3)}. Lợi ích của residual chưa có ý nghĩa ở độ sâu 2 nhưng có ý nghĩa ở `
    + "độ sâu 4 và 8 (khoảng 0,004 AUC). Ảnh chụp chuẩn gradient ở epoch đầu (grad_norms.csv) không cho thấy dấu hiệu gradient "
    + "bị triệt tiêu ở lớp đầu khi tắt residual (tỉ lệ chuẩn gradient lớp đầu / lớp cuối ở độ sâu 8 khoảng 0,44 khi tắt so với "
    + "0,37 khi bật), có thể nhờ BatchNorm trong mỗi khối. Một phép đo ở một epoch và hai lớp biên chưa đủ để xác định cơ chế "
    + "của lợi ích residual ở đây."));
  return out;
}

function errorAnalysis() {
  const sm = json(R("results/error_analysis/summary.json"));
  if (!sm) return [PENDING("E10")];
  const sel = sm.selection, M = sm.models;
  const btag = csv(R("results/error_analysis/auc_by_n_btag.csv")).filter((r) => +r.rows > 0);
  const mbb = csv(R("results/error_analysis/auc_by_m_bb.csv"));
  const pt = csv(R("results/error_analysis/auc_by_jet1_pt.csv"));
  const ce = csv(R("results/error_analysis/confident_errors.csv"));
  const cells = csv(R("results/error_analysis/cells.csv"));
  const nm = { tree: "LightGBM", dl: MODEL[sel.models.dl.model], ensemble: "Ensemble 0,5/0,5" };
  const advMbb = mbb.map((r) => +r.auc_dl - +r.auc_tree);
  return [
    P(`Mô hình đại diện được chọn trước khi đọc dự đoán test, chỉ dựa trên clean_val: LightGBM và ${nm.dl} (AUC clean_val trung `
      + `bình ở n = ${fmtN(sel.n)} của ${nm.dl} là ${num(sel.dl_choice_clean_val_mean_auc[sel.models.dl.model], 4)}, so với `
      + `${num(sel.dl_choice_clean_val_mean_auc.mlp, 4)} của MLP), seed 0, n = ${fmtN(sel.n)}; ngưỡng chọn trên clean_val; ensemble `
      + "trung bình xác suất 0,5/0,5 cố định trước. Lựa chọn được commit vào results/frozen/e10_selection.json trước khi phân tích."),
    table(["Mô hình", "AUC clean_test", "AUC test gốc", "Accuracy", "FP", "FN", "ECE"], ["tree", "dl", "ensemble"].map((k) => [
      nm[k], num(M[k].clean_test_auc, 4), num(M[k].test_original_auc, 4), num(M[k].accuracy_at_threshold, 4),
      int(M[k].confusion.fp), int(M[k].confusion.fn), num(M[k].ece, 4)]), [2271, 1300, 1300, 1100, 1100, 1100, 900], { size: 20 }),
    caption(`Bảng 16. Mô hình đại diện trên clean_test (${int(sm.clean_test_rows)} dòng). Nguồn: results/error_analysis/summary.json`),
    P(`${nm.dl} hơn LightGBM ${num(sm.paired_bootstrap_dl_minus_tree.diff, 4)} AUC (CI bootstrap ghép cặp theo dòng `
      + `${ci(sm.paired_bootstrap_dl_minus_tree.ci95[0], sm.paired_bootstrap_dl_minus_tree.ci95[1])}, 1000 lần). Ensemble không vượt `
      + `${nm.dl} (${num(M.ensemble.clean_test_auc, 4)}): khi một mô hình kém hơn rõ rệt, trộn đều 0,5/0,5 kéo kết quả xuống. Cả `
      + "hai mô hình được hiệu chỉnh tốt (ECE dưới 0,02); số lỗi dương tính giả nhiều hơn âm tính giả ở cả hai."),
    table(["Ô", "Số dòng", "Tỉ lệ tín hiệu", "m_bb (median)", "m_wwbb (median)"], cells.map((r) => [
      { ca_hai_dung: "Cả hai đúng", chi_gbdt_dung: "Chỉ LightGBM đúng", chi_dl_dung: `Chỉ ${nm.dl} đúng`, ca_hai_sai: "Cả hai sai" }[r.cell],
      int(r.rows), num(r.signal_ratio, 3), num(r.m_bb_median, 3), num(r.m_wwbb_median, 3)]), [2600, 1500, 1600, 1700, 1671]),
    caption("Bảng 17. Bảng bất đồng 2×2 tại ngưỡng của từng mô hình. Nguồn: cells.csv"),
    P(`Hai mô hình đồng ý ở ${num(100 * (+cells[0].rows + +cells[3].rows) / sm.clean_test_rows, 1)}% số dòng. Trong phần bất đồng, `
      + `${nm.dl} đúng riêng ${int(cells[2].rows)} dòng so với ${int(cells[1].rows)} của LightGBM. Nhóm cả hai cùng sai `
      + `(${num(100 * +cells[3].rows / sm.clean_test_rows, 1)}%) có tỉ lệ tín hiệu ${num(cells[3].signal_ratio, 2)}, thấp hơn tập chung, và median `
      + "m_bb gần các nhóm khác; điều này gợi ý một vùng khó cho cả hai mô hình được chọn, nhưng với một seed và một cặp mô "
      + "hình, không đủ để kết luận vùng này không thể tách được."),
    table(["Số jet có b-tag", "Số dòng", "Tỉ lệ tín hiệu", "AUC LightGBM", `AUC ${nm.dl}`], btag.map((r) => [
      String(Math.round(+r.lo + 0.5)), int(r.rows), num(r.signal_ratio, 3), num(r.auc_tree, 4), num(r.auc_dl, 4)]),
    [2000, 1700, 1700, 1835, 1836]),
    caption("Bảng 18. AUC theo số jet có b-tag (jet*_btag > 0,5). Nguồn: auc_by_n_btag.csv"),
    P(`Theo decile của m_bb, ${nm.dl} hơn LightGBM ở cả 10 decile (từ ${num(Math.min(...advMbb), 3)} đến ${num(Math.max(...advMbb), 3)} AUC). `
      + `Cả hai mô hình tốt nhất quanh vùng m_bb ${num(mbb[5].lo, 2)}–${num(mbb[5].hi, 2)} (tỉ lệ tín hiệu ${num(mbb[5].signal_ratio, 2)}; giá trị đã `
      + "chuẩn hóa, nhiều khả năng ứng với đỉnh khối lượng của cặp b-jet từ boson Higgs) và kém hơn ở hai đầu. Lợi thế của DL tăng theo số jet có b-tag (Bảng 18) "
      + `và lớn nhất khi pT của jet dẫn đầu thấp (${num(+pt[0].auc_dl - +pt[0].auc_tree, 3)} ở decile thấp nhất so với `
      + `${num(+pt[9].auc_dl - +pt[9].auc_tree, 3)} ở decile cao nhất): DL khai thác tốt hơn các sự kiện khó, nơi tín hiệu phải suy ra `
      + "từ tổ hợp nhiều đặc trưng low-level."),
    P(`Các lỗi tự tin cao nhất (1% lỗi xa ngưỡng nhất, ${ce.map((r) => `${r.rows} dòng với ${r.model === "tree" ? "LightGBM" : nm.dl}`).join(", ")}) `
      + `gần như toàn là nền bị dự đoán là tín hiệu (tỉ lệ tín hiệu thật ${ce.map((r) => num(r.true_signal_ratio, 3)).join(" và ")}): `
      + "cả hai mô hình gán xác suất tín hiệu rất cao cho một số sự kiện nền. Phân tích hiện tại chỉ mô tả các lỗi này cho hai "
      + "mô hình được chọn; chưa có phép đo (ví dụ nhiều seed, mô hình khác) để xác định chúng bất khả phân tách."),
  ];
}

add(H1("7. Ablation"), ...ablation());
add(H1("8. Phân tích lỗi (E10)"), ...errorAnalysis());

// 9-11
add(H1("9. Thảo luận"),
  P([B("Q1. "), "Tree-based ML và DL khác nhau chủ yếu ở hiệu quả mẫu và khả năng mở rộng. LightGBM học nhanh từ ít dữ liệu "
    + "nhưng tăng chậm theo n; MLP và ResNet-MLP cần nhiều dữ liệu hơn hẳn (ở 1k ngang Logistic Regression) nhưng tiếp tục "
    + "cải thiện đều theo log n. Điểm giao nhau nằm trong khoảng vài chục nghìn mẫu (khoảng 30k với ResNet-MLP, 47k với "
    + "MLP). Ở n lớn, ưu thế của DL ổn định ở mức khoảng 0,015 AUC nhưng phải trả giá bằng thời gian huấn luyện dài hơn (MLP "
    + "4,6–10,4 lần, ResNet-MLP 1,8–4,1 lần ở 1M–3M) trên cùng phần cứng, và ở 3M cả hai họ mô hình đều chạm giới hạn ngân sách huấn luyện nên không thể ngoại suy xa hơn."]),
  P([B("Q2. "), "DL phụ thuộc vào feature engineering theo miền ít hơn tree-based, và mức phụ thuộc giảm theo n: ở 1M, bỏ 7 "
    + "đặc trưng high-level làm MLP mất khoảng 0,033 AUC so với 0,070 của LightGBM, và MLP chỉ dùng low-level (0,823) đạt AUC "
    + "gần bằng LightGBM dùng đủ 28 đặc trưng (0,840) chứ chưa vượt. Linear probe theo protocol đã khóa không xác nhận MLP tự "
    + "học được thông tin high-level (H4); phân tích độ nhạy hậu nghiệm chỉ gợi ý thông tin về m_bb được giữ lại. Vì vậy ở "
    + "n ≤ 1M, đặc trưng thiết kế thủ công vẫn còn giá trị cho cả DL. Với FE chung (tiền xử lý), DL lại nhạy hơn: ở 10k, biên "
    + "độ AUC của MLP qua 3 pipeline lớn hơn của LightGBM khoảng 0,027; mức chênh này giảm mạnh ở 100k."]),
  P("Ablation cho thấy với MLP trên dữ liệu bảng, regularization bằng dropout và optimizer có momentum hoặc learning rate "
    + "thích nghi quan trọng hơn lựa chọn cụ thể giữa Adam, RMSprop và AdamW; residual connection có ích nhỏ nhưng có ý nghĩa "
    + "từ độ sâu 4. Phân tích lỗi cho thấy DL vượt GBDT đều trên mọi vùng m_bb, rõ hơn ở các sự kiện có nhiều b-tag và pT "
    + "thấp; khoảng 18% sự kiện bị cả hai mô hình được chọn cùng phân loại sai."),
  H1("10. Hạn chế"),
  bullet("Dữ liệu mô phỏng Monte Carlo; kết luận chỉ áp dụng cho phân phối này và cho một benchmark."),
  bullet("Phạm vi bị cắt (mục 4.6): không có n = 10M, ablation ở n = 100k, E7 chỉ ở 10k/100k, H3 dựa trên 3 mức n, "
    + "không có FT-Transformer."),
  bullet("So sánh dưới ngân sách huấn luyện cố định: DL tối đa 30 epoch khi n > 1M, LightGBM tối đa 5000 vòng; ở n lớn "
    + "các giới hạn này có thể ràng buộc (số run chạm giới hạn được báo trong các bảng)."),
  bullet("Hai nhóm tuning MLP ở n = 1M dùng 12/16 và 14/16 trial; tuning chỉ dùng một seed."),
  bullet("Với 3 seed, các kết luận dựa trên CI theo seed mang tính thăm dò."),
  bullet("DL chạy trên MPS, không tất định so với CPU (|ΔAUC| cỡ 10⁻³); mọi run so sánh với nhau dùng cùng thiết bị."),
  bullet("Thời gian đo trên một máy M2 có các ứng dụng khác chạy song song; dùng để so sánh tương đối."),
  bullet("E9: H4 được quyết định theo protocol đã khóa (không xác nhận). Đối chứng encoder ngẫu nhiên ở seed 1 bị ảnh hưởng "
    + "bởi các đơn vị ReLU gần như không kích hoạt; quy tắc lọc 0,1% được đặt ra sau khi thấy kết quả nên chỉ báo như phân tích "
    + "độ nhạy hậu nghiệm (mục 6.2). Một protocol có bước lọc khóa trước, chạy trên seed mới, là việc nên làm tiếp."),
  bullet("Ablation weight decay không có tác dụng vì giá trị tuned quá nhỏ so với độ phân giải float32 (mục 7.1); E4s trùng "
    + "E4 vì tuning lại chọn cùng cấu hình."),
  bullet("Phân tích lỗi dùng một seed (seed 0) và một cặp mô hình ở n = 3M."),
  bullet("Tuning E2 chạy trên GPU (Colab), các thực nghiệm khác trên MPS; siêu tham số được dùng nguyên giá trị đã chọn."),
  H1("11. Kết luận"),
  P("Trên HIGGS, câu trả lời cho câu hỏi ML hay DL phụ thuộc vào lượng dữ liệu. Với dưới khoảng 30–50 nghìn mẫu, "
    + "LightGBM cho AUC cao hơn với chi phí thấp; từ khoảng 100 nghìn mẫu trở lên, MLP và ResNet-MLP huấn luyện từ đầu "
    + "vượt LightGBM và giữ ưu thế khoảng 0,015 AUC đến 3 triệu mẫu, đổi lại thời gian huấn luyện dài hơn (MLP 4,6–10,4 lần, "
    + "ResNet-MLP 1,8–4,1 lần). "
    + "DL ít phụ thuộc vào đặc trưng thiết kế thủ công hơn và mức phụ thuộc giảm khi có thêm dữ liệu, nhưng nhạy hơn với "
    + "tiền xử lý đầu vào ở quy mô nhỏ. Các kết luận dựa trên 3 seed được gắn nhãn thăm dò và đều trong khuôn khổ ngân "
    + "sách huấn luyện cố định đã mô tả."),
);

// Phan cong: cong viec DUOC GIAO cho tung thanh vien. Truong nhom thuc hien toan bo phan chuyen mon; ba thanh vien
// con lai duoc giao cac viec kiem tra / doc soat / chuan bi van dap that, thuc hien truoc khi nop.
function roleTable(rows) {
  const widths = [2000, 1450, 5621];
  const txt = (t, o = {}) => run(t, { size: 22, ...o });
  const cellP = (children, extra = {}) => new Paragraph({ spacing: { after: 40, line: 260 }, children, ...extra });
  const cell = (children, w, head) => new TableCell({
    width: { size: w, type: WidthType.DXA }, margins: { top: 60, bottom: 60, left: 100, right: 100 },
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E6E1" } : undefined, children });
  const head = new TableRow({ tableHeader: true, children: ["Thành viên", "MSSV", "Vai trò và công việc"].map((h, i) =>
    cell([cellP([txt(h, { bold: true })], { alignment: AlignmentType.CENTER })], widths[i], true)) });
  const body = rows.map(([name, id, role, items]) => new TableRow({ cantSplit: true, children: [
    cell([cellP([txt(name)])], widths[0]),
    cell([cellP([txt(id)], { alignment: AlignmentType.CENTER })], widths[1]),
    cell([cellP([txt(role, { bold: true })]), ...items.map((it) => cellP([txt(it)],
      { numbering: { reference: "bullets", level: 0 } }))], widths[2]),
  ] }));
  return new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
    rows: [head, ...body] });
}
add(H1("Phân công công việc"),
  roleTable([
    ["Đỗ Tuấn Đạt", "23174600041", "Trưởng nhóm, bao quát toàn bộ dự án", [
      "Xác định câu hỏi nghiên cứu Q1, Q2; đặt và khóa trước giả thuyết H1–H5, quy tắc quyết định và ma trận thực nghiệm E0–E10.",
      "Dữ liệu: tải và xác minh SHA256 bộ HIGGS 11 triệu dòng; audit dòng trùng, xây dựng clean_val/clean_test; EDA.",
      "Cài đặt: MLP và ResNet-MLP bằng PyTorch; pipeline LightGBM, Random Forest, Logistic Regression; runner thực nghiệm, "
        + "cơ chế lưu vết (config hash, commit, fingerprint) và bộ kiểm thử tự động.",
      "Huấn luyện: tuning E2 trên Google Colab (146/152 trial hoàn tất); chạy và nghiệm thu 390 run E3–E8 trên máy M2.",
      "Phân tích: kiểm định thống kê H1–H5, linear probe E9, phân tích lỗi E10, vẽ hình và lập bảng.",
      "Viết báo cáo, quản lý kho mã nguồn GitHub; giao việc và tổng hợp kết quả kiểm tra của các thành viên.",
    ]],
    ["Phạm Minh Tú", "23174600120", "Kiểm tra tái lập độc lập", [
      "Dựng lại môi trường từ kho GitHub trên máy riêng; chạy bộ kiểm thử tự động.",
      "Chạy lại pipeline dữ liệu (tải, kiểm SHA256, tiền xử lý, tập đánh giá sạch) và các run E3 ở n = 10k "
        + "(LightGBM, MLP, seed 0) trên máy riêng; đối chiếu AUC với kết quả của nhóm.",
      "Dựng lại hình và báo cáo từ kết quả trong kho (scripts/make_figures.py, report/build_report.js), đối chiếu với bản nộp.",
    ]],
    ["Nguyễn Huy Hoàng", "23174600010", "Kiểm định số liệu", [
      "Đối chiếu toàn bộ số liệu trong các bảng, Tóm tắt và Kết luận với các file kết quả (results/analysis, "
        + "results/error_analysis, results/probe).",
      "Kiểm tra lại các đại lượng dẫn xuất (ΔAUC, ΔFE, tỉ lệ chi phí, tỉ lệ phần trăm) và tính nhất quán giữa hình, "
        + "bảng và phần diễn giải ở mục 5–8.",
    ]],
    ["Lê Khắc Dương", "23174600094", "Biên tập báo cáo", [
      "Đọc soát và biên tập toàn bộ báo cáo: chính tả, câu chữ, thống nhất thuật ngữ Anh–Việt.",
      "Kiểm tra định dạng: mục lục, đánh số và chú thích nguồn của bảng, hình; danh mục tài liệu tham khảo.",
      "Tổng hợp góp ý của các thành viên thành danh sách chỉnh sửa cho bản cuối.",
    ]],
  ]),
  caption("Bảng 19. Phân công công việc"),
);

// Tai lieu tham khao, phu luc
add(H1("Tài liệu tham khảo"),
  P("[1] Whiteson, D. (2014). HIGGS [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5V312"),
  P("[2] Baldi, P., Sadowski, P., Whiteson, D. (2014). Searching for exotic particles in high-energy physics with deep "
    + "learning. Nature Communications."),
  P("[3] Tài liệu học phần Học sâu: Bài 1–4 (Giới thiệu học sâu; Linear và Softmax Regression; Multilayer Perceptron; "
    + "Optimization)."),
  P("[4] Thư viện: PyTorch 2.14.1, LightGBM 4.7.0, scikit-learn 1.9.1, NumPy 2.5.4 (requirements.txt)."),
  H1("Phụ lục A. Tái lập"),
  P("Mã nguồn, cấu hình, kết quả và nhật ký nằm trong kho Git của dự án: https://github.com/tdat17a1/BTL_Chu_de_7_Nhom5. "
    + "Các mã commit ghi trong file kết quả (trường git_head) là mã trước khi lịch sử Git được chỉnh lại; bảng đối chiếu "
    + "sang mã hiện tại (cùng mã nguồn) nằm ở docs/COMMIT_MAP.md. Các bước chính:"),
  bullet("Dữ liệu: scripts/prepare_data.py, scripts/check_leakage.py (audit), kiểm SHA256 trong data/processed/checksums.json."),
  bullet("Tuning E2 (Colab): notebooks/colab_e2.ipynb ở commit 002b3e8 (mã cũ 94574c9); nghiệm thu scripts/check_complete.py --config-commit; gộp scripts/aggregate_tuning.py."),
  bullet("E3–E8: scripts/run_experiment.py --experiment EX ở commit 6afb09c (mã cũ 82bd1ab); nghiệm thu check_complete."),
  bullet("Phân tích: scripts/analyze_results.py, scripts/make_figures.py, scripts/run_probe.py, scripts/freeze_e10.py, scripts/run_error_analysis.py."),
  bullet("Báo cáo: node report/build_report.js."),
  H1("Phụ lục B. Siêu tham số đã chọn"),
  table(["Mô hình", "F", "Anchor", "Siêu tham số"],
    (e2 || []).map((r) => {
      const t = json(R("results/tuning", r.model, r.feature_set, `n${r.anchor}.json`));
      const hp = Object.entries(t.best.hp).map(([k, v]) => `${k} = ${typeof v === "number" && !Number.isInteger(v)
        ? Number(v.toPrecision(3)).toString().replace(".", ",") : v}`).join("; ");
      return [MODEL[r.model], r.feature_set, fmtN(+r.anchor), hp];
    }), [1900, 600, 900, 5671], { size: 20 }),
  caption("Bảng B1. Cấu hình tốt nhất mỗi nhóm tuning (nguồn: results/tuning/*/*/n*.json)"),
);

// ------------------------------------------------------------------------------------------------ tai lieu
const heading = (size, before) => ({ run: { font: FONT, size, bold: true },
  paragraph: { spacing: { before, after: 120 }, keepNext: true, keepLines: true } });
const doc = new Document({
  creator: "Nhóm BTL Chủ đề 7", title: "Báo cáo BTL Học sâu — Chủ đề 7",
  styles: {
    default: { document: { run: { font: FONT, size: 26 } },
      heading1: heading(30, 360), heading2: heading(27, 240), heading3: heading(26, 200) },
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "–",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
  features: { updateFields: true },
  sections: [coverSection(), {
    properties: { page: { margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ font: FONT, size: 22, children: [PageNumber.CURRENT] })] })] }) },
    children: body,
  }],
});
const out = R("report", "BaoCao_ChuDe7.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(out, buf);
  console.log(`Da ghi ${path.relative(ROOT, out)}; ket qua doc tu: ${ANALYSIS || "chua co (o vang)"}${DRAFT ? " (BAN NHAP)" : ""}`);
});
