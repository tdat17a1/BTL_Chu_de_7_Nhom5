"""Kiem tra du lieu va leakage (PROJECT_SPEC muc 9, 9.1) -> results/data_audit/{audit_report.json, feature_stats.csv,
eval_sets.json, test_contamination_by_n.csv}. feature_stats.csv la thong ke QA TOAN TAP (khong phai EDA train-only).

Dung: python -I scripts/check_leakage.py
Kiem tra HARD that bai -> exit 1. Kiem tra WARN chi duoc bao cao de nguoi review danh gia.
"""

import csv
import json
import sys
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from btl7.config import CANONICAL_FEATURES, ROOT, feature_schema_digest, load_project_config
from btl7.data import (
    N_FEATURES, clean_eval_indices, compare_rows, duplicate_groups, duplicate_summary, load_processed, raw_file_path,
    scan_raw_lines, sha256_file, subset_digest, test_contamination_by_n, verify_raw_file,
)

SAMPLE_STEP = 11          # mau he thong ~1M dong cho thong ke va Spearman
RHO_WARN = 0.01


def main() -> None:
    project = load_project_config()
    ds = project["dataset"]
    raw_path = raw_file_path(project, ROOT)
    proc = ROOT / project["paths"]["processed_dir"]
    out_dir = ROOT / "results" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    names = project["features"]["low_level"] + project["features"]["high_level"]
    n_rows = ds["expected_rows"]
    checks = []

    def record(name, ok, level, detail):
        checks.append({"check": name, "status": "PASS" if ok else ("FAIL" if level == "hard" else "WARN"),
                       "level": level, "detail": detail})
        print(f"[{checks[-1]['status']:4s}] {name}: {detail}", flush=True)

    X, y = load_processed(proc)

    # 0. Danh tinh nguon (cong nghiem thu GD1): kich thuoc + sha256 khop tham chieu trong config
    source = verify_raw_file(raw_path, ds)
    record("danh tinh nguon: raw khop kich thuoc + sha256 tham chieu", source["verified"], "hard",
           f"{source['file']}: size_ok={source['size_ok']}, reference_present={source['reference_present']}, "
           f"sha_ok={source['sha_ok']} ({source['sha256'][:16]}... vs {str(source['expected_sha256'])[:16]}...)")

    # 1. Schema processed
    record("X dtype/shape", X.dtype == np.dtype("<f4") and X.shape == (n_rows, N_FEATURES), "hard",
           f"dtype={X.dtype.str}, shape={X.shape}")
    record("y dtype/shape", y.dtype == np.uint8 and y.shape == (n_rows,), "hard", f"dtype={y.dtype}, shape={y.shape}")
    labels = np.unique(np.asarray(y))
    record("label domain {0,1}", set(labels.tolist()) <= {0, 1}, "hard", f"unique={labels.tolist()}")
    finite = all(np.isfinite(np.asarray(X[i:i + 1_000_000])).all() for i in range(0, n_rows, 1_000_000))
    record("X finite (khong NaN/Inf)", finite, "hard", f"quet toan bo {n_rows} dong")

    # 2. Raw: dem dong, so truong, so khop chinh xac raw vs processed
    audit_cfg = project["data_audit"]
    fixed = audit_cfg["raw_vs_processed_fixed_rows"]
    n_rand = audit_cfg["raw_vs_processed_random_rows"]
    rand = np.random.default_rng(project["seeds"]["tune"]).choice(n_rows, size=n_rand, replace=False)
    targets = sorted(set(fixed) | set(int(i) for i in rand))
    print("Quet raw (parser doc lap) ...", flush=True)
    scan = scan_raw_lines(raw_path, targets)
    record("raw so dong", scan["n_lines"] == n_rows, "hard", f"{scan['n_lines']} dong")
    record("raw moi dong 29 truong", not scan["bad_field_lines"], "hard", f"dong loi dau tien: {scan['bad_field_lines']}")
    mism = compare_rows(scan["rows"], X, y)
    record("raw == processed tai dong kiem", not mism and len(scan["rows"]) == len(targets), "hard",
           f"{len(targets)} dong ({len(fixed)} co dinh + {n_rand} ngau nhien seed {project['seeds']['tune']}); lech: {mism[:10]}")

    # 3. Split
    sp = {k: project["splits"][k] for k in ("train_pool", "val", "test")}
    ranges = sorted((v["start"], v["stop"]) for v in sp.values())
    contiguous = ranges[0][0] == 0 and ranges[-1][1] == n_rows and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    record("split roi nhau va phu kin [0, N)", contiguous, "hard", json.dumps(sp))
    edges = {sp["test"]["start"], sp["test"]["stop"] - 1}
    test_rows = project["dataset"]["test_rows"]
    record(f"test = {test_rows} dong cuoi cua raw",
           sp["test"]["stop"] == n_rows and sp["test"]["stop"] - sp["test"]["start"] == test_rows
           and edges <= set(scan["rows"]) and not (edges & set(mism)),
           "hard", f"dong {sorted(edges)} cua raw khop processed; khong co hoan vi truoc khi ghi")

    # 4. Hoan vi tap con
    pool = sp["train_pool"]["stop"] - sp["train_pool"]["start"]
    meta = json.loads((proc / "metadata.json").read_text(encoding="utf-8"))
    schema_ok = (tuple(meta["feature_names"]) == CANONICAL_FEATURES
                 and meta.get("feature_schema_sha256") == feature_schema_digest())
    record("schema 28 cot (ten + thu tu) khop schema chuan", schema_ok, "hard",
           f"feature_schema_sha256 = {meta.get('feature_schema_sha256', 'thieu')[:16]}... (chuan {feature_schema_digest()[:16]}...)")
    for s in meta["permutation_seeds"]:
        p = np.load(proc / f"perm_seed{s}.npy")
        record(f"perm_seed{s} la hoan vi cua train_pool", p.dtype == np.int32 and np.array_equal(np.sort(p), np.arange(pool)),
               "hard", f"dtype={p.dtype}, size={p.size}; chi so trong [0, {pool})")

    # 5. Checksums
    sums = json.loads((proc / "checksums.json").read_text(encoding="utf-8"))
    bad = [f for f, h in sums.items() if sha256_file(ROOT / "data" / f if f.startswith("raw/") else proc / f) != h]
    record("sha256 khop checksums.json", not bad, "hard", f"{len(sums)} file; lech: {bad}")

    # 6. Dong trung (dac trung giong het)
    print("Tim dong trung ...", flush=True)
    hashes = np.load(proc / "row_hash.npy")
    groups = duplicate_groups(hashes, X)
    dup = duplicate_summary(groups, y, sp)
    record("dong trung giua cac split", dup["cross_split_groups"] == 0, "warn",
           f"{dup['cross_split_groups']} nhom; test co ban sao trong train_pool: {dup['test_rows_with_train_duplicate']}")
    record("dong trung trong cung split", sum(dup["within_split_groups"].values()) == 0, "warn",
           f"tong {dup['groups']} nhom ({dup['duplicate_rows_total']} dong); theo split: {dup['within_split_groups']}; "
           f"nhan mau thuan: {dup['conflicting_label_groups']} nhom")

    # 6b. Mat na danh gia sach (eval_sets): dung dinh nghia, va sach theo kiem tra doc lap bang hash
    clean_val, clean_test = np.load(proc / "clean_val_idx.npy"), np.load(proc / "clean_test_idx.npy")
    exp_val, exp_test = clean_eval_indices(groups, sp)
    record("mat na sach khop dinh nghia (tinh lai tu nhom trung)",
           np.array_equal(clean_val, exp_val) and np.array_equal(clean_test, exp_test), "hard",
           f"clean_val={clean_val.size}, clean_test={clean_test.size}")
    h_tr = hashes[sp["train_pool"]["start"]:sp["train_pool"]["stop"]]
    h_va = hashes[sp["val"]["start"]:sp["val"]["stop"]]
    # hash bang nhau la dieu kien CAN cua bytes bang nhau -> khong trung hash thi chac chan khong trung dac trung
    val_leak = int(np.isin(hashes[clean_val], h_tr).sum())
    test_leak = int(np.isin(hashes[clean_test], np.concatenate([h_tr, h_va])).sum())
    record("clean_val khong trung train_pool; clean_test khong trung train_pool/val", val_leak == 0 and test_leak == 0, "hard",
           f"dong clean_val co hash trong train_pool: {val_leak}; dong clean_test co hash trong train_pool/val: {test_leak}")
    yy_all = np.asarray(y)

    def describe(idx, fname):
        lab = yy_all[idx]
        return {"file": fname, "rows": int(idx.size), "label_counts": {"0": int((lab == 0).sum()), "1": int((lab == 1).sum())},
                "signal_ratio": round(float(lab.mean()), 6), "sha256": sha256_file(proc / fname) if fname else None,
                "index_digest": subset_digest(idx)}

    eval_sets = {
        "definition": project["eval_sets"]["definition"],
        "val_original": describe(np.arange(sp["val"]["start"], sp["val"]["stop"]), None),
        "test_original": describe(np.arange(sp["test"]["start"], sp["test"]["stop"]), None),
        "clean_val": describe(clean_val, "clean_val_idx.npy"),
        "clean_test": describe(clean_test, "clean_test_idx.npy"),
    }
    (out_dir / "eval_sets.json").write_text(json.dumps(eval_sets, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6c. Muc nhiem test goc theo (n, seed) cua tap train long nhau
    with open(out_dir / "test_contamination_by_n.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "n", "test_rows_with_duplicate_in_train_subset", "test_rows", "percent"])
        seeds = sorted(set(project["seeds"]["eval_small"]) | set(project["seeds"]["eval_large"]))
        for s in seeds:
            counts = test_contamination_by_n(groups, sp, np.load(proc / f"perm_seed{s}.npy"), project["train_sizes"])
            for n, k in counts.items():
                w.writerow([s, n, k, test_rows, f"{100 * k / test_rows:.4f}"])

    # 7. Thu tu dong, cot ID/thoi gian, can bang nhan
    sample_idx = np.arange(0, n_rows, SAMPLE_STEP)
    Xs = np.asarray(X[sample_idx], dtype=np.float64)
    rhos = [float(stats.spearmanr(sample_idx, Xs[:, j]).statistic) for j in range(N_FEATURES)]
    worst = int(np.argmax(np.abs(rhos)))
    record("khong co cot tuong quan voi so thu tu dong (ID/thoi gian)", max(map(abs, rhos)) < RHO_WARN, "warn",
           f"max |Spearman| = {abs(rhos[worst]):.4f} ({names[worst]}), mau {sample_idx.size} dong")
    yy = np.asarray(y, dtype=np.float64)
    lag1 = float(np.corrcoef(yy[:-1], yy[1:])[0, 1])
    record("nhan khong phu thuoc thu tu dong (tu tuong quan lag-1)", abs(lag1) < RHO_WARN, "warn", f"lag-1 = {lag1:.5f}")
    blocks = meta["stats"]["label_ratio_per_block"]
    record("ti le nhan theo khoi 500k on dinh", max(blocks) - min(blocks) < 0.01, "warn",
           f"min={min(blocks):.4f}, max={max(blocks):.4f}, {len(blocks)} khoi")
    split_ratio = {k: float(yy[v["start"]:v["stop"]].mean()) for k, v in sp.items()}

    # 8. Nhat quan thu tu cot (doi chieu mo ta UCI; kiem tra mem)
    st = meta["stats"]
    nonneg = [j for j, n in enumerate(names) if n.endswith(("_pT", "_pt", "_magnitude", "_btag")) or n.startswith("m_")]
    btag = [j for j, n in enumerate(names) if n.endswith("_btag")]
    phi = [j for j, n in enumerate(names) if n.endswith("_phi")]
    n_unique = [int(np.unique(Xs[:, j]).size) for j in range(N_FEATURES)]
    record("cot pT/nang luong/b-tag/khoi luong khong am", all(st["column_min"][j] >= 0 for j in nonneg), "warn",
           {names[j]: round(st["column_min"][j], 4) for j in nonneg})
    record("cot b-tag chi co it gia tri roi rac", all(n_unique[j] <= 5 for j in btag), "warn",
           {names[j]: n_unique[j] for j in btag})
    record("cot phi doi xung quanh 0", all(abs(st["column_mean"][j]) < 0.01 and abs(st["column_min"][j] + st["column_max"][j]) < 0.01
                                           for j in phi), "warn",
           {names[j]: [round(st["column_min"][j], 4), round(st["column_max"][j], 4)] for j in phi})

    with open(out_dir / "feature_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "feature", "group", "mean", "std", "min", "max", "n_unique_sample", "spearman_row_index"])
        for j, n in enumerate(names):
            w.writerow([j, n, "low" if j < 21 else "high", f"{st['column_mean'][j]:.6g}", f"{st['column_std'][j]:.6g}",
                        f"{st['column_min'][j]:.6g}", f"{st['column_max'][j]:.6g}", n_unique[j], f"{rhos[j]:.5f}"])

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": raw_path.name,
        "rows": n_rows,
        "feature_names": list(CANONICAL_FEATURES),
        "feature_schema_sha256": feature_schema_digest(),
        "label_counts": st["label_counts"],
        "label_ratio_by_split": split_ratio,
        "label_ratio_per_block": blocks,
        "float32_cast_max_ulp": st["float32_cast_max_ulp"],
        "source_identity": source,
        "duplicates": {**dup, "examples": [g.tolist() for g in groups[:10]]},
        "eval_sets": {k: v for k, v in eval_sets.items() if k != "definition"},
        "checksums": sums,
        "checks": checks,
        "hard_failures": [c["check"] for c in checks if c["status"] == "FAIL"],
        "warnings": [c["check"] for c in checks if c["status"] == "WARN"],
    }
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nHARD FAIL: {len(report['hard_failures'])} | WARN: {len(report['warnings'])} | bao cao: results/data_audit/audit_report.json")
    sys.exit(1 if report["hard_failures"] else 0)


if __name__ == "__main__":
    main()
