"""Kiem tra module du lieu tren file csv.gz gia nho; test tren du lieu that bi bo qua neu chua co."""

import gzip

import numpy as np
import pytest

from btl7.config import ROOT, load_project_config
from btl7.data import (
    DataValidationError, compare_rows, convert_csv_gz, duplicate_groups, feature_indices, load_processed,
    make_permutation, row_hashes, scan_raw_lines, subset_digest, train_indices,
)

PROCESSED = ROOT / "data" / "processed"


def _write_gz(path, rows):
    with gzip.open(path, "wt", encoding="ascii") as f:
        for r in rows:
            f.write(",".join(f"{v:.18e}" for v in r) + "\n")


def _fake_rows(n, seed=0):
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n, 28)).astype(np.float32).astype(np.float64)
    labels = rng.integers(0, 2, size=(n, 1)).astype(np.float64)
    return np.hstack([labels, feats])


def test_convert_preserves_values_and_row_order(tmp_path):
    rows = _fake_rows(23)
    _write_gz(tmp_path / "raw.csv.gz", rows)
    stats = convert_csv_gz(tmp_path / "raw.csv.gz", tmp_path / "out", expected_rows=23, chunk_rows=5)
    X, y = load_processed(tmp_path / "out")
    assert X.dtype == np.dtype("<f4") and X.shape == (23, 28) and y.dtype == np.uint8
    np.testing.assert_array_equal(X, rows[:, 1:].astype(np.float32))
    np.testing.assert_array_equal(y, rows[:, 0].astype(np.uint8))
    assert stats["rows"] == 23 and stats["float32_cast_max_ulp"] < 0.01


@pytest.mark.parametrize("corrupt, message", [
    (lambda r: r.__setitem__((3, 0), 2.0), "Nhan ngoai"),
    (lambda r: r.__setitem__((4, 7), np.inf), "Inf"),
    (lambda r: r.__setitem__((5, 9), np.nan), "NaN"),
])
def test_convert_rejects_invalid_values(tmp_path, corrupt, message):
    rows = _fake_rows(10)
    corrupt(rows)
    _write_gz(tmp_path / "raw.csv.gz", rows)
    with pytest.raises(DataValidationError, match=message):
        convert_csv_gz(tmp_path / "raw.csv.gz", tmp_path / "out", expected_rows=10, chunk_rows=4)


def test_convert_rejects_wrong_field_count_and_row_count(tmp_path):
    rows = _fake_rows(6)
    path = tmp_path / "raw.csv.gz"
    with gzip.open(path, "wt", encoding="ascii") as f:
        for i, r in enumerate(rows):
            vals = list(r) + ([1.0] if i == 2 else [])      # dong 2 thua mot truong
            f.write(",".join(f"{v:.18e}" for v in vals) + "\n")
    with pytest.raises(Exception):
        convert_csv_gz(path, tmp_path / "out", expected_rows=6)
    short = tmp_path / "short.csv.gz"
    _write_gz(short, [r[:-1] for r in rows])                  # moi dong thieu mot truong -> NaN
    with pytest.raises(DataValidationError):
        convert_csv_gz(short, tmp_path / "o2", expected_rows=6)
    _write_gz(tmp_path / "ok.csv.gz", rows)
    with pytest.raises(DataValidationError, match="ky vong"):
        convert_csv_gz(tmp_path / "ok.csv.gz", tmp_path / "o3", expected_rows=7)


def test_independent_raw_scan_detects_corrupted_processed_value(tmp_path):
    rows = _fake_rows(12)
    _write_gz(tmp_path / "raw.csv.gz", rows)
    convert_csv_gz(tmp_path / "raw.csv.gz", tmp_path / "out", expected_rows=12)
    scan = scan_raw_lines(tmp_path / "raw.csv.gz", [0, 5, 11])
    assert scan["n_lines"] == 12 and not scan["bad_field_lines"]
    X, y = load_processed(tmp_path / "out")
    assert compare_rows(scan["rows"], X, y) == []
    Xw = np.array(X)
    Xw[5, 3] += 1.0
    assert compare_rows(scan["rows"], Xw, y) == [5]


def test_duplicate_detection_is_exact():
    X = np.random.default_rng(1).normal(size=(50, 28)).astype("<f4")
    X[40] = X[3]
    X[41] = X[3]
    X[10] = X[20]
    groups = duplicate_groups(row_hashes(X, chunk_rows=7), X)
    assert sorted(g.tolist() for g in groups) == [[3, 40, 41], [10, 20]]


def test_permutation_gives_nested_subsets_and_stable_digest(tmp_path):
    perm = make_permutation(0, 1000)
    assert perm.dtype == np.int32 and np.array_equal(np.sort(perm), np.arange(1000))
    np.save(tmp_path / "perm_seed0.npy", perm)
    small, large = train_indices(10, 0, tmp_path), train_indices(100, 0, tmp_path)
    assert np.array_equal(large[:10], small)
    assert subset_digest(small) == subset_digest(small[::-1])
    assert np.array_equal(make_permutation(0, 1000), perm) and not np.array_equal(make_permutation(1, 1000), perm)


def test_feature_indices_follow_config_order():
    project = load_project_config()
    assert feature_indices("low", project) == list(range(21))
    assert feature_indices("high", project) == list(range(21, 28))
    assert 25 not in feature_indices("all_minus:m_bb", project)


@pytest.mark.skipif(not (PROCESSED / "X.npy").exists(), reason="du lieu that chua duoc chuan bi")
def test_real_processed_data_schema():
    project = load_project_config()
    X, y = load_processed(PROCESSED)
    assert X.dtype == np.dtype("<f4") and X.shape == (project["dataset"]["expected_rows"], 28)
    assert y.dtype == np.uint8 and y.shape == (project["dataset"]["expected_rows"],)
    assert set(np.unique(np.asarray(y[:1_000_000])).tolist()) <= {0, 1}


def test_cast_metric_flags_source_with_more_than_float32_precision(tmp_path):
    rng = np.random.default_rng(2)
    rows = np.hstack([rng.integers(0, 2, size=(200, 1)).astype(np.float64), rng.normal(size=(200, 28))])
    _write_gz(tmp_path / "raw.csv.gz", rows)
    stats = convert_csv_gz(tmp_path / "raw.csv.gz", tmp_path / "out", expected_rows=200)
    assert stats["float32_cast_max_ulp"] > 0.25


def test_convert_and_scan_accept_uncompressed_csv(tmp_path):
    rows = _fake_rows(9)
    with open(tmp_path / "raw.csv", "w", encoding="ascii") as f:
        for r in rows:
            f.write(",".join(f"{v:.18e}" for v in r) + "\n")
    convert_csv_gz(tmp_path / "raw.csv", tmp_path / "out", expected_rows=9)
    X, y = load_processed(tmp_path / "out")
    np.testing.assert_array_equal(X, rows[:, 1:].astype(np.float32))
    scan = scan_raw_lines(tmp_path / "raw.csv", [0, 8])
    assert scan["n_lines"] == 9 and compare_rows(scan["rows"], X, y) == []


# ---- R4-H1: xac minh file raw voi gia tri tham chieu -------------------------------------------
def _dataset_ref(path, compressed):
    from btl7.data import sha256_file
    size, digest = path.stat().st_size, sha256_file(path)
    if compressed:
        return {"raw_bytes": size, "raw_sha256": digest, "raw_uncompressed_bytes": None, "raw_uncompressed_sha256": None}
    return {"raw_bytes": None, "raw_sha256": None, "raw_uncompressed_bytes": size, "raw_uncompressed_sha256": digest}


@pytest.mark.parametrize("compressed", [True, False])
def test_verify_raw_file_rejects_same_size_different_content(tmp_path, compressed):
    from btl7.data import verify_raw_file
    name = "HIGGS.csv.gz" if compressed else "HIGGS.csv"
    good = tmp_path / "good" / name
    good.parent.mkdir()
    good.write_bytes(b"0123456789abcdef")
    ref = _dataset_ref(good, compressed)
    assert verify_raw_file(good, ref)["verified"]
    bad = tmp_path / "bad" / name
    bad.parent.mkdir()
    bad.write_bytes(b"0123456789abcdeX")                 # cung kich thuoc, khac 1 byte
    out = verify_raw_file(bad, ref)
    assert out["size_ok"] and not out["sha_ok"] and not out["verified"]


def test_verify_raw_file_missing_reference_is_not_verified(tmp_path):
    from btl7.data import verify_raw_file
    f = tmp_path / "HIGGS.csv"
    f.write_bytes(b"abc")
    out = verify_raw_file(f, {"raw_bytes": None, "raw_sha256": None, "raw_uncompressed_bytes": 3, "raw_uncompressed_sha256": None})
    assert out["size_ok"] and not out["reference_present"] and not out["verified"]


# ---- R4-M1 / R4-H2: dong trung, mat na sach, nhiem theo n ----------------------------------------
SPLITS = {"train_pool": {"start": 0, "stop": 12}, "val": {"start": 12, "stop": 16}, "test": {"start": 16, "stop": 20}}


def _dup_fixture():
    X = np.random.default_rng(3).normal(size=(20, 28)).astype("<f4")
    y = np.zeros(20, dtype=np.uint8)
    X[1] = X[0]                                  # cap trong train_pool
    X[12] = X[2]; X[16] = X[2]                   # bo ba train-val-test
    X[17] = X[13]                                # cap val-test
    X[19] = X[18]                                # cap chi trong test
    X[4] = X[3]; y[4] = 1                        # cap trong train_pool, nhan mau thuan
    groups = duplicate_groups(row_hashes(X), X)
    return X, y, groups


def test_duplicate_summary_counts_every_case():
    from btl7.data import duplicate_summary
    _, y, groups = _dup_fixture()
    s = duplicate_summary(groups, y, SPLITS)
    assert s["groups"] == 5 and s["group_size_counts"] == {"2": 4, "3": 1} and s["duplicate_rows_total"] == 11
    assert s["conflicting_label_groups"] == 1 and s["duplicate_label_counts_by_group"] == {"0": 4, "1": 0}
    assert s["cross_split_groups"] == 2 and s["within_split_groups"] == {"train_pool": 2, "val": 0, "test": 1}
    assert s["test_rows_with_train_duplicate"]["count"] == 1          # dong 16
    assert s["test_rows_with_train_or_val_duplicate"]["count"] == 2   # dong 16, 17
    assert s["val_rows_with_train_duplicate"]["count"] == 1           # dong 12
    assert s["train_rows_in_within_train_groups"] == {"count": 4, "denominator": 12, "percent": round(100 * 4 / 12, 4)}


def test_clean_masks_follow_locked_definition():
    from btl7.data import clean_eval_indices
    X, _, groups = _dup_fixture()
    clean_val, clean_test = clean_eval_indices(groups, SPLITS)
    assert clean_val.tolist() == [13, 14, 15]          # 12 trung train_pool; 13 chi trung test -> giu
    assert clean_test.tolist() == [18, 19]             # 16 trung train, 17 trung val; 18-19 chi trung nhau trong test -> giu
    train_h = set(row_hashes(X[:12]).tolist())
    assert not set(row_hashes(X[clean_val]).tolist()) & train_h
    assert not set(row_hashes(X[clean_test]).tolist()) & (train_h | set(row_hashes(X[12:16]).tolist()))


def test_contamination_grows_with_nested_train_prefix():
    from btl7.data import test_contamination_by_n
    _, _, groups = _dup_fixture()
    perm = np.array([5, 6, 7, 2, 8, 9, 10, 11, 0, 1, 3, 4])    # dong train 2 (ban sao cua test 16) o vi tri 3
    counts = test_contamination_by_n(groups, SPLITS, perm, [3, 4, 12])
    assert counts == {3: 0, 4: 1, 12: 1}
