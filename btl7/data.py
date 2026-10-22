"""Du lieu HIGGS: chuyen csv.gz -> memmap, kiem tra bat bien, truy cap split va tap con.

Bat bien theo PROJECT_SPEC muc 9.1 / config.json -> data_audit. Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import gzip
import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

N_FIELDS = 29          # 1 nhan + 28 dac trung
N_FEATURES = 28
X_DTYPE = np.dtype("<f4")
Y_DTYPE = np.dtype("u1")
LABEL_BLOCK = 500_000


class DataValidationError(ValueError):
    """Du lieu vi pham mot bat bien da khoa trong spec."""


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def raw_file_path(project: dict, root: Path) -> Path:
    """File raw dang co: HIGGS.csv.gz (uu tien) hoac HIGGS.csv da giai nen."""
    raw_dir = root / project["paths"]["raw_dir"]
    for name in (project["dataset"]["raw_filename"], project["dataset"]["raw_uncompressed_filename"]):
        if (raw_dir / name).exists():
            return raw_dir / name
    raise FileNotFoundError(f"Khong co file raw trong {raw_dir}")


def _open_text(path: Path):
    return gzip.open(path, "rt", encoding="ascii") if path.suffix == ".gz" else open(path, encoding="ascii")


def convert_csv_gz(raw_path: Path, out_dir: Path, expected_rows: int, chunk_rows: int = 500_000) -> dict:
    """Doc raw (.csv.gz hoac .csv) theo khoi, kiem bat bien tung khoi, ghi X.npy (<f4) va y.npy (u1) dung thu tu dong goc."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X = open_memmap(out_dir / "X.npy", mode="w+", dtype=X_DTYPE, shape=(expected_rows, N_FEATURES))
    y = open_memmap(out_dir / "y.npy", mode="w+", dtype=Y_DTYPE, shape=(expected_rows,))
    s1 = np.zeros(N_FEATURES)
    s2 = np.zeros(N_FEATURES)
    cmin = np.full(N_FEATURES, np.inf)
    cmax = np.full(N_FEATURES, -np.inf)
    cast_ulp_max = 0.0
    row = 0
    with warnings.catch_warnings():
        # Dong thua truong chi sinh ParserWarning khi index_col=False: nang thanh loi.
        warnings.simplefilter("error", pd.errors.ParserWarning)
        reader = pd.read_csv(raw_path, header=None, names=list(range(N_FIELDS)), index_col=False,
                             dtype=np.float64, chunksize=chunk_rows, engine="c",
                             compression="gzip" if raw_path.suffix == ".gz" else None)
        for chunk in reader:
            arr = chunk.to_numpy(dtype=np.float64)
            k = arr.shape[0]
            if row + k > expected_rows:
                raise DataValidationError(f"Nhieu hon {expected_rows} dong")
            label, feats = arr[:, 0], arr[:, 1:]
            if np.isnan(arr).any():
                raise DataValidationError(f"Co NaN hoac dong thieu truong trong khoi bat dau o dong {row}")
            if not np.isin(label, (0.0, 1.0)).all():
                raise DataValidationError(f"Nhan ngoai {{0, 1}} trong khoi bat dau o dong {row}")
            if not np.isfinite(feats).all():
                raise DataValidationError(f"Co Inf trong khoi bat dau o dong {row}")
            f32 = feats.astype(X_DTYPE)
            # Khoang cach (don vi ulp float32) giua gia tri parse float64 va gia tri luu float32:
            # ~0 neu nguon von la float32; ~0.25-0.5 neu nguon co do chinh xac cao hon float32.
            ulp = np.abs(f32.astype(np.float64) - feats) / np.spacing(np.abs(f32)).astype(np.float64)
            cast_ulp_max = max(cast_ulp_max, float(ulp.max()))
            X[row:row + k] = f32
            y[row:row + k] = label.astype(Y_DTYPE)
            s1 += feats.sum(axis=0)
            s2 += (feats ** 2).sum(axis=0)
            cmin = np.minimum(cmin, feats.min(axis=0))
            cmax = np.maximum(cmax, feats.max(axis=0))
            row += k
    if row != expected_rows:
        raise DataValidationError(f"Doc duoc {row} dong, ky vong {expected_rows}")
    X.flush()
    y.flush()
    mean = s1 / row
    blocks = [float(y[i:i + LABEL_BLOCK].mean()) for i in range(0, row, LABEL_BLOCK)]
    return {
        "rows": row,
        "label_counts": {"0": int(row - int(y.sum(dtype=np.int64))), "1": int(y.sum(dtype=np.int64))},
        "label_ratio_per_block": blocks,
        "float32_cast_max_ulp": cast_ulp_max,
        "column_mean": mean.tolist(),
        "column_std": np.sqrt(np.maximum(s2 / row - mean ** 2, 0.0)).tolist(),
        "column_min": cmin.tolist(),
        "column_max": cmax.tolist(),
    }


def scan_raw_lines(raw_path: Path, check_indices) -> dict:
    """Parser doc lap voi pandas: dem dong, kiem 29 truong moi dong, tra ve gia tri tai cac dong can kiem."""
    wanted = set(int(i) for i in check_indices)
    rows, n_lines, bad_lines = {}, 0, []
    with _open_text(raw_path) as f:
        for i, line in enumerate(f):
            fields = line.rstrip("\n").split(",")
            if len(fields) != N_FIELDS and len(bad_lines) < 10:
                bad_lines.append(i)
            if i in wanted:
                rows[i] = [float(v) for v in fields]
            n_lines = i + 1
    return {"n_lines": n_lines, "bad_field_lines": bad_lines, "rows": rows}


def compare_rows(raw_rows: dict, X, y) -> list[int]:
    """Tra ve chi so dong ma processed khac raw (so khop chinh xac float32 / nhan)."""
    mismatched = []
    for i, values in sorted(raw_rows.items()):
        same_x = np.array_equal(np.asarray(values[1:], dtype=X_DTYPE), np.asarray(X[i]))
        if not (same_x and int(values[0]) == int(y[i])):
            mismatched.append(i)
    return mismatched


def row_hashes(X, chunk_rows: int = 1_000_000) -> np.ndarray:
    """blake2b 8 byte cua bytes 28 dac trung tung dong (khong gom nhan), dang uint64."""
    out = np.empty(X.shape[0], dtype=np.uint64)
    for start in range(0, X.shape[0], chunk_rows):
        block = np.ascontiguousarray(X[start:start + chunk_rows]).view(np.uint8).reshape(-1, N_FEATURES * 4)
        digests = b"".join(hashlib.blake2b(r, digest_size=8).digest() for r in block)
        out[start:start + block.shape[0]] = np.frombuffer(digests, dtype="<u8")
    return out


def duplicate_groups(hashes: np.ndarray, X) -> list[np.ndarray]:
    """Nhom chi so dong co dac trung trung khop CHINH XAC (hash trung roi xac minh bang so sanh bytes)."""
    order = np.argsort(hashes, kind="stable")
    sorted_h = hashes[order]
    starts = np.flatnonzero(np.r_[True, sorted_h[1:] != sorted_h[:-1]])
    sizes = np.diff(np.r_[starts, sorted_h.size])
    groups = []
    for s, k in zip(starts[sizes > 1], sizes[sizes > 1]):
        idx = np.sort(order[s:s + k])
        by_bytes: dict[bytes, list[int]] = {}
        for i in idx:
            by_bytes.setdefault(np.asarray(X[i]).tobytes(), []).append(int(i))
        groups.extend(np.array(g) for g in by_bytes.values() if len(g) > 1)
    return groups


def make_permutation(seed: int, pool_size: int) -> np.ndarray:
    """Hoan vi train_pool cua mot seed; tap con kich thuoc n = n phan tu dau (long nhau)."""
    return np.random.default_rng(seed).permutation(pool_size).astype(np.int32)


def subset_digest(indices) -> str:
    """sha256 cua chi so (int64, da sap xep): danh tinh cua tap con trong moi run."""
    return hashlib.sha256(np.sort(np.asarray(indices, dtype=np.int64)).tobytes()).hexdigest()


def load_processed(processed_dir: Path):
    """X (memmap chi doc, <f4) va y (memmap chi doc, u1)."""
    X = np.load(processed_dir / "X.npy", mmap_mode="r")
    y = np.load(processed_dir / "y.npy", mmap_mode="r")
    return X, y


def split_range(name: str, project: dict) -> range:
    s = project["splits"][name]
    return range(s["start"], s["stop"])


def feature_indices(feature_set: str, project: dict) -> list[int]:
    from btl7.config import resolve_feature_set

    order = project["features"]["low_level"] + project["features"]["high_level"]
    return [order.index(f) for f in resolve_feature_set(feature_set, project)]


def train_indices(n: int, seed: int, processed_dir: Path) -> np.ndarray:
    """n chi so dong dau tien cua hoan vi train_pool cua seed (chi so tuyet doi trong X)."""
    perm = np.load(processed_dir / f"perm_seed{seed}.npy", mmap_mode="r")
    if n > perm.size:
        raise ValueError(f"n={n} lon hon train_pool={perm.size}")
    return np.asarray(perm[:n], dtype=np.int64)


def verify_raw_file(path: Path, dataset: dict) -> dict:
    """Doi chieu file raw voi gia tri tham chieu trong config (dung chung cho download va audit).

    .csv.gz -> raw_bytes / raw_sha256 (ban cong bo); .csv -> raw_uncompressed_bytes / raw_uncompressed_sha256
    (sha256 cua `gunzip -c` tren dung ban .gz co raw_sha256). Tra ve dict; khong tu raise.
    """
    compressed = path.suffix == ".gz"
    exp_bytes = dataset["raw_bytes"] if compressed else dataset["raw_uncompressed_bytes"]
    exp_sha = dataset["raw_sha256"] if compressed else dataset["raw_uncompressed_sha256"]
    size = path.stat().st_size
    digest = sha256_file(path)
    return {
        "file": path.name, "kind": "gz" if compressed else "csv",
        "bytes": size, "expected_bytes": exp_bytes, "size_ok": size == exp_bytes,
        "sha256": digest, "expected_sha256": exp_sha,
        "reference_present": exp_sha is not None,
        "sha_ok": exp_sha is not None and digest == exp_sha,
        "verified": size == exp_bytes and exp_sha is not None and digest == exp_sha,
    }


def _split_codes(n_rows: int, splits: dict) -> np.ndarray:
    """Ma split cho tung dong: 0 = train_pool, 1 = val, 2 = test."""
    codes = np.empty(n_rows, dtype=np.int8)
    for code, name in enumerate(("train_pool", "val", "test")):
        codes[splits[name]["start"]:splits[name]["stop"]] = code
    return codes


def duplicate_summary(groups: list[np.ndarray], y, splits: dict) -> dict:
    """So lieu dong trung may doc duoc (moi chi so kem mau so va ti le)."""
    n_rows = splits["test"]["stop"]
    codes = _split_codes(n_rows, splits)
    sizes: dict[str, int] = {}
    label_counts = {"0": 0, "1": 0}
    conflict = cross = 0
    within = {"train_pool": 0, "val": 0, "test": 0}
    test_tr = test_trval = val_tr = train_within = 0
    for g in groups:
        sizes[str(len(g))] = sizes.get(str(len(g)), 0) + 1
        labs = set(np.asarray(y)[g].tolist())
        if len(labs) > 1:
            conflict += 1
        else:
            label_counts[str(labs.pop())] += 1
        c = codes[g]
        n_tr, n_va, n_te = int((c == 0).sum()), int((c == 1).sum()), int((c == 2).sum())
        present = [k for k, v in zip(within, (n_tr, n_va, n_te)) if v]
        if len(present) > 1:
            cross += 1
        else:
            within[present[0]] += 1
        if n_te and n_tr:
            test_tr += n_te
        if n_te and (n_tr or n_va):
            test_trval += n_te
        if n_va and n_tr:
            val_tr += n_va
        if n_tr > 1:
            train_within += n_tr

    def frac(num, den):
        return {"count": num, "denominator": den, "percent": round(100 * num / den, 4)}

    size_of = {k: splits[k]["stop"] - splits[k]["start"] for k in within}
    return {
        "definition": "nhom = cac dong co vector 28 dac trung float32 trung khop chinh xac (hash blake2b roi xac minh bytes)",
        "groups": len(groups),
        "group_size_counts": dict(sorted(sizes.items(), key=lambda kv: int(kv[0]))),
        "duplicate_rows_total": int(sum(len(g) for g in groups)),
        "duplicate_label_counts_by_group": label_counts,
        "conflicting_label_groups": conflict,
        "cross_split_groups": cross,
        "within_split_groups": within,
        "test_rows_with_train_duplicate": frac(test_tr, size_of["test"]),
        "test_rows_with_train_or_val_duplicate": frac(test_trval, size_of["test"]),
        "val_rows_with_train_duplicate": frac(val_tr, size_of["val"]),
        "train_rows_in_within_train_groups": frac(train_within, size_of["train_pool"]),
    }


def clean_eval_indices(groups: list[np.ndarray], splits: dict) -> tuple[np.ndarray, np.ndarray]:
    """clean_val: dong val khong co ban sao o train_pool; clean_test: dong test khong co ban sao o train_pool HOAC val.

    Chi dua vao dac trung va split. Trung chi nam ben trong test (hoac val) KHONG bi loai.
    """
    n_rows = splits["test"]["stop"]
    codes = _split_codes(n_rows, splits)
    drop = np.zeros(n_rows, dtype=bool)
    for g in groups:
        c = codes[g]
        has_tr, has_va = bool((c == 0).any()), bool((c == 1).any())
        if has_tr:
            drop[g[c == 1]] = True
        if has_tr or has_va:
            drop[g[c == 2]] = True
    val = np.arange(splits["val"]["start"], splits["val"]["stop"])
    test = np.arange(splits["test"]["start"], splits["test"]["stop"])
    return val[~drop[val]].astype(np.int32), test[~drop[test]].astype(np.int32)


def test_contamination_by_n(groups: list[np.ndarray], splits: dict, perm: np.ndarray, sizes) -> dict[int, int]:
    """So dong test (goc) co ban sao trong tap train n dong dau cua hoan vi `perm`, voi moi n."""
    rank = np.empty(perm.size, dtype=np.int64)
    rank[perm] = np.arange(perm.size)            # vi tri cua moi dong train_pool trong hoan vi
    t0, v0 = splits["test"]["start"], splits["val"]["start"]
    first_seen = []                              # moi dong test bi nhiem tu n = rank nho nhat + 1
    for g in groups:
        tr, te = g[g < v0], g[g >= t0]
        if tr.size and te.size:
            first_seen.extend([int(rank[tr].min())] * te.size)
    first_seen = np.sort(np.asarray(first_seen, dtype=np.int64))
    return {int(n): int(np.searchsorted(first_seen, n, side="left")) for n in sizes}
