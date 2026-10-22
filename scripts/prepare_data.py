"""Chuyen data/raw/HIGGS.csv.gz -> data/processed/{X.npy, y.npy, perm_seed*.npy, row_hash.npy, metadata.json, checksums.json}.

Dung: python -I scripts/prepare_data.py [--allow-unverified]
Mac dinh tu choi chay neu file raw chua khop sha256 tham chieu (verify_raw_file). --allow-unverified chi dung khi phat trien;
metadata.json khi do ghi source.verified = false.
Moi bat bien vi pham deu dung chuong trinh (DataValidationError). Kiem tra day du chay o scripts/check_leakage.py.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from btl7.config import ROOT, feature_schema_digest, load_project_config
from btl7.data import (
    clean_eval_indices, convert_csv_gz, duplicate_groups, make_permutation, raw_file_path, row_hashes,
    sha256_file, verify_raw_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-unverified", action="store_true")
    args = parser.parse_args()
    project = load_project_config()
    raw_dir = ROOT / project["paths"]["raw_dir"]
    out = ROOT / project["paths"]["processed_dir"]
    ds = project["dataset"]
    raw_path = raw_file_path(project, ROOT)
    download = json.loads((raw_dir / "download_meta.json").read_text(encoding="utf-8"))
    assert download["raw_file"] == raw_path.name, f"download_meta.json mo ta {download['raw_file']}, file raw la {raw_path.name}"
    assert project["splits"]["train_pool"]["start"] == 0, "train_indices gia dinh train_pool bat dau o dong 0"
    source = verify_raw_file(raw_path, ds)
    if not source["verified"] and not args.allow_unverified:
        sys.exit(f"{raw_path.name} chua xac minh voi tham chieu (size_ok={source['size_ok']}, "
                 f"reference_present={source['reference_present']}, sha_ok={source['sha_ok']}). Dung.")

    t0 = time.time()
    print(f"1/5 Chuyen {raw_path.name} -> X.npy, y.npy ...", flush=True)
    stats = convert_csv_gz(raw_path, out, expected_rows=ds["expected_rows"])
    print(f"    xong sau {time.time() - t0:.0f} s; {stats['rows']} dong", flush=True)

    print("2/5 Hoan vi train_pool cho cac seed ...", flush=True)
    pool = project["splits"]["train_pool"]["stop"] - project["splits"]["train_pool"]["start"]
    seeds = sorted(set(project["seeds"]["eval_small"]) | set(project["seeds"]["eval_large"]) | {project["seeds"]["tune"]})
    for s in seeds:
        np.save(out / f"perm_seed{s}.npy", make_permutation(s, pool))

    print("3/5 Hash dong (blake2b 8 byte) ...", flush=True)
    X = np.load(out / "X.npy", mmap_mode="r")
    hashes = row_hashes(X)
    np.save(out / "row_hash.npy", hashes)

    print("4/5 Mat na danh gia sach (clean_val, clean_test) ...", flush=True)
    clean_val, clean_test = clean_eval_indices(duplicate_groups(hashes, X), project["splits"])
    np.save(out / "clean_val_idx.npy", clean_val)
    np.save(out / "clean_test_idx.npy", clean_test)

    names = project["features"]["low_level"] + project["features"]["high_level"]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": {**{k: download.get(k) for k in ("url", "raw_file", "downloaded_sha256")}, **source},
        "eval_sets": {"clean_val": {"file": "clean_val_idx.npy", "rows": int(clean_val.size)},
                      "clean_test": {"file": "clean_test_idx.npy", "rows": int(clean_test.size)},
                      "definition": project["eval_sets"]["definition"]},
        "X": {"file": "X.npy", "dtype": str(np.dtype("<f4")), "shape": [stats["rows"], len(names)]},
        "y": {"file": "y.npy", "dtype": "uint8", "shape": [stats["rows"]]},
        "feature_names": names,
        "feature_schema_sha256": feature_schema_digest(names),
        "splits": {k: project["splits"][k] for k in ("train_pool", "val", "test")},
        "permutation_seeds": seeds,
        "stats": stats,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("5/5 SHA256 ...", flush=True)
    files = ["X.npy", "y.npy", "row_hash.npy", "clean_val_idx.npy", "clean_test_idx.npy", "metadata.json"] + [f"perm_seed{s}.npy" for s in seeds]
    checksums = {"raw/" + raw_path.name: source["sha256"]}
    checksums.update({f: sha256_file(out / f) for f in files})
    (out / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    print(json.dumps({"rows": stats["rows"], "label_counts": stats["label_counts"],
                      "float32_cast_max_ulp": stats["float32_cast_max_ulp"],
                      "elapsed_seconds": metadata["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
