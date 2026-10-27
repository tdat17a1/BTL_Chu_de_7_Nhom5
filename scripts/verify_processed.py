"""Kiem data/processed voi ban tham chieu results/data_audit/processed_checksums.json (nam trong provenance.code_paths).

Dung: python -I scripts/verify_processed.py [--cache-provenance FILE | --write-provenance FILE --commit SHA]
- Tinh lai sha256 cua MOI file mang/chi so runner dung (X, y, row_hash, 2 mat na, 6 hoan vi); khong tin checksums.json
  vua sinh. Bo qua metadata.json (chua thoi diem sinh) va muc raw/* (raw duoc download_data/prepare_data kiem bang
  dataset.raw_sha256 khi DUNG LAI tu raw).
- --write-provenance: sau khi dung lai tu raw va PASS, ghi provenance cho ban cache (raw_sha256, commit, sha256 cua
  file tham chieu).
- --cache-provenance: dung ban cache (khong dung lai tu raw trong phien nay): provenance phai khop raw_sha256 cua
  config va sha256 cua file tham chieu hien tai, roi van kiem sha256 tung file.
Thoat 1 neu lech.
"""

import argparse
import json
import sys

from btl7.config import ROOT, load_project_config
from btl7.data import sha256_file

REFERENCE = ROOT / "results" / "data_audit" / "processed_checksums.json"


def check_files(project: dict) -> list[str]:
    ref = json.loads(REFERENCE.read_text())
    proc = ROOT / project["paths"]["processed_dir"]
    bad = []
    for name, sha in sorted(ref.items()):
        if name.startswith("raw/") or name == "metadata.json":
            continue
        got = sha256_file(proc / name) if (proc / name).exists() else None
        print(f"{'OK  ' if got == sha else 'FAIL'} {name} {got}")
        if got != sha:
            bad.append(name)
    return bad


def provenance(project: dict, commit: str) -> dict:
    return {"raw_sha256": project["dataset"]["raw_sha256"], "built_at_commit": commit,
            "reference_sha256": sha256_file(REFERENCE)}


def check_cache(project: dict, path) -> list[str]:
    got = json.loads(open(path, encoding="utf-8").read())
    want = provenance(project, got.get("built_at_commit"))
    return [f"cache provenance: {k} = {got.get(k)} != {want[k]}" for k in ("raw_sha256", "reference_sha256")
            if got.get(k) != want[k]]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--cache-provenance")
    g.add_argument("--write-provenance")
    ap.add_argument("--commit")
    args = ap.parse_args()
    if args.write_provenance and not args.commit:
        ap.error("--write-provenance can --commit")
    project = load_project_config()
    bad = check_cache(project, args.cache_provenance) if args.cache_provenance else []
    bad += check_files(project)
    if not bad and args.write_provenance:
        with open(args.write_provenance, "w", encoding="utf-8") as f:
            json.dump(provenance(project, args.commit), f, indent=2)
    print("PASS" if not bad else f"FAIL: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
