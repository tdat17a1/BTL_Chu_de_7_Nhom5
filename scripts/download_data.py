"""Tai HIGGS tu UCI, kiem kich thuoc va ghi SHA256 vao data/raw/download_meta.json.

Dung: python -I scripts/download_data.py [--raw-dir data/raw] [--source-url URL]
Neu data/raw/HIGGS.csv.gz da co (tai ngoai bang curl/trinh duyet) va dung kich thuoc, script chi kiem va ghi meta;
--source-url ghi lai URL da dung de tai file do.
Server UCI khong ho tro Range (da kiem 21/10/2026) nen tai dut se tai lai tu dau.
File zip chi duoc giai nen dung mot thanh vien ten HIGGS.csv.gz (chong path traversal).
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from btl7.data import verify_raw_file

ROOT = Path(__file__).resolve().parent.parent
MEMBER = "HIGGS.csv.gz"
CHUNK = 1 << 20
MAX_ATTEMPTS = 3


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> int:
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "btl7-download/1.0"})
    received, last = 0, time.time()
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
        while block := resp.read(CHUNK):
            out.write(block)
            received += len(block)
            if time.time() - last > 30:
                print(f"  {received / 1e9:.2f} GB", flush=True)
                last = time.time()
    part.replace(dest)
    return received


def extract_member(zip_path: Path, raw_dir: Path) -> Path:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        if names != [MEMBER]:
            raise RuntimeError(f"Zip co thanh vien bat thuong: {names}")
        target = raw_dir / MEMBER
        with zf.open(MEMBER) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst, CHUNK)
    return target


def check_or_exit(path: Path, dataset: dict) -> dict:
    """Kich thuoc lech hoac sha256 lech tham chieu -> dung. Thieu tham chieu -> canh bao (audit se FAIL)."""
    v = verify_raw_file(path, dataset)
    if not v["size_ok"]:
        sys.exit(f"Kich thuoc {path.name} = {v['bytes']}, ky vong {v['expected_bytes']}")
    if v["reference_present"] and not v["sha_ok"]:
        sys.exit(f"sha256 {path.name} = {v['sha256']} khac tham chieu {v['expected_sha256']}")
    if not v["reference_present"]:
        print(f"CANH BAO: chua co sha256 tham chieu cho {path.name}; GD1 chua the nghiem thu.", file=sys.stderr)
    return v


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    parser.add_argument("--source-url", default=None, help="URL cua file da tai san ngoai script")
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    gz_path = raw_dir / MEMBER
    expected_bytes = config["dataset"]["raw_bytes"]  # filesInfo tren trang UCI

    meta = {"source_page": config["dataset"]["landing_page"], "started_utc": datetime.now(timezone.utc).isoformat()}
    csv_path = raw_dir / config["dataset"]["raw_uncompressed_filename"]
    if not gz_path.exists() and csv_path.exists():
        # Ban da giai nen (vd. trinh duyet tu giai nen khi tai tu Google Drive): kiem kich thuoc + sha256 doi chieu.
        v = check_or_exit(csv_path, config["dataset"])
        meta.update({"url": args.source_url, "downloaded_by": "ngoai script, file da giai nen", "raw_file": csv_path.name,
                     "raw_bytes": v["bytes"], "raw_sha256": v["sha256"], "reference_sha256": v["expected_sha256"],
                     "reference_sha256_verified": v["verified"], "finished_utc": datetime.now(timezone.utc).isoformat()})
        (raw_dir / "download_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2))
        return
    if gz_path.exists() and gz_path.stat().st_size == expected_bytes:
        print(f"{gz_path} da ton tai voi dung kich thuoc; bo qua tai.")
        meta.update({"url": args.source_url, "downloaded_file": MEMBER, "downloaded_by": "ngoai script (curl/trinh duyet)"})
    else:
        for url in config["dataset"]["candidate_download_urls"]:
            dest = raw_dir / Path(url).name
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    print(f"Tai {url} (lan {attempt})", flush=True)
                    t0 = time.time()
                    nbytes = fetch(url, dest)
                    meta.update({"url": url, "downloaded_file": dest.name, "downloaded_bytes": nbytes,
                                 "download_seconds": round(time.time() - t0, 1)})
                    break
                except Exception as exc:  # mang chap chon: thu lai tu dau
                    print(f"  loi: {exc}", file=sys.stderr)
            else:
                continue
            if dest.suffix == ".zip":
                meta["downloaded_sha256"] = sha256_file(dest)
                extract_member(dest, raw_dir)
                dest.unlink()  # chi giu HIGGS.csv.gz; sha256 cua zip da ghi lai
            break
        else:
            sys.exit("Khong tai duoc tu bat ky URL nao.")

    v = check_or_exit(gz_path, config["dataset"])
    meta.update({"raw_file": MEMBER, "raw_bytes": v["bytes"], "raw_sha256": v["sha256"], "reference_sha256": v["expected_sha256"],
                 "reference_sha256_verified": v["verified"], "finished_utc": datetime.now(timezone.utc).isoformat()})
    (raw_dir / "download_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
