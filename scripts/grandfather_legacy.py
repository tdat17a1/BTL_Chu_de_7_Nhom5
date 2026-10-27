"""Ghim cac run legacy (truoc hop dong complete.json) de cong nhan theo snapshot goc (review R9-H2).

Dung: python -I scripts/grandfather_legacy.py --experiment E1 --git-head <sha 40 ky tu>
KHONG sua thu muc run. Voi moi run_id (khong tuy chon) cua experiment trong ma tran, kiem:
- thu muc ton tai, chua co complete.json;
- artifacts.json goc (sha256 file lon luc run) khop;
- metrics/config: run_id, config_hash khop va tinh lai duoc; schema metrics; preds.npz; host thoa host_policy;
  provenance.git_head = --git-head, git_dirty = False;
- manifest co dong 'ok' khop run_id / config_hash / git_head / git_dirty / host.
Dat het -> ghi configs/legacy/<EX>.json (git_head, config_hash goc va sha256 MOI file hien co cua tung run).
Thoat 1 neu co run khong dat (khong ghi file).
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone

from btl7.artifacts import (
    COMPLETE, LEGACY_DIR, _read_manifest, expected_manifest_fields, manifest_row_matches, validate_legacy_run,
)
from btl7.config import ROOT, load_project_config
from btl7.data import sha256_file


def build(experiment: str, git_head: str, results=None) -> tuple[dict, dict]:
    project = load_project_config()
    results = results or ROOT / "results"
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        ids = [r["run_id"] for r in csv.DictReader(f) if r["experiment"] == experiment and r["optional"] != "True"]
    manifest = _read_manifest(results / "manifest.csv")
    legacy = {"experiment": experiment, "git_head": git_head, "runs": {},
              "rule": "run legacy truoc hop dong complete.json; cong nhan theo snapshot goc, khong resolve lai bang "
                      "config hien tai (btl7.artifacts.validate_legacy_run)",
              "created_utc": datetime.now(timezone.utc).isoformat()}
    problems = {}
    for rid in ids:
        d = results / "runs" / rid
        if not d.exists() or (d / COMPLETE).exists():
            problems[rid] = "thieu thu muc" if not d.exists() else "da co complete.json (khong phai legacy)"
            continue
        arts = json.loads((d / "artifacts.json").read_text())
        bad = [f for f, sha in arts.items() if sha256_file(d / f) != sha]
        if bad:
            problems[rid] = f"artifacts.json goc khong khop: {bad}"
            continue
        files = {p.relative_to(d).as_posix(): sha256_file(p) for p in sorted(d.rglob("*")) if p.is_file()}
        cfg_hash = json.loads((d / "metrics.json").read_text())["config_hash"]
        legacy["runs"][rid] = {"config_hash": cfg_hash, "files": files}
        reason = validate_legacy_run(d, rid, legacy, project)
        if reason is None and not any(manifest_row_matches(r, expected_manifest_fields(d, rid)) for r in manifest):
            reason = "manifest khong co dong ok khop run_id/config_hash/git/host"
        if reason:
            problems[rid] = reason
            del legacy["runs"][rid]
    return legacy, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--git-head", required=True)
    args = ap.parse_args()
    if len(args.git_head) != 40:
        ap.error("--git-head can du 40 ky tu")
    legacy, problems = build(args.experiment, args.git_head)
    for rid, why in problems.items():
        print(f"FAIL {rid}: {why}")
    if problems:
        return 1
    LEGACY_DIR.mkdir(parents=True, exist_ok=True)
    out = LEGACY_DIR / f"{args.experiment}.json"
    out.write_text(json.dumps(legacy, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Da ghim {len(legacy['runs'])} run legacy vao {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
