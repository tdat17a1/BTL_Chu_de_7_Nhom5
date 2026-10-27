"""Cong hoan tat mot experiment: moi run bat buoc trong ma tran phai co trong results/ va hop le.

Dung: python -I scripts/check_complete.py --experiment E2 --expected-commit <sha 40> [--results DIR]
       [--include-optional]   (--expected-commit bat buoc voi experiment co run chinh thuc, tru legacy)
Voi moi run_id (khong tuy chon) cua experiment trong configs/run_matrix.csv:
- thu muc run hop le (btl7.artifacts.validate_run) va config_hash bang gia tri resolve lai tu config hien tai;
  experiment co danh sach legacy (configs/legacy/<EX>.json, vd. E1): validate_legacy_run theo snapshot goc, KHONG
  resolve lai bang config hien tai;
- manifest co dong status = ok khop artifact (run_id, experiment, model, config_hash, host, git_head, git_dirty);
- run chinh thuc tu dung --expected-commit;
- run tuning: moi nhom (mo hinh, feature_set, anchor) chi mot (runtime fingerprint, commit).
Thoat 1 neu thieu / sai bat ky run nao.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from btl7.artifacts import (
    GIT_SHA, _read_manifest, expected_manifest_fields, group_key, load_legacy, manifest_row_matches, runtime_key,
    validate_legacy_run, validate_run,
)
from btl7.config import ROOT, config_hash, load_all_model_configs, load_project_config
from btl7.runner import is_tuning, load_matrix_row, resolve


def check(experiment: str, results: Path, include_optional: bool = False, only=None,
          expected_commit: str | None = None) -> dict:
    project, models = load_project_config(), load_all_model_configs()
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        ids = [r["run_id"] for r in csv.DictReader(f)
               if r["experiment"] == experiment and (include_optional or r["optional"] != "True")]
    if only is not None:
        ids = [i for i in ids if i in only]
    legacy = load_legacy(experiment)
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        official = any(r["official"] == "True" for r in csv.DictReader(f) if r["experiment"] == experiment)
    if official and legacy is None and not (expected_commit and GIT_SHA.fullmatch(expected_commit)):
        raise ValueError(f"{experiment} co run chinh thuc: can expected_commit (sha 40 ky tu)")
    manifest = _read_manifest(results / "manifest.csv")
    problems, groups = {}, {}
    for rid in ids:
        d = results / "runs" / rid
        if not d.exists():
            problems[rid] = "thieu"
            continue
        if legacy is not None:
            reason = validate_legacy_run(d, rid, legacy, project)
        else:
            reason = validate_run(d, rid, project, expected_commit)
            if reason is None:
                want = config_hash(resolve(load_matrix_row(rid), project, models))
                got = json.loads((d / "metrics.json").read_text())["config_hash"]
                if got != want:
                    reason = f"config_hash {got[:12]} != gia tri resolve lai {want[:12]}"
        if reason is None and not any(manifest_row_matches(r, expected_manifest_fields(d, rid)) for r in manifest):
            reason = "manifest khong co dong ok khop artifact (run_id/config_hash/host/git)"
        if reason:
            problems[rid] = reason
            continue
        if is_tuning({"experiment": experiment}, project):
            groups.setdefault(group_key(rid), set()).add(runtime_key(d))
    for key, prints in groups.items():
        if len(prints) > 1:
            problems["/".join(map(str, key))] = f"nhom tuning co nhieu runtime/commit: {sorted(map(str, prints))}"
    return {"expected": len(ids), "problems": problems}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--expected-commit")
    args = ap.parse_args()
    try:
        res = check(args.experiment, Path(args.results), args.include_optional, expected_commit=args.expected_commit)
    except ValueError as exc:
        ap.error(str(exc))
    for rid, why in list(res["problems"].items())[:50]:
        print(f"FAIL {rid}: {why}")
    print(f"{args.experiment}: {res['expected'] - len(res['problems'])}/{res['expected']} run hop le")
    return 1 if res["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
