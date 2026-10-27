"""Gop ket qua chay tren host khac (vd. Colab, tai tu Google Drive) vao results/ cua repo.

Dung: python -I scripts/merge_results.py <thu_muc_results_tai_ve> --experiment E2 --expected-commit <sha 40>
Dung btl7.artifacts.merge_runs (cung logic voi --sync-dir):
- chi nhan run co complete.json hop le: moi file dung sha256, run_id khop duong dan, config_hash khop giua
  metrics / config / complete va tinh lai duoc, schema metrics, preds.npz, provenance sach (validate_run);
- dich da co run hop le: cung noi dung -> 'same'; khac noi dung -> xung dot, KHONG ghi de;
- dich do dang -> thay qua staging + rename;
- run chinh thuc phai tu dung --expected-commit (commit da chay E2, vd. EXPECTED_COMMIT cua notebook);
- run tuning: moi nhom (mo hinh, feature_set, anchor) chi mot (runtime fingerprint, commit);
- manifest: chi them dong cua --experiment: 'ok' khi run da duoc chap nhan va run_id / model / config_hash / host /
  git_head / git_dirty khop artifact, 'error'/'crashed' de giu lich su; ghi file tam + replace.
Thoat 1 neu co run bi tu choi hoac xung dot.
"""

import argparse
import json
import sys
from pathlib import Path

from btl7.artifacts import GIT_SHA, merge_runs
from btl7.config import ROOT, load_project_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="thu muc 'results' tai ve (chua runs/ va manifest.csv)")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--expected-commit", required=True, help="sha 40 ky tu cua commit da tao ket qua")
    args = ap.parse_args()
    if not GIT_SHA.fullmatch(args.expected_commit):
        ap.error("--expected-commit can sha 40 ky tu hex")
    stats = merge_runs(Path(args.src), ROOT / "results", args.experiment, load_project_config(),
                       expected_git_head=args.expected_commit)
    print(json.dumps({k: (len(v) if isinstance(v, list) and k in ("copied", "same", "replaced_incomplete") else v)
                      for k, v in stats.items()}, indent=2, ensure_ascii=False))
    return 1 if stats["rejected"] or stats["conflicts"] else 0


if __name__ == "__main__":
    sys.exit(main())
