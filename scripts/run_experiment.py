"""Chay run trong ma tran (PROJECT_SPEC muc 10, 14).

--run-id ID      : chay MOT run trong tien trinh hien tai (chi import thu vien cua ho mo hinh do).
--experiment EX  : dieu phoi; moi run mot tien trinh con `python -I ... --run-id ID` (khong bao gio
                   nap torch va lightgbm trong cung tien trinh), tuan tu (compute.max_parallel_jobs = 1).
--sync-dir DIR   : (Colab, chi cung --experiment) truoc khi chay, gop DIR/results ve repo; sau MOI run, gop run do +
                   dong manifest cua no len DIR (vd. Google Drive). Ca hai chieu dung btl7.artifacts.merge_runs:
                   chi run co complete.json hop le, chep qua staging + rename, khong ghi de run hop le khac noi dung
                   (xung dot -> dung), manifest gop theo dong. Run hoan tat moi duoc bo qua khi chay lai.
Run trong config.json -> tuning.budget_exceptions.runs KHONG duoc len lich CHI KHI HEAD hien tai = budget_exceptions.git_head
(cung pham vi voi check_complete; review GD3-E2-M2, R13-M1); o commit khac len lich du (vd. E2 152), vi nghiem thu o
commit do cung doi du. --include-budget-exceptions: luon len lich du.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

from btl7.config import ROOT, load_project_config


def run_one(run_id: str) -> int:
    from btl7.runner import append_manifest, detect_host, execute

    started, t0 = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    base = {"run_id": run_id, "experiment": run_id.split("/")[0], "model": run_id.split("/")[1],
            "host": detect_host(), "started_utc": started}
    try:
        res = execute(run_id)
    except Exception as exc:                                         # loi co kiem soat: ghi manifest roi thoat 1
        traceback.print_exc()
        append_manifest({**base, "status": "error", "seconds": round(time.perf_counter() - t0, 2),
                         "error": f"{type(exc).__name__}: {exc}"[:300]})
        return 1
    if res["status"] != "skipped":
        append_manifest({**base, "status": res["status"], "config_hash": res["config_hash"],
                         "git_head": res["state"]["git_head"], "git_dirty": res["state"]["git_dirty"],
                         "seconds": round(time.perf_counter() - t0, 2)})
    else:                                                            # bi ngat sau complete.json, truoc manifest
        from btl7.artifacts import ensure_manifest_ok
        if ensure_manifest_ok(ROOT / "results", run_id, ROOT / "results" / "runs" / run_id):
            print(f"phuc hoi dong manifest ok cho {run_id}", flush=True)
    print(json.dumps({"run_id": run_id, "status": res["status"], "config_hash": res["config_hash"]}))
    return 0


def _head() -> str | None:
    from btl7.repro import git_code_state

    return git_code_state(ROOT, load_project_config()["provenance"]["code_paths"])["git_head"]


def matrix_rows(experiment: str, models: list[str] | None, max_n: int | None, include_optional: bool,
                include_budget_exceptions: bool = False, head: str | None = None) -> list[dict]:
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == experiment]
    rows = [r for r in rows if include_optional or r["optional"] != "True"]
    budget = load_project_config()["tuning"]["budget_exceptions"]
    if not include_budget_exceptions and (head or _head()) == budget["git_head"]:
        exempt = budget["runs"]
        skipped = [r for r in rows if r["run_id"] in exempt]
        if skipped:
            print(f"Bo qua {len(skipped)} run mien tru (config.json -> tuning.budget_exceptions)", flush=True)
        rows = [r for r in rows if r["run_id"] not in exempt]
    if models:
        rows = [r for r in rows if r["model"] in models]
    if max_n:
        rows = [r for r in rows if int(r["n"]) <= max_n]
    return rows


def _expected_head(experiment: str):
    """Experiment co run chinh thuc: chi dong bo run tu dung HEAD dang chay (review R10-H1)."""
    from btl7.repro import git_code_state

    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        official = any(r["official"] == "True" for r in csv.DictReader(f) if r["experiment"] == experiment)
    project = load_project_config()
    return git_code_state(ROOT, project["provenance"]["code_paths"])["git_head"] if official else None


def _sync(src, dst, experiment: str, run_ids=None) -> dict:
    from btl7.artifacts import merge_runs

    stats = merge_runs(src, dst, experiment, load_project_config(), run_ids=run_ids,
                       expected_git_head=_expected_head(experiment))
    if stats["conflicts"]:
        raise RuntimeError(f"xung dot khi dong bo {src} -> {dst}: {stats['conflicts'][:5]}")
    for rid, reason in stats["rejected"]:
        print(f"CANH BAO: bo qua run khong hop le {rid}: {reason}", flush=True)
    return stats


def pull(sync_dir, experiment: str) -> dict:
    """DIR/results -> repo. Run tren DIR khong hop le bi bo qua (se duoc chay lai roi day len thay the)."""
    return _sync(sync_dir / "results", ROOT / "results", experiment)


def push(sync_dir, run_id: str) -> dict:
    """Run vua chay + dong manifest cua no -> DIR/results."""
    return _sync(ROOT / "results", sync_dir / "results", run_id.split("/")[0], run_ids={run_id})


def orchestrate(rows: list[dict], sync_dir=None) -> int:
    from btl7.runner import append_manifest, detect_host

    project = load_project_config()
    env = {**os.environ, **project["determinism"]["env_vars"]}
    failed = 0
    if sync_dir and rows:
        pull(sync_dir, rows[0]["experiment"])
    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row['run_id']}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "run_experiment.py"), "--run-id",
                               row["run_id"]], cwd=ROOT, env=env)
        if proc.returncode < 0:                                      # chet do tin hieu (vd. segfault): con khong kip ghi
            append_manifest({"run_id": row["run_id"], "experiment": row["experiment"], "model": row["model"],
                             "status": "crashed", "host": detect_host(),
                             "started_utc": datetime.now(timezone.utc).isoformat(),
                             "seconds": round(time.perf_counter() - t0, 2), "error": f"signal {-proc.returncode}"})
        failed += proc.returncode != 0
        if sync_dir:
            push(sync_dir, row["run_id"])
    print(f"Xong {len(rows)} run, {failed} loi")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id")
    group.add_argument("--experiment")
    ap.add_argument("--models", nargs="*", help="chi chay cac mo hinh nay (voi --experiment)")
    ap.add_argument("--max-n", type=int, help="chi chay run co n <= gia tri nay (voi --experiment)")
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--include-budget-exceptions", action="store_true",
                    help="len lich ca run trong tuning.budget_exceptions (mac dinh bo qua)")
    ap.add_argument("--sync-dir", help="thu muc dong bo ket qua (voi --experiment), vd. tren Google Drive")
    args = ap.parse_args()
    if args.sync_dir and not args.experiment:
        ap.error("--sync-dir chi dung cung --experiment")
    if args.run_id:
        return run_one(args.run_id)
    from pathlib import Path
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    rows = matrix_rows(args.experiment, args.models, args.max_n, args.include_optional, args.include_budget_exceptions)
    return orchestrate(rows, sync_dir)


if __name__ == "__main__":
    sys.exit(main())
