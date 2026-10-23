"""Chay run trong ma tran (PROJECT_SPEC muc 10, 14).

--run-id ID      : chay MOT run trong tien trinh hien tai (chi import thu vien cua ho mo hinh do).
--experiment EX  : dieu phoi; moi run mot tien trinh con `python -I ... --run-id ID` (khong bao gio
                   nap torch va lightgbm trong cung tien trinh), tuan tu (compute.max_parallel_jobs = 1).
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
    print(json.dumps({"run_id": run_id, "status": res["status"], "config_hash": res["config_hash"]}))
    return 0


def matrix_rows(experiment: str, models: list[str] | None, max_n: int | None, include_optional: bool) -> list[dict]:
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["experiment"] == experiment]
    rows = [r for r in rows if include_optional or r["optional"] != "True"]
    if models:
        rows = [r for r in rows if r["model"] in models]
    if max_n:
        rows = [r for r in rows if int(r["n"]) <= max_n]
    return rows


def orchestrate(rows: list[dict]) -> int:
    from btl7.runner import append_manifest, detect_host

    project = load_project_config()
    env = {**os.environ, **project["determinism"]["env_vars"]}
    failed = 0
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
    args = ap.parse_args()
    if args.run_id:
        return run_one(args.run_id)
    return orchestrate(matrix_rows(args.experiment, args.models, args.max_n, args.include_optional))


if __name__ == "__main__":
    sys.exit(main())
