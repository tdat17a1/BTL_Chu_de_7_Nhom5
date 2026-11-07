"""Gop ket qua tuning E2 thanh results/tuning/<model>/<feature_set>/n<anchor>.json (PROJECT_SPEC muc 5; GD3).

Dung: python -I scripts/aggregate_tuning.py --expected-commit <sha 40 da chay E2> [--config-commit <sha>] [--results DIR]
1. Cong: check_complete E2 khong co van de (run trong config.json -> tuning.budget_exceptions duoc mien, khong tinh thieu).
2. Moi nhom (mo hinh, feature_set, preprocessing, n, seed) cua E2 (khong tuy chon): doc clean_val roc_auc / log_loss
   (metrics.json) va hp (config.json); btl7.tuning.summarize_group: tap trial = ke hoach tru mien tru, mot runtime,
   mot commit; select_best (AUC cao; hoa -> log-loss thap; roi trial nho). Chi doc clean_val (run tuning khong co test).
3. Dung truoc noi dung MOI output (<results>/tuning/... va <results>/tables/e2_tuning_summary.csv); bat ky file nao da
   co voi noi dung khac -> khong ghi file nao, thoat 1 (review GD3-E2-M3). Mien tru lay tu ket qua check_complete
   (chi ap dung cho commit trong budget_exceptions.git_head).
"""

import argparse
import csv
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

from btl7.artifacts import GIT_SHA, group_key
from btl7.config import ROOT, load_project_config
from btl7.tuning import summarize_group

SUMMARY_COLUMNS = ["model", "feature_set", "anchor", "trials_used", "trials_planned", "best_trial", "best_clean_val_auc",
                   "best_clean_val_log_loss", "host", "fingerprint_digest", "git_head"]


def _check_complete():
    spec = importlib.util.spec_from_file_location("check_complete", ROOT / "scripts" / "check_complete.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def groups_from_matrix() -> dict[tuple, list[str]]:
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        ids = [r["run_id"] for r in csv.DictReader(f) if r["experiment"] == "E2" and r["optional"] != "True"]
    groups: dict[tuple, list[str]] = {}
    for rid in ids:
        groups.setdefault(group_key(rid), []).append(rid)
    return groups


def trial_record(results: Path, run_id: str) -> dict:
    d = results / "runs" / run_id
    m = json.loads((d / "metrics.json").read_text())
    cfg = json.loads((d / "config.json").read_text())
    cv = m["eval_sets"]["clean_val"]["metrics"]
    return {"trial": int(run_id.split("/")[4].split("_")[1]), "run_id": run_id, "clean_val_auc": cv["roc_auc"],
            "clean_val_log_loss": cv["log_loss"], "hp": cfg["hp"], "host": m["host"],
            "fingerprint_digest": m["runtime"]["fingerprint_digest"], "git_head": cfg["provenance"]["git_head"]}


def aggregate(results: Path, exempt: dict) -> dict[Path, dict]:
    out = {}
    for (exp, model, fs, prep, n, seed), rids in sorted(groups_from_matrix().items()):
        skip = {int(r.split("/")[4].split("_")[1]) for r in rids if r in exempt}
        trials = [trial_record(results, r) for r in rids if r not in exempt]
        summary = summarize_group(trials, len(rids), skip)
        summary = {"model": model, "feature_set": fs, "preprocessing": prep, "anchor": int(n[1:]),
                   "seed": int(seed[4:]), "selection_set": "clean_val", **summary,
                   "exempt_reasons": {r: exempt[r] for r in rids if r in exempt}}
        out[results / "tuning" / model / fs / f"{n}.json"] = summary
    return out


def render(results: Path, summaries: dict[Path, dict]) -> dict[Path, str]:
    """Noi dung moi output: JSON tung nhom + bang CSV tong hop."""
    texts = {path: json.dumps(s, indent=2, ensure_ascii=False) + "\n" for path, s in summaries.items()}
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=SUMMARY_COLUMNS)
    writer.writeheader()
    for s in summaries.values():
        writer.writerow({"model": s["model"], "feature_set": s["feature_set"], "anchor": s["anchor"],
                         "trials_used": s["trials_used"], "trials_planned": s["trials_planned"],
                         "best_trial": s["best"]["trial"], "best_clean_val_auc": s["best"]["clean_val_auc"],
                         "best_clean_val_log_loss": s["best"]["clean_val_log_loss"], "host": s["host"],
                         "fingerprint_digest": s["fingerprint_digest"], "git_head": s["git_head"]})
    texts[results / "tables" / "e2_tuning_summary.csv"] = buf.getvalue()
    return texts


def write_all(texts: dict[Path, str]) -> list[Path]:
    """Ghi het hoac khong ghi gi: file da co voi noi dung khac -> tra danh sach xung dot, khong ghi file nao."""
    conflicts = [p for p, t in texts.items() if p.exists() and p.read_bytes() != t.encode("utf-8")]
    if conflicts:
        return conflicts
    for path, text in texts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-commit", required=True, help="sha 40 ky tu cua commit da chay E2")
    ap.add_argument("--config-commit", help="resolve lai bang config tai commit nay (xem check_complete.py)")
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    if not GIT_SHA.fullmatch(args.expected_commit):
        ap.error("--expected-commit can sha 40 ky tu hex")
    results = Path(args.results)
    res = _check_complete().check("E2", results, expected_commit=args.expected_commit, config_commit=args.config_commit)
    if res["problems"]:
        for rid, why in list(res["problems"].items())[:20]:
            print(f"FAIL {rid}: {why}")
        print("Dung: E2 chua hoan tat / khong hop le")
        return 1
    reasons = load_project_config()["tuning"]["budget_exceptions"]["runs"]
    summaries = aggregate(results, {r: reasons[r] for r in res["exempted"]})
    conflicts = write_all(render(results, summaries))
    for p in conflicts:
        print(f"XUNG DOT (khong ghi file nao): {p}")
    if conflicts:
        return 1
    for s in summaries.values():
        print(f"{s['model']:14s} {s['feature_set']:4s} n{s['anchor']:<8d} trial {s['best']['trial']:2d} "
              f"({s['trials_used']}/{s['trials_planned']})  clean_val AUC {s['best']['clean_val_auc']:.5f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
