"""Cong hoan tat mot experiment: moi run bat buoc trong ma tran phai co trong results/ va hop le.

Dung: python -I scripts/check_complete.py --experiment E2 --expected-commit <sha 40> [--results DIR]
       [--include-optional] [--config-commit <sha>]
       (--expected-commit bat buoc voi experiment co run chinh thuc, tru legacy)
Voi moi run_id (khong tuy chon) cua experiment trong configs/run_matrix.csv:
- thu muc run hop le (btl7.artifacts.validate_run) va config_hash bang gia tri resolve lai tu code + config hien
  tai, hoac voi --config-commit (= --expected-commit, bat buoc): resolve bang CODE + config + ma tran TAI commit do
  trong git worktree tam (resolve_at; run tao o commit truoc, vd. E2 @ 94574c9, khi spec_version da doi sau do).
  HP loguniform (np.exp/np.log) lech vai ulp giua libm Linux (Colab) va macOS: hash lech thi chap nhan KHI VA CHI KHI
  config da luu (JSON strict, khong NaN/Infinity) bang config resolve lai, chi khac o khoa hp.<loguniform> voi sai so
  tuong doi <= FLOAT_REL_TOL, ca hai huu han; bao rieng;
  experiment co danh sach legacy (configs/legacy/<EX>.json, vd. E1): validate_legacy_run theo snapshot goc, KHONG
  resolve lai bang config hien tai;
- manifest co dong status = ok khop artifact (run_id, experiment, model, config_hash, host, git_head, git_dirty);
- run chinh thuc tu dung --expected-commit;
- run tuning: moi nhom (mo hinh, feature_set, anchor) chi mot (runtime fingerprint, commit);
- run trong config.json -> tuning.budget_exceptions.runs (chi khi --expected-commit = budget_exceptions.git_head): bao
  rieng (khong tinh la thieu); FAIL neu lai co thu muc.
Thoat 1 neu thieu / sai bat ky run nao.
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from btl7.artifacts import (
    GIT_SHA, _read_manifest, expected_manifest_fields, group_key, load_legacy, manifest_row_matches, runtime_key,
    validate_legacy_run, validate_run,
)
from btl7.config import ROOT, config_hash, load_all_model_configs, load_project_config
from btl7.runner import is_tuning, load_matrix_row, resolve


FLOAT_REL_TOL = 1e-12          # libm khac nen tang: do duoc <= 1.8e-15 (E2 Colab vs M2); moi khac biet khac -> FAIL


def _reject_constant(name: str):
    raise ValueError(f"JSON co hang khong chuan {name}")


def load_strict_json(text: str):
    """json.loads tu choi NaN / Infinity / -Infinity (Python mac dinh chap nhan)."""
    return json.loads(text, parse_constant=_reject_constant)


def same_up_to_float(a, b, tolerant: set[str], path: str = "", rel: float = FLOAT_REL_TOL) -> bool:
    """a == b, TRU so thuc tai duong dan thuoc `tolerant` (vd. 'hp.lr') duoc lech tuong doi <= rel; ca hai phai
    huu han. Moi duong dan khac, khoa, kieu, chuoi, so nguyen: khop chinh xac (review GD3-E2-H1)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            same_up_to_float(a[k], b[k], tolerant, f"{path}.{k}" if path else k, rel) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_up_to_float(x, y, tolerant, path, rel) for x, y in zip(a, b))
    if type(a) is float and type(b) is float and path in tolerant:
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        return a == b or abs(a - b) <= rel * max(abs(a), abs(b))
    return type(a) is type(b) and a == b


def tolerant_paths(model_cfg: dict) -> set[str]:
    """Chi HP lay mau loguniform (np.exp/np.log; lech ulp giua libm Linux va macOS) duoc dung sai."""
    return {f"hp.{k}" for k, spec in model_cfg["search_space"].items() if spec["dist"] == "loguniform"}


def float_drift_reason(d: Path, want_cfg: dict, tolerant: set[str]) -> str | None:
    """None neu config.json da luu (doc strict) bang want_cfg, chi lech float tai `tolerant`; nguoc lai ly do."""
    try:
        stored = load_strict_json((d / "config.json").read_text())
    except ValueError as exc:
        return f"config.json: {exc}"
    stored = {k: v for k, v in stored.items() if k not in ("provenance", "config_hash")}
    return None if same_up_to_float(stored, want_cfg, tolerant) else "khac ngoai dung sai float HP loguniform"


def _git_show(commit: str, path: str) -> str:
    out = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if out.returncode != 0:
        raise ValueError(f"khong doc duoc {path} tai commit {commit}: {out.stderr.strip()[:200]}")
    return out.stdout


def _matrix_rows(text: str, experiment: str) -> list[dict]:
    return [r for r in csv.DictReader(text.splitlines()) if r["experiment"] == experiment]


_RESOLVE_IN_SNAPSHOT = """
import json, sys
sys.meta_path[:] = [f for f in sys.meta_path if not type(f).__module__.startswith("__editable__")]
sys.path.insert(0, sys.argv[1])
import btl7, btl7.runner as R
from btl7.config import load_all_model_configs, load_project_config
p, m = load_project_config(), load_all_model_configs()
ids = json.loads(sys.stdin.read())
print(json.dumps({"btl7_file": btl7.__file__,
                  "configs": {i: R.resolve(R.load_matrix_row(i), p, m) for i in ids},
                  "loguniform": {k: [h for h, s in v["search_space"].items() if s["dist"] == "loguniform"]
                                 for k, v in m.items()}}))
"""


def resolve_at(commit: str, experiment: str, run_ids: list[str]) -> tuple[dict, dict]:
    """Resolve run_ids bang CODE + config + ma tran TAI commit (git worktree tam; review GD3-E2-M1).
    data/processed khong nam trong Git: dung ban hien tai, chi khi checksums.json bang ban sao da commit tai snapshot
    (results/data_audit/processed_checksums.json). Dong ma tran cua experiment phai giong het hien tai (cung tap run).
    Tra ({run_id: resolved config}, {model: [khoa HP loguniform]})."""
    snap = load_strict_json(_git_show(commit, "results/data_audit/processed_checksums.json"))
    if load_strict_json((ROOT / "data" / "processed" / "checksums.json").read_text()) != snap:
        raise ValueError(f"data/processed/checksums.json khac ban da commit tai {commit}")
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        now = _matrix_rows(f.read(), experiment)
    if _matrix_rows(_git_show(commit, "configs/run_matrix.csv"), experiment) != now:
        raise ValueError(f"dong ma tran {experiment} tai {commit} khac hien tai")
    tmp = Path(tempfile.mkdtemp(prefix="btl7_resolve_"))
    wt = tmp / "wt"
    try:
        add = subprocess.run(["git", "worktree", "add", "--detach", "-q", str(wt), commit], cwd=ROOT,
                             capture_output=True, text=True)
        if add.returncode != 0:
            raise ValueError(f"khong tao duoc worktree tai {commit}: {add.stderr.strip()[:200]}")
        (wt / "data").mkdir(exist_ok=True)
        (wt / "data" / "processed").symlink_to(ROOT / "data" / "processed", target_is_directory=True)
        out = subprocess.run([sys.executable, "-I", "-c", _RESOLVE_IN_SNAPSHOT, str(wt)], input=json.dumps(run_ids),
                             cwd=wt, capture_output=True, text=True)
        if out.returncode != 0:
            raise ValueError(f"resolve tai {commit} loi: {out.stderr.strip()[-300:]}")
        res = load_strict_json(out.stdout)
        if not Path(res["btl7_file"]).resolve().is_relative_to(wt.resolve()):
            raise ValueError(f"resolver khong chay tu snapshot: {res['btl7_file']}")
        return res["configs"], res["loguniform"]
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=ROOT, capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def check(experiment: str, results: Path, include_optional: bool = False, only=None,
          expected_commit: str | None = None, config_commit: str | None = None) -> dict:
    project, models = load_project_config(), load_all_model_configs()
    if config_commit is not None and config_commit != expected_commit:
        raise ValueError("--config-commit phai bang --expected-commit (resolve theo dung commit da tao run)")
    budget = project["tuning"]["budget_exceptions"]
    exempt = budget["runs"] if expected_commit == budget["git_head"] else {}     # mien tru chi cho commit da quyet dinh
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        ids = [r["run_id"] for r in csv.DictReader(f)
               if r["experiment"] == experiment and (include_optional or r["optional"] != "True")]
    unknown = [r for r in exempt if r.split("/")[0] == experiment and r not in ids]
    if unknown:
        raise ValueError(f"budget_exceptions co run khong thuoc ma tran: {unknown}")
    if only is not None:
        ids = [i for i in ids if i in only]
    legacy = load_legacy(experiment)
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        official = any(r["official"] == "True" for r in csv.DictReader(f) if r["experiment"] == experiment)
    if official and legacy is None and not (expected_commit and GIT_SHA.fullmatch(expected_commit)):
        raise ValueError(f"{experiment} co run chinh thuc: can expected_commit (sha 40 ky tu)")
    manifest = _read_manifest(results / "manifest.csv")
    snapshot = None
    if config_commit and legacy is None:
        present = [r for r in ids if r not in exempt and (results / "runs" / r).exists()]
        snapshot = resolve_at(config_commit, experiment, present) if present else ({}, {})
    problems, groups, exempted, float_tol = {}, {}, [], []
    for rid in ids:
        d = results / "runs" / rid
        if rid in exempt:
            if d.exists():
                problems[rid] = "nam trong budget_exceptions nhung co thu muc run (cap nhat danh sach mien tru)"
            else:
                exempted.append(rid)
            continue
        if not d.exists():
            problems[rid] = "thieu"
            continue
        if legacy is not None:
            reason = validate_legacy_run(d, rid, legacy, project)
        else:
            reason = validate_run(d, rid, project, expected_commit)
            if reason is None:
                if snapshot is not None:
                    want_cfg = snapshot[0][rid]
                    tolerant = {f"hp.{k}" for k in snapshot[1][rid.split("/")[1]]}
                else:
                    want_cfg = resolve(load_matrix_row(rid), project, models)
                    tolerant = tolerant_paths(models[rid.split("/")[1]])
                want = config_hash(want_cfg)
                got = json.loads((d / "metrics.json").read_text())["config_hash"]
                if got != want:
                    reason = float_drift_reason(d, want_cfg, tolerant)
                    if reason is None:
                        float_tol.append(rid)
                    else:
                        reason = f"config_hash {got[:12]} != gia tri resolve lai {want[:12]} ({reason})"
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
    return {"expected": len(ids) - len(exempted), "problems": problems, "exempted": exempted, "float_tol": float_tol}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--include-optional", action="store_true")
    ap.add_argument("--expected-commit")
    ap.add_argument("--config-commit", help="resolve lai bang config.json + configs/models tai commit nay")
    args = ap.parse_args()
    try:
        res = check(args.experiment, Path(args.results), args.include_optional, expected_commit=args.expected_commit,
                    config_commit=args.config_commit)
    except ValueError as exc:
        ap.error(str(exc))
    for rid, why in list(res["problems"].items())[:50]:
        print(f"FAIL {rid}: {why}")
    if res["float_tol"]:
        print(f"{len(res['float_tol'])} run: config_hash khac gia tri resolve lai chi do so thuc lech <= {FLOAT_REL_TOL} "
              f"(libm khac nen tang), moi truong khac khop")
    for rid in res["exempted"]:
        print(f"MIEN TRU {rid}: {load_project_config()["tuning"]["budget_exceptions"]["runs"][rid]}")
    print(f"{args.experiment}: {res['expected'] - len(res['problems'])}/{res['expected']} run hop le"
          + (f" (+{len(res['exempted'])} mien tru, config.json -> tuning.budget_exceptions)" if res["exempted"] else ""))
    return 1 if res["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
