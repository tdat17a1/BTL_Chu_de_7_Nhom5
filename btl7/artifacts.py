"""Hoan tat, kiem tra va gop artifact cua run (PROJECT_SPEC muc 10.3; review R8-H3, R8-H4).

- `complete.json` duoc ghi CUOI CUNG (file tam + os.replace): sha256 cua MOI file trong thu muc run. Chi run co
  complete.json hop le moi duoc coi la xong (bo qua khi chay lai, dong bo, gop).
- `validate_run`: parse JSON, tap file khop complete.json, sha256 tung file, run_id khop duong dan, config_hash khop
  giua metrics / config / complete va tinh lai duoc tu config, schema metrics, preds.npz dung tap va do dai, cong
  code sach voi run chinh thuc.
- `merge_runs`: gop thu muc results nguon vao dich, fail-closed: khong ghi de run hop le khac noi dung, chep qua
  staging + rename, gop manifest theo dong (ghi file tam + replace). Run tuning: moi nhom (mo hinh, feature_set,
  anchor) chi mot runtime (fingerprint).
Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import csv
import json
import re
import os
import shutil
import uuid
from pathlib import Path

import numpy as np

from btl7.config import config_hash
from btl7.data import sha256_file

COMPLETE = "complete.json"
MANIFEST_COLUMNS = ["run_id", "experiment", "model", "status", "config_hash", "git_head", "git_dirty", "host",
                    "started_utc", "seconds", "error"]
REQUIRED_FILES = {"metrics.json", "config.json", "rng_state.json", "preds.npz", "run.log"}
STAGING = ".staging"
GIT_SHA = re.compile(r"[0-9a-f]{40}")


def write_completion(out: Path, run_id: str, cfg_hash: str) -> None:
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name != COMPLETE)
    data = {"version": 1, "run_id": run_id, "config_hash": cfg_hash, "files": {f: sha256_file(out / f) for f in files}}
    tmp = out / f"{COMPLETE}.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, out / COMPLETE)


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _check_content(d: Path, run_id: str, metrics: dict, cfg: dict, project: dict, require_runtime: bool,
                   expected_git_head: str | None = None) -> str | None:
    """Kiem tra noi dung chung cho run moi va run legacy (sau khi tap file / sha256 da dung).
    expected_git_head: commit dang nghiem thu; run chinh thuc phai co git_head dung bang (review R10-H1)."""
    from btl7.repro import check_fingerprint_schema
    from btl7.runner import check_dl_device, check_host_allowed, is_tuning, load_matrix_row, validate_metrics

    if not (metrics.get("run_id") == cfg.get("run_id") == run_id):
        return "run_id trong metrics/config khong khop duong dan"
    if metrics.get("config_hash") != cfg.get("config_hash"):
        return "config_hash khong khop giua metrics / config"
    core = {k: v for k, v in cfg.items() if k not in ("provenance", "config_hash")}
    if config_hash(core) != cfg["config_hash"]:
        return "config_hash khong tinh lai duoc tu config.json"
    tuning = is_tuning(cfg, project)
    validate_metrics(metrics, project, tuning=tuning)
    sp = project["splits"]
    with np.load(d / "preds.npz") as z:
        want = {"preds_val"} if tuning else {"preds_val", "preds_test"}
        if set(z.files) != want:
            return f"preds.npz co {sorted(z.files)}, can {sorted(want)}"
        for key in want:
            split = key.split("_")[1]
            if z[key].shape != (sp[split]["stop"] - sp[split]["start"],) or z[key].dtype != np.float32:
                return f"{key} sai do dai/kieu"
    prov = cfg.get("provenance", {})
    if cfg.get("official"):
        head = prov.get("git_head")
        if not (isinstance(head, str) and GIT_SHA.fullmatch(head)) or prov.get("git_dirty") is not False:
            return "run chinh thuc nhung provenance khong sach (git_head 40 hex, git_dirty = False)"
        if expected_git_head is not None and head != expected_git_head:
            return f"run chinh thuc tu commit {head[:12]} != commit nghiem thu {expected_git_head[:12]}"
    host = metrics.get("host")                                       # host phai thoa host_policy cua ma tran
    if prov.get("host") != host:
        return f"host metrics {host} != provenance {prov.get('host')}"
    check_host_allowed(load_matrix_row(run_id)["host_policy"], host)
    if not require_runtime:
        return None
    rt, prt = metrics.get("runtime") or {}, prov.get("runtime") or {}
    if rt.get("host") != host:
        return f"host runtime {rt.get('host')} != host metrics {host}"
    if not rt.get("fingerprint_digest") or rt["fingerprint_digest"] != prt.get("fingerprint_digest"):
        return "fingerprint metrics.runtime != config.provenance.runtime"
    reason = check_fingerprint_schema(prt)                         # tap khoa theo thiet bi + digest tinh lai duoc
    if reason:
        return f"provenance.runtime: {reason}"
    if cfg.get("family") == "dl":
        check_dl_device(host, prt.get("device"), project)
        if (metrics.get("model_info") or {}).get("determinism", {}).get("device") != prt.get("device"):
            return "thiet bi trong model_info != provenance.runtime.device"
    elif prt.get("device") is not None:
        return "mo hinh ML nhung runtime co device"
    return None


def _check_files(d: Path, files: dict) -> str | None:
    on_disk = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file() and p.name != COMPLETE}
    if on_disk != set(files):
        return f"tap file khac danh sach: thua {sorted(on_disk - set(files))}, thieu {sorted(set(files) - on_disk)}"
    if REQUIRED_FILES - on_disk:
        return f"thieu file bat buoc: {sorted(REQUIRED_FILES - on_disk)}"
    for name, sha in files.items():
        if sha256_file(d / name) != sha:
            return f"sha256 khong khop: {name}"
    return None


def validate_run(d: Path, run_id: str, project: dict, expected_git_head: str | None = None) -> str | None:
    """None neu run (hop dong complete.json) hoan chinh va nhat quan; nguoc lai ly do. Truyen expected_git_head de
    nghiem thu run chinh thuc theo dung commit (bat buoc o execute/merge/check_complete)."""
    try:
        comp = _load(d / COMPLETE)
        if comp.get("run_id") != run_id:
            return f"complete.json run_id {comp.get('run_id')} != {run_id}"
        reason = _check_files(d, comp["files"])
        if reason:
            return reason
        metrics, cfg = _load(d / "metrics.json"), _load(d / "config.json")
        if metrics.get("config_hash") != comp["config_hash"]:
            return "config_hash khong khop giua metrics / complete"
        return _check_content(d, run_id, metrics, cfg, project, require_runtime=True,
                              expected_git_head=expected_git_head)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------------------------------------------------- legacy (R9-H2)
LEGACY_DIR = Path(__file__).resolve().parent.parent / "configs" / "legacy"


def load_legacy(experiment: str) -> dict | None:
    """Danh sach run legacy (truoc hop dong complete.json) duoc cong nhan theo snapshot goc, vd. E1 @ c3b2bf1."""
    path = LEGACY_DIR / f"{experiment}.json"
    return _load(path) if path.exists() else None


def validate_legacy_run(d: Path, run_id: str, legacy: dict, project: dict) -> str | None:
    """Run legacy: tap file + sha256 dung nhu da ghim, config_hash = gia tri goc, git_head = snapshot goc, sach.
    Khong resolve lai bang config hien tai (config_hash goc thuoc snapshot cu)."""
    try:
        entry = legacy["runs"].get(run_id)
        if entry is None:
            return "khong co trong danh sach legacy"
        reason = _check_files(d, entry["files"])
        if reason:
            return reason
        metrics, cfg = _load(d / "metrics.json"), _load(d / "config.json")
        if not (metrics.get("config_hash") == cfg.get("config_hash") == entry["config_hash"]):
            return "config_hash khac gia tri legacy da ghim"
        prov = cfg.get("provenance", {})
        if prov.get("git_head") != legacy["git_head"] or prov.get("git_dirty") is not False:
            return f"provenance git {prov.get('git_head')} dirty={prov.get('git_dirty')} != snapshot legacy"
        return _check_content(d, run_id, metrics, cfg, project, require_runtime=False)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------------------------------------------------- manifest
def expected_manifest_fields(d: Path, run_id: str) -> dict:
    """Cac truong mot dong manifest 'ok' phai khop voi artifact (review R9-H3)."""
    metrics, cfg = _load(d / "metrics.json"), _load(d / "config.json")
    prov = cfg.get("provenance", {})
    exp, model = run_id.split("/")[:2]
    return {"run_id": run_id, "experiment": exp, "model": model, "status": "ok", "config_hash": metrics["config_hash"],
            "git_head": str(prov.get("git_head") or ""), "git_dirty": str(prov.get("git_dirty")),
            "host": str(metrics.get("host"))}


def manifest_row_matches(row: dict, expected: dict) -> bool:
    return all(str(row.get(k, "")) == v for k, v in expected.items())


def ensure_manifest_ok(results: Path, run_id: str, d: Path) -> bool:
    """Run da hoan tat nhung manifest thieu dong 'ok' khop artifact (vd. bi ngat sau complete.json): them DUNG MOT
    dong phuc hoi. Tra ve True neu da them (review R9-H1)."""
    want = expected_manifest_fields(d, run_id)
    rows = _read_manifest(results / "manifest.csv")
    if any(manifest_row_matches(r, want) for r in rows):
        return False
    write_manifest_atomic(results / "manifest.csv",
                          rows + [{**{c: "" for c in MANIFEST_COLUMNS}, **want,
                                   "error": "recovered: run da hoan tat, manifest thieu dong ok"}])
    return True


def group_key(run_id: str) -> tuple:
    """Nhom tuning: (experiment, model, feature_set, preprocessing, n, seed) - bo variant (trial)."""
    exp, model, fs, prep, _variant, n, seed = run_id.split("/")
    return exp, model, fs, prep, n, seed


def fingerprint_of(d: Path) -> str | None:
    try:
        return _load(d / "metrics.json")["runtime"]["fingerprint_digest"]
    except (OSError, KeyError, ValueError, TypeError):
        return None


def runtime_key(d: Path) -> tuple | None:
    """(fingerprint runtime, git_head) - mot nhom tuning phai cung ca hai (review R10-H1)."""
    try:
        return fingerprint_of(d), _load(d / "config.json")["provenance"]["git_head"]
    except (OSError, KeyError, ValueError, TypeError):
        return None


def group_fingerprints(results: Path, run_id: str, project: dict) -> dict[str, tuple]:
    """{run_id: (fingerprint, git_head)} cua cac run HOP LE da co trong cung nhom tuning."""
    exp, model, fs, prep, n, seed = group_key(run_id)
    out = {}
    base = results / "runs" / exp / model / fs / prep
    for d in sorted(base.glob(f"*/{n}/{seed}")) if base.exists() else []:
        rid = "/".join([exp, model, fs, prep, d.parent.parent.name, n, seed])
        if (d / COMPLETE).exists() and validate_run(d, rid, project) is None:
            out[rid] = runtime_key(d)
    return out


def _run_dirs(results: Path, experiment: str, run_ids=None) -> list[tuple[str, Path]]:
    """Moi thu muc run (do sau = run_id 7 thanh phan), ke ca run do dang chua co metrics.json/complete.json."""
    base = results / "runs" / experiment
    found = []
    for d in sorted(base.glob("*/*/*/*/*/*")) if base.exists() else []:
        rid = d.relative_to(results / "runs").as_posix()
        if any(part.startswith(".") for part in rid.split("/")):     # .staging, .<seed>.inprogress
            continue
        if d.is_dir() and (run_ids is None or rid in run_ids):
            found.append((rid, d))
    return found


def _read_manifest(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{c: r.get(c, "") for c in MANIFEST_COLUMNS} for r in csv.DictReader(f)]


def write_manifest_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _same_completion(a: Path, b: Path) -> bool:
    return _load(a / COMPLETE)["files"] == _load(b / COMPLETE)["files"]


def merge_runs(src: Path, dst: Path, experiment: str, project: dict, run_ids=None,
               expected_git_head: str | None = None) -> dict:
    """Gop src/runs/<experiment> (+ manifest) vao dst. Khong bao gio ghi de run hop le khac noi dung.
    expected_git_head: run chinh thuc (nguon va dich) phai tu dung commit nay; gap run chinh thuc ma expected_git_head
    thieu / khong phai sha 40 hex -> tu choi run do (khong chep, khong nhap manifest) - fail-closed ngay trong API, khong
    dua vao caller (review R11-M1).

    stats: copied, replaced_incomplete, same, rejected [(run_id, ly do)], conflicts [(run_id, ly do)],
    manifest_rows_added.
    """
    stats = {"copied": [], "replaced_incomplete": [], "same": [], "rejected": [], "conflicts": [],
             "manifest_rows_added": 0}
    accepted = {}                                                    # run_id -> truong manifest phai khop
    plan = []
    for rid, sdir in _run_dirs(src, experiment, run_ids):
        reason = validate_run(sdir, rid, project, expected_git_head)
        if reason is None and _load(sdir / "config.json").get("official") and \
                not (isinstance(expected_git_head, str) and GIT_SHA.fullmatch(expected_git_head)):
            reason = "run chinh thuc nhung merge khong co expected_git_head (sha 40 hex)"
        if reason:
            stats["rejected"].append((rid, reason))
            continue
        tdir = dst / "runs" / rid
        if tdir.exists() and (tdir / COMPLETE).exists():            # dich da hoan tat: khong bao gio ghi de
            treason = validate_run(tdir, rid, project, expected_git_head)
            if treason:
                stats["conflicts"].append((rid, f"dich da hoan tat nhung hong ({treason}); can xu ly tay"))
            elif _same_completion(sdir, tdir):
                stats["same"].append(rid)
                accepted[rid] = expected_manifest_fields(tdir, rid)
            else:
                stats["conflicts"].append((rid, "dich da co run hop le khac noi dung (khong ghi de)"))
            continue
        plan.append((rid, sdir, tdir))
    if experiment in project["artifacts"]["metrics_schema"]["tuning_exception"]["experiments"]:
        groups = {}
        for rid in [r for r, _, _ in plan] + stats["same"]:
            groups.setdefault(group_key(rid), set())
        for key in groups:
            prints = {runtime_key(s) for r, s, _ in plan if group_key(r) == key}
            prints |= set(group_fingerprints(dst, "/".join([*key[:4], "x", *key[4:]]), project).values())
            if len(prints) > 1:
                bad = [r for r, _, _ in plan if group_key(r) == key]
                stats["conflicts"] += [(r, f"nhom tuning co nhieu runtime/commit: {sorted(map(str, prints))}")
                                       for r in bad]
                plan = [p for p in plan if p[0] not in bad]
    for rid, sdir, tdir in plan:
        stage = dst / "runs" / STAGING / uuid.uuid4().hex
        shutil.copytree(sdir, stage)
        reason = validate_run(stage, rid, project, expected_git_head)
        if reason:
            shutil.rmtree(stage)
            stats["rejected"].append((rid, f"sau khi chep: {reason}"))
            continue
        existed = tdir.exists()
        if existed:                                                  # dich chua co complete.json (do dang): thay
            old = dst / "runs" / STAGING / f"old-{uuid.uuid4().hex}"
            os.replace(tdir, old)
        tdir.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, tdir)
        if existed:
            shutil.rmtree(old)
        stats["replaced_incomplete" if existed else "copied"].append(rid)
        accepted[rid] = expected_manifest_fields(tdir, rid)
    staging = dst / "runs" / STAGING
    if staging.exists() and not any(staging.iterdir()):
        staging.rmdir()

    # manifest: giu moi dong cua dich; them dong 'ok' cua run da chap nhan khi experiment/model/host/git/config_hash
    # khop artifact, va dong error/crashed (lich su)
    have = _read_manifest(dst / "manifest.csv")
    keys = {tuple(r.values()) for r in have}
    new = []
    for row in _read_manifest(src / "manifest.csv"):
        if row["experiment"] != experiment or (run_ids is not None and row["run_id"] not in run_ids):
            continue
        ok = row["status"] == "ok" and row["run_id"] in accepted and manifest_row_matches(row, accepted[row["run_id"]])
        if (ok or row["status"] in ("error", "crashed")) and tuple(row.values()) not in keys:
            new.append(row)
            keys.add(tuple(row.values()))
    if new or not (dst / "manifest.csv").exists():
        write_manifest_atomic(dst / "manifest.csv", have + new)
    stats["manifest_rows_added"] = len(new)
    return stats
