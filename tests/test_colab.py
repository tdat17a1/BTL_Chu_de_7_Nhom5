"""E2 tren Colab (review R8): host/thiet bi, fingerprint, hoan tat + kiem tra + gop artifact, dong bo, cong
tai lap, cuBLAS, provenance cache. Khong can GPU hay data/processed."""

import copy
import csv
import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest

from btl7 import artifacts, runner
from btl7.config import ROOT, config_hash, load_project_config
from btl7.tuning import assert_single_host

PROJECT = load_project_config()
TRIAL = "E2/mlp/all/standard/trial_{:02d}/n10000/seed2026"
PKGS = {"numpy": "2.5.4", "pandas": "3.0.6", "scipy": "1.18.1", "scikit-learn": "1.9.1", "lightgbm": "4.7.0",
        "torch": "2.14.1", "psutil": "7.2.2"}


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------- host / thiet bi
def test_e2_is_colab_only_and_other_policies_unchanged():
    with open(ROOT / "configs" / "run_matrix.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    colab_min = PROJECT["compute"]["colab_allowed_min_n"]
    for r in rows:
        if r["experiment"] == "E2":
            assert r["host_policy"] == "colab_only", r["run_id"]
        elif r["experiment"] == "E1":
            assert r["host_policy"] == "local_m2_only"
        elif r["model"] != "probe":
            assert r["host_policy"] == ("local_or_colab" if int(r["n"]) >= colab_min else "local"), r["run_id"]
    runner.check_host_allowed("colab_only", "colab")
    with pytest.raises(RuntimeError, match="colab_only"):
        runner.check_host_allowed("colab_only", "local_m2")


def test_env_var_cannot_fake_colab(monkeypatch):
    """R8-H1: BTL7_HOST / COLAB_RELEASE_TAG khong du de M2 hoac may Linux bat ky tu nhan la Colab."""
    monkeypatch.setenv("BTL7_HOST", "colab")
    monkeypatch.setenv("COLAB_RELEASE_TAG", "fake")
    if runner.platform.system() == "Darwin":
        assert runner.detect_host() == "local_m2"
        with pytest.raises(RuntimeError):
            runner.check_host_allowed("colab_only", runner.detect_host())
    monkeypatch.setattr(runner.platform, "system", lambda: "Linux")
    monkeypatch.setattr(runner, "Path", lambda p: type("P", (), {"is_dir": lambda self: False,
                                                                 "glob": lambda self, g: iter(())})())
    assert runner.detect_host().startswith("unknown:")                 # Linux + bien moi truong, khong co /content


def test_dl_must_use_host_device():
    runner.check_dl_device("colab", "cuda", PROJECT)
    runner.check_dl_device("local_m2", "mps", PROJECT)
    for host, dev in [("colab", "cpu"), ("colab", "mps"), ("local_m2", "cpu")]:
        with pytest.raises(RuntimeError, match="can thiet bi"):
            runner.check_dl_device(host, dev, PROJECT)


def test_fingerprint_ignores_session_but_not_device(monkeypatch):
    from btl7.repro import runtime_fingerprint

    monkeypatch.setenv("HOSTNAME", "phien-a")
    a = runtime_fingerprint(None)
    monkeypatch.setenv("HOSTNAME", "phien-b")
    b = runtime_fingerprint(None)
    assert a["session"] != b["session"] and a["fingerprint_digest"] == b["fingerprint_digest"]
    assert runtime_fingerprint("mps")["fingerprint_digest"] != a["fingerprint_digest"]


def test_assert_single_host_uses_fingerprint():
    assert assert_single_host([{"host": "colab", "fingerprint_digest": "A"}] * 2) == "colab"
    with pytest.raises(ValueError, match="nhieu"):
        assert_single_host([{"host": "colab", "fingerprint_digest": "A"}, {"host": "colab", "fingerprint_digest": "B"}])
    with pytest.raises(ValueError, match="nhieu"):
        assert_single_host([{"host": "colab", "fingerprint_digest": "A"}, {"host": "local_m2", "fingerprint_digest": "A"}])


# ------------------------------------------------------------------------------------------- run gia hop le
def _runtime(fp_extra=None, device="cuda", host="colab"):
    from btl7.repro import fingerprint_digest

    fp = {"fingerprint_version": 1, "system": "Linux", "machine": "x86_64", "cpu_model": "Xeon", "cpu_count": 2,
          "python_version": "3.12.12",
          "package_versions": dict(PKGS), "device": device}
    if device == "cuda":
        fp.update(gpu="Tesla T4", torch_cuda="12.8", cudnn=91000, nvidia_driver="550.54")
    fp.update(fp_extra or {})
    return {**fp, "session": {"HOSTNAME": "phien"}, "fingerprint_digest": fingerprint_digest(fp)}


def make_run(results, run_id, fingerprint=None, seed_val=0, host="colab", device="cuda", metrics_fp=None,
             official=False, git_head=None):
    """Thu muc run tuning HOP LE theo validate_run (khong can du lieu that). fingerprint: gia tri 'gpu' de tao
    runtime khac nhau; metrics_fp: ghi de fingerprint trong metrics (de tao lech)."""
    d = results / "runs" / run_id
    d.mkdir(parents=True)
    rt = _runtime({"gpu": fingerprint} if fingerprint else None, device=device)
    core = {"run_id": run_id, "experiment": "E2", "model": run_id.split("/")[1], "family": "dl", "official": official,
            "seed": seed_val}
    core["config_hash"] = config_hash({k: v for k, v in core.items()})
    prov = {"git_head": git_head, "git_dirty": not official, "host": host, "runtime": rt}
    (d / "config.json").write_text(json.dumps({**core, "provenance": prov}))
    one = {"rows": 1, "label_counts": {"0": 0, "1": 1}, "signal_ratio": 1.0, "index_digest": "x", "mask_sha256": None,
           "metrics": {k: 0.5 for k in ["roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold", "accuracy_at_0.5"]}}
    metrics = {"run_id": run_id, "config_hash": core["config_hash"], "host": host, "train_auc_subset": {},
               "generalization_gap": 0.0, "cost": {}, "eval_sets": {s: copy.deepcopy(one) for s in ("clean_val", "val_original")},
               "selection": {"selection_set": "clean_val", "early_stopping_metric": "clean_val roc_auc",
                             "checkpoint_rule": "best_clean_val_auc", "threshold": {"source": "clean_val"}},
               "model_info": {"determinism": {"device": device}},
               "runtime": {"host": host, "fingerprint_digest": metrics_fp or rt["fingerprint_digest"]}}
    (d / "metrics.json").write_text(json.dumps(metrics))
    sp = PROJECT["splits"]["val"]
    np.savez_compressed(d / "preds.npz", preds_val=np.full(sp["stop"] - sp["start"], 0.5 + seed_val * 1e-3, np.float32))
    (d / "rng_state.json").write_text("{}")
    (d / "run.log").write_text("log\n")
    artifacts.write_completion(d, run_id, core["config_hash"])
    return d


def manifest(path, rows):
    artifacts.write_manifest_atomic(path, [{c: r.get(c, "") for c in artifacts.MANIFEST_COLUMNS} for r in rows])


def ok_row(results, run_id):
    return artifacts.expected_manifest_fields(results / "runs" / run_id, run_id)


def test_completion_and_validation(tmp_path):
    d = make_run(tmp_path, TRIAL.format(0))
    assert artifacts.validate_run(d, TRIAL.format(0), PROJECT) is None
    assert "run_id" in artifacts.validate_run(d, TRIAL.format(1), PROJECT)
    (d / "extra.txt").write_text("x")
    assert "tap file" in artifacts.validate_run(d, TRIAL.format(0), PROJECT)


@pytest.mark.parametrize("tamper, match", [
    ("metrics_edit", "sha256"),                                       # sua metrics.json sau khi hoan tat
    ("metrics_run_id", "run_id"),                                     # run_id sai, complete.json ghi lai cho khop
    ("config_hash", "tinh lai"),                                      # config_hash sai o ca 3 noi
    ("bad_json", "JSONDecodeError"),
    ("missing_preds", "thieu file"),
])
def test_validator_rejects_inconsistent_runs(tmp_path, tamper, match):
    """R8-H4 (1)(2): metrics/config bi sua, run_id sai, hash sai, JSON hong, thieu file."""
    rid = TRIAL.format(0)
    d = make_run(tmp_path, rid)
    m, c = json.loads((d / "metrics.json").read_text()), json.loads((d / "config.json").read_text())
    if tamper == "metrics_edit":
        m["eval_sets"]["clean_val"]["metrics"]["roc_auc"] = 0.99
        (d / "metrics.json").write_text(json.dumps(m))
    elif tamper == "metrics_run_id":
        m["run_id"] = "WRONG/RUN"
        (d / "metrics.json").write_text(json.dumps(m))
        artifacts.write_completion(d, rid, c["config_hash"])
    elif tamper == "config_hash":
        for obj in (m, c):
            obj["config_hash"] = "tampered"
        (d / "metrics.json").write_text(json.dumps(m))
        (d / "config.json").write_text(json.dumps(c))
        artifacts.write_completion(d, rid, "tampered")
    elif tamper == "bad_json":
        (d / "metrics.json").write_text("{khong phai json")
        artifacts.write_completion(d, rid, c["config_hash"])
    else:
        (d / "preds.npz").unlink()
        artifacts.write_completion(d, rid, c["config_hash"])
    assert match in artifacts.validate_run(d, rid, PROJECT)


# ------------------------------------------------------------------------------------------- merge (R8-H4)
def test_merge_copies_valid_and_skips_identical(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0))
    manifest(src / "manifest.csv", [ok_row(src, TRIAL.format(0))])
    manifest(dst / "manifest.csv", [{"run_id": "E1/local", "experiment": "E1", "status": "ok"}])
    s1 = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert s1["copied"] == [TRIAL.format(0)] and s1["manifest_rows_added"] == 1 and not s1["conflicts"]
    assert artifacts.validate_run(dst / "runs" / TRIAL.format(0), TRIAL.format(0), PROJECT) is None
    s2 = artifacts.merge_runs(src, dst, "E2", PROJECT)                # gop lai: idempotent
    assert s2["same"] == [TRIAL.format(0)] and s2["manifest_rows_added"] == 0
    ids = [r["run_id"] for r in artifacts._read_manifest(dst / "manifest.csv")]
    assert ids == ["E1/local", TRIAL.format(0)]
    assert not (dst / "runs" / artifacts.STAGING).exists()


def test_merge_never_overwrites_and_flags_damaged_target(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0), seed_val=1)                         # cung run_id, noi dung khac
    make_run(dst, TRIAL.format(0), seed_val=2)
    make_run(src, TRIAL.format(1))
    t1 = make_run(dst, TRIAL.format(1))                               # cung noi dung nhung dich bi hong
    with np.load(t1 / "preds.npz") as z:
        np.savez_compressed(t1 / "preds.npz", preds_val=z["preds_val"] + 1)
    before = (dst / "runs" / TRIAL.format(0) / "complete.json").read_text()
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert {r for r, _ in stats["conflicts"]} == {TRIAL.format(0), TRIAL.format(1)}
    assert not stats["copied"] and not stats["same"]
    assert (dst / "runs" / TRIAL.format(0) / "complete.json").read_text() == before


def test_merge_replaces_only_incomplete_target(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0))
    partial = dst / "runs" / TRIAL.format(0)                          # push bi ngat: chua co complete.json
    partial.mkdir(parents=True)
    (partial / "metrics.json").write_text("{}")
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert stats["replaced_incomplete"] == [TRIAL.format(0)]
    assert artifacts.validate_run(partial, TRIAL.format(0), PROJECT) is None


def test_merge_rejects_source_and_manifest_out_of_scope(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0))
    bad = make_run(src, TRIAL.format(1))
    (bad / "run.log").write_text("da sua")                            # sha256 khong khop
    manifest(src / "manifest.csv", [ok_row(src, TRIAL.format(0)), ok_row(src, TRIAL.format(1)),
                                    {"run_id": "E3/unrelated", "experiment": "E3", "status": "ok"},
                                    {"run_id": TRIAL.format(2), "experiment": "E2", "status": "error"},
                                    {**ok_row(src, TRIAL.format(0)), "config_hash": "khac"}])
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert stats["copied"] == [TRIAL.format(0)] and [r for r, _ in stats["rejected"]] == [TRIAL.format(1)]
    rows = artifacts._read_manifest(dst / "manifest.csv")
    assert [(r["run_id"], r["status"]) for r in rows] == [(TRIAL.format(0), "ok"), (TRIAL.format(2), "error")]


def test_merge_rejects_second_runtime_in_tuning_group(tmp_path):
    """R8-H1 (4): hai runtime cung nhan 'colab' nhung fingerprint khac -> xung dot, khong chep."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(dst, TRIAL.format(0), fingerprint="Tesla T4")
    make_run(src, TRIAL.format(1), fingerprint="NVIDIA L4")
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert [r for r, _ in stats["conflicts"]] == [TRIAL.format(1)] and not stats["copied"]
    assert list(artifacts.group_fingerprints(dst, TRIAL.format(5), PROJECT)) == [TRIAL.format(0)]


def test_merge_results_cli_exit_code(tmp_path):
    src = tmp_path / "src"
    bad = make_run(src, TRIAL.format(0))
    (bad / "run.log").write_text("da sua")
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "merge_results.py"), str(src), "--experiment",
                          "E2", "--expected-commit", "a" * 40], capture_output=True, text=True, cwd=tmp_path)
    assert out.returncode == 1 and "sha256" in out.stdout


# ------------------------------------------------------------------------------------------- --sync-dir (R8-H3)
def test_pull_conflict_stops_and_keeps_local(tmp_path, monkeypatch):
    mod = _script("run_experiment")
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_expected_head", lambda experiment: None)   # run gia khong chinh thuc
    make_run(repo / "results", TRIAL.format(0), seed_val=1)
    make_run(drive / "results", TRIAL.format(0), seed_val=2)
    manifest(repo / "results" / "manifest.csv", [{"run_id": "E1/local", "experiment": "E1", "status": "ok"}])
    before = (repo / "results/runs" / TRIAL.format(0) / "complete.json").read_text()
    with pytest.raises(RuntimeError, match="xung dot"):
        mod.pull(drive, "E2")
    assert (repo / "results/runs" / TRIAL.format(0) / "complete.json").read_text() == before
    assert [r["run_id"] for r in artifacts._read_manifest(repo / "results" / "manifest.csv")] == ["E1/local"]


def test_push_then_pull_resume_preserves_local_manifest(tmp_path, monkeypatch):
    mod = _script("run_experiment")
    repo, drive = tmp_path / "repo", tmp_path / "drive"
    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_expected_head", lambda experiment: None)
    make_run(repo / "results", TRIAL.format(0))
    manifest(repo / "results" / "manifest.csv", [{"run_id": "E1/local", "experiment": "E1", "status": "ok"},
                                                 ok_row(repo / "results", TRIAL.format(0))])
    mod.push(drive, TRIAL.format(0))
    partial = drive / "results/runs" / TRIAL.format(1)                 # push do dang tren Drive
    partial.mkdir(parents=True)
    (partial / "preds.npz").write_bytes(b"cut")
    import shutil
    shutil.rmtree(repo / "results/runs")                              # phien moi: repo chi con manifest commit
    stats = mod.pull(drive, "E2")
    assert stats["copied"] == [TRIAL.format(0)] and [r for r, _ in stats["rejected"]] == [TRIAL.format(1)]
    ids = [r["run_id"] for r in artifacts._read_manifest(repo / "results" / "manifest.csv")]
    assert ids == ["E1/local", TRIAL.format(0)]                         # khong mat, khong nhan doi


def test_sync_dir_requires_experiment():
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "run_experiment.py"), "--run-id", "x",
                          "--sync-dir", "/tmp"], capture_output=True, text=True)
    assert out.returncode == 2 and "--sync-dir chi dung cung --experiment" in out.stderr


# ------------------------------------------------------------------------------------------- repro gate (R8-M1)
def _res(cuda_diff=0.0, cuda_epochs=(5, 5), cpu_epochs=(5, 5), mps_diff=None):
    zero = {"max_abs_pred_diff": 0.0, "abs_auc_diff": 0.0}
    r = {"cpu_vs_cpu": zero, "cuda_vs_cuda": {"max_abs_pred_diff": cuda_diff, "abs_auc_diff": 0.0},
         "cuda_vs_cpu": {"max_abs_pred_diff": 0.5, "abs_auc_diff": 0.01},
         "best_epoch": {"cpu_1": cpu_epochs[0], "cpu_2": cpu_epochs[1], "cuda_1": cuda_epochs[0],
                        "cuda_2": cuda_epochs[1]}}
    if mps_diff is not None:
        r["mps_vs_mps"] = {"max_abs_pred_diff": mps_diff, "abs_auc_diff": mps_diff}
        r["best_epoch"].update(mps_1=3, mps_2=4)
    return {"mlp": r}


def test_repro_gate_matches_spec_policy():
    """R8-M1 + R9-M1: CPU, CUDA la cong (nguong + checkpoint); MPS chi bao cao; Colab DL bat buoc CUDA."""
    gate, tol = _script("repro_check").gate, PROJECT["determinism"]["repro_test"]
    assert gate(_res(), tol, "dl", "colab") == []                      # cuda_vs_cpu lech nhieu: chi bao cao
    assert any("cuda_vs_cuda" in f for f in gate(_res(cuda_diff=1e-3), tol, "dl", "colab"))
    assert any("cuda best epoch" in f for f in gate(_res(cuda_epochs=(5, 6)), tol, "dl", "colab"))
    assert any("cpu best epoch" in f for f in gate(_res(cpu_epochs=(5, 6)), tol, "dl", "local_m2"))
    assert gate(_res(mps_diff=0.3), tol, "dl", "local_m2") == []       # MPS lech, khac epoch: khong FAIL
    no_cuda = {"mlp": {k: v for k, v in _res()["mlp"].items() if not k.startswith("cuda")}}
    assert any("can CUDA" in f for f in gate(no_cuda, tol, "dl", "colab"))
    assert gate(no_cuda, tol, "dl", "local_m2") == []
    zero = {"max_abs_pred_diff": 0.0, "abs_auc_diff": 0.0}
    assert gate({"lightgbm": {"cpu_vs_cpu": zero, "best_iteration": [132, 132]}}, tol, "lightgbm", "colab") == []
    assert any("best_iteration" in f for f in gate({"lightgbm": {"cpu_vs_cpu": zero, "best_iteration": [132, 133]}},
                                                   tol, "lightgbm", "colab"))


# ------------------------------------------------------------------------------------------- cuBLAS (R8-L1)
@pytest.mark.parametrize("value, ok", [(None, False), ("", False), ("INVALID", False), (":16:8", False),
                                       (":4096:8", True)])
def test_cublas_value_must_match_config(monkeypatch, value, ok):
    import torch

    from btl7 import trainer

    calls = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: calls.append("seed"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a: "GPU gia")
    monkeypatch.setattr(torch, "manual_seed", lambda s: calls.append("manual_seed"))
    if value is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
    if ok:
        assert trainer.seed_torch(0, torch.device("cuda"), 1)["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    else:
        with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
            trainer.seed_torch(0, torch.device("cuda"), 1)
        assert calls == []                                             # kiem TRUOC moi lenh seed/CUDA
    torch.use_deterministic_algorithms(True)


# ------------------------------------------------------------------------------------------- cache (R8-L2)
def test_cache_provenance_must_match(tmp_path):
    vp = _script("verify_processed")
    good = vp.provenance(PROJECT, "c" * 40)
    (tmp_path / "ok.json").write_text(json.dumps(good))
    assert vp.check_cache(PROJECT, tmp_path / "ok.json") == []
    for key in ("raw_sha256", "reference_sha256"):
        (tmp_path / "bad.json").write_text(json.dumps({**good, key: "0" * 64}))
        assert any(key in f for f in vp.check_cache(PROJECT, tmp_path / "bad.json"))
    assert "results/data_audit/processed_checksums.json" in PROJECT["provenance"]["code_paths"]


E2_COMMIT = "94574c9f9a36363ae0cdf72350648b300f771800"
EXEMPT = PROJECT["tuning"]["budget_exceptions"]["runs"]
HAS_DATA = (ROOT / "data" / "processed" / "checksums.json").exists()


def _readable_commit(old: str) -> str:
    """Ma commit doc duoc noi dung trong repo nay. Lich su Git da viet lai sau khi chay (docs/COMMIT_MAP.md): ban clone
    cong khai khong co object cua ma cu, nen dung ma hien tai tuong ung (cung cay ma nguon, config, ma tran)."""
    if subprocess.run(["git", "cat-file", "-e", f"{old}^{{commit}}"], cwd=ROOT, capture_output=True).returncode == 0:
        return old
    rows = {}
    for line in (ROOT / "docs" / "COMMIT_MAP.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and all(len(c) == 40 and set(c) <= set("0123456789abcdef") for c in cells[:2]):
            rows[cells[0]] = cells[1]
    assert old in rows, f"{old} khong co trong repo va khong co trong docs/COMMIT_MAP.md"
    return rows[old]


def test_readable_commit_maps_rewritten_history():
    """Ma cu E2 doc duoc: hoac object con trong repo, hoac thay bang ma hien tai trong COMMIT_MAP (cung cay btl7/,
    configs/, config.json)."""
    commit = _readable_commit(E2_COMMIT)
    assert commit == E2_COMMIT or commit.startswith("002b3e8")
    tree = lambda c, p: subprocess.run(["git", "rev-parse", f"{c}:{p}"], cwd=ROOT, capture_output=True,
                                       text=True, check=True).stdout.strip()
    assert tree(commit, "btl7") == tree("002b3e8371b7d1200b5adade02ecab52e96687fb", "btl7")


def test_check_complete_reports_missing_runs(tmp_path):
    """Mien tru chi ap dung cho commit da quyet dinh (budget_exceptions.git_head; review GD3-E2-M2)."""
    cc = _script("check_complete")
    res = cc.check("E2", tmp_path, expected_commit=E2_COMMIT)
    assert res["expected"] == 152 - len(EXEMPT) and len(res["problems"]) == 152 - len(EXEMPT)
    assert set(res["problems"].values()) == {"thieu"} and sorted(res["exempted"]) == sorted(EXEMPT)
    other = cc.check("E2", tmp_path, expected_commit="a" * 40)
    assert other["expected"] == 152 and len(other["problems"]) == 152 and other["exempted"] == []


def test_budget_exception_must_really_be_missing(tmp_path):
    """Run mien tru ma lai co thu muc -> FAIL (danh sach mien tru phai khop thuc te)."""
    rid = next(iter(EXEMPT))
    (tmp_path / "runs" / rid).mkdir(parents=True)
    res = _script("check_complete").check("E2", tmp_path, expected_commit=E2_COMMIT)
    assert "budget_exceptions" in res["problems"][rid] and rid not in res["exempted"]


def test_budget_exceptions_are_e2_matrix_runs():
    with open(ROOT / "configs" / "run_matrix.csv", encoding="utf-8") as f:
        e2 = {r["run_id"] for r in csv.DictReader(f) if r["experiment"] == "E2" and r["optional"] != "True"}
    assert set(EXEMPT) <= e2 and PROJECT["tuning"]["budget_exceptions"]["git_head"] == E2_COMMIT


def test_orchestrator_and_validator_agree_on_budget_scope(tmp_path):
    """R13-M1: runner va check_complete cung pham vi mien tru: chi o commit budget_exceptions.git_head."""
    rows, cc = _script("run_experiment").matrix_rows, _script("check_complete")
    for head, n in ((E2_COMMIT, 152 - len(EXEMPT)), ("b" * 40, 152)):
        scheduled = {r["run_id"] for r in rows("E2", None, None, False, head=head)}
        res = cc.check("E2", tmp_path, expected_commit=head)
        assert len(scheduled) == n == res["expected"]
        assert scheduled == set(res["problems"])                      # dung tap run validator doi
    assert len(rows("E2", None, None, False, include_budget_exceptions=True, head=E2_COMMIT)) == 152


def test_float_tolerance_only_for_loguniform_hp_and_finite():
    """GD3-E2-H1: chi hp.<loguniform> duoc lech <= 1e-12 tuong doi, ca hai huu han; moi thu khac khop chinh xac."""
    cc = _script("check_complete")
    tol = cc.tolerant_paths(runner.load_all_model_configs()["mlp"])
    assert tol == {"hp.lr", "hp.weight_decay"}
    a = {"hp": {"lr": 0.016996784516107623, "dropout": 0.1, "depth": 3}, "model": "mlp", "n": 1000000}
    same = lambda b: cc.same_up_to_float(a, b, tol)
    assert same({**a, "hp": {**a["hp"], "lr": 0.01699678451610761}})
    inf, nan = float("inf"), float("nan")
    for hp in ({"lr": 0.017}, {"lr": inf}, {"lr": -inf}, {"lr": nan}, {"depth": 4}, {"depth": 3.0},
               {"dropout": 0.1 + 1e-16}, {"dropout": inf}):                   # dropout: uniform, ngoai whitelist
        assert not same({**a, "hp": {**a["hp"], **hp}}), hp
    assert not same({k: v for k, v in a.items() if k != "n"}) and not same({**a, "model": "lgb"})
    assert not cc.same_up_to_float({"hp": {"lr": inf}}, {"hp": {"lr": -inf}}, tol)
    with pytest.raises(ValueError, match="Infinity"):
        cc.load_strict_json('{"dropout": Infinity}')
    with pytest.raises(ValueError, match="NaN"):
        cc.load_strict_json('{"lr": NaN}')


def test_config_commit_must_equal_expected_commit(tmp_path):
    with pytest.raises(ValueError, match="phai bang --expected-commit"):
        _script("check_complete").check("E2", tmp_path, expected_commit=E2_COMMIT, config_commit="a" * 40)


@pytest.mark.skipif(not HAS_DATA, reason="can data/processed (checksums.json)")
def test_resolve_at_runs_snapshot_code_and_config():
    """GD3-E2-M1: resolve bang code + config + ma tran TAI commit (worktree tam), khong phai cay hien tai."""
    cc = _script("check_complete")
    rid = "E2/mlp/all/standard/trial_03/n10000/seed2026"
    commit = _readable_commit(E2_COMMIT)                                        # ban clone cong khai: ma hien tai
    configs, logu = cc.resolve_at(commit, "E2", [rid])
    assert configs[rid]["spec_version"] == "0.8" != PROJECT["spec_version"]
    assert sorted(logu["mlp"]) == ["lr", "weight_decay"]
    with pytest.raises(ValueError, match="dong ma tran E3"):
        cc.resolve_at(commit, "E3", [])
    with pytest.raises(ValueError, match="khong doc duoc"):
        cc.resolve_at("0" * 40, "E2", [rid])
    listed = subprocess.run(["git", "worktree", "list"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "btl7_resolve_" not in listed                                       # worktree tam da duoc don


REAL_E2 = ROOT / "results" / "runs" / "E2" / "mlp" / "all" / "standard" / "trial_03" / "n10000" / "seed2026"


@pytest.mark.skipif(not (HAS_DATA and (REAL_E2 / "preds.npz").exists()), reason="can artifact E2 that")
@pytest.mark.parametrize("hp_text, ok", [
    ('"dropout": Infinity', False),                     # hang khong chuan: tu choi khi doc
    ('"dropout": 0.16404840055406697', False),          # float ngoai whitelist lech 1 ulp: tu choi
    ('"lr": 0.0007194877911425515', True),              # hp.lr (loguniform) lech 1 ulp: chap nhan, bao rieng
])
def test_tampered_artifact_end_to_end(tmp_path, hp_text, ok):
    """GD3-E2-H1: artifact tu nhat quan (hash, complete.json, manifest tinh lai) nhung HP khac."""
    import shutil

    rid = REAL_E2.relative_to(ROOT / "results" / "runs").as_posix()
    d = tmp_path / "runs" / rid
    shutil.copytree(REAL_E2, d)
    text = (d / "config.json").read_text()
    key = hp_text.split(":")[0]
    start = text.index(key + ":")
    stop = min(i for i in (text.find(",", start), text.find("}", start)) if i >= 0)
    text = text[:start] + hp_text + text[stop:]
    cfg = json.loads(text)
    body = {k: v for k, v in cfg.items() if k not in ("provenance", "config_hash")}
    new_hash = config_hash(body)
    text = text.replace(cfg["config_hash"], new_hash)
    (d / "config.json").write_text(text)
    m = json.loads((d / "metrics.json").read_text())
    (d / "metrics.json").write_text(json.dumps({**m, "config_hash": new_hash}))
    artifacts.write_completion(d, rid, new_hash)
    manifest(tmp_path / "manifest.csv", [ok_row(tmp_path, rid)])
    res = _script("check_complete").check("E2", tmp_path, only={rid}, expected_commit=E2_COMMIT,
                                           config_commit=E2_COMMIT)
    if ok:
        assert res["problems"] == {} and res["float_tol"] == [rid]
    else:
        assert rid in res["problems"] and res["float_tol"] == []


def test_notebook_has_no_shell_escapes_and_helper_stops_on_failure():
    """R8-H2: moi lenh qua run() -> RuntimeError khi ma thoat khac 0; khong con lenh '!' / '%' (bo qua loi)."""
    nb = json.loads((ROOT / "notebooks" / "colab_e2.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for src in cells:
        for line in src.splitlines():
            assert not line.lstrip().startswith(("!", "%")), line
    helper = next(c for c in cells if "def run(" in c)
    ns = {}
    exec(helper, ns)
    ns["run"]([sys.executable, "-c", "print('ok')"])
    with pytest.raises(RuntimeError, match="THAT BAI"):
        ns["run"]([sys.executable, "-c", "import sys; sys.exit(1)"])
    joined = "\n".join(cells)
    for gate in ("check_complete.py", "verify_processed.py", "repro_check.py", "git_code_state", "detect_host",
                 "torch.cuda.is_available()", "rep[\"passed\"] is True", "(3, 12)"):
        assert gate in joined, gate


# ------------------------------------------------------------------------------------------- R9-H3: provenance
@pytest.mark.parametrize("kwargs, match", [
    ({"host": "local_m2", "device": "mps"}, "colab_only"),            # E2 chay tren M2
    ({"device": "cpu"}, "can thiet bi cuda"),                         # DL tren Colab ghi CPU
    ({"device": "mps"}, "can thiet bi cuda"),
    ({"metrics_fp": "METRICS_FP"}, "fingerprint metrics.runtime"),    # metrics / config khac fingerprint
])
def test_validator_rejects_wrong_host_device_runtime(tmp_path, kwargs, match):
    d = make_run(tmp_path, TRIAL.format(0), **kwargs)
    assert match in artifacts.validate_run(d, TRIAL.format(0), PROJECT)


def test_validator_rejects_tampered_runtime_provenance(tmp_path):
    d = make_run(tmp_path, TRIAL.format(0))
    cfg = json.loads((d / "config.json").read_text())
    cfg["provenance"]["runtime"]["gpu"] = "khac"                      # digest giu nguyen nhung truong da doi
    (d / "config.json").write_text(json.dumps(cfg))
    artifacts.write_completion(d, TRIAL.format(0), cfg["config_hash"])
    assert "tinh lai" in artifacts.validate_run(d, TRIAL.format(0), PROJECT)


def test_manifest_ok_row_must_match_host_and_git(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0))
    good = ok_row(src, TRIAL.format(0))
    manifest(src / "manifest.csv", [{**good, "host": "local_m2"}, {**good, "git_head": "WRONG"},
                                    {**good, "git_dirty": "False"}, {**good, "model": "lightgbm"}])
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT)
    assert stats["copied"] == [TRIAL.format(0)] and stats["manifest_rows_added"] == 0
    manifest(src / "manifest.csv", [good])
    assert artifacts.merge_runs(src, dst, "E2", PROJECT)["manifest_rows_added"] == 1


def test_fingerprint_includes_driver_not_session(monkeypatch):
    """R9-L1: doi driver NVIDIA -> doi digest; doi session -> khong."""
    from btl7.repro import fingerprint_digest

    base = _runtime()
    assert fingerprint_digest({**base, "session": {"HOSTNAME": "khac"}}) == base["fingerprint_digest"]
    assert _runtime({"nvidia_driver": "560.1"})["fingerprint_digest"] != base["fingerprint_digest"]
    from btl7 import repro
    monkeypatch.setattr(repro.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 9, "stdout": "",
                                                                             "stderr": "no gpu"})())
    with pytest.raises(RuntimeError, match="driver NVIDIA"):
        repro.nvidia_driver_version()


# ------------------------------------------------------------------------------------------- R9-H1: crash windows
def test_manifest_recovery_after_crash_between_complete_and_manifest(tmp_path, monkeypatch):
    """Cua so 1: run da complete nhung manifest chua co dong ok -> lan chay lai them DUNG MOT dong, check_complete dat."""
    results = tmp_path / "results"
    d = make_run(results, TRIAL.format(0))
    manifest(results / "manifest.csv", [{"run_id": "E1/local", "experiment": "E1", "status": "ok"}])
    cc = _script("check_complete")
    want = json.loads((d / "metrics.json").read_text())["config_hash"]
    monkeypatch.setattr(cc, "resolve", lambda row, p, m: {"fake": True})
    monkeypatch.setattr(cc, "config_hash", lambda r: want)
    only = {TRIAL.format(0)}
    assert "manifest" in cc.check("E2", results, only=only, expected_commit="a" * 40)["problems"][TRIAL.format(0)]
    assert artifacts.ensure_manifest_ok(results, TRIAL.format(0), d) is True
    assert artifacts.ensure_manifest_ok(results, TRIAL.format(0), d) is False          # khong nhan doi
    rows = artifacts._read_manifest(results / "manifest.csv")
    assert [r["run_id"] for r in rows] == ["E1/local", TRIAL.format(0)] and rows[1]["error"].startswith("recovered")
    assert cc.check("E2", results, only=only, expected_commit="a" * 40)["problems"] == {}


def test_run_one_recovers_manifest_when_skipped(tmp_path, monkeypatch):
    mod = _script("run_experiment")
    results = tmp_path / "results"
    make_run(results, TRIAL.format(0))
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    import btl7.runner as rn
    monkeypatch.setattr(rn, "execute", lambda rid: {"status": "skipped", "config_hash": "x", "state": {}})
    assert mod.run_one(TRIAL.format(0)) == 0
    assert mod.run_one(TRIAL.format(0)) == 0
    assert [r["run_id"] for r in artifacts._read_manifest(results / "manifest.csv")] == [TRIAL.format(0)]


# ------------------------------------------------------------------------------------------- R9-H2: E1 legacy
E1_LEGACY = artifacts.load_legacy("E1")
E1_PAYLOAD = all((ROOT / "results" / "runs" / rid / f).exists()
                 for rid, entry in E1_LEGACY["runs"].items() for f in entry["files"])


def test_e1_legacy_pin_list():
    assert E1_LEGACY["git_head"] == "c3b2bf1089149c2fb0d2e03a7f2fc6001e6d3a9b" and len(E1_LEGACY["runs"]) == 11


@pytest.mark.skipif(not E1_PAYLOAD, reason="artifact store E1 (preds.npz, model.*, preprocessor.joblib - ngoai Git) "
                                           "chua duoc phuc hoi vao results/runs/E1")
def test_e1_legacy_runs_recognized_by_original_snapshot():
    """Integration: chi chay khi DU moi file da ghim (metadata trong Git + payload lon ngoai Git)."""
    res = _script("check_complete").check("E1", ROOT / "results")
    assert res == {"expected": 11, "problems": {}, "exempted": [], "float_tol": []}


LEGACY_RID = "E1/lightgbm/all/none/default/n100000/seed0"
LEGACY_HEAD = "c3b2bf1089149c2fb0d2e03a7f2fc6001e6d3a9b"


def make_legacy_run(results, run_id=LEGACY_RID, git_head=LEGACY_HEAD):
    """Run E1 legacy gia (ML, local_m2, chinh thuc, chua co complete.json) + dong manifest ok khop."""
    d = results / "runs" / run_id
    d.mkdir(parents=True)
    core = {"run_id": run_id, "experiment": "E1", "model": "lightgbm", "family": "ml", "official": True}
    core["config_hash"] = config_hash(dict(core))
    (d / "config.json").write_text(json.dumps({**core, "provenance": {"git_head": git_head, "git_dirty": False,
                                                                      "host": "local_m2"}}))
    one = {"rows": 1, "label_counts": {"0": 0, "1": 1}, "signal_ratio": 1.0, "index_digest": "x", "mask_sha256": None,
           "metrics": {k: 0.5 for k in ["roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold", "accuracy_at_0.5"]}}
    sets = ("clean_val", "val_original", "clean_test", "test_original")
    (d / "metrics.json").write_text(json.dumps({
        "run_id": run_id, "config_hash": core["config_hash"], "host": "local_m2", "train_auc_subset": {},
        "generalization_gap": 0.0, "cost": {}, "eval_sets": {s: copy.deepcopy(one) for s in sets},
        "selection": {"selection_set": "clean_val", "early_stopping_metric": "clean_val roc_auc",
                      "checkpoint_rule": "best_iteration_clean_val_auc", "threshold": {"source": "clean_val"}}}))
    sp = PROJECT["splits"]
    np.savez_compressed(d / "preds.npz", **{f"preds_{k}": np.full(sp[k]["stop"] - sp[k]["start"], 0.5, np.float32)
                                            for k in ("val", "test")})
    (d / "model.txt").write_text("cay")
    for name in ("rng_state.json", "run.log"):
        (d / name).write_text("{}")
    from btl7.data import sha256_file
    (d / "artifacts.json").write_text(json.dumps({f: sha256_file(d / f) for f in ("preds.npz", "model.txt")}))
    manifest(results / "manifest.csv", [artifacts.expected_manifest_fields(d, run_id)])
    return d


def test_legacy_validation_synthetic(tmp_path):
    """R10-H2: logic grandfather luon duoc kiem tren clean checkout, khong can artifact E1 that."""
    results = tmp_path / "results"
    d = make_legacy_run(results)
    legacy, problems = _script("grandfather_legacy").build("E1", LEGACY_HEAD, results)
    assert list(legacy["runs"]) == [LEGACY_RID] and set(problems.values()) == {"thieu thu muc"} and len(problems) == 10
    assert artifacts.validate_legacy_run(d, LEGACY_RID, legacy, PROJECT) is None
    assert "git" in artifacts.validate_legacy_run(d, LEGACY_RID, {**legacy, "git_head": "d" * 40}, PROJECT)
    pinned = copy.deepcopy(legacy)
    pinned["runs"][LEGACY_RID]["config_hash"] = "khac"
    assert "legacy" in artifacts.validate_legacy_run(d, LEGACY_RID, pinned, PROJECT)
    (d / "model.txt").write_text("cay da sua")
    assert "sha256" in artifacts.validate_legacy_run(d, LEGACY_RID, legacy, PROJECT)
    (d / "model.txt").unlink()                                         # payload ngoai Git chua phuc hoi
    assert "thieu" in artifacts.validate_legacy_run(d, LEGACY_RID, legacy, PROJECT)


# ------------------------------------------------------------------------------------------- R10-H1: dung commit
HEAD_OK, HEAD_OTHER = "a" * 40, "d" * 40


def test_official_run_from_other_commit_rejected_everywhere(tmp_path, monkeypatch):
    results = tmp_path / "results"
    d = make_run(results, TRIAL.format(0), official=True, git_head=HEAD_OTHER)
    manifest(results / "manifest.csv", [ok_row(results, TRIAL.format(0))])     # manifest khop artifact
    assert artifacts.validate_run(d, TRIAL.format(0), PROJECT) is None            # tu nhat quan...
    assert "commit" in artifacts.validate_run(d, TRIAL.format(0), PROJECT, HEAD_OK)   # ...nhung sai commit
    assert artifacts.validate_run(d, TRIAL.format(0), PROJECT, HEAD_OTHER) is None
    cc = _script("check_complete")
    want = json.loads((d / "metrics.json").read_text())["config_hash"]
    monkeypatch.setattr(cc, "resolve", lambda row, p, m: {})
    monkeypatch.setattr(cc, "config_hash", lambda r: want)
    only = {TRIAL.format(0)}
    assert "commit" in cc.check("E2", results, only=only, expected_commit=HEAD_OK)["problems"][TRIAL.format(0)]
    assert cc.check("E2", results, only=only, expected_commit=HEAD_OTHER)["problems"] == {}
    with pytest.raises(ValueError, match="expected_commit"):
        cc.check("E2", results, only=only)
    stats = artifacts.merge_runs(results, tmp_path / "dst", "E2", PROJECT, expected_git_head=HEAD_OK)
    assert [r for r, _ in stats["rejected"]] == [TRIAL.format(0)] and stats["manifest_rows_added"] == 0
    with pytest.raises(RuntimeError, match="commit"):                  # execute: khong 'skipped' run khac commit
        runner.existing_run_action(d, TRIAL.format(0), PROJECT, want, HEAD_OK)
    assert runner.existing_run_action(d, TRIAL.format(0), PROJECT, want, HEAD_OTHER) == "skip"
    assert runner.existing_run_action(tmp_path / "khong_co", TRIAL.format(0), PROJECT, want, HEAD_OK) == "absent"


def test_official_run_needs_full_sha(tmp_path):
    d = make_run(tmp_path, TRIAL.format(0), official=True, git_head="c3b2bf1")
    assert "40 hex" in artifacts.validate_run(d, TRIAL.format(0), PROJECT)


def test_tuning_group_requires_same_commit(tmp_path):
    fp = _runtime()["fingerprint_digest"]
    runner.check_tuning_group({"a": (fp, HEAD_OK)}, (fp, HEAD_OK))
    with pytest.raises(RuntimeError, match="runtime/commit"):
        runner.check_tuning_group({"a": (fp, HEAD_OTHER)}, (fp, HEAD_OK))
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(dst, TRIAL.format(0), official=True, git_head=HEAD_OTHER)
    make_run(src, TRIAL.format(1), official=True, git_head=HEAD_OK)
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT, expected_git_head=HEAD_OK)
    assert [r for r, _ in stats["conflicts"]] == [TRIAL.format(1)]


# ------------------------------------------------------------------------------------------- R10-H3: schema fingerprint
@pytest.mark.parametrize("drop", ["fingerprint_version", "system", "machine", "cpu_model", "cpu_count",
                                  "python_version", "package_versions", "device", "session",
                                  "gpu", "torch_cuda", "cudnn", "nvidia_driver"])
def test_fingerprint_missing_field_rejected_even_with_recomputed_digest(tmp_path, drop):
    from btl7.repro import fingerprint_digest

    d = make_run(tmp_path, TRIAL.format(0))
    cfg, m = json.loads((d / "config.json").read_text()), json.loads((d / "metrics.json").read_text())
    rt = {k: v for k, v in cfg["provenance"]["runtime"].items() if k != drop}
    rt["fingerprint_digest"] = fingerprint_digest(rt)                  # digest tinh lai dung cho tap khoa rut gon
    cfg["provenance"]["runtime"], m["runtime"]["fingerprint_digest"] = rt, rt["fingerprint_digest"]
    (d / "config.json").write_text(json.dumps(cfg))
    (d / "metrics.json").write_text(json.dumps(m))
    artifacts.write_completion(d, TRIAL.format(0), cfg["config_hash"])
    assert "provenance.runtime" in (artifacts.validate_run(d, TRIAL.format(0), PROJECT) or "")


def test_fingerprint_schema_by_device():
    from btl7.repro import check_fingerprint_schema, fingerprint_digest

    assert check_fingerprint_schema(_runtime()) is None
    ml = {k: v for k, v in _runtime().items() if k not in ("gpu", "torch_cuda", "cudnn", "nvidia_driver")}
    ml["device"] = None
    ml["fingerprint_digest"] = fingerprint_digest(ml)
    assert check_fingerprint_schema(ml) is None
    stripped = {"device": "cuda"}
    stripped["fingerprint_digest"] = fingerprint_digest(stripped)       # vi du tai hien
    assert check_fingerprint_schema(stripped) is not None
    extra = {**ml, "gpu": "Tesla T4"}                                  # ML nhung co truong CUDA
    extra["fingerprint_digest"] = fingerprint_digest(extra)
    assert "tap khoa" in check_fingerprint_schema(extra)
    empty = {**_runtime(), "nvidia_driver": ""}
    empty["fingerprint_digest"] = fingerprint_digest(empty)
    assert "rong" in check_fingerprint_schema(empty)
    from btl7.repro import runtime_fingerprint
    assert check_fingerprint_schema(runtime_fingerprint(None)) is None   # producer that tren may nay


def test_sync_expected_head_is_current_head_for_official_experiments(monkeypatch):
    mod = _script("run_experiment")
    import btl7.repro as repro
    monkeypatch.setattr(repro, "git_code_state", lambda root, paths: {"git_head": HEAD_OK})
    assert mod._expected_head("E2") == HEAD_OK
    assert mod._expected_head("E0") is None                            # smoke khong chinh thuc


# ------------------------------------------------------------------------------------------- R11
def test_merge_official_without_expected_commit_is_rejected(tmp_path):
    """R11-M1: merge_runs tu fail-closed, khong dua vao caller."""
    src, dst = tmp_path / "src", tmp_path / "dst"
    make_run(src, TRIAL.format(0), official=True, git_head=HEAD_OTHER)
    manifest(src / "manifest.csv", [ok_row(src, TRIAL.format(0))])
    for expected in (None, "", "c3b2bf1", "Z" * 40):
        stats = artifacts.merge_runs(src, dst, "E2", PROJECT, expected_git_head=expected)
        assert not stats["copied"] and stats["manifest_rows_added"] == 0
        assert "expected_git_head" in stats["rejected"][0][1] or "commit" in stats["rejected"][0][1]
    assert not (dst / "runs" / TRIAL.format(0)).exists()
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT, expected_git_head=HEAD_OTHER)   # dung commit: qua
    assert stats["copied"] == [TRIAL.format(0)] and stats["manifest_rows_added"] == 1
    other = "E2/resnet_mlp/all/standard/trial_00/n10000/seed2026"       # nhom khac, khong chinh thuc: None van duoc
    make_run(src, other)
    assert artifacts.merge_runs(src, dst, "E2", PROJECT, run_ids={other})["copied"] == [other]
    make_run(src, TRIAL.format(1))                                     # cung nhom voi run chinh thuc: commit khac
    stats = artifacts.merge_runs(src, dst, "E2", PROJECT, run_ids={TRIAL.format(1)})
    assert [r for r, _ in stats["conflicts"]] == [TRIAL.format(1)]      # bao xung dot, khong crash


@pytest.mark.parametrize("pv", [
    {k: v for k, v in PKGS.items() if k != "lightgbm"},               # thieu mot goi
    {**PKGS, "made_up": "0"},                                          # them goi gia
    {"made_up": "0"},
    {**PKGS, "torch": None},
    {**PKGS, "numpy": ""},
    {**PKGS, "scipy": 1.18},
    list(PKGS.items()),                                                # sai kieu
])
def test_package_versions_must_match_producer_set(pv):
    """R11-M2: tinh lai digest sau khi sua package_versions -> van bi tu choi."""
    from btl7.repro import PACKAGES, check_fingerprint_schema, fingerprint_digest

    assert set(PKGS) == set(PACKAGES)
    rt = {**_runtime(), "package_versions": pv}
    rt["fingerprint_digest"] = fingerprint_digest(rt)
    assert "package_versions" in check_fingerprint_schema(rt)


def test_aggregate_writes_all_or_nothing_including_csv(tmp_path):
    """GD3-E2-M3: rieng CSV khac noi dung -> xung dot, khong file nao bi ghi (ke ca JSON moi)."""
    agg = _script("aggregate_tuning")
    js, new_js, table = tmp_path / "tuning" / "a.json", tmp_path / "tuning" / "b.json", tmp_path / "tables" / "s.csv"
    js.parent.mkdir(parents=True)
    table.parent.mkdir(parents=True)
    js.write_text("{}\n")
    table.write_text("tampered\n")
    texts = {js: "{}\n", new_js: "{\"x\": 1}\n", table: "model\r\n"}
    assert agg.write_all(texts) == [table]
    assert table.read_text() == "tampered\n" and not new_js.exists()
    table.write_bytes(b"model\r\n")
    assert agg.write_all(texts) == [] and new_js.read_text() == "{\"x\": 1}\n"
