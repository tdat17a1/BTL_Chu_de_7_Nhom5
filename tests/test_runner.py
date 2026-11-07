"""Runner: resolve config, chong ro ri test o tuning, schema metrics.json, host policy.

Cac test nay KHONG doc data/processed (khong duoc Git track): checksum va mat na duoc thay bang ban synthetic
(R7-L1). Chi test integration E1 doc du lieu that va duoc skip khi chua chuan bi du lieu.
"""

import copy
import json
import subprocess
import sys

import pytest

from btl7 import runner
from btl7.config import ROOT, load_all_model_configs, load_project_config
from btl7.tuning import trial_configs

PROJECT = load_project_config()
MODELS = load_all_model_configs()
PROCESSED = ROOT / PROJECT["paths"]["processed_dir"]


@pytest.fixture(autouse=True)
def no_real_checksum(monkeypatch):
    monkeypatch.setattr(runner, "data_sha256", lambda project: "synthetic")


@pytest.fixture
def syn_project(tmp_path):
    """Ban sao config voi mat na clean_val / clean_test synthetic (duong dan tuyet doi trong tmp_path)."""
    import numpy as np

    project = copy.deepcopy(PROJECT)
    files = {}
    for name, split in (("clean_val", "val"), ("clean_test", "test")):
        sp = PROJECT["splits"][split]
        path = tmp_path / f"{name}_idx.npy"
        np.save(path, np.arange(sp["start"], sp["stop"], 7, dtype=np.int64))
        files[name] = str(path)
    project["eval_sets"]["files"] = files
    return project


def row(run_id):
    return runner.load_matrix_row(run_id)


@pytest.fixture
def fake_tuned(monkeypatch):
    monkeypatch.setattr(runner, "tuned_hp", lambda model, fs, anchor: dict(MODELS[model]["defaults"]))


def test_overrides_split_into_hp_fixed_training(fake_tuned):
    base = "E5/mlp/all/standard/{}/n100000/seed0"
    sgd = runner.resolve(row(base.format("opt_momentum_lr0.03")), PROJECT, MODELS)
    assert sgd["hp"]["lr"] == 0.03 and sgd["fixed"]["optimizer"] == "SGD" and sgd["fixed"]["momentum"] == 0.9
    assert "optimizer" not in sgd["hp"]
    es = runner.resolve(row(base.format("early_stopping_off")), PROJECT, MODELS)
    assert es["training"]["early_stopping_enabled"] is False and "early_stopping" not in es["fixed"]
    plain = runner.resolve(row(base.format("baseline")), PROJECT, MODELS)
    assert plain["fixed"]["init"] == "pytorch_default" and plain["training"].get("early_stopping_enabled", True)
    res = runner.resolve(row("E6/resnet_mlp/all/standard/depth_8_residual_off/n100000/seed0"), PROJECT, MODELS)
    assert res["fixed"]["residual"] is False and res["hp"]["depth"] == 8
    assert res["instrumentation"] == ["grad_norm_per_layer"]


def _resolve_with(monkeypatch, run_id, overrides):
    monkeypatch.setattr(runner, "find_variant", lambda r: {"name": "x", "overrides": overrides})
    return runner.resolve(row(run_id), PROJECT, MODELS)


def test_fixed_overrides_outside_cut_matrix_still_resolve(fake_tuned, monkeypatch):
    """batch_norm / init khong con trong E5 (cat giam 07/11) nhung schema van ho tro."""
    run_id = "E5/mlp/all/standard/baseline/n100000/seed0"
    assert _resolve_with(monkeypatch, run_id, {"batch_norm": False})["fixed"]["batch_norm"] is False
    assert _resolve_with(monkeypatch, run_id, {"init": "xavier_normal"})["fixed"]["init"] == "xavier_normal"


@pytest.mark.parametrize("overrides, match", [
    ({"early_stoping": "off"}, "khong co trong schema"),
    ({"early_stopping": "of"}, "ngoai gia tri"),
    ({"no_such_key": 1}, "khong co trong schema"),
    ({"batch_norm": 1}, "ngoai gia tri"),                         # 1 khong duoc coi la True
    ({"momentum": 0.9}, "can optimizer=SGD"),          # trong thiet ke E5 va implementation hien tai, override momentum chi ap dung cho SGD
    ({"optimizer": "SGD", "momentum": 1.5}, "ngoai gia tri"),
    ({"residual": False}, "khong ap dung"),                        # MLP khong co skip connection
])
def test_unknown_or_invalid_override_is_rejected(fake_tuned, monkeypatch, overrides, match):
    """R6-M2: override la / sai chinh ta bi tu choi ngay khi resolve (fail-closed)."""
    with pytest.raises(ValueError, match=match):
        _resolve_with(monkeypatch, "E5/mlp/all/standard/baseline/n100000/seed0", overrides)


def test_every_existing_override_resolves_into_its_group(fake_tuned):
    """R6-M2: moi override E5/E6 hien co van resolve dung nhom (khong doi hanh vi)."""
    schema = PROJECT["experiment_overrides"]
    seen = 0
    with open(ROOT / "configs" / "run_matrix.csv", encoding="utf-8") as f:
        import csv
        ids = [x["run_id"] for x in csv.DictReader(f) if x["experiment"] in ("E5", "E6") and x["seed"] == "0"]
    for run_id in ids:
        rr = row(run_id)
        r = runner.resolve(rr, PROJECT, MODELS)
        for key, value in runner.find_variant(rr).get("overrides", {}).items():
            seen += 1
            if key in MODELS[rr["model"]]["search_space"]:
                assert r["hp"][key] == value
            elif key in schema["training"]:
                assert r["training"]["early_stopping_enabled"] is False
            else:
                assert key in schema["fixed"] and r["fixed"][key] == value
    assert len(ids) == 17 + 6 and seen > 0


def test_resolve_does_not_mutate_model_config(fake_tuned):
    before = copy.deepcopy(MODELS)
    runner.resolve(row("E5/mlp/all/standard/opt_sgd_lr0.1/n100000/seed0"), PROJECT, MODELS)
    assert MODELS == before


def test_sampled_trial_matches_tuning_module():
    r = runner.resolve(row("E2/mlp/all/standard/trial_05/n10000/seed2026"), PROJECT, MODELS)
    assert r["hp"] == trial_configs(MODELS["mlp"], PROJECT["seeds"]["tune"])[5]
    d = runner.resolve(row("E2/mlp/all/standard/trial_00/n10000/seed2026"), PROJECT, MODELS)
    assert d["hp"] == MODELS["mlp"]["defaults"]


def test_tuning_run_never_receives_test_indices(syn_project):
    r = runner.resolve(row("E2/lightgbm/all/none/trial_03/n1000000/seed2026"), PROJECT, MODELS)
    assert r["eval_sets"] == ["clean_val", "val_original"]
    split_rows, clean = runner.eval_indices(r, syn_project)
    assert set(split_rows) == {"val"} and set(clean) == {"clean_val"}
    test = PROJECT["splits"]["test"]
    assert split_rows["val"].max() < test["start"] and clean["clean_val"].max() < test["start"]
    for sets in (["clean_val", "clean_test"], ["clean_val", "test_original"]):
        with pytest.raises(RuntimeError, match="tuning"):
            runner.eval_indices({**r, "eval_sets": sets}, syn_project)


def test_bad_tuning_run_never_opens_clean_test_mask(monkeypatch, syn_project):
    """R6-H1: E2 xau bi chan TRUOC khi mo bat ky mat na nao; E2 dung chi mo clean_val."""
    import numpy as np

    opened = []
    real_load = np.load
    monkeypatch.setattr(runner.np, "load", lambda path, *a, **k: opened.append(str(path)) or real_load(path, *a, **k))
    r = runner.resolve(row("E2/lightgbm/all/none/trial_03/n1000000/seed2026"), PROJECT, MODELS)
    with pytest.raises(RuntimeError):
        runner.eval_indices({**r, "eval_sets": ["clean_val", "clean_test"]}, syn_project)
    assert opened == []
    runner.eval_indices(r, syn_project)
    assert opened == [syn_project["eval_sets"]["files"]["clean_val"]]


def test_bad_tuning_run_rejected_under_python_O():
    """R6-H1: cong khong phai assert, nen van chan khi chay python -O."""
    code = (
        "from btl7 import runner\n"
        "from btl7.config import load_project_config, load_all_model_configs\n"
        "p, m = load_project_config(), load_all_model_configs()\n"
        "runner.data_sha256 = lambda project: 'synthetic'\n"
        "r = runner.resolve(runner.load_matrix_row('E2/lightgbm/all/none/trial_03/n1000000/seed2026'), p, m)\n"
        "r['eval_sets'] = ['clean_val', 'clean_test']\n"
        "runner.eval_indices(r, p)\n"
        "print('LEAK')\n")
    out = subprocess.run([sys.executable, "-O", "-c", code], capture_output=True, text=True)
    assert out.returncode != 0 and "LEAK" not in out.stdout
    assert "RuntimeError: run tuning khong duoc nhan tap test" in out.stderr


def test_eval_run_gets_all_required_sets(syn_project):
    r = runner.resolve(row("E0/lightgbm/all/none/default/n1000/seed0"), PROJECT, MODELS)
    split_rows, clean = runner.eval_indices(r, syn_project)
    assert set(split_rows) == {"val", "test"} and set(clean) == {"clean_val", "clean_test"}
    assert set(PROJECT["artifacts"]["metrics_schema"]["eval_sets"]["required"]) <= set(r["eval_sets"])


def _metrics(sets):
    one = {"rows": 1, "label_counts": {"0": 0, "1": 1}, "signal_ratio": 1.0, "index_digest": "x", "mask_sha256": None,
           "metrics": {k: 0.5 for k in ["roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold", "accuracy_at_0.5"]}}
    return {"run_id": "r", "config_hash": "h", "host": "local_m2", "train_auc_subset": {}, "generalization_gap": 0.0,
            "cost": {}, "eval_sets": {s: copy.deepcopy(one) for s in sets},
            "selection": {"selection_set": "clean_val", "early_stopping_metric": "clean_val roc_auc",
                          "checkpoint_rule": "best_clean_val_auc", "threshold": {"source": "clean_val"}}}


def test_validate_metrics_schema():
    full = ["clean_val", "val_original", "clean_test", "test_original"]
    runner.validate_metrics(_metrics(full), PROJECT, tuning=False)
    runner.validate_metrics(_metrics(["clean_val", "val_original"]), PROJECT, tuning=True)
    with pytest.raises(ValueError, match="thieu"):
        runner.validate_metrics(_metrics(["clean_val", "test_original"]), PROJECT, tuning=False)
    with pytest.raises(ValueError, match="khong hop le"):
        runner.validate_metrics(_metrics(["clean_val", "clean_test"]), PROJECT, tuning=True)
    m = _metrics(full)
    m["selection"]["selection_set"] = "val_original"
    with pytest.raises(ValueError, match="clean_val"):
        runner.validate_metrics(m, PROJECT, tuning=False)
    for es_metric, rule in [("disabled", "best_clean_val_auc"), ("clean_val roc_auc", "last_epoch"),
                            ("clean_val roc_auc", "final_fit"), (None, None)]:
        m = _metrics(full)
        m["selection"].update(early_stopping_metric=es_metric, checkpoint_rule=rule)
        with pytest.raises(ValueError, match="checkpoint_rule"):
            runner.validate_metrics(m, PROJECT, tuning=False)
    m = _metrics(full)
    m["selection"].update(early_stopping_metric="disabled", checkpoint_rule="last_epoch")
    runner.validate_metrics(m, PROJECT, tuning=False)
    m = _metrics(full)
    m["cost"]["val_auc"] = 0.7
    with pytest.raises(ValueError, match="mo ho"):
        runner.validate_metrics(m, PROJECT, tuning=False)
    m = _metrics(full)
    del m["eval_sets"]["clean_test"]["mask_sha256"]
    with pytest.raises(ValueError, match="schema"):
        runner.validate_metrics(m, PROJECT, tuning=False)


def test_host_policy():
    runner.check_host_allowed("local_m2_only", "local_m2")
    runner.check_host_allowed("local_or_colab", "colab")
    for policy, host in [("local_m2_only", "colab"), ("local", "colab"), ("local", "some-linux-box")]:
        with pytest.raises(RuntimeError):
            runner.check_host_allowed(policy, host)


def test_run_dir_matches_artifact_layout():
    r = runner.resolve(row("E0/mlp/all/standard/default/n1000/seed0"), PROJECT, MODELS)
    assert runner.run_dir_for(r).relative_to(ROOT).as_posix() == "results/runs/E0/mlp/all/standard/default/n1000/seed0"


def test_runner_import_pulls_neither_torch_nor_lightgbm():
    code = "import sys, btl7.runner; print(json.dumps(['torch' in sys.modules, 'lightgbm' in sys.modules]))"
    out = subprocess.run([sys.executable, "-c", "import json; " + code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [False, False]


def test_take_matches_two_step_indexing():
    import numpy as np

    X = np.random.default_rng(0).normal(size=(50, 28)).astype(np.float32)
    rows = np.array([3, 7, 20, 41])
    for feats in (list(range(28)), list(range(21)), [0, 5, 27]):
        got = runner.take(X, rows, feats)
        assert got.dtype == np.float32 and np.array_equal(got, X[rows][:, feats])


def _recording_train_dl(monkeypatch, warmup_sleep=0.0):
    """Thay btl7.trainer.train_dl bang ham ghi lai n, so dong, pid va quy tac batch/epoch/patience THAT (rule_value)."""
    import os
    import time as _time

    import numpy as np

    import btl7.trainer as trainer
    from btl7.models_ml import FittedModel

    calls = []

    def fake_train_dl(name, hp, fixed, training, X, y, X_val, y_val, seed, n, device, threads, instrumentation=()):
        rules = {k: trainer.rule_value(training[f"{k}_rule"], n, k) for k in ("batch_size", "max_epochs", "patience")}
        calls.append({"n": n, "rows": len(X), "pid": os.getpid(), **rules})
        if len(calls) == 1:
            _time.sleep(warmup_sleep)                                  # warm-up cham: neu bi tinh gio se lo ra
        rng = np.random.default_rng(len(calls))
        return FittedModel(lambda Z: rng.uniform(size=len(Z)).astype(np.float32),
                           {"best_epoch": 1, "epochs_run": 1, "early_stopping_enabled": True,
                            "checkpoint_rule": "best_clean_val_auc", "determinism": {"device": device.type}},
                           lambda d: [])

    monkeypatch.setattr(trainer, "train_dl", fake_train_dl)
    return calls


WARM = {"batch_size": 256, "max_epochs": 200, "patience": 20}       # quy tac MLP cua n = 10k
TARGET = {"batch_size": 4096, "max_epochs": 100, "patience": 10}    # quy tac MLP cua n = 1M


def test_benchmark_protocol_synthetic(monkeypatch):
    """R6-M1 / R7-L1: chay tren checkout sach (khong host, khong data/processed). Mot loi goi fit_with_protocol:
    1 warm-up (n = 10k, 10k dong, KHONG tinh gio) + 3 fit tinh gio voi n muc tieu, cung pid."""
    import os

    import numpy as np

    calls = _recording_train_dl(monkeypatch, warmup_sleep=0.5)
    r = runner.resolve(row("E1/mlp/all/standard/default/n1000000/seed0"), PROJECT, MODELS)
    bench = next(e["benchmark"] for e in runner.load_all_experiments() if e["id"] == "E1")
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30_000, 28)).astype(np.float32), rng.integers(0, 2, 30_000).astype(np.int8)
    fitted, times = runner.fit_with_protocol(r, X, y, X[:500], y[:500], PROJECT, bench)
    pid = os.getpid()
    assert calls[0] == {"n": 10_000, "rows": 10_000, "pid": pid, **WARM}
    assert len(calls) == 1 + bench["timed_repeats"] == 4
    assert all(c == {"n": 1_000_000, "rows": 30_000, "pid": pid, **TARGET} for c in calls[1:])
    assert len(times) == 3 and max(times) < 0.25                     # warm-up (0.5 s) khong nam trong 3 thoi gian do
    calls.clear()
    _, times = runner.fit_with_protocol(r, X, y, X[:500], y[:500], PROJECT, None)
    assert calls == [{"n": 1_000_000, "rows": 30_000, "pid": pid, **TARGET}] and len(times) == 1


@pytest.mark.skipif(not all((PROCESSED / f).exists() for f in ("X.npy", "y.npy", "perm_seed0.npy", "checksums.json",
                                                                 "clean_val_idx.npy", "clean_test_idx.npy")),
                    reason="du lieu that chua duoc chuan bi (data/processed)")
def test_e1_warmup_uses_rules_of_warmup_n(monkeypatch, tmp_path):
    """R6-M1 (integration, du lieu that): trong MOT loi goi execute(): 1 warm-up voi n = 10k
    (batch 256 / 200 epoch / patience 20), roi dung 3 fit do gio voi n muc tieu 1M (batch 4096 / 100 / 10)."""
    import os

    calls = _recording_train_dl(monkeypatch)
    monkeypatch.setattr(runner, "detect_host", lambda: "local_m2")      # R7-L1: van chay check_host_allowed
    clean = {"git_head": "c" * 40, "git_dirty": False, "git_dirty_files": [], "git_diff_sha256": None, "code_paths": []}
    monkeypatch.setattr(runner, "git_code_state", lambda root, paths: clean)   # tree dang ban; cong da co test rieng
    monkeypatch.setattr(runner, "run_dir_for", lambda r: tmp_path / "run")
    res = runner.execute("E1/mlp/all/standard/default/n1000000/seed0")
    assert res["status"] == "ok"
    assert calls[0] == {"n": 10_000, "rows": 10_000, "pid": os.getpid(), **WARM}
    assert len(calls) == 4 and all(c == {"n": 1_000_000, "rows": 1_000_000, "pid": os.getpid(), **TARGET}
                                   for c in calls[1:])
    m = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert len(m["cost"]["fit_seconds"]) == 3 and m["cost"]["benchmark_protocol"] == {"warmup_n": 10000,
                                                                                       "timed_repeats": 3}


def test_repro_check_rejects_more_than_configured_epochs():
    """R6-L2: --max-epochs > determinism.repro_test.max_epochs bi tu choi truoc khi nap du lieu."""
    assert PROJECT["determinism"]["repro_test"]["max_epochs"] == 20
    script = str(ROOT / "scripts" / "repro_check.py")
    for bad in ("21", "0"):
        out = subprocess.run([sys.executable, "-I", script, "dl", "--max-epochs", bad], capture_output=True, text=True,
                             timeout=60)
        assert out.returncode == 2 and "--max-epochs phai trong [1, 20]" in out.stderr
        assert not out.stdout


CLEAN_STATE = {"git_head": "c" * 40, "git_dirty": False, "git_dirty_files": [], "git_diff_sha256": None,
               "code_paths": []}


def test_legacy_dir_is_kept_when_code_state_clean(monkeypatch, tmp_path):
    """R9-H1/H2: code sach, thu muc cuoi co metrics.json nhung khong co complete.json (legacy) -> dung, khong xoa."""
    legacy = tmp_path / "run"
    legacy.mkdir()
    (legacy / "metrics.json").write_text('{"config_hash": "goc"}')
    monkeypatch.setattr(runner, "git_code_state", lambda root, paths: CLEAN_STATE)
    monkeypatch.setattr(runner, "detect_host", lambda: "local_m2")
    monkeypatch.setattr(runner, "run_dir_for", lambda r: legacy)
    with pytest.raises(RuntimeError, match="legacy"):
        runner.execute("E1/lightgbm/all/none/default/n100000/seed0")
    assert (legacy / "metrics.json").read_text() == '{"config_hash": "goc"}' and len(list(legacy.iterdir())) == 1


@pytest.mark.skipif(not all((PROCESSED / f).exists() for f in ("X.npy", "y.npy", "perm_seed0.npy", "checksums.json",
                                                                 "clean_val_idx.npy", "clean_test_idx.npy")),
                    reason="du lieu that chua duoc chuan bi (data/processed)")
def test_stale_inprogress_dir_is_rerun(monkeypatch, tmp_path):
    """R9-H1 cua so 2: bi ngat sau khi ghi metrics.json nhung truoc complete.json -> chi con .inprogress; lan chay
    lai xoa ban do dang, chay lai va promote thu muc cuoi hop le."""
    from btl7.artifacts import validate_run

    _recording_train_dl(monkeypatch)
    monkeypatch.setattr(runner, "detect_host", lambda: "local_m2")
    final = tmp_path / "run"
    monkeypatch.setattr(runner, "run_dir_for", lambda r: final)
    stale = tmp_path / ".run.inprogress"
    stale.mkdir()
    (stale / "metrics.json").write_text('{"do_dang": true}')
    rid = "E0/mlp/all/standard/default/n1000/seed0"
    assert runner.execute(rid)["status"] == "ok"
    assert not stale.exists() and validate_run(final, rid, PROJECT) is None
    assert runner.execute(rid)["status"] == "skipped"
