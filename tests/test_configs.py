"""Kiem tra cau hinh du an va ma tran run (khong can du lieu that)."""

import json
import subprocess
import sys
from collections import defaultdict

import pytest

from btl7.config import (
    ROOT, build_run_matrix, load_all_experiments, load_all_model_configs,
    load_project_config, resolve_feature_set, validate_model_config,
)


@pytest.fixture(scope="module")
def project():
    return load_project_config()


@pytest.fixture(scope="module")
def models():
    return load_all_model_configs()


@pytest.fixture(scope="module")
def matrix():
    return build_run_matrix()


def test_model_configs_follow_schema(models):
    assert set(models) == {"logreg", "random_forest", "lightgbm", "mlp", "resnet_mlp", "ft_transformer"}
    errors = [e for cfg in models.values() for e in validate_model_config(cfg)]
    assert errors == []


def test_feature_sets(project):
    assert len(resolve_feature_set("all", project)) == 28
    assert len(resolve_feature_set("low", project)) == 21
    assert len(resolve_feature_set("high", project)) == 7
    reduced = resolve_feature_set("all_minus:m_bb", project)
    assert len(reduced) == 27 and "m_bb" not in reduced
    with pytest.raises(ValueError):
        resolve_feature_set("all_minus:lepton_pT", project)


def test_splits_disjoint_and_cover_dataset(project):
    s = project["splits"]
    ranges = sorted((s[k]["start"], s[k]["stop"]) for k in ("train_pool", "val", "test"))
    assert ranges[0][0] == 0 and ranges[-1][1] == project["dataset"]["expected_rows"]
    for (_, stop), (start, _) in zip(ranges, ranges[1:]):
        assert stop == start
    assert s["test"]["stop"] - s["test"]["start"] == 500_000
    assert s["test"]["stop"] == project["dataset"]["expected_rows"]


def test_matrix_respects_model_limits(matrix, models):
    for row in matrix:
        if row["model"] in models:
            assert row["n"] <= models[row["model"]]["limits"]["n_max"], row["run_id"]
    rf_sizes = {r["n"] for r in matrix if r["model"] == "random_forest"}
    assert max(rf_sizes) <= 1_000_000


def test_matrix_run_ids_unique(matrix):
    ids = [r["run_id"] for r in matrix]
    assert len(ids) == len(set(ids))


def test_experiment_ids_unique():
    ids = [e["id"] for e in load_all_experiments()]
    assert len(ids) == len(set(ids))


def test_seed_policy_in_learning_curve(matrix):
    seeds = defaultdict(set)
    for r in matrix:
        if r["experiment"] == "E3" and r["model"] == "lightgbm":
            seeds[r["n"]].add(r["seed"])
    # cat giam S1 (07/11): seed 0-4 chi o n <= 10k (H1); seed 0-2 co mat o moi n (H2, n*)
    assert all(v == {0, 1, 2, 3, 4} for n, v in seeds.items() if n <= 10_000)
    assert all(v == {0, 1, 2} for n, v in seeds.items() if n > 10_000)


def test_mlp_ablation_only_contains_mlp(matrix):
    assert {r["model"] for r in matrix if r["experiment"] == "E5"} == {"mlp"}


def test_preprocessing_experiment_is_balanced(matrix):
    cells = defaultdict(set)
    for r in matrix:
        if r["experiment"] == "E7":
            cells[(r["model"], r["feature_set"], r["n"], r["seed"])].add(r["preprocessing"])
    assert {"lightgbm", "mlp"} <= {k[0] for k in cells}
    assert all(v == {"none", "standard", "quantile"} for v in cells.values())
    assert len({k[2] for k in cells}) >= 2


def test_package_does_not_import_torch_or_lightgbm():
    code = ("import sys, btl7, btl7.config; "
            "bad = [m for m in ('torch', 'lightgbm') if m in sys.modules]; "
            "sys.exit(1 if bad else 0)")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT)
    assert result.returncode == 0


def test_expansion_rejects_run_above_model_limit(project, models):
    from btl7.config import expand_experiment

    bad = {"id": "E99", "blocks": [{"models": ["random_forest"], "feature_sets": ["all"],
                                    "train_sizes": [3_000_000], "seeds": [0], "preprocessing": "model_default",
                                    "variants": [{"name": "x", "hp_source": "default", "overrides": {}}]}]}
    with pytest.raises(ValueError, match="vuot n_max"):
        expand_experiment(bad, project, models)


def test_residual_ablation_changes_only_skip_connection():
    import json

    exp = json.load(open(ROOT / "configs" / "experiments" / "residual.json", encoding="utf-8"))
    (block,) = exp["blocks"]
    assert block["models"] == ["resnet_mlp"]
    by_depth = defaultdict(dict)
    for v in block["variants"]:
        ov = dict(v["overrides"])
        by_depth[ov.pop("depth")][ov.pop("residual")] = (ov, v["hp_source"])
    assert set(by_depth) == {2, 4, 8}
    for pair in by_depth.values():
        assert set(pair) == {True, False} and pair[True] == pair[False]


def test_persisted_run_matrix_matches_generated_matrix(matrix):
    import csv

    from btl7.config import MATRIX_COLUMNS

    hint = "configs/run_matrix.csv da cu so voi configs/*.json; chay `make matrix` roi commit lai"
    with open(ROOT / "configs" / "run_matrix.csv", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        disk = list(reader)
    expected = [{key: str(row[key]) for key in MATRIX_COLUMNS} for row in matrix]
    assert header == MATRIX_COLUMNS, hint
    assert len(disk) == len(expected), f"{hint} (so dong {len(disk)} != {len(expected)})"
    mismatch = next((i for i, (a, b) in enumerate(zip(disk, expected)) if a != b), None)
    assert mismatch is None, f"{hint} (dong dau tien lech: {mismatch})"


def test_spec_version_matches_project_spec(project):
    import re

    header = (ROOT / "PROJECT_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"^> Phiên bản: (\d+\.\d+)", header, flags=re.MULTILINE)
    assert match, "PROJECT_SPEC.md thieu dong '> Phiên bản: X.Y'"
    assert project["spec_version"] == match.group(1), (
        f"config.json spec_version={project['spec_version']} != PROJECT_SPEC.md {match.group(1)}; cap nhat ca hai")


def test_feature_schema_is_exactly_canonical(project):
    from btl7.config import CANONICAL_FEATURES, validate_feature_schema

    assert tuple(project["features"]["low_level"] + project["features"]["high_level"]) == CANONICAL_FEATURES
    validate_feature_schema(project)


@pytest.mark.parametrize("group, i", [("low_level", 0), ("low_level", 19), ("high_level", 5)])
def test_swapping_two_adjacent_feature_names_is_rejected(project, group, i):
    import copy

    from btl7.config import SchemaError, validate_feature_schema

    bad = copy.deepcopy(project)
    names = bad["features"][group]
    names[i], names[i + 1] = names[i + 1], names[i]           # van 28 ten, 21/7, khong trung
    assert len(set(names)) == len(names)
    with pytest.raises(SchemaError):
        validate_feature_schema(bad)


def _selection_fields(project, models):
    """Moi truong quyet dinh lua chon (tuning, early stopping, checkpoint, nguong, mo hinh dai dien, LR ablation)."""
    sel, md = project["selection_protocol"], project["metric_definitions"]
    fields = {
        "tuning.objective": project["tuning"]["objective"],
        "tuning.tie_break": " ".join(project["tuning"]["tie_break"]),
        "selection_protocol.rule": sel["rule"],
        "e10.dl": sel["e10_models"]["dl"], "e10.checkpoint": sel["e10_models"]["checkpoint"],
        "e10.threshold": sel["e10_models"]["threshold"],
        "threshold.objective": md["threshold"]["objective"], "threshold.candidates": md["threshold"]["candidates"],
        "accuracy": md["accuracy"],
        "schema.selection_set": project["artifacts"]["metrics_schema"]["selection"]["selection_set"],
        "schema.early_stopping_metric": project["artifacts"]["metrics_schema"]["selection"]["early_stopping_metric"],
    }
    for name, cfg in models.items():
        tr = cfg["training"]
        for key in ("early_stopping", "checkpoint_rule", "eval_every"):
            if key in tr and tr[key] not in ("none", "final_fit"):
                fields[f"{name}.{key}"] = tr[key]
    for exp_file, key in (("ablation_mlp.json", "E5.description"), ("tuning.json", "E2.description")):
        fields[key] = json.loads((ROOT / "configs/experiments" / exp_file).read_text(encoding="utf-8"))["description"]
    fields["benchmark.fit_seconds"] = project["benchmark"]["fit_seconds"]
    return fields


def _bare_val(text):
    import re
    return re.search(r"(?<![a-z_])val(?![a-z_])", text) is not None   # "val" khong thuoc "clean_val" / "val_original"


def test_every_selection_source_is_clean_val(project, models):
    for key, text in _selection_fields(project, models).items():
        assert "clean_val" in text, key
        assert not _bare_val(text), f"{key} con 'val' mo ho: {text}"


def test_bare_val_detector_catches_ambiguous_wording():
    assert _bare_val("nguong da chon tren val") and _bare_val("theo val AUC")
    assert not _bare_val("chon tren clean_val") and not _bare_val("val_original chi bao cao")


def test_metrics_schema_requires_clean_and_original_sets(project):
    schema = project["artifacts"]["metrics_schema"]
    assert {"clean_val", "clean_test", "test_original"} <= set(schema["eval_sets"]["required"])
    fields = schema["eval_sets"]["per_set_fields"]
    assert {"rows", "label_counts", "signal_ratio", "index_digest", "mask_sha256", "metrics"} <= set(fields)
    assert {"roc_auc", "log_loss", "brier", "ece", "accuracy_at_threshold"} <= set(fields["metrics"])
    assert schema["selection"]["threshold"]["source"] == "clean_val"
    assert set(project["eval_sets"]["files"]) == {"clean_val", "clean_test"}


# Cho duy nhat duoc phep viet "val" tran: dinh nghia cac tap va mo ta file du doan cua TOAN BO split val goc.
BARE_VAL_ALLOWED = {"config.json.eval_sets.definition", "config.json.artifacts.files.preds.npz"}


def _all_config_strings():
    from pathlib import Path

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from walk(v, f"{path}[{i}]")
        elif isinstance(obj, str):
            yield path, obj

    files = [ROOT / "config.json", *sorted((ROOT / "configs").rglob("*.json"))]
    for f in files:
        yield from walk(json.loads(f.read_text(encoding="utf-8")), str(f.relative_to(ROOT)))


def test_no_ambiguous_val_anywhere_in_configs():
    offenders = {p: s for p, s in _all_config_strings() if _bare_val(s) and p not in BARE_VAL_ALLOWED}
    assert offenders == {}, offenders


@pytest.mark.parametrize("module, forbidden", [("btl7.trainer", "lightgbm"), ("btl7.models_ml", "lightgbm"),
                                               ("btl7.models_ml", "torch"), ("btl7.metrics", "torch")])
def test_family_modules_do_not_pull_the_other_library(module, forbidden):
    code = f"import sys, {module}; sys.exit(1 if {forbidden!r} in sys.modules else 0)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0, (module, forbidden)


def _fmt_n(values):
    return "{" + ", ".join(f"{v // 1_000_000}M" if v >= 1_000_000 else f"{v // 1000}k" for v in values) + "}"


def test_spec_hypothesis_table_matches_experiment_sizes():
    """Bang gia thuyet muc 3 cua PROJECT_SPEC phai dung tap n cua thuc nghiem sau cat giam (review GD3-E2-M5)."""
    spec = (ROOT / "PROJECT_SPEC.md").read_text(encoding="utf-8")
    rows = {line.split("|")[1].strip(): line for line in spec.splitlines() if line.startswith("| H")}
    exps = {e["id"]: e for e in load_all_experiments()}
    e7 = exps["E7"]["blocks"][0]["train_sizes"]
    e4 = exps["E4"]["blocks"][0]["train_sizes"]
    assert _fmt_n(e7) in rows["H5"] and f"cả {len(e7)} mức n" in rows["H5"]
    assert _fmt_n(e4) in rows["H3"]
    assert "{1k, 3k, 10k}" in rows["H1"] and set(exps["E3"]["blocks"][0]["train_sizes"]) == {1000, 3000, 10000}
