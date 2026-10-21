"""Kiem tra cau hinh du an va ma tran run (khong can du lieu that)."""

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
    assert all(len(v) == 5 for n, v in seeds.items() if n < 3_000_000)
    assert all(len(v) == 3 for n, v in seeds.items() if n >= 3_000_000)


def test_mlp_ablation_only_contains_mlp(matrix):
    assert {r["model"] for r in matrix if r["experiment"] == "E5"} == {"mlp"}


def test_preprocessing_experiment_is_balanced(matrix):
    cells = defaultdict(set)
    for r in matrix:
        if r["experiment"] == "E7":
            cells[(r["model"], r["feature_set"], r["n"], r["seed"])].add(r["preprocessing"])
    assert {"lightgbm", "mlp"} <= {k[0] for k in cells}
    assert all(v == {"none", "standard", "quantile"} for v in cells.values())
    assert len({k[2] for k in cells}) >= 3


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
