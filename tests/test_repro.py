"""Kiem tra quy tac sach/ban: output cua run khong chan run chinh thuc tiep theo."""

import subprocess

import pytest

from btl7.config import load_project_config
from btl7.repro import check_run_allowed, git_code_state

CODE_PATHS = load_project_config()["provenance"]["code_paths"]


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "btl7").mkdir()
    (tmp_path / "btl7" / "a.py").write_text("x = 1\n")
    (tmp_path / "config.json").write_text("{}\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_no_head_blocks_official_run(tmp_path):
    _git(tmp_path, "init", "-q")
    state = git_code_state(tmp_path, CODE_PATHS)
    assert state["git_head"] is None and state["git_dirty"]
    with pytest.raises(RuntimeError, match="HEAD"):
        check_run_allowed(state, official=True)
    check_run_allowed(state, official=False)


def test_run_outputs_do_not_make_tree_dirty(repo):
    run_dir = repo / "results" / "runs" / "E3" / "seed0"
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text("{}\n")
    (repo / "results" / "manifest.csv").write_text("run_id\n")
    (repo / "data" / "processed").mkdir(parents=True)
    (repo / "data" / "processed" / "X.npy").write_bytes(b"\x00")
    state = git_code_state(repo, CODE_PATHS)
    assert state["git_head"] and not state["git_dirty"] and state["git_diff_sha256"] is None
    check_run_allowed(state, official=True)


def test_modified_code_blocks_official_run(repo):
    (repo / "btl7" / "a.py").write_text("x = 2\n")
    state = git_code_state(repo, CODE_PATHS)
    assert state["git_dirty"] and state["git_dirty_files"] == ["btl7/a.py"]
    assert state["git_diff_sha256"] is not None
    with pytest.raises(RuntimeError, match="code sach"):
        check_run_allowed(state, official=True)


def test_untracked_code_file_blocks_official_run(repo):
    (repo / "btl7" / "new.py").write_text("y = 1\n")
    state = git_code_state(repo, CODE_PATHS)
    assert state["git_dirty"] and "btl7/new.py" in state["git_dirty_files"]


def test_diff_hash_changes_with_content(repo):
    (repo / "btl7" / "a.py").write_text("x = 2\n")
    first = git_code_state(repo, CODE_PATHS)["git_diff_sha256"]
    (repo / "btl7" / "a.py").write_text("x = 3\n")
    assert git_code_state(repo, CODE_PATHS)["git_diff_sha256"] != first
