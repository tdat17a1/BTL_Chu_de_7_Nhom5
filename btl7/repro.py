"""Truy vet phien ban code cho tung run (PROJECT_SPEC muc 10.1).

"Sach/ban" chi xet cac duong dan code trong config.json -> provenance.code_paths.
Output cua run (results/, data/, ...) khong lam working tree "ban", nen cac run
chinh thuc lien tiep khong tu chan nhau. Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)


def git_code_state(root: Path, code_paths: list[str]) -> dict:
    """HEAD, co ban tren code_paths va sha256 cua phan thay doi chua commit."""
    head = _git(root, "rev-parse", "--verify", "HEAD")
    head_sha = head.stdout.decode().strip() if head.returncode == 0 else None
    status = _git(root, "status", "--porcelain=v1", "--untracked-files=all", "--", *code_paths)
    changed = sorted(line[3:] for line in status.stdout.decode().splitlines() if line.strip())

    digest = hashlib.sha256()
    if head_sha:
        digest.update(_git(root, "diff", "--binary", "HEAD", "--", *code_paths).stdout)
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "--", *code_paths)
    for rel in sorted(untracked.stdout.decode().splitlines()):
        digest.update(rel.encode())
        digest.update(hashlib.sha256((root / rel).read_bytes()).digest())

    return {
        "git_head": head_sha,
        "git_dirty": head_sha is None or bool(changed),
        "git_dirty_files": changed,
        "git_diff_sha256": digest.hexdigest() if changed else None,
        "code_paths": list(code_paths),
    }


def check_run_allowed(state: dict, official: bool) -> None:
    """Run chinh thuc can HEAD va code sach; run khong chinh thuc (E0) duoc chay khi ban."""
    if not official:
        return
    if state["git_head"] is None:
        raise RuntimeError("Run chinh thuc can repository co commit (HEAD).")
    if state["git_dirty"]:
        raise RuntimeError(f"Run chinh thuc can code sach; dang thay doi: {state['git_dirty_files']}")
