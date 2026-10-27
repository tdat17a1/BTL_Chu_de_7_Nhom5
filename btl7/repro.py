"""Truy vet phien ban code cho tung run (PROJECT_SPEC muc 10.1).

"Sach/ban" chi xet cac duong dan code trong config.json -> provenance.code_paths.
Output cua run (results/, data/, ...) khong lam working tree "ban", nen cac run
chinh thuc lien tiep khong tu chan nhau. Module nay khong import torch/lightgbm.
"""

from __future__ import annotations

import hashlib
import json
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


def set_seeds(seed: int) -> None:
    """Seed cho random va numpy toan cuc (torch / LightGBM / sklearn dat seed tai noi su dung)."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % (2**32))


PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "torch", "psutil")   # dung chung producer/validator


def environment_snapshot() -> dict:
    """Phien ban Python, nen tang va thu vien (khong import torch/lightgbm: doc metadata goi)."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    pkgs = {}
    for name in PACKAGES:
        try:
            pkgs[name] = version(name)
        except PackageNotFoundError:
            pkgs[name] = None
    return {"python_version": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "package_versions": pkgs}


def _cpu_model() -> str:
    import platform
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def nvidia_driver_version() -> str:
    """Phien ban driver NVIDIA tu nvidia-smi; loi -> RuntimeError (fail-closed, review R9-L1)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                         text=True, check=False)
    versions = sorted({v.strip() for v in out.stdout.splitlines() if v.strip()})
    if out.returncode != 0 or len(versions) != 1:
        raise RuntimeError(f"khong doc duoc driver NVIDIA (exit {out.returncode}): {out.stderr.strip()[:200]}")
    return versions[0]


FINGERPRINT_VERSION = 1
FINGERPRINT_BASE = {"fingerprint_version", "system", "machine", "cpu_model", "cpu_count", "python_version",
                    "package_versions", "device"}
FINGERPRINT_CUDA = {"gpu", "torch_cuda", "cudnn", "nvidia_driver"}


def check_fingerprint_schema(rt: dict) -> str | None:
    """Schema fingerprint (review R10-H3): dung tap khoa theo thiet bi, gia tri khong rong, digest tinh lai duoc.
    None neu hop le."""
    if rt.get("fingerprint_version") != FINGERPRINT_VERSION:
        return f"fingerprint_version {rt.get('fingerprint_version')} != {FINGERPRINT_VERSION}"
    want = FINGERPRINT_BASE | (FINGERPRINT_CUDA if rt.get("device") == "cuda" else set()) | {"session", "fingerprint_digest"}
    if set(rt) != want:
        return f"fingerprint sai tap khoa: thieu {sorted(want - set(rt))}, thua {sorted(set(rt) - want)}"
    for k in want - {"device", "session"}:
        if rt[k] in (None, "", {}, []):
            return f"fingerprint truong rong: {k}"
    pv = rt["package_versions"]                                      # review R11-M2
    if not isinstance(pv, dict) or set(pv) != set(PACKAGES):
        got = sorted(pv) if isinstance(pv, dict) else type(pv).__name__
        return f"package_versions phai co dung {sorted(PACKAGES)}, dang co {got}"
    bad = sorted(k for k, v in pv.items() if not (isinstance(v, str) and v.strip()))
    if bad:
        return f"package_versions thieu phien ban: {bad}"
    if rt["device"] not in (None, "cpu", "mps", "cuda") or not isinstance(rt["session"], dict):
        return "fingerprint device/session khong hop le"
    if fingerprint_digest(rt) != rt["fingerprint_digest"]:
        return "fingerprint khong tinh lai duoc"
    return None


def fingerprint_digest(fp: dict) -> str:
    """sha256 cua cac yeu to quyet dinh ket qua so (bo 'session' va chinh 'fingerprint_digest')."""
    core = {k: v for k, v in fp.items() if k not in ("session", "fingerprint_digest")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def runtime_fingerprint(device: str | None) -> dict:
    """Dau van moi truong tinh toan cua run (review R8-H1, R9-L1). Digest gom nen tang, CPU, so CPU, Python,
    phien ban goi, thiet bi; them GPU, CUDA runtime, cuDNN, driver NVIDIA khi device = cuda. `session` (vd. phien
    Colab) chi ghi lai de truy vet, KHONG nam trong digest: hai phien cung phan cung/phan mem cho ket qua tat dinh nhu
    nhau. `device` = thiet bi DL thuc te (None voi mo hinh ML)."""
    import os
    import platform

    fp = {"fingerprint_version": FINGERPRINT_VERSION, "system": platform.system(), "machine": platform.machine(),
          "cpu_model": _cpu_model(),
          "cpu_count": os.cpu_count(), "python_version": platform.python_version(),
          "package_versions": environment_snapshot()["package_versions"], "device": device}
    if device == "cuda":
        import torch
        fp.update(gpu=torch.cuda.get_device_name(), torch_cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), nvidia_driver=nvidia_driver_version())
    session = {k: os.environ[k] for k in ("COLAB_RELEASE_TAG", "HOSTNAME") if k in os.environ}
    return {**fp, "session": session, "fingerprint_digest": fingerprint_digest(fp)}


class PeakMemory:
    """Lay mau RSS cua tien trinh moi `interval` giay trong mot luong nen (config.json -> benchmark.rss).

    Neu duoc cung cap ham `extra` (vd. torch.mps.driver_allocated_memory) thi lay mau cung nhip.
    """

    def __init__(self, interval: float = 0.2, extra=None):
        import threading

        import psutil

        self._proc = psutil.Process()
        self._interval = interval
        self._extra = extra
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.peak_rss = 0
        self.peak_extra = 0

    def _sample(self):
        self.peak_rss = max(self.peak_rss, self._proc.memory_info().rss)
        if self._extra is not None:
            self.peak_extra = max(self.peak_extra, int(self._extra()))

    def _loop(self):
        while not self._stop.wait(self._interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._sample()
        import resource

        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # byte tren macOS, KB tren Linux
        import sys

        maxrss_bytes = maxrss if sys.platform == "darwin" else maxrss * 1024
        self.peak_rss = max(self.peak_rss, maxrss_bytes)
        return False
