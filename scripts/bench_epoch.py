"""Do thoi gian / epoch cua mo hinh DL voi HP tuned tren may hien tai (de uoc tinh thoi gian may; khong phai run).

Dung: python -I scripts/bench_epoch.py mlp 1000000      -> results/env/bench_epoch_<model>_n<n>_<host>.json
Seed 0, F_all, tien xu ly mac dinh, HP = results/tuning/<model>/all/n<anchor>.json (anchor theo anchor_rule).
Huan luyen 1 epoch roi 3 epoch (moi lan tu dau, cung seed); s/epoch = (t3 - t1) / 2 (loai chi phi khoi tao).
Ghi lenh, thoi diem, commit + git_dirty, host, thiet bi, thoi gian tung lan; moi lan do THEM vao danh sach "runs"
(may ban -> dao dong lon; bao ca dai do). KHONG ghi results/runs hay manifest.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np

from btl7.config import ROOT, load_all_model_configs, load_project_config
from btl7.data import feature_indices, load_processed, train_indices
from btl7.preprocessing import fit_transform_sets
from btl7.repro import git_code_state
from btl7.tuning import anchor_for


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["mlp", "resnet_mlp"])
    ap.add_argument("n", type=int)
    args = ap.parse_args()
    import torch

    from btl7.runner import _device, detect_host
    from btl7.trainer import train_dl

    project, models = load_project_config(), load_all_model_configs()
    cfg = models[args.model]
    proc = ROOT / project["paths"]["processed_dir"]
    X, y = load_processed(proc)
    idx = np.sort(train_indices(args.n, 0, proc))
    cv = np.load(ROOT / project["eval_sets"]["files"]["clean_val"])
    feats = feature_indices("all", project)
    _, X_tr, ev = fit_transform_sets(cfg["default_preprocessing"], 0, project, np.asarray(X[idx][:, feats], np.float32),
                                     {"cv": np.asarray(X[cv][:, feats], np.float32)})
    anchor = anchor_for(args.n, cfg)
    hp = json.loads((ROOT / "results" / "tuning" / args.model / "all" / f"n{anchor}.json").read_text())["best"]["hp"]
    fixed = {**cfg["fixed"], "init": cfg["architecture"].get("init", "pytorch_default")}
    device = _device(project)
    seconds = {}
    for epochs in (1, 3):
        training = {**cfg["training"], "max_epochs_rule": [{"n_max": None, "max_epochs": epochs}]}
        t0 = time.perf_counter()
        fm = train_dl(args.model, dict(hp), fixed, training, X_tr, np.asarray(y[idx], np.int8), ev["cv"],
                      np.asarray(y[cv], np.int8), seed=0, n=args.n, device=device,
                      threads=project["determinism"]["torch_cpu"]["num_threads"])
        assert fm.info["epochs_run"] == epochs, fm.info["epochs_run"]
        seconds[epochs] = time.perf_counter() - t0
    state = git_code_state(ROOT, project["provenance"]["code_paths"])
    host = detect_host()
    report = {"command": " ".join(["python -I scripts/bench_epoch.py", *sys.argv[1:]]),
              "utc": datetime.now(timezone.utc).isoformat(), "model": args.model,
              "n": args.n, "anchor": anchor, "hp": hp, "host": host, "device": device.type,
              "torch": torch.__version__, "git_head": state["git_head"], "git_dirty": state["git_dirty"],
              "seconds_1_epoch": seconds[1], "seconds_3_epochs": seconds[3],
              "seconds_per_epoch": (seconds[3] - seconds[1]) / 2,
              "note": "uoc tinh thoi gian may, khong phai run trong ma tran; s/epoch = (t3 - t1) / 2"}
    out = ROOT / project["paths"]["env_dir"] / f"bench_epoch_{args.model}_n{args.n}_{host}.json"
    runs = json.loads(out.read_text(encoding="utf-8"))["runs"] if out.exists() else []
    out.write_text(json.dumps({"runs": runs + [report]}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
