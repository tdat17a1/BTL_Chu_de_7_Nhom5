# Cac target duoc bo sung dan theo tung giai doan (xem README.md).
PY := .venv/bin/python
PYTHON ?= python3.12

.PHONY: env env-check matrix test data audit eda smoke repro pilot

# GD0: tao moi truong ao (Python 3.12), cai thu vien da ghim va goi btl7 (editable)
env:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install --no-deps -e .
	$(PY) -m ipykernel install --sys-prefix --name btl7 --display-name "BTL7 (.venv)"

# GD0: moi kiem tra chay trong mot tien trinh rieng (tranh xung dot libomp torch/lightgbm)
env-check:
	$(PY) scripts/env_check.py mps
	$(PY) scripts/env_check.py lightgbm

# Sinh configs/run_matrix.csv tu configs/experiments/*.json
matrix:
	$(PY) scripts/build_run_matrix.py

test:
	$(PY) -m pytest -q

# GD1: du lieu (script doc du lieu tai ve chay voi python -I)
data:
	$(PY) -I scripts/download_data.py
	$(PY) -I scripts/prepare_data.py

audit:
	$(PY) -I scripts/check_leakage.py

eda:
	$(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=btl7 notebooks/01_eda.ipynb

# GD2: moi run mot tien trinh con python -I (scripts/run_experiment.py); repro moi ho mot tien trinh
smoke:
	$(PY) -I scripts/run_experiment.py --experiment E0

repro:
	$(PY) -I scripts/repro_check.py dl
	$(PY) -I scripts/repro_check.py lightgbm

# E1 official: can code sach (git commit truoc)
pilot:
	$(PY) -I scripts/run_experiment.py --experiment E1
	$(PY) -I scripts/summarize_e1.py
