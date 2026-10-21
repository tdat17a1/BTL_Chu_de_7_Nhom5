# Cac target duoc bo sung dan theo tung giai doan (xem README.md).
PY := .venv/bin/python
PYTHON ?= python3.12

.PHONY: env env-check matrix test

# GD0: tao moi truong ao (Python 3.12), cai thu vien da ghim va goi btl7 (editable)
env:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip install --no-deps -e .

# GD0: moi kiem tra chay trong mot tien trinh rieng (tranh xung dot libomp torch/lightgbm)
env-check:
	$(PY) scripts/env_check.py mps
	$(PY) scripts/env_check.py lightgbm

# Sinh configs/run_matrix.csv tu configs/experiments/*.json
matrix:
	$(PY) scripts/build_run_matrix.py

test:
	$(PY) -m pytest -q
