"""Cau hinh chung cho pytest.

Da xac nhan (GD2): trong mot tien trinh da nap `lightgbm`, huan luyen torch DA LUONG gay segfault
(xung dot libomp), BAT KE thu tu import. Vi vay:
- phien pytest chinh KHONG nap lightgbm; cac test LightGBM nam o tests/lightgbm_cases.py va duoc
  chay trong mot tien trinh pytest con (xem tests/test_models_ml.py);
- chot chan duoi day lam phien that bai neu ca torch va lightgbm cung bi nap.
"""

import sys


def pytest_sessionfinish(session, exitstatus):
    if "torch" in sys.modules and "lightgbm" in sys.modules:
        print("\nLOI: phien pytest da nap ca torch va lightgbm (nguy co segfault). "
              "Dat test LightGBM vao tests/lightgbm_cases.py.", file=sys.stderr)
        session.exitstatus = 1
