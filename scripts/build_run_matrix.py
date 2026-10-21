"""Sinh configs/run_matrix.csv tu configs/experiments/*.json va in tom tat so run."""

import csv
from collections import Counter

from btl7.config import MATRIX_COLUMNS, ROOT, build_run_matrix


def main() -> None:
    rows = build_run_matrix()
    out = ROOT / "configs" / "run_matrix.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MATRIX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Da ghi {len(rows)} run vao {out.relative_to(ROOT)}")
    by_exp = Counter((r["experiment"], r["optional"]) for r in rows)
    for (exp, optional), count in sorted(by_exp.items(), key=lambda x: (int(x[0][0][1:]), x[0][1])):
        print(f"  {exp:4s} {'(tuy chon)' if optional else '':11s} {count:5d}")


if __name__ == "__main__":
    main()
