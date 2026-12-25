"""生成无个人记录的教学用回归表，可在任意平台复现。"""

import csv
from pathlib import Path
from random import Random

target = Path(__file__).resolve().parents[1] / "frontend/public/samples/regression.csv"
rng = Random(42)
with target.open("w", encoding="utf-8", newline="") as stream:
    rows = csv.writer(stream, lineterminator="\n")
    rows.writerow([f"x{i}" for i in range(1, 11)] + ["target"])
    for _ in range(442):
        x = [round(rng.uniform(-1, 1), 5) for _ in range(10)]
        y = 2 * x[0] - x[1] + x[2] * x[3] + 0.5 * x[4] ** 2 + rng.uniform(-0.04, 0.04)
        rows.writerow([*x, round(y, 5)])
