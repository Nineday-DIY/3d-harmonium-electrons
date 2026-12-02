"""Check each energy and gap endpoint by directed rounding of rational inputs."""
import csv
import json
from fractions import Fraction
from math import ceil, floor
from pathlib import Path

folder = Path(__file__).resolve().parents[1] / "data"
bounds = json.loads((folder / "energy-bounds.json").read_text(encoding="utf8"))
with (folder / "spectrum.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
expected_keys = [(p, sign) for p in ("sqrt2", "10", "sqrt1000") for sign in ("+", "-")]
assert [(r["point"], r["parity"]) for r in rows] == expected_keys
for point, data in bounds.items():
    L, U = [[[Fraction(x) for x in pair] for pair in data[k]]
            for k in ("energy_lower", "energy_upper")]
    gL = min(row[1] for row in L) - max(row[0] for row in U)
    gU = min(row[1] for row in U) - max(row[0] for row in L)
    for i, row in enumerate(r for r in rows if r["point"] == point):
        exact = [L[i][0], U[i][0], L[i][1], U[i][1], gL, gU]
        for j, (col, value) in enumerate(zip(
                ("E0_lower","E0_upper","E1_lower","E1_upper","G_lower","G_upper"), exact)):
            rounded = (floor, ceil)[j % 2](value * 10**10)
            assert Fraction(row[col]) == Fraction(rounded, 10**10), (point, i, col)
    print(point, 'G in [' + row['G_lower'] + ', ' + row['G_upper'] + ']')
print("6 rows, 36 outward-rounded entries agree.")
