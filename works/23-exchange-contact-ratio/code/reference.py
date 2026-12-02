"""Tabulate the fixed-width threshold predictions and the d=128 comparison."""
import json
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
def read(name):
    return [json.loads(line) for line in (DATA / name).read_text(encoding="utf-8").splitlines()]

def main():
    cusp = read("cusp.jsonl")
    holdout = read("holdout128.jsonl")
    print("w\tF_reference\tF_cusp_fit\tJ_over_contact_d128\tbias_percent")
    for w, nominal in [(0.5,2.9972),(1.0,11.903),(2.0,58.60)]:
        rows = [r for r in cusp if r["w"] == w]
        step = np.array([r["refine"] for r in rows])
        fit = np.polyfit(step**2, [r["F"] for r in rows], 1)[1]
        row, = [r for r in holdout if r["width"] == w and r["spacing"] == .56]
        ratio = row["gap"]/row["contact"]
        assert abs(ratio-row["ratio"]) < 1e-11
        print(f"{w:g}\t{nominal:g}\t{fit:.6f}\t{ratio:.8f}\t{100*(ratio/nominal-1):.5f}")

if __name__ == "__main__":
    main()
