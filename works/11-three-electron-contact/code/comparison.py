"""Recompute the finite-window comparison from the stored solver outputs."""

import csv
import json
from pathlib import Path
import sys


DATA = Path(__file__).resolve().parents[1] / "data"
TIMES = (8, 12, 16, 24, 32, 48, 64, 96)


def read_series(sector):
    order = 3 if sector == "doublet" else 4
    focused = f"focused-{sector}-q{order}"
    rows = {}
    for stem in (focused, f"{focused}-low", f"heldout-{sector}-q{order}"):
        path = DATA / "perimetric" / f"{stem}.json"
        for row in json.loads(path.read_text(encoding="utf-8-sig")):
            rows[int(row["t"])] = [row["E"], row["log_observable"]]

    well = f"boundary-well-{sector}"
    for stem in (well, f"{well}-extra", f"holdout96-var-{sector}"):
        path = DATA / "jacobi" / f"{stem}.jsonl"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            row = json.loads(line)
            tail = row["refined_tail"]
            (r1, l1), (r2, l2) = sorted(tail["log_ball_estimates"])[:2]
            intercept = (r2 * l1 - r1 * l2) / (r2 - r1)
            rows[int(row["t"])].extend(
                (row["energy"], tail["log_coefficient"], intercept)
            )
    return {t: rows[t] for t in TIMES}


def main():
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow((
        "sector", "1/h", "h", "E_perimetric", "logO_perimetric",
        "E_Jacobi_angle", "logO_Jacobi_angle", "logO_small_ball_extrap",
        "abs_delta_logO_between_methods", "B_eff_edge_starting_here",
        "B_eff_angle_starting_here", "abs_delta_logO_interface_at_96",
    ))
    for sector in ("doublet", "quartet"):
        series = read_series(sector)
        baseline = DATA / "jacobi" / f"holdout96-{sector}.jsonl"
        old_log = json.loads(baseline.read_text(encoding="utf-8-sig"))[
            "refined_tail"
        ]["log_coefficient"]
        for t, row in series.items():
            slopes = [
                (2 * series[2 * t][j] - row[j] - series[4 * t][j]) / t
                if 4 * t in series else ""
                for j in (1, 3)
            ]
            interface_delta = abs(row[3] - old_log) if t == 96 else ""
            writer.writerow((
                sector, t, 1 / t, *row, abs(row[3] - row[1]),
                *slopes, interface_delta,
            ))


if __name__ == "__main__":
    main()
