"""Export rigorous enclosures and paired quadrature diagnostics with their provenance."""
import argparse
import csv
import json
from math import exp
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent.parent / "data"
LABELS = {"singletS": "1S+", "singletD": "1D+", "tripletP": "3P+", "quintetS": "5S-"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export_table(output_path):
    bounds = load(DATA / "bounds" / "spectra.json")
    with output_path.open("w", encoding="utf-8", newline="") as output:
        table = csv.writer(output, delimiter="\t", lineterminator="\n")
        table.writerow(["source", "model", "log_b", "lambda", "d", "observable",
                        "estimate", "low", "high", "interval_kind"])
        for group in ("hard", "soft"):
            for row in bounds[group]:
                key = ["bounds/spectra.json", row.get("profile", group), row.get("log_b", ""),
                       row.get("strength", ""), row["diameter"]]
                for spin, (lo, hi) in enumerate(zip(row["lower"], row["upper"])):
                    table.writerow(key + [f"E(S={spin})", "", lo, hi, "spectral_enclosure"])
                table.writerow(key + ["Delta", "", *row["delta"], "spectral_enclosure"])
        for path in sorted((DATA / "four").glob("*.json")):
            records = load(path)
            for row in records:
                if "sectors" not in row:
                    continue
                model = "free" if path.stem == "free" else row["model"]
                key = [f"four/{path.name}", model, row.get("log_b", ""), row.get("lambda", ""),
                       "" if model == "coulomb" else row["d"]]
                if "log_lambda" in row:
                    key[3] = exp(row["log_lambda"])
                for sector, state in row["sectors"].items():
                    values = state["validation"]
                    table.writerow(key + [LABELS[sector], mean(values), min(values), max(values),
                                          "validation_grid_range"])
                delta = row["delta"]
                table.writerow(key + ["Delta_trial", mean(delta), min(delta), max(delta),
                                      "paired_validation_grid_range"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    export_table(parser.parse_args().output)

