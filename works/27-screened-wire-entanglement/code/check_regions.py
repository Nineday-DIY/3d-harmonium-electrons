"""Check the ordered singlet probability criteria from three interval tables."""

import argparse
import csv
import json
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path


DATA = Path(__file__).resolve().parent.parent / "data"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), parse_float=F, parse_int=F)


def display(x):
    with localcontext() as ctx:
        ctx.prec = 15
        return str(Decimal(x.numerator) / Decimal(x.denominator))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tight", type=Path, default=DATA / "closed-shell.json")
    p.add_argument("--actions", type=Path, default=DATA / "bare-actions.json")
    p.add_argument("--dilute", type=Path, default=DATA / "dilute-chain.json")
    args = p.parse_args()
    tight, actions, dilute = map(read, (args.tight, args.actions, args.dilute))
    with (DATA / "pair-criteria.csv").open(encoding="utf-8", newline="") as src:
        rows = {r["region"]: r for r in csv.DictReader(src)}

    t, m, d = [rows[name] for name in ("tight", "intermediate", "dilute")]
    for row, signs in ((t, (">", "<", "<")), (m, ("<", ">", ">")),
                       (d, (">", "<", "<"))):
        assert tuple(row[k + "_relation"] for k in ("p12", "p25", "W")) == signs
        assert F(row["p25_bound"]) - F(row["p12_bound"]) == F(row["W_bound"])
        assert (F(row["p25_bound"]) > F(1, 2)) == (row is m)
        assert (F(row["p12_bound"]) > F(1, 2)) == (row is not m)

    # A single projection changes by at most sqrt(108*w). Compare squares
    # exactly at the largest stated w. Both margins must first be positive.
    w = F(1, 4096)
    delta2 = 2 * F(tight["coulomb_expectation_upper_in_oscillator_units"]) * w
    lo12, hi25 = tight["free_p12_bounds"][0], tight["free_p25_bounds"][1]
    for margin in (lo12 - F(t["p12_bound"]), F(t["p25_bound"]) - hi25):
        assert margin > 0 and margin**2 > delta2
    assert delta2 < 1

    a1, a2, a3 = actions["full_actions_from_edge_to_center"]
    inner_margin = a2[0] - a3[1]
    outer_margin = a1[0] - 2 * a2[1] + a3[0]
    end_exponent = 2 * a1[1] - 2 * a2[0] + a3[1]
    assert inner_margin > 0 and outer_margin > 0 and end_exponent < F("3.28")
    # This transfer uses the analytic condition u_m/g_m < 1/256.
    assert F(5, 16) + F(1, 16) == F(m["p12_bound"])
    assert F(7, 8) - F(1, 16) == F(m["p25_bound"])

    case = next(c for c in dilute["cases"] if c["particles"] == 6)
    pair = case["probability_bounds"]
    assert case["ground_spin"] == 0 and case["gap_over_K_bounds"][0] > 0
    assert pair["1,2"][0] > F(d["p12_bound"])
    assert pair["2,5"][1] < F(d["p25_bound"])
    print("free ordered pairs: p12 >=", display(lo12), "p25 <=", display(hi25))
    print("tight squared projector error <=", str(delta2))
    print("bare action margins >=", display(inner_margin), display(outer_margin))
    print("bare end-gap exponent <=", display(end_exponent), "< 3.28")
    print("intermediate: u_m/g_m < 1/256 transfers both bounds")
    for key in ("1,2", "2,5"):
        print("dilute limit", key, [display(x) for x in pair[key]])
    for name, row in rows.items():
        print(name, *[f"{k}{row[k + '_relation']}{row[k + '_bound']}"
                      for k in ("p12", "p25", "W")])


if __name__ == "__main__":
    main()
