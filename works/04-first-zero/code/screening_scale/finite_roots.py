"""Certify first roots for the screening-scale transition at fixed coupling."""

import argparse
import csv
import json
from fractions import Fraction as F
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "screening_cloud"))
from certify_cloud import (CloudGroundState, CloudResponse, I, bare_brackets,
                           certified_band, readout_bounds, roots)


WORK_POINTS = {1: (F(65, 16), F(291, 32)), 2: (F(69, 16),)}


def certify(shell, cutoff, output):
    exponent = 12
    bare_source = 180 if cutoff == 128 else 200
    bare = bare_brackets(bare_source)[shell, exponent]
    center = (bare.lo+bare.hi)/2
    rows = []
    results = []
    for kappa in WORK_POINTS[shell]:
        states = {name: CloudGroundState(CloudResponse(shell, name, cutoff, kappa), exponent)
                  for name in ("E", "H")}
        brackets = {"C": bare}
        for name, state in states.items():
            row = roots.certify(state, center, F(1, 2**28))
            rows.append(dict(J=shell, N=state.n, exponent=exponent, kappa=str(kappa),
                             cutoff=cutoff, profile=name, **row))
            if row["slope_lower"]:
                brackets[name] = I(F(row["negative_through"]), F(row["positive_at"]))
                print(cutoff, state.n, kappa, name, float(brackets[name].lo),
                      float(brackets[name].hi), flush=True)
            else:
                print(cutoff, state.n, kappa, name, "no simple root certified", flush=True)
        result = dict(kappa=str(kappa), a_squared=[str(kappa**2/(2*bare.hi)),
                                                  str(kappa**2/(2*bare.lo))],
                      roots={name: [str(interval.lo), str(interval.hi)]
                             for name, interval in brackets.items()})
        if {"H", "E"} <= brackets.keys():
            result["shift"] = {name: [str(brackets[name].lo-bare.hi), str(brackets[name].hi-bare.lo)]
                               for name in ("H", "E")}
            result["band"] = certified_band(states["E"], states["H"], bare, brackets)
        results.append(result)

    with output.with_suffix(".csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix(".json").write_text(json.dumps(
        dict(J=shell, coupling="1e-12", cutoff=cutoff, bare_cutoff=bare_source, results=results),
        indent=2)+"\n", encoding="utf8")


def threshold(shell, cutoff, output):
    exponent = 12
    bare_source = 180 if cutoff == 128 else 200
    bare = bare_brackets(bare_source)[shell, exponent]
    center = (bare.lo+bare.hi)/2
    history = []

    def signed_readout(kappa):
        state = CloudGroundState(CloudResponse(shell, "H", cutoff, kappa), exponent)
        envelope = readout_bounds(state, bare.lo, bare.hi)
        sign = int(envelope.lo > 0)-int(envelope.hi < 0)
        bounds = [roots.outward(envelope.lo, False), roots.outward(envelope.hi, True)]
        row = dict(kappa=str(kappa), signed_value=sign, readout_bounds_at_bare=bounds)
        history.append(row)
        print(cutoff, shell, kappa, sign, *(float(F(x)) for x in bounds), flush=True)
        return state, row

    lower, upper = WORK_POINTS[shell][0], F(291, 32)
    left_state, left = signed_readout(lower)
    right_state, right = signed_readout(upper)
    if left["signed_value"] != 1 or right["signed_value"] != -1:
        raise RuntimeError("initial endpoints do not certify opposite signs")
    while upper-lower >= F(1, 100):
        midpoint = (lower+upper)/2
        mid_state, mid = signed_readout(midpoint)
        if mid["signed_value"] > 0:
            lower, left_state, left = midpoint, mid_state, mid
        elif mid["signed_value"] < 0:
            upper, right_state, right = midpoint, mid_state, mid
        else:
            break

    for state, row in ((left_state, left), (right_state, right)):
        row["H_first_root"] = roots.certify(state, center, F(1, 2**28))
    output.write_text(json.dumps(dict(J=shell, coupling="1e-12", cutoff=cutoff,
                                      bare_root=[str(bare.lo), str(bare.hi)], history=history,
                                      kappa_endpoints=[str(lower), str(upper)]),
                                 indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", type=int, choices=WORK_POINTS, required=True)
    parser.add_argument("--cutoff", type=int, choices=(128, 144), required=True)
    parser.add_argument("--threshold", action="store_true", help="bracket a zero of D_H at the bare root")
    args = parser.parse_args()
    if args.threshold:
        threshold(args.shell, args.cutoff, HERE/f"finite_threshold_j{args.shell}_{args.cutoff}.json")
    else:
        certify(args.shell, args.cutoff, HERE/f"finite_j{args.shell}_{args.cutoff}")
