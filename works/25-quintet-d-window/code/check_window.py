"""Combine certified endpoint energies using exact rational arithmetic."""
import json
from fractions import Fraction as Q
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

def read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))

def lower_difference(cells, first, last):
    if cells[0]["left"] != first or cells[-1]["right"] != last:
        raise ValueError("Incorrect endpoints")
    if any(a["right"] != b["left"] for a, b in zip(cells, cells[1:])):
        raise ValueError("Gap in coupling coverage")
    return min(Q(lo)-Q(up) for c in cells for lo, up in zip(c["lower"], c["upper"], strict=True))

def isolation_margin(channels, trial):
    a, b, ua, ub = trial
    assert Q(ua) <= Q(ub)
    return min(Q(channels[a][0])-Q(ua), Q(channels[b][0])-Q(ub), Q(channels[a][1])-Q(ub))

def floor9(x):
    return Q((x*10**9).__floor__(), 10**9)

def main():
    band = read("band.json")
    for name, start, end, threshold in [
        ("positive", "1.8", "3.17", 0), ("upper_half", "1.94", "3.17", -Q(1,2)),
        ("lower_bridge", "2.76", "sqrt40", -Q(1,2)), ("upper_bridge", "2.76", "sqrt40", -Q(1,2))
    ]:
        cells = band[name]
        margin = lower_difference(cells, start, end)-threshold
        assert margin > 0
        print(f"{name}: {len(cells)} cells, minimum excess >= {float(floor9(margin)):.9f}")
    iso = read("isolation.json")
    for parity in ("odd", "even"):
        data = iso[parity]
        trials = data["trial"]
        assert Q(trials[0][0]) == Q(".38") and Q(trials[-1][1]) == Q("3.17")
        assert all(x[1] == y[0] for x,y in zip(trials,trials[1:]))
        margin = min(isolation_margin(data["channels"], t) for t in trials)
        assert margin > 0
        print(f"{parity} isolation >= {float(floor9(margin)):.9f}")
    trials = [t for t in iso["odd"]["trial"] if Q(t[1]) <= Q("2.70")]
    assert Q(trials[-1][1]) == Q("2.70")
    margin = min(max(isolation_margin(c, t) for c in (iso["even"]["channels"], iso["even_refined"])) for t in trials)
    assert margin > Q(1,2)
    print(f"next final energy above odd ground >= {float(floor9(margin)):.9f}")
    overlap = iso["weak_overlap"]
    assert Q(overlap["lambda_max_lower"]) > Q(".38") and Q(overlap["mean_weight_lower"]) > 0
    target = read("target.json")
    lo = {p:Q(x) for p,x in target["ground_lower"].items()}
    up = {p:Q(x.strip("[]").split(",")[1]) for p,x in target["trial_rayleigh"].items()}
    dl, du = floor9(lo["even"]-up["odd"]), -floor9(lo["odd"]-up["even"])
    assert -Q(1,2) < dl < 0 < du < Q(1,2)
    weight = Q(2,3)*(up["odd"]-Q(target["radius_lower_energy"]))/Q(target["radius_coefficient"])
    print(f"sqrt(40): delta in [{float(dl):.9f}, {float(du):.9f}], narrow weight <= {float(-floor9(-weight)):.9f}")

if __name__ == "__main__":
    main()
