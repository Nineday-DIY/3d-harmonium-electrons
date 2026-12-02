"""Interval upper enclosure of a collision-free centered Cartesian polygon."""

import argparse
import itertools
import json
from pathlib import Path

from mpmath import iv
import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = tuple(itertools.combinations(range(6), 2))
OCT = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def norm2(x):
    return sum(v**2 for v in x)


def centered(p):
    return tuple(tuple(p[i][j] - sum(row[j] for row in p) / 6 for j in range(3))
                 for i in range(6))


def flatten(p):
    return tuple(itertools.chain.from_iterable(p))


def path_vertices(p, interior, quat):
    def exact(x):
        n, d = float(x).as_integer_ratio()
        return iv.mpf(n) / d

    x, y, z, w = map(exact, quat)
    den = norm2((x, y, z, w))
    two = 2 / den
    rotation = ((1 - two * (y**2 + z**2), two * (x*y - w*z), two * (x*z + w*y)),
                (two * (x*y + w*z), 1 - two * (x**2 + z**2), two * (y*z - w*x)),
                (two * (x*z - w*y), two * (y*z + w*x), 1 - two * (x**2 + y**2)))
    start = tuple(tuple(iv.mpf(q) for q in row) for row in OCT)
    end = tuple(tuple(sum(OCT[i][k] * rotation[k][j] for k in range(3)) for j in range(3))
                for i in p)
    return [start, *(centered(tuple(tuple(map(exact, row)) for row in v)) for v in interior), end]


def enclosure(verts, subdivisions):
    a3 = iv.sqrt(2) + iv.mpf(1) / 4
    a2 = a3 ** (iv.mpf(2) / 3)
    total = iv.mpf(0)
    min_separation = iv.inf
    for left, right in zip(verts[:-1], verts[1:]):
        delta = tuple(tuple(y - x for x, y in zip(a, b)) for a, b in zip(left, right))
        speed_squared = norm2(flatten(delta))
        speed = iv.sqrt(speed_squared)
        pair_left = [tuple(left[i][k] - left[j][k] for k in range(3)) for i, j in PAIRS]
        pair_delta = [tuple(delta[i][k] - delta[j][k] for k in range(3)) for i, j in PAIRS]
        # Reverse triangle inequality gives a lower separation on the entire edge.
        low = [(iv.sqrt(norm2(tuple(r + v/2 for r, v in zip(r0, dv)))) - iv.sqrt(norm2(dv))/2).a
               for r0, dv in zip(pair_left, pair_delta)]
        if min(low) <= 0:
            raise ValueError("insufficient separation margin on an edge")
        min_separation = min(min_separation, min(low))
        # For each 1/|r+tv|, its second derivative is bounded above by 2|v|²/|r+tv|³.
        curvature = speed_squared + sum(2 * norm2(dv) / r**3 for r, dv in zip(low, pair_delta)) / a3
        for i in range(subdivisions):
            t = iv.mpf(2*i + 1) / (2*subdivisions)
            center = tuple(x + t*v for x, v in zip(flatten(left), flatten(delta)))
            mean_height = norm2(center)/2 - 9 + curvature/(24*subdivisions**2)
            mean_height += sum(1/iv.sqrt(norm2(tuple(r + t*v for r, v in zip(r0, dv))))
                               for r0, dv in zip(pair_left, pair_delta)) / a3
            # Jensen on sqrt and the midpoint mean error give the upper bound.
            if mean_height.b < 0:
                raise ValueError("mean height upper below the global minimum")
            total += speed * iv.sqrt(2*mean_height.b) / subdivisions
    return (
        (a2 * total).b,
        (a3 ** (iv.mpf(1) / 3) * min_separation).a,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subdivisions", type=int, default=32)
    parser.add_argument("--input", default="search")
    parser.add_argument("--output", default="upper")
    parser.add_argument("--representative", action="append", help="limit to this class, repeatable")
    args = parser.parse_args()
    iv.dps = 38
    source = np.load(HERE / f"{args.input}.npz")
    output = {"subdivisions_per_edge": args.subdivisions, "interval_decimal_precision": iv.dps,
              "source": f"{args.input}.npz", "classes": {}}
    for key in source:
        if not key.startswith("path_"):
            continue
        rep = key[5:]
        if args.representative and rep not in args.representative:
            continue
        verts = path_vertices(tuple(int(k) - 1 for k in rep), source[key][1:-1], source[f"quaternion_{rep}"])
        upper, sep = enclosure(verts, args.subdivisions)
        # Round outwards to ten decimals using interval inequalities.
        upper_scale = int(float(upper) * 10**10) + 2
        lower_scale = int(float(sep) * 10**10) - 2
        report_upper = iv.mpf(upper_scale) / 10**10
        report_lower = iv.mpf(lower_scale) / 10**10
        assert report_upper.a > upper and report_lower.b < sep
        output["classes"][rep] = {"action_upper": upper_scale / 10**10,
                                  "pair_separation_lower": lower_scale / 10**10,
                                  "segments": len(verts) - 1}
        print(rep, output["classes"][rep], flush=True)
    (HERE / f"{args.output}.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
