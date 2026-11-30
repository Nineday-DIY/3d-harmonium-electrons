"""Eight-electron projected oscillator resolvent by Gaussian Wick contraction."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from pathlib import Path
import json
from math import factorial

import mpmath as mp
import numpy as np


PERM = list(permutations(range(4)))
SIGN = np.array([(-1) ** sum(i > j for i, j in combinations(p, 2)) for p in PERM])
SLOTS = np.moveaxis(np.indices((4, 4, 4, 4)).reshape(4, -1), 0, 1)
ASSIGN = np.array(PERM)
TENSOR_SIGN = (SIGN[:, None, None, None] * SIGN[None, :, None, None]
               * SIGN[None, None, :, None] * SIGN[None, None, None, :]).ravel()
FLAT_SLOTS = [(64 * ASSIGN[:, k, None, None, None]
               + 16 * ASSIGN[None, :, k, None, None]
               + 4 * ASSIGN[None, None, :, k, None]
               + ASSIGN[None, None, None, :, k]).ravel() for k in (1, 2, 3)]


class Polynomial(dict):
    """Exact polynomial in T=t², h=a²/(1+2a²), and z."""

    def __init__(self, value=0):
        super().__init__(value if isinstance(value, dict)
                         else ({(0, 0, 0): int(value)} if value else {}))

    def __add__(self, other):
        result = defaultdict(int, self)
        for key, value in Polynomial(other).items():
            result[key] += value
        return Polynomial({k: v for k, v in result.items() if v})

    __radd__ = __add__

    def __neg__(self):
        return Polynomial({k: -v for k, v in self.items()})

    def __sub__(self, other):
        return self + (-Polynomial(other))

    def __rsub__(self, other):
        return Polynomial(other) + (-self)

    def __mul__(self, other):
        result = defaultdict(int)
        for (t, h, z), left in self.items():
            for (u, j, q), right in Polynomial(other).items():
                result[t + u, h + j, z + q] += left * right
        return Polynomial({k: v for k, v in result.items() if v})

    __rmul__ = __mul__


T = Polynomial({(1, 0, 0): 1})
H = Polynomial({(0, 1, 0): 1})
Z = Polynomial({(0, 0, 1): 1})


def representative_edges(measure):
    """Reduce the source edges by the spin-preserving stabilizer of measure."""
    actions = [up + tuple(i + 4 for i in down)
               for up, down in product(PERM, repeat=2)
               if set(measure) == {up[i] if i < 4 else down[i - 4] + 4 for i in measure}]
    reps = Counter(min(tuple(sorted((p[i], p[j]))) for p in actions)
                   for i, j in combinations(range(8), 2))
    assert sum(reps.values()) == 28
    return reps


def wick_polynomial(measure, source):
    d = [int(i == measure[0]) - int(i == measure[1]) for i in range(8)]
    s = [int(i == source[0]) - int(i == source[1]) for i in range(8)]
    overlap = sum(i * j for i, j in zip(d, s))
    cov = [[int(i == j) - H * s[i] * s[j] for j in range(8)] for i in range(8)]
    mean_x = [d[i] - H * T * overlap * s[i] for i in range(8)]
    mean_y = [d[i] - H * overlap * s[i] for i in range(8)]
    positions = [(int(i), int(j + 4), int(k), int(l + 4)) for i, j, k, l in SLOTS]
    wick = []
    for i, j, k, l in positions:
        wick.append(cov[i][k] * cov[j][l] + cov[i][l] * cov[j][k]
                    + H * H * s[i] * s[j] * s[k] * s[l])
    coefficients = np.array([[p.get((0, degree, 0), 0) for p in wick]
                             for degree in range(3)], dtype=np.int64)
    xy = np.zeros((5, 256), dtype=np.int64)
    for i, j in product(range(3), repeat=2):
        np.add.at(xy[i + j], FLAT_SLOTS[2], TENSOR_SIGN
                  * coefficients[i, FLAT_SLOTS[0]] * coefficients[j, FLAT_SLOTS[1]])
    answer = Polynomial()
    for index, (i, j, k, l) in enumerate(positions):
        weight = Polynomial({(0, n, 0): int(xy[n, index])
                             for n in range(5) if xy[n, index]})
        if not weight:
            continue
        a, b, c, d = mean_x[i], mean_x[j], mean_y[k], mean_y[l]
        axial = (T * wick[index]
                 + Z * (H * s[k] * s[l] * a * b
                        + H * T * T * s[i] * s[j] * c * d
                        - T * (a * c * cov[j][l] + a * d * cov[j][k]
                               + b * c * cov[i][l] + b * d * cov[i][k]))
                 + Z * Z * T * a * b * c * d)
        answer += weight * axial
    return overlap * overlap, answer


def model_polynomials():
    """All 784 ordered edge pairs, with the D8 spin weights."""
    parts = defaultdict(Polynomial)
    for measurement, scaled_weight in (((0, 1), 12 * 12), ((0, 4), -9 * 16)):
        for source, multiplicity in representative_edges(measurement).items():
            overlap2, poly = wick_polynomial(measurement, source)
            parts[overlap2] += (scaled_weight * multiplicity) * poly
    assert set(parts) == {0, 1, 4}
    # A constant source leaves only t^6 times the free readout. At q=0
    # the all-edge sum vanishes before the virtual-time projection.
    for overlap, multiplicity in ((4, 1), (1, 12), (0, 15)):
        assert {key: value for key, value in parts[overlap].items() if key[1] == 0} == {
            (1, 0, 1): -24*factorial(4)**2*multiplicity,
            (1, 0, 2): -9*factorial(4)**2*multiplicity,
        }
    assert all(key[2] for key in sum(parts.values()))
    return parts


def at_z(polynomials, z, scalar=mp):
    result = {}
    for overlap, poly in polynomials.items():
        result[overlap] = []
        for t in range(4):
            row = {h: scalar.fsum(value * z**k for (i, j, k), value in poly.items()
                                  if (i, j) == (t, h))
                   for h in sorted({j for (i, j, k) in poly if i == t})}
            result[overlap].append([row.get(h, 0) for h in range(max(row, default=0)+1)])
    return result


def exp_integrals(u, count):
    """Integrals after subtraction through t^6, in the order T^0 to T^3."""
    terms = [mp.mpf(1)]
    for n in range(1, count + 1):
        terms.append(terms[-1] * u / n)
    return [mp.fsum(terms[n] / (n + k - 1) for n in range(max(0, 2 - k), count + 1))
            for k in range(4)]


def quadrature(polynomials, z, kappa, degree, series_count):
    coeff = at_z(polynomials, z)
    # The Slater tensors contribute (4!)^-2; the spin weights carry 1/56;
    # dt gives 1/2 and da beta^1.5 gives 1/sqrt(2). Response carries -4/sqrt(pi).
    norm = -2 * mp.exp(-z) / (56 * factorial(4)**2 * mp.sqrt(2 * mp.pi))
    cache = {}

    def parts(b):
        if b not in cache:
            h = b*b/2
            values = []
            for overlap in (4, 1, 0):
                moments = exp_integrals(z * h * overlap / 2, series_count)
                matrix_element = mp.fsum(mp.polyval(row[::-1], h)*moment
                                         for row, moment in zip(coeff[overlap], moments))
                values.append(norm * matrix_element)
            cache[b] = values
        return cache[b]

    def source_weight(b, profile):
        if profile == "C":
            return 1
        y = kappa*kappa*(1-b*b)/(2*b*b)
        polynomial = {"Y": 1, "E": 1+y, "H": 1+y+2*y*y/3}[profile]
        return mp.exp(-y) * polynomial

    out = {}
    for profile in ("C", "Y", "E", "H"):
        terms = [mp.quad(lambda b: parts(b)[i]*source_weight(b, profile),
                         [0, mp.mpf(1)/4, mp.mpf(1)/2, mp.mpf(3)/4, 1],
                         maxdegree=degree)
                 for i in range(3)]
        free = -mp.exp(-z) * (3*z/7 + 9*z*z/56)
        out[profile] = {"edges_same_adjacent_disjoint": terms,
                        "response": mp.fsum(terms),
                        "first_order_readout_lambda_1e-12": free + mp.mpf("1e-12")*mp.fsum(terms)}
    return out


def run(output_path):
    polynomials = model_polynomials()
    runs = []
    for dps, degree, count in ((38, 7, 155), (54, 8, 195)):
        with mp.workdps(dps):
            z = mp.mpf("41.345243")
            run_values = quadrature(polynomials, z, mp.mpf(1), degree, count)
            runs.append({"dps": dps, "quadrature_maxdegree": degree, "series_order": count,
                         "profiles": {p: {k: [mp.nstr(x, 32) for x in v] if isinstance(v, list)
                                          else mp.nstr(v, 32) for k, v in values.items()}
                                      for p, values in run_values.items()}})
    output_path.write_text(json.dumps({"z": "41.345243", "kappa": 1, "N": 8, "runs": runs},
                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
