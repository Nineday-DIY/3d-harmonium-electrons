"""Outward enclosure of the independent eight-electron Wick/Mehler quadrature."""

import argparse
from fractions import Fraction as F
from math import cos, factorial, pi
from pathlib import Path
import json

from mpmath import iv
from mpmath.libmp import to_rational

from wick_mehler import at_z, model_polynomials


def interval(a):
    return iv.mpf(a.numerator) / a.denominator


def quadrature_rule(count):
    # Dyadic approximations to Chebyshev nodes. Weights integrate the resulting
    # rational interpolation polynomial exactly, independent of the cosine.
    nodes = sorted(F(round((2**20)*cos(pi*(2*i+1)/(2*count))), 2**20)
                   for i in range(count))
    weights = []
    for node in nodes:
        p = [F(1)]
        for other in nodes:
            if other == node:
                continue
            q = [F(0)]*(len(p)+1)
            for j, coefficient in enumerate(p):
                q[j] -= other*coefficient/(node-other)
                q[j+1] += coefficient/(node-other)
            p = q
        weights.append(sum(p[j]/(j+1) for j in range(0, len(p), 2)))
    assert sum(weights) == 1 and all(weight >= 0 for weight in weights)
    return list(zip(nodes, weights))


def moments(u, order):
    values = [iv.mpf(0), iv.mpf(0), iv.mpf(1), iv.mpf(1)/2]
    term = iv.mpf(1)
    for n in range(1, order+1):
        term *= u/n
        for k in range(max(2-n, 0), 4):
            values[k] += term/(n+k-1)
    return values


def outwards(value, scale=32):
    rational = [F(*to_rational(x))*10**scale for x in value._mpi_]
    lo, hi = [f.numerator//f.denominator for f in (rational[0], -rational[1])]
    return [str(F(lo, 10**scale)), str(F(-hi, 10**scale))]


def calculate(path):
    iv.dps = 45
    z = iv.mpf("41.345243")
    order, count = 145, 28
    polynomial = model_polynomials()
    coeff = at_z(polynomial, z, scalar=iv)
    norm = -2*iv.exp(-z)/(56*factorial(4)**2*iv.sqrt(2*iv.pi))

    def kernel(x):
        h = x*x/2
        result = []
        for overlap in (4, 1, 0):
            time_integrals = moments(z*h*overlap/2, order)
            result.append(norm * iv.fsum(iv.polyval(row[::-1], h)*moment for row, moment
                                         in zip(coeff[overlap], time_integrals)))
        return result

    # Enclosure on every complex disk of radius c/4 centred at a positive
    # panel midpoint c <= 1. The Coulomb initial panel uses radius 1/4.
    bounds = [sum(abs(value)*(iv.mpf(25)/32)**j*z**k for (_, j, k), value in poly.items())
              for poly in polynomial.values()]
    norm_poly = abs(norm)*sum(bounds)
    complex_norm = 24*norm_poly*iv.exp(25*z/16)
    series_error = (24*norm_poly*z**(order+1)/factorial(order+1)/(1-z/(order+2))).b
    first_panel = F(1, 32)
    ratio = F(33, 32)
    ends = [first_panel]
    while ends[-1] < 1:
        ends.append(min(ends[-1]*ratio, F(1)))
    rule = quadrature_rule(count)
    weights = [(interval(r), interval(w)) for r, w in rule]
    ratio_radius = iv.mpf(1)/16  # Includes the special Coulomb initial panel.
    panel_error = (complex_norm*ratio_radius**count/(1-ratio_radius)
                   * interval(1+sum(abs(w) for _, w in rule))).b
    tail_error = (complex_norm*iv.exp(-490)).b
    radius = (panel_error+series_error+tail_error).b
    assert radius < iv.mpf("1e-14")
    results = {profile: [iv.mpf(0)]*3 for profile in ("C", "Y", "E", "H")}
    left = F(0)
    for right in ends:
        width = interval(right-left)
        mid = interval((right+left)/2)
        for node, weight in weights:
            b = mid+node*width/2
            values = kernel(b)
            if left == 0:
                profiles = {"C": 1}
            else:
                y = (1-b*b)/(2*b*b)
                exp = iv.exp(-y)
                profiles = {"C": 1, "Y": exp, "E": exp*(1+y), "H": exp*(1+y+2*y*y/3)}
            for profile, amplitude in profiles.items():
                for index, value in enumerate(values):
                    results[profile][index] += value*weight*width*amplitude
        left = right
    error = iv.mpf([-1, 1])*radius
    lam = iv.mpf("1e-12")
    free = -iv.exp(-z) * (3*z/7+9*z*z/56)
    readout_radius = iv.mpf("6e-21")
    out = {}
    for profile, parts in results.items():
        response = sum(parts)+error
        estimated = free+lam*response
        exact = estimated+iv.mpf([-1, 1])*readout_radius
        out[profile] = {"response_interval": outwards(response),
                        "linear_readout_interval": outwards(estimated, 36),
                        "true_readout_interval": outwards(exact, 36)}
    assert F(out["E"]["true_readout_interval"][1]) < 0 < F(out["H"]["true_readout_interval"][0])
    path.write_text(json.dumps({"N": 8, "z": "41.345243", "kappa": 1, "lambda": "1e-12",
                                "panels": len(ends), "nodes_per_panel": count, "series_order": order,
                                "combined_integration_error_upper": outwards(radius, 50)[1],
                                "true_state_remainder_upper": "6e-21",
                                "profiles": out}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    calculate(parser.parse_args().output)
