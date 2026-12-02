"""Exact octahedral characters and conservative six-electron spectral enclosures."""

import argparse
from fractions import Fraction as F
from itertools import combinations, permutations, product
import json
from math import isqrt, prod
from pathlib import Path


def permutation_sign(p):
    return (-1) ** sum(a > b for i, a in enumerate(p) for b in p[i + 1 :])


def fixed_subsets(p, n):
    return sum({p[i] for i in subset} == set(subset)
               for subset in combinations(range(len(p)), n))


def character_counts():
    shells = ("vacuum", "T2u", "Eg", "T2g", "T1u", "A1g", "Sym2(T2u)")
    sums = {name: [0, 0] for name in shells}
    spin_decomp = {name: 0 for name in ("A1g", "A1u", "T2g")}
    # Off-diagonal components xy, xz, yz realize T2g as quadratic polynomials.
    pairs = tuple(combinations(range(3), 2))
    for axes in permutations(range(3)):
        fixed_axes = [i for i in range(3) if axes[i] == i]
        for signs in product((1, -1), repeat=3):
            det = permutation_sign(axes) * prod(signs)
            p = tuple(2 * axes[i] + (bit ^ (signs[i] < 0))
                      for i in range(3) for bit in (0, 1))
            spin = permutation_sign(p) * (fixed_subsets(p, 3) - fixed_subsets(p, 2))
            mapped = [(pairs.index(tuple(sorted((axes[i], axes[j])))), signs[i] * signs[j])
                      for i, j in pairs]
            t2g = sum(s for i, (j, s) in enumerate(mapped) if i == j)
            t2g_squared = sum(s * mapped[j][1] for i, (j, s) in enumerate(mapped)
                              if mapped[j][0] == i)  # character at the squared group element
            t2u = det * t2g
            characters = (1, t2u, len(fixed_axes) - 1, t2g,
                          sum(signs[i] for i in fixed_axes), 1,
                          (t2u**2 + t2g_squared) // 2)
            for name, char in zip(shells, characters):
                sums[name][0] += spin * char
                sums[name][1] += spin * char * det
            for name, char in zip(spin_decomp, (1, det, t2g)):
                spin_decomp[name] += spin * char
    if any(n % 48 for pair in sums.values() for n in pair):
        raise ArithmeticError("nonintegral octahedral multiplicity")
    assert tuple(spin_decomp.values()) == (48, 48, 48)
    ranks = {name: [v // 48 for v in values] for name, values in sums.items()}
    assert list(ranks.values()) == [[1, 1], [0, 1], [0, 0], [1, 0], [0, 0], [1, 1], [2, 1]]
    return ranks


def sqrt_bounds(x, digits=14):
    scale = 10**digits
    root = isqrt(x.numerator * scale**2 // x.denominator)
    return F(root, scale), F(root + 1, scale)


def mode_bounds():
    lo, hi = sqrt_bounds(F(2))
    eta = ((8 - hi) / 31, (8 - lo) / 31)
    eig = [(1 - 3*eta[1], 1 - 3*eta[0]), (3 - 9*eta[1], 3 - 9*eta[0]),
           (6*eta[0], 6*eta[1]), (1 + 3*eta[0], 1 + 3*eta[1]), (F(3), F(3))]
    modes = [(sqrt_bounds(a)[0], sqrt_bounds(b)[1]) for a, b in eig]
    z = tuple(sum(m[i]*n/2 for m, n in zip(modes, (3, 2, 3, 3, 1))) for i in (0, 1))
    assert z[1] + 2*modes[0][1] < 8
    assert modes[0][1] < modes[1][0] < modes[1][1] < modes[2][0]
    assert modes[2][1] < 2*modes[0][0] < 2*modes[0][1] < modes[3][0]
    margin = min(modes[0][0]/3, (modes[2][0] - modes[0][1])/2,
                 (2*modes[0][0] - modes[2][1])/2)
    assert margin > F(37, 1000)
    return modes, z, margin


def enclosure_check():
    # s=h^(1/3); bounds are monotone on 0<s<=s_max after the factors of s are taken out.
    s = F(1, 100_000)
    k = F(36, 100)
    b = F(8)
    # a>1, sqrt(2)<1.415, pi^2/2<5. Bound the Taylor coefficient in |R_3|<=A |z|^3.
    beta_per_s = 2 * 6 * F(1415, 1000) / (4*(1-s)**4 * k)
    assert beta_per_s < 13
    # (((2+s)/(2-s))^3-1)/s=(24+2s²)/(2-s)^3.
    assert (24+2*s*s)/(2-s)**3 < 4
    assert 1 / ((2-s)**2 - s*s) < 1  # (metric upper factor - 1) / s²
    norm_loss_per_s = 8*b/k
    assert norm_loss_per_s < 178
    # m(s/2)/h and IMS penalty divided by h.
    exterior_lower = min(k*(1-13*s)/(8*s), F(93,1000)/s**3)
    assert exterior_lower > b
    lower_error_per_s = (4+13)*b + 5
    upper_error_per_s = (b*(4+13+52*s+178) + 5*(1+4*s)*(1+13*s))/(1-178*s)
    assert max(lower_error_per_s, upper_error_per_s) < 1600
    return {"h_max": "1e-15", "s_max": str(s), "B_max": 8,
            "lower_error_coefficient_max": float(lower_error_per_s),
            "upper_error_coefficient_max": float(upper_error_per_s),
            "uniform_error_at_h_max": str(1600*s)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args()
    ranks = character_counts()
    modes, z, margin = mode_bounds()
    check = enclosure_check()
    assert F(check["uniform_error_at_h_max"]) < margin
    cumulative = [[sum(ranks[k][p] for k in keys) for p in (0, 1)]
                  for keys in (("vacuum",), ("vacuum", "T2u"), ("vacuum", "T2u", "T2g"))]
    # These are lower/upper rational endpoints; printing strings preserves the certificates.
    result = {"units": "hbar omega0, center of mass removed", "parity_order": ["+", "-"],
              "O_h_shell_multiplicities": ranks, "cumulative_counts": cumulative,
              "mode_intervals": {name: list(map(str, bound)) for name, bound in
                                 zip(("T2u", "Eg", "T2g", "T1u", "A1g"), modes)},
              "Z6_interval": list(map(str, z)), "min_window_margin_lower": str(margin),
              "uniform_comparison": check}
    data = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
