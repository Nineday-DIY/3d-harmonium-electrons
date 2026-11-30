"""Independent interval Wick–Mehler responses for the eight-electron shell."""

import argparse
from fractions import Fraction as F
from math import ceil, factorial
from pathlib import Path
import json
import sys

from mpmath import iv


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'screening_cloud_check'))
from enclose import interval, outwards, quadrature_rule
from wick_mehler import at_z, model_polynomials


OVERLAPS = (4, 1, 0)
EDGE_NAMES = ('same', 'adjacent', 'disjoint')


def moments(u):
    """Enclose the four projected virtual-time integrals, n + k >= 2."""
    if u.b == 0:
        return [iv.mpf(v) for v in (0, 0, 1, 0.5)]
    order = max(36, ceil(2.7 * float(u.b)) + 32)
    term = iv.mpf(1)
    terms = []
    for n in range(1, order + 1):
        term *= u / n
        terms.append(term / n)
    ratio = u / (order + 1)
    assert ratio.b < 1
    tail = (term * ratio / ((order + 1) * (1 - ratio))).b
    i1 = iv.fsum(terms) + iv.mpf([0, 1]) * tail
    exponential = iv.exp(u)
    return [u*i1 - exponential + 1 + u, i1,
            (exponential - 1) / u, ((u - 1)*exponential + 1) / u**2]


def discretization(polynomials, z, norm, gamma_max, count):
    """Bound the quadrature remainder for each ordered edge class."""
    first = F(1, 4)
    right_edges = [first]
    while right_edges[-1] < 1:
        right_edges.append(min(F(1), F(33, 32) * right_edges[-1]))

    def analytic_bound(bmax):
        h = interval(bmax * bmax / 2)
        return [abs(norm) * iv.exp(z*h*d/2) * iv.fsum(
            abs(value)*h**j*z**k for (_, j, k), value in polynomials[d].items())
                for d in OVERLAPS]

    # On |b-c| <= c/8, Re(1/(2 b^2)) >= 3/8 and
    # |1/(2 b^2)| <= 2 Re(1/(2 b^2)). See mehler.md.
    gamma = interval(gamma_max)
    bound = 5*gamma/4
    weight_bound = iv.exp(gamma/8) * (1 + bound + 2 + (2*bound**2 + 8*bound + 16)/3)
    ordinary = analytic_bound(F(9, 8))
    bare_initial = analytic_bound(F(5, 8))
    real_initial = analytic_bound(first)
    eta = interval(F(8, 65))
    ordinary_error = 2*interval(1-first)*weight_bound*eta**count/(1-eta)
    bare_error = 2*interval(first)*interval(F(1, 4))**count/interval(F(3, 4))
    omitted_weight = interval(first)*iv.exp(-100)
    radii = [(ordinary_error * rest + bare_error * head + omitted_weight * low).b
             for rest, head, low in zip(ordinary, bare_initial, real_initial)]
    return right_edges, radii


def enclose_responses(polynomials, z_exact, profiles):
    """Profiles are (name, kappa squared, shape), with gamma >= 16 for E/H."""
    assert all(shape == 'C' or gamma >= 16 for _, gamma, shape in profiles)
    count = 64
    z = interval(z_exact)
    norm = -2*iv.exp(-z)/(56*factorial(4)**2*iv.sqrt(2*iv.pi))
    coeff = at_z(polynomials, z, scalar=iv)
    panels, radii = discretization(polynomials, z, norm, max(row[1] for row in profiles), count)
    quadrature = [(interval(node), interval(weight)) for node, weight in quadrature_rule(count)]
    results = {key: [iv.mpf(0) for _ in OVERLAPS] for key, _, _ in profiles}
    scales = [(key, interval(gamma), shape) for key, gamma, shape in profiles]
    left = F(0)
    for right in panels:
        width = interval(right-left)
        center = interval((left+right)/2)
        for node, weight in quadrature:
            b = center + node*width/2
            h = b*b/2
            terms = []
            for overlap in OVERLAPS:
                integrals = moments(z*h*overlap/2)
                matrix = iv.fsum(iv.polyval(row[::-1], h)*moment
                                 for row, moment in zip(coeff[overlap], integrals))
                terms.append(matrix * norm * width * weight)
            for key, gamma, shape in scales:
                if shape == 'C':
                    amplitude = 1
                elif left:
                    y = gamma*(1-b*b)/(2*b*b)
                    polynomial = 1+y if shape == 'E' else 1+y+2*y*y/3
                    amplitude = iv.exp(-y)*polynomial
                else:
                    continue
                for index, term in enumerate(terms):
                    results[key][index] += amplitude*term
        left = right
    return {key: [term+iv.mpf([-1, 1])*radius for term, radius in zip(parts, radii)]
            for key, parts in results.items()}, len(panels), count


def pilot(polynomials):
    # Opposite-spin contact and per-pair singlet weight give the known K_1.
    contact_coefficient = iv.mpf(279)/(224*iv.sqrt(2*iv.pi))
    cases = []
    for z in (40, 80, 160):
        profiles = [('C', F(0), 'C'), ('H_low', F(2*z, 5), 'H'),
                    ('H_high', F(2*z), 'H')]
        parts, panels, count = enclose_responses(polynomials, F(z), profiles)
        for name, gamma, _ in profiles[1:]:
            differences = [z*z*(screened-bare)/contact_coefficient
                           for screened, bare in zip(parts[name], parts['C'])]
            total = iv.fsum(differences)
            assert (total.delta/2).b < interval(F(1, 648)).a
            cases.append({'z': z, 'kappa_squared': str(gamma), 'profile': name,
                          'normalized_difference': outwards(total, 36),
                          'normalized_edge_differences': dict(zip(
                              EDGE_NAMES, [outwards(v, 36) for v in differences])),
                          'panels': panels, 'nodes_per_panel': count})
        print('pilot', z, *(case['normalized_difference'] for case in cases[-2:]), flush=True)
    return cases


def finite(polynomials, z, kappa):
    profiles = [('C', F(0), 'C'), ('E', kappa*kappa, 'E'), ('H', kappa*kappa, 'H')]
    parts, panels, count = enclose_responses(polynomials, z, profiles)
    coordinate = interval(z)
    lam = interval(F(1, 10**12))
    free = -iv.exp(-coordinate)*(3*coordinate/7 + 9*coordinate**2/56)
    # 0 <= v <= 1/r makes the previous uniform Hardy bound apply at this kappa.
    radius = F(6, 10**21)
    data = {}
    for name, pieces in parts.items():
        response = iv.fsum(pieces)
        linear = free + lam*response
        exact = linear + iv.mpf([-1, 1])*interval(radius)
        data[name] = {'response': outwards(response, 36),
                      'linear_readout': outwards(linear, 45),
                      'true_readout': outwards(exact, 45)}
    print('finite', float(z), float(kappa), *(data[x]['true_readout'] for x in ('E', 'H')), flush=True)
    return {'z': str(z), 'kappa': str(kappa), 'lambda': '1e-12',
            'hardy_radius': str(radius), 'panels': panels, 'nodes_per_panel': count, 'profiles': data}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('pilot', 'finite'), required=True)
    parser.add_argument('--z', type=F, default=F('41.345243'))
    parser.add_argument('--kappa', type=F, default=F(65, 16))
    options = parser.parse_args()
    iv.dps = 55
    polynomials = model_polynomials()
    result = pilot(polynomials) if options.mode == 'pilot' else finite(polynomials, options.z, options.kappa)
    options.output.write_text(json.dumps({'N': 8, 'iv_dps': iv.dps, options.mode: result}, indent=2)+'\n',
                              encoding='utf-8')
