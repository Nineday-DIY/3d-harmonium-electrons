"""Enclose harmonic chamber wall weights and the resulting ordered-spin data."""

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import sys

from mpmath import iv, mp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "six/weak"))
from certify import PositiveInterval, certified_gauss, tensor_axes, to_iv


def chamber_wall_weights(particles, order):
    if particles == 2:
        return [iv.sqrt(2 / iv.pi)]

    nodes, weights = certified_gauss(order)
    size = particles - 3
    one = PositiveInterval(1, 1)
    zero = PositiveInterval(0, 0)
    parameters = tensor_axes(nodes, size)
    positions = [one]
    for parameter in reversed(parameters):
        positions.append(parameter.multiply(positions[-1]))
    positions.append(zero)
    positions.reverse()

    jacobian = one
    for axis, parameter in enumerate(parameters):
        for _ in range(axis):
            jacobian = jacobian.multiply(parameter)
    weighted_jacobian = jacobian
    for weight in tensor_axes(weights, size):
        weighted_jacobian = weighted_jacobian.multiply(weight)

    pairs = list(itertools.combinations(range(particles - 1), 2))
    squares = {}
    for i, j in pairs:
        difference = positions[j].difference(positions[i])
        squares[i, j] = difference.multiply(difference)

    degree = particles * (particles - 1) - 2
    alpha = (particles**2 - 4) // 2
    constant = (2**(particles * (particles - 1) // 2) /
                (iv.pi**(particles // 2) * math.prod(math.factorial(i) for i in range(particles))))
    constant *= iv.sqrt(iv.pi / particles) * math.factorial(alpha - 1) / 2

    # The foci of this Bernstein ellipse are 0 and 1. For any one complex
    # variable, the other coordinates being real, all position differences
    # have modulus <= 9/8 and the weighted variance has positive real part.
    variance_lower = iv.mpf(1) / 2 - iv.mpf(particles) / 4 * (iv.mpf(3) / 8)**2
    bound = (iv.mpf(9) / 8)**(degree + size * (size - 1) // 2) / variance_lower**alpha
    remainder = (8 * size * bound / 2**(2 * order)).b
    error = iv.mpf([-remainder, remainder])

    independent = []
    for wall in range(particles // 2):
        multiplicities = [1] * (particles - 1)
        multiplicities[wall] = 2
        variance, integrand = zero, weighted_jacobian
        for i, j in pairs:
            multiplicity = multiplicities[i] * multiplicities[j]
            exact = PositiveInterval(multiplicity, multiplicity)
            variance = variance.add(squares[i, j].multiply(exact))
            for _ in range(multiplicity):
                integrand = integrand.multiply(squares[i, j])
        variance = variance.divide(PositiveInterval(particles, particles))
        denominator = one
        for _ in range(alpha):
            denominator = denominator.multiply(variance)
        integral = to_iv(integrand.divide(denominator).sum())
        independent.append(constant * (integral + error))
    return independent + independent[-2::-1]


def sector(particles, magnetization):
    configurations = [state for state in range(1 << particles)
                      if state.bit_count() == particles // 2 + magnetization]
    lookup = {state: index for index, state in enumerate(configurations)}
    two_projectors = {}
    for i, j in itertools.combinations(range(particles), 2):
        block = [[0] * len(configurations) for _ in configurations]
        for index, state in enumerate(configurations):
            if (state >> i ^ state >> j) & 1:
                partner = state ^ (1 << i) ^ (1 << j)
                block[index][index] = 1
                block[index][lookup[partner]] = -1
        two_projectors[i, j] = block
    return two_projectors


def chain_matrix(weights, projectors):
    n = len(projectors[0, 1])
    return [[-sum(weight * projectors[k, k + 1][i][j] for k, weight in enumerate(weights)) / 2
             for j in range(n)] for i in range(n)]


def inertia_below(matrix, value):
    """Count eigenvalues below value by exact rational symmetric elimination."""
    remaining = [row.copy() for row in matrix]
    negative = 0
    for i, row in enumerate(remaining):
        row[i] -= value
    for k in range(len(remaining)):
        pivot = remaining[k][k]
        assert pivot != 0
        negative += pivot < 0
        for i in range(k + 1, len(remaining)):
            for j in range(i, len(remaining)):
                entry = remaining[i][j] - remaining[i][k] * remaining[k][j] / pivot
                remaining[i][j] = remaining[j][i] = entry
    return negative


def eigenvalue_bracket(matrix, estimate, index):
    scale = 10**16
    lower = Fraction(int(mp.floor(estimate * scale)) - 1, scale)
    upper = lower + Fraction(3, scale)
    assert inertia_below(matrix, lower) == index
    assert inertia_below(matrix, upper) == index + 1
    return lower, upper


def frac_mp(value):
    return mp.mpf(value.numerator) / value.denominator


def frac_iv(value):
    return iv.mpf(value.numerator) / value.denominator


def mp_matrix(matrix):
    return mp.matrix([[frac_mp(value) for value in row] for row in matrix])


def matvec(matrix, vector):
    return [sum(x * y for x, y in zip(row, vector)) for row in matrix]


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def outward_pair(value, places=11):
    scale = 10**places
    lower = int(math.floor(float((scale * value).a))) - 1
    upper = int(math.ceil(float((scale * value).b))) + 1
    return [lower / scale, upper / scale]


def spin_certificate(bounds):
    particles = len(bounds) + 1
    weights = [Fraction(round(float(weight.mid) * 10**13), 10**13) for weight in bounds]
    correction = sum(abs(weight - frac_iv(center)).b for weight, center in zip(bounds, weights)).b
    zero_projectors = sector(particles, 0)
    h0 = chain_matrix(weights, zero_projectors)
    values, vectors = mp.eigsy(mp_matrix(h0))
    v = [Fraction(mp.nstr(x, 45)) for x in vectors[:, 0]]
    size = dot(v, v)
    hv = matvec(h0, v)
    rayleigh = dot(v, hv) / size
    deviations = [x - rayleigh * y for x, y in zip(hv, v)]
    residual = iv.sqrt(frac_iv(dot(deviations, deviations) / size))
    lower0, upper0 = eigenvalue_bracket(h0, values[0], 0)
    lower1, upper1 = eigenvalue_bracket(h0, values[1], 1)
    gap = (iv.mpf([frac_iv(lower1 - upper0).a, frac_iv(upper1 - lower0).b])
           + iv.mpf([(-2 * correction).a, (2 * correction).b]))
    assert gap.a > 0

    hz1 = chain_matrix(weights, sector(particles, 1))
    lowest_m1 = mp.eigsy(mp_matrix(hz1), eigvals_only=True)[0]
    m1_lower, m1_upper = eigenvalue_bracket(hz1, lowest_m1, 0)
    assert frac_iv(m1_lower - upper0).a > 2 * correction
    # At nominal weights an M=1 eigenstate occurs at the M=0 second root
    # by SU(2). Weyl separation protects its spin under all weight changes.
    assert inertia_below(h0, m1_lower) == 1
    assert inertia_below(h0, m1_upper) == 2
    if particles >= 4:
        midpoint = Fraction(mp.nstr((values[1] + values[2]) / 2, 20))
        assert inertia_below(h0, midpoint) == 2
        assert frac_iv(midpoint - m1_upper).a > 2 * correction
        hz2 = chain_matrix(weights, sector(particles, 2))
        lowest_m2 = mp.eigsy(mp_matrix(hz2), eigvals_only=True)[0]
        m2_lower, _ = eigenvalue_bracket(hz2, lowest_m2, 0)
        assert frac_iv(m2_lower - upper1).a > 2 * correction

    distance = ((residual.b + correction) /
                (frac_iv(lower1 - rayleigh).a - correction)).b
    projector_error = iv.mpf([-distance, distance])
    estimates = {key: frac_iv(dot(v, matvec(two_projector, v)) / (2 * size))
                 for key, two_projector in zero_projectors.items()}
    probabilities = {key: value + projector_error for key, value in estimates.items()}
    for i in range(particles):
        row = sum(value for key, value in probabilities.items() if i in key)
        assert row.a <= (particles + 2) / 4 <= row.b
    output = {
        "particles": particles,
        "C_bounds": [outward_pair(x) for x in bounds],
        "chain_H_operator_error_bound": outward_pair(correction)[1],
        "gap_over_K_bounds": outward_pair(gap),
        "ground_spin": 0,
        "first_excited_spin": 1,
        "ground_state_pure_state_trace_distance_bound": outward_pair(distance)[1],
        "probability_bounds": {f"{i + 1},{j + 1}": outward_pair(value)
                               for (i, j), value in probabilities.items()},
    }
    if particles == 6:
        observable = estimates[1, 4] - (estimates[0, 1] + estimates[4, 5]) / 2
        output["W_bounds"] = outward_pair(observable + 2 * projector_error)
        output["p12_above_half_lower"] = outward_pair(probabilities[0, 1] - 0.5)[0]
        output["p25_below_half_lower"] = outward_pair(0.5 - probabilities[1, 4])[0]
        assert all((value.a > 0.5) or (value.b < 0.5) for value in probabilities.values())
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=56)
    options = parser.parse_args()
    iv.dps = mp.dps = 65
    results = [spin_certificate(chamber_wall_weights(n, options.order)) for n in (2, 4, 6)]
    print(json.dumps({"gauss_order": options.order, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
