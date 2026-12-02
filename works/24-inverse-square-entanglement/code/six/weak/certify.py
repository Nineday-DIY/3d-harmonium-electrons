"""Certified ordered-spin probabilities for the free six-electron closed shell."""

import argparse
import json
import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from mpmath import iv, mp
from scipy.special import roots_legendre


def down(value):
    return np.nextafter(value, -np.inf)


def up(value):
    return np.nextafter(value, np.inf)


@dataclass(frozen=True)
class PositiveInterval:
    """Outward-rounded FP64 enclosure for known nonnegative quantities."""

    lo: float | np.ndarray
    hi: float | np.ndarray

    def add(self, other):
        return PositiveInterval(np.maximum(0, down(self.lo + other.lo)), up(self.hi + other.hi))

    def multiply(self, other):
        return PositiveInterval(np.maximum(0, down(self.lo * other.lo)), up(self.hi * other.hi))

    def divide(self, other):
        return PositiveInterval(np.maximum(0, down(self.lo / other.hi)), up(self.hi / other.lo))

    def difference(self, other):
        return PositiveInterval(np.maximum(0, down(self.lo - other.hi)), up(self.hi - other.lo))

    def sqrt(self):
        return PositiveInterval(np.maximum(0, down(np.sqrt(self.lo))), up(np.sqrt(self.hi)))

    def sum(self):
        # Works for any summation tree on nonnegative entries. The additive
        # term also encloses all possible subnormal rounding errors.
        count = np.size(self.lo)
        error = count * np.finfo(float).eps
        assert error < 0.001
        underflow = count * np.finfo(float).tiny
        lower = down(down(np.sum(self.lo) - underflow) / (1 + error))
        upper = up(up(np.sum(self.hi) + underflow) / (1 - error))
        return PositiveInterval(max(lower, 0), upper)


def legendre_pair(n, x):
    """Return P_n and P_(n-1) with the input's arithmetic."""
    prev, current = 1, x
    for index in range(2, n + 1):
        prev, current = current, ((2 * index - 1) * x * current - (index - 1) * prev) / index
    return current, prev


def positive_iv(bounds):
    return PositiveInterval(max(0, down(float(bounds.a))), up(float(bounds.b)))


def certified_gauss(n):
    """Enclose n disjoint real roots of P_n and the positive weights on [0, 1]."""
    iv.dps = mp.dps = 65
    centers, _ = roots_legendre(n)
    nodes, weights = [], []
    previous = iv.mpf(-1)
    for center in centers:
        root = mp.findroot(lambda x: legendre_pair(n, x)[0], (float(center) - 1e-6, float(center) + 1e-6))
        left = iv.mpf(mp.nstr(root - mp.mpf("1e-40"), 55))
        right = iv.mpf(mp.nstr(root + mp.mpf("1e-40"), 55))
        assert previous.b < left.a and right.b < 1
        at_left = legendre_pair(n, left)[0]
        at_right = legendre_pair(n, right)[0]
        assert (at_left.a > 0 and at_right.b < 0) or (at_left.b < 0 and at_right.a > 0)
        node = iv.mpf([left.a, right.b])
        predecessor = legendre_pair(n - 1, node)[0]
        # At a root, P'_n(x)=n P_(n-1)(x)/(1-x^2). The weight
        # on [0,1] is half the weight on [-1,1].
        weight = (1 - node**2) / (n * predecessor)**2
        assert weight.a > 0
        nodes.append(positive_iv((node + 1) / 2))
        weights.append(positive_iv(weight))
        previous = right
    return nodes, weights


def tensor_axes(values, axis_count):
    lo = np.array([value.lo for value in values])
    hi = np.array([value.hi for value in values])
    return [PositiveInterval(left, right) for left, right in zip(
        np.ix_(*([lo] * axis_count)), np.ix_(*([hi] * axis_count)),
    )]


def to_iv(value):
    return iv.mpf([float(value.lo), float(value.hi)])


def rounded_bounds(value, places=10):
    factor = 10**places
    scaled = value * factor
    lower = (math.floor(float(scaled.a)) - 1) / factor
    upper = (math.ceil(float(scaled.b)) + 1) / factor
    return [lower, upper]


def evaluate(n):
    nodes, weights = certified_gauss(n)
    a, b, c, d = tensor_axes(nodes, 4)
    # Positions 0, a*b*c*d, b*c*d, c*d, d, 1 on the unit span.
    cd = c.multiply(d)
    bcd = b.multiply(cd)
    one = PositiveInterval(1, 1)
    zero = PositiveInterval(0, 0)
    positions = [zero, a.multiply(bcd), bcd, cd, d, one]
    differences_squared = {}
    for i, j in combinations(range(6), 2):
        difference = positions[j].difference(positions[i])
        differences_squared[i, j] = difference.multiply(difference)
    q = zero
    for squared in differences_squared.values():
        q = q.add(squared)
    q = q.divide(PositiveInterval(6, 6))
    q2 = q.multiply(q)
    q4 = q2.multiply(q2)
    q8 = q4.multiply(q4)
    jacobian = b.multiply(c.multiply(c)).multiply(d.multiply(d).multiply(d))
    density = jacobian.divide(q8.multiply(q.sqrt()))
    for weight in tensor_axes(weights, 4):
        density = density.multiply(weight)

    constant = (8 * iv.mpf(math.factorial(16)) /
                (4**8 * math.factorial(8) * iv.pi**2 * iv.sqrt(6)))
    # One-dimensional Gauss error <= 8 M 2^(-2n). Telescope through the
    # four positive, unit-mass factors. The bound M follows from the ellipse
    # in README and applies separately to each spin sequence's integrand.
    bound = (iv.mpf(9) / 8)**15 * (iv.mpf(128) / 37)**(iv.mpf(17) / 2)
    error_high = (32 * bound / 2**(2 * n)).b
    quadrature_error = iv.mpf([-error_high, error_high])
    probability_sum = iv.mpf(0)
    observable = iv.mpf(0)
    pair_probabilities = {pair: iv.mpf(0) for pair in differences_squared}
    for up_spins in combinations(range(6), 3):
        down_spins = tuple(i for i in range(6) if i not in up_spins)
        pattern = density
        for group in (up_spins, down_spins):
            for pair in combinations(group, 2):
                pattern = pattern.multiply(differences_squared[pair])
        probability = constant * (to_iv(pattern.sum()) + quadrature_error)
        spin = [1 if i in up_spins else -1 for i in range(6)]
        left = (1 - 3 * spin[0] * spin[1]) / 4
        mirror = (1 - 3 * spin[1] * spin[4]) / 4
        right = (1 - 3 * spin[4] * spin[5]) / 4
        probability_sum += probability
        observable += probability * (mirror - (left + right) / 2)
        for i, j in pair_probabilities:
            pair_probabilities[i, j] += probability * ((1 - 3 * spin[i] * spin[j]) / 4)

    row_sums = [iv.mpf(0) for _ in range(6)]
    for (i, j), probability in pair_probabilities.items():
        row_sums[i] += probability
        row_sums[j] += probability
    assert all(total.a <= 2 <= total.b for total in row_sums)

    assert probability_sum.a <= 1 <= probability_sum.b
    w_max = iv.mpf(1) / 2048
    potential_upper = iv.mpf(54)
    eta = iv.mpf(3) / 5
    assert observable.b < -eta.b
    weak_upper = (-eta + 2 * iv.sqrt(2 * w_max * potential_upper)).b
    gap_lower = (1 - 2 * w_max * potential_upper).a
    return {
        "gauss_order_per_axis": n,
        "analytic_bound_on_each_pattern_integrand": float(up(float(bound.b))),
        "absolute_quadrature_error_before_normalization_per_pattern": float(up(float(error_high))),
        "total_probability_bounds": rounded_bounds(probability_sum),
        "free_p12_bounds": rounded_bounds(pair_probabilities[0, 1]),
        "free_p25_bounds": rounded_bounds(pair_probabilities[1, 4]),
        "free_W_bounds": rounded_bounds(observable),
        "free_W_certified_upper": -0.6,
        "coulomb_expectation_upper_in_oscillator_units": 54,
        "fixed_positive_transverse_width_max": 1 / 2048,
        "interacting_weak_endpoint_W_upper": float(up(float(weak_upper))),
        "interacting_weak_endpoint_gap_lower_in_oscillator_units": float(down(float(gap_lower))),
        "free_pair_probability_bounds": {
            f"{i + 1},{j + 1}": rounded_bounds(probability)
            for (i, j), probability in pair_probabilities.items()
        },
        "free_pair_probability_row_sum_bounds": [rounded_bounds(total) for total in row_sums],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, default=36)
    options = parser.parse_args()
    if not 24 <= options.order <= 40:
        parser.error("quadrature order must be between 24 and 40")
    print(json.dumps(evaluate(options.order), indent=2))
