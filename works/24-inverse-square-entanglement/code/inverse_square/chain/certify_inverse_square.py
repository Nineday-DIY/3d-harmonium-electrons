"""Certify Calogero wall weights and finite ordered-spin chains."""

import argparse
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
import sys

from mpmath import iv, mp
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "screened/chain"))
from certify_chain import (
    PositiveInterval, frac_iv, outward_pair, spin_certificate,
    tensor_axes, to_iv,
)
from certify import legendre_pair, positive_iv, up


ONE = PositiveInterval(1.0, 1.0)
ZERO = PositiveInterval(0.0, 0.0)


@lru_cache(maxsize=None)
def certified_gauss(order):
    """Certify all roots by disjoint intervals with strict endpoint signs."""
    previous_precision = iv.dps
    iv.dps = mp.dps = 80 + order
    try:
        centers, _ = roots_legendre(order)
        nodes, weights = [], []
        radius = mp.mpf(10)**(-40 - order // 2)
        previous = iv.mpf(-1)
        for center in centers:
            root = mp.findroot(lambda x: legendre_pair(order, x)[0],
                               (float(center) - 1e-6, float(center) + 1e-6))
            left = iv.mpf(mp.nstr(root - radius, mp.dps - 10))
            right = iv.mpf(mp.nstr(root + radius, mp.dps - 10))
            assert previous.b < left.a and right.b < 1
            at_left, at_right = legendre_pair(order, left)[0], legendre_pair(order, right)[0]
            assert (at_left.a > 0 and at_right.b < 0) or (at_left.b < 0 and at_right.a > 0)
            node = iv.mpf([left.a, right.b])
            weight = (1 - node**2) / (order * legendre_pair(order - 1, node)[0])**2
            assert weight.a > 0
            nodes.append(positive_iv((1 + node) / 2))
            weights.append(positive_iv(weight))
            previous = right
        return nodes, weights
    finally:
        iv.dps = mp.dps = previous_precision


def binary_power(value, exponent):
    """Outward power for nonnegative bases and nonnegative dyadic exponents."""
    assert exponent >= 0 and exponent.denominator.bit_count() == 1
    integer, fraction = divmod(exponent.numerator, exponent.denominator)
    result = ONE
    factor = value
    while integer:
        if integer & 1:
            result = result.multiply(factor)
        integer //= 2
        if integer:
            factor = factor.multiply(factor)
    factor = value
    divisor = exponent.denominator
    while fraction:
        divisor //= 2
        factor = factor.sqrt()
        if fraction & divisor:
            result = result.multiply(factor)
            fraction -= divisor
    return result


def normalization(particles, nu):
    nu = frac_iv(nu)
    pairs = particles * (particles - 1) // 2
    alp = iv.mpf(particles - 2) / 2 + nu * (pairs - 1)
    product = iv.mpf(1)
    for j in range(1, particles + 1):
        product *= iv.gamma(1 + j * nu) / iv.gamma(1 + nu)
    squared_norm_inverse = (math.factorial(particles) * iv.mpf(2)**(nu * pairs)
                            / (iv.pi**(particles // 2) * product))
    return squared_norm_inverse * iv.sqrt(iv.pi / particles) * iv.gamma(alp) / 2


def panel_bound(particles, nu, constant, left, right, rho, fractional):
    """Weighted AM-GM bound on the normalized one-coordinate ellipse."""
    degree = particles * (particles - 1) // 2 - 1
    size = particles - 3
    width = frac_iv(right - left)
    rho = frac_iv(rho)
    nu = frac_iv(nu)
    imaginary = width * (rho - 1 / rho) / 4
    semimajor = width * (rho + 1 / rho) / 4
    imaginary_variance = particles * imaginary**2 / 4
    real_part = iv.mpf(1) / 2 - imaginary_variance
    assert real_part.a > 0
    amplitude_ratio = (iv.mpf(1) / 2 + imaginary_variance) / real_part
    power = (particles - 2) // 2
    jacobian_bound = (1 + semimajor)**(size * (size - 1) // 2)
    if fractional:
        distance = frac_iv(min((right + left) / 2, 1 - (right + left) / 2)) + semimajor
        # Reserve one unit of pair multiplicity for d<=t or d<=1-t.
        return (constant * jacobian_bound / real_part**power
                * (distance**2 / real_part)**nu
                * (particles * amplitude_ratio / (degree - 1))**(nu * (degree - 1)))
    return (constant * jacobian_bound / real_part**power
            * (particles * amplitude_ratio / degree)**(nu * degree))


def quadrature_rule(particles, nu, constant, target):
    """Build a composite Gauss rule and enclose truncation and integration errors."""
    size = particles - 3
    fractional = (2 * nu).denominator != 1
    truncation = iv.mpf(0)
    if fractional:
        degree = particles * (particles - 1) // 2 - 1
        power = (particles - 2) // 2
        v = frac_iv(nu)
        exterior_bound = (2 * size * constant * 2**power * iv.mpf(2)**v
                          * (iv.mpf(particles) / (degree - 1))**(v * (degree - 1)))
        depth = 2
        while True:
            delta = Fraction(1, 2**depth)
            truncation = exterior_bound * frac_iv(delta)**(2 * v + 1) / (2 * v + 1)
            if truncation.b <= target.a / 2:
                break
            depth += 1
        left_panels = [(Fraction(1, 2**i), Fraction(1, 2**(i - 1)))
                       for i in range(depth, 1, -1)]
        panels = left_panels + [(1 - right, 1 - left) for left, right in reversed(left_panels)]
        rho = Fraction(4)
    else:
        panels = [(Fraction(0), Fraction(1))]
        rho = Fraction(7, 4)

    all_nodes, all_weights, orders = [], [], []
    gauss_error = iv.mpf(0)
    rho_iv = frac_iv(rho)
    local_target = target / (2 * size * len(panels))
    for left, right in panels:
        if fractional:
            extension = (right - left) * (rho + 1 / rho) / 4
            assert 0 < (right + left) / 2 - extension
            assert (right + left) / 2 + extension < 1
        base = (4 * frac_iv(right - left) * panel_bound(
            particles, nu, constant, left, right, rho, fractional) / (1 - 1 / rho_iv))
        order = max(4, math.ceil(math.log(float((base / local_target).b))
                                  / (2 * math.log(float(rho)))))
        remainder = base / rho_iv**(2 * order)
        while remainder.b > local_target.a:
            order += 1
            remainder = base / rho_iv**(2 * order)
        gauss_error += remainder
        orders.append(order)
        nodes, weights = certified_gauss(order)
        anchor = PositiveInterval(float(left), float(left))
        width = PositiveInterval(float(right - left), float(right - left))
        all_nodes.extend(anchor.add(width.multiply(node)) for node in nodes)
        all_weights.extend(width.multiply(weight) for weight in weights)
    error = (size * gauss_error + truncation).b
    return all_nodes, all_weights, error, orders, truncation.b


def blocks(particles, nu, constant, nodes, weights):
    size = particles - 3
    alpha = Fraction(particles - 2, 2) + nu * (particles * (particles - 1) // 2 - 1)
    pairs = tuple(combinations(range(particles - 1), 2))
    powers = [[(2 if i == wall or j == wall else 1) for i, j in pairs]
              for wall in range(particles // 2)]
    chunk_size = max(1, 180_000 // len(nodes)**(size - 1))
    totals = [iv.mpf(0) for _ in powers]
    for start in range(0, len(nodes), chunk_size):
        stop = start + chunk_size
        parameters = tensor_axes(nodes, size)
        measure_weights = tensor_axes(weights, size)
        parameters[0] = PositiveInterval(parameters[0].lo[start:stop], parameters[0].hi[start:stop])
        measure_weights[0] = PositiveInterval(measure_weights[0].lo[start:stop],
                                              measure_weights[0].hi[start:stop])
        positions = [ONE]
        measure = ONE
        for i in range(size - 1, -1, -1):
            positions.append(parameters[i].multiply(positions[-1]))
            measure = measure.multiply(measure_weights[i])
            measure = measure.multiply(binary_power(parameters[i], Fraction(i)))
        positions = [ZERO] + positions[::-1]
        differences = [positions[j].difference(positions[i]) for i, j in pairs]
        squares = [diff.multiply(diff) for diff in differences]
        for wall, multiplicities in enumerate(powers):
            product = ONE
            variance = ZERO
            for multiplicity, diff, square in zip(multiplicities, differences, squares):
                variance = variance.add(square.multiply(PositiveInterval(multiplicity, multiplicity)))
                product = product.multiply(diff)
                if multiplicity == 2:
                    product = product.multiply(diff)
            variance = variance.divide(PositiveInterval(particles, particles))
            density = binary_power(product, 2 * nu).divide(binary_power(variance, alpha))
            totals[wall] += to_iv(measure.multiply(density).sum()) * constant
    return totals


def wall_weights(particles, nu, target):
    if particles == 2:
        v = frac_iv(nu)
        return [iv.mpf(2)**(iv.mpf(1) / 2 - v) / iv.gamma(v + iv.mpf(1) / 2)], {}
    constant = normalization(particles, nu)
    nodes, weights, error, orders, truncation = quadrature_rule(particles, nu, constant, target)
    totals = blocks(particles, nu, constant, nodes, weights)
    bounds = [total + iv.mpf([-error, error]) for total in totals]
    assert all(weight.a > 0 for weight in bounds)
    info = {"nodes_per_axis": len(nodes), "panel_orders": orders,
            "exterior_error_upper": float(up(float(truncation))) if truncation else 0.0,
            "weight_error_upper": float(up(float(error)))}
    return bounds + bounds[-2::-1], info


def certify_case(particles, nu, target):
    coefficients, quadrature = wall_weights(particles, nu, target)
    result = spin_certificate(coefficients)
    result["nu"] = str(nu)
    result["quadrature"] = quadrature
    result["C_ratio_bounds"] = [outward_pair(weight / coefficients[0]) for weight in coefficients]
    if particles == 2 and nu == 1:
        reference = iv.sqrt(2 / iv.pi)
        assert abs(reference - coefficients[0]).b < iv.mpf("1e-60")
    if particles == 4:
        ratio = coefficients[1] / coefficients[0]
        spin_gap = (1 + iv.sqrt((ratio - 1)**2 + 3) - iv.sqrt(ratio**2 + 1)) / 2
        central = iv.mpf(1) / 2 + (ratio - 1) / (2 * iv.sqrt((ratio - 1)**2 + 3))
        edge = (1 + (2 - ratio / 2) / iv.sqrt((ratio - 1)**2 + 3)) / 2
        exact = [spin_gap * coefficients[0], central, edge]
        checked = [result["gap_over_K_bounds"], result["probability_bounds"]["2,3"],
                   result["probability_bounds"]["1,2"]]
        assert all(value.a <= upper and value.b >= lower for value, (lower, upper) in zip(exact, checked))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, action="append", metavar=("N", "NU"))
    parser.add_argument("--target", default="2e-9")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    iv.dps = mp.dps = 65
    if options.case:
        cases = [(int(particles), Fraction(nu)) for particles, nu in options.case]
    else:
        grid = [Fraction(text) for text in ("1", "5/4", "3/2", "2", "4", "8")]
        cases = [(2, nu) for nu in (Fraction(1), Fraction(5, 4), Fraction(35, 8))]
        cases += [(particles, nu) for particles in (4, 6) for nu in grid]
        cases += [(6, Fraction(text)) for text in ("35675/8192", "8919/2048", "35/8", "9/2")]
    result = []
    for particles, nu in cases:
        data = certify_case(particles, nu, iv.mpf(options.target))
        result.append(data)
        print(f"N={particles}, nu={nu}: {data['quadrature']}", file=sys.stderr, flush=True)
    report = json.dumps({"cases": result}, indent=2) + "\n"
    if options.output:
        options.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
