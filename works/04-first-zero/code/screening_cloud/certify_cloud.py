"""Outward first-root certificates for three repulsive screened pair potentials."""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from math import ceil, comb, factorial, floor, isqrt, perm
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "closed_zero"))
import firstorder as fo
import roots

I, iv, probe = fo.I, fo.iv, fo.probe
PRECISION = 10**440
PROFILES = {"Y": (F(1),), "E": (F(1), F(1, 2)), "H": (F(1), F(2, 3), F(1, 6))}
WORK_POINTS = {1: (12, 18), 2: (12, 18, 24)}
ROOT_GRID_BITS = {12: 28, 18: 34, 24: 39}


def round_out(lower, upper):
    return I(F(floor(lower*PRECISION), PRECISION), F(ceil(upper*PRECISION), PRECISION))


def alternating(terms):
    partial = F(0)
    for k, term in enumerate(terms):
        if term < F(1, PRECISION):
            return min(partial, partial+(-1)**k*term), max(partial, partial+(-1)**k*term)
        partial += (-1)**k*term
    raise RuntimeError("expected an infinite stream with a vanishing tail")


def atan_terms(denominator):
    power, k = denominator, 0
    while True:
        yield F(1, (2*k+1)*power)
        power *= denominator**2
        k += 1


def area_terms(kappa):
    value, k = F(kappa), 0
    while True:
        yield value/(2*k+1)
        k += 1
        value *= F(kappa**2, 2*k)


def exp_enclosure(argument):
    total = term = F(1)
    order = 1
    while True:
        term *= argument/order
        ratio = argument/(order+1)
        if ratio < 1 and term/(1-ratio) < F(1, PRECISION):
            return round_out(total, total+term/(1-ratio))
        total += term
        order += 1


def positive_gaussian_integral(decay):
    """Enclose I_0 via successive ratios of positive Gaussian moments."""
    numerator, denominator = F(decay).as_integer_ratio()
    scale = PRECISION*10**8
    squared_scale = denominator*scale**2
    scaled_decay = numerator*scale
    depth = 256
    while True:
        # R_n=I_n/I_{n-1}=n/(decay+R_{n+1}), so 0<=R_n<=n/decay.
        lower = 0
        upper = -(-(depth+1)*denominator*scale//numerator)
        for n in range(depth, 0, -1):
            scaled_top = n*squared_scale
            lower, upper = (scaled_top//(scaled_decay+denominator*upper),
                            -(-scaled_top//(scaled_decay+denominator*lower)))
        integral_lo = F(denominator*scale, scaled_decay+denominator*upper)
        integral_hi = F(denominator*scale, scaled_decay+denominator*lower)
        if integral_hi-integral_lo <= F(1, PRECISION):
            return round_out(integral_lo, integral_hi)
        depth *= 2


@cache
def gaussian_integral(kappa):
    """Enclose the zeroth Gaussian moment for nonnegative decay."""
    kappa = F(kappa)
    if kappa < 0:
        raise ValueError("expected nonnegative decay")
    if kappa >= 3:
        return positive_gaussian_integral(kappa)
    lo5, hi5 = alternating(atan_terms(5))
    lo239, hi239 = alternating(atan_terms(239))
    lo, hi = (16*lo5-4*hi239)/2, (16*hi5-4*lo239)/2
    norm = I(F(isqrt(lo.numerator*PRECISION**2//lo.denominator), PRECISION),
             F(isqrt(hi.numerator*PRECISION**2//hi.denominator)+1, PRECISION))
    alo, ahi = alternating(area_terms(kappa))
    value = exp_enclosure(F(kappa**2, 2))*(norm-I(alo, ahi))
    return round_out(value.lo, value.hi)


@cache
def affine_integral(power, decay):
    """Exact (A,B) such that I_power=A+B I_0."""
    if power < 2:
        return (0, 1) if power == 0 else (1, -decay)
    left = affine_integral(power-2, decay)
    right = affine_integral(power-1, decay)
    return tuple((power-1)*a-decay*b for a, b in zip(left, right))


@cache
def laguerre_r(n, ell):
    return tuple(c/2**i for i, c in enumerate(probe.laguerre(ell+F(3, 2), n)))


@cache
def weighted_integral(n, n0, ell, power, decay):
    """Integral of the Laguerre product times r^power exp(-r²/2-decay*r)."""
    constant, multiplier = F(0), F(0)
    for j, coefficient in enumerate(laguerre_r(n0, ell)):
        for i, other in enumerate(laguerre_r(n, ell)):
            left, right = affine_integral(power+2*(i+j), decay)
            weight = coefficient*other
            constant += weight*left
            multiplier += weight*right
    value = iv(constant)+multiplier*gaussian_integral(decay)
    return round_out(value.lo, value.hi)


def radial_factor(ell):
    # Normalized Laguerre measure in r, with sqrt(2/pi) removed.
    return F(1, 2**ell*probe.rising(F(3, 2), ell))


@cache
def source(n, n0, ell, profile, kappa):
    """Radial potential matrix element divided by h_n and sqrt(2/pi)."""
    norm = F(probe.rising(ell+F(3, 2), n), factorial(n))
    value = sum((coefficient*kappa**j*weighted_integral(n, n0, ell, 2*ell+1+j, kappa)
                 for j, coefficient in enumerate(PROFILES[profile]) if coefficient*kappa**j), iv(0))
    return value*radial_factor(ell)/norm


def pair_square(n0, ell, profile, kappa):
    coefficients = PROFILES[profile]
    norm = F(probe.rising(ell+F(3, 2), n0), factorial(n0))
    value = sum((left*right*kappa**(i+j)*weighted_integral(n0, n0, ell, 2*ell+i+j, 2*kappa)
                 for i, left in enumerate(coefficients) for j, right in enumerate(coefficients)
                 if left*right*kappa**(i+j)), iv(0))
    return value*radial_factor(ell)*fo._sqrt(iv(2)/probe.PI)/norm


@cache
def radial_polynomial(n0, ell, cutoff, profile, kappa):
    a = ell+F(3, 2)
    lag = probe.laguerre(a, n0)
    h0 = F(probe.rising(a, n0), factorial(n0))
    size = cutoff+ell+n0+1
    coefficients = [iv(0) for _ in range(size)]
    denominators = [probe.rising(F(3, 2), k) for k in range(size)]
    differences = []
    for j in range(len(lag)):
        values = [probe.rising(a+p, j) for p in range(j+1)]
        row = []
        for s in range(j+1):
            row.append(F(values[0], factorial(s)))
            values = [y-x for x, y in zip(values, values[1:])]
        differences.append(row)
    for n in range(n0+1, cutoff+1):
        potential = source(n, n0, ell, profile, kappa)
        hn = F(probe.rising(a, n), factorial(n))
        energy_norm = 2*(n-n0)*h0
        for j, c in enumerate(lag):
            for s, difference in enumerate(differences[j]):
                if s > n:
                    continue
                factor = c*difference*perm(n, s)*hn/energy_norm
                for i in range(ell+j+s+1):
                    k = n-s+i
                    value = potential*((-1)**(n+k)*factor*comb(ell+j+s, i)/denominators[k])
                    coefficients[k] += value
    return coefficients


@cache
def response_square(n0, ell, profile, kappa, steps=16):
    """Bound ||2 R_> v |n0,l>||² by a finite sum and Parseval."""
    a = ell+F(3, 2)
    h0 = F(probe.rising(a, n0), factorial(n0))
    tail = F(1, (steps+1)**2)
    result = pair_square(n0, ell, profile, kappa).hi*tail
    for delta in range(1, steps+1):
        n = n0+delta
        hn = F(probe.rising(a, n), factorial(n))
        radial_element = fo._absolute(source(n, n0, ell, profile, kappa))
        result += (F(1, delta**2)-tail)*(iv(2)/probe.PI).hi*hn/h0*radial_element**2
    return result


@cache
def cross_weights(shell, profile, kappa):
    """Same spectator-axis norm argument as for the bare Coulomb certificate."""
    half = comb(shell+3, 3)
    n = 2*half
    spin = (F(3, 2*(n-1)), F(3*(n-2), 2*n*(n-1)))
    same, opposite = fo.pair_weights(shell)
    radial = {key: response_square(*key, profile, kappa) for key in same.keys() | opposite.keys()}
    adjacent = defaultdict(F), defaultdict(F)
    for equal_sites, measured_class in zip(((0, 1, 2), (0, 1), (0, 2), (1, 2)), (0, 1, 0, 1)):
        count = 2*half*(half-1)*(half-2 if len(equal_sites) == 3 else half)
        conditional, derivative = fo._triple_distribution(shell, equal_sites)
        ordinary, source_mass = defaultdict(F), defaultdict(F)
        for (m, k, ell), weight in conditional.items():
            ordinary[m] += weight
            source_mass[m] += weight*radial[k, ell]
        fo._collect_axis_weights(adjacent[0], ordinary, source_mass, count*spin[measured_class])
        fo._collect_axis_weights(adjacent[1], derivative, source_mass, count*spin[measured_class])

    disjoint = defaultdict(F), defaultdict(F)
    norms = tuple(fo._sqrt(iv(max(radial[key] for key in weights))).hi for weights in (same, opposite))
    for measured_class, (p, q) in enumerate(((half-2, half), (half-1, half-1))):
        source_norm = (comb(p, 2)+comb(q, 2))*norms[0]+p*q*norms[1]
        measured_count = 2*comb(half, 2) if measured_class == 0 else half**2
        multiplier = source_norm*measured_count*spin[measured_class]
        ordinary = fo._pair_axis_distribution(shell, same_spin=(measured_class == 0))
        derivative = {m: m*ordinary.get(m-1, 0)+(m+1)*ordinary.get(m+1, 0)
                      for m in range(2*shell+2)}
        fo._collect_axis_weights(disjoint[0], ordinary, ordinary, multiplier)
        fo._collect_axis_weights(disjoint[1], derivative, ordinary, multiplier)
    return adjacent, disjoint


class CloudResponse(fo.FirstOrder):
    def __init__(self, shell, profile, cutoff, kappa=1):
        self.J, self.profile, self.cutoff, self.kappa = shell, profile, cutoff, kappa
        self.N = n = 2*comb(shell+3, 3)
        weights = fo.pair_weights(shell)
        edge_weights = (F(3, 2*(n-1)), F(-3*(n-2), 2*n*(n-1)))
        counts = 2*comb(n//2, 2), (n//2)**2
        self.radial_scale = fo._sqrt(iv(2)/probe.PI)
        self.mean = sum((probability*count*self.radial_scale*source(n0, n0, ell, profile, kappa)
                         for count, channels in zip(counts, weights)
                         for (n0, ell), probability in channels.items()), iv(0))
        pair_squares = tuple(sum(probability*pair_square(n0, ell, profile, kappa).hi
                                 for (n0, ell), probability in channels.items()) for channels in weights)
        self.sum_pair_square = sum(count*square for count, square in zip(counts, pair_squares))
        source_norm = tuple(fo._sqrt(iv(s)).hi for s in pair_squares)
        coordinate_norm = tuple(fo._sqrt(iv(F(2, 3)*sum(probability*(2*n0+ell+F(3, 2))
                                                        for (n0, ell), probability in channels.items()))).hi
                                for channels in weights)
        self.tail_weight = sum(count*abs(weight)*norm for count, weight, norm
                               in zip(counts, edge_weights, source_norm))
        self.derivative_tail_weight = fo._sqrt(iv(2)).hi*sum(count*abs(weight)*norm*x
            for count, weight, norm, x in zip(counts, edge_weights, source_norm, coordinate_norm))
        weighted_channels = defaultdict(F)
        for count, weight, channels in zip(counts, edge_weights, weights):
            for channel, probability in channels.items():
                weighted_channels[channel] += -2*count*weight*probability
        coefficients = [iv(0) for _ in range(cutoff+2*shell+1)]
        for (n0, ell), weight in weighted_channels.items():
            if weight:
                for i, coefficient in enumerate(radial_polynomial(n0, ell, cutoff, profile, kappa)):
                    coefficients[i] += weight*coefficient
        self.polynomial = tuple(fo._rounded(c*fo.ARGUMENT_SCALE**i) for i, c in enumerate(coefficients))
        shift = tuple((i+1)*c for i, c in enumerate(coefficients[1:]))+(iv(0),)
        self.derivative_polynomial = tuple(fo._rounded((dc-c)*fo.ARGUMENT_SCALE**i)
                                           for i, (dc, c) in enumerate(zip(shift, coefficients)))
        if shell:
            self.adjacent_weights, self.disjoint_weights = cross_weights(shell, profile, kappa)


class CloudGroundState(roots.GroundState):
    def __init__(self, response, exponent):
        self.src = response
        self.j, self.n = j, n = response.J, response.N
        self.lam = lam = F(1, 10**exponent)
        self.ef = ef = F(33 if j == 1 else 117, 2)
        self.B = F(n*n-4, 4*(n-1))
        self.bmax = F(3*(n-2), 2*n*(n-1))
        self.edges = edges = comb(n, 2)
        self.mean = mean = response.mean.hi
        # The occupied spin-block Hartree-exchange operator satisfies 0 <= F <= Umax.
        umax = (iv(12 if j == 1 else 26)/probe.PI.sqrt()).hi
        singles = min(n*umax**2/4, 2*umax*mean-4*response.mean.lo**2/n)
        doubles = response.sum_pair_square-response.mean.lo**2/edges
        self.sigma = sigma = roots.sqrt_up(singles+doubles)
        kap = 1-lam*mean/2
        assert lam*mean < 1 and kap > 0
        self.U = sigma/(2*kap)
        self.ru = self.U*roots.sqrt_up(2*(ef+2))
        self.M = max(mean/2, roots.sqrt_up(n*edges*(ef+2)/8))
        self.dx = self.M*self.U
        self.c2 = iv(0)


def bare_brackets(cutoff):
    path = HERE.parent/"closed_zero"/f"bare{cutoff}.csv"
    with path.open(newline="", encoding="utf8") as stream:
        return {(int(row["J"]), int(row["exponent"])):
                I(F(row["negative_through"]), F(row["positive_at"]))
                for row in csv.DictReader(stream) if row["slope_lower"]}


def readout_bounds(state, left, right):
    """Intersect the direct interval with the endpoint enclosure if monotone."""
    value, _ = state.bounds(left, right)
    slope, _ = state.bounds(left, right, derivative=True)
    if slope.lo > 0:
        return I(max(value.lo, state.bounds(left, left)[0].lo),
                 min(value.hi, state.bounds(right, right)[0].hi))
    return value


def certified_band(left_state, right_state, bare, brackets):
    """One closed, nonzero-width band containing the whole bare root bracket."""
    gap = min(bare.lo-brackets['H'].hi, brackets['E'].lo-bare.hi)
    if gap <= 0:
        return {}
    left, right = bare.lo-gap/4, bare.hi+gap/4
    minus, plus = readout_bounds(left_state, left, right), readout_bounds(right_state, left, right)
    if minus.hi >= 0 or plus.lo <= 0:
        return {}
    return {"z_left": str(left), "z_right": str(right), "E_upper": roots.outward(minus.hi, True),
            "H_lower": roots.outward(plus.lo, False),
            "margin": roots.outward(min(-minus.hi, plus.lo), False)}


def run(cutoff):
    bare = bare_brackets(cutoff)
    roots_path, band_path = [HERE/f"{kind}{cutoff}.csv" for kind in ("roots", "bands")]
    with roots_path.open("w", newline="", encoding="utf8") as samples, band_path.open("w", newline="", encoding="utf8") as bands:
        root_writer = None
        band_writer = csv.DictWriter(bands, fieldnames=("J", "exponent", "z_left", "z_right", "E_upper", "H_lower", "margin"))
        band_writer.writeheader()
        for shell, exponents in WORK_POINTS.items():
            responses = {name: CloudResponse(shell, name, cutoff) for name in PROFILES}
            for exponent in exponents:
                reference = bare[shell, exponent]
                center = (reference.lo+reference.hi)/2
                states = {name: CloudGroundState(response, exponent) for name, response in responses.items()}
                brackets = {}
                for name, state in states.items():
                    row = dict(J=shell, N=state.n, exponent=exponent, cutoff=cutoff, profile=name)
                    row.update(roots.certify(state, center, F(1, 2**ROOT_GRID_BITS[exponent])))
                    if root_writer is None:
                        root_writer = csv.DictWriter(samples, fieldnames=list(row))
                        root_writer.writeheader()
                    root_writer.writerow(row)
                    samples.flush()
                    if row["slope_lower"]:
                        brackets[name] = I(F(row["negative_through"]), F(row["positive_at"]))
                    print(cutoff, shell, exponent, name, *(float(x) for x in (brackets[name].lo, brackets[name].hi))
                          if name in brackets else ("no simple root",), flush=True)
                if {"E", "H"} <= brackets.keys():
                    band = certified_band(states["E"], states["H"], reference, brackets)
                    if band:
                        band_writer.writerow(dict(J=shell, exponent=exponent, **band))
                        bands.flush()


def check_limits():
    for shell in (1, 2):
        for n0, ell in fo.pair_weights(shell)[1]:
            square = fo._pair_inverse_square(n0, ell)
            for name in PROFILES:
                computed = pair_square(n0, ell, name, 0)
                assert computed.lo <= square <= computed.hi
            for n in range(n0, n0+5):
                bare = fo._potential_moment(n, ell+F(3, 2), probe.laguerre(ell+F(3, 2), n0), 0)[0]
                for name in PROFILES:
                    computed = source(n, n0, ell, name, 0)
                    assert computed.lo <= bare <= computed.hi
    for name in PROFILES:
        two_electrons = CloudResponse(0, name, 4)
        assert two_electrons.enclose(F(5)) == (0, 0)
        assert two_electrons.derivative(F(5)) == (0, 0)
    print("Bare limit and two-electron cancellation checked.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoff", type=int, choices=(180, 200), default=200)
    options = parser.parse_args()
    check_limits()
    run(options.cutoff)
