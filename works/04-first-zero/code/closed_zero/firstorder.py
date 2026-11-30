"""Outward first-order response of a filled three-dimensional oscillator shell."""

from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product
from math import ceil, comb, factorial, floor, isqrt, perm, prod
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cusp_window"))
from positive_band import probe


I = probe.Interval
iv = probe.interval
SCALE = 10**110
ARGUMENT_SCALE = 128


def _sqrt(value):
    lower, upper = (isqrt(x.numerator*SCALE**2 // x.denominator)
                    for x in (value.lo, value.hi))
    return I(F(lower, SCALE), F(upper+1, SCALE))


def _rounded(value):
    return floor(value.lo*SCALE), ceil(value.hi*SCALE)


@cache
def _exp_minus(x):
    lower, upper = _rounded(probe.exp_minus(x))
    return I(F(lower, SCALE), F(upper, SCALE))


def _exp_interval(left, right):
    return I(_exp_minus(right).lo, _exp_minus(left).hi)


def _small_horner(coefficients, left, right):
    value = iv(0)
    argument = I(left, right)
    for coefficient in reversed(coefficients):
        value = value*argument + coefficient
    return value


def _scaled_horner(coefficients, left, right):
    """Integer Horner on scaled monomials using outward arithmetic."""
    left, right = left/ARGUMENT_SCALE, right/ARGUMENT_SCALE
    lo = hi = 0
    for lower, upper in reversed(coefficients):
        lo = floor(lo*(left if lo >= 0 else right)) + lower
        hi = ceil(hi*(right if hi >= 0 else left)) + upper
    return I(F(lo, SCALE), F(hi, SCALE))


def _absolute(value):
    return max(-value.lo, value.hi)


@cache
def _one_axis_pair(a, b):
    # Coefficient of R^(a+b-k)u^k in (R+u)^a(R-u)^b.
    return tuple(sum((-1)**(k-i)*comb(a, i)*comb(b, k-i)
                     for i in range(max(0, k-b), min(a, k)+1))
                 for k in range(a+b+1))


@cache
def _angular_column(levels, ell):
    degree = sum(levels)
    projection = {levels: F(1)}
    divisor = 1
    for other in range(degree % 2, degree+1, 2):
        if other != ell:
            projection = probe.angular_step(projection, degree, other)
            divisor *= ell*(ell+1)-other*(other+1)
    return {key: value/divisor for key, value in projection.items()}


@cache
def _spatial_orbitals(shell):
    return tuple((a, b, c) for a in range(shell+1) for b in range(shell-a+1)
                 for c in range(shell-a-b+1))


@cache
def _ordered_pair_weights(a, b):
    """Squared pair projections at fixed radial and angular quantum numbers."""
    total = tuple(i+j for i, j in zip(a, b))
    norm = 2**sum(total)*prod(factorial(i) for i in (*a, *b))
    result = defaultdict(F)
    for levels in product(*(range(n+1) for n in total)):
        coefficient = prod(_one_axis_pair(i, j)[k] for i, j, k in zip(a, b, levels))
        if not coefficient:
            continue
        # Distinct relative monomials have distinct spectator powers for
        # this orbital product. The angular projection acts diagonally in
        # those spectator powers.
        degree = sum(levels)
        probability = F(coefficient**2*prod(factorial(k)*factorial(n-k)
                                            for k, n in zip(levels, total)), norm)
        for ell in range(degree % 2, degree+1, 2):
            result[(degree-ell)//2, ell] += probability*_angular_column(levels, ell).get(levels, 0)
    assert sum(result.values()) == 1 and all(v >= 0 for v in result.values())
    return result


@cache
def pair_weights(shell):
    """Normalized relative radial weights for same, opposite spin edge classes."""
    spatial = _spatial_orbitals(shell)
    same, opposite = defaultdict(F), defaultdict(F)
    for a, b in product(spatial, repeat=2):
        for channel, weight in _ordered_pair_weights(a, b).items():
            if weight:
                opposite[channel] += weight/len(spatial)**2
    if shell:
        for a, b in combinations(spatial, 2):
            for channel, weight in _ordered_pair_weights(a, b).items():
                if channel[1] % 2 and weight:
                    same[channel] += 2*weight/comb(len(spatial), 2)
        assert sum(same.values()) == 1
    assert sum(opposite.values()) == 1
    return same, opposite


@cache
def _one_axis_triple(occupations):
    """Jacobi substitution at one axis, using scaled Bargmann variables."""
    polynomial = {(0, 0, 0): 1}
    for power, factors in zip(occupations, ((1, 1, 1), (-1, 1, 1), (0, -2, 1))):
        for _ in range(power):
            after = defaultdict(int)
            for levels, coefficient in polynomial.items():
                for axis, factor in enumerate(factors):
                    if factor:
                        target = list(levels)
                        target[axis] += 1
                        after[tuple(target)] += coefficient*factor
            polynomial = {key: value for key, value in after.items() if value}
    return tuple(polynomial.items())


@cache
def _ordered_triple(orbitals):
    axes = [_one_axis_triple(levels) for levels in zip(*orbitals)]
    polynomial = []
    for coordinates in product(*axes):
        levels, coefficients = zip(*coordinates)
        polynomial.append((sum(zip(*levels), ()), prod(coefficients)))
    return tuple(polynomial)


@cache
def _factorial_product(levels):
    return prod(factorial(n) for n in levels)


@cache
def _triple_norm(levels):
    return F(_factorial_product(levels), 2**sum(levels[:3])*6**sum(levels[3:6])*3**sum(levels[6:]))


def _triple_measurement(polynomial):
    # √2 r_f,z = U_z + 3 W_z + (∂_Uz + ∂_Wz)/2.
    measured = defaultdict(int)
    for levels, coef in polynomial.items():
        for axis, raising in ((2, 1), (5, 3)):
            target = list(levels)
            target[axis] += 1
            measured[tuple(target)] += 2*raising*coef
            if levels[axis]:
                target[axis] -= 2
                measured[tuple(target)] += levels[axis]*coef
    return measured  # Remaining normalization is 1/(2√2).


def _triple_radial_weights(polynomial):
    """Resolve the source pair and its orthogonal spectator-axis occupation."""
    blocks = defaultdict(dict)
    for levels, coefficient in polynomial.items():
        if coefficient:
            blocks[levels[3:]][levels[:3]] = coefficient
    weights = defaultdict(F)
    for spectator, symbols in blocks.items():
        degree = sum(next(iter(symbols)))
        w = F(_factorial_product(spectator), 2**degree*6**sum(spectator[:3])*3**sum(spectator[3:]))
        for ell in range(degree % 2, degree+1, 2):
            mass = sum(c*d*symbols.get(key, 0)*_factorial_product(key)
                       for levels, c in symbols.items()
                       for key, d in _angular_column(levels, ell).items())
            if mass:
                weights[spectator[2], (degree-ell)//2, ell] += w*mass
    return weights


@cache
def _triple_distribution(shell, same_sites):
    """Adjacent-edge spin-resolved three-particle RDM in Jacobi coordinates."""
    # Equal-spin orbitals are chosen without replacement. A mixed pattern
    # specifies the equal pair, or all three labels for the pure pattern.
    spatial = _spatial_orbitals(shell)
    others = tuple(i for i in range(3) if i not in same_sites)
    if len(spatial) < len(same_sites):
        return {}, {}
    permutations_with_sign = [(p, (-1)**sum(a > b for a, b in combinations(p, 2)))
                              for p in permutations(range(len(same_sites)))]
    mixture_size = comb(len(spatial), len(same_sites))*len(spatial)**len(others)
    conditional = defaultdict(F)
    measured = defaultdict(F)
    for selected in combinations(spatial, len(same_sites)):
        for rest in product(spatial, repeat=len(others)):
            ordered = [None]*3
            for site, orbital in zip(others, rest):
                ordered[site] = orbital
            polynomial = defaultdict(int)
            for permutation, sign in permutations_with_sign:
                for site, position in zip(same_sites, permutation):
                    ordered[site] = selected[position]
                for levels, coefficient in _ordered_triple(tuple(ordered)):
                    polynomial[levels] += sign*coefficient
            normalization = (factorial(len(same_sites))*mixture_size
                             *prod(_factorial_product(a) for a in ordered))
            for key, weight in _triple_radial_weights(polynomial).items():
                conditional[key] += weight/normalization
            for levels, c in _triple_measurement(polynomial).items():
                if c:
                    measured[levels[5]] += c*c*_triple_norm(levels)/(8*normalization)
    assert sum(conditional.values()) == 1 and all(x >= 0 for x in conditional.values())
    return conditional, measured


@cache
def _pair_axis_distribution(shell, same_spin):
    """One-axis relative oscillator occupation for disjoint measured edges."""
    spatial = _spatial_orbitals(shell)
    if same_spin:
        mixture = combinations(spatial, 2)
        count = comb(len(spatial), 2)
    else:
        mixture = product(spatial, repeat=2)
        count = len(spatial)**2
    result = defaultdict(F)
    for a, b in mixture:
        total = tuple(i+j for i, j in zip(a, b))
        norm = count*2**sum(total)*_factorial_product((*a, *b))
        for levels in product(*(range(n+1) for n in total)):
            if same_spin and sum(levels) % 2 != 1:
                continue
            coefficient = prod(_one_axis_pair(i, j)[k] for i, j, k in zip(a, b, levels))
            if coefficient:
                probability = F(coefficient**2*prod(factorial(k)*factorial(n-k)
                                                    for k, n in zip(levels, total)), norm)
                result[levels[2]] += (2 if same_spin else 1)*probability
    assert sum(result.values()) == 1
    return result


def _pair_inverse_square(n0, ell):
    # x=r²/2 and E(1/r²) = [Gamma(a-1)/Gamma(a)]/(2 h_n).
    a = ell + F(3, 2)
    lag = probe.laguerre(a, n0)
    h0 = F(probe.rising(a, n0), factorial(n0))
    return sum(u*v*probe.rising(a-1, j+k) for j, u in enumerate(lag)
               for k, v in enumerate(lag))/(2*(a-1)*h0)


def _potential_moment(n, a, input_laguerre, lower_square):
    """Return A, B in <L_n,v L_n0>/(h_n sqrt(2/pi)) = A-sqrt(y0²) B."""
    above = below = F(0)
    ell = int(a-F(3, 2))
    for j, coefficient in enumerate(input_laguerre):
        for i in range(min(n, j)+1):
            weight = coefficient*(-1)**i*comb(j, i)*perm(n, i)*probe.rising(a+n, j-i)
            for k in range(ell+j+1):
                power = n-i+k
                term = weight*(-1)**k*comb(ell+j, k)/(2*power+1)
                above += term
                if lower_square:
                    below += term*lower_square**power
    return above, below


@cache
def _radial_polynomials(n0, ell, cutoff, lower_square):
    """Finite radial response stripped of exp(-z) sqrt(2/pi) and edge weight."""
    a = ell + F(3, 2)
    lag = probe.laguerre(a, n0)
    h0 = F(probe.rising(a, n0), factorial(n0))
    upper = [F(0)]*(cutoff+ell+n0+1)
    lower = upper.copy()
    denom = [probe.rising(F(3, 2), k) for k in range(len(upper))]
    differences = []
    for j in range(len(lag)):
        values = [probe.rising(a+p, j) for p in range(j+1)]
        row = []
        for s in range(j+1):
            row.append(F(values[0], factorial(s)))
            values = [y-x for x, y in zip(values, values[1:])]
        differences.append(row)
    for n in range(n0+1, cutoff+1):
        va, vb = _potential_moment(n, a, lag, lower_square)
        hn = F(probe.rising(a, n), factorial(n))
        energy_norm = 2*(n-n0)*h0
        for j, c in enumerate(lag):
            for s, difference in enumerate(differences[j]):
                if s > n:
                    continue
                factor = c*difference*perm(n, s)*hn/energy_norm
                for i in range(ell+j+s+1):
                    k = n-s+i
                    co = (-1)**(n+k)*factor*comb(ell+j+s, i)/denom[k]
                    upper[k] += va*co
                    if lower_square:
                        lower[k] += vb*co
    return upper, lower


@cache
def _associated_laguerre(degree, shift):
    return tuple(F((-1)**k*comb(degree+shift, degree-k), factorial(k))
                 for k in range(degree+1))


@cache
def _pair_resolvent_square(n0, ell, lower_square, steps=16):
    """Upper bound for the squared norm of 2 R_> v on one radial mode."""
    a = ell+F(3, 2)
    lag = probe.laguerre(a, n0)
    h0 = F(probe.rising(a, n0), factorial(n0))
    y0 = _sqrt(iv(lower_square)) if lower_square else iv(0)
    inverse_tail_square = F(1, (steps+1)**2)
    result = _pair_inverse_square(n0, ell)*inverse_tail_square
    prefactor = (iv(2)/probe.PI).hi
    for delta in range(1, steps+1):
        n = n0+delta
        hn = F(probe.rising(a, n), factorial(n))
        aa, bb = _potential_moment(n, a, lag, lower_square)
        basis_element = _absolute(iv(aa)-y0*bb)
        result += (F(1, delta**2)-inverse_tail_square)*prefactor*hn/h0*basis_element**2
    return result


def _collect_axis_weights(result, measured, source, multiplier):
    for m, probability in measured.items():
        for n, mass in source.items():
            if probability and mass:
                lower, upper = sorted((m, n))
                term = probability*mass*F(factorial(lower), factorial(upper))
                result[lower, upper] += multiplier*_sqrt(iv(term)).hi


@cache
def _cross_weyl_weights(shell, lower_square):
    """Collect matrix-entry weights for ordered adjacent and disjoint edges."""
    half = comb(shell+3, 3)
    n = 2*half
    spin_multipliers = (F(3, 2*(n-1)), F(3*(n-2), 2*n*(n-1)))
    same, opposite = pair_weights(shell)
    radial = {key: _pair_resolvent_square(*key, lower_square) for key in same.keys() | opposite.keys()}
    adjacent = defaultdict(F), defaultdict(F)
    cases = ((0, 1, 2), (0, 1), (0, 2), (1, 2))
    for equal_sites, measured_class in zip(cases, (0, 1, 0, 1)):
        count = 2*half*(half-1)*(half-2 if len(equal_sites) == 3 else half)
        conditional, derivative = _triple_distribution(shell, equal_sites)
        ordinary, source = defaultdict(F), defaultdict(F)
        for (m, k, ell), weight in conditional.items():
            ordinary[m] += weight
            source[m] += weight*radial[k, ell]
        multiplier = count*spin_multipliers[measured_class]
        _collect_axis_weights(adjacent[0], ordinary, source, multiplier)
        _collect_axis_weights(adjacent[1], derivative, source, multiplier)

    disjoint = defaultdict(F), defaultdict(F)
    source_norms = tuple(_sqrt(iv(max(radial[key] for key in weights))).hi for weights in (same, opposite))
    for measured_class, remaining in enumerate(((half-2, half), (half-1, half-1))):
        p, q = remaining
        source_count = comb(p, 2)+comb(q, 2), p*q
        source_norm = sum(c*bound for c, bound in zip(source_count, source_norms))
        measured_count = 2*comb(half, 2) if measured_class == 0 else half**2
        multiplier = source_norm*measured_count*spin_multipliers[measured_class]
        ordinary = _pair_axis_distribution(shell, same_spin=(measured_class == 0))
        derivative = {m: m*ordinary.get(m-1, 0)+(m+1)*ordinary.get(m+1, 0)
                      for m in range(2*shell+2)}
        _collect_axis_weights(disjoint[0], ordinary, ordinary, multiplier)
        _collect_axis_weights(disjoint[1], derivative, ordinary, multiplier)
    return adjacent, disjoint


def _weighted_weyl(left, right, weights):
    """Weighted absolute-entry bound for the compressed Weyl displacement."""
    absolute_amplitude = _sqrt(iv(right)).hi
    total = F(0)
    for (m, n), weight in weights.items():
        shift = n-m
        lag = _absolute(_small_horner(_associated_laguerre(m, shift), left, right))
        power = right**(shift//2)*(absolute_amplitude if shift % 2 else 1)
        total += weight*power*lag
    return total*_exp_minus(left/2).hi


def _weyl_tail(left, right, first, max_level):
    # |⟨n|W|m⟩|² ≤ e^-t t^(n-m)(t+n)^(2m)/(n!m!), t=q².
    if first <= max_level+right:
        return F(1)
    bound = F(0)
    for m in range(max_level+1):
        ratio = right/(first+1)*(1+1/(left+first))**(2*m)
        if ratio >= 1:
            return F(1)
        initial = (_exp_minus(right).hi*right**(first-m)*(right+first)**(2*m)
                   / (factorial(first)*factorial(m)))
        bound = max(bound, initial/(1-ratio))
    return min(F(1), _sqrt(iv(bound)).hi)


class FirstOrder:
    """Validated s_J(z) for V_mu=sum erfc(mu*r_ij)/r_ij, with z=q²/2."""

    def __init__(self, J, mu=0, cutoff=200):
        if J not in (0, 1, 2) or cutoff <= J or F(mu) < 0:
            raise ValueError("expected J in {0,1,2}, mu >= 0, cutoff > J")
        self.J, self.mu, self.cutoff = J, F(mu), cutoff
        self.N = N = 2*comb(J+3, 3)
        self.same_weights, self.opposite_weights = pair_weights(J)
        self.edge_weights = (F(3, 2*(N-1)), F(-3*(N-2), 2*N*(N-1)))
        self.edge_counts = (2*comb(N//2, 2), (N//2)**2)
        self.pair_source_bounds = tuple(_sqrt(iv(sum(w*_pair_inverse_square(*key)
                                                     for key, w in weights.items()))).hi
                                        for weights in (self.same_weights, self.opposite_weights))
        coordinate_bounds = tuple(_sqrt(iv(F(2, 3)*sum(w*(2*n+ell+F(3, 2))
                                                        for (n, ell), w in weights.items()))).hi
                                  for weights in (self.same_weights, self.opposite_weights))
        weighted_channels = defaultdict(F)
        for counts, edge_weight, weights in zip(self.edge_counts, self.edge_weights,
                                               (self.same_weights, self.opposite_weights)):
            for channel, probability in weights.items():
                weighted_channels[channel] += -2*counts*edge_weight*probability
        lower_square = 2*self.mu**2/(1+2*self.mu**2)
        if J:
            self.adjacent_weights, self.disjoint_weights = _cross_weyl_weights(J, lower_square)
        y0 = _sqrt(iv(lower_square)) if lower_square else iv(0)
        upper = [F(0)]*(cutoff+2*J+1)
        lower = upper.copy()
        for (n0, ell), weight in weighted_channels.items():
            if weight:
                coeff_a, coeff_b = _radial_polynomials(n0, ell, cutoff, lower_square)
                for k, (a, b) in enumerate(zip(coeff_a, coeff_b)):
                    upper[k] += weight*a
                    lower[k] += weight*b
        components = tuple(iv(a)-y0*b for a, b in zip(upper, lower))
        self.polynomial = tuple(_rounded(c*ARGUMENT_SCALE**k) for k, c in enumerate(components))
        shift = tuple((k+1)*c for k, c in enumerate(components[1:])) + (iv(0),)
        self.derivative_polynomial = tuple(_rounded((dc-c)*ARGUMENT_SCALE**k)
                                           for k, (dc, c) in enumerate(zip(shift, components)))
        self.radial_scale = _sqrt(iv(2)/probe.PI)
        self.tail_weight = sum(counts*abs(weight)*norm for counts, weight, norm in
                               zip(self.edge_counts, self.edge_weights, self.pair_source_bounds))
        self.derivative_tail_weight = _sqrt(iv(2)).hi*sum(
            c*abs(w)*source*x for c, w, source, x in zip(self.edge_counts, self.edge_weights,
                                                        self.pair_source_bounds, coordinate_bounds))

    def parts(self, z_lo, z_hi=None):
        """Return finite same-edge interval, same-edge tail, and cross-edge bound."""
        left = F(z_lo)
        right = F(z_hi) if z_hi is not None else left
        if not 0 <= left <= right:
            raise ValueError("expected 0 <= z_lo <= z_hi")
        if self.J == 0 or right == 0:
            return iv(0), F(0), F(0)
        same = _scaled_horner(self.polynomial, left, right)
        same *= _exp_interval(left, right)*self.radial_scale
        # The source operator preserves the spectator axis. The adjacent
        # measured edge displaces that axis by squared amplitude 3q²/4.
        cross = (_weighted_weyl(3*left/2, 3*right/2, self.adjacent_weights[0])
                 + _weighted_weyl(2*left, 2*right, self.disjoint_weights[0]))
        # Each omitted radial excitation adds at least 2(cutoff+1-J) quanta.
        first = 2*(self.cutoff+1-self.J)
        tail = self.tail_weight*_weyl_tail(2*left, 2*right, first, 2*self.J)
        return same, tail, cross

    def enclose(self, z_lo, z_hi=None):
        """Return rational (lower, upper) for all z in the supplied closed cell."""
        same, tail, cross = self.parts(z_lo, z_hi)
        return same.lo-tail-cross, same.hi+tail+cross

    def derivative_parts(self, z_lo, z_hi=None):
        """Return the same decomposition for ∂_z s on a positive cell."""
        left = F(z_lo)
        right = F(z_hi) if z_hi is not None else left
        if not 0 < left <= right:
            raise ValueError("expected 0 < z_lo <= z_hi")
        if self.J == 0:
            return iv(0), F(0), F(0)
        same = _scaled_horner(self.derivative_polynomial, left, right)
        same *= _exp_interval(left, right)*self.radial_scale
        # Differentiate the axial displacement on the free endpoint. The
        # inserted coordinate raises or lowers one oscillator quantum.
        inv_q = 1/max(_sqrt(iv(2*left)).lo, min(1, 2*left))
        cross = inv_q*(_weighted_weyl(3*left/2, 3*right/2, self.adjacent_weights[1])
                       + _weighted_weyl(2*left, 2*right, self.disjoint_weights[1]))
        # On each of the two free-energy components of r_z φ, different
        # axis occupations have orthogonal spectators. Their two norms
        # sum to at most sqrt(2) times the full coordinate norm.
        first = 2*(self.cutoff+1-self.J)-1
        tail = (inv_q*self.derivative_tail_weight
                * _weyl_tail(2*left, 2*right, first, 2*self.J+1))
        return same, tail, cross

    def derivative(self, z_lo, z_hi=None):
        """Return rational bounds on ∂_z s in the supplied positive cell."""
        same, tail, cross = self.derivative_parts(z_lo, z_hi)
        return same.lo-tail-cross, same.hi+tail+cross
