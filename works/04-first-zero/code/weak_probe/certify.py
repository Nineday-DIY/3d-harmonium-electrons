"""Rational interval and oscillator-polynomial helpers."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction, Fraction as F
from functools import lru_cache
import itertools
import math
import sympy as sy

def fraction(value):
    if isinstance(value, sy.Rational):
        return Fraction(int(value.p), int(value.q))
    return Fraction(value)

@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    def __add__(self, other):
        other = interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-interval(other))

    def __mul__(self, other):
        other = interval(other)
        products = [a * b for a, b in itertools.product((self.lo, self.hi), (other.lo, other.hi))]
        return Interval(min(products), max(products))

    __rmul__ = __mul__

    def inverse(self):
        if self.lo <= 0 <= self.hi:
            raise ValueError("cannot invert an interval containing zero")
        return Interval(1 / self.hi, 1 / self.lo)

    def __truediv__(self, other):
        return self * interval(other).inverse()

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("negative square root")
        scale = 10**36
        lower, upper = [math.isqrt(x.numerator * scale**2 // x.denominator) for x in (self.lo, self.hi)]
        return Interval(Fraction(lower, scale), Fraction(upper + 1, scale))

    def encoded(self, digits=24):
        scale = 10**digits
        endpoints = [math.floor(self.lo * scale), math.ceil(self.hi * scale)]
        return [str(Fraction(value, scale)) for value in endpoints]

def interval(value):
    if isinstance(value, Interval):
        return value
    point = fraction(value)
    return Interval(point, point)

def arctan_reciprocal(n):
    partial = sum((Fraction((-1)**k, (2*k + 1)*n**(2*k + 1)) for k in range(32)), Fraction())
    return Interval(partial, partial + Fraction(1, 65*n**65))

PI = 16 * arctan_reciprocal(5) - 4 * arctan_reciprocal(239)

@lru_cache(maxsize=None)
def rising(a, n):
    return math.prod(a + j for j in range(n))

@lru_cache(maxsize=None)
def laguerre(a, n):
    return [F((-1)**p, math.factorial(p) * math.factorial(n - p))
            * rising(a + p, n - p) for p in range(n + 1)]

def exp_minus(x):
    """Rational Taylor bounds for exp(-x), via a positive series then inversion."""
    assert isinstance(x, F)
    term = total = F(1)
    terms = 4*math.ceil(x)+80
    for i in range(1, terms+1):
        term *= x/i
        total += term
    tail = term*x/(terms+1)/(1-x/(terms+2))
    return Interval(1/(total+tail), 1/total)

def angular_step(poly, p, ell):
    """Apply L²−ell(ell+1) on the degree-p leading Hermite symbol."""
    after = defaultdict(F)
    diagonal = p*(p+1)-ell*(ell+1)
    for indices, coefficient in poly.items():
        after[indices] += diagonal*coefficient
        for i, n in enumerate(indices):
            if n >= 2:
                for j in range(3):
                    new = list(indices)
                    new[i] -= 2
                    new[j] += 2
                    after[tuple(new)] -= n*(n-1)*coefficient
    return {key: value for key, value in after.items() if value}
