"""Exact rational brackets for the limiting triplet-majority radius."""
from fractions import Fraction
from math import comb, factorial


def difference_interval(u, order=30):
    partial = sum((comb(2*k, k)-3*2**k)*u**k/((k+1)*factorial(k)**2)
                  for k in range(order+1))
    k = order+1
    first = 4*(4*u)**k/((k+1)*factorial(k)**2)
    ratio = 4*u/((k+1)*(k+2))
    error = first/(1-ratio)
    return partial-error, partial+error


if __name__ == "__main__":
    for s in ("5.94061780", "5.94061782"):
        lo, hi = difference_interval(Fraction(s))
        print(s, float(lo), float(hi))
        assert (hi < 0 if s.endswith("80") else lo > 0)
