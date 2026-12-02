"""Outward two-body s-wave scattering length from positive step comparators."""

import argparse
import json
import math
from pathlib import Path

from mpmath import iv
from scipy.integrate import solve_ivp
from scipy.special import erfc

from certify import round_lower, round_upper
from radial import Screen, erfc_interval, finite_difference


def inverse_slope(mpf_potential, dx, w):
    k = iv.sqrt(mpf_potential)
    exponential = iv.exp(-2*k*dx)
    tanh = (1-exponential)/(1+exponential)
    return (w+tanh/k)/(1+w*k*tanh)


def scattering_length(profile, log_b, cells_per_unit=100):
    """Physical a_s/R with zero-energy radial potential b f(z)/z."""
    b = iv.exp(log_b)
    tail_cut = log_b+24 if profile == "yukawa" else math.ceil(math.sqrt(log_b+40))
    kernel = (lambda z: iv.exp(-z)) if profile == "yukawa" else erfc_interval
    dx = iv.mpf(1)/cells_per_unit
    count = tail_cut*cells_per_unit
    low_w = iv.mpf(0)  # Extra wall at dx serves as the upper potential.
    high_w = iv.mpf(0)
    for i in range(1, count+1):
        z = i*dx
        potential = b*kernel(z)/z
        high_w = inverse_slope(potential.a, dx, high_w).b
        if i < count:
            low_w = inverse_slope(potential.b, dx, low_w).a
    excess = (b*(tail_cut+1)*iv.exp(-tail_cut) if profile == "yukawa" else
              b*iv.exp(-tail_cut**2)/(2*iv.pi*tail_cut))
    return [round_lower(tail_cut-high_w), round_upper(tail_cut-low_w+excess)]


def scattering_check(profile, log_b):
    b = math.exp(log_b)
    kernel = (lambda z: math.exp(-z)) if profile == "yukawa" else erfc
    start, end = 1e-8, log_b+32
    solved = solve_ivp(lambda z, w: 1-b*kernel(z)*w*w/z, (start, end), [start],
                       method="Radau", rtol=2e-10, atol=1e-12)
    assert solved.success
    return float(end-solved.y[0, -1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-b", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for profile in ("yukawa", "erfc"):
        for log_b in args.log_b:
            screen = Screen(profile, log_b, 1.)
            a_r = scattering_length(profile, log_b)
            check = scattering_check(profile, log_b)
            assert a_r[0] < check < a_r[1]
            span = screen.range_interval*iv.mpf(a_r)
            a_ell0 = [round_lower(span), round_upper(span)]
            # Endpoints of the scattering-length interval are used without fitting.
            prediction = [
                [finite_difference(d, angular, 400) for d in a_ell0]
                for angular in (0, 1)
            ]
            rows.append(dict(profile=profile, log_b=log_b, a_r=a_r,
                             radau_check=check, a_ell0=a_ell0, hard_prediction_fd=prediction))
    args.output.write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
