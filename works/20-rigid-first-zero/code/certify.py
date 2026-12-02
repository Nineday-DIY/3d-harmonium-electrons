"""Continuous sign and root certificates for the square-antiprism sinc sums."""

from fractions import Fraction
from math import factorial

from geometry import (
    POINTS, enclose_station, high_precision_station, hull, interval_output,
    ratio_slope_over_s, shell_data, shell_distances,
)
from mpmath import iv, mp


P = "0.707"
NEAR = Fraction("0.4")
ROOT_FLOOR = "0.0000000001"


def exact(value, ctx=iv):
    if isinstance(value, Fraction):
        return ctx.mpf(value.numerator) / value.denominator
    return ctx.mpf(value)


def weights(p, ctx=iv):
    return [ctx.mpf(3)/14 * v for v in (3*p-2, p, 2-p, -3*p)]


def critical_probability(t, ctx=iv):
    return 4*ctx.sqrt(2) / (4*ctx.sqrt(2) + 6 - 8*t)


def moment(d, c, exponent):
    return sum(ci * di**exponent for ci, di in zip(c, d))


def absolute_moment(d, c, exponent):
    return sum(abs(ci) * di**exponent for ci, di in zip(c, d))


def sinc_jet(q, d, c, derivative=0, ctx=iv):
    values = []
    for di in d:
        z = q * di
        v = ctx.sin(z) / z
        if derivative:
            dv = (ctx.cos(z) - v) / z
            v = dv if derivative == 1 else -v - 2 * dv / z
        values.append(di**derivative * v)
    return sum(ci * jet for ci, jet in zip(c, values))


def divided_series(t, d, c, derivative=0):
    """Evaluate (d/dt)^derivative [D(sqrt(t))/t] including its remainder."""
    cutoff = 12
    value = iv.mpf(0)
    for m in range(1 + derivative, cutoff + 1):
        n = m - 1 - derivative
        coefficient = iv.mpf(factorial(m - 1)) / (factorial(n)*factorial(2*m + 1))
        value += (-1)**m * coefficient * moment(d, c, 2*m) * t**n

    m = cutoff + 1
    n = m - 1 - derivative
    bound = (iv.mpf(factorial(m - 1)) / (factorial(n)*factorial(2*m + 1))
             * absolute_moment(d, c, 2*m) * t.b**n)
    ratio = (max(di.b for di in d)**2 * t.b * m
             / ((m - derivative)*(2*m + 3)*(2*m + 2)))
    assert ratio.b < 1
    bound = (bound/(1-ratio)).b
    return value + iv.mpf([-bound, bound])


def small_values(t, d, c):
    f = divided_series(t, d, c)
    df = divided_series(t, d, c, 1)
    ddf = divided_series(t, d, c, 2)
    return f, df, f + t*df, 2*df + t*ddf


def positive(value, sign):
    return (sign * value).a > 0


def decimal_bracket(value, step=ROOT_FLOOR):
    step = Fraction(step)
    scaled = value / exact(step, mp)
    center = int(mp.floor(scaled))
    return (center - 1)*step, (center + 2)*step


def q_box(bounds):
    return hull(*(exact(q) for q in bounds))


def exact_digits(bounds, digits):
    scale = 10**digits
    scaled = [q*scale for q in bounds]
    assert all(q.denominator == 1 and q >= 0 for q in scaled)
    return [f"{int(q)//scale}.{int(q)%scale:0{digits}d}" for q in scaled]


def q_bracket(guess, d, c, derivative):
    number = mp.findroot(lambda q: sinc_jet(q, d, c, derivative, mp),
                         (mp.mpf(guess)-mp.mpf("0.005"), mp.mpf(guess)+mp.mpf("0.005")))
    return decimal_bracket(number)


def sign_cover(bounds, d, c, derivative, sign, quadratic=0):
    """Certify the sign of D or D' (optionally subtracting a quadratic)."""
    m2 = absolute_moment(d, c, derivative + 2) / (derivative + 3)
    if not derivative:
        m2 += 2*abs(quadratic)
    accepted = []

    def certify(a, b):
        q = exact((a + b)/2)
        radius = exact((b - a)/2)
        value = sinc_jet(q, d, c, derivative)
        slope = sinc_jet(q, d, c, derivative + 1)
        if not derivative:
            value -= quadratic * q*q
            slope -= 2*quadratic*q
        lower = (sign*value - abs(slope)*radius - m2*radius**2/2).a
        if lower > 0:
            accepted.append(lower)
        elif b - a < Fraction("0.000000000001"):
            raise ValueError(f"sign cannot be certified at {float(a):.13g}")
        else:
            mid = (a + b) / 2
            certify(a, mid)
            certify(mid, b)

    certify(*bounds)
    return {"interval": interval_output(q_box(bounds), 12),
            "expected_sign": sign, "cells": len(accepted),
            "absolute_lower_bound": interval_output(min(accepted), 18)[0]}


def turn_or_root(d, c, bounds, derivative, left_sign, is_near=False):
    box = q_box(bounds)
    if is_near:
        jet = lambda q: small_values(q**2, d, c)[2*derivative]
        slope = small_values(box**2, d, c)[1+2*derivative]
    else:
        jet = lambda q: sinc_jet(q, d, c, derivative)
        slope = sinc_jet(box, d, c, derivative + 1)
    assert positive(jet(exact(bounds[0])), left_sign)
    assert positive(jet(exact(bounds[1])), -left_sign)
    assert positive(slope, -left_sign)
    return box


def crossing():
    p = exact(P, mp)
    target = (4*mp.sqrt(2) + 6 - 4*mp.sqrt(2)/p)/8
    x, s_c = mp.findroot(lambda x, s: tuple(shell_data(x, target*x, s, mp)[0]),
                         (mp.mpf("1.18"), mp.mpf("0.34")))
    s_ab = decimal_bracket(s_c, "0.000000000001")
    ss = [mp.nstr(exact(s, mp), 60) for s in s_ab]
    endpoints = [enclose_station(s, s, high_precision_station(exact(u, mp)), "1e-28")[0]
                 for s, u in zip(ss, s_ab)]
    pc_left, pc_right = [critical_probability(y/x) for x, y in endpoints]
    assert pc_left.a > exact(P).b and pc_right.b < exact(P).a
    s_box = q_box(s_ab)
    crossed, _ = enclose_station(*ss, [x, target*x], "3e-12")
    d = shell_distances(*crossed, iv)
    c = weights(exact(P))
    m4 = moment(d, c, 4)
    tprime = s_box * ratio_slope_over_s(crossed, s_box)
    pc_prime = 2 * critical_probability(crossed[1]/crossed[0])**2 * tprime / iv.sqrt(2)
    m2_prime = iv.mpf(12)/7 * exact(P) * crossed[0] * tprime
    assert m4.a > 0 and m2_prime.b < 0
    long_bracket = q_bracket(
        2.86, shell_distances(x, target*x), weights(p, mp), 0
    )
    long_box = turn_or_root(d, c, long_bracket, 0, 1)
    d_rms = iv.sqrt(iv.mpf(16)/7 * sum(crossed))
    return {
        "s_c": exact_digits(s_ab, 12),
        "p_c_at_s_c_left": interval_output(pc_left),
        "p_c_at_s_c_right": interval_output(pc_right),
        "p_c_prime": interval_output(pc_prime, 14),
        "M2_prime": interval_output(m2_prime, 14),
        "M4": interval_output(m4, 14),
        "Q_four_coefficient": interval_output(m4 / 120, 14),
        "Q_short_over_sqrt_s_c_minus_s_limit": interval_output(iv.sqrt(-20*m2_prime/m4), 14),
        "Q_first_at_s_c": interval_output(long_box, 12),
        "Q_first_times_d_rms_at_s_c": interval_output(long_box*d_rms, 12),
    }


def uniform_threshold(left_box, right_box):
    ratio = hull(right_box[1]/right_box[0], left_box[1]/left_box[0])
    d = shell_distances(iv.mpf(1), ratio, iv)
    p = hull(exact("0.706"), exact("0.708"))
    c = weights(p)
    df = divided_series(hull(iv.mpf(0), exact(NEAR**2)), d, c, 1)
    assert df.a > 0
    # In the near value, use the exact linear-in-p minimum for each fixed shape.
    near_value = divided_series(exact(NEAR**2), d, weights(exact("0.706")))
    near_delta = divided_series(
        exact(NEAR**2), d, [a-b for a, b in zip(weights(iv.mpf(1)), weights(iv.mpf(0)))]
    )
    assert near_value.a > 0 and near_delta.a > 0
    long_bounds = (Fraction("3.04"), Fraction("3.09"))
    certificates = []
    lo, hi = map(Fraction, interval_output(ratio))
    ratio_partitions = 16
    shapes = [
        shell_distances(iv.mpf(1), q_box((
            lo + (hi-lo)*i/ratio_partitions,
            lo + (hi-lo)*(i+1)/ratio_partitions,
        )), iv)
        for i in range(ratio_partitions)
    ]
    # D and D' are affine in p, so sign checks at its extrema control this whole p interval.
    for boundary in ("0.706", "0.708"):
        c_boundary = weights(exact(boundary))
        positive_covers = [sign_cover((NEAR, long_bounds[0]), radii, c_boundary, 0, 1)
                           for radii in shapes]
        slope_covers = [sign_cover(long_bounds, radii, c_boundary, 1, -1) for radii in shapes]
        certificates.append({
            "p_boundary": boundary,
            "positive_cells_up_to_long_bracket": sum(row["cells"] for row in positive_covers),
            "positive_margin_up_to_long_bracket": min(row["absolute_lower_bound"]
                                                     for row in positive_covers),
            "negative_at_right_endpoint": interval_output(sinc_jet(exact(long_bounds[1]), d, c_boundary)),
            "negative_slope_cells_in_long_bracket": sum(row["cells"] for row in slope_covers),
            "negative_slope_margin_in_long_bracket": min(row["absolute_lower_bound"]
                                                        for row in slope_covers),
        })
        assert sinc_jet(exact(long_bounds[1]), d, c_boundary).b < 0
    return {
        "p_interval": ["0.706", "0.708"],
        "H_squared_over_R_squared": interval_output(ratio),
        "shape_partitions_for_moderate_Q": ratio_partitions,
        "derivative_of_D_over_k_squared_wrt_k_squared": interval_output(df),
        "F_at_k_equal_0.4_lower": interval_output(near_value)[0],
        "long_root_bracket_in_k_equals_QR": exact_digits(long_bounds, 2),
        "boundary_certificates": certificates,
    }


def slope_enclosure():
    """Bound the shape derivative on all 512 closed screening cells."""
    bounds = []
    for n in range(512):
        lo, hi = mp.mpf(n)/1024, mp.mpf(n+1)/1024
        s = hull(iv.mpf(mp.nstr(lo,60)), iv.mpf(mp.nstr(hi,60)))
        box, _ = enclose_station(mp.nstr(lo,60), mp.nstr(hi,60),
                                 high_precision_station((lo+hi)/2), "0.00078125")
        slope = ratio_slope_over_s(box, s)
        assert slope.b < 0
        bounds.append(slope)
    return interval_output(hull(min(v.a for v in bounds), max(v.b for v in bounds)), 8)


if __name__ == "__main__":
    import csv
    from pathlib import Path
    from decimal import Decimal
    folder = Path(__file__).resolve().parent.parent / "data"
    bounds = slope_enclosure()
    points = [high_precision_station(mp.mpf(s)) for s in POINTS]
    boxes = [enclose_station(s, s, p, "1e-28")[0] for s, p in zip(POINTS, points)]
    cover = uniform_threshold(boxes[0], boxes[-1])
    cross = crossing()
    print("512 cells, (H^2/R^2)'/s:", *bounds)
    print("long-root bracket for QR:", *cover["long_root_bracket_in_k_equals_QR"])
    with (folder/"critical.csv").open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            observed = cross[row["quantity"]]
            assert list(map(Decimal,observed)) == [Decimal(row["lower"]), Decimal(row["upper"])]
            print(row["quantity"], *observed)
    print("Critical table agrees with interval replay.")
