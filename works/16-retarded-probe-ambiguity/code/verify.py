"""Combine the supplied directed bounds using exact rational arithmetic."""

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
import json
from pathlib import Path


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError(f"Reversed interval: {self.lo}, {self.hi}")

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        products = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(products), max(products))

    def __truediv__(self, other):
        if other.lo <= 0 <= other.hi:
            raise ValueError("Divisor contains zero")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def intersection(self, other):
        return Interval(max(self.lo, other.lo), min(self.hi, other.hi))

    def magnitude(self):
        return max(abs(self.lo), abs(self.hi))

    def __str__(self):
        return f"[{decimal(self.lo, ROUND_FLOOR)}, {decimal(self.hi, ROUND_CEILING)}]"


def bound(value):
    if isinstance(value, list):
        return Interval(*map(Fraction, value))
    endpoint = Fraction(value)
    return Interval(endpoint, endpoint)


def decimal(value, rounding):
    with localcontext() as ctx:
        ctx.prec = 14
        ctx.rounding = rounding
        return f"{Decimal(value.numerator) / Decimal(value.denominator):.10E}"


def symmetric(radius):
    return Interval(-radius, radius)


def root_signs(record):
    assert all(bound(record[key]).lo > 0 for key in (
        "origin_margin", "early_margin", "prefix_margin_D_over_lambda",
        "window_slope_over_lambda",
    ))
    assert all(bound(value).lo > 0 for value in record["gap_margins"])
    assert bound(record["left_D_over_lambda"]).hi < 0 < bound(record["right_D_over_lambda"]).lo
    return bound(record["window"])


def roots(data):
    for exponent, shells in data["roots"].items():
        for shell, record in shells.items():
            broad = root_signs(record)
            narrow = bound(record["z"])
            assert broad.lo <= narrow.lo <= narrow.hi <= broad.hi
            assert bound(record["slope"]).lo > 0
            print(f"lambda=1e-{exponent} N={shell}: first root z {narrow}")
    for shell, records in data["root_continuation"].items():
        edge = Fraction("1e-12")
        minimum_slope = min(bound(record["window_slope_over_lambda"]).lo for record in records)
        for record in records:
            lam = bound(record["lambda"])
            assert edge == lam.lo < lam.hi
            edge = lam.hi
            root_signs(record)
        assert edge == Fraction("1e-8")
        print(f"N={shell}: {len(records)} contiguous first-root certificates, "
              f"D_z/lambda >= {decimal(minimum_slope, ROUND_FLOOR)}")


def root_conversion(data, exponent):
    record = data["roots"][exponent]["20"]
    radius, slope = map(bound, (record["z"], record["slope"]))
    conversion = bound(data["protocols"][exponent]["high_conversion"])
    numerator_squared = Fraction(10) ** (-22 * int(exponent))
    assert conversion.lo > 0
    assert 2 * radius.hi * (conversion.lo * slope.hi)**2 <= numerator_squared
    assert 2 * radius.lo * (conversion.hi * slope.lo)**2 >= numerator_squared
    return conversion


def protocols(data):
    fixed = bound(data["fixed_probe"])
    old_upper = Fraction(0)
    for exponent, case in data["protocols"].items():
        alignment = case["alignment"]
        z_align = bound(alignment["z_truth"])
        assert 1 <= z_align.lo <= z_align.hi <= Fraction(4, 3)
        start, end = map(bound, alignment["wedge_endpoint_signs"])
        assert start.lo > 0 > end.hi
        assert bound(alignment["H_full_window"]).lo > 0 > bound(alignment["wedge_derivative"]).hi
        print(f"lambda=1e-{exponent}: aligned z {z_align}")
        conversion = root_conversion(data, exponent)
        for name in ("fixed", "alignment"):
            protocol = case[f"{name}_probe"]
            for branch in protocol["branches"].values():
                assert bound(branch["low_face"]).lo > 0 > bound(branch["high_face"]).hi
                assert bound(branch["transverse"]).hi < 0
                y = bound(branch["matched_y"])
                assert -Fraction(1, 4) < y.lo <= y.hi < Fraction(1, 4)
            shifts = -conversion * bound(protocol["family"]["Q_reference"])
            difference = -conversion * bound(protocol["Q_difference_at_minus_root"])
            upper = bound(protocol["family"]["aB_diameter_upper"]).hi
            assert shifts.hi < 0 and difference.lo < 0 < difference.hi
            if exponent == "12":
                old_upper = max(old_upper, upper)
            print(f"  {name}: shift {shifts}, signed pair difference {difference}, "
                  f"W <= {decimal(upper, ROUND_CEILING)}")

    case = data["protocols"]["11"]
    secant = data["secant"]
    high_y = bound(secant["high_y_at_own_root"])
    assert high_y.lo > 0
    conversion = root_conversion(data, "11")
    changes = {}
    for side in ("minus", "plus"):
        fixed_branch = case["fixed_probe"]["branches"][side]
        derivative = bound(fixed_branch["transverse"])
        dy = -bound(secant[side]) / derivative
        print(f"  {side}: material retuning dy {dy}")
        changes[side] = -conversion * high_y * dy
        print(f"  {side}: aB* root change {changes[side]}")
    contrast = changes["plus"] - changes["minus"]
    z_align = bound(case["alignment"]["z_truth"])
    band = bound(secant["detuned_probe_band"])
    assert band.lo <= z_align.lo < z_align.hi < fixed.lo <= band.hi
    integrated = (fixed - z_align) * bound(secant["pair_derivative_in_band"])
    assert integrated.lo > 0
    contrast.intersection(integrated)
    lower = contrast.lo / 2
    assert lower > Fraction("1.6341e-131")
    assert lower / old_upper > Fraction("7.04e8")
    print(f"contrast from endpoint retuning: {contrast}")
    print(f"contrast from whole-band derivative: {integrated}")
    print(f"max W > 1.6341e-131; lower bound / old upper >= "
          f"{decimal(lower / old_upper, ROUND_FLOOR)}")


def curvature(data):
    for probe, cert in data["curvature"].items():
        z = (data["fixed_probe"] if probe == "fixed"
             else data["protocols"]["11"]["alignment"]["z_truth"])
        assert cert["exponent"] == 11
        assert bound(cert["low_window"]) == bound(z)
        assert bound(cert["high_anchor_window"]) == bound(data["roots"]["11"]["20"]["z"])
        material = cert["material"]
        cols = material["tangent_entries"]
        i, r, k = (list(map(bound, cols[name])) for name in ("I", "R", "K"))
        assert i[0].hi < 0
        assert bound(material["F_gradient"][1]).hi < 0
        r1, r2 = (r[j] - i[j] * r[0] / i[0] for j in (1, 2))
        k1, k2 = (k[j] - i[j] * k[0] / i[0] for j in (1, 2))
        minor = i[0] * r[1] - i[1] * r[0]
        assert minor.lo > 0
        det = i[0] * (r1 * k2 - r2 * k1)
        assert det.lo > 0
        pk = (k2 - (r2 / r1) * k1).intersection(bound(material["projected_K"]))
        lam = Fraction(10) ** -cert["exponent"]
        low, high = (cert["rows"][key] for key in ("low", "high"))
        s_low, s_high = (bound(row["spatial"]) for row in (low, high))
        q_low, q_high = (bound(row["Q"]) for row in (low, high))
        p_low, p_high = (sum(bound(x).magnitude() for x in row["P_radii"].values())
                         for row in (low, high))
        spatial_scale = bound(lam**2) * pk
        xi = spatial_scale * (q_low * s_high - q_high * s_low)
        xi = xi + symmetric(q_low.magnitude() * p_high + q_high.magnitude() * p_low)
        alpha = bound(material["A_y_over_F_y"])
        constrained = (spatial_scale * (s_high - alpha * s_low)
                       + symmetric(p_high + alpha.magnitude() * p_low))
        assert xi.lo > 0 and constrained.hi < 0
        print(f"{probe}: I,R minor {minor}, det[I,R,K] {det}")
        print(f"  P(K) {pk}, Xi {xi}, constrained P(N) {constrained}")


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "data" / "certificate.json"
    with path.open(encoding="utf-8") as file:
        data = json.load(file)
    roots(data)
    protocols(data)
    curvature(data)
