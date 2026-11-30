"""Enclose fixed-length opposite-sign readouts on equal-width q bands."""

import json
import sys
from fractions import Fraction as F
from math import ceil
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "screening_cloud"))
import certify_cloud as cloud
import fock

I, iv, fo, roots = cloud.I, cloud.iv, cloud.fo, cloud.roots
PROFILES = ("E", "H")
EQUAL_Q_WIDTH = F("0.000004376")
OLD_Q_CENTER = F("9.093430925674")


def packed(interval):
    return [roots.outward(interval.lo, False), roots.outward(interval.hi, True)]


def trial_center(states, exponent):
    # Midpoint of the linear E/H readouts. The search merely selects q.
    center = F(round(roots.balance(1, exponent) * 256), 256)
    left, right = center - 1, center + 1
    for _ in range(36):
        z = (left + right) / 2
        s = sum((state.src.parts(z)[0] for state in states.values()), iv(0)) / 2
        residual = roots.free(1, z, z) + states["E"].lam * s
        if residual.lo + residual.hi > 0:
            right = z
        else:
            left = z
    scale = 10**12
    return F(round(float((left + right) / 2) ** 0.5 * 2**0.5 * scale), scale)


def gaussian_weight_upper(profile, left, right):
    # b=a/sqrt(1+a²) in fock.kernels. The Yukawa weight has y=1/(4a²).
    y_min = (1 - right**2) / (4 * right**2)
    if profile == "E" or y_min >= F(1, 2):
        y = y_min
    else:
        y_max = (1 - left**2) / (4 * left**2) if left else F(1, 2)
        y = min(y_max, F(1, 2))  # H has its maximum at y=1/2.
    y = min(y, F(20))  # Both weights decrease on y ≥ 20.
    polynomial = 1 + y + (2 * y**2 / 3 if profile == "H" else 0)
    scale = 10**20
    return F(ceil(polynomial * fo._exp_minus(y).hi * scale), scale)


def projected_single_bound(profile, grid=1024):
    # The Slater single-excitation norm of each Gaussian source is
    # evaluated after removing the occupied orbitals.
    total, removed, total_degree, occupied_degree = fock.kernels(1)
    result = F(0)
    for index in range(grid):
        left, right = F(index, grid), F(index + 1, grid)
        arg = I(left**2, right**2)
        whole = fock.horner(total, arg).hi / (1 + 2 * left**2)**(total_degree + 1)
        whole *= fock.upper_sqrt(1 / (1 + 2 * left**2))
        occupied = max(F(0), fock.horner(removed, arg).lo) / (1 + right**2)**(2 * occupied_degree + 3)
        result += gaussian_weight_upper(profile, left, right) * fock.upper_sqrt(max(0, whole - occupied))
    return 2 * fock.upper_sqrt(1 / fo.probe.PI.lo) * result / grid


def breathing_coefficient(profile, state):
    # c=<b,A^-1 QV phi>=<sum_e r v'(r)>/(4 sqrt(E_f)).
    counts = (12, 16)
    mean = state.src.radial_scale * sum(
        count * probability * cloud.source(n, n, ell, profile + "-virial", 1)
        for count, channels in zip(counts, fo.pair_weights(1))
        for (n, ell), probability in channels.items()
    )
    return -mean / (4 * fo._sqrt(iv(state.ef)))


class ProjectedState(cloud.CloudGroundState):
    def __init__(self, response, exponent, singles):
        super().__init__(response, exponent)
        doubles = response.sum_pair_square - response.mean.lo**2 / self.edges
        self.sigma = roots.sqrt_up(singles**2 + doubles)
        self.U = self.sigma / (2 - self.lam * self.mean)
        self.dx = self.M * self.U
        coefficient = breathing_coefficient(response.profile, self)
        self.c2 = c2 = coefficient * coefficient
        self.w = roots.sqrt_up(self.sigma**2 - 4 * c2.lo) / 2 + self.lam * self.dx


def probe_band(states, q_center, q_width):
    q_left, q_right = q_center - q_width / 2, q_center + q_width / 2
    left, right = q_left**2 / 2, q_right**2 / 2
    result = {}
    for profile, state in states.items():
        slope = state.bounds(left, right, derivative=True)[0]
        lo, hi = (state.bounds(z, z, force=True) for z in (left, right))
        bounds = I(lo[0].lo, hi[0].hi) if slope.lo > 0 else state.bounds(left, right, force=True)[0]
        z = I(left, right)
        diagonal = (roots.free(1, left, right)
                    + (2 * z * roots.free(1, left, right, 1)
                       + z*z * roots.free(1, left, right, 2)) / state.ef)
        result[profile] = {
            "true_D": packed(bounds),
            "slope": packed(slope),
            "linear_D_left": packed(roots.free(1, left, left) + state.lam * lo[1][0]),
            "linear_D_right": packed(roots.free(1, right, right) + state.lam * hi[1][0]),
            "cross_error_upper": roots.outward(state.lam * max(lo[1][2], hi[1][2]), True),
            "tail_error_upper": roots.outward(state.lam * max(lo[1][1], hi[1][1]), True),
            "higher_order_error_upper": roots.outward(max(lo[1][3], hi[1][3]), True),
            "second_order_breathing_numerator": packed(state.lam**2 * state.c2 * diagonal),
        }
        if state.c2.hi:
            weighted = max(state.readout_source(x, x, roots.free(1, x, x)) for x in (left, right))
            residual = (2 * weighted * state.dx
                        + state.B * (2 * roots.sqrt_up(state.c2.hi) * state.w + state.w**2))
            result[profile]["breathing_residual_upper"] = roots.outward(state.lam**2 * residual, True)
    return result


def main():
    cloud.PROFILES["H-E"] = (F(0), F(1, 6), F(1, 6))
    cloud.PROFILES["E-virial"] = (F(1), F(1), F(1, 2))
    cloud.PROFILES["H-virial"] = (F(1), F(1), F(1, 2), F(1, 6))
    responses = {name: cloud.CloudResponse(1, name, 160) for name in (*PROFILES, "H-E")}
    singles = {name: projected_single_bound(name) for name in PROFILES}
    output = []
    for exponent in (12, 10, 8, 6):
        states = {name: cloud.CloudGroundState(responses[name], exponent) for name in PROFILES}
        q = OLD_Q_CENTER if exponent == 12 else trial_center(states, exponent)
        if exponent == 12:
            assert (q - EQUAL_Q_WIDTH/2)**2 / 2 >= F("41.3452231")
            assert (q + EQUAL_Q_WIDTH/2)**2 / 2 <= F("41.3452629")
        z = q * q / 2
        base = probe_band(states, q, EQUAL_Q_WIDTH)
        tighter = {name: ProjectedState(responses[name], exponent, singles[name]) for name in PROFILES}
        result = probe_band(tighter, q, EQUAL_Q_WIDTH)
        difference = I(*responses["H-E"].enclose(z))
        margin = min(-F(result["E"]["true_D"][1]), F(result["H"]["true_D"][0]))
        row = {
            "lambda": f"1e-{exponent}",
            "q_center": str(q),
            "q_width": str(EQUAL_Q_WIDTH),
            "original_estimate": base,
            "readouts": result,
            "s_H_minus_s_E_at_center": packed(difference),
            "margin_lower": roots.outward(margin, False),
        }
        output.append(row)
        print(exponent, float(q), float(margin), {p: [float(F(x)) for x in result[p]["true_D"]]
                                                  for p in PROFILES}, flush=True)
    best_margin = F(output[2]["margin_lower"])
    gaussian_sigma_q = F("0.000000249")
    tail = 2 * fo._exp_minus(EQUAL_Q_WIDTH**2 / (8 * gaussian_sigma_q**2)).hi
    assert tail * (best_margin + F(15, 7)) < best_margin / 2
    payload = {
        "singles_norm_upper": {k: roots.outward(v, True) for k, v in singles.items()},
        "bands": output,
        "gaussian_resolution_lambda_1e_8": {
            "sigma_q_max": str(gaussian_sigma_q),
            "outside_band_probability_upper": roots.outward(tail, True),
            "smeared_margin_lower": roots.outward((1 - tail) * best_margin - F(15, 7) * tail, False),
        },
    }
    HERE.joinpath("signal.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
