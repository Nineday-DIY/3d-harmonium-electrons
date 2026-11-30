"""Certify a common first-root bracket throughout the finite threshold interval."""

import argparse
import json
from fractions import Fraction as F

from finite_roots import HERE, CloudGroundState, CloudResponse, I, roots


class InterpolatedResponse:
    def __init__(self, left, right):
        self.left = left.src
        self.right = right.src
        self.norm = left.B
        self.derivative_norm_coefficient = left.edges*left.bmax
        lo, hi = self.left.kappa, self.right.kappa
        # d_kappa^2 v_H = x^3 exp(-x)/(6 kappa), x=kappa*r.
        second_derivative = left.edges*F(27, 6*lo)*roots._exp_minus(F(3)).hi
        self.interpolation_factor = (hi-lo)**2*second_derivative/8

    def parts(self, lo, hi):
        left, right = (response.parts(lo, hi) for response in (self.left, self.right))
        same = I(min(left[0].lo, right[0].lo), max(left[0].hi, right[0].hi))
        tail = max(left[1], right[1])+self.norm*self.interpolation_factor
        return same, tail, max(left[2], right[2])

    def derivative(self, lo, hi):
        left, right = (response.derivative(lo, hi) for response in (self.left, self.right))
        error = self.derivative_norm_coefficient*self.interpolation_factor/lo
        return min(left[0], right[0])-error, max(left[1], right[1])+error


class UniformState(roots.GroundState):
    def __init__(self, left, right):
        self.src = InterpolatedResponse(left, right)
        self.j, self.n, self.ef = left.j, left.n, left.ef
        self.lam, self.B, self.bmax = left.lam, left.B, left.bmax
        # V_H<=V_C pointwise and ||V_C phi||^2 <= p*sum_e <r_e^-2>_phi.
        bound = roots.sqrt_up(left.edges*(14 if self.j == 1 else 72))
        assert self.lam*bound < 1
        self.U = bound/(2-self.lam*bound)
        self.ru = self.U*roots.sqrt_up(2*(self.ef+2))
        self.M = max(bound/2, roots.sqrt_up(self.n*left.edges*(self.ef+2)/8))
        self.dx = self.M*self.U
        self.c2 = roots.iv(0)


def certify_slab(shell):
    record = HERE/f"finite_threshold_j{shell}_144.json"
    threshold = json.loads(record.read_text(encoding="utf-8"))
    cut = threshold["cutoff"]
    lo, hi = map(F, threshold["kappa_endpoints"])
    bare_left, bare_right = map(F, threshold["bare_root"])
    center = (bare_left+bare_right)/2
    states = {kappa: CloudGroundState(CloudResponse(shell, "H", cut, kappa), 12)
              for kappa in (lo, hi)}

    def cell(left, right):
        for kappa in (left, right):
            if kappa not in states:
                states[kappa] = CloudGroundState(CloudResponse(shell, "H", cut, kappa), 12)
        state = UniformState(states[left], states[right])
        result = roots.certify(state, center, F(1, 256))
        covers_bare = bool(result["slope_lower"] and
                           F(result["negative_through"]) < bare_left <= bare_right < F(result["positive_at"]))
        return dict(kappa=[str(left),str(right)], covers_bare=covers_bare,
                    interpolation_radius=roots.outward(state.lam*state.B*state.src.interpolation_factor, True),
                    **result)

    results = [cell(lo,hi)]
    if not results[0]["covers_bare"]:
        mid = (lo+hi)/2
        results = [cell(lo,mid),cell(mid,hi)]
    path = HERE/f"finite_slab_j{shell}.json"
    path.write_text(json.dumps(dict(J=shell, bare_root=[str(bare_left),str(bare_right)],
                                    cells=results),indent=2)+"\n", encoding="utf-8")
    for row in results:
        print(shell, row["kappa"], row["covers_bare"], row["negative_through"],
              row["positive_at"], row["slope_lower"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shell", type=int, choices=(1, 2), required=True)
    certify_slab(parser.parse_args().shell)
