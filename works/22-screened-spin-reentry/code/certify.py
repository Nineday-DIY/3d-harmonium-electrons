"""Variational four-fermion bounds from pair radial spectra and explicit trials."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

from mpmath import iv
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar

from radial import Screen, finite_difference, radial_interval


def weight(spin, r):
    if spin == 0:
        return 2.5+r*r+r**4/30
    if spin == 1:
        return 2+4*r*r/3
    return 2*r*r


def cutoff_integrals(spin, d, outer, certify=False, bins=2048):
    """Upper estimates of union norm loss and minimum-edge kinetic cost."""
    width = 1-d/outer
    if not certify:
        def density(r):
            return math.sqrt(2/math.pi)*math.exp(-r*r/2)*r*r*weight(spin, r)

        loss = quad(density, 0, d)[0]+quad(
            lambda r: density(r)*(1-((1-d/r)/width)**2), d, outer,
        )[0]
        gradient = quad(lambda r: density(r)*(d/(width*r*r))**2, d, outer)[0]
        return loss, gradient

    def integrate(left, right, interior):
        step = (right-left)/bins
        loss = iv.mpf(0)
        gradient = iv.mpf(0)
        for i in range(bins):
            r = iv.mpf([(left+i*step).a, (left+(i+1)*step).b])
            factor = iv.sqrt(2/iv.pi)*iv.exp(-r*r/2)*weight(spin, r)
            norm_defect = (1-((1-d/r)/width)**2) if interior else 1
            loss += (factor*r*r*norm_defect*step).b
            if interior:
                gradient += (factor*(d/(width*r))**2*step).b
        return loss, gradient

    inner_loss, _ = integrate(iv.mpf(0), d, False)
    outer_loss, gradient = integrate(d, outer, True)
    return inner_loss+outer_loss, gradient


def trial_parameters(spin, d):
    def cost(parameters):
        frequency, outer = parameters
        lower = math.sqrt(frequency)*d
        if outer <= lower:
            return 1e5+(lower-outer)
        loss, gradient = cutoff_integrals(spin, lower, outer)
        if loss >= 1:
            return 1e4+loss
        free = 7.5 if spin == 2 else 6.5
        return frequency*free+((1-frequency**2)*free/(2*frequency)+frequency*gradient)/(1-loss)

    start = [min(1.0, (0.30/d)**2), 1.05]
    sol = minimize(cost, start, method="Nelder-Mead", bounds=[(1e-7, 1.), (.3, 3.)],
                   options={"maxiter": 100})
    return tuple(float(item) for item in sol.x)


def cutoff_upper(spin, diameter, bins=2048):
    free = 7.5 if spin == 2 else 6.5
    if diameter == 0:
        return free
    frequency_raw, outer_raw = trial_parameters(spin, diameter)
    frequency = iv.mpf(frequency_raw)
    d = iv.sqrt(frequency)*iv.mpf(diameter)
    loss, gradient = cutoff_integrals(spin, d, iv.mpf(outer_raw), certify=True, bins=bins)
    assert loss < 1
    return round_upper(frequency*free+((1-frequency**2)*free/(2*frequency)+frequency*gradient)/(1-loss))


def tetra_trial(d, radius):
    return 117/(4*radius**2)+.75*(d+math.sqrt(2)*radius)**2+.3*radius**2


def tetra_interval(d, radius):
    return 117/(4*radius**2)+3*(d+iv.sqrt(2)*radius)**2/4+3*radius**2/10


def round_upper(bound, scale=10000):
    return (math.ceil(float(bound.b)*scale)+1)/scale


def round_lower(bound, scale=10000):
    return (math.floor(float(bound.a)*scale)-1)/scale


def tetra_upper(d, screen=None):
    def optimum_radius(diameter):
        return minimize_scalar(lambda r: tetra_trial(diameter, r), bounds=(.06, 4.),
                               method="bounded").x

    if screen is None:
        cut = d
    else:
        trial = minimize_scalar(
            lambda z: tetra_trial(z, optimum_radius(z))+6*screen.potential(z),
            bounds=(max(0.01, d/2), 2*d+1), method="bounded",
        )
        cut = float(trial.x)
    radius = iv.mpf(float(optimum_radius(cut)))
    cut = iv.mpf(cut)
    energy = tetra_interval(cut, radius)
    if screen is not None:
        energy += 6*screen.potential_interval(cut)
    return round_upper(energy)


def compute_hard(d):
    if d == 0:
        return dict(diameter=d, radial_bounds=[[1.5, 1.5], [2.5, 2.5]],
                    lower=[6.5, 6.5, 7.5], upper=[6.5, 6.5, 7.5],
                    delta=[1., 1.], fd=[[1.5, 1.5], [2.5, 2.5]])
    radial = [radial_interval(d, angular, cells_per_unit=200) for angular in (0, 1)]
    lower = spin_lower(radial)
    ball = tetra_upper(d)
    upper = [min(ball, cutoff_upper(spin, d)) for spin in (0, 1, 2)]
    fd = [[finite_difference(d, angular, points) for points in (200, 400)]
          for angular in (0, 1)]
    assert all(lo <= values[-1] <= hi for (lo, hi), values in zip(radial, fd))
    return dict(diameter=d, radial_bounds=radial, lower=lower, upper=upper,
                delta=gap(lower, upper), fd=fd)


def spin_lower(radial):
    even = iv.mpf(str(radial[0][0]))
    odd = iv.mpf(str(radial[1][0]))
    output = []
    for spin in (0, 1, 2):
        antisymmetric = 3-spin*(spin+1)/2
        bound = round_lower((antisymmetric*even+(6-antisymmetric)*odd)/2)
        output.append(max(7.5 if spin == 2 else 6.5, bound))
    return output


def gap(lower, upper):
    return [
        round_lower(iv.mpf(str(lower[2]))-iv.mpf(str(min(upper[:2])))),
        round_upper(iv.mpf(str(upper[2]))-iv.mpf(str(min(lower[:2])))),
    ]


def compute_soft(profile, log_b, d):
    screen = Screen(profile, log_b, d)
    pair = [radial_interval(0., angular, screen, factor=2) for angular in (0, 1)]
    lower = spin_lower(pair)
    ball = tetra_upper(d, screen)
    # Positive tail outside a wall can be added to a hard-wall variational trial.
    # Screened e_l (factor=1) below concerns the physical two-particle system.
    cuts = (d, 1.1*d, 1.25*d, 1.5*d)
    tail = [round_upper(6*screen.potential_interval(iv.mpf(cut))) for cut in cuts]
    upper = [
        min(ball, *(round_upper(iv.mpf(str(cutoff_cached(spin, cut)))+iv.mpf(str(error)))
                    for cut, error in zip(cuts, tail)))
        for spin in (0, 1, 2)
    ]
    fd = [[finite_difference(0., angular, points, screen) for points in (200, 400)]
          for angular in (0, 1)]
    result = dict(profile=profile, log_b=log_b, diameter=d, strength=screen.strength,
                  screening_range=screen.range, pair_radial_bounds=pair,
                  lower=lower, upper=upper, delta=gap(lower, upper), fd=fd)
    if d == 1:
        radial = [radial_interval(0., angular, screen) for angular in (0, 1)]
        assert all(lo <= values[-1] <= hi for (lo, hi), values in zip(radial, fd))
        result["radial_bounds"] = radial
    return result


cutoff_cached = lru_cache(maxsize=None)(cutoff_upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard", type=float, nargs="*",
                        default=[0., .3, .34, .346, .35, .3510000000000001,
                                 .352, .36, .5, 1., 2., 4., 8.])
    parser.add_argument("--soft", type=float, nargs="*", default=[])
    parser.add_argument("--log-b", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = dict(hard=[], soft=[])
    for d in args.hard:
        results["hard"].append(compute_hard(d))
        args.output.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    for profile in ("yukawa", "erfc"):
        for log_b in args.log_b:
            for d in args.soft:
                results["soft"].append(compute_soft(profile, log_b, d))
                args.output.write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
