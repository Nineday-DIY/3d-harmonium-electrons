"""Positive twisted Mehler-ring estimates for the full eight-electron singlet."""
import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import factorial
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import helmert
from scipy.special import erf, log_ndtr, roots_legendre


PAIR = np.array(list(combinations(range(8), 2)))
JACOBI = helmert(8).T
EDGE = JACOBI[PAIR[:, 0]] - JACOBI[PAIR[:, 1]]


def partitions(n, low=1):
    if n == 0:
        yield ()
    for first in range(low, n + 1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


def cycle_lengths(p):
    unseen = set(range(8))
    lengths = []
    while unseen:
        i = min(unseen)
        length = 0
        while i in unseen:
            unseen.remove(i)
            length += 1
            i = p[i]
        lengths.append(length)
    return lengths


def character(cycles):
    count = [1] + [0] * 8
    for length in cycles:
        for k in range(8, length - 1, -1):
            count[k] += count[k - length]
    return count[4] - count[3]


def class_data(clock):
    decay = np.exp(-clock)
    for cycles in partitions(8):
        p = []
        for length in cycles:
            start = len(p)
            p.extend(start + (i + 1) % length for i in range(length))
        chi = character(cycles)
        sign = (-1) ** (8 - len(cycles))
        multiplicity = factorial(8)
        for length, count in Counter(cycles).items():
            multiplicity //= length ** count * factorial(count)
        coeff = []
        for i, j in PAIR:
            pt = p.copy()
            pt[i], pt[j] = pt[j], pt[i]
            coeff.append(sign * (Fraction(character(cycle_lengths(pt)), 8) - Fraction(chi, 28)))
        assert sum(coeff) == 0
        for eta in (1, -1):
            twist = eta * JACOBI.T @ JACOBI[p]
            eig = np.linalg.eigvalsh(np.cosh(clock) * np.eye(7) - (twist + twist.T) / 2)
            precision = (np.cosh(clock) * np.eye(7) - (twist + twist.T) / 2) * (2 / np.sinh(clock))
            root = np.linalg.solve(np.linalg.cholesky(precision).T, np.eye(7))
            mass = ((1 - decay)**7 * (1 - eta * decay)
                    / np.prod([1 - (eta * decay)**length for length in cycles]))**3
            np.testing.assert_allclose(mass, np.prod((np.cosh(clock)-1)/eig)**1.5, rtol=1e-12)
            yield (''.join(map(str, cycles)), eta, multiplicity, sign * chi,
                   np.array(coeff, float), twist, root, mass)


def bridge(rng, count, beads, clock, twist, root):
    step = clock / beads
    x0 = root @ rng.normal(size=(count, 7, 3))
    end = twist @ x0
    nodes = [x0]
    for k in range(1, beads):
        remaining = (beads - k) * step
        a = np.sinh(remaining) / np.sinh(remaining + step)
        d = np.sinh(step) / np.sinh(remaining + step)
        nodes.append(a * nodes[-1] + d * end
                     + np.sqrt(a * np.sinh(step)) * rng.normal(size=x0.shape))
    nodes.append(end)
    return np.stack(nodes, axis=1)


def features(r2, coeff):
    """Cut averages of mass, mean squared edge, signed moments and sixth remainder."""
    readings = [np.ones(len(r2)), r2.mean(axis=(1, 2))]
    power = r2.copy()
    for order in range(1, 11):
        readings.append((power @ coeff).mean(axis=1))
        if order == 3:
            readings.append((power @ np.abs(coeff)).mean(axis=1))
        if order < 10:
            power *= r2
    readings.append(((power*r2) @ np.abs(coeff)).mean(axis=1))
    return np.column_stack(readings)


def work(r2, couplings, screen, clock, strength=.25):
    distance = np.sqrt(r2)
    inverse = 1 / distance
    if not screen:
        return clock * inverse.sum(axis=2).mean(axis=1)[:, None] * couplings
    kappas = strength / np.maximum(1, np.cbrt(couplings))
    # Center at the bare action. The omitted common constant cancels in projections.
    return np.column_stack([
        clock * lam * ((np.exp(-kap * distance) * inverse + kap).sum(axis=2).mean(axis=1))
        for lam, kap in zip(couplings, kappas)
    ])


def potential_mean(radius, sigma, kappa):
    scaled = radius / sigma
    denominator = np.maximum(radius, 1e-100)
    if kappa == 0:
        regular = erf(scaled / np.sqrt(2)) / denominator
        return np.where(scaled > 1e-6, regular, np.sqrt(2 / np.pi) / sigma)
    ksig = kappa * sigma
    a = -kappa * radius + log_ndtr(scaled - ksig)
    b = kappa * radius + log_ndtr(-scaled - ksig)
    regular = np.exp(a + ksig**2 / 2) * (-np.expm1(np.minimum(0, b-a))) / denominator
    at_zero = np.sqrt(2 / np.pi) / sigma - 2 * kappa * np.exp(ksig**2/2 + log_ndtr(-ksig))
    return np.where(scaled > 1e-5, regular, at_zero)


def conditional_work(rng, path, couplings, clock, order, strength=.25):
    """Conditional Jensen actions using a quadrature and one random cut per interval."""
    step = clock / (path.shape[1] - 1)
    left, right = EDGE @ path[:, :-1], EDGE @ path[:, 1:]
    t = rng.random(left.shape[:2])[..., None, None] * step
    s = np.sqrt(np.sinh(t)*np.sinh(step-t)/np.sinh(step))
    y = (np.sinh(step-t)*left + np.sinh(t)*right) / np.sinh(step)
    y += s * (EDGE @ rng.normal(size=path[:, :-1].shape))
    upper_work = work(np.square(y).sum(axis=-1), couplings, 0, clock)
    upper_screen_work = work(np.square(y).sum(axis=-1), couplings, 1, clock, strength)
    kappas = strength / np.maximum(1, np.cbrt(couplings))
    unique, indexes = np.unique(np.r_[0, kappas], return_inverse=True)
    value = np.zeros((len(path), len(unique)))
    us, ws = roots_legendre(order)
    for u, w in zip((us+1)/2, ws/2):
        for cut in (u*u*step/2, step-u*u*step/2):
            sigma = np.sqrt(2*np.sinh(cut)*np.sinh(step-cut)/np.sinh(step))
            y = (np.sinh(step-cut)*left + np.sinh(cut)*right) / np.sinh(step)
            r = np.sqrt(np.square(y).sum(axis=-1))
            for k, kap in enumerate(unique):
                value[:, k] += w*u * (potential_mean(r, sigma, kap)+kap).sum(axis=(1, 2))
    return [(value[:, 0, None]*step*couplings, upper_work),
            (value[:, indexes[1:]]*step*couplings, upper_screen_work)]


def simulate(args):
    couplings = np.array(args.coupling)
    if args.clock <= 0 or np.any(couplings < 0):
        raise ValueError('the clock must be positive and the couplings nonnegative')
    coarse = args.beads // 2
    if args.beads < 4 or args.beads % 2:
        raise ValueError('the fine ring needs an even number of at least four beads')
    classes = list(class_data(args.clock))
    levels = 4 if args.jensen else 2
    values = np.zeros((len(classes), args.blocks, levels, 2, len(couplings), 14))
    ess = np.zeros((len(classes), args.blocks, levels, 2, len(couplings), 2))
    started = perf_counter()
    for c, (cycles, eta, mult, chi, coeff, twist, root, mass) in enumerate(classes):
        for block in range(args.blocks):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, c, block]))
            for start in range(0, args.samples, args.chunk):
                count = min(args.chunk, args.samples - start)
                path = bridge(rng, count, args.beads, args.clock, twist, root)
                r2 = np.square(EDGE @ path[:, :-1]).sum(axis=3)
                for level, spacing in enumerate((args.beads // coarse, 1)):
                    grid = r2[:, ::spacing]
                    insert = features(grid, coeff)
                    for screen in range(2):
                        weight = np.exp(-work(grid, couplings, screen, args.clock))
                        values[c, block, level, screen] += weight.T @ insert
                        ess[c, block, level, screen, :, 0] += weight.sum(axis=0)
                        ess[c, block, level, screen, :, 1] += np.square(weight).sum(axis=0)
                if args.jensen:
                    positive, negative = np.maximum(insert, 0), np.minimum(insert, 0)
                    for screen, (mean_work, random_work) in enumerate(
                            conditional_work(rng, path, couplings, args.clock, args.jensen)):
                        lo, hi = np.exp(-mean_work), np.exp(-random_work)
                        values[c, block, 2, screen] += lo.T @ positive + hi.T @ negative
                        values[c, block, 3, screen] += hi.T @ positive + lo.T @ negative
                        for level, weight in enumerate((lo, hi), 2):
                            ess[c, block, level, screen, :, 0] += weight.sum(axis=0)
                            ess[c, block, level, screen, :, 1] += np.square(weight).sum(axis=0)
        print(f'{c+1}/44 {eta:+d} {cycles} {perf_counter()-started:.1f}s', flush=True)
    metadata = [[cycles, eta, mult, chi, mass] for cycles, eta, mult, chi, _, _, _, mass in classes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, values=values/args.samples, ess=ess, classes=metadata,
                        clock=args.clock, couplings=couplings, beads=args.beads,
                        samples=args.samples, seed=args.seed, elapsed=perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clock', type=float, default=.48)
    parser.add_argument('--coupling', type=float, nargs='+', required=True)
    parser.add_argument('--beads', type=int, default=16)
    parser.add_argument('--blocks', type=int, default=8)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--chunk', type=int, default=128)
    parser.add_argument('--jensen', type=int, default=0, metavar='ORDER',
                        help='additional continuous-kernel Jensen estimates with this half-rule order')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    simulate(parser.parse_args())


