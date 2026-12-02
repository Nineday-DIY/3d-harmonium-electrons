"""Outward interval bounds on axial Coulomb action via a rank-gap projection."""

import argparse
import json
import math

import numpy as np
from mpmath import iv
from scipy.optimize import minimize, root


iv.dps = 40
I = iv.mpf


def outward(interval, digits=8):
    """Leave an extra unit beyond decimal rounding of the float conversion."""
    factor = 10**digits
    return [
        (math.floor(float(interval.a) * factor) - 1) / factor,
        (math.ceil(float(interval.b) * factor) + 1) / factor,
    ]


def exact_vector(vector):
    return [I(repr(float(value))) for value in vector]


def nonnegative(interval):
    return I([max(I(0), interval.a), max(I(0), interval.b)])


class CoulombChain:
    def __init__(self, particles):
        self.particles = particles
        self.gaps = particles - 1
        self.pairs = [
            (i, j) for i in range(particles) for j in range(i + 1, particles)
        ]
        self.m = [
            [
                I((min(i, j) + 1) * (particles - max(i, j) - 1)) / particles
                for j in range(self.gaps)
            ]
            for i in range(self.gaps)
        ]
        self.mass = np.array([[float(entry.mid) for entry in row] for row in self.m])
        self.b = np.array([
            [int(i <= axis < j) for axis in range(self.gaps)] for i, j in self.pairs
        ])
        self.inverse_mass = (2 * np.eye(self.gaps)
                             - np.eye(self.gaps, k=1) - np.eye(self.gaps, k=-1))

    def evaluate(self, gaps, stiffness, excluded=None):
        gradient = [stiffness * sum(m * g for m, g in zip(row, gaps))
                    for row in self.m]
        energy = sum(g * p for g, p in zip(gaps, gradient)) / 2
        for pair, (left, right) in enumerate(self.pairs):
            if pair == excluded:
                continue
            distance = sum(gaps[left:right])
            energy += 1 / distance
            force = 1 / distance**2
            for axis in range(left, right):
                gradient[axis] -= force
        return energy, gradient

    def equilibrium(self):
        def gradient(gaps):
            return self.mass @ gaps - self.b.T @ (1 / (self.b @ gaps)**2)

        guess = root(gradient, np.ones(self.gaps), tol=1e-12).x
        mid = self.gaps // 2
        guess = (guess + guess[::-1]) / 2
        estimate = exact_vector(guess)
        _, residual = self.evaluate(estimate, I(1))
        radius = (4 * iv.sqrt(sum(item**2 for item in residual))).b
        # The ordered region is convex, and M >= I/4. Hence each gap is enclosed.
        raw_gaps = [I([(g - radius).a, (g + radius).b]) for g in estimate]
        stiffness = raw_gaps[mid]**3
        self.equilibrium_gaps = [g / raw_gaps[mid] for g in raw_gaps]
        self.equilibrium_gaps[mid] = I(1)
        self.stiffness = stiffness
        self.minimum, _ = self.evaluate(self.equilibrium_gaps, stiffness)
        self.estimate = guess / guess[mid]

    def action(self, axis, panels, improve):
        size = self.equilibrium_gaps[axis]
        wall = self.pairs.index((axis, axis + 1))
        float_stiffness = float(self.stiffness.mid)
        coefficients = -self.b @ self.inverse_mass[:, axis] / 2
        spectators = [
            (left, right, I(float(a)))
            for (left, right), a in zip(self.pairs, coefficients)
            if (left, right) != (axis, axis + 1) and a != 0
        ]
        distances = [(sum(self.equilibrium_gaps[left:right]), a)
                     for left, right, a in spectators]
        tangential = np.arange(self.gaps) != axis
        rest_b = self.b[np.arange(len(self.b)) != wall]
        preset = self.estimate.copy()

        def constrained_minimizer(position):
            preset[axis] = position

            def energy(values):
                preset[tangential] = values
                relative = rest_b @ preset
                momentum = float_stiffness * self.mass @ preset
                return (preset @ momentum / 2 + np.sum(1 / relative),
                        (momentum - rest_b.T @ (1 / relative**2))[tangential])

            optimum = minimize(energy, preset[tangential].copy(), jac=True,
                               bounds=[(0.05, 8.0)] * (self.gaps - 1), tol=1e-11)
            preset[tangential] = optimum.x
            return exact_vector(preset)

        lower = I(0)
        upper = I(0)
        elementary = I(0)
        for panel in range(panels):
            z = I([(I(panel) / panels).a, (I(panel + 1) / panels).b])
            square = z**2
            factor = 4 * iv.sqrt(size) * nonnegative(1 - square)
            mass_term = size**3 * square
            delta = size * (1 - square)
            lower_box = factor * iv.sqrt(1 + mass_term * self.stiffness / 4)
            elementary += lower_box.a
            support = self.stiffness / 4 + sum(
                a**2 / (distance**2 * (distance + a * delta))
                for distance, a in distances
            )
            upper += (factor * iv.sqrt(1 + mass_term * support)).b
            if improve:
                position = size * square
                point = constrained_minimizer(float(position.mid))
                rem, gradient = self.evaluate(point, self.stiffness, excluded=wall)
                rem += gradient[axis] * (position - point[axis])
                rem -= 2 * sum(g**2 for j, g in enumerate(gradient) if j != axis) / self.stiffness
                box = 4 * iv.sqrt(size * nonnegative(1 + position * (rem - self.minimum)))
                lower_box = max(lower_box.a, box.a)
            lower += lower_box.a
        return (I([(lower / panels).a, (upper / panels).b]),
                (elementary / panels).a)


def report(particles, panels, improve):
    chain = CoulombChain(particles)
    chain.equilibrium()
    actions = []
    elementary = []
    for axis in range(chain.gaps // 2 + 1):
        action, harmonic = chain.action(axis, panels, improve)
        actions.append(action)
        elementary.append(outward(harmonic)[0])
    result = {
        "particles": particles,
        "panels": panels,
        "tangent_envelope": improve,
        "equilibrium_gaps": [outward(g) for g in chain.equilibrium_gaps],
        "stiffness": outward(chain.stiffness),
        "minimum_potential": outward(chain.minimum),
        "full_actions_from_edge_to_center": [outward(action) for action in actions],
        "elementary_lower_bounds": elementary,
        "central_preference_margin": outward(actions[-2] - actions[-1]),
    }
    composite = 2 * actions[-2] - actions[-1]
    if particles == 4:
        two_wall = (I(16) / 3) * iv.sqrt(I(2) / 3)
        near_intersection = (I(13) / 6) * iv.sqrt(I(2) / 3)
        result.update(
            candidate_gap_action=outward(composite),
            any_two_wall_round_trip_lower=outward(two_wall)[0],
            any_wall_with_other_gap_at_most_one_sixteenth_lower=outward(near_intersection)[0],
        )
        assert all(g.a >= 1 for g in chain.equilibrium_gaps)
    else:
        result.update(
            middle_after_central_removal=outward(composite),
            edge_minus_renormalized_middle=outward(actions[0] - composite),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("particles", type=int, choices=[4, 6])
    parser.add_argument("--panels", type=int, default=1024)
    parser.add_argument("--elementary", action="store_true")
    args = parser.parse_args()
    if args.panels < 1:
        parser.error("--panels must be positive")
    print(json.dumps(report(args.particles, args.panels, not args.elementary), indent=2))
