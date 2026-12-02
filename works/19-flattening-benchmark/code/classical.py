"""Nine-dimensional direct minimization for four particles in an axial trap."""

import argparse
from itertools import combinations
from pathlib import Path
import csv

import numpy as np
from scipy.optimize import least_squares, minimize


VERTICES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 2
EDGES = np.array([VERTICES[i] - VERTICES[j] for i, j in combinations(range(4), 2)])


def classical_energy(flat, k, power):
    """Value and exact gradient in mass-orthogonal Jacobi coordinates."""
    matrix = flat.reshape(3, 3)
    trap_gradient = np.array([1, 1, k])[:, None] * matrix
    differences = matrix @ EDGES.T
    lengths_squared = np.sum(differences**2, axis=0)
    potential = np.sum(lengths_squared ** (-power / 2))
    repulsive_forces = -power * lengths_squared ** (-(power + 2) / 2)
    gradient = trap_gradient + (differences * repulsive_forces) @ EDGES
    return np.sum(matrix * trap_gradient) / 2 + potential, gradient.ravel()


def shape(matrix):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    gram_eigenvalues = singular_values**2
    q_shape = 27 * np.prod(gram_eigenvalues) / np.sum(gram_eigenvalues)**3
    axial_spread = np.sum(matrix[2]**2)
    return q_shape, axial_spread


def analytic_minimum(k, power, k_flat):
    effective_k = min(k, k_flat)
    q_diagonal = (4 * power / (2 - effective_k)) ** (2 / (power + 2))
    q_side = (4 * power / effective_k) ** (2 / (power + 2))
    axial_spread = 0.0 if k >= k_flat else q_side - q_diagonal / 2
    energy = ((q_diagonal + k * axial_spread) / 2
              + 4 * q_side**(-power / 2) + 2 * q_diagonal**(-power / 2))
    aspect = 2 * axial_spread / q_diagonal
    return energy, 27 * aspect / (2 + aspect)**3, axial_spread


def direct_minimum(k, power, starts, rng):
    """Use full, independently randomized matrices without a shape ansatz."""
    minima = [minimize(classical_energy, rng.normal(size=9), args=(k, power), jac=True,
                       method='L-BFGS-B', options={'gtol': 1e-10, 'ftol': 1e-15, 'maxiter': 1500})
              for _ in range(starts)]
    best = min(minima, key=lambda result: result.fun)
    polished = least_squares(lambda flat: classical_energy(flat, k, power)[1], best.x,
                             gtol=1e-13, ftol=1e-13, xtol=1e-13)
    energy, gradient = classical_energy(polished.x, k, power)
    matrix = polished.x.reshape(3, 3)
    q_shape, axial = shape(matrix)
    q_edges = sorted(np.sum((matrix @ EDGES.T)**2, axis=0))
    return dict(energy=energy, Q=q_shape, Z=axial,
                gradient_norm=np.linalg.norm(gradient),
                minimum_edge_squared=q_edges[0], maximum_edge_squared=q_edges[-1],
                agreeing_starts=sum(abs(result.fun - energy) < 1e-8 for result in minima),
                starts=starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=74092)
    parser.add_argument('--starts', type=int, default=32)
    parser.add_argument('--offset', type=float, default=0.01)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.starts < 1 or not 0 < args.offset < 0.4:
        parser.error('use at least one start and 0 < offset < 0.4')

    rng = np.random.default_rng(args.seed)
    probe, direction = rng.normal(size=(2, 9))
    rows = []
    for power in (1, 2):
        k_flat = 2 / (1 + 2 ** (-(power + 2) / 2))
        for name, k in (('sphere', 1), ('midpoint', (1 + k_flat) / 2),
                        ('below_flat', k_flat - args.offset), ('above_flat', k_flat + args.offset)):
            _, probe_gradient = classical_energy(probe, k, power)
            step = 1e-5
            forward = classical_energy(probe + step * direction, k, power)[0]
            backward = classical_energy(probe - step * direction, k, power)[0]
            assert abs((forward - backward) / (2 * step) - probe_gradient @ direction) < 1e-7
            minimum = direct_minimum(k, power, args.starts, rng)
            energy, q_shape, axial = analytic_minimum(k, power, k_flat)
            assert abs(minimum['energy'] - energy) < 1e-9
            assert abs(minimum['Q'] - q_shape) < 1e-8
            assert abs(minimum['Z'] - axial) < 1e-8
            assert minimum['gradient_norm'] < 1e-8
            rows.append(dict(power=power, probe=name, k=k, k_flat=k_flat, **minimum,
                             analytic_energy=energy, analytic_Q=q_shape, analytic_Z=axial))
    with args.output.open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()

