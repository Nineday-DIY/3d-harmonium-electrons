"""Three-dimensional m=0 electron-pair waveguide at longitudinal threshold."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu


def mesh(end, first, length, cap):
    nodes = [0.0]
    while nodes[-1] < end:
        step = min(cap, first * (1 + nodes[-1] / length) ** 0.72)
        nodes.append(min(end, nodes[-1] + step))
    return np.asarray(nodes)


def stiffness(x, rho, width, order, cusp_radius, energy, derivative):
    """Bilinear shape functions after dividing out the Gaussian and optional cusp."""
    size = len(rho)
    first = (np.arange(len(x) - 1)[:, None] * size + np.arange(size - 1)).ravel()
    indices = first[:, None] + np.asarray([0, 1, size, size + 1])
    dx = np.diff(x).repeat(size - 1)
    dr = np.tile(np.diff(rho), len(x) - 1)
    x_left = x[:-1].repeat(size - 1)
    r_left = np.tile(rho[:-1], len(x) - 1)
    local = np.zeros((len(first), 4, 4))
    mass = np.zeros_like(local) if derivative else None
    gauss_points, gauss_weights = np.polynomial.legendre.leggauss(order)
    gauss_points = (gauss_points + 1) / 2
    gauss_weights /= 2
    for t, wt in zip(gauss_points, gauss_weights):
        xx = x_left + t * dx
        for s, ws in zip(gauss_points, gauss_weights):
            rr = r_left + s * dr
            value = np.array([(1 - t) * (1 - s), (1 - t) * s, t * (1 - s), t * s])
            grad_x = np.array([s - 1, -s, 1 - s, s])
            grad_r = np.array([t - 1, 1 - t, -t, t])
            distance = np.hypot(xx, rr)
            weight = wt * ws * dx * dr * rr * np.exp(-(rr / width) ** 2)
            potential = 1 / distance
            if cusp_radius:
                t2 = (distance / cusp_radius) ** 2
                decay = np.exp(-t2)
                cusp_derivative = (0.5 - t2) * decay
                cusp_second = distance / cusp_radius**2 * (2 * t2 - 3) * decay
                weight *= np.exp(distance * decay)
                potential = (
                    (-np.expm1(-t2) + 2 * t2 * decay) / distance
                    - cusp_second
                    - cusp_derivative**2
                    + 2 * rr**2 / (width**2 * distance) * cusp_derivative
                )
            local += (
                (weight / dx**2)[:, None, None] * np.outer(grad_x, grad_x)
                + (weight / dr**2)[:, None, None] * np.outer(grad_r, grad_r)
                + (weight * (potential - energy))[:, None, None] * np.outer(value, value)
            )
            if derivative:
                mass += weight[:, None, None] * np.outer(value, value)
    rows = np.repeat(indices, 4, axis=1)
    columns = np.tile(indices, (1, 4))
    n = len(x) * size
    entries = (rows.ravel(), columns.ravel())
    operator = coo_matrix((local.ravel(), entries), shape=(n, n)).tocsr()
    overlap = coo_matrix((mass.ravel(), entries), shape=(n, n)).tocsr() if derivative else None
    return operator, overlap


def boundary_solution(operator, overlap, nrho, odd):
    solution = np.zeros(operator.shape[0])
    solution[-nrho:] = 1.0
    first = nrho if odd else 0
    interior = slice(first, -nrho)
    block = operator[interior, interior].tocsc()
    scale = 1 / np.sqrt(block.diagonal())
    preconditioner = diags(scale, format="csc")
    rhs = -operator[interior, -nrho:] @ solution[-nrho:]
    factor = splu(preconditioner @ block @ preconditioner)
    solution[interior] = scale * factor.solve(scale * rhs)
    derivative = None
    if overlap is not None:
        derivative = np.zeros_like(solution)
        source = overlap[interior, :] @ solution
        derivative[interior] = scale * factor.solve(scale * source)
    return solution, derivative


def section_flux(operator, even, odd, size, index):
    """Discrete Green flux through a cut between two consecutive x node rows."""
    lower = slice(index * size, (index + 1) * size)
    upper = slice((index + 1) * size, (index + 2) * size)
    coupling = operator[lower, upper]
    return odd[lower] @ (coupling @ even[upper]) - even[lower] @ (coupling @ odd[upper])


def solve(width, refine, length, cutoff, order, cusp, energy=0.0, derivative=False):
    x_end = length if length is not None else max(18.0, 8.0 * width, 3 * (width**4 / 2) ** (1 / 3))
    rho_end = cutoff * width
    scale = min(1.0, width)
    x = mesh(x_end, refine * scale, scale / 4, 0.35 * max(1, width / 3) * refine / 0.04)
    rho = mesh(rho_end, refine * scale, scale / 4, 0.14 * width * refine / 0.04)
    operator, overlap = stiffness(x, rho, width, order, scale * cusp, energy, derivative)
    even, even_derivative = boundary_solution(operator, overlap, len(rho), False)
    odd, odd_derivative = boundary_solution(operator, overlap, len(rho), True)
    even_zero = even[0]
    boundary = section_flux(operator, even, odd, len(rho), 0)
    independent_cut = section_flux(operator, even, odd, len(rho), len(x) // 3)
    f = 4 * np.pi * boundary / even_zero**2
    result = {
        "w": width,
        "refine": refine,
        "x_end": x_end,
        "rho_end_over_w": cutoff,
        "quadrature": order,
        "cusp_radius": scale * cusp,
        "nx": len(x),
        "nrho": len(rho),
        "F": f,
        "even_origin": even_zero,
        "flux": boundary,
        "relative_discrete_flux_drift": abs(independent_cut / boundary - 1.0),
    }
    if energy:
        result["energy"] = energy
    if derivative:
        cross_derivative = (
            section_flux(operator, even_derivative, odd, len(rho), 0)
            + section_flux(operator, even, odd_derivative, len(rho), 0)
            - section_flux(overlap, even, odd, len(rho), 0)
        )
        result["energy_derivative_F"] = f * (cross_derivative / boundary - 2 * even_derivative[0] / even_zero)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--refine", nargs="+", type=float, default=[0.04])
    parser.add_argument("--length", type=float)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--order", type=int, default=5)
    parser.add_argument("--cusp", type=float, default=0.0, help="Cusp cutoff in units of min(1,w)")
    parser.add_argument("--energy", type=float, default=0.0, help="Shift away from threshold in Hartree units")
    parser.add_argument("--derivative", action="store_true", help="Compute sensitivity to the energy shift")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    for width in args.widths:
        for refine in args.refine:
            result = solve(width, refine, args.length, args.cutoff, args.order, args.cusp, args.energy, args.derivative)
            line = json.dumps(result)
            print(line, flush=True)
            if args.out:
                with args.out.open("a", encoding="utf-8") as output:
                    output.write(line + "\n")


if __name__ == "__main__":
    main()
