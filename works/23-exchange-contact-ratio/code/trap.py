"""Finite harmonic trap with the full three-dimensional pair interaction."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import norm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import roots_legendre
from numpy.polynomial import Polynomial

MATCHING_FRACTION = 0.45


def element_degree(degree):
    global DEGREE, NODES, POLYNOMIALS, DERIVATIVES
    DEGREE = degree
    NODES = np.linspace(0.0, 1.0, DEGREE + 1)
    POLYNOMIALS = [
        Polynomial.fromroots(np.delete(NODES, index))
        / np.prod(NODES[index] - np.delete(NODES, index))
        for index in range(DEGREE + 1)
    ]
    DERIVATIVES = [poly.deriv() for poly in POLYNOMIALS]


element_degree(3)


def shape(points, derivative=False):
    polynomials = DERIVATIVES if derivative else POLYNOMIALS
    return np.stack([poly(points) for poly in polynomials], axis=-1)


def gauss(order):
    nodes, weights = roots_legendre(order)
    return (nodes + 1) / 2, weights / 2


def nodes_to_edge(edge, scale, step):
    end = np.arcsinh(edge / scale)
    return scale * np.sinh(np.linspace(0.0, end, int(np.ceil(end / step)) + 1))


def cusp(radius, coupling):
    return np.exp(coupling * radius / (2 * (1 + radius)))


def build(width, distance, spacing, tail, order, coupling):
    x_end = distance + tail * (2 * distance**3 / 3) ** 0.25
    x_edges = nodes_to_edge(x_end, 0.55, 0.19 * spacing)
    y_edges = nodes_to_edge(tail, 0.75, 0.16 * spacing)
    nx = DEGREE * (len(x_edges) - 1) + 1
    ny = DEGREE * (len(y_edges) - 1) + 1
    local_size = (DEGREE + 1)**2
    cells = (len(x_edges) - 1) * (len(y_edges) - 1)
    block_shape = (cells, local_size, local_size)
    index_type = np.int32 if nx * ny <= np.iinfo(np.int32).max else np.int64
    all_rows = np.empty(block_shape, dtype=index_type)
    all_cols = np.empty(block_shape, dtype=index_type)
    masses = np.empty(block_shape)
    stiffnesses = np.empty(block_shape)
    offsets = np.arange(DEGREE + 1)
    q, weight = gauss(order)
    regular_x, regular_y = np.meshgrid(q, q, indexing="ij")
    regular_w = np.outer(weight, weight)

    # Two Duffy triangles cover the single cell whose corner lies at the cusp.
    singular_x = np.concatenate([regular_x.ravel(), (regular_x * regular_y).ravel()])
    singular_y = np.concatenate([(regular_x * regular_y).ravel(), regular_x.ravel()])
    singular_w = np.tile((regular_w * regular_x).ravel(), 2)

    def reference_shape(u, v, weights):
        sx, sy = shape(u), shape(v)
        phi = (sx[:, :, None] * sy[:, None, :]).reshape(len(u), local_size)
        dx_phi = (shape(u, True)[:, :, None] * sy[:, None, :]).reshape(phi.shape)
        dy_phi = (sx[:, :, None] * shape(v, True)[:, None, :]).reshape(phi.shape)
        return u, v, weights, phi, dx_phi, dy_phi

    regular = reference_shape(regular_x.ravel(), regular_y.ravel(), regular_w.ravel())
    singular = reference_shape(singular_x, singular_y, singular_w)
    for i, (x0, x1) in enumerate(zip(x_edges[:-1], x_edges[1:])):
        dx = x1 - x0
        for j, (y0, y1) in enumerate(zip(y_edges[:-1], y_edges[1:])):
            dy = y1 - y0
            cell = i * (len(y_edges) - 1) + j
            u, v, weights, phi, dx_phi, dy_phi = singular if cell == 0 else regular
            x, y = x0 + dx * u, y0 + dy * v
            radius = np.hypot(x, width * y)
            density = weights * dx * dy * y * cusp(radius, coupling) ** 2
            potential = (
                (y**2 - 2) / width**2 + x**2 / (2 * distance**3)
                + coupling * (2 + radius) / (1 + radius)**2
                + coupling / (1 + radius)**3
                - (coupling / (2 * (1 + radius)**2))**2
            )
            gx = dx_phi / dx
            gy = dy_phi / (width * dy)
            masses[cell] = phi.T @ (density[:, None] * phi)
            stiffnesses[cell] = (
                gx.T @ (density[:, None] * gx) + gy.T @ (density[:, None] * gy)
                + phi.T @ ((density * potential)[:, None] * phi)
            )
            xi = i * DEGREE + offsets
            yj = j * DEGREE + offsets
            index = (ny * xi[:, None] + yj[None, :]).ravel()
            all_rows[cell] = index[:, None]
            all_cols[cell] = index[None, :]
    indices = (all_rows.ravel(), all_cols.ravel())
    mass = coo_matrix((masses.ravel(), indices), shape=(nx * ny, nx * ny)).tocsr()
    stiffness = coo_matrix((stiffnesses.ravel(), indices), shape=mass.shape).tocsr()
    return x_edges, y_edges, nx, ny, mass, stiffness


def eigenstate(mass, stiffness, nx, ny, odd):
    grid = np.arange(nx * ny).reshape(nx, ny)
    dofs = grid[int(odd):-1, :-1].ravel()
    energy, eigenvectors = eigsh(
        stiffness[dofs][:, dofs], k=1, M=mass[dofs][:, dofs],
        sigma=-0.02, which="LM", tol=2e-12, v0=np.ones(len(dofs)),
    )
    coefficients = np.zeros(nx * ny)
    eigenvector = eigenvectors[:, 0]
    coefficients[dofs] = np.sign(np.sum(eigenvector)) * eigenvector
    return energy.item(), coefficients.reshape(nx, ny)


def continue_into_barrier(coefficients, energy, mass, stiffness, matching_index, odd):
    nx, ny = coefficients.shape
    nodes = np.arange(nx * ny).reshape(nx, ny)
    interior = nodes[int(odd):matching_index, :-1].ravel()
    exterior = nodes[matching_index, :-1]
    shifted = stiffness - energy * mass
    updated = coefficients.copy()
    updated.flat[interior] = spsolve(
        shifted[interior][:, interior], -shifted[interior][:, exterior] @ coefficients[matching_index, :-1],
    )
    return updated


def matching_index(x_edges, distance, fraction):
    return int(np.argmin(abs(x_edges - fraction * distance)))


def solve_even(width, distance, spacing=1.0, tail=7.5, order=14, coupling=1.0):
    started = perf_counter()
    x, y, nx, ny, mass, stiffness = build(width, distance, spacing, tail, order, coupling)
    assembly_done = perf_counter()
    energy, even = eigenstate(mass, stiffness, nx, ny, False)
    residual = ((stiffness - energy * mass) @ even.ravel()).reshape(nx, ny)[:-1, :-1]
    residual_norm = float(norm(residual))
    eigenstate_done = perf_counter()
    section = matching_index(x, distance, MATCHING_FRACTION)
    barrier = continue_into_barrier(even, energy, mass, stiffness, DEGREE * section, False)
    result = dict(energy=energy, contact=barrier[0, 0]**2 / (4 * np.pi * width**2),
                  section=float(x[section]), dofs=nx*ny, residual_norm=residual_norm)
    timings = dict(assembly_seconds=assembly_done - started,
                   even_seconds=eigenstate_done - assembly_done,
                   barrier_seconds=perf_counter() - eigenstate_done)
    return result, (x, y, barrier), timings


def evaluate(x, y, x_edges, y_edges, coefficients):
    i = np.minimum(np.searchsorted(x_edges, x, side="right") - 1, len(x_edges) - 2)
    j = np.minimum(np.searchsorted(y_edges, y, side="right") - 1, len(y_edges) - 2)
    u = (x - x_edges[i]) / (x_edges[i+1] - x_edges[i])
    v = (y - y_edges[j]) / (y_edges[j+1] - y_edges[j])
    offsets = np.arange(DEGREE + 1)
    local = coefficients[DEGREE * i[..., None, None] + offsets[:, None],
                         DEGREE * j[..., None, None] + offsets]
    return np.einsum("...i,...ij,...j->...", shape(u), local, shape(v))


def contacts_from_shells(x_edges, y_edges, even, width, coupling):
    # Spherical angular quadrature tests finite-radius pair density away from the vertex.
    u, weight = gauss(36)
    radii = min(x_edges[1], width * y_edges[1]) * np.array([0.45, 0.70, 0.90, 1.20, 1.55, 2.0])
    x = radii[:, None] * u
    y = radii[:, None] * np.sqrt(1 - u**2) / width
    physical = cusp(radii[:, None], coupling) * evaluate(x, y, x_edges, y_edges, even)
    values = (physical**2 @ weight) / (4 * np.pi * width**2)
    removed_cusp = values / (1 + coupling * radii)
    powers = np.column_stack([np.ones(len(radii)), radii**2, radii**3])
    fitted, *_ = np.linalg.lstsq(powers, removed_cusp, rcond=None)
    return fitted[0], [[float(r), float(g)] for r, g in zip(radii, values)]


def measure(width, distance, spacing=1.0, tail=7.5, order=14, coupling=1.0):
    x, y, nx, ny, mass, stiffness = build(width, distance, spacing, tail, order, coupling)
    e_even, even = eigenstate(mass, stiffness, nx, ny, False)
    e_odd, odd = eigenstate(mass, stiffness, nx, ny, True)
    overlap = even.ravel() @ (mass @ odd.ravel())
    residuals = []
    for energy, coefficients, skip in [(e_even, even, 0), (e_odd, odd, 1)]:
        residual = ((stiffness - energy * mass) @ coefficients.ravel()).reshape(nx, ny)
        residuals.append(float(norm(residual[skip:-1, :-1])))

    measurements = []
    for fraction in (0.35, MATCHING_FRACTION, 0.55):
        idx = matching_index(x, distance, fraction)
        barrier_even = continue_into_barrier(even, e_even, mass, stiffness, DEGREE * idx, False)
        if fraction == MATCHING_FRACTION:
            main_even = barrier_even
        barrier_odd = continue_into_barrier(odd, e_odd, mass, stiffness, DEGREE * idx, True)
        boundary_flux = (stiffness - e_odd * mass)[:ny] @ barrier_odd.ravel()
        gap_weak = -barrier_even[0] @ boundary_flux / overlap
        dq = shape(0.0, True) / x[1]
        normal_derivative = dq @ barrier_odd[:DEGREE+1]
        t, wt = gauss(20)
        ys = y[:-1, None] + np.diff(y)[:, None] * t
        local_dofs = DEGREE * np.arange(len(y)-1)[:, None] + np.arange(DEGREE+1)
        even_trace = barrier_even[0, local_dofs] @ shape(t).T
        odd_derivative = normal_derivative[local_dofs] @ shape(t).T
        gap_strong = np.sum(
            even_trace * odd_derivative * cusp(width * ys, coupling)**2
            * ys * np.diff(y)[:, None] * wt
        ) / overlap
        contact = barrier_even[0, 0]**2 / (4 * np.pi * width**2)
        contact_shell, shells = contacts_from_shells(x, y, barrier_even, width, coupling)
        measurements.append(dict(section=float(x[idx]), gap_weak=float(gap_weak),
                                 gap_strong=float(gap_strong), contact=float(contact),
                                 contact_shell=float(contact_shell), shells=shells))

    main = measurements[1]
    results = dict(width=width, distance=distance, spacing=spacing, tail=tail, order=order,
                   coupling=coupling, degree=DEGREE, dofs=nx*ny, energies=[e_even, e_odd],
                   subtraction=e_odd-e_even, half_space_overlap=overlap,
                   residual_norm=residuals, gap=main["gap_weak"], contact=main["contact"],
                   ratio=main["gap_weak"]/main["contact"], matching=measurements)
    return results, (x, y, main_even)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--distance", type=float, nargs="+", default=[16.0, 32.0, 64.0])
    parser.add_argument("--spacing", type=float, nargs="+", default=[1.0, 0.75, 0.56])
    parser.add_argument("--tail", type=float, default=7.5)
    parser.add_argument("--order", type=int, default=14)
    parser.add_argument("--degree", type=int, default=3, choices=[3, 5, 6])
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    element_degree(args.degree)
    output = []
    for width in args.width:
        for distance in args.distance:
            for spacing in args.spacing:
                result, _ = measure(width, distance, spacing, args.tail, args.order, float(not args.free))
                if args.free:
                    length = (2 * distance**3)**0.25
                    result["exact"] = dict(gap=2/length**2, contact=1/(np.pi**1.5*width**2*length))
                output.append(result)
                print(json.dumps(result), flush=True)
    if args.output:
        args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output), encoding="utf-8")


if __name__ == "__main__":
    main()
