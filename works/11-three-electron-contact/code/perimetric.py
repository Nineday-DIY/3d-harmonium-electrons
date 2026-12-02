"""Three-electron symmetry sectors, perimetric finite elements and contact traces.

The trial function is exp(-phase/h) times a polynomial in the three
perimetric variables. The reciprocal weight on the test function keeps the
linear algebra from imposing a roundoff floor on the unweighted contact.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
import json
from math import factorial, pi, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import ive, logsumexp
from scipy.sparse.linalg import LinearOperator, eigs, splu


JACOBI = np.array([[1 / sqrt(2), -1 / sqrt(2), 0],
                   [1 / sqrt(6), 1 / sqrt(6), -2 / sqrt(6)]])
PAIRS = JACOBI[:, [1, 2, 0]] - JACOBI[:, [2, 0, 1]]
PAIRS_OUTER = np.einsum("ak,bk->kab", PAIRS, PAIRS)
R_TO_B = 0.5 - np.eye(3)
B_TO_R = np.ones((3, 3)) - np.eye(3)
PERMUTATIONS = list(permutations(range(3)))
TRANSFORMS = []
JACOBI_TRANSFORMS = []
for p in PERMUTATIONS:
    orthogonal = JACOBI @ np.eye(3)[list(p)].T @ JACOBI.T
    JACOBI_TRANSFORMS.append(orthogonal)
    TRANSFORMS.append(np.kron(orthogonal.T, orthogonal.T))
SPIN_INTERTWINER = JACOBI.T @ np.array([[0., 1.], [-1., 0.]])
A = 3 ** (1 / 3) / sqrt(2)
MINIMUM = 3 * A**2
NORM_FACTOR = 16 * pi**2 / (9 * sqrt(3))


def meshes(h, cutoff, level, strength, bessel):
    near = h * h if strength else 0.025
    knots = [0, near, 3 * near, 9 * near, 0.10, 0.21, 0.34, 0.49,
             0.62, 0.75, 0.88, 1.02, 1.18, 1.37, 1.60, 1.91, 2.32,
             2.8, 3.4, 4.2, 5., 6.2, cutoff]
    if strength and not bessel:
        knots.extend(x * near for x in (27, 81) if x * near < 0.1)
        if 243*near < 0.04:
            knots.append(243*near)
    base = [0.]
    for knot in sorted(set(knots)):
        if 0 < knot < cutoff and knot > base[-1] * 1.09:
            base.append(knot)
    if cutoff - base[-1] < 0.03:
        base.pop()
    base.append(cutoff)
    if level == "refined":
        for point in (0.43, 0.55, 0.68, 0.81, 0.95, 1.27, 1.49):
            if point < cutoff:
                base.append(point)
    elif level == "focused":
        for point in (27*near, 81*near, 1.27, 1.49):
            if point < cutoff and (point > 1 or point < 0.10):
                base.append(point)
        if 243*near < 0.04:
            base.append(243*near)
    return np.array(sorted(set(base)))


def gram_data(b):
    r = b @ B_TO_R
    gram = np.empty((*r.shape[:-1], 2, 2))
    gram[..., 0, 0] = r[..., 2]**2 / 2
    gram[..., 1, 1] = (r[..., 0]**2 + r[..., 1]**2 - gram[..., 0, 0]) / 3
    gram[..., 0, 1] = gram[..., 1, 0] = (r[..., 1]**2 - r[..., 0]**2) / (2 * sqrt(3))
    return gram, r


def lower_distance(q):
    u = np.clip(q/A, 1e-30, 1.)
    z = np.arcsinh(np.sqrt(u / 2))
    z_a = np.arcsinh(1 / sqrt(2))
    prefactor = A**2 * sqrt(2 / 3)
    distance = np.maximum(0., prefactor * (3 * (z_a - z) - np.sinh(2*z) + np.sinh(4*z)/4))
    derivative = -A * sqrt(2 / 3) * (1-u) * np.sqrt((u+2)/u)
    return distance, derivative


def bessel_correction(q, h, order):
    gamma = 1/sqrt(2)
    safe_q = np.maximum(q, 1e-30)
    argument = 2*np.sqrt(2*gamma*safe_q)/h
    bessel_value = ive(order, argument)
    correction = h * (order*np.log(argument/2) - np.log(bessel_value*factorial(order)))
    derivative = np.sqrt(2*gamma/safe_q) * (1 - ive(order+1, argument)/bessel_value)
    return correction, derivative


@lru_cache(maxsize=32)
def bessel_cap(h, order):
    def derivative(q):
        return lower_distance(q)[1] + bessel_correction(q, h, order)[1]

    cap = brentq(derivative, 1e-10, A)
    offset = lower_distance(cap)[0] + bessel_correction(cap, h, order)[0]
    return cap, offset


def phase_and_gradient(r, h, shift, bessel=0, fraction=1.):
    if (shift <= 0 and not bessel) or fraction == 0:
        return np.zeros(r.shape[:-1]), np.zeros_like(r)
    q = r / sqrt(2)
    if bessel:
        cap, offset = bessel_cap(h, bessel)
        capped = np.minimum(cap, q)
        distances, gradient = lower_distance(capped)
        correction, derivative = bessel_correction(capped, h, bessel)
        distances = np.maximum(0., distances + correction - offset)
        gradient = np.where(q < cap, np.minimum(0., gradient + derivative), 0.)
    else:
        distances, gradient = lower_distance(q + shift*h**2)
    scaled = distances / h
    denominator = logsumexp(scaled, axis=-1, keepdims=True)
    return fraction * h * (denominator[..., 0] - np.log(3)), fraction/sqrt(2) * (np.exp(scaled - denominator) * gradient) @ B_TO_R


def reference_element(order, quadrature):
    if order == 1:
        nodes = np.array([0., 1.])
    elif order == 2:
        nodes = np.array([0., 0.5, 1.])
    elif order in (3, 4):
        roots = np.polynomial.legendre.Legendre.basis(order).deriv().roots().real
        nodes = np.concatenate(([0.], (roots+1)/2, [1.]))
    else:
        raise ValueError("Element order must be 1, 2, 3 or 4")
    gauss, weights = leggauss(quadrature)
    gauss = (gauss + 1) / 2
    weights = weights / 2
    values, derivatives = lagrange(nodes, gauss)
    phi = np.einsum("ai,bj,ck->abcijk", values, values, values).reshape(quadrature**3, -1)
    grad = np.stack([
        np.einsum("ai,bj,ck->abcijk", derivatives, values, values).reshape(phi.shape),
        np.einsum("ai,bj,ck->abcijk", values, derivatives, values).reshape(phi.shape),
        np.einsum("ai,bj,ck->abcijk", values, values, derivatives).reshape(phi.shape),
    ], axis=2)
    local = np.array(list(np.ndindex(order+1, order+1, order+1)))
    qpos = np.array(list(np.ndindex(quadrature, quadrature, quadrature)))
    return nodes, local, gauss[qpos], np.prod(weights[qpos], axis=1), phi, grad


def lagrange(nodes, x):
    values = np.empty((x.size, nodes.size))
    derivatives = np.empty_like(values)
    for index, node in enumerate(nodes):
        others = np.delete(nodes, index)
        polynomial = np.polynomial.Polynomial.fromroots(others) / np.prod(node - others)
        values[:, index] = polynomial(x)
        derivatives[:, index] = polynomial.deriv()(x)
    return values, derivatives


def symmetries(n, sector):
    """At ordered b, keep only the stabilizer-invariant polynomial coefficients."""
    width = 1 if sector == "quartet" else 4
    maps = {}
    representatives = []
    count = 0
    for node in combinations_with_replacement(range(n-1), 3):
        orbit = [tuple(node[j] for j in p) for p in PERMUTATIONS]
        if width == 1:
            basis = np.ones((1, 1))
        else:
            stabilizer = [m for dest, m in zip(orbit, TRANSFORMS) if dest == node]
            projector = np.mean(stabilizer, axis=0)
            values, vectors = np.linalg.eigh(projector)
            basis = vectors[:, values > 0.5]
        ids = np.arange(count, count + basis.shape[1], dtype=np.int64)
        count += ids.size
        representatives.append((node, ids, basis))
        for dest, transform in zip(orbit, TRANSFORMS):
            maps[dest] = (ids, basis if width == 1 else transform @ basis)
    return count, maps, representatives


def cell_transform(nodes, maps, width):
    blocks = [maps.get(tuple(node)) for node in nodes]
    all_ids = np.unique(np.concatenate([block[0] for block in blocks if block is not None]))
    transform = np.zeros((len(nodes)*width, all_ids.size))
    for i, block in enumerate(blocks):
        if block is not None:
            ids, coefficients = block
            transform[i*width:(i+1)*width, np.searchsorted(all_ids, ids)] = coefficients
    return all_ids, transform


def scalar_local(phi, dplus, dminus, metric, weight, potential, h):
    flux = np.einsum("qij,qkj->qki", metric, dminus, optimize=True)
    plus_rows = (dplus * weight[:, None, None]).transpose(0, 2, 1).reshape(-1, phi.shape[1])
    minus_rows = flux.transpose(0, 2, 1).reshape(-1, phi.shape[1])
    kinetic = plus_rows.T @ minus_rows
    mass = phi.T @ (weight[:, None] * phi)
    potential_matrix = phi.T @ ((weight * potential)[:, None] * phi)
    return h**2 / 2 * kinetic + potential_matrix, mass


def doublet_local(phi, dplus, dminus, gram, gc, metric, weight, potential, h):
    size = phi.shape[1]
    kinetic = np.empty((size, 2, size, 2))
    mass = np.empty_like(kinetic)
    pot = np.empty_like(kinetic)
    flux = np.einsum("qij,qkj->qki", metric, dminus, optimize=True)
    plus_rows = dplus.transpose(0, 2, 1).reshape(-1, size)
    for j in range(2):
        for k in range(2):
            weighted = gram[:, j, k] * weight
            block_mass = phi.T @ (weighted[:, None] * phi)
            block_pot = phi.T @ ((weighted * potential)[:, None] * phi)
            flux_rows = (flux * weighted[:, None, None]).transpose(0, 2, 1).reshape(-1, size)
            cross_plus = np.einsum("qln,qn->ql", dplus, gc[:, :, j, k], optimize=True)
            cross_minus = np.einsum("qln,qn->ql", dminus, gc[:, :, k, j], optimize=True)
            block_kinetic = plus_rows.T @ flux_rows
            block_kinetic += phi.T @ (weight[:, None] * cross_minus)
            block_kinetic += cross_plus.T @ (weight[:, None] * phi)
            if j == k:
                block_kinetic += 3 * phi.T @ (weight[:, None] * phi)
            kinetic[:, j, :, k] = block_kinetic
            mass[:, j, :, k] = block_mass
            pot[:, j, :, k] = block_pot
    shape = (2*size, 2*size)
    return (h*h*kinetic/2 + pot).reshape(shape), mass.reshape(shape)


def cell_data(low, width, bq, qweights, h, strength, shift, bessel, fraction, multiplicity):
    gram, r = gram_data(low + width * bq)
    rweight = np.prod(r, axis=1) * np.prod(width) * qweights * multiplicity
    c = np.einsum("lk,kij,qk->qlij", R_TO_B, PAIRS_OUTER, 1/r, optimize=True)
    gc = np.einsum("qij,qljk->qlik", gram, c, optimize=True)
    metric = np.einsum("qlij,qmji->qlm", c, gc, optimize=True)
    potential = np.trace(gram, axis1=1, axis2=2)/2 + strength * np.sum(1/r, axis=1)
    phase, dphase = phase_and_gradient(r, h, shift, bessel, fraction)
    return gram, gc, metric, rweight, potential, phase, dphase


def multiplicity(element):
    factor = 6
    for i in set(element):
        factor //= factorial(element.count(i))
    return factor


def assemble(knots, sector, order, quad, h, strength, shift, bessel, fraction):
    nodes, local, bq, qweights, phi, grad = reference_element(order, quad)
    n = order * (len(knots) - 1) + 1
    ndof, maps, representatives = symmetries(n, sector)
    hamiltonian = sparse.csr_matrix((ndof, ndof))
    overlap = sparse.csr_matrix((ndof, ndof))
    rows, cols, hblocks, mblocks = [], [], [], []
    queued = 0
    cell_count = 0
    for cell in combinations_with_replacement(range(len(knots)-1), 3):
        indices = np.array(cell)
        physical = indices * order + local
        coefficient_width = 1 if sector == "quartet" else 4
        ids, change = cell_transform(physical, maps, coefficient_width)
        if ids.size == 0:
            continue
        low = knots[indices]
        width = knots[indices+1] - low
        gram, gc, metric, weight, potential, _, dphase = cell_data(low, width, bq, qweights, h, strength, shift, bessel, fraction, multiplicity(cell))
        dv = phi[:, :, None] * (dphase / h)[:, None, :]
        dphi = grad / width
        dplus, dminus = dphi + dv, dphi - dv
        if sector == "quartet":
            det = np.linalg.det(gram)
            element_h, element_m = scalar_local(phi, dplus, dminus, metric, weight * det, potential, h)
            element_h = change.T @ element_h @ change
            element_m = change.T @ element_m @ change
        else:
            element_h, element_m = doublet_local(phi, dplus, dminus, gram, gc, metric, weight, potential, h)
            change = change.reshape(-1, 2, ids.size)
            element_h = sum(change[:, j, :].T @ element_h @ change[:, j, :] for j in range(2))
            element_m = sum(change[:, j, :].T @ element_m @ change[:, j, :] for j in range(2))
        rows.append(np.repeat(ids, ids.size))
        cols.append(np.tile(ids, ids.size))
        hblocks.append(element_h.ravel())
        mblocks.append(element_m.ravel())
        queued += ids.size**2
        cell_count += 1
        if queued > 1_000_000:
            coord = np.concatenate(rows), np.concatenate(cols)
            hamiltonian += sparse.coo_matrix((np.concatenate(hblocks), coord), shape=hamiltonian.shape).tocsr()
            overlap += sparse.coo_matrix((np.concatenate(mblocks), coord), shape=overlap.shape).tocsr()
            rows, cols, hblocks, mblocks = [], [], [], []
            queued = 0
    if rows:
        coord = np.concatenate(rows), np.concatenate(cols)
        hamiltonian += sparse.coo_matrix((np.concatenate(hblocks), coord), shape=hamiltonian.shape).tocsr()
        overlap += sparse.coo_matrix((np.concatenate(mblocks), coord), shape=overlap.shape).tocsr()
    positions = (knots[:-1, None] + np.diff(knots)[:, None] * nodes[None, :-1]).ravel()
    return hamiltonian.tocsr(), overlap.tocsr(), positions, maps, representatives, cell_count


def nested_order(representatives, degree):
    """Split the perimetric element grid along shared nodal planes."""
    coordinates = np.array([node for node, _, _ in representatives])

    def split(indices):
        if indices.size < 32:
            return indices
        values = coordinates[indices]
        axes = np.argsort(-np.ptp(values, axis=0))
        for axis in axes:
            along = values[:, axis]
            middle = (int(np.median(along)) // degree) * degree
            if middle <= along.min():
                middle += degree
            if middle < along.max():
                return np.concatenate([split(indices[along < middle]), split(indices[along > middle]),
                                       split(indices[along == middle])])
        return indices

    return np.concatenate([representatives[i][1] for i in split(np.arange(len(coordinates)))])


def eigenvectors(hamiltonian, overlap, positions, representatives, sector, h, strength, degree, ordering):
    sigma = MINIMUM - 0.1*h if strength else (3.5 if sector == "doublet" else 4.5)*h
    diag = 1 / np.sqrt(overlap.diagonal())
    scaling = sparse.diags(diag)
    mass = (scaling @ overlap @ scaling).tocsr()
    energy_matrix = (scaling @ hamiltonian @ scaling).tocsr()
    seed = np.zeros(diag.size)
    shape = np.array([1.]) if sector == "quartet" else np.eye(2).ravel()
    center = A/sqrt(2) if strength else 0.
    for node, ids, basis in representatives:
        displacement = positions[list(node)] - center
        seed[ids] = (basis.T @ shape) * np.exp(-np.dot(displacement, displacement)/(2*h))
    seed /= diag
    started = perf_counter()
    if ordering == "nested":
        reorder = nested_order(representatives, degree)
        mass = mass[reorder, :][:, reorder].tocsr()
        energy_matrix = energy_matrix[reorder, :][:, reorder].tocsr()
        seed = seed[reorder]
    else:
        reorder = np.arange(diag.size)
    specification = "NATURAL" if ordering == "nested" else "MMD_AT_PLUS_A"
    lu = splu((energy_matrix - sigma * mass).tocsc(), permc_spec=specification, diag_pivot_thresh=0.01)
    factor_seconds = perf_counter() - started
    operator = LinearOperator(mass.shape, matvec=lambda v: lu.solve(mass @ v), dtype=np.float64)
    inverse_evals, evecs = eigs(operator, k=3, which="LM", v0=seed, tol=2e-11, maxiter=500)
    evals = sigma + 1 / inverse_evals
    order_evals = np.argsort(evals.real)
    lowest = order_evals[0]
    if abs(evals[lowest].imag) > 1e-8:
        raise ArithmeticError(f"Lowest eigenvalue is complex: {evals}")
    v = evecs[:, lowest].real.copy()
    for _ in range(2):
        v = operator @ v
        v /= np.max(np.abs(v))
    energy = float(evals[lowest].real)
    numerator = np.linalg.norm(energy_matrix @ v - energy * (mass @ v))
    residual = numerator / np.linalg.norm(mass @ v)
    original_v = np.empty_like(v)
    original_v[reorder] = v
    return energy, evals[order_evals], original_v*diag, residual, factor_seconds


def nodal_values(shape, maps, vector, width):
    blocks = []
    for node in shape:
        block = maps.get(tuple(node))
        if block is None:
            blocks.append(np.zeros(width))
        else:
            ids, coefficients = block
            blocks.append(coefficients @ vector[ids])
    return np.array(blocks)


def shape_interpolator(knots, order, maps, vector, width):
    nodes, local, _, _, _, _ = reference_element(order, 4)

    def interpolate(b):
        cell = np.searchsorted(knots, b, side="right")-1
        if np.any(cell >= len(knots)-1):
            return np.zeros(width)
        coordinates = (b-knots[cell]) / (knots[cell+1]-knots[cell])
        basis = lagrange(nodes, coordinates)[0]
        tensor = np.prod(basis[np.arange(3), local], axis=1)
        return tensor @ nodal_values(cell*order+local, maps, vector, width)

    return interpolate


def physical_norm(knots, sector, order, quad, h, shift, bessel, fraction, maps, vector):
    _, local, bq, qweights, phi, _ = reference_element(order, quad)
    width = 1 if sector == "quartet" else 4
    integral = 0.
    for cell in combinations_with_replacement(range(len(knots)-1), 3):
        indices = np.array(cell)
        low = knots[indices]
        delta = knots[indices+1] - low
        gram, r = gram_data(low + delta * bq)
        reduced_coefficients = phi @ nodal_values(indices*order + local, maps, vector, width)
        phase, _ = phase_and_gradient(r, h, shift, bessel, fraction)
        point_weight = np.prod(r, axis=1) * np.exp(-2*phase/h) * qweights
        if sector == "quartet":
            density = np.linalg.det(gram) * reduced_coefficients[:, 0]**2
        else:
            reduced_coefficients = reduced_coefficients.reshape(-1, 2, 2)
            density = np.einsum("qij,qia,qja->q", gram, reduced_coefficients, reduced_coefficients, optimize=True)
        integral += np.dot(point_weight, density) * np.prod(delta) * multiplicity(cell)
    return NORM_FACTOR * integral


def contact(knots, sector, order, h, shift, bessel, fraction, maps, vector, norm):
    nodes, _, _, _, _, _ = reference_element(order, 4)
    gauss, weights = leggauss(14)
    gauss = (1 + gauss)/2
    weights = weights/2
    interp, _ = lagrange(nodes, gauss)
    is_quartet = sector == "quartet"
    log_integrand = []
    signs = []
    for i, (low, high) in enumerate(zip(knots[:-1], knots[1:])):
        ids = [(0, 0, i*order + j) for j in range(order+1)]
        coeff = nodal_values(ids, maps, vector, 1 if is_quartet else 4)[:, -1]
        wk = low + (high-low)*gauss
        s = sqrt(2/3) * wk
        r = np.column_stack([wk, wk, np.zeros_like(wk)])
        phase, _ = phase_and_gradient(r, h, shift, bessel, fraction)
        sample = interp @ coeff
        with np.errstate(divide="ignore"):
            log_integrand.extend(2*np.log(np.abs(sample)) + 4*np.log(s) - 2*phase/h + np.log(weights*(high-low)*sqrt(2/3)))
        signs.extend(np.sign(sample))
    log_I = float(logsumexp(log_integrand)) - np.log(norm)
    integrated = log_I + np.log(8*pi/3 if is_quartet else 4*pi/3)
    if is_quartet:
        observable = integrated + 2.5*np.log(h) - 2.5*np.log(2)
    else:
        observable = integrated + 1.5*np.log(h) + np.log(3) - 1.5*np.log(2)
    fractions = np.exp(np.array(log_integrand) - logsumexp(log_integrand))
    signed_fraction = float(np.dot(fractions, signs))
    return float(observable), float(integrated), signed_fraction


def symmetry_residual(positions, maps, representatives, vector):
    error = 0.
    scale = 0.
    for node, ids, basis in representatives:
        old = basis @ vector[ids]
        scale = max(np.linalg.norm(old), scale)
        for p, transform in zip(PERMUTATIONS, TRANSFORMS):
            dest = tuple(node[i] for i in p)
            dest_ids, dest_map = maps[dest]
            target = old if basis.shape[0] == 1 else transform @ old
            error = max(error, np.linalg.norm(dest_map @ vector[dest_ids] - target))
    return float(error/scale)


def physical_permutation_check(knots, sector, order, maps, vector):
    width = 4 if sector == "doublet" else 1
    interpolate = shape_interpolator(knots, order, maps, vector, width)

    def physical_value(b, frame):
        coefficients = interpolate(b)
        if sector == "doublet":
            return frame @ coefficients.reshape(2, 2) @ SPIN_INTERTWINER.T
        return np.cross(frame[:, 0], frame[:, 1]) * coefficients[0]

    residual = 0.
    spin_raising = 0.
    for b in (np.array([0.713, 1.236, 0.283]), np.array([0.005, 0.002, 1.35]),
              np.array([0.93, 0.55, 0.49])):
        if np.max(b) >= knots[-1]:
            b *= 0.9*knots[-1]/np.max(b)
        gram, _ = gram_data(b)
        frame = np.vstack([np.linalg.cholesky(gram).T, np.zeros(2)])
        value = physical_value(b, frame)
        scale = np.linalg.norm(value)
        for perm, orthogonal in zip(PERMUTATIONS, JACOBI_TRANSFORMS):
            new = physical_value(b[list(perm)], frame @ orthogonal)
            target = np.linalg.det(orthogonal) * (value[:, list(perm)] if width == 4 else value)
            residual = max(residual, np.linalg.norm(new-target)/scale)
        if width == 4:
            spin_raising = max(spin_raising, np.linalg.norm(value.sum(axis=1))/scale)
    return float(residual), float(spin_raising)


def small_ball(knots, sector, order, h, shift, bessel, fraction, maps, vector, norm):
    quartet = sector == "quartet"
    width = 1 if quartet else 4
    interpolate = shape_interpolator(knots, order, maps, vector, width)
    c, wc = leggauss(8)
    wc *= 0.75*(1-c*c) if quartet else 0.5
    outer_q, outer_w = leggauss(8)
    degree = 3 if quartet else 1
    out = []
    for scaled_radius in (0.22, 0.50, 1.0, 2.0):
        q = scaled_radius*h*h
        argument = 2*np.sqrt(2*q/sqrt(2))/h
        log_inner = (np.log(ive(degree, argument)) + argument
                     + degree*np.log(2/argument) + np.log(factorial(degree)))
        integral = 0.
        for low, high in zip(knots[:-1], knots[1:]):
            for position, w in zip(low+(high-low)*(outer_q+1)/2, outer_w):
                s = sqrt(2/3)*position
                common = q*q/2 + 1.5*s*s
                offset = sqrt(3)*q*s*c
                r = np.column_stack([np.sqrt(common-offset), np.sqrt(common+offset), np.full(c.shape, sqrt(2)*q)])
                b = r@R_TO_B
                coefficients = np.array([interpolate(point) for point in b])
                phase, _ = phase_and_gradient(r, h, shift, bessel, fraction)
                if quartet:
                    sample = coefficients[:, 0]
                else:
                    sample = coefficients[:, 3] + q*c*coefficients[:, 1]/s
                averaged = np.dot(wc, sample*np.exp(-phase/h-log_inner))
                integral += s**4 * averaged**2 * w * (high-low)*sqrt(2/3)/2
        log_I = np.log(integral/norm) + np.log(8*pi/3 if quartet else 4*pi/3)
        out.append(dict(q_over_h2=scaled_radius, log_single_pair_jacobi_integral=float(log_I)))
    return out


def run(args, t, sector):
    strength = 0 if args.free else 1
    h = 1 if args.free else 1/t
    shift = args.shift if strength else 0.
    bessel = (1 if sector == "doublet" else 3) if strength and args.bessel else 0
    knots = meshes(h, args.cutoff, args.level, strength, bessel)
    started = perf_counter()
    hamiltonian, mass, positions, maps, reps, cells = assemble(knots, sector, args.order, args.quad, h, strength, shift, bessel, args.fraction)
    assembly_seconds = perf_counter() - started
    print(f"{sector} t={t:g}: {hamiltonian.shape[0]} DOFs, {hamiltonian.nnz} entries, assembly {assembly_seconds:.1f} s", flush=True)
    energy, candidates, v, residual, factor_seconds = eigenvectors(hamiltonian, mass, positions, reps, sector, h, strength, args.order, args.ordering)
    norm = physical_norm(knots, sector, args.order, args.quad, h, shift, bessel, args.fraction, maps, v)
    logged, log_integral, signed_fraction = contact(knots, sector, args.order, h, shift, bessel, args.fraction, maps, v, norm)
    antisymmetry = hamiltonian-hamiltonian.T
    exchange, raising = physical_permutation_check(knots, sector, args.order, maps, v)
    result = dict(t=t, h=h, strength=strength, sector=sector, E=energy,
                spectrum=[[float(e.real), float(e.imag)] for e in candidates], phase_shift=shift, bessel_order=bessel, phase_fraction=args.fraction,
                log_observable=logged, log_single_pair_jacobi_integral=log_integral,
                action_proxy=-h*logged, trace_signed_fraction=signed_fraction,
                permutation_residual=symmetry_residual(positions, maps, reps, v),
                physical_exchange_residual=exchange, spin_raising_residual=raising,
                scaled_algebraic_residual=float(residual), physical_norm=float(norm),
                transpose_defect=float(np.max(np.abs(antisymmetry.data)) / np.max(np.abs(hamiltonian.data))) if antisymmetry.nnz else 0.,
                mesh=knots.tolist(), degree=args.order, quadrature=args.quad, cells=cells, ordering=args.ordering,
                dof=hamiltonian.shape[0], nnz=hamiltonian.nnz,
                assembly_seconds=assembly_seconds, factor_seconds=factor_seconds,
                elapsed_seconds=perf_counter()-started)
    if args.small_ball and strength:
        result["small_ball"] = small_ball(knots, sector, args.order, h, shift, bessel, args.fraction, maps, v, norm)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t", type=float, nargs="+", default=[8.])
    parser.add_argument("--sector", choices=("both", "doublet", "quartet"), default="both")
    parser.add_argument("--order", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--quad", type=int, default=4)
    parser.add_argument("--ordering", choices=("mmd", "nested"), default="mmd")
    parser.add_argument("--level", choices=("base", "refined", "focused"), default="base")
    parser.add_argument("--cutoff", type=float, default=2.8)
    parser.add_argument("--shift", type=float, default=0.5, help="Coulomb-layer phase shift in h^2 units. Use 0 for no phase weight.")
    parser.add_argument("--bessel", action="store_true", help="Use the exact normal Coulomb solution in the phase weight.")
    parser.add_argument("--fraction", type=float, default=0.9, help="Fraction of the exponential weight; use 0 to solve unweighted.")
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--small-ball", action="store_true", help="Compare the trace with its normal Bessel extrapolation from finite relative radii.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("--fraction must be between 0 and 1")
    results = []
    sectors = ("doublet", "quartet") if args.sector == "both" else (args.sector,)
    for sector in sectors:
        for t in args.t:
            result = run(args, t, sector)
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                staging = args.out.with_suffix(args.out.suffix + ".tmp")
                staging.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
                staging.replace(args.out)


if __name__ == "__main__":
    main()
