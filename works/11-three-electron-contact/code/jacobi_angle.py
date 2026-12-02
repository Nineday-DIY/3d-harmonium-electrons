"""Independent tensor finite elements in |q|, |s| and cos(angle)."""

import argparse
from itertools import product
import json
from math import pi

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import ive
from scipy.stats import qmc

CORNER = np.array(list(product((0, 1), repeat=3)))
PAIR = np.array([[np.sqrt(2), 0], [-1/np.sqrt(2), np.sqrt(1.5)],
                 [-1/np.sqrt(2), -np.sqrt(1.5)]])
A = 3**(1/3)/np.sqrt(2)


def geometry(points):
    q, s, z = np.moveaxis(points, -1, 0)
    cross = q*s*z
    gram = np.stack((q*q, cross, cross, s*s), axis=-1).reshape(q.shape+(2, 2))
    coulomb = (1/(np.sqrt(2)*q)
               + 1/np.sqrt((q*q+3*s*s)/2-np.sqrt(3)*cross)
               + 1/np.sqrt((q*q+3*s*s)/2+np.sqrt(3)*cross))
    return q, s, z, gram, coulomb


def maps(sizes, doublet, free_q_wall=False, inner_s_wall=False):
    """Impose outer walls, even/odd reflection, and regular axis traces."""
    full = np.full(sizes+((2,) if doublet else (1,)), -1, dtype=int)
    counter = 0
    for i, j in product(range(sizes[0]-int(not free_q_wall)),
                        range(int(inner_s_wall), sizes[1]-1)):
        for k in range(sizes[2]):
            if i == 0 or j == 0:
                if k == 0:
                    full[i, j, :, -1] = counter
                    counter += 1
            else:
                full[i, j, k, -1] = counter
                counter += 1
                if doublet and k > 0:
                    full[i, j, k, 0] = counter
                    counter += 1
    return full, counter


def quadrature_rule(order):
    x, w = leggauss(order)
    x, w = (x+1)/2, w/2
    rule = np.array(list(product(range(order), repeat=3)))
    point, weight = x[rule], w[rule].prod(axis=-1)
    factors = np.where(CORNER[None, :, :], point[:, None], 1-point[:, None])
    basis = factors.prod(axis=-1)
    grad = basis[..., None]/factors*(2*CORNER-1)
    return point, weight, basis, grad


class RadialEnvelope:
    """Use a regular Coulomb envelope to resolve trial functions inside a cell."""

    def __init__(self, h, doublet, strength):
        self.strength = strength
        self.h = h
        self.order = 1 if doublet else 3
        source = np.linspace(0, np.sqrt(A), 4097)**2
        slope = self.slope(source)
        self.grid = source
        self.value = cumulative_trapezoid(slope, source, initial=0)

    def slope(self, q):
        h, k = self.h, 1/np.sqrt(2)
        r = np.sqrt(2)*q
        ratio = np.maximum(0, 1+r**3/6-r*(3**(2/3)/2))
        ratio = np.where(q < A, ratio, 0.)
        positive = np.maximum(q, 1e-24)
        argument = 2*np.sqrt(2*k*positive)/h
        bessel = ive(self.order+1, argument)/ive(self.order, argument)
        return self.strength*np.sqrt(2*k/positive*ratio)*bessel/h

    def __call__(self, q):
        return np.interp(q, self.grid, self.value)


def elements(first, delta, rule, h, doublet, coupling, envelope):
    point, weight, shape, derivative = rule
    coords = first[:, None]+point[None]*delta[:, None]
    q, s, z, gram, coulomb = geometry(coords)
    measure = q*q*s*s
    if not doublet:
        measure = measure**2*(1-z*z)
    measure *= weight[None]*delta.prod(axis=-1)[:, None]
    diagonal = np.stack([np.ones_like(q), np.ones_like(s), (1-z*z)*(q**-2+s**-2)], axis=-1)
    potential = 0.5*(q*q+s*s)+coupling*coulomb
    grad = derivative[None]/delta[:, None, None]
    if envelope.strength:
        nodal_q = first[:, None, 0]+delta[:, None, 0]*CORNER[:, 0]
        multiplier = np.exp(envelope(q)[..., None]-envelope(nodal_q)[:, None])
        shape = shape[None]*multiplier
        grad = grad*multiplier[..., None]
        grad[..., 0] += shape*envelope.slope(q)[..., None]
    else:
        shape = np.broadcast_to(shape, (len(first),)+shape.shape)
    kinetic = np.einsum('bnid,bnd,bnjd->bnij', grad, diagonal, grad, optimize=True)
    overlap = shape[..., :, None]*shape[..., None, :]
    local = h*h/2*kinetic+potential[..., None, None]*overlap
    if not doublet:
        return (np.einsum('bn,bnij->bij', measure, local),
                np.einsum('bn,bnij->bij', measure, overlap))

    mass = np.einsum('bn,bnij,bnac->biajc', measure, overlap, gram, optimize=True)
    local = np.einsum('bn,bnij,bnac->biajc', measure, local, gram, optimize=True)
    a = np.zeros(q.shape+(2, 2, 3))
    a[..., 0, 0] = gram[..., :, 0]/q[..., None]
    a[..., 1, 1] = gram[..., :, 1]/s[..., None]
    a[..., 0, 2] = (gram[..., :, 1]/s[..., None]-z[..., None]*gram[..., :, 0]/q[..., None])/q[..., None]
    a[..., 1, 2] = (gram[..., :, 0]/q[..., None]-z[..., None]*gram[..., :, 1]/s[..., None])/s[..., None]
    term = np.einsum('bn,bnj,bnid,bnacd->biajc', measure, shape, grad, a, optimize=True)
    rotation = np.einsum('bn,bnij,ac->biajc', 3*measure, overlap, np.eye(2), optimize=True)
    local += h*h/2*(term+term.transpose(0, 3, 4, 1, 2)+rotation)
    return local.reshape(-1, 16, 16), mass.reshape(-1, 16, 16)


def assemble(axes, h, doublet, coupling, quadrature, envelope,
             free_q_wall=False, inner_s_wall=False):
    sizes = tuple(len(x) for x in axes)
    maps_full, ndof = maps(sizes, doublet, free_q_wall, inner_s_wall)
    cells = np.array(list(product(*(range(size-1) for size in sizes))))
    lhs, mass = csr_matrix((ndof, ndof)), csr_matrix((ndof, ndof))
    rule = quadrature_rule(quadrature)
    for start in range(0, len(cells), 512):
        idx = cells[start:start+512]
        node = (idx[:, None]+CORNER).transpose(2, 0, 1)
        lp = maps_full[tuple(node)].reshape(len(idx), -1)
        use = (lp[:, :, None] >= 0) & (lp[:, None, :] >= 0)
        ij = (np.broadcast_to(lp[:, :, None], use.shape)[use],
              np.broadcast_to(lp[:, None, :], use.shape)[use])
        first = np.column_stack([axes[k][idx[:, k]] for k in range(3)])
        delta = np.column_stack([axes[k][idx[:, k]+1]-first[:, k] for k in range(3)])
        ls, ms = elements(first, delta, rule, h, doublet, coupling, envelope)
        lhs += coo_matrix((ls[use], ij), shape=lhs.shape).tocsr()
        mass += coo_matrix((ms[use], ij), shape=mass.shape).tocsr()
    first_radius = np.zeros(ndof)
    for i in range(sizes[0]):
        ids = maps_full[i].ravel()
        first_radius[ids[ids>=0]] = axes[0][i]
    return lhs, mass, maps_full, first_radius


def grids(n, h, outer, coupling, well_grid):
    if not coupling:
        return (np.linspace(0, outer, n+1), np.linspace(0, outer, n+1),
                np.linspace(0, 1, max(6, n//3)+1))
    edge = min(0.04, 12*h*h)
    inner = np.r_[0, np.geomspace(min(h*h/16, edge/8), edge, max(6, n//6))]
    if well_grid:
        mid = np.linspace(np.sqrt(edge), np.sqrt(0.65), max(n//2, 8)+1)[1:]**2
        q = np.r_[inner, mid, np.linspace(0.65, 1.42, n+1)[1:],
                  np.linspace(1.42, outer, max(n//4, 8)+1)[1:]]
    else:
        mid = np.linspace(np.sqrt(edge), 1.0, n+1)[1:]**2
        q = np.r_[inner, mid, np.linspace(1., outer, max(n//2, 8)+1)[1:]]
    s = np.r_[np.linspace(0, 0.62, max(n//4, 6)+1)[:-1],
              np.linspace(0.62, 1.55, n+1),
              np.linspace(1.55, outer, max(n//4, 6)+1)[1:]]
    z = np.linspace(0, 1, max(n//2, 8)+1)**(1.35 if well_grid else 1.)
    return q, s, z


def tail_solve(a, m, solution, energy, q, h, start, scale):
    tail = q < start-1e-14
    root = np.linspace(0, np.sqrt(start), 1501)
    r = np.sqrt(2)*root**2
    gap = np.maximum(0, r**3/6+1-r*(3**(2/3)/2))
    cost = cumulative_trapezoid(2*2**0.25*np.sqrt(gap), root, initial=0)
    log_weight = scale*(cost[-1]-np.interp(np.sqrt(q), root, cost))/h
    op = a-energy*m
    inner = op[tail, :][:, tail].tocoo()
    shift = log_weight[tail]
    transformed = coo_matrix((inner.data*np.exp(shift[inner.row]-shift[inner.col]),
                              (inner.row, inner.col)), shape=inner.shape).tocsr()
    rhs = -(op[tail, :][:, ~tail]@solution[~tail])*np.exp(shift)
    diagonal = np.sqrt(transformed.diagonal())
    normalized = transformed.multiply(1/diagonal[:, None]).multiply(1/diagonal[None, :]).tocsr()
    value = spsolve(normalized, rhs/diagonal)/diagonal
    residual = np.linalg.norm(normalized@(value*diagonal)-rhs/diagonal)/np.linalg.norm(rhs/diagonal)
    refined = solution.copy()
    refined[tail] = value*np.exp(-shift)
    return refined, float(residual)


def fitted_interpolator(axes, coefficients, envelope):
    base = coefficients*np.exp(-envelope(axes[0]))[:, None, None, None]
    grid = RegularGridInterpolator(axes, base, bounds_error=False, fill_value=0.)
    return lambda point: grid(point)*np.exp(envelope(point[..., 0]))[..., None]


def traces(axes, interpolator, doublet, h):
    x, w = leggauss(5)
    s_edge = axes[1]
    s = ((s_edge[1:]+s_edge[:-1])[:, None]/2+np.diff(s_edge)[:, None]*x/2).ravel()
    ds = (np.diff(s_edge)[:, None]*w/2).ravel()
    end = np.column_stack([np.zeros_like(s), s, np.zeros_like(s)])
    value = interpolator(end)
    moment = np.dot(ds, s**4*value[:, -1]**2)
    if doublet:
        score = 1.5*(h/2)**1.5/(4*pi)*moment
    else:
        score = 3*(h/2)**2.5/(6*pi)*moment

    results = []
    ze = axes[2]
    z = ((ze[1:]+ze[:-1])[:, None]/2+np.diff(ze)[:, None]*x/2).ravel()
    dz = (np.diff(ze)[:, None]*w/2).ravel()
    for radius in h*h*np.array([0.5, 0.25, 0.125, 0.0625]):
        q, dq = radius*(x+1)/2, radius*w/2
        qq, ss, zz = np.broadcast_arrays(q[:, None, None], s[None, :, None], z[None, None, :])
        point = np.stack((qq, ss, zz), axis=-1)
        value = interpolator(point)
        volume = dq[:, None, None]*ds[None, :, None]*dz[None, None, :]
        if doublet:
            g = geometry(point)[3]
            density = np.einsum('...a,...ab,...b->...', value, g, value) * qq**2*ss**2
            sphere = 4*pi/3*(radius*np.sqrt(2/h))**3
            pairs = 1.5
        else:
            density = value[..., 0]**2*qq**4*ss**4*(1-zz*zz)
            sphere = 4*pi/5*(radius*np.sqrt(2/h))**5
            pairs = 3
        estimate = pairs*np.sum(density*volume)/sphere
        results.append([float(radius/h**2), float(np.log(estimate))])
    return float(np.log(score)), results


def cyclic_projection(axes, inter, doublet):
    """Measure unwanted permutation symmetry in the S3-invariant domain subset."""
    pts = qmc.Sobol(3, scramble=True, seed=817).random_base2(17)
    # Hyperradius ball guarantees its own cyclic images fit the rectangular mesh.
    rmax = min(axes[0][-1], axes[1][-1])
    rho, phi, z = pts.T
    rho, phi = rmax*rho, (pi/2)*phi
    q, s = rho*np.cos(phi), rho*np.sin(phi)
    w = rho*(q*q*s*s if doublet else q**4*s**4*(1-z*z))
    g = geometry(np.column_stack([q, s, z]))[3]
    values = []
    for angle in (0., 2*pi/3, 4*pi/3):
        c, d = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -d], [d, c]])
        image = rotation.T@g@rotation
        qi, si = np.sqrt(np.maximum(image[:, 0, 0], 0)), np.sqrt(np.maximum(image[:, 1, 1], 0))
        zi = np.divide(image[:, 0, 1], qi*si, out=np.zeros_like(qi), where=qi*si > 0)
        f = inter(np.column_stack([qi, si, np.clip(np.abs(zi), 0, 1)]))
        if doublet:
            f[:, 0] *= np.sign(zi)
            f = f@rotation.T
        values.append(f)
    avg = sum(values)/3
    if doublet:
        amplitude = lambda v: np.einsum('na,nab,nb->n', v, g, v)
        err = np.dot(w, amplitude(avg))/np.dot(w, amplitude(values[0]))
    else:
        err = np.dot(w, (values[0]-avg).ravel()**2)/np.dot(w, values[0].ravel()**2)
    return float(err)


def projected_doublet_contact(axes, inter, h, unwanted):
    """Reproject the interpolated orbital on [21], including rotated contact edges."""
    x, w = leggauss(6)
    grid = axes[1]
    s = ((grid[1:]+grid[:-1])[:, None]/2+np.diff(grid)[:, None]*x/2).ravel()
    ds = (np.diff(grid)[:, None]*w/2).ravel()
    selected = inter(np.column_stack([0*s, s, 0*s]))[:, 1]
    average = selected.copy()
    for angle in (2*pi/3, 4*pi/3):
        sinus, cosinus = np.sin(angle), np.cos(angle)
        f = inter(np.column_stack([np.abs(sinus)*s, np.abs(cosinus)*s, np.ones_like(s)]))
        collinear = np.sign(sinus*cosinus)
        average += sinus*collinear*f[:, 0] + cosinus*f[:, 1]
    projected = selected - average/3
    integrand = s**4*projected**2
    log = np.log(1.5*(h/2)**1.5/(4*pi)*np.dot(ds, integrand)/(1-unwanted))
    return float(log), float(np.dot(ds, s**4*(average/3)**2)/np.dot(ds, s**4*selected**2))


def projected_boundary(inter, doublet, unwanted):
    """Project before propagating the tail, away from the other coalescence edges."""
    def evaluate(points):
        selected = inter(points)
        g = geometry(points)[3]
        cyclic = selected.copy()
        for angle in (2*pi/3, 4*pi/3):
            c, d = np.cos(angle), np.sin(angle)
            rotation = np.array([[c, -d], [d, c]])
            image = rotation.T@g@rotation
            q, s = np.sqrt(np.maximum(image[..., 0, 0], 0)), np.sqrt(np.maximum(image[..., 1, 1], 0))
            z = np.divide(image[..., 0, 1], q*s, out=np.zeros_like(q), where=q*s > 0)
            evaluation = inter(np.stack([q, s, np.clip(np.abs(z), 0, 1)], axis=-1))
            if doublet:
                evaluation[..., 0] *= np.sign(z)
                evaluation = evaluation@rotation.T
            cyclic += evaluation
        projected = selected-cyclic/3 if doublet else cyclic/3
        return projected/np.sqrt(1-unwanted)
    return evaluate


def refined_tail(inter, axes, h, doublet, energy, envelope, quadrature,
                 start, scale, refinement, spectator):
    """Resolve q separately in a spectator interval covering the contact peak."""
    s_lo, s_hi = spectator
    q_count = max(22, int(np.ceil(np.sqrt(start)/(refinement*h))))
    edge = min(5*h*h, start/10)
    q = np.r_[0., np.geomspace(min(h*h/32, edge/8), edge, 7),
              np.linspace(np.sqrt(edge), np.sqrt(start), q_count+1)[1:]**2]
    q[-1] = start
    s_count = max(round((s_hi-s_lo)*22/1.1),
                  np.count_nonzero((axes[1] > s_lo) & (axes[1] < s_hi)))
    s = np.linspace(s_lo, s_hi, s_count+1)
    z = np.linspace(0, 1, min(14, len(axes[2])))
    tail_axes = (q, s, z)
    a, m, maps_full, qr = assemble(tail_axes, h, doublet, 1, quadrature, envelope,
                                    free_q_wall=True, inner_s_wall=True)
    diagonal = np.sqrt(m.diagonal())
    s, z = np.meshgrid(s, z, indexing='ij')
    boundary_points = np.stack([start*np.ones_like(s), s, z], axis=-1)
    boundary = inter(boundary_points)
    vector = np.zeros(a.shape[0])
    active = maps_full[-1] >= 0
    ids = maps_full[-1][active]
    vector[ids] = boundary[active]*diagonal[ids]
    a = a.multiply(1/diagonal[:, None]).multiply(1/diagonal[None, :]).tocsr()
    m = m.multiply(1/diagonal[:, None]).multiply(1/diagonal[None, :]).tocsr()
    value, error = tail_solve(a, m, vector, energy, qr, h, start, scale)
    tail_inter = fitted_interpolator(tail_axes, np.r_[value/diagonal, 0.][maps_full], envelope)
    score, balls = traces(tail_axes, tail_inter, doublet, h)
    return dict(log_coefficient=score, log_ball_estimates=balls, residual=error,
                q_intervals=len(q)-1, dof=a.shape[0], spectator=[s_lo, s_hi])


def solve(n, t, outer, doublet, coupling, quadrature, start, weight, fit,
          refinement, spectator, project, well_grid):
    h = 1/t
    axes = grids(n, h, outer, coupling, well_grid)
    envelope = RadialEnvelope(h, doublet, coupling*fit)
    a, m, maps_full, first_radius = assemble(axes, h, doublet, coupling, quadrature, envelope)
    d = np.sqrt(m.diagonal())
    a = a.multiply(1/d[:, None]).multiply(1/d[None, :]).tocsr()
    m = m.multiply(1/d[:, None]).multiply(1/d[None, :]).tocsr()
    energy, vector = eigsh(a, M=m, k=2, sigma=3**(5/3)/2 if coupling else 0,
                           which='LM', tol=2e-12, v0=np.random.default_rng(130).normal(size=a.shape[0]))
    gap = energy[1]-energy[0]
    energy, vector = energy[0], vector[:, 0]
    residual = np.linalg.norm(a@vector-energy*(m@vector))/np.linalg.norm(m@vector)
    tail_residual = 0.
    if coupling:
        vector, tail_residual = tail_solve(a, m, vector, energy, first_radius, h, start, weight)
    vector /= np.sqrt(vector@(m@vector))
    coefficients = np.r_[vector/d, 0.][maps_full]
    inter = fitted_interpolator(axes, coefficients, envelope)
    score, balls = traces(axes, inter, doublet, h)
    permutation = cyclic_projection(axes, inter, doublet)
    result = dict(sector='doublet' if doublet else 'quartet', t=t, n=n, outer=outer,
                quadrature=quadrature, interface=start, weight=weight, fit=fit, dof=a.shape[0],
                coupling=coupling, energy=energy, exchange_even_gap=gap, log_coefficient=score,
                log_ball_estimates=balls, residual=residual,
                tail_residual=tail_residual, unwanted_cyclic_weight=permutation, well_grid=well_grid)
    if doublet:
        result['projected_log_coefficient'], result['removed_trace_norm_squared_fraction'] = (
            projected_doublet_contact(axes, inter, h, permutation))
    if coupling and refinement > 0:
        projected = projected_boundary(inter, doublet, permutation) if project else inter
        result['refined_tail'] = refined_tail(projected, axes, h, doublet, energy, envelope,
                                              quadrature, start, weight, refinement, spectator)
        result['projected_boundary'] = project
        result['radial_refinement'] = refinement
    return result


def free_readout():
    axes = (np.linspace(0, 8, 65), np.linspace(0, 8, 65), np.linspace(0, 1, 9))
    for doublet in (False, True):
        def state(points):
            coefficient = np.sqrt(32/(3*pi))*np.exp(-0.5*np.sum(points[..., :2]**2, axis=-1))
            return np.stack([np.zeros_like(coefficient), coefficient], axis=-1) if doublet else coefficient[..., None]
        got, balls = traces(axes, state, doublet, 1.)
        exact = (1.5 if doublet else 1.)*(2*pi)**-1.5
        assert abs(got-np.log(exact)) < 1.e-11
        print(json.dumps(dict(sector='doublet' if doublet else 'quartet',
                              exact=exact, log_coefficient=got, log_ball_estimates=balls)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=24)
    parser.add_argument('--t', type=float, nargs='+', default=[8])
    parser.add_argument('--outer', type=float, default=3.)
    parser.add_argument('--sector', choices=['doublet', 'quartet', 'both'], default='both')
    parser.add_argument('--free', action='store_true')
    parser.add_argument('--quadrature', type=int, default=3)
    parser.add_argument('--interface', type=float, default=0.62)
    parser.add_argument('--weight', type=float, default=1.)
    parser.add_argument('--fit', type=float, default=1.)
    parser.add_argument('--refine-tail', type=float, default=0.)
    parser.add_argument('--spectator', type=float, nargs=2, default=[0.58, 1.68])
    parser.add_argument('--raw-tail-boundary', action='store_true')
    parser.add_argument('--free-readout', action='store_true')
    parser.add_argument('--well-grid', action='store_true')
    args = parser.parse_args()
    if args.free_readout:
        free_readout()
    else:
        for t in args.t:
            for doublet, label in [(False, 'quartet'), (True, 'doublet')]:
                if args.sector in ('both', label):
                    print(json.dumps(solve(args.n, t, args.outer, doublet, int(not args.free),
                                           args.quadrature, args.interface, args.weight, args.fit,
                                           args.refine_tail, args.spectator,
                                           not args.raw_tail_boundary, args.well_grid)), flush=True)
