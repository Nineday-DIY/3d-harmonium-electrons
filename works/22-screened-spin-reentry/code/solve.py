"""Four symmetry-projected variational levels with a common pair boundary factor."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import gamma, gammaincinv, ive, log_ndtr, multigammaln, ndtri
from scipy.stats import qmc


JACOBI = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 2
EDGES = np.array([JACOBI[i] - JACOBI[j] for i, j in combinations(range(4), 2)])
UPPER = np.triu_indices(3)
GRAM_TO_EDGES = np.column_stack([
    EDGES[:, i] * EDGES[:, j] * (2 if i != j else 1)
    for i, j in zip(*UPPER)
])
EDGES_TO_GRAM = np.linalg.inv(GRAM_TO_EDGES)
JACOBIAN = 1 / abs(np.linalg.det(GRAM_TO_EDGES))
SECTORS = ("singletS", "singletD", "tripletP", "quintetS")


def log_potential(r, s, log_lambda, model):
    z = r / s
    attenuation = -z if model == "yukawa" else np.log(2) + log_ndtr(-np.sqrt(2) * z)
    return log_lambda + attenuation - np.log(r)


class PairFactor:
    """Dirichlet hard sphere or a radial soft scattering trial factor."""

    def __init__(self, model, d, log_b=None):
        self.model = model
        self.hard = model == "hard"
        self.free = d == 0
        self.d = self.cutoff = d
        if self.hard or self.free:
            return
        if model == "coulomb":
            self.coupling = d
            self.cutoff = 0.
            self.d = self.scattering = (4*d)**(1/3)
            return
        p = 1 if model == "yukawa" else 2
        if np.log(d) >= log_b - (1+np.log(p))/p:
            raise ValueError("nominal diameter exceeds the range of the dilute branch")
        self.log_lambda = brentq(
            lambda y: log_b + np.log(y) / p - np.log(d) - y,
            1 / p, log_b + 20 + 2 * abs(np.log(d)),
        )
        self.s = np.exp(log_b - self.log_lambda)
        self.end = max(2 * d + self.s, self.s * (self.log_lambda + 30)**(1/p))
        # Omit a deep region with a Dirichlet condition. The trial belongs to the
        # quadratic-form domain of the original soft potential after zero extension.
        large = max(1e4, (30 * p * self.log_lambda / d)**2)
        self.cutoff = brentq(
            lambda r: log_potential(r, self.s, self.log_lambda, model) - np.log(large),
            1e-12, d,
        )
        self.radial = solve_ivp(
            lambda r, u: [u[1], np.exp(log_potential(r, self.s, self.log_lambda, model)) * u[0]],
            [self.cutoff, self.end], [0., 1.], dense_output=True, method="DOP853",
            rtol=2e-11, atol=2e-12, max_step=d/20,
        ).sol
        end_u, self.slope = self.radial(self.end)
        self.scattering = self.end - end_u / self.slope

    def evaluate(self, r):
        if self.free:
            return np.zeros_like(r), np.zeros_like(r), np.zeros_like(r)
        if self.hard:
            return np.log1p(-self.d/r), self.d/(r*(r-self.d)), np.zeros_like(r)
        if self.model == "coulomb":
            z = 2*np.sqrt(self.coupling*r)
            logj = z + np.log(ive(1, z)) - np.log(r)/2
            logj -= 2*np.sqrt(self.coupling*self.d)
            return logj, np.sqrt(self.coupling/r)*ive(0, z)/ive(1, z)-1/r, np.zeros_like(r)
        u, du = self.radial(np.minimum(r, self.end).reshape(-1)).reshape(2, *r.shape)
        u += np.maximum(r-self.end, 0) * self.slope
        past_end = np.where(r > self.end, r, self.end)
        residual = np.where(r > self.end, np.exp(
            log_potential(past_end, self.s, self.log_lambda, self.model)
        ), 0.)
        return np.log(u / r / self.slope), du/u-1/r, residual


def angle_range(five, cutoff):
    a2 = five[:, 0]
    a = np.sqrt(a2)
    projection3 = (five[:, 1] - five[:, 3] + a2)/(2*a)
    projection4 = (five[:, 2] - five[:, 4] + a2)/(2*a)
    v3 = five[:, 1] - projection3**2
    v4 = five[:, 2] - projection4**2
    centre = (projection3-projection4)**2 + v3 + v4
    span = 2*np.sqrt(np.maximum(v3, 0)*np.maximum(v4, 0))
    minimum = np.arccos(np.clip((centre-cutoff**2)/np.maximum(span, 1e-30), -1, 1))
    return centre, span, minimum


def gram_sample(power, seed, factor, proposal="edges", mixture=0.5):
    """Sample Gram matrices with angular volume det(G)^(-1/2) and a mixture weight."""
    if factor.free:
        mixture = 1.
    unit = qmc.Sobol(d=10, scramble=True, seed=seed).random_base2(power)
    d = factor.cutoff
    typical = factor.d if factor.hard else factor.scattering
    gaussian = unit[:, 0] < mixture
    # The Gaussian component is stretched along its shape to put its minimum
    # squared distance just above the cutoff. This map is invertible a.e.
    variance = max(0.39, 0.54 / (1+typical)**0.4)
    g = np.zeros((len(unit), 3, 3))
    y = np.sqrt(variance) * ndtri(unit[gaussian, 1:]).reshape(-1, 3, 3)
    y = y @ y.transpose(0, 2, 1)
    edges = y[:, UPPER[0], UPPER[1]] @ GRAM_TO_EDGES.T
    g[gaussian] = y * (1+d*d/edges.min(axis=1))[:, None, None]
    excess = (typical+1.7/(1+typical)**(1/3))**2 - d*d
    theta = excess/2.2
    edge_draw = d*d + theta * gammaincinv(2.2, unit[~gaussian, 1:7])
    shape_power = 1.6 if typical < 2 else 2.3
    if proposal == "angles":
        centre, span, minimum = angle_range(edge_draw[:, :5], d)
        phi = minimum + (np.pi-minimum) * unit[~gaussian, 6]**shape_power
        edge_draw[:, 5] = centre-span*np.cos(phi)
    entries = np.empty((len(edge_draw), 3, 3))
    entries[:, UPPER[0], UPPER[1]] = edge_draw @ EDGES_TO_GRAM.T
    entries[:, UPPER[1], UPPER[0]] = entries[:, UPPER[0], UPPER[1]]
    g[~gaussian] = entries
    eigenvalues = np.linalg.eigvalsh(g)
    positive = eigenvalues[:, 0] > 1e-13 * eigenvalues[:, -1]
    positive[~gaussian] &= edge_draw.min(axis=1) > d*d
    g = g[positive]
    edges = g[:, UPPER[0], UPPER[1]] @ GRAM_TO_EDGES.T
    r = np.sqrt(edges)
    minimum = edges.min(axis=1)
    trace = np.trace(g, axis1=1, axis2=2)
    det = np.linalg.det(g)
    unscale = (minimum - d*d)/minimum
    shape_scale = unscale**3.5
    gaussian_density = (JACOBIAN * shape_scale * np.exp(-trace*unscale/(2*variance)
                        - 4.5*np.log(2*variance) - multigammaln(1.5, 3)))
    terms = (1.2*np.log(edges-d*d) - (edges-d*d)/theta
             - 2.2*np.log(theta) - np.log(gamma(2.2)))
    if proposal == "angles":
        centre, span, minimum = angle_range(edges[:, :5], d)
        phi = np.arccos(np.clip((centre-edges[:, 5])/span, -1, 1))
        power_coordinate = np.maximum((phi-minimum)/(np.pi-minimum), 1e-22)
        edge_density = np.exp(terms[:, :5].sum(axis=1)) * r[:, 0]/(
            4*(np.pi-minimum)*shape_power * power_coordinate**(1-1/shape_power)
        )
    else:
        edge_density = np.sqrt(det)*np.exp(terms.sum(axis=1))
    probability = mixture*gaussian_density + (1-mixture)*edge_density
    return np.linalg.cholesky(g), r, probability**-1, float(np.mean(positive))


def wave_fields(x, level):
    """Irreducible spin-angular fields and Cartesian derivatives in tetrahedral Jacobi axes."""
    n = len(x)
    unit = np.eye(9).reshape(9, 3, 3)
    shape = x @ x.transpose(0, 2, 1)
    dshape = np.einsum("kia,nja->nijk", unit, x)
    dshape += dshape.transpose(0, 2, 1, 3).copy()
    cross_map = ((1, 2), (2, 0), (0, 1))
    cof = np.stack([np.cross(x[:, i], x[:, j]) for i, j in cross_map], axis=1)
    dcof = np.stack([
        (np.cross(unit[None, :, i], x[:, None, j])
         + np.cross(x[:, None, i], unit[None, :, j])).transpose(0, 2, 1)
        for i, j in cross_map
    ], axis=1)
    determinant = np.sum(x[:, 0] * cof[:, 0], axis=1)
    yield "quintetS", [(determinant[:, None], cof.reshape(n, 1, 9))]
    fields = [(cof.reshape(n, 9), dcof.reshape(n, 9, 9))]
    if level > 1:
        # Shape-dependent deformations of the axial field. Symmetry follows from
        # the signed-permutation transformation of the tetrahedral Jacobi rows.
        reference = np.trace(shape, axis1=1, axis2=2)/3
        dreference = np.einsum("niik->nk", dshape)/3
        shape0 = shape - reference[:, None, None]*np.eye(3)
        dshape0 = dshape - dreference[:, None, None, :]*np.eye(3)[None, :, :, None]
        rotated = shape0 @ cof
        drotated = (np.einsum("nijk,nja->niak", dshape0, cof)
                    + np.einsum("nij,njak->niak", shape0, dcof))
        fields.append((rotated.reshape(n, 9), drotated.reshape(n, 9, 9)))
    if level:
        eigv, eigvec = np.linalg.eigh(shape)
        root = np.sqrt(np.maximum(eigv, 1e-24))
        sqshape = (eigvec * root[:, None, :]) @ eigvec.transpose(0, 2, 1)
        rotation = sqshape @ cof
        droot = np.einsum("nia,nijk,njb->nabk", eigvec, dshape, eigvec)
        droot /= (root[:, :, None] + root[:, None, :])[..., None]
        dsqshape = np.einsum("nia,nabk,njb->nijk", eigvec, droot, eigvec)
        drotation = (np.einsum("nijk,nja->niak", dsqshape, cof)
                     + np.einsum("nij,njak->niak", sqshape, dcof))
        fields.append((rotation.reshape(n, 9), drotation.reshape(n, 9, 9)))
    yield "tripletP", fields
    diag = np.diagonal(shape, axis1=1, axis2=2)
    ddiag = np.einsum("niik->nik", dshape)
    # The three diagonal components with their mean removed carry [22].
    # The sign twist can be absorbed by an orthogonal intertwiner in that irrep.
    yield "singletS", [(diag-diag.mean(axis=1, keepdims=True),
                        ddiag-ddiag.mean(axis=1, keepdims=True))]
    tensors = x[..., :, None] * x[..., None, :]
    dtensors = (np.einsum("nia,kib->niabk", x, unit) +
                np.einsum("kia,nib->niabk", unit, x))
    tensors -= diag[:, :, None, None] * np.eye(3)/3
    dtensors -= ddiag[:, :, None, None, :] * np.eye(3)[None, None, :, :, None]/3
    tensors -= tensors.mean(axis=1, keepdims=True)
    dtensors -= dtensors.mean(axis=1, keepdims=True)
    # Store five independent orthonormal components of each traceless tensor.
    tensor_basis = np.array([
        [[1,0,0],[0,-1,0],[0,0,0]], [[1,0,0],[0,1,0],[0,0,-2]],
        [[0,1,0],[1,0,0],[0,0,0]], [[0,0,1],[0,0,0],[1,0,0]],
        [[0,0,0],[0,0,1],[0,1,0]]
    ]) / np.sqrt([2,6,2,2,2])[:, None, None]
    yield "singletD", [(np.einsum("niab,pab->nip", tensors, tensor_basis).reshape(n, 15),
                        np.einsum("niabk,pab->nipk", dtensors, tensor_basis).reshape(n, 15, 9))]


def envelopes(x, r, factor, probability_reciprocal, level, form="transformed"):
    log_pair, dlog_pair, residual = factor.evaluate(r)
    shift = factor.d if factor.hard else factor.scattering
    scale = (1 + shift)**(1/3)
    t = (r - shift) * scale
    pairs = EDGES @ x
    drdx = (EDGES[None, :, :, None] * (pairs / r[..., None])[:, :, None, :]).reshape(-1, 6, 9)
    add = [(0.3, 0.7, 0.), (0.16, 1.1, 0.), (0.48, 0.18, 0.15),
           (0.4, 0.43, -0.12), (0.19, 1.0, 0.2), (0.54, 0.24, 0.2)]
    coefs = [(0.125, 0., 0.)] if factor.free else [
        (0.125/scale**2, 0.25*shift/scale, 0.), (0.64, -0.47, 0.),
        (0.7, -0.75, .15), (0.45, 0., 0.)]
    if not factor.free:
        coefs += add
        if level > 1:
            coefs.extend(product([0.2, 0.38, 0.68], [-0.5, 0.9], [-0.1, 0.25]))
    alpha, beta, gamma_ = np.asarray(coefs).T
    centered = t - t.mean(axis=1, keepdims=True)
    logv = (log_pair.sum(axis=1, keepdims=True)
            - (t*t).sum(axis=1, keepdims=True)*alpha - t.sum(axis=1, keepdims=True)*beta
            - (centered**2).sum(axis=1, keepdims=True)*gamma_)
    logder = (-scale*(
        2*alpha[None, :, None]*t[:, None, :] + beta[None, :, None]
        + 2*gamma_[None, :, None]*centered[:, None, :]))
    trap = .125*np.sum(r**2, axis=1)
    if form == "direct":
        logder += dlog_pair[:, None, :]
        if factor.model == "coulomb":
            trap += (factor.coupling/r).sum(axis=1)
        elif not factor.hard:
            trap += np.exp(log_potential(r, factor.s, factor.log_lambda, factor.model)).sum(axis=1)
    else:
        cross_grad = (dlog_pair[..., None]*drdx).sum(axis=1)
        cross_potential = (np.sum(cross_grad**2, axis=1) - 2*np.sum(dlog_pair**2, axis=1))/2
        trap += residual.sum(axis=1) - cross_potential
    logv += np.log(probability_reciprocal)[:, None]/2
    return np.exp(logv), logder @ drdx, trap


def matrix_sample(factor, power, seed, level, proposal, form):
    x, r, weights, acceptance = gram_sample(power, seed, factor, proposal)
    sums = {}
    for start in range(0, len(r), 256):
        block = slice(start, start + 256)
        env, denv, pot = envelopes(x[block], r[block], factor, weights[block], level, form)
        for sector, fields in wave_fields(x[block], 0 if factor.free else level):
            active = [slice(None)] + [slice(0, 4) if level == 1 else slice(None)]*(len(fields)-1)
            value = np.concatenate([
                env[:, keep, None]*f[:, None, :] for (f, df), keep in zip(fields, active)
            ], axis=1)
            deriv = np.concatenate([
                env[:, keep, None, None]*(df[:, None, :, :] + denv[:, keep, None, :]*f[:, None, :, None])
                for (f, df), keep in zip(fields, active)
            ], axis=1)
            dim = value.shape[1]
            vec = value.transpose(0, 2, 1).reshape(-1, dim)
            grad = deriv.transpose(0, 2, 3, 1).reshape(-1, dim)
            h = vec.T @ (value * pot[:, None, None]).transpose(0, 2, 1).reshape(-1, dim)
            h += 0.5 * grad.T @ grad
            if sector not in sums:
                sums[sector] = np.zeros((2, dim, dim))
            sums[sector][0] += vec.T @ vec
            sums[sector][1] += h
    return {sector: mat/2**power for sector, mat in sums.items()}, acceptance


def low_state(mat):
    metric, hamiltonian = mat
    scales = np.sqrt(np.diag(metric))
    metric = metric/scales[:, None]/scales[None, :]
    hamiltonian = hamiltonian/scales[:, None]/scales[None, :]
    vals, vectors = eigh(metric)
    keep = vals > 1e-8
    transform = vectors[:, keep] / np.sqrt(vals[keep])
    eig, y = eigh(transform.T @ hamiltonian @ transform, subset_by_index=(0, 0))
    return eig[0], transform @ y[:, 0] / scales, int(keep.sum())


def run(factor, power, level, seeds, proposal, form):
    matrices = []
    acceptance = []
    for seed in seeds:
        mat, fraction = matrix_sample(factor, power, seed, level, proposal, form)
        matrices.append(mat)
        acceptance.append(fraction)
    nfit = len(seeds)//2
    sectors = {}
    for sector in SECTORS:
        training = np.mean([sample[sector] for sample in matrices[:nfit]], axis=0)
        eig, vec, rank = low_state(training)
        validation = [float(vec @ sample[sector][1] @ vec/(vec @ sample[sector][0] @ vec))
                      for sample in matrices[nfit:]]
        sectors[sector] = dict(fit=float(eig), validation=validation, rank=rank)
    competitors = np.min([sectors[sector]["validation"] for sector in SECTORS[:3]], axis=0)
    delta = np.array(sectors["quintetS"]["validation"]) - competitors
    result = dict(model=factor.model, d=factor.d, power=power, level=level, seeds=seeds,
                  proposal=proposal, form=form,
                  acceptance=acceptance, sectors=sectors, delta=delta.tolist())
    if factor.model in ("yukawa", "erfc"):
        result.update(s=factor.s, log_lambda=factor.log_lambda, cutoff=factor.cutoff,
                      radial_zero=factor.scattering)
    if factor.model == "coulomb":
        result["lambda"] = factor.coupling
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("hard", "yukawa", "erfc", "coulomb"), default="hard")
    parser.add_argument("--d", nargs="+", type=float, required=True)
    parser.add_argument("--log-b", type=float)
    parser.add_argument("--power", type=int, default=14)
    parser.add_argument("--level", type=int, default=1, choices=(1,2))
    parser.add_argument("--proposal", choices=("edges", "angles"), default="edges")
    parser.add_argument("--form", choices=("transformed", "direct"), default="transformed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[6821, 10811, 93179, 52189])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.seeds) < 4 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide at least four distinct fit and validation seeds")
    if args.model in ("yukawa", "erfc") and args.log_b is None:
        parser.error("the soft potential requires --log-b")
    if any(d < 0 or (args.model != "hard" and d == 0) for d in args.d):
        parser.error("--d must be nonnegative for hard spheres and positive for soft potentials")
    output = []
    for d in args.d:
        result = run(PairFactor(args.model, d, args.log_b), args.power, args.level, args.seeds,
                     args.proposal, args.form)
        if args.log_b is not None:
            result["log_b"] = args.log_b
        output.append(result)
        print(f"{args.model} {d:g}  delta={np.mean(result['delta']):+.5f} "
              f"{np.array(result['delta'])} "
              f"levels={[round(float(np.mean(state['validation'])), 5) for state in result['sectors'].values()]}",
              flush=True)
        args.output.write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
