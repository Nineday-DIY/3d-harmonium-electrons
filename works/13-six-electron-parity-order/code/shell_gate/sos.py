"""Find and certify a sum of squares for the full normal shell."""

import argparse
from collections import defaultdict
from itertools import combinations, combinations_with_replacement
import json
from pathlib import Path
import sys

from mpmath import iv
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'selection' / 'shell'))
from certify import Slice, dot, lower, upper


def multiply(left, right):
    result = defaultdict(lambda: iv.mpf(0))
    for a, u in left.items():
        for b, v in right.items():
            result[tuple(sorted(a+b))] += u*v
    return result


MODE_GROUPS = (0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4)
UNIT_TRIAL = ('1',)*5


def polynomial(a, r, level, trial=UNIT_TRIAL):
    modes = Slice.modes()
    sites = [[sign*int(i == j) for j in range(3)] for i in range(3) for sign in (1, -1)]
    result = defaultdict(lambda: iv.mpf(0))

    def add(terms, weight, grade):
        for term, value in terms.items():
            for key, factor in reduce_monomial(term, grade):
                result[key] += weight * value / r**(2*factor)

    add({(i,i):iv.mpf(1)/2 for i in range(12)}, 1, 2)
    add({():-level}, 1, 4)
    for i, j in combinations(range(6), 2):
        bond = [a*(u-v) for u,v in zip(sites[i],sites[j])]
        d2 = dot(bond,bond)
        w = 1 / iv.sqrt(d2)
        shifts = [[u-v for u,v in zip(mode[i],mode[j])] for mode in modes]
        p = {(k,):2*dot(bond,t)/d2 for k,t in enumerate(shifts)}
        q = {(k,l):(2-int(k==l))*dot(shifts[k],shifts[l])/d2
             for k,l in combinations_with_replacement(range(12),2)}
        p = {k:v for k,v in p.items() if v != 0}
        q = {k:v for k,v in q.items() if v != 0}
        t = {key:value*iv.mpf(trial[MODE_GROUPS[key[0]]]) for key,value in p.items()}
        t2 = multiply(t,t)
        add(q, -w/2, 2)
        add(multiply(p,t), 3*w/4, 2)
        add(t2, -3*w/8, 2)
        add(multiply(t,q), 3*w/4, 1)
        add(multiply(t2,p), -5*w/16, 1)
        add(multiply(t2,q), -5*w/16, 0)
    return result


def reduce_monomial(term, grade):
    if grade <= 1:
        yield tuple(sorted(term + (12,)*grade)), 0
    else:
        for index in range(12):
            yield from ((key, power+1) for key,power in
                        reduce_monomial(term + (index,index), grade-2))


def gram_terms():
    basis = [*combinations_with_replacement(range(12),2), *[(i,12) for i in range(12)]]
    monomials = [*combinations_with_replacement(range(12),4),
                 *[t+(12,) for t in combinations_with_replacement(range(12),3)]]
    lookup = {key:i for i,key in enumerate(monomials)}
    contributions = []
    for i, t in enumerate(basis):
        for j, u in enumerate(basis):
            grade = t.count(12) + u.count(12)
            key = tuple(k for k in t+u if k != 12)
            contributions.extend((lookup[v],i*len(basis)+j,power)
                                 for v,power in reduce_monomial(key,grade))
    return basis, monomials, contributions


def find(basis, monomials, contributions, target, radius, iterations, tolerance):
    n = len(basis)
    rows, cols, powers = np.array(contributions).T
    transform = coo_matrix((radius**(-2*powers.astype(float)), (rows,cols)),
                           shape=(len(monomials),n*n)).tocsr()
    solve = factorized((transform@transform.T).tocsc())
    transpose = transform.T.tocsr()
    target_float = np.array([float(target[k].mid) for k in monomials])
    scales = np.array([radius**sum(i!=12 for i in key)
                       for key in monomials])
    point = np.eye(n)*0.01
    for step in range(iterations):
        affine = point + (transpose @ solve(target_float-transform@point.ravel())).reshape(n,n)
        values, vectors = np.linalg.eigh(2*affine-point)
        cone = (vectors*np.maximum(values, 1e-7)) @ vectors.T
        point += 1.6*(cone-affine)
        if step % 50 == 0 or step == iterations-1:
            err = sum(np.abs(target_float-transform@cone.ravel())*scales)
            if step % 500 == 0 or err < tolerance or step == iterations-1:
                print(f'iteration {step}: weighted coefficient error {err:.10g}', flush=True)
            if err < tolerance:
                break
    return np.linalg.cholesky(cone + 1e-10*np.eye(n))


def verify(factor, exponent, monomials, contributions, polynomial_coeffs, radius):
    n = len(factor)
    # L is an integer matrix throughout this product. Every result is exact.
    gram = np.asarray(factor, dtype=object) @ np.asarray(factor, dtype=object).T
    accumulator = [[0,0] for _ in monomials]
    for row, column, power in contributions:
        accumulator[row][power] += int(gram.flat[column])
    scale = iv.mpf(2)**(2*exponent)
    err = iv.mpf(0)
    for k, (first, second) in zip(monomials,accumulator):
        reconstructed = (iv.mpf(first)+iv.mpf(second)/radius**2)/scale
        error = abs(polynomial_coeffs[k]-reconstructed)
        power = sum(i != 12 for i in k)
        err += error*radius**power
    return err.b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--radius', default='0.60')
    parser.add_argument('--level', default='0.0395')
    parser.add_argument('--iterations', type=int, default=9000)
    parser.add_argument('--tolerance', type=float, default=0.0003)
    parser.add_argument('--trial', nargs=5, default=UNIT_TRIAL)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    iv.dps = 45
    file = HERE / f'certificate_{args.radius.replace(".", "p")}.json'
    if args.verify_only:
        saved = json.loads(file.read_text(encoding='utf-8'))
        args.radius, args.level = saved['radius'], saved['level']
        args.trial = saved.get('trial', UNIT_TRIAL)
    r, level = iv.mpf(args.radius), iv.mpf(args.level)
    a = (iv.sqrt(2)+iv.mpf(1)/4)**(iv.mpf(1)/3)
    target = polynomial(a,r,level,args.trial)
    assert (a-r).a > 0
    basis, monomials, contributions = gram_terms()
    if args.verify_only:
        factor, exponent = saved['integer_factor_rows'], saved['factor_denominator_power']
    else:
        matrix = find(basis,monomials,contributions,target,float(r.mid),args.iterations,args.tolerance)
        exponent = 34
        factor = (matrix * 2**exponent).round().astype('int64').tolist()
    error = verify(factor,exponent,monomials,contributions,target,r)
    result = {'radius':args.radius, 'level':args.level, 'interval_decimal_precision':iv.dps,
              'basis_dimension':len(basis), 'quotient_monomials':len(monomials),
              'weighted_residual_upper':upper(error,12),
              'boundary_potential_lower':lower(level-error,12),
              'factor_denominator_power':exponent, 'integer_factor_rows':factor}
    if tuple(args.trial) != UNIT_TRIAL:
        result['trial'] = list(args.trial)
    print({k:v for k,v in result.items() if k!='integer_factor_rows'})
    if not args.verify_only and (level-error).a > 0:
        file.write_text(json.dumps(result,separators=(',',':'))+'\n',encoding='utf-8')
    elif args.verify_only:
        assert result == saved


if __name__ == '__main__':
    main()
