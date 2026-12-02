"""Expand the six Coulomb edges in exact rational arithmetic and print the Taylor and symmetry checks as JSON."""
from fractions import Fraction as F
from itertools import combinations, permutations
from math import sqrt
import json
import platform

NVAR = 6
ZERO = (0,) * NVAR

def const(x):
    return {ZERO: F(x)} if x else {}

def var(i):
    e = [0] * NVAR
    e[i] = 1
    return {tuple(e): F(1)}

def add(*ps):
    out = {}
    for p in ps:
        for e, c in p.items():
            out[e] = out.get(e, F(0)) + c
    return {e: c for e, c in out.items() if c}

def scale(p, a):
    return {e: c * a for e, c in p.items() if c * a}

def mul(p, q):
    out = {}
    for e, c in p.items():
        for f, d in q.items():
            g = tuple(a + b for a, b in zip(e, f))
            if sum(g) <= 3:
                out[g] = out.get(g, F(0)) + c * d
    return {e: c for e, c in out.items() if c}

def degree(p, n):
    return {e: c for e, c in p.items() if sum(e) == n}

def show(p):
    names = ['s', 'u', 'v', 'kxy', 'kxz', 'kyz']
    return {'*'.join(f'{names[i]}^{n}' for i, n in enumerate(e) if n) or '1': str(c)
            for e, c in sorted(p.items())}

def det(m):
    return (m[0][0] * (m[1][1]*m[2][2] - m[1][2]*m[2][1])
            - m[0][1] * (m[1][0]*m[2][2] - m[1][2]*m[2][0])
            + m[0][2] * (m[1][0]*m[2][1] - m[1][1]*m[2][0]))

s, u, v, kxy, kxz, kyz = [var(i) for i in range(NVAR)]
A = [[add(s,u,v),kxy,kxz],
     [kxy,add(s,scale(u,-1),v),kyz],
     [kxz,kyz,add(s,scale(v,-2))]]
vertices = [(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)]

# c=1 and lambda=4*sqrt(2), so lambda/|d_ij|=2 for every edge.
# l=d.A.d/d^2, q=|Ad|^2/d^2; retain degrees <=3 exactly.
Uc = {}
for i, j in combinations(range(4), 2):
    d = [vertices[i][a] - vertices[j][a] for a in range(3)]
    d2 = sum(x*x for x in d)
    Ad = [add(*(scale(A[a][b],d[b]) for b in range(3))) for a in range(3)]
    ell = scale(add(*(scale(Ad[a],d[a]) for a in range(3))),F(1,d2))
    qq = scale(add(*(mul(p,p) for p in Ad)),F(1,d2))
    pair = add(const(1), scale(ell,-1), scale(qq,F(-1,2)),
               scale(mul(ell,ell),F(3,2)), scale(mul(ell,qq),F(3,2)),
               scale(mul(mul(ell,ell),ell),F(-5,2)))
    Uc = add(Uc,scale(pair,2))

norm2 = add(scale(mul(s,s),12),scale(mul(u,u),8),scale(mul(v,v),24),
            *(scale(mul(k,k),8) for k in (kxy,kxz,kyz)))
Vtrap = add(const(6),scale(s,12),scale(norm2,F(1,2)))
V = add(Vtrap,Uc)
expected2 = add(scale(mul(s,s),18),scale(mul(u,u),3),scale(mul(v,v),9),
                *(scale(mul(k,k),6) for k in (kxy,kxz,kyz)))
assert not degree(V,1)
assert degree(V,2) == expected2

# Independently check bE^2 and bT^2 in unnormalized slice variables.
H3 = degree(V,3)
assert H3[(3,0,0,0,0,0)] == -12
assert H3[(1,2,0,0,0,0)] == 3
assert H3[(1,0,2,0,0,0)] == 9
for idx in (3,4,5):
    e = [0]*6
    e[0],e[idx] = 1,2
    assert H3[tuple(e)] == -6

# All 24 particle permutations are realized by tetrahedral orthogonal
# matrices. det(O_p)=sgn(p): odd permutations require parity for L=0.
parity_counts = {1:0,-1:0}
for p in permutations(range(4)):
    parity = (-1)**sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))
    O = [[F(sum(vertices[p[i]][a]*vertices[i][b] for i in range(4)),4)
          for b in range(3)] for a in range(3)]
    assert det(O) == parity
    assert all(sum(O[a][b]*O[d][b] for b in range(3)) == int(a==d)
               for a in range(3) for d in range(3))
    parity_counts[parity] += 1

# Lowest resonance: 2*n_b+n_E+sqrt(2)*n_T=2. Irrationality forces n_T=0.
resonant_pairs = [(nb,ne) for nb in range(3) for ne in range(5) if 2*nb+ne==2]
assert resonant_pairs == [(0,2),(1,0)]

wb, we, wt = sqrt(3), sqrt(3)/2, sqrt(1.5)
R_at_lambda1 = sqrt(12) * 2**(-5/6)
g_times_R = 3/(8*we*sqrt(2*wb))

# Homogeneous r^(-alpha) countercheck. Equilibrium fixes the edge energy
# to 2/alpha at c=1. The cubic coefficients are polynomials in alpha of
# degree <=2; the listed rational checks also include the alpha=2 zero.
homogeneous_checks = []
for alpha in (F(1,2),F(1),F(2),F(3),F(4)):
    Ua = {}
    for i,j in combinations(range(4),2):
        d = [vertices[i][a]-vertices[j][a] for a in range(3)]
        d2 = sum(x*x for x in d)
        Ad = [add(*(scale(A[a][b],d[b]) for b in range(3))) for a in range(3)]
        ell = scale(add(*(scale(Ad[a],d[a]) for a in range(3))),F(1,d2))
        qq = scale(add(*(mul(p,p) for p in Ad)),F(1,d2))
        pair = add(const(2/alpha),scale(ell,-2),scale(qq,-1),
                   scale(mul(ell,ell),alpha+2),
                   scale(mul(ell,qq),alpha+2),
                   scale(mul(mul(ell,ell),ell),-(alpha+2)*(alpha+4)/3))
        Ua = add(Ua,pair)
    Va = add(Vtrap,Ua)
    expected = add(scale(mul(s,s),6*(alpha+2)),scale(mul(u,u),alpha+2),
                   scale(mul(v,v),3*(alpha+2)),
                   *(scale(mul(k,k),2*(alpha+2)) for k in (kxy,kxz,kyz)))
    assert not degree(Va,1)
    assert degree(Va,2) == expected
    cubic = degree(Va,3)
    assert cubic.get((1,2,0,0,0,0),F(0)) == 4-alpha*alpha
    assert cubic.get((1,0,2,0,0,0),F(0)) == 3*(4-alpha*alpha)
    assert cubic[(3,0,0,0,0,0)] == -2*(alpha+1)*(alpha+2)
    homogeneous_checks.append({'alpha':str(alpha),'coefficient_s_u_squared':str(4-alpha*alpha),
                               'status':'equilibrium, full H2, bE^2 and b^3 assertions passed'})

out = {
    'python': platform.python_version(),
    'dependencies': 'standard library only; fractions.Fraction exact arithmetic',
    'units': 'oscillator units hbar=m=omega_trap=1',
    'input': {'c':1,'lambda':'4 sqrt(2)','R':'sqrt(12)',
              'A':'[[s+u+v,kxy,kxz],[kxy,s-u+v,kyz],[kxz,kyz,s-2v]]'},
    'normal_coordinates': {'b':'sqrt(12)*s','e1':'sqrt(8)*u','e2':'sqrt(24)*v',
                           't1,t2,t3':'sqrt(8)*(kxy,kxz,kyz)'},
    'total_potential_degree_0':show(degree(V,0)),
    'total_potential_degree_1':show(degree(V,1)),
    'total_potential_degree_2':show(degree(V,2)),
    'total_potential_degree_3':show(H3),
    'hessian_eigenvalues':[3,'3/4','3/4','3/2','3/2','3/2'],
    'all_permutation_parities_checked':parity_counts,
    'resonant_vibrational_occupations_nb_ne':resonant_pairs,
    'omega_b':wb,'omega_E':we,'omega_T':wt,
    'g_times_R':g_times_R,
    'g_times_lambda_one_third':g_times_R/R_at_lambda1,
    'homogeneous_family_checks':homogeneous_checks,
    'status':'All exact assertions passed. This is local Taylor/representation algebra, not a numerical spectrum or remainder proof.'
}
print(json.dumps(out,ensure_ascii=False,indent=2))
