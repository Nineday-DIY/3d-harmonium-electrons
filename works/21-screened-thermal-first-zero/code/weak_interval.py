"""Uniform continuous-time bounds from oscillator comparison and weighted Jensen."""
import argparse
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path

from mpmath import iv

iv.dps = 35
I = iv.mpf
HERE = Path(__file__).resolve().parent
CLASSES = json.loads((HERE / 'classes.json').read_text())['classes']
OMEGAS = tuple(I(k)/100 for k in (60, 68, 76, 82, 86, 90, 93, 96, 98, 99, 100))


def high(x):
    return math.nextafter(float(x.b), math.inf)


def low(x):
    return math.nextafter(float(x.a), -math.inf)


@lru_cache(None)
def gauss(key, eta, btext, rank):
    b, w = I(btext), OMEGAS[rank]
    lengths = tuple(map(int, key))
    x = eta*iv.exp(-b*w)
    tr = (1-iv.exp(-b))**7*(1-x)
    sites = []
    for g, n in enumerate(lengths):
        tr /= 1-x**n
        sites.extend((g,n,i) for i in range(n))
    row = CLASSES[key]
    mass = row['size']*tr**3*iv.exp(-21*b*(w-1)/2)
    size, pos, neg, fourth = [I(0) for _ in range(4)]
    variances = []
    for group in row['groups'].values():
        i,j = group['representative_edge']
        a,n,k = sites[i]
        c,l,t = sites[j]
        v = ((1+x**n)/(1-x**n)+(1+x**l)/(1-x**l))/(2*w)
        if a == c:
            d = abs(t-k)
            v -= (x**d+x**(n-d))/(w*(1-x**n))
        f = Fraction(group['signed_coefficient'])
        coeff = I(f.numerator)/f.denominator
        count = group['count']
        variances.append((count,v))
        size += count*3*v/28
        if f < 0:
            pos -= count*coeff*v/2
        elif f > 0:
            neg += count*coeff*v/2
            fourth += count*coeff*v**2/8
    if key == '1111112':
        vc = (1+x)/(2*w*(1-x))
        va = (1-x)/(2*w*(1+x))
        pos, neg = (15*vc+45*va)/56, 60*vc/56
    return mass, [I(1), size, pos, neg, fourth], variances


@lru_cache(None)
def yukawa_mean(ktext, varlo, varhi):
    v, k = I([varlo,varhi]), I(ktext)
    # Even Taylor polynomial for exp(-k*r), integrated under a Maxwell law.
    result = I(0)
    for j in range(11):
        mean = (2*v)**(I(j-1)/2)*iv.gamma(I(j+2)/2)/iv.gamma(I(3)/2)
        result += (-k)**j*mean/math.factorial(j)
    if k > 0:
        # Bound the Maxwell radial integral by the constant density at contact.
        y = 1/(v*k*k)
        contact = iv.sqrt(2/iv.pi)/(v**(I(3)/2)*k*k)
        result = min(result.b,contact.b,(contact*(1-3*y+15*y*y)).b)
    return result.b


def floor_energy(lam, kap, w):
    if w == 1 or lam == 0:
        return I(0)
    left, right = I(0), I(80)
    def derivative(r):
        return (1-w*w)*r**3-8*lam*(1+kap*r)*iv.exp(-kap*r)
    assert derivative(right)>0
    for _ in range(35):
        mid = (left+right)/2
        val = derivative(mid)
        if val > 0:
            right = mid
        elif val < 0:
            left = mid
        else:
            break
    return 28*(lam*iv.exp(-kap*right)/right+(1-w*w)*left**2/16)


def bounds(btext, left, right, alpha, screen_tail=False):
    b, l0, l1 = I(btext), I(left), I(right)
    kap0 = I(alpha)/max(I(1),l0**(I(1)/3))
    kap1 = I(alpha)/max(I(1),l1**(I(1)/3))
    # Dropping repulsion from the upper comparison also covers all larger alpha.
    factors = [iv.exp(-b*floor_energy(I(0) if screen_tail else l0,kap0,w)) for w in OMEGAS]
    num, quartic, zhi, masslo, masshi = [I(0) for _ in range(5)]
    for key, record in CLASSES.items():
        for eta in (1,-1):
            upper, lower = [None]*5, [I(0) for _ in range(4)]
            for j,w in enumerate(OMEGAS):
                mass, moments, variances = gauss(key,eta,btext,j)
                for i, moment in enumerate(moments):
                    ub = (mass*moment*factors[j]).b
                    upper[i] = ub if upper[i] is None else min(upper[i],ub)
                # Any positive quadratic size bias increases E[z(t)] by <=2*vmax.
                # Its covariance with a decreasing radial pair potential is <=0.
                vmax = (1+iv.exp(-b*w))/(2*w*(1-iv.exp(-b*w)))
                vmean = sum(n*yukawa_mean(low(kap1), low(v), high(v)) for n,v in variances)
                logw = -b*(l1*vmean + (1-w*w)*7*moments[1]/4)
                for i in range(4):
                    bias = b*(1-w*w)*vmax if i else I(0)
                    lower[i] = max(lower[i],(mass*moments[i]*iv.exp(logw-bias)).a)
            char = record['signed_chi']
            num += upper[2]-lower[3]
            quartic += upper[4]
            zhi += char*(upper[0] if char>=0 else lower[0])
            masslo += char*(lower[1] if char>=0 else upper[1])
            masshi += char*(upper[1] if char>=0 else lower[1])
    out = dict(interval=[left,right], alpha=alpha, all_larger_alpha=screen_tail,
               N2_upper=high(num), fourth_upper=high(quartic), Z_upper=high(zhi))
    qlo, qhi = I('.07'), I('.075')
    common = num+qhi*qhi*quartic
    if common<0 and zhi>0:
        out['D_upper_on_common_q_0p07_to_0p075'] = high(qlo*qlo*common/zhi)
    if masslo>0 and zhi>0 and num<0:
        mlo = masslo/zhi
        out.update(a2_upper=high(num/masshi), m_lower=low(mlo),
                   X_band_open=low(iv.sqrt(-num*mlo/quartic)))
        v = num+I('1.1')**2*quartic/mlo
        if v<0:
            out['D_at_1p10_upper'] = high(v*I('1.1')**2/masshi)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--edges', nargs='+', required=True)
    ap.add_argument('--b', default='.48')
    ap.add_argument('--alpha', nargs='+', default=['0','.25'])
    ap.add_argument('--screen-tail', action='store_true')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    rows = []
    for a in args.alpha:
        for l,r in zip(args.edges,args.edges[1:]):
            row = bounds(args.b,l,r,a,args.screen_tail)
            rows.append(row)
            print(row,flush=True)
    if args.output:
        args.output.write_text(json.dumps(dict(b=args.b,rows=rows),indent=2)+'\n')
