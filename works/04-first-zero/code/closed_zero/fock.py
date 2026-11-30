"""Bound the single-excitation Coulomb variance before coupling to virtual shells."""
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import factorial, prod, isqrt
import argparse
import json
import sympy as sp

from firstorder import iv, I, probe

x = sp.symbols("x0:3")
y = sp.symbols("y0:3")
h = sp.Symbol("h")


def orbit(levels, xyz):
    # Norm squared of this unnormalized Cartesian Hermite polynomial.
    return prod(sp.hermite(n, t) for n, t in zip(levels, xyz))


def norm(levels):
    return prod(2**n*factorial(n) for n in levels)


@cache
def conditional(k, axis):
    # y has mean h*x and variance (1-h)/2 in the Gaussian convolution.
    return sum(sp.binomial(k,2*j)*sp.factorial2(2*j-1)*((1-h)/2)**j*(h*x[axis])**(k-2*j)
               for j in range(k//2+1))


def convolve(expr):
    return sum(co*prod(conditional(k,i) for i,k in enumerate(powers))
               for powers,co in sp.Poly(expr,*y).terms())


def radial_moments(expr):
    # <polynomial(x)> under pi^(-3/2) exp[-(1+alpha*h)|x|²].
    groups={}
    for powers,co in sp.Poly(expr,*x).terms():
        if any(i%2 for i in powers):
            continue
        k=sum(powers)//2
        groups[k]=groups.get(k,0)+co*prod(sp.factorial2(i-1) for i in powers)/2**k
    return groups


def numerator(moments,alpha,degree):
    return sp.Poly(sum(co*(1+alpha*h)**(degree-k) for k,co in moments.items()),h)


@cache
def kernels(j):
    occ=[i for i in product(range(j+1),repeat=3) if sum(i)<=j]
    gxx=sum(orbit(i,y)**2/norm(i) for i in occ)
    gxy=sum(orbit(i,y)*orbit(i,x)/norm(i) for i in occ)
    density=convolve(gxx)
    total=sp.Poly(0,h)
    removed=sp.Poly(0,h)
    # L is degree <=3J in space; both sides share a fixed denominator.
    k1,k2=3*j,2*j
    for i in set(tuple(sorted(state)) for state in occ):
        count=sum(tuple(sorted(state))==i for state in occ)
        L=2*orbit(i,x)*density-convolve(gxy*orbit(i,y))
        L=sp.Poly(L,*x).as_expr()
        total+=numerator(radial_moments(L**2),2,k1)*sp.Rational(2*count,norm(i))
        for a in occ:
            if any((m-n)%2 for m,n in zip(a,i)):
                continue
            overlap=numerator(radial_moments(L*orbit(a,x)),1,k2)
            removed+=overlap**2*sp.Rational(2*count,norm(i)*norm(a))
    def coeff(p):
        return [F(v) for v in reversed(p.all_coeffs())]
    return coeff(total),coeff(removed),k1,k2


def upper_sqrt(x):
    scale=10**18
    x=F(x)
    return F(isqrt(x.numerator*scale**2//x.denominator)+1,scale)


def horner(co,x):
    v=iv(0)
    for c in reversed(co):
        v=v*x+c
    return v


def single_norm(j,mu,grid):
    total,removed,k1,k2=kernels(j)
    result=F(0)
    for i in range(grid):
        a,b=F(i,grid),F(i+1,grid)
        if mu and b*b<F(1,2): continue
        arg=I(a*a,b*b)
        pos=horner(total,arg).hi/(1+2*a*a)**(k1+1)
        pos*=upper_sqrt(F(1,1)/(1+2*a*a))
        neg=max(0,horner(removed,arg).lo)/(1+b*b)**(2*k2+3)
        result+=upper_sqrt(max(0,pos-neg))/grid
    return 2*upper_sqrt(1/probe.PI.lo)*result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output")
    p.add_argument("--grid",type=int,default=512)
    args=p.parse_args()
    values={}
    for j,mu in ((1,0),(2,0),(1,1)):
        upper=single_norm(j,mu,args.grid)
        values[f"{j},{mu}"]=str(F(-(-upper*10**8//1),10**8))
        print(j,mu,float(upper),flush=True)
    with open(args.output,"w",encoding="utf8") as f:
        json.dump(dict(grid=args.grid,singles_norm_upper=values),f,indent=2)
        f.write("\n")
