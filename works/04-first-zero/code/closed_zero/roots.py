"""Enclose closed-shell ground-state readouts and exclude earlier roots at fixed coupling."""
import argparse
import csv
import json
from fractions import Fraction as F
from functools import cache
from math import ceil, floor, isqrt
from pathlib import Path

from firstorder import FirstOrder, I, _exp_minus, iv, probe


POLY = {1: (0, F(3,7), F(9,56)),
        2: (0, F(15,19), F(9,76), F(-3,76), F(27,1520))}


def sqrt_up(x):
    x = F(x)
    scale = 10**52
    return F(isqrt(x.numerator*scale**2//x.denominator)+1, scale)


def poly(co, l, r):
    val = iv(0)
    for c in reversed(co):
        val = val*I(l,r)+c
    return val


def differentiated(co):
    return tuple(i*c for i,c in enumerate(co) if i)


@cache
def free(j,l,r,order=0):
    c = POLY[j]
    for _ in range(order):
        d = differentiated(c) + (0,)
        c = tuple(a-b for a,b in zip(d,c))
    return -I(_exp_minus(r).lo,_exp_minus(l).hi)*poly(c,l,r)


def mag(i):
    return max(abs(i.lo),abs(i.hi))


class GroundState:
    def __init__(self, response, exponent, multiplier=1):
        self.src = response
        self.j, self.n = j,n = response.J,response.N
        self.lam = lam = F(multiplier,10**exponent)
        self.ef = ef = F(33 if j==1 else 117,2)
        self.B = F(n*n-4,4*(n-1))
        self.edges = edges = n*(n-1)//2
        self.bmax = F(3*(n-2),2*n*(n-1))
        self.v2 = F(14 if j==1 else 72)
        self.contact = F(31,4) if j==1 else F(1945,64)
        pi = probe.PI
        c0 = iv(self.contact)/(2*pi*(2*pi).sqrt())
        true_mu = (iv(2)/pi).sqrt()*(F(83,4) if j==1 else F(7905,64))
        if response.mu:
            umax = (iv(4 if j==1 else 5)/pi.sqrt()).hi
            self.mean = (2*pi*c0).hi
            v2bound = (16*pi.sqrt()*(iv(1)-iv(1)/iv(2).sqrt())*c0).hi
            singles = n*umax**2/4
            self.c2 = iv(0)  # signed breathing term used for bare Coulomb
        else:
            umax = (iv(12 if j==1 else 26)/pi.sqrt()).hi
            self.mean = true_mu.hi
            singles = min(n*umax**2/4, 2*umax*self.mean-4*true_mu.lo**2/n)
            v2bound = self.v2-true_mu.lo**2/edges
            self.c2 = true_mu*true_mu/(16*ef)
        fock_data=json.loads(Path(__file__).with_name("fock.json").read_text(encoding="utf8"))
        projected=F(fock_data["singles_norm_upper"][f"{j},{response.mu}"])
        self.sigma = sig = sqrt_up(min(singles,projected**2)+v2bound)
        self.kappa = kap = 1-lam*self.mean/2
        assert lam*self.mean < 1 and kap > 0
        self.U = sig/(2*kap)
        self.ru = self.U*sqrt_up(2*(ef+2))
        self.M = max(self.mean/2,sqrt_up(n*edges*(ef+2)/8))
        self.dx = self.M*self.U
        self.w = sqrt_up(sig**2-4*self.c2.lo)/2+lam*self.dx

    def origin(self):
        j,n,ef,lam = self.j,self.n,self.ef,self.lam
        # Sign of the exact numerator; |D0|/q² >= (3/10) P'(0) up to z=1/2.
        curvature = F(3,10)*POLY[j][1]
        error = n*self.bmax/6*(2*lam*sqrt_up(ef)*self.ru+lam**2*self.ru**2)
        return curvature-error

    def readout_source(self,l,r,d0):
        n,j = self.n,self.j
        trpoly = (4,-1) if j==1 else (10,-5,F(1,2))
        trace = _exp_minus(l/2).hi*mag(poly(trpoly,l,r))
        hs = sqrt_up(F(2*(n-1),3)*mag(d0)+2*trace**2/n)
        parallel = F(3,2*(n-1))
        singles = sqrt_up(n)*(parallel-self.bmax)*trace+sqrt_up(2)*parallel*hs
        weighted_square = F(57,224) if self.j==1 else F(3597,18050)
        return min(self.B,sqrt_up(singles**2+weighted_square/(2*l)))

    def bounds(self,l,r,derivative=False,force=False):
        n,lam = self.n,self.lam
        d = free(self.j,l,r,int(derivative))
        bound = (F(3,2)*self.B/l if derivative else self.B)
        trace_error = 2*bound*lam*self.U
        rough = d+I(-trace_error,trace_error)
        if not force and rough.hi<0 and not derivative:
            return rough, None
        if derivative:
            low, high = self.src.derivative(l,r)
            s = I(low,high)
            norm = bound
            tail = cross = F(0)
        else:
            same,tail,cross = self.src.parts(l,r)
            s = same+I(-tail-cross,tail+cross)
            norm = self.readout_source(l,r,d)
        base = d+lam*s
        common = 2*norm*self.dx
        uncentered = common+bound*self.U**2
        error = lam**2*uncentered
        val = base+I(-error,error)
        if self.c2.hi and not derivative:
            z = I(l,r)
            dbb = d+(2*z*free(self.j,l,r,1)+z*z*free(self.j,l,r,2))/self.ef
            err_b = lam**2*(common+bound*(2*sqrt_up(self.c2.hi)*self.w+self.w**2))
            val_b = base+lam**2*self.c2*dbb+I(-err_b,err_b)
            val = I(max(val.lo,val_b.lo),min(val.hi,val_b.hi))
        result = val/I(F(1),1+lam**2*self.U**2)
        return I(max(result.lo,rough.lo),min(result.hi,rough.hi)), (s,tail,cross,error)


def outward(x,upper):
    scale=10**64
    return str(F((ceil if upper else floor)(x*scale),scale))


def certify(state, center, stepsize=F(1,1024)):
    cell_count=0
    def negative(l,r):
        nonlocal cell_count
        bound,_=state.bounds(l,r)
        if bound.hi<0:
            cell_count+=1
            return r,bound.hi
        if r-l<=stepsize:
            return l,None
        mid=(l+r)/2
        end,val=negative(l,mid)
        if end<mid:
            return end,val
        end,extra=negative(mid,r)
        return end,extra if extra is not None else val

    l=F(1,2)
    last=None
    if state.origin()>0:
        while l<center+5:
            r=l+1
            end,val=negative(l,r)
            if val is not None:
                last=val
            l=end
            if end<r:
                break
    pos=None
    for k in range(0, min(200,2*ceil(center+18-l))+1):
        p=l+F(k,2)
        bound,_=state.bounds(p,p)
        if bound.lo>0:
            pos=p
            break
    ctr=F(round(center*256),256)
    _,parts=state.bounds(ctr,ctr,force=True)
    row=dict(negative_through=str(l) if last is not None else "",positive_at="",
             negative_upper=outward(last,True) if last is not None else "",
             positive_lower="",cells=cell_count,origin_margin=outward(state.origin(),False),
             diagnostic_z=str(ctr),linear_lower=outward(parts[0].lo,False),
             linear_upper=outward(parts[0].hi,True),weighted_tail=outward(state.lam*parts[1],True),
             weighted_cross=outward(state.lam*parts[2],True),quadratic_radius=outward(parts[3],True),
             slope_lower="",flank_margin="",flank_halfwidth="",flank_offset="")
    if pos is None:
        return row
    a,b=l,pos
    while b-a>stepsize:
        m=(a+b)/2
        if state.bounds(m,m)[0].lo>0:
            b=m
        else:
            a=m
    row.update(positive_at=str(b),positive_lower=outward(state.bounds(b,b)[0].lo,False))
    if last is not None:
        if hasattr(state.src,"derivative"):
            slope=None
            a=l
            while a<b:
                p=min(b,a+F(1,64))
                val=state.bounds(a,p,True)[0].lo
                slope=val if slope is None else min(slope,val)
                a=p
                if val<=0:
                    break
            if slope is not None and slope>0:
                row["slope_lower"]=outward(slope,False)
        h=F(1,64)
        for offset in (F(1,2),F(1),F(2)):
            if l-offset-h<=0: continue
            flank=min(-state.bounds(l-offset-h,l-offset+h)[0].hi,
                      state.bounds(b+offset-h,b+offset+h)[0].lo)
            if flank>0:
                row.update(flank_margin=outward(flank,False),flank_halfwidth=str(h),flank_offset=str(offset))
                break
    return row


def balance(j,e):
    # Used only to choose the diagnostic/search range.
    import math
    k=(279/224 if j==1 else 10503/4864)/math.sqrt(2*math.pi)
    a,b=8.,130.
    for _ in range(60):
        z=(a+b)/2
        p=sum(float(c)*z**i for i,c in enumerate(POLY[j]))
        if z>e*math.log(10)+math.log(z*z*p/k):
            b=z
        else:
            a=z
    return (a+b)/2


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--cutoff",type=int,default=200)
    p.add_argument("--shells",type=int,nargs="+",default=[1,2])
    p.add_argument("--exponents",type=int,nargs="+",default=[12,18,24,8,7,6,5,4,3,2])
    p.add_argument("--mu",type=int,choices=(0,1),default=0)
    args=p.parse_args()
    with args.output.open("w",newline="",encoding="utf8") as out:
        writer=None
        for j in args.shells:
            src=FirstOrder(j,args.mu,args.cutoff)
            for e in args.exponents:
                state=GroundState(src,e)
                row=dict(J=j,N=state.n,mu=args.mu,exponent=e,cutoff=args.cutoff)
                # The smoothing displacement at the two weak anchors is tiny.
                # Resolve it separately from the much larger shell separation.
                bits = 39 if e>=24 else 34 if e>=18 else 29 if e>=12 else 16 if e>=7 else 11
                row.update(certify(state,balance(j,e),F(1,2**bits)))
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()
                print(j,e,row["negative_through"],row["positive_at"],row["slope_lower"],flush=True)
