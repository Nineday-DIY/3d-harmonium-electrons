"""Independent rational lower bound for the complete edge-transposition action."""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import json


def sqrt_down(x):
    unit = 10**10
    return F(isqrt(x.numerator*unit**2//x.denominator),unit)


def sqrt_up(x):
    return sqrt_down(x)+F(1,10**10)


def down_string(x):
    n=(x*10**10).__floor__()
    return f"{n//10**10}.{n%10**10:010d}"


def main():
    amin,amax=F("1.18504912"),F("1.18504913")
    assert (amin**3-F(1,4))**2<2<(amax**3-F(1,4))**2
    dmin,dmax=2*amin,2*amax
    r6lo,r6hi=F("1.81712059"),F("1.81712060")
    assert r6lo**3<6<r6hi**3
    here=Path(__file__).resolve().parent
    audit=json.loads((here.parent/"edge_match/sos_audit.json").read_text(encoding="utf-8"))
    radii=[F(k) for k in ("0.40","0.60","0.80","0.95")]
    floors=[F(k) for k in ("0.02299","0.04599","0.06499","0.07349")]
    speeds=[sqrt_down(2*k) for k in floors]
    for row,rad,k in zip((audit[key] for key in ("0p40","0p60","0p80","0p95")),radii,floors,strict=True):
        error=F(row["residual_interval"].strip("[]").split(",")[1].strip())
        assert F(row["radius"])==rad and F(row["level"])-error>k
    R,v=radii[-1],speeds[-1]
    steps=2048
    tail=sum((2*R/steps)*max(vel*min(1,R*j/(steps*rad)) for rad,vel in zip(radii,speeds))
             for j in range(steps))
    u_max,n=F("0.098"),64
    assert (F(1,2)-u_max)*dmin>R
    best=(v/4,250)
    # f=.5 ± u. Only the exchanged pair supplies the excess potential.
    for j in range(250):
        el,eh=F(j,1000),F(j+1,1000)
        E=eh*(2*dmax+eh)
        extra=F(0)
        for i in range(n):
            ul,uh=u_max*i/n,u_max*(i+1)/n
            r=sqrt_up(6*(2*amax*uh)**2+3*(F(1,4)-ul**2)*E)
            if r<=r6lo:
                lower=1/r+r**2/12+21/r6hi-9*amax**2
                extra+=max(0,sqrt_down(max(F(0),2*lower))-v)
        best=min(best,(v*el+2*(dmin+el)*u_max*extra/n,j))
    direct=tail+v*(dmin-2*R)+best[0]
    via=tail+2*v*(dmin-2*R)
    edge=min(direct,via)
    # For far channels one inner shell already suffices with just these inputs.
    r=radii[1]
    rt=sum(2*r/steps*max(vel*min(1,r*j/(steps*rad)) for rad,vel in zip(radii,speeds))
           for j in range(steps))
    far=rt+speeds[1]*min(sqrt_down(F(8))*amin-2*r,2*(dmin-2*r))
    assert min(edge,far)>F("0.6882707959")
    out={k:down_string(val) for k,val in dict(both_tails=tail,single_gain=best[0],
             via_third=via,edge=edge,far=far).items()}
    out.update(excess_index=best[1],radii=list(map(str,radii)),floors=list(map(str,floors)))
    (here/"four_shells.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    main()
