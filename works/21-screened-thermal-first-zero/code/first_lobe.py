"""Full marked finite-grid moments and independent histogram replay of the short lobe."""
import argparse
import json
from math import comb, factorial
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import brentq
from scipy.stats import t


def real_roots(poly, limit):
    return sorted(z.real for z in poly.roots() if abs(z.imag)<1e-8 and 0<z.real<limit)


def bernstein_min(coef, end):
    degree=len(coef)-1
    return min(sum(coef[i]*end**i*comb(j,i)/comb(degree,i) for i in range(j+1))
               for j in range(degree+1))


def measure(raw, den, signed_hist, width):
    mass, zm=den
    m=zm/mass
    # Locate only the positive lobe growing from the origin.
    indices=[2,3,4,*range(6,13)]
    coeff=[(-1.)**j*float(raw[i])/(float(factorial(2*j+1))*mass*m**j)
           for j,i in enumerate(indices,1)]
    if coeff[0]<=0:
        return None
    poly=Polynomial(coeff)
    remainder=raw[13]/(float(factorial(23))*mass*m**11)
    roots=real_roots(poly,25.)
    if not roots:
        return None
    u=roots[0]
    lo=hi=None
    for relative in (1e-7,1e-6,1e-5,.0001,.001,.01,.03,.10,.30):
        a,b=u*(1-relative),u*(1+relative)
        if bernstein_min([*coeff,-remainder],a)>0 and poly(b)+remainder*b**10<0:
            lo,hi=np.sqrt([a,b])
            break
    if lo is None:
        return None
    signal=Polynomial([0.,*coeff])
    points=real_roots(signal.deriv(),u)
    peak_u=max(points,key=signal)
    radii=(np.arange(len(signed_hist))+.5)*width if signed_hist is not None else None
    def direct(x):
        if radii is None:
            return np.nan
        return (np.sinc(x*radii/(np.pi*np.sqrt(m)))-1)@signed_hist/mass
    # Direct bin-midpoint j0 root nearest the moment crossing.
    left,right=np.sqrt(u)*.85,np.sqrt(u)*1.15
    histroot=brentq(direct,left,right) if direct(left)*direct(right)<0 else np.nan
    return np.array([np.sqrt(u),lo,hi,histroot,np.sqrt(peak_u),signal(peak_u),
                     direct(np.sqrt(peak_u)),remainder*peak_u**11,np.sqrt(u/m),np.sqrt(m)])


def run(source):
    src=np.load(source)
    cl=src['classes']
    w=cl[:,2].astype(float)*cl[:,4].astype(float)
    marks=np.einsum('c,cbslk->bslk',w,src['values'][:,:,1])
    den=np.einsum('c,cbslk->bslk',w*cl[:,3].astype(float),src['values'][:,:,1,...,:2])
    coarse_marks=np.einsum('c,cbslk->bslk',w,src['values'][:,:,0])
    coarse_den=np.einsum('c,cbslk->bslk',w*cl[:,3].astype(float),src['values'][:,:,0,...,:2])
    hist=src['histogram_weighted'] if 'histogram_weighted' in src else np.einsum('c,cbslh->bslh',w,src['histogram'][:,:,:,:,1])
    n=len(marks)
    rows=[]
    paired={}
    deltas=[]
    for s,pot in enumerate(('bare','screen')):
        for l,lam in enumerate(src['couplings']):
            parts=[a[:,s,l] for a in (marks,den,hist)]
            averages=[a.mean(axis=0) for a in parts]
            center=measure(*averages,float(src['histwidth']))
            if center is None:
                continue
            deleted=[measure(*[(n*mean-part[j])/(n-1) for mean,part in zip(averages,parts)],
                             float(src['histwidth'])) for j in range(n)]
            good=[r for r in deleted if r is not None]
            halfwidth=None
            if len(good)==n:
                halfwidth=t.ppf(.975,n-1)*np.sqrt(n-1)*np.std(good,axis=0)
            def serial(a):
                return [float(v) if np.isfinite(v) else None for v in a]
            coarse_parts=[a[:,s,l] for a in (coarse_marks,coarse_den)]
            coarse_av=[a.mean(axis=0) for a in coarse_parts]
            coarse=measure(*coarse_av,None,width=0.)
            coarse_loo=[measure(*[(n*mean-part[j])/(n-1) for mean,part in zip(coarse_av,coarse_parts)],
                                None,width=0.) for j in range(n)]
            if pot=='bare':
                paired[l]=(center,deleted,coarse,coarse_loo)
            elif l in paired:
                other,other_deleted,other_coarse,other_cloo=paired[l]
                differences=[a-b for a,b in zip(deleted,other_deleted) if a is not None and b is not None]
                half=None
                if len(differences)==n:
                    half=serial(t.ppf(.975,n-1)*np.sqrt(n-1)*np.std(differences,axis=0))
                drift=err=q_drift=q_err=None
                if coarse is not None and other_coarse is not None:
                    drift=(center[0]-other[0])-(coarse[0]-other_coarse[0])
                    q_drift=(center[8]-other[8])-(coarse[8]-other_coarse[8])
                    drifts=[(a[0]-b[0])-(c[0]-d[0]) for a,b,c,d in
                            zip(deleted,other_deleted,coarse_loo,other_cloo) if all(v is not None for v in (a,b,c,d))]
                    if len(drifts)==n:
                        err=t.ppf(.975,n-1)*np.sqrt(n-1)*np.std(drifts)
                        q_drifts=[(a[8]-b[8])-(c[8]-d[8]) for a,b,c,d in
                                  zip(deleted,other_deleted,coarse_loo,other_cloo)]
                        q_err=t.ppf(.975,n-1)*np.sqrt(n-1)*np.std(q_drifts)
                deltas.append(dict(coupling=float(lam),delta=serial(center-other),halfwidth95=half,
                                   X_shift_drift=drift,X_shift_drift_halfwidth95=err,
                                   q_shift_drift=q_drift,q_shift_drift_halfwidth95=q_err))
            rows.append(dict(coupling=float(lam),potential=pot,center=serial(center),
                             jackknife_halfwidth95=serial(halfwidth) if halfwidth is not None else None,
                             successful_deletions=len(good)))
    return dict(source=source.name,fields=['X1','moment_lower','moment_upper','hist_X1',
                'peak_X','peak_D','hist_peak_D','degree20_peak_remainder','q1','rms'], rows=rows,
                paired_screen_shift=deltas,blocks=n,scope='First positive lobe on the finite time grid. Polynomial bracket uses empirical absolute order-22 moments. Statistical intervals exclude time bias.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(run(args.source),indent=2,allow_nan=False)+'\n')
