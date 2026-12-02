"""Paired finite-grid interpolation at the zero of the full marked curvature."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import brentq
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from report import contrast

FIELDS = ['lambda_zero','linear_log_ratio_zero','a2_slope','a4_at_zero',
          'X1_over_sqrt_delta_lambda','peak_over_delta_lambda_squared',
          'critical_gap_moment_proxy','predicted_R_at_32p8','predicted_R_at_33p4',
          'predicted_R_at_35p5','fitted_rms_at_zero']


def fit(raw, score, classes, knots):
    ctype, eta = classes[:, 0], classes[:, 1]
    swap = np.flatnonzero((ctype=='1111112') & (eta=='1')).item()
    inv = np.flatnonzero((ctype=='2222') & (eta=='-1')).item()
    ratio, slopes = contrast(raw,classes,swap,inv,score)
    weights = classes[:, 2].astype(float)*classes[:, 4].astype(float)
    zweights = weights*classes[:, 3].astype(float)
    mass = np.einsum('c,clsk->lsk',zweights,raw[:,:2,...,0])
    zm = np.einsum('c,clsk->lsk',zweights,raw[:,:2,...,1])
    m = zm/mass
    a2 = -weights[:,None,None,None]*raw[:,:2,...,2]/(6*zm)
    a4 = weights[:,None,None,None]*raw[:,:2,...,3]/(120*zm*m)
    abs6 = np.einsum('c,clsk->lsk', weights,raw[:,:2,...,5])/(5040*zm*m*m)
    neg, pos = -a2[swap], a2.sum(axis=0)-a2[swap]
    intrinsic4 = (a4.sum(axis=0)-a4[swap])/pos+a4[swap]/neg
    output = []
    for level in range(2):
        both = []
        for s in range(2):
            idx = (level,s)
            r = ratio[idx][...,1]
            curve = CubicHermiteSpline(knots,r,slopes[idx][...,1])
            critical = curve.derivative().derivative().roots(extrapolate=False)
            assert np.min(curve.derivative()(np.r_[knots,critical]))>0 and r[0]<0<r[1]
            root = brentq(curve,*knots)
            amp = np.exp(np.interp(root,knots,np.log(pos[idx])))
            slope = amp*curve.derivative()(root)
            quartic = amp*np.interp(root,knots,intrinsic4[idx])
            assert quartic<0
            c6 = np.exp(np.interp(root,knots,np.log(abs6[idx])))
            both.append([root,np.interp(0,r,knots),slope,quartic,
                         np.sqrt(-slope/quartic),slope**2/(4*abs(quartic)),
                         np.sqrt(abs(quartic)/c6),*curve([32.8,33.4,35.5]),
                         np.sqrt(np.interp(root,knots,m[idx]))])
        output.append([*both,np.subtract(both[1],both[0])])
    return np.array(output)


def tangent(path,anchor):
    src=np.load(path)
    cl=src['classes']
    swap=np.flatnonzero((cl[:,0]=='1111112') & (cl[:,1]=='1')).item()
    inv=np.flatnonzero((cl[:,0]=='2222') & (cl[:,1]=='-1')).item()
    i=np.flatnonzero(src['couplings']==anchor).item()
    data,score=src['values'][...,[i],:],src['derivatives'][...,[i],:]
    count=data.shape[1]
    def evaluate(values,derivatives):
        r,prime=contrast(values,cl,swap,inv,derivatives)
        roots=(anchor-r/prime)[...,0,1]
        return np.column_stack([roots,roots[:,1]-roots[:,0]])
    av,ds=data.mean(axis=1),score.mean(axis=1)
    y=evaluate(av,ds)
    leave=np.array([evaluate((count*av-data[:,j])/(count-1),(count*ds-score[:,j])/(count-1))
                    for j in range(count)])
    factor=t.ppf(.975,count-1)*np.sqrt(count-1)
    return dict(source=path.name,anchor=anchor,fields=['bare','screen','paired_shift'],
                local_newton=y[1].tolist(),halfwidth95=(factor*leave[:,1].std(axis=0)).tolist(),
                grid_drift=(y[1]-y[0]).tolist(),drift_halfwidth95=(factor*(leave[:,1]-leave[:,0]).std(axis=0)).tolist(),
                scope='One Newton step at the fixed anchor on each time grid. Interpolation bias and continuum error excluded.')


def run(path,knots):
    src=np.load(path)
    selected=[np.flatnonzero(src['couplings']==k).item() for k in knots]
    values=np.take(src['values'],selected,axis=4)
    scores=np.take(src['derivatives'],selected,axis=4)
    count=values.shape[1]
    def evaluate(raw,score):
        return fit(raw,score,src['classes'],knots)
    point=evaluate(values.mean(axis=1),scores.mean(axis=1))
    rows=np.array([evaluate((values.sum(axis=1)-values[:,j])/(count-1),
                            (scores.sum(axis=1)-scores[:,j])/(count-1)) for j in range(count)])
    factor=t.ppf(.975,count-1)*np.sqrt(count-1)
    def midpoint_probe(est):
        roots,slope,quartic,rms=est[:2,0],est[:2,2],est[:2,3],est[:2,-1]
        lam=roots.mean()
        curvature=(lam-roots)*slope
        side=np.argmin(roots)
        q=np.sqrt(-curvature[side]/(2*quartic[side]))/rms[side]
        u=(q*rms)**2
        return np.r_[lam,q,curvature*u+quartic*u*u]
    probe_errors=factor*np.asarray([midpoint_probe(row[1]) for row in rows]).std(axis=0)
    result = dict(source=path.name,knots=knots.tolist(), fields=FIELDS,
                axis=['bare','screen','screen_minus_bare'],blocks=count,
                bead_count=int(src['beads']),fine=point[1].tolist(),
                fine_halfwidth95=(factor*rows[:,1].std(axis=0)).tolist(),
                fine_minus_coarse=(point[1]-point[0]).tolist(),
                drift_halfwidth95=(factor*(rows[:,1]-rows[:,0]).std(axis=0)).tolist(),
                local_quartic_probe=dict(fields=['mid_lambda','common_q','D_bare','D_screen'],
                    center=midpoint_probe(point[1]).tolist(),halfwidth95=probe_errors.tolist()),
                scope='Hermite interpolation of the endpoint log ratios and slopes on the finite grid. Interpolation and continuum errors are excluded from Student intervals.')
    if 'bare_alpha_response' in src:
        alpha_scores = np.take(src['bare_alpha_response'], selected, axis=4)
        classes = src['classes']
        swap = np.flatnonzero((classes[:,0]=='1111112') & (classes[:,1]=='1')).item()
        inv = np.flatnonzero((classes[:,0]=='2222') & (classes[:,1]=='-1')).item()

        def critical_response(raw, derivative, source, estimate):
            r, slope = contrast(raw, classes, swap, inv, derivative)
            _, response = contrast(raw, classes, swap, inv, source)
            derivatives = []
            for level in (0,1):
                root = estimate[level,0,0]
                curve = CubicHermiteSpline(knots, r[level,0,:,1], slope[level,0,:,1])
                at_root = np.interp(root, knots, response[level,0,:,1])
                c2 = -at_root/curve.derivative()(root)
                shift = c2*float(src['screen_strength'])**2
                derivatives.append([c2, shift, estimate[level,2,0]-shift])
            return np.array(derivatives)

        arrays = [values, scores, alpha_scores]
        means = [a.mean(axis=1) for a in arrays]
        direct = critical_response(*means, point)
        deleted = np.array([critical_response(*[(count*av-a[:,j])/(count-1)
                           for av,a in zip(means,arrays)],rows[j]) for j in range(count)])
        result['bare_kubo_at_fitted_root'] = dict(
            fields=['dlambda_dalpha_squared','quadratic_shift_at_screen','finite_shift_minus_quadratic'],
            fine=direct[1].tolist(),halfwidth95=(factor*deleted[:,1].std(axis=0)).tolist(),
            grid_drift=(direct[1]-direct[0]).tolist(),
            definition='Linear interpolation of the imaginary-time alpha-squared score at the bare Hermite root, divided by minus the local Hermite slope.')
    return result


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('source',type=Path)
    arg.add_argument('--knots',nargs=2,type=float,default=[30,36])
    arg.add_argument('--tangent',type=float)
    arg.add_argument('--output',type=Path,required=True)
    opts=arg.parse_args()
    result=run(opts.source,np.array(opts.knots)) if opts.tangent is None else tangent(opts.source,opts.tangent)
    opts.output.write_text(json.dumps(result,indent=2)+'\n')
