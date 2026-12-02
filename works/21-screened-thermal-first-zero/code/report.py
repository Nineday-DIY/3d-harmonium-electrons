"""Project positive class blocks and track paired sampling and grid differences."""
import argparse
import json
from math import factorial, prod
from pathlib import Path

import numpy as np
from scipy.stats import t

from trace import EDGE, class_data

MOMENT_INDEX = np.array([2, 3, 4, *range(6, 13)])


def project(data, classes):
    chi = classes[:, 3].astype(float)
    mult = classes[:, 2].astype(float)
    harmonic_mass = classes[:, 4].astype(float)
    projs = []
    for parity in (1, -1):
        mult_p = mult * harmonic_mass * np.where(classes[:, 1] == '-1', parity, 1)
        contrib = data * mult_p[:, None, None, None, None]
        contrib[..., :2] *= chi[:, None, None, None, None]
        total = contrib.sum(axis=0)
        mass = total[..., 0]
        m2 = total[..., 1] / mass
        expansion = np.stack([total[..., k] / (mass * m2**j) * ((-1)**j / factorial(2*j+1))
                              for j, k in enumerate(MOMENT_INDEX, 1)], axis=-1)
        absolute_r6 = np.abs(contrib[..., 5]).sum(axis=0)
        remainder = absolute_r6 / (mass * m2**3 * factorial(7))
        signal = expansion @ (1.10**(2 * np.arange(1, 11)))
        class_c2 = -contrib[..., 2] / 6
        projs.append(np.concatenate([np.stack([mass, m2, signal, remainder], axis=-1),
                                     expansion[..., :3], np.moveaxis(class_c2, 0, -1)], axis=-1))
    return np.stack(projs)


def jack(data, classes):
    center = project(data.mean(axis=1), classes)
    count = data.shape[1]
    reduced = (data.sum(axis=1, keepdims=True) - data) / (count - 1)
    each = np.array([project(reduced[:, i], classes) for i in range(count)])
    errors = np.sqrt((count - 1) / count * np.square(each - each.mean(axis=0)).sum(axis=0))
    delta = center[:, :, 1] - center[:, :, 0]
    gap = each[:, :, :, 1] - each[:, :, :, 0]
    delta_error = np.sqrt((count - 1) / count * np.square(gap - gap.mean(axis=0)).sum(axis=0))
    time = each[:, :, 1]-each[:, :, 0]
    time_error = np.sqrt((count-1)/count * np.square(time-time.mean(axis=0)).sum(axis=0))
    time_gap = time[:, :, 1]-time[:, :, 0]
    time_gap_error = np.sqrt((count-1)/count * np.square(time_gap-time_gap.mean(axis=0)).sum(axis=0))
    return center, errors, delta, delta_error, time_error, time_gap_error, each


def harmonic(clock):
    cells, rows = [], []
    for cycles, eta, mult, chi, coeff, _, root, mass in class_data(clock):
        variance = np.square(EDGE @ root).sum(axis=1)
        moments = [1, 3*variance.mean()]
        for order in range(1, 11):
            edge_mom = prod(range(1, 2*order+2, 2)) * variance**order
            moments.append(edge_mom @ coeff)
            if order == 3:
                moments.append(edge_mom @ np.abs(coeff))
        cells.append([cycles, eta, mult, chi, mass])
        rows.append(moments)
    return project(np.array(rows)[:, None, None, None], np.array(cells))[:, 0, 0, 0, :7]


def conditional_sums(data, classes, parity):
    weights = classes[:, 2].astype(float) * classes[:, 4].astype(float)
    weights = weights * np.where(classes[:, 1] == '-1', parity, 1)
    coefficient = np.broadcast_to(weights[:, None], (len(weights), data.shape[-1])).copy()
    coefficient[:, :2] *= classes[:, 3].astype(float)[:, None]
    coefficient[:, 5] = np.abs(coefficient[:, 5])
    if coefficient.shape[-1] > 13:
        coefficient[:, 13] = np.abs(coefficient[:, 13])
    signs = coefficient[:, None, None, :] >= 0
    lower, upper = data[:, 2], data[:, 3]
    weights = coefficient[:, None, None, :]
    low = (weights*np.where(signs, lower, upper)).sum(axis=0)
    high = (weights*np.where(signs, upper, lower)).sum(axis=0)
    return low, high


def conditional_box(data, classes, parity):
    low, high = conditional_sums(data, classes, parity)
    output = []
    for lo, hi in zip(low.reshape(-1, low.shape[-1]), high.reshape(-1, high.shape[-1])):
        if lo[0] <= 0 or lo[1] <= 0:
            output.append(np.full((7, 2), np.nan))
            continue
        size = np.array([lo[1]/hi[0], hi[1]/lo[0]])
        raw = np.array([lo[0], hi[0]])
        harmonics = []
        for j, ix in enumerate(MOMENT_INDEX, 1):
            endpoints = (-1)**j/factorial(2*j+1) * (
                np.array([lo[ix], hi[ix]])[:, None, None] / raw[None, :, None] / size[None, None, :]**j)
            harmonics.append([endpoints.min(), endpoints.max()])
        signal = (np.array(harmonics) * 1.10**(2*np.arange(1, 11))[:, None]).sum(axis=0)
        if len(hi) > 13:
            signal_error = 1.10**22*hi[13]/(lo[0]*size[0]**11*factorial(23))
            signal += np.array([-signal_error, signal_error])
        remainder = np.array([0., hi[5]/(lo[0]*size[0]**3*factorial(7))])
        output.append([raw, size, signal, remainder, *harmonics[:3]])
    return np.array(output).reshape(*low.shape[:-1], 7, 2)


def fixed_wave(data, classes, q):
    factors = np.array([(-1)**j*q**(2*j)/factorial(2*j+1) for j in range(1, 11)])
    r22_factor = q**22/factorial(23)
    class_weight = classes[:, 2].astype(float)*classes[:, 4].astype(float)
    chi = classes[:, 3].astype(float)
    centers, series_bounds, boxes = [], [], []
    for parity in (1, -1, 0):
        weight = class_weight*np.where(classes[:, 1] == '-1', parity, 1)
        target = data[:, :2]
        denominator = np.einsum('c,clsk->lsk', weight*chi, target[..., 0])
        marked = target[..., MOMENT_INDEX] @ factors
        centers.append(np.einsum('c,clsk->lsk', weight, marked)/denominator)
        series_bounds.append(r22_factor*np.einsum('c,clsk->lsk', abs(weight), target[..., 13])/denominator)
        if data.shape[1] == 4:
            lo, hi = conditional_sums(data, classes, parity)
            nonnegative = factors >= 0
            nlo = np.where(nonnegative, lo[..., MOMENT_INDEX], hi[..., MOMENT_INDEX]) @ factors
            nhi = np.where(nonnegative, hi[..., MOMENT_INDEX], lo[..., MOMENT_INDEX]) @ factors
            error = r22_factor*hi[..., 13]
            numer = np.stack((nlo-error, nhi+error), axis=-1)
            denom = np.stack((lo[..., 0], hi[..., 0]), axis=-1)
            with np.errstate(invalid='ignore', divide='ignore'):
                corners = numer[..., :, None]/denom[..., None, :]
            box = np.stack((corners.min(axis=(-2, -1)), corners.max(axis=(-2, -1))), axis=-1)
            boxes.append(np.where(lo[..., 0, None] > 0, box, np.nan))
    return np.array(centers), np.array(series_bounds), np.array(boxes)


def fixed_wave_summary(data, reduced, classes, q):
    center, remainder, box = fixed_wave(data.mean(axis=1), classes, q)
    replicates = [fixed_wave(reduced[:, j], classes, q) for j in range(data.shape[1])]
    samples, _, box_samples = [np.array(x) for x in zip(*replicates)]
    count = len(samples)
    t_factor = t.ppf(.975, count-1)*np.sqrt(count-1)
    grid = samples[:, :, 1] - samples[:, :, 0]
    paired = samples[:, :, 1, 1] - samples[:, :, 1, 0]
    paired_grid = grid[:, :, 1] - grid[:, :, 0]
    drift = center[:, 1]-center[:, 0]
    summary = dict(q=q, parity_axis=['even', 'odd', 'combined'], arm_axis=['bare', 'screen'],
                   fine=center[:, 1].tolist(),
                   halfwidth95=(t_factor*samples[:, :, 1].std(axis=0)).tolist(),
                   fine_minus_coarse=drift.tolist(),
                   fine_minus_coarse_halfwidth95=(t_factor*grid.std(axis=0)).tolist(),
                   paired_screen_minus_bare=(center[:, 1, 1]-center[:, 1, 0]).tolist(),
                   paired_halfwidth95=(t_factor*paired.std(axis=0)).tolist(),
                   paired_fine_minus_coarse=(drift[:, 1]-drift[:, 0]).tolist(),
                   paired_fine_minus_coarse_halfwidth95=(t_factor*paired_grid.std(axis=0)).tolist(),
                   series_remainder_bound_estimate=remainder[:, 1].tolist())
    if len(box):
        summary['conditional_box'] = box.tolist()
        summary['conditional_box_h95'] = (t_factor*box_samples.std(axis=0)).tolist()
    return summary


def slopes(data, score, classes, parity):
    weight = (classes[:, 2].astype(float)*classes[:, 4].astype(float) *
              np.where(classes[:, 1] == '-1', parity, 1))
    denom_weight = weight*classes[:, 3].astype(float)
    num = np.einsum('c,csj->sj', weight, data[:, 1, ..., 2])
    numprime = np.einsum('c,csj->sj', weight, score[:, 1, ..., 2])
    radius = np.einsum('c,csj->sj', denom_weight, data[:, 1, ..., 1])
    radiusprime = np.einsum('c,csj->sj', denom_weight, score[:, 1, ..., 1])
    return -(numprime-num/radius*radiusprime)/(6*radius)


def contrast(data, classes, swap, invert, score=None):
    mult = classes[:, 2].astype(float)*classes[:, 4].astype(float)
    raw = (-mult/6)[:, None, None, None] * data[:, :2, ..., 2]
    positive = raw[invert]
    negative = -raw[swap]
    corrected = np.delete(raw, swap, axis=0).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.stack([np.log(positive/negative), np.log(corrected/negative)], axis=-1)
    if score is None:
        return ratio
    rawprime = (-mult/6)[:, None, None, None] * score[..., 2]
    correctedprime = np.delete(rawprime, swap, axis=0).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        derivative = np.stack([rawprime[invert]/positive-rawprime[swap]/raw[swap],
                               correctedprime/corrected-rawprime[swap]/raw[swap]], axis=-1)
    return ratio, derivative


def analyze(filename, verbose=True, bracket=None, compact=False, physical_q=None):
    source = np.load(filename)
    data, classes = source['values'], source['classes']
    fit, se, delta, delta_se, time_error, time_gap_error, jackknife = jack(data, classes)
    totals = source['ess'].sum(axis=1)
    effective = np.divide(totals[..., 0]**2, totals[..., 1], out=np.zeros_like(totals[..., 0]),
                          where=totals[..., 1] > 0)
    swap, invert = [next(i for i, row in enumerate(classes) if tuple(row[:2]) == target)
                    for target in [('1111112', '1'), ('2222', '-1')]]
    other = [j for j in range(len(classes)) if j not in (swap, invert)]
    def groups(result):
        scale = result[..., 0]*result[..., 1]
        block = result[..., 7:]
        return np.stack((block[..., swap], block[..., invert], block[..., other].sum(axis=-1)),
                        axis=-1)/scale[..., None]
    count = data.shape[1]
    group_loo = groups(jackknife)
    group_se = np.sqrt((count-1)/count*np.square(group_loo-group_loo.mean(axis=0)).sum(axis=0))
    group_center = groups(fit)
    reduced = (data.sum(axis=1, keepdims=True)-data)/(count-1)
    central = contrast(data.mean(axis=1), classes, swap, invert)
    contrast_loo = np.array([contrast(reduced[:, j], classes, swap, invert) for j in range(count)])
    c_abs_se = np.sqrt((count-1)/count*np.square(contrast_loo-contrast_loo.mean(axis=0)).sum(axis=0))
    cdiff = central[:, 1]-central[:, 0]
    c_loo = contrast_loo[:, :, 1]-contrast_loo[:, :, 0]
    c_se = np.sqrt((count-1)/count*np.square(c_loo-c_loo.mean(axis=0)).sum(axis=0))
    c_grid = c_loo[:, 1]-c_loo[:, 0]
    c_grid_se = np.sqrt((count-1)/count*np.square(c_grid-c_grid.mean(axis=0)).sum(axis=0))
    c_time = contrast_loo[:, 1]-contrast_loo[:, 0]
    c_time_se = np.sqrt((count-1)/count*np.square(c_time-c_time.mean(axis=0)).sum(axis=0))
    box = None
    if data.shape[2] == 4:
        box = np.array([conditional_box(data.mean(axis=1), classes, p) for p in (1, -1)])
        count = data.shape[1]
        leave_one = (data.sum(axis=1, keepdims=True)-data)/(count-1)
        estimates = np.array([[conditional_box(leave_one[:, j], classes, p) for p in (1, -1)]
                              for j in range(count)])
        box_se = np.sqrt((count-1)/count * np.square(estimates-estimates.mean(axis=0)).sum(axis=0))
    slope = None
    if 'derivatives' in source:
        score = source['derivatives']
        count = data.shape[1]
        d_average, s_average = data.mean(axis=1), score.mean(axis=1)
        slope = np.stack([slopes(d_average, s_average, classes, p) for p in (1, -1)])
        each = np.array([[slopes((count*d_average-data[:, j])/(count-1),
                                 (count*s_average-score[:, j])/(count-1), classes, p)
                          for p in (1, -1)] for j in range(count)])
        slope_se = np.sqrt((count-1)/count*np.square(each-each.mean(axis=0)).sum(axis=0))
        _, c_slope = contrast(d_average, classes, swap, invert, s_average)
        drift_loo = np.array([contrast(reduced[:, j], classes, swap, invert,
                                       (count*s_average-score[:, j])/(count-1))[1] for j in range(count)])
        c_slope_se = np.sqrt((count-1)/count*np.square(drift_loo-drift_loo.mean(axis=0)).sum(axis=0))
    factor = t.ppf(.975, data.shape[1]-1)
    rows = []
    for i, lam in enumerate(source['couplings']):
        signs = {}
        for ix, parity in enumerate(('even', 'odd')):
            per_potential = {}
            for s, potential in enumerate(('bare', 'screen')):
                c = fit[ix, 1, s, i]
                e = factor * se[ix, 1, s, i]
                grid = c - fit[ix, 0, s, i]
                per_potential[potential] = dict(
                    Z=c[0], m2=c[1], D_110=c[2], a2=c[4], a4=c[5], a6=c[6],
                    abs6_remainder=c[3], halfwidth95=e[:7].tolist(), fine_minus_coarse=grid[:7].tolist(),
                    fine_minus_coarse_halfwidth95=(factor*time_error[ix, s, i, :7]).tolist(),
                    raw_class_a2=c[7:].tolist())
                if c[0] > 0:
                    per_potential[potential]['a2_swap_invert_rest'] = group_center[ix, 1, s, i].tolist()
                    per_potential[potential]['a2_swap_invert_rest_h95'] = (
                        factor*group_se[ix, 1, s, i]).tolist()
                    per_potential[potential]['effective_paths_identity_swap_invert'] = (
                        effective[[0, swap, invert], 1, s, i].tolist())
                if data.shape[-1] > 13:
                    unprojected = data[:, :, 1, s, i, 13].mean(axis=1)
                    absolute = unprojected @ (classes[:, 2].astype(float)*classes[:, 4].astype(float))
                    per_potential[potential]['series_remainder_bound_estimate'] = (
                        1.10**22*absolute/(c[0]*c[1]**11*factorial(23)))
                if box is not None:
                    per_potential[potential]['Jensen_endpoints'] = box[ix, s, i].tolist()
                    per_potential[potential]['Jensen_endpoint_halfwidth95'] = (
                        factor*box_se[ix, s, i]).tolist()
                if slope is not None:
                    per_potential[potential]['partial_lambda_a2'] = slope[ix, s, i]
                    per_potential[potential]['partial_lambda_a2_halfwidth95'] = factor*slope_se[ix, s, i]
            per_potential['paired_difference'] = dict(
                delta=delta[ix, 1, i, :7].tolist(), halfwidth95=(factor * delta_se[ix, 1, i, :7]).tolist(),
                fine_minus_coarse=(delta[ix, 1, i, :7]-delta[ix, 0, i, :7]).tolist(),
                fine_minus_coarse_halfwidth95=(factor*time_gap_error[ix, i, :7]).tolist())
            signs[parity] = per_potential
        block_contrast = dict(
            fields=['log_match_over_minus_swap', 'log_match_plus_rest_over_minus_swap'],
            fine_per_potential=central[1, :, i].tolist(), paired_delta=cdiff[1, i].tolist(),
            fine_H95_per_potential=(factor*c_abs_se[1, :, i]).tolist(),
            coarse_per_potential=central[0, :, i].tolist(),
            fine_minus_coarse_per_potential=(central[1,:,i]-central[0,:,i]).tolist(),
            fine_minus_coarse_H95_per_potential=(factor*c_time_se[:, i]).tolist(),
            paired_halfwidth95=(factor*c_se[1, i]).tolist(), coarse_delta=cdiff[0, i].tolist(),
            fine_minus_coarse_delta=(cdiff[1, i]-cdiff[0, i]).tolist(),
            fine_minus_coarse_halfwidth95=(factor*c_grid_se[i]).tolist())
        if slope is not None:
            block_contrast['fine_slopes_per_potential'] = c_slope[1, :, i].tolist()
            block_contrast['fine_slopes_halfwidth95'] = (factor*c_slope_se[1, :, i]).tolist()
        rows.append(dict(coupling=float(lam), **signs, even_log_competition=block_contrast))
        if verbose:
            b, s = [signs['even'][k] for k in ('bare', 'screen')]
            d = signs['even']['paired_difference']
            print(f'{lam:7.2f}  {b["a2"]:+.5e} ±{b["halfwidth95"][4]:.1e}  '
                  f'{s["a2"]:+.5e} ±{s["halfwidth95"][4]:.1e}  '
                  f'delta {d["delta"][4]:+.3e} ±{d["halfwidth95"][4]:.1e} '
                  f'D110 {b["D_110"]:+.5e} {s["D_110"]:+.5e}   Z {b["Z"]:.3e}')
    result = dict(clock=float(source['clock']), beads=int(source['beads']), seed=int(source['seed']),
                  samples_per_block=int(source['samples']), blocks=data.shape[1], rows=rows,
                  classes=classes.tolist(), elapsed=float(source['elapsed']),
                  shifts=source['shifts'].tolist() if 'shifts' in source else None,
                  samples_by_class=source['samples_by_class'].tolist() if 'samples_by_class' in source else None,
                  guide_anchor=float(source['guide_anchor']) if 'guide_anchor' in source else None,
                  guide_beads=int(source['guide_beads']) if 'guide_beads' in source else int(source['beads']),
                  class_seeds=source['class_seeds'].tolist() if 'class_seeds' in source else None,
                  screen_strength=float(source['screen_strength']) if 'screen_strength' in source else .25,
                  harmonic_calibration=harmonic(float(source['clock'])).tolist())
    if bracket:
        assert box is not None
        rlo, rhi = [next(row for row in rows if row['coupling'] == x)['even'] for x in bracket]
        for confidence in (95, 99):
            threshold = t.ppf(1-(100-confidence)/400, data.shape[1]-1)
            ratio = threshold/factor
            upper = [rlo[arm]['Jensen_endpoints'][4][1] +
                     ratio*rlo[arm]['Jensen_endpoint_halfwidth95'][4][1] for arm in ('bare', 'screen')]
            lower = [rhi[arm]['Jensen_endpoints'][4][0] -
                     ratio*rhi[arm]['Jensen_endpoint_halfwidth95'][4][0] for arm in ('bare', 'screen')]
            result[f'four_one_sided_approximate{confidence}'] = dict(
                lambda_pair=bracket, critical_t=threshold, upper_at_left=upper, lower_at_right=lower,
                signs_resolved=bool(max(upper) < 0 and min(lower) > 0))
    if compact:
        result.pop('classes')
        for row in rows:
            for parity in ('even', 'odd'):
                for potential in ('bare', 'screen'):
                    row[parity][potential].pop('raw_class_a2')
    if physical_q is not None:
        result['physical_q'] = fixed_wave_summary(data, reduced, classes, physical_q)
    return result


