"""Directed continuous-time bounds for the short eight-electron parity bridge."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from mpmath import iv, mp


HERE = Path(__file__).resolve().parent
CLASSES = json.loads((HERE / 'classes.json').read_text())['classes']
I = iv.mpf
iv.dps = mp.dps = 45
TAU = I('30.72')


def fraction(value):
    r = Fraction(value)
    return I(r.numerator) / r.denominator


def upper(x):
    return x.b


def lower(x):
    return x.a


def log_bounds(x):
    logx = iv.log(x)
    return [math.nextafter(float(logx.a), -math.inf), math.nextafter(float(logx.b), math.inf)]


def encl(x):
    return [math.nextafter(float(x.a), -math.inf), math.nextafter(float(x.b), math.inf)]


def positive(x):
    return I([max(I(0), x.a), max(I(0), x.b)])


def f_s(r, s):
    return iv.exp(-s * r) / r


def cycle_type(p):
    remaining, lengths = set(range(8)), []
    while remaining:
        i, length = min(remaining), 0
        while i in remaining:
            remaining.remove(i)
            length += 1
            i = p[i]
        lengths.append(length)
    return tuple(sorted(lengths))


def spin_character(cycles):
    multiplicities = [1]+[0]*8
    for length in cycles:
        for k in range(8,length-1,-1):
            multiplicities[k] += multiplicities[k-length]
    return multiplicities[4]-multiplicities[3]


def check_class(key, record):
    p = record['representative']
    cycles = cycle_type(p)
    assert cycles == tuple(map(int,key))
    assert record['size'] == math.factorial(8)//math.prod(
        l**n*math.factorial(n) for l,n in Counter(cycles).items())
    sign = (-1)**(8-len(cycles))
    chi = spin_character(cycles)
    assert record['signed_chi'] == sign*chi
    weights = Counter()
    degrees = [[Fraction(0)]*8 for _ in range(2)]
    for i,j in combinations(range(8),2):
        pt = list(p)
        pt[i], pt[j] = pt[j], pt[i]
        c = sign*(Fraction(spin_character(cycle_type(pt)),8)-Fraction(chi,28))
        weights[c] += 1
        degrees[c<0][i] += abs(c)
        degrees[c<0][j] += abs(c)
    stored = Counter()
    for group in record['groups'].values():
        stored[Fraction(group['signed_coefficient'])] += group['count']
    assert stored == weights and sum(c*n for c,n in weights.items()) == 0
    # Gershgorin on the two positive-weight graph Laplacians.
    return max(max(degree) for degree in degrees)/3


MARKED_COEFFICIENTS = {key:check_class(key,record) for key,record in CLASSES.items()}


def radial_potential(rsq, s, count=28):
    return rsq / 2 + count * f_s(iv.sqrt(8 * rsq / count), s)


def radial_moment(d, k, radius, slope, beta=TAU, tail_only=False):
    """Integral of |q|^(2k) exp(-tau slope (|q|^2-radius^2)_+)."""
    if d == 0:
        return I(int(k == 0))
    n = d + 2 * k
    rate = 2 * beta * slope * radius**2 - (n - 1)
    assert rate.a > 0
    core = I(0) if tail_only else I(1)/n
    return 2 * iv.pi**(I(d) / 2) / iv.gamma(I(d) / 2) * radius**n * (core + 1/rate)


def ball(d, radius):
    return iv.pi**(I(d) / 2) / iv.gamma(I(d) / 2 + 1) * radius**d


def angles(cycles, eta):
    all_angles = [angle(l, j, eta) for l in cycles for j in range(l)]
    all_angles.remove(Fraction(0 if eta == 1 else 1))  # center of mass
    return all_angles


def angle(l, j, eta):
    phase = Fraction(2*j, l) + (eta == -1)
    phase = phase % 2
    return min(phase, 2 - phase)


def free_data(cycles, eta, a):
    phases = angles(cycles, eta)
    fixed = 3 * phases.count(0)
    singular_values = [2*iv.sin(iv.pi * fraction(t) / 2) for t in phases if t]
    prefactor = (2*iv.pi*a)**(-I(fixed)/2) * math.prod(v**(-3) for v in singular_values)
    cut_trace = a * (I(fixed)/12 + 3*sum(v**(-2) for v in singular_values))
    lmax = max([upper(a/(iv.pi*fraction(p))**2) for p in phases if p] + [a/(2*iv.pi)**2])
    return fixed, prefactor, cut_trace, lmax


def collision_options(cycles, eta, a, cross_odd=False):
    """Gaussian time-integral of orbit-averaged squared colliding edge lengths."""
    if eta == -1 and cycles.count(1) >= 2:
        yield ('two fixed particles', 3*a/2, 2*a/iv.pi**2)
    if eta == -1 and cross_odd:
        for l,m in set(combinations((k for k in cycles if k % 2),2)):
            if m == 1:
                continue
            phases = [(Fraction(1), I(1)/l+I(1)/m)]
            phases.extend((angle(k,j,-1),I(1)/k) for k in (l,m) for j in range(1,k))
            trace = 3*a*sum(w/(4*iv.sin(iv.pi*fraction(t)/2)**2) for t,w in phases)
            largest = max(upper(a*w/(iv.pi*fraction(t))**2) for t,w in phases)
            yield (f'cross odd cycles {l},{m}', trace, largest)
    for l in set(cycles):
        for k in range(1, l//2+1):
            if eta == -1 and l % 2 == 0 and k % 2:
                continue
            trace, largest = I(0), I(0)
            for j in range(1, l):
                theta = angle(l, j, eta)
                if not theta or j*k % l == 0:
                    continue
                weight = 4*iv.sin(iv.pi*I(j*k)/l)**2/l
                trace += 3*a*weight/(4*iv.sin(iv.pi*fraction(theta)/2)**2)
                largest = max(largest, upper(a*weight/(iv.pi*fraction(theta))**2))
            yield (f'cycle {l}, step {k}', trace, largest)


def tail_and_tilt(x, mu, lam):
    """Chernoff tail for Gaussian squared norm, and multiplier for cut moments."""
    mu, lam = upper(mu), upper(lam)
    if x <= mu:
        return I(1), I(1)
    t = x/mu
    return iv.exp(-(x-mu-mu*iv.log(t))/(2*lam)), t


def collision_factor(mu, lam, s, self_upper, divisions):
    """Upper E exp(-tau (f(sqrt(M))-self_upper)_+) and its cut-weighted hats."""
    sums = [I(0), I(0)]
    # The common monotone partition ends beyond the point where the residual vanishes.
    end = I('1.2')
    prev_gain = I(0)
    for j in range(divisions):
        gain = iv.exp(-TAU*positive(f_s(iv.sqrt(end*(j+1)/divisions), s)-self_upper))
        prob, tilt = tail_and_tilt(end*j/divisions, mu, lam)
        increment = positive(gain-prev_gain)
        sums[0] += increment*prob
        sums[1] += increment*prob*tilt
        prev_gain = gain
    assert prev_gain.a == 1
    return sums


def lower_mass(cycles, eta, a, s, baseline):
    """Entropy Jensen lower bound with a fixed cube and Gaussian centroid."""
    d, pref, trace, _ = free_data(cycles, eta, a)
    variance = 1/TAU
    half_side = I('0.76') if s == 0 else I('0.755')
    rsq = 24*half_side**2
    if eta == 1:
        # Every row-pair has squared projection 2 on the fixed periodic rows.
        cov = [2*variance+a/6]*3
        counts = [(12, 0), (12, 0), (4, 0)]
    else:
        # Opposite vertices are matched. Their difference is wholly in Fix(-p).
        cov = [variance+a*(I(1)/12+I(1)/4), 2*variance+a/6]
        counts = [(12, 0), (12, 0), (4, 1)]
    energy = (rsq + d*variance + trace)/2
    for steps, (count, covariance) in enumerate(counts, 1):
        r = 2*half_side*iv.sqrt(steps)
        energy += count*iv.exp(s*s*cov[covariance]/2)*f_s(r, s)
    entropy = I(d)/2 * (1+iv.log(2*iv.pi*variance))
    return pref*iv.exp(entropy-TAU*(energy-baseline))


def nuisance(key, eta, a, s, shell, baseline, self_upper, divisions, cross_odd=False):
    cycles, record = tuple(map(int,key)), CLASSES[key]
    d, pref, trace, _ = free_data(cycles, eta, a)
    radius, slope = I(5), I('.25')
    assert radial_potential(radius**2, s, 27).a > shell.b
    r = iv.sqrt(8*radius**2/27)
    assert (I(1)/2-27*f_s(r,s)*(1+s*r)/(2*radius**2)).a > slope.b
    v0, v2 = [radial_moment(d, k, radius, slope) for k in (0, 1)]
    candidates = []
    for label, mu, lam in collision_options(cycles, eta, a, cross_odd):
        f0, f1 = collision_factor(mu, lam, s, self_upper, divisions)
        quad = v2*f0 + v0*trace*f1
        candidates.append((float(upper(quad)), label, f0, f1, quad))
    _, label, f0, f1, quad = min(candidates)
    scale = pref * record['size'] * iv.exp(TAU*(baseline-shell))
    return scale*v0*f0, scale*quad, scale*quad*fraction(MARKED_COEFFICIENTS[key]), label, f0


def defect(d, pref, trace, lam, s, baseline, strong, c=I(2), z=I(1)):
    """Low centroid and high fluctuation bounds, scaled by exp(tau baseline)."""
    radius, slope = I('4.7'), I('.23')
    assert radial_potential(radius**2,s).a > strong.b
    r = iv.sqrt(8*radius**2/28)
    assert (I(1)/2-28*f_s(r,s)*(1+s*r)/(2*radius**2)).a > slope.b
    v0 = radial_moment(d, 0, radius, slope)
    floor_scale = pref*iv.exp(TAU*(baseline-strong))
    mass_upper = floor_scale*v0
    # Use eta=-1 time-averaging: normal squared norm <= total fluctuation.
    prob, tilt = tail_and_tilt(z, trace, lam)
    assert (I(1)/2-28*f_s(iv.sqrt(8*(c*c+z)/28),s)*(1+s*iv.sqrt(8*(c*c+z)/28))/(2*(c*c+z))).b < 0
    barrier = iv.exp(-TAU*(radial_potential(c*c+z,s)-strong))
    # On low centroid with M<=z, multiply by barrier. On M>z use Chernoff.
    bad = floor_scale*(ball(d,c)*barrier+v0*prob)
    bad_m = floor_scale*(z*ball(d,c)*barrier+v0*trace*prob*tilt)
    return mass_upper, bad, bad_m


def paired_fourth_tail(a, s, baseline, strong, cutoff, r0=I('5.25')):
    """K[|Y_plus|^4 1_{|Y_plus|>cutoff}] in a fixed inverted pairing."""
    d, pref, _, _ = free_data((2,)*4, -1, a)
    vmax = a/12
    delta = cutoff-r0
    z4 = d*(d+2)*vmax**2
    r = iv.sqrt(8*r0**2/28)
    slope = I('.25')
    assert (I(1)/2-28*f_s(r,s)*(1+s*r)/(2*r0**2)).a > slope.b
    penalty = iv.exp(-TAU*(radial_potential(r0**2,s)-strong))
    outer_q = penalty*(radial_moment(d,2,r0,slope,tail_only=True)
                         + z4*radial_moment(d,0,r0,slope,tail_only=True))
    p, tilt = tail_and_tilt(delta**2, d*vmax, vmax)
    outer_z = p*(radial_moment(d,2,I('4.7'),I('.23'))
                  + z4*tilt**2*radial_moment(d,0,I('4.7'),I('.23')))
    return 8*pref*iv.exp(TAU*(baseline-strong))*(outer_q+outer_z)


def thermal_size(h, s, strong):
    """Same-state moment bound from a variational trial in each parity."""
    d = 21
    c = I('0.76') if s == 0 else I('0.755')
    rb = I('4.5')*iv.sqrt(h)
    assert 2*rb < 2*iv.sqrt(2)*c
    coordinate_moment = I(d)/(d+6)*rb**2
    if s == 0:
        yukawa_factor = I(1)
    else:
        x = s*iv.sqrt(2)*rb
        ball_edge_factor = (iv.exp(x)-iv.exp(-x))/(2*x)
        yukawa_factor = 1+(ball_edge_factor-1)*3*coordinate_moment/(d*rb**2)
    potential = (24*c*c+coordinate_moment)/2 + yukawa_factor*sum(
        count*f_s(2*c*iv.sqrt(k),s) for k,count in ((1,12),(2,12),(3,4))
    )
    trial = potential + h*h*d*(d+4)/(4*rb**2)
    energy = min(upper((iv.log(14*(2*iv.pi*beta*h*h)**(-I(d)/2)
                                     *radial_moment(d,0,I('4.7'),I('.23'),beta))
                        - beta*strong + TAU*trial)/(TAU-beta))
                 for beta in map(I, (3,4,5,6,7,8,10,12)))

    def excludes(m, direction):
        r = iv.sqrt(m)
        t = f_s(r,s)
        slope = I(7)/4-14*t*(1+s*r)/m
        return 7*m/4+28*t > energy and direction*slope > 0

    def threshold(low, high, direction):
        for _ in range(27):
            middle = (low+high)/2
            if excludes(middle,direction) == (direction == 1):
                high = middle
            else:
                low = middle
        return low if direction == -1 else high

    lo, hi = threshold(I('.25'),I(3),-1), threshold(I(5),I(20),1)
    assert excludes(lo,-1) and excludes(hi,1)
    # The dilation virial identity applies to both parity projections. Jensen
    # in the squared distance gives (7/2)m >= 28(1+s*sqrt(m))*f_s(sqrt(m)).
    def virial_difference(m):
        r = iv.sqrt(m)
        return 28*(1+s*r)*f_s(r,s)-7*m/2

    lo, hi_virial = max(lo, I(3)), I(5)
    assert virial_difference(lo) > 0 and virial_difference(hi_virial) < 0
    for _ in range(27):
        mid = (lo+hi_virial)/2
        if virial_difference(mid) > 0:
            lo = mid
        else:
            hi_virial = mid
    # E = <|Y|^2> + (1/2)sum_e <(1-s*r_e) f_s(r_e)>.
    # The pair term is at least -s*e^(-2).
    hi = min(hi, upper((I(2)/7)*(energy + 14*s*iv.exp(-2))))
    return [encl(lo)[0],encl(hi)[1]], encl(energy)[1], encl(trial)[1]


def run_point(inv_h, s_key, divisions, cross_odd=False):
    h = I(1)/inv_h
    a = TAU*h*h
    s = I(s_key)
    if s_key == '0':
        shell, strong, self_upper = map(I, ('21.6815400566','21.8327949267','1.176470588236'))
    else:
        shell, strong, self_upper = map(I, ('16.1446392806','16.3066160124','0.967096402799'))
    baseline = strong
    sectors = {}
    rows = []
    for eta in (1, -1):
        mass = marked = abs_z = I(0)
        for key, record in CLASSES.items():
            if (eta, key) in ((1, '11111111'), (-1, '2222')):
                continue
            m, r2, n, label, coll = nuisance(key,eta,a,s,shell,baseline,self_upper,divisions,cross_odd)
            mass += m
            marked += n
            abs_z += abs(record['signed_chi'])*m
            rows.append({'eta':eta, 'cycle_type':key, 'multiplicity':record['size'], 'orbit':label,
                         'ln_gaussian_collision_factor_upper':log_bounds(coll)[1],
                         'ln_mass_upper_scaled':log_bounds(m)[1],
                         'ln_square_radius_mass_upper_scaled':log_bounds(r2)[1],
                         'ln_numerator_absolute_upper_scaled':log_bounds(n)[1] if n > 0 else None})
        sectors[eta] = (mass, marked, abs_z)
    E = (1,)*8
    P = (2,)*4
    mass_e = lower_mass(E,1,a,s,baseline)
    mass_p = lower_mass(P,-1,a,s,baseline)
    e_max, _, _ = defect(*free_data(E,1,a), s,baseline,strong)
    p_max, p_bad, p_badm = defect(*free_data(P,-1,a), s,baseline,strong)
    pair_margin = I(2)/21*(mass_p-p_bad)-p_badm/21
    total_nuisance = sectors[1][1]+sectors[-1][1]
    full_margin = 105*pair_margin-total_nuisance
    total_mass_error = sectors[1][2]+sectors[-1][2]
    qmax, rmax = I('.2'), I(6)
    p_tail4 = paired_fourth_tail(a,s,baseline,strong,rmax)
    short_kappa = I(2)/21 - 4*qmax**2*rmax**2/140
    short_pair = short_kappa*(mass_p-p_bad) - p_badm/21 - qmax**2*p_tail4/140
    short_raw = 105*short_pair-total_nuisance
    size, thermal_energy, trial_energy = thermal_size(h,s,strong)
    raw_denominator_upper = 14*e_max+630*p_max+total_mass_error
    parity_bias_num = 630*mass_p-sectors[-1][2]
    parity_bias_den = 14*e_max+sectors[1][2]
    q_wide, r_wide, c_wide, z_wide = map(I, ('.35','5.7','2.55','.3'))
    _, wide_bad, wide_badm = defect(*free_data(P,-1,a),s,baseline,strong,c_wide,z_wide)
    wide_tail = paired_fourth_tail(a,s,baseline,strong,r_wide,I('5.2'))
    wide_kappa = (I(1)/28-q_wide**2*r_wide**2/140)*c_wide**2-z_wide/21
    wide_pair = wide_kappa*(mass_p-wide_bad)-wide_badm/21-q_wide**2*wide_tail/140
    wide_raw = 105*wide_pair-total_nuisance
    assert wide_kappa > 0
    return {
        'h_inverse':inv_h,'s':s_key,'b':encl(TAU*h),'tau':'30.72', 'energy_baseline':encl(baseline),
        'ln_identity_mass_lower_scaled':log_bounds(mass_e)[0],
        'ln_identity_mass_upper_scaled':log_bounds(e_max)[1],
        'ln_pair_mass_lower_scaled_one_matching':log_bounds(mass_p)[0],
        'ln_pair_mass_upper_scaled_one_matching':log_bounds(p_max)[1],
        'ln_pair_bad_mass_over_lower':log_bounds(p_bad/mass_p)[1],
        'ln_pair_bad_moment_over_lower':log_bounds(p_badm/mass_p)[1],
        'ln_ordinary_colliding_mass_upper_over_pair_lower':log_bounds(sectors[1][0]/(105*mass_p))[1],
        'ln_inverted_colliding_mass_upper_over_pair_lower':log_bounds(sectors[-1][0]/(105*mass_p))[1],
        'ln_nuisance_marked_upper_over_pair_lower':log_bounds(total_nuisance/(105*mass_p))[1],
        'pair_curvature_margin_over_pair_lower':encl(pair_margin/mass_p)[0],
        'even_curvature_margin_over_pair_lower':encl(full_margin/(105*mass_p))[0],
        'odd_curvature_upper_over_pair_lower':encl(-full_margin/(105*mass_p))[1],
        'Q_band_inclusive_upper':'0.20',
        'X_band_inclusive_upper_both_parities':encl(qmax*iv.sqrt(I(size[0])))[0],
        'ln_pair_fourth_moment_tail_over_pair_lower':log_bounds(p_tail4/mass_p)[1],
        'even_short_band_margin_over_pair_lower':encl(short_raw/(105*mass_p))[0],
        'odd_short_band_upper_over_pair_lower':encl(-short_raw/(105*mass_p))[1],
        'ln_absolute_D_over_Q2_lower_both_parities':log_bounds(short_raw/raw_denominator_upper)[0] if short_raw>0 else None,
        'wide_Q_band_inclusive_upper':'0.35',
        'wide_X_band_inclusive_upper_both_parities':encl(q_wide*iv.sqrt(I(size[0])))[0] if wide_raw>0 else None,
        'even_wide_band_margin_over_pair_lower':encl(wide_raw/(105*mass_p))[0],
        'ln_wide_absolute_D_over_Q2_lower_both_parities':log_bounds(wide_raw/raw_denominator_upper)[0] if wide_raw>0 else None,
        'ln_parity_partition_bias_lower':log_bounds(parity_bias_num/parity_bias_den)[0] if parity_bias_num>0 else None,
        'ln_parity_partition_bias_upper':min(0,log_bounds((630*p_max+sectors[-1][2])/(14*mass_e-sectors[1][2]))[1]),
        'mean_r_squared_bounds_both_parities':size,
        'gibbs_energy_upper_both_parities':thermal_energy,
        'variational_energy_upper_both_parities':trial_energy,
        'classes':rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inverse-h', nargs='+', type=int, choices=[64,128,256], default=[64,128,256])
    p.add_argument('--s', nargs='+', choices=['0','0.25'], default=['0','0.25'])
    p.add_argument('--divisions', type=int, default=256)
    p.add_argument('--cross-odd', action='store_true')
    p.add_argument('--output', type=Path, default=HERE/'bounds.json')
    args = p.parse_args()
    if args.divisions < 1:
        p.error('--divisions must be positive')
    values = [run_point(h,s,args.divisions,args.cross_odd) for h in args.inverse_h for s in args.s]
    output = {'interval_decimal_precision':iv.dps,'radial_tail_divisions':args.divisions,'rows':values}
    if args.cross_odd:
        output['cross_odd_cycles'] = True
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for row in values:
        print({k:v for k,v in row.items() if k!='classes'},flush=True)


