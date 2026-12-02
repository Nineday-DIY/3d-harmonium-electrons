"""Directed strong-side curvature and finite-band bounds at fixed b = 0.48."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from mpmath import iv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bounds as b

I = b.I
spec = importlib.util.spec_from_file_location(
    'finite_band',
    Path(__file__).resolve().parent / 'finite_band.py',
)
finite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finite)
original_radial_moment = b.radial_moment


def point(n, divisions, s_key):
    b.TAU = I('0.48') * n

    def radial_moment(d, k, radius, slope, beta=None, tail_only=False):
        return original_radial_moment(
            d, k, radius, slope, b.TAU if beta is None else beta, tail_only
        )

    b.radial_moment = radial_moment
    a = b.TAU / (n * n)
    s = I(s_key)
    constants = (
        ('21.6815400566', '21.8327949267', '1.176470588236')
        if s_key == '0'
        else ('16.1446392806', '16.3066160124', '0.967096402799')
    )
    shell, strong, self_upper = map(I, constants)
    identity = (1,) * 8
    paired = (2,) * 4
    mass = b.lower_mass(paired, -1, a, s, strong)
    half_side = I('.76' if s_key == '0' else '.755')
    gain = 384 / (1 + 383 * iv.exp(-b.TAU * half_side**2))**2
    mass *= gain

    marked = I(0)
    absz = I(0)
    for eta in (1, -1):
        for key, record in b.CLASSES.items():
            if (eta, key) in ((1, '11111111'), (-1, '2222')):
                continue
            m, _, mark, _, _ = b.nuisance(
                key, eta, a, s, shell, strong, self_upper, divisions, True
            )
            marked += mark
            absz += abs(record['signed_chi']) * m

    _, bad, bad_m = b.defect(
        *b.free_data(paired, -1, a), s, strong, strong, I('2.55'), I('.3')
    )
    k = I('2.55')**2 / 28 - I('.3') / 21
    margin = k * (mass - bad) - bad_m / 21 - marked / 105
    e_max, _, _ = b.defect(*b.free_data(identity, 1, a), s, strong, strong)
    p_max, _, _ = b.defect(*b.free_data(paired, -1, a), s, strong, strong)
    denominator = 14 * e_max + 630 * p_max + absz

    finite.TAU = b.TAU
    threshold = I('5.5')
    w = I('4.7' if s_key == '0' else '4.4')
    q_max = I('.625')
    tail = finite.radius_tail(s, I(1) / n, strong, threshold, w) / mass
    good = (1 - I('.4') * q_max**2 * threshold) * I('2.55')**2 / 28 - I('.3') / 21
    band = (good * (1 - bad / mass) - bad_m / (21 * mass)
            - 4 * q_max**2 * tail / 35 - marked / (105 * mass))
    band_abs = 105 * mass * band / denominator
    size, _, _ = b.thermal_size(I(1) / n, s, strong)
    virial = (28 * (1 + s * iv.sqrt(I(26) / 7))
              * iv.exp(-s * iv.sqrt(I(26) / 7)) / iv.sqrt(I(26) / 7))
    assert virial > 13 and good > 0
    return {
        's': s_key,
        'm_hi': size[1],
        'tail_over_mass': b.encl(tail),
        'band_margin': b.encl(band),
        'Q_band': '.625',
        'X_band_lower': b.encl(q_max * iv.sqrt(I(26) / 7))[0],
        'absolute_D_per_Q2_lower': b.encl(band_abs)[0] if band > 0 else None,
        'D_common_q_lower': b.encl(band_abs * I('.56')**2)[0] if band > 0 else None,
        'D_at_X_1_10_lower': (
            b.encl(band_abs * I('1.10')**2 / I(size[1]))[0] if band > 0 else None
        ),
        'n': n,
        'lambda': b.encl(I(n)**I('1.5')),
        'b': b.encl(b.TAU / n),
        'tau': b.encl(b.TAU),
        'divisions': divisions,
        'gain': b.encl(gain),
        'ln_pair_mass_lower': b.log_bounds(mass),
        'bad_over_mass': b.encl(bad / mass),
        'bad_moment_over_mass': b.encl(bad_m / mass),
        'nuisance_over_105_mass': b.encl(marked / (105 * mass)),
        'curvature_margin_over_mass': b.encl(margin / mass),
        'ln_absolute_curvature_lower': (
            b.log_bounds(105 * margin / denominator)[0] if margin > 0 else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', nargs='+', type=int, required=True)
    parser.add_argument('--s', nargs='+', choices=['0', '0.25'], default=['0', '0.25'])
    parser.add_argument('--divisions', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for s_key in args.s:
        for n in args.n:
            row = point(n, args.divisions, s_key)
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(
        json.dumps({'precision_dps': 45, 'rows': rows}, indent=2) + '\n', encoding='utf8'
    )


if __name__ == '__main__':
    main()
