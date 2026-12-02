import json, gzip, math, itertools, csv
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
import numpy as np
from mpmath import iv
D = Decimal
iv.dps = 50
data = Path(__file__).resolve().parent.parent / "data"
def read(p):
    z = p.with_suffix(p.suffix + ".gz")
    return gzip.open(z, "rt", encoding="utf-8").read() if z.exists() else p.read_text(encoding="utf-8")
CLASSES = ['111111', '21111', '2211', '222', '3111', '321', '33', '411', '42', '51', '6']
COEFF = np.array([[0.006944444444444444, -0.020833333333333332, 0.0625, 0.0625, -0.05555555555555555, -0.16666666666666666, 0.1111111111111111, 0.125, -0.125, 0.0, 0.0], [0.0125, -0.0625, 0.0625, -0.0625, 0.0, 0.0, 0.0, 0.125, 0.125, -0.2, 0.0], [0.006944444444444444, -0.0625, 0.0625, 0.020833333333333332, 0.1111111111111111, 0.0, -0.05555555555555555, -0.125, -0.125, 0.0, 0.16666666666666666], [0.001388888888888889, -0.020833333333333332, 0.0625, -0.020833333333333332, 0.05555555555555555, -0.16666666666666666, 0.05555555555555555, -0.125, 0.125, 0.2, -0.16666666666666666]])
def class_moments(out):
    with localcontext() as ctx:
        ctx.prec = 60
        for name in ['b1-m24.json', 'b1-m48.json', 'b2-m48.json']:
            path = data / name
            assert path.with_suffix(path.suffix + ".gz").exists(), path
            r = json.loads(read(path), parse_float=D)
            t = r['inputs']['tests']
            result = {}
            for k, row in r['classes'].items():
                n = sum((x['paths'] for x in row['moments']))
                sides = []
                assert n == row['paths']
                for i in range(2):
                    s = sum((x['sum'][i] for x in row['moments']), D(0))
                    q = sum((x['sum_square'][i] for x in row['moments']), D(0))
                    mean = s / n
                    var = (q - s * mean) / (n - 1)
                    rad = (2 * var * (D(2 * t) / D('.01')).ln() / n).sqrt() + 7 * (D(2 * t) / D('.01')).ln() / (3 * (n - 1))
                    end = (max(D(0), mean - rad - D('1e-10')) if i == 0 else min(D(1), mean + rad + D('1e-10'))) * row['scale'][i]
                    assert abs(end - row['interval'][i]) / row['scale'][i] < D('1e-10')
                    sides.append(dict(n=n, sum=str(s), sum_square=str(q), mean=str(mean), variance=str(var), radius=str(rad), endpoint=str(end), record_endpoint=str(row['interval'][i]), delta=str(end - row['interval'][i])))
                result[k] = sides
            out[name] = dict(tests=t, classes=result)

def num(x):
    return iv.mpf(x) if isinstance(x, float) else iv.mpf(str(x))

def dot(a, b):
    return sum((x * y for x, y in zip(a, b)), num(0))

def ends(x):
    return [math.nextafter(float(x.a), -math.inf), math.nextafter(float(x.b), math.inf)]

def project(path):
    rec = json.loads(read(path)) if isinstance(path, Path) else path
    weights = rec['weights']
    box = rec['class_box']
    ref = (box[0][0][0] + box[0][0][1]) / 2
    centers = [[(num(lo) + num(hi)) / (2 * num(ref)) for lo, hi in side] for side in box]
    delta = [[iv.mpf([lo, hi]) / num(ref) - c for (lo, hi), c in zip(side, centers[i])] for i, side in enumerate(box)]
    rows = [[num(round(float(v) * 720)) / 720 for v in row] for row in COEFF]
    rows.append([sum((row[j] for row in rows), num(0)) for j in range(11)])
    # Exact remainder: -delta_D * (delta_N - ratio * delta_D) / (D0 * (D0 + delta_D)).
    ratios = []
    for c in rows:
        d = dot(c, centers[0])
        n = dot(c, centers[1])
        dd = dot(c, delta[0])
        dn = dot(c, delta[1])
        ratio = n / d
        assert float((d + dd).a) > 0
        ratios.append((ratio, [-x * ratio / d for x in c], [x / d for x in c], -dd * (dn - ratio * dd) / (d * (d + dd))))
    vertices = []
    for k in range(4):
        others = [j for j in range(4) if j != k]
        for bits in itertools.product((0, 1), repeat=3):
            w = [None] * 4
            for j, b in zip(others, bits):
                w[j] = num(weights[j][b])
            w[k] = num(1) - sum((w[j] for j in others), num(0))
            if w[k].b >= num(weights[k][0]).a and w[k].a <= num(weights[k][1]).b:
                vertices.append(w)
    result = []
    for w in vertices:
        factors = w + [-num(1)]
        central = sum((f * r[0] for f, r in zip(factors, ratios)), num(0))
        grad0 = [sum((f * r[1][j] for f, r in zip(factors, ratios)), num(0)) for j in range(11)]
        grad1 = [sum((f * r[2][j] for f, r in zip(factors, ratios)), num(0)) for j in range(11)]
        rem = sum((f * r[3] for f, r in zip(factors, ratios)), num(0))
        result.append(ends(-(central + dot(grad0, delta[0]) + dot(grad1, delta[1]) + rem) / 2))
    return dict(vertices=len(vertices), difference=[min((v[0] for v in result)), max((v[1] for v in result))])

def product_b2(out):
    with localcontext() as ctx:
        ctx.prec = 60
        cfg = json.loads(read(data / 'b2-product-preregistered.json'), parse_float=D)
        raw = json.loads(read(data / 'b2-m48.json'), parse_float=D)
        signs = json.loads(read(data / 'b2-signs-196.json'), parse_float=D)
        q, t, alpha = (cfg[k] for k in ('q', 't', 'product_upper_alpha'))
        g = (-(1 - q).ln() - q) / (q * q)
        total = D(0)
        sq = D(0)
        allowance = D(0)
        max_ratio = D(0)
        blocks = {}
        for key, spec in cfg['classes'].items():
            frac = Fraction(spec['coefficient'])
            c = D(frac.numerator) / D(frac.denominator)
            i = spec['endpoint']
            row = raw['classes'][key]
            n = row['paths']
            assert n == spec['paths'] and row['scale'][i] == spec['trace_factor']
            s = sum((m['sum'][i] for m in row['moments']), D(0))
            s2 = sum((m['sum_square'][i] for m in row['moments']), D(0))
            mu = spec['pilot_center']
            scale = spec['trace_factor']
            a = c * scale / n
            total += c * scale * s / n
            sq += a * a * (s2 - 2 * mu * s + n * mu * mu)
            allowance += abs(c) * scale * cfg['normalized_weight_roundoff']
            bound = abs(a) * (1 - mu if i else mu)
            max_ratio = max(max_ratio, t * bound / q)
            blocks[key] = {'n': n, 'sum': str(s), 'sum_square': str(s2), 'contribution': str(c * scale * s / n), 't_bound_over_q': str(t * bound / q)}
        upper = total + g * t * sq - alpha.ln() / t + allowance
        coeff = [D(sum((round(float(COEFF[i, j]) * 720) for i in range(4)))) / 720 for j in range(11)]
        db = signs['class_box'][0]
        dlo = sum((c * (r[0] if c >= 0 else r[1]) for c, r in zip(coeff, db)))
        dhi = sum((c * (r[1] if c >= 0 else r[0]) for c, r in zip(coeff, db)))
        result = {'blocks': blocks, 'uncorrected': str(total), 'square_correction': str(g * t * sq), 'probability_correction': str(-alpha.ln() / t), 'roundoff_allowance': str(allowance), 'numerator_upper': str(upper), 'max_t_bound_over_q': str(max_ratio), 'denominator': [str(dlo), str(dhi)], 'equilibrium_lower': str(D('.5') - upper / (2 * dhi)), 'union_failure': str(D('.0075') + signs['joint_failure_bound'] + alpha)}
        assert max_ratio <= 1 and upper < 0 and (dlo > 0)
        out['b2_product_independent'] = result

def product_b3(out):
    with localcontext() as ctx:
        ctx.prec = 60
        cfg = json.loads(read(data / 'cold-eq-design.json'), parse_float=D)
        raw = json.loads(read(data / 'cold-eq-3-m64.json'), parse_float=D)
        q, t, alpha = (cfg['q'], cfg['t'], D(1) / 300)
        g = (-(1 - q).ln() - q) / (q * q)
        total = sq = allowance = D(0)
        max_ratio = D(0)
        blocks = {}
        for key, spec in cfg['classes'].items():
            frac = Fraction(spec['coefficient'])
            c = D(frac.numerator) / D(frac.denominator)
            side = spec['endpoint']
            row = raw['classes'][key]
            n = row['paths']
            assert n == spec['paths'] and row['scale'][side] == spec['trace_factor']
            s = sum((x['sum'][side] for x in row['moments']), D(0))
            s2 = sum((x['sum_square'][side] for x in row['moments']), D(0))
            mu = spec['pilot_center']
            a = c * spec['trace_factor'] / n
            total += c * spec['trace_factor'] * s / n
            sq += a * a * (s2 - 2 * mu * s + n * mu * mu)
            allowance += abs(c) * spec['trace_factor'] * cfg['normalized_weight_roundoff']
            bound = abs(a) * (1 - mu if c < 0 else mu)
            max_ratio = max(max_ratio, t * bound / q)
            blocks[key] = {'n': n, 'sum': str(s), 'sum_square': str(s2)}
        corr = g * t * sq
        lower = total - corr + alpha.ln() / t - allowance
        pval = (-t * (total - corr - allowance)).exp()
        omega = D(3) / 8
        floor = D(9) * ((D(2).sqrt() + D(1) / 4).ln() * D(2) / 3).exp() * ((D(40) * (1 - omega ** 2)).ln() / 3).exp() + D('11.5') * omega
        # Round the independently reconstructed b2 denominator upper endpoint upward.
        # The remaining Decimal calculation is a high-precision cross-check,
        # rather than an outward-rounded replacement for the native certificate.
        den = D.from_float(math.nextafter(float(out['b2_product_independent']['denominator'][1]), math.inf)) * (cfg['shift'] - floor).exp()
        r = {'blocks': blocks, 'uncorrected': str(total), 'square_correction': str(corr), 'roundoff': str(allowance), 'max_t_bound_over_q': str(max_ratio), 'old_lower': str(total - corr + D('.01').ln() / t - allowance), 'alpha_one_third_percent_lower': str(lower), 'p_value_bound': str(pval), 'spectral_floor': str(floor), 'denominator_upper': str(den), 'equilibrium_upper': str(D('.5') - lower / (2 * den))}
        assert lower > 0 and max_ratio <= 1
        r['denominator_source'] = 'b2 independent upper endpoint, rounded upward to binary64'
        out['b3_independent'] = r
    raw1 = json.loads(read(data / 'b1-m48.json'))
    weights = json.loads(read(data / 'b1-signs.json'))['weights']
    box = [[raw1['classes'][s + c]['interval'] for c in CLASSES] for s in ['D', 'N']]
    out['b1_m48_independent'] = project({'weights': weights, 'class_box': box})
    out['three_sign_union_bound'] = 0.0025 + 0.00025 + 1 / 300
    rec = json.loads(read(data / 'b1-m48.json'))
    box = [[iv.mpf(rec['classes'][side + c]['interval']) for c in CLASSES] for side in ('D', 'N')]
    coefficients = [num(sum((round(float(COEFF[i, j]) * 720) for i in range(4)))) / 720 for j in range(11)]
    denominator = dot(coefficients, box[0])
    numerator = dot(coefficients, box[1])
    assert denominator.a > 0
    eq = ends(num('0.5') - numerator / (2 * denominator))
    assert eq[1] < 0.5
    out['b1_m48_independent']['equilibrium'] = eq
    assert out['b1_m48_independent']['difference'][0] > 0


def outward(v):
    return [math.nextafter(float(v.a), -math.inf), math.nextafter(float(v.b), math.inf)]

def equilibrium_projection(box):
    ordinary, inverted = ([iv.mpf(row) for row in side] for side in box)
    identity = ordinary[0]
    assert identity.a > 0
    ordinary = [iv.mpf(1)] + [x / identity for x in ordinary[1:]]
    inverted = [x / identity for x in inverted]
    coeff = [sum(iv.mpf(round(float(COEFF[i, j]) * 720)) / 720 for i in range(4)) for j in range(11)]
    den = dot(coeff, ordinary)
    assert den.a > 0
    return outward(iv.mpf('.5') - dot([c / den for c in coeff], inverted) / 2)

def product_interval(cfg, raw, direction, alpha):
    q, t = iv.mpf(cfg['q']), iv.mpf(cfg['t'])
    g = (-iv.ln(1-q)-q)/(q*q)
    center = total = squares = allowance = iv.mpf(0)
    for key, spec in cfg['classes'].items():
        side = spec['endpoint']
        frac = direction * Fraction(spec['coefficient'])
        coef = iv.mpf(frac.numerator) / frac.denominator
        row = raw['classes'][key]
        n = row['paths']
        assert (n, row['scale'][side]) == (spec['paths'], spec['trace_factor'])
        mu = iv.mpf(spec['pilot_center'])
        factor = iv.mpf(spec['trace_factor'])
        scaled = coef * factor / n
        bound = abs(scaled) * ((1-mu) if side else mu)
        assert (t*bound).b <= q.a
        one = sum(iv.mpf(m['sum'][side]) for m in row['moments'])
        two = sum(iv.mpf(m['sum_square'][side]) for m in row['moments'])
        center += coef*factor*mu
        total += scaled*(one-n*mu)
        squares += scaled**2*(two-2*mu*one+n*mu**2)
        allowance += abs(coef)*factor*iv.mpf(cfg['normalized_weight_roundoff'])
    return center + total + g*t*squares - iv.ln(iv.mpf(alpha))/t + allowance

def verify_table():
    b1 = json.loads(read(data / 'b1-signs.json'))
    b2 = json.loads(read(data / 'b2-signs-196.json'))
    cfg2 = json.loads(read(data / 'b2-product-preregistered.json'))
    cfg3 = json.loads(read(data / 'cold-eq-design.json'))
    raw2 = json.loads(read(data / 'b2-m48.json'))
    raw3 = json.loads(read(data / 'cold-eq-3-m64.json'))
    coeff = [sum(iv.mpf(round(float(COEFF[i, j])*720))/720 for i in range(4)) for j in range(11)]
    den = dot(coeff, [iv.mpf(pair) for pair in b2['class_box'][0]])
    assert den.a > 0
    den_hi = outward(den)[1]
    u2 = product_interval(cfg2, raw2, 1, cfg2['product_upper_alpha'])
    assert u2.b < 0
    base2 = equilibrium_projection(b2['class_box'])
    p2 = [max(base2[0], outward(iv.mpf('.5')-u2.b/(2*den.b))[0]), base2[1]]
    u3 = product_interval(cfg3, raw3, -1, cfg3['product_lower_alpha'])
    low3 = outward(-u3)[0]
    assert low3 > 0
    omega = iv.mpf(3)/8
    floor = 9*(iv.sqrt(2)+iv.mpf(1)/4)**(iv.mpf(2)/3)*(40*(1-omega**2))**(iv.mpf(1)/3)+iv.mpf('11.5')*omega
    den3 = iv.mpf(den_hi)*iv.exp(iv.mpf(cfg3['shift'])-floor)
    p3_hi = outward(iv.mpf('.5')-iv.mpf(low3)/(2*den3))[1]
    projected = [equilibrium_projection(b1['class_box']), p2, [None, p3_hi]]
    with (data / 'three-temperatures.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    for row, calculated in zip(rows, projected):
        lo, hi = row['p_min_display'], row['p_max_display']
        assert not lo or float(lo) <= calculated[0]
        assert not hi or float(hi) >= calculated[1]
        print('table b=' + row['b'] + ' reconstructed:', calculated, 'display bounds contain result')
    print('b2 class-box projection:', base2)
    print('b2 product upper:', outward(u2)[1], 'denominator upper:', den_hi)
    print('b3 alpha=.01 numerator lower:', low3, 'denominator upper:', outward(den3)[1])


out = {}
class_moments(out)
product_b2(out)
product_b3(out)
print("b1 equilibrium:", out["b1_m48_independent"]["equilibrium"])
print("b2 numerator upper:", out["b2_product_independent"]["numerator_upper"])
print("b2 probability lower:", out["b2_product_independent"]["equilibrium_lower"])
print("b3 numerator lower at 1/300:", out["b3_independent"]["alpha_one_third_percent_lower"])
print("b3 probability upper at 1/300:", out["b3_independent"]["equilibrium_upper"])
print("three-sign risk:", out["three_sign_union_bound"])

verify_table()
