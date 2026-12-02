"""Interval propagation of normal-shell certificates to Agmon action bounds."""

from decimal import Decimal
import json

from mpmath import iv

from sos import HERE, UNIT_TRIAL, gram_terms, lower, polynomial, verify


def envelope_tails(gates, end):
    radii = sorted(r for r in gates if r <= end)
    positions = [Decimal(0), *radii]
    values = {r: iv.mpf(str(r)) for r in positions}
    total = iv.mpf(0)
    for left,right in zip(positions,positions[1:]):
        lo, hi = values[left],values[right]
        slope = max([iv.mpf(0), *(value.a for r,value in gates.items() if r>=right)])
        level = max([iv.mpf(0), *((value*values[r]).a for r,value in gates.items() if r<=left)])
        whole_level = level*(hi-lo)
        whole_slope = slope*(hi**2-lo**2)/2
        piece = max(whole_level.a,whole_slope.a)
        if slope.a > 0:
            cross = level/slope
            if lo.b <= cross.a and cross.b <= hi.a:
                piece = max(piece,(level*(cross-lo)+slope*(hi**2-cross**2)/2).a)
        total += piece
    return 2*total


def main():
    iv.dps = 45
    old_gates = json.loads((HERE.parent/'grass_bounds'/'certificate.json')
                           .read_text(encoding='utf-8'))['shells']
    gates = {Decimal(row['radius']): iv.sqrt(2*iv.mpf(row['quadratic_floor']))
             for row in old_gates}
    a = (iv.sqrt(2)+iv.mpf(1)/4)**(iv.mpf(1)/3)
    critical_floor = iv.mpf('0.093146')
    for radius, slope in gates.items():
        r = iv.mpf(str(radius))
        assert r.b < a.a and ((r*slope)**2/2).b < critical_floor.a
    roots = []
    _, monomials, terms = gram_terms()
    for file in sorted(HERE.glob('certificate_0p*.json')):
        row = json.loads(file.read_text(encoding='utf-8'))
        radius = Decimal(row['radius'])
        r, level = iv.mpf(str(radius)),iv.mpf(row['level'])
        err = verify(row['integer_factor_rows'],row['factor_denominator_power'],
                     monomials,terms,polynomial(a,r,level,row.get('trial', UNIT_TRIAL)),r)
        assert level.a-err.b > iv.mpf(row['boundary_potential_lower']).b
        floor = iv.mpf(row['boundary_potential_lower'])
        assert floor.a > 0 and floor.b < critical_floor.a and r.b < a.a
        gates[radius] = max(gates.get(radius,iv.mpf(0)).a,(iv.sqrt(2*floor)/r).a)
        roots.append(radius)

    rows = []
    two_exteriors = []
    for radius in roots:
        r = iv.mpf(str(radius))
        tails = envelope_tails(gates,radius)
        velocity = max((c*min(r.a,iv.mpf(str(other)).a)).a for other,c in gates.items())
        direct = {d:iv.sqrt(d)*a-2*r for d in (4,8)}
        via = 2*direct[4]
        assert direct[4].a > 0
        bounds = {d:tails+velocity*min(direct[d].a,via.a) for d in direct}
        rows.append({'radius':str(radius),'both_tails_lower':lower(tails,12),
                     'outside_speed_lower':lower(velocity,12),
                     'short_action_lower':lower(bounds[4],12),
                     'far_action_lower':lower(bounds[8],12)})
        two_exteriors.append({'radius':str(radius),
                              'action_lower':lower(tails+velocity*via,12)})

    best_short = str(max(Decimal(row['short_action_lower']) for row in rows))
    best_far = str(max(Decimal(row['far_action_lower']) for row in rows))
    short, far = iv.mpf(best_short), iv.mpf(best_far)
    third = []
    for candidate in ('0.34','0.345','0.35','0.355','0.36'):
        r = iv.mpf(candidate)
        k = 1+12/(iv.sqrt(2)*(a-r))**3
        third.append({'radius':candidate,'action_lower':lower(2*short-iv.sqrt(k)*r**2,12)})
    assert far.a > iv.mpf('0.6883707959').b
    final_gate = rows[-1]
    radius = iv.mpf(final_gate['radius'])
    rho = iv.mpf('1.088')
    assert (2*a-radius-rho).a > 0
    assert iv.mpf(two_exteriors[-1]['action_lower']).a > iv.mpf('0.6883707959').b
    exterior_visit = (iv.mpf(final_gate['both_tails_lower'])
                      +2*iv.mpf(final_gate['outside_speed_lower'])*(2*a-radius-rho))
    assert exterior_visit.a > iv.mpf('0.6883707959').b
    summary = {'interval_decimal_precision':iv.dps, 'gates':rows,
               'best_short_action_lower':best_short, 'best_far_action_lower':best_far,
               'third_well_excursion':third, 'two_exterior_crossings':two_exteriors,
               'third_well_outer_visit': {'base_radius':final_gate['radius'],
                                          'third_radius':'1.088',
                                          'action_lower':lower(exterior_visit,12)}}
    (HERE/'action.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
