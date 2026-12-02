"""A continuous finite-h long-wave bound on individual opposite-pair radii."""
import json
from pathlib import Path
import sys

from mpmath import iv

HERE = Path(__file__).resolve().parent
BRIDGE = HERE
sys.path.insert(0, str(BRIDGE))
from bounds import TAU, I, CLASSES, defect, encl, free_data, lower_mass


def radius_tail(s, h, baseline, T, w):
    """Twisted unnormalized E[t_1^2; t_1>T], with the bridge's energy shift."""
    def f(y):
        return iv.exp(-s*iv.sqrt(y))/iv.sqrt(y)

    def df(y):
        return -f(y)*(1+s*iv.sqrt(y))/(2*y)

    L = T+w+f(4*T)+3*f(4*w/3)+12*f(T+w/3)+12*f(2*w/3)
    a = 1+4*df(4*T)+12*df(T+w/3)
    b0 = 1+4*df(4*w/3)+4*df(T+w/3)+8*df(2*w/3)
    C = max(I(0), (-I(1)/2-8*min(df(T+w/3),df(2*w/3))).b)
    assert a>0 and b0>0
    action_scale = TAU*h*h
    lam = action_scale/iv.pi**2
    trace = 9*action_scale/4
    assert 2*TAU*C*lam < 1
    log_normal = -9*iv.log(2)-trace/(2*lam)*iv.log(1-2*TAU*C*lam)

    def hyperbolic(x):
        return (iv.exp(x)-iv.exp(-x))/2, (iv.exp(x)+iv.exp(-x))/2

    xa = TAU*h*iv.sqrt(a)/2
    sa,ca = hyperbolic(xa)
    sb,_ = hyperbolic(TAU*h*iv.sqrt(b0)/2)
    var = h*ca/(2*iv.sqrt(a)*sa)
    assert 1/var > I('2.5')/T
    moment = T**I('2.5')*iv.exp(-T/var)/(var**I('1.5')*(iv.sqrt(iv.pi)/2)*(1/var-I('2.5')/T))
    return iv.exp(TAU*(baseline-L+a*T+b0*w)+log_normal)*moment/(2*sa)**3/(2*sb)**9


def certify(row):
    h = I(1)/row["h_inverse"]
    s = I(row["s"])
    baseline = I("21.8327949267" if s==0 else "16.3066160124")
    a = TAU*h*h
    cycles = (2,)*4
    centroid, variance_cap = I("2.55"), I(".3")
    _, bad, bad_m = defect(*free_data(cycles,-1,a),s,baseline,baseline,centroid,variance_cap)
    single = lower_mass(cycles,-1,a,s,baseline)
    halfside = I(".76") if s==0 else I(".755")
    mix = 384/(1+383*iv.exp(-TAU*halfside**2))**2
    normalizer = single*mix
    # Imported log is a binary64 outward upper bound from the 256-bin certificate.
    nuisance = iv.exp(I(row["ln_nuisance_marked_upper_over_pair_lower"]))/mix
    T = I("5.5")
    w = I("4.7") if s==0 else I("4.4")
    tail = radius_tail(s,h,baseline,T,w)/normalizer
    Q = I(".625")
    good = (1-I(".4")*Q**2*T)*centroid**2/28 - variance_cap/21
    margin = good*(1-bad/normalizer)-bad_m/(21*normalizer)-4*Q**2*tail/35-nuisance
    den_upper = (14*iv.exp(I(row["ln_identity_mass_upper_scaled"]))
                 +630*iv.exp(I(row["ln_pair_mass_upper_scaled_one_matching"])))
    for g in row["classes"]:
        den_upper += abs(CLASSES[g["cycle_type"]]["signed_chi"])*iv.exp(I(g["ln_mass_upper_scaled"]))
    absolute = 105*normalizer*margin/den_upper
    m_hi = I(row["mean_r_squared_bounds_both_parities"][1])
    virial = 28*(1+s*iv.sqrt(I(26)/7))*iv.exp(-s*iv.sqrt(I(26)/7))/iv.sqrt(I(26)/7)
    assert virial>13 and good>0
    return {"h_inverse":row["h_inverse"], "s":row["s"], "Q_max":".625",
            "mix_multiplier":encl(mix), "one_radius_tail_over_mix_upper":encl(tail)[1],
            "nuisance_over_mix_upper":encl(nuisance)[1],
            "good_lower":encl(good)[0], "signed_margin_over_mix_lower":encl(margin)[0],
            "absolute_D_per_Q2_lower":encl(absolute)[0],
            "absolute_D_at_X1.10_lower":encl(absolute*I("1.10")**2/m_hi)[0],
            "X_max_common_lower":encl(Q*iv.sqrt(I(26)/7))[0]}


