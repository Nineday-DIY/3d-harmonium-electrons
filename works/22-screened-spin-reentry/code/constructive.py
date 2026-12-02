"""Check the outward algebraic margins in the large-d proof (no eigensolver)."""
from fractions import Fraction as F


def main():
    d = 10**12
    width = F(1, 100)
    box = 10**4
    d43 = 10**16
    metric_error = F(6*box, d43)
    pi_lower = F(314, 100)
    box_gap = (1-10*metric_error)*pi_lower**2/(4*box**2) - 20*metric_error*18
    shape_gap = box_gap - F(12*160, box**3)
    ims_rotor = F(12*160, 1)/(width**3*d43)
    rotor_gap = F(5, 6) - ims_rotor
    assert box_gap > F(2, box**2) and shape_gap > F(1, box**2)
    assert shape_gap*10**8 > F(1, 2*d*d) and rotor_gap > F(1, 2)
    # At log b=10^60 and this d the two monotone-branch roots satisfy
    # 10^60 < log(lambda) < 2*10^60. See S3/S5 for the potential bounds.
    eta_high = F(1, 10**57)
    w_low = F(d, 10**58)
    soft_upper = 2*d*d
    barrier_low = 10**250
    tail_high = F(1, 10**300)
    dilation = ((1+eta_high)**2 - (1-2*eta_high)**2)*d*d
    kinetic = F(soft_upper, 1)/(w_low**2*(barrier_low-soft_upper))
    negative_margin = F(1, 2*d*d) - dilation - kinetic - 6*tail_high
    assert dilation < F(1, 10**32) and kinetic < F(1, 10**130)
    assert negative_margin > F(4, 10**25)
    print(f"scaled inner-box gap lower bound = {float(box_gap):.6e}")
    print(f"scaled L=0 shape gap after localization >= {float(shape_gap):.6e}")
    print(f"L>=1 rotor lower margin in units of 1/d^2 = {float(rotor_gap):.8f}")
    print(f"soft-potential -Delta lower margin = {float(negative_margin):.8e}")


if __name__ == "__main__":
    main()

