"""Independent one-dimensional quadratures for three-body shape-space action."""
import mpmath as mp

def compare(digits):
    mp.mp.dps = digits
    a = mp.root(3, 3) / mp.sqrt(2)
    lower = 3 * a*a * mp.sqrt(mp.mpf(2)/3) * mp.asinh(1/mp.sqrt(2))

    def integrand(t, path):
        if t == 1:
            return mp.mpf(0)
        u = t*t
        if path == "transverse minimum":
            v = mp.sqrt((4-u*u)/3)
            dv = -u/(3*v)
        elif path == "linear trial":
            dv = -mp.mpf("0.12")
            v = 1 + dv*(u-1)
        else:
            v, dv = 1, 0
        # Write u(V-Vmin)/a² without subtracting any nearly equal leading energies.
        # z=sqrt(u²+3v²)/2; f(z)-f(1)=(2/3)(z-1)²(z+2)/z.
        z = mp.sqrt(u*u+3*v*v)/2
        scaled = (1-u)**2*(u+2)/3 + u*2*(z-1)**2*(z+2)/(3*z)
        return 2*a*a*mp.sqrt(2*scaled*(1+dv*dv))
    print("digits", digits, "pointwise lower", mp.nstr(lower,16))
    for name in ["frozen", "transverse minimum", "linear trial"]:
        val = mp.quad(lambda t: integrand(t,name), [0,mp.mpf(".5"),1])
        print(name, mp.nstr(val, 16))
def enclose(paths, cells=4096):
    """Outward interval rectangular integration after q/a=t² cancels the singularity."""
    iv = mp.iv
    iv.dps = 35
    a2 = iv.exp(iv.log(3)*2/3)/2
    lower_exact = 3*a2*iv.sqrt(iv.mpf(2)/3)*iv.ln((1+iv.sqrt(3))/iv.sqrt(2))
    print("closed lower", lower_exact)
    for name in paths:
        total = iv.mpf(0)
        for i in range(cells):
            t = iv.mpf([i, i+1])/cells
            u = t**2
            if name == "pointwise lower":
                z, slope_sq = iv.mpf(1), iv.mpf(0)
            elif name == "transverse minimum":
                z, slope_sq = iv.mpf(1), u**2/(3*(4-u**2))
            elif name == "rational cubic trial":
                x = 2*u-1
                p = (210 + 140*x + 24*(2*x**2-1))/1000
                v = 1+(1-u)*p
                slope_sq = (-p+(1-u)*(280+192*x)/1000)**2
                z = iv.sqrt(u**2+3*v**2)/2
            else:
                z, slope_sq = iv.sqrt(u**2+3)/2, iv.mpf(0)
            scaled = (1-u)**2*(u+2)/3 + u*2*(z-1)**2*(z+2)/(3*z)
            total += 2*a2*iv.sqrt(2*scaled*(1+slope_sq))/cells
        print(name, "enclosure", total)

if __name__ == "__main__":
    compare(32)
    compare(55)
    enclose(["pointwise lower", "transverse minimum", "rational cubic trial", "frozen"])
