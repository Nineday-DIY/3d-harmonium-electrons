"""Two-body radial checks and interval-certified step-potential comparisons."""

from dataclasses import dataclass
import math

from mpmath import iv
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq
from scipy.special import erfc


iv.prec = 112


def erfc_point_interval(z):
    """Enclose erfc at a nonnegative point by alternating remainder bounds."""
    if z > 5:
        term = iv.mpf(1)
        total = term
        for n in range(1, 9):
            term *= -(2*n-1)/(2*z*z)
            total += term
        next_total = total - term*17/(2*z*z)
        return iv.mpf([next_total.a, total.b])*iv.exp(-z*z)/(iv.sqrt(iv.pi)*z)
    term = z
    total = term
    for n in range(1, 161):
        term *= -(z*z)/n
        total += term/(2*n+1)
        if n > z*z and abs(term) < iv.mpf("1e-31"):
            break
    next_total = total - term*z*z/((n+1)*(2*n+3))
    low, high = (total, next_total) if n % 2 else (next_total, total)
    return 1-2*iv.mpf([low.a, high.b])/iv.sqrt(iv.pi)


def erfc_interval(z):
    return iv.mpf([erfc_point_interval(z.b).a, erfc_point_interval(z.a).b])


@dataclass
class Screen:
    profile: str
    log_b: int
    diameter: float

    def __post_init__(self):
        power = {"yukawa": 1, "erfc": 2}[self.profile]
        rhs = self.log_b - math.log(self.diameter)
        y = brentq(lambda x: x-math.log(x)/power-rhs, 1/power, 2*rhs+4,
                   xtol=1e-14)
        lo = iv.mpf(y)-iv.mpf("1e-12")
        hi = iv.mpf(y)+iv.mpf("1e-12")
        rhs_interval = self.log_b-iv.log(iv.mpf(str(self.diameter)))
        assert lo > iv.mpf(1)/power
        assert lo-iv.log(lo)/power < rhs_interval < hi-iv.log(hi)/power
        self.strength_interval = iv.exp(iv.mpf([lo.a, hi.b]))
        self.range_interval = iv.exp(self.log_b)/self.strength_interval
        self.strength = math.exp(y)
        self.range = math.exp(self.log_b-y)

    def potential(self, x):
        """In units of hbar omega, for a single pair."""
        kernel = np.exp(-x/self.range) if self.profile == "yukawa" else erfc(x/self.range)
        return self.strength*kernel/x

    def potential_interval(self, x):
        z = x/self.range_interval
        kernel = iv.exp(-z) if self.profile == "yukawa" else erfc_interval(z)
        return self.strength_interval*kernel/x


def march(cells, dx, energy, interval=False):
    """Return below/above for a positive half-line or a finite Dirichlet zero."""
    sqrt = iv.sqrt if interval else math.sqrt
    tan = iv.tan if interval else math.tan
    exp = iv.exp if interval else math.exp
    slope = None
    for potential in cells:
        delta = potential-energy
        if interval and not (delta > 0 or delta < 0):
            return None
        if delta > 0:
            k = sqrt(delta)
            exponential = exp(-2*k*dx)
            c = (1-exponential)/(1+exponential)/k
        elif delta < 0:
            k = sqrt(-delta)
            assert k*dx < 1
            c = tan(k*dx)/k
        else:
            c = dx
        if slope is None:
            slope = 1/c
            continue
        denominator = 1+slope*c
        if denominator < 0:
            return "above"
        if not denominator > 0:
            return None
        slope = (slope+delta*c)/denominator
    return "below" if slope > 0 else None


def radial_interval(d, angular, screen=None, cells_per_unit=100, factor=1):
    """Enclose the ground eigenvalue of -u''+[l(l+1)/r²+r²/4+factor*V]u."""
    end = 14
    start_lower = d
    start_upper = d if d else 1/cells_per_unit
    if d == 0 and screen is None:
        return [angular+1.5, angular+1.5]
    answer = []
    for mode, start in (("below", start_lower), ("above", start_upper)):
        count = round((end-start)*cells_per_unit)
        grid = np.linspace(start, end, count+1)
        dx = grid[1]-grid[0]
        square_edge, short_edge = ((grid[:-1], grid[1:]) if mode == "below"
                                   else (grid[1:], grid[:-1]))
        pot = square_edge**2/4 + angular*(angular+1)/short_edge**2
        if screen is not None:
            pot += factor*screen.potential(short_edge)
        good, bad = (0., 48.) if mode == "below" else (48., 0.)
        assert march(pot, dx, good) == mode
        for _ in range(21):
            trial = (good+bad)/2
            if march(pot, dx, trial) == mode:
                good = trial
            else:
                bad = trial
        step = (end-iv.mpf(start))/count
        checked = []
        for i in range(count):
            low = start+i*step
            high = start+(i+1)*step
            wide, short = (low, high) if mode == "below" else (high, low)
            cell = wide*wide/4 + angular*(angular+1)/(short*short)
            if screen is not None:
                cell += factor*screen.potential_interval(short)
            checked.append(cell.a if mode == "below" else cell.b)
        for margin in (.001, .002, .004, .01, .04):
            rounded = (math.floor((good-margin)*10000)/10000 if mode == "below"
                       else math.ceil((good+margin)*10000)/10000)
            threshold = iv.mpf(str(rounded))
            if march(checked, step, threshold, interval=True) == mode:
                answer.append(rounded)
                break
        else:
            raise RuntimeError((mode, d, angular, good))
    return answer


def finite_difference(d, angular, points_per_unit, screen=None, factor=1):
    """Independent tridiagonal calculation with exact hard-wall endpoint."""
    length = 14-d
    intervals = round(length*points_per_unit)
    dx = length/intervals
    x = d+dx*np.arange(1, intervals)
    potential = x*x/4+angular*(angular+1)/(x*x)
    if screen is not None:
        potential += factor*screen.potential(x)
    return float(eigh_tridiagonal(
        2/dx**2+potential, np.full(intervals-2, -1/dx**2),
        select="i", select_range=(0, 0), lapack_driver="stebz",
    )[0][0])
