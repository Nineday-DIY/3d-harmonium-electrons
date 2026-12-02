"""Interval enclosures for the reduced stationary equations."""
from mpmath import iv, mp
import numpy as np

POINTS = ("0", "0.25", "0.5")
MULTIPLICITIES = (8, 8, 8, 4)
mp.dps = iv.dps = 65


def shell_vectors(sqrt_two):
    return ((2 - sqrt_two, 4), (2, 0), (2 + sqrt_two, 4), (4, 0))


def shell_distances(x, y, ctx=mp):
    return [ctx.sqrt(a * x + b * y) for a, b in shell_vectors(ctx.sqrt(2))]


def shell_data(x, y, s, ctx):
    ab = shell_vectors(ctx.sqrt(2))
    distances = shell_distances(x, y, ctx)
    gradient = [ctx.mpf(4), ctx.mpf(4)]
    jacobian = [[ctx.mpf(0) for _ in range(2)] for _ in range(2)]
    derivative_over_s = [ctx.mpf(0), ctx.mpf(0)]
    for v, d, m in zip(ab, distances, MULTIPLICITIES):
        factor = m * ctx.exp(-s * d)
        g = factor * (1 + s * d) / d**3
        w = factor * (3 + 3 * s * d + (s * d)**2) / d**5
        for i in range(2):
            gradient[i] -= v[i] * g / 2
            derivative_over_s[i] += v[i] * factor / (2 * d)
            for j in range(2):
                jacobian[i][j] += v[i] * v[j] * w / 4
    return gradient, jacobian, derivative_over_s


def high_precision_station(s):
    return mp.findroot(
        lambda x, y: tuple(shell_data(x, y, s, mp)[0]),
        (mp.mpf("1.2"), mp.mpf("0.55")),
    )


def hull(low, high):
    return iv.mpf([low.a, high.b])


def enclose_station(s_low, s_high, center, radius):
    """A parameter-uniform strict Krawczyk inclusion in squared coordinates."""
    s = hull(iv.mpf(s_low), iv.mpf(s_high))
    center = [iv.mpf(mp.nstr(value, 60)) for value in center]
    error = iv.mpf([-iv.mpf(radius).b, iv.mpf(radius).b])
    box = [value + error for value in center]
    g_low = shell_data(*center, iv.mpf(s_low), iv)[0]
    g_high = shell_data(*center, iv.mpf(s_high), iv)[0]
    # Each gradient component is nondecreasing in s >= 0 at fixed geometry.
    gradient = [hull(low, high) for low, high in zip(g_low, g_high)]
    jac = shell_data(*box, s, iv)[1]
    inv = np.linalg.inv(np.array([
        [float(value.mid) for value in row] for row in jac
    ]))
    inv = [[iv.mpf(float(value)) for value in row] for row in inv]
    correction = []
    for i in range(2):
        shift = -sum(inv[i][j] * gradient[j] for j in range(2))
        variation = sum(
            ((i == j) - sum(inv[i][k] * jac[k][j] for k in range(2))) * error
            for j in range(2)
        )
        correction.append(shift + variation)
    contraction = max(
        sum(abs((i == j) - sum(inv[i][k] * jac[k][j] for k in range(2))).b
            for j in range(2))
        for i in range(2)
    )
    if any(not (error.a < c.a and c.b < error.b) for c in correction):
        raise ValueError("Krawczyk image reaches the box boundary")
    if not contraction < 1:
        raise ValueError("Krawczyk map is not a contraction on the box")
    return [value + shift for value, shift in zip(center, correction)], contraction


def ratio_slope_over_s(box, s):
    """Enclose (d/ds)(H^2/R^2)/s with its continuous value at s=0."""
    x, y = box
    _, ((j00, j01), (_, j11)), (g0, g1) = shell_data(x, y, s, iv)
    det = j00 * j11 - j01**2
    if not det.a > 0:
        raise ValueError("interval determinant reaches zero")
    t = y / x
    return ((j01 + t * j11) * g0 - (j00 + t * j01) * g1) / (x * det)


def interval_output(value, digits=24):
    """Render outward-rounded decimal endpoints."""
    scale = 10**digits
    scaled = value * scale
    integers = (int(mp.floor(mp.mpf(scaled.a))), int(mp.ceil(mp.mpf(scaled.b))))
    result = []
    for z in integers:
        magnitude = abs(z)
        result.append(f'{"-" if z < 0 else ""}{magnitude // scale}.{magnitude % scale:0{digits}d}')
    return result


