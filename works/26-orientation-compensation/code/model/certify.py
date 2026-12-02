"""Interval sign check for c4 in the two stationary angle slices."""

import mpmath as mp

from coefficients import EDGES


def endpoint_hessian(ctx, k, eta, diagonal, power):
    """Hessian in body coordinates, from the independent six-edge solution."""
    if diagonal:
        body = ctx.eye(3)
    else:
        cs = 1 / ctx.sqrt(2)
        body = ctx.matrix([[cs, -cs, 0], [cs, cs, 0], [0, 0, 1]])
    trap = body.T * ctx.diag([1 + eta, 1 - eta, k]) * body
    result = ctx.zeros(9)
    for i in range(3):
        for j in range(3):
            for col in range(3):
                result[3 * i + col, 3 * j + col] = trap[i, j]
    radii2 = [ctx.mpf(0)] * 3
    edges = []
    trace = ctx.fsum(trap[i, i] for i in range(3))
    for axis, j, l, sign in EDGES:
        weight = trace - 2 * trap[axis, axis] + 2 * sign * trap[j, l]
        dist2 = (4 * power / weight) ** (ctx.mpf(2) / (power + 2))
        edge = ctx.zeros(3, 1)
        edge[j], edge[l] = 1, sign
        for i in range(3):
            diagonal_weight = 1 - 2 * body[i, axis] ** 2
            diagonal_weight += 2 * sign * body[i, j] * body[i, l]
            radii2[i] += dist2 * diagonal_weight / 4
        edges.append((edge, dist2))
    root_gram = body.T * ctx.diag([ctx.sqrt(v) for v in radii2]) * body
    for edge, dist2 in edges:
        vector = root_gram * edge
        prefactor = power * dist2 ** (-ctx.mpf(power) / 2 - 1)
        block = prefactor * ((power + 2) * vector * vector.T / dist2 - ctx.eye(3))
        for i in range(3):
            for j in range(3):
                for a in range(3):
                    for b in range(3):
                        result[3 * i + a, 3 * j + b] += block[i, j] * edge[a] * edge[b]
    return result


def axial_eigenvectors(ctx, matrix):
    """Exact axial block decomposition at the common reference H(eta=0)."""
    basis = ctx.eye(9)
    sqrt2 = ctx.sqrt(2)
    xy_minus = (basis[:, 1] - basis[:, 3]) / sqrt2
    xy_plus = (basis[:, 1] + basis[:, 3]) / sqrt2
    diag_minus = (basis[:, 0] - basis[:, 4]) / sqrt2
    diag_plus = (basis[:, 0] + basis[:, 4]) / sqrt2
    pairs = [(ctx.mpf(0), xy_minus)]
    pairs += [((col.T * matrix * col)[0], col) for col in (xy_plus, diag_minus)]
    for left, right in ((diag_plus, basis[:, 8]), (basis[:, 2], basis[:, 6]),
                        (basis[:, 5], basis[:, 7])):
        a = (left.T * matrix * left)[0]
        d = (right.T * matrix * right)[0]
        b = (left.T * matrix * right)[0]
        gap = ctx.sqrt((a - d) ** 2 + 4 * b**2)
        for sign in (-1, 1):
            value = (a + d + sign * gap) / 2
            amplitude = value - a
            column = (b * left + amplitude * right) / ctx.sqrt(b**2 + amplitude**2)
            pairs.append((value, column))
    vectors = ctx.matrix([[column[i] for _, column in pairs] for i in range(9)])
    return [value for value, _ in pairs], vectors


def interval_coefficients(ctx, k, diagonal, power, values, vectors, step):
    zero = endpoint_hessian(ctx, k, 0, True, power)
    plus = endpoint_hessian(ctx, k, step, diagonal, power)
    minus = endpoint_hessian(ctx, k, -step, diagonal, power)
    first = (plus - minus) / (2 * step)
    second = (plus + minus - 2 * zero) / (2 * step**2)
    # On the complex disc |eta| <= 1/64 every entry has modulus < 1024.
    ratio = 64 * step
    bound = 1024 / (1 - ratio**2)
    tail_first = bound * ratio**3 / step
    tail_second = bound * ratio**4 / step**2
    for i in range(9):
        for j in range(9):
            first[i, j] += ctx.mpf([-tail_first.b, tail_first.b])
            second[i, j] += ctx.mpf([-tail_second.b, tail_second.b])
    first = vectors.T * first * vectors
    second = vectors.T * second * vectors
    roots = [ctx.sqrt(value) for value in values]
    deriv = [ctx.mpf(0)] + [1 / (4 * root) for root in roots[1:]]
    coeff = ctx.fsum(deriv[i] * second[i, i] for i in range(9))
    for i in range(9):
        for j in range(9):
            if i and j:
                divided = -1 / (4 * roots[i] * roots[j] * (roots[i] + roots[j]))
            elif i or j:
                positive = max(i, j)
                divided = deriv[positive] / values[positive]
            else:
                continue
            coeff += divided * first[i, j] ** 2 / 2
    return coeff


def c4_interval(power, step_exponent=45, digits=70):
    ctx = mp.iv
    ctx.dps = digits
    exponent = ctx.mpf(power + 2) / (power + 4)
    ratio = ctx.mpf(2) ** exponent
    k = 2 * ratio / (1 + ratio)
    d = 2 - k
    qd = (4 * power / d) ** (ctx.mpf(2) / (power + 2))
    qs = (4 * power / k) ** (ctx.mpf(2) / (power + 2))
    assert d.a > ctx.mpf(3) / 4 and k.b < ctx.mpf(13) / 10
    assert qs.a > 2 and qd.b < 4
    assert (qs - qd / 2).a > ctx.mpf(7) / 10 and (qd / 2).b < 2
    sample = endpoint_hessian(ctx, k, 0, True, power)
    values, vectors = axial_eigenvectors(ctx, sample)
    assert all(value.a > 0 for value in values[1:])
    step = ctx.mpf(2) ** (-step_exponent)
    diag = interval_coefficients(ctx, k, True, power, values, vectors, step)
    rot = interval_coefficients(ctx, k, False, power, values, vectors, step)
    return (diag - rot) / 2


if __name__ == "__main__":
    for p in (1, 2):
        for exponent in (36, 45):
            result = c4_interval(p, exponent)
            assert result.b < 0
            print(p, exponent, result)
