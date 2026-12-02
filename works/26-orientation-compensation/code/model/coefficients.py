"""Jacobi-coordinate classical wells and harmonic coefficient for the angle."""

import mpmath as mp


EDGES = [
    (axis, j, l, sign)
    for axis, j, l in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    for sign in (-1, 1)
]


def classical(power):
    nu = mp.mpf(power) / (power + 2)
    ratio = mp.power(2, 1 / (2 - nu))
    k0 = 2 * ratio / (1 + ratio)
    d = 2 - k0
    scale = mp.mpf(power + 2) / 2 * mp.power(4 * power, -nu)

    def edge_derivative(weight, order):
        return scale * mp.ff(nu, order) * weight ** (nu - order)

    return {
        "k0": k0,
        "a_prime": 2 * edge_derivative(d, 3) + 4 * edge_derivative(k0, 3),
        "b4": (-2 * edge_derivative(d, 4) + 4 * edge_derivative(k0, 4)) / 3,
        "b8": (edge_derivative(d, 4) + 2 * edge_derivative(k0, 4)) / 6,
        "I": (4 * power / d) ** (2 / mp.mpf(power + 2)),
    }


def rotation(theta):
    cosine, sine = mp.cos(theta), mp.sin(theta)
    return mp.matrix([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])


def well(k, eta, theta, power=1):
    trap = mp.diag([1 + eta, 1 - eta, k])
    body = rotation(theta)
    body_trap = body.T * trap * body
    gram = mp.zeros(3)
    energy = mp.mpf(0)
    for axis, j, l, sign in EDGES:
        weight = mp.fsum(body_trap[i, i] for i in range(3))
        weight += -2 * body_trap[axis, axis] + 2 * sign * body_trap[j, l]
        distance2 = (4 * power / weight) ** (2 / mp.mpf(power + 2))
        energy += (power + 2) / mp.mpf(2) * distance2 ** (-mp.mpf(power) / 2)
        for i in range(3):
            gram[i, i] += (-1 if i == axis else 1) * distance2 / 4
        gram[j, l] += sign * distance2 / 4
        gram[l, j] = gram[j, l]
    determinant = gram[0, 0] * gram[1, 1] - gram[0, 1] ** 2
    root_det = mp.sqrt(determinant)
    denominator = mp.sqrt(gram[0, 0] + gram[1, 1] + 2 * root_det)
    root = mp.zeros(3)
    for i in range(2):
        for j in range(2):
            root[i, j] = (gram[i, j] + (root_det if i == j else 0)) / denominator
    root[2, 2] = mp.sqrt(gram[2, 2])
    return body * root, trap, energy


def hessian(k, eta, theta, power=1):
    well_matrix, trap, _ = well(k, eta, theta, power)
    result = mp.diag([trap[i, i] for i in range(3) for _ in range(3)])
    for _, j, l, sign in EDGES:
        column = mp.zeros(3, 1)
        column[j], column[l] = 1, sign
        vector = well_matrix * column
        dist2 = mp.fdot(vector, vector)
        power_exp = -mp.mpf(power) / 2 - 1
        block = power * dist2**power_exp * (
            (power + 2) / dist2 * vector * vector.T - mp.eye(3)
        )
        for i in range(3):
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        result[3 * i + a, 3 * b + c] += block[i, b] * column[a] * column[c]
    return result


def hard_energy(k, eta, theta, power=1):
    values = mp.eigsy(hessian(k, eta, theta, power), eigvals_only=True)
    return mp.fsum(mp.sqrt(values[i]) for i in range(1, 9)) / 2


def c4_check(k, step, power=1):
    return (
        hard_energy(k, step, mp.mpf(0), power)
        - hard_energy(k, step, mp.pi / 4, power)
    ) / (2 * step**2)


def spectral_coefficient(k, theta, power=1):
    """Coefficient of eta**2 in half the trace of the hard square root."""
    zero = mp.mpf(0)
    matrices = mp.taylor(lambda eta: hessian(k, eta, theta, power), zero, 2)
    values, vectors = mp.eigsy(matrices[0])
    first = vectors.T * matrices[1] * vectors
    second = vectors.T * matrices[2] * vectors
    derivative = [zero] + [1 / (4 * mp.sqrt(values[i])) for i in range(1, 9)]
    coefficient = mp.fsum(derivative[i] * second[i, i] for i in range(9))
    for i in range(9):
        for j in range(9):
            if i == 0 and j == 0:
                continue
            if i and j:
                left, right = mp.sqrt(values[i]), mp.sqrt(values[j])
                divided_difference = -1 / (4 * left * right * (left + right))
            else:
                divided_difference = (derivative[i] - derivative[j]) / (values[i] - values[j])
            coefficient += divided_difference * first[i, j] ** 2 / 2
    return coefficient, list(values)


if __name__ == "__main__":
    mp.mp.dps = 55
    for p in (1, 2):
        params = classical(p)
        for name, value in params.items():
            print(p, name, mp.nstr(value, 28))
        for exponent in (6, 10, 14, 18, 22):
            step = mp.power(2, -exponent)
            print(p, exponent, mp.nstr(c4_check(params["k0"], step, p), 28))
