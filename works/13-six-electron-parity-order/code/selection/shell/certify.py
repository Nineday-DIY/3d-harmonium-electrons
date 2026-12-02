"""Interval certificate for a quartic lower envelope of the octahedral well."""

from decimal import Decimal, ROUND_FLOOR
from itertools import combinations

from mpmath import iv


class Slice:
    def __init__(self):
        self.a = (iv.sqrt(2) + iv.mpf(1) / 4) ** (iv.mpf(1) / 3)
        self.groups = [(0,), (1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)]
        modes = self.modes()
        sites = [[sign * int(i == j) for j in range(3)]
                 for i in range(3) for sign in (1, -1)]
        bonds = []
        for i, j in combinations(range(6), 2):
            bond = [self.a * (u - v) for u, v in zip(sites[i], sites[j])]
            length_squared = dot(bond, bond)
            shifts = [[u - v for u, v in zip(mode[i], mode[j])] for mode in modes]
            linear = [2 * dot(bond, shift) / length_squared for shift in shifts]
            quadratic = [[dot(u, v) / length_squared for v in shifts] for u in shifts]
            bonds.append((1 / iv.sqrt(length_squared), linear, quadratic))

        self.rest = [[iv.mpf(int(i == j)) / 2 - sum(w * m[i][j] / 2 for w, _, m in bonds)
                      for j in range(12)] for i in range(12)]
        self.square = [[sum(w * l[i] * l[j] * 3 / 8 for w, l, _ in bonds)
                        for j in range(12)] for i in range(12)]

        def cubic(i, j, k):
            return sum(w * ((l[i] * m[j][k] + l[j] * m[i][k] + l[k] * m[i][j]) / 4
                            - 5 * l[i] * l[j] * l[k] / 16) for w, l, m in bonds)

        gg = [[cubic(i, j, k) for j in range(6) for k in range(6)] for i in range(6)]
        self.cubic_even = tensor_bound(gg)
        self.cubic_mixed = [[[3 * cubic(i, j, k) for k in range(6, 12)]
                             for j in range(6, 12)] for i in range(6)]

    @staticmethod
    def modes():
        modes = []
        # Radial, diagonal trace-free and symmetric off-diagonal modes.
        for v, norm in [([1, 1, 1], iv.sqrt(6)), ([1, -1, 0], iv.mpf(2)),
                        ([1, 1, -2], iv.sqrt(12))]:
            modes.append([[sign * v[i] * int(i == j) / norm for j in range(3)]
                          for i in range(3) for sign in (1, -1)])
        for i, j in combinations(range(3), 2):
            modes.append([[sign * int((k, l) in ((i, j), (j, i))) / iv.mpf(2)
                           for l in range(3)] for k in range(3) for sign in (1, -1)])

        # Soft odd modes followed by hard odd modes, with one mode per output axis.
        for soft in (True, False):
            for i in range(3):
                v = [-2 if j == i else 1 for j in range(3)]
                norm = iv.sqrt(12)
                if soft:
                    j, k = [j for j in range(3) if j != i]
                    v[i], v[j], v[k] = 0, 1, -1
                    norm = iv.mpf(2)
                modes.append([[v[k] * int(l == i) / norm for l in range(3)]
                              for k in range(3) for _ in range(2)])
        return modes

    def verify(self, radius, floor):
        # q_b <= (radius/a)^2 for every bond throughout the full ball.
        factor = 1 - 5 * (radius / self.a) ** 2 / 6
        matrix = [[self.rest[i][j] + factor * self.square[i][j]
                   for j in range(12)] for i in range(12)]
        rows = [(row[i] - sum(abs(x) for j, x in enumerate(row) if i != j)).a
                for i, row in enumerate(matrix)]
        group_floor = [(min(rows[i] for i in group) - floor).a for group in self.groups]
        even_floor = [(d - radius * self.cubic_even).a for d in group_floor[:3]]
        if min(even_floor) <= 0:
            return None
        norm = [iv.sqrt(d) for d, group in zip(even_floor, self.groups[:3]) for _ in group]
        tensor = [[[x / d for x in row] for row in plane]
                  for d, plane in zip(norm, self.cubic_mixed)]

        def pure_norm(start):
            indices = range(start, start + 3)
            unit = [plane[start][start] for plane in tensor]
            equal = [sum(plane[j][k] for j in indices for k in indices) / 3
                     for plane in tensor]
            return iv.sqrt(max(dot(unit, unit).b, dot(equal, equal).b)).b

        ss = pure_norm(0)
        hh = pure_norm(3)
        sh = 2 * tensor_bound([[plane[j][k] for j in range(3) for k in range(3, 6)]
                               for plane in tensor])
        ds, dh = group_floor[3:]
        r2 = radius**2 / 4
        p0 = ds - r2 * ss**2
        p1 = -2 * r2 * ss * sh
        p2 = ds + dh - r2 * (sh**2 + 2 * ss * hh)
        p3 = -2 * r2 * sh * hh
        p4 = dh - r2 * hh**2
        if min(p0.a, p4.a) <= 0:
            return None
        middle = p2 - p1**2 / (4 * p0) - p3**2 / (4 * p4)
        if middle.a <= 0:
            return None
        return {
            "even_square_diagonal_lower": [lower(d, 10) for d in even_floor],
            "mixed_norm_upper": [upper(x, 10) for x in (ss, sh, hh)],
            "quartic_squares_diagonal_lower": [lower(x, 10) for x in (p0, middle, p4)],
        }


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def tensor_bound(matrix):
    return iv.sqrt(max(sum(abs(dot(x, y)) for y in matrix).b for x in matrix)).b


def lower(x, places):
    scale = 10**places
    guess = int((Decimal(str(float(x.a))) * scale).to_integral_value(rounding=ROUND_FLOOR))
    if (iv.mpf(guess) / scale).b >= x.a:
        guess -= 1
    assert (iv.mpf(guess) / scale).b < x.a
    return str(Decimal(guess) / scale)


def upper(x, places):
    return str(-Decimal(lower(-x, places)))
