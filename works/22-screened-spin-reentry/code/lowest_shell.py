"""Full lowest-shell Schur comparison for an interior pair barrier."""

import argparse
from collections import defaultdict
import json
from math import comb
from pathlib import Path

from mpmath import iv

from certify import round_lower


def gaussian_moment(order, radius):
    """Outward integral of sqrt(2/pi) r^(2+2*order) exp(-r²/2)."""
    term = radius**(2*order+3)
    total = term/(2*order+3)
    for n in range(1, 25):
        term *= -radius**2/(2*n)
        total += term/(2*order+2*n+3)
    next_total = total-term*radius**2/(50*(2*order+53))
    return iv.mpf([next_total.a, total.b])*iv.sqrt(2/iv.pi)


def shell_shift(radius):
    orders = [gaussian_moment(order, radius) for order in range(3)]
    one_s = iv.mpf(13)/4*orders[0]+orders[1]/2+orders[2]/12
    one_d = iv.mpf(5)/2*orders[0]+orders[1]+orders[2]/30
    three_p = 2*orders[0]+4*orders[1]/3
    five_s = 2*orders[1]
    rows = []
    for label, h0, penetration in (
        ("1S+", 6.5, one_s),
        ("1D+", 6.5, one_d),
        ("3P+", 6.5, three_p),
        ("5S-", 7.5, five_s),
    ):
        shift = 2*penetration/(24-3*penetration)
        strength = (2-shift)/(2*(6-penetration))
        rows.append(dict(sector=label, penetration=float(penetration.mid),
                         lower=round_lower(h0+shift), barrier=float(strength.mid)))
    return rows


def dimensions(max_shell):
    # The one-quantum Jacobi space is the standard S4 representation,
    # repeated for the three spatial components.
    classes = (
        ((1, 1, 1, 1), 1, (2, 3, 1)),
        ((2, 1, 1), 6, (0, -1, -1)),
        ((2, 2), 3, (2, -1, 1)),
        ((3, 1), 8, (-1, 0, 1)),
        ((4,), 6, (0, 1, -1)),
    )
    result = [[0, 0, 0] for _ in range(max_shell+1)]
    for cycles, multiplicity, characters in classes:
        coefficients = {0: 1}
        for period in cycles:
            updated = defaultdict(int)
            for shell, value in coefficients.items():
                for n in range((max_shell-shell)//period+1):
                    updated[shell+period*n] += comb(n+2, 2)*value
            coefficients = updated
        for shell in range(max_shell+1):
            character = sum((-1)**i*comb(3, i)*coefficients.get(shell-i, 0)
                            for i in range(4))
            for index in range(3):
                result[shell][index] += multiplicity*character*characters[index]
    assert all(x % 24 == 0 for row in result for x in row)
    return [[x//24 for x in row] for row in result]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    intervals = [".85", ".9", ".95", "1"]
    report = dict(shells={d: shell_shift(iv.mpf(d)) for d in intervals},
                  dimensions=dimensions(12))
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
