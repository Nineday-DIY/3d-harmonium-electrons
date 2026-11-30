"""Compare certified stationary values in the equal-mass harmonium potential."""

import argparse
import csv
from fractions import Fraction
from itertools import combinations
from math import ceil, floor, isqrt
from pathlib import Path
import re


FIELDS = ('n', 'dimension', 'position', 'line', 'U_grav', 'I_mass')
COUNTS = {5: [1, 4, 4], 6: [1, 8, 9]}
ROOT_SCALE = 10**30


def decode(token):
    """Decode TexWriter FloatTxt as exact decimal rational endpoints."""
    if '[' not in token:
        return Fraction(token), Fraction(token)
    prefix, suffixes = token.split('[', 1)
    assert suffixes.endswith(']'), token
    left, right = suffixes[:-1].split(',')
    # Negative common prefixes apply to magnitudes in increasing order.
    return tuple(sorted((Fraction(prefix + left), Fraction(prefix + right))))


def overlap(*boxes):
    lower = max(box[0] for box in boxes)
    upper = min(box[1] for box in boxes)
    assert lower <= upper, boxes
    return lower, upper


def root_bound(value, degree):
    """Floor the scaled root by integer comparison, then take one outward step."""
    q = floor(value * ROOT_SCALE**degree)
    if degree == 2:
        lower = isqrt(q)
    else:
        assert q >= 0 and degree == 3
        lower, upper = 0, 1 << ((q.bit_length() + 2) // 3)
        while upper - lower > 1:
            middle = (lower + upper) // 2
            if middle**3 <= q:
                lower = middle
            else:
                upper = middle
    return Fraction(lower, ROOT_SCALE), Fraction(lower + 1, ROOT_SCALE)


def square_box(box):
    lower, upper = box
    minimum = 0 if lower <= 0 <= upper else min(lower**2, upper**2)
    return minimum, max(lower**2, upper**2)


def coordinate_values(points):
    moment = [Fraction(0), Fraction(0)]
    potential = [Fraction(0), Fraction(0)]
    n = len(points)
    for point in points:
        for coord in point:
            lower, upper = square_box(coord)
            moment[0] += lower / n
            moment[1] += upper / n
    for first, second in combinations(points, 2):
        squares = [square_box((a[0] - b[1], a[1] - b[0]))
                   for a, b in zip(first, second, strict=True)]
        lo, hi = (sum(endpoints) for endpoints in zip(*squares))
        lo = root_bound(lo, 2)[0]
        hi = root_bound(hi, 2)[1]
        assert lo > 0
        potential[0] += 1 / (n**2 * hi)
        potential[1] += 1 / (n**2 * lo)
    return moment, potential


def report_rows(file, n, spatial):
    """Read the author files, keeping original one-based physical line numbers."""
    lines = file.read_text(encoding='ascii').splitlines()
    assert 'EQUAL MASSES' in lines
    blocks = [i for i, line in enumerate(lines) if line.startswith('position ')]
    declared_count = [line for line in lines if line.startswith('Number of different cc = ')]
    assert len(declared_count) == 1
    assert int(declared_count[0].split()[-1]) == len(blocks)
    rows = []
    coordinate_moments = []
    for start, stop in zip(blocks, blocks[1:] + [len(lines)], strict=True):
        block = lines[start:stop]
        point_pattern = r'^i: \d+ X: (\S+) Y: (\S+)' + (r' Z: (\S+)' if spatial else '')
        points = []
        for line in block:
            match = re.match(point_pattern, line)
            if match:
                points.append(tuple(decode(token) for token in match.groups()))
        assert len(points) == n, (file, start, len(points))
        found = [(start + i + 1, re.match(r'U = (\S+), I = (\S+),', line))
                 for i, line in enumerate(block) if line.startswith('U = ')]
        assert len(found) == 1 and found[0][1], (file, start)
        line_number, match = found[0]
        u, i_mass = match.groups()
        moment, potential = coordinate_values(points)
        overlap(moment, potential, decode(u), decode(i_mass))
        coordinate_moments.append(overlap(moment, potential))
        collinear = any(line.startswith('collinear solution') for line in block)
        planar = not spatial or any(line.startswith('planar solution') for line in block)
        dimension = 1 if collinear else 2 if planar else 3
        rows.append(dict(zip(FIELDS, (n, dimension, int(block[0].split()[1]),
                                      line_number, u, i_mass), strict=True)))
    ranked_from_points = sorted(zip(coordinate_moments, rows, strict=True), key=lambda pair: pair[0])
    assert all(first[0][1] < second[0][0] for first, second in
               zip(ranked_from_points, ranked_from_points[1:]))
    assert [row['position'] for _, row in ranked_from_points] == [
        row['position'] for row in sorted(rows, key=lambda row: decode(row['I_mass']))]
    return rows


def compare_planar_reports(spatial_rows, planar_rows):
    def by_moment(row):
        return decode(row['I_mass'])

    lower_dimensional = [row for row in spatial_rows if row['dimension'] <= 2]
    for spatial, planar in zip(sorted(lower_dimensional, key=by_moment),
                               sorted(planar_rows, key=by_moment), strict=True):
        assert spatial['dimension'] == planar['dimension']
        overlap(by_moment(spatial), by_moment(planar),
                decode(spatial['U_grav']), decode(planar['U_grav']))


def energy_box(row):
    n = row['n']
    lower, upper = overlap(decode(row['U_grav']), decode(row['I_mass']))
    assert lower > 0
    scale_low, scale_high = root_bound(Fraction(n**5), 3)
    return Fraction(3, 2) * scale_low * lower, Fraction(3, 2) * scale_high * upper


def format_interval(box, places=12):
    scale = 10**places
    lower = floor(box[0] * scale)
    upper = ceil(box[1] * scale)
    assert lower >= 0
    return tuple(f'{x // scale}.{x % scale:0{places}d}' for x in (lower, upper))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True,
                        help='Directory containing the four original text reports')
    parser.add_argument('--output', type=Path, help='Write the ranked energy intervals as CSV')
    args = parser.parse_args()
    rows = []
    for n in COUNTS:
        spatial = report_rows(args.reports / f'cc-{n}b-3D.txt', n, spatial=True)
        planar = report_rows(args.reports / f'rep{n}-2D.txt', n, spatial=False)
        compare_planar_reports(spatial, planar)
        rows.extend(spatial)
    print('Author text, coordinate enclosures, and planar cross-match verified.')

    output = []
    for n, counts in COUNTS.items():
        ranked = sorted((energy_box(row), row['dimension'], row['position'])
                        for row in rows if row['n'] == n)
        assert [sum(d == dim for _, d, _ in ranked) for dim in (1, 2, 3)] == counts
        assert len({position for _, _, position in ranked}) == sum(counts) == len(ranked)
        assert all(first[0][1] < second[0][0] for first, second in zip(ranked, ranked[1:]))
        first, second = ranked[:2]
        assert (first[2], second[2]) == ({5: (25, 26), 6: (44, 59)}[n])
        if n == 6:
            sqrt2 = root_bound(Fraction(2), 2)
            exact_oct = (9 * root_bound((sqrt2[0] + Fraction(1, 4))**2, 3)[0],
                         9 * root_bound((sqrt2[1] + Fraction(1, 4))**2, 3)[1])
            assert first[0][0] <= exact_oct[0] <= exact_oct[1] <= first[0][1]
        gap = second[0][0] - first[0][1], second[0][1] - first[0][0]
        print(f'N={n}, dimensions 1/2/3: {counts}, all adjacent energy intervals separated')
        print(f'  lowest positions {first[2]} and {second[2]}, delta U {format_interval(gap)}')
        for rank, (box, dimension, position) in enumerate(ranked, 1):
            output.append((n, rank, dimension, position, *format_interval(box)))
    if args.output:
        with args.output.open('w', encoding='ascii', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('n', 'energy_rank', 'dimension', 'position', 'U_lower', 'U_upper'))
            writer.writerows(output)


if __name__ == '__main__':
    main()
