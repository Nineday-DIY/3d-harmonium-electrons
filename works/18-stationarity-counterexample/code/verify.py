"""Recompute energies, gradients and fingerprints of two 22-particle inputs."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

obj = json.loads((Path(__file__).resolve().parent.parent / 'data/witness.json').read_text(encoding='utf-8'))

def calculate(coords):
    x = np.array(coords)
    i, j = np.triu_indices(22, 1)
    d = x[i] - x[j]
    r = np.linalg.norm(d, axis=1)
    u = (x*x).sum()/2 + (1/r).sum()
    g = x.copy()
    np.add.at(g, i, -d/r[:, None]**3)
    np.add.at(g, j, d/r[:, None]**3)
    radii = np.linalg.norm(x, axis=1)
    shell = x[np.argsort(radii)[1:]]
    unit = shell / np.linalg.norm(shell, axis=1)[:, None]
    edges = [set() for _ in shell]
    for tri in ConvexHull(unit).simplices:
        for k in tri:
            edges[k].update(int(l) for l in tri if k != l)
    orders = {}
    for k, neighbors in enumerate(edges):
        t = unit[sorted(neighbors)]
        t -= (t @ unit[k])[:, None] * unit[k]
        e = t[0] / np.linalg.norm(t[0])
        f = np.cross(unit[k], e)
        theta = np.arctan2(t @ f, t @ e)
        m = len(neighbors)
        orders.setdefault(m, []).append(abs(np.mean(np.exp(1j*m*theta))))
    return u, np.linalg.norm(g), np.sort(radii), np.mean(np.sort(radii)[1:])*2**(-1/3), orders

def report(name, result):
    u, force, radii, radius, orders = result
    print(name, 'U =', format(u, '.15f'), 'force norm =', format(force, '.12g'))
    print('inner, next radii =', *radii[:2])
    print('shell radius =', format(radius, '.12g'), 'rounded', format(radius, '.4f'))
    for m, values in sorted(orders.items()):
        print(f'G_{m} = {np.mean(values):.12g}, N = {len(values)}, rounded {np.mean(values):.3f}')

low = calculate(obj['reference_low_well_coordinates_y'])
witness = calculate(obj['coordinates_y'])
report('low well:', low)
report('witness:', witness)
delta_u = witness[0] - low[0]
delta = delta_u*2**(1/3)/22
print('delta U =', format(delta_u, '.12g'))
print('energy per particle =', format(delta, '.12g'), 'rounded', format(delta, '.1e'))
assert abs(low[0] - obj['reference_low_well_energy_U']) < 1e-11
assert low[1] < 3e-12 and witness[1] > 3.6e-5
assert f'{delta:.1e}' == '2.5e-07' and f'{witness[3]:.4f}' == '1.6499'
assert [(m,len(v),f'{np.mean(v):.3f}') for m,v in sorted(witness[4].items())] == [(4,1,'1.000'),(5,10,'0.859'),(6,10,'0.866')]
