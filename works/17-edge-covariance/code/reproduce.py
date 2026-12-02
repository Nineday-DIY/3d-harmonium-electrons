"""Bond fluctuations in a localized vibrational vacuum. Prints the small result table."""
from itertools import combinations
import numpy as np
from scipy.linalg import block_diag, null_space
from scipy.optimize import brentq


def shape_covariance(sites):
    count = len(sites)
    eye = np.eye(3)
    curvature = np.eye(3 * count)
    force = sites.copy()
    for i, j in combinations(range(count), 2):
        delta = sites[i] - sites[j]
        length = np.linalg.norm(delta)
        direction = delta / length
        stiff = (3 * np.outer(direction, direction) - eye) / length**3
        force[i] -= delta / length**3
        force[j] += delta / length**3
        for a, sign_a in [(i, 1), (j, -1)]:
            for b, sign_b in [(i, 1), (j, -1)]:
                curvature[3*a:3*a+3, 3*b:3*b+3] += sign_a * sign_b * stiff
    rigid = [np.tile(axis, (count, 1)).ravel() for axis in eye]
    rigid.extend(np.cross(axis, sites).ravel() for axis in eye)
    shape = null_space(np.array(rigid))
    squared, modes = np.linalg.eigh(shape.T @ curvature @ shape)
    assert max(abs(force.ravel())) < 1e-12 and min(squared) > 0
    modes = shape @ modes
    return (modes * (.5 / np.sqrt(squared))) @ modes.T


def bond(sites, i, j):
    delta = sites[i] - sites[j]
    gradient = np.zeros_like(sites)
    gradient[i] = delta / np.linalg.norm(delta)
    gradient[j] = -gradient[i]
    return gradient.ravel()


def evaluate(name, sites, opposite_pairs):
    covariance = shape_covariance(sites)
    radial = np.zeros_like(sites)
    radial[0] = sites[0] / np.linalg.norm(sites[0])
    radial = radial.ravel()
    radial_width = radial @ covariance @ radial
    # For identical spherical packets removing the center of mass contributes (1-1/N).
    packet_variance = radial_width / (1 - 1/len(sites))
    values = [bond(sites, *first) @ covariance @ bond(sites, *second)
              for first, second in opposite_pairs]
    assert np.ptp(values) < 1e-12
    a, b = opposite_pairs[0]
    va = bond(sites, *a) @ covariance @ bond(sites, *a)
    vb = bond(sites, *b) @ covariance @ bond(sites, *b)
    print(f"{name}: cov/h={np.mean(values):.12f}, var/h={va:.12f}, "
          f"corr={values[0]/np.sqrt(va*vb):.12f}, radial_var/h={radial_width:.12f}, "
          f"packet_var/h={packet_variance:.12f}")
    # Amplitude projection onto the CM oscillator ground state, then L=0.
    # Bond gradients kill all rigid-rotation tangents. Radial widths are intrinsic.
    cm = np.tile(np.eye(3), (len(sites),1))/np.sqrt(len(sites))
    radial -= cm @ (cm.T @ radial)
    for aspect in (0.5, 1, 2):
        blocks = []
        for site in sites:
            unit = site / np.linalg.norm(site)
            blocks.append(np.eye(3)+(aspect-1)*np.outer(unit, unit))
        shape_matrix = block_diag(*blocks)
        def projected(scale):
            raw = scale*shape_matrix
            joint = raw @ cm
            return raw - joint @ np.linalg.solve(.5*np.eye(3)+cm.T @ joint, joint.T)
        width = brentq(lambda v: radial @ projected(v) @ radial-radial_width, 1e-6, 100)
        control = bond(sites, *a) @ projected(width) @ bond(sites, *b)
        print(f"  local radial/tangential variance ratio {aspect:g}, cov/h={control:.12f}")
    return values[0]


if __name__ == "__main__":
    tetra = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], dtype=float)
    tetra *= 4**(1/3) / np.sqrt(8)
    value = evaluate("tetra opposite edges", tetra,
                     [((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2))])
    exact = (2/3 - 1/np.sqrt(2)) / np.sqrt(3)
    assert abs(value - exact) < 1e-12
    octa = np.vstack([np.eye(3), -np.eye(3)]) * (np.sqrt(2) + .25)**(1/3)
    diameters = [(i, i+3) for i in range(3)]
    value = evaluate("octa distinct diameters", octa, list(combinations(diameters, 2)))
    omega_e = np.sqrt(3-9/(2*np.sqrt(2)*(np.sqrt(2)+.25)))
    assert abs(value - (1/np.sqrt(3)-1/omega_e)/3) < 1e-12
