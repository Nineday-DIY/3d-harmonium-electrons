"""Fourier calculation for the reflection-even, period-pi/2 low band."""

import math

import numpy as np
from scipy.linalg import eigh


def cosine_operator(size, harmonic):
    operator = np.zeros((size, size))
    operator[0, harmonic] = operator[harmonic, 0] = 1 / math.sqrt(2)
    for n in range(1, size):
        for m in range(1, size):
            operator[n, m] = ((abs(n - m) == harmonic) + (n + m == harmonic)) / 2
    return operator


def predict(inertia, amplitude, octic, size=24):
    cos4 = cosine_operator(size, 1)
    cos8 = cosine_operator(size, 2)
    kinetic = np.diag((4 * np.arange(size)) ** 2 / (2 * inertia))
    energies, states = eigh(kinetic + amplitude * cos4 + octic * cos8)
    ground = states[:, 0]
    moments = states.T @ (cos4 @ ground)
    line_index = next(i for i in range(1, size) if abs(moments[i]) > 1e-10)
    return {
        "Q4": float(-moments[0]),
        "Q8": float(ground @ cos8 @ ground),
        "first_line_index_in_even_sector": line_index,
        "even_first_gap": float(energies[1] - energies[0]),
        "gap": float(energies[line_index] - energies[0]),
        "matrix_element_abs": float(abs(moments[line_index])),
        "weight": float(moments[line_index] ** 2),
    }


def prediction_table(classical_coefficients, c4, cases):
    k0, slope, b4, b8, inertia = (
        classical_coefficients[key] for key in ("k0", "a_prime", "b4", "b8", "I")
    )
    result = []
    for h, v in cases:
        for name, amplitude in (("minus", -8 / inertia), ("center", 0.0),
                                ("plus", 8 / inertia)):
            k = k0 + h * (amplitude - c4 * v - b4 * v**2) / (slope * v)
            prediction = predict(inertia, amplitude, b8 * v**2)
            little_basis = predict(inertia, amplitude, b8 * v**2, 12)
            assert prediction["first_line_index_in_even_sector"] == (
                little_basis["first_line_index_in_even_sector"]
            )
            assert max(abs(value - little_basis[key]) for key, value in prediction.items()) < 1e-10
            result.append({
                "h": h, "v": v, "eta": math.sqrt(v * h), "name": name,
                "k": k, "A": amplitude, "B": b8 * v**2, **prediction,
            })
    return result
