"""Predictions for an isolated pair with two opposite incidence directions."""
from pathlib import Path
import csv

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import i0


def predictions(u, order=120):
    mu, weights = leggauss(order)
    plus = i0(np.sqrt(2*u*(1+mu)))
    minus = plus[::-1]
    even = weights*((plus+minus)/2)**2
    odd = weights*((plus-minus)/2)**2
    ratio = odd.sum()/even.sum()
    p2 = (3*mu**2-1)/2
    return (ratio, ratio/(1+ratio), 2*ratio/(1+2*ratio),
            even@p2/even.sum(), odd@p2/odd.sum())


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "data" / "prediction.tsv"
    with output.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["u", "normalized_odds", "Pt_D", "Pt_P", "M2_even", "M2_quintet"])
        for u in (2, 4, 8):
            writer.writerow([u, *predictions(u)])
