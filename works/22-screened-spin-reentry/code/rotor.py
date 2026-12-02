"""Paired Rayleigh comparison for the same hard-sphere scalar envelope."""

import argparse
import json
from pathlib import Path

import numpy as np

from solve import PairFactor, gram_sample


def estimate(d, power, seed, proposal):
    factor = PairFactor("hard", d)
    x, r, reciprocal, acceptance = gram_sample(power, seed, factor, proposal)
    # Use a fixed profile in all runs. Its angular lift is the polar rotation
    # multiplied by the same odd scalar. Only gradients of the rotation survive.
    logj, _, _ = factor.evaluate(r)
    scale = (1+d)**(1/3)
    t = (r-d)*scale
    log_scalar = 2*logj.sum(axis=1) - 0.9*(t*t).sum(axis=1)
    determinant = np.linalg.det(x)
    probability = np.exp(log_scalar)*determinant**2*reciprocal
    singular = np.linalg.svd(x, compute_uv=False)
    pairs = np.column_stack([singular[:, i]+singular[:, j] for i, j in ((0,1),(0,2),(1,2))])
    pointwise = 2/3*np.sum(pairs**-2, axis=1)
    gap = np.dot(probability, pointwise)/probability.sum()
    return dict(seed=seed, proposal=proposal, gap=float(gap), scaled=float(d*d*gap),
                acceptance=acceptance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--power", type=int, default=17)
    args = parser.parse_args()
    result = []
    for d in (1.,2.,4.,8.,16.,32.):
        estimates = [estimate(d, args.power, seed, proposal)
                     for proposal in ("edges", "angles") for seed in (1873,9109)]
        result.append(dict(d=d, power=args.power, estimates=estimates))
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
