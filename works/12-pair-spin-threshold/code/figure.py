"""Plot the parameter-free four-electron limits (no finite-h points)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.legendre import leggauss


def main():
    u = np.linspace(0.01, 10, 501)
    mu, weights = leggauss(120)
    kernel = np.i0(np.sqrt(2*u[:, None]*(1+mu)))
    even = weights*(kernel+kernel[:, ::-1])**2
    odd = weights*(kernel-kernel[:, ::-1])**2
    odds = odd.sum(axis=1)/even.sum(axis=1)
    p2 = (3*mu**2-1)/2
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), constrained_layout=True)
    ax, bx = axes
    ax.plot(u, odds/(1+odds), label=r"$^1D^+$", color="#145e83")
    ax.plot(u, 2*odds/(1+2*odds), label=r"$^3P^+$", color="#ab462d")
    bx.plot(u, even@p2/even.sum(axis=1), label="Singlet pair", color="#145e83")
    bx.plot(u, odd@p2/odd.sum(axis=1), label=r"$^5S^-$", color="#5d487d")
    bx.axhline(0.4, ls=":", lw=1, color="#777777")
    ax.set_ylabel(r"$P_{\rm t}(u)$")
    bx.set_ylabel(r"$\langle P_2(\mu)\rangle$")
    for a in axes:
        a.set(xlabel=r"$r_{12}/a_B^*$", xlim=(0, 10), ylim=(0, None))
        a.spines[["top", "right"]].set_visible(False)
        a.legend(frameon=False)
    fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "limits.png", dpi=180)


if __name__ == "__main__":
    main()
