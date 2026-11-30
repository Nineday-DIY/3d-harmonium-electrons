"""Plot the fixed-shell crossover from the theory and the radial certificates."""
import json
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
BLUE, ORANGE = "#195482", "#b6532a"


def limits(pair):
    return np.array([float(Fraction(x)) for x in pair])


def displacement(a, model):
    p = a**2 / (1 + a**2)
    form = p**2 if model == "E" else p**2 * (4*p-1)/3
    return -np.log1p(-form)


def draw():
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.1), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, lw=.8, c="0.5")
        ax.set_xlabel(r"screening scale $\kappa/q_C$")
    for ax, (left, right) in zip(axes, ((.24, 1.04), (.27, .61))):
        a = np.linspace(left, right, 501)
        for name, color in (("H", BLUE), ("E", ORANGE)):
            if ax is axes[1] and name == "E":
                continue
            ax.plot(a, displacement(a, name), c=color, lw=1.8, label=f"{name}  weak limit")
        for shell, marker in ((1, "o"), (2, "s")):
            data = json.loads((DATA / f"finite_j{shell}_144.json").read_text())
            for row in data["results"]:
                x = np.sqrt(limits(row["a_squared"])).mean()
                if not left <= x <= right:
                    continue
                for name, color in (("H", BLUE), ("E", ORANGE)):
                    if ax is axes[1] and name == "E":
                        continue
                    lo, hi = limits(row["shift"][name])
                    ax.errorbar(x, (lo+hi)/2, yerr=(hi-lo)/2, fmt=marker,
                                mfc="white", mec=color, ecolor=color, ms=5)
        ax.set_xlim(left, right)
        ax.set_ylabel(r"first-zero shift $z_v-z_C$")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].set_ylim(-.0036, .00375)
    axes[1].axvline(1/np.sqrt(3), c="0.45", ls=":", lw=1)
    for shell, marker in ((1, "o"), (2, "s")):
        fp = DATA / f"finite_threshold_j{shell}_144.json"
        data = json.loads(fp.read_text())
        t = limits(data["bare_root"]).mean()
        lo, hi = limits(data["kappa_endpoints"])/np.sqrt(2*t)
        axes[1].errorbar((lo+hi)/2, 0, xerr=(hi-lo)/2, fmt=marker, ms=4,
                         color=BLUE, capsize=3, mfc="white")
    axes[1].set_title(r"H near its sign change", fontsize=10)
    axes[0].set_title(r"$N=8$ (circles), $N=20$ (squares), $\lambda=10^{-12}$", fontsize=10)
    fig.savefig(HERE / "crossover.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw()

