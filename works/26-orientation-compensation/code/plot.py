"""Orientational barrier, moments, gap and held-out angular densities."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "model"))
from coefficients import classical
from rotor import cosine_operator

p = classical(1)
k0, inertia, b8 = (float(p[name]) for name in ("k0", "I", "b8"))
free_gap = 8 / inertia
blue, orange, green = "#1f5687", "#ad522b", "#168072"

def energy(angle, k, eta):
    d = 2 - k
    sx, sy = 2 * eta * np.sin(2 * angle), 2 * eta * np.cos(2 * angle)
    return 3 / 2**(5/3) * (np.cbrt(d + sx) + np.cbrt(d - sx)
                            + 2 * np.cbrt(k + sy) + 2 * np.cbrt(k - sy))

def rotor(v, field, theta=None):
    c4, c8 = cosine_operator(20, 1), cosine_operator(20, 2)
    levels, states = eigh(np.diag((4*np.arange(20))**2/(2*inertia)) +
                          field*free_gap*c4 + b8*v**2*c8)
    phi = states[:, 0]
    if theta is not None:
        return 2/np.pi*(phi[0] + np.sqrt(2)*phi[1:] @
                         np.cos(4*np.arange(1,20)[:,None]*theta))**2
    return -phi @ c4 @ phi, phi @ c8 @ phi, levels[1]-levels[0]

def main():
    fig, ax = plt.subplots(2, 2, figsize=(8.0, 5.6), layout="constrained")
    theta = np.linspace(0, np.pi/2, 241)
    for eta, color in [(1/32, orange), (1/64, green)]:
        root = brentq(lambda k: energy(0,k,eta)-energy(np.pi/4,k,eta),1.16,1.24)
        ax[0,0].plot(np.rad2deg(theta), (energy(theta,root,eta)-energy(0,root,eta))/eta**4,
                     c=color, label=rf"$|\eta|=1/{round(1/eta)}$")
    ax[0,0].plot(np.rad2deg(theta), b8*(np.cos(8*theta)-1), "--", color="black",
                 label="weak ellipticity")
    ax[0,0].set(title="(a) Classical coexistence", ylabel=r"$(U-U_{\min})/\eta^4$",
                xlabel=r"Material angle $\theta$ (deg)", xlim=(0,90), xticks=(0,22.5,45,67.5,90))
    ax[0,0].legend(fontsize=8)
    field = np.linspace(-1.3, 1.3, 101)
    for v, color in [(1, blue), (.5, orange)]:
        predictions = np.array([rotor(v, value) for value in field])
        ax[0,1].plot(field, predictions[:,0], c=color,label=f"rotor v={v:g}")
        ax[1,0].plot(field, predictions[:,2], c=color,label=f"rotor v={v:g}")
    for inv_h, color, marker in [(256,blue,"x"), (1024,blue,"+"), (4096,orange,"o")]:
        rows=json.loads((BASE.parent/"data"/f"displacements_{inv_h}.json").read_text(encoding="utf8"))
        for column, axis in [("q4", ax[0,1]), ("real_gap_h2", ax[1,0])]:
            vals = [r[column] if column=="q4" else r[column][0] for r in rows]
            axis.plot([-1,0,1], vals, ls="none",marker=marker,ms=6,c=color,
                      mfc="none",label=rf"Ritz $h=1/{inv_h}$")
    ax[0,1].set(title="(b) Orientation of the projected vertices",ylabel=r"$Q_4$",xlabel=r"Fourfold coefficient $B/(8/I_*)$")
    ax[1,0].set(title="(c) First real fourth-moment line",ylabel=r"Energy gap $\Delta e/h^2$",xlabel=r"Fourfold coefficient $B/(8/I_*)$")
    ax[0,1].legend(fontsize=7, ncol=2)
    for row, field_value, color in zip(rows, (-1,0,1), (blue,green,orange)):
        ax[1,1].plot(np.rad2deg(theta), rotor(.5,field_value,theta), c=color,
                     label=rf"$B/(8/I_*)={field_value}$")
        ax[1,1].plot(np.rad2deg(row["theta"])[::3],row["folded_density"][::3],"o",
                     c=color,ms=3,mfc="none")
    ax[1,1].set(title="(d) Held-out angular distributions",ylabel="Density (rad$^{-1}$)",
                xlabel="Folded azimuth minus 45 deg", xlim=(0,90),xticks=(0,22.5,45,67.5,90))
    ax[1,1].legend(fontsize=7,ncol=2)
    for axis in ax.flat:
        axis.spines[["top","right"]].set_visible(False)
    fig.savefig(BASE.parent/"figures"/"orientation.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()



