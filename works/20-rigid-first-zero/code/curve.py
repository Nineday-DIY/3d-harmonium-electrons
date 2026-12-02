"""Plot the first positive root on either side of the rigid threshold."""
import csv
from argparse import ArgumentParser
from pathlib import Path

from geometry import high_precision_station, shell_data, shell_distances
from certify import weights, sinc_jet, moment
from mpmath import mp


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure", help="write the branch plot to this PNG or SVG")
    args = parser.parse_args()
    p = mp.mpf("0.707")
    c = weights(p, mp)
    tau = (4*mp.sqrt(2)+6-4*mp.sqrt(2)/p)/8
    _, sc = mp.findroot(lambda x,s: tuple(shell_data(x, tau*x, s, mp)[0]), (1.15,.33))

    def root(s, short):
        ds = shell_distances(*high_precision_station(s))
        if short:
            seed = mp.sqrt(20 * moment(ds,c,2) / moment(ds,c,4))
        else:
            seed = 3 / (ds[3]/2)
        return mp.findroot(lambda q: sinc_jet(q, ds, c, ctx=mp), (seed*mp.mpf(".995"),seed))

    path = Path(__file__).resolve().parents[1]/"data"/"first-roots.csv"
    with path.open(encoding="utf8",newline="") as stream:
        for r in csv.DictReader(stream):
            s = sc if r["s"] == "s_c" else mp.mpf(r["s"])
            q = root(s, r["branch"]=="short")
            assert mp.mpf(r["Q_lower"]) < q < mp.mpf(r["Q_upper"])
            print(r["s"], r["branch"], mp.nstr(q,14))
    if not args.figure:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x1 = [sc*(1-(1-mp.mpf(i)/55)**2) for i in range(55)]
    x2 = [sc+(.5-sc)*i/25 for i in range(26)]
    y1 = [root(s,True) for s in x1] + [0]
    y2 = [root(s,False) for s in x2]
    fig, ax = plt.subplots(2,1,figsize=(6.4,4.3),sharex=True,
                           gridspec_kw={"height_ratios":[1,1.2]},layout="constrained")
    for a in ax:
        a.axvline(float(sc), color="#8496a3", ls=":", lw=1)
        a.grid(axis="y",color="#dfe4e7",lw=.6)
        a.spines[["top","right"]].set_visible(False)
        a.set_ylabel(r"$Q_{\rm first}$")
        a.set_xlim(-.013,.516)
    ax[0].plot(x2,y2,color="#aa4b27", lw=2.3,label="Long root")
    ax[0].scatter([float(sc)], [float(y2[0])],s=40,color="#aa4b27",zorder=4)
    ax[0].set_ylim(2.84,3.01)
    ax[1].plot(x1+[sc],y1,color="#176d70",lw=2.3,label="Short root")
    ax[1].scatter([float(sc)],[0],s=40,facecolor="white",edgecolor="#176d70",zorder=4)
    ax[1].set_ylim(-.009,.141)
    ax[1].set_xlabel("Screening parameter  $s=d/L_s$")
    for a in ax: a.legend(loc="upper right",frameon=False)
    fig.suptitle(r"First positive root at fixed $p=0.707$",x=.51)
    fig.savefig(args.figure,dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
