#!/usr/bin/env python3
"""power_health.py OUT.png DAY SOLVE.npz [SOLVE.npz ...]: how far single satellites are from their band's map, against the
distance from the pointing (band_solve.py's dev_*: each satellite against the map made WITHOUT it, dB, in 0.9-deg pixels,
one level per satellite taken out). One panel per file, X above and Y below; the right half of each panel's axis is
the whole sky, the left the 15 deg around the pointing. The line is the rms over satellites and pixels in a ring."""
import sys, numpy as np
from common import *

COL = {
    "gps_l5": "#1f6fb4",
    "gps_l1ca": "#1f6fb4",
    "gps_l1c": "#7fb2dc",
    "gal_e5a": "#c8552b",
    "gal_e6": "#c8552b",
    "gal_e1c": "#c8552b",
    "bds_b2a": "#2a8f5c",
    "bds_b3i": "#2a8f5c",
    "bds_b1c": "#2a8f5c",
    "cs_1176": "#b0427f",
    "gw_1202": "#a87a00",
}
NAME = {
    "gps_l5": "GPS L5",
    "gps_l1ca": "GPS L1 C/A",
    "gps_l1c": "GPS L1C",
    "gal_e5a": "Galileo E5a",
    "gal_e6": "Galileo E6",
    "gal_e1c": "Galileo E1C",
    "bds_b2a": "BeiDou B2a",
    "bds_b3i": "BeiDou B3I",
    "bds_b1c": "BeiDou B1C",
    "cs_1176": "CentiSpace",
    "gw_1202": "GuoWang",
}
BAND = {
    "p1176": "1176 MHz",
    "p1279": "1279 and 1269 MHz",
    "p1575": "1575 MHz",
    "p1202": "1202 MHz",
}
NEAR, FAR = np.array([0, 1.5, 3, 4.5, 6, 8, 10, 12, 15.0]), np.arange(15, 111, 5.0)
NMIN = 12


def ring(th, d, edges):
    """rms and number per ring; rms from the middle 90 % of a ring's values, scaled as for a normal distribution."""
    out = np.full(len(edges) - 1, np.nan)
    n = np.zeros(len(out), int)
    for i in range(len(out)):
        q = d[(th >= edges[i]) & (th < edges[i + 1]) & np.isfinite(d)]
        n[i] = len(q)
        if len(q) >= NMIN:
            q = np.sort(q)[int(0.05 * len(q)) : len(q) - int(0.05 * len(q))]
            out[i] = np.sqrt(np.mean(q**2)) / 0.789
    return out, n


def main():
    out, day = sys.argv[1:3]
    Z = [(p.split("/")[-1][:-4], np.load(p)) for p in sys.argv[3:]]
    fig = plt.figure(figsize=(11.5, 6.3))
    outer = fig.add_gridspec(
        2,
        len(Z),
        wspace=0.13,
        hspace=0.27,
        top=0.84,
        bottom=0.085,
        left=0.05,
        right=0.99,
    )
    ax = np.empty((2, 2 * len(Z)), object)
    for r in range(2):
        for j in range(len(Z)):
            g = outer[r, j].subgridspec(1, 2, width_ratios=[1, 1.35], wspace=0.07)
            for h in (0, 1):
                a = ax[r, 2 * j + h] = fig.add_subplot(g[h])
                a.set_ylim(0, 6)
                if h or j:
                    a.set_yticklabels([])
    worst, words = [], []
    for j, (b, z) in enumerate(Z):
        sig = z["units"][z["dev_unit"], 0]
        for r, p in enumerate("xy"):
            d, th = z["dev_" + p], z["dev_theta"]
            for h, e in enumerate((NEAR, FAR)):
                a = ax[r, 2 * j + h]
                for s, nm in enumerate(z["sigs"]):
                    m = sig == s
                    v, n = ring(th[m], d[m], e)
                    a.plot(
                        0.5 * (e[1:] + e[:-1]),
                        v,
                        color=COL[str(nm)],
                        lw=1.5,
                        marker="o",
                        ms=2.6,
                    )
                    if h and r == 0:
                        words.append(
                            (
                                NAME[str(nm)],
                                ring(th[m], d[m], np.array([15.0, 80.0]))[0][0],
                            )
                        )
                a.set_xlim(e[0], e[-1])
                a.set_xticks([0, 5, 10] if h == 0 else [20, 50, 80])
                a.grid(color=GRID, lw=0.5)
                a.set_axisbelow(True)
                if h:
                    a.spines["left"].set_visible(False)
                    a.tick_params(axis="y", length=0)
                if r:
                    a.set_xlabel(
                        "deg" if h == 0 else "deg from the pointing", fontsize=8
                    )
                if h == 0:
                    a.set_title(
                        "%s, %s" % (BAND.get(b, b), p.upper()), loc="left", fontsize=9.5
                    )
        for s, nm in enumerate(z["sigs"]):
            ax[0, 2 * j].plot([], [], color=COL[str(nm)], lw=1.8, label=NAME[str(nm)])
        ax[0, 2 * j].legend(
            frameon=False,
            fontsize=7.2,
            loc="upper left",
            handlelength=1.2,
            borderaxespad=0.1,
            labelspacing=0.25,
        )
        far = (z["dev_theta"] > 15) & (z["dev_theta"] < 80)
        for u in np.unique(z["dev_unit"]):
            q = np.r_[z["dev_x"], z["dev_y"]][
                np.r_[(z["dev_unit"] == u) & far, (z["dev_unit"] == u) & far]
            ]
            q = q[np.isfinite(q)]
            if len(q) >= 60:
                worst.append(
                    (
                        1.4826 * np.median(np.abs(q - np.median(q))),
                        NAME[str(z["sigs"][z["units"][u, 0]])],
                        int(z["units"][u, 2]),
                    )
                )
    for r in (0, 1):
        ax[r, 0].set_ylabel("rms of single satellites, dB")
    fig.suptitle(
        "Single satellites against their band's map, %s" % day,
        x=0.055,
        y=0.975,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.055,
        0.93,
        "Each satellite against the map made without it, one level per satellite taken out, by distance from the pointing. "
        "In each panel: left the 15° around the pointing, right the rest of the sky.",
        fontsize=8,
        color=MUTED,
        va="top",
    )
    worst.sort(reverse=True)
    words = "rms from 15° to 80°, X: " + ", ".join("%s %.1f dB" % w for w in words)
    fact(
        out,
        words
        + ". Satellites that scatter most (PRN): "
        + ", ".join("%s %d (%.1f dB)" % (n, p, v) for v, n, p in worst[:5])
        + ".",
    )
    fig.savefig(out)
    print(out, words, worst[:8])


if __name__ == "__main__":
    main()
