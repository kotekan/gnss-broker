#!/usr/bin/env python3
"""inputs.py OUT.png DAY LABEL=CPLX_SOLVE.npz [LABEL=...]: how much the inputs of the array differ from each other in phase
(cplx_solve.py): the circular scatter over the live inputs of one polarisation about the pattern they share, one constant
per input out. One row per band: X, Y (1.8-deg pixels: the median of the 0.23-deg ones), and both against the distance
from the pointing (median, and the middle two thirds of the pixels)."""
import sys, numpy as np
from common import *

out, day = sys.argv[1:3]
E = np.r_[0, 1, 2, 3, 4.5, 6, 8, 10, 12.5, 15, 20, 25, np.arange(30, 111, 5)]
CX, CY, VMAX = "#1f5fa8", "#c2571a", 60
rows = [a.split("=", 1) for a in sys.argv[3:]]
arr = Array(day)
H = 0.95 + 3.35 * len(rows)
fig = plt.figure(figsize=(11.5, H))
gs = fig.add_gridspec(
    len(rows),
    3,
    width_ratios=[1, 1, 1.25],
    hspace=0.2,
    wspace=0.1,
    top=1 - 0.95 / H,
    bottom=0.75 / H,
    left=0.05,
    right=0.975,
)
said = []


def spread(U, com, live):
    d = U[:, live] * np.conj(com)[:, None]
    n = (np.abs(d) > 0).sum(1)
    with np.errstate(all="ignore"):
        s = np.degrees(np.sqrt(-2 * np.log(np.clip(np.abs(d.sum(1)) / n, 1e-9, 1))))
    s[n < 20] = np.nan
    return s


for r, (lab, p) in enumerate(rows):
    z = np.load(p)
    a3 = fig.add_subplot(gs[r, 2])
    b = np.digitize(z["theta"], E) - 1
    med = []
    for c, (pol, col, com) in enumerate((("X", CX, z["comx"]), ("Y", CY, z["comy"]))):
        live = np.flatnonzero(z["alive"] & arr.there & (arr.pol == c))
        s = spread(z["U"], com, live)
        u, i = np.unique(z["pix"] >> 6, return_inverse=True)
        o = np.argsort(i, kind="stable")
        v = np.array(
            [np.nanmedian(q) for q in np.split(s[o], np.flatnonzero(np.diff(i[o])) + 1)]
        )
        ax = fig.add_subplot(gs[r, c])
        m = sky(ax, u, v, nside=32, down=32, vmin=0, vmax=VMAX)
        ax.set_title("%s, %s" % (lab, pol), loc="left")
        q = np.array(
            [
                (
                    np.nanpercentile(s[b == k], (17, 50, 83))
                    if np.isfinite(s[b == k]).sum() >= 12
                    else [np.nan] * 3
                )
                for k in range(len(E) - 1)
            ]
        )
        x = 0.5 * (E[1:] + E[:-1])
        a3.fill_between(x, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
        a3.plot(
            x,
            q[:, 1],
            color=col,
            lw=1.6,
            marker="o",
            ms=2.6,
            label="%s, %d inputs" % (pol, len(live)),
        )
        med.append(np.nanmedian(s))
    a3.set_xscale("symlog", linthresh=10, linscale=1.2)
    a3.set_xlim(0, 110)
    a3.set_xticks([0, 2, 5, 10, 20, 50, 100], ["0", "2", "5", "10", "20", "50", "100"])
    a3.set_ylim(0, 100)
    a3.grid(color=GRID, lw=0.5)
    a3.set_title("against the distance from the pointing", loc="left", fontsize=9)
    a3.set_ylabel("scatter over inputs, deg", fontsize=8)
    a3.legend(frameon=False, fontsize=7.5, loc="upper left")
    if r == len(rows) - 1:
        a3.set_xlabel("deg from the pointing", fontsize=8)
    said.append("%s %.0f° (X), %.0f° (Y), %d satellites" % (lab, *med, z["sats"]))
cb = fig.colorbar(
    m, cax=fig.add_axes([0.2, 0.36 / H, 0.27, 0.11 / H]), orientation="horizontal"
)
cb.outline.set_visible(False)
cb.set_label("scatter of the phase over the inputs, deg", fontsize=8)
cb.ax.tick_params(labelsize=7.5)
fig.suptitle(
    "How much the inputs differ from the array, %s" % day,
    x=0.05,
    y=1 - 0.2 / H,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.05,
    1 - 0.48 / H,
    "Phase of every input against the pattern shared by its polarisation, one constant per input taken out; the codes of a band are added. Pixels of 1.8°. Cross = pointing.",
    fontsize=8,
    color=MUTED,
    va="top",
)
fig.savefig(out)
fact(out, "Median over the sky: " + "; ".join(said) + ".")
print(out, said)
