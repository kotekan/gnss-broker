#!/usr/bin/env python3
"""abs_gw.py ABS_FILE CPLX_SOLVE.npz|- OUT.png DAY: the array's phase against the standalone receiver, GuoWang 1202 MHz, X and Y.
X: the day file's hp group (product "abs", dtv): per (satellite, nside-256 NESTED pixel) n1, zsum = samples and SUM zeta, the
X array sum's phase against the standalone's; nd, dsum = those with a value in the multi-night map and SUM zeta x conj(it).
Y: X plus the pattern the Y inputs share against the same X sum (cplx_solve.py); its zero is free.
Shown at nside 64 (0.9 deg), all satellites added, for pixels with NMIN samples."""
import os, sys, numpy as np
from common import *

NMIN, NS, ZOOM = 5, 64, 15.0
path, src, out, day = sys.argv[1:5]
pace = Pace()
with pace.open(path) as f:
    pace.add(os.path.getsize(path))
    h = f["gw_1202/hp"]
    pix = h["pix"][:]
    n1, z1, nd, dsum, n0 = (h[k][:] for k in ("n1", "zsum", "nd", "dsum", "n0"))
    lam = float(f["gw_1202"].attrs["lam"])
    nsat = len(np.unique(h["catnum"][:][n1 > 0]))
NP = 12 * NS * NS
P = pix >> 4
csum = lambda i, v: np.bincount(i, v.real, NP) + 1j * np.bincount(i, v.imag, NP)
Z, N = csum(P, z1), np.bincount(P, n1, NP)
D, ND = csum(P, dsum), np.bincount(P, nd, NP)
u, w = np.flatnonzero(N >= NMIN), np.flatnonzero(ND >= NMIN)
mm = np.angle(D[w]) / (2 * np.pi) * lam * 1e3
rms = 1.4826 * np.median(np.abs(mm - np.median(mm)))
lim = max(15.0, 5 * round(3 * rms / 5))
near = angle(np.unique(pix[n1 > 0])).min()
rows = [("X", u, np.degrees(np.angle(Z[u])), w, mm)]
if src != "-":
    c = np.load(src)
    k = np.abs(c["comy"]) > 0
    # per 0.23-deg pixel first: the Y pattern turns within a 0.9-deg pixel
    q, i = np.unique(pix[n1 > 0], return_inverse=True)
    zq = np.bincount(i, z1[n1 > 0].real) + 1j * np.bincount(i, z1[n1 > 0].imag)
    pc, y = c["pix"][k], c["comy"][k] * np.conj(c["comx"][k])
    j = np.searchsorted(pc, q)
    ok = (j < len(pc)) & (pc[np.minimum(j, len(pc) - 1)] == q)
    q, zq, y = q[ok], zq[ok], y[j[ok]]
    ZY = csum(q >> 4, zq * y)
    YX = csum(pc >> 4, c["comy"][k] * np.conj(c["comx"][k]))
    g = np.angle(YX[u[angle(u, NS) < 3]].sum()) if (angle(u, NS) < 3).any() else 0.0
    v = u[np.abs(ZY[u]) > 0]
    t = np.flatnonzero(np.abs(YX) > 0)
    rows.append(
        (
            "Y",
            v,
            np.degrees(np.angle(ZY[v] * np.exp(-1j * g))),
            t,
            np.degrees(np.angle(YX[t] * np.exp(-1j * g))),
        )
    )
fig = plt.figure(figsize=(11.5, 1.1 + 3.75 * len(rows)))
gs = fig.add_gridspec(
    len(rows),
    3,
    hspace=0.14,
    wspace=0.12,
    top=1 - 1.2 / (1.1 + 3.75 * len(rows)),
    bottom=0.095,
    left=0.05,
    right=0.97,
)
bars = {}
for r, (p, a_, va, b_, vb) in enumerate(rows):
    ax = fig.add_subplot(gs[r, 0])
    kw = dict(nside=NS, down=NS, cmap="twilight", vmin=-180, vmax=180)
    bars[0] = (
        sky(ax, a_, va, **kw),
        ax,
        "phase, array minus standalone, deg",
        [-180, -90, 0, 90, 180],
    )
    ax.set_title("%s, phase" % p, loc="left")
    ax = fig.add_subplot(gs[r, 1])
    ax.set_facecolor("#eef0f2")
    sky(ax, a_, va, zoom=ZOOM, labels=False, **kw)
    ax.set_title("%s, 15° around the pointing" % p, loc="left")
    bars[1] = (bars[0][0], ax, "the same", [-180, -90, 0, 90, 180])
    if near > 7.5:  # an older solve left the core out: say so where the reader looks
        ax.text(
            0,
            0,
            "within 8°: left out\nby the solve",
            ha="center",
            va="center",
            fontsize=8,
            color=MUTED,
        )
    ax = fig.add_subplot(gs[r, 2])
    if p == "X":
        m = sky(ax, b_, vb, nside=NS, down=NS, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title("X, minus the multi-night map", loc="left")
        bars[2] = (m, ax, "mm of path (upper map)", None)
    else:
        sky(ax, b_, vb, **kw)
        ax.set_title("Y minus X (colours as at left)", loc="left")
        bars[2] = (bars[2][0], ax, bars[2][2], None)
for m, ax, lab, ticks in bars.values():
    b = ax.get_position()
    cb = fig.colorbar(
        m,
        cax=fig.add_axes([b.x0 + 0.03, 0.05, b.width - 0.06, 0.012]),
        orientation="horizontal",
        ticks=ticks,
    )
    cb.outline.set_visible(False)
    cb.set_label(lab, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
lev = N.sum() / max(1, N.sum() + n0.sum())
H = fig.get_size_inches()[1]
fig.suptitle(
    "GuoWang, 1202.025 MHz: the array's phase against the standalone receiver, %s"
    % day,
    x=0.05,
    y=1 - 0.22 / H,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.05,
    1 - 0.5 / H,
    "%d satellites, %s one-second samples (%.1f %% levelled), %s pixels of 0.9° with %d or more. The phase holds the standalone antenna's own pattern.\n"
    "Y = X plus what the Y inputs share against the same X sum; Y's zero is free and set to X's at the pointing. Cross = pointing; grey = fewer samples."
    % (nsat, format(int(N.sum()), ","), 100 * lev, format(len(u), ","), NMIN),
    color=MUTED,
    fontsize=8,
    va="top",
    linespacing=1.4,
)
fig.savefig(out)
txt = (
    "%d satellites, %s one-second samples, %.1f %% of them levelled; %s pixels; robust scatter of X about the multi-night map %.1f mm; closest sample to the pointing %.1f°."
    % (nsat, format(int(N.sum()), ","), 100 * lev, format(len(u), ","), rms, near)
)
fact(out, txt)
print(out, txt)
