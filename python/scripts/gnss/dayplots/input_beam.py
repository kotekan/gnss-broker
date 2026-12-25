#!/usr/bin/env python3
"""input_beam.py BAND_SOLVE.npz OUT.png DAY [LABEL]: where every input's main beam points and how wide it is, from the day's
signal over quiet noise around the pointing (band_solve.py): ln S = a paraboloid in the two angles, least squares over the
pixels within 2.6 deg of the pointing. The centre is against the median input of the same polarisation, so a shift of the whole array or
a slope that all satellites share does not show; an input off the others by itself does."""
import sys, numpy as np
from common import *

src, out, day = sys.argv[1:4]
lab = sys.argv[4] if len(sys.argv) > 4 else "GuoWang, 1202 MHz"
R, NMIN = 2.6, 60
z = np.load(src)
arr = Array(day)
listed = flagged(day) or {}
live = z["alive"] & arr.there
k = z["theta"] < R
S = z["S"][k].astype(float)
t, p = hp.pix2ang(256, z["pix"][k], nest=True)
v = np.stack([np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), np.cos(t)], 1)
_, ex, ey = axes()
x, y = np.degrees(v @ ex), np.degrees(v @ ey)
C = np.full((128, 4), np.nan)  # centre east, up; FWHM east, up
for i in np.flatnonzero(live):
    q = np.isfinite(S[:, i]) & (S[:, i] > 0)
    if q.sum() < NMIN:
        continue
    A = np.stack([np.ones(q.sum()), x[q], y[q], x[q] ** 2, y[q] ** 2, x[q] * y[q]], 1)
    s = np.log(S[q, i])
    w = np.ones(len(s))
    for _ in range(4):  # satellites that dip or were off for a second must not pull
        c = np.linalg.lstsq(A * w[:, None], s * w, rcond=None)[0]
        r = s - A @ c
        w = np.sqrt(1 / (1 + (r / (2 * 1.4826 * np.median(np.abs(r)))) ** 2))
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if c[3] < 0 and c[4] < 0 and np.linalg.det(H) > 0:
        C[i] = *(-np.linalg.solve(H, c[1:3])), *(2 * np.sqrt(np.log(2) / -c[3:5]))
if not np.isfinite(C).any():
    raise SystemExit("too few pixels within %.1f deg of the pointing" % R)
fig, ax = plt.subplots(
    1,
    3,
    figsize=(11.5, 4.7),
    gridspec_kw=dict(top=0.79, bottom=0.12, left=0.06, right=0.98, wspace=0.24),
)
CA, CG = "#1f5fa8", "#c2571a"
off, words = np.full(128, np.nan), []
for c, pol in enumerate("XY"):
    m = arr.pol == c
    m0 = np.nanmedian(C[m, :2], 0)
    d = C[:, :2] - m0
    off[m] = np.hypot(*d[m].T)
    a = ax[c]
    for g, col, name in ((False, CA, "rows A–F"), (True, CG, "rows G–H")):
        j = m & (arr.north == g)
        a.plot(
            d[j, 0],
            d[j, 1],
            ls="",
            marker="o",
            ms=4.5,
            mew=0.6,
            mec="white",
            color=col,
            label=name,
        )
    for i in sorted(np.flatnonzero(m & (off > 0)), key=lambda i: -off[i])[:6]:
        a.annotate(
            arr.dish[i],
            d[i],
            xytext=(5, 3),
            textcoords="offset points",
            fontsize=7.5,
            color=INK,
        )
    lim = max(0.8, 1.15 * np.nanmax(np.abs(d[m])))
    a.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        aspect="equal",
        xlabel="deg toward east",
        ylabel="deg toward zenith",
    )
    a.axhline(0, color=GRID, lw=0.6, zorder=0)
    a.axvline(0, color=GRID, lw=0.6, zorder=0)
    a.grid(color=GRID, lw=0.4)
    a.set_title("%s: beam centre against the median" % pol, loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    words.append("%s: half of the inputs within %.2f°" % (pol, np.nanmedian(off[m])))
a = ax[2]
for c, mk in enumerate("os"):
    for g, col in ((False, CA), (True, CG)):
        j = (arr.pol == c) & (arr.north == g)
        a.plot(
            C[j, 2],
            C[j, 3],
            ls="",
            marker=mk,
            ms=4.5,
            mew=0.9,
            mec=col,
            mfc=col if c == 0 else "white",
            label="%s, rows %s" % ("XY"[c], "G–H" if g else "A–F"),
        )
a.set(xlabel="width east–west, deg", ylabel="width toward zenith, deg")
a.grid(color=GRID, lw=0.4)
a.set_title("beam width at half power", loc="left")
a.legend(frameon=False, fontsize=7.5)
fig.suptitle(
    "Where every input points: %s, %s" % (lab, day),
    x=0.06,
    y=0.97,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.06,
    0.9,
    "A paraboloid fitted to the logarithm of signal over noise within %.1f° of the pointing, %d pixels. Centres are against the median input of the same polarisation;\nthe six inputs farthest from it are named."
    % (R, k.sum()),
    fontsize=8,
    color=MUTED,
    va="top",
    linespacing=1.4,
)
fig.savefig(out)
far = [i for i in sorted(np.flatnonzero(off > 0.4), key=lambda i: -off[i])][:8]
txt = (
    "; ".join(words)
    + ". More than 0.4° off: "
    + (
        ", ".join(
            "%s %.1f°%s"
            % (
                arr.name[i],
                off[i],
                " (on the site's bad-input list)" if listed.get(i, 0) >= 0.5 else "",
            )
            for i in far
        )
        or "none"
    )
)
txt += ". Median width %.2f° east–west, %.2f° toward zenith." % tuple(
    np.nanmedian(C[:, 2:], 0)
)
fact(out, txt)
print(out, txt)
