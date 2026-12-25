#!/usr/bin/env python3
"""phase_health.py ABS_GW|- ABS_BAND.npz|- OUT.png DAY: how far single satellites are from the band's map of the array's phase
against the standalone receiver, mm of path, by distance from the pointing; all bands on one plot, with the 15 deg around the
pointing enlarged.
GuoWang: each satellite against the map made without it, in 0.9-deg pixels, from the day file's hp group (nd, dsum: the
day minus the multi-night map, so that the pattern does not turn within a pixel); a pixel's mean of at least 3 samples.
MEO bands: the maps of the odd and of the even satellites, solved separately (abs_band.py), over sqrt 2. NOT the error of
those maps: levels from track to track that both halves get wrong are not in it."""
import os, sys, numpy as np
from common import *
from power_health import FAR, NEAR, ring

gw, band, out, day = sys.argv[1:5]
COL = {
    "gw": "#a87a00",
    "1176": "#1f6fb4",
    "1207": "#7a4fb0",
    "1227": "#2a8f5c",
    "1270": "#c8552b",
}
NAME = {
    "gw": "GuoWang, 1202 MHz: one satellite",
    "1176": "1176 MHz: half the satellites",
    "1207": "1202 to 1207 MHz: half the satellites",
    "1227": "1227 MHz: half the satellites",
    "1270": "1269 to 1279 MHz: half the satellites",
}
sets, words = {}, []
if gw != "-":
    pace = Pace()
    with pace.open(gw) as f:
        pace.add(os.path.getsize(gw))
        h = f["gw_1202/hp"]
        lam = float(f["gw_1202"].attrs["lam"])
        pix, cat, nd, d = (h[k][:] for k in ("pix", "catnum", "nd", "dsum"))
    k = nd > 0
    key, i = np.unique(cat[k].astype(np.int64) << 32 | pix[k] >> 4, return_inverse=True)
    S = np.bincount(i, d[k].real) + 1j * np.bincount(i, d[k].imag)
    N = np.bincount(i, nd[k])
    p, j = np.unique(key & 0xFFFFFFFF, return_inverse=True)
    T = (np.bincount(j, S.real) + 1j * np.bincount(j, S.imag))[j] - S
    M = np.bincount(j, N)[j] - N
    ok = (N >= 3) & (M >= 3)
    mm = np.angle(S * np.conj(T)) / (2 * np.pi) * lam * 1e3
    sets["gw"] = angle(p[j], 64)[ok], mm[ok]
    far = angle(p[j], 64) > 15
    c = key >> 32
    sc = sorted(
        (
            (1.4826 * np.median(np.abs(mm[ok & (c == s)])), int(s))
            for s in np.unique(c)
            if (ok & (c == s)).sum() >= 100
        ),
        reverse=True,
    )
    words.append(
        "GuoWang satellites that scatter most (catalogue number): "
        + ", ".join("%d (%.0f mm)" % (s, v) for v, s in sc[:4])
    )
if band != "-":
    z = np.load(band)
    ns = int(z["nside"])
    t = angle(hp.ring2nest(ns, np.arange(12 * ns * ns)), ns)
    for k in z.files:
        if k.startswith("halfdiff_") and k.endswith("_day"):
            v = z[k] / np.sqrt(2)
            g = np.isfinite(v)
            sets[k.split("_")[1]] = t[g], v[g] - np.median(v[g])
if not sets:
    raise SystemExit("no phase map of %s" % day)
fig, ax = plt.subplots(
    1,
    2,
    figsize=(11.5, 4.6),
    sharey=True,
    gridspec_kw=dict(
        width_ratios=[1, 1.5], wspace=0.05, top=0.76, bottom=0.12, left=0.06, right=0.98
    ),
)
for b in sorted(sets, key=lambda b: list(COL).index(b)):
    t, v = sets[b]
    for a, e in zip(ax, (NEAR, FAR)):
        r, n = ring(t, v, e)
        a.plot(
            0.5 * (e[1:] + e[:-1]),
            r,
            color=COL[b],
            lw=1.8,
            marker="o",
            ms=3.5,
            label=NAME[b],
        )
    q = ring(t, v, np.array([15.0, 80.0]))[0][0]
    words.insert(0, "%s %.1f mm" % (NAME[b].split(":")[0], q))
for a, e, t in zip(ax, (NEAR, FAR), ("around the pointing", "the rest of the sky")):
    a.set_xlim(e[0], e[-1])
    a.set_ylim(0, None)
    a.grid(color=GRID, lw=0.5)
    a.set_xlabel("deg from the pointing")
    a.set_title(t, loc="left")
ax[0].set_ylabel("rms, mm of path")
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle(
    "Phase against the standalone receiver: single satellites against the map, %s"
    % day,
    x=0.06,
    y=0.97,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.06,
    0.895,
    "GuoWang: each satellite against the map made without it. Other bands: odd against even satellites, solved separately (÷√2): how well the map repeats, not its error;\n"
    "levels from track to track that both halves get wrong do not show.",
    fontsize=8,
    color=MUTED,
    va="top",
    linespacing=1.4,
)
fig.savefig(out)
txt = "rms from 15° to 80°: " + "; ".join(words) + "."
fact(out, txt)
print(out, txt)
