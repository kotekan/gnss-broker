#!/usr/bin/env python3
"""input_health.py OUT.png DAY LABEL=BAND_SOLVE.npz=CPLX_SOLVE.npz [...]: every input against the others of its polarisation,
by distance from the pointing. Amplitude: the ring's median of (input / median input of its polarisation), dB, from
band_solve.py's map. Phase: the rms over the ring of the input's phase about the pattern its polarisation shares,
deg, from cplx_solve.py. Inputs by row A to H of the array, west to east, X then Y."""
import sys, warnings, numpy as np
from common import *

warnings.simplefilter("ignore")
out, day = sys.argv[1:3]
E = np.array([0, 2, 4, 6, 8, 11, 15, 20, 30, 40, 50, 60, 70, 80, 95])
rows = [a.split("=") for a in sys.argv[3:]]
H = 1.35 + 3.9 * len(rows)
fig = plt.figure(figsize=(11.5, H))
gs = fig.add_gridspec(
    2 * len(rows),
    1,
    hspace=0.42,
    top=1 - 0.95 / H,
    bottom=0.55 / H,
    left=0.06,
    right=0.9,
)
arr = Array(day)
pol, o = arr.pol, arr.order
flags = flagged(day)  # on the list for half of the day or more
listed = {i for i, share in (flags or {}).items() if share >= 0.5}
bad = {}


def ring(th, d, f):
    b = np.digitize(th, E) - 1
    v = np.full((len(E) - 1, 128), np.nan)
    for k in range(len(E) - 1):
        q = d[b == k]
        n = np.isfinite(q).sum(0)
        v[k] = np.where(n >= 8, f(q), np.nan) if len(q) else np.nan
    return v


for r, (lab, pw, cx) in enumerate(rows):
    z = np.load(pw)
    S, live = z["S"].astype(float), z["alive"] & arr.there
    d = np.full(S.shape, np.nan)
    for p in (0, 1):
        m = live & (pol == p)
        ref = np.nanmedian(S[:, m], 1)
        ok = ref > 0.3  # where the median input sees the signal well
        d[np.ix_(ok, m)] = 10 * np.log10(
            np.maximum(S[np.ix_(ok, m)], 1e-3) / ref[ok, None]
        )
    amp = ring(z["theta"], d, lambda q: np.nanmedian(q, 0))
    c = np.load(cx)
    com = np.where(pol == 0, c["comx"][:, None], c["comy"][:, None])
    g = np.degrees(np.angle(c["U"] * np.conj(com)))
    g[np.abs(c["U"]) == 0] = np.nan
    g[:, ~live] = np.nan
    phs = ring(c["theta"], g, lambda q: np.sqrt(np.nanmean(q**2, 0)))
    for j, (v, kw, t, cl) in enumerate(
        (
            (
                amp,
                dict(cmap="RdBu_r", vmin=-6, vmax=6),
                "%s: amplitude against the median input",
                "dB",
            ),
            (
                phs,
                dict(cmap="viridis", vmin=0, vmax=60),
                "%s: phase, rms about the shared pattern",
                "deg",
            ),
        )
    ):
        ax = fig.add_subplot(gs[2 * r + j])
        ax.set_facecolor("#c9ced4")
        im = ax.pcolormesh(
            np.arange(129), np.arange(len(E)), v[:, o], rasterized=True, **kw
        )
        ax.set_yticks(range(0, len(E), 2), ["%d" % x for x in E[::2]], fontsize=7.5)
        ax.set_ylabel("deg from pointing", fontsize=8)
        ax.set_title(t % lab, loc="left", fontsize=9.5, pad=9)
        for x in range(8, 128, 8):
            ax.axvline(x, color="white", lw=1.6 if x == 64 else 0.5)
        ax.set_xticks(
            np.arange(4, 128, 8),
            ["ABCDEFGH"[k % 8] + " " + "XY"[k // 8] for k in range(16)],
            fontsize=8,
        )
        ax.tick_params(axis="x", length=0)
        x = [k + 0.5 for k, i in enumerate(o) if i in listed]
        ax.plot(
            x,
            [1.035] * len(x),
            ls="",
            marker="v",
            ms=4,
            mew=0,
            color=INK,
            transform=ax.get_xaxis_transform(),
            clip_on=False,
        )
        b = ax.get_position()
        cb = fig.colorbar(im, cax=fig.add_axes([0.915, b.y0, 0.012, b.height]))
        cb.outline.set_visible(False)
        cb.set_label(cl, fontsize=8)
        cb.ax.tick_params(labelsize=7.5)
    far = slice(int(np.searchsorted(E, 15)), int(np.searchsorted(E, 70)))
    a_, p_ = np.nanmedian(amp[far], 0), np.nanmedian(phs[far], 0)
    for i in range(128):
        like = live & (pol == pol[i]) & (arr.north == arr.north[i])
        if not live[i]:
            if arr.there[i]:
                bad.setdefault(i, []).append("no signal")
        else:
            w = lab.split(" MHz")[0]
            if a_[i] < -3:
                bad.setdefault(i, []).append("%.0f dB low (%s)" % (-a_[i], w))
            if p_[i] > 1.6 * np.nanmedian(p_[like]):
                bad.setdefault(i, []).append("phase rms %.0f° (%s)" % (p_[i], w))
name = lambda i: "%s (input %d)" % (arr.name[i], i)
what = lambda i: "%s: %s" % (name(i), ", ".join(dict.fromkeys(bad[i])))
new = [what(i) for i in o if i in bad and i not in listed]
known = [what(i) for i in o if i in bad and i in listed]
fine = [name(i) for i in o if i in listed and i not in bad and arr.there[i]]
if flags is None:
    txt = "The site's bad-input list of the day is not at hand. Stands out: %s." % (
        "; ".join(new) or "none"
    )
else:
    txt = "Stands out and is not on the site's bad-input list: %s. " % (
        "; ".join(new) or "none"
    )
    txt += "On the list and seen here: %s. " % ("; ".join(known) or "none")
    txt += "On the list, but like the others here: %s." % (", ".join(fine) or "none")
txt += " (Stands out: no signal, or between 15° and 70° more than 3 dB low or 1.6 times the phase scatter usual in its rows, A–F or G–H.)"
fig.suptitle(
    "Every input against the others of its polarisation, %s" % day,
    x=0.06,
    y=1 - 0.2 / H,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.06,
    1 - 0.48 / H,
    "Eight dishes to a row, rows A (south) to H, west to east. Grey = no signal, not a dish, or too few pixels at that distance. Triangle: on the site's bad-input list for half of the day or more.",
    fontsize=8,
    color=MUTED,
    va="top",
)
fig.savefig(out)
name = lambda i: "%s (input %d)" % (arr.name[i], i)
fact(out, txt)
print(out, txt)
