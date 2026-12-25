#!/usr/bin/env python3
"""abs_hp.py FILE OUT.png [TITLE]: the day's array-against-standalone map of GuoWang (product "abs", group gw_1202/hp;
dtv's reading lines of 12-25). hp holds one entry per (satellite, nside-256 NESTED pixel):
  n1, zsum   levelled samples and SUM zeta: the array sum's phase against the standalone's, range / lambda, at dish 0
  nd, dsum   those with a value in the multi-night ("gold") map, and SUM zeta x conj(gold): the day minus that map
  n0         samples of pieces that could not be levelled (in no sum)
Shown at nside 64 (0.9 deg), all satellites added, for pixels with NMIN samples: the phase itself, the departure from the
multi-night map in mm of path, and the samples; whole sky above, around the pointing below.

NMIN was 20 until 12-25: a satellite crosses such a pixel near the pointing in 2-3 s, so nearly all of them were hidden."""
import os, sys, numpy as np, healpy as hp
from common import *

NMIN, NS, ZOOM = 5, 64, 15.0
path, out = sys.argv[1:3]
title = (
    sys.argv[3]
    if len(sys.argv) > 3
    else "CHORD array against the standalone receiver, 1202 MHz"
)
pace = Pace()
with pace.open(path) as f:
    pace.add(os.path.getsize(path))
    g = f["gw_1202"]
    h = g["hp"]
    pix = h["pix"][:]
    n1, z1, nd, dsum, n0 = (h[k][:] for k in ("n1", "zsum", "nd", "dsum", "n0"))
    lam = float(g.attrs["lam"])
    nsat = len(np.unique(h["catnum"][:][n1 > 0]))
    el, az = np.radians(g["el"][:]), np.radians(g["az"][:])
b = np.radians(BORE[1])
near = np.degrees(
    np.arccos(
        np.clip(
            np.sin(el) * np.sin(b)
            + np.cos(el) * np.cos(b) * np.cos(az - np.radians(BORE[0])),
            -1,
            1,
        )
    )
).min()
NP = 12 * NS * NS
P = pix >> 4
Z = np.bincount(P, z1.real, NP) + 1j * np.bincount(P, z1.imag, NP)
N = np.bincount(P, n1, NP)
D = np.bincount(P, dsum.real, NP) + 1j * np.bincount(P, dsum.imag, NP)
ND = np.bincount(P, nd, NP)
u = np.flatnonzero(N >= NMIN)
w = np.flatnonzero(ND >= NMIN)
ph = np.degrees(np.angle(Z[u]))
mm = np.angle(D[w]) / (2 * np.pi) * lam * 1e3
rms = 1.4826 * np.median(np.abs(mm - np.median(mm)))
lev = N.sum() / max(1, N.sum() + n0.sum())
lim = max(15.0, 5 * round(3 * rms / 5))
fig = plt.figure(figsize=(11.5, 7.9))
gs = fig.add_gridspec(
    2, 3, hspace=0.2, wspace=0.34, top=0.83, bottom=0.07, left=0.06, right=0.93
)
marks = []
for row, zoom in enumerate((None, ZOOM)):
    for col, (p, v, kw, ttl, lab) in enumerate(
        (
            (
                u,
                ph,
                dict(cmap="twilight", vmin=-180, vmax=180),
                "phase, array minus standalone",
                "deg",
            ),
            (
                w,
                mm,
                dict(cmap="RdBu_r", vmin=-lim, vmax=lim),
                "departure from the multi-night map",
                "mm of path",
            ),
            (
                u,
                np.log10(N[u]),
                dict(
                    cmap="viridis",
                    vmin=np.log10(NMIN),
                    vmax=max(2.5, float(np.log10(N[u]).max())),
                ),
                "samples per pixel",
                "log10",
            ),
        )
    ):
        ax = fig.add_subplot(gs[row, col])
        ax.set_facecolor("#eef0f2" if zoom else "white")
        m = sky(ax, p, v, nside=NS, down=NS, zoom=zoom, **kw)
        marks.append((m, ax, NS, zoom is None))
        if zoom is None:
            ax.set_title(ttl, fontsize=9.5)
        else:
            t = np.linspace(0, 2 * np.pi, 181)
            if near > 7.5:  # the solve left the core out: say so where the reader looks
                ax.fill(
                    8 * np.cos(t),
                    8 * np.sin(t),
                    facecolor="white",
                    edgecolor=MUTED,
                    lw=0.8,
                    ls="--",
                    zorder=4,
                )
                ax.text(
                    0,
                    0,
                    "within 8°:\nleft out by\nthe solve",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=MUTED,
                    zorder=5,
                )
            if col:
                ax.set_ylabel("")
        cb = fig.colorbar(
            m,
            ax=ax,
            fraction=0.046,
            pad=0.03,
            ticks=[-180, -90, 0, 90, 180] if col == 0 else None,
        )
        cb.outline.set_visible(False)
        cb.set_label(lab, fontsize=8)
pixel_size(fig, *marks)
fig.suptitle(
    title, x=0.06, y=0.975, ha="left", fontsize=13, fontweight="bold", color=INK
)
fig.text(
    0.06,
    0.93,
    "%d satellites, %s levelled samples of 1 s (%.1f %% of all), %s pixels of 0.9° with %d or more; robust scatter of the departure %.1f mm.\n"
    "Above: whole sky, cross = pointing. Below: %d° around the pointing, grey = fewer than %d samples. The phase holds the standalone antenna's own pattern; its zero is the multi-night map's."
    % (
        nsat,
        format(int(N.sum()), ","),
        100 * lev,
        format(len(u), ","),
        NMIN,
        rms,
        ZOOM,
        NMIN,
    ),
    color=MUTED,
    fontsize=8,
    va="top",
)
fig.savefig(out)
print(
    out,
    "pixels",
    len(u),
    "levelled %.1f %%" % (100 * lev),
    "rms mm %.1f" % rms,
    "closest sample %.2f deg" % near,
)
fact(
    out,
    "%d satellites, %s one-second samples, %.1f %% of them levelled; %s pixels; robust scatter of the departure from the multi-night map %.1f mm.%s"
    % (
        nsat,
        format(int(N.sum()), ","),
        100 * lev,
        format(len(u), ","),
        rms,
        (
            " The solve leaves out everything within 8° of the pointing."
            if near > 7.5
            else ""
        ),
    ),
)
