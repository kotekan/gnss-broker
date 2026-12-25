#!/usr/bin/env python3
"""power_maps.py SOLVE.npz OUT.png TITLE DAY [NSIDE [REF.npz]]: a band's signal over quiet noise on the sky (band_solve.py), the X inputs
above and the Y inputs below: the median input over the whole sky, the same around the pointing, and rows G and H of the
array against rows A to F. NSIDE: the pixels drawn over the whole sky (64; 32 where few satellites fill the sky)."""
import sys, time, warnings, numpy as np
from common import *

src, out, title, day = sys.argv[1:5]
down = int(sys.argv[5]) if len(sys.argv) > 5 else 64
ref = (
    np.load(sys.argv[6]) if len(sys.argv) > 6 else None
)  # compare with this map instead of zooming
z = np.load(src)
S, alive, pix, th = z["S"].astype(float), z["alive"], z["pix"], z["theta"]
arr = Array(day)
alive = alive & arr.there
GROUP = {
    (p, g): alive & (arr.pol == k) & (arr.north == (g == "GH"))
    for k, p in enumerate("XY")
    for g in ("AF", "GH")
}
db = lambda q: 10 * np.log10(np.maximum(q, 1e-4))
warnings.simplefilter("ignore")
med = {p: np.nanmedian(S[:, GROUP[p, "AF"] | GROUP[p, "GH"]], 1) for p in "XY"}
grp = {k: np.nanmedian(S[:, m], 1) for k, m in GROUP.items()}
vmax = np.nanpercentile(db(np.r_[med["X"], med["Y"]]), 99.7)
near = th < 17
zmax = np.nanmax(db(np.r_[med["X"][near], med["Y"][near]])) if near.any() else vmax
fig = plt.figure(figsize=(11.5, 8.3))
gs = fig.add_gridspec(
    2, 3, hspace=0.14, wspace=0.12, top=0.845, bottom=0.095, left=0.05, right=0.97
)
last = {}
diffs = {}


def against(a, b, p):
    """This map against REF: the difference on coarse pixels (one level out), and its rms by distance from the pointing."""
    m = alive & (arr.pol == "XY".index(p))
    c = [
        coarser(q["pix"], db(np.nanmedian(q["S"][:, m].astype(float), 1)), 256, down)
        for q in (z, ref)
    ]
    q, i, j = np.intersect1d(c[0][0], c[1][0], return_indices=True)
    d, t = c[0][1][i] - c[1][1][j], angle(q, down)
    d -= np.nanmedian(d[t > 10])
    diffs[p] = d
    last[1] = (sky(a, q, d, nside=down, down=down, cmap="RdBu_r", vmin=-6, vmax=6), a)
    a.set_title("%s, minus the 1176 MHz map" % p, loc="left")
    e = np.arange(10, 111, 10)
    x = 0.5 * (e[1:] + e[:-1])
    v = np.array(
        [
            (
                np.nanpercentile(d[(t >= lo) & (t < hi)], (17, 50, 83))
                if ((t >= lo) & (t < hi)).sum() >= 8
                else [np.nan] * 3
            )
            for lo, hi in zip(e[:-1], e[1:])
        ]
    )
    b.axhline(0, color=MUTED, lw=0.6)
    b.fill_between(x, v[:, 0], v[:, 2], color="#b0427f", alpha=0.18, lw=0)
    b.plot(x, v[:, 1], color="#b0427f", lw=1.6, marker="o", ms=3)
    b.set_xlim(0, 110)
    b.set_ylim(-9, 9)
    b.set_box_aspect(0.8)
    b.grid(color=GRID, lw=0.5)
    b.set_title("%s, the same by distance" % p, loc="left")
    b.set_ylabel("dB", fontsize=8)
    if p == "Y":
        b.set_xlabel("deg from the pointing", fontsize=8)


for r, p in enumerate("XY"):
    a = fig.add_subplot(gs[r, 0])
    m = sky(a, pix, db(med[p]), down=down, vmin=vmax - 42, vmax=vmax)
    last[0] = (m, a)
    a.set_title("%s, all dishes" % p, loc="left")
    a = fig.add_subplot(gs[r, 1])
    if ref is not None:
        against(a, fig.add_subplot(gs[r, 2]), p)
        continue
    dz = 128
    m = sky(
        a, pix, db(med[p]), down=dz, zoom=15, labels=False, vmin=zmax - 42, vmax=zmax
    )
    last[1] = (m, a)
    a.set_title("%s, 15° around the pointing" % p, loc="left")
    a = fig.add_subplot(gs[r, 2])
    d = db(grp[p, "GH"]) - db(grp[p, "AF"])
    d[~(med[p] > 0.05)] = np.nan  # below that the noise of 16 dishes decides
    diffs[p] = d
    m = sky(a, pix, d, down=min(down, 32), cmap="RdBu_r", vmin=-6, vmax=6)
    last[2] = (m, a)
    a.set_title("%s, rows G–H against A–F" % p, loc="left")
for c, lab in enumerate(
    (
        "signal / quiet noise per channel, dB",
        "the same, dB (own scale)",
        "dB (red: G–H better)",
    )
):
    if c not in last:
        continue
    m, a = last[c]
    if ref is not None and c == 1:
        lab = "dB (red: CentiSpace brighter)"
    b = a.get_position()
    x = fig.add_axes([b.x0 + 0.03, 0.05, b.width - 0.06, 0.012])
    cb = fig.colorbar(m, cax=x, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_label(lab, fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
fig.suptitle(
    title, x=0.05, ha="left", y=0.972, fontsize=13, fontweight="bold", color=INK
)
nl = (z["units"][z["lev"]][:, 0], [str(s) for s in z["sigs"]])
fig.text(
    0.05,
    0.937,
    "%d satellites, %s sky pixels of 0.23°, drawn at %.1f° over the whole sky; median over the live inputs (%d X, %d Y; %d of them in rows G and H).\n"
    "Each satellite is divided by its own level before the sum (satellites sharing a patch of sky then agree to %.1f dB, before to %.1f dB). Cross = pointing."
    % (
        z["sats"],
        format(len(pix), ","),
        58.6 / down,
        alive[:64].sum(),
        alive[64:].sum(),
        GROUP["X", "GH"].sum() + GROUP["Y", "GH"].sum(),
        z["agree"],
        z["agree0"],
    ),
    fontsize=8,
    color=MUTED,
    va="top",
    linespacing=1.4,
)
fig.savefig(out)
q = z["q_ratio"]
txt = "%d satellites, %s pixels. " % (z["sats"], format(len(pix), ","))
if ref is None:
    txt += "Rows G–H against A–F, median over the sky: %+.1f dB (X), %+.1f dB (Y). " % (
        np.nanmedian(diffs["X"]),
        np.nanmedian(diffs["Y"]),
    )
else:
    r_ = [1.4826 * np.nanmedian(np.abs(diffs[p])) for p in "XY"]
    txt += (
        "Scatter about the 1176 MHz map of the navigation satellites: %.1f dB (X), %.1f dB (Y). "
        % tuple(r_)
    )
txt += "The band's noise was more than 1 dB over quiet in %d of %d five-minute bins" % (
    (q > 10**0.1).sum(),
    len(q),
)
if (q > 10**0.1).any():
    txt += ", at most %.0f dB at %s UTC" % (
        10 * np.log10(q.max()),
        time.strftime("%H:%M", time.gmtime(z["q_t"][np.argmax(q)])),
    )
fact(out, txt + ".")
print(out, txt)
