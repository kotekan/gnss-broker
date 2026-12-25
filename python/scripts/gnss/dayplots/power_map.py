#!/usr/bin/env python3
"""power_map.py FILE SIGNAL OUT.png [TITLE]: the day's power map sums (gnss_rec_power.py) as pictures.
Per pixel: SUM over satellites, channels of xsum / SUM of wsum = the mean signal over noise per channel and input;
shown for the median X input, the median Y input, and four single inputs against the median.

With DAYPLOT_BANDCACHE=DIR and the file reduced there by band_cache.py, the signal is taken over the QUIET noise
(the stored sums divide by the noise of the row's own 5-min bin, which a satellite in the main beam raises for its
whole band), and pixels beyond 10 deg from the pointing taken while the noise was more than 3 dB over quiet are
left out. Without it the map is over the noise of the moment."""
import sys, numpy as np, h5py
from common import *

path, sig, out = sys.argv[1:4]
title = sys.argv[4] if len(sys.argv) > 4 else sig
pace = Pace()
import os

os.makedirs("cache", exist_ok=True)
cache = "cache/power_%s.npz" % os.path.basename(path)[:-3]
import band_cache

bc = os.environ.get("DAYPLOT_BANDCACHE")
quiet = bool(bc) and os.path.exists(band_cache.cache_name(bc, path))
nhot = 0
if quiet:
    z = np.load(band_cache.cache_name(bc, path))
    hot = band_cache.hot_entries(z)
    nhot = int(hot.sum())
    keep_ = ~hot
    pix, kind, cat, prn = (z[k][keep_] for k in ("pix", "kind", "catnum", "prn"))
    X = z["Xq"][keep_]
    W = z["W"][keep_]
    n = len(pix)
    ver = int(z["version"])
    pieces = int(z["pieces"])
elif os.path.exists(
    cache
):  # the channel sums of an earlier run: a replot reads nothing from cs00
    z = np.load(cache)
    pix, kind, cat, prn, X, W, ver, pieces = (
        z[k] for k in ("pix", "kind", "cat", "prn", "X", "W", "ver", "pieces")
    )
    n = len(pix)
    ver = int(ver)
    pieces = int(pieces)
else:
    with h5py.File(path, "r") as f:
        g = f[sig + "/map"]
        pix = g["pix"][:]
        kind = g["kind"][:]
        cat = g["catnum"][:]
        prn = g["prn"][:]
        n = len(pix)
        X = np.zeros((n, 128))
        W = np.zeros((n, 128))
        per = (g["xsum"].id.get_storage_size() + g["wsum"].id.get_storage_size()) / max(
            n, 1
        )
        blk = g["xsum"].chunks[0]
        for i in range(0, n, blk):
            X[i : i + blk] = g["xsum"][i : i + blk].sum(1, dtype=np.float64)
            W[i : i + blk] = g["wsum"][i : i + blk].sum(1, dtype=np.float64)
            pace.add(per * min(blk, n - i))
        ver = int(f.attrs["version"])
        pieces = len(f.attrs["pieces"]) if "pieces" in f.attrs else 1
    np.savez(
        cache + ".tmp.npz",
        pix=pix,
        kind=kind,
        cat=cat,
        prn=prn,
        X=X.astype(np.float32),
        W=W.astype(np.float32),
        ver=ver,
        pieces=pieces,
    )
    os.replace(cache + ".tmp.npz", cache)
use = kind == 0 if (kind == 0).any() else np.ones(n, bool)
label = (
    "symbols removed or none"
    if (kind == 0).any()
    else "kind %s" % sorted(set(kind.tolist()))
)
u, inv = np.unique(pix[use], return_inverse=True)
Xp = np.zeros((len(u), 128))
Wp = np.zeros((len(u), 128))
np.add.at(Xp, inv, X[use])
np.add.at(Wp, inv, W[use])
with np.errstate(all="ignore"):
    S = np.where(Wp > 0, Xp / Wp, np.nan)
alive = np.nanmedian(S, 0) > 0.02 * np.nanmedian(np.nanmedian(S, 0))
db = lambda v: 10 * np.log10(np.maximum(v, 1e-4))
mx = np.nanmedian(S[:, :64][:, alive[:64]], 1)
my = np.nanmedian(S[:, 64:][:, alive[64:]], 1)
sats = len(set(zip(cat[use].tolist(), prn[use].tolist())))
fig = plt.figure(figsize=(11.5, 7.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.28, wspace=0.45, top=0.85)
vmax = np.nanpercentile(db(mx), 99.5)
vmin = vmax - 35
a = fig.add_subplot(gs[0, 0:2])
m = sky(a, u, db(mx), cmap="viridis", vmin=vmin, vmax=vmax)
a.set_title("Median X input, whole sky")
a = fig.add_subplot(gs[0, 2])
sky(a, u, db(mx), down=256, zoom=12, cmap="viridis", vmin=vmin, vmax=vmax)
a.set_title("X, around the pointing")
a = fig.add_subplot(gs[0, 3])
sky(a, u, db(my), down=256, zoom=12, cmap="viridis", vmin=vmin, vmax=vmax)
a.set_title("Y, around the pointing")
a.set_ylabel("")
cb = fig.colorbar(m, ax=fig.axes[:3], fraction=0.025, pad=0.02)
cb.set_label("signal / %snoise per channel, dB" % ("quiet " if quiet else ""))
cb.outline.set_visible(False)
order = np.flatnonzero(alive[:64])
pick = order[np.linspace(0, len(order) - 1, 4).astype(int)]
for j, e in enumerate(pick):
    a = fig.add_subplot(gs[1, j])
    with np.errstate(all="ignore"):
        r = db(S[:, e]) - db(mx)
    r[~(mx > 10 ** (vmin / 10 + 1.5))] = np.nan  # only where the median has signal
    m2 = sky(a, u, r, cmap="RdBu_r", vmin=-6, vmax=6)
    a.set_title("input %d (X) / median, dB" % e, fontsize=9, fontweight="normal")
cb = fig.colorbar(m2, ax=fig.axes[4:], fraction=0.012, pad=0.02)
cb.set_label("dB against the median input")
cb.outline.set_visible(False)
fig.suptitle(
    title, x=0.06, ha="left", y=0.985, fontsize=13, fontweight="bold", color=INK
)
fig.text(
    0.06,
    0.945,
    "%d satellites, %d sky pixels (0.23°), rows with %s; %d hourly pieces, product version %d. Cross = pointing. %d of 128 inputs have signal.%s"
    % (
        sats,
        len(u),
        label,
        pieces,
        ver,
        alive.sum(),
        (
            (
                "\nOver the quiet noise of each channel and input; left out: %d entries beyond 10° from the pointing taken while the noise was more than 3 dB over quiet."
                % nhot
            )
            if quiet
            else "\nOver the noise of the moment (reads low while a satellite of the band is near the pointing)."
        ),
    ),
    color=MUTED,
    fontsize=8,
    va="top",
    linespacing=1.35,
)
fig.savefig(out)
print(
    out, "entries", n, "pixels", len(u), "sats", sats, "read GB %.2f" % (pace.n / 1e9)
)
fact(
    out,
    "%d satellites, %s pixels%s."
    % (
        sats,
        format(len(u), ","),
        (
            "; %s of %s entries left out as taken in noisy minutes"
            % (format(nhot, ","), format(n + nhot, ","))
            if quiet
            else ""
        ),
    ),
)
