#!/usr/bin/env python3
"""cplx_quick.py FILE SIGNAL OUT.png stream|p12 [TITLE]: a quick look at the day's complex map sums (v2, with dtv's
corrections of 12-24).
stream (gnss_rec_cplx.py): dw = SUM over rows and channels of energy x D, D = input x conj(steered X sum of the array).
p12 (gnss_p12_cplx.py): cw = SUM of energy x csum, the input against the X array sum of its bin.
Both are each input AGAINST THE ARRAY'S X SUM (not against the standalone receiver): the phase all inputs share is not
in them, and the X inputs, which make the sum, come out near zero.
Per pixel, summed over satellites (entries of the day's most frequent array sum: ref_id, F-engine start):
  the spread over the 64 X inputs and over the 64 Y inputs of the phase, each input's sky median taken out first:
  how much the dishes differ from the array over the sky; and single inputs as examples.
Left out: entries within 8 deg of the pointing (overloaded samples), and, per input, pixels whose rows do not add
coherently (|SUM| / SUM| | < 0.5). p12 also: the Y array sum against the X array sum (ab)."""
import sys, numpy as np, h5py
from common import *

path, sig, out, kind = sys.argv[1:5]
title = sys.argv[5] if len(sys.argv) > 5 else sig
BORE_MIN, COH_MIN = 8.0, 0.5
pace = Pace()
with h5py.File(path, "r") as f:
    g = f[sig + "/map"]
    pix = g["pix"][:]
    ref = g["ref_id"][:]
    fe = g["fe_utc0"][:]
    bore = g["bore_deg"][:]
    sat = g["catnum"][:] if "catnum" in g else g["prn"][:]
    c = read(g["dw" if kind == "stream" else "cw"], pace)
    a_ = read(g["dabs" if kind == "stream" else "cabs"], pace)
    ab = g["ab"][:] if kind == "p12" else None
    plain = g["nplain"][:] if "nplain" in g else np.zeros(len(pix))
    pieces = len(f.attrs["pieces"]) if "pieces" in f.attrs else 1
key = np.stack([ref, fe], 1)
uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
use = (inv.ravel() == np.argmax(cnt)) & (bore >= BORE_MIN) & (plain == 0)
u, pi = np.unique(pix[use], return_inverse=True)
ne = c.shape[1]
nd = ne // 2
C = np.zeros((len(u), ne), complex)
A = np.zeros((len(u), ne))
np.add.at(C, pi, c[use])
np.add.at(A, pi, a_[use])
with np.errstate(all="ignore"):
    coh = np.abs(C) / A
amp = np.abs(C)
alive = np.nanmedian(amp, 0) > 0.05 * np.nanmedian(np.nanmedian(amp, 0))
good = (coh >= COH_MIN) & alive[None]
U = np.where(good & (amp > 0), C / np.where(amp > 0, amp, 1), 0)  # unit phasors
unit = lambda x: x / np.where(np.abs(x) > 0, np.abs(x), 1)
COM = {}
for cols in (slice(0, nd), slice(nd, ne)):
    # each input's constant, taken against the pattern the inputs of its polarisation share. (v2 took it from the
    # input's own mean over the sky, which is not defined for a Y input: its phase against the X sum wraps over the
    # sky. That put ~25 deg of false constants into the Y inputs and made their spread look 37 deg, not 19.)
    k = unit(U[:, cols].sum(0))
    for it in range(6):
        com = unit((U[:, cols] * np.conj(k)[None]).sum(1))
        k = unit((U[:, cols] * np.conj(com)[:, None]).sum(0))
    U[:, cols] = U[:, cols] * np.conj(k)[None]
    COM[cols.start] = com


def spread(cols):
    n = good[:, cols].sum(1)
    with np.errstate(all="ignore"):
        R = np.abs(U[:, cols].sum(1)) / np.maximum(n, 1)
        s = np.degrees(np.sqrt(-2 * np.log(np.clip(R, 1e-9, 1))))
    s[n < 20] = np.nan
    return s


sx, sy = spread(slice(0, nd)), spread(slice(nd, ne))
ex = [
    np.flatnonzero(alive[:nd])[alive[:nd].sum() // 2],
    nd + np.flatnonzero(alive[nd:])[alive[nd:].sum() // 2],
]
panels = [
    ("spread over the X inputs", sx, "viridis", 0, 60),
    ("spread over the Y inputs", sy, "viridis", 0, 60),
]
if ab is not None:
    AB = np.zeros((len(u), 2), complex)
    np.add.at(AB, pi, ab[use])
    yx = np.degrees(np.angle(AB[:, 1] * np.conj(AB[:, 0])))
    yx -= np.degrees(np.angle(np.nansum(np.exp(1j * np.radians(yx)))))
    yx = (yx + 180) % 360 - 180
    panels.append(("Y array sum against X array sum", yx, "twilight", -180, 180))
else:
    yx = np.degrees(np.angle(COM[nd] * np.conj(COM[0])))
    yx[(good[:, :nd].sum(1) < 20) | (good[:, nd:].sum(1) < 20)] = np.nan
    panels.append(("Y array against X array", yx, "twilight", -180, 180))
for e in ex:
    ph = np.degrees(np.angle(U[:, e] * np.conj(COM[0 if e < nd else nd])))
    ph[~good[:, e]] = np.nan
    panels.append(
        (
            "input %d (%s) against the %s pattern"
            % (e, "XY"[int(e >= nd)], "XY"[int(e >= nd)]),
            ph,
            "RdBu_r",
            -60,
            60,
        )
    )
fig = plt.figure(figsize=(14.5, 6.8))
gs = fig.add_gridspec(
    2, len(panels), hspace=0.2, wspace=0.3, left=0.05, right=0.9, top=0.82, bottom=0.09
)
ms = {}
for j, (lab, v, cm, lo, hi) in enumerate(panels):
    a = fig.add_subplot(gs[0, j])
    ms[cm] = sky(a, u, v, down=128, cmap=cm, vmin=lo, vmax=hi, s=1.6)
    a.set_title(lab, fontsize=8)
    a = fig.add_subplot(gs[1, j])
    sky(a, u, v, down=256, zoom=25, cmap=cm, vmin=lo, vmax=hi)
    if j:
        a.set_ylabel("")
    a.set_xlabel("deg from the pointing, toward east", fontsize=8)
cax = fig.add_axes([0.915, 0.52, 0.010, 0.28])
cb = fig.colorbar(ms["viridis"], cax=cax)
cb.set_label("spread over inputs, deg", fontsize=8)
cb.outline.set_visible(False)
cax = fig.add_axes([0.915, 0.12, 0.010, 0.28])
cb = fig.colorbar(ms["twilight"], cax=cax, ticks=[-180, -90, 0, 90, 180])
cb.set_label("phase, deg (shared pattern)", fontsize=7)
cb.outline.set_visible(False)
if "RdBu_r" in ms:
    cax = fig.add_axes([0.965, 0.12, 0.010, 0.28])
    cb = fig.colorbar(ms["RdBu_r"], cax=cax, ticks=[-60, -30, 0, 30, 60])
    cb.set_label("phase, deg (single inputs)", fontsize=7)
    cb.outline.set_visible(False)
fig.suptitle(
    title, x=0.05, y=0.97, ha="left", fontsize=13, fontweight="bold", color=INK
)
fig.text(
    0.05,
    0.915,
    "Each input against the array's X sum (not against the standalone receiver); the phase all inputs share is not in it. %d satellites, %d pixels (0.23°), %d of %d entries, %d hourly pieces.\n"
    "Spread = circular scatter of the phase over the inputs of one polarisation, one constant per input removed: median %.0f° (X), %.0f° (Y). The Y inputs share a pattern against the X sum (one feed pattern against the same turned 90°); single inputs are shown against their own polarisation's pattern.\n"
    "Left out: within %g° of the pointing; pixels adding with coherence < %g. Top: whole sky; bottom: 25° around the pointing (rings at 10° and 20°). Quick look: channels added with their replica energy."
    % (
        len(set(sat[use].tolist())),
        len(u),
        use.sum(),
        len(use),
        pieces,
        np.nanmedian(sx),
        np.nanmedian(sy),
        BORE_MIN,
        COH_MIN,
    ),
    color=MUTED,
    fontsize=7.5,
    va="top",
)
fig.savefig(out)
print(
    out,
    "entries",
    len(use),
    "used",
    use.sum(),
    "pixels",
    len(u),
    "spread X %.1f Y %.1f deg" % (np.nanmedian(sx), np.nanmedian(sy)),
    "read GB %.2f" % (pace.n / 1e9),
)
fact(
    out,
    "%d satellites; phase spread over the inputs, median over the sky: %.0f° (X), %.0f° (Y). %d of 128 inputs have signal."
    % (len(set(sat[use].tolist())), np.nanmedian(sx), np.nanmedian(sy), alive.sum()),
)
