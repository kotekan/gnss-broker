#!/usr/bin/env python3
"""cplx_solve.py OUT.npz KIND FILE:SIGNAL [FILE:SIGNAL ...]: every input's phase against the array on the sky, from the day's
complex map sums; the codes of one band add.
KIND stream (gnss_rec_cplx.py): dw = SUM over rows and channels of energy x D, D = input x conj(steered X sum of the array).
KIND p12 (gnss_p12_cplx.py): cw = SUM of energy x csum, the input against the X sum of its bin.
Both are each input AGAINST THE ARRAY'S X SUM (not against the standalone receiver): the phase all inputs share is not
in them, and the X inputs, which make the sum, come out near zero.

Every set of entries with one array sum (signal, ref_id, F-engine start) has one constant per input (cables, and the
element model that formed the sum). Per set: phasors per pixel, then the constant of each input AGAINST THE PATTERN THE
INPUTS OF ITS POLARISATION SHARE, a few rounds. (Its own mean over the sky is not defined for a Y input, whose phase
against the X sum wraps over the sky; that put 25 deg of false constants into the Y inputs in v2.) What the Y inputs
share is known up to one constant per set: the sets are turned onto the first one where they overlap.
A set with fewer than 300 pixels is left out.

OUT, per nside-256 NESTED pixel: pix, theta (deg from the pointing), U [pixel, input] unit phasors against the X sum,
constants out (0 where the rows do not add coherently, |SUM| / SUM| | < 0.5), comx, comy the shared patterns (unit phasors),
alive [input], sats, entries, used."""
import sys, numpy as np
from common import *

out, kind = sys.argv[1:3]
COH, NMIN = 0.5, 300
unit = lambda x: x / np.where(np.abs(x) > 0, np.abs(x), 1)
sets, sats, total, used = [], set(), 0, 0
pace = Pace()
for a in sys.argv[3:]:
    path, sig = a.rsplit(":", 1)
    with pace.open(path) as f:
        g = f[sig + "/map"]
        pix, ref, fe = g["pix"][:], g["ref_id"][:], g["fe_utc0"][:]
        sat = g["catnum" if "catnum" in g else "prn"][:]
        plain = g["nplain"][:] if "nplain" in g else np.zeros(len(pix))
        c = read(g["dw" if kind == "stream" else "cw"], pace)
        s = read(g["dabs" if kind == "stream" else "cabs"], pace)
    total += len(pix)
    ks, ki = np.unique(np.stack([ref, fe], 1), axis=0, return_inverse=True)
    for j in range(len(ks)):
        e = np.flatnonzero((ki.ravel() == j) & (plain == 0))
        u, pi = np.unique(pix[e], return_inverse=True)
        if len(u) < NMIN:
            print("left out: %s set %s, %d pixels" % (sig, ks[j], len(u)))
            continue
        C = np.zeros((len(u), 128), np.complex128)
        A = np.zeros((len(u), 128))
        np.add.at(C, pi, np.nan_to_num(c[e]))
        np.add.at(A, pi, np.nan_to_num(s[e]))
        with np.errstate(all="ignore"):
            live = np.nanmedian(np.where(A > 0, np.abs(C), np.nan), 0)
            alive = live > 0.05 * np.nanmedian(live)
            U = np.where((np.abs(C) >= COH * A) & (A > 0) & alive, unit(C), 0)
        com = []
        for p in (slice(0, 64), slice(64, 128)):
            k = unit(U[:, p].sum(0))
            for _ in range(8):
                m = unit((U[:, p] * np.conj(k)).sum(1))
                k = unit((U[:, p] * np.conj(m)[:, None]).sum(0))
            U[:, p] *= np.conj(k)
            com.append(m)
        sets.append((u, U, alive, com))
        used += len(e)
        sats |= {(sig, int(x)) for x in sat[e]}
        print("%s set %d: %d entries, %d pixels" % (sig, j, len(e), len(u)))
    del c, s
if not sets:
    raise SystemExit("no set of entries with %d pixels" % NMIN)
sets.sort(key=lambda s: -len(s[0]))
pix = np.unique(np.concatenate([s[0] for s in sets]))
T = np.zeros((len(pix), 128), np.complex128)
first = {}
for n, (u, U, alive, com) in enumerate(sets):
    i = np.searchsorted(pix, u)
    if n:  # the constant shared by all Y inputs, from the 1.8-deg pixels both have
        q, v = pix[i] >> 6, unit(U[:, 64:].sum(1))
        a = {}
        for x, y in zip(q.tolist(), v.tolist()):
            a[x] = a.get(x, 0) + y
        both = [np.conj(first[x]) * y for x, y in a.items() if x in first]
        k = unit(np.sum(both)) if both else 1.0
        print(
            "set %d: shared Y constant %.0f deg over %d common pixels, coherence %.2f"
            % (
                n,
                np.degrees(np.angle(k)),
                len(both),
                abs(np.sum(both)) / max(np.sum(np.abs(both)), 1e-9),
            )
        )
        U[:, 64:] *= np.conj(k)
    else:
        for x, y in zip((pix[i] >> 6).tolist(), unit(U[:, 64:].sum(1)).tolist()):
            first[x] = first.get(x, 0) + y
    T[i] += U
U = unit(T)
np.savez(
    out,
    pix=pix,
    theta=angle(pix),
    U=U.astype(np.complex64),
    comx=unit(U[:, :64].sum(1)).astype(np.complex64),
    comy=unit(U[:, 64:].sum(1)).astype(np.complex64),
    alive=np.any([s[2] for s in sets], 0),
    sats=len(sats),
    entries=total,
    used=used,
)
print(
    out,
    "pixels",
    len(pix),
    "satellites",
    len(sats),
    "entries used %d of %d" % (used, total),
)
