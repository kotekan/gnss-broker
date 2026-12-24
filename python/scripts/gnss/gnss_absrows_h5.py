#!/usr/bin/env python3
"""gnss_absrows_h5.py PREFIX OUT.h5 DAY SIGNAL   (a step of gnss_absrows_day.py)

The day record of one chain's array-against-standalone solve (gnss_absrows_solve.py --out PREFIX: PREFIX.json and
PREFIX_res.npz) as an h5 day file like the other products. Attrs: version, day, product "abs", signal, method "rows"
(from the trackers' rows; gw_1202's abs file is made from the 10-ms stream and has zeta instead), source_commit, and what
the solve says of itself (samples, arcs, satellites, sigma0_m, the baseline correction dENU_m, window, site_breaks).

/<signal>: one entry per kept single difference, in time order per arc:
  t      GPS seconds;  prn;  el, az (deg, at CHORD);  arc (an id per pair of carrier arcs: the solve gave each a constant)
  res_m  CHORD's steered-sum phase minus the standalone's, as range in metres, after the clock of each epoch, the constant
         of each arc and the baseline correction. It is the array beam's phase along the track up to ONE CONSTANT PER ARC
         (and the standalone antenna's own pattern, a few mm): compare or add arcs only after levelling them, as a map
         solve over days does.
  clk_t, clk_m   the CHORD-minus-standalone carrier clock per epoch (metres, up to one constant)
/<signal>/hp: the same samples summed per (prn, nside-256 NESTED pixel of the horizon frame, as cplx and abs gw_1202):
  n, res_sum_m, res_sq_sum_m2 (metres, so chains of different wavelength add), arcs = how many arcs touched the entry."""
import json
import os
import subprocess
import sys

import h5py
import healpy as hp
import numpy as np

VERSION = 1
NSIDE = 256
prefix, out, day, signal = sys.argv[1:5]
here = os.path.dirname(os.path.abspath(__file__))
try:
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
except Exception:
    commit = "unversioned"
j = json.load(open(prefix + ".json"))
z = np.load(prefix + "_res.npz")
o = np.lexsort((z["t"], z["arc"]))
tmp = out + ".tmp"
with h5py.File(tmp, "w") as h:
    h.attrs.update(version=VERSION, day=day, product="abs", signal=signal, program="gnss_absrows_day", method="rows", source_commit=commit,
                   samples=int(j["n_sd"]), arcs=int(j["n_arcs"]), satellites=int(j["n_sats"]), sigma0_m=float(j["sigma0_m"]),
                   dENU_m=np.array(j["dENU_m"], float), window=" ".join(j["window"]),
                   site_breaks=os.environ.get("ABSROWS_SITE_BREAK", ""), freeze_minutes=float(os.environ.get("ABSROWS_FREEZE_MIN", "nan")),
                   rows_from=os.environ.get("ABSROWS_ROWS_FROM", ""))
    g = h.create_group(signal)
    g.attrs["doc"] = __doc__
    kw = dict(compression="gzip", compression_opts=4, shuffle=True)
    for k, v in (("t", z["t"][o]), ("prn", z["prn"][o].astype(np.int32)), ("el", z["el"][o].astype(np.float32)),
                 ("az", z["az"][o].astype(np.float32)), ("arc", z["arc"][o].astype(np.int32)), ("res_m", z["res"][o].astype(np.float32)),
                 ("clk_t", z["clk_t"]), ("clk_m", z["clk_raw"])):
        g.create_dataset(k, data=v, **kw)
    pix = hp.ang2pix(NSIDE, np.radians(90 - z["el"]), np.radians(z["az"]), nest=True)
    ent, inv = np.unique(np.column_stack([z["prn"].astype(np.int64), pix.astype(np.int64)]), axis=0, return_inverse=True)
    inv = inv.ravel()
    n = len(ent)
    pa = np.unique(np.column_stack([inv, z["arc"].astype(np.int64)]), axis=0)
    hg = g.create_group("hp")
    hg.attrs.update(nside=NSIDE, ordering="NESTED")
    for k, v in (("prn", ent[:, 0].astype(np.int32)), ("pix", ent[:, 1].astype(np.int32)), ("n", np.bincount(inv, minlength=n).astype(np.int32)),
                 ("res_sum_m", np.bincount(inv, z["res"], n)), ("res_sq_sum_m2", np.bincount(inv, z["res"] ** 2, n)),
                 ("arcs", np.bincount(pa[:, 0], minlength=n).astype(np.int32))):
        hg.create_dataset(k, data=v, **kw)
os.replace(tmp, out)
print("ABSROWS %s %s: %d samples, %d arcs, %d satellites, sigma0 %.1f mm -> %s (%d bytes)" % (
    day, signal, j["n_sd"], j["n_arcs"], j["n_sats"], 1e3 * j["sigma0_m"], out, os.path.getsize(out)))
