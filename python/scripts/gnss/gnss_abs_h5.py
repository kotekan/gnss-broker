#!/usr/bin/env python3
"""gnss_abs_h5.py IN.npz OUT.h5 DAY PRIOR.npz   (12-24, dtv) the day record of abs_gw.py as an h5 day file like the other products:
attrs version, day, source_commit, product, signal, prior_file, prior_sha256; every array of the npz as a dataset of the same name under
/gw_1202 (zeta complex64; texts as attrs of the group). Read with h5py: h["gw_1202/zeta"][:] etc. /gw_1202/hp holds the same
samples summed per (catnum, prn, nside-256 NESTED pixel): see its attr doc."""
import os, subprocess, sys
import numpy as np
import h5py
VERSION = 1
src, out, day, prior = sys.argv[1:5]
import hashlib
prior_sha = hashlib.sha256(open(prior, "rb").read()).hexdigest()
here = os.path.dirname(os.path.abspath(__file__))
try:
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
except Exception:
    commit = "unversioned"
z = np.load(src, allow_pickle=True)
tmp = out + ".tmp"
with h5py.File(tmp, "w") as h:
    h.attrs["prior_file"], h.attrs["prior_sha256"] = os.path.basename(prior), prior_sha
    h.attrs["version"], h.attrs["day"], h.attrs["source_commit"], h.attrs["product"], h.attrs["signal"] = VERSION, day, commit, "abs", "gw_1202"
    h.attrs["program"], h.attrs["method"] = "gnss_abs_day", "stream"   # the other chains' abs files: gnss_absrows_day, "rows"
    # which kind of solve made the series: "none" = no sky-cell unknowns (the day product since 12-24), else their size and hold
    h.attrs["solve_cells"] = str(z["solve_cells"]) if "solve_cells" in z.files else "2 deg cells held to the prior with sigma 0.03 m"
    # which kind of solve made the series: "none" = no sky-cell unknowns (the day product since 12-24), else their size and hold
    h.attrs["solve_cells"] = str(z["solve_cells"]) if "solve_cells" in z.files else "2 deg cells held to the prior with sigma 0.03 m"
    g = h.create_group("gw_1202")
    for k in z.files:
        v = z[k]
        if v.dtype.kind in "USO" or v.ndim == 0:
            g.attrs[k] = str(v) if v.dtype.kind in "USO" else v[()]
        else:
            g.create_dataset(k, data=v, compression="gzip", compression_opts=4, shuffle=True)
    # The record binned on the sky, for adding days and bands without touching the samples (KV 12-24): one entry per
    # (catalogue number, code, nside-256 NESTED pixel of the horizon frame, as in the cplx product).
    import healpy as hp
    NSIDE = 256
    lev, zeta, prior = z["level"], z["zeta"].astype(np.complex128), z["prior"]
    pix = hp.ang2pix(NSIDE, np.radians(90 - z["el"]), np.radians(z["az"]), nest=True)
    key = np.column_stack([z["cat"].astype(np.int64), z["prn"].astype(np.int64), pix.astype(np.int64)])
    ent, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    one = lev == 1
    dep = one & np.isfinite(prior)
    dz = np.where(dep, zeta * np.exp(-2j * np.pi * np.where(dep, prior, 0.0)), 0)
    zz = np.where(one, zeta, 0)
    cnt = lambda m: np.bincount(inv, m.astype(float), len(ent)).astype(np.int32)
    csum = lambda v: np.bincount(inv, v.real, len(ent)) + 1j * np.bincount(inv, v.imag, len(ent))
    hg = g.create_group("hp")
    hg.attrs.update(nside=NSIDE, ordering="NESTED", doc=(
        "the samples of this file summed per entry (catnum, prn, pix); pix = healpy.ang2pix(256, 90 deg - el, az, nest=True). "
        "zsum = SUM zeta over the n1 samples of level 1 (pieces levelled to the prior: these add over days, bands and "
        "satellites); dsum = SUM zeta x conj(exp(2 pi i prior)) over the nd of them that have a prior value = the day's "
        "departure from the prior map, arg(dsum) x lam / (2 pi) metres; n0 = samples of level 0 (their zeta has a "
        "constant of its own per piece and is not summed). Every sample has weight 1."))
    for k, v in (("catnum", ent[:, 0]), ("prn", ent[:, 1].astype(np.int32)), ("pix", ent[:, 2].astype(np.int32)),
                 ("n1", cnt(one)), ("zsum", csum(zz)), ("nd", cnt(dep)), ("dsum", csum(dz)), ("n0", cnt(lev == 0))):
        hg.create_dataset(k, data=v, compression="gzip", compression_opts=4, shuffle=True)
os.replace(tmp, out)
