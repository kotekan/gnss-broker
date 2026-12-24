#!/usr/bin/env python3
"""gnss_abs_h5.py IN.npz OUT.h5 DAY PRIOR.npz   (12-24, dtv) the day record of abs_gw.py as an h5 day file like the other products:
attrs version, day, source_commit, product, signal, prior_file, prior_sha256; every array of the npz as a dataset of the same name under
/gw_1202 (zeta complex64; texts as attrs of the group). Read with h5py: h["gw_1202/zeta"][:] etc."""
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
os.replace(tmp, out)
