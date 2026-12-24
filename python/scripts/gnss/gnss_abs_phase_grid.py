#!/usr/bin/env python3
"""gnss_abs_phase_grid.py OUT.npz PIECE [PIECE ...]   (12-23, dtv) the stream's phase series in the layout of
gwsite_1222/grid_xc.py, so that gw_chord_model.py and gw_fine_c.py (the patch map against the gold map) take it as they
took the tracking rows' carrier. hop = n_mid / 16384 (whole); dop = the windows joined (rec_phase.connect, modulo half
a cycle) less the nominal 1202.025 MHz, which is 48081/128000 cycle per sample exactly; da = 0 (the stream's sum is the
X sum itself); hop0 = the first hop of the joined arc. Left out: windows without a fit, from the squares, with a slope
over 200 ns (the code loop off), within 8 deg of the pointing."""
import sys
import numpy as np
import h5py
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_rec_phase as rp  # noqa: E402
FN = 1202.025e6
C = {}
for p in sys.argv[2:]:
    with h5py.File(p, "r") as h:
        if "gw_1202" not in h or "series" not in h["gw_1202"]:
            continue
        s = h["gw_1202"]["series"]
        for x in ("catnum", "prn", "n_mid", "fs", "phi", "freq", "rate", "tau", "mode", "u", "nhalf", "bore_deg", "t", "snr", "fe_utc0", "ref_id"):
            C.setdefault(x, []).append(s[x][:])
c = {x: np.concatenate(v) for x, v in C.items()}
ok = ((c["mode"] & 5) == 0) & (np.abs(c["tau"]) < 2e-7) & (c["bore_deg"] > 8)
print("%d windows, %d kept" % (len(ok), ok.sum()))
out = {x: [] for x in ("prn", "cat", "hop0", "hop", "dop", "t", "el", "az", "cn0", "ninst", "nav", "da")}
narc = 0
for cat in np.unique(c["catnum"][ok]):
    k = np.flatnonzero(ok & (c["catnum"] == cat))
    k = k[np.argsort(c["n_mid"][k])]
    n, fs = c["n_mid"][k], float(c["fs"][k[0]])
    # the Doppler phase: less the nominal carrier, exactly
    pd = (c["phi"][k] - ((n % 128000) * 48081 % 128000) / 128000.0) % 1.0
    ph, arc, miss = rp.connect(n, fs, pd, c["freq"][k] - FN, c["rate"][k], period=0.5)
    arc = arc + np.cumsum(np.r_[0, (np.diff(c["ref_id"][k]) != 0) | (np.diff(c["fe_utc0"][k]) != 0)])  # never across a new model or start
    assert (n % 16384 == 0).all()
    hop = n // 16384
    u = c["u"][k].astype(float)
    for a in np.unique(arc):
        m = arc == a
        if m.sum() < 15:
            continue
        narc += 1
        out["prn"].append(c["prn"][k][m]); out["cat"].append(np.full(m.sum(), cat)); out["hop0"].append(np.full(m.sum(), hop[m][0]))
        out["hop"].append(hop[m]); out["dop"].append(ph[m] - ph[m][0]); out["t"].append(c["t"][k][m])
        out["el"].append(np.degrees(np.arcsin(np.clip(u[m, 2], -1, 1)))); out["az"].append(np.degrees(np.arctan2(u[m, 0], u[m, 1])) % 360)
        out["cn0"].append(20 * np.log10(np.maximum(c["snr"][k][m], 1e-9))); out["ninst"].append(c["nhalf"][k][m].astype(float))
        out["nav"].append(np.ones(m.sum())); out["da"].append(np.zeros(m.sum()))
z = {x: np.concatenate(v) for x, v in out.items()}
np.savez(sys.argv[1], prn=z["prn"].astype(int), cat=z["cat"].astype(int), hop0=z["hop0"].astype(np.int64), hop=z["hop"].astype(np.int64), dop=z["dop"], t=z["t"], el=z["el"], az=z["az"],
         cn0=z["cn0"], ninst=z["ninst"], nav=z["nav"], da=z["da"], names="{}")
print("%d grid samples in %d arcs of %d satellites; hop modulo 196608: %s" % (len(z["hop"]), narc, len(np.unique(z["cat"])), np.unique(z["hop"] % 196608)[:4]))
