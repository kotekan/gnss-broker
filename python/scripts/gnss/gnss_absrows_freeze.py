#!/usr/bin/env python3
"""gnss_absrows_freeze.py DAY WORKDIR CHAIN...   (a step of gnss_absrows_day.py; was geo_freeze_mask.py, 12-16, dtv)

The nodes' shared-model transit freeze from GEOMETRY. Rule (thinking, int25 gnssRecordChain.cpp:2381): armed while the
nearest-to-boresight satellite, pooled over ALL constellations, is < elem_shared_freeze_deg 2; the hold runs 60 s past the
last arming; then the pol EMA relaxes with tau ~3 s (pad POST s). BRDC on the 1-min grid (gnss_beam_cube.Geometry),
interpolated as ENU vectors to a 2-s grid. Reads WORKDIR/x/chord_<chain>_<day>.npz (gnss_absrows_extract.py), writes
WORKDIR/xm/chord_<chain>_<day>.npz = the rows outside the windows, and WORKDIR/xm/freeze_windows.npy.
    env POST (15), DEG (2.0), HOLD (60)
"""
import calendar
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_beam_cube as bc  # noqa: E402

BORE = (180.0, 62.70)
day, W = sys.argv[1], sys.argv[2]
POST, DEG, HOLD = float(os.environ.get("POST", 15)), float(os.environ.get("DEG", 2.0)), float(os.environ.get("HOLD", 60))
d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))

# -- closest satellite to the boresight, every 2 s -------------------------------------------------------------------
geom = bc.Geometry(d0, DEG, bore=BORE, guowang_veto=False)
mins = np.arange(d0 // 60 - 2, (d0 + 86400) // 60 + 3)
tm = mins * 60 + 30.0
vec = {}
for i, m in enumerate(mins):
    for key, v in geom._minute(int(m)).items():
        if not v or v.get("el") is None:
            continue
        el, az = np.radians(v["el"]), np.radians(v["az"])
        vec.setdefault(key, np.full((len(mins), 3), np.nan))[i] = (np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el))
ab, eb = np.radians(BORE[0]), np.radians(BORE[1])
b = np.array([np.cos(eb) * np.sin(ab), np.cos(eb) * np.cos(ab), np.sin(eb)])
tg = np.arange(d0 - 120, d0 + 86400 + 120, 2.0)
best = np.full(len(tg), 180.0)
who = np.array([""] * len(tg), dtype=object)
for key, V in vec.items():
    ok = np.isfinite(V[:, 0])
    if ok.sum() < 2:
        continue
    # interpolate only between consecutive valid minutes
    v = np.column_stack([np.interp(tg, tm[ok], V[ok, k], left=np.nan, right=np.nan) for k in range(3)])
    v /= np.linalg.norm(v, axis=1)[:, None]
    sep = np.degrees(np.arccos(np.clip(v @ b, -1, 1)))
    sep[~np.isfinite(sep) | (v[:, 2] <= 0)] = 180.0
    m = sep < best
    best[m] = sep[m]
    who[m] = "%s%d" % key
armed = best < DEG
wins = []
i = 0
while i < len(tg):
    if armed[i]:
        j = i
        while j + 1 < len(tg) and armed[j + 1]:
            j += 1
        wins.append([tg[i] - 2.0, tg[j] + HOLD + POST, float(best[i:j + 1].min()), who[i + int(np.argmin(best[i:j + 1]))]])
        i = j + 1
    else:
        i += 1
merged = []
for w in wins:
    if merged and w[0] <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], w[1])
        if w[2] < merged[-1][2]:
            merged[-1][2:] = w[2:]
    else:
        merged.append(list(w))
print("%s: %d geometric freeze windows (closest < %.1f deg, +%.0f s hold, +%.0f s pad), %.0f min in all" % (day, len(merged), DEG, HOLD, POST, sum(w[1] - w[0] for w in merged) / 60))


def cover(ws, t):
    m = np.zeros(len(t), bool)
    for w in ws:
        m |= (t >= w[0]) & (t <= w[1])
    return m


os.makedirs(W + "/xm", exist_ok=True)
np.save(W + "/xm/freeze_windows.npy", np.array([w[:2] for w in merged], float).reshape(-1, 2))
for chain in sys.argv[3:]:
    z = dict(np.load("%s/x/chord_%s_%s.npz" % (W, chain, day)))
    bad = cover(merged, z["t"])
    np.savez("%s/xm/chord_%s_%s.npz" % (W, chain, day), **{k: v[~bad] for k, v in z.items()})
    print("%s %s: %.1f%% of the CHORD rows dropped" % (day, chain, 100 * bad.mean()))
