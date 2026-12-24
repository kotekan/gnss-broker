#!/usr/bin/env python3
"""grid_xs.py CHAIN DAY OUT.npz UNIX0   (as grid_x.py; env STEP_S grid step, default 1 s; UNIX1 end; RATE_MBPS read cap)
grid_x.py CHAIN DAY OUT.npz UNIX0   (12-22, dtv) the standalone's fleet carrier on the 1-s grid common to every chain (fadr_g_hist:
hop, dop cycles), every 10th grid hop, obs rows after UNIX0; el/az/t interpolated to the grid hop from the rows of the same arc."""
import json, os, sys
import numpy as np
c, day, out, t0 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
STEP = int(os.environ.get("STEP_S", "1")); RATE = float(os.environ.get("RATE_MBPS", "10")) * 1e6; T1 = float(os.environ.get("UNIX1", "9e18"))   # grid step (s), read cap, end time
p = os.environ.get("GNSS_STANDALONE_RUN", "/home/kvand/gnss/standalone/run") + "/obs/%s_%s.jsonl" % (c, day); fh = open(p, "rb"); lo, hi = 0, os.path.getsize(p)
while hi - lo > 1 << 20:                      # rows are in time order: seek
    m = (lo + hi) // 2; fh.seek(m); fh.readline(); l = fh.readline()
    if not l or json.loads(l)["t"] >= t0: hi = m
    else: lo = m
fh.seek(lo); fh.readline(); G = {}; R = {}; fhz = 0; SEG = {}
import time as _t
_t0 = _t.time(); _n = 0
for l in fh:
    _n += len(l)
    if _n % 4096 < len(l): _t.sleep(max(0.0, _n / RATE - (_t.time() - _t0)))   # at most 25 MB/s off NFS home
    try: r = json.loads(l)
    except Exception: continue
    if r.get("t", 0) > T1: break
    if r.get("t", 0) < t0 or r.get("noise_probe") or r.get("carr_resid_src") != "fadr" or r.get("el") is None: continue
    if r.get("adr_loop_lock") is not None and r["adr_loop_lock"] < 0.5: continue
    # the arc counter starts from 1 again when the site broker restarts AND when a satellite has been away for 30 s (the
    # broker forgets it), so (code, arc) can be two arcs with two constants (12-23 16:45Z: code 288, arc 1 before and
    # after a restart). fadr_hop0, the arc's first hop, is in every row and changes at every break: that is the arc here.
    # A row without it (older files): a gap of over 30 s in a (code, arc) starts a new arc.
    if r.get("fadr_hop0") is not None:
        k = (r["prn"], int(r["fadr_hop0"]))
    else:
        k0 = (r["prn"], r["fadr_arc"]); sg = SEG.get(k0, (0, r["t"]))
        SEG[k0] = (sg[0] + (r["t"] - sg[1] > 30), r["t"])
        k = (r["prn"], r["fadr_arc"] + 100000 * SEG[k0][0])
    fhz = r["carrier_hz"]; R.setdefault(k, []).append((r["fadr_hop"], r["t"], r["el"], r["az"]))
    for e in r.get("fadr_g_hist") or []:
        if e[0] % (1920000 * STEP) == 0 and e[1] is not None: G.setdefault(k, {})[e[0]] = e[1]
rows = []
for k, g in G.items():
    a = np.array(sorted(set(R[k])), float); h = np.array(sorted(g)); h = h[(h >= a[0, 0] - 2e7) & (h <= a[-1, 0] + 2e7)]
    if len(a) < 5 or not len(h): continue
    u = np.unwrap(np.radians(a[:, 3])); f = lambda v: np.interp(h, a[:, 0], v)
    rows.append(np.column_stack([np.full(len(h), k[0]), np.full(len(h), k[1]), h, [g[x] for x in h], f(a[:, 1]), f(a[:, 2]), np.degrees(f(u)) % 360]))
z = np.concatenate(rows); np.savez(out, prn=z[:, 0].astype(int), hop0=z[:, 1].astype(np.int64), hop=z[:, 2].astype(np.int64), dop=z[:, 3], t=z[:, 4], el=z[:, 5], az=z[:, 6], fhz=fhz)
print(c, len(z), "grid samples", len(G), "arcs")
