#!/usr/bin/env python3
"""gnss_abs_chord_model.py DAY GRID.npz OUT.npz   (12-22, dtv) CHORD's own GuoWang carrier (grid_xc.py) against each satellite's OWN
broadcast orbit and clock: y = phase range - geometric range + c x broadcast clock - troposphere, per grid hop. No standalone
data enters except its archive of decoded broadcast pages (standalone/run/gw/decoded.jsonl), which stands in for an archive
CHORD does not keep. As gw_clock_grid_o.py for the standalone, with:
  time     = F-engine start + hop x 5.12 us + 14.74 us (the inferred CHORD sampling delay, gw_gridr.py), in integer ns;
  position = the CHORD steering reference of the CHORD-minus-standalone work (gw_gridr.py X_C0 + dENU).
CHORD's time base still lurches (rate steps common to every satellite): left in y, taken out later as one unknown per grid hop.
env: F0 (unix s of the F-engine start, 1797796781), F0FRAC (3.89e-6), DELAY (14.74e-6), ELMIN (10), RATE_MBPS (25)."""
import calendar
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("GW_NAV_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "guowang")))  # this tree's copy; the standalone runs an identical one
import guowang1202_nav as gn  # noqa: E402

env = os.environ.get
C = 299792458.0
LAM = C / 1202.025e6
F0, F0FRAC, DELAY, ELMIN = int(env("F0", "1797796781")), float(env("F0FRAC", "3.89e-6")), float(env("DELAY", "14.74e-6")), float(env("ELMIN", "10"))
RATE = float(env("RATE_MBPS", "25")) * 1e6
W_C = (49.3199845, -119.62262691, 528.4)
X_C0 = (49.31996774, -119.62262484, 532.53)
DENU = np.array([0.17, -0.38, 0.44])


def ecef(lat, lon, h):
    a_, f = 6378137.0, 1 / 298.257223563
    e2 = f * (2 - f)
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    N = a_ / math.sqrt(1 - e2 * sl * sl)
    return np.array([(N + h) * cl * math.cos(math.radians(lon)), (N + h) * cl * math.sin(math.radians(lon)), (N * (1 - e2) + h) * sl])


def enu_axes(lat, lon):
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    so, co = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    return np.array([[-so, co, 0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


day = sys.argv[1]
z = np.load(sys.argv[2])
d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
ok = (z["el"] >= ELMIN) & np.isfinite(z["dop"]) & (z["hop"] > 0)
prn, cat, hop0, hop, dop, el, az, cn0, ninst, da = (z[k][ok] for k in ("prn", "cat", "hop0", "hop", "dop", "el", "az", "cn0", "ninst", "da"))
o = np.lexsort((hop, hop0, cat, prn))
prn, cat, hop0, hop, dop, el, az, cn0, ninst, da = (v[o] for v in (prn, cat, hop0, hop, dop, el, az, cn0, ninst, da))
# reception time in integer ns of GPST; seconds of the BDT week as a float (resolution 1e-10 s)
gns = (F0 - 315964800 + 18) * 10**9 + int(round((F0FRAC + DELAY) * 1e9)) + hop.astype(object) * 5120
sow = np.array([((g - 14 * 10**9) % (604800 * 10**9)) / 1e9 for g in gns])
tg = np.array([g / 1e9 for g in gns])
rm = -LAM * dop
print("%s: %d grid samples >= %.0f deg on %d codes / %d satellites" % (day, len(hop), ELMIN, len(np.unique(prn)), len(np.unique(cat))), flush=True)
E = {}
n_ = 0
t_ = time.time()
with open(os.environ.get("GNSS_STANDALONE_RUN", "/home/kvand/gnss/standalone/run") + "/gw/decoded.jsonl") as fh:
    for l in fh:
        n_ += len(l)
        if n_ % 65536 < len(l):
            time.sleep(max(0.0, n_ / RATE - (time.time() - t_)))
        i = l.find('"t_unix"')
        if i < 0:
            continue
        tu = float(l[i + 10:].rstrip("}\n "))
        if tu < d0 - 900 or tu > d0 + 86400 + 900:
            continue
        r = json.loads(l)
        sf = gn.Subframe(index=0, sign=1, page=r["page"], sow=r["sow"], payload=np.frombuffer(r["payload"].encode(), np.uint8) - 48)
        for sh in gn.SHELL:
            E.setdefault((r["prn"], sh), gn.Ephemeris(shell=sh)).add(sf)
print("   decoded pages for %d codes" % len({k[0] for k in E}), flush=True)
rx = ecef(*X_C0) + enu_axes(*W_C[:2]).T @ DENU
hgt = X_C0[2] + DENU[2]
SX = np.full((len(hop), 3), np.nan)
y = np.full(len(hop), np.nan)
iss = np.full(len(hop), -1, np.int64)
shl = np.zeros(len(hop), int)
pid = np.full(len(hop), -1, np.int64)
W = {}
npass = 0


def model(e, w, s_rx):
    rho = 2.0e6
    for it in range(3):
        st = s_rx - rho / C
        p = e.position(w, st)
        th = gn.OMEGA_E * rho / C
        ps = np.array([p[0] * math.cos(th) + p[1] * math.sin(th), -p[0] * math.sin(th) + p[1] * math.cos(th), p[2]])
        rho = float(np.linalg.norm(ps - rx))
    return rho, e.clock(w, s_rx - rho / C), ps


cut = np.flatnonzero((np.diff(prn) != 0) | (np.diff(cat) != 0) | (np.diff(hop0) != 0) | (np.diff(tg) > 30)) + 1
PASS = []
for g in np.split(np.arange(len(hop)), cut):
    if len(g) < 15:
        continue
    p = int(prn[g[0]])
    cands = []
    for sh in gn.SHELL:
        e = E.get((p, sh))
        if e is None:
            continue
        yy = np.full(len(g), np.nan)
        ii = np.full(len(g), -1, np.int64)
        pp = np.full((len(g), 3), np.nan)
        for n, k in enumerate(g):
            toe = None
            for cand in (int(gn.Ephemeris.issue_of(sow[k])), int(gn.Ephemeris.issue_of(sow[k])) - 300):  # int: the issue is a key
                if e.complete(cand) and cand - 100 <= sow[k] <= cand + 600:
                    toe = cand
                    break
            if toe is None:
                continue
            if (p, sh, toe) not in W:
                try:
                    W[(p, sh, toe)] = e.words(toe)
                except Exception:
                    W[(p, sh, toe)] = None
            w = W[(p, sh, toe)]
            if w is None:
                continue
            rho, ck, pp[n] = model(e, w, sow[k])
            yy[n] = rm[k] - rho + C * ck - 2.3 * math.exp(-hgt / 8000.0) / math.sin(math.radians(el[k]))
            ii[n] = toe
        v = np.isfinite(yy)
        if v.sum() < 15:
            continue
        rate = float(np.median(np.diff(yy[v]) / np.maximum(np.diff(tg[g][v]), 1e-3)))  # a wrong shell or satellite leaves km/s .. m/s
        cands.append((rate, sh, yy, ii, g, pp))
    if cands:
        PASS.append(cands)
r0 = float(np.median([c[0] for cs in PASS for c in cs]))
rates = []
for cs in PASS:
    c = min(cs, key=lambda c_: abs(c_[0] - r0))
    rates.append(c[0] - r0)
    if abs(c[0] - r0) < 3.0:
        y[c[4]] = c[2]
        SX[c[4]] = c[5]
        iss[c[4]] = c[3]
        shl[c[4]] = c[1]
        pid[c[4]] = npass
        npass += 1
rates = np.array(rates)
print("   common residual rate %.3f m/s; candidate passes %d of %d pieces, kept %d (rate within 3 m/s); |rate - common| median %.3f m/s, 90 %% %.3f m/s" % (
    r0, len(PASS), len(cut) + 1, npass, np.median(np.abs(rates)), np.percentile(np.abs(rates), 90)), flush=True)
v = np.isfinite(y)
y = y - r0 * (tg - tg[0])
# direction from the model itself, at the grid hop's own time (the rows' az / el interpolated to the grid hop differ from it
# by 0.07 deg in the median, 0.15 deg at 90 %, on 12-21: small, but the model's is the one tied to the sample's time)
RC = enu_axes(*X_C0[:2])
enu = (SX - rx) @ RC.T
el_row, az_row = el.copy(), az.copy()
el = np.where(v, np.degrees(np.arcsin(enu[:, 2] / np.linalg.norm(enu, axis=1))), el_row)
az = np.where(v, np.degrees(np.arctan2(enu[:, 0], enu[:, 1])) % 360.0, az_row)
dd = np.hypot(el - el_row, ((az - az_row + 180) % 360 - 180) * np.cos(np.radians(el)))[v]
print("   direction from the model against the rows' az / el: median %.2f deg apart, 90 %% %.2f deg" % (np.median(dd), np.percentile(dd, 90)))
print("   samples with a decoded broadcast arc that fits: %d of %d" % (v.sum(), len(hop)))
# the pol-0 series y0 = y + lam da, continuous along each run of samples that have da (gaps <= 6 s): da is known modulo one
# cycle and the fleet carrier in y has its own half- and whole-cycle steps, which da undoes modulo a cycle; so each increment
# of y0 is taken modulo lam about the local rate of y (the median of the 11 increments around it, which no single step moves)
y0 = np.full(len(y), np.nan)
arc0 = np.full(len(y), -1, np.int64)
n0 = nfix = 0
for a_ in range(npass):
    j = np.flatnonzero((pid == a_) & v & np.isfinite(da))
    if len(j) < 15:
        continue
    for q in np.split(j, np.flatnonzero(np.diff(tg[j]) > 6.0) + 1):
        if len(q) < 15:
            continue
        dt = np.diff(tg[q])
        rate = np.diff(y[q]) / dt
        med = np.array([np.median(rate[max(0, i - 5):i + 6]) for i in range(len(rate))])
        d = np.diff(y[q] + LAM * da[q])
        k_ = np.round((d - med * dt) / LAM)
        nfix += int((np.abs(np.diff(y[q]) - med * dt) > 0.2 * LAM).sum())
        y0[q] = y[q[0]] + LAM * da[q[0]] + np.r_[0.0, np.cumsum(d - LAM * k_)]
        arc0[q] = n0
        n0 += 1
print("   pol-0 series: %d samples in %d continuous runs (of %d with the model); increments where the fleet carrier itself stepped by > 0.2 cycle: %d" % (np.isfinite(y0).sum(), n0, v.sum(), nfix))
np.savez(sys.argv[3], t=tg[v], hop=hop[v], prn=prn[v], cat=cat[v], arc=pid[v], el=el[v], az=az[v], el_row=el_row[v], az_row=az_row[v], y=y[v], y0=y0[v], arc0=arc0[v], da=da[v], cn0=cn0[v], ninst=ninst[v], iss=iss[v], shell=shl[v], sx=SX[v])
print("MODEL DONE")
