#!/usr/bin/env python3
"""gw_clock.py DAY [GWROWS_site.npz] (12-17, dtv; KV: "run the GuoWang clocks from the last few nights"). GuoWang's satellite clocks as
the DRAO standalone sees them, from archived data only:
  carrier: the standalone's own accumulated phase per satellite (gwrows: adr, rhop at 1.92 MHz, adrarc), IF ramp removed, timed by the
           standalone's clock solution (gw_pass_fit.rx_clock, as sd_solve --site-clock fit);
  orbit + clock: each satellite's OWN broadcast (standalone/run/gw/decoded.jsonl, decoder guowang1202_nav.Ephemeris: position(), clock()),
           the issue whose arc (toe - 100 .. toe + 600 s) holds the sample; the shell (50 / 86) that fits the measured range rate.
y = phase range - geometric range + c x broadcast clock - troposphere, per sample. Then, over all satellites in view together:
one receiver term per 1.04-s record + one constant per pass, with (b) an ionosphere term per pass (thin-shell mapping x one
coefficient) and (c) also a rate per pass. Prints the scatter left by each, the per-pass rates (= each satellite clock's frequency
against its broadcast drift, relative to the ensemble), and the overlapping Allan deviation of one satellite against the ensemble."""
import calendar, glob, json, math, os, sys, time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
sys.path.insert(0, os.environ.get("GW_FEED_DIR", "/home/kvand/gnss/standalone-wt/scripts/gnss/site/standalone/gw/feed"))  # gw_pass_fit: the standalone's own, not in this tree
sys.path.insert(0, os.environ.get("GW_NAV_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "guowang")))  # this tree's copy; the standalone runs an identical one
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guowang1202_nav as gn  # noqa: E402  FIRST: gw_pass_fit puts the standalone checkout's copy on the path and would load that one
import gw_pass_fit as gpf  # noqa: E402
import gnss_ephemeris as eph  # noqa: E402
C = 299792458.0; FS = 1.92e6; REC = 1996800; GPST_FRAME0_NS = (1795132800 - 315964800 + 18) * 10 ** 9
SITE_LLH = (49.3204286, -119.6217542, 532.8)
day = sys.argv[1]; S = "/var/tmp/kvand-gwsite"
f = sys.argv[2] if len(sys.argv) > 2 else sorted(glob.glob("%s/x%s*/gwrows_site_gw_1202_%s.npz" % (S, day, day)), key=os.path.getmtime)[-1]
z = np.load(f); d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
# the standalone's FLEET-style carrier (fadr_dop_cycles at fadr_hop: nominal carrier stripped, slip-checked; what the chord-minus-
# standalone work uses), not its raw accumulator adr_cycles, which steps on 20 % of GuoWang seconds
ok = (z["el"] >= 10) & np.isfinite(z["dop"]) & (z["hop"] > 0)
t, prn, hop, adr, aarc, el, az = (z[k][ok] for k in ("t", "prn", "hop", "dop", "hop0", "el", "az"))
lam = C / 1202.025e6
# standalone clock -> GPST of each sample
# gw_pass_fit reads the standalone's GPS L5 and L2C rows of the whole day for its clock (GBs, off the NFS home): from the
# run directory this script was given, and paced like every other read here (RATE_MBPS, default 10)
RUN = os.environ.get("GNSS_STANDALONE_RUN", "/home/kvand/gnss/standalone/run"); RATE = float(os.environ.get("RATE_MBPS", "10")) * 1e6


class Paced:
    """open(path) for reading lines, at most RATE bytes a second"""
    def __init__(self, path, *a, **k):
        self.f, self.n, self.t0 = open(path, *a, **k), 0, time.time()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def __iter__(self):
        for l in self.f:
            self.n += len(l)
            if self.n % 65536 < len(l):
                time.sleep(max(0.0, self.n / RATE - (time.time() - self.t0)))
            yield l


gpf.OBS, gpf.open = RUN + "/obs", Paced
clk, _, _ = gpf.rx_clock(day, d0 - 300, d0 + 86400 + 300)
del gpf.open
segs = gpf.clock_segments({b: v for b, (v, n) in clk.items()} if clk and isinstance(next(iter(clk.values())), tuple) else clk)
ck_t = np.concatenate([(b + 0.5) * gpf.CLK_BIN_S for b, v in segs]); ck_ns = np.concatenate([v for b, v in segs])
inseg = np.zeros(len(t), bool)
for b, v in segs:
    inseg |= (t >= (b[0] + 0.5) * gpf.CLK_BIN_S) & (t <= (b[-1] + 0.5) * gpf.CLK_BIN_S)
t, prn, hop, adr, aarc, el, az = (v[inseg] for v in (t, prn, hop, adr, aarc, el, az))
cns = np.interp(t, ck_t, ck_ns)
tg = (-cns + (hop * 3125 // 6).astype(float) + ((hop * 3125) % 6) / 6.0) * 1e-9 + GPST_FRAME0_NS * 1e-9      # GPST s
o = np.lexsort((hop, aarc, prn)); t, prn, hop, adr, aarc, el, az, tg = (v[o] for v in (t, prn, hop, adr, aarc, el, az, tg))
F_IF = 0.0
rm = -lam * adr
print("%s: %s, %d samples >= 10 deg on %d codes; standalone IF ramp %.1f Hz; clock segments %d" % (day, f.split("/")[-2], len(t), len(np.unique(prn)), F_IF, len(segs)))
# broadcast: every page of the day (+- 15 min) per code
E = {}
with Paced(RUN + "/gw/decoded.jsonl") as fh:
    for l in fh:
        i = l.find('"t_unix"');
        if i < 0:
            continue
        tu = float(l[i + 10:].rstrip("}\n "))
        if tu < d0 - 900 or tu > d0 + 86400 + 900:
            continue
        r = json.loads(l)
        sf = gn.Subframe(index=0, sign=1, page=r["page"], sow=r["sow"], payload=np.frombuffer(r["payload"].encode(), np.uint8) - 48)
        for sh in gn.SHELL:
            E.setdefault((r["prn"], sh), gn.Ephemeris(shell=sh)).add(sf)
print("   decoded pages for %d codes" % len({k[0] for k in E}))
rx = np.array(eph._ecef_of_llh(*SITE_LLH)); sow = (tg - 14.0) % 604800.0
SX = np.full((len(t), 3), np.nan); y = np.full(len(t), np.nan); iss = np.full(len(t), -1, np.int64); shl = np.zeros(len(t), int); W = {}; pid = np.full(len(t), -1, np.int64); npass = 0
def model(e, w, s_rx):
    rho = 2.0e6
    for it in range(3):
        st = s_rx - rho / C; p = e.position(w, st); th = gn.OMEGA_E * rho / C
        ps = np.array([p[0] * math.cos(th) + p[1] * math.sin(th), -p[0] * math.sin(th) + p[1] * math.cos(th), p[2]]); rho = float(np.linalg.norm(ps - rx))
    return rho, e.clock(w, s_rx - rho / C), ps
cut = np.flatnonzero((np.diff(prn) != 0) | (np.diff(aarc) != 0) | (np.diff(tg) > 30)) + 1; PASS = []   # a code's accumulator arc can span several passes
for g in np.split(np.arange(len(t)), cut):
    if len(g) < 15:
        continue
    p = int(prn[g[0]]); cands = []
    for sh in gn.SHELL:
        e = E.get((p, sh))
        if e is None:
            continue
        yy = np.full(len(g), np.nan); ii = np.full(len(g), -1, np.int64); pp = np.full((len(g), 3), np.nan)
        for n, k in enumerate(g):
            toe = None
            for cand in (int(gn.Ephemeris.issue_of(sow[k])), int(gn.Ephemeris.issue_of(sow[k])) - 300):  # int: the issue is a key
                if e.complete(cand) and cand - 100 <= sow[k] <= cand + 600:
                    toe = cand; break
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
            rho, ck, pp[n] = model(e, w, sow[k]); yy[n] = rm[k] - rho + C * ck - 2.3 * math.exp(-SITE_LLH[2] / 8000.0) / math.sin(math.radians(el[k])); ii[n] = toe
        v = np.isfinite(yy)
        if v.sum() < 15:
            continue
        rate = float(np.median(np.diff(yy[v]) / np.maximum(np.diff(tg[g][v]), 1e-3)))      # a wrong shell or satellite leaves km/s .. m/s
        cands.append((rate, sh, yy, ii, g, pp))
    if cands:
        PASS.append(cands)
# the IF ramp estimate leaves one common rate (LEO Doppler does not average out of its median): take it from the passes
# themselves (the median over every candidate), then keep per pass the shell nearest it, within 3 m/s
r0 = float(np.median([c[0] for cs in PASS for c in cs]))
for cs in PASS:
    c = min(cs, key=lambda c_: abs(c_[0] - r0))
    if abs(c[0] - r0) < 3.0:
        y[c[4]] = c[2]; SX[c[4]] = c[5]; iss[c[4]] = c[3]; shl[c[4]] = c[1]; pid[c[4]] = npass; npass += 1
print("   common residual rate %.2f m/s (= %.1f Hz of IF ramp); candidate passes %d" % (r0, r0 / lam, len(PASS)))
v = np.isfinite(y)
y = y - r0 * (tg - tg[0])
print("   samples with a decoded broadcast arc that fits: %d of %d (%d passes of %d)" % (v.sum(), len(t), len(np.unique(np.column_stack([prn[v], aarc[v]]), axis=0)), len(cut) + 1))
np.savez(os.environ.get("GWOUT", "%s/clock/gwgrid_%s.npz" % (S, day)), t=tg[v], prn=prn[v], arc=pid[v], el=el[v], az=az[v], y=y[v], hop=hop[v], iss=iss[v], shell=shl[v], sx=SX[v])
