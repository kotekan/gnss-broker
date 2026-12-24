#!/usr/bin/env python3
"""CHORD's steered-beam carrier phase single-differenced against the site standalone (cx40, ~60 m away),
one chain, one window: per-epoch clock, per-arc float ambiguity, a 3-D baseline correction and a CHORD
epoch-tag offset (fixtures/abspos_1206/ddsolve.py's model with the site in place of IGS DRAO). What is
left per satellite is CHORD's beam phase (the steered sum's, i.e. the array mean beam's) minus the patch's
along each arc, plus noise: the pilot for absolute-phase beam maps.

    gnss_absrows_solve.py CHORD.npz SITE.npz --t0 HH:MM --t1 HH:MM --day YYYYMMDD [--decim 5] [--out PREFIX]
    (a step of gnss_absrows_day.py; was sd_solve.py. gnss_absrows_day.py gives it --site-clock-npz, --frame0, --site-break)

Inputs from sd_extract.py. Epochs are the site's (every satellite of a site record shares rec_hop).
Site GPST: gpst0_ns(t) from sa-mirror-clock.log (10-s lines, interpolated) + rec_hop * 3125/6 ns, exactly.
Site phase range = -lambda (adr_cycles + F_IF * rec_hop / 1.92 MHz): adr_cycles carries the IF ramp; any
error in F_IF is common to all satellites at an epoch and goes into the clock.
CHORD GPST: frame0 + fadr_hop * 5.12 us + 18 s; phase range = -lambda fadr_dop_cycles; interpolated
linearly onto site epochs within one fleet-ADR arc (rows <= 6 s apart).
Both: y = phase range - rho(x, t) + c dt_sat - tropo; SD = y_C - y_S.
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_ephemeris as eph  # noqa: E402

C = 299792458.0
FRAME0_C = 1796775648.000003890  # F-engine start 12-09 00:20:48Z (+3890 ns, as every start)
# CHORD samples this long after frame0 + hop x 5.12 us. INFERRED, not given: the median code residual of every CHORD chain,
# 12-07..12-14 over five F-engine starts (14.74-14.84 us). Possibly a CASPER FFT pipeline delay that frame0 leaves out;
# the F-engine team has it on their list. Replace with their number when it comes.
CHORD_CODE_DELAY_S = 14.74e-6
HOP_C = 16384 / 3.2e9
FS_S = 1.92e6
F_IF_E5A = 48550004.0  # site adr ramp at 1176.45 MHz (Hz), measured; other chains estimate their own
GPST_FRAME0_S = (1795132800 - 315964800 + 18) * 10**9  # site frame0 as GPST ns, before the receiver clock
CH_LLH = (49.31996774, -119.62262484, 532.53)  # abspos_1206 frame origin (the steering frame's)
SITE_LLH = (49.3204286, -119.6217542, 532.8)  # roof survey 12-09 (DRAO iono), ~1 m H / ~2 m U
BORE = (180.0, 62.70)

ap = argparse.ArgumentParser()
ap.add_argument("chord")
ap.add_argument("site")
ap.add_argument("--day", required=True)
ap.add_argument("--t0", required=True)
ap.add_argument("--t1", required=True)
ap.add_argument("--decim", type=int, default=5)
ap.add_argument("--decim-old", action="store_true", help="the old decimation (every n-th distinct hop) for comparison")
ap.add_argument("--elmin", type=float, default=15.0)
ap.add_argument("--cn0min", type=float, default=0.0)
ap.add_argument("--site-lock-min", type=float, default=0.5, help="12-22: drop site rows whose sign-wiping loop lock (sd_extract lock = "
                "adr_loop_lock: ~1 tracked, ~0.2 on noise) is below this and break the site arc across them; rows without the lock pass")
ap.add_argument("--site-cn0p-min", type=float, default=0.0, help="12-22: the same on the site's prompt C/N0 (sd_extract cn0p, dB-Hz); a row "
                "with no prompt C/N0 counts as below. 0 = off. For data-only codes whose rows carry no lock")
ap.add_argument("--site-break", default="", help="12-22: UTC windows T0/T1[,T0/T1...] (YYYY-MM-DDTHH:MM:SS or unix s) in which the site "
                "phase is not continuous although adr_arc is unchanged (a site broker restart: guowang 12-22 11:20:24Z): rows inside "
                "are dropped and every site arc is split there, whether or not a row falls inside")
ap.add_argument("--bore-veto", type=float, default=0.0, help="drop rows within this many deg of the pointing")
ap.add_argument("--site-denu", default="0,0,0", help="12-23: move the site antenna by this much (E,N,U metres) from SITE_LLH before the "
                "solve, e.g. -0.190,0.334,-0.391 = its phase centre as measured against IGS station DRAO (gwsite_1222/sd_drao.py)")
ap.add_argument("--clock-log", default="/home/kvand/gnss/standalone/run/runs/live/sa-mirror-clock.log")
ap.add_argument("--site-clock-npz", default="", help="with --site-clock fit: the receiver clock already made for the day "
                "(gnss_absrows_site_clock.py: t, ns), instead of reading the site's GPS rows here")
ap.add_argument("--clock-last-day", default="20261210", help="UTC day of the clock log's last line (the log carries no dates)")
ap.add_argument("--out", default="")
ap.add_argument("--no-tau", action="store_true", help="no CHORD epoch-tag offset column (trust both time tags)")
ap.add_argument("--site-tau-seg", action="store_true",
                help="one time-tag offset per site clock segment (split at the clock steps) instead of the single tau: the site "
                     "places sample 0 from its NTP host clock at every kotekan start (0.1-1 ms off GPS, never re-anchored), so each "
                     "restart puts the site rows on a new tag offset; its SD signature is range-rate x offset")
ap.add_argument("--site-clock", choices=["log", "fit"], default="log",
                help="log: sa-mirror-clock.log (to 12-10 18:44:56Z); fit: gw_pass_fit.rx_clock from the site's GPS L5/L2C code residuals (30-s bins)")
ap.add_argument("--gauge", default="", help="thinking's pol-gauge log dir (fixtures/pol_gauge/<node>): CHORD's fleet ADR back to the "
                "pol-0 convention, cyc - arg(w0)/2pi (direction-only phase; since 12-07 02:02Z the exported one is path dependent)")
ap.add_argument("--gauge-min-share", type=float, default=0.2)
ap.add_argument("--gauge-sign", type=float, default=-1.0, help="cyc += sign * arg/2pi (default -1 = thinking's convention; +1 = the A/B sign check)")
ap.add_argument("--abs-gauge", type=float, default=0.0, help="12-16: subtract k x the fleet's own gauge change D = (abs0 + fadr_cycles - abs) mod "
                "abs_mod (sd_extract gD), unwrapped per (prn, arc, hop0); rows without D dropped. 0 = off, 1 = full")
ap.add_argument("--gauge-weight", choices=["none", "share", "oneminus"], default="none", help="12-16 test: scale each row's gauge "
                "correction by the pol-0 share (share) or by 1 - share (oneminus), interpolated from the log")
ap.add_argument("--elem-share", default="", help="12-16: gate on the pol-0 power share from the element archive (tau/elem_share.py npz) "
                "instead of / as well as the gauge log; dropped rows break arcs like gauge gaps")
ap.add_argument("--elem-min-share", type=float, default=0.25)
ap.add_argument("--elem-inst", default="median", help="'median' over instances per 20-s bin, or one instance e.g. cx27/0")
ap.add_argument("--gauge-gate-only", action="store_true", help="the A/B control: keep exactly the rows (and gauge-gap arc breaks) "
                "that --gauge keeps, but do NOT apply its correction")
ap.add_argument("--bridge", action="store_true",
                help="keep an arc through (a) 'lonely' epoch pairs (< 3 satellites share the pair, an artefact of each site satellite "
                     "keeping its own record grid): slip-tested on the epoch-median-corrected step instead of broken; (b) gaps up to "
                     "--bridge-max s where neither receiver changed arc, no CHORD row was dropped by the pol-gauge mask in between, and "
                     "the step is < lambda/4")
ap.add_argument("--bridge-max", type=float, default=900.0)
ap.add_argument("--grid", action="store_true", help="CHORD from a gw_rows.py (v4+) extract at the fleet ADR's grid hops (the same hops on every "
                "satellite and chain): epochs are CHORD's grid hops (every --decim-th), the site is interpolated to them, so CHORD's "
                "time-base lurches sit in the per-epoch clock exactly")
ap.add_argument("--chord-delay", type=float, default=CHORD_CODE_DELAY_S, help="CHORD's true sample time minus its frame0 + hop tag (s); 0 for the old behaviour")
ap.add_argument("--frame0", type=float, default=0.0, help="CHORD F-engine start (unix s, integer part); default: by window start "
                "(1796775648 to 12-11 19:39:25Z, 1797017965 to 21:02:31Z, 1797022951 to 12-14 19:07:05Z, 1797275225 after)")
a = ap.parse_args()

day0 = datetime.strptime(a.day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
T0 = day0 + 3600 * int(a.t0[:2]) + 60 * int(a.t0[3:])
T1 = day0 + 3600 * int(a.t1[:2]) + 60 * int(a.t1[3:])
GPS_UTC = 18.0
if a.frame0:
    FRAME0_C = a.frame0 + 3.89e-6
else:
    FRAME0_C = (1796775648 if T0 < 1797017965 else 1797017965 if T0 < 1797022951 else 1797022951 if T0 < 1797275225 else 1797275225) + 3.89e-6
print("CHORD frame0 %.6f, sample delay %.2f us" % (FRAME0_C, 1e6 * a.chord_delay))


def ecef(lat, lon, h):
    return np.array(eph._ecef_of_llh(lat, lon, h))


def enu_axes(lat, lon):
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    so, co = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    return np.array([[-so, co, 0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])


def tropo(h, el):
    return 2.3 * math.exp(-h / 8000.0) / math.sin(math.radians(max(el, 3.0)))


# ---- site clock (lines HH:MM:SSZ, no date): dated backwards from the last line's day, a day per midnight wrap
if a.site_clock == "log":
    sod, gg = [], []
    for l in open(a.clock_log).read().splitlines():
        m = re.match(r"(\d\d):(\d\d):(\d\d)Z .*gpst0_ns (\d+)", l)
        if m:
            sod.append(3600 * int(m.group(1)) + 60 * int(m.group(2)) + int(m.group(3)))
            gg.append(int(m.group(4)))
    lastday = datetime.strptime(a.clock_last_day, "%Y%m%d").replace(tzinfo=timezone.utc).timestamp()
    dayoff = np.zeros(len(sod))
    for i in range(len(sod) - 2, -1, -1):
        dayoff[i] = dayoff[i + 1] - (1 if sod[i] > sod[i + 1] + 3600 else 0)
    ck_t = lastday + 86400.0 * dayoff + np.array(sod, float)
    ck_g = np.array(gg, np.int64)
if a.site_clock == "fit":
    if a.site_clock_npz:
        z_ = np.load(a.site_clock_npz)
        ck_t, ck_ns, nseg_ = z_["t"], z_["ns"], int(z_["nseg"])
    else:
        sys.path.insert(0, os.environ.get("GW_FEED_DIR", "/home/kvand/gnss/standalone-wt/scripts/gnss/site/standalone/gw/feed"))
        import gw_pass_fit as gpf
        clk, _, _ = gpf.rx_clock(a.day, T0 - 300, T1 + 300)
        segs = gpf.clock_segments({b: v for b, (v, n) in clk.items()} if clk and isinstance(next(iter(clk.values())), tuple) else clk)
        ck_t = np.concatenate([(b + 0.5) * gpf.CLK_BIN_S for b, v in segs])
        ck_ns = np.concatenate([v for b, v in segs]); nseg_ = len(segs)
    ck_g = (GPST_FRAME0_S - np.round(ck_ns)).astype(np.int64)
    # a gap between clock segments is a re-anchor: mark it as a step for the code below
    print("site clock from the fit: %d bins in %d segment(s)" % (len(ck_t), nseg_))
k = (ck_t >= T0 - 60) & (ck_t <= T1 + 60)
print("site clock: %d log lines in the window, clock %.3f .. %.3f us" % (k.sum(), (GPST_FRAME0_S - ck_g[k].max()) / 1e3, (GPST_FRAME0_S - ck_g[k].min()) / 1e3))
if k.sum() < 10:
    sys.exit("no site clock lines for the window")
ck_t, ck_g = ck_t[k], ck_g[k]
# the site's time base re-anchors in steps (sample drops, restarts): never interpolate across one
step = np.where((np.abs(np.diff(ck_g.astype(float))) > 2000.0) | (np.diff(ck_t) > 95.0))[0]  # > 2 us, or a gap
STEPS = [(ck_t[i], ck_t[i + 1]) for i in step]
STEPS_G = np.array([x1 - 315964800 + 18 for x0, x1 in STEPS])  # segment boundaries in GPST (obs times)
print("site clock steps:", ", ".join("%s-%s (%+.1f us)" % (datetime.fromtimestamp(x0, timezone.utc).strftime("%H:%M:%S"), datetime.fromtimestamp(x1, timezone.utc).strftime("%H:%M:%S"), (ck_g[i + 1] - ck_g[i]) / 1e3) for (x0, x1), i in zip(STEPS, step)) or "none")

# ---- ephemeris (read-only from the store)
doy = datetime.fromtimestamp(day0, timezone.utc).timetuple().tm_yday
BRDC = os.environ.get("GNSS_BRDC_DIR", os.path.expanduser("~/.cache/kotekan_gps"))   # the shared store, read only
recs = eph.parse_rinex_nav([f_ for f_ in ("%s/BRDC00WRD_%s_%s%03d0000_01D_MN.rnx.gz" % (BRDC, k_, a.day[:4], doy) for k_ in ("S", "R")) if os.path.exists(f_)])
CHAIN = os.path.basename(a.chord).replace("gwrows_", "", 1).split("_", 1)[1].rsplit("_", 1)[0]
SYS = {"gal": "E", "gps": "G", "bds": "C", "qzss": "J", "glo": "R"}[CHAIN.split("_")[0]]
print("chain %s, system %s, %d nav records" % (CHAIN, SYS, sum(len(v) for k_, v in recs.items() if k_[0] == SYS)))


def geom(prn, rx, lat, lon, tg):
    rl = recs.get((SYS, prn))
    if not rl:
        return None
    e = eph.best_eph(rl, tg)
    if e is None:
        return None
    rho = eph._range_m(e, rx, lat, lon, tg)
    pos, vel, clk = eph.sat_pos_clk(e, tg - rho / C)
    th = eph.OMEGA_E[SYS] * rho / C
    ps = np.array([pos[0] * math.cos(th) + pos[1] * math.sin(th), -pos[0] * math.sin(th) + pos[1] * math.cos(th), pos[2]])
    u = (ps - rx) / np.linalg.norm(ps - rx)
    return rho, clk, u, float(np.dot(np.array(vel), u))


xS = ecef(*SITE_LLH)
xC0 = ecef(*CH_LLH)
def _utc(x):
    """unix seconds of 'YYYY-MM-DDTHH:MM:SS' (UTC) or of a number"""
    try:
        return float(x)
    except ValueError:
        return datetime.strptime(x, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


RC = enu_axes(*CH_LLH[:2])
RS = enu_axes(*SITE_LLH[:2])
_sd = np.array([float(v_) for v_ in a.site_denu.split(",")])
if np.any(_sd != 0.0):
    xS = xS + RS.T @ _sd
    print("site antenna moved by (E, N, U) %s m from SITE_LLH" % _sd.tolist())
print("a-priori baseline site->CHORD ENU (m):", np.round(RC @ (xC0 - xS), 2))
gps_unix = eph.gpst_of_utc(T0) - T0  # GPST - unix over the window

# ---- site epochs
zs = dict(np.load(a.site))
# 12-22 (guowang): on a data-only code read with the sign-wiping loop the site keeps ONE adr_arc through a fade (and on
# satellites below the horizon), so noise is folded into the arc. Rows below the lock / prompt C/N0 gates are dropped
# and the site arc is broken across each of them: the phase after a fade is not tied to the phase before it.
lowS = np.zeros(len(zs["hop"]), bool)
if "lock" in zs and a.site_lock_min > 0:
    lowS |= np.isfinite(zs["lock"]) & (zs["lock"] < a.site_lock_min)
if "cn0p" in zs and a.site_cn0p_min > 0:
    lowS |= ~(zs["cn0p"] >= a.site_cn0p_min)
keys_ = [np.asarray(zs["arc"], np.int64)]
if lowS.any():
    o_ = np.lexsort((zs["hop"], zs["prn"]))
    seg_ = np.zeros(len(lowS), np.int64)
    seg_[o_] = np.cumsum(lowS[o_])  # counts on through the satellites: only its changes within one matter
    keys_.append(seg_)
# 12-22 (guowang): a site BROKER restart (kotekan kept running) leaves adr_arc unchanged while adr_cycles slips by tens to
# hundreds of cycles as the loops resettle. The window is given by hand (--site-break): rows inside are dropped and the
# site arc is split at it for every satellite, also where no row falls inside.
BRK = sorted(tuple(_utc(x_) for x_ in w_.split("/")) for w_ in a.site_break.split(",") if w_)
nbrk = 0
if BRK:
    assert all(len(w_) == 2 and w_[0] < w_[1] for w_ in BRK), "--site-break: T0/T1 with T0 < T1"
    inB = np.zeros(len(lowS), bool)
    for b0, b1 in BRK:
        inB |= (zs["t"] >= b0) & (zs["t"] <= b1)
    nbrk = int((inB & ~lowS).sum())
    lowS |= inB
    keys_.append(np.searchsorted(np.array([b1 for _, b1 in BRK]), zs["t"]).astype(np.int64))
    print("site breaks: %s; %d more rows dropped" % (", ".join("%s to %s" % tuple(
        datetime.fromtimestamp(x_, timezone.utc).strftime("%m-%d %H:%M:%S") for x_ in w_) for w_ in BRK), nbrk))
if len(keys_) > 1:
    zs["arc"] = np.unique(np.stack(keys_), axis=1, return_inverse=True)[1].reshape(-1)
print("site gates: %d of %d rows below (lock < %.2f on %d rows that carry it; prompt C/N0 < %.1f)" % (
    lowS.sum() - nbrk, len(lowS), a.site_lock_min, np.isfinite(zs["lock"]).sum() if "lock" in zs else 0, a.site_cn0p_min))
okS = ((zs["flags"] & 2) == 2) & ((zs["flags"] & 8) == 0) & (zs["t"] >= T0) & (zs["t"] < T1) & (zs["el"] >= a.elmin) & ~lowS
if a.cn0min > 0:
    okS &= zs["cn0"] >= a.cn0min
for x0, x1 in STEPS:
    okS &= ~((zs["t"] >= x0) & (zs["t"] <= x1))
# every --decim-th RECORD of each satellite: site records are 1996800 samples (1.04 s) and each satellite sits on its own
# 20-ms slot within one, so taking every n-th distinct hop sampled satellites irregularly and left most epoch pairs
# 'lonely' (< 3 satellites sharing both epochs) in the slip test. Selecting on the record index keeps every slot's
# satellites on common epochs.
REC = 1996800
uh = np.unique(zs["hop"][okS])
hops = uh[(uh // REC) % a.decim == 0] if not a.decim_old else uh[:: a.decim]
sel = okS & (np.isin(zs["hop"], hops) if not a.grid else True)
ns_int = (zs["hop"][sel] * 3125) // 6
ns_frac = ((zs["hop"][sel] * 3125) % 6) / 6.0
g0 = np.interp(zs["t"][sel], ck_t, (ck_g - ck_g[0]).astype(float)) + ck_g[0]  # ns, ~1 ns interpolation
tgS = ((g0 - float(GPST_FRAME0_S)) + ns_int.astype(float) + ns_frac) * 1e-9 + GPST_FRAME0_S * 1e-9
# the line above loses nothing that matters: g0 - GPST_FRAME0_S is the clock (~1e6 ns), ns_int ~2e15 ns is exact in float64 to 0.25 ns
lam = C / zs["fhz"][sel]
# the site's adr ramp: -F_IF + Doppler per hop; F_IF from the median rate over satellites (Doppler ~ +-kHz averages
# out; what is left is common to all satellites at an epoch and goes into the clock)
o_ = np.lexsort((zs["hop"][okS], zs["prn"][okS]))
h_, c_, p_, a_, f_ = zs["hop"][okS][o_], zs["cyc"][okS][o_], zs["prn"][okS][o_], zs["arc"][okS][o_], zs["fhz"][okS][o_]
same_ = (p_[1:] == p_[:-1]) & (a_[1:] == a_[:-1]) & (np.diff(h_) > 0)
rate_ = -(np.diff(c_)[same_] / np.diff(h_)[same_]) * FS_S
# GLONASS FDMA: every satellite has its own carrier, so its own IF. The ramp of a satellite is the chain's ramp plus
# its carrier's distance from the reference carrier, with the sign that makes the rates of all satellites agree.
F_REF = float(np.median(zs["fhz"][okS]))
df_ = (f_[1:] - F_REF)[same_]
SGN = 0.0
if np.ptp(zs["fhz"][okS]) > 1.0:
    mad_ = {s_: float(np.median(np.abs(rate_ - s_ * df_ - np.median(rate_ - s_ * df_)))) for s_ in (1.0, -1.0)}
    SGN = min(mad_, key=mad_.get)
    print("carriers differ by satellite (%.1f kHz span): ramp sign %+d, spread of the rates %.0f Hz (other sign %.0f Hz)" % (
        np.ptp(zs["fhz"][okS]) / 1e3, SGN, mad_[SGN], mad_[-SGN]))
F_IF = float(np.median(rate_ - SGN * df_))
print("site IF ramp %.1f Hz" % F_IF)
hop_ref = int(hops[0])  # the IF ramp from the window start: from frame0 it is ~1e13 m and costs float64 its mm
rhoS_meas = -lam * (zs["cyc"][sel] + (F_IF + SGN * (zs["fhz"][sel] - F_REF)) * (zs["hop"][sel] - hop_ref) / FS_S)
S = {}
cn0S = zs["cn0"][sel]
for i, (prn, tg, rm, arc, hop) in enumerate(zip(zs["prn"][sel], tgS, rhoS_meas, zs["arc"][sel], zs["hop"][sel])):
    S.setdefault(int(prn), []).append((tg, rm, int(arc), int(hop), lam[i], cn0S[i]))
print("site: %d epochs (every %d), %d rows, %d sats" % (len(hops), a.decim, sel.sum(), len(S)) if not a.grid else
      "site: %d rows (all, for interpolation), %d sats" % (sel.sum(), len(S)))

# ---- CHORD rows
zc = dict(np.load(a.chord))
GRID_HOPS = 96 * 2048  # fleetadr.GRID_HOPS
if a.grid:
    # one sample per (prn, arc, grid hop): phase = the grid snapshot's fadr_dop_cycles, the rest from the row that carried it
    g, r_ = zc["g_hop"], zc["g_row"]
    keepg = (g // GRID_HOPS) % a.decim == 0
    zc = dict(hop=g[keepg], prn=zc["g_prn"][keepg], cyc=zc["g_dop"][keepg], arc=zc["g_arc"][keepg], hop0=zc["hop0"][r_][keepg],
              cn0=zc["cn0k"][r_][keepg], el=zc["el"][r_][keepg], az=zc["az"][r_][keepg], flags=zc["flags"][r_][keepg],
              t=(FRAME0_C + g * HOP_C)[keepg], ninst=zc["ninst"][r_][keepg], nsil=zc["nsil"][r_][keepg], fhz=zc["fhz"][r_][keepg])
    print("CHORD grid: %d samples (every %d-th grid hop)" % (len(zc["hop"]), a.decim))
okC = ((zc["flags"] & 3) == 3) & ((zc["flags"] & 12) == 0) & (zc["nsil"] == 0) & (zc["t"] >= T0 - 30) & (zc["t"] < T1 + 30) & (zc["el"] >= a.elmin)
if a.cn0min > 0:
    okC &= zc["cn0"] >= a.cn0min
if a.bore_veto > 0:
    az, el = np.radians(zc["az"]), np.radians(zc["el"])
    bz = np.radians(BORE[1])
    cosd = np.sin(el) * np.sin(bz) + np.cos(el) * np.cos(bz) * np.cos(az - np.radians(BORE[0]))
    okC &= np.degrees(np.arccos(np.clip(cosd, -1, 1))) > a.bore_veto
tC = FRAME0_C + zc["hop"] * HOP_C + a.chord_delay + gps_unix
GDROP = {}
if a.gauge:
    gpath = os.path.join(a.gauge, "%s_%s.jsonl" % (CHAIN, a.day))
    G = {}
    for l in open(gpath):
        r = json.loads(l)
        for p_, (arg, share) in r["w"].items():
            G.setdefault(int(p_), []).append((r["t"], arg, share))
    tu = FRAME0_C + zc["hop"] * HOP_C  # unix
    corr = np.full(len(tu), np.nan)
    for p_, v in G.items():
        v = np.array(sorted(v))
        gt, garg, gsh = v[:, 0], np.unwrap(v[:, 1]), v[:, 2]
        m = (zc["prn"] == p_)
        if not m.any():
            continue
        j = np.clip(np.searchsorted(gt, tu[m]), 1, len(gt) - 1)
        near = (np.abs(gt[j] - tu[m]) <= 4.0) & (np.abs(gt[j - 1] - tu[m]) <= 4.0)
        f = (tu[m] - gt[j - 1]) / np.maximum(gt[j] - gt[j - 1], 1e-9)
        val = garg[j - 1] + f * (garg[j] - garg[j - 1])
        okg = near & (np.minimum(gsh[j], gsh[j - 1]) >= a.gauge_min_share)
        cc = np.full(m.sum(), np.nan)
        cc[okg] = val[okg] / (2 * np.pi)
        if a.gauge_weight != "none":
            shv = gsh[j - 1] + f * (gsh[j] - gsh[j - 1])
            cc[okg] *= (shv[okg] if a.gauge_weight == "share" else 1.0 - shv[okg])
        corr[m] = cc
    print("gauge %s: %d of %d gated CHORD rows corrected, the rest dropped (no log within 4 s or pol-0 share < %.2f)"
          % (gpath, int((okC & np.isfinite(corr)).sum()), int(okC.sum()), a.gauge_min_share))
    GDROP = {int(p_): np.sort(tC[okC & ~np.isfinite(corr) & (zc["prn"] == p_)]) for p_ in np.unique(zc["prn"][okC])}
    okC &= np.isfinite(corr)
    if a.gauge_gate_only:
        print("gauge: GATE ONLY (rows as --gauge, correction NOT applied)")
    else:
        zc["cyc"] = zc["cyc"] + a.gauge_sign * np.nan_to_num(corr)
if a.elem_share:
    E_ = np.load(a.elem_share)
    tu_ = FRAME0_C + zc["hop"] * HOP_C
    sh_row = np.full(len(tu_), np.nan)
    if a.elem_inst != "median":
        ii = int(np.flatnonzero(E_["insts"] == a.elem_inst)[0])
        km = E_["inst"] == ii
    else:
        km = np.ones(len(E_["t"]), bool)
    for p_ in np.unique(zc["prn"]):
        k = km & (E_["prn"] == p_)
        if not k.any():
            continue
        b_ = np.round(E_["t"][k] / 20.0).astype(np.int64); sv = E_["share"][k]
        o2 = np.lexsort((sv, b_)); bs, ss = b_[o2], sv[o2]
        st = np.flatnonzero(np.r_[True, bs[1:] != bs[:-1]]); cnt = np.diff(np.r_[st, len(bs)])
        med = 0.5 * (ss[st + (cnt - 1) // 2] + ss[st + cnt // 2])
        tb = bs[st] * 20.0
        m = zc["prn"] == p_
        j = np.clip(np.searchsorted(tb, tu_[m]), 1, len(tb) - 1)
        jn = np.where(np.abs(tb[j] - tu_[m]) < np.abs(tb[j - 1] - tu_[m]), j, j - 1)
        v = np.where(np.abs(tb[jn] - tu_[m]) <= 30.0, med[jn], np.nan)
        sh_row[m] = v
    oke = np.isfinite(sh_row) & (sh_row >= a.elem_min_share)
    print("elem share (%s, >= %.2f): %d of %d gated CHORD rows kept (no element row within 30 s: %d)"
          % (a.elem_inst, a.elem_min_share, int((okC & oke).sum()), int(okC.sum()), int((okC & ~np.isfinite(sh_row)).sum())))
    for p_ in np.unique(zc["prn"][okC]):
        dr = tC[okC & ~oke & (zc["prn"] == p_)]
        GDROP[int(p_)] = np.sort(np.concatenate([GDROP.get(int(p_), np.array([])), dr]))
    okC &= oke
if a.abs_gauge:
    gD, gm = zc["gD"], zc["gmod"]
    okD = np.isfinite(gD) & np.isfinite(gm)
    print("abs gauge (k=%g): %d of %d gated CHORD rows carry D" % (a.abs_gauge, int((okC & okD).sum()), int(okC.sum())))
    okC &= okD
    Du = np.zeros(len(gD))
    o_ = np.lexsort((zc["hop"], zc["hop0"], zc["arc"], zc["prn"]))
    o_ = o_[okD[o_]]
    kk = np.column_stack([zc["prn"][o_], zc["arc"][o_], zc["hop0"][o_]])
    cut = np.flatnonzero(np.any(np.diff(kk, axis=0) != 0, axis=1)) + 1
    for g_ in np.split(o_, cut):
        m_ = gm[g_]
        Du[g_] = np.unwrap(gD[g_] * 2 * np.pi / m_) * m_ / (2 * np.pi)
    zc["cyc"] = zc["cyc"] - a.abs_gauge * Du
print("CHORD: %d rows pass the gates" % okC.sum())



def gauge_between(prn, t0_, t1_):
    """did the pol-gauge mask drop a CHORD row of this satellite strictly between t0_ and t1_ (GPST)?"""
    g = GDROP.get(int(prn))
    if g is None or not len(g):
        return False
    k0 = np.searchsorted(g, t0_, side="right")
    return k0 < len(g) and g[k0] < t1_


# ---- single differences at site epochs
obs = []
SIGN_C = -1.0


def site_y(prn, tg, rmS):
    q = geom(prn, xS, SITE_LLH[0], SITE_LLH[1], tg)
    if q is None:
        return None
    rho, clk, u, rdot = q
    return rmS - rho + C * clk - tropo(SITE_LLH[2], math.degrees(math.asin((RS @ u)[2])))


if a.grid:
    for prn in sorted(S):
        m = okC & (zc["prn"] == prn)
        if not m.any():
            continue
        sv = sorted(S[prn])
        st = np.array([v[0] for v in sv])
        for i in np.where(m)[0]:
            tg = tC[i]
            kk = np.searchsorted(st, tg)
            if kk <= 0 or kk >= len(st) or st[kk] - st[kk - 1] > 2.5:
                continue
            s0, s1 = sv[kk - 1], sv[kk]
            if s0[2] != s1[2] or np.searchsorted(STEPS_G, s0[0]) != np.searchsorted(STEPS_G, s1[0]):
                continue
            y0, y1 = site_y(prn, s0[0], s0[1]), site_y(prn, s1[0], s1[1])
            q = geom(prn, xC0, CH_LLH[0], CH_LLH[1], tg)
            if y0 is None or y1 is None or q is None:
                continue
            w = (tg - s0[0]) / (s1[0] - s0[0])
            yS = y0 + w * (y1 - y0)
            rho, clk, u, rdot = q
            euc = RC @ u
            e_ = math.degrees(math.asin(euc[2]))
            yC = SIGN_C * zc["cyc"][i] * s0[4] - rho + C * clk - tropo(CH_LLH[2], e_)
            ak = (int(zc["arc"][i]), int(zc["hop0"][i]))
            obs.append((tg, prn, yC - yS, (prn, ak, s0[2], int(np.searchsorted(STEPS_G, tg))), e_, math.degrees(math.atan2(euc[0], euc[1])) % 360,
                        rdot, euc, int(zc["hop"][i]), s0[5], yC, yS, float(zc["cn0"][i])))
for prn in (sorted(S) if not a.grid else []):
    m = okC & (zc["prn"] == prn)
    if m.sum() < 2:
        continue
    idx = np.where(m)[0]
    idx = idx[np.argsort(tC[idx])]
    tt = tC[idx]
    for (tg, rmS, arcS, hopS, lamS, cnS) in S[prn]:
        kk = np.searchsorted(tt, tg)
        if kk <= 0 or kk >= len(tt) or tt[kk] - tt[kk - 1] > 6.0:
            continue
        i0, i1 = idx[kk - 1], idx[kk]
        ak = (int(zc["arc"][i0]), int(zc["hop0"][i0]))
        if ak != (int(zc["arc"][i1]), int(zc["hop0"][i1])):
            continue
        yv = []
        for i in (i0, i1):
            q = geom(prn, xC0, CH_LLH[0], CH_LLH[1], tC[i])
            if q is None:
                break
            rho, clk, u, rdot = q
            e_ = math.degrees(math.asin(float(np.dot(RC[2], u))))
            yv.append(SIGN_C * zc["cyc"][i] * lamS - rho + C * clk - tropo(CH_LLH[2], e_))
        if len(yv) < 2:
            continue
        w = (tg - tC[i0]) / (tC[i1] - tC[i0])
        yC = yv[0] + w * (yv[1] - yv[0])
        q = geom(prn, xS, SITE_LLH[0], SITE_LLH[1], tg)
        if q is None:
            continue
        rho, clk, u, rdot = q
        eu = RS @ u
        elS = math.degrees(math.asin(eu[2]))
        yS = rmS - rho + C * clk - tropo(SITE_LLH[2], elS)
        qc = geom(prn, xC0, CH_LLH[0], CH_LLH[1], tg)
        euc = RC @ qc[2]
        if os.environ.get("DBG") and abs(tg - float(os.environ["DBG"])) < 25 and prn in (3, 13):
            print("DBG E%02d tg %.3f  tC0 %.3f tC1 %.3f w %.3f  yC0 %.3f yC1 %.3f  yC %.3f  yS %.3f  SD %.3f" % (prn, tg % 86400, tC[i0] % 86400, tC[i1] % 86400, w, yv[0], yv[1], yC, yS, yC - yS))
        # the site segment joins the arc key: a site kotekan restart re-starts adr_arc (often at the same id) and its
        # counter, so one (prn, arcs) key across a restart would pre-centre two unrelated counters together
        obs.append((tg, prn, yC - yS, (prn, ak, arcS, int(np.searchsorted(STEPS_G, tg))), elS, math.degrees(math.atan2(euc[0], euc[1])) % 360, qc[3], euc, hopS, cnS, yC, yS,
                    float(zc["cn0"][i0] + w * (zc["cn0"][i1] - zc["cn0"][i0]))))
print("%d single differences" % len(obs))
if not obs:
    sys.exit(1)

# ---- arcs: CHORD arc x site arc, split at gaps > 120 s and at jumps > lambda/4 in the clock-removed time difference
obs.sort(key=lambda o: (o[1], o[0]))
tg_all = np.array([o[0] for o in obs])
sd = np.array([o[2] for o in obs])
hop_all = np.array([o[8] for o in obs])
ep_u, ep = np.unique(hop_all, return_inverse=True)
# pre-centre: each (satellite, CHORD arc, site arc)'s median out (arbitrary counter starts, up to ~1e8 m), then
# each epoch's median (the two clocks); the ambiguity and clock columns then fit small remainders
keys = {}
kid = np.array([keys.setdefault(o[3], len(keys)) for o in obs])
for j in range(len(keys)):
    m = kid == j
    sd[m] -= np.median(sd[m])
emed = np.array([np.median(sd[ep == j]) for j in range(len(ep_u))])
sd = sd - emed[ep]
pairs = {}
for i in range(1, len(obs)):
    if obs[i][1] == obs[i - 1][1] and obs[i][3] == obs[i - 1][3] and obs[i][0] - obs[i - 1][0] <= 120:
        pairs.setdefault((ep[i - 1], ep[i]), []).append(sd[i] - sd[i - 1])
dmed = {k_: float(np.median(v)) for k_, v in pairs.items() if len(v) >= 3}
LAM = C / float(np.median(zs["fhz"][sel]))
arc_id = np.zeros(len(obs), int)
aid, prev, causes = -1, None, {}
fix_prev = 0.0
fix = 0.0  # running half-cycle repair of the current arc (the site's Costas loop slips by lambda/2)
nfix = 0
REP = []  # (t, prn, k half cycles (0 = unrepaired jump), site cn0)
nodd = 0  # repairs by an odd number of half cycles (a 1/2-cycle slip); even = whole cycles
nbridge = {"gap": 0, "lonely": 0}
for i, o in enumerate(obs):
    why = None
    if prev is None or o[1] != obs[prev][1]:
        why = "sat"
    elif o[3] != obs[prev][3]:
        why = "arc"
    elif o[0] - obs[prev][0] > 120:
        gdrop = gauge_between(o[1], obs[prev][0], o[0])
        if a.bridge and not gdrop and o[0] - obs[prev][0] <= a.bridge_max and abs((sd[i] + fix) - sd[prev]) < LAM / 4:
            nbridge["gap"] += 1
        else:
            why = "gauge-gap" if gdrop else "gap"
    else:
        key = (ep[prev], ep[i])
        if key not in dmed and not a.bridge:
            why = "lonely"
        else:
            if key in dmed:
                jump = (sd[i] + fix) - sd[prev] - dmed[key]  # sd[prev] already carries its repair
            else:  # lonely: the epoch-median clock is already out of sd; test the bare step
                jump = (sd[i] + fix) - sd[prev]
                nbridge["lonely"] += 1
            if abs(jump) > LAM / 4:
                k_ = round(jump / (LAM / 2))
                if k_ != 0 and abs(k_) <= 8 and abs(jump - k_ * LAM / 2) < 0.1 * LAM:  # a bigger jump is no slip: break the arc
                    fix -= k_ * LAM / 2
                    nfix += 1
                    nodd += k_ % 2 != 0
                    REP.append((o[0], o[1], k_, o[9]))
                else:
                    why = "jump"
                    REP.append((o[0], o[1], 0, o[9]))
    if why:
        aid += 1
        causes[why] = causes.get(why, 0) + 1
        fix = 0.0
    fix_prev = fix
    sd[i] += fix
    arc_id[i] = aid
    prev = i
causes["half-cycle repairs"] = nfix
causes["of which odd (1/2-cycle)"] = int(nodd)
if a.bridge:
    causes["bridged"] = dict(nbridge)
if os.environ.get("JUMPSTAT"):
    dd = []
    for i in range(1, len(obs)):
        key = (ep[i - 1], ep[i])
        if obs[i][1] == obs[i - 1][1] and obs[i][3] == obs[i - 1][3] and key in dmed:
            dd.append((sd[i] - sd[i - 1]) - dmed[key])
    dd = np.array(dd)
    mad = 1.4826 * np.median(np.abs(dd))
    print("time-difference residual: robust sigma %.1f mm; |d| > lam/4: %d of %d; histogram of |d|/lam:" % (1e3 * mad, (np.abs(dd) > LAM / 4).sum(), len(dd)),
          np.histogram(np.abs(dd) / LAM, bins=[0, .1, .2, .3, .45, .55, .7, .9, 1.1, 2, 100])[0])
cnt = np.bincount(arc_id)
keep = cnt[arc_id] >= max(20, 600 // (a.decim * 1.04))  # >= ~10 min
E = np.array([o[7] for o in obs])
RDOT = np.array([o[6] for o in obs])
# site clock segment per observation (obs times are GPST; STEPS are unix UTC)
SEG = np.searchsorted(STEPS_G, tg_all)
EL = np.array([o[4] for o in obs])
AZ = np.array([o[5] for o in obs])
print("arcs %d, kept %d (>= 10 min), %d SDs; breaks %s" % (aid + 1, len(set(arc_id[keep])), keep.sum(), causes))


def solve(keep):
    ii = np.where(keep)[0]
    eps_u, epi = np.unique(ep[ii], return_inverse=True)
    arc_u, ari = np.unique(arc_id[ii], return_inverse=True)
    ne, na, n = len(eps_u), len(arc_u), len(ii)
    w = np.sin(np.radians(EL[ii]))
    rows = np.arange(n)
    if a.site_tau_seg:
        segs_ = np.unique(SEG[ii])
        G = np.column_stack([-E[ii, 0], -E[ii, 1], -E[ii, 2]] + [RDOT[ii] * (SEG[ii] == k_) for k_ in segs_])
        reg_g = np.r_[np.zeros(3), 1e-9 * np.ones(len(segs_))]
    else:
        G = np.column_stack([-E[ii, 0], -E[ii, 1], -E[ii, 2], RDOT[ii] * (0.0 if a.no_tau else 1.0)])
        reg_g = np.r_[np.zeros(3), 1e-9 if not a.no_tau else 1.0]
    ng = G.shape[1]
    A = sp.hstack([sp.csr_matrix(G), sp.csr_matrix((np.ones(n), (rows, epi)), shape=(n, ne)),
                   sp.csr_matrix((np.ones(n), (rows, ari)), shape=(n, na))]).tocsr()
    N = (A.T @ sp.diags(w) @ A).tocsc() + sp.diags(np.r_[reg_g, 1e-9 * np.ones(ne + na)])
    x = spl.spsolve(N, A.T @ (w * sd[ii]))
    res = sd[ii] - A @ x
    s0 = math.sqrt(np.sum(w * res ** 2) / max(1, n - ng - ne - na))
    Ng = np.zeros((ng, ng))
    for j in range(ng):
        e_ = np.zeros(N.shape[0])
        e_[j] = 1.0
        Ng[:, j] = spl.spsolve(N, e_)[:ng]
    clk = x[ng:ng + ne]
    return x[:ng], np.sqrt(np.diag(Ng)) * s0, s0, res, ii, eps_u, clk


for it in range(5):
    xg, sg, s0, res, ii, eps_u, clk = solve(keep)
    bad = np.abs(res) > 5 * max(s0, 0.003) / np.sin(np.radians(EL[ii]))
    print("iter %d: n %d, sigma0 %.1f mm, dENU %s m, tau %s us, outliers %d" % (it, len(ii), 1e3 * s0, np.round(xg[:3], 3),
          " ".join("%.1f+-%.1f" % (1e6 * v, 1e6 * e) for v, e in zip(xg[3:], sg[3:])), bad.sum()))
    if not bad.any():
        break
    keep[ii[bad]] = False

bu = np.array([math.cos(math.radians(BORE[1])) * math.sin(math.radians(BORE[0])), math.cos(math.radians(BORE[1])) * math.cos(math.radians(BORE[0])), math.sin(math.radians(BORE[1]))])
sep = np.degrees(np.arccos(np.clip(E[ii] @ bu, -1, 1)))
print("residual rms by angle from the pointing (mm):", " ".join("%d-%d: %.1f (%d)" % (lo, hi, 1e3 * np.sqrt(np.mean(res[(sep >= lo) & (sep < hi)] ** 2)), ((sep >= lo) & (sep < hi)).sum())
                                                            for lo, hi in ((0, 10), (10, 30), (30, 50), (50, 70), (70, 90), (90, 120)) if ((sep >= lo) & (sep < hi)).sum() > 10))
cl = clk - np.median(clk)
tep = np.array([tg_all[ii][np.where(np.unique(ep[ii], return_inverse=True)[1] == j)[0][0]] for j in range(len(eps_u))])
o = np.argsort(tep)
dcl = np.diff(cl[o]) / np.maximum(np.diff(tep[o]), 1e-9)
print("clock (CHORD - site): span %.3f m, rate median %.1f mm/s, rate rms %.1f mm/s" % (np.ptp(cl), 1e3 * np.median(dcl), 1e3 * np.std(dcl)))
out = dict(n_sd=int(len(ii)), n_arcs=int(len(set(arc_id[ii]))), n_sats=int(len(set(np.array([o_[1] for o_ in obs])[ii]))), sigma0_m=s0,
           dENU_m=xg[:3].tolist(), sig_ENU_m=sg[:3].tolist(), tau_s=[float(v) for v in xg[3:]], sig_tau_s=[float(v) for v in sg[3:]], window=[a.t0, a.t1], day=a.day)
print(json.dumps(out))
if a.out:
    json.dump(out, open(a.out + ".json", "w"), indent=1)
    np.savez(a.out + "_res.npz", res=res, el=EL[ii], az=AZ[ii], sep=sep, prn=np.array([o_[1] for o_ in obs])[ii], t=tg_all[ii], arc=arc_id[ii],
             E=E[ii], rdot=RDOT[ii], clk_t=tep[o], clk=cl[o],
             # the kept single differences (pre-centred, slip-repaired) for a joint sky fit (sd_map.py)
             sd=sd[ii], ep=ep[ii], dENU=xg[:3],
             # 12-17 (clock product): the epoch medians taken out of sd before the solve, per row and per kept epoch, so
             # emed + the solve's clock is the CHORD - site carrier clock (metres, up to one constant)
             emed=emed[ep[ii]], clk_raw=(emed[eps_u] + clk)[o],
             rep=np.array(REP, float).reshape(-1, 4), cn0_all=np.array([o_[9] for o_ in obs], float),
             # each receiver's own term (y = phase range - rho + c dt_sat - tropo, un-centred, no slip repair) for per-receiver checks
             yC=np.array([o_[10] for o_ in obs])[ii], yS=np.array([o_[11] for o_ in obs])[ii],
             # 12-21: each receiver's C/N0 (dB-Hz) at the kept rows, for the amplitude of a complex map
             cn0S=np.array([o_[9] for o_ in obs], float)[ii], cn0C=np.array([o_[12] for o_ in obs], float)[ii])
