#!/usr/bin/env python3
"""Geometry-free slant TEC on CHORD, paired at exact fleet-ADR grid hops.

    gnss_tec_chord.py --since-h 7 --out /tmp/tec_chord
    gnss_tec_chord.py --pair gal_e5a:gal_e6 --pair gps_l5:gps_l2c --since-h 7 --out /tmp/tec

Emits <out>_series.npz with exactly the columns gnss_tec_movie.py reads
(t, sys, prn, arc, tecu, az, el), plus <out>_arcs.json and <out>_tec.png.

Design constraints of the CHORD data:
  * The two bands are read at the same integer hop, never interpolated onto each other's row
    epochs: `adr_cycles` is one instance's accumulator stamped by record count, so the epoch
    it implies is off by ~0.1 s rms, and a full-carrier ADR turns that into c*dt ~ 3e7 m.
  * No common mode is removed in rate. CHORD has one F-engine clock for every band, so the
    inter-band term is a constant (a hardware delay) that goes with the arc mean; removing a
    rate would subtract real ionosphere.
  * `fadr_arc` is already the continuous arc: it ends only where an increment could not be
    accounted for. Joint arcs are further cut at gaps and steps (--max-gap-s, --step-m).
Everything downstream (gnss_tec_movie.py, the IONEX leveling) reads this tool's output.

The pairing key is `fadr_g_hop`, not `fadr_hop`. Both are exact, but a chain's records land on
multiples of its own record length, so two chains' `fadr_hop` values are generally different
hops. `fadr_g_hop` is the fleet grid (fleetadr.GRID_HOPS = 96*2048 ~ 1.0066 s), a hop every
chain lands on: the only epochs at which two bands pair with no interpolation.

Output is relative slant TEC: each joint arc has its own mean removed, so it carries the arc's
shape, not an absolute. The two constants it cannot see are the satellite DCB and the
receiver's inter-band delay for that pair. Absolute TEC needs leveling onto the code-gf arc
mean plus those DCBs; `gnss_tec_movie.py --ionex` levels each arc onto a GIM (IONEX) instead.
"""
import argparse
import collections
import json
import math
import os
import sys

C = 299792458.0
K = 40.308e16  # m^3/s^2/TECU
GRID_HOPS = 96 * 2048  # fleetadr.GRID_HOPS
GRID_SECONDS = 1.006632  # wall seconds per GRID_HOPS: the grid cadence

# Carrier centres, Hz; must match GNSS_CHAIN_RF in scripts/gnss/site/stack_components.sh.
FREQ = {
    "gps_l5": 1176.45e6,
    "gps_l2c": 1227.60e6,
    "gal_e5a": 1176.45e6,
    "gal_e5b": 1207.14e6,
    "gal_e6": 1278.75e6,
    "bds_b2a": 1176.45e6,
    "bds_b2b": 1207.14e6,
    "bds_b3i": 1268.52e6,
    "glo_l3oc": 1202.025e6,
    "glo_l2oc": 1248.06e6,
    "bds_b1i": 1561.098e6,
    "gps_l1ca": 1575.42e6,
    "gal_e1c": 1575.42e6,
    "bds_b1c": 1575.42e6,
    "gps_l1c": 1575.42e6,
    # GLONASS FDMA: the k = 0 centres; each satellite sits k x FDMA_STEP[band] off (freq_hz).
    "glo_l1of": 1602.0e6,
    "glo_l2of": 1246.0e6,
}
# The FDMA bands' frequency-channel spacing. A satellite's own carrier is FREQ + k x step, with
# its k from the chains table (config/gnss_fleet_chord.yaml, the slot@k lists the nodes track
# by); the observables rows carry the k = 0 centre only.
FDMA_STEP = {"glo_l1of": 562.5e3, "glo_l2of": 437.5e3}
_FDMA_K = {}


def fdma_k(band):
    """{prn: k} of FDMA band `band` from its chains-table row; {} for a CDMA band."""
    if band not in FDMA_STEP:
        return {}
    if band not in _FDMA_K:
        conf = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"
        )
        if conf not in sys.path:
            sys.path.insert(0, conf)
        import gnss_chain_table

        row = next(r for r in gnss_chain_table.load() if r.key == band)
        _FDMA_K[band] = {
            int(p.partition("@")[0]): int(p.partition("@")[2])
            for p in str(row.prns).split(",")
            if "@" in p
        }
    return _FDMA_K[band]


def freq_hz(band, prn):
    """Satellite `prn`'s carrier on `band`, Hz: FREQ for CDMA, FREQ + k x FDMA_STEP for FDMA, or
    None for an FDMA satellite with no k in the chains table."""
    if band not in FDMA_STEP:
        return FREQ[band]
    k = fdma_k(band).get(prn)
    return None if k is None else FREQ[band] + k * FDMA_STEP[band]


SYSOF = {"gps": "G", "gal": "E", "bds": "C", "glo": "R"}
# Default pairs. Galileo: E5a x E1C (0.129 m/TECU), both pilots, the widest lever on the fleet.
# Since 2026-12-06 (E5a x E6 before): against the IGS station DRAO's own carrier arcs on
# 12-02..12-04 its shape error was 0.75-0.87 TECU rms where E5a x E6 (0.0447 m/TECU) read
# 2.0-2.15, because the band-to-band carrier wander is ~0.1 m in every pair and divides by the
# lever (fixtures/tec_1205). gal_e1c observables start 2026-11-12: pass --pair gal_e5a:gal_e6
# for an earlier day, since a missing band file is fatal here. BeiDou and GPS keep
# B2a x B3I (0.0407) and L5 x L2C (0.0237) until their L1 pilots (bds_b1c, gps_l1c: on the
# fleet since 2026-12-06) have a night against DRAO; pass --pair bds_b2a:bds_b1c,
# gps_l5:gps_l1c, bds_b2a:bds_b1i or gps_l5:gps_l1ca for the wide levers now. Each pair
# carries its own receiver constant, which the per-arc mean removes. GLONASS: L1OF x L2OF
# (0.1026 m/TECU at k = 0, every satellite; glo_l1of since 2026-12-10 16:37Z), each satellite at
# its own pair of carriers (freq_hz), or L3OC x L2OC (0.0202, the K slots only): pass
# --pair glo_l2of:glo_l1of (lower frequency first, as the others) or --pair glo_l3oc:glo_l2oc.
DEFAULT_PAIRS = ["gal_e5a:gal_e1c", "bds_b2a:bds_b3i", "gps_l5:gps_l2c"]
# The default since 2026-12-19 (KV): the best pair each satellite has, per satellite and
# epoch (--per-sat). In each system, in this order, a pair takes the grid hops of a satellite
# that no pair before it holds in a kept arc. Against DRAO on 2026-12-17/18 (shape rms TECU at
# el >= 30): E5a x E1C 0.19-0.28; L5 x L1 C/A 0.26-0.29, but L5 is on GPS IIF and III only,
# and L2C x L1 C/A (0.40) adds the IIR-M satellites; L2OF x L1OF 0.29 where the reference
# receiver supplies the bits; L3OC x L2OC 1.9-2.4, the last resort. BeiDou (no truth at DRAO):
# B2a x B1I is BeiDou-3 only, B3I x B1I (1-s noise 0.012 TECU) adds BeiDou-2. E5a x E6 for a
# Galileo satellite without an E1C arc. Each arc's "pair" in _arcs.json says which it is.
BEST_PAIRS = [
    "gal_e5a:gal_e1c",
    "gal_e5a:gal_e6",
    "gps_l5:gps_l1ca",
    "gps_l2c:gps_l1ca",
    "bds_b2a:bds_b1i",
    "bds_b3i:bds_b1i",
    "glo_l2of:glo_l1of",
    "glo_l3oc:glo_l2oc",
]
# Data chains folded on the squares with no bit source (fleetadr): their coherent C/N0 is taken
# across unwiped bits and reads ~27 dB under the prompt, so the cn0_kcoh gate alone drops a
# lit satellite. On 2026-12-18 02-13Z, above 10 deg, it dropped 7.6 % of gps_l1ca rows and
# 13.5 % of bds_b1i rows (prompt C/N0 p50 43 dB-Hz), against 0.7 % on gps_l5. A row of these
# also passes on the prompt C/N0 with the fleet present (#270).
PROMPT_GATED = ("gps_l1ca", "bds_b1i", "sbas_l1")


def load(path, since_s, cn0_min, prompt_min=None):
    """One band's file -> ({prn: {g_hop: (g_dop_cycles, arc, t, az, el)}}, rows, kept), with
    arc = (fadr_arc, fadr_hop0). prompt_min: a row whose cn0_kcoh fails the gate is still
    kept if its cn0_prompt_dbhz >= prompt_min with fleet_present (None: kcoh only)."""
    out = collections.defaultdict(dict)
    n = kept = 0
    with open(path) as fh:
        for line in fh:
            if len(line) < 50:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            n += 1
            if d["t"] < since_s:
                continue
            gh, gc = d.get("fadr_g_hop"), d.get("fadr_g_dop_cycles")
            if not gh or gc is None:
                continue
            # C/N0 gate on the coherent estimator: a dead PRN still exports a fleet ADR (built
            # from commanded Doppler plus a residual that is pure noise when nothing is locked),
            # and it reads as tens of TECU per minute of "ionosphere".
            cn = d.get("cn0_kcoh_dbhz")
            if cn is None or cn < cn0_min:
                cp = d.get("cn0_prompt_dbhz")
                if prompt_min is None or cp is None or cp < prompt_min:
                    continue
                if not d.get("fleet_present"):
                    continue
            # The arc key is (fadr_arc, fadr_hop0), never fadr_arc alone. FleetAdr forgets a
            # satellite absent for 30 s and its arc counter restarts, so "arc 1" before and
            # after a dropout are two accumulators with unrelated origins; keyed on the id
            # alone they would pair as one arc with a 1e5 TECU step at the join. hop0 is the
            # arc's first hop and changes with every break.
            arc = (d.get("fadr_arc"), d.get("fadr_hop0"))
            out[d["prn"]][gh] = (gc, arc, d["t"], d.get("az"), d.get("el"))
            kept += 1
            # The row also carries the last few grid hops (fadr_g_hist, fleetadr.GRID_KEEP).
            # Rows come once per combiner emit, not once per grid hop, so fadr_g_hop alone
            # misses hops, each chain different ones, and a band pair would share only part of
            # the grid. A grid hop carries the same snapshot whichever row reported it, so the
            # first one stored wins.
            for e in d.get("fadr_g_hist") or []:
                h, a = e[0], e[1]
                if h == gh or h in out[d["prn"]]:
                    continue
                # Dated from the row's `t` (its emit epoch), one grid cadence further back per
                # hop. az/el move ~0.01 deg over that span, far below anything the pairing or
                # the mapping function resolves.
                out[d["prn"]][h] = (
                    a,
                    arc,
                    d["t"] - (gh - h) / GRID_HOPS * GRID_SECONDS,
                    d.get("az"),
                    d.get("el"),
                )
                kept += 1
    return out, n, kept


def half_cycle_match(step_m, a, la, b, lb, tol_m, bands=None, kmax=4):
    """(band, k, k half wavelengths in m) for the best k = 1..kmax half-cycle multiple of
    either band (of those in `bands`, if given) within tol_m of step_m (m, positive), or
    None."""
    cand = [
        (abs(step_m - k * lam / 2.0), nm, k, k * lam / 2.0)
        for nm, lam in ((a, la), (b, lb))
        if bands is None or nm in bands
        for k in range(1, kmax + 1)
    ]
    if not cand:
        return None
    best = min(cand)
    return None if best[0] > tol_m else best[1:]


# --closure-repair: the pilot bands of one system whose carriers are checked against each
# other. With four, a step in one band is identified (which band, how large) by the others.
CLOSURE_BANDS = {"gal": ["gal_e5a", "gal_e5b", "gal_e6", "gal_e1c"]}


def closure_basis(freqs):
    """G (3 x 4): column k is a unit step of band k in three coordinates of the four
    lambda_k * adr_k that are free of range (orthogonal to (1, 1, 1, 1)):
      rows 0-1  the closure plane, free of the ionosphere too (orthogonal to 1 / f^2): the
                bands' own carrier terms alone;
      row 2     the ionosphere's direction (1 / f^2 less its mean, unit norm): the sky moves
                this coordinate and no other, and smoothly.
    Every column has norm sqrt(3) / 2 and the four are 109.5 deg apart, so one band's step
    cannot pass for another's. In the closure plane alone Galileo's E6 and E1C are 18 deg
    apart and E1C keeps 0.28 of its step: 95 % of an E1C step's energy looks like sky.
    """
    import numpy as np

    u = np.array([1.0 / f**2 for f in freqs])
    w = u - u.mean()
    w = w / np.linalg.norm(w)
    _, _, vt = np.linalg.svd(np.stack([np.full(4, 0.5), w]))
    return np.vstack([vt[2:], w[None, :]])


def closure_attribute(d, G, floor_m=0.010, frac=0.25, sep=2.5):
    """Which single band's excursion explains the trajectory d (n x 3, m: the three
    closure_basis coordinates through an event, less their course before it)? Returns
    (band index, the band's excursion at each of the n hops, m), or None.

    Band k predicts d(t) = s(t) * G[:, k]. Its fit is accepted when the rms left over is
    small (floor_m, or frac of the trajectory's rms) and the next band leaves sep times
    more. floor_m is the background's size: between events the coordinates still move
    ~5 mm a minute each (a beam phase pattern that repeats with the satellite's track,
    fixtures/tec_1205/repeat_cmp.py), and a tighter fit declines half the events."""
    fits = []
    for k in range(4):
        g = G[:, k]
        s = (d @ g) / float(g @ g)
        fits.append((math.sqrt(float(((d - s[:, None] * g) ** 2).sum(1).mean())), k, s))
    fits.sort(key=lambda x: x[0])
    r0, k, s = fits[0]
    tot = math.sqrt(float((d**2).sum(1).mean()))
    if r0 > max(floor_m, frac * tot) or fits[1][0] < sep * r0 + 0.5 * floor_m:
        return None
    return k, s


def _run_mean(a, m=9):
    """m-hop running mean down the rows of a, the ends over what is there."""
    import numpy as np

    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), 0)
    i = np.arange(len(a))
    lo, hi = np.maximum(i - m // 2, 0), np.minimum(i + m // 2 + 1, len(a))
    return (c[hi] - c[lo]) / (hi - lo)[:, None]


def _run_median(v, m=9):
    """m-hop running median of the series v, which is taken as 0 before its start and as
    its last value after its end. Unlike the mean it keeps a step a step."""
    import numpy as np

    pad = np.concatenate([np.zeros(m // 2), v, np.full(m // 2, v[-1])])
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, m), axis=1)


def closure_repair(
    data,
    bands,
    max_gap_hops,
    thresh_m,
    win=60,
    ctx_min=30,
    max_event_s=300.0,
    events=None,
):
    """Take single-band carrier events out of `bands` (four pilots of one system), in place.

    A few times per satellite-hour ONE band's carrier shifts by a fraction of a cycle
    (sometimes many cycles) over tens of seconds: on E5a, E5b and E6 where that band's
    pol-0 beam passes a null in the satellite's direction, since the combined carrier takes
    its phase from the pol-0 beam (2026-12-06, fixtures/tec_1205/wander_events.py,
    wander_pol.py). Where all four bands hold their arcs, the closure plane (closure_basis)
    is differenced over 60 s every 10 grid hops; a run of intervals in which it moves more
    than thresh_m is an event, and two closer than ctx_min hops are one. Against the course
    before it (the closure plane's median, the ionosphere coordinate's line through `win`
    hops either side with a step between), the trajectory through the event and after goes
    to closure_attribute:
      one band      its excursion is taken out of it through the event and the step held
                    after; an event longer than max_event_s drops that band's hops instead
                    (the ionosphere is not a line for that long);
      not one band  the event's hops are dropped from all four bands, so every pair's arc
                    ends there (a hole longer than --max-gap-s) instead of carrying the step.
    Returns a Counter: events, repaired <band>, dropped <band>, cut. `events`, if a list,
    receives one dict per event."""
    import numpy as np

    freqs = [FREQ[b] for b in bands]
    lam = [C / f for f in freqs]
    G = closure_basis(freqs)
    D = [data[b] for b in bands]
    out = collections.Counter()
    for prn in sorted(set.intersection(*[set(d) for d in D])):
        hops = sorted(set.intersection(*[set(d[prn]) for d in D]))
        runs, cur = [], []
        for h in hops:
            if cur and (
                h - cur[-1] > max_gap_hops
                or any(d[prn][h][1] != d[prn][cur[-1]][1] for d in D)
            ):
                runs.append(cur)
                cur = []
            cur.append(h)
        if cur:
            runs.append(cur)
        for run in runs:
            n = len(run)
            if n < 2 * ctx_min + 70:
                continue
            t = np.array([D[0][prn][h][2] for h in run])
            X = np.array([[lam[k] * D[k][prn][h][0] for k in range(4)] for h in run])
            r3 = (X - X[0]) @ G.T
            z, y = r3[:, :2], r3[:, 2]
            ii = np.arange(0, n, 10)
            jp = np.minimum(np.searchsorted(t, t[ii] + 60.0), n - 1)
            hot = (np.abs(t[jp] - t[ii] - 60.0) < 3.0) & (
                np.linalg.norm(z[jp] - z[ii], axis=1) > thresh_m
            )
            # events as (first hop, last hop): a change between t and t + 60 s lies in
            # that minute
            ev = []
            for i0, i1 in zip(ii[hot], jp[hot]):
                if ev and i0 - ev[-1][1] <= ctx_min:
                    ev[-1] = (ev[-1][0], max(ev[-1][1], int(i1)))
                else:
                    ev.append((int(i0), int(i1)))
            off = np.zeros(4)  # m, held after each repaired event, per band
            corr = np.zeros((n, 4))
            drop = np.zeros((n, 4), bool)
            last = 0
            for e, (i0, i1) in enumerate(ev):
                corr[last : i1 + 1] = off
                b0 = max(last, i0 - win)
                a1 = min(ev[e + 1][0] if e + 1 < len(ev) else n, i1 + 1 + win)
                got = None
                if i0 - b0 >= ctx_min and a1 - (i1 + 1) >= ctx_min:
                    tc = 0.5 * (t[i0] + t[i1])
                    m = np.r_[b0:i0, i1 + 1 : a1]
                    A = np.stack(
                        [np.ones(len(m)), t[m] - tc, (m > i1).astype(float)], 1
                    )
                    c = np.linalg.lstsq(A, y[m], rcond=None)[0]
                    raw = np.empty((a1 - i0, 3))
                    raw[:, :2] = z[i0:a1] - np.median(z[b0:i0], 0)
                    raw[:, 2] = y[i0:a1] - c[0] - c[1] * (t[i0:a1] - tc)
                    got = closure_attribute(_run_mean(raw), G)
                rec = dict(prn=prn, t0=float(t[i0]), t1=float(t[i1]), what="cut")
                if got is None:
                    drop[i0 : i1 + 1] = True
                    out["cut"] += 1
                else:
                    k, s = got
                    g = G[:, k]
                    step = float(np.median(s[i1 + 1 - i0 :]))
                    rec.update(band=bands[k], step_m=step)
                    if t[i1] - t[i0] <= max_event_s:
                        # the excursion through the event: a 9-hop median, so that the
                        # other bands' noise does not ride in and a slip of whole cycles
                        # between two hops is still taken out where it happened
                        exc = _run_median((raw @ g) / float(g @ g))
                        corr[i0 : i1 + 1, k] += exc[: i1 + 1 - i0]
                        rec["what"] = "repaired"
                    else:
                        drop[i0 : i1 + 1, k] = True
                        rec["what"] = "dropped"
                    out[rec["what"] + " " + bands[k]] += 1
                    off = off.copy()
                    off[k] += step
                out["events"] += 1
                if events is not None:
                    events.append(rec)
                last = i1 + 1
            corr[last:] = off
            for i, h in enumerate(run):
                for k in range(4):
                    if drop[i, k]:
                        D[k][prn].pop(h, None)
                    elif corr[i, k]:
                        v = D[k][prn][h]
                        D[k][prn][h] = (v[0] - corr[i, k] / lam[k],) + v[1:]
    return out


def joint_arcs(A, B, prn, max_gap_hops):
    """(runs, why): runs of common grid hops over which both bands' arc key holds and no gap
    exceeds max_gap_hops; why[i] names what started run i."""
    hops = sorted(set(A[prn]) & set(B[prn]))
    segs, cur, why = [], [], ["start"]
    for h in hops:
        if cur:
            p = cur[-1]
            # Name the boundary: the census of why arcs end is the diagnostic the plot cannot
            # give (an arc restart in a band, or a hole in the common grid, which is a dropout
            # or the C/N0 gate, not the ADR).
            r = (
                "arc_a"
                if A[prn][h][1] != A[prn][p][1]
                else "arc_b"
                if B[prn][h][1] != B[prn][p][1]
                else "gap"
                if h - p > max_gap_hops
                else None
            )
            if r is not None:
                segs.append(cur)
                cur = []
                why.append(r)
        cur.append(h)
    if cur:
        segs.append(cur)
    return segs, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-dir", default="/home/kvand/gnss/fixtures/obs")
    ap.add_argument(
        "--day",
        default=None,
        help="observables day YYYYMMDD, or a comma list of days (default: today UTC). "
        "Rows are keyed by grid hop, which is continuous across the midnight file roll, "
        "so listing both days joins an arc across it. Rows older than --since-h are "
        "still dropped, so raise it to reach back into an earlier day.",
    )
    ap.add_argument(
        "--pair",
        action="append",
        default=[],
        help="band pair A_BAND:B_BAND by chain name (e.g. gal_e5a:gal_e6), repeatable; "
        "each band's <obs-dir>/<band>_<day>.jsonl must exist. Any --pair replaces the "
        "best-pair-per-satellite list (%s, with --per-sat)" % ", ".join(BEST_PAIRS),
    )
    ap.add_argument(
        "--per-sat",
        action="store_true",
        help="take the pairs in the order given as a preference: in each system, a pair "
        "keeps only the grid hops of a satellite that no earlier pair holds in a kept arc "
        "(on by default with the default list; with --pair, every pair is formed "
        "independently unless this is given)",
    )
    ap.add_argument(
        "--legacy-default",
        action="store_true",
        help="the pre-2026-12-19 default list (%s), every pair independent"
        % ", ".join(DEFAULT_PAIRS),
    )
    ap.add_argument("--since-h", type=float, default=6.0)
    ap.add_argument(
        "--cn0-min",
        type=float,
        default=15.0,
        help="minimum cn0_kcoh_dbhz (dB-Hz) for a row to be used, applied to each band: "
        "a dead PRN's fleet ADR is a noise walk that reads as tens of TECU. 15 since "
        "2026-12-06 (25 before): cn0_kcoh reads 18-20 dB under the prompt on a data "
        "signal (L2C CM, B3I, L1 C/A), so 25 cut 10 %% of their samples into holes; "
        "--max-noise-tecu still drops a replica on noise",
    )
    ap.add_argument(
        "--prompt-min",
        type=float,
        default=35.0,
        help="for the data chains with no bit source (%s): a row that fails --cn0-min is "
        "still used if its cn0_prompt_dbhz is at least this (dB-Hz) and the fleet is "
        "present, since their cn0_kcoh is taken across unwiped bits; a negative value "
        "turns this off" % ", ".join(PROMPT_GATED),
    )
    ap.add_argument("--min-arc-s", type=float, default=300.0)
    ap.add_argument(
        "--max-gap-s",
        type=float,
        default=30.0,
        help="a hole in the two bands' common grid hops longer than this (s) ends a "
        "joint arc even if both bands' fadr_arc held",
    )
    ap.add_argument(
        "--step-m",
        type=float,
        default=0.05,
        help="split an arc where the geometry-free combination changes by more than "
        "this (m) between grid hops less than three grid periods (~3 s) apart: the "
        "1-s noise is ~3 mm and the ionosphere moves ~1 mm/s at most, so such a "
        "change is a jump in one band, not sky. 0 disables.",
    )
    ap.add_argument(
        "--repair-half-cycles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="a --step-m jump that is k half cycles of either band (k = 1..4, within "
        "--repair-tol-m) is taken out, the nominal k half wavelengths exactly, and the arc "
        "goes on; any other jump still cuts it. A data signal tracked with unknown bits "
        "(L2C CM, B3I, L1 C/A, B1I) slips by half cycles: on the 12-04 night this "
        "doubled the time-weighted median arc of L5 x L2C and B2a x B3I "
        "(fixtures/tec_1205/arc_repair.py). On by default.",
    )
    ap.add_argument(
        "--repair-tol-m",
        type=float,
        default=0.012,
        help="how close (m) a jump must come to k half wavelengths to be repaired",
    )
    ap.add_argument(
        "--repair-bands",
        default="gps_l1ca,bds_b1i,bds_b3i,sbas_l1",
        help="the bands whose half cycles are repaired: the data signals tracked with "
        "unknown bits. On a pilot a jump is a fleet-ADR glitch of any size, and a k half "
        "wave window (k = 1..4, two bands) admits a fifth to a third of them by chance "
        "(12-06: 15-32 %% of E5a, E1C, L5 and B2a jumps against 19-25 %% expected; L1 C/A "
        "87 %% against 25 %%, 71 %% within 5 mm); a chance repair leaves its residual as a "
        "step inside the arc.",
    )
    ap.add_argument(
        "--max-noise-tecu",
        type=float,
        default=0.5,
        help="drop an arc whose 1-s measurement noise (TECU, rms about a 31-point running "
        "mean) exceeds this: a replica parked on noise still exports a fleet ADR, and "
        "it reads as tens of TECU of 'ionosphere'. 0 disables.",
    )
    ap.add_argument(
        "--closure-repair",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="take single-band carrier events out of Galileo's four pilots (E5a, E5b, E6, "
        "E1C) before pairing: the other three bands, and the ionosphere's straight course "
        "over a few minutes, say which band stepped and by how much (closure_repair). "
        "Loads the four bands' files whatever the pairs are; skipped with a note when one "
        "is missing.",
    )
    ap.add_argument(
        "--closure-thresh-mm",
        type=float,
        default=20.0,
        help="the closure plane (the two combinations of the four carriers free of range "
        "and ionosphere, unit norm) moving more than this in 60 s is an event; the "
        "background moves ~5 mm a minute",
    )
    ap.add_argument("--out", default="/tmp/tec_chord")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    import time

    day = args.day or time.strftime("%Y%m%d", time.gmtime())
    since = time.time() - args.since_h * 3600.0
    if args.pair:
        plist, per_sat = args.pair, args.per_sat
    elif args.legacy_default:
        plist, per_sat = DEFAULT_PAIRS, args.per_sat
    else:
        plist, per_sat = BEST_PAIRS, True
    pairs = [p.split(":") for p in plist]
    # --per-sat: (sys, prn) -> grid hops held in a kept arc of an earlier pair
    claimed = collections.defaultdict(set)
    max_gap_hops = int(args.max_gap_s * GRID_HOPS / GRID_SECONDS)
    rbands = {x.strip() for x in args.repair_bands.split(",") if x.strip()}

    bands = sorted({b for p in pairs for b in p})
    # --closure-repair: the systems whose four pilots all have files, and those bands too
    closure, closure_events = {}, []
    if args.closure_repair:
        for sysn, cb in CLOSURE_BANDS.items():
            if not any(b in cb for b in bands):
                continue
            missing = [
                "%s_%s.jsonl" % (b, d_)
                for b in cb
                for d_ in day.split(",")
                if not os.path.exists(
                    os.path.join(args.obs_dir, "%s_%s.jsonl" % (b, d_))
                )
            ]
            if missing:
                print("closure repair (%s) skipped: no %s" % (sysn, ", ".join(missing)))
                continue
            closure[sysn] = cb
            bands = sorted(set(bands) | set(cb))
    data = {}
    for b in bands:
        data[b] = collections.defaultdict(dict)
        n = kept = 0
        for d_ in day.split(","):
            path = os.path.join(args.obs_dir, "%s_%s.jsonl" % (b, d_))
            if not os.path.exists(path):
                sys.exit("no such observables file: %s" % path)
            pm = args.prompt_min if b in PROMPT_GATED and args.prompt_min >= 0 else None
            one, n1, k1 = load(path, since, args.cn0_min, pm)
            # Keyed on the grid hop, so a hop reported in both files (the roll is by wall
            # clock, the hop by the F-engine) lands once; the arc key rides along unchanged.
            for prn, hops in one.items():
                data[b][prn].update(hops)
            n += n1
            kept += k1
        print(
            "%-9s %8d rows read, %7d kept (C/N0 >= %.0f), %2d sats"
            % (b, n, kept, args.cn0_min, len(data[b]))
        )

    for sysn, cb in closure.items():
        st = closure_repair(
            data, cb, max_gap_hops, args.closure_thresh_mm * 1e-3, events=closure_events
        )
        print(
            "closure repair (%s): %d events; repaired %s; band dropped through a long one "
            "%d; %d not one band (their hops dropped from all four, the arcs end there)"
            % (
                sysn,
                st["events"],
                ", ".join("%s %d" % (b.split("_")[1], st["repaired " + b]) for b in cb),
                sum(st["dropped " + b] for b in cb),
                st["cut"],
            )
        )

    rows, summary = [], []
    # One arc counter across the pairs: two pairs of one constellation give the same (sys,
    # prn), and gnss_tec_movie keys each arc on (sys, prn, arc).
    nseg = 0
    for a, b in pairs:
        # The pair's nominal lever (k = 0 for FDMA); each satellite's own below.
        fa, fb = FREQ[a], FREQ[b]
        mpt = K * (1.0 / fa ** 2 - 1.0 / fb ** 2)  # metres of gf per TECU
        sysid = SYSOF[a.split("_")[0]]
        A, B = data[a], data[b]
        nseg0 = nseg
        boundaries, short = collections.Counter(), collections.Counter()
        repaired = collections.Counter()
        for prn in sorted(set(A) & set(B)):
            A, B = data[a], data[b]
            cl = claimed.get((sysid, prn)) if per_sat else None
            if cl:
                # This satellite's hops that an earlier pair holds are not formed again.
                A = {prn: {h: v for h, v in A[prn].items() if h not in cl}}
                B = {prn: {h: v for h, v in B[prn].items() if h not in cl}}
            # Each satellite's own carriers: an FDMA satellite's wavelengths and lever move
            # with its k (up to 0.4 % at L1OF's k = +8), and its Doppler cycles are its own.
            fa_p, fb_p = freq_hz(a, prn), freq_hz(b, prn)
            if fa_p is None or fb_p is None:
                short["no k"] += 1
                continue
            la, lb = C / fa_p, C / fb_p
            mpt_p = K * (1.0 / fa_p**2 - 1.0 / fb_p**2)
            segs, why = joint_arcs(A, B, prn, max_gap_hops)
            # Per-hop correction (m) the half-cycle repair adds to the combination.
            corr = {}
            if args.step_m > 0:
                # Split at steps. A weak satellite's fleet ADR takes half-cycle-class jumps that
                # fadr_arc does not flag (the arc is the accumulator's continuity, not its
                # sanity), and one such jump inside a 30-min arc dominates every statistic of
                # it. A change of the combination larger than --step-m between hops less than
                # three grid periods apart is a jump in one band or the other: a jump of k half
                # wavelengths of either band is taken out (--repair-half-cycles), any other
                # cuts the arc.
                cut, cwhy = [], []
                for seg, w in zip(segs, why):
                    cur, off = [seg[0]], 0.0
                    cwhy.append(w)
                    for h0, h in zip(seg, seg[1:]):
                        d = (la * A[prn][h][0] - lb * B[prn][h][0]) - (
                            la * A[prn][h0][0] - lb * B[prn][h0][0]
                        )
                        if (
                            abs(d) > args.step_m
                            and (A[prn][h][2] - A[prn][h0][2]) < 3.0 * GRID_SECONDS
                        ):
                            fix = (
                                half_cycle_match(
                                    abs(d), a, la, b, lb, args.repair_tol_m, rbands
                                )
                                if args.repair_half_cycles
                                else None
                            )
                            if fix is None:
                                cut.append(cur)
                                cur, off = [], 0.0
                                cwhy.append("step")
                            else:
                                # The nominal k half wavelengths, exact: taking out the measured
                                # step would add its two samples' noise at every slip.
                                off -= math.copysign(fix[2], d)
                                repaired["%s %d half" % (fix[0], fix[1])] += 1
                        if off:
                            corr[h] = off
                        cur.append(h)
                    cut.append(cur)
                segs, why = cut, cwhy
            for k, (seg, w) in enumerate(zip(segs, why)):
                span = A[prn][seg[-1]][2] - A[prn][seg[0]][2]
                if span < args.min_arc_s or len(seg) < 30:
                    short[w] += 1
                    continue
                # Sign. The obs writer builds carr_resid_m = -fadr_dop_cycles*lam - range_m and
                # expects it near zero, so lam*adr = -rho. The ionosphere advances the carrier,
                # so the measured carrier range is rho - I with I = 40.308*TEC/f^2 > 0, i.e.
                #     lam*adr = -(rho - I) = -rho + I
                # and the geometry cancels in the difference, leaving
                #     la*adr_a - lb*adr_b = I_a - I_b = mpt*TEC     with mpt > 0 for fa < fb.
                # No minus. A check: the fitted slope of TEC against the obliquity factor (the
                # vertical TEC) must come out positive.
                gf = [
                    (la * A[prn][h][0] - lb * B[prn][h][0] + corr.get(h, 0.0)) / mpt_p
                    for h in seg
                ]
                m = sum(gf) / len(gf)
                gf = [x - m for x in gf]  # relative: the arc constant is unknown
                sd = math.sqrt(sum(x * x for x in gf) / len(gf))
                # scatter about a 31-point local mean = the measurement noise, not the arc shape
                res = []
                for i in range(len(gf)):
                    lo, hi = max(0, i - 15), min(len(gf), i + 16)
                    res.append(gf[i] - sum(gf[lo:hi]) / (hi - lo))
                noise = math.sqrt(sum(x * x for x in res) / len(res))
                if args.max_noise_tecu > 0 and noise > args.max_noise_tecu:
                    continue  # a replica on noise, not a satellite
                for h, x in zip(seg, gf):
                    _, _, t_, az_, el_ = A[prn][h]
                    rows.append(
                        (
                            t_,
                            sysid,
                            prn,
                            nseg,
                            x,
                            float("nan") if az_ is None else az_,
                            float("nan") if el_ is None else el_,
                        )
                    )
                boundaries[w] += 1
                if per_sat:
                    claimed[(sysid, prn)].update(seg)
                summary.append(
                    {
                        "pair": "%s x %s" % (a, b),
                        "sys": sysid,
                        "prn": prn,
                        "arc": nseg,
                        "span_s": round(span, 1),
                        "n": len(seg),
                        "starts_at": w,
                        "m_per_TECU": round(mpt, 4),
                        "range_TECU": round(max(gf) - min(gf), 3),
                        "rms_TECU": round(sd, 3),
                        "noise_TECU": round(noise, 4),
                    }
                )
                nseg += 1
        print(
            "%-9s x %-9s %.4f m/TECU  %3d joint arc(s) >= %.0f s"
            % (a, b, mpt, nseg - nseg0, args.min_arc_s)
        )
        print(
            "          kept arcs begin at: %s | pieces too short (< %.0f s or 30 hops) begin at: %s"
            % (dict(boundaries), args.min_arc_s, dict(short))
        )
        if repaired:
            print(
                "          half-cycle slips repaired: %d %s"
                % (sum(repaired.values()), dict(repaired.most_common(6)))
            )

    if not rows:
        sys.exit("no joint arcs -- try --since-h larger or --cn0-min lower")
    json.dump(summary, open(args.out + "_arcs.json", "w"), indent=1)
    if closure:
        # one row per event: which satellite, when, what was done and to which band
        json.dump(closure_events, open(args.out + "_closure.json", "w"))
    import numpy as np

    rows.sort(key=lambda r: r[0])
    np.savez_compressed(
        args.out + "_series.npz",
        t=np.array([r[0] for r in rows]),
        sys=np.array([r[1] for r in rows]),
        prn=np.array([r[2] for r in rows], dtype=np.int16),
        arc=np.array([r[3] for r in rows], dtype=np.int32),
        tecu=np.array([r[4] for r in rows]),
        az=np.array([r[5] for r in rows]),
        el=np.array([r[6] for r in rows]),
    )
    noises = sorted(s["noise_TECU"] for s in summary)
    print(
        "\nwrote %s_series.npz  (%d epochs, %d arcs, %d sats)"
        % (
            args.out,
            len(rows),
            len(summary),
            len({(s["sys"], s["prn"]) for s in summary}),
        )
    )
    print(
        "per-arc measurement noise (1 s): median %.3f TECU, best %.3f, worst %.3f"
        % (noises[len(noises) // 2], noises[0], noises[-1])
    )

    if not args.no_plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(13, 6))
        t0 = rows[0][0]
        key = collections.defaultdict(list)
        for t_, s_, p_, k_, x_, _, _ in rows:
            key[(s_, p_, k_)].append(((t_ - t0) / 60.0, x_))
        for (s_, p_, _), v in sorted(key.items()):
            ax.plot([q[0] for q in v], [q[1] for q in v], ".", ms=1)
        ax.set_xlabel("minutes since %s UTC" % time.strftime("%H:%M", time.gmtime(t0)))
        ax.set_ylabel("relative slant TEC (TECU, arc mean removed)")
        ax.set_title(
            "CHORD geometry-free TEC -- fleet ADR paired at exact grid hops "
            "(%d arcs, %d sats)"
            % (len(summary), len({(s["sys"], s["prn"]) for s in summary}))
        )
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out + "_tec.png", dpi=110)
        print("wrote", args.out + "_tec.png")


if __name__ == "__main__":
    main()
