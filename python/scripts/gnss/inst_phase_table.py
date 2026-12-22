#!/usr/bin/env python3
"""The fleet-wide instrumental phase per input and channel, for carrying a lane from the channel
it was measured on to another (#246, docs/CHORD_FLEET_LANES.md "The instrumental phase table").

A lane carried from f_src to f needs each input's instrumental phase change between the two
channels as well as the geometric one. Measured from a Tau A calibration (fixtures/hi21_feasibility
cal_track.py + cal_solve.py) with the geometry toward Tau A taken off, that phase is one number per
input and channel; one delay per input across the band leaves 6-10 deg rms of it (2026-11-26).
On the 2026-11-25 G03 lane dump, a gps_l2c lane carried 12 MHz with it reads overlap^2 0.96
against the sky's top mode where the geometric carry read 0.91-0.92 and one delay per input
0.93-0.94 (fixtures/deproj_1125/xfer_phase_test.py).

The table holds the calibration's phase at knots (its solved channels, at most one per
KNOT_MHZ) in the frame of the science N^2's eigenvectors, the frame a lane is used in after
lane_conj. Between knots the phase is interpolated linearly per input (the calibration itself is
a straight line through its solved channels inside the projected range). A lane in that frame
is carried by phi(f) - phi(f_src).

The calibration is valid under the F-engine start it was made under (made_frame0). For data
under another start every input's phase turns by 2 pi f n Ts, n its whole-sample steps since.
Two ways to them:
  turned()       the sum of the step table's rows (fengine_steps.steps_between with pol_step: the
                 table combines both pol halves); refused while a start in between is unmeasured.
  update_live()  fitted straight from the table to the trackers' element models under the present
                 start, whatever happened in between. An element model is the table's phase
                 negated plus one constant per band and pol half (each half's phase is pinned to
                 the fleet reference, gnssSharedPin.hpp), so the steps that turn the table onto
                 the models of many bands are the ones the inputs took. The watch
                 (elem_shared_ref.py) runs it at every pass and keeps DIR/live.json, which
                 the relay prefers.
The models cannot tell the step of inputs 64-127 as a whole against 0-63 (pol_step): the pin
hides it. It comes from the step table where its rows reach, and is taken as 0 for a start they
do not ("pol_known_frame0" in the live table says since when). A carried lane loses little by a
wrong one, 0.11 deg per MHz and sample between the halves. The directions of the protected and
modelled sources take the table's phase itself, so there it is the whole 2 pi f n Ts: 135 deg
per sample at 1202 MHz. A protected source's halves are separate vectors on the node; a
modelled lane is one vector over both, wrong between them until the node has measured it in the
channel, which takes the halves separately (scripts/gnss/site/model_sources.py).

  build CAL.npz OUT.json [--frame0 FILE] [--lo MHZ] [--hi MHZ]
  models TABLE.json OUT.json BAND:LO-HI [--models DIR] [--passes N] [--frame0 FILE]
        The table with knots at freq_ids LO and HI for BAND (l1ca), outside the calibration's
        range, from the element models the watch keeps (elem_shared_ref.py, DIR/models): per
        input the negative of the model's phase, which is the table's phase plus one constant per
        band inside its range (8-14 deg rms on l3oc, b2b, l2c, l2of, b3i, 2026-11-27). Refused
        when those bands disagree with the table by more than MODEL_RMS_MAX_DEG, or when the
        table was made under another F-engine start than the models.
  follow TABLE.json LIVE.json [--models DIR] [--steps STEPS.json] [--frame0 FILE] [--at UNIX]
        One update_live() from the passes in DIR (the watch's elem_ref directory): LIVE.json is
        written if the fit is good enough, and its quality is printed.
  show TABLE.json [--steps STEPS.json] [--data-frame0 N]
"""
import argparse
import bisect
import collections
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fengine_steps  # noqa: E402

C = 299792458.0
CH_HZ = 195312.5
KNOT_MHZ = 0.8  # at most one knot per this many MHz
FRAME0 = "/home/kvand/gnss/builds/gw1202/frame0.json"
DIR = "/home/kvand/gnss/fixtures/obs/inst_phase"  # the relay reads DIR/current.json
# Past the projected range (1140.0-1304.9 MHz) by a few MHz: outside its knots a node holds the
# edge knot's phase (gnssFleetLane.hpp InstPhaseTable::phase_at).
LO_MHZ, HI_MHZ = 1135.0, 1310.0
MODELS = "/home/kvand/gnss/fixtures/obs/elem_ref/models"
# The bands whose models check the table: inside its range, by their carriers (MHz).
MODEL_CHECK_MHZ = {
    "l3oc": 1202.025,
    "b2b": 1207.14,
    "l2c": 1227.6,
    "l2of": 1246.0,
    "b3i": 1268.52,
}
MODEL_RMS_MAX_DEG = 25.0

# update_live: a band is compared with the table where a knot lies this near on either side.
NEAR_MHZ = 5.0
FOLLOW_MAX_STEP = 24  # samples either way: the sum over the starts since the calibration
# A table is good enough when, in each pol half, it holds for at least fengine_steps.MIN_FIT of
# the inputs that its source holds and the models read (each at MIN_SCORE), the bands kept lie on
# at least MIN_CARRIERS carriers, their median rms is at most FOLLOW_RMS_MAX_DEG, and at least
# MIN_TOGETHER of the inputs moved as the input before them did. Over the 397 passes of
# 2026-12-21/22 the rms is 8-16 deg for the calibration of 12-16 and up to 21 for that of 11-27.
#
# The rms does not show that a calibration belongs to these inputs: with steps of up to
# FOLLOW_MAX_STEP either way, one whose inputs are in random order reads 13-20 deg too, for an
# overlap^2 of 0.8 with the right table. Its steps do show it. A start moves a board, or part of
# one, together: over each of the 14 starts measured 2026-11-25 to 12-20 at least 0.65 of the
# inputs moved as the input before them. Of the steps that fit inputs in random order at most
# 0.17 are those of the input before, or 0.43 in the worse half with whole boards exchanged.
#
# Every start splits the boards further, so the share over the sum of many starts falls for the
# right table as well: below 0.5 in 1 % of the sums of two of those starts, 3 % of three and
# about half of ten. It is therefore counted from steps already known (update_live): those of
# the last live table, or the zeros of a calibration not used before, carried on by the step
# table where its rows reach.
MIN_CARRIERS = 4
FOLLOW_RMS_MAX_DEG = 20.0
MIN_TOGETHER = 0.5
# An input's step is the one that most of the last VOTES passes (an hour) were sure of. It is
# settled when at least MIN_VOTES of them were, SETTLED of those of the same step: an input with
# noise between two steps changes by itself, and seldom two of them in one pass.
VOTES = 12
MIN_VOTES = 3
SETTLED = 0.9
MIN_MOVED = 2
# Nothing in the fit can tell models that still hold the phase from before a start: they follow
# the steps of the start before as well as the right ones follow theirs. What keeps them out is
# time (elem_shared_ref.fresh_models), and this: until MIN_MOVED settled inputs are seen to have
# moved, a start is not believed for STILL_S.
STILL_S = 2400.0
# What the live table's "follow" holds, all of it read by update_live or the relay.
FOLLOW = ("sha1", "steps", "passes", "pol_known_frame0", "moved", "checked", "quality", "poor")
QUALITY = ("score", "median_rms_deg", "astray", "unread")


LAT = math.radians(
    49.3199845
)  # as fixtures/hi21_feasibility/hi21_lib.py, which made the calibration


def enu(ha, dec, lat=LAT):
    """Unit vector (east, north, up) of a source at hour angle ha, declination dec (radians)."""
    e = -math.cos(dec) * math.sin(ha)
    n = math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(ha)
    u = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)
    return np.array([e, n, u])


def start_of(frame0_file, t):
    """The frame0_int of the last F-engine start at or before unix time t."""
    with open(frame0_file) as f:
        starts = [s["frame0_int"] for s in json.load(f) if s["frame0_int"] <= t]
    if not starts:
        raise ValueError("no F-engine start before %s" % t)
    return max(starts)


def build(cal, frame0_file=FRAME0, lo_mhz=LO_MHZ, hi_mhz=HI_MHZ, source=""):
    """The table (a dict) from a calibration npz loaded as `cal`."""
    fid = np.asarray(cal["k"]) + 1536
    f = fid * CH_HZ
    n0 = enu(float(cal["ha_on"]), float(cal["dec"]))
    u = np.asarray(cal["G"]).astype(complex) * np.exp(
        -2j * np.pi * np.outer(f / C, np.asarray(cal["pos"]) @ n0)
    )
    ok = np.asarray(cal["ok_g"]) & (np.abs(u) > 0)
    if "kept" in cal:
        ok &= np.repeat(np.asarray(cal["kept"]), ok.shape[1] // 2, axis=1)
    rows = np.flatnonzero((f >= lo_mhz * 1e6) & (f <= hi_mhz * 1e6) & ok.any(axis=1))
    knots, last = [], -1e30
    for r in rows:
        if f[r] - last >= KNOT_MHZ * 1e6:
            knots.append(r)
            last = f[r]
    phase = [
        [
            round(math.degrees(math.atan2(x.imag, x.real)), 2) if g else None
            for x, g in zip(u[r], ok[r])
        ]
        for r in knots
    ]
    t_tr = float(cal["t_tr"])
    return {
        "what": "instrumental phase per input (deg), science-N^2 frame, geometry toward the "
        "calibrator off; carry a lane by phi(f) - phi(f_src) (inst_phase_table.py)",
        "source": source,
        "t_tr": t_tr,
        "t_tr_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_tr)),
        "made_frame0": start_of(frame0_file, t_tr),
        "adc_sample_ns": 0.3125,
        "n_inputs": int(u.shape[1]),
        "fids": [int(fid[r]) for r in knots],
        "phase_deg": phase,
    }


def turned(table, steps_table, data_frame0):
    """The table's knots turned to data under `data_frame0` by the steps since its start: a copy
    with made_frame0 replaced by data_frame0. An input a row in between did not read becomes
    None. Raises ValueError when the steps (or a pol_step) between are not measured."""
    return turned_by(
        table,
        fengine_steps.steps_between(
            steps_table, table["made_frame0"], data_frame0, pol_step=True
        ),
        data_frame0,
    )


def turned_by(table, steps, data_frame0):
    """turned() by the steps given, one per input (None = not known)."""
    ts = table["adc_sample_ns"] * 1e-9
    out = dict(table, made_frame0=data_frame0, turned_from=table["made_frame0"])
    out["phase_deg"] = []
    for fid, row in zip(table["fids"], table["phase_deg"]):
        f = fid * CH_HZ
        out["phase_deg"].append(
            [
                None
                if p is None or s is None
                else round((p + 360.0 * f * s * ts + 180.0) % 360.0 - 180.0, 2)
                for p, s in zip(row, steps)
            ]
        )
    return out


def phase_at(table, fid):
    """Per input, the table's phase (radians) at fid, linear between the knots on either side
    that hold the input (the nearer knot's value outside them); NaN for an input no knot holds.
    A row per channel for a list of them."""
    fids = np.asarray(table["fids"], dtype=float)
    P = np.array(
        [
            [np.nan if p is None else math.radians(p) for p in row]
            for row in table["phase_deg"]
        ]
    )
    out = np.full(np.shape(fid) + (P.shape[1],), np.nan)
    for i in range(P.shape[1]):
        ok = np.isfinite(P[:, i])
        if not ok.any():
            continue
        x, y = fids[ok], np.unwrap(P[ok, i])
        out[..., i] = np.interp(fid, x, y)
    return out


def carry(table, v, fid_src, fid):
    """A lane v (science-N^2 frame, one entry per input) carried in instrumental phase from fid_src
    to fid; inputs the table does not hold are left as they are."""
    d = phase_at(table, fid) - phase_at(table, fid_src)
    return np.asarray(v) * np.where(np.isfinite(d), np.exp(1j * np.nan_to_num(d)), 1.0)


def model_phase(passes, band):
    """Per input, the band's element model over the watch's passes (each turned onto the
    first in global phase), as a complex array; NaN where an input has none."""
    acc = None
    for m in passes:
        z = np.array(
            [complex(*x) if x else np.nan for x in m["bands"][band]], dtype=complex
        )
        if acc is None:
            acc = z
            continue
        ok = np.isfinite(z) & np.isfinite(acc)
        acc = acc + z * np.exp(-1j * np.angle(np.sum(z[ok] * np.conj(acc[ok]))))
    return acc


def from_models(table, passes, band, lo_fid, hi_fid):
    """The table with knots lo_fid and hi_fid for band from the models in passes, and the rms
    (deg) of each MODEL_CHECK_MHZ band against the table."""
    rms = {}
    for b, mhz in MODEL_CHECK_MHZ.items():
        d = -np.angle(model_phase(passes, b)) - phase_at(table, mhz * 1e6 / CH_HZ)
        ok = np.isfinite(d)
        r = np.angle(np.exp(1j * (d[ok] - np.angle(np.sum(np.exp(1j * d[ok]))))))
        rms[b] = round(math.degrees(math.sqrt(np.mean(r ** 2))), 1)
    held = np.isfinite(phase_at(table, table["fids"][0]))
    ph = -np.angle(model_phase(passes, band))
    row = [
        round(math.degrees(x), 2) if h and np.isfinite(x) else None
        for x, h in zip(ph, held)
    ]
    out = dict(table)
    knots = sorted(
        list(zip(table["fids"], table["phase_deg"])) + [(lo_fid, row), (hi_fid, row)]
    )
    out["fids"] = [f for f, _ in knots]
    out["phase_deg"] = [r for _, r in knots]
    return out, rms


def _gained(table, models, freqs):
    """What each input's phase gained since the table, by the models ({band: complex vector, NaN
    where an input is not read}): (bands, their carriers in Hz, phases[b][i] in radians), over
    the bands with a knot within NEAR_MHZ on either side. Each band and pol half carries a
    constant of its own."""
    fids, bands = table["fids"], []
    for band in sorted(set(models) & set(freqs)):
        fid = freqs[band] / CH_HZ
        j = bisect.bisect_left(fids, fid)
        if 0 < j < len(fids) and (fids[j] - fids[j - 1]) * CH_HZ <= 2e6 * NEAR_MHZ:
            bands.append(band)
    if len(bands) < fengine_steps.MIN_BANDS:
        raise ValueError("%d bands to compare the table with" % len(bands))
    carriers = np.array([freqs[b] for b in bands])
    phases = -np.angle([models[b] for b in bands]) - phase_at(table, carriers / CH_HZ)
    return bands, carriers, phases


def _halves(n):
    return slice(0, n // 2), slice(n // 2, n)


def _held(table):
    """The inputs some knot of the table holds, as a mask."""
    return np.isfinite(phase_at(table, table["fids"][0]))


def _at_rest(steps, sure, was):
    """One pol half's steps less the step that most of the sure inputs share against `was`: the
    zero of a row of the step table, the largest group of inputs that did not move."""
    moved = (steps - was)[sure & np.isfinite(was)]
    if not len(moved):
        moved = steps[sure]
    return steps - collections.Counter(moved.tolist()).most_common(1)[0][0]


def _floats(steps, n):
    if steps is None:
        return np.full(n, np.nan)
    return np.array([np.nan if s is None else s for s in steps], dtype=float)


def _ints(steps):
    return [int(s) if np.isfinite(s) else None for s in steps]


def _votes(passes, n):
    """Per input, the steps its last passes were sure of, oldest first. A pass is [its time,
    the time of the first pass it counts together with, the step of every input it was sure of
    (None = not)]; these are the last VOTES of those that count together with the last one."""
    last = [p for p in passes if p[1] == passes[-1][1]][-VOTES:]
    return [[p[2][i] for p in last if p[2][i] is not None] for i in range(n)]


def _vote(votes):
    """The step most of an input's votes are for, the newest of equals; None without votes."""
    return max(reversed(votes), key=votes.count) if votes else None


def _moved(steps, sure, votes):
    """The sure inputs that left the step their votes were settled on (SETTLED), but for a step
    that most of the pol half took."""
    settled = [
        v if len(v) >= MIN_VOTES and v.count(_vote(v)) >= SETTLED * len(v) else []
        for v in votes
    ]
    was, out = _floats([_vote(v) for v in settled], len(votes)), []
    for half in _halves(len(votes)):
        now = _at_rest(steps[half], sure[half], was[half])
        moved = sure[half] & np.isfinite(was[half]) & (now != was[half])
        out += (half.start + np.flatnonzero(moved)).tolist()
    return out


def fit_steps(table, models, freqs, was=None):
    """The whole-sample steps of every input from the table to the models: (steps, sure,
    {band: [rms of each pol half with the band left out, deg]}). Each half's zero is its
    largest group of inputs at rest against `was` (steps from the table to an earlier start, or
    the step table's), so the step between the halves is that of `was`. An input whose step is
    not sure, or that the models do not read, keeps the one in `was`, whether that fits or not
    (judge tells which); without one it has its best step, NaN where none fits. Raises
    ValueError when no step can be told."""
    bands, carriers, phases = _gained(table, models, freqs)
    was = _floats(was, table["n_inputs"])
    steps, sure = np.full(len(was), np.nan), np.zeros(len(was), dtype=bool)
    left_out = {b: [] for b in bands}
    for half in _halves(len(was)):
        n, scores, ok, _good, rms = fengine_steps.fit_left_out(
            phases[:, half], carriers, table["adc_sample_ns"], FOLLOW_MAX_STEP
        )
        if not ok.any():
            raise ValueError("%d bands tell no input's step" % len(bands))
        n = _at_rest(n.astype(float), ok, was[half])
        n[~(scores >= fengine_steps.MIN_SCORE)] = np.nan
        steps[half] = np.where(ok | np.isnan(was[half]), n, was[half])
        sure[half] = ok
        for band, r in zip(bands, rms):
            left_out[band].append(None if np.isnan(r) else round(float(r), 1))
    return steps, sure, left_out


def judge(table, steps, base, held, models, freqs):
    """How well the models follow the table, which is its source turned by `steps`, per pol half:
    the inputs read (by the models, of those the source holds: `held`) and those within the
    table (fengine_steps.MIN_SCORE; one without a step is not), the mean score, each band's rms
    (deg) over the inputs the table holds, the bands left aside because they are well off the
    others, the median rms and the number of carriers of the rest, and the share of inputs that
    moved from the steps `base` as the one before them did ("together"; one without a step in
    both is passed over). "astray" lists the inputs read that are not within it,
    "unread" those the source holds that are not read."""
    bands, carriers, phases = _gained(table, models, freqs)
    seen = np.isfinite([models[b] for b in bands])
    q = {k: [] for k in ("read", "within", "score", "bands_out", "carriers")}
    q.update(rms_deg={b: [] for b in bands}, median_rms_deg=[], together=[])
    q.update(astray=[], unread=[])
    change = _floats(steps, len(held)) - _floats(base, len(held))
    for half in _halves(len(held)):
        scores, good, rms = fengine_steps.check_steps(
            phases[:, half], carriers, table["adc_sample_ns"], [0] * (len(held) // 2)
        )
        by = good if good.any() else ~good  # no band is good if the table holds no input
        read = held[half] & (seen[by][:, half].sum(axis=0) >= fengine_steps.MIN_BANDS)
        within = read & (np.nan_to_num(scores) >= fengine_steps.MIN_SCORE)
        q["read"].append(int(read.sum()))
        q["within"].append(int(within.sum()))
        q["astray"] += (half.start + np.flatnonzero(read & ~within)).tolist()
        q["unread"] += (half.start + np.flatnonzero(held[half] & ~read)).tolist()
        scores = scores[np.isfinite(scores)]
        q["score"].append(round(float(scores.mean()), 3) if len(scores) else None)
        q["bands_out"].append([b for b, g in zip(bands, good) if not g])
        kept = np.sort(carriers[good])
        q["carriers"].append(
            int((np.diff(kept, prepend=-1e30) > fengine_steps.CARRIER_HZ).sum())
        )
        for band, r in zip(bands, rms):
            q["rms_deg"][band].append(None if np.isnan(r) else round(float(r), 1))
        kept = rms[good]
        q["median_rms_deg"].append(round(float(np.median(kept)), 1) if len(kept) else None)
        n = change[half][np.isfinite(change[half])]
        q["together"].append(
            round(float(np.mean(n[1:] == n[:-1])), 2) if len(n) > 1 else 0.0
        )
    return q


def poor(q):
    """Why a judge()d table is not good enough, "" if it is."""
    why = []
    for i, half in enumerate(("0-63", "64-127")):
        if q["within"][i] < max(1, fengine_steps.MIN_FIT * q["read"][i]):
            why.append(
                "%d of the %d inputs read in %s follow it"
                % (q["within"][i], q["read"][i], half)
            )
        if q["carriers"][i] < MIN_CARRIERS:
            why.append("%d carriers read %s" % (q["carriers"][i], half))
        rms = q["median_rms_deg"][i]
        if rms is None or rms > FOLLOW_RMS_MAX_DEG:
            why.append("the bands are %s deg off it in %s" % (rms, half))
        if q["together"][i] < MIN_TOGETHER:
            why.append(
                "only %.2f of the inputs in %s moved as the input before did, so it is not "
                "of these inputs" % (q["together"][i], half)
            )
    return "; ".join(why)


def load_live(path, start=None):
    """The live table (update_live), or None: no file that update_live wrote, or with `start`
    one for another start."""
    try:
        with open(path) as f:
            live = json.load(f)
        follow, n = live["follow"], live["n_inputs"]
        whole = (
            all(k in follow for k in FOLLOW)
            and all(k in follow["quality"] for k in QUALITY)
            and isinstance(follow["moved"], dict)
            and len(follow["steps"]) == n
            and len(follow["passes"]) > 0
            and all(len(steps) == n for _t, _since, steps in follow["passes"])
            and len(live["phase_deg"]) == len(live["fids"]) > 0
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return live if whole and start in (None, live["made_frame0"]) else None


def live_path(source):
    """The live table's file, beside the calibration's table it is made from."""
    return os.path.join(os.path.dirname(source), "live.json")


def update_live(source_path, path, models, freqs, steps_table, start, now):
    """Keep the live table at `path`: the table at source_path turned to the F-engine start
    `start` by the models read under it (elem_shared_ref.fresh_models). Returns (lines, notes):
    lines need a person, notes say what was done.

    The live table is fitted (fit_steps) at every pass, judged and written, through a rename,
    only when it is good enough (poor). An input's step is the one that most of the last passes
    were sure of ("passes"): with few bands to go by, a step 5 or 8 away can fit as well. An
    input that does not follow the models with it ("astray") is sent without a phase. The passes
    count anew under a new start, and when the models no longer follow the table; an input that
    is not read then has no phase until it is, unless the step table has its step. When settled
    inputs change their step together under one start, a line says so, and "moved" keeps when
    each last did: the F-engine may have started again without the frame0 file saying so. The
    steps of a source made under `start` are 0, whatever is fitted. A new source replaces the
    old one's table as soon as it is good enough. A table that is not good enough is not
    written; the one there stays (the steps do not change under one start, so it is the models
    that are the likelier wrong), with "poor" in it saying why the models do not follow it.
    Raises ValueError, the file untouched, when too few bands are read to judge it.

    The live table is a table made under `start`, so a copy of it can take the source's place."""
    with open(source_path, "rb") as f:
        text = f.read()
    source, sha1 = json.loads(text), hashlib.sha1(text).hexdigest()
    held = _held(source)
    last = load_live(path)
    ours = last is not None and last["follow"]["sha1"] == sha1
    live = last if last is not None and last["made_frame0"] == start else None
    moved_at = dict(live["follow"]["moved"]) if live is not None else {}
    lines, notes = [], []
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))

    # The passes a move is seen against: for a new start those before it. The frame0 file comes
    # minutes after a start, and the passes in between were taken under the old one's name.
    passes = last["follow"]["passes"] if ours else []
    seen = passes if live is not None else [p for p in passes if p[0] < start]
    votes = _votes(seen, len(held))

    # The steps the fit rests on (was): the step table's where its rows reach, else the last
    # start's. Those that MIN_TOGETHER counts from (base): the last start's, or the source's
    # zeros, and the step table's rows since (with no pol_step: it moves a half as one).
    was, known = None, source["made_frame0"]
    base, base_start = np.zeros(len(held)), source["made_frame0"]
    still = live is None and now < start + STILL_S
    if ours:
        was, known = last["follow"]["steps"], last["follow"]["pol_known_frame0"]
        base, base_start = _floats(was, len(held)), last["made_frame0"]
        if live is None and passes[-1][1] >= start:  # fitted anew since the start
            was = [_vote(v) for v in votes]
            if any(votes):
                base = _floats(was, len(held))
    try:
        rows = fengine_steps.steps_between(steps_table, base_start, start)
        base = base + _floats(rows, len(held))
    except ValueError:
        pass
    try:
        was = fengine_steps.steps_between(
            steps_table, source["made_frame0"], start, pol_step=True
        )
        known, still = start, False
    except ValueError:
        pass

    broken = ""  # why the table in use is not good enough
    if live is not None:
        used = live["follow"]["steps"]  # judged against themselves: they were accepted
        q = judge(live, used, used, held if ours else _held(live), models, freqs)
        broken = poor(q)
    since = now
    if live is not None and ours and not broken:
        if known == last["follow"]["pol_known_frame0"]:  # else the zero of a half has moved
            since = passes[-1][1]
    out, why = None, ""
    try:
        steps, sure, left_out = fit_steps(source, models, freqs, was)
        moved = _moved(steps, sure, votes)
        if still and len(moved) < MIN_MOVED:
            raise ValueError("no input is seen to have moved since the start before")
        if live is not None and len(moved) >= MIN_MOVED:
            lines.append(
                "inputs %s changed their step under one start (%d): the F-engine may have "
                "started again" % (", ".join(map(str, moved)), start)
            )
            moved_at.update({str(i): now for i in moved})
        passes = passes + [[now, since, _ints(np.where(sure, steps, np.nan))]]
        for i, v in enumerate(_votes(passes, len(held))):
            if v:
                steps[i] = _vote(v)
        if source["made_frame0"] == start:
            steps = np.zeros(len(held))
        steps[~held] = np.nan  # a row of the step table may hold more inputs
        out = turned_by(source, _ints(steps), start)
        new = judge(out, _ints(steps), base, held, models, freqs)
        steps[new["astray"]] = np.nan
        if since == now and known != start:  # theirs is a step from before
            steps[new["unread"]] = np.nan
        out = turned_by(source, _ints(steps), start)
        new = judge(out, _ints(steps), base, held, models, freqs)
        why = poor(new)
    except ValueError as e:
        why = str(e)

    def write(table, **follow):
        table = dict(table, follow=dict(table.get("follow", {}), **follow))
        with open(path + ".tmp", "w") as f:
            json.dump(table, f)
        os.replace(path + ".tmp", path)

    if not why:
        write(
            out,
            source=source_path,
            sha1=sha1,
            steps=_ints(steps),
            passes=passes[-2 * VOTES :],
            pol_known_frame0=known,
            moved=moved_at,
            checked=now,
            checked_utc=utc,
            quality=dict(new, left_out_deg=left_out),
            poor="",
        )
        what = "the instrumental phase table for the start %d, from %s (Tau A %s)" % (
            start,
            source_path,
            source.get("t_tr_utc"),
        )
        if live is not None and ours and broken:
            lines.append(what + ": fitted again, the models had left it: " + broken)
        elif live is None or not ours:
            notes.append(what + ": %s deg rms" % new["median_rms_deg"])
        elif _ints(steps) != last["follow"]["steps"]:
            pairs = enumerate(zip(last["follow"]["steps"], _ints(steps)))
            notes.append(
                "the instrumental phase table, by most passes: "
                + ", ".join("input %d %s -> %s" % (i, a, b) for i, (a, b) in pairs if a != b)
            )
        if known != start:
            lines.append(
                "the instrumental phase table takes the step of inputs 64-127 against 0-63 as "
                "0 since the start %d: the step table does not hold it (pol_step)" % known
            )
    elif live is None:
        lines.append(
            "no instrumental phase table for the F-engine start %d: %s" % (start, why)
        )
    elif broken:
        write(live, moved=moved_at, poor=broken)
        lines.append(
            "the models do not follow the instrumental phase table (%s), and it is not "
            "fitted again: %s" % (broken, why)
        )
    else:
        write(live, moved=moved_at, checked=now, checked_utc=utc, quality=q, poor="")
        if not ours:
            lines.append(
                "the instrumental phase table %s is not used: %s" % (source_path, why)
            )
    return lines, notes


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("cal")
    b.add_argument("out")
    b.add_argument("--frame0", default=FRAME0)
    b.add_argument("--lo", type=float, default=LO_MHZ)
    b.add_argument("--hi", type=float, default=HI_MHZ)
    m = sub.add_parser("models")
    m.add_argument("table")
    m.add_argument("out")
    m.add_argument("band", help="BAND:LO-HI, the knots' freq_ids (l1ca:8061-8071)")
    m.add_argument("--models", default=MODELS)
    m.add_argument("--passes", type=int, default=12)
    m.add_argument("--frame0", default=FRAME0)
    w = sub.add_parser("follow")
    w.add_argument("table")
    w.add_argument("live")
    w.add_argument("--models", default=os.path.dirname(MODELS))
    w.add_argument("--steps", default=fengine_steps.TABLE)
    w.add_argument("--frame0", default=FRAME0)
    w.add_argument("--at", type=float, help="as at this unix time (default now)")
    s = sub.add_parser("show")
    s.add_argument("table")
    s.add_argument("--steps", default=fengine_steps.TABLE)
    s.add_argument("--data-frame0", type=int)
    a = ap.parse_args()
    if a.cmd == "build":
        tab = build(np.load(a.cal), a.frame0, a.lo, a.hi, source=os.path.abspath(a.cal))
        with open(a.out + ".tmp", "w") as f:
            json.dump(tab, f)
        os.replace(a.out + ".tmp", a.out)
        print(
            "%s: %d knots %.1f-%.1f MHz, made under start %d (Tau A %s)"
            % (
                a.out,
                len(tab["fids"]),
                tab["fids"][0] * CH_HZ / 1e6,
                tab["fids"][-1] * CH_HZ / 1e6,
                tab["made_frame0"],
                tab["t_tr_utc"],
            )
        )
        return
    if a.cmd == "follow":
        # Imported here: elem_shared_ref imports this module.
        import elem_shared_ref

        now = a.at or time.time()
        start = start_of(a.frame0, now)
        models = elem_shared_ref.fresh_models(a.models, start, now)
        lines, notes = update_live(
            a.table,
            a.live,
            models,
            elem_shared_ref.band_freqs(),
            fengine_steps.load(a.steps),
            start,
            now,
        )
        print("\n".join(lines + notes))
        live = load_live(a.live, start)
        if live is not None:
            print(json.dumps(live["follow"]))
        return
    with open(a.table) as f:
        tab = json.load(f)
    if a.cmd == "models":
        band, _, rng = a.band.partition(":")
        lo, _, hi = rng.partition("-")
        files = sorted(os.listdir(a.models))[-a.passes :]
        passes = [json.load(open(os.path.join(a.models, f))) for f in files]
        t_last = float(files[-1].split(".")[0])
        if start_of(a.frame0, t_last) != tab["made_frame0"]:
            raise SystemExit(
                "the table was made under start %d, the models under %d: build it again"
                % (tab["made_frame0"], start_of(a.frame0, t_last))
            )
        out, rms = from_models(tab, passes, band, int(lo), int(hi))
        print("models %s .. %s: rms against the table %s" % (files[0], files[-1], rms))
        if max(rms.values()) > MODEL_RMS_MAX_DEG:
            raise SystemExit("the models do not follow the table: nothing written")
        out["models"] = {
            "band": band,
            "from": files[0],
            "to": files[-1],
            "rms_deg": rms,
        }
        with open(a.out + ".tmp", "w") as f:
            json.dump(out, f)
        os.replace(a.out + ".tmp", a.out)
        print("%s: %d knots, %s at %s-%s" % (a.out, len(out["fids"]), band, lo, hi))
        return
    n_none = sum(p is None for row in tab["phase_deg"] for p in row)
    print(
        "%d knots, made under start %d (Tau A %s), %d of %d entries empty"
        % (
            len(tab["fids"]),
            tab["made_frame0"],
            tab["t_tr_utc"],
            n_none,
            len(tab["fids"]) * tab["n_inputs"],
        )
    )
    if a.data_frame0:
        try:
            turned(tab, fengine_steps.load(a.steps), a.data_frame0)
            print("turns to start %d" % a.data_frame0)
        except ValueError as e:
            print("does not turn to start %d: %s" % (a.data_frame0, e))


if __name__ == "__main__":
    main()
