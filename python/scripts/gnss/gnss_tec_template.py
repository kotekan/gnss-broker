#!/usr/bin/env python3
"""Direction template for gnss_tec_chord.py's arcs, built against a reference station.

    gnss_tec_template.py build --ref DRAO*.rnx --series /data/e20261204 ... --out tmpl.npz
    gnss_tec_template.py score --store tmpl.npz
    gnss_tec_template.py apply --store tmpl.npz --series /tmp/tec_chord --out /tmp/tec_tmpl

gnss_tec_chord.py's relative slant TEC carries a carrier error of tens of mm of
geometry-free path that depends on the satellite's direction: it is the same for every
satellite that crosses that direction, and it held over the two weeks 2026-11-21..12-04
(fixtures/tec_1205: template_coinc.py, template_days.py, template_track.py). An IGS station
next to the array sees the same ionosphere (DRAO is 290 m from the CHORD reference), so our
arc minus the station's carrier geometry-free arc is that error.

build   Every stretch where one of our arcs and one of the station's overlap goes into the
        store: epoch, direction and (ours - station) in TECU at the station's epochs. Both
        arcs are relative, so each stretch carries an unknown constant.
score   Each stored stretch against the template made from the other stretches: what the
        template leaves of the error, per pair and day.
apply   Takes the template out of a series. The output has gnss_tec_chord.py's file layout
        (gnss_tec_movie.py reads it), with the arcs cut into the template's pieces.

The template of an arc is made only from passes that run along it: stored stretches that
stay within --radius-deg of it for at least --min-run-s. A map in pixels of direction, one
constant per stretch, does little where tracks merely cross (Galileo E5a x E1C: 32.5 ->
29.3 mm), because two crossing tracks share one pixel and the stretch constants are free.
The passes along an arc are levelled against each other where they overlap along it (never
against the arc itself) and averaged. Passes that overlap nothing already placed start a
new piece with a constant of its own, so the template is known per piece up to a constant,
and apply writes each piece as an arc of its own with its mean removed. Samples no pass
runs along are left out (--keep-uncovered writes them too, uncorrected).

On 2026-11-21..12-04, each day against the other twelve (score: TECU rms within a piece,
before -> after; share of samples covered): E5a x E1C 0.20 -> 0.09 (71 %), E5a x E6 0.36 ->
0.21 (79 %), E5b x E6 0.58 -> 0.28 (78 %), L5 x L2C 1.75 -> 0.63 (90 %), L5 x L1 C/A 0.26
-> 0.19 (71 %). From earlier days only, Galileo's coverage grows with its 10-day repeat:
18 % of E5a x E1C after 3 days, 55 % after 8, 74 % after 11; GPS repeats daily (73 % after
one). 12-05, a later day that is not in that store, through apply and then against DRAO on
the same pieces: E5a x E1C 0.17 -> 0.08 (82 % of the epochs DRAO matches), E5a x E6 0.34 ->
0.18 (88 %), E5b x E6 0.59 -> 0.24 (88 %), L5 x L2C 2.04 -> 0.86 (97 %), L5 x L1 C/A 0.29
-> 0.22 (92 %).

A store holds one phase convention of the fleet. A node binary that changes the convention
of the per-satellite polarisation weights (kotekan kv/pol-transport, on the fleet since
2026-12-07) changes the error, and stretches from before and after must not share a store
(build --after / --before). A series taken after the change is corrected with a store from
before it by apply --gauge-dir, from a log of one node's gauge.
"""
import argparse
import calendar
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_tec_chord as gtc  # noqa: E402

# chain -> (RINEX system letter, carrier observable). The codes are the ones DRAO records;
# it has no BeiDou and no GPS L1C pilot.
REF_OBS = {
    "gal_e5a": ("E", "L5Q"),
    "gal_e5b": ("E", "L7Q"),
    "gal_e6": ("E", "L6C"),
    "gal_e1c": ("E", "L1C"),
    "gps_l5": ("G", "L5Q"),
    "gps_l2c": ("G", "L2L"),
    "gps_l1ca": ("G", "L1C"),
}
LEAP_S = 18.0  # GPS - UTC, used when the RINEX header gives none
REF_GAP_S = 95.0  # a station arc ends at a gap longer than this
REF_STEP_TECU = 2.0  # ... or at a change this large between two epochs: a slip, not sky
REF_BEND_TECU = 1.0  # ... or where two successive changes differ by this much
MIN_STRETCH = 20  # station epochs an overlap needs to be stored
MIN_OVERLAP = 4  # samples two passes must share along an arc to be levelled
GAUGE_GAP_S = 10.0  # the logged gauge is followed across holes up to this long
GAUGE_TURN = 1.5  # rad between two samples; beyond it the number of turns is not known


def read_ref(path, want):
    """RINEX 3 observation file -> [(t_unix, {sat: {code: (cycles, lli)}})], carriers in
    `want` ({system letter: set of codes}) only."""
    types, ep, leap = {}, [], LEAP_S
    with open(path, errors="replace") as fh:
        cur = None
        for line in fh:
            if "SYS / # / OBS TYPES" in line:
                if line[0] != " ":
                    cur = line[0]
                    types[cur] = line[7:60].split()
                else:
                    types[cur] += line[7:60].split()
            elif "LEAP SECONDS" in line:
                leap = float(line[:6])
            elif "END OF HEADER" in line:
                break
        cols = {
            s: [(i, nm) for i, nm in enumerate(names) if nm in want.get(s, ())]
            for s, names in types.items()
        }
        t, rows = None, None
        for line in fh:
            if line.startswith(">"):
                if rows:
                    ep.append((t, rows))
                tm = time.strptime(line[2:18], "%Y %m %d %H %M")
                t = calendar.timegm(tm) + float(line[18:29]) - leap
                rows = {} if line[31:32] == "0" else None
            elif rows is not None and len(line) > 3 and cols.get(line[0]):
                v = {}
                for i, nm in cols[line[0]]:
                    f = line[3 + 16 * i : 3 + 16 * i + 14].strip()
                    if f:
                        lli = line[3 + 16 * i + 14 : 3 + 16 * i + 15].strip()
                        v[nm] = (float(f), int(lli) if lli.isdigit() else 0)
                if v:
                    rows[line[0:3].replace(" ", "0")] = v
        if rows:
            ep.append((t, rows))
    return ep


def ref_arcs(ep, a, b):
    """The station's carrier geometry-free arcs of the pair (a, b), in TECU with
    gnss_tec_chord.py's sign: {prn: [(t, tecu)]}. An arc ends at a gap, a loss-of-lock flag
    or a carrier jump."""
    (sysc, ca), (_, cb) = REF_OBS[a], REF_OBS[b]
    fa, fb = gtc.FREQ[a], gtc.FREQ[b]
    mpt = gtc.K * (1.0 / fa**2 - 1.0 / fb**2)
    ser = {}
    for t, rows in ep:
        for sat, v in rows.items():
            if sat[0] != sysc or ca not in v or cb not in v:
                continue
            # RINEX carriers are range-like (rho - I), ours are -rho + I: the station's
            # geometry-free combination with our sign is b - a.
            gf = v[cb][0] * gtc.C / fb - v[ca][0] * gtc.C / fa
            ser.setdefault(int(sat[1:]), []).append(
                (t, gf / mpt, (v[ca][1] & 1) or (v[cb][1] & 1))
            )
    out = {}
    for prn, rows in ser.items():
        r = np.array(rows, float)
        r = r[np.argsort(r[:, 0], kind="stable")]
        t, x = r[:, 0], r[:, 1]
        brk = np.zeros(len(t), bool)
        brk[0] = True
        dt, d1 = np.diff(t), np.diff(x)
        brk[1:] |= (dt > REF_GAP_S) | (r[1:, 2] > 0) | (np.abs(d1) > REF_STEP_TECU)
        d2 = np.abs(d1[1:] - d1[:-1])
        brk[2:] |= (d2 > REF_BEND_TECU) & (dt[1:] < REF_GAP_S) & (dt[:-1] < REF_GAP_S)
        idx = np.flatnonzero(brk).tolist() + [len(t)]
        out[prn] = [(t[i:k], x[i:k]) for i, k in zip(idx[:-1], idx[1:]) if k - i >= 10]
    return out


def unit(az_deg, el_deg):
    """Direction as a unit vector (east, north, up)."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], 1)


def load_series(prefix):
    """gnss_tec_chord.py's output, sorted by (arc, t): (columns, {arc id: (lo, hi)}, arcs)."""
    S = np.load(prefix + "_series.npz")
    o = np.lexsort((S["t"], S["arc"]))
    col = {k: S[k][o] for k in ("t", "sys", "prn", "arc", "tecu", "az", "el")}
    b = np.flatnonzero(np.r_[True, col["arc"][1:] != col["arc"][:-1], True])
    span = {int(col["arc"][i]): (int(i), int(k)) for i, k in zip(b[:-1], b[1:])}
    with open(prefix + "_arcs.json") as fh:
        arcs = json.load(fh)
    return col, span, arcs


def stretches(col, span, arcs, pair, ref, t_min=-np.inf, t_max=np.inf, match_s=1.0):
    """Our arcs of one pair against the station's: one row per overlap stretch,
    (prn, t, e, u) at the station's epochs in t_min..t_max with e = ours - station in
    TECU, ours being the sample nearest to the epoch (within match_s)."""
    out = []
    for a in arcs:
        if a["pair"] != pair or a["arc"] not in span or a["prn"] not in ref:
            continue
        lo, hi = span[a["arc"]]
        t, x = col["t"][lo:hi], col["tecu"][lo:hi]
        az, el = col["az"][lo:hi], col["el"][lo:hi]
        for td, xd in ref[a["prn"]]:
            j = np.clip(np.searchsorted(t, td), 1, len(t) - 1)
            j = np.where(np.abs(t[j - 1] - td) < np.abs(t[j] - td), j - 1, j)
            ok = (np.abs(t[j] - td) <= match_s) & (td >= t[0]) & (td <= t[-1])
            ok &= (td >= t_min) & (td < t_max)
            ok &= np.isfinite(az[j]) & np.isfinite(el[j]) & np.isfinite(xd)
            ok &= np.isfinite(x[j])
            if ok.sum() < MIN_STRETCH:
                continue
            out.append((a["prn"], td[ok], (x[j] - xd)[ok], unit(az[j[ok]], el[j[ok]])))
    return out


class Store:
    """The stored stretches: per sample its pair, stretch, satellite, epoch, error (TECU)
    and direction; the samples of a stretch are contiguous and in time order."""

    KEYS = ("pair", "sid", "prn", "t", "e", "u")

    def __init__(self, pairs, pair, sid, prn, t, e, u):
        self.pairs = [str(p) for p in pairs]
        self.pair, self.sid, self.prn = pair, sid, prn
        self.t, self.e, self.u = t, e, u
        b = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1], True])
        if not len(sid):
            b = np.zeros(1, int)
        self.lo, self.hi = b[:-1], b[1:]
        self.row = np.repeat(np.arange(len(self.lo)), self.hi - self.lo)
        self.s_t0, self.s_t1 = t[self.lo], t[self.hi - 1]
        self._index = None

    @classmethod
    def from_rows(cls, pairs, rows):
        """rows: [(pair index, prn, t, e, u)], one per stretch."""
        if not rows:
            z, zi = np.zeros(0), np.zeros(0, int)
            return cls(pairs, zi, zi, zi, z, z, np.zeros((0, 3)))
        n = [len(r[2]) for r in rows]
        return cls(
            pairs,
            np.repeat([r[0] for r in rows], n).astype(np.int16),
            np.repeat(np.arange(len(rows)), n).astype(np.int32),
            np.repeat([r[1] for r in rows], n).astype(np.int16),
            np.concatenate([r[2] for r in rows]),
            np.concatenate([r[3] for r in rows]),
            np.concatenate([r[4] for r in rows]),
        )

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["pairs"], *(z[k] for k in cls.KEYS))

    def save(self, path):
        with open(path, "wb") as fh:
            np.savez_compressed(
                fh,
                pairs=np.array(self.pairs),
                **{k: getattr(self, k) for k in self.KEYS},
            )

    def rows(self, keep=None):
        """Back to from_rows()'s list, of the stretches `keep` (a mask) selects."""
        return [
            (
                int(self.pair[lo]),
                int(self.prn[lo]),
                self.t[lo:hi],
                self.e[lo:hi],
                self.u[lo:hi],
            )
            for k, (lo, hi) in enumerate(zip(self.lo, self.hi))
            if keep is None or keep[k]
        ]

    def index(self, rmax):
        """cell_index() of the stored directions, kept between arcs."""
        if self._index is None or self._index[0] != rmax:
            self._index = (rmax, cell_index(self.u, rmax))
        return self._index[1]

    def of_pair(self, name):
        if name not in self.pairs:
            return Store.from_rows(self.pairs, [])
        return Store.from_rows(
            self.pairs, self.rows(self.pair[self.lo] == self.pairs.index(name))
        )


def _cells(u, rmax):
    """Cell key of each direction: a grid of rmax cells in the (east, north) cosines."""
    big = int(2.0 / rmax) + 4
    x = np.floor(u[:, 0] / rmax).astype(np.int64)
    y = np.floor(u[:, 1] / rmax).astype(np.int64)
    return x, y, lambda x, y: (x + big) * (4 * big) + (y + big)


def cell_index(su, rmax):
    """The stored directions in cell order, for neighbours(): (order, sorted keys)."""
    x, y, key = _cells(su, rmax)
    order = np.argsort(key(x, y), kind="stable")
    return order, key(x, y)[order]


def neighbours(u, su, rmax, index=None):
    """Every (i, j, chord) with |u[i] - su[j]| <= rmax: each point against the nine
    cells around its own."""
    order, ks = index or cell_index(su, rmax)
    tx, ty, key = _cells(u, rmax)
    I, J = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            k = key(tx + dx, ty + dy)
            lo, hi = np.searchsorted(ks, k, "left"), np.searchsorted(ks, k, "right")
            cnt = hi - lo
            tot = int(cnt.sum())
            if not tot:
                continue
            first = np.repeat(np.cumsum(cnt) - cnt, cnt)
            I.append(np.repeat(np.arange(len(u)), cnt))
            J.append(order[np.repeat(lo, cnt) + np.arange(tot) - first])
    if not I:
        z = np.zeros(0, int)
        return z, z, np.zeros(0)
    i, j = np.concatenate(I), np.concatenate(J)
    d = np.sqrt(((u[i] - su[j]) ** 2).sum(1))
    m = d <= rmax
    return i[m], j[m], d[m]


def along(u, i, j, st):
    """The stored error at the point of the stretch's track nearest to u[i]: linear
    between the nearest stored sample j and its neighbour on the side u[i] lies."""
    val = st.e[j].copy()
    for step in (1, -1):
        jn = np.clip(j + step, 0, len(st.e) - 1)
        v = st.u[jn] - st.u[j]
        vv = (v * v).sum(1)
        s = ((u[i] - st.u[j]) * v).sum(1) / np.where(vv > 0, vv, 1.0)
        ok = (st.row[jn] == st.row[j]) & (vv > 0) & (s > 0) & (s <= 1)
        val[ok] = st.e[j[ok]] + s[ok] * (st.e[jn[ok]] - st.e[j[ok]])
    return val


def level(n, runs):
    """Runs [(index array into the arc, stored error there)] -> (template, passes, piece).

    From the longest run on: the run that shares most samples with what is placed is
    shifted by its mean difference from the template there and averaged in; a run that
    shares nothing starts a piece of its own; one that bridges two pieces joins them.
    The template is nan, and piece -1, where no run lies."""
    runs = sorted(runs, key=lambda r: -len(r[0]))
    tsum, tcnt, piece = np.zeros(n), np.zeros(n, int), np.full(n, -1)
    npiece = 0
    while runs:
        best, bov = None, 0
        for q, (idx, _) in enumerate(runs):
            ov = int((tcnt[idx] > 0).sum())
            if ov > bov:
                best, bov = q, ov
        if best is None or bov < MIN_OVERLAP:
            idx, v = runs.pop(0)
            if (tcnt[idx] > 0).any():
                continue  # shares too few samples with a piece to be levelled: left out
            tsum[idx] += v - v.mean()
            tcnt[idx] += 1
            piece[idx] = npiece
            npiece += 1
            continue
        idx, v = runs.pop(best)
        m = tcnt[idx] > 0
        pcs = np.unique(piece[idx][m])
        keep = pcs[int(np.argmax([(piece[idx][m] == p).sum() for p in pcs]))]
        mk = m & (piece[idx] == keep)
        shift = np.mean(tsum[idx][mk] / tcnt[idx][mk] - v[mk])
        for p in pcs:
            if p == keep:
                continue
            # the other piece is moved onto this run, then carries the kept piece's label
            mp = m & (piece[idx] == p)
            sel = piece == p
            dlt = np.mean((v[mp] + shift) - tsum[idx][mp] / tcnt[idx][mp])
            tsum[sel] += dlt * tcnt[sel]
            piece[sel] = keep
        tsum[idx] += v + shift
        tcnt[idx] += 1
        piece[idx] = keep
    tm = np.full(n, np.nan)
    c = tcnt > 0
    tm[c] = tsum[c] / tcnt[c]
    return tm, tcnt, piece


def usable(st, t0, t1, min_lag_s, history_s):
    """The stretches a template for an arc spanning t0..t1 may use: none closer in time
    than min_lag_s (the arc's own pass is in the store when a stored day is processed
    again); with history_s, only those that ended within history_s before the arc."""
    gap = np.maximum(st.s_t0 - t1, t0 - st.s_t1)
    ok = gap >= min_lag_s
    if history_s:
        ok &= (st.s_t1 <= t0) & (t0 - st.s_t1 <= history_s)
    return ok


def template(u, t, st, ok, radius_deg, min_run_s):
    """Template along an arc sampled at directions u and epochs t (regular, ~30 s) from
    the store's stretches `ok` selects: (template, passes, piece) per sample."""
    n = len(t)
    if n < 2 or not len(st.e):
        return np.full(n, np.nan), np.zeros(n, int), np.full(n, -1)
    step = float(np.median(np.diff(t)))
    rmax = 2.0 * math.sin(math.radians(radius_deg) / 2.0)
    i, j, d = neighbours(u, st.u, rmax, st.index(rmax))
    m = ok[st.row[j]]
    i, j, d = i[m], j[m], d[m]
    # per arc sample and stretch, the nearest stored sample
    o = np.lexsort((d, st.row[j], i))
    i, j = i[o], j[o]
    row = st.row[j]
    m = np.r_[True, (i[1:] != i[:-1]) | (row[1:] != row[:-1])][: len(i)]
    i, j, row = i[m], j[m], row[m]
    if not len(i):
        return level(n, [])
    val = along(u, i, j, st)
    o = np.lexsort((i, row))
    i, row, val = i[o], row[o], val[o]
    # a run: one stretch on consecutive samples of the arc
    brk = (row[1:] != row[:-1]) | (i[1:] != i[:-1] + 1)
    brk |= (t[i[1:]] - t[i[:-1]]) > 1.5 * step
    b = np.flatnonzero(np.r_[True, brk, True])
    need = max(2, int(round(min_run_s / step)))
    return level(
        n, [(i[a:c], val[a:c]) for a, c in zip(b[:-1], b[1:]) if c - a >= need]
    )


def day_of(t):
    return time.strftime("%Y%m%d", time.gmtime(t))


def utc(s):
    return float(calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")))


def cmd_build(args):
    series = [load_series(p) for p in args.series]
    names = sorted({a["pair"] for _, _, arcs in series for a in arcs})
    pairs = []
    for nm in names:
        a, b = nm.split(" x ")
        if a in REF_OBS and b in REF_OBS and (not args.pair or nm in args.pair):
            pairs.append(nm)
        else:
            print("%-20s not built" % nm)
    want = {}
    for nm in pairs:
        for c in nm.split(" x "):
            want.setdefault(REF_OBS[c][0], set()).add(REF_OBS[c][1])
    ep = []
    for path in args.ref:
        ep += read_ref(path, want)
    ep.sort(key=lambda r: r[0])
    print("%d reference epochs in %d file(s)" % (len(ep), len(args.ref)))
    old = Store.load(args.add_to) if args.add_to else None
    allp = list(old.pairs) if old else []
    allp += [p for p in pairs if p not in allp]
    rows = []
    for nm in pairs:
        ref = ref_arcs(ep, *nm.split(" x "))
        new = []
        for col, span, arcs in series:
            new += stretches(col, span, arcs, nm, ref, args.after, args.before)
        days = {day_of(r[1][0]) for r in new}
        rows += [(allp.index(nm),) + r for r in new]
        print(
            "%-20s %4d stretches, %6d samples on %s"
            % (nm, len(new), sum(len(r[1]) for r in new), " ".join(sorted(days)) or "-")
        )
        if old:
            # the stored stretches of this pair stay, except on the days built again
            keep = old.pair[old.lo] == old.pairs.index(nm) if nm in old.pairs else None
            if keep is not None:
                keep &= np.array([day_of(t) not in days for t in old.s_t0], bool)
                rows += old.rows(keep)
    if old:
        other = np.array([old.pairs[p] not in pairs for p in old.pair[old.lo]], bool)
        rows += old.rows(other)
    rows.sort(key=lambda r: (r[0], r[2][0], r[1]))
    st = Store.from_rows(allp, rows)
    st.save(args.out)
    print("wrote %s: %d stretches, %d samples" % (args.out, len(st.lo), len(st.e)))


def cmd_score(args):
    full = Store.load(args.store)
    days = set(args.day.split(",")) if args.day else None
    for nm in full.pairs:
        if args.pair and nm not in args.pair:
            continue
        st = full.of_pair(nm)
        a, b = nm.split(" x ")
        mm = abs(gtc.K * (1 / gtc.FREQ[a] ** 2 - 1 / gtc.FREQ[b] ** 2)) * 1e3
        print(
            "== %s (%.1f mm per TECU): %d stretches, %d samples on %d days"
            % (nm, mm, len(st.lo), len(st.e), len({day_of(t) for t in st.s_t0}))
        )
        acc = {}
        for r, (lo, hi) in enumerate(zip(st.lo, st.hi)):
            day = day_of(st.s_t0[r])
            if days and day not in days:
                continue
            ok = usable(
                st,
                st.s_t0[r],
                st.s_t1[r],
                args.min_lag_h * 3600.0,
                args.history_days * 86400.0,
            )
            ok[r] = False
            tm, cnt, piece = template(
                st.u[lo:hi], st.t[lo:hi], st, ok, args.radius_deg, args.min_run_s
            )
            rec = acc.setdefault(day, [0, 0, 0.0, 0.0, 0, 0])
            rec[0] += hi - lo
            used = 0
            for p in np.unique(piece[piece >= 0]):
                sel = piece == p
                if sel.sum() < MIN_STRETCH:
                    continue
                e = st.e[lo:hi][sel]
                res = e - tm[sel]
                rec[1] += int(sel.sum())
                rec[2] += float(((e - e.mean()) ** 2).sum())
                rec[3] += float(((res - res.mean()) ** 2).sum())
                rec[4] += 1
                used = 1
            rec[5] += used
        tot = [0, 0, 0.0, 0.0, 0, 0]
        for day in sorted(acc) + ["ALL"]:
            rec = tot if day == "ALL" else acc[day]
            if day != "ALL":
                tot = [x + y for x, y in zip(tot, rec)]
            if not rec[1]:
                print("  %-8s none of %d covered" % (day, rec[0]))
                continue
            raw, res = math.sqrt(rec[2] / rec[1]), math.sqrt(rec[3] / rec[1])
            print(
                "  %-8s %6d of %6d covered (%2.0f %%), %.1f pieces per covered stretch:"
                " %.2f -> %.2f TECU (%5.1f -> %5.1f mm)"
                % (
                    day,
                    rec[1],
                    rec[0],
                    100.0 * rec[1] / rec[0],
                    rec[4] / max(rec[5], 1),
                    raw,
                    res,
                    raw * mm,
                    res * mm,
                )
            )


def load_gauge(gdir, band, t0, t1):
    """The gauge log of one band (fixtures/tec_1205/gauge_log.py: a file per UTC day,
    lines {"t", "w": {prn: [arg w0, pol-0 share]}}) over t0..t1:
    {prn: (t, arg w0 unwrapped, segment)}. The segment number changes wherever the gauge
    cannot be followed: a hole in the log, or a turn of more than GAUGE_TURN between two
    samples."""
    acc = {}
    d = int((t0 - 60.0) // 86400)
    while d * 86400.0 <= t1 + 60.0:
        path = os.path.join(gdir, "%s_%s.jsonl" % (band, day_of(d * 86400.0)))
        d += 1
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for ln in fh:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if t0 - 60.0 <= r["t"] <= t1 + 60.0:
                    for prn, w in r["w"].items():
                        acc.setdefault(int(prn), []).append((r["t"], w[0]))
    out = {}
    for prn, rows in acc.items():
        r = np.array(rows)
        t, g = r[:, 0], r[:, 1]
        dg = (np.diff(g) + np.pi) % (2.0 * np.pi) - np.pi
        brk = (np.diff(t) > GAUGE_GAP_S) | (np.abs(dg) > GAUGE_TURN)
        out[prn] = (t, np.r_[g[0], g[0] + np.cumsum(dg)], np.r_[0, np.cumsum(brk)])
    return out


def gauge_at(g, t):
    """The gauge (rad) and its segment at the epochs t; segment -1 where it is not known."""
    if g is None or len(g[0]) < 2:
        return np.zeros(len(t)), np.full(len(t), -1)
    tg, ang, seg = g
    j = np.clip(np.searchsorted(tg, t), 1, len(tg) - 1)
    ok = (t >= tg[0]) & (t <= tg[-1]) & (seg[j - 1] == seg[j])
    return np.interp(t, tg, ang), np.where(ok, seg[j], -1)


def cmd_apply(args):
    full = Store.load(args.store)
    col, span, arcs = load_series(args.series)
    stores, gauges = {}, {}
    out, summary, stats = [], [], {}
    for a in arcs:
        if a["arc"] not in span:
            continue
        nm = a["pair"]
        if nm not in stores:
            stores[nm] = full.of_pair(nm)
        st = stores[nm]
        lo, hi = span[a["arc"]]
        t, x = col["t"][lo:hi], col["tecu"][lo:hi]
        az, el = col["az"][lo:hi], col["el"][lo:hi]
        n = hi - lo
        rec = stats.setdefault(nm, [0, 0, 0, 0, 0])
        rec[0] += n
        rec[2] += 1
        # --gauge-dir: the series turned back into the store's convention, and cut where
        # the gauge of either band was not followed (the turn count is lost there)
        xs, key = x, np.zeros(n, np.int64)
        if args.gauge_dir:
            term = np.zeros(n)
            for band, sign in zip(nm.split(" x "), (1.0, -1.0)):
                if band not in gauges:
                    gauges[band] = load_gauge(
                        args.gauge_dir, band, col["t"].min(), col["t"].max()
                    )
                g, seg = gauge_at(gauges[band].get(a["prn"]), t)
                term += sign * gtc.C / gtc.FREQ[band] * g / (2.0 * np.pi)
                key = np.where((key >= 0) & (seg >= 0), key * 100003 + seg, -1)
            fa, fb = (gtc.FREQ[band] for band in nm.split(" x "))
            xs = x - term / (gtc.K * (1.0 / fa**2 - 1.0 / fb**2))
            rec[4] += int((key < 0).sum())
        b = np.flatnonzero(np.r_[True, key[1:] != key[:-1], True])
        # the template is made at the stored cadence, then read at every sample
        cad = (
            float(np.median(np.diff(st.t[st.lo[0] : st.hi[0]]))) if len(st.lo) else 30.0
        )
        every = max(1, int(round(cad / max(np.median(np.diff(t)), 1e-3))))
        ok = usable(
            st, t[0], t[-1], args.min_lag_h * 3600.0, args.history_days * 86400.0
        )
        done = np.zeros(n, bool)
        parts = []
        for i0, i1 in zip(b[:-1], b[1:]):
            if key[i0] < 0 or i1 - i0 < 2:
                continue
            k = np.unique(np.r_[np.arange(i0, i1, every), i1 - 1])
            u = unit(az[k], el[k])
            k, u = k[np.isfinite(u).all(1)], u[np.isfinite(u).all(1)]
            tm, cnt, piece = template(u, t[k], st, ok, args.radius_deg, args.min_run_s)
            for p in np.unique(piece[piece >= 0]):
                kp = k[piece == p]
                if t[kp[-1]] - t[kp[0]] < args.min_piece_s:
                    continue
                sl = slice(int(kp[0]), int(kp[-1]) + 1)
                tmv = np.interp(t[sl], t[kp], tm[piece == p])
                parts.append((sl, xs[sl] - tmv, tmv, int(np.median(cnt[piece == p]))))
                done[sl] = True
        if args.keep_uncovered:
            b = np.flatnonzero(np.r_[True, done[1:] != done[:-1], True])
            for i0, i1 in zip(b[:-1], b[1:]):
                if not done[i0] and t[i1 - 1] - t[i0] >= args.min_piece_s:
                    sl = slice(int(i0), int(i1))
                    parts.append((sl, x[sl], np.zeros(i1 - i0), 0))
        for sl, y, tmv, npass in sorted(parts, key=lambda q: q[0].start):
            y = y - y.mean()
            arc = len(summary)
            m = sl.stop - sl.start
            out.append(
                {
                    "t": t[sl],
                    "sys": col["sys"][lo:hi][sl],
                    "prn": col["prn"][lo:hi][sl],
                    "arc": np.full(m, arc, np.int32),
                    "tecu": y,
                    "az": az[sl],
                    "el": el[sl],
                    "tmpl": tmv - tmv.mean(),
                    "tmpl_n": np.full(m, npass, np.int16),
                }
            )
            s = dict(a)
            s.update(
                arc=arc,
                source_arc=a["arc"],
                template_passes=npass,
                n=m,
                span_s=round(float(t[sl][-1] - t[sl][0]), 1),
                range_TECU=round(float(y.max() - y.min()), 3),
                rms_TECU=round(float(y.std()), 3),
            )
            if sl.start:
                s["starts_at"] = "template"
            summary.append(s)
            if npass:
                rec[1] += m
                rec[3] += 1
    for nm, rec in sorted(stats.items()):
        print(
            "%-20s %7d of %7d samples covered (%2.0f %%): %d arcs -> %d pieces%s"
            % (
                nm,
                rec[1],
                rec[0],
                100.0 * rec[1] / max(rec[0], 1),
                rec[2],
                rec[3],
                "; no gauge on %d samples" % rec[4] if args.gauge_dir else "",
            )
        )
    if not out:
        sys.exit("no arc of %s has a pass of the store along it" % args.series)
    o = np.argsort(np.concatenate([q["t"] for q in out]), kind="stable")
    with open(args.out + "_series.npz", "wb") as fh:
        np.savez_compressed(
            fh, **{c: np.concatenate([q[c] for q in out])[o] for c in out[0]}
        )
    with open(args.out + "_arcs.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    print("wrote %s_series.npz (%d arcs)" % (args.out, len(summary)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument(
            "--radius-deg",
            type=float,
            default=0.3,
            help="a stored pass runs along an arc while it is within this of it",
        )
        p.add_argument(
            "--min-run-s",
            type=float,
            default=240.0,
            help="... for at least this long; a track that only crosses is not used",
        )
        p.add_argument(
            "--min-lag-h",
            type=float,
            default=12.0,
            help="stored stretches closer in time than this to the arc are not used "
            "(a sidereal repeat is 23.9 h away)",
        )
        p.add_argument(
            "--history-days",
            type=float,
            default=0.0,
            help="use only stretches that ended at most this many days before the arc "
            "starts, and none after it; 0 = the whole store",
        )

    p = sub.add_parser(
        "build", help="store our arcs' error against a reference station"
    )
    p.add_argument(
        "--ref", nargs="+", required=True, help="RINEX 3 observation file(s)"
    )
    p.add_argument(
        "--series", nargs="+", required=True, help="gnss_tec_chord.py --out prefix(es)"
    )
    p.add_argument("--out", required=True, help="the store (.npz)")
    p.add_argument(
        "--add-to",
        default=None,
        help="an existing store to extend: its stretches are kept, except those of the "
        "pairs and UTC days built here",
    )
    p.add_argument(
        "--pair",
        action="append",
        default=[],
        help='pair as in _arcs.json ("gal_e5a x gal_e1c"), repeatable; default: every '
        "pair of the series the station records both carriers of",
    )
    p.add_argument(
        "--after",
        type=utc,
        default=-np.inf,
        help="store only station epochs from this time on (YYYY-MM-DDTHH:MM:SSZ): the "
        "end of a change of the fleet's phase convention",
    )
    p.add_argument(
        "--before",
        type=utc,
        default=np.inf,
        help="store only station epochs before this time",
    )
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("score", help="each stored stretch against the others' template")
    p.add_argument("--store", required=True)
    p.add_argument("--pair", action="append", default=[])
    p.add_argument("--day", default=None, help="score only these UTC days (comma list)")
    common(p)
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("apply", help="take the template out of a series")
    p.add_argument("--store", required=True)
    p.add_argument("--series", required=True, help="gnss_tec_chord.py --out prefix")
    p.add_argument("--out", required=True, help="prefix of the corrected series")
    p.add_argument(
        "--min-piece-s", type=float, default=300.0, help="shorter pieces are dropped"
    )
    p.add_argument(
        "--gauge-dir",
        default=None,
        help="the series is in the kv/pol-transport convention and the store in the "
        "one before it (pol 0's sub-beam): turn each band's carrier back by the gauge "
        "logged in this directory (gauge_log.py), carrier cycles - arg w0 / 2 pi",
    )
    p.add_argument(
        "--keep-uncovered",
        action="store_true",
        help="also write the stretches no pass runs along, uncorrected (tmpl_n = 0)",
    )
    common(p)
    p.set_defaults(fn=cmd_apply)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
