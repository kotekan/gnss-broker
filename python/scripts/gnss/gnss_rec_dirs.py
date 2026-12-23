#!/usr/bin/env python3
"""The direction table of the 10-ms record stream: where every satellite is, for the process on
cx40 that steers and sums the nodes' records.

Every EVERY_S seconds this program writes one small file with the unit vector (east, north, up)
from the dishes to each satellite and its rate, from BACK_S before now to AHEAD_S after it: every
10 s for the high satellites (GPS, Galileo, BeiDou, GLONASS, QZSS, SBAS), every 1 s for GuoWang (W)
and CentiSpace (X). A new file replaces the old one by rename, so a reader sees a whole table.

Orbits, all through gnss_ephemeris.predict_all, as the broker's:
  high satellites   the nav files in the broker's cache (gnss_brdc_supply.cached_brdc: read, never
                    fetched) and the broker's extra-nav files
  W, X              the broker's own tables (gw-table), then a table made from the elements alone
                    for what the first does not cover
The site, the extra-nav files and the tables are named in config/gnss_chains_chord.yaml.

When a source fails, the table goes on:
  - A file that is gone or unreadable leaves the records read before in use. Nothing marks the
    satellites; the text at the end of the file names each source's state (ok, stale, missing,
    unreadable) and the log says when it changes.
  - A broadcast record is used up to MAX_AGE_S from its epoch, a W or X record inside its own
    span. After that the satellite has no direction. No direction is ever invented.
  - A new source file that does not reach back keeps the points already made for the past.
  - If this program stops, the last table runs out AHEAD_S later.
Where a satellite's orbit changes to another record, its direction moves to the new one within one
grid step, and the rate shows that step: up to 0.06 deg for GuoWang where only the elements (src 4)
cover one side, thousandths between decoded orbits.
BeiDou's geostationary satellites are left out: gnss_ephemeris does not apply the rotation their
records need and puts them up to 5 deg off. From here they are all on or below the horizon.

File, little endian, no gaps:
  header   HEAD: magic, version, header size, id (unix ms when made), latitude, longitude,
           height, numbers of tracks and points, size of the text, 0
  tracks   TRACK, one per satellite and unbroken stretch of time: point i is at t0 + i dt (unix s,
           UTC). catnum is the catalogue number for W and X, whose satellites share codes, else 0
  points   POINT: u (unit vector), rate (1/s), src
  text     JSON: the sources, their files and states, satellites per system
src, where the direction comes from, higher = less sure: 1 the satellite's own broadcast, 2 the
same with the satellite marked unhealthy, 3 predicted from earlier broadcasts, 4 elements (TLE).
QZSS satellites are also listed under their L6E numbers (PRN + 10).

It can also keep a copy on this host of a JSON file on the NFS home (--copy), for the same process:
the element model. A home that hangs then holds up this program, never the sums.

    gnss_rec_dirs.py [--out FILE] [--once] [--keep DIR] [--copy FROM TO]
                                                          write the table, for ever or once
    gnss_rec_dirs.py --span T0 T1 --out FILE [--brdc FILES] [--gw FILES] [--cs FILES]
                                                          one table for a past time, from the
                                                          source files of that time
    gnss_rec_dirs.py --show FILE                          what a table holds
Reader in Python: Table, below. In C++: kotekan's lib/stages/gnss/gnssRecDirs.hpp.
"""
import argparse
import collections
import glob
import json
import math
import os
import struct
import sys
import time
import warnings
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_brdc_supply  # noqa: E402
import gnss_ephemeris as ge  # noqa: E402

CONFIG = os.path.join(HERE, "..", "..", "..", "config", "gnss_chains_chord.yaml")
DEFAULT_OUT = "/var/tmp/gnss-rec/dirs.bin"
EVERY_S = 10.0
BACK_S = 300.0  # the stream's 60 s ring and a restart, with room
AHEAD_S = 300.0
HIGH_S, LEO_S = 10.0, 1.0  # the grids
KEEP_EVERY_S = 300.0  # --keep: every time is then in two kept tables
# How old a broadcast record may be. An old record against the newer one at the newer one's epoch
# (three days of BRDC, 12-20 to 12-22), 4-6 h old: 99 % within 1.2e-5 (GPS) to 6.3e-5 rad
# (GLONASS) and 2.7e-4 (SBAS), which over 74 m is 0.005, 0.025 and 0.1 cycle at 1.6 GHz.
MAX_AGE_S = 6 * 3600.0
# When a source's newest file reads "stale" (a word in the state; the records' ages decide their
# use). The broker's cache takes a new file every 15 min, the W table is rewritten within
# seconds, the X table every 5 min.
STALE_BRDC_S = 2 * 3600.0
STALE_TABLE_S = 900.0
BDS_GEO = frozenset((*range(1, 6), *range(59, 64)))
SYSTEMS = {
    "gps": "G",
    "gal": "E",
    "bds": "C",
    "glo": "R",
    "qzss": "J",
    "sbas": "S",
    "gw": "W",
    "cs": "X",
}
# Tables made from the elements alone, for when the broker's lacks a satellite.
ELEMENT_TABLES = {
    "W": ["/var/tmp/gnss-guowang/gw_ephem_tle.json"],
    "X": ["/home/kvand/gnss/standalone/run/cs/cs_ephem.json"],
}

MAGIC, VERSION = b"GNSSDIRS", 1
HEAD = struct.Struct("<8sIIq3d4I")
TRACK = np.dtype(
    [
        ("t0", "<f8"),
        ("dt", "<f8"),
        ("prn", "<i4"),
        ("catnum", "<i4"),
        ("first", "<u4"),
        ("n", "<u4"),
        ("sys", "S1"),
        ("pad", "V7"),
    ]
)
POINT = np.dtype([("u", "<f8", 3), ("rate", "<f4", 3), ("src", "<u4")])


def _log(msg):
    print("%s gnss_rec_dirs: %s" % (_utc(time.time()), msg), flush=True)


def _utc(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_broadcast(paths):
    """The high satellites' records, {(system, prn): [record, ...]}."""
    eph = ge.with_qzss_l6e(ge.parse_rinex_nav(paths))
    return {k: v for k, v in eph.items() if not (k[0] == "C" and k[1] in BDS_GEO)}


def load_table(sysc):
    """The reader of W's or X's table files: {(system, (prn, catnum)): [record, ...]}, so that
    satellites on one code stay apart. A record that could not be evaluated refuses the file.
    """

    def load(paths):
        out = {}
        for (s, prn), recs in ge.load_gw_table(paths[0], sysc=sysc).items():
            for r in recs:
                ge.sat_pos_clk(r, float(r["t0_gpst"]))
                if not (
                    r["t1_gpst"] > r["t0_gpst"] and len(r["pos"]) == len(r["vel"]) > 1
                ):
                    raise ValueError("record of %s %s" % (s, prn))
                # Between two records of one satellite the tables leave 4 to 6 s, less than
                # one step of their grid; a step past its end a record is good to ~1 cm.
                r["t1_gpst"] += r["dt"]
                key = (s, (prn, int(r.get("catnum") or 0)))
                out.setdefault(key, []).append(r)
        return out

    return load


class Source:
    """One supply of orbits: its files, the records last read from them, and its state."""

    def __init__(self, name, files, load, stale_s):
        self.name, self.files, self.load, self.stale_s = name, files, load, stale_s
        self.eph, self.sig, self.state = {}, [], None

    def poll(self, now):
        """Read the files if one of them changed; True if there are new records. A failed read
        keeps the old records and is tried again at the next call."""
        sig = []
        for p in self.files():
            try:
                st = os.stat(p)
                sig.append((p, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
        new, state = False, "missing"
        if sig:
            age = now - max(s[1] for s in sig) * 1e-9
            state = "stale" if age > self.stale_s else "ok"
        if sig and sig != self.sig:
            try:
                eph = self.load([s[0] for s in sig])
                if not eph:
                    raise ValueError("no records")
                self.eph, self.sig, new = eph, sig, True
            except Exception as e:  # noqa: BLE001
                state = "unreadable: %s" % str(e)[:100]
        if state != self.state:
            _log("%s: %s (%d satellites)" % (self.name, state, len(self.eph)))
            self.state = state
        return new

    def predict(self, t, site, skip):
        """{(system, prn, catnum): (east, north, up, src)} at unix time t, without `skip`."""
        out = {}
        eph = {k: v for k, v in self.eph.items() if _key(k) not in skip}
        rows = ge.predict_all(
            eph, *site, t, mask_deg=-90.0, max_age=MAX_AGE_S, health_gate=False
        )
        for k, v in rows.items():
            if k[0] in ge.TLE_SYS:
                made = ge.tle_pick(eph[k], ge.gpst_of_utc(t), *site).get("source")
                src = {"nav": 1, "own": 3}.get(made, 4)
            else:
                src = 3 if "clk_sigma_s" in v else 2 if v.get("unhealthy") else 1
            el, az = math.radians(v["el"]), math.radians(v["az"])
            c = math.cos(el)
            out[_key(k)] = (c * math.sin(az), c * math.cos(az), math.sin(el), src)
        return out


def _key(k):
    return (k[0], *k[1]) if k[0] in ge.TLE_SYS else (k[0], k[1], 0)


class Grid:
    """The points of some satellites on one time grid, from sources in order of preference: a
    later source gives only what the ones before it do not cover."""

    def __init__(self, sources, dt):
        self.sources, self.dt = sources, dt
        # grid number -> {(system, prn, catnum): (east, north, up, src)}
        self.points = {}
        # The sources have records the points were not made with.
        self.new = True
        self.error = None

    def update(self, now, t0, t1, site):
        """Make the points from t0 to t1. On an error the points stay as they were, and run
        out, so that one source cannot take the other satellites' directions away."""
        try:
            self.new |= any([s.poll(now) for s in self.sources])
            self.points = self._make(now, t0, t1, site)
            self.new, self.error = False, None
        except Exception as e:  # noqa: BLE001
            if repr(e) != self.error:
                _log("%s: %r" % (self.sources[0].name, e))
            self.error = repr(e)

    def _make(self, now, t0, t1, site):
        points = {}
        k0, k1 = math.floor(t0 / self.dt), math.ceil(t1 / self.dt)
        for k in range(k0, k1 + 1):
            got = self.points.get(k)
            if got is None or self.new:
                was, got = got, {}
                for s in self.sources:
                    got.update(s.predict(k * self.dt, site, got))
                if was and k * self.dt <= now:
                    got = {**was, **got}
            points[k] = got
        return points

    def tracks(self):
        """[(system, prn, catnum, first time, points)], one per satellite and unbroken stretch.
        One point alone cannot be interpolated and is left out."""
        sats = {}
        for k, got in self.points.items():
            for key, v in got.items():
                sats.setdefault(key, []).append((k, *v))
        out = []
        for key, rows in sats.items():
            a = np.array(rows)
            cut = np.flatnonzero(np.diff(a[:, 0]) > 1) + 1
            for run in np.split(a, cut):
                if len(run) < 2:
                    continue
                p = np.zeros(len(run), POINT)
                p["u"], p["src"] = run[:, 1:4], run[:, 4]
                p["rate"] = np.gradient(run[:, 1:4], self.dt, axis=0)
                out.append((*key, run[0, 0] * self.dt, p))
        return out


class Directions:
    def __init__(self, site, grids):
        self.site, self.grids = site, grids

    def build(self, now, t0=None, t1=None):
        """The table's bytes, for t0 .. t1 (default: around now)."""
        t0 = now - BACK_S if t0 is None else t0
        t1 = now + AHEAD_S if t1 is None else t1
        with warnings.catch_warnings():
            # Old GLONASS and SBAS records warn on every call; MAX_AGE_S is the limit here.
            warnings.simplefilter("ignore")
            for g in self.grids:
                g.update(now, t0, t1, self.site)
        head, points, n = [], [], 0
        for g in self.grids:
            for sy, prn, cat, start, p in g.tracks():
                head.append((start, g.dt, prn, cat, n, len(p), sy.encode(), b""))
                points.append(p)
                n += len(p)
        sats = collections.Counter(
            k[0] for k in {(h[6].decode(), h[2], h[3]) for h in head}
        )
        head = np.array(head, TRACK)
        points = np.concatenate(points) if points else np.zeros(0, POINT)
        text = {
            "made": _utc(now),
            "satellites": dict(sorted(sats.items())),
            "sources": [
                {
                    "name": s.name,
                    "state": s.state,
                    "error": g.error,
                    "files": [[p, _utc(m * 1e-9)] for p, m, _ in s.sig],
                }
                for g in self.grids
                for s in g.sources
            ],
        }
        text = json.dumps(text).encode()
        h = HEAD.pack(
            MAGIC,
            VERSION,
            HEAD.size,
            int(round(now * 1e3)),
            *self.site,
            len(head),
            n,
            len(text),
            0,
        )
        return b"".join((h, head.tobytes(), points.tobytes(), text))


def write(path, data):
    """`data` in place of the file at `path`, by rename."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Copy:
    """A JSON file kept as a copy at another place. What is gone or damaged leaves the last copy."""

    def __init__(self, source, to):
        self.source, self.to = source, to
        self.sig, self.said = None, ""

    def look(self):
        """Copy the file if it changed since the last look."""
        try:
            s = os.stat(self.source)
            sig = (s.st_mtime_ns, s.st_size, s.st_ino)
            if sig == self.sig and os.path.exists(self.to):
                return
            with open(self.source, "rb") as f:
                data = f.read()
            json.loads(data)
            write(self.to, data)
            self.sig, said = sig, "copied to %s" % self.to
        except (OSError, ValueError) as e:
            said = "not copied, the last copy stays: %s" % e
        if said != self.said or said.startswith("copied"):
            _log("%s: %s" % (self.source, said))
        self.said = said


class Table:
    """A table file. ValueError if it is not a whole one."""

    def __init__(self, path):
        with open(path, "rb") as f:
            b = f.read()
        if len(b) < HEAD.size:
            raise ValueError("%s: too short" % path)
        h = HEAD.unpack_from(b)
        if h[0] != MAGIC or h[1] != VERSION or h[2] != HEAD.size:
            raise ValueError(
                "%s: not a direction table of version %d" % (path, VERSION)
            )
        self.id, self.site, (nt, np_, nx) = h[3], h[4:7], h[7:10]
        o1 = HEAD.size + nt * TRACK.itemsize
        o2 = o1 + np_ * POINT.itemsize
        if o2 + nx != len(b):
            raise ValueError("%s: %d bytes, not %d" % (path, len(b), o2 + nx))
        self.tracks = np.frombuffer(b, TRACK, nt, HEAD.size)
        self.points = np.frombuffer(b, POINT, np_, o1)
        self.text = json.loads(b[o2:])

    def at(self, sysc, prn, t):
        """dict(u, rate, catnum, src) of the satellite on this number at unix time t, or None.
        Between two points: a straight line, the vector made unit length again. When two
        satellites with one code are up together, the higher one, as the broker
        (gnss_ephemeris.tle_pick)."""
        best = None
        tr = self.tracks
        for i in np.flatnonzero((tr["sys"] == sysc.encode()) & (tr["prn"] == prn)):
            k = tr[i]
            x = (t - k["t0"]) / k["dt"]
            if not 0.0 <= x <= k["n"] - 1:
                continue
            j = min(int(x), int(k["n"]) - 2)
            a, b = self.points[int(k["first"]) + j : int(k["first"]) + j + 2]
            f = x - j
            u = (1.0 - f) * a["u"] + f * b["u"]
            u = u / math.sqrt(u @ u)
            if best is None or u[2] > best["u"][2]:
                best = dict(
                    u=u,
                    rate=(1.0 - f) * a["rate"].astype(float) + f * b["rate"],
                    catnum=int(k["catnum"]),
                    src=int(max(a["src"], b["src"])),
                )
        return best


def sources(config=CONFIG, brdc=None, gw=None, cs=None):
    """(site, grids) of the live table, or from the files given: a nav-file pattern list for
    `brdc`, table files in order of preference for `gw` and `cs`."""
    import yaml

    with open(config) as f:
        cfg = yaml.safe_load(f)
    common = cfg["common"]
    site = tuple(float(common[k]) for k in ("lat", "lon", "alt"))

    def nav_files():
        if brdc is not None:
            return [p for g in brdc for p in sorted(glob.glob(g))]
        extra = (common.get("extra-nav") or "").split(",")
        return gnss_brdc_supply.cached_brdc() + [
            p for g in extra if g for p in sorted(glob.glob(g))
        ]

    tables = {"W": gw, "X": cs}
    for name, chain in cfg["chains"].items():
        sy = SYSTEMS.get(name.split("_")[0])
        if sy in tables and tables[sy] is None and (chain or {}).get("gw-table"):
            tables[sy] = [chain["gw-table"]] + ELEMENT_TABLES[sy]
    grids = [
        Grid([Source("broadcast", nav_files, load_broadcast, STALE_BRDC_S)], HIGH_S)
    ]
    for sy, files in tables.items():
        grids.append(
            Grid(
                [
                    Source(
                        "%s %s" % (sy, p),
                        lambda p=p: [p] if os.path.exists(p) else [],
                        load_table(sy),
                        STALE_TABLE_S,
                    )
                    for p in files or []
                ],
                LEO_S,
            )
        )
    return site, grids


def show(path):
    t = Table(path)
    now = time.time()
    print(
        "%s: table %d, made %s (%.0f s ago), site %s"
        % (path, t.id, t.text["made"], now - t.id * 1e-3, t.site)
    )
    for s in t.text["sources"]:
        print("  %-10s %s" % (s["state"], s["name"]))
        for p, m in s["files"]:
            print("             %s  %s" % (m, p))
    print("  %d tracks, %d points" % (len(t.tracks), len(t.points)))
    for sy, n in sorted(t.text["satellites"].items()):
        k = t.tracks[t.tracks["sys"] == sy.encode()]
        src = np.concatenate(
            [t.points["src"][a : a + b] for a, b in zip(k["first"], k["n"])]
        )
        print(
            "  %s: %d satellites, %s to %s, points by src %s"
            % (
                sy,
                n,
                _utc(k["t0"].min()),
                _utc((k["t0"] + (k["n"] - 1.0) * k["dt"]).max()),
                dict(zip(*(x.tolist() for x in np.unique(src, return_counts=True)))),
            )
        )


def _time(s):
    try:
        return float(s)
    except ValueError:
        return (
            datetime.fromisoformat(s.replace("Z", "+00:00"))
            .replace(tzinfo=timezone.utc)
            .timestamp()
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    files = lambda s: [p for p in s.split(",") if p]  # noqa: E731
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--once", action="store_true", help="write one table and end")
    ap.add_argument(
        "--keep", metavar="DIR", help="also keep a table every 5 min, DIR/<day>/"
    )
    ap.add_argument(
        "--copy",
        nargs=2,
        metavar=("FROM", "TO"),
        help="also copy a JSON file when it changes",
    )
    ap.add_argument(
        "--span",
        nargs=2,
        type=_time,
        metavar=("T0", "T1"),
        help="one table from T0 to T1 (UTC, ISO or unix s)",
    )
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--brdc", type=files, help="nav files (patterns, comma separated)")
    ap.add_argument("--gw", type=files, help="GuoWang tables, best first")
    ap.add_argument("--cs", type=files, help="CentiSpace tables, best first")
    ap.add_argument("--show", metavar="FILE")
    a = ap.parse_args()
    if a.show:
        return show(a.show)
    copy = Copy(*a.copy) if a.copy else None
    if copy:
        copy.look()
    d = Directions(*sources(a.config, a.brdc, a.gw, a.cs))
    if a.span or a.once:
        return write(a.out, d.build(time.time(), *(a.span or ())))
    kept = 0.0
    while True:
        now = time.time()
        try:
            data = d.build(now)
            write(a.out, data)
            if a.keep and now - kept >= KEEP_EVERY_S:
                day = time.strftime("%Y%m%d", time.gmtime(now))
                write(os.path.join(a.keep, day, "dirs_%d.bin" % round(now * 1e3)), data)
                kept = now
        except Exception as e:  # noqa: BLE001  (the last table stands; try again)
            _log("no new table: %r" % e)
        if copy:
            copy.look()
        time.sleep(max(1.0, EVERY_S - (time.time() - now)))


if __name__ == "__main__":
    main()
