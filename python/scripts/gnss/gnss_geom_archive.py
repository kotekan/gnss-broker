#!/usr/bin/env python3
"""Satellite geometry for one UTC day from the orbit archive only (orbit_archive.py's tree): no
network, no BRDC cache, so a product built from it can be rebuilt to the same directions.

  orbits   the last archived copies of the IGS merged broadcast dailies (S and R) of the day, the
           day before and the day after; gx10's decoded records; the hourly odd-satellite
           pointing files that cover the day, newest first.
  health   predict_all(health_gate=False): a satellite marked unhealthy still transmits. Its rows
           are marked, not dropped.
  grid     one evaluation per minute, at its midpoint (as the cube); a row is interpolated
           between two ADJACENT minutes only, so no direction is invented across a gap.
  railing  closest_sep_deg / closest_sat over every satellite above the horizon, unhealthy and
           odd ones included, plus GuoWang from the archived element set nearest the day's noon
           and the code library as it stood that day.

    rows_geometry(day, sys_, prn, t_unix, bore) -> dict of per-row arrays (see the function)
    gnss_geom_archive.py DAY [--bore AZ EL]      build (or load) the day's table, print coverage

Per row: orbit_src (0 no orbit: direction NaN; 1 broadcast record; 2 broadcast record of a
satellite marked unhealthy; 3 not broadcast: predicted from decoded records or a TLE pointing
record) and orbit_age_s (time since the record's epoch; GLONASS records are state vectors and
degrade past about an hour).

A day is FINAL when the archive holds the day's last copy of the S daily (stamped in the day's
last 20 min) or the day ended more than 3 days ago. Only then is its file list pinned and its
table cached, in <pin>/<day>/ (sources.txt lists the archive files). Before that, table() gives
a PROVISIONAL table from the newest archived copies, held in memory only, good up to its
`horizon` (the stamp of the newest daily copy, at most ~15 min old) + 2 h, and extended when a
caller needs later times and the archive has a newer copy. rows_geometry() returns
provisional=True and the horizon for it; nothing provisional is ever written to the pin
directory.

env: ORBIT_ARCHIVE_ROOT (as orbit_archive.py), GEOM_PIN (default <archive root>/../geom_pin).
"""
import calendar
import glob
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_beam_cube as bc  # noqa: E402
from gnss_ephemeris import QZSS_L6E_OFFSET, QZSS_PRN_OFFSET  # noqa: E402

GEOM_VERSION = 2
ARCH = os.environ.get("ORBIT_ARCHIVE_ROOT", "/mnt/cs00/data/kvand/orbit_archive")
PIN = os.environ.get(
    "GEOM_PIN", os.path.join(os.path.dirname(ARCH.rstrip("/")), "geom_pin")
)
SITE_SCRIPTS = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "scripts", "gnss", "site")
)
R_SITE = 6366.0e3 + 545.0  # m, geocentric radius at 49.3 N (+ height)
GRID_S = bc.GEOM_BIN_S
HIDDEN_TLE = bc.GW_HIDDEN_TLE


def _stamp(path):
    """Unix time of the source file's own mtime, from the archive name <name>__<YYYYmmddTHHMMSSZ>.<ext>."""
    s = os.path.basename(path).split("__")[-1][:16]
    return calendar.timegm(time.strptime(s, "%Y%m%dT%H%M%SZ"))


def _copies(source, name):
    return sorted(glob.glob("%s/%s/*/*/%s__*" % (ARCH, source, name)), key=_stamp)


def _zcat(path):
    if path.endswith(".zst"):
        return subprocess.run(
            ["zstd", "-q", "-dc", path], capture_output=True, check=True
        ).stdout
    with open(path, "rb") as f:
        return f.read()


def day_unix_of(day):
    return calendar.timegm(time.strptime(day, "%Y%m%d"))


def _doy(day_unix, off=0):
    g = time.gmtime(day_unix + off * 86400)
    return "%04d%03d" % (g.tm_year, g.tm_yday)


def daily_horizon(day):
    """Unix stamp of the newest archived copy of the day's own S or R daily. In the day's first minutes none is
    archived yet (the first copy of a day comes ~00:25Z): then the newest copy of the day BEFORE, whose records
    reach across midnight as well as any provisional copy's do (0.0 if neither)."""
    d0 = day_unix_of(day)
    for off in (0, -1):
        st = [
            _stamp(c)
            for k in ("S", "R")
            for c in _copies("brdc-daily", "BRDC00WRD_%s_%s0000_01D_MN" % (k, _doy(d0, off)))
        ]
        if st:
            return float(max(st))
    return 0.0


def is_final(day):
    """The archive will not get better orbits for this day: its S daily's last copy is in (stamped in the
    day's last 20 min or later), or the day ended more than 3 days ago."""
    d0 = day_unix_of(day)
    if time.time() > d0 + 4 * 86400:
        return True
    st = [
        _stamp(c) for c in _copies("brdc-daily", "BRDC00WRD_S_%s0000_01D_MN" % _doy(d0))
    ]
    return bool(st) and max(st) >= d0 + 86400 - 1200


def _library_at(t):
    """(bytes, where from) of the GuoWang code library as it stood at t, or None."""
    if SITE_SCRIPTS not in sys.path:
        sys.path.insert(0, SITE_SCRIPTS)
    import orbit_archive

    try:
        return orbit_archive.library_at(t)
    except BaseException as e:  # noqa: BLE001 -- SystemExit when no library is found
        print(
            "  geom_archive: no archived GuoWang library at %s (%s)"
            % (orbit_archive.utc(t), e)
        )
        return None


def _materialise(day, tmp, d):
    """Write the day's orbit files into `tmp`, best first; -> [kind, path the reader uses (under d), archive path]."""
    day_unix = day_unix_of(day)
    src = []

    def doy(off):
        return _doy(day_unix, off)

    for off in (0, -1, 1):
        for kind in ("S", "R"):
            c = _copies("brdc-daily", "BRDC00WRD_%s_%s0000_01D_MN" % (kind, doy(off)))
            if c:
                src.append(
                    ["daily", c[-1], c[-1]]
                )  # .rnx.gz is stored as it is: read in place
    for off in (0, -1, 1):
        c = _copies("gx10-nav", "gx10_decoded_%s" % doy(off))
        if c:
            p = os.path.join(tmp, "gx10_decoded_%s.rnx" % doy(off))
            with open(p, "wb") as f:
                f.write(_zcat(c[-1]))
            src.append(["decoded", p.replace(tmp, d), c[-1]])
    pt = [
        c
        for c in _copies("chord-oddsat-pointing", "chord_pointing")
        if day_unix - 9 * 3600 <= _stamp(c) <= day_unix + 86400 + 3600
    ]
    for c in reversed(
        pt
    ):  # newest first: the shortest prediction wins a same-epoch tie
        p = os.path.join(
            tmp, "pointing_%s.rnx" % os.path.basename(c).split("__")[-1][:16]
        )
        with open(p, "wb") as f:
            f.write(_zcat(c))
        src.append(["pointing", p.replace(tmp, d), c])
    # GuoWang: the archived element set fetched nearest the day's noon -> 3-line TLE
    best = None
    for f in glob.glob(
        os.path.join(ARCH, "tle-guowang", "*", "*", "gp_hulianwang_*.csv.zst")
    ):
        dt = abs(_stamp(f) - (day_unix + 43200))
        if best is None or dt < best[0]:
            best = (dt, f)
    if best is not None:
        from sgp4 import exporter, omm
        from sgp4.api import Satrec

        p = os.path.join(tmp, "gw_%sT12.tle" % day)
        with open(p, "w") as out:
            for fields in omm.parse_csv(io.StringIO(_zcat(best[1]).decode())):
                sat = Satrec()
                omm.initialize(sat, fields)
                l1, l2 = exporter.export_tle(sat)
                out.write("%s\n%s\n%s\n" % (fields["OBJECT_NAME"], l1, l2))
            if os.path.exists(
                HIDDEN_TLE
            ):  # satellites not in the public set (not archived: the live file)
                with open(HIDDEN_TLE) as h:
                    out.write(h.read())
        src.append(
            [
                "gw_tle",
                p.replace(tmp, d),
                best[1] + (" + " + HIDDEN_TLE if os.path.exists(HIDDEN_TLE) else ""),
            ]
        )
    lib = _library_at(day_unix + 43200)
    if lib is not None:
        p = os.path.join(tmp, "guowang_1202_db.json")
        with open(p, "wb") as f:
            f.write(lib[0])
        src.append(["gw_library", p.replace(tmp, d), lib[1]])
    return src


def pin(day):
    """The FINAL day's orbit files, best first, as local paths; made once per day in PIN/<day>/ (atomic rename)."""
    d = os.path.join(PIN, day)
    if os.path.exists(os.path.join(d, "sources.txt")):
        with open(os.path.join(d, "sources.txt")) as f:
            return d, [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
    if not is_final(day):
        raise RuntimeError(
            "geom_archive: %s is not final in the orbit archive yet: not pinned (use table())"
            % day
        )
    tmp = "%s.tmp.%s.%d" % (d, os.uname().nodename, os.getpid())
    os.makedirs(tmp, exist_ok=True)
    src = _materialise(day, tmp, d)
    with open(os.path.join(tmp, "sources.txt"), "w") as f:
        for s in src:
            f.write("\t".join(s) + "\n")
    os.makedirs(PIN, exist_ok=True)
    try:
        os.rename(tmp, d)
    except OSError:  # another job made it first
        subprocess.run(["rm", "-rf", tmp], check=False)
    with open(os.path.join(d, "sources.txt")) as f:
        return d, [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]


class DayTable:
    """Every satellite's (el, az, range, record age, source) at each minute midpoint of the day (+-3 min),
    and per minute the satellite nearest the boresight. Cached as PIN/<day>/table_v2_<bore>.npz.
    """

    def __init__(self, day, bore, provisional=False, prev=None):
        self.day, self.bore = day, tuple(float(x) for x in bore)
        self.day_unix = calendar.timegm(time.strptime(day, "%Y%m%d"))
        self.m0 = int(self.day_unix // GRID_S) - 3
        self.nm = int(86400 // GRID_S) + 7
        self.tg = (self.m0 + np.arange(self.nm)) * GRID_S + GRID_S / 2
        self.provisional, self.horizon = bool(provisional), None
        if provisional:
            # In memory only. The unpacked files live in a private temporary directory for as long as this
            # table does (GuowangSky reads two of them later); nothing goes to PIN.
            self._tmp = tempfile.mkdtemp(prefix="geomprov_%s_" % day)
            self.dir = self._tmp
            self.src = _materialise(day, self._tmp, self._tmp)
            self.horizon = daily_horizon(day)
            self._compute(prev)
            return
        self.dir, self.src = pin(day)
        cache = os.path.join(
            self.dir,
            "table_v%d_az%.2f_el%.2f.npz" % (GEOM_VERSION, self.bore[0], self.bore[1]),
        )
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=False)
            self.keys = [str(k) for k in z["keys"]]
            self.tab = z["tab"]
            self.csep, self.cname = z["csep"], z["cname"]
            return
        self._compute(None)
        tmp = "%s.tmp.%s.%d.npz" % (cache, os.uname().nodename, os.getpid())
        np.savez_compressed(
            tmp,
            keys=np.array(self.keys),
            tab=self.tab,
            csep=self.csep,
            cname=self.cname,
        )
        os.replace(tmp, cache)

    def __del__(self):
        t = getattr(self, "_tmp", None)
        if t and os.path.isdir(t):
            shutil.rmtree(t, ignore_errors=True)

    def _compute(self, prev):
        """Fill the table. Provisional: only minutes up to horizon + 2 h (later ones stay empty), and minutes
        more than an hour before the previous provisional table's horizon are taken from it.
        """
        import warnings

        eph = bc.parse_rinex_nav(
            [s[1] for s in self.src if s[0] in ("daily", "decoded", "pointing")]
        )
        sats = {}
        csep = np.full(self.nm, np.inf)
        cname = np.full(self.nm, "", "U8")
        todo = np.ones(self.nm, bool)
        if self.provisional:
            todo &= self.tg <= self.horizon + 7200.0
            if prev is not None and prev.horizon:
                old = self.tg < prev.horizon - 3600.0
                for k, a in zip(prev.keys, prev.tab):
                    sats[k] = np.full((self.nm, 5), np.nan)
                    sats[k][old] = a[old]
                csep[old], cname[old] = prev.csep[old], prev.cname[old]
                todo &= ~old
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )  # "record propagated beyond ..." once per call: the age column says it
            for i, t in enumerate(self.tg):
                if not todo[i]:
                    continue
                try:
                    out = (
                        bc.predict_all(
                            eph,
                            bc.LAT,
                            bc.LON,
                            bc.ALT,
                            float(t),
                            mask_deg=-90.0,
                            max_age=86400.0,
                            health_gate=False,
                        )
                        or {}
                    )
                except Exception as e:  # noqa: BLE001
                    print("  geom_archive: predict_all failed at %d (%s)" % (t, e))
                    out = {}
                for (sy, prn), v in out.items():
                    if v is None or v.get("el") is None:
                        continue
                    k = "%s%d" % (sy, prn)
                    a = sats.setdefault(k, np.full((self.nm, 5), np.nan))
                    srcc = 3 if "clk_sigma_s" in v else (2 if v.get("unhealthy") else 1)
                    a[i] = (
                        v["el"],
                        v["az"],
                        v["range_m"],
                        v.get("toe_age_s", np.nan),
                        srcc,
                    )
                    if v["el"] > 0.0:
                        dsep = float(bc.angsep_deg(v["az"], v["el"], *self.bore))
                        if dsep < csep[i]:
                            csep[i], cname[i] = dsep, k
        self.keys = sorted(sats)
        self.tab = (
            np.array([sats[k] for k in self.keys])
            if sats
            else np.zeros((0, self.nm, 5))
        )
        self.csep, self.cname = csep, cname

    def sat(self, sys_, prn):
        # QZSS L6E numbers a satellite PRN + 10 (203..212); the orbit is under its own PRN
        if sys_ == "J" and prn > QZSS_PRN_OFFSET + QZSS_L6E_OFFSET:
            prn -= QZSS_L6E_OFFSET
        k = "%s%d" % (sys_, prn)
        return self.tab[self.keys.index(k)] if k in self.keys else None


_TABLES = {}
_PROV_CHECK = (
    {}
)  # day -> (time of the last look at the archive, newest daily stamp seen)


def table(day, bore, t_need=None):
    """The day's table: the pinned one when the day is final, else a provisional one (see the module text).
    t_need: the latest unix time the caller will ask for; a provisional table is extended when that is within
    15 min of its horizon, or past it, and the archive has a newer daily copy (looked up at most once a minute).
    """
    bore = tuple(float(x) for x in bore)
    k = (day, bore)
    if k in _TABLES:
        return _TABLES[k]
    if os.path.exists(os.path.join(PIN, day, "sources.txt")) or is_final(day):
        _TABLES[k] = DayTable(day, bore)
        _TABLES.pop((day, bore, "prov"), None)
        return _TABLES[k]
    kp = (day, bore, "prov")
    cur = _TABLES.get(kp)
    if cur is not None and (t_need is None or t_need < cur.horizon - 900.0):
        return cur
    last = _PROV_CHECK.get(day)
    if cur is not None and last is not None and time.time() - last[0] < 60.0:
        return cur
    newest = daily_horizon(day)
    _PROV_CHECK[day] = (time.time(), newest)
    if cur is None or newest > cur.horizon:
        for kk in [x for x in _TABLES if x[:2] == ("gw", day)]:
            _TABLES.pop(kk)
        _TABLES[kp] = DayTable(day, bore, provisional=True, prev=cur)
    return _TABLES[kp]


def rows_geometry(day, sys_, prn, t, bore, guowang=True):
    """Geometry of product rows (prn[R], t[R] = window centre, unix s) of one system on one UTC day.
    -> dict: az_deg, el_deg, range_m, nadir_deg, orbit_src (int8), orbit_age_s (float32), closest_sep_deg,
       closest_sat (S8), sources (archive paths), version, provisional (True: the day is not final in the
       archive, see the module text; rows later than horizon + 2 h have no direction), horizon (unix, or None).
    """
    prn = np.asarray(prn)
    t = np.asarray(t, float)
    tb = table(day, bore, t_need=float(np.max(t)) if len(t) else None)
    R = len(t)
    az = np.full(R, np.nan)
    el = np.full(R, np.nan)
    rng = np.full(R, np.nan)
    age = np.full(R, np.nan, np.float32)
    osrc = np.zeros(R, np.int8)
    k0 = (
        np.floor((t - GRID_S / 2) / GRID_S).astype(np.int64) - tb.m0
    )  # grid point at or before t
    w = (t - tb.tg[np.clip(k0, 0, tb.nm - 1)]) / GRID_S
    inside = (k0 >= 0) & (k0 + 1 < tb.nm)
    for p_ in np.unique(prn):
        a = tb.sat(sys_, int(p_))
        if a is None:
            continue
        m = np.flatnonzero((prn == p_) & inside)
        i0 = k0[m]
        g0, g1 = a[i0], a[i0 + 1]
        ok = np.isfinite(g0[:, 0]) & np.isfinite(
            g1[:, 0]
        )  # two ADJACENT minutes: nothing across a gap
        m, g0, g1, ww = m[ok], g0[ok], g1[ok], w[m][ok]

        def unit(g):
            e, z = np.radians(g[:, 0]), np.radians(g[:, 1])
            return np.column_stack(
                [np.cos(e) * np.sin(z), np.cos(e) * np.cos(z), np.sin(e)]
            )

        v = unit(g0) * (1 - ww)[:, None] + unit(g1) * ww[:, None]
        v /= np.linalg.norm(v, axis=1)[:, None]
        el[m] = np.degrees(np.arcsin(v[:, 2]))
        az[m] = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
        rng[m] = g0[:, 2] * (1 - ww) + g1[:, 2] * ww
        near = np.where((ww < 0.5)[:, None], g0, g1)
        age[m] = near[:, 3]
        osrc[m] = np.maximum(g0[:, 4], g1[:, 4]).astype(
            np.int8
        )  # the worse of the two records' marks
    rs = np.sqrt(R_SITE**2 + rng**2 + 2 * R_SITE * rng * np.sin(np.radians(el)))
    with np.errstate(invalid="ignore"):
        nadir = np.degrees(
            np.arcsin(np.clip(R_SITE * np.cos(np.radians(el)) / rs, -1, 1))
        )
    km = np.clip((t // GRID_S).astype(np.int64) - tb.m0, 0, tb.nm - 1)
    csep = tb.csep[km].copy()
    cname = tb.cname[km].astype("U8")
    gw_note = "none"
    if guowang:
        tle = [s[1] for s in tb.src if s[0] == "gw_tle"]
        lib = [s[1] for s in tb.src if s[0] == "gw_library"]
        if tle:
            try:
                key = ("gw", day, tb.horizon)
                if key not in _TABLES:
                    _TABLES[key] = bc.GuowangSky(
                        tb.day_unix, lib[0] if lib else None, tle[0]
                    )
                ut, uinv = np.unique(t, return_inverse=True)
                sep, who = _TABLES[key].near(ut, tb.bore)
                gwsep = np.asarray(sep, float)[uinv.ravel()]
                who = np.asarray(who)[uinv.ravel()]
                closer = gwsep < csep
                csep = np.where(closer, gwsep, csep)
                cname = np.where(closer, who, cname)
                gw_note = os.path.basename(tle[0])
            except BaseException as e:  # noqa: BLE001 -- sys.exit inside GuowangSky
                print("  GuoWang geometry unavailable (%s): GNSS satellites only" % e)
    return dict(
        az_deg=az,
        el_deg=el,
        range_m=rng,
        nadir_deg=nadir,
        orbit_src=osrc,
        orbit_age_s=age,
        closest_sep_deg=csep,
        closest_sat=np.array([str(x)[:8] for x in cname], "S8"),
        sources=[s[0] + " " + s[2].replace(ARCH + "/", "") for s in tb.src],
        guowang=gw_note,
        version=GEOM_VERSION,
        provisional=tb.provisional,
        horizon=tb.horizon,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("day", help="YYYYMMDD (UTC)")
    ap.add_argument(
        "--bore",
        type=float,
        nargs=2,
        default=(bc.BORE_AZ, bc.BORE_EL),
        metavar=("AZ", "EL"),
    )
    args = ap.parse_args()
    day, bore = args.day, tuple(args.bore)
    t0 = time.time()
    tb = table(day, bore)
    if tb.provisional:
        print(
            "%s is NOT final in the archive: provisional table, horizon %s UTC"
            % (day, time.strftime("%H:%M:%S", time.gmtime(tb.horizon)))
        )
    print(
        "%s: %d orbit files (%s), %d satellites, table in %.0f s"
        % (
            day,
            len(tb.src),
            ", ".join(
                "%d %s" % (sum(s[0] == k for s in tb.src), k)
                for k in ("daily", "decoded", "pointing", "gw_tle", "gw_library")
            ),
            len(tb.keys),
            time.time() - t0,
        )
    )
    core = slice(3, 3 + 1440)
    for sy in "GRECJS":
        ks = [k for k in tb.keys if k[0] == sy]
        if not ks:
            continue
        cov = np.array(
            [np.isfinite(tb.sat(k[0], int(k[1:]))[core, 0]).mean() for k in ks]
        )
        s2 = [k for k in ks if (tb.sat(k[0], int(k[1:]))[core, 4] == 2).any()]
        s3 = [k for k in ks if (tb.sat(k[0], int(k[1:]))[core, 4] == 3).any()]
        part = ["%s:%.0f%%" % (k, 100 * c) for k, c in zip(ks, cov) if c < 0.999]
        print(
            "  %s: %d sats; not the whole day: %s; marked unhealthy at some time: %s; not broadcast: %s"
            % (
                sy,
                len(ks),
                " ".join(part) or "none",
                " ".join(s2) or "none",
                " ".join(s3) or "none",
            )
        )
