#!/usr/bin/env python3
"""The orbit archive: every orbit, clock and code table CHORD's GNSS tracking reads, kept so a
later analysis can ask what was known at a given time. Cron, on cx40.

    */5 * * * *  flock -n /var/tmp/gnss-logs/.orbit_archive.lock /home/kvand/gnss/gnss-broker/scripts/gnss/site/orbit_archive.py collect

Most of these files are rewritten in place (the site standalone's decoded GuoWang arcs and
CentiSpace tables, the broker's GuoWang table, the TLE caches), and some exist nowhere else.
`collect` copies each one that changed into

    <root>/<source>/<YYYY>/<DOY>/<name>__<mtime YYYYmmddTHHMMSSZ><ext>[.zst]

dated by the file's own mtime (UTC), and appends a line to that day's index.jsonl: name, mtime,
when it was saved, sha256 and size of the original bytes, path. A file is saved only when its
sha256 differs from the last one saved for it, and at most once per its source's cadence. Files
already compressed (.gz, .zip) are stored as they are; everything else through zstd -19.
The nav relay's hourly capture is too big to keep whole: nav_signs.py's file of each signal is
saved instead, under the signal's own source (NAV_SIGNS; name, sha256 and size are that file's).
One capture per run, after the other sources, and only once it has been still for STILL_S.
Nothing in the archive is ever rewritten or removed by this script. The first run takes every
file the globs match, so it also backfills what the caches still hold.

Reading:
    orbit_archive.py at SOURCE UTC [--name NAME] [-o OUT]   the newest copy with mtime <= UTC
    orbit_archive.py library-at UTC [-o OUT]                the GuoWang code library at UTC:
        the archived copy, or before the archive began, kv/gw1202's history in git
    orbit_archive.py coverage [SOURCE]                       first/last mtime and count per name
    orbit_archive.py sources                                 the source table
From Python: at(source, t, name=None) -> (path, entry) and read(path) -> bytes.

env: ORBIT_ARCHIVE_ROOT (default /mnt/cs00/data/kvand/orbit_archive),
     ORBIT_ARCHIVE_LOG (default /var/tmp/gnss-logs/orbit_archive.log).
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import nav_signs

ROOT = os.environ.get("ORBIT_ARCHIVE_ROOT", "/mnt/cs00/data/kvand/orbit_archive")
LOG = os.environ.get("ORBIT_ARCHIVE_LOG", "/var/tmp/gnss-logs/orbit_archive.log")
HOME = os.path.expanduser("~")
SITE = "/home/kvand/gnss/standalone/run"
GW_REPO = "/home/kvand/gnss/gw1202-wt"
GW_LIB_REL = "python/scripts/gnss/guowang/guowang_1202_db.json"
GW_BRANCH = "kv/gw1202"

# name: (base directory, globs relative to it, cadence s, what it is). A file's name in the
# archive is its path under the base directory with "/" as "__".
SOURCES = {
    "site-gw": (
        SITE + "/gw",
        ["gw_site_live.json", "gw_site_live_state.json", "gw_relay.json"],
        300,
        "site standalone: GuoWang decoded arcs and per-pass terms",
    ),
    "site-cs": (
        SITE + "/cs",
        ["cs_ephem_corr.json", "cs_ephem.json"],
        300,
        "site standalone: CentiSpace table, corrected and plain",
    ),
    "site-cs-omm": (
        SITE + "/cs/omm",
        ["cs05_omm_latest.json"],
        0,
        "CelesTrak OMMs for CentiSpace-1 Group 05 (omm_refresh.py; the dated copies sit beside it)",
    ),
    "site-naveph": (
        SITE + "/navdec",
        ["nav_eph_*.json"],
        300,
        "site standalone: decoded broadcast ephemerides per message type",
    ),
    "site-timemarks": (
        SITE + "/navdec",
        ["timemarks_*.json"],
        3600,
        "site standalone: nav-message time marks (rolling window)",
    ),
    "site-navpay": (
        SITE + "/navpay",
        ["nav_payload_*.json"],
        3600,
        "site standalone: nav-message payloads (rolling window)",
    ),
    "site-oddsat": (
        SITE + "/oddsat",
        ["pointing.rnx", "outbox/*.rnx"],
        300,
        "site standalone: odd-satellite pointing and decoded R25 RINEX",
    ),
    "broker-gw": (
        "/var/tmp/gnss-guowang",
        ["gw_ephem.json"],
        3600,
        "the GuoWang table the broker reads (gw_nav_table's output)",
    ),
    "broker-gw-pages": (
        "/var/tmp/gnss-guowang",
        ["nav_pages_live.json"],
        300,
        "the GuoWang wipe pages the broker reads",
    ),
    "broker-cs": (
        "/var/tmp/gnss-guowang",
        ["cs_ephem.json", "cs_ephem.json.bak_*", "gw_ephem_navshadow.json"],
        300,
        "the CentiSpace table the broker reads (and earlier tables kept beside it)",
    ),
    "chord-oddsat-pointing": (
        HOME + "/gnss/fixtures/obs/oddsat_pointing",
        ["chord_pointing.rnx"],
        3600,
        "gnss-oddsat-pointing's predicted records (C58, R25)",
    ),
    "gx10-nav": (
        "/home/gnss_tunnel/oddsats/gx10_nav",
        ["*"],
        3600,
        "gx10's decoded R25 RINEX, clock and CentiSpace products",
    ),
    "tle-gnss": (
        HOME + "/.cache/kotekan_gps",
        ["tle_*.txt"],
        0,
        "CelesTrak GNSS groups as the broker's cache holds them",
    ),
    "tle-guowang": (
        HOME + "/.cache/guowang",
        ["gp_hulianwang_*.csv", "hulianwang_*.tle", "published_hulianwang*.tle"],
        0,
        "GuoWang TLEs: CelesTrak fetches and the published set",
    ),
    "gp-celestrak": (
        HOME + "/.cache/celestrak_gp",
        ["gp_*_2*.csv"],
        0,
        "CelesTrak GP catalogues as OMM CSV (gp_refresh.py's dated copies, not _latest)",
    ),
    "brdc-daily": (
        HOME + "/.cache/kotekan_gps",
        ["BRDC00WRD_*_01D_MN.rnx.gz", "CAS0OPSRAP_*_DCB.BIA.gz"],
        0,
        "IGS merged broadcast ephemerides and DCB, one file per day",
    ),
    "brdc-hourly": (
        HOME + "/.cache/kotekan_gps",
        ["hourly_MN.rnx.gz", "offline/*/hourly_MN.rnx.gz"],
        3600,
        "the broker's merge of today's broadcast ephemerides, as it stood",
    ),
    "gw-census": (
        "/home/kvand/gnss/builds/gwcensus",
        ["census.json", "slots.json"],
        600,
        "the GuoWang transmit/silence census (site monitor, every 10 min)",
    ),
    "gw-census-events": (
        "/home/kvand/gnss/builds/gwcensus",
        ["events.jsonl"],
        21600,
        "the census's event log (append-only: a copy every 6 h)",
    ),
    "gw-library": (
        GW_REPO + "/python/scripts/gnss/guowang",
        ["guowang_1202_db.json"],
        0,
        "the GuoWang 1202 code library (also in git, " + GW_BRANCH + ")",
    ),
}
STORED_AS_IS = (".gz", ".zip", ".zst")
STILL_S = 600.0
NAV_SIGNS = {}  # source: the relay's signal code
try:
    for _sig, _name in nav_signs.signals().items():
        NAV_SIGNS[nav_signs.source_of(_name)] = _sig
        SOURCES[nav_signs.source_of(_name)] = (
            "/home/kvand/gnss/fixtures/obs/nav_symbols",
            ["nav_symbols_*.bin"],
            0,
            "%s: the data symbols in the nav relay's hourly capture (nav_signs.py)"
            % _name,
        )
except Exception as _e:  # the relay's module does not load: the other sources go on
    NAV_SIGNS_ERROR = "%s: %s" % (type(_e).__name__, _e)
else:
    NAV_SIGNS_ERROR = None


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), msg)
    try:
        with open(LOG, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    print(line)


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


def parse_utc(s):
    s = s.strip().replace(" ", "T").rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d", "%Y%m%dT%H%M%S"):
        try:
            return (
                dt.datetime.strptime(s, fmt).replace(tzinfo=dt.timezone.utc).timestamp()
            )
        except ValueError:
            pass
    raise ValueError("not a UTC time: %r" % s)


def day_dir(source, t):
    d = utc(t)
    return os.path.join(ROOT, source, "%04d" % d.year, "%03d" % d.timetuple().tm_yday)


def state_path(source):
    return os.path.join(ROOT, ".state", source + ".json")


def load_state(source):
    try:
        with open(state_path(source)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_state(source, st):
    p = state_path(source)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as fh:
        json.dump(st, fh, indent=1, sort_keys=True)
    os.replace(p + ".tmp", p)


def files_of(source):
    base, globs = SOURCES[source][0], SOURCES[source][1]
    out = set()
    for g in globs:
        for p in glob.glob(os.path.join(base, g)):
            if os.path.isfile(p):
                out.add(p)
    return base, sorted(out)


def read_whole(path):
    """The file's bytes and mtime, or None while it is being written (mtime or size moved during
    the read, or a .json that does not parse)."""
    s0 = os.stat(path)
    with open(path, "rb") as fh:
        data = fh.read()
    s1 = os.stat(path)
    if (s0.st_mtime, s0.st_size) != (s1.st_mtime, s1.st_size) or len(
        data
    ) != s1.st_size:
        return None
    if path.endswith(".json"):
        try:
            json.loads(data)
        except ValueError:
            return None
    return data, s1.st_mtime


def collect_nav_signs(sources, now):
    """Save, in one pass, every signal of `sources` (all in NAV_SIGNS) that the oldest still
    capture with one not yet saved holds. (files saved, bytes stored)"""
    st = {source: load_state(source) for source in sources}
    n, stored = 0, 0
    for p in files_of(sources[0])[1]:
        name = os.path.splitext(os.path.basename(p))[0] + ".jsonl"
        try:
            s0 = os.stat(p)
            if now - s0.st_mtime < STILL_S:
                continue
            mtime = round(s0.st_mtime, 3)
            todo = {
                NAV_SIGNS[source]: source
                for source in sources
                if st[source].get(name, {}).get("mtime") != mtime
            }
            if not todo:
                continue
            for sig, data in nav_signs.extract(p, set(todo)):
                s1 = os.stat(p)
                if (s0.st_mtime, s0.st_size) != (s1.st_mtime, s1.st_size):
                    break
                source = todo[sig]
                e = store(source, name, data, s0.st_mtime)
                if e:
                    n += 1
                    stored += os.path.getsize(os.path.join(ROOT, e["path"]))
                sha = hashlib.sha256(data).hexdigest()
                st[source][name] = {
                    "sha256": sha,
                    "saved": round(now, 3),
                    "mtime": mtime,
                }
                save_state(source, st[source])
            break
        except FileNotFoundError:  # the relay deleted it
            continue
        except Exception as e:  # one bad file must not end the run
            log("%s: %s: %s" % (os.path.basename(p), type(e).__name__, e))
    return n, stored


def store(source, name, data, mtime):
    stamp = utc(mtime).strftime("%Y%m%dT%H%M%SZ")
    stem, ext = os.path.splitext(name)
    if name.endswith(".rnx.gz"):
        stem, ext = name[: -len(".rnx.gz")], ".rnx.gz"
    d = day_dir(source, mtime)
    os.makedirs(d, exist_ok=True)
    as_is = name.endswith(STORED_AS_IS)
    out = os.path.join(d, "%s__%s%s%s" % (stem, stamp, ext, "" if as_is else ".zst"))
    if os.path.exists(out):
        return None
    tmp = out + ".tmp"
    if as_is:
        with open(tmp, "wb") as fh:
            fh.write(data)
    else:
        subprocess.run(["zstd", "-q", "-19", "-f", "-o", tmp], input=data, check=True)
    os.replace(tmp, out)
    entry = {
        "name": name,
        "mtime": round(mtime, 3),
        "saved": round(time.time(), 3),
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "path": os.path.relpath(out, ROOT),
    }
    with open(os.path.join(d, "index.jsonl"), "a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    return entry


def collect(sources):
    now = time.time()
    saved, stored_bytes, busy, missing, signs = 0, 0, 0, [], []
    for source in sources:
        cadence = SOURCES[source][2]
        base, paths = files_of(source)
        if not paths:
            missing.append(source)
            continue
        if source in NAV_SIGNS:
            signs.append(source)
            continue
        st = load_state(source)
        for p in paths:
            name = os.path.relpath(p, base).replace("/", "__")
            last = st.get(name)
            if last and now - last["saved"] < cadence:
                continue
            try:
                got = read_whole(p)
            except OSError:
                got = None
            if got is None:
                busy += 1
                continue
            data, mtime = got
            sha = hashlib.sha256(data).hexdigest()
            if last and last["sha256"] == sha:
                continue
            e = store(source, name, data, mtime)
            if e:
                st[name] = {"sha256": sha, "saved": e["saved"], "mtime": e["mtime"]}
                saved += 1
                stored_bytes += os.path.getsize(os.path.join(ROOT, e["path"]))
        save_state(source, st)
    if signs:
        n, b = collect_nav_signs(signs, now)
        saved, stored_bytes = saved + n, stored_bytes + b
    if NAV_SIGNS_ERROR:
        log("nav signs not collected: %s" % NAV_SIGNS_ERROR)
    log(
        "collect: %d saved (%.1f MB stored), %d being written (next run), sources with no files: %s"
        % (saved, stored_bytes / 1e6, busy, ", ".join(missing) or "none")
    )


def entries(source, t_lo, t_hi):
    """Index entries of `source` whose mtime falls in [t_lo, t_hi], oldest first."""
    out = []
    t = t_lo
    days = set()
    while t <= t_hi + 86400:
        days.add(day_dir(source, t))
        t += 86400
    for d in sorted(days):
        try:
            with open(os.path.join(d, "index.jsonl")) as fh:
                for line in fh:
                    e = json.loads(line)
                    if t_lo <= e["mtime"] <= t_hi:
                        out.append(e)
        except OSError:
            pass
    return sorted(out, key=lambda e: e["mtime"])


def at(source, t, name=None, lookback_days=30):
    """The archived copy of `source` (of file `name`, or of any) with the newest mtime <= t: its
    path and index entry, or (None, None)."""
    es = [
        e
        for e in entries(source, t - lookback_days * 86400, t)
        if name is None or e["name"] == name
    ]
    if not es:
        return None, None
    e = es[-1]
    return os.path.join(ROOT, e["path"]), e


def read(path):
    if path.endswith(".zst"):
        return subprocess.run(
            ["zstd", "-q", "-dc", path], capture_output=True, check=True
        ).stdout
    with open(path, "rb") as fh:
        data = fh.read()
    return data


def library_at(t):
    """The GuoWang code library as it stood at t: (bytes, where it came from)."""
    path, e = at("gw-library", t, "guowang_1202_db.json", lookback_days=3650)
    if path:
        return read(path), "archive %s" % e["path"]
    when = utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")
    sha = subprocess.run(
        [
            "git",
            "-C",
            GW_REPO,
            "log",
            "-1",
            "--format=%H",
            "--before=" + when,
            GW_BRANCH,
            "--",
            GW_LIB_REL,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not sha:
        raise SystemExit(
            "no library before %s in the archive or in %s" % (when, GW_BRANCH)
        )
    data = subprocess.run(
        ["git", "-C", GW_REPO, "show", "%s:%s" % (sha, GW_LIB_REL)],
        capture_output=True,
        check=True,
    ).stdout
    return data, "git %s %s" % (GW_BRANCH, sha[:11])


def coverage(sources):
    for source in sources:
        names = {}
        n_files = 0
        for idx in glob.glob(os.path.join(ROOT, source, "*", "*", "index.jsonl")):
            with open(idx) as fh:
                for line in fh:
                    e = json.loads(line)
                    lo, hi, n = names.get(e["name"], (e["mtime"], e["mtime"], 0))
                    names[e["name"]] = (min(lo, e["mtime"]), max(hi, e["mtime"]), n + 1)
                    n_files += 1
        print("%s: %d copies of %d file(s)" % (source, n_files, len(names)))
        for name, (lo, hi, n) in sorted(names.items()):
            print(
                "  %-44s %5d  %s .. %s"
                % (
                    name,
                    n,
                    utc(lo).strftime("%Y-%m-%d %H:%MZ"),
                    utc(hi).strftime("%Y-%m-%d %H:%MZ"),
                )
            )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--source", action="append", choices=sorted(SOURCES))
    a = sub.add_parser("at")
    a.add_argument("source", choices=sorted(SOURCES))
    a.add_argument("utc")
    a.add_argument("--name")
    a.add_argument("-o", "--out")
    lb = sub.add_parser("library-at")
    lb.add_argument("utc")
    lb.add_argument("-o", "--out")
    cv = sub.add_parser("coverage")
    cv.add_argument("source", nargs="?", choices=sorted(SOURCES))
    sub.add_parser("sources")
    args = ap.parse_args()

    if args.cmd == "collect":
        collect(args.source or sorted(SOURCES))
    elif args.cmd == "at":
        path, e = at(args.source, parse_utc(args.utc), args.name)
        if not path:
            raise SystemExit(
                "nothing archived for %s at or before %s" % (args.source, args.utc)
            )
        print(
            "%s (mtime %s, sha256 %s)"
            % (path, utc(e["mtime"]).isoformat(), e["sha256"][:16]),
            file=sys.stderr,
        )
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(read(path))
    elif args.cmd == "library-at":
        data, where = library_at(parse_utc(args.utc))
        print(where, file=sys.stderr)
        if args.out:
            with open(args.out, "wb") as fh:
                fh.write(data)
        else:
            sys.stdout.buffer.write(data)
    elif args.cmd == "coverage":
        coverage([args.source] if args.source else sorted(SOURCES))
    else:
        for name, (base, globs, cadence, what) in sorted(SOURCES.items()):
            print(
                "%-22s every %5ds  %s/{%s}\n%24s%s"
                % (name, cadence, base, ",".join(globs), "", what)
            )


if __name__ == "__main__":
    main()
