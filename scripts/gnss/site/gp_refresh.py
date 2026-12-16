#!/home/kvand/gnss/venv/bin/python3
"""Fetch CelesTrak's general-perturbation catalogues (OMM CSV) once a day and keep them. Cron,
on cx40.

    17 5 * * *  /home/kvand/gnss/gnss-broker/scripts/gnss/site/gp_refresh.py

Why: the general catalogue is what an unknown emitter is identified against (which object was
where the beam saw it), and it carries new launches before CelesTrak names them, last-30-days
just those: launch 2026-284 appeared as "GUOWANG 31 OBJECT A".."J", which a NAME=HULIANWANG
query misses. The narrower jobs stay as they are: omm_refresh.py (one launch's OMMs),
tle_refresh.py (the GNSS TLE groups).

One request per query in QUERIES (gp.php?<query>&FORMAT=csv). Each body is kept as served, as
gp_<name>_latest.csv plus a dated gp_<name>_<YYYYmmddTHHMMSSZ>.csv each time its bytes change;
an identical body writes nothing (the latest's mtime moves to say it was fetched). The dated
copies are what the orbit archive keeps (source gp-celestrak).

A body is used only when it is whole OMM CSV: a header with every field sgp4.omm.initialize
reads, each row complete, initialized and propagated at its epoch by sgp4, a final newline, and
at least one object; for active (KEEP_FRACTION) also at least half the latest copy's objects:
decays remove a few a day, so a body with half of them is cut short or rate-limited. Unlike
omm_refresh.py, an object may otherwise disappear (a decay). Anything else (a failed fetch, a
CelesTrak error page, a cut-off body) keeps the latest copy. Writes are atomic: a reader sees the old file or
the new one.

CelesTrak blocks clients that download the same data again and again, so a query whose latest
copy is younger than GP_MIN_AGE_S is not fetched ("fresh").

One line per run to GP_LOG. Exit 1 when any query failed.

env: GP_DIR (default ~/.cache/celestrak_gp), GP_LOG (default /var/tmp/gnss-logs/gp_refresh.log),
     GP_MIN_AGE_S (default 72000, 20 h; 0 fetches every run), GP_QUERIES (default
     "active=GROUP=active;last30=GROUP=last-30-days": name=query pairs, a name being letters,
     digits and "-").
"""
import csv
import io
import os
import re
import sys
import time
import urllib.request

DIR = os.environ.get(
    "GP_DIR", os.path.join(os.path.expanduser("~"), ".cache", "celestrak_gp")
)
LOG = os.environ.get("GP_LOG", "/var/tmp/gnss-logs/gp_refresh.log")
MIN_AGE_S = float(os.environ.get("GP_MIN_AGE_S", "72000"))
URL = "https://celestrak.org/NORAD/elements/gp.php?%s&FORMAT=csv"
# No "_" in a name: the archive's glob gp_*_2*.csv must not match gp_<name>_latest.csv.
NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
QUERY_RE = re.compile(r"^[A-Za-z0-9_.=&-]+$")
DEFAULT_QUERIES = "active=GROUP=active;last30=GROUP=last-30-days"
# The share of the latest copy's objects a new body must hold; a query not named here
# needs one object. last-30-days is a window that can thin out, so it is not named.
KEEP_FRACTION = {"active": 0.5}
# The OMM fields sgp4.omm.initialize reads; a header without one is not OMM CSV.
FIELDS = (
    "OBJECT_ID",
    "EPOCH",
    "MEAN_MOTION",
    "ECCENTRICITY",
    "INCLINATION",
    "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER",
    "MEAN_ANOMALY",
    "EPHEMERIS_TYPE",
    "CLASSIFICATION_TYPE",
    "NORAD_CAT_ID",
    "ELEMENT_SET_NO",
    "REV_AT_EPOCH",
    "BSTAR",
    "MEAN_MOTION_DOT",
    "MEAN_MOTION_DDOT",
)


def parse_queries(spec):
    """[(name, query)] from "name=query;name=query", or raise ValueError."""
    out = []
    for item in spec.split(";"):
        if not item.strip():
            continue
        name, sep, query = item.strip().partition("=")
        if not sep or not NAME_RE.match(name) or not QUERY_RE.match(query):
            raise ValueError("GP_QUERIES: %r is not name=query" % item)
        if name in [n for n, _ in out]:
            raise ValueError("GP_QUERIES: name %r twice" % name)
        out.append((name, query))
    if not out:
        raise ValueError("GP_QUERIES: no queries")
    return out


QUERIES = parse_queries(os.environ.get("GP_QUERIES") or DEFAULT_QUERIES)


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "chord-gnss-gp-refresh"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def count_objects(data):
    """The number of objects in a CelesTrak FORMAT=csv body, or raise ValueError saying
    why it is not whole OMM CSV."""
    from sgp4 import omm
    from sgp4.api import Satrec

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("%d bytes, not text" % len(data))
    if not text.endswith("\n"):
        raise ValueError("%d bytes, cut off (no final newline)" % len(data))
    rows = omm.parse_csv(io.StringIO(text, newline=""))
    missing = [f for f in FIELDS if f not in (rows.fieldnames or [])]
    if missing:
        raise ValueError(
            "%d bytes, not OMM CSV (no %s)" % (len(data), ",".join(missing))
        )
    n = 0
    for r in rows:
        n += 1
        if None in r or None in r.values():
            raise ValueError("row %d is not whole" % n)
        s = Satrec()
        try:
            omm.initialize(s, r)
        except Exception as e:
            raise ValueError(
                "object %s does not initialize (%s)" % (r["NORAD_CAT_ID"], e)
            )
        err, _, _ = s.sgp4(s.jdsatepoch, s.jdsatepochF)
        if err:
            raise ValueError(
                "object %s: sgp4 error %d at epoch" % (r["NORAD_CAT_ID"], err)
            )
    if not n:
        raise ValueError("no objects")
    return n


def count_rows(data):
    """The number of data rows in a copy already kept (it was checked when written)."""
    rows = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
    return max(0, sum(1 for row in rows if row) - 1)


def write_atomic(path, data):
    tmp = "%s.tmp.%d" % (path, os.getpid())
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def refresh(name, query, now):
    """One query: fetch unless fresh, check, and write the dated copy and the latest
    when the bytes changed. Returns (ok, note)."""
    latest = os.path.join(DIR, "gp_%s_latest.csv" % name)
    try:
        age_s = now - os.path.getmtime(latest)
        with open(latest, "rb") as f:
            old = f.read()
        old_n = count_rows(old)
    except (OSError, ValueError, csv.Error):
        age_s, old, old_n = None, None, 0
    if age_s is not None and age_s < MIN_AGE_S:
        return True, "%s fresh (%.1f h, %d objects)" % (name, age_s / 3600.0, old_n)
    try:
        data = fetch(URL % query)
        n = count_objects(data)
    except Exception as e:
        return False, "%s FAILED (%s), kept the latest copy" % (name, e)
    floor = KEEP_FRACTION.get(name, 0.0) * old_n
    if n < floor:
        return (
            False,
            "%s FAILED (%d objects, the latest copy has %d), kept the latest copy"
            % (name, n, old_n),
        )
    if data == old:
        try:
            os.utime(latest, (now, now))
        except OSError as e:
            return False, "%s FAILED (%s), kept the latest copy" % (name, e)
        return True, "%s unchanged (%d objects)" % (name, n)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))
    dated = os.path.join(DIR, "gp_%s_%s.csv" % (name, stamp))
    try:
        os.makedirs(DIR, exist_ok=True)
        write_atomic(dated, data)
        write_atomic(latest, data)
    except OSError as e:
        return False, "%s FAILED (%s), kept the latest copy" % (name, e)
    return True, "%s updated (%d objects, was %d) -> %s" % (
        name,
        n,
        old_n,
        os.path.basename(dated),
    )


def main():
    now = time.time()
    notes, ok = [], True
    for name, query in QUERIES:
        good, note = refresh(name, query, now)
        ok = ok and good
        notes.append(note)
    line = "%s gp_refresh: %s" % (
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "; ".join(notes),
    )
    with open(LOG, "a") as fh:
        fh.write(line + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
