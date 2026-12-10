#!/home/kvand/gnss/venv/bin/python3
"""Fetch CelesTrak OMMs (GP data, FORMAT=json) for one launch and keep them. Cron, on the gnss VM.

    53 */6 * * *  /home/kvand/gnss/gnss-broker/scripts/gnss/site/omm_refresh.py

One request per run: gp.php?INTDES=<launch> returns every catalogued object of the launch, so a
new object appears without a config change. Defaults: CentiSpace-1 Group 05 (2026-138) into the
site's CentiSpace directory, as <name>_omm_latest.json plus a dated <name>_omm_<UTC>.json each
time the set of (object, epoch) changes. The dated copies are what a refit against a given
element set names; the orbit archive also keeps every latest.

This job only fetches. The site's corrected CentiSpace product is fitted against the elements it
holds (frame.json and the live clock fits), so moving it onto new elements is the site's own
step, with a refit; nothing here touches cs05.tle.

A body that is not a JSON list of OMMs that sgp4 initializes and propagates at epoch, or that
drops an object the latest copy has, keeps the latest copy (a CelesTrak error page or a
rate-limit notice must not replace good elements). Writes are atomic: a reader sees the old file
or the new one.

One line per run to OMM_LOG. Exit 1 when the fetch or the check failed.

env: OMM_INTDES (default 2026-138), OMM_NAME (default cs05), OMM_DIR (default
     /home/kvand/gnss/standalone/run/cs/omm), OMM_LOG (default /var/tmp/gnss-logs/omm_refresh.log).
"""
import json
import os
import sys
import time
import urllib.request

INTDES = os.environ.get("OMM_INTDES", "2026-138")
NAME = os.environ.get("OMM_NAME", "cs05")
DIR = os.environ.get("OMM_DIR", "/home/kvand/gnss/standalone/run/cs/omm")
LOG = os.environ.get("OMM_LOG", "/var/tmp/gnss-logs/omm_refresh.log")
URL = "https://celestrak.org/NORAD/elements/gp.php?INTDES=%s&FORMAT=json"
# The OMM fields sgp4.omm.initialize reads; a record without one is not an OMM.
FIELDS = (
    "NORAD_CAT_ID", "EPOCH", "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT", "MEAN_MOTION_DDOT",
)


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "chord-gnss-omm-refresh"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def parse(data):
    """The OMM list in a CelesTrak FORMAT=json body, or raise ValueError saying why not."""
    from sgp4 import omm
    from sgp4.api import Satrec

    try:
        recs = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("%d bytes, not JSON" % len(data))
    if not isinstance(recs, list) or not recs:
        raise ValueError("not a non-empty JSON list")
    for r in recs:
        missing = [f for f in FIELDS if not isinstance(r, dict) or f not in r]
        if missing:
            raise ValueError("a record lacks %s" % ",".join(missing))
        s = Satrec()
        try:
            omm.initialize(s, r)
        except Exception as e:
            raise ValueError("object %s does not initialize (%s)" % (r["NORAD_CAT_ID"], e))
        err, _, _ = s.sgp4(s.jdsatepoch, s.jdsatepochF)
        if err:
            raise ValueError("object %s: sgp4 error %d at epoch" % (r["NORAD_CAT_ID"], err))
    return recs


def key(recs):
    """The set an update is judged by: (object, epoch) per record."""
    return sorted((str(r["NORAD_CAT_ID"]), str(r["EPOCH"])) for r in recs)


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


def refresh(now):
    """One fetch and, when the set changed, the dated copy and the latest. Returns (ok, note)."""
    latest = os.path.join(DIR, "%s_omm_latest.json" % NAME)
    try:
        with open(latest, "rb") as f:
            old = json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError):
        old = []
    try:
        data = fetch(URL % INTDES)
        recs = parse(data)
    except Exception as e:
        return False, "%s FAILED (%s), kept the latest copy" % (INTDES, e)
    lost = sorted({k for k, _ in key(old)} - {k for k, _ in key(recs)})
    if lost:
        return False, "%s FAILED (objects %s missing), kept the latest copy" % (
            INTDES, ",".join(lost))
    epochs = "epochs %s..%s" % (min(r["EPOCH"] for r in recs)[:16], max(r["EPOCH"] for r in recs)[:16])
    if key(recs) == key(old):
        return True, "%s unchanged (%d objects, %s)" % (INTDES, len(recs), epochs)
    body = (json.dumps(recs, indent=1, sort_keys=True) + "\n").encode("utf-8")
    dated = os.path.join(DIR, "%s_omm_%s.json" % (NAME, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(now))))
    try:
        os.makedirs(DIR, exist_ok=True)
        write_atomic(dated, body)
        write_atomic(latest, body)
    except OSError as e:
        return False, "%s FAILED (%s), kept the latest copy" % (INTDES, e)
    return True, "%s updated (%d objects, %s) -> %s" % (
        INTDES, len(recs), epochs, os.path.basename(dated))


def main():
    now = time.time()
    ok, note = refresh(now)
    line = "%s omm_refresh: %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)), note)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
