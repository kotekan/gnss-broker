#!/usr/bin/env python3
"""The last step of the 10-ms record stream: its finished files go from cx40's own disk to cs00,
and the copy on cx40 is deleted once the one on cs00 has been read back and found equal.

    <dir>/sums/<day>/rec_*.grd      the sums, one file an hour (GnssRecSum)
    <dir>/dirs/<day>/dirs_*.bin     the direction tables that the rows name (gnss-rec-dirs)
 -> <root>/sums/..., <root>/dirs/...   the same names

    rec_archive.py                  cron, every 10 min, under flock (the line is in
                                    docs/CHORD_REC_STREAM.md)

A file is finished when its name has no .part and nothing was written to it for SETTLE_S. Each is
copied once, oldest first, at --mbps, and appears under its name on cs00 only whole. Then both are
read, the one on cs00 past this host's cache, and <dir>/archived.json records the file when their
SHA-256 agree. Only a file recorded there, unchanged since, whose copy is still on cs00 at its
size is ever deleted here: after --keep-h hours, or sooner, oldest first, while the disk has less
than --floor-gb free. A file of the same name but other content on cs00 is never written over: it
stays here and is reported.

A kill at any moment loses nothing: the next run goes on. While cs00 hangs this hangs with it, and
the receiver writes on until its own floor (min_free_gb). <dir>/archive.json has the last run, for
fleet_health.py."""
import argparse
import fcntl
import glob
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cube_spool import copy, free_bytes, read_json, write_json  # noqa: E402

DIR = "/var/tmp/gnss-rec"
ROOT = "/mnt/cs00/data/kvand/gnss_rec"
KEEP_H = 48.0
FLOOR_GB = 1700.0  # above the receiver's min_free_gb (1500): it must not stop for archived files
MBPS = 25.0
SETTLE_S = 60.0
PATTERNS = ("sums/*/rec_*.grd", "dirs/*/dirs_*.bin")
GB = 1e9


def finished(d, now):
    """[(name below d, stat)] of the finished files, oldest first."""
    out = []
    for pat in PATTERNS:
        for p in glob.glob(os.path.join(d, pat)):
            try:
                st = os.stat(p)
            except FileNotFoundError:
                continue
            if now - st.st_mtime >= SETTLE_S:
                out.append((os.path.relpath(p, d), st))
    return sorted(out, key=lambda x: (x[1].st_mtime_ns, x[0]))


def digest(path, mbps=0):
    """SHA-256 of a file as its disk has it: this host's cached pages are dropped first. With mbps the
    read holds that pace: the read-back of a 31 GB day file from cs00 came in at up to 530 MB/s
    unpaced and stopped the record stream through its guard (12-24 01:12Z)."""
    h = hashlib.sha256()
    t0, n = time.monotonic(), 0
    with open(path, "rb") as fh:
        os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        while chunk := fh.read(8 << 20):
            h.update(chunk)
            n += len(chunk)
            if mbps > 0:
                time.sleep(max(0.0, n / (mbps * 1e6) - (time.monotonic() - t0)))
    return h.hexdigest()


def key(st):
    return [st.st_size, st.st_mtime_ns]


def archive(src, dst, st, mbps):
    """Bring src to dst and compare the two. The digest, or None when dst is another file."""
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        copy(src, dst, mbps)
    if os.stat(dst).st_size != st.st_size:
        return None
    a = digest(src)
    return a if digest(dst, mbps) == a else None  # src is this host's disk; dst is read over the link


def on_root(root, name, size):
    try:
        return os.stat(os.path.join(root, name)).st_size == size
    except OSError:
        return False


def run(a, now=None):
    now = time.time() if now is None else now
    if not os.path.isdir(os.path.dirname(a.root)):
        raise OSError("%s is not there: cs00 not mounted?" % os.path.dirname(a.root))
    ledger = os.path.join(a.dir, "archived.json")
    done = read_json(ledger)
    res = {"at": now, "copied": 0, "deleted": 0, "clash": [], "errors": []}
    files = finished(a.dir, now)
    for name, st in files:
        if done.get(name, {}).get("key") == key(st):
            continue
        try:
            sha = archive(os.path.join(a.dir, name), os.path.join(a.root, name), st, a.mbps)
        except OSError as e:
            res["errors"].append("%s: %r" % (name, e))
            continue
        if sha is None:
            res["clash"].append(name)
            continue
        done[name] = {"key": key(st), "sha256": sha, "at": time.time()}
        write_json(ledger, done)
        res["copied"] += 1
    for name, st in files:
        if done.get(name, {}).get("key") != key(st):
            continue
        if now - st.st_mtime < a.keep_h * 3600 and free_bytes(a.dir) >= a.floor_gb * GB:
            continue
        if not on_root(a.root, name, st.st_size):
            res["errors"].append("%s: archived, but not on cs00 now; kept here" % name)
            continue
        os.unlink(os.path.join(a.dir, name))
        res["deleted"] += 1
    here = {name for name, _ in finished(a.dir, now)}
    done = {n: v for n, v in done.items() if n in here}
    write_json(ledger, done)
    left = [st.st_mtime for name, st in files if name in here and name not in done]
    res.update(waiting=len(left), oldest_waiting_h=round((now - min(left)) / 3600, 2) if left else 0.0,
               kept=len(here), free_gb=round(free_bytes(a.dir) / GB))
    write_json(os.path.join(a.dir, "archive.json"), res)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=DIR)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--keep-h", type=float, default=KEEP_H)
    ap.add_argument("--floor-gb", type=float, default=FLOOR_GB)
    ap.add_argument("--mbps", type=float, default=MBPS, help="pace of the copy, MB/s (0: unpaced)")
    a = ap.parse_args()
    lock = open(os.path.join(a.dir, "archive.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return  # the last run is still copying
    r = run(a)
    if r["copied"] or r["deleted"] or r["clash"] or r["errors"]:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), r, flush=True)
    sys.exit(bool(r["clash"] or r["errors"]))


if __name__ == "__main__":
    main()
