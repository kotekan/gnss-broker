#!/usr/bin/env python3
"""A local copy on cx40 of the tracking rows the daily jobs read (KV 12-24: no paced read-back from
the NFS home; the writers stay as they are).

The row writers (CHORD's gnss_observables.py, the standalone's loggers) append to files in the NFS
home. Reading a day of them back for a solve took 30 minutes at a careful pace for 5 minutes of
computing. This keeps the same files on cx40's own disk instead, a few minutes behind:

    <out>/<to>/<name>      one file per source file, the same bytes up to its last complete line

<out> is /mnt/gnss-ram/obs, cx40's RAM disk, when that is mounted (the copy can always be made again
from the NFS home, so a reboot costs one catch-up), else /var/tmp/gnss-stage/obs on the disk.

Each cycle (--every) every listed file of today and yesterday gains the bytes its source gained since
the last cycle: only those are read (about 1 MB/s in all), never a whole file again. A source that
has become shorter than its copy, or whose first 4 kB are no longer the copy's, was rewritten: the
copy starts over. A copy whose day is before
yesterday is deleted. Files without a day in their name (the GuoWang decoder's log) are kept whole.

Nothing is copied while the file system would have less than --floor-gb free after it (on the disk
the floor rec_archive.py and the fold's power spool keep; on the RAM disk 20 GB, where the projection
night's scratch also lives), so the copy never squeezes the others; deleting
old days goes on. The NFS home stays the durable copy: a reader may always fall back to it.

    <out>/mirror.json      {at, files, bytes, behind_bytes, behind_by_day, copied_bytes, free_gb,
                           held_for_floor}

behind_by_day says per day in the file names ("undated" for the rest) how many bytes the sources have
that the copies have not. Today's files grow while a cycle runs, so today's number is rarely 0; a
reader of YESTERDAY's files should see 0 for that day in a mirror.json written after 00:05 UTC.

    obs_mirror.py                       the loop (one instance: flock on <out>/mirror.lock)
    obs_mirror.py --once                one cycle
    obs_mirror.py --config FILE.json    another list (see SOURCES)
"""
import argparse
import fcntl
import json
import os
import re
import sys
import time

HOME = "/home/kvand/gnss"
# the codes the standalone records: their rows at both receivers and CHORD's element rows feed the
# array-against-standalone solves; the rest of the tracking rows feed the TEC series
SITE = (
    "bds_b2a bds_b2b bds_b3i cs_1176 gal_e5a gal_e5b gal_e6 glo_l2oc glo_l2of glo_l2p glo_l3oc "
    "gps_l2c gps_l5 gw_1202 qzss_l2c qzss_l5 sbas_l5"
).split()
TEC = (
    "gps_l5 gps_l2c gps_l1ca gps_l1c gal_e5a gal_e1c gal_e6 gal_e5b bds_b2a bds_b1i bds_b1c "
    "bds_b3i glo_l2of glo_l1of glo_l2oc glo_l3oc"
).split()
SOURCES = [
    {
        "dir": HOME + "/fixtures/obs",
        "to": "chord",
        "names": ["%s_{day}.jsonl" % s for s in sorted(set(SITE) | set(TEC))]
        + ["elem_%s_{day}.jsonl" % s for s in SITE],
    },
    {
        "dir": HOME + "/standalone/run/obs",
        "to": "standalone",
        "names": ["%s_{day}.jsonl" % s for s in SITE],
    },
    {
        "dir": HOME + "/standalone/run/gw",
        "to": "standalone_gw",
        "names": ["decoded.jsonl"],
    },
]
RAM = "/mnt/gnss-ram"  # cx40's RAM disk for buffers that can be made again (KV 12-24)
RAM_FLOOR_GB = 20.0  # of its 350 GB: the projection night's scratch lives there too
OUT = "/var/tmp/gnss-stage/obs"  # cx40's disk, when the RAM disk is not mounted (after a reboot)
FLOOR_GB = 1700.0  # rec_archive.py's, for the disk
BLOCK = 8 << 20
HEAD = 4096  # bytes of a file's start compared each cycle, to notice a rewritten source


class Pace:
    def __init__(self, mbps):
        self.rate, self.due = mbps * 1e6, 0.0

    def __call__(self, n):
        if self.rate <= 0:
            return
        now = time.time()
        self.due = max(self.due, now - 1.0) + n / self.rate
        if self.due > now:
            time.sleep(self.due - now)


def behind(src, dst):
    """Bytes the source has that the copy has not (0 when the source is not there)."""
    try:
        n = os.path.getsize(src)
    except OSError:
        return 0
    m = os.path.getsize(dst) if os.path.exists(dst) else 0
    return n if n < m else n - m


def same_start(src, dst, m):
    """The first bytes of the two files agree (HEAD of them at most, over the copy's length m)."""
    with open(src, "rb") as i, open(dst, "rb") as o:
        return i.read(min(HEAD, m)) == o.read(min(HEAD, m))


def sync(src, dst, pace=lambda n: None):
    """Append to dst what src has gained, up to src's last complete line. Returns the bytes written.
    A source shorter than its copy, or one that no longer starts as the copy does, has been
    rewritten: the copy starts again from nothing.
    """
    try:
        n = os.path.getsize(src)
    except OSError:
        return 0
    m = os.path.getsize(dst) if os.path.exists(dst) else 0
    if m and (n < m or not same_start(src, dst, m)):
        os.remove(dst)
        m = 0
    if n == m:
        return 0
    done, left = 0, n - m
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as i, open(dst, "ab") as o:
        i.seek(m)
        while left > 0:
            b = i.read(min(BLOCK, left))
            if not b:
                break
            left -= len(b)
            if (
                left == 0
            ):  # the writer may be in the middle of a line: that part comes next time
                b = b[: b.rfind(b"\n") + 1]
            o.write(b)
            done += len(b)
            pace(len(b))
    return done


def days(now):
    return [time.strftime("%Y%m%d", time.gmtime(now - k * 86400)) for k in (0, 1)]


def wanted(sources, out, now):
    """[(source path, copy path)] of today's and yesterday's listed files."""
    got = []
    for s in sources:
        for name in s["names"]:
            for d in days(now) if "{day}" in name else [""]:
                f = name.replace("{day}", d)
                got.append((os.path.join(s["dir"], f), os.path.join(out, s["to"], f)))
    return got


def expire(sources, out, now):
    """Delete the copies whose name carries a day before yesterday. Returns how many."""
    keep, n = min(days(now)), 0
    for s in sources:
        d = os.path.join(out, s["to"])
        for f in os.listdir(d) if os.path.isdir(d) else []:
            m = re.search(r"_(20\d{6})\.", f)
            if m and m.group(1) < keep:
                os.remove(os.path.join(d, f))
                n += 1
    return n


def place(out=None, floor_gb=None):
    """(directory, floor in GB): the RAM disk when it is mounted, else cx40's disk; each has its own
    floor. An --out or --floor-gb that was given is kept."""
    ram = (
        os.path.ismount(RAM)
        if out is None
        else os.path.abspath(out).startswith(RAM + "/")
    )
    out = out or (RAM + "/obs" if ram else OUT)
    return out, (RAM_FLOOR_GB if ram else FLOOR_GB) if floor_gb is None else floor_gb


def free_gb(path):
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize / 1e9


def cycle(sources, out, floor_gb, pace, now=None, free=free_gb):
    now = time.time() if now is None else now
    os.makedirs(out, exist_ok=True)
    gone = expire(sources, out, now)
    pairs = wanted(sources, out, now)
    todo = sum(behind(s, d) for s, d in pairs)
    held = free(out) - todo / 1e9 < floor_gb
    copied = 0 if held else sum(sync(s, d, pace) for s, d in pairs)
    by_day = {}
    for s, d in pairs:
        m = re.search(r"_(20\d{6})\.", os.path.basename(d))
        k = m.group(1) if m else "undated"
        by_day[k] = by_day.get(k, 0) + behind(s, d)
    st = dict(
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        files=sum(os.path.exists(d) for _, d in pairs),
        bytes=sum(os.path.getsize(d) for _, d in pairs if os.path.exists(d)),
        behind_bytes=sum(by_day.values()),
        behind_by_day=by_day,
        copied_bytes=copied,
        expired_files=gone,
        free_gb=round(free(out), 1),
        held_for_floor=held,
    )
    with open(os.path.join(out, "mirror.json.tmp"), "w") as f:
        json.dump(st, f)
    os.replace(os.path.join(out, "mirror.json.tmp"), os.path.join(out, "mirror.json"))
    return st


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out",
        help="default: %s/obs when that RAM disk is mounted, else %s" % (RAM, OUT),
    )
    ap.add_argument("--config", help="JSON list like SOURCES")
    ap.add_argument("--every", type=float, default=300.0, help="seconds between cycles")
    ap.add_argument(
        "--mbps", type=float, default=25.0, help="pace of the reads (the first cycle)"
    )
    ap.add_argument(
        "--floor-gb",
        type=float,
        help="default: %g on the RAM disk, %g on the disk" % (RAM_FLOOR_GB, FLOOR_GB),
    )
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    sources = json.load(open(a.config)) if a.config else SOURCES
    a.out, a.floor_gb = place(a.out, a.floor_gb)
    os.makedirs(a.out, exist_ok=True)
    lock = open(os.path.join(a.out, "mirror.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("obs_mirror: another one runs on %s" % a.out)
    pace = Pace(a.mbps)
    while True:
        t = time.time()
        st = cycle(sources, a.out, a.floor_gb, pace)
        print(
            "%s %d files %.1f GB, copied %.1f MB, behind %.1f MB, free %.0f GB%s"
            % (
                st["at"],
                st["files"],
                st["bytes"] / 1e9,
                st["copied_bytes"] / 1e6,
                st["behind_bytes"] / 1e6,
                st["free_gb"],
                " HELD: below the floor" if st["held_for_floor"] else "",
            ),
            flush=True,
        )
        if a.once:
            break
        time.sleep(max(1.0, a.every - (time.time() - t)))


if __name__ == "__main__":
    main()
