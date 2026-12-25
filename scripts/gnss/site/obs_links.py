#!/usr/bin/env python3
"""CHORD's tracking rows onto cx40's own disk, by a link made the evening before (KV 12-25: the rows
leave the NFS home; 7 days stay on the disk, older days go to cs00 with the archive tool).

The rows are written under <link dir> (the NFS home's fixtures/obs) by writers that open the day's
file BY NAME, for appending:

    <chain>_<YYYYMMDD>.jsonl         the 27 gnss-obs@<chain> writers (opened at the day's first row)
    elem_<chain>_<YYYYMMDD>.jsonl    the broker's element rows (opened at every write)

So when, BEFORE a UTC day begins, <link dir>/<name> is a symlink to <target dir>/<name>, an empty
file that is already there, that day's rows land on the disk: no writer is restarted and every reader
keeps its path. Where a link is missing the writer makes a regular file in the NFS home, as it always
did. This program makes those links, and nothing else:

  * for the NEXT UTC day (with --today also for today, where a writer has made no file yet), for each
    name: the target directory, then the empty target file (an existing one is never truncated), and
    only then the link. The link is made with os.symlink at its final name, which fails when
    anything is there, and never with a rename onto it: a rename would take a file a writer made in
    the same instant out from under it. Whatever is at a link path already (a regular file, a link)
    stays and is reported.
  * the names are those found in <link dir> for today and yesterday (so a chain that is added or
    dropped is followed without a list to keep), less NOT_CHAINS; --chains or --config replace that.
    Subdirectories and every other file are never looked at.
  * no link is made while the target file system has less than --floor-gb + --day-gb free (the floor
    is the one rec_archive.py and obs_mirror.py keep): the rows then go to the NFS home that day.
  * a link whose file the archive tool has expired is removed, when it points into <target dir>, its
    target is gone and its day is more than --stale-days back. Regular files are never removed.

    <target dir>/../links.json   {at, day, made, kept, skipped: [{name, reason}], removed_stale,
                                  free_gb, held_for_floor, errors}

    obs_links.py                   cron, a few times each evening (it may run at any time, and again)
    obs_links.py --only a,b        the links of these chains only (the first nights)
    obs_links.py --dry-run         what it would do; nothing is changed
"""
import argparse
import fcntl
import json
import os
import re
import sys
import time

LINK_DIR = "/home/kvand/gnss/fixtures/obs"
TARGET_DIR = "/var/tmp/gnss-obs/chord/obs"
FLOOR_GB = 1700.0  # rec_archive.py's, for cx40's disk
DAY_GB = 70.0  # a day of rows and element rows is about 60 GB (12-24)
NAME_RE = re.compile(r"^(elem_)?([a-z0-9]+(?:_[a-z0-9]+)*)_(20\d{6})\.jsonl$")
NOT_CHAINS = ("rf_chan",)  # <name>_<day>.jsonl files in the link directory that are not tracking rows


def utc_day(t):
    return time.strftime("%Y%m%d", time.gmtime(t))


def write_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh)
    os.replace(path + ".tmp", path)


def free_gb(path):
    """Free space of the file system that holds path, or will (its nearest directory that exists)."""
    path = os.path.abspath(path)
    while not os.path.isdir(path):
        path = os.path.dirname(path)
    s = os.statvfs(path)
    return s.f_bavail * s.f_frsize / 1e9


def parse(name):
    """(is an element file, chain, day) of a row file's name, or None for any other name."""
    m = NAME_RE.match(name)
    if not m or m.group(2) in NOT_CHAINS or m.group(2).startswith("elem_"):
        return None
    return bool(m.group(1)), m.group(2), m.group(3)


def derive(link_dir, now):
    """(chains, chains with element rows): what the link directory holds for today and yesterday,
    links included (so that a day of links hands the list on to the next)."""
    days = {utc_day(now), utc_day(now - 86400)}
    rows, elem = set(), set()
    for f in os.listdir(link_dir):
        p = parse(f)
        if p and p[2] in days and not os.path.isdir(os.path.join(link_dir, f)):
            (elem if p[0] else rows).add(p[1])
    return sorted(rows), sorted(elem)


def names(rows, elem, day, only=None):
    """The file names of a day, of the chains in only when that is given."""
    return ["%s_%s.jsonl" % (c, day) for c in rows if not only or c in only] + [
        "elem_%s_%s.jsonl" % (c, day) for c in elem if not only or c in only
    ]


def link_one(name, link_dir, target_dir, dry=False):
    """One name's target file and link. Returns ("made" | "kept" | "skipped", reason): whatever is at
    the link path already stays."""
    link, target = os.path.join(link_dir, name), os.path.join(target_dir, name)
    if os.path.islink(link):
        to = os.path.join(link_dir, os.readlink(link))
        if os.path.abspath(to) != os.path.abspath(target):
            return "skipped", "a link to %s" % os.readlink(link)
        if not dry and not os.path.exists(target):  # a writer would make it too; so does this
            os.makedirs(target_dir, exist_ok=True)
            open(target, "a").close()
        return "kept", ""
    if os.path.lexists(link):
        return "skipped", "a directory" if os.path.isdir(link) else "a regular file"
    if dry:
        return "made", ""
    os.makedirs(target_dir, exist_ok=True)
    new = not os.path.lexists(target)
    open(target, "a").close()  # made when absent; an existing file keeps its rows
    if not os.path.isfile(target):
        raise OSError("%s is not a file" % target)
    try:
        os.symlink(target, link)  # fails when a writer has made the file in the meantime
    except FileExistsError:
        # the empty target this run made goes again: nothing links to it, and the archive tool
        # would file it under the name of the real file in the NFS home
        if new and os.path.getsize(target) == 0:
            os.unlink(target)
        return "skipped", "appeared while the link was made"
    return "made", ""


def stale(link_dir, target_dir, now, stale_days):
    """The links to remove: into target_dir, the target gone, the name's day more than stale_days
    before today."""
    before, out = utc_day(now - stale_days * 86400), []
    for f in sorted(os.listdir(link_dir)):
        p, path = parse(f), os.path.join(link_dir, f)
        if not p or p[2] >= before or not os.path.islink(path):
            continue
        to = os.path.abspath(os.path.join(link_dir, os.readlink(path)))
        if to == os.path.join(os.path.abspath(target_dir), f) and not os.path.exists(to):
            out.append(f)
    return out


def run(a, now=None, free=None, say=lambda m: None):
    now = time.time() if now is None else now
    free = free or free_gb
    day = utc_day(now + 86400)
    st = dict(
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        day=day,
        made=[],
        kept=[],
        skipped=[],
        removed_stale=[],
        free_gb=round(free(a.target_dir), 1),
        held_for_floor=False,
        errors=[],
    )
    try:
        if a.config:
            with open(a.config) as fh:
                c = json.load(fh)
            rows, elem = sorted(c["chains"]), sorted(c.get("elem", []))
        else:
            rows, elem = derive(a.link_dir, now)
            if a.chains:  # these chains; element rows for those of them that have such files now
                rows = sorted(set(a.chains.split(",")))
                elem = [c for c in elem if c in rows]
    except (OSError, ValueError, KeyError) as e:
        st["errors"].append("the list of names: %r" % e)
        rows, elem = [], []
    st["chains"], st["elem_chains"] = len(rows), len(elem)
    if not rows and not st["errors"]:
        st["errors"].append("no row files of today or yesterday in %s: no names" % a.link_dir)
    only = set(a.only.split(",")) if a.only else None
    for c in sorted((only or set()) - set(rows) - set(elem)):
        st["errors"].append("--only %s: not a chain in the list" % c)
    todo = names(rows, elem, day, only)
    if a.today:  # only where nothing is yet: an existing file is reported by link_one, never touched
        todo += [
            n
            for n in names(rows, elem, utc_day(now), only)
            if not os.path.lexists(os.path.join(a.link_dir, n))
        ]
    st["held_for_floor"] = bool(todo) and st["free_gb"] < a.floor_gb + a.day_gb
    for n in [] if st["held_for_floor"] else todo:
        try:
            what, why = link_one(n, a.link_dir, a.target_dir, a.dry_run)
        except OSError as e:
            st["errors"].append("%s: %s" % (n, e))
            continue
        if what == "skipped":
            st["skipped"].append({"name": n, "reason": why})
        else:
            st[what].append(n)
        if what != "kept":
            say("%s %s%s" % (what, n, why and ": " + why))
    try:
        for f in stale(a.link_dir, a.target_dir, now, a.stale_days):
            if not a.dry_run:
                os.unlink(os.path.join(a.link_dir, f))  # a link: stale() lists nothing else
            st["removed_stale"].append(f)
            say("stale link %s" % f)
    except OSError as e:
        st["errors"].append("stale links: %s" % e)
    if not a.dry_run:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(a.target_dir)), exist_ok=True)
            write_json(status_path(a.target_dir), st)
        except OSError as e:
            st["errors"].append("status: %s" % e)
    return st


def status_path(target_dir):
    return os.path.join(os.path.dirname(os.path.abspath(target_dir)), "links.json")


def summary(st, dry=False):
    return "%s%s day %s: %d made, %d kept, %d skipped, %d stale removed, free %.0f GB%s%s" % (
        "DRY RUN " if dry else "",
        st["at"],
        st["day"],
        len(st["made"]),
        len(st["kept"]),
        len(st["skipped"]),
        len(st["removed_stale"]),
        st["free_gb"],
        " HELD: below the floor, no links" if st["held_for_floor"] else "",
        " ERRORS: " + "; ".join(st["errors"][:3]) if st["errors"] else "",
    )


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--link-dir", default=LINK_DIR, help="where the writers write")
    ap.add_argument("--target-dir", default=TARGET_DIR, help="where the rows are to land")
    ap.add_argument("--chains", help="these chains (comma separated) instead of those found")
    ap.add_argument("--config", help='JSON {"chains": [...], "elem": [...]} instead of those found')
    ap.add_argument("--only", help="links for these chains of the list only (comma separated)")
    ap.add_argument("--today", action="store_true", help="also today's names that are not there yet")
    ap.add_argument("--floor-gb", type=float, default=FLOOR_GB, help="free space to keep on the target")
    ap.add_argument("--day-gb", type=float, default=DAY_GB, help="room for the day to come")
    ap.add_argument("--stale-days", type=float, default=2.0, help="dangling links older than this go")
    ap.add_argument("--now", type=float, help="unix seconds (tests)")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    lock = None
    if not a.dry_run:
        parent = os.path.dirname(os.path.abspath(a.target_dir))
        os.makedirs(parent, exist_ok=True)
        lock = open(os.path.join(parent, "links.lock"), "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            lock.close()
            sys.exit("obs_links: another one runs on %s" % parent)
    st = run(a, a.now, say=print if a.dry_run else (lambda m: None))
    if lock:
        lock.close()
    print(summary(st, a.dry_run), flush=True)
    return 1 if st["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
