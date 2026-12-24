#!/usr/bin/env python3
"""The beam cube's raw files on the archiver host's own disk, and the limits that keep that disk,
the root file system the broker also lives on, from filling:

    <spool>/raw/          the archiver's files; cube_staging_loop.sh folds them into L0
    <spool>/done/         folded files, a second chance against a fold fault, oldest deleted first
    <spool>/folded.json   {name: size} of the files done/ holds, as the fold's manifest has them
    <spool>/lock          flock: held by the loop during a fold and its set-aside, by `overflow`
                          while it moves files, so neither meets a file the other is handling
    <spool>/guard.json    the guard's last run, read by fleet_health.py
    <spool>/ARCHIVER_STOPPED   exists from a stop by the guard until the archiver writes again

    cube_spool.py guard           cron, every 3 min: trim done/, start `overflow` when raw/ is over
                                  its limit, stop the archiver when the disk runs low. It touches
                                  nothing on cs00, so a hanging mount cannot hang it. cron runs a
                                  copy in <spool> with /usr/bin/python3 -I, which needs nothing
                                  from the NFS home either.
    cube_spool.py overflow        started by guard: moves the oldest unfolded files to
                                  <root>/raw_v1, where the loop folds them as backlog, or to
                                  --overflow-dir. One at a time (overflow.lock), also while cs00
                                  hangs.
    cube_spool.py set-aside DIR   the loop, after a fold of DIR: moves what the manifest records.
                                  From <spool>/raw to done/, else to <root>/raw_done; refused files
                                  to <root>/raw_refused. Exit status 3: more to fold (--again-at).
    cube_spool.py room            exit status 1 when the disk has too little room to start the
                                  archiver (gnss-cubevm-arch.service, ExecStartPre)

RAM first, the disk as spill (--limits ram): the archiver writes to a spool on a tmpfs, whose
guard runs with --limits ram. Its overflow then moves the oldest unfolded files to the disk
spool's raw/ (the spill), never to cs00, and only while that disk has START_FREE_GB free. The
disk spool keeps its own guard with the disk limits (and --archiver-dir: where the archiver
writes), so the spill there overflows to cs00 past RAW_MAX_GB as before. The loop folds the
tmpfs first, then the spill (cube_staging_loop.sh SPILL_SPOOL), then cs00. A tmpfs is empty
after a reboot: what it held unfolded is lost, which the spill rule bounds to RAM_RAW_MAX_GB.
The archiver (continue_numbering) would then number from 0000000 again, under names the manifest
already holds, and the set-aside would take the new files for folded ones. So the tmpfs's guard
keeps the highest number it has seen in a file on the disk (--mark), and `room --mark`, finding
no file of that name in raw/, leaves an empty one SEED_MARGIN numbers past it (and past the disk
spool's files): the archiver numbers on from there, and the fold records the empty file as empty.

The archiver sends 26 MB/s (one file of 227 MB every 8.75 s, 93 GB an hour). Sizes are in GB of
1e9 bytes. Standard library only, so that /usr/bin/python3 runs it.
"""
import argparse
import collections
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
import time

SPOOL = "/var/tmp/kvand-cube"
ROOT = "/mnt/cs00/data/kvand/gnss_cube"
UNIT = "gnss-cubevm-arch.service"
# The limits, all of them. In the order a growing raw/ meets them:
DONE_MAX_GB = 1000  # done/ holds at most this much
RAW_MAX_GB = 700  # unfolded files past this go to cs00
DISK_FLOOR_GB = 1200  # done/ shrinks, to nothing if need be, to leave this much of the disk free;
# with done/ empty, raw/ overflows to leave it
START_FREE_GB = 800  # the archiver does not start with less free: 2 h of writing above the stop
STOP_FREE_GB = 600  # the archiver is stopped with less free
OVERFLOW_MBPS = 40  # pace of the overflow, 1.5 times what arrives
# --limits ram: a spool on a 600 GB tmpfs. Folded and unfolded at their limits leave 100 GB, the
# floor; the archiver stops 26 min (40 GB) before the tmpfs is full, and restarts above 80 GB,
# which an overflow that keeps the floor gives back.
RAM_DONE_MAX_GB = 300  # 3.2 h of folded files, the second chance
RAM_RAW_MAX_GB = 200  # 2.2 h unfolded; past it the oldest go to the disk spool's raw/
RAM_DISK_FLOOR_GB = 100
RAM_START_FREE_GB = 80
RAM_STOP_FREE_GB = 40
SEED_MARGIN = 1000  # 2.4 h of files: what the archiver may have written past the last mark
TURN_FILES = 40  # files moved in one hold of the lock (4 min), then the loop may have its turn

GB = 1e9
Raw = collections.namedtuple("Raw", "name size mtime")
NUMBERED = re.compile(r"^(.+_)(\d{7,10})\.raw$")  # rawFileWrite's <stem>_<number>.raw


def numbers(names, prefix):
    """The file numbers of the names with this prefix (the stem and its "_")."""
    return [int(m[2]) for m in map(NUMBERED.match, names) if m and m[1] == prefix]


def update_mark(path, files):
    """Keep in `path` the highest number of the stem the archiver writes now (that of the newest
    file)."""
    if not files:
        return
    m = NUMBERED.match(max(files, key=lambda f: f.mtime).name)
    if not m:
        return
    top = max(numbers([f.name for f in files], m[1]))
    was = read_json(path)
    if was.get("prefix") != m[1] or was.get("number", -1) < top:
        write_json(path, dict(prefix=m[1], number=top, t=time.time()))


def raw_files(d):
    """The raw files of a directory, by name. One that goes between the listing and its stat is
    left out."""
    out = []
    for e in os.scandir(d):
        if e.name.endswith(".raw"):
            try:
                st = e.stat()
            except FileNotFoundError:
                continue
            out.append(Raw(e.name, st.st_size, st.st_mtime))
    return sorted(out)


def closed(files):
    """raw_files() without the newest by mtime, which may still be written, and without the
    highest-numbered one: the archiver resumes past the highest number it finds, and an emptied
    directory would restart it at 0000000 under names the manifest already holds."""
    if not files:
        return []
    keep = {max(files, key=lambda f: f.mtime).name, files[-1].name}
    return [f for f in files if f.name not in keep]


def recorded(root, names):
    """{name: entry} of the fold's manifest for these files, by gnss_cube_compact.py
    load_manifest's rules: the last line for a name wins, and the text after the last newline may
    be torn."""
    out = {}
    try:
        with open(os.path.join(root, "l0", "manifest.jsonl")) as fh:
            lines = fh.read().split("\n")[:-1]
    except FileNotFoundError:
        return out
    for line in lines:
        e = json.loads(line)
        if e["file"] in names:
            out[e["file"]] = e
    return out


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def write_json(path, obj):
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh)
    os.replace(path + ".tmp", path)


def free_bytes(d):
    s = os.statvfs(d)
    return s.f_bavail * s.f_frsize


def one_fs(a, b):
    return os.stat(a).st_dev == os.stat(b).st_dev


def copy(src, dst, mbps):
    """Copy src to dst on another file system, at mbps on average (0: unpaced). dst appears only
    whole and on the server's disk, with src's mtime (the fold checks each file's epoch against
    it): it is written as dst.part, which no reader's *.raw matches, and renamed."""
    st = os.stat(src)
    part, n, t0 = dst + ".part", 0, time.time()
    with open(src, "rb") as i, open(part, "wb") as o:
        while chunk := i.read(32 << 20):
            o.write(chunk)
            o.flush()
            os.fsync(o.fileno())
            n += len(chunk)
            if mbps:
                time.sleep(max(0.0, n / (mbps * 1e6) - (time.time() - t0)))
    os.utime(part, ns=(st.st_atime_ns, st.st_mtime_ns))
    if not n == st.st_size == os.stat(part).st_size:
        raise OSError(f"{part}: {os.stat(part).st_size} B of {st.st_size}")
    os.rename(part, dst)


def move(src, dst, mbps=0):
    """Move one raw file. A kill at any moment leaves it whole at src, at dst, or at both; the next
    call then ends the move. False: dst is another file of that name, and src stays."""
    if os.path.exists(dst):
        s, d = os.stat(src), os.stat(dst)
        if s.st_size != d.st_size or abs(s.st_mtime - d.st_mtime) >= 1:
            return False
    elif one_fs(os.path.dirname(src), os.path.dirname(dst)):
        os.rename(src, dst)
        return True
    else:
        copy(src, dst, mbps)
    os.unlink(src)
    return True


def trim(a):
    """Delete the oldest files of done/ until it is within its budget and the disk has its floor
    free. Only files in folded.json at their present size go: set_aside() lists a file there when
    the manifest records it, so this needs nothing from cs00. Two trims at once are harmless.
    Returns what kept it from getting there, if files not in folded.json did."""
    done = os.path.join(a.spool, "done")
    files = sorted(raw_files(done), key=lambda f: f.mtime)
    listed = read_json(os.path.join(a.spool, "folded.json"))
    over = max(
        sum(f.size for f in files) - a.done_max_gb * GB,
        a.disk_floor_gb * GB - free_bytes(a.spool),
    )
    gone, unlisted = [], 0
    for f in files:
        if over <= 0:
            break
        if listed.get(f.name) != f.size:
            unlisted += 1
            continue
        try:
            os.unlink(os.path.join(done, f.name))
        except FileNotFoundError:
            pass  # the other trim's
        over -= f.size
        gone.append(f)
    if gone:
        print(
            f"{stamp()} done/: deleted the oldest {len(gone)} of {len(files)} file(s), "
            f"{sum(f.size for f in gone) / GB:.1f} GB, to {gone[-1].name}"
        )
    if unlisted and over > 0:
        return f"done/ is {over / GB:.1f} GB over: {unlisted} file(s) not in folded.json at their size"


def set_aside(a):
    files = raw_files(a.dir)
    files = files if a.all else closed(files)
    raw = os.path.join(a.spool, "raw")
    local = os.path.isdir(raw) and os.path.samefile(a.dir, raw)
    folded = os.path.join(a.spool, "done") if local else os.path.join(a.root, "raw_done")
    there = raw_files(folded) if local else []
    known = recorded(a.root, {f.name for f in files + there})
    refused = os.path.join(a.root, "raw_refused")
    if not one_fs(a.dir, folded):
        sys.exit(f"SET ASIDE REFUSED: {folded} is not on the file system of {a.dir}; raw files kept")
    if local:
        if one_fs(a.dir, refused):
            sys.exit(f"SET ASIDE REFUSED: {refused} is on the local disk (cs00 not mounted?)")
        path = os.path.join(a.spool, "folded.json")
        listed = read_json(path)  # {} when it is damaged: the manifest then lists done/ again
        listed = {f.name: listed[f.name] for f in there if f.name in listed}
        for f in files + there:
            e = known.get(f.name, {})
            if e.get("size") == f.size and not e.get("refused"):
                listed[f.name] = f.size
        write_json(path, listed)
    n = {folded: 0, refused: 0}
    for f in files:
        if f.name not in known:
            continue
        why, size = known[f.name].get("refused"), known[f.name].get("size")
        if size != f.size:
            print(f"SET ASIDE REFUSED {f.name}: {f.size} B, {size} B when folded; kept")
            continue
        to = os.path.join(refused if why else folded, f.name)
        try:
            moved = move(os.path.join(a.dir, f.name), to, a.overflow_mbps)
        except OSError as e:
            print(f"SET ASIDE FAILED {f.name}: {e}; kept")
            continue
        if not moved:
            print(f"SET ASIDE REFUSED {f.name}: {to} exists (a renumbered archiver?); kept")
            continue
        if why:
            print(f"refused file {f.name} ({why}) kept in {refused}")
        n[refused if why else folded] += 1
    left = sum(f.name not in known for f in files)
    print(
        f"set aside {n[folded]} folded and {n[refused]} refused raw file(s) of {a.dir}, "
        f"{left} to fold"
    )
    if local and (kept := trim(a)):
        print(kept)
    # Nothing moved means the fold is failing: the caller then pauses instead of spinning.
    return 3 if a.again_at and left >= a.again_at and sum(n.values()) else 0


def overflow(a):
    one = open(os.path.join(a.spool, "overflow.lock"), "w")
    try:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return  # one is moving files, waits for the loop's step to end, or hangs on cs00
    raw, dest = os.path.join(a.spool, "raw"), a.overflow_dir or os.path.join(a.root, "raw_v1")
    if not os.path.isdir(dest) or one_fs(raw, dest):
        where = "another file system" if a.overflow_dir else "cs00"
        sys.exit(f"{stamp()} OVERFLOW REFUSED: {dest} is not on {where} (not mounted?)")
    for p in glob.glob(os.path.join(dest, "*.raw.part")):
        os.unlink(p)  # left by an overflow that was killed
    lock = open(os.path.join(a.spool, "lock"), "w")
    moved = 1
    while moved:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = raw_files(raw) if a.all else closed(raw_files(raw))
        known = recorded(a.root, {f.name for f in files})
        todo = sorted((f for f in files if f.name not in known), key=lambda f: f.mtime)
        waiting = sum(f.size for f in todo)
        over = max(waiting - a.raw_max_gb * GB, a.disk_floor_gb * GB - free_bytes(raw))
        moved = failed = 0
        for f in todo:
            if over <= 0 or moved + failed == a.turn_files:
                break
            if a.dest_floor_gb and free_bytes(dest) - f.size < a.dest_floor_gb * GB:
                print(f"{stamp()} OVERFLOW HELD: {free_bytes(dest) / GB:.0f} GB free in {dest}, "
                      f"{a.dest_floor_gb:.0f} kept; the files stay")
                break
            to = os.path.join(dest, f.name)
            try:
                done = move(os.path.join(raw, f.name), to, a.overflow_mbps)
            except OSError as e:  # the file's fault, or cs00's: then this turn moves nothing
                print(f"{stamp()} OVERFLOW FAILED {f.name}: {e}; kept")
                failed += 1
                continue
            if not done:
                print(f"OVERFLOW REFUSED {f.name}: {to} is another file; kept")
                continue
            over -= f.size
            moved += 1
        fcntl.flock(lock, fcntl.LOCK_UN)
        print(
            f"{stamp()} overflow: {moved} of {len(todo)} unfolded file(s) "
            f"({waiting / GB:.0f} GB) moved to {dest}",
            flush=True,
        )
        time.sleep(a.yield_s)


def limits(name):
    """The defaults of the limit options, read when called (the tests change the constants)."""
    if name == "ram":
        return dict(done_max_gb=RAM_DONE_MAX_GB, raw_max_gb=RAM_RAW_MAX_GB,
                    disk_floor_gb=RAM_DISK_FLOOR_GB, start_free_gb=RAM_START_FREE_GB,
                    stop_free_gb=RAM_STOP_FREE_GB, overflow_dir=os.path.join(SPOOL, "raw"),
                    dest_floor_gb=START_FREE_GB)
    return dict(done_max_gb=DONE_MAX_GB, raw_max_gb=RAW_MAX_GB, disk_floor_gb=DISK_FLOOR_GB,
                start_free_gb=START_FREE_GB, stop_free_gb=STOP_FREE_GB, overflow_dir=None,
                dest_floor_gb=0)


def stamp(t=None):
    return time.strftime("%FT%TZ", time.gmtime(t))


def stop_archiver(a, free, flag):
    """Below --stop-free-gb, whatever fills the disk. Repeated every run while it is low."""
    env = dict(os.environ, XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    subprocess.run(["systemctl", "--user", "stop", a.unit], env=env, check=True, timeout=150)
    if not os.path.exists(flag):
        why = (
            f"{stamp()} ALARM: {free / GB:.0f} GB free on {a.spool}, under {a.stop_free_gb}: "
            f"stopped {a.unit}. The beam cube is not recorded until someone frees the disk and "
            f"runs: systemctl --user start {a.unit} (it refuses under {a.start_free_gb} GB free)."
        )
        print(why)
        with open(flag, "w") as fh:
            fh.write(why + "\n")


def guard(a):
    raw, flag = os.path.join(a.spool, "raw"), os.path.join(a.spool, "ARCHIVER_STOPPED")
    errors = []
    writes = a.archiver_dir or raw  # where a started archiver shows that it writes

    def step(fn, *args):  # a step that fails must not keep the next one from running
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{fn.__name__}: {e!r}"[:200])
            print(f"{stamp()} guard: {errors[-1]}")

    if kept := step(trim, a):
        errors.append(kept)
        print(f"{stamp()} guard: {kept}")
    free = free_bytes(a.spool)
    if free < a.stop_free_gb * GB:
        step(stop_archiver, a, free, flag)
    files = step(raw_files, raw) or []
    if a.mark:
        step(update_mark, a.mark, files)
    new = files if writes == raw else step(raw_files, writes) or []
    if os.path.exists(flag) and new and max(f.mtime for f in new) > os.path.getmtime(flag):
        os.unlink(flag)  # started by hand, and writing
    # Without cs00 this counts folded files not yet set aside too; overflow() reads the manifest.
    waiting = sum(f.size for f in closed(files))
    path = os.path.join(a.spool, "guard.json")
    last = read_json(path).get("overflow")
    if waiting > a.raw_max_gb * GB or (waiting and free < a.disk_floor_gb * GB):
        last = time.time()
        step(start_overflow)
    write_json(
        path,
        dict(t=time.time(), free=free, raw=waiting, overflow=last, stopped=os.path.exists(flag),
             errors=errors, floor=a.disk_floor_gb),
    )


def start_overflow():
    """A process of its own, which outlives this one: the next guard must not wait for cs00. It
    takes this one's options, all of them after the command."""
    subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "overflow", *sys.argv[2:]],
                     stdin=subprocess.DEVNULL, start_new_session=True)


def room(a):
    free = free_bytes(os.path.dirname(os.path.abspath(a.spool)))
    if free < a.start_free_gb * GB:
        sys.exit(f"FAILED: {free / GB:.0f} GB free for {a.spool}, {a.start_free_gb} needed")
    if a.mark:
        seed(a)


def seed(a):
    """An empty file past every number the stem has used, when raw/ has none of that stem (a
    tmpfs after a reboot): the archiver's continue_numbering goes on from it."""
    mark, raw = read_json(a.mark), os.path.join(a.spool, "raw")
    os.makedirs(raw, exist_ok=True)  # an archiver with continue_numbering needs it at its start
    prefix = mark.get("prefix")
    if not prefix:
        return  # no mark yet: a stem no directory has used must be the archiver's (docs)
    if numbers(os.listdir(raw), prefix):
        return
    disk = os.path.dirname(os.path.abspath(a.mark))
    top = [mark["number"]]
    for d in (os.path.join(a.spool, "done"), os.path.join(disk, "raw"), os.path.join(disk, "done")):
        if os.path.isdir(d):
            top += numbers(os.listdir(d), prefix)
    name = f"{prefix}{max(top) + a.seed_margin:07d}.raw"
    open(os.path.join(raw, name), "w").close()
    print(f"{stamp()} seeded {raw} with the empty {name}: the archiver numbers on from it")


def parser():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("guard", "overflow", "set-aside", "room"))
    ap.add_argument("dir", nargs="?", help="set-aside: the raw directory a fold has read")
    ap.add_argument("--spool", default=SPOOL)
    ap.add_argument("--root", default=ROOT, help="the archive on cs00")
    ap.add_argument("--unit", default=UNIT, help="guard: the archiver's user unit")
    ap.add_argument("--all", action="store_true",
                    help="set-aside, overflow: nobody writes to DIR (raw/) any more, so its newest "
                    "and its highest-numbered file go too")
    ap.add_argument("--again-at", type=int, default=0, metavar="N",
                    help="set-aside: exit with 3 when files moved and N or more are left to fold")
    ap.add_argument("--limits", choices=("disk", "ram"), default="disk",
                    help="the defaults of the limits below and of --overflow-dir: those of the "
                    "disk (the constants without RAM_), or of a spool on a tmpfs (RAM_*, the "
                    "overflow to SPOOL/raw while that disk has START_FREE_GB free)")
    ap.add_argument("--overflow-dir", help="overflow: where the oldest unfolded files go, on "
                    "another file system (default <root>/raw_v1)")
    ap.add_argument("--archiver-dir", help="guard: where the archiver writes, if not raw/ (a "
                    "spool that takes spill): a new file there ends ARCHIVER_STOPPED")
    ap.add_argument("--mark", help="guard: keep the highest file number of raw/ in this file "
                    "(on the disk, beside the disk spool's raw/ and done/); room: seed an empty "
                    "raw/ past it (see above)")
    ap.add_argument("--seed-margin", type=int, default=SEED_MARGIN)
    for name in ("done-max-gb", "raw-max-gb", "disk-floor-gb", "start-free-gb", "stop-free-gb",
                 "dest-floor-gb"):
        ap.add_argument("--" + name, type=float)
    ap.add_argument("--overflow-mbps", type=float, default=OVERFLOW_MBPS)
    ap.add_argument("--yield-s", type=float, default=2.0)
    ap.add_argument("--turn-files", type=int, default=TURN_FILES)
    return ap


def parse(argv=None):
    """The options, those not given from limits(--limits)."""
    a = parser().parse_args(argv)
    for k, v in limits(a.limits).items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    return a


def main():
    a = parse()
    return {"guard": guard, "overflow": overflow, "set-aside": set_aside, "room": room}[a.command](a)


if __name__ == "__main__":
    sys.exit(main())
