#!/usr/bin/env python3
"""The reduction of the 10-ms record stream on cx40: every hour of rows is reduced to pieces while
its files are still on this host's disk, and every day's pieces are added to one day file, which
goes to cs00.

    rec_reduce.py            cron, every 10 min, through reduce_run.sh (the line is in
                             docs/CHORD_REC_STREAM.md)

HOURS. An hour (UTC) is ready gnss_rec_read.LATE_S after its end: a row reaches its file that long
after its data at most, so the last ones are in the next file, which may still be open. For every
ready hour of the last --hours that has files, the newest first, and every product that has no
piece of it yet, the product's program runs once:

    PROGRAM... [--signal SIGNAL] --hour 2026-12-23T16 --out PIECE.tmp FILE...

with the files that can hold rows of the hour. Exit 0 with the file written makes the piece,
<out>/<day>/<name>[_<signal>]_<day>T<hh>.<ext>: it is renamed. Anything else is counted in
<piece>.failed, with the end of what the program said, and tried again at the next run, MAX_TRIES
times in all; delete the .failed file to try again. No program is started while the disk has less
than --floor-gb free: the receiver must not stop for pieces.

DAYS, for a product with "add". When a day is over and none of its hours waits:

    PROGRAM... --add --out DAYFILE.tmp PIECE...

makes <out>/days/<name>[_<signal>]_<day>.<ext>, again when a piece is newer than it. A product of
kind "day" is made from the whole day at once instead (--day YYYYMMDD --pieces <out>/<day>), and
the day's pieces are kept until it is finished. The order within a day is the cheapest first:
the day files that are made and not yet on cs00 are copied, the smallest first; then the "add"
day files are made, each copied as it is made; the "day" products, which take minutes each, come
last (12-25: made files waited hours behind them). The day file
is copied once to <root>/<pointing>/<name>/<signal or "all">_<day>.<ext>, at --mbps, and read back
(rec_archive.archive); <pointing> is the declared pointing at the day's end
(config/pointings.yaml). The copy holds rec_archive.py's lock, so that the two write to cs00 one
after the other. --keep-h after its day file is proven on cs00, a day's pieces and the day file
are deleted here; <out>/days.json records the copies.

The products are PRODUCTS below, or --products FILE: a JSON list of {"name", "ext", "argv",
"signal", "add", "inputs", "since", "spent"}, argv being the program and its fixed arguments. A product with "inputs"
is given those paths instead of the stream's files and says itself whether the hour is complete:
exit status NOT_READY (75) leaves the hour waiting without counting a try. "since" (unix s): no
piece of an earlier hour. "spent" ("{hour}" = YYYYmmddTHH, "{signal}"): a directory of the hour's input
that is removed once the hour's piece is in place. This program knows nothing
of what a piece holds. No work on the hours is started --budget-s after the run began, and none on
the days --day-budget-s after the days' part began: neither can use up the other's time. What is
started is finished; cron starts the next run. <out>/reduce.json has the
last run, for fleet_health.py."""
import argparse
import calendar
import fcntl
import glob
import json
import os
import re
import shutil
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
GNSS = os.path.join(K, "python", "scripts", "gnss")
sys.path.insert(0, HERE)
sys.path.insert(0, GNSS)
import gnss_cube_compact  # noqa: E402
import gnss_rec_read  # noqa: E402
import rec_archive  # noqa: E402
from cube_spool import free_bytes, read_json, write_json  # noqa: E402

DIR = "/var/tmp/gnss-rec/sums"
OUT = "/var/tmp/gnss-reduce"
ROOT = "/mnt/cs00/data/kvand/gnss_beam/v1"
LOCK = "/var/tmp/gnss-rec/archive.lock"
POINTINGS = os.path.join(K, "config", "pointings.yaml")
HOURS = 46  # rec_archive.py keeps the files 48 h on this host
MAX_TRIES = 3
BUDGET_S = 3000.0
DAY_BUDGET_S = 1800.0  # the days' part has its own, from when it starts; short, so the next hour's pieces do not wait long
LOCK_WAIT_S = 900.0  # the other holders keep the lock at most ~12 min at a time
TIMEOUT_S = 3000.0
DAY_TIMEOUT_S = 14400.0
KEEP_H = 2.0
FLOOR_GB = 1600.0  # between rec_archive's floor (1700) and the receiver's stop (1500)
CPLX = [sys.executable, "-B", os.path.join(GNSS, "gnss_rec_cplx.py")]
POWER = [sys.executable, "-B", os.path.join(GNSS, "gnss_rec_power.py")]
PHASE = [sys.executable, "-B", os.path.join(GNSS, "gnss_rec_phase.py")]
P12 = [sys.executable, "-B", os.path.join(GNSS, "gnss_p12_cplx.py")]
ABS = [sys.executable, "-B", os.path.join(GNSS, "gnss_abs_day.py")]
ABSROWS = [sys.executable, "-B", os.path.join(GNSS, "gnss_absrows_day.py")]
ABSMAP = [sys.executable, "-B", os.path.join(GNSS, "gnss_absmap_day.py")]
PLOTS = [sys.executable, "-B", os.path.join(GNSS, "gnss_day_plots.py")]
# the chains gnss_absrows_day.py solves (its SIGNALS); gw_1202 is gnss_abs_day.py's
ABSROWS_SIGNALS = (
    "gps_l5", "gps_l2c", "gal_e5a", "gal_e5b", "gal_e6", "bds_b2a", "bds_b2b", "bds_b3i", "glo_l3oc",
)
P12_ROOT = "/mnt/cs00/data/kvand/gnss_cube/phase12/{pointing}"
P12_SINCE = calendar.timegm(
    (2026, 12, 24, 0, 0, 0)
)  # live only: no back hours from cs00
# four more codes from 12-25 (KV 12-25: the nine of the abs solve; no L1, which has no standalone reference)
P12_MORE = ("gps_l2c", "gal_e5b", "bds_b2b", "glo_l3oc")
P12_MORE_SINCE = calendar.timegm((2026, 12, 25, 0, 0, 0))
# The power maps of the signals the stream does not carry, from the fold's spool (gnss_cube_power.py)
SPOOL_POWER = [sys.executable, "-B", os.path.join(GNSS, "gnss_l0_power.py")]
SPOOL = "/var/tmp/gnss-reduce/spool"
SPOOL_INPUTS = ["--spool", SPOOL, "--dirs-kept", "/var/tmp/gnss-rec/dirs"]
SPOOL_SINCE = calendar.timegm(
    (2026, 12, 24, 3, 0, 0)
)  # the first hour the fold spools whole
SPOOL_SIGNALS = (
    "bds_b1c bds_b1i bds_b2a bds_b2b bds_b3i gal_e1c gal_e5a gal_e5b gal_e6 glo_l1of glo_l2oc "
    "glo_l2of glo_l2p glo_l3oc gps_l1c gps_l1ca gps_l2c gps_l2pw gps_l5 qzss_l2c qzss_l5 "
    "qzss_l6d qzss_l6e sbas_l1 sbas_l5"
).split()
PRODUCTS = [
    {
        "name": "yield",
        "ext": "json",
        "argv": [sys.executable, "-B", os.path.join(GNSS, "gnss_rec_yield.py")],
        "add": True,
    },
    {"name": "cplx", "signal": "gw_1202", "ext": "h5", "argv": CPLX, "add": True},
    {"name": "cplx", "signal": "cs_1176", "ext": "h5", "argv": CPLX, "add": True},
    {"name": "power", "signal": "gw_1202", "ext": "h5", "argv": POWER, "add": True,
     "spent": SPOOL + "/{hour}/{signal}"},  # the fold spools it too; the stream is its source
    {"name": "power", "signal": "cs_1176", "ext": "h5", "argv": POWER, "add": True,
     "spent": SPOOL + "/{hour}/{signal}"},  # the fold spools it too; the stream is its source
    {"name": "phase", "signal": "gw_1202", "ext": "h5", "argv": PHASE, "add": True},
    # the array against the standalone, made once from the day's phase pieces (dtv, KV 12-24)
    {"name": "abs", "signal": "gw_1202", "ext": "h5", "argv": ABS, "kind": "day"},
] + [
    # the array against the standalone from the tracking rows (the RAM mirror), one file per chain
    {"name": "abs", "signal": sg, "ext": "h5", "argv": ABSROWS, "kind": "day", "pass_signal": True}
    for sg in ABSROWS_SIGNALS
] + [
    # the four band maps from the nine chains' files of this day and up to six before, read from
    # cs00: after the chains, and it waits (exit 75) until all nine of the day are there (dtv)
    {"name": "absmap", "ext": "h5", "argv": ABSMAP, "kind": "day"},
] + [
    {"name": "p12cplx", "signal": sg, "ext": "h5", "argv": P12, "add": True, "inputs": [P12_ROOT],
     "since": P12_MORE_SINCE}
    for sg in P12_MORE
] + [
    {
        "name": "p12cplx",
        "signal": "gps_l5",
        "ext": "h5",
        "argv": P12,
        "add": True,
        "inputs": [P12_ROOT],
        "since": P12_SINCE,
    },
    {
        "name": "p12cplx",
        "signal": "gal_e5a",
        "ext": "h5",
        "argv": P12,
        "add": True,
        "inputs": [P12_ROOT],
        "since": P12_SINCE,
    },
    {
        "name": "p12cplx",
        "signal": "gal_e6",
        "ext": "h5",
        "argv": P12,
        "add": True,
        "inputs": [P12_ROOT],
        "since": P12_SINCE,
    },
    {
        "name": "p12cplx",
        "signal": "bds_b2a",
        "ext": "h5",
        "argv": P12,
        "add": True,
        "inputs": [P12_ROOT],
        "since": P12_SINCE,
    },
    {
        "name": "p12cplx",
        "signal": "bds_b3i",
        "ext": "h5",
        "argv": P12,
        "add": True,
        "inputs": [P12_ROOT],
        "since": P12_SINCE,
    },
] + [
    {
        "name": "power",
        "signal": sg,
        "ext": "h5",
        "argv": SPOOL_POWER,
        "add": True,
        "add_argv": POWER,
        "inputs": SPOOL_INPUTS,
        "since": SPOOL_SINCE,
        "spent": SPOOL + "/{hour}/{signal}",
        "lanes": True,
    }
    for sg in SPOOL_SIGNALS
] + [
    # the day's plot page, from the day files of all the others: the last, and it says itself
    # (exit 75) while one of them, or the night's projection, is still to come (KV 12-25)
    {"name": "plots", "ext": "tar", "argv": PLOTS, "kind": "day"},
]
# Products marked "lanes" run side by side, one per lane, each pinned to its cpus: the offline
# cpus 26, 27, 58, 59 are two physical cores (26/58 and 27/59), so two lanes (KV 12-24).
LANES = ("26,58", "27,59")


def ready_hours(now, n):
    """The starts (unix s) of the last n hours that are ready at `now`, the newest first."""
    last = (int(now - gnss_rec_read.LATE_S) // 3600 - 1) * 3600
    return [last - 3600 * i for i in range(n)]


def files_of(base, t):
    """The files that can hold rows of the hour at t. find() names every file opened up to an
    hour before; one last written before the hour began holds none of its rows."""
    return [
        p for p in gnss_rec_read.find(t, t + 3600, base) if os.path.getmtime(p) >= t
    ]


def stem(product):
    return product["name"] + ("_" + product["signal"] if product.get("signal") else "")


def piece(out, product, t):
    g = time.gmtime(t)
    name = "%s_%s.%s" % (stem(product), time.strftime("%Y%m%dT%H", g), product["ext"])
    return os.path.join(out, time.strftime("%Y%m%d", g), name)


def pieces(out, product, day):
    """The pieces of a day that are there, in order."""
    pat = "%s_%sT[0-9][0-9].%s" % (stem(product), day, product["ext"])
    return sorted(glob.glob(os.path.join(out, day, pat)))


def day_file(out, product, day):
    return os.path.join(out, "days", "%s_%s.%s" % (stem(product), day, product["ext"]))


def on_root(root, pointing, product, day):
    name = "%s_%s.%s" % (product.get("signal") or "all", day, product["ext"])
    return os.path.join(root, pointing, product["name"], name)


NOT_READY = 75  # a program's exit status for "the hour's input is not all there yet": no try is counted
WAIT = "not ready"


def make(cmd, path, files, timeout):
    """Run cmd --out <path>.tmp files: "" with the result at `path`, WAIT, else why not."""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        p = subprocess.run(
            cmd + ["--out", tmp] + files,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
        why = "" if p.returncode == 0 else "exit %d: " % p.returncode
        if p.returncode == NOT_READY:
            why = WAIT
        elif why:
            why += p.stdout.decode(errors="replace")[-400:]
    except (OSError, subprocess.TimeoutExpired) as e:
        why = repr(e)[:400]
    if not why and not os.path.exists(tmp):
        why = "exit 0 without a file"
    if why:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return why
    os.replace(tmp, path)
    return ""


def attempt(cmd, path, files, timeout, a, res, clock):
    """Make `path` with cmd unless it failed MAX_TRIES times: True when it is there now."""
    tries = read_json(path + ".failed").get("n", 0)
    if tries >= MAX_TRIES:
        res["given_up"].append(os.path.basename(path))
        return False
    if clock() > a.until:
        return False
    if free_bytes(a.out) < a.floor_gb * 1e9:
        res["disk"] = True
        return False
    why = make(cmd, path, files, timeout)
    if why == WAIT:
        return False
    if why:
        write_json(path + ".failed", {"n": tries + 1, "at": clock(), "why": why})
        res["failed"].append("%s: %s" % (os.path.basename(path), why))
        return False
    if tries:
        os.unlink(path + ".failed")
    res["made"] += 1
    return True


def spend(product, t, hour_stem):
    """Remove the hour's input that the product names as "spent", once its piece is in place."""
    tpl = product.get("spent")
    if not tpl:
        return
    d = tpl.format(hour=hour_stem, signal=product.get("signal", ""))
    # only a directory of this hour, never a parent of it
    if hour_stem not in os.path.relpath(d, os.path.dirname(tpl.split("{")[0] + "x")):
        return
    if os.path.isdir(d):
        shutil.rmtree(d)
    hour = os.path.dirname(d)  # the hour's directory once every product has spent its part
    if os.path.basename(hour) == hour_stem and os.path.isdir(hour) and not os.listdir(hour):
        try:
            os.rmdir(hour)
        except OSError:  # the fold wrote into it meanwhile
            pass


def hours(a, products, res, clock):
    """Make the pieces that are due; the starts of the hours that still wait for one."""
    waiting = []
    for t in ready_hours(res["at"], a.hours):
        laned = []
        stream = files_of(a.dir, t)
        hour = time.strftime("%Y-%m-%dT%H", time.gmtime(t))
        for product in products:
            # "inputs": the product reads these (e.g. the phase12 root; "{pointing}" is the hour's
            # pointing) and judges itself whether the hour is complete (NOT_READY); else the
            # stream's files of the hour
            if product.get("kind") == "day" or t < product.get("since", 0):
                continue
            point = gnss_cube_compact.pointing_at(a.epochs, t + 1800)
            files = [
                x.format(pointing=point) for x in product.get("inputs", [])
            ] or stream
            if not files:
                continue
            path = piece(a.out, product, t)
            stem = time.strftime("%Y%m%dT%H", time.gmtime(t))
            # a day already copied to cs00 is finished: its pieces are deleted KEEP_H after the
            # copy, well inside the hours looked at, and must not be made again (12-24: they were,
            # and the day made again differed from the copy)
            if product.get("add") and os.path.basename(
                day_file(a.out, product, stem[:8])
            ) in a.done:
                spend(product, t, stem)  # the fold may still write the hour's input after the copy
                continue
            if os.path.exists(path):
                spend(product, t, stem)
                continue
            cmd = list(product["argv"])
            if product.get("signal"):
                cmd += ["--signal", product["signal"]]
            cmd += ["--hour", hour]
            job = (product, t, stem, cmd, path, files)
            if product.get("lanes") and getattr(a, "lanes", ()):
                laned.append(job)
            else:
                run_job(job, [], a, res, clock, waiting)
        run_lanes(laned, a, res, clock, waiting)
    return waiting


def run_job(job, prefix, a, res, clock, waiting):
    product, t, stem, cmd, path, files = job
    given_up = len(res["given_up"])
    made = attempt(prefix + cmd, path, files, a.timeout_s, a, res, clock)
    if made:
        spend(product, t, stem)
    if not made and len(res["given_up"]) == given_up:
        waiting.append(t)


def run_lanes(jobs, a, res, clock, waiting):
    """The jobs side by side, one per lane (taskset to the lane's cpus); res and waiting are
    shared, each job writes only its own piece."""
    if not jobs:
        return
    todo = queue.Queue()
    for j in jobs:
        todo.put(j)

    def lane(cpus):
        while True:
            try:
                j = todo.get_nowait()
            except queue.Empty:
                return
            run_job(j, ["taskset", "-c", cpus], a, res, clock, waiting)

    th = [threading.Thread(target=lane, args=(c,)) for c in a.lanes]
    for x in th:
        x.start()
    for x in th:
        x.join()


def to_root(a, product, day, path, done, res, clock):
    """Copy a day file to cs00 unless it is recorded there; True when it is proven there."""
    st = os.stat(path)
    name = os.path.basename(path)
    if done.get(name, {}).get("key") == rec_archive.key(st):
        return True
    if clock() > a.until:
        return False
    if not os.path.isdir(os.path.dirname(a.root)):
        res["failed"].append(
            "%s is not there: cs00 not mounted?" % os.path.dirname(a.root)
        )
        return False
    end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86399
    pointing = gnss_cube_compact.pointing_at(a.epochs, end)
    dst = on_root(a.root, pointing, product, day)
    with open(a.lock, "a") as lock:
        # The lock is shared (rec_archive.py, the site's archive, the projection night, each
        # holding it for minutes at a time): one try per run lost to them for hours (12-25), so
        # wait for it, up to --lock-wait-s (real time: a run's clock may be a test's).
        until = time.monotonic() + getattr(a, "lock_wait_s", 0.0)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= until:
                    return False  # still held: the next run
                time.sleep(min(5.0, max(0.05, until - time.monotonic())))
        try:
            sha = rec_archive.archive(path, dst, st, a.mbps)
        except OSError as e:
            res["failed"].append("%s: %r" % (name, e))
            return False
    if sha is None:
        res["failed"].append("%s: cs00 has another file at %s" % (name, dst))
        return False
    done[name] = {"key": rec_archive.key(st), "sha256": sha, "at": clock(), "root": dst}
    write_json(os.path.join(a.out, "days.json"), done)
    res["copied"] += 1
    return True


def newer(path, have):
    """The pieces the day file at `path` lacks: all of `have` when it is not there."""
    if not os.path.exists(path):
        return have
    return [p for p in have if os.path.getmtime(p) > os.path.getmtime(path)]


def copy_made(a, products, day, done, res, clock):
    """Copy the day files that are made and not recorded on cs00, the smallest first: one of
    39 GB must not hold back forty small ones. An "add" file that a newer piece waits for is
    made again first."""
    made = []
    for product in products:
        if not (product.get("add") or product.get("kind") == "day"):
            continue
        path = day_file(a.out, product, day)
        if os.path.basename(path) in done or not os.path.exists(path):
            continue
        if product.get("add") and newer(path, pieces(a.out, product, day)):
            continue
        made.append((os.path.getsize(path), path, product))
    for _, path, product in sorted(made, key=lambda m: m[:2]):
        to_root(a, product, day, path, done, res, clock)


def day_product(a, product, day, done, res, clock):
    """A product made from the whole day at once (kind "day": argv --day YYYYMMDD --pieces
    <out>/<day> --out <file>), then copied to cs00. True when it is finished with the day:
    copied, given up, or made when there is no cs00. Until then the day's pieces are kept."""
    path = day_file(a.out, product, day)
    name = os.path.basename(path)
    if name in done:
        if clock() - done[name]["at"] >= a.keep_h * 3600 and os.path.exists(path):
            os.unlink(path)
        return True
    if read_json(path + ".failed").get("n", 0) >= MAX_TRIES:
        res["given_up"].append(name)
        return True
    if os.path.exists(path):  # made in an earlier run: copy_made() had this run's try
        return not a.root
    cmd = list(product["argv"]) + ["--day", day, "--pieces", os.path.join(a.out, day)]
    if product.get("pass_signal"):
        cmd += ["--signal", product["signal"]]
    if not attempt(cmd, path, [], DAY_TIMEOUT_S, a, res, clock):
        return False
    return not a.root or to_root(a, product, day, path, done, res, clock)


def days(a, products, waiting, res, clock):
    """Make the day files that are due, copy them to cs00, and delete what is proven there."""
    busy = {time.strftime("%Y%m%d", time.gmtime(t)) for t in waiting}
    done = read_json(os.path.join(a.out, "days.json"))
    # the days' own time: the hours may have used all of theirs (12-25: day files waited for it)
    a.until = clock() + getattr(a, "day_budget_s", DAY_BUDGET_S)
    for day in sorted(d for d in os.listdir(a.out) if re.fullmatch(r"\d{8}", d)):
        over = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
        if res["at"] < over + gnss_rec_read.LATE_S or day in busy:
            continue
        # The cheapest first (12-25: 39 GB of made files waited 4-7 h behind the solves). Each
        # file has one try at its copy per run: here, or just after it is made below.
        if a.root:
            copy_made(a, products, day, done, res, clock)
        for product in products:
            if not product.get("add"):
                continue
            path, have = day_file(a.out, product, day), pieces(a.out, product, day)
            # copied: never made again
            if os.path.basename(path) in done or not newer(path, have):
                continue
            # "add_argv": the program that adds the pieces, where the one that makes them cannot
            # (gnss_l0_power.py has no --add; its pieces are gnss_rec_power.py's kind)
            cmd = list(product.get("add_argv", product["argv"])) + ["--add"]
            if attempt(cmd, path, have, DAY_TIMEOUT_S, a, res, clock) and a.root:
                to_root(a, product, day, path, done, res, clock)
        held = False  # a day product not finished with the day keeps the day's pieces
        for product in products:
            if product.get("kind") == "day":
                held |= not day_product(a, product, day, done, res, clock)
        for product in products:  # what is proven on cs00 --keep-h ago is deleted here
            if not product.get("add"):
                continue
            path, have = day_file(a.out, product, day), pieces(a.out, product, day)
            name = os.path.basename(path)
            if name in done:  # also the leftovers of a day made again after its copy
                since, gone = done[name]["at"], have + ([path] if os.path.exists(path) else [])
            elif a.root or not os.path.exists(path) or newer(path, have):
                continue
            else:  # no cs00: the day file stays, its pieces go
                since, gone = os.path.getmtime(path), have
            if held or clock() - since < a.keep_h * 3600:
                continue
            for p in gone:
                os.unlink(p)
        if not os.listdir(os.path.join(a.out, day)):
            os.rmdir(os.path.join(a.out, day))


def run(a, now=None, clock=time.time):
    now = clock() if now is None else now
    products = PRODUCTS
    if a.products:
        with open(a.products) as fh:
            products = json.load(fh)
    a.epochs = gnss_cube_compact.load_pointings(a.pointings)
    res = {"at": now, "made": 0, "copied": 0, "failed": [], "given_up": []}
    os.makedirs(a.out, exist_ok=True)
    a.done = read_json(os.path.join(a.out, "days.json"))
    a.until = now + a.budget_s  # no work is started after it; days() sets its own
    waiting = hours(a, products, res, clock)
    days(a, products, waiting, res, clock)
    res["waiting"] = len(waiting)
    res["oldest_waiting_h"] = (
        round((now - min(waiting)) / 3600 - 1, 2) if waiting else 0.0
    )
    res["ended"] = clock()
    write_json(os.path.join(a.out, "reduce.json"), res)
    return res


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--dir", default=DIR, help="where the day directories of rec_*.grd are"
    )
    ap.add_argument("--out", default=OUT)
    ap.add_argument(
        "--root", default=ROOT, help="where the day files go on cs00 ('' for nowhere)"
    )
    ap.add_argument("--lock", default=LOCK, help="rec_archive.py's lock")
    ap.add_argument("--lock-wait-s", type=float, default=LOCK_WAIT_S,
                    help="a day file's copy waits this long for the lock, then leaves it to the next run")
    ap.add_argument("--pointings", default=POINTINGS)
    ap.add_argument(
        "--products", help="JSON list of products, in place of the built-in ones"
    )
    ap.add_argument("--hours", type=int, default=HOURS)
    ap.add_argument("--lanes", type=lambda v: tuple(x for x in v.split(";") if x),
                    default=LANES, help='cpu sets of the side-by-side lanes, ";"-separated ("" for none)')
    ap.add_argument("--keep-h", type=float, default=KEEP_H)
    ap.add_argument("--floor-gb", type=float, default=FLOOR_GB)
    ap.add_argument(
        "--mbps",
        type=float,
        default=rec_archive.MBPS,
        help="pace of the copy to cs00, MB/s",
    )
    ap.add_argument("--budget-s", type=float, default=BUDGET_S,
                    help="no work on the hours is started this long after the run began")
    ap.add_argument("--day-budget-s", type=float, default=DAY_BUDGET_S,
                    help="none on the days this long after their part began")
    ap.add_argument(
        "--timeout-s", type=float, default=TIMEOUT_S, help="per program run"
    )
    a = ap.parse_args()
    r = run(a)
    if r["made"] or r["copied"] or r["failed"] or r["given_up"]:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), r, flush=True)
    sys.exit(bool(r["failed"] or r["given_up"]))


if __name__ == "__main__":
    main()
