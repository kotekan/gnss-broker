#!/usr/bin/env python3
"""The hourly step of the reduction of the 10-ms record stream on cx40: every hour of rows is
reduced to small pieces while its files are still on this host's disk.

    rec_reduce.py            cron, every 10 min, through reduce_run.sh (the line is in
                             docs/CHORD_REC_STREAM.md)

An hour (UTC) is ready gnss_rec_read.LATE_S after its end: a row reaches its file that long after
its data at most, so the last ones are in the next file, which may still be open. For every ready
hour of the last --hours that has files, the newest first, and every product that has no piece
of it yet, the product's program runs once:

    PROGRAM... --hour 2026-12-23T16 --out <out>/<day>/<name>_<day>T<hh>.<ext>.tmp FILE...

with the files that can hold rows of the hour. Exit 0 with the file written makes the piece: it is
renamed. Anything else is counted in <piece>.failed, with the end of what the program said, and
the hour is tried again at the next run, MAX_TRIES times in all; delete the .failed file to try
again. This program knows nothing of what a piece holds.

The products are PRODUCTS below, or --products FILE: a JSON list of {"name", "ext", "argv"}, argv
being the program and its fixed arguments. A run ends after --budget-s; cron starts the next.
<out>/reduce.json has the last run, for fleet_health.py."""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GNSS = os.path.normpath(
    os.path.join(HERE, "..", "..", "..", "python", "scripts", "gnss")
)
sys.path.insert(0, HERE)
sys.path.insert(0, GNSS)
import gnss_rec_read  # noqa: E402
from cube_spool import read_json, write_json  # noqa: E402

DIR = "/var/tmp/gnss-rec/sums"
OUT = "/var/tmp/gnss-reduce"
HOURS = 46  # rec_archive.py keeps the files 48 h on this host
MAX_TRIES = 3
BUDGET_S = 3000.0
TIMEOUT_S = 3000.0
PRODUCTS = [
    {
        "name": "yield",
        "ext": "json",
        "argv": [sys.executable, "-B", os.path.join(GNSS, "gnss_rec_yield.py")],
    },
]


def ready_hours(now, n):
    """The starts (unix s) of the last n hours that are ready at `now`, the newest first."""
    last = (int(now - gnss_rec_read.LATE_S) // 3600 - 1) * 3600
    return [last - 3600 * i for i in range(n)]


def files_of(base, t):
    """The files that can hold rows of the hour at t. find() names every file opened up to an
    hour before; one last written before the hour began holds none of its rows."""
    return [
        p
        for p in gnss_rec_read.find(t, t + 3600, base)
        if p.endswith(".part") or os.path.getmtime(p) >= t
    ]


def piece(out, product, t):
    g = time.gmtime(t)
    name = "%s_%s.%s" % (product["name"], time.strftime("%Y%m%dT%H", g), product["ext"])
    return os.path.join(out, time.strftime("%Y%m%d", g), name)


def make(product, t, path, files, timeout):
    """Run the product's program for the hour at t: "" with the piece at `path`, else why not."""
    tmp = path + ".tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hour = time.strftime("%Y-%m-%dT%H", time.gmtime(t))
    cmd = list(product["argv"]) + ["--hour", hour, "--out", tmp] + files
    try:
        p = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout
        )
        why = "" if p.returncode == 0 else "exit %d: " % p.returncode
        if why:
            why += p.stdout.decode(errors="replace")[-400:]
    except (OSError, subprocess.TimeoutExpired) as e:
        why = repr(e)[:400]
    if not why and not os.path.exists(tmp):
        why = "exit 0 without a piece"
    if why:
        if os.path.exists(tmp):
            os.unlink(tmp)
        return why
    os.replace(tmp, path)
    return ""


def run(a, now=None, clock=time.time):
    now = clock() if now is None else now
    products = PRODUCTS
    if a.products:
        with open(a.products) as fh:
            products = json.load(fh)
    res = {"at": now, "made": 0, "failed": [], "given_up": []}
    waiting = []
    for t in ready_hours(now, a.hours):
        files = files_of(a.dir, t)
        if not files:
            continue
        for product in products:
            path = piece(a.out, product, t)
            if os.path.exists(path):
                continue
            tries = read_json(path + ".failed").get("n", 0)
            if tries >= MAX_TRIES:
                res["given_up"].append(os.path.basename(path))
                continue
            waiting.append(t)
            if clock() - now > a.budget_s:
                continue
            why = make(product, t, path, files, a.timeout_s)
            if why:
                write_json(
                    path + ".failed", {"n": tries + 1, "at": clock(), "why": why}
                )
                res["failed"].append("%s: %s" % (os.path.basename(path), why))
                continue
            if tries:
                os.unlink(path + ".failed")
            waiting.pop()
            res["made"] += 1
    res["waiting"] = len(waiting)
    res["oldest_waiting_h"] = (
        round((now - min(waiting)) / 3600 - 1, 2) if waiting else 0.0
    )
    res["ended"] = clock()
    os.makedirs(a.out, exist_ok=True)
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
        "--products", help="JSON list of products, in place of the built-in ones"
    )
    ap.add_argument("--hours", type=int, default=HOURS)
    ap.add_argument("--budget-s", type=float, default=BUDGET_S)
    ap.add_argument(
        "--timeout-s", type=float, default=TIMEOUT_S, help="per program run"
    )
    a = ap.parse_args()
    r = run(a)
    if r["made"] or r["failed"] or r["given_up"]:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), r, flush=True)
    sys.exit(bool(r["failed"] or r["given_up"]))


if __name__ == "__main__":
    main()
