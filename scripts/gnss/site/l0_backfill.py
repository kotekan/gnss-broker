#!/usr/bin/env python3
"""l0_backfill.py: the power product of past days from the cube's 1-s archive (L0), oldest day first.

    l0_backfill.py --days 20261206 20261222 --signals gw_1202 cs_1176 [--window 4 13] [--mbps 50]

For each UTC day from the first to the last given, and each signal: the 24 hourly pieces (gnss_l0_power.py, one
process per hour), their sum (gnss_rec_power.py --add), one copy to
<root>/<pointing>/power/<signal>_<day>.h5 that is read back and compared (rec_archive.archive, under rec_archive's
lock, so that one program writes to cs00 at a time), an entry in <out>/days_backfill.json (as rec_reduce.py's
days.json, with "source": "l0"), and then the local pieces and day file are removed.

It never replaces a day file: a (day, signal) whose file is on the root is skipped. It reads only incoh, energy, w
and prn of the L0 files, paced by --mbps. Outside --window (UTC hours, start and end; the end may be smaller than the
start) it waits between hours of data; a file <out>/PAUSE holds it the same way. Killed and started again it goes on
after the last whole piece."""
import argparse, calendar, fcntl, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
PY = os.path.join(K, "python", "scripts", "gnss")
sys.path[:0] = [HERE, PY]
import gnss_cube_compact  # noqa: E402
import rec_archive  # noqa: E402

OUT = "/var/tmp/gnss-backfill"
ROOT = "/mnt/cs00/data/kvand/gnss_beam/v1"
LOCK = "/var/tmp/gnss-rec/archive.lock"
POINTINGS = os.path.join(K, "config", "pointings.yaml")


def say(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg, flush=True)


def in_window(window, now=None):
    if not window:
        return True
    h = time.gmtime(time.time() if now is None else now).tm_hour
    a, b = window
    return a <= h < b if a <= b else (h >= a or h < b)


def hold(a):
    """Wait while outside the window or while PAUSE is there."""
    told = False
    while not in_window(a.window) or os.path.exists(os.path.join(a.out, "PAUSE")):
        if not told:
            say("waiting (outside the window, or PAUSE)")
            told = True
        time.sleep(60)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def write_json(path, d):
    with open(path + ".tmp", "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)


def one(a, day, signal, epochs):
    d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
    pointing = gnss_cube_compact.pointing_at(epochs, d0 + 86399)
    if gnss_cube_compact.pointing_at(epochs, d0) != pointing:
        say("%s %s: the pointing changes inside the day, day left" % (day, signal))
        return False
    dst = os.path.join(
        a.root,
        pointing,
        "power",
        "%s_%s.h5" % (signal, day),
    )
    if os.path.exists(dst):
        say("%s %s: %s is there, skipped" % (day, signal, dst))
        return True
    pdir = os.path.join(a.out, day)
    os.makedirs(pdir, exist_ok=True)
    pieces = []
    for h in range(24):
        hold(a)
        hour = time.strftime("%Y-%m-%dT%H", time.gmtime(d0 + 3600 * h))
        p = os.path.join(pdir, "power_%s_%sT%02d.h5" % (signal, day, h))
        if not os.path.exists(p):
            cmd = [
                sys.executable,
                "-B",
                os.path.join(PY, "gnss_l0_power.py"),
                "--hour",
                hour,
                "--signal",
                signal,
            ]
            cmd += ["--out", p + ".tmp", "--mbps", str(a.mbps), "--l0", a.l0]
            r = subprocess.run(cmd)
            if r.returncode:
                say(
                    "%s %s: piece %s failed (rc %d), day left"
                    % (day, signal, hour, r.returncode)
                )
                return False
            os.replace(p + ".tmp", p)
        pieces.append(p)
    name = "power_%s_%s.h5" % (signal, day)
    local = os.path.join(a.out, name)
    cmd = [
        sys.executable,
        "-B",
        os.path.join(PY, "gnss_rec_power.py"),
        "--add",
        "--out",
        local + ".tmp",
    ] + pieces
    if subprocess.run(cmd).returncode:
        say("%s %s: the sum of the pieces failed, day left" % (day, signal))
        return False
    os.replace(local + ".tmp", local)
    st = os.stat(local)
    with open(a.lock, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # waits for rec_archive.py / rec_reduce.py
        sha = rec_archive.archive(local, dst, st, a.wmbps)
    if sha is None:
        say(
            "%s %s: %s is another file, NOT replaced; local copy kept"
            % (day, signal, dst)
        )
        return False
    ledger = os.path.join(a.out, "days_backfill.json")
    done = read_json(ledger)
    done[name] = {
        "key": rec_archive.key(st),
        "sha256": sha,
        "at": time.time(),
        "root": dst,
        "source": "l0",
    }
    write_json(ledger, done)
    for p in pieces + [local]:
        os.remove(p)
    say("%s %s: done, %.2f GB at %s" % (day, signal, st.st_size / 1e9, dst))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--days", nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--signals", nargs="+", required=True)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument(
        "--l0", default="/mnt/cs00/data/kvand/gnss_cube/l0/p5_taua_20261024"
    )
    ap.add_argument("--lock", default=LOCK)
    ap.add_argument("--pointings", default=POINTINGS)
    ap.add_argument(
        "--window",
        nargs=2,
        type=int,
        metavar=("H0", "H1"),
        help="UTC hours in which it reads",
    )
    ap.add_argument("--mbps", type=float, default=25.0, help="read pace")
    ap.add_argument(
        "--wmbps", type=float, default=25.0, help="pace of the copy to the root"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    epochs = gnss_cube_compact.load_pointings(a.pointings)
    t = calendar.timegm(time.strptime(a.days[0], "%Y%m%d"))
    t1 = calendar.timegm(time.strptime(a.days[1], "%Y%m%d"))
    bad = []
    while t <= t1:
        day = time.strftime("%Y%m%d", time.gmtime(t))
        for s in a.signals:
            if not one(a, day, s, epochs):
                bad.append("%s %s" % (day, s))
        t += 86400
    say("END, days left: %s" % (", ".join(bad) or "none"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
