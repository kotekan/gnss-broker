#!/usr/bin/env python3
"""gnss_absrows_day.py --day YYYYMMDD --signal CHAIN --out DAYFILE.h5 [--pieces DIR, ignored]   The day product "abs" of a chain the trackers follow.

CHORD's steered sum against the standalone antenna for one chain and one UTC day, from the two receivers' tracking rows
(gw_1202 has its own program, gnss_abs_day.py, from the 10-ms stream). The steps are the settled nightly's
(builds/beammaps_nightly, 12-17), each a program of this directory:

  1. gnss_absrows_extract.py     the carrier rows of both receivers -> npz
  2. gnss_absrows_elem_share.py  the pol-0 share of CHORD's element rows (rows below 0.30 are left out)
  3. gnss_absrows_site_clock.py  the standalone's clock of the day    } once a day for all chains,
  4. gnss_absrows_freeze.py      the nodes' transit-freeze windows    } kept in --shared
  5. gnss_absrows_solve.py       clock per epoch, constant per arc, baseline correction; the whole day
  6. gnss_absrows_h5.py          the record and its sums per HEALPix pixel -> the day file (its doc says how to read it)

Rows: the local mirror on cx40 (obs_mirror.py: $GNSS_OBS_STAGE, default /mnt/gnss-ram/obs, chord/ and standalone/)
when a file there has the size of its source, read at full speed; else the source on the NFS home, at 10 MB/s.
$ABSROWS_CHORD_DIR / $ABSROWS_SITE_DIR name the two directories outright (then read unpaced unless $RATE_MBPS is set).

Where the standalone's carrier phase broke on every satellite at once (its broker restarted, or samples were lost) is
found in its GPS L5 rows by step 3 (site_breaks below); the solve drops the rows from there until the loops have settled
and splits every standalone arc. Receiver restarts are also in the clock.

Exit: 0 written; 75 not ready (rows missing or still being written, the day not over; nothing counted against the day);
2 cannot (no rows of this chain 6 h after the day's end, more than one F-engine start in the day, or a solve of
fewer than 2000 samples or 5 satellites); 1 failed.
Environment: GNSS_OBS_STAGE, ABSROWS_CHORD_DIR, ABSROWS_SITE_DIR, RATE_MBPS, GNSS_FRAME0_LEDGER, GNSS_BRDC_DIR,
GW_FEED_DIR (gw_pass_fit of the standalone; not in this tree), ABS_PARTIAL=1 (a part of a day, for tests), KEEP=1."""
import argparse
import calendar
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NOT_READY, CANNOT = 75, 2
# the chains that solve (the survey of 12-23: 12.6-18.4 mm, the same baseline correction within 0.2 m on all nine).
# Not here, each with a tracker on both receivers and a broadcast orbit: qzss_l5, qzss_l2c (two satellites up at
# DRAO, and the clock per epoch needs three); glo_l2oc (three satellites carry it); glo_l2of, glo_l2p (the standalone's
# phase slips by half cycles all the time: 117 mm after the per-carrier ramp, no solution).
SIGNALS = ("bds_b2a bds_b2b bds_b3i gal_e5a gal_e5b gal_e6 glo_l3oc gps_l2c gps_l5").split()
MIN_SAMPLES, MIN_SATS = 2000, 5   # below either the solve of a day says nothing: no file
# per chain: more arguments of the solve (bds_b3i: the standalone's prompt C/N0 gate, the rule since 12-22)
SOLVE_MORE = {"bds_b3i": ["--site-cn0p-min", "35"]}
NFS_CHORD, NFS_SITE = "/home/kvand/gnss/fixtures/obs", "/home/kvand/gnss/standalone/run/obs"
SETTLE_S, DROP_S = 600.0, 30.0
SHARED_KEEP_S = 48 * 3600.0


def rows_dirs(names_chord, names_site):
    """-> (chord dir, site dir, pace MB/s or 0, what to call it)"""
    e = os.environ
    if e.get("ABSROWS_CHORD_DIR") and e.get("ABSROWS_SITE_DIR"):
        return e["ABSROWS_CHORD_DIR"], e["ABSROWS_SITE_DIR"], float(e.get("RATE_MBPS", "0") or 0), "given"
    stage = e.get("GNSS_OBS_STAGE", "/mnt/gnss-ram/obs")
    same = lambda a, b: os.path.isfile(a) and os.path.isfile(b) and os.path.getsize(a) == os.path.getsize(b)
    if all(same(os.path.join(stage, "chord", n), os.path.join(NFS_CHORD, n)) for n in names_chord) and \
            all(same(os.path.join(stage, "standalone", n), os.path.join(NFS_SITE, n)) for n in names_site):
        return os.path.join(stage, "chord"), os.path.join(stage, "standalone"), 0.0, "mirror"
    return NFS_CHORD, NFS_SITE, 10.0, "nfs"


def ready(paths, day, now=None):
    """-> None when the rows of the day are complete, else why not"""
    now = time.time() if now is None else now
    end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
    for p in paths:
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return "no rows %s" % os.path.basename(p)
    if os.environ.get("ABS_PARTIAL") == "1":
        return None
    if now < end + 300:
        return "the day %s is not over" % day
    for p in paths:
        if now - os.path.getmtime(p) < 120:
            return "%s still being written" % os.path.basename(p)
    return None


def fengine_start(day, ledger):
    """-> the F-engine starts (unix s) in force during the day: the last one before it and every one inside it"""
    d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
    s = sorted(int(e["frame0_int"]) for e in json.load(open(ledger)))
    before = [v for v in s if v <= d0]
    return before[-1:] + [v for v in s if d0 < v < d0 + 86400]


def site_breaks(prn, t, farc):
    """-> [(t0, t1)] unix s: the moments the standalone's carrier phase broke on every satellite at once, from the rows of
    one chain with many satellites (its GPS L5): the site broker's arc counter (fadr_arc) changes on 5 or more satellites
    within 10 s. Where it goes DOWN on 3 or more of them the broker restarted (the counter starts from 1 again) and its
    loops take minutes to settle: SETTLE_S is left out after it; else (lost samples) DROP_S."""
    import numpy as np
    o = np.lexsort((t, prn))
    p, t, a = np.asarray(prn)[o], np.asarray(t, float)[o], np.asarray(farc)[o]
    ch = np.flatnonzero((p[1:] == p[:-1]) & (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0))
    ev = sorted(zip(t[ch + 1].tolist(), t[ch].tolist(), p[ch].tolist(), (a[ch + 1] < a[ch]).tolist()))
    out, i = [], 0
    while i < len(ev):
        j = i
        while j + 1 < len(ev) and ev[j + 1][0] - ev[i][0] <= 10.0:
            j += 1
        g = ev[i:j + 1]
        if len({e[2] for e in g}) >= 5:
            down = len({e[2] for e in g if e[3]}) >= 3
            out.append((min(e[1] for e in g) - 2.0, max(e[0] for e in g) + (SETTLE_S if down else DROP_S)))
        i = j + 1
    merged = []
    for b0, b1 in out:
        if merged and b0 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b1))
        else:
            merged.append((b0, b1))
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", required=True)
    ap.add_argument("--signal", required=True, choices=SIGNALS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pieces", default=None, help="accepted for the runner's day call; not used (the rows are the input)")
    ap.add_argument("--shared", default=None, help="directory for what all chains of the day share (default: beside --out, absrows_DAY.shared)")
    a = ap.parse_args(argv)
    c, day = a.signal, a.day
    nc, ns = ["%s_%s.jsonl" % (c, day), "elem_%s_%s.jsonl" % (c, day)], ["%s_%s.jsonl" % (v, day) for v in (c, "gps_l5", "gps_l2c")]
    dc, ds, rate, src = rows_dirs(nc, sorted(set(ns)))
    # a mirror copy is as new as its last copy: whether the rows are still being written is asked of the sources
    qc, qs = (NFS_CHORD, NFS_SITE) if src == "mirror" else (dc, ds)
    why = ready([os.path.join(qc, n) for n in nc] + [os.path.join(qs, n) for n in sorted(set(ns))], day)
    if why:
        late = time.time() > calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400 + 21600
        if late and why.startswith("no rows"):
            print("CANNOT: " + why)
            return CANNOT
        print("NOT READY: " + why)
        return NOT_READY
    f0 = fengine_start(day, os.environ.get("GNSS_FRAME0_LEDGER", "/home/kvand/gnss/builds/gw1202/frame0.json"))
    if len(f0) != 1:
        print("CANNOT: %d F-engine starts in force on %s (one wanted): %s" % (len(f0), day, f0))
        return CANNOT
    w = a.out + ".work"
    sh = a.shared or os.path.join(os.path.dirname(os.path.abspath(a.out)), "absrows_%s.shared" % day)
    for d in (w, w + "/x", w + "/xm", sh):
        os.makedirs(d, exist_ok=True)
    # the shared directories of other days beside this one are spent after SHARED_KEEP_S (a few hundred kB each)
    for n in os.listdir(os.path.dirname(sh)):
        o = os.path.join(os.path.dirname(sh), n)
        if n.startswith("absrows_") and n.endswith(".shared") and o != sh and time.time() - os.path.getmtime(o) > SHARED_KEEP_S:
            shutil.rmtree(o, ignore_errors=True)
    env = dict(os.environ, ABSROWS_CHORD_DIR=dc, ABSROWS_SITE_DIR=ds, RATE_MBPS=str(rate), ABSROWS_ROWS_FROM=src)
    py = [sys.executable, "-B", "-u", "-W", "ignore"]
    print("ABSROWS %s %s start %s, rows from %s%s" % (day, c, time.strftime("%H:%M:%SZ", time.gmtime()), src, " at %.0f MB/s" % rate if rate else ""), flush=True)

    def step(args, cwd=w):
        t0 = time.time()
        r = subprocess.run(py + [os.path.join(HERE, args[0])] + args[1:], cwd=cwd, env=env, capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if l.strip()][-2:]
        print("   %s: %.0f s%s" % (args[0], time.time() - t0, "".join("\n      " + l[:300] for l in tail)), flush=True)
        if r.returncode:
            print("ABSROWS FAILED in %s (exit %d): %s" % (args[0], r.returncode, r.stderr[-1500:]))
        return r

    def fail():
        if not os.environ.get("KEEP") == "1":
            shutil.rmtree(w, ignore_errors=True)
        return 1

    for args in (["gnss_absrows_extract.py", "chord", c, day, w + "/x"], ["gnss_absrows_extract.py", "site", c, day, w + "/x"],
                 ["gnss_absrows_elem_share.py", c, day, w]):
        if step(args).returncode:
            return fail()
    # what every chain of the day shares: made by the first chain that comes, under a lock
    clock = os.path.join(sh, "site_clock.npz")
    with open(os.path.join(sh, "lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.isfile(clock):
            if step(["gnss_absrows_site_clock.py", day, clock + ".tmp.npz"]).returncode:
                return fail()
            os.replace(clock + ".tmp.npz", clock)
    r = step(["gnss_absrows_freeze.py", day, w, c])   # the windows are the same for every chain; a minute to make
    if r.returncode:
        return fail()
    import numpy as np
    fw = np.load(w + "/xm/freeze_windows.npy")
    os.symlink(w + "/x/site_%s_%s.npz" % (c, day), w + "/xm/site_%s_%s.npz" % (c, day))
    zc_ = np.load(clock)
    brk = [(float(b0), float(b1)) for b0, b1 in zc_["breaks"].reshape(-1, 2)]
    bs = ",".join("%.0f/%.0f" % b for b in brk)
    env.update(ABSROWS_SITE_BREAK=",".join("%s/%s" % tuple(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(v)) for v in b) for b in brk),
               ABSROWS_FREEZE_MIN="%.1f" % (float((fw[:, 1] - fw[:, 0]).sum()) / 60 if len(fw) else 0.0))
    print("   breaks of the standalone's phase on every satellite: %d%s" % (len(brk), (" (" + env["ABSROWS_SITE_BREAK"] + ")") if brk else ""), flush=True)
    solve = ["gnss_absrows_solve.py", w + "/xm/chord_%s_%s.npz" % (c, day), w + "/xm/site_%s_%s.npz" % (c, day), "--day", day,
             "--t0", "00:00", "--t1", "24:00", "--site-clock", "fit", "--site-clock-npz", clock, "--no-tau", "--frame0", str(f0[0]),
             "--elem-share", w + "/share_%s_%s.npz" % (c, day), "--elem-min-share", "0.30", "--out", w + "/sol"] \
        + (["--site-break", bs] if bs else []) + SOLVE_MORE.get(c, [])
    if step(solve).returncode or not os.path.isfile(w + "/sol_res.npz"):
        return fail()
    with open(w + "/sol.json") as fh:
        sol = json.load(fh)
    if sol["n_sd"] < MIN_SAMPLES or sol["n_sats"] < MIN_SATS:
        print("CANNOT: the solve kept %d samples of %d satellites (%d and %d wanted)" % (sol["n_sd"], sol["n_sats"], MIN_SAMPLES, MIN_SATS))
        fail()
        return CANNOT
    if step(["gnss_absrows_h5.py", w + "/sol", a.out, day, c]).returncode:
        return fail()
    if not os.environ.get("KEEP") == "1":
        shutil.rmtree(w, ignore_errors=True)
    print("ABSROWS %s %s DONE %s, %d bytes" % (day, c, time.strftime("%H:%M:%SZ", time.gmtime()), os.path.getsize(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
