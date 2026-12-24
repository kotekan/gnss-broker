#!/usr/bin/env python3
"""One day of the CHORD array against the standalone receiver, GuoWang 1202 MHz: the day product "abs".

    gnss_abs_day.py --day YYYYMMDD --out DAYFILE.h5 [--pieces DIR] [--prior MAP.npz]

The record of the day, not a map: per sample the array sum's phase against the standalone in the prior map's frame
(dish 0) and sign, the matched differences nothing was taken out of, the clock between the two receivers per second,
and the cells of what the solve finds the prior to have wrong. One day alone does not give a repeatable map (12-23
against 12-24: the cells do not agree); a map needs days solved together (gnss_abs_gw.py --rows=...).

Steps, each a program beside this one, run in turn with the work files in DAYFILE.work:
  1. gnss_abs_phase_grid.py   the day's phase pieces (PIECES/phase_gw_1202_<DAY>T??.h5) on the 1-s grid
  2. gnss_abs_chord_model.py  CHORD's series against each satellite's own broadcast orbit and clock
  3. gnss_abs_sa_grid.py      the standalone's carrier rows of the day (NFS home, 10 MB/s) on the same grid
  4. gnss_abs_sa_model.py     the same model for the standalone
  5. gnss_abs_gw.py           the difference: clock per second, the series, the cells
  6. gnss_abs_h5.py           the h5 day file (attrs version, day, source_commit, prior_file, prior_sha256)

Exit 75 = not ready yet: no phase pieces; the standalone's rows of the day missing, written in the last 2 min, or last
written more than 60 s before the day's end (from 6 h after the day's end what there is is taken; ABS_PARTIAL=1 takes
it at once, for a part of a day). Exit 2 = the day cannot be made: more than one F-engine start in its pieces.
Environment: GNSS_STANDALONE_RUN (the standalone's run directory), GW_NAV_DIR (guowang1202_nav; default this tree's
guowang/), GW_FEED_DIR (gw_pass_fit of the standalone; not in this tree), KEEP=1 keeps the work files.
The runner gives the cpus (reduce_run.sh); nothing is pinned here."""
import argparse
import calendar
import glob
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PRIOR = os.path.normpath(os.path.join(HERE, "..", "..", "..", "config", "abs", "gold_cplx_sky_e5_20261222.npz"))
LEAVE = os.path.join(os.path.dirname(PRIOR), "leave_out.json")
NOT_READY, CANNOT = 75, 2


def standalone_ready(path, day, now=None):
    """-> None when the standalone's rows of the day are complete, else why not."""
    now = time.time() if now is None else now
    end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return "no standalone rows for %s" % day
    if os.environ.get("ABS_PARTIAL") == "1":
        return None
    mt = os.path.getmtime(path)
    if now - mt < 120:
        return "standalone rows of %s still being written" % day
    if mt < end - 60 and now < end + 21600:
        return "standalone rows of %s end before the day does" % day
    return None


def starts_and_span(pieces):
    """-> (the F-engine starts in the pieces, first and last unix second of their series)"""
    import h5py
    import numpy as np
    f, t = [], []
    for p in pieces:
        with h5py.File(p, "r") as h:
            if "gw_1202" in h and "series" in h["gw_1202"] and len(h["gw_1202/series/t"]):
                f.append(np.unique(h["gw_1202/series/fe_utc0"][:]))
                t += [h["gw_1202/series/t"][:].min(), h["gw_1202/series/t"][:].max()]
    f = np.unique(np.concatenate(f)) if f else np.array([], int)
    return [int(v) for v in f], (int(min(t)) - 2 if t else 0), (int(max(t)) + 2 if t else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pieces", default=None, help="directory of the day's phase pieces (default /var/tmp/gnss-reduce/DAY)")
    ap.add_argument("--prior", default=PRIOR)
    a = ap.parse_args(argv)
    run_dir = os.environ.get("GNSS_STANDALONE_RUN", "/home/kvand/gnss/standalone/run")
    why = standalone_ready(os.path.join(run_dir, "obs", "gw_1202_%s.jsonl" % a.day), a.day)
    if why:
        # a day the standalone has no rows for 6 h after its end will not get them: given up, so
        # that the runner does not keep the day's pieces for ever
        late = time.time() > calendar.timegm(time.strptime(a.day, "%Y%m%d")) + 86400 + 21600
        if late and why.startswith("no standalone rows"):
            print("CANNOT: " + why)
            return CANNOT
        print("NOT READY: " + why)
        return NOT_READY
    pieces = sorted(glob.glob(os.path.join(a.pieces or "/var/tmp/gnss-reduce/" + a.day, "phase_gw_1202_%sT??.h5" % a.day)))
    if not pieces:
        print("NOT READY: no phase pieces for %s" % a.day)
        return NOT_READY
    f0, u0, u1 = starts_and_span(pieces)
    if not f0:
        print("NOT READY: no series in the %d phase pieces of %s" % (len(pieces), a.day))
        return NOT_READY
    if len(f0) > 1:
        print("CANNOT: %d F-engine starts in the pieces of %s (one wanted): %s" % (len(f0), a.day, f0))
        return CANNOT
    w = a.out + ".work"
    os.makedirs(w, exist_ok=True)
    print("ABS %s start %s, %d pieces" % (a.day, time.strftime("%H:%M:%SZ", time.gmtime()), len(pieces)), flush=True)
    env = dict(os.environ, STEP_S="1", RATE_MBPS="10", UNIX1=str(u1), F0=str(f0[0]), GWOUT=w + "/gwgrid1s.npz")
    py = [sys.executable, "-B", "-u", "-W", "ignore"]
    steps = (["gnss_abs_phase_grid.py", w + "/g_gws.npz"] + pieces,
             ["gnss_abs_chord_model.py", a.day, w + "/g_gws.npz", w + "/gws.npz"],
             ["gnss_abs_sa_grid.py", "gw_1202", a.day, w + "/g_gw.npz", str(u0)],
             ["gnss_abs_sa_model.py", a.day, w + "/g_gw.npz"],
             ["gnss_abs_gw.py", w + "/gws.npz", w + "/gwgrid1s.npz", "--gold=" + a.prior, "--cell=0", "--leave=" + LEAVE, w + "/out.npz"],
             ["gnss_abs_h5.py", w + "/out.npz", a.out, a.day, a.prior])
    for s in steps:
        t0 = time.time()
        r = subprocess.run(py + [os.path.join(HERE, s[0])] + s[1:], cwd=w, env=env, capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if l.strip()][-3:]
        print("   %s: %.0f s%s" % (s[0], time.time() - t0, "".join("\n      " + l[:300] for l in tail)), flush=True)
        if r.returncode:
            print("ABS FAILED in %s (exit %d): %s" % (s[0], r.returncode, r.stderr[-1500:]))
            if not os.environ.get("KEEP") == "1":
                shutil.rmtree(w, ignore_errors=True)
            return 1
    if not os.environ.get("KEEP") == "1":
        shutil.rmtree(w, ignore_errors=True)
    print("ABS %s DONE %s, %d bytes" % (a.day, time.strftime("%H:%M:%SZ", time.gmtime()), os.path.getsize(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
