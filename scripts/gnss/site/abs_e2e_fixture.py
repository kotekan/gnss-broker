#!/usr/bin/env python3
"""abs_e2e_fixture.py [DIR]   Cut the inputs of abs_e2e_check.sh: two hours of 2026-12-24 (04-06 UT).

DIR (default /var/tmp/gnss-abs-e2e, on cx40's own disk, outside the reduction's cleanup) gets
  pieces/phase_gw_1202_20261224T04.h5, T05.h5     the runner's phase pieces (copied; they are deleted from
                                                  /var/tmp/gnss-reduce once the day is done, so run this while they exist)
  run/obs/{gw_1202,gps_l5,gps_l2c}_20261224.jsonl the standalone's rows of 03:55-06:05 UT
  run/gw/decoded.jsonl                            its decoded GuoWang pages of 03:30-06:20 UT
  chord/{gps_l5,elem_gps_l5}_20261224.jsonl       CHORD's GPS L5 tracker and element rows of 03:55-06:05 UT (absrows_e2e_check.sh)
Reads off the NFS home are paced at 10 MB/s. About 1 GB. The check's reference numbers (config/abs/e2e_ref_20261224.json)
belong to these files: a new cut of another window needs a new reference (abs_e2e_check.sh --store)."""
import calendar
import json
import os
import shutil
import sys
import time

DAY = "20261224"
RUN = os.environ.get("GNSS_STANDALONE_RUN", "/home/kvand/gnss/standalone/run")
PIECES = os.environ.get("ABS_PIECES", "/var/tmp/gnss-reduce/" + DAY)
CHORD = os.environ.get("GNSS_OBS_DIR", "/home/kvand/gnss/fixtures/obs")
RATE = 10e6
D0 = calendar.timegm(time.strptime(DAY, "%Y%m%d"))


def cut(src, dst, t0, t1, t_of):
    """lines of src (in time order) with t0 <= t_of(line) < t1 -> dst"""
    n = m = 0
    start = time.time()
    with open(src, "rb") as f, open(dst, "wb") as o:
        lo, hi = 0, os.path.getsize(src)
        while hi - lo > 1 << 20:
            mid = (lo + hi) // 2
            f.seek(mid)
            f.readline()
            line = f.readline()
            if not line or t_of(line) >= t0:
                hi = mid
            else:
                lo = mid
        f.seek(lo)
        f.readline()
        for line in f:
            n += len(line)
            if n % 65536 < len(line):
                time.sleep(max(0.0, n / RATE - (time.time() - start)))
            try:
                t = t_of(line)
            except Exception:
                continue
            if t >= t1:
                break
            if t >= t0:
                o.write(line)
                m += len(line)
    print("%s: %.1f MB" % (dst, m / 1e6), flush=True)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/gnss-abs-e2e"
    for sub in ("pieces", "run/obs", "run/gw"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    for hh in ("04", "05"):
        name = "phase_gw_1202_%sT%s.h5" % (DAY, hh)
        if not os.path.exists(os.path.join(d, "pieces", name)):   # kept from an earlier cut: the reduction deletes its own
            shutil.copy2(os.path.join(PIECES, name), os.path.join(d, "pieces", name))
    row_t = lambda line: float(line[5:line.index(b",", 5)])
    for chain in ("gw_1202", "gps_l5", "gps_l2c"):
        name = "obs/%s_%s.jsonl" % (chain, DAY)
        cut(os.path.join(RUN, name), os.path.join(d, "run", name), D0 + 3 * 3600 + 3300, D0 + 6 * 3600 + 300, row_t)
    # CHORD's rows of one tracked chain, for absrows_e2e_check.sh (the all-chains product, gnss_absrows_day.py)
    os.makedirs(os.path.join(d, "chord"), exist_ok=True)
    for name in ("gps_l5_%s.jsonl" % DAY, "elem_gps_l5_%s.jsonl" % DAY):
        cut(os.path.join(CHORD, name), os.path.join(d, "chord", name), D0 + 3 * 3600 + 3300, D0 + 6 * 3600 + 300, row_t)
    page_t = lambda line: json.loads(line)["t_unix"]
    cut(os.path.join(RUN, "gw/decoded.jsonl"), os.path.join(d, "run/gw/decoded.jsonl"), D0 + 3 * 3600 + 1800, D0 + 6 * 3600 + 1200, page_t)


if __name__ == "__main__":
    main()
