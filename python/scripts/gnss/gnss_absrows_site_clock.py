#!/usr/bin/env python3
"""gnss_absrows_site_clock.py DAY OUT.npz   (a step of gnss_absrows_day.py)

The standalone receiver's clock of the day, once for every chain: gw_pass_fit.rx_clock from its GPS L5 and L2C code
residuals (30-s bins), cut into segments at its re-anchors (gw_pass_fit.clock_segments). Rows from
$ABSROWS_SITE_DIR/gps_l5_<day>.jsonl and gps_l2c_<day>.jsonl, at most $RATE_MBPS MB/s (0 = unpaced). gw_pass_fit is the
standalone's own ($GW_FEED_DIR), not in this tree. Writes t (unix s of each bin's middle), ns, nseg, and breaks = the
intervals in which the standalone's phase broke on every satellite (gnss_absrows_day.site_breaks, from the L5 rows' fadr_arc)."""
import calendar
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("GW_FEED_DIR", "/home/kvand/gnss/standalone-wt/scripts/gnss/site/standalone/gw/feed"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "guowang"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guowang1202_nav  # noqa: E402,F401  FIRST: gw_pass_fit would load the standalone checkout's copy
import gw_pass_fit as gpf  # noqa: E402

import re

import gnss_absrows_day as ad  # noqa: E402

day, out = sys.argv[1:3]
TAP = {"t": [], "prn": [], "farc": []}   # the GPS L5 rows' arc counter, read as gw_pass_fit reads the file (no second read)
RE_T, RE_P, RE_A = re.compile(r'"t":([0-9.]+)'), re.compile(r'"prn":(\d+)'), re.compile(r'"fadr_arc":(\d+)')
RATE = float(os.environ.get("RATE_MBPS", "0") or 0) * 1e6
d0 = calendar.timegm(time.strptime(day, "%Y%m%d"))


class Paced:
    """open(path) for reading lines, at most RATE bytes a second (0: no limit)"""
    def __init__(self, path, *a, **k):
        self.f, self.n, self.t0, self.tap = open(path, *a, **k), 0, time.time(), os.path.basename(path).startswith("gps_l5_")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def __iter__(self):
        for l in self.f:
            self.n += len(l)
            if RATE and self.n % 65536 < len(l):
                time.sleep(max(0.0, self.n / RATE - (time.time() - self.t0)))
            if self.tap:
                m = RE_A.search(l)
                if m:
                    TAP["t"].append(float(RE_T.search(l).group(1))); TAP["prn"].append(int(RE_P.search(l).group(1))); TAP["farc"].append(int(m.group(1)))
            yield l


gpf.OBS, gpf.open = os.environ["ABSROWS_SITE_DIR"], Paced
clk, _, _ = gpf.rx_clock(day, d0 - 300, d0 + 86400 + 300)
del gpf.open
segs = gpf.clock_segments({b: v for b, (v, n) in clk.items()} if clk and isinstance(next(iter(clk.values())), tuple) else clk)
if not segs:
    sys.exit("no receiver clock for %s" % day)
t = np.concatenate([(b + 0.5) * gpf.CLK_BIN_S for b, v in segs])
ns = np.concatenate([v for b, v in segs])
brk = ad.site_breaks(np.array(TAP["prn"]), np.array(TAP["t"]), np.array(TAP["farc"]))
np.savez(out, t=t, ns=ns, nseg=len(segs), breaks=np.array(brk, float).reshape(-1, 2))
print("site clock %s: %d bins in %d segment(s), %.3f .. %.3f us; phase breaks on every satellite: %d (%s)" % (
    day, len(t), len(segs), ns.min() / 1e3, ns.max() / 1e3, len(brk),
    " ".join("%s+%.0fs" % (time.strftime("%H:%M:%S", time.gmtime(b0)), b1 - b0) for b0, b1 in brk)))
