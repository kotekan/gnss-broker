#!/usr/bin/env python3
"""Carrier phase per row, one chain and day, from CHORD's obs (fixtures/obs) or the standalone's
(standalone/run/obs), into an npz for sd_solve.py.

    gnss_absrows_extract.py chord|site CHAIN YYYYMMDD OUTDIR      (a step of gnss_absrows_day.py; was sd_extract.py)

Rows from $ABSROWS_CHORD_DIR/<chain>_<day>.jsonl or $ABSROWS_SITE_DIR/<chain>_<day>.jsonl, at most $RATE_MBPS MB/s
(0 or unset: as fast as the disk gives them, for the local mirror).

chord: hop = fadr_hop (F-engine, 5.12 us), cyc = fadr_dop_cycles, arc = (fadr_arc, fadr_hop0); rows with
       carr_resid_src fadr, one per (prn, hop).
site:  hop = rec_hop (1.92 MHz), cyc = adr_cycles (the receiver's own PLL phase; it carries the IF ramp),
       arc = adr_arc; one per (prn, hop).
chord also: gD = (fadr_abs0 + fadr_cycles - fadr_abs) mod fadr_abs_mod (the fleet gauge change in the arc; NaN without abs), gmod.
Both: cn0 = the first of cn0_kcoh_dbhz, cn0_coh_dbhz, cn0_prompt_dbhz, cn0_inc_dbhz present; flags bit 0
fleet_present, 1 prompt_lock, 2 time_base_suspect, 3 noise_probe; el, az, t (row stamp), and the fleet-ADR
health fields (n_inst, n_silent).
12-22: also cn0p = cn0_prompt_dbhz alone (on a data-only code cn0_kcoh reads 10-15 dB low and says nothing about
a fade) and lock = adr_loop_lock (the standalone's sign-wiping loop: ~1 tracked, ~0.2 on noise; NaN where the row
does not carry it). The site keeps one adr_arc through a fade on those codes, so sd_solve.py gates on these two.
"""
import json
import os
import sys

import numpy as np

who, chain, day, outdir = sys.argv[1:5]
import time

path = "%s/%s_%s.jsonl" % (os.environ["ABSROWS_CHORD_DIR" if who == "chord" else "ABSROWS_SITE_DIR"], chain, day)
RATE = float(os.environ.get("RATE_MBPS", "0") or 0) * 1e6
cols = {k: [] for k in ("hop", "prn", "cyc", "arc", "hop0", "cn0", "el", "az", "flags", "t", "ninst", "nsil", "fhz", "gD", "gmod", "cn0p", "lock", "farc")}
seen = set()
nread, tread = 0, time.time()
with open(path) as fh:
    for line in fh:
        nread += len(line)
        if RATE and nread % 65536 < len(line):
            time.sleep(max(0.0, nread / RATE - (time.time() - tread)))
        try:
            r = json.loads(line)
        except Exception:
            continue
        p = r.get("prn")
        if who == "chord":
            if r.get("carr_resid_src") != "fadr":
                continue
            h, c, arc, h0 = r.get("fadr_hop"), r.get("fadr_dop_cycles"), r.get("fadr_arc") or 0, r.get("fadr_hop0") or 0
        else:
            h, c, arc, h0 = r.get("rec_hop"), r.get("adr_cycles"), r.get("adr_arc") or 0, 0
        if h is None or c is None or p is None or (p, h) in seen:
            continue
        seen.add((p, h))
        cn0 = next((r[k] for k in ("cn0_kcoh_dbhz", "cn0_coh_dbhz", "cn0_prompt_dbhz", "cn0_inc_dbhz") if r.get(k) is not None), np.nan)
        # 12-16: the fleet's own inter-pol gauge change within the arc, D = (abs0 + fadr_cycles - abs) mod abs_mod (abs_fold.py)
        gD = gm = None
        if who == "chord" and r.get("fadr_abs") is not None and r.get("fadr_abs0") is not None and r.get("fadr_cycles") is not None:
            gm = r.get("fadr_abs_mod") or 1.0
            gD = (r["fadr_abs0"][0] + r["fadr_cycles"] - r["fadr_abs"][0]) % gm
        fl = (int(bool(r.get("fleet_present"))) | (int(bool(r.get("prompt_lock"))) << 1)
              | (int(bool(r.get("time_base_suspect"))) << 2) | (int(bool(r.get("noise_probe"))) << 3))
        for k, v in (("hop", h), ("prn", p), ("cyc", c), ("arc", arc), ("hop0", h0), ("cn0", cn0), ("el", r.get("el")),
                     ("az", r.get("az")), ("flags", fl), ("t", r.get("t")), ("ninst", r.get("fadr_n_inst") or 0),
                     ("nsil", r.get("fadr_n_silent") or 0), ("fhz", r.get("carrier_hz")), ("gD", gD), ("gmod", gm),
                     ("cn0p", r.get("cn0_prompt_dbhz")), ("lock", r.get("adr_loop_lock")),
                     # the site broker's own arc counter: it starts from 1 again on every satellite at once when that
                     # broker restarts (gnss_absrows_day.py finds the restarts from it)
                     ("farc", (r.get("fadr_arc") or 0) if who == "site" else 0)):
            cols[k].append(np.nan if v is None else v)
out = {k: np.array(v, dtype=(np.int64 if k in ("hop", "hop0", "arc", "flags", "prn", "farc") else np.float64)) for k, v in cols.items()}
os.makedirs(outdir, exist_ok=True)
f = os.path.join(outdir, "%s_%s_%s.npz" % (who, chain, day))
np.savez(f, **out)
print(who, chain, day, len(out["hop"]), "rows", len(set(cols["prn"])), "prns ->", f)
