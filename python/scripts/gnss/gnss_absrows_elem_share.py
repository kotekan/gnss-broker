#!/usr/bin/env python3
"""gnss_absrows_elem_share.py CHAIN DAY OUTDIR (a step of gnss_absrows_day.py; was elem_share.py, 12-16, dtv; rows from
$ABSROWS_CHORD_DIR/elem_<chain>_<day>.jsonl, at most $RATE_MBPS MB/s, 0 = unpaced): the pol-0 power share per instance from the broker's element archive
(fixtures/obs/elem_<chain>_<day>.jsonl, every instance ~ every 20 s, per PRN: u = 128 per-element gains, first 64 = pol 0).
share = sum|u[:64]|^2 / sum|u|^2 on probe-false rows (thinking: corr 0.95 with the pol-gauge log's weight share; elem < 0.25 ~ log
< 0.2). Writes OUTDIR/share_<chain>_<day>.npz: t, prn, inst (index into insts), share, insts."""
import json
import os
import sys

import numpy as np

chain, day, out = sys.argv[1:4]
T, P, I, S = [], [], [], []
insts = {}
import time

RATE = float(os.environ.get("RATE_MBPS", "0") or 0) * 1e6
nread, tread = 0, time.time()
with open("%s/elem_%s_%s.jsonl" % (os.environ["ABSROWS_CHORD_DIR"], chain, day)) as fh:
    for line in fh:
        nread += len(line)
        if RATE and nread % 65536 < len(line):
            time.sleep(max(0.0, nread / RATE - (time.time() - tread)))
        if '"probe":true' in line[:200]:
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("probe") or not r.get("u"):
            continue
        u = np.asarray(r["u"], float)
        p2 = (u ** 2).sum(axis=1)
        tot = p2.sum()
        if not tot > 0:
            continue
        T.append(r["t"]); P.append(r["prn"]); I.append(insts.setdefault(r["inst"], len(insts))); S.append(p2[:64].sum() / tot)
os.makedirs(out, exist_ok=True)
np.savez("%s/share_%s_%s.npz" % (out, chain, day), t=np.array(T), prn=np.array(P, int), inst=np.array(I, int), share=np.array(S),
         insts=np.array(sorted(insts, key=insts.get)))
print(chain, day, len(T), "rows", len(insts), "instances", "share median %.2f" % np.median(S))
