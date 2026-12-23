#!/usr/bin/env python3
"""The yield of one hour of the 10-ms record stream, as JSON: what came from each half, and what
kind of rows each chain got.

    gnss_rec_yield.py --hour 2026-12-23T16 --out FILE.json REC_FILE [REC_FILE ...]
    gnss_rec_yield.py --add --out DAY.json HOUR.json [HOUR.json ...]

rec_reduce.py runs it for every hour, and with --add for every day: the day's file is the list of
its hours (docs/CHORD_REC_STREAM.md). The files are the ones that can hold rows of the hour; only
rows that start inside it count.

  halves  per node and half: the windows that came of those the hour has, the records of those
          expected, each stretch without a window (a silent half) as [start, seconds], the windows
          with a doubtful time, the node's own frame counters over the hour, and how many
          different start times the half had
  chains  per chain and kind of row (gnss_rec_read.flag_text): rows, satellites, records with and
          without their data symbols removed, the rows by the source of their direction
          (gnss_rec_dirs: 1 broadcast, 2 unhealthy, 3 predicted, 4 elements) and the age of the
          direction table at the row, median and largest
  lost_samples  per node and half, the voltage samples lost in the hour (the nodes'
          kotekan_processpacketmask_lost_samples_total, from --prometheus): the rows cannot show
          them. null with `lost_samples_why` when the server does not answer.
"""
import argparse
import calendar
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np

import gnss_rec_read as rr

PROMETHEUS = "http://grafana.site.chord-observatory.ca:9090"
# The nodes' count of voltage samples that did not arrive, per half (stage /process_packet_mask_<half>).
LOST = "kotekan_processpacketmask_lost_samples_total"
GAP_WINDOWS = 1.5  # two window starts further apart than this are a gap


def halves(files, t0, t1):
    out = []
    by_half = {}
    for (node, half, _start, utc0), r in rr.half_rows(files).items():
        by_half.setdefault((node, half), []).append((utc0, r))
    s = files[0].sources[0]
    fs = float(s["sample_rate"])
    window_s = rr.WINDOW * rr.record_samples(s) / fs
    for (node, half), parts in sorted(by_half.items()):
        t, rows = [], []
        for utc0, r in parts:
            u = utc0 + r["start"] / fs
            ok = (u >= t0) & (u < t1)
            t.append(u[ok])
            rows.append(r[ok])
        t, rows = np.concatenate(t), np.concatenate(rows)
        order = np.argsort(t, kind="stable")
        t, rows = t[order], rows[order]
        edges = np.concatenate([[t0 - window_s], t, [t1]])
        gaps = [
            [round(float(a + window_s), 1), round(float(b - a - window_s), 1)]
            for a, b in zip(edges[:-1], edges[1:])
            if b - a > GAP_WINDOWS * window_s
        ]
        out.append(
            {
                "node": node,
                "half": half,
                "windows": len(t),
                "windows_expected": int(round((t1 - t0) / window_s)),
                "received": int(rows["n_received"].sum()),
                "expected": int(rows["n_expected"].sum()),
                "gaps": gaps,
                "doubtful": int((rows["flags"] & rr.DOUBTFUL != 0).sum()),
                "counters": {
                    c[2:]: int(rows[c][-1] - rows[c][0]) if len(rows) else 0
                    for c in rr.COUNTERS
                },
                "start_times": len(parts),
            }
        )
    return out


def chains(files, t0, t1):
    kinds = {}
    for f in files:
        for src, _parts, rows in f.blocks:
            s = f.sources[src]
            t = float(s["utc0"]) + rows["start"] / float(s["sample_rate"])
            ok = (t >= t0) & (t < t1)
            if not ok.any():
                continue
            flags, t = rows["flags"][ok], t[ok]
            cols = {
                n: rows[n][ok]
                for n in (
                    "prn",
                    "catnum",
                    "n_wiped",
                    "n_unwiped",
                    "dir_src",
                    "table_id",
                )
            }
            for fl in np.unique(flags):
                m = flags == fl
                k = kinds.setdefault(
                    (s["chain"].decode(), int(fl)),
                    {
                        "rows": 0,
                        "sats": set(),
                        "wiped": 0,
                        "unwiped": 0,
                        "src": {},
                        "age": [],
                    },
                )
                k["rows"] += int(m.sum())
                k["sats"] |= set(
                    zip(cols["prn"][m].tolist(), cols["catnum"][m].tolist())
                )
                k["wiped"] += int(cols["n_wiped"][m].sum())
                k["unwiped"] += int(cols["n_unwiped"][m].sum())
                for v, n in zip(*np.unique(cols["dir_src"][m], return_counts=True)):
                    k["src"][int(v)] = k["src"].get(int(v), 0) + int(n)
                table = cols["table_id"][m]
                k["age"].append((t[m] - table / 1e3)[table > 0])
    out = []
    for (chain, fl), k in sorted(kinds.items()):
        age = np.concatenate(k["age"])
        out.append(
            {
                "chain": chain,
                "kind": rr.flag_text(fl),
                "flags": fl,
                "rows": k["rows"],
                "satellites": len(k["sats"]),
                "wiped": k["wiped"],
                "unwiped": k["unwiped"],
                "dir_src": {str(v): n for v, n in sorted(k["src"].items())},
                "table_age_s": (
                    [round(float(np.median(age)), 1), round(float(age.max()), 1)]
                    if len(age)
                    else None
                ),
            }
        )
    return out


def lost_samples(url, t0, t1):
    """{"node/half": samples lost in t0..t1}, from the nodes' counters in Prometheus."""
    q = "increase(%s[%ds])" % (LOST, t1 - t0)
    u = "%s/api/v1/query?query=%s&time=%d" % (url, urllib.parse.quote(q), t1)
    with urllib.request.urlopen(u, timeout=20) as r:
        res = json.load(r)["data"]["result"]
    out = {}
    for x in res:
        m = x["metric"]
        key = "%s/%s" % (
            m["instance"].split(".")[0],
            m["stage_name"].rsplit("_", 1)[-1],
        )
        out[key] = int(round(float(x["value"][1])))
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hour", help="the UTC hour, as 2026-12-23T16")
    ap.add_argument(
        "--add", action="store_true", help="the files are hours: make their day"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--prometheus", default=PROMETHEUS, help="'' for none")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.add:
        hours = []
        for p in a.files:
            with open(p) as fh:
                hours.append(json.load(fh))
        with open(a.out, "w") as fh:
            json.dump({"hours": sorted(hours, key=lambda h: h["hour"])}, fh, indent=1)
        return
    t0 = calendar.timegm(time.strptime(a.hour, "%Y-%m-%dT%H"))
    t1 = t0 + 3600
    files = rr.read(a.files)
    out = {
        "hour": a.hour,
        "files": [[os.path.basename(f.path), f.problem] for f in files],
        "halves": halves(files, t0, t1) if files else [],
        "chains": chains(files, t0, t1),
        "lost_samples": None,
    }
    if a.prometheus:
        try:
            out["lost_samples"] = lost_samples(a.prometheus, t0, t1)
        except (OSError, ValueError, KeyError) as e:
            out["lost_samples_why"] = repr(e)[:200]
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
