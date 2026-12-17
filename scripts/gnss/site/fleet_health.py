#!/usr/bin/env python3
"""Read-only health watch of the CHORD GNSS fleet, for cron on cx40 (every 5 min):

    */5 * * * * flock -n /var/tmp/gnss-logs/.fleet_health.lock /home/kvand/gnss/venv/bin/python3 \\
        /home/kvand/gnss/gnss-broker/scripts/gnss/site/fleet_health.py

It changes nothing. Each run writes the whole state to --status (JSON) and appends one line to
--log for each check that turns bad ("ALERT") or recovers ("OK"), so the log reads as a list of
incidents. Checks, each the symptom of a failure seen on 12-11:

  pin     per band, the cross-instance coherence R of the nodes' shared element models
          (GET /<assembler>/get_elem_cal, the 09-28 snap_xinst construction). R < --min-r on a band
          with >= 4 warm instances means a model pinned on noise (a node started while the broker's
          clock was wrong); only a node restart re-pins it.
  clock   the broker's gps_l5 receiver clock, from the log tail: a held clock-frequency bias
          beyond --max-bias-hz, a forced re-bootstrap, or detections ignored as stale (the search's
          time base is not the receiver's: restart the aggregator).
  broker_start  the newest broker start's signal-capability filters: a "block lookup FAILED"
          after it leaves that chain's filter off until the next start.
  nodes   each node's kotekan running and its n2project frame counter advancing.
  choco   every cx node started, in normal (choco-managed, since 12-17) or development (nodes in
          --choco-skip excepted), recv1 normal and started. Maintenance pushes nothing.
  recv1   the newest subset acquisition's newest file written within --max-n2-age-s.

--nodes defaults to the fleet (config/gnss_fleet.py hosts).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"))
import gnss_fleet  # noqa: E402


def get(url, timeout=5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def assemblers(node):
    """The node's assembler stages that serve get_elem_cal."""
    eps = json.loads(get("http://%s:12048/endpoints" % node))
    return sorted(
        set(re.findall(r"/(gnss[01][a-z0-9_]*n2assemble)/get_elem_cal", json.dumps(eps)))
    )


def band_of(stage):
    """gnss0_gal_e5a_n2assemble -> gal_e5a; the primary chain's gnss0_n2assemble -> gps_l5."""
    core = stage[6 : -len("n2assemble")].rstrip("_")
    return core or "gps_l5"


def coherence(models):
    """R per polarisation of the shared models {instance: complex element vector}: the mean
    phasor of each instance's phase against the fleet consensus (snap_xinst's construction)."""
    if not models:
        return [float("nan"), float("nan")]
    n = max(set(len(v) for v in models.values()), key=lambda m: sum(len(v) == m for v in models.values()))
    models = {k: v for k, v in models.items() if len(v) == n}
    h = n // 2
    out = []
    for sl in (slice(0, h), slice(h, 2 * h)):
        vs = {k: v[sl] / np.linalg.norm(v[sl]) for k, v in models.items() if np.linalg.norm(v[sl]) > 0}
        if len(vs) < 4:
            out.append(float("nan"))
            continue
        keys = sorted(vs)
        ref = vs[keys[0]].copy()
        for _ in range(3):
            acc = sum(vs[k] * np.exp(-1j * np.angle(np.vdot(ref, vs[k]))) for k in keys)
            ref = acc / np.linalg.norm(acc)
        z = np.mean([np.exp(1j * np.angle(np.vdot(ref, vs[k]))) for k in keys])
        out.append(float(abs(z)))
    return out


def check_pin(nodes, min_r, young):
    """young: nodes whose kotekan started too recently for their models to be judged."""
    models, errors = {}, []
    for n in nodes:
        try:
            for st in assemblers(n):
                d = json.loads(get("http://%s:12048/%s/get_elem_cal" % (n, st)))
                if d.get("shared_warm") and d.get("g_shared"):
                    v = np.array([complex(a, b) for a, b in d["g_shared"]])
                    models.setdefault(band_of(st), {})[(n, st)] = v
        except Exception as e:
            errors.append("%s: %s" % (n, repr(e)[:60]))
    res = {}
    for band, m in sorted(models.items()):
        r = coherence(m)
        settling = sorted({n for n, _ in m} & young)
        bad = not settling and len(m) >= 4 and any(x == x and x < min_r for x in r)
        res[band] = {"R": [round(x, 3) for x in r], "warm": len(m), "bad": bad, "settling": settling}
    return res, errors


def tail(path, nbytes):
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - nbytes))
        return f.read().decode("utf-8", "replace")


def check_clock(log, window_s, max_bias):
    """The gps_l5 clock from the broker log's tail (log times are UTC HH:MM:SS.mmm of today)."""
    txt = tail(log, 30_000_000)
    now = time.gmtime()
    now_s = now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec

    def recent(line):
        m = re.match(r"\[broker \S+ (\d\d):(\d\d):(\d\d)", line)
        if not m:
            return False
        s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        return (now_s - s) % 86400 <= window_s

    lines = [l for l in txt.splitlines() if l.startswith("[broker gps_l5 ") and recent(l)]
    bias = [float(m.group(1)) for l in lines for m in [re.search(r"clock-freq bias (?:held )?([+-]\d+) Hz", l)] if m]
    res = {
        "bias_hz": bias[-1] if bias else None,
        "rerolls": sum("FORCING A RE-BOOTSTRAP" in l for l in lines),
        "stale_ignored": sum("IGNORED" in l and "detection(s)" in l for l in lines),
        "refused": sum("clock solve REFUSED" in l for l in lines),
        "bootstraps": sum("receiver clock BOOTSTRAP" in l for l in lines),
        "chain_died": sum("CHAIN DIED" in l for l in txt.splitlines() if recent(l)),
    }
    res["bad"] = bool(
        (res["bias_hz"] is not None and abs(res["bias_hz"]) > max_bias)
        or res["rerolls"]
        or res["stale_ignored"]
        or res["chain_died"]
    )
    return res


def check_broker_start(log, prev):
    """The newest broker start's signal-capability filters. "block lookup FAILED" after the newest
    "starting N chain(s)" line turns that chain's filter off until the next start (12-17 01:20:53Z:
    gps_l5 and glo_l3oc, "No module named 'skyfield'"). Every start in the log's tail is read, so
    a failed start that a relaunch superseded within minutes still shows in "earlier"; a start
    older than the tail keeps the previous run's verdict."""
    starts = []  # [log time, [chains whose lookup failed]]
    for l in tail(log, 30_000_000).splitlines():
        if " chain(s): " in l and "] starting " in l:
            m = re.match(r"\[broker \S+ (\S+)\]", l)
            starts.append([m.group(1) if m else "?", []])
        elif "block lookup FAILED" in l and starts:
            m = re.search(r"signal-capability (\S+): block lookup FAILED", l)
            starts[-1][1].append(m.group(1) if m else "?")
    if not starts:
        return dict(prev or {"bad": False}, carried=True)
    return {
        "start": starts[-1][0],
        "capability_failed": starts[-1][1],
        "earlier": [x for x in starts[:-1] if x[1]],
        "bad": bool(starts[-1][1]),
    }


def check_nodes(nodes, prev):
    """Each node's state and frame count. A node that does not project (the control, cx19) has no
    n2project counter: its frames are the packet mask's sample count over the samples per frame
    the projecting nodes show."""
    res = {}
    for n in nodes:
        r = {"running": False, "frames": None, "samples": None}
        try:
            r["running"] = bool(json.loads(get("http://%s:12048/status" % n)).get("running"))
            met = get("http://%s:12048/metrics" % n)
            m = re.search(rb"^kotekan_gnss_n2project_frames_total\{[^}]*\} ([0-9.e+]+)", met, re.M)
            r["frames"] = float(m.group(1)) if m else None
            m = re.search(rb"^kotekan_processpacketmask_samples_total\{[^}]*\} ([0-9.e+]+)", met, re.M)
            r["samples"] = float(m.group(1)) if m else None
        except Exception as e:
            r["error"] = repr(e)[:60]
        res[n] = r
    per_frame = [r["samples"] / r["frames"] for r in res.values() if r["frames"] and r["samples"]]
    for n, r in res.items():
        if r["frames"] is None and r["samples"] is not None and per_frame:
            r["frames"] = r["samples"] / float(np.median(per_frame))
        p = (prev.get(n) or {}).get("frames")
        r["advancing"] = None if (r["frames"] is None or p is None) else r["frames"] > p
        r["bad"] = (not r["running"]) or r["advancing"] is False
    return res


def check_choco(skip):
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "choco", "/usr/local/bin/choco nodes"],
                         capture_output=True, text=True, timeout=30).stdout
    rows = {l.split()[0]: l.split() for l in out.splitlines() if l.startswith(("cx/", "recv/"))}
    bad = []
    for k, f in rows.items():
        # Normal since 12-17: choco runs the GNSS configs (nodes.yaml -> gnss/<node>.yaml) and
        # restarts a kotekan that exits; development was the self-run setup before it.
        if k.startswith("cx/") and k[3:] not in skip and (
            f[5] not in ("normal", "development") or f[4] != "yes"
        ):
            bad.append("%s %s %s" % (k, f[1], f[5]))
    r1 = rows.get("recv/recv1")
    if r1 is None or r1[5] != "normal" or r1[4] != "yes":
        bad.append("recv/recv1 %s" % (" ".join(r1[1:6]) if r1 else "missing"))
    return {"bad": bool(bad), "issues": bad}


def check_recv1(root, max_age):
    # Newest by name (acq_YYYYMMDD_HHMMSS), not mtime: old acquisition dirs get touched (12-17:
    # acq_20261101 at 02:01Z), and the newest by mtime was then a stale one, a false ALERT.
    acq = sorted(glob.glob(os.path.join(root, "acq_*")))
    if not acq:
        return {"bad": True, "issue": "no acquisition"}
    files = glob.glob(os.path.join(acq[-1], ".partial", "*")) + glob.glob(os.path.join(acq[-1], "vis_*"))
    age = time.time() - max(os.path.getmtime(f) for f in files) if files else None
    return {"acq": os.path.basename(acq[-1]), "newest_file_age_s": None if age is None else round(age),
            "bad": age is None or age > max_age}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", default=None, help="comma list (default: the fleet)")
    ap.add_argument("--choco-skip", default="", help="cx nodes not ours just now (comma list)")
    ap.add_argument("--min-r", type=float, default=0.95)
    ap.add_argument("--settle-frames", type=float, default=21600.0,
                    help="judge a node's models only after this many frames (~15 min)")
    ap.add_argument("--max-bias-hz", type=float, default=50.0)
    ap.add_argument("--window-s", type=float, default=300.0)
    ap.add_argument("--max-n2-age-s", type=float, default=300.0)
    ap.add_argument("--broker-log", default="/var/tmp/gnss-logs/broker.log")
    ap.add_argument("--n2-root", default="/mnt/cs00/data/kotekan_vis_files/subset")
    ap.add_argument("--status", default="/var/tmp/gnss-logs/fleet_health.json")
    ap.add_argument("--log", default="/var/tmp/gnss-logs/fleet_health.log")
    ap.add_argument("--print", action="store_true", help="also print the state")
    a = ap.parse_args()
    if a.nodes:
        nodes = [n for n in a.nodes.split(",") if n]
    else:
        try:
            nodes = gnss_fleet.hosts()
        except Exception as e:
            sys.exit("fleet_health: no fleet host list from config/gnss_fleet.py (%s: %s); "
                     "pass --nodes" % (type(e).__name__, e))
    try:
        prev = json.load(open(a.status))
    except Exception:
        prev = {}
    st = {"t": time.time()}
    try:
        st["nodes"] = check_nodes(nodes, prev.get("nodes") or {})
    except Exception as e:
        st["nodes"] = {}
    # A model re-forms over minutes after a node (re)start; frames count up from 0 at ~24/s.
    young = {n for n, r in st["nodes"].items() if r.get("frames") is None or r["frames"] < a.settle_frames}
    for name, fn in (
        ("pin", lambda: check_pin(nodes, a.min_r, young)),
        ("clock", lambda: check_clock(a.broker_log, a.window_s, a.max_bias_hz)),
        ("broker_start", lambda: check_broker_start(a.broker_log, prev.get("broker_start"))),
        ("choco", lambda: check_choco(set(a.choco_skip.split(",")))),
        ("recv1", lambda: check_recv1(a.n2_root, a.max_n2_age_s)),
    ):
        try:
            st[name] = fn()
        except Exception as e:
            st[name] = {"bad": None, "error": repr(e)[:120]}
    if isinstance(st.get("pin"), tuple):
        st["pin"], st["pin_errors"] = st["pin"]
    bad_now = {}
    for band, r in (st.get("pin") or {}).items():
        bad_now["pin " + band] = (r.get("bad"), "R %s warm %d" % (r["R"], r["warm"]))
    for n, r in (st.get("nodes") or {}).items():
        bad_now["node " + n] = (r.get("bad"), "running %s advancing %s" % (r.get("running"), r.get("advancing")))
    for k in ("clock", "broker_start", "choco", "recv1"):
        r = st.get(k) or {}
        bad_now[k] = (r.get("bad"), json.dumps({x: y for x, y in r.items() if x != "bad"})[:200])
    was = prev.get("bad") or {}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(a.log, "a") as f:
        for k, (b, why) in sorted(bad_now.items()):
            if b and not was.get(k):
                f.write("%s ALERT %s: %s\n" % (stamp, k, why))
            elif b is False and was.get(k):
                f.write("%s OK %s: %s\n" % (stamp, k, why))
    st["bad"] = {k: bool(b) for k, (b, _) in bad_now.items()}
    tmp = a.status + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, default=str)
    os.replace(tmp, a.status)
    if a.print:
        print(json.dumps({k: v for k, v in st.items() if k != "bad"}, default=str, indent=1)[:4000])
        print("BAD:", sorted(k for k, b in st["bad"].items() if b) or "none")


if __name__ == "__main__":
    main()
