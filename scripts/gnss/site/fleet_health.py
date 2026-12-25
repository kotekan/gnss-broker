#!/usr/bin/env python3
"""Read-only health watch of the CHORD GNSS fleet, for cron on cx40 (every 5 min):

    */5 * * * * flock -n /var/tmp/gnss-logs/.fleet_health.lock /home/kvand/gnss/venv/bin/python3 \\
        /home/kvand/gnss/gnss-broker/scripts/gnss/site/fleet_health.py

It changes nothing on the fleet. Each run writes the whole state to --status (JSON) and appends
one line to --log for each check that turns bad ("ALERT"), recovers ("OK") or has been bad for
--persist-s ("PERSISTENT"), so the log reads as a list of incidents; while any check is
persistently bad, --persist-flag lists them (the file sessions read at pickup). Checks, each the symptom of a failure seen on 12-11:

  pin     per band, the cross-instance coherence R of the nodes' shared element models
          (GET /<assembler>/get_elem_cal, the 09-28 snap_xinst construction). R < --min-r on a band
          with >= 4 warm instances means a model pinned on noise (a node started while the broker's
          clock was wrong); a fleet reference POST (elem_shared_ref.py) or a node restart re-pins
          it. A band with no fleet reference has its Y half judged on shape (--min-sim), not R:
          its Y phase is free (check_pin).
  clock   the broker's gps_l5 receiver clock, from the log tail: a held clock-frequency bias
          beyond --max-bias-hz, a forced re-bootstrap, or detections ignored as stale (the search's
          time base is not the receiver's: restart the aggregator).
  broker_start  the newest broker start's signal-capability filters: a "block lookup FAILED"
          after it leaves that chain's filter off until the next start.
  nodes   each node's kotekan running and its n2project frame counter advancing.
  choco   every cx node started, in normal (choco-managed, since 12-17) or development (nodes in
          --choco-skip excepted), recv1 normal and started. Maintenance pushes nothing.
  recv1   the newest subset acquisition's newest file written within --max-n2-age-s.
  inst_phase  the instrumental phase table the lane relay sends (its status file, --relay-status):
          none --max-no-table-s after an F-engine start, or one no pass of the watch
          (elem_shared_ref.py) has found good for --max-table-age-s, or one the watch's models do
          not follow. Without a table the relay sends no protected and no modelled source (from
          12-19 it had none for 3.4 days, unseen).

  cube    the beam cube's raw files on this host's disk (cube_spool.py; nothing before its raw/
          holds a file): the oldest one not folded and set aside, the guard's last run and what it
          had to do, the free disk, whether the archiver writes, and whether the last fold's phase
          stage ran without errors: what it drops can be made again only while the raw files last,
          about 11 h. With --cube-spill-spool (a spool that takes the tmpfs's spill), also that
          spool's guard and free disk. Reads nothing on cs00.
  rec     the 10-ms record stream's receiver and direction table on this host (check_rec; nothing
          while their units are not enabled and no node sends): the table's age, whether the
          receiver answers and makes complex sums, for every GPU that sends that its frames arrive
          and reach a file, and that every GPU that has sent goes on (--rec-off: nodes switched
          off on purpose) and packs its frames. Also rec_archive.py (check_archive) and
          rec_reduce.py (check_reduce): a recent run, nothing waiting long, no piece given up.

--nodes defaults to the fleet (config/gnss_fleet.py hosts).
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "config"))
import gnss_fleet  # noqa: E402
import cube_spool  # noqa: E402  (beside this script)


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


def coherence(models, with_sim=False):
    """R per polarisation of the shared models {instance: complex element vector}: the mean
    phasor of each instance's phase against the fleet consensus (snap_xinst's construction).
    with_sim also returns, per polarisation, the median shape similarity |<consensus, v>| of the
    instances (1 = every model has the consensus's shape, whatever its global phase)."""
    if not models:
        nan2 = [float("nan"), float("nan")]
        return (nan2, nan2) if with_sim else nan2
    n = max(set(len(v) for v in models.values()), key=lambda m: sum(len(v) == m for v in models.values()))
    models = {k: v for k, v in models.items() if len(v) == n}
    h = n // 2
    out, sims = [], []
    for sl in (slice(0, h), slice(h, 2 * h)):
        vs = {k: v[sl] / np.linalg.norm(v[sl]) for k, v in models.items() if np.linalg.norm(v[sl]) > 0}
        if len(vs) < 4:
            out.append(float("nan"))
            sims.append(float("nan"))
            continue
        keys = sorted(vs)
        ref = vs[keys[0]].copy()
        for _ in range(3):
            acc = sum(vs[k] * np.exp(-1j * np.angle(np.vdot(ref, vs[k]))) for k in keys)
            ref = acc / np.linalg.norm(acc)
        z = np.mean([np.exp(1j * np.angle(np.vdot(ref, vs[k]))) for k in keys])
        out.append(float(abs(z)))
        sims.append(float(np.median([abs(np.vdot(ref, vs[k])) for k in keys])))
    return (out, sims) if with_sim else out


def check_pin(nodes, min_r, young, min_sim=0.9):
    """young: nodes whose kotekan started too recently for their models to be judged.

    A band none of whose instances holds a fleet reference (fleet_ref mode off: the bands
    elem_ref_cron.sh holds, glo_l2of since 11-12) is judged on X's phase and on Y's SHAPE only:
    every per-PRN cal is anchored on element 0 (an X input), so the Y half's global phase is
    each instance's own pin, the mean X-Y polarisation phase of the satellites it held when its
    model matured. On an FDMA band each GPU holds different satellites, so those phases differ,
    and each PRN's pol_w absorbs the difference exactly (12-20: 127 instance pairs on glo_l2of,
    the pol_w phase difference = minus the Y-offset difference, 7 deg rms); the lanes are
    measured element vectors, not the shared model. A Y half without a reference whose shape
    the instances share (median similarity >= --min-sim) is healthy whatever its R."""
    models, errors, has_ref = {}, [], {}
    for n in nodes:
        try:
            for st in assemblers(n):
                d = json.loads(get("http://%s:12048/%s/get_elem_cal" % (n, st)))
                if d.get("shared_warm") and d.get("g_shared"):
                    v = np.array([complex(a, b) for a, b in d["g_shared"]])
                    band = band_of(st)
                    models.setdefault(band, {})[(n, st)] = v
                    mode = (d.get("fleet_ref") or {}).get("mode", "off")
                    has_ref[band] = has_ref.get(band, False) or (mode not in (None, "off"))
        except Exception as e:
            errors.append("%s: %s" % (n, repr(e)[:60]))
    res = {}
    for band, m in sorted(models.items()):
        r, sim = coherence(m, with_sim=True)
        settling = sorted({n for n, _ in m} & young)
        ref = has_ref.get(band, False)
        # Per pol: judged on phase (R), except an unreferenced band's Y, judged on shape.
        low = [
            (x == x and x < min_r) if (ref or pol == 0) else (s == s and s < min_sim)
            for pol, (x, s) in enumerate(zip(r, sim))
        ]
        bad = not settling and len(m) >= 4 and any(low)
        res[band] = {
            "R": [round(x, 3) for x in r],
            "sim": [round(x, 3) for x in sim],
            "ref": ref,
            "warm": len(m),
            "bad": bad,
            "settling": settling,
        }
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
            r["rec_stream"] = {
                h.decode() + "/" + what.decode(): float(v) for h, what, v in re.findall(
                    rb'^kotekan_gnss_rec_stream_frames_total\{stage_name="/gnss(\d)_rec_stream",'
                    rb'result="(\w+)"\} ([0-9.e+]+)', met, re.M)
            }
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


def last_phase_stage(loop_log):
    """The last line in which a fold says how its phase stage went, or None. A pass that had windows
    and not one direction says so on a second line (NO DIRECTIONS), which is then the last."""
    try:
        with open(loop_log, "rb") as f:
            f.seek(max(0, os.path.getsize(loop_log) - 1000000))
            text = f.read().decode(errors="replace")
    except OSError:
        return None
    said = re.findall(r"^phase stage(?: OFF.*| NO DIRECTIONS.*|: \d+ frames .* errors)$", text, re.M)
    return said[-1] if said else None


def guard_issues(spool, now):
    """(what is wrong in the guard's last run of this spool, its floor of free disk in GB)."""
    guard = cube_spool.read_json(os.path.join(spool, "guard.json"))
    age = now - guard.get("t", 0)
    overflow = guard.get("overflow") and now - guard["overflow"] < 3600
    issues = [text for bad, text in (
        (age > 900, "the guard has not run for %.0f min" % (age / 60) if guard else "no guard"),
        (overflow, "raw/ was over its limit within the hour: its oldest files overflow"),
        (guard.get("stopped"), "THE GUARD STOPPED THE ARCHIVER: %s/ARCHIVER_STOPPED" % spool),
        (guard.get("errors"), "; ".join(guard.get("errors") or [])),
    ) if bad]
    return issues, guard.get("floor", cube_spool.DISK_FLOOR_GB)


def check_cube(spool, max_fold_age, loop_log, spills=()):
    """{part: verdict} of the beam cube's local spool. A file leaves raw/ at the end of the pass
    that folds it. In a healthy loop the oldest one there reaches 80 min: 9 min behind the last
    pass before a pause, that pass (21 min), the pause (30) and the next pass (21); 96 min when
    the last step of an old backlog falls between, 108 at the slowest fold seen. `spills`: the
    spools that take this one's overflow, each with its own guard and disk (its raw/ files are
    old by design: the "spill" part only counts them)."""
    try:
        files = cube_spool.raw_files(os.path.join(spool, "raw"))
    except FileNotFoundError:
        files = []
    if not files:
        return {}
    now = time.time()
    waiting = cube_spool.closed(files)
    oldest = now - min((f.mtime for f in waiting), default=now)
    newest = now - max(f.mtime for f in files)
    issues, floor = guard_issues(spool, now)
    free = cube_spool.free_bytes(spool) / cube_spool.GB
    disk = {"bad": free < floor, "free_GB": round(free)}
    out = {}
    for s in spills:
        more, s_floor = guard_issues(s, now)
        issues += ["%s: %s" % (s, i) for i in more]
        s_free = cube_spool.free_bytes(s) / cube_spool.GB
        disk["bad"] |= s_free < s_floor
        disk.setdefault("spill_free_GB", {})[s] = round(s_free)
        try:
            held = cube_spool.raw_files(os.path.join(s, "raw"))
        except FileNotFoundError:
            held = []
        out.setdefault("spill", {"bad": False})[s] = {
            "files": len(held), "GB": round(sum(f.size for f in held) / cube_spool.GB)}
    phase = last_phase_stage(loop_log)
    return {
        "fold": {"bad": oldest > max_fold_age, "oldest_min": round(oldest / 60),
                 "files": len(waiting), "GB": round(sum(f.size for f in waiting) / cube_spool.GB)},
        "guard": {"bad": bool(issues), "issues": issues},
        "disk": disk,
        **out,
        "archiver": {"bad": newest > 120, "newest_file_age_s": round(newest)},
        "phase": {"bad": phase is not None and not phase.endswith(", 0 errors"), "last": phase},
    }


# What the rec check keeps in the status for its next look, and no line of the log needs.
REC_MEMORY = ("sent", "records")


def rose(now, was):
    """{name: how much each counter rose} since the last look, without those that did not. kotekan
    leaves out a counter that was never raised, so a missing one is 0; if any fell, the process
    was restarted and all count from 0."""
    if any(now.get(k, 0) < v for k, v in was.items()):
        was = {}
    return {k: v - was.get(k, 0) for k, v in now.items() if v > was.get(k, 0)}


def rec_rose(nodes, prev):
    """{"node/GPU": {result: frames}} of the record stream since the last look: what became of
    every frame (packed, off, late, full, mismatch, error). A node that did not answer now or
    then is left out: the node check has it."""
    res = {}
    for n, r in sorted(nodes.items()):
        now, was = r.get("rec_stream") or {}, (prev.get(n) or {}).get("rec_stream") or {}
        for h in ("0", "1"):
            a, b = ({k[2:]: v for k, v in x.items() if k[0] == h} for x in (now, was))
            if a and b:
                res["%s/%s" % (n, h)] = rose(a, b)
    return res


def rec_senders(rec):
    """The GPUs that sent for the whole time: frames were packed and none passed over while off."""
    return [k for k, r in rec.items() if r.get("packed") and not r.get("off")]


def check_senders(rec, sent, off):
    """The verdict on the GPUs that should send. A GPU that has sent (`sent`, {GPU: when last}) is
    to go on, and so is the other GPU of its node; a restart of a node's kotekan switches the
    stream off, and so does the stage itself after 10 errors in a row, and nothing else says so.
    A GPU that is on must also pack nearly all its frames. `off`: nodes switched off on purpose."""
    on = rec_senders(rec)
    nodes = {k.split("/")[0] for k in [*sent, *on]}
    issues = []
    for k, r in rec.items():
        node = k.split("/")[0]
        given = sum(v for what, v in r.items() if what != "off")
        short = given >= 240 and r.get("packed", 0) < 0.9 * given  # 10 s
        if node not in off and (short or (node in nodes and k not in on and r.get("off"))):
            issues.append("%s: %s" % (k, ", ".join("%s %d" % x for x in sorted(r.items()))))
    now = time.time()
    sent = {k: t for k, t in {**sent, **{k: round(now) for k in on}}.items() if k.split("/")[0] not in off}
    return {"bad": bool(issues), "sending": len(on), "issues": issues, "sent": sent}


def check_archive(rec_dir, now, max_run_s=7200.0, max_wait_h=6.0):
    """The verdict on rec_archive.py, which takes the finished files to cs00: its last run is
    recent and no file has waited long. None while there is no finished file. Nothing here reads
    cs00."""
    done = [p for p in glob.glob(os.path.join(rec_dir, "sums", "*", "rec_*.grd"))
            if now - os.path.getmtime(p) > max_run_s]
    try:
        with open(os.path.join(rec_dir, "archive.json")) as fh:
            last = json.load(fh)
    except (OSError, ValueError):
        return {"bad": True, "issue": "rec_archive.py has never run (cron)"} if done else None
    age, issues = now - last["at"], []
    if age > max_run_s:
        issues.append("no run ended for %.1f h (cs00 hangs, or cron)" % (age / 3600))
    if last["oldest_waiting_h"] > max_wait_h:
        issues.append("%d files wait for cs00, the oldest %.0f h" % (last["waiting"], last["oldest_waiting_h"]))
    if last["clash"]:
        issues.append("cs00 has another file of the name: %s" % ", ".join(last["clash"][:3]))
    return {"bad": bool(issues), "issues": issues, "waiting": last["waiting"], "kept": last["kept"],
            "free_gb": last["free_gb"]}


def check_site_archive(path, now, max_age_s=26 * 3600.0):
    """The verdict on the standalone's archive to cs00 (guowang's job, twice a day): its status
    file is fresh (its mtime: "at" is a run's start) and holds no clash, error or file kept past
    its expiry for want of a verified copy."""
    try:
        age = now - os.path.getmtime(path)
        with open(path) as fh:
            last = json.load(fh)
    except (OSError, ValueError) as e:
        return {"bad": True, "issue": "no status from the site archive: %r" % e}
    issues = []
    if age > max_age_s:
        issues.append("no run for %.1f h (cron)" % (age / 3600))
    for k in ("clash", "errors", "kept_past_expiry"):
        if last.get(k):
            issues.append("%s: %s" % (k, ", ".join(map(str, last[k][:3]))))
    return {"bad": bool(issues), "issues": issues, "archived": last.get("archived"),
            "waiting": last.get("waiting")}


def check_site_rows(path, now, max_age_s=1200.0):
    """The verdict on the guard of the standalone's rows on cx40's disk (guowang's, every 5 min:
    {at, free_gb, alarm, stopped}): bad when it says alarm (little disk left) or stopped (it
    stopped the row writer), or has not written for max_age_s. No file: the rows are not on the
    disk yet, and there is nothing to say."""
    if not os.path.exists(path):
        return {"bad": False, "issue": "no guard file (rows not moved yet)"}
    try:
        age = now - os.path.getmtime(path)
        with open(path) as fh:
            last = json.load(fh)
    except (OSError, ValueError) as e:
        return {"bad": True, "issues": ["the rows guard's file cannot be read: %r" % e]}
    issues = [text for bad, text in (
        (age > max_age_s, "the rows guard has not written for %.0f min" % (age / 60)),
        (last.get("alarm"), "the rows guard's alarm: %s GB free" % last.get("free_gb")),
        (last.get("stopped"), "THE ROWS GUARD STOPPED THE STANDALONE'S ROW WRITER"),
    ) if bad]
    return {"bad": bool(issues), "issues": issues, "free_gb": last.get("free_gb")}


def check_reduce(out, rec_dir, now, max_run_s=7200.0, max_wait_h=6.0):
    """The verdict on rec_reduce.py, which reduces every hour of the sums to pieces: its last run
    is recent, no hour has waited long and no piece was given up. None while there is no finished
    file."""
    done = [p for p in glob.glob(os.path.join(rec_dir, "sums", "*", "rec_*.grd"))
            if now - os.path.getmtime(p) > max_run_s]
    try:
        with open(os.path.join(out, "reduce.json")) as fh:
            last = json.load(fh)
    except (OSError, ValueError):
        return {"bad": True, "issue": "rec_reduce.py has never run (cron)"} if done else None
    age, issues = now - last["ended"], []
    if age > max_run_s:
        issues.append("no run ended for %.1f h (cron)" % (age / 3600))
    if last["oldest_waiting_h"] > max_wait_h:
        issues.append("%d pieces wait, the oldest %.0f h" % (last["waiting"], last["oldest_waiting_h"]))
    if last["given_up"]:
        issues.append("given up: %s" % ", ".join(last["given_up"][:3]))
    if last.get("disk"):
        issues.append("the disk is below rec_reduce.py's floor: no program is started")
    return {"bad": bool(issues), "issues": issues, "waiting": last["waiting"],
            "failed": len(last["failed"])}


def check_rec(rec, prev, off, rec_dir, units, url, max_table_s, max_frame_s, max_file_s):
    """{part: verdict} of the record stream on this host (docs/CHORD_REC_STREAM.md). `rec` is
    rec_rose() of the nodes, `prev` this check's last result. A unit is watched while it is enabled
    (its link below `units`), and both are while a node sends. With the switch off on the nodes
    the receiver has nothing to do, and only has to be there. Which GPUs should send is
    remembered from one look to the next, until both units are disabled and nobody sends."""
    want = {u: os.path.lexists(os.path.join(units, "default.target.wants", "gnss-rec-%s.service" % u))
            for u in ("dirs", "sum")}
    senders = rec_senders(rec)
    on = any(what != "off" for r in rec.values() for what in r)
    if not (on or any(want.values())):
        return {}
    now, res = time.time(), {}
    sent = (prev.get("senders") or {}).get("sent") or {}
    if on or sent:
        res["senders"] = check_senders(rec, sent, off)
    try:
        age = now - os.path.getmtime(os.path.join(rec_dir, "dirs.bin"))
    except OSError:
        age = None
    res["table"] = {"bad": age is None or age > max_table_s,
                    "age_s": None if age is None else round(age)}
    archive = check_archive(rec_dir, now)
    if archive:
        res["archive"] = archive
    if not (senders or want["sum"]):
        return res
    try:
        met = get(url + "/metrics").decode()
    except Exception as e:  # noqa: BLE001
        res["receiver"] = {"bad": True, "issue": repr(e)[:100], "senders": len(senders)}
        return res
    count = {}
    for kind, v in re.findall(
            r'^kotekan_gnss_rec_sum_records_total\{[^}]*kind="(\w+)"[^}]*\} (\S+)', met, re.M):
        count[kind] = count.get(kind, 0.0) + float(v)
    was = (prev.get("receiver") or {}).get("records")
    more = {} if was is None else rose(count, was)
    issues = []
    if more.get("doubtful"):
        issues.append("records with a wrong time: a node missed an F-engine start (restart its"
                      " kotekan), or this host's clock is off")
    if more.get("no_reference"):
        issues.append("records without an element model")
    if more and not more.get("complex"):
        issues.append("only power, no complex sums")
    res["receiver"] = {"bad": bool(issues), "issues": issues, "records": count}
    if issues:
        res["receiver"]["rose"] = more
    if not senders:
        return res
    ages = {}
    for labels, v in re.findall(r"^kotekan_gnss_rec_sum_half_age_seconds\{([^}]*)\} (\S+)", met, re.M):
        labels = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        ages["%s/%s" % (labels["node"], labels["half"])] = float(v)
    late = ["%s %s" % (k, "never" if k not in ages else "%.0f s ago" % ages[k])
            for k in senders if not ages.get(k, 1e9) <= max_frame_s]
    res["frames"] = {"bad": bool(late), "senders": len(senders), "none_from": late}
    files = glob.glob(os.path.join(rec_dir, "sums", "*", "rec_*.grd*"))
    # By the time in the name, since an old file can be touched; among files of one second (one
    # that a crash left has a _1 in its name) by the last write.
    opened = [os.path.basename(p)[4:19] for p in files]
    newest = max((p for p, t in zip(files, opened) if t == max(opened)),
                 key=os.path.getmtime, default=None)
    age = None if newest is None else now - os.path.getmtime(newest)
    writing = re.search(r"^kotekan_gnss_rec_sum_writing\{[^}]*\} (\S+)", met, re.M)
    res["file"] = {
        "bad": age is None or age > max_file_s,
        "newest": newest and os.path.basename(newest),
        "age_s": None if age is None else round(age),
    }
    if writing and float(writing.group(1)) == 0.0:
        res["file"].update(bad=True, issue="it does not write (disk nearly full, or an error: see"
                                           " %s/gnss_rec_sum/state)" % url)
    return res


def bounded(check, wait_s=20.0):
    """A check that reads cs00, given up after wait_s: a read of a hanging mount never returns, and
    the other checks must still reach the log. The end of the process does not wait for a daemon
    thread."""

    def run(*args):
        got = []

        def call():
            try:
                got.append(check(*args))
            except Exception as e:  # noqa: BLE001
                got.append({"bad": None, "error": repr(e)[:120]})

        t = threading.Thread(target=call, daemon=True)
        t.start()
        t.join(wait_s)
        return got[0] if got else {"bad": True, "issue": "cs00 does not answer (%.0f s)" % wait_s}

    return run


@bounded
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


def check_inst_phase(path, max_no_table, max_age):
    """The instrumental phase table in the lane relay's status (lane_relay.py read_phase). A
    table turned by the step table ("from": "steps") is one nobody has compared with the models:
    good enough only while the watch has had no time to make the live one. An unknown step
    between the pol halves is a "notice", not bad: it is only ever set by hand, and each half
    of the table is right without it. So are inputs that changed their step together under this
    start: the table has followed them, but if the frame0 file missed a start, the step table
    and the element references have not."""
    try:
        with open(path) as f:
            relay = json.load(f)
    except (OSError, ValueError) as e:
        return {"bad": True, "issue": "no status of the relay: %s" % repr(e)[:100]}
    now, p = time.time(), relay.get("inst_phase") or {}
    start = p.get("start")
    late = start is None or now - start > max_no_table
    res = {k: p.get(k) for k in ("from", "start", "knots", "median_rms_deg", "astray", "unread")}
    notice = []
    if p.get("from") == "live" and p["pol_known_frame0"] != start:
        notice.append("the step of inputs 64-127 against 0-63 is not known since the start %s"
                      " (fengine_steps.py pol-step)" % p["pol_known_frame0"])
    if p.get("moved"):
        notice.append("inputs %s changed their step under the start %s, last at %s: the F-engine"
                      " may have started without the frame0 file saying so" % (
                          ", ".join(sorted(p["moved"], key=int)), start,
                          time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(max(p["moved"].values())))))
    if notice:
        res["notice"] = "; ".join(notice)
    issue = ""
    if now - relay["t"] > max_age:
        issue = "the relay's status is %.0f min old" % ((now - relay["t"]) / 60.0)
    elif not p.get("knots"):
        if late:
            issue = "no table sent: %s" % (p.get("why_none") or "the relay has read none")
    elif p.get("from") != "live":
        if late:
            issue = "no live table: the relay turns the last calibration by the step table"
    elif p["poor"]:
        issue = "the models do not follow the live table: %s" % p["poor"]
    elif now - p["checked"] > max_age:
        issue = "the live table was last found good %.0f min ago" % ((now - p["checked"]) / 60.0)
    return dict({"issue": issue} if issue else {}, **res, bad=bool(issue))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", default=None, help="comma list (default: the fleet)")
    ap.add_argument("--choco-skip", default="", help="cx nodes not ours just now (comma list)")
    ap.add_argument("--min-r", type=float, default=0.95)
    ap.add_argument(
        "--min-sim",
        type=float,
        default=0.9,
        help="pin: the median shape similarity below which a band without a fleet reference "
        "has its Y half judged bad (its Y phase is free there; see check_pin)",
    )
    ap.add_argument(
        "--persist-s",
        type=float,
        default=7200.0,
        help="a check bad for longer than this is PERSISTENT: listed in --persist-flag (and "
        "the status's 'persistent') and logged once as PERSISTENT",
    )
    ap.add_argument(
        "--persist-flag",
        default="/var/tmp/gnss-logs/fleet_health_PERSISTENT",
        help="exists while any check is persistently bad, one line each; removed when none is. "
        "Sessions read it at pickup: an ALERT line in --log alone reaches nobody (12-19/20: "
        "glo_l2of read bad for 19 h unseen)",
    )
    ap.add_argument("--settle-frames", type=float, default=21600.0,
                    help="judge a node's models only after this many frames (~15 min)")
    ap.add_argument("--max-bias-hz", type=float, default=50.0)
    ap.add_argument("--window-s", type=float, default=300.0)
    ap.add_argument("--max-n2-age-s", type=float, default=300.0)
    ap.add_argument("--relay-status",
                    default="/home/kvand/gnss/fixtures/obs/lane_relay/current.json",
                    help="inst_phase: the lane relay's status file")
    ap.add_argument("--max-no-table-s", type=float, default=3000.0,
                    help="inst_phase: how long after an F-engine start there may be no live "
                         "table (it comes after 15-25 min, or 40-45 if no input is seen to "
                         "have moved)")
    ap.add_argument("--max-table-age-s", type=float, default=1800.0,
                    help="inst_phase: the watch checks the live table every 5 min")
    ap.add_argument("--broker-log", default="/var/tmp/gnss-logs/broker.log")
    ap.add_argument("--n2-root", default="/mnt/cs00/data/kotekan_vis_files/subset")
    ap.add_argument("--cube-spool", default=cube_spool.SPOOL,
                    help="cube: the spool the archiver writes to")
    ap.add_argument("--cube-spill-spool", action="append", default=[],
                    help="cube: a spool that takes the overflow of --cube-spool, whose guard is "
                    "watched too (repeatable)")
    ap.add_argument("--cube-loop-log", default="/var/tmp/kvand-cubecompact/loop.log")
    ap.add_argument("--max-fold-age-s", type=float, default=7200.0,
                    help="cube: the oldest raw file not set aside (see check_cube)")
    ap.add_argument("--rec-off", default="",
                    help="rec: nodes whose stream was switched off on purpose (comma list)")
    ap.add_argument("--rec-dir", default="/var/tmp/gnss-rec",
                    help="rec: where the direction table and the sums are")
    ap.add_argument("--rec-reduce-dir", default="/var/tmp/gnss-reduce",
                    help="rec: where rec_reduce.py writes its pieces and reduce.json")
    ap.add_argument("--rec-units", default=os.path.expanduser("~/.config/systemd/user"))
    ap.add_argument("--rec-url", default="http://127.0.0.1:12149",
                    help="rec: the receiver's REST (gnss-rec-sum.service)")
    ap.add_argument("--max-dirs-age-s", type=float, default=60.0,
                    help="rec: the direction table is new every 10 s, and runs out after 300")
    ap.add_argument("--max-rec-age-s", type=float, default=60.0,
                    help="rec: a GPU that sends has 24 frames a second")
    ap.add_argument("--max-rec-file-age-s", type=float, default=300.0,
                    help="rec: the newest file grows every second")
    ap.add_argument("--site-archive-status",
                    default=os.path.expanduser("~/gnss/standalone/run/obs_archive_status.json"),
                    help="the standalone's archive status (guowang's job)")
    ap.add_argument("--site-rows-guard",
                    default=os.path.expanduser("~/gnss/standalone/run/rows_guard.json"),
                    help="the guard of the standalone's rows on the local disk (guowang's job)")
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
        ("pin", lambda: check_pin(nodes, a.min_r, young, a.min_sim)),
        ("clock", lambda: check_clock(a.broker_log, a.window_s, a.max_bias_hz)),
        ("broker_start", lambda: check_broker_start(a.broker_log, prev.get("broker_start"))),
        ("choco", lambda: check_choco(set(a.choco_skip.split(",")))),
        ("recv1", lambda: check_recv1(a.n2_root, a.max_n2_age_s)),
        ("inst_phase", lambda: check_inst_phase(a.relay_status, a.max_no_table_s,
                                                a.max_table_age_s)),
        ("site_archive", lambda: check_site_archive(a.site_archive_status, time.time())),
        ("site_rows", lambda: check_site_rows(a.site_rows_guard, time.time())),
    ):
        try:
            st[name] = fn()
        except Exception as e:
            st[name] = {"bad": None, "error": repr(e)[:120]}
    try:
        st["cube"] = check_cube(a.cube_spool, a.max_fold_age_s, a.cube_loop_log,
                                a.cube_spill_spool)
    except Exception as e:
        st["cube"] = {"check": {"bad": True, "error": repr(e)[:120]}}
    try:
        st["rec"] = check_rec(rec_rose(st["nodes"], prev.get("nodes") or {}),
                              prev.get("rec") or {}, set(a.rec_off.split(",")), a.rec_dir,
                              a.rec_units, a.rec_url, a.max_dirs_age_s, a.max_rec_age_s,
                              a.max_rec_file_age_s)
        reduce = check_reduce(a.rec_reduce_dir, a.rec_dir, time.time())
        if reduce:
            st["rec"]["reduce"] = reduce
    except Exception as e:
        st["rec"] = {"check": {"bad": True, "error": repr(e)[:120]}}
    if isinstance(st.get("pin"), tuple):
        st["pin"], st["pin_errors"] = st["pin"]
    bad_now = {}
    for band, r in (st.get("pin") or {}).items():
        bad_now["pin " + band] = (r.get("bad"), "R %s sim %s%s warm %d" % (
            r["R"], r.get("sim"), "" if r.get("ref", True) else " (no fleet ref: Y by shape)",
            r["warm"]))
    for n, r in (st.get("nodes") or {}).items():
        bad_now["node " + n] = (r.get("bad"), "running %s advancing %s" % (r.get("running"), r.get("advancing")))
    for k in ("clock", "broker_start", "choco", "recv1", "inst_phase", "site_archive", "site_rows"):
        r = st.get(k) or {}
        bad_now[k] = (r.get("bad"), json.dumps({x: y for x, y in r.items() if x != "bad"})[:200])
    for name in ("cube", "rec"):
        for part, r in st[name].items():
            bad_now[name + " " + part] = (
                r["bad"], json.dumps({x: y for x, y in r.items() if x not in ("bad", *REC_MEMORY)}))
    was = prev.get("bad") or {}
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(a.log, "a") as f:
        for k, (b, why) in sorted(bad_now.items()):
            if b and not was.get(k):
                f.write("%s ALERT %s: %s\n" % (stamp, k, why))
            elif b is False and was.get(k):
                f.write("%s OK %s: %s\n" % (stamp, k, why))
    st["bad"] = {k: bool(b) for k, (b, _) in bad_now.items()}
    # How long each check has been bad: carried from the previous run while it stays bad.
    since_prev = prev.get("bad_since") or {}
    now = st["t"]
    st["bad_since"] = {
        k: (since_prev.get(k, now) if was.get(k) else now) for k, b in st["bad"].items() if b
    }
    persistent = {
        k: t0 for k, t0 in st["bad_since"].items() if now - t0 >= a.persist_s
    }
    st["persistent"] = sorted(persistent)
    with open(a.log, "a") as f:
        for k in sorted(persistent):
            if k not in (prev.get("persistent") or []):
                f.write("%s PERSISTENT %s: bad since %s (%.1f h): %s\n" % (
                    stamp, k, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(persistent[k])),
                    (now - persistent[k]) / 3600.0, bad_now[k][1]))
    if persistent:
        lines = [
            "%s bad since %s (%.1f h): %s" % (
                k, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)), (now - t0) / 3600.0,
                bad_now[k][1])
            for k, t0 in sorted(persistent.items())
        ]
        tmpf = a.persist_flag + ".tmp"
        with open(tmpf, "w") as f:
            f.write("%s fleet_health: %d check(s) bad for over %.1f h\n%s\n" % (
                stamp, len(lines), a.persist_s / 3600.0, "\n".join(lines)))
        os.replace(tmpf, a.persist_flag)
    elif os.path.exists(a.persist_flag):
        os.remove(a.persist_flag)
    tmp = a.status + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f, default=str)
    os.replace(tmp, a.status)
    if a.print:
        print(json.dumps({k: v for k, v in st.items() if k != "bad"}, default=str, indent=1)[:4000])
        print("BAD:", sorted(k for k, b in st["bad"].items() if b) or "none")


if __name__ == "__main__":
    main()
