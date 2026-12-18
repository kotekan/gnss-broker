"""The broker's own entry in the frame0 ledger (builds/gw1202/frame0.json).

Every F-engine start resets the fpga seq to 0; the GuoWang reducer, the beam-dump manifest and
dtv place files in time from this ledger. The broker latches the start once per process from
the nodes' telescope/time0_ns (an integer, exact to the ns), so it can write the entry itself
the moment it anchors, instead of a timer parsing its log (scripts/gnss/site/gw_frame0_sync.py).

Rules (the ones gw_frame0_sync.py used, so the two can run side by side):
  - an entry is appended only when no entry has the same integer second;
  - an existing entry is never rewritten. One whose fraction is within ROUNDED_NS of the exact
    value is the old double-rounded broker value (.000003815 for .000003890) and is left as is;
    a larger difference is reported as FRAME0 LEDGER MISMATCH;
  - the file is replaced atomically (tmp + os.replace) under an flock on <ledger>.lock.
"""
import fcntl
import json
import os
import socket
import time

ROUNDED_NS = 240  # a 2026 Unix time in a double is exact to 2**-22 s = 238 ns


def _utc(sec):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(sec))


def record(path, time0_ns, source, log=print):
    """Append the start `time0_ns` (int ns) to the ledger at `path` unless it is there.

    Returns "added", "present", "rounded" (present with the old rounded fraction) or
    "mismatch". Never raises for a ledger problem: the broker must not die over its
    bookkeeping; the error is logged and "error" returned."""
    try:
        ns = int(time0_ns)
        sec, frac_ns = divmod(ns, 1000000000)
        with open(path + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                with open(path) as fh:
                    starts = json.load(fh)
            except FileNotFoundError:
                starts = []
            for e in starts:
                if int(e.get("frame0_int", -1)) != sec:
                    continue
                d = abs(round(float(e.get("frame0_frac", 0.0)) * 1e9) - frac_ns)
                if d == 0:
                    return "present"
                if d <= ROUNDED_NS:
                    log(
                        "frame0 ledger: %d already listed with the rounded fraction %.9f "
                        "(exact .%09d); left as is" % (sec, e["frame0_frac"], frac_ns)
                    )
                    return "rounded"
                log(
                    "*** FRAME0 LEDGER MISMATCH: %s lists %d.%09d, the nodes serve %d.%09d "
                    "(%+d ns); nothing written"
                    % (
                        path,
                        sec,
                        round(float(e.get("frame0_frac", 0.0)) * 1e9),
                        sec,
                        frac_ns,
                        frac_ns - round(float(e.get("frame0_frac", 0.0)) * 1e9),
                    )
                )
                return "mismatch"
            entry = {
                "frame0_int": sec,
                "frame0_frac": frac_ns / 1e9,
                "frame0_ns": ns,
                "start_utc": _utc(sec),
                "source": "broker on %s at %s: telescope/time0_ns %d (%s)"
                % (socket.gethostname().split(".")[0], _utc(time.time()), ns, source),
            }
            starts.append(entry)
            starts.sort(key=lambda e: (int(e.get("frame0_int", 0)), e.get("frame0_frac", 0)))
            tmp = "%s.tmp.%d" % (path, os.getpid())
            with open(tmp, "w") as fh:
                json.dump(starts, fh, indent=1)
            os.replace(tmp, path)
        log("frame0 ledger: added %d.%09d (%s) to %s" % (sec, frac_ns, _utc(sec), path))
        return "added"
    except Exception as e:  # bookkeeping must never take the broker down
        log("frame0 ledger: could not record %s in %s: %s" % (time0_ns, path, e))
        return "error"
