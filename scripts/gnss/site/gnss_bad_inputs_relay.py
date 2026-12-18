#!/usr/bin/env python3
"""The GNSS stages' own bad-input list: bffs's, less the inputs flagged only by tests we ignore.

    gnss_bad_inputs_relay.py                     # run (cx40 user unit gnss-bad-inputs-relay)
    gnss_bad_inputs_relay.py --dry-run           # one cycle: print what it would post, post nothing
    gnss_bad_inputs_relay.py --dry-run --url bffs.json --no-nodes   # from a saved /api/bffs

bffs's power-outlier test flaps and flags our strongest elements. With the fleet manifest's
gnss-bad-inputs-relay, the GNSS stages (the record assemblers, GnssN2Project) subscribe to a block
of their own, /updatable_config/gnss_bad_inputs, which the node starts with no bffs flags (the
manual list, config/gnss_bad_inputs.json, still applies); the stock stages keep choco's
/updatable_config/bad_inputs, which this never touches.

Every --interval seconds (15) it reads bffs's API (choco's /api/bffs: bad_inputs as labels,
flagged_by {label: [tests]}, flag_reasons, labels, whose index is the input number, update_id,
updated) and keeps every flagged input with at least one test outside --ignore (power-outlier):
"power" off (dead feeds), spectral-shape, rfi, ... A label not in bffs's own label list is
skipped with a warning; one with no flagged_by entry is kept (nothing says it is ignorable).

The body is choco's shape less kotekan_update_endpoint (configUpdater refuses a key missing or
extra, or a type changed): {"bad_inputs": [input...], "start_time": bffs's updated +
--sync-delay (choco's sync_delay, 5 s; now + it if bffs gives no time), "update_id":
"gnssbf-<bffs update_id>"}. It goes to every fleet node (config/gnss_fleet_chord.yaml) whose live
block (GET /config -> updatable_config.gnss_bad_inputs) holds another update_id or another list:
at once when the list changes, else every --check-s (60), which also covers a restarted node. A
node that does not answer or has no gnss_bad_inputs block (the flag off) is skipped.

Fail safe: when bffs cannot be read or does not parse, the last good list stays in force and is
still re-posted to restarted nodes; before the first good read nothing is posted. Every change
is logged with each input's tests and reasons.
"""
import argparse
import json
import os
import ssl
import sys
import time
import urllib.request

K = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, os.path.join(K, "config"))

URL = "https://choco.site.chord-observatory.ca:5000/api/bffs"
BLOCK = "gnss_bad_inputs"
ENDPOINT = "/updatable_config/" + BLOCK
PORT = 12048
ID_PREFIX = "gnssbf-"
DEFAULT_IGNORE = ("power-outlier",)


def log(msg):
    sys.stdout.write(
        "%s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg)
    )
    sys.stdout.flush()


def http(url, body=None, timeout=10.0):
    """(status, text). https without verification, as `curl -k` (choco's certificate is its own)."""
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    ctx = None
    if url.startswith("https:"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.status, r.read().decode()


def read_bffs(src, timeout=10.0):
    """bffs's API answer from a URL or a saved file. Raises on any failure."""
    if src.startswith(("http://", "https://")):
        status, text = http(src, timeout=timeout)
        if status != 200:
            raise RuntimeError("HTTP %d" % status)
    else:
        with open(src) as fh:
            text = fh.read()
    d = json.loads(text)
    for k, t in (("bad_inputs", list), ("labels", list), ("update_id", str)):
        if not isinstance(d.get(k), t):
            raise ValueError("no %s (%s) in bffs's answer" % (k, t.__name__))
    if not isinstance(d.get("flagged_by", {}), dict):
        raise ValueError("flagged_by is not a mapping")
    return d


def filter_inputs(bffs, ignore=DEFAULT_IGNORE):
    """bffs's flagged inputs less those flagged only by `ignore`d tests.

    Returns (kept, dropped, warnings): kept and dropped are [(input, label, [tests])], by input.
    """
    labels = list(bffs["labels"])
    flagged_by = bffs.get("flagged_by") or {}
    ignore = set(ignore)
    kept, dropped, warn = [], [], []
    for lb in bffs["bad_inputs"]:
        if lb not in labels:
            warn.append("label %r is not in bffs's label list: skipped" % (lb,))
            continue
        tests = flagged_by.get(lb)
        if not tests:
            warn.append("label %s has no flagged_by entry: kept" % lb)
            tests = []
        row = (labels.index(lb), lb, list(tests))
        if tests and set(tests) <= ignore:
            dropped.append(row)
        else:
            kept.append(row)
    return sorted(kept), sorted(dropped), warn


def make_body(bffs, kept, sync_delay=5.0, now=None):
    """The POST body, as bad_inputs_cron.py's but for the GNSS block. start_time is a float."""
    t = bffs.get("updated")
    try:
        t = float(t)
    except (TypeError, ValueError):
        t = time.time() if now is None else now
    return {
        "bad_inputs": sorted({i for i, _, _ in kept}),
        "start_time": float(t) + float(sync_delay),
        "update_id": ID_PREFIX + str(bffs["update_id"]),
    }


def needs_post(live, body):
    """Why a node holding `live` (its updatable_config.gnss_bad_inputs) needs `body`, or None.
    No block at all is the caller's: that node runs without the flag and is skipped."""
    if not isinstance(live, dict):
        return "no readable block"
    if live.get("update_id") != body["update_id"]:
        return "holds %s" % live.get("update_id")
    if sorted(live.get("bad_inputs") or []) != body["bad_inputs"]:
        return "holds another list under the same update_id"
    return None


def describe(bffs, kept, dropped):
    """Log lines: every input with its tests and bffs's reasons."""
    reasons = bffs.get("flag_reasons") or {}

    def one(i, lb, tests):
        why = reasons.get(lb) or {}
        txt = "; ".join("%s: %s" % (t, why[t]) if t in why else t for t in tests) or "?"
        return "    %3d %-7s %s" % (i, lb, txt)

    out = ["  kept (%d):" % len(kept)] + [one(*r) for r in kept]
    out += ["  dropped, ignored tests only (%d):" % len(dropped)] + [
        one(*r) for r in dropped
    ]
    return out


def live_block(node, port=PORT, timeout=10.0):
    """(kind, block): ("down", None), ("no-block", None) or ("ok", the node's live block)."""
    try:
        _, text = http("http://%s:%d/config" % (node, port), timeout=timeout)
        cfg = json.loads(text)
    except Exception:
        return "down", None
    if not isinstance(cfg, dict) or ("code" in cfg and len(cfg) <= 2):
        return "down", None
    blk = (cfg.get("updatable_config") or {}).get(BLOCK)
    if not isinstance(blk, dict):
        return "no-block", None
    return "ok", blk


class Relay:
    def __init__(self, a, nodes):
        self.a = a
        self.nodes = nodes
        self.ignore = tuple(t.strip() for t in a.ignore.split(",") if t.strip())
        self.body = None  # the last good body: kept through any bffs failure
        self.sig = None
        self.bffs_ok = None
        self.next_check = 0.0

    def poll_bffs(self):
        """Refresh self.body from bffs; True when the list or update_id changed."""
        try:
            d = read_bffs(self.a.url, self.a.timeout)
            kept, dropped, warn = filter_inputs(d, self.ignore)
            body = make_body(d, kept, self.a.sync_delay)
        except Exception as e:
            if self.bffs_ok is not False:
                log(
                    "bffs unreadable (%s: %s): %s"
                    % (
                        type(e).__name__,
                        e,
                        (
                            "keeping %s" % self.body["update_id"]
                            if self.body
                            else "nothing to post yet"
                        ),
                    )
                )
            self.bffs_ok = False
            return False
        if self.bffs_ok is False:
            log("bffs readable again")
        self.bffs_ok = True
        sig = (body["update_id"], tuple(body["bad_inputs"]))
        if sig == self.sig:
            return False
        log(
            "%s: bffs %s flags %d, %d kept for the GNSS stages (ignoring %s only)%s"
            % (
                "list" if self.sig is None else "CHANGE",
                d["update_id"],
                len(d["bad_inputs"]),
                len(body["bad_inputs"]),
                ",".join(self.ignore) or "nothing",
                "; was %s %s" % (self.sig[0], list(self.sig[1])) if self.sig else "",
            )
        )
        for w in warn:
            log("  WARNING " + w)
        for ln in describe(d, kept, dropped):
            log(ln)
        log("  body %s" % json.dumps(body))
        if self.body is not None and body["start_time"] < self.body["start_time"]:
            # The stages drop an update that starts before one they still hold queued.
            log(
                "  WARNING start_time goes back (%.3f < %.3f)"
                % (body["start_time"], self.body["start_time"])
            )
        self.body, self.sig = body, sig
        return True

    def sync_nodes(self):
        """Post the body to every node whose live block differs."""
        if self.body is None:
            return
        for n in self.nodes:
            kind, live = live_block(n, self.a.port, self.a.timeout)
            if kind != "ok":
                if self.a.dry_run:
                    log("  %s skip (%s)" % (n, kind.upper()))
                continue
            why = needs_post(live, self.body)
            if why is None:
                if self.a.dry_run:
                    log("  %s current (%s)" % (n, live.get("update_id")))
                continue
            if self.a.dry_run:
                log("  %s WOULD POST %s (%s)" % (n, self.body["update_id"], why))
                continue
            try:
                status, _ = http(
                    "http://%s:%d%s" % (n, self.a.port, ENDPOINT),
                    self.body,
                    self.a.timeout,
                )
                kind, back = live_block(n, self.a.port, self.a.timeout)
            except Exception as e:
                log("  %s POST FAILED (%s: %s)" % (n, type(e).__name__, e))
                continue
            if status != 200 or kind != "ok" or needs_post(back, self.body):
                log(
                    "  %s POST FAILED (HTTP %s, readback %s)"
                    % (n, status, back and back.get("update_id"))
                )
            else:
                log(
                    "  %s POSTED %s (%d inputs; %s)"
                    % (n, self.body["update_id"], len(self.body["bad_inputs"]), why)
                )

    def cycle(self):
        changed = self.poll_bffs()
        now = time.monotonic()
        if changed or now >= self.next_check:
            self.next_check = now + self.a.check_s
            self.sync_nodes()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--url", default=URL, help="bffs's API, or a saved answer (default %(default)s)"
    )
    ap.add_argument(
        "--ignore",
        default=",".join(DEFAULT_IGNORE),
        help="tests that alone do not mask an input, comma-separated (default %(default)s)",
    )
    ap.add_argument(
        "--interval", type=float, default=15.0, help="bffs poll, s (%(default)s)"
    )
    ap.add_argument(
        "--check-s",
        type=float,
        default=60.0,
        help="read every node's live block this often, s, besides at each change (%(default)s)",
    )
    ap.add_argument(
        "--sync-delay",
        type=float,
        default=5.0,
        help="start_time = bffs's updated + this, as choco's sync_delay (%(default)s)",
    )
    ap.add_argument(
        "--nodes", default=None, help="nodes, comma/space-separated (default the fleet)"
    )
    ap.add_argument(
        "--no-nodes", action="store_true", help="read no node (with --dry-run)"
    )
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument(
        "--dry-run", action="store_true", help="one cycle, print, post nothing"
    )
    ap.add_argument("--once", action="store_true", help="one cycle, then exit")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.no_nodes:
        nodes = []
    elif a.nodes:
        nodes = a.nodes.replace(",", " ").split()
    else:
        import gnss_fleet

        nodes = gnss_fleet.hosts()
    r = Relay(a, nodes)
    log(
        "gnss_bad_inputs_relay%s: %s -> %s on %s; ignoring %s"
        % (
            " DRY RUN" if a.dry_run else "",
            a.url,
            ENDPOINT,
            " ".join(nodes) or "no nodes",
            ",".join(r.ignore) or "nothing",
        )
    )
    if a.dry_run or a.once:
        r.cycle()
        return 0 if r.body is not None else 1
    while True:
        t0 = time.monotonic()
        try:
            r.cycle()
        except (
            Exception
        ) as e:  # never die on one bad cycle: the last list stays in force
            log("cycle failed (%s: %s)" % (type(e).__name__, e))
        time.sleep(max(1.0, a.interval - (time.monotonic() - t0)))


if __name__ == "__main__":
    sys.exit(main())
