#!/usr/bin/env python3
"""gnss_bad_inputs_relay.py's checks: the filter, the body, the post decision and the fail-safe.

    python3 scripts/gnss/site/test_gnss_bad_inputs_relay.py

Nothing reaches choco or a node: bffs is a file in a throwaway directory and the node is a
local HTTP server on 127.0.0.1 standing in for kotekan's REST.
"""
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_bad_inputs_relay as R  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


LABELS = ["A%02dX" % i for i in range(8)] + ["A%02dY" % i for i in range(8)]


def bffs(flagged_by, bad=None, uid="bffs-1000", updated=1000.0):
    return {
        "bad_inputs": list(bad if bad is not None else flagged_by),
        "flagged_by": flagged_by,
        "flag_reasons": {
            lb: {t: "why %s" % t for t in ts if t != "power-outlier"}
            for lb, ts in flagged_by.items()
        },
        "labels": LABELS,
        "update_id": uid,
        "updated": updated,
    }


def test_filter():
    d = bffs(
        {
            "A01X": ["power-outlier"],
            "A02X": ["power-outlier", "spectral-shape"],
            "A03X": ["power"],
            "A04Y": ["rfi"],
            "ZZ99X": ["power"],
        }
    )
    kept, dropped, warn = R.filter_inputs(d)
    ki = [i for i, _, _ in kept]
    check(
        [i for i, _, _ in dropped] == [1],
        "power-outlier alone is dropped (%s)" % dropped,
    )
    check(2 in ki, "power-outlier + spectral-shape is kept")
    check(3 in ki, "power (off) is kept")
    check(12 in ki, "rfi is kept, by its index in bffs's labels (A04Y = 12)")
    check(ki == [2, 3, 12], "nothing else is kept (%s)" % ki)
    check(
        len(warn) == 1 and "ZZ99X" in warn[0],
        "a label not in bffs's labels is skipped with a warning (%s)" % warn,
    )
    k2, d2, w2 = R.filter_inputs(d, ignore=())
    check(
        [i for i, _, _ in k2] == [1, 2, 3, 12] and not d2,
        "--ignore '' keeps every flag",
    )
    k3, _, w3 = R.filter_inputs(bffs({"A05X": ["power"]}, bad=["A05X", "A06X"]))
    check(
        [i for i, _, _ in k3] == [5, 6] and any("A06X" in w for w in w3),
        "a flagged label with no flagged_by entry is kept, with a warning",
    )
    lines = R.describe(d, kept, dropped)
    check(
        any("A03X" in ln and "power: why power" in ln for ln in lines)
        and any("A01X" in ln and "power-outlier" in ln for ln in lines),
        "the log names each input's tests and reasons",
    )


def test_body():
    d = bffs(
        {"A03X": ["power"], "A01X": ["power"]}, uid="bffs-17", updated=1797627671.5
    )
    kept, _, _ = R.filter_inputs(d)
    b = R.make_body(d, kept, sync_delay=5.0)
    check(
        b
        == {
            "bad_inputs": [1, 3],
            "start_time": 1797627676.5,
            "update_id": "gnssbf-bffs-17",
        },
        "the body: sorted inputs, bffs's time + sync_delay, gnssbf-<bffs id> (%s)" % b,
    )
    d0 = bffs({"A03X": ["power"]}, updated=None)
    b0 = R.make_body(d0, R.filter_inputs(d0)[0], sync_delay=5.0, now=100.0)
    check(
        b0["start_time"] == 105.0 and isinstance(b0["start_time"], float),
        "no bffs time: now + sync_delay, a float (configUpdater refuses a type change)",
    )
    d1 = bffs({"A03X": ["power"]}, updated=1000)
    b1 = R.make_body(d1, R.filter_inputs(d1)[0], sync_delay=0)
    check(isinstance(b1["start_time"], float), "a whole-second time stays a float")
    check(
        set(b) == {"bad_inputs", "start_time", "update_id"},
        "no kotekan_update_endpoint",
    )


def test_needs_post():
    b = {"bad_inputs": [1, 3], "start_time": 5.0, "update_id": "gnssbf-x"}
    init = {
        "bad_inputs": [],
        "kotekan_update_endpoint": "json",
        "start_time": 0.0,
        "update_id": "gnss-init",
    }
    check(
        R.needs_post(init, b) is not None,
        "a node on the initial block (restarted) is posted",
    )
    check(R.needs_post(dict(b), b) is None, "a node holding the body is left alone")
    check(
        R.needs_post(dict(b, bad_inputs=[3, 1]), b) is None,
        "the live list's order does not matter",
    )
    check(
        R.needs_post(dict(b, bad_inputs=[1]), b) is not None,
        "same update_id, another list (the ignore set changed): posted",
    )
    check(R.needs_post(None, b) is not None, "an unreadable block is posted")


class _Node(http.server.BaseHTTPRequestHandler):
    """kotekan's REST, enough of it: GET /config and POST /updatable_config/gnss_bad_inputs."""

    state = {}

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        t = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(t)))
        self.end_headers()
        self.wfile.write(t)

    def do_GET(self):
        self._send(200, {"gnss0_x": {}, "updatable_config": dict(self.state["uc"])})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode())
        self.state["posts"].append((self.path, body))
        blk = self.state["uc"].get("gnss_bad_inputs")
        if (
            self.path != R.ENDPOINT
            or blk is None
            or set(body) != set(blk) - {"kotekan_update_endpoint"}
        ):
            return self._send(400, {"code": 400})
        blk.update(body)
        self._send(200, {})


def test_relay_cycle_and_fail_safe():
    d = tempfile.mkdtemp()
    _Node.state = {
        "uc": {
            "bad_inputs": {
                "bad_inputs": [9],
                "kotekan_update_endpoint": "json",
                "start_time": 1.0,
                "update_id": "bffs-stock",
            },
            "gnss_bad_inputs": {
                "bad_inputs": [],
                "kotekan_update_endpoint": "json",
                "start_time": 0.0,
                "update_id": "gnss-init",
            },
        },
        "posts": [],
    }
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Node)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        src = os.path.join(d, "bffs.json")
        with open(src, "w") as fh:
            json.dump(bffs({"A01X": ["power-outlier"], "A03X": ["power"]}), fh)
        a = R.parse_args(
            [
                "--url",
                src,
                "--nodes",
                "127.0.0.1",
                "--port",
                str(srv.server_port),
                "--check-s",
                "0",
            ]
        )
        r = R.Relay(a, ["127.0.0.1"])
        r.cycle()
        posts = _Node.state["posts"]
        check(
            len(posts) == 1
            and posts[0][0] == R.ENDPOINT
            and posts[0][1]["bad_inputs"] == [3],
            "the first good list is posted to the GNSS block (%s)" % posts,
        )
        check(
            _Node.state["uc"]["bad_inputs"]["update_id"] == "bffs-stock",
            "the stock block is never touched",
        )
        r.cycle()
        check(len(posts) == 1, "a node already current is not posted again")
        # bffs goes away: the last list stays; a restarted node gets it again
        os.remove(src)
        _Node.state["uc"]["gnss_bad_inputs"].update(
            {"bad_inputs": [], "start_time": 0.0, "update_id": "gnss-init"}
        )
        r.cycle()
        check(
            len(posts) == 2 and posts[1][1]["bad_inputs"] == [3],
            "bffs unreadable: the last good list is kept and re-posted to a restarted node",
        )
        with open(src, "w") as fh:
            fh.write("{not json")
        r.cycle()
        check(
            len(posts) == 2 and r.body["bad_inputs"] == [3],
            "garbage from bffs changes nothing",
        )
        # never anything before a first good read
        r2 = R.Relay(a, ["127.0.0.1"])
        _Node.state["uc"]["gnss_bad_inputs"]["update_id"] = "gnss-init"
        r2.cycle()
        check(
            len(posts) == 2 and r2.body is None,
            "no good read yet: nothing posted, no empty list",
        )
        # dry run posts nothing
        with open(src, "w") as fh:
            json.dump(bffs({"A04X": ["rfi"]}, uid="bffs-2000", updated=2000.0), fh)
        rc = R.main(
            a_ := [
                "--url",
                src,
                "--nodes",
                "127.0.0.1",
                "--port",
                str(srv.server_port),
                "--dry-run",
            ]
        )
        check(rc == 0 and len(posts) == 2, "--dry-run posts nothing (%s)" % (a_,))
        # a node without the block (flag off) is skipped
        del _Node.state["uc"]["gnss_bad_inputs"]
        r.cycle()
        check(len(posts) == 2, "a node without the GNSS block is never posted")
    finally:
        srv.shutdown()
        shutil.rmtree(d, ignore_errors=True)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception as e:
            check(False, "%s raised %s: %s" % (t.__name__, type(e).__name__, e))
    if _fails:
        print("\n%d FAILED" % len(_fails))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
