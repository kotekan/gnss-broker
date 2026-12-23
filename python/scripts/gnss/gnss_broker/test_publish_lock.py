"""Every GET endpoint turns its answer into text after releasing the publisher's lock.

    python3 -m gnss_broker.test_publish_lock

Each chain needs that lock to publish its rows. The recorders poll at the start of the same second,
so text made under the lock would hold the chains up for all of them, one after the other.
"""

import json
import urllib.error
import urllib.request

from gnss_broker import publish

ROWS = [{"prn": 3, "present": True, "cn0": [44.5, None]}, {"prn": 7, "present": False}]
TAPS = {"http://a/tap": {"clip": 0.1}}
# path -> (HTTP status, its answer); None: only that it answers
WANT = {
    "/get_status": (200, [dict(r, chain=c, signal=c.upper(), band=b)
                          for c, b in (("l5", "L5"), ("b3i", "B3")) for r in ROWS]),
    "/l5/get_status": (200, [dict(r, chain="l5", signal="L5", band="L5") for r in ROWS]),
    "/get_detections?chain=b3i": (200, [{"prn": 9, "chain": "b3i", "signal": "B3I", "band": "B3"}]),
    "/get_chains": (200, [{"rec": 1, "chain": c, "signal": c.upper(), "band": b}
                          for c, b in (("l5", "L5"), ("b3i", "B3"))]),
    "/l5/get_elements": (200, {"utc": 5.0, "prns": {"3": {"probe": 1}}}),
    "/get_elements": (200, {"l5": {"utc": 5.0, "prns": {"3": {"probe": 1}}}, "b3i": {}}),
    "/get_sky": None,
    "/get_iface": (200, {"mode": None, "error": "no interface watcher here"}),
    "/get_joint": (200, {"t": 6.0, "trk": {"n": 4}, "feed": {"l5": {"ok": 1}}}),
    "/get_rf": (200, {"t": 7.0, "instances": TAPS, "dark": {"l5": {"t": 8.0, "instances": TAPS}}}),
    "/get_meta": (200, {"chains": {"l5": {"n_prn": 2}, "b3i": {"n_prn": 2}}}),
    "/nope/get_status": (404, {"error": "unknown chain", "asked": "nope", "chains": ["l5", "b3i"]}),
}  # fmt: skip


def main():
    pub = publish.FleetPublisher(0, lambda *a: None)
    for c, b in (("l5", "L5"), ("b3i", "B3")):
        pub.register(c, signal=c.upper(), band=b, meta={"rec": 1})
        pub._chains[c].update(rows=ROWS, dets=[{"prn": 9}], meta={"n_prn": 2})
    pub._chains["l5"]["elem"] = {"utc": 5.0, "prns": {3: {"probe": 1}}}
    pub.set_sky("G", {3: (40.0, 120.0)}, 1.0, chain="l5")
    pub.set_joint({"n": 4}, {"ok": 1}, 6.0, chain="l5")
    pub.set_rf(TAPS, 7.0)
    pub.set_dark(TAPS, 8.0, chain="l5")
    held = []

    class Json:
        """publish.json, noting whether the lock was held at each dumps."""

        loads = staticmethod(json.loads)

        @staticmethod
        def dumps(o, **kw):
            held.append(pub._lock.locked())
            return json.dumps(o, **kw)

    publish.json = Json
    base = "http://127.0.0.1:%d" % pub._srv.server_address[1]
    try:
        for path, want in WANT.items():
            held.clear()
            try:
                with urllib.request.urlopen(base + path, timeout=5) as r:
                    got = (r.status, json.load(r))
            except urllib.error.HTTPError as e:
                got = (e.code, json.load(e))
            assert want is None or got == want, "%s answered %s" % (path, got)
            assert held == [False], "%s made its text under the lock: %s" % (path, held)
    finally:
        publish.json = json
        pub._srv.shutdown()
        pub._srv.server_close()
    print("ok: %d endpoints answer as they should, their text made off the lock" % len(WANT))


if __name__ == "__main__":
    main()
