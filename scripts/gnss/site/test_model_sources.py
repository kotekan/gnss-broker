#!/usr/bin/env python3
"""model_sources.py: the learned response's nearest entries and phase alignment, and how a
source's bands split into entries with and without a response.

    python3 scripts/gnss/site/test_model_sources.py

Run it as a script (a failed check() does not fail under pytest). The line of sight is stubbed:
SGP4 itself is skyfield's.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_sources as MS  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def unit(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def test_response():
    """The K nearest entries, each turned to the first's phase, averaged; none past MAX_DEG."""
    rng = np.random.default_rng(3)
    g0 = rng.normal(size=8) + 1j * rng.normal(size=8)
    los = np.array([unit(180.0, 30.0 + 0.05 * k) for k in range(8)])
    g = np.array([g0 * np.exp(1j * rng.uniform(-np.pi, np.pi)) for _ in range(8)])
    g[7] = rng.normal(size=8) + 1j * rng.normal(size=8)  # the farthest: another vector
    r = MS.response(los, g, unit(180.0, 30.0))
    c = abs(np.vdot(r, g0)) ** 2 / (np.vdot(r, r).real * np.vdot(g0, g0).real)
    check(
        c > 1 - 1e-12,
        "the 5 nearest, whatever their phases, average to the response (%.12f)" % c,
    )
    check(abs(np.mean(np.abs(r) ** 2) - 1.0) < 1e-12, "scaled to unit rms")
    check(
        MS.response(los, g, unit(180.0, 31.0)) is None, "nothing within MAX_DEG -> None"
    )


def test_listing():
    """A learned channel gets its own entry with g; the rest of the band one entry without;
    below the horizon nothing."""
    los_now = unit(150.0, 20.0)
    saved = MS.enu
    MS.enu = lambda sat, t: np.array([los_now, unit(150.0, 20.001)])
    try:
        g = np.ones((1, 4), complex)
        src = [
            {
                "name": "X",
                "sat": None,
                "fids": [(6250, 6260)],
                "resp": {6255: (los_now[None, :], g), 7000: (los_now[None, :], g)},
            }
        ]
        out = MS.listing(1.8e9, src)
        with_g = [it for it in out if "g" in it]
        rest = [it for it in out if "g" not in it]
        check(
            [it["fids"] for it in with_g] == [[[6255, 6255]]],
            "the learned channel in the band gets an entry with g (one outside is ignored)",
        )
        check(
            [it["fids"] for it in rest] == [[[6250, 6254], [6256, 6260]]],
            "the rest of the band shares one entry (%s)" % [it["fids"] for it in rest],
        )
        check(
            np.allclose(out[0]["los_rate"], unit(150.0, 20.001) - los_now),
            "los_rate is the change over 1 s",
        )
        MS.enu = lambda sat, t: np.array([unit(150.0, -1.0), unit(150.0, -0.99)])
        check(MS.listing(1.8e9, src) == [], "below the horizon: nothing")
    finally:
        MS.enu = saved


def test_group():
    """A group lists its satellites that are up and not locked: on a locked code the highest
    satellite is the locked one and a code-mate below it is listed; the elevation cut is the
    mask less its margin; without a fresh lock list, nothing."""
    los = {
        "A": unit(90.0, 30.0),
        "B": unit(100.0, 12.0),
        "C": unit(200.0, 7.5),
        "D": unit(200.0, 6.0),
    }
    sats = [("A", 100, "A"), ("B", 100, "B"), ("C", 200, "C"), ("D", 300, "D")]
    saved = MS.enu
    MS.enu = lambda sat, t: np.array([los[sat]] * len(t))
    try:
        g = MS.Group({"mask_margin_deg": 1.0, "nodes": ["cx43"]}, sats=sats)
        g.mask = (np.array([0.0, 180.0, 359.0]), np.array([8.0, 8.0, 8.0]))
        fids = [(6112, 6197)]
        t0 = 1.8e9
        check(g.listing(t0, fids) == [], "no lock list yet: nothing")
        g.set_locked({100}, t0)
        out = g.listing(t0, fids)
        check(
            [it["name"] for it in out] == ["B", "C"],
            "the locked code's highest satellite and the one under the cut are left out (%s)"
            % [it["name"] for it in out],
        )
        check(
            out[0]["fids"] == [[6112, 6197]]
            and out[0]["nodes"] == ["cx43"]
            and out[0]["los_rate"] == [0.0, 0.0, 0.0]
            and np.allclose(out[0]["los"], los["B"]),
            "an entry carries the band, the group's nodes and the line of sight",
        )
        g.set_locked(set(), t0)
        check(
            [it["name"] for it in g.listing(t0, fids)] == ["A", "B", "C"],
            "nothing locked: every satellite above the cut",
        )
        check(
            g.listing(t0 + MS.GROUP_STATUS_MAX_AGE_S + 1.0, fids) == [],
            "a lock list older than GROUP_STATUS_MAX_AGE_S: nothing",
        )
        g2 = MS.Group({}, sats=sats)
        g2.set_locked({100, 200}, t0)
        out = g2.listing(t0, fids)
        check(
            [it["name"] for it in out] == ["B", "D"] and "nodes" not in out[0],
            "no mask: the horizon is the cut, and no node list rides the entries",
        )
        g3 = MS.Group({"el_max_deg": 25.0}, sats=sats)
        g3.set_locked(set(), t0)
        check(
            [it["name"] for it in g3.listing(t0, fids)] == ["B", "C", "D"],
            "el_max_deg: a satellite above it is not listed",
        )
        src = [{"name": "guowang", "fids": fids, "resp": {}, "grp": g2}]
        check(
            [it["name"] for it in MS.listing(t0, src)] == ["B", "D"],
            "listing() takes a group's entries beside the single sources'",
        )
    finally:
        MS.enu = saved
    rows = [
        {"prn": 1, "noise_probe": True, "prompt_lock": True, "fleet_present": True},
        {"prn": 10, "noise_probe": False, "prompt_lock": True, "fleet_present": True},
        {"prn": 11, "prompt_lock": True, "fleet_present": False},
        {"prn": 12, "prompt_lock": False, "fleet_present": True},
    ]
    check(
        MS.locked_prns(rows) == {10},
        "locked = present and locked, the noise probes left out",
    )


def test_library_reload():
    """A group reads its library again when the file changes: a satellite that starts or stops
    transmitting changes the list; a broken file keeps the last one."""
    import json
    import os
    import tempfile

    def write(status, ns):
        with open(p, "w") as fh:
            json.dump(
                {
                    "satellites": {
                        n: {"catnum": c, "g2_phase": c, "status": s}
                        for n, c, s in status
                    }
                },
                fh,
            )
        os.utime(p, ns=(ns, ns))

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "lib.json")
        write([("A", 1, "transmitting"), ("B", 2, "no_transmission")], 10**18)
        g = MS.Group({"library": p})
        check(g.lib == {1: ("A", 2)}, "only the transmitting satellites are listed")
        check(not g.read_library(), "an unchanged library is not read again")
        write([("A", 1, "no_transmission"), ("B", 2, "transmitting")], 2 * 10**18)
        check(
            g.read_library() and g.lib == {2: ("B", 3)},
            "a changed library is read again",
        )
        write([("A", "bad", "transmitting")], 3 * 10**18)
        check(
            not g.read_library() and g.lib == {2: ("B", 3)},
            "one bad entry keeps the last list",
        )
        write([("A", 1, "transmitting")], 3 * 10**18)
        check(
            g.read_library() and g.lib == {1: ("A", 2)},
            "and the file is read again, though its time is the same",
        )
        write([("B", 2, "transmitting")], 2 * 10**18)
        g.read_library()
        with open(p, "w") as fh:
            fh.write("{")
        os.utime(p, ns=(3 * 10**18, 3 * 10**18))
        check(
            not g.read_library() and g.lib == {2: ("B", 3)},
            "a library that cannot be read keeps the last list",
        )


def test_gate():
    """A gated group lists each satellite and a decoy, unprojected until the median of the
    window's track/decoy ratios reaches on_ratio; a few decoy spikes do not move it; it goes
    off at off_ratio, at most once per dwell_s; "decide": false projects every satellite.
    """
    los = {"A": unit(90.0, 30.0), "B": unit(250.0, 50.0)}
    sats = [("A", 100, "A"), ("B", 200, "B")]
    saved = MS.enu
    MS.enu = lambda sat, t: np.array([los[sat]] * len(t))
    try:
        gate = {"min_reads": 5, "window_s": 10.0, "dwell_s": 0.0}
        g = MS.Group({"gate": gate}, sats=sats, name="gw1268")
        fids = [(6443, 6546)]
        t0 = 1.0
        g.set_locked(set(), t0)
        out = g.listing(t0, fids)
        check(
            [(it["name"], it["apply"], it.get("decoy", False)) for it in out]
            == [
                ("gw1268/A", False, False),
                ("gw1268/A/decoy", False, True),
                ("gw1268/B", False, False),
                ("gw1268/B/decoy", False, True),
            ],
            "each satellite and its decoy, named by group, none projected yet",
        )
        d = np.array(out[1]["los"])
        dl = MS.GATE_DEFAULTS["decoy_dlm"]
        check(
            np.isclose(np.linalg.norm(d), 1.0)
            and d[2] > los["A"][2]
            and np.allclose(np.abs(d[:2] - los["A"][:2]), dl),
            "the decoy is the track moved %.3f in each direction cosine towards the zenith"
            % dl,
        )

        def st(
            ra, rb, decoy=30.0, n=50
        ):  # one read: track means ra x and rb x the decoy's
            return {
                "gw1268/A": (n, n * decoy * ra),
                "gw1268/A/decoy": (n, n * decoy),
                "gw1268/B": (n, n * decoy * rb),
                "gw1268/B/decoy": (n, n * decoy),
            }

        t = t0
        for k in range(4):
            t += 1.0
            g.gate_update(st(10.0, 1.0), t)
        check(
            not g.on["A"] and g.score["A"] == (None, 4),
            "fewer than min_reads reads: no decision",
        )
        t += 1.0
        changed = g.gate_update(st(10.0, 1.0), t)
        check(
            [(k, on) for k, on, _, _ in changed] == [("gw1268/A", True)]
            and abs(g.score["A"][0] - 10.0) < 1e-9
            and not g.on["B"],
            "median ratio 10 >= on_ratio: A projected; B at 1 is not",
        )
        out = g.listing(t, fids)
        check(
            [it["apply"] for it in out] == [True, False, False, False],
            "the listing carries the decision; a decoy never",
        )
        # two decoy spikes (ratio 0.01) among the window's reads do not move the median
        for k in range(2):
            t += 1.0
            g.gate_update(st(0.01, 1.0), t)
        check(g.on["A"], "two spiked reads in seven: still projected")
        for k in range(12):
            t += 1.0
            g.gate_update(st(1.5, 1.0), t)
        check(
            not g.on["A"] and g.score["A"][0] <= MS.GATE_DEFAULTS["off_ratio"],
            "once the window's median falls to off_ratio it is not projected",
        )
        last = g.hist["A"][-1][0]
        t += 1.0
        g.gate_update(st(10.0, 10.0, n=2), t)
        check(
            g.hist["A"][-1][0] == last and not g.on["A"],
            "a read with fewer than min_n measurements does not count",
        )
        g.gate_update({}, t + 20.0)
        check("A" not in g.on and "B" not in g.on, "no read for window_s: forgotten")
        # dwell_s: no change sooner than that after the last
        g2 = MS.Group({"gate": dict(gate, dwell_s=30.0)}, sats=sats, name="gw1268")
        g2.set_locked(set(), t0)
        g2.listing(t0, fids)
        t = t0
        for k in range(40):
            t += 1.0
            g2.gate_update(st(10.0, 1.0), t)
        on_at = g2.since["A"]
        for k in range(20):
            t += 1.0
            g2.gate_update(st(1.0, 1.0), t)
        check(
            g2.on["A"] and on_at == t0 + 31.0,  # first seen at t0 + 1
            "first change only dwell_s after it was listed, and none within dwell_s after",
        )
        for k in range(15):
            t += 1.0
            g2.gate_update(st(1.0, 1.0), t)
        check(not g2.on["A"], "after dwell_s the change is allowed")
        # decide false: every satellite projected, the decisions still made
        g3 = MS.Group({"gate": dict(gate, decide=False)}, sats=sats, name="gw1268")
        g3.set_locked(set(), t0)
        out = g3.listing(t0, fids)
        t = t0
        for k in range(6):
            t += 1.0
            g3.gate_update(st(10.0, 1.0), t)
        out2 = g3.listing(t, fids)
        check(
            [it["apply"] for it in out] == [True, False, True, False]
            and [it["apply"] for it in out2] == [True, False, True, False]
            and g3.on["A"]
            and not g3.on["B"],
            "decide false: every satellite projected (decoys never); A judged on, B off",
        )
        ungated = MS.Group({}, sats=sats, name="gw")
        ungated.set_locked(set(), t0)
        check(
            [it["name"] for it in ungated.listing(t0, fids)] == ["A", "B"]
            and ungated.gate_update(st(5.0, 5.0), t0) == [],
            "without a gate: the satellite's own name, no decoy, nothing to update",
        )
    finally:
        MS.enu = saved


def test_fid_range():
    lo, hi = MS.fid_range(1221.0, 1235.0)
    check(
        lo * MS.CH_MHZ >= 1221.0
        and hi * MS.CH_MHZ <= 1235.0
        and (lo - 1) * MS.CH_MHZ < 1221.0,
        "a band's freq_ids lie inside it (%d-%d)" % (lo, hi),
    )


def main():
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            print(k)
            f()
    print("%d failed" % len(_fails))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
