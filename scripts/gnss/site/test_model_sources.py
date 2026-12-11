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
