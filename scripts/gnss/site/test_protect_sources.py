#!/usr/bin/env python3
"""protect_sources.py: the lines of sight against astropy, the apparent-flux gate, patches, and
the source-file check.

    python3 scripts/gnss/site/test_protect_sources.py

Run it as a script (a failed check() does not fail under pytest).
"""
import json
import math
import os
import sys
import tempfile
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protect_sources as PS  # noqa: E402

_fails = []
T_TAUA = 1796201390.0  # 2026-12-02 08:49:50 UTC, Tau A's transit (cal_1202)
BORE = PS.boresight_enu(
    180.0, 90.0 - abs(PS.TW.SITE["lat"] - 21.95)
)  # the meridian at dec +21.95


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def sep_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


def astropy_enu(name, t):
    """astropy's topocentric line of sight (no refraction), E N U."""
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_body
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    iers.conf.auto_max_age = None
    loc = EarthLocation(
        lat=PS.TW.SITE["lat"] * u.deg,
        lon=PS.TW.SITE["lon"] * u.deg,
        height=PS.TW.SITE["h"] * u.m,
    )
    tt = Time(t, format="unix")
    frame = AltAz(obstime=tt, location=loc, pressure=0 * u.hPa)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name in ("sun", "moon"):
            c = get_body(name, tt, loc).transform_to(frame)
        else:
            ra, dec = name
            c = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs").transform_to(
                frame
            )
    return PS.boresight_enu(c.az.deg, c.alt.deg)


def test_directions():
    """Within 0.02 deg (sources), 0.03 (Sun) and 0.1 (Moon) of astropy, over a year."""
    worst = {"Tau A": 0.0, "3C 409": 0.0, "Sun": 0.0, "Moon": 0.0}
    for k in range(12):
        t = T_TAUA + k * 30.4 * 86400.0 + k * 3600.0 * 1.7
        for s in PS.SOURCES:
            if s["name"] not in worst:
                continue
            ref = astropy_enu(
                s["kind"] if s["kind"] != "radec" else (s["ra"], s["dec"]), t
            )
            worst[s["name"]] = max(worst[s["name"]], sep_deg(PS.enu_of(s, t), ref))
    lim = {"Tau A": 0.02, "3C 409": 0.02, "Sun": 0.03, "Moon": 0.1}
    for n, w in worst.items():
        check(w < lim[n], "%s within %.2f deg of astropy (worst %.4f)" % (n, lim[n], w))


def test_rate():
    """los_rate is the change over 1 s: sidereal (~7.3e-5 rad/s at most) for Tau A."""
    tau = next(s for s in PS.SOURCES if s["name"] == "Tau A")
    it = PS.protect_list(T_TAUA, BORE, 6.7, [tau])
    check(len(it) == 1, "Tau A listed at its transit")
    r = np.linalg.norm(it[0]["los_rate"])
    check(5e-5 < r < 7.4e-5, "Tau A moves at %.2e rad/s (sidereal x cos dec)" % r)
    later = np.asarray(it[0]["los"]) + 10.0 * np.asarray(it[0]["los_rate"])
    check(
        sep_deg(later / np.linalg.norm(later), PS.enu_of(tau, T_TAUA + 10.0)) < 1e-4,
        "los + 10 s x los_rate is the line of sight 10 s on",
    )
    check(abs(np.linalg.norm(it[0]["los"]) - 1.0) < 1e-8, "los is a unit vector")


def test_gate():
    """Listed while above the horizon and S x beam reaches the cut."""
    tau = next(s for s in PS.SOURCES if s["name"] == "Tau A")
    rows = {w["name"]: (items, w) for items, w in PS.listing(T_TAUA, BORE)}
    items, w = rows["Tau A"]
    check(w["beam"] > 0.99 and items, "Tau A at transit: beam %.3f, listed" % w["beam"])
    items, w = rows["3C 409"]
    check(not items and w["el_deg"] < 0, "3C 409 below the horizon then: not listed")
    # Tau A's apparent flux falls through the cut on the beam's flank: listed within ~13 min
    ins = [
        bool(PS.protect_list(T_TAUA + m * 60.0, BORE, 6.7, [tau]))
        for m in range(0, 61, 2)
    ]
    first_out = 2 * ins.index(False)
    check(
        8 <= first_out <= 20,
        "Tau A unlisted from %d min after transit (cut 6.7 Jy)" % first_out,
    )
    check(
        bool(PS.protect_list(T_TAUA + 60 * 60.0, BORE, 0.1, [tau])),
        "a lower cut keeps it longer (the -35 dB floor: 950 x 3.2e-4 = 0.30 Jy)",
    )
    sun = {"name": "Sun", "kind": "sun", "s_jy": 5e5, "patch_arcmin": 0.0}
    up = [
        t
        for t in np.arange(T_TAUA, T_TAUA + 86400.0, 1800.0)
        if PS.enu_of(sun, t)[2] > 0
    ]
    check(
        up and all(PS.protect_list(t, BORE, 6.7, [sun]) for t in up),
        "the Sun is listed whenever it is up (%d of 48 half hours)" % len(up),
    )
    down = [
        t
        for t in np.arange(T_TAUA, T_TAUA + 86400.0, 1800.0)
        if PS.enu_of(sun, t)[2] <= 0
    ]
    check(
        all(not PS.protect_list(t, BORE, 6.7, [sun]) for t in down),
        "and never while it is down",
    )


def test_patch():
    """patch_arcmin: the centre and six directions on the ring, named r1..r6."""
    s = {
        "name": "IC 443",
        "kind": "radec",
        "ra": 94.25,
        "dec": 22.53,
        "s_jy": 150.0,
        "patch_arcmin": 15.0,
    }
    t = T_TAUA + (94.25 - 83.633) / 360.0 * 86164.09  # its own transit
    it = PS.protect_list(t, BORE, 6.7, [s])
    check(len(it) == 7, "7 directions")
    check(
        [p["name"] for p in it] == ["IC 443"] + ["IC 443 r%d" % k for k in range(1, 7)],
        "named",
    )
    c = np.asarray(it[0]["los"])
    d = [sep_deg(c, np.asarray(p["los"])) * 60.0 for p in it[1:]]
    check(
        max(abs(x - 15.0) for x in d) < 0.01,
        "on a 15' ring (%.3f-%.3f')" % (min(d), max(d)),
    )


def test_load_sources():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "s.json")
    json.dump(
        [{"name": "X", "kind": "radec", "ra": 1.0, "dec": 2.0, "s_jy": 10.0}],
        open(p, "w"),
    )
    check(PS.load_sources(p)[0]["name"] == "X", "a source file is read")
    json.dump([{"name": "X", "kind": "radec", "s_jy": 10.0}], open(p, "w"))
    try:
        PS.load_sources(p)
        check(False, "radec without ra/dec refused")
    except ValueError:
        check(True, "radec without ra/dec refused")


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
