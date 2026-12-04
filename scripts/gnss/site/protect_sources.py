#!/usr/bin/env python3
"""The bright sources GnssN2Project's lane_protect keeps out of the in-channel lane update
(docs/CHORD_FLEET_LANES.md; fixtures/lane_refine_1203, "Protecting a modelled source").

A lane re-measured in its own channel (lane_inchannel) tilts towards whatever is bright there,
satellite or sky; lane_protect projects each updated lane off the part of a listed source's
direction that the carried basis leaves alone, so the update takes no more of that source than
the carried projector did. The node evaluates each source's direction per channel from the
line of sight posted here (gnss::source_direction, with the instrumental phase table), as it
does a fleet lane's. lane_relay.py --protect posts the list with every set_lanes.

    protect_sources.py [--t UNIX] [--cut-jy 6.7] [--sources FILE]     print the list now

The catalogue is the 0.1 % one of fixtures/lane_refine_1203/catalog_bias.py (KV 12-04: Sun, Moon,
Tau A, IC 443, 3C 409; apparent-flux cut 6.7 Jy). A source is listed while it is above the
horizon and its apparent flux, S x B(theta) with B the same elliptical Airy beam (FWHM 2.9 deg
E-W x 3.4 deg N-S at 1.2 GHz about the boresight, far sidelobes at -35 dB), reaches the cut: the
loss an unprotected source suffers is ~1.5e-4 per apparent Jy, so below the cut it is < 0.1 %.
The Sun (5e5 Jy) therefore whenever it is up, the Moon and Tau A within ~2 beam widths, IC 443
within ~1, 3C 409 near its transit.

Positions: the Sun and the Moon Earth-fixed from gnss_oddsat_pointing.sun_moon (0.01 / 0.06
deg, of date; the Moon's parallax is in), the others from J2000 by first-order precession
(transit_windows.precess, ~0.01 deg). At the array's 74 m longest baseline 0.01 deg is <= 20 deg
of phase at 1.3 GHz; protection held with 40 deg rms per-input phase errors on the 12-03 Tau A
dump. los_rate is the line of sight's change over 1 s, so a node may use a list up to
fleet_lane_max_age_s old.

An extended source (patch_arcmin > 0) is listed as its centre plus six directions on a ring of
that radius ("<name> r1".."r6"): the array resolves ~12 arcmin at 1.2 GHz (lambda / 74 m), and
one direction protects only the part of a larger source along it. Each direction withholds two
dimensions (X and Y halves) from the updated lanes, so a patch costs ~7x a point in cleaning.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(
    0,
    os.path.normpath(os.path.join(HERE, "..", "..", "..", "python", "scripts", "gnss")),
)
import transit_windows as TW  # noqa: E402
import gnss_oddsat_pointing as OP  # noqa: E402

CUT_JY = 6.7
# The beam of fixtures/lane_refine_1203/catalog_bias.py (the catalogue's own), at 1.2 GHz.
FWHM_EW_DEG, FWHM_NS_DEG = 2.9, 3.4
FLOOR = 10**-3.5
WGS84_A, WGS84_F = 6378137.0, 1.0 / 298.257223563
# name, kind ("sun" / "moon" / "radec"), RA and dec J2000 (deg; radec only), S at 1.2 GHz (Jy),
# patch radius (arcmin; 0 = a point). Sun: quiet, ~40-60 sfu near 1.2 GHz. Moon: T_b ~225 K
# over its disc. Tau A, IC 443: catalog_bias.HAND. 3C 409: NVSS merged (8.1 Jy apparent at
# transit, 1.63 deg off the boresight's dec) back through the beam.
SOURCES = [
    {"name": "Sun", "kind": "sun", "s_jy": 5.0e5, "patch_arcmin": 0.0},
    {"name": "Moon", "kind": "moon", "s_jy": 640.0, "patch_arcmin": 0.0},
    {
        "name": "Tau A",
        "kind": "radec",
        "ra": 83.633,
        "dec": 22.014,
        "s_jy": 950.0,
        "patch_arcmin": 0.0,
    },
    {
        "name": "IC 443",
        "kind": "radec",
        "ra": 94.25,
        "dec": 22.53,
        "s_jy": 150.0,
        "patch_arcmin": 0.0,
    },
    {
        "name": "3C 409",
        "kind": "radec",
        "ra": 303.615,
        "dec": 23.581,
        "s_jy": 15.3,
        "patch_arcmin": 0.0,
    },
]


def site_ecef(lat_deg=TW.SITE["lat"], lon_deg=TW.SITE["lon"], h=TW.SITE["h"]):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e2 = WGS84_F * (2.0 - WGS84_F)
    n = WGS84_A / math.sqrt(1.0 - e2 * math.sin(lat) ** 2)
    return np.array(
        [
            (n + h) * math.cos(lat) * math.cos(lon),
            (n + h) * math.cos(lat) * math.sin(lon),
            (n * (1.0 - e2) + h) * math.sin(lat),
        ]
    )


def ecef_to_enu(v, lat_deg=TW.SITE["lat"], lon_deg=TW.SITE["lon"]):
    """A vector (not a point) from Earth-fixed axes to the site's east, north, up."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    sl, cl, so, co = math.sin(lat), math.cos(lat), math.sin(lon), math.cos(lon)
    rot = np.array([[-so, co, 0.0], [-sl * co, -sl * so, cl], [cl * co, cl * so, sl]])
    return rot @ np.asarray(v, float)


def radec_enu(ra_deg, dec_deg, t):
    """Unit line of sight (E, N, U) to a J2000 position at unix time t."""
    ra, dec = TW.precess(ra_deg, dec_deg, t)
    lst = OP._gmst(t) + math.radians(TW.SITE["lon"])
    h = lst - math.radians(ra)
    d, lat = math.radians(dec), math.radians(TW.SITE["lat"])
    return np.array(
        [
            -math.cos(d) * math.sin(h),
            math.sin(d) * math.cos(lat) - math.cos(d) * math.sin(lat) * math.cos(h),
            math.sin(d) * math.sin(lat) + math.cos(d) * math.cos(lat) * math.cos(h),
        ]
    )


def body_enu(kind, t):
    """Unit line of sight (E, N, U) to the Sun or the Moon at unix time t, topocentric."""
    sun, moon = OP.sun_moon(t)
    v = np.asarray(sun if kind == "sun" else moon, float) - site_ecef()
    v = ecef_to_enu(v)
    return v / np.linalg.norm(v)


def enu_of(src, t):
    if src["kind"] in ("sun", "moon"):
        return body_enu(src["kind"], t)
    return radec_enu(src["ra"], src["dec"], t)


def boresight_enu(az_deg, el_deg):
    a, e = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)])


def airy(x):
    from scipy.special import j1

    x = max(float(x), 1e-6)
    return (2.0 * j1(x) / x) ** 2


def beam(los, bore):
    """catalog_bias.py's beam at the line of sight: an elliptical Airy about the boresight,
    E-W along the boresight's horizontal normal, N-S across it, floored at -35 dB; 0 behind
    the pointing hemisphere."""
    b = np.asarray(bore, float)
    ew = np.cross([0.0, 0.0, 1.0], b)
    ew = (
        ew / np.linalg.norm(ew)
        if np.linalg.norm(ew) > 1e-9
        else np.array([1.0, 0.0, 0.0])
    )
    ns = np.cross(b, ew)
    l, m, n = float(los @ ew), float(los @ ns), float(los @ b)
    if n <= 0.0:
        return 0.0
    tew = math.degrees(math.asin(max(-1.0, min(1.0, l))))
    tns = math.degrees(math.asin(max(-1.0, min(1.0, m))))
    x = 3.2327 * math.hypot(tew / FWHM_EW_DEG, tns / FWHM_NS_DEG)
    return max(airy(x), FLOOR)


def patch(los, r_arcmin):
    """los and six directions on a ring of r_arcmin about it (unit vectors)."""
    if r_arcmin <= 0.0:
        return [los]
    a = np.cross([0.0, 0.0, 1.0], los)
    a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-9 else np.array([1.0, 0.0, 0.0])
    b = np.cross(los, a)
    r = math.radians(r_arcmin / 60.0)
    out = [los]
    for k in range(6):
        p = math.cos(r) * los + math.sin(r) * (
            math.cos(k * math.pi / 3) * a + math.sin(k * math.pi / 3) * b
        )
        out.append(p / np.linalg.norm(p))
    return out


def listing(t, bore, cut_jy=CUT_JY, sources=SOURCES):
    """[(entries, why)]: entries = set_lanes "protect" items for the source (empty when it is
    not listed), why = its elevation, beam and apparent flux, for the log."""
    out = []
    for s in sources:
        los = enu_of(s, t)
        los1 = enu_of(s, t + 1.0)
        el = math.degrees(math.asin(max(-1.0, min(1.0, los[2]))))
        b = beam(los, bore)
        app = float(s["s_jy"]) * b
        why = {
            "name": s["name"],
            "el_deg": round(el, 2),
            "beam": b,
            "app_jy": round(app, 2),
        }
        if el <= 0.0 or app < cut_jy:
            out.append(([], why))
            continue
        ps, ps1 = patch(los, s.get("patch_arcmin", 0.0)), patch(
            los1, s.get("patch_arcmin", 0.0)
        )
        items = []
        for k, (p, p1) in enumerate(zip(ps, ps1)):
            items.append(
                {
                    "name": s["name"] if k == 0 else "%s r%d" % (s["name"], k),
                    "los": [round(float(x), 9) for x in p],
                    "los_rate": [float(x) for x in (p1 - p)],
                    "t_utc": float(t),
                }
            )
        out.append((items, why))
    return out


def protect_list(t, bore, cut_jy=CUT_JY, sources=SOURCES):
    """The set_lanes "protect" field at unix time t for a boresight unit vector (E, N, U)."""
    return [it for items, _ in listing(t, bore, cut_jy, sources) for it in items]


def load_sources(path):
    """A JSON list of source dicts in SOURCES's form (to change the catalogue without code)."""
    with open(path) as fh:
        src = json.load(fh)
    for s in src:
        if (
            s.get("kind") not in ("sun", "moon", "radec")
            or "name" not in s
            or "s_jy" not in s
        ):
            raise ValueError("bad protect source %r" % (s,))
        if s["kind"] == "radec" and ("ra" not in s or "dec" not in s):
            raise ValueError("radec source %r needs ra and dec" % s["name"])
    return src


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--t", type=float, default=None, help="unix time (default now)")
    ap.add_argument("--cut-jy", type=float, default=CUT_JY)
    ap.add_argument(
        "--sources", default=None, help="JSON source list (default the built-in five)"
    )
    ap.add_argument(
        "--bore",
        default=None,
        help="boresight AZ,EL deg (default config/pointings.yaml)",
    )
    a = ap.parse_args()
    t = time.time() if a.t is None else a.t
    if a.bore:
        az, el = (float(x) for x in a.bore.split(","))
    else:
        import gnss_transit_arcs as GTA

        az, el = GTA.boresight_at(t) or (GTA.BORE_AZ, GTA.BORE_EL)
    src = load_sources(a.sources) if a.sources else SOURCES
    for items, why in listing(t, boresight_enu(az, el), a.cut_jy, src):
        print(
            "%-8s el %6.2f  beam %.2e  apparent %9.2f Jy  %s"
            % (
                why["name"],
                why["el_deg"],
                why["beam"],
                why["app_jy"],
                "PROTECTED (%d)" % len(items) if items else "-",
            )
        )


if __name__ == "__main__":
    main()
