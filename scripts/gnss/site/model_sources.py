#!/usr/bin/env python3
"""The emitters no chain tracks that GnssN2Project's lane_model projects from a model of their
track (docs/CHORD_FLEET_LANES.md "Modelled emitters"). lane_relay.py --model posts the list with
every set_lanes.

    model_sources.py SOURCES.json [--t UNIX]     print the list now

SOURCES.json is a list of {"name", "norad", "tle": file, "bands_mhz": [[lo, hi], ...],
"response": table.npz (optional)}. The line of sight comes from the elements through SGP4
(skyfield) at the site, los_rate is its change over 1 s, and a source is listed while it is above
the horizon. The node evaluates the lane on each live channel of the bands as a protected
source's direction through the instrumental phase table (gnssFleetLane.hpp model_direction).

A response table holds, per freq_id, lines of sight on past passes ("los_<fid>", [k][3]) and the
emitter's per-element response there relative to the node's model lane ("g_<fid>", [k][n_elem]:
the bin's top eigenvector times conj(model), fixtures/proj_1211 model_response.py). A GPS track
repeats each sidereal day, so the same sky positions come back: on a channel where the table holds
the source within MAX_DEG of where it is now, its entry carries g, the phase-aligned mean of the
K nearest; the band's other channels share one entry without it. On SVN 49's L2 lobe (cx43,
12-09's table on 12-11) the share of each 21 s bin's cross power one lane takes out was 0.36
for the model alone, 0.44 with g, 0.59 for the bin's top eigenvector, 0.01 for a decoy.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(
    0,
    os.path.normpath(
        os.path.join(HERE, "..", "..", "..", "python", "scripts", "gnss", "guowang")
    ),
)
import guowang_passes as gp  # noqa: E402

CH_MHZ = 0.1953125
MAX_DEG = 0.3  # the table's nearest entry must be this close
K = 5  # entries averaged


def fid_range(lo_mhz, hi_mhz):
    return int(math.ceil(lo_mhz / CH_MHZ)), int(math.floor(hi_mhz / CH_MHZ))


def load_sources(path):
    """The source list, each with its satellite and response table ({fid: (los, g)}) loaded."""
    from skyfield.api import load

    with open(path) as fh:
        src = json.load(fh)
    for s in src:
        if not all(k in s for k in ("name", "norad", "tle", "bands_mhz")):
            raise ValueError("bad model source %r" % (s,))
        sats = [x for x in load.tle_file(s["tle"]) if x.model.satnum == int(s["norad"])]
        if not sats:
            raise ValueError(
                "%s: norad %s not in %s" % (s["name"], s["norad"], s["tle"])
            )
        s["sat"] = sats[0]
        s["fids"] = [fid_range(lo, hi) for lo, hi in s["bands_mhz"]]
        s["resp"] = {}
        if s.get("response"):
            tab = np.load(s["response"])
            for k in tab.files:
                if k.startswith("g_"):
                    fid = int(k[2:])
                    s["resp"][fid] = (
                        np.asarray(tab["los_%d" % fid], float),
                        np.asarray(tab[k], complex),
                    )
    return src


def enu(sat, t):
    """ENU unit lines of sight of `sat` at the unix times `t` ([n][3])."""
    from skyfield.api import load, wgs84

    ts = load.timescale()
    site = wgs84.latlon(gp.SITE["lat"], gp.SITE["lon"], elevation_m=gp.SITE["h"])
    alt, az, _ = (sat - site).at(gp.ts_unix(ts, t)).altaz()
    e, a = np.radians(alt.degrees), np.radians(az.degrees)
    return np.stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)], -1)


def response(los_tab, g_tab, los):
    """The phase-aligned mean of the K table entries nearest `los`, scaled to unit rms; None
    when the nearest is more than MAX_DEG away."""
    ang = np.degrees(np.arccos(np.clip(los_tab @ los, -1.0, 1.0)))
    j = np.argsort(ang)[:K]
    if ang[j[0]] > MAX_DEG:
        return None
    acc = g_tab[j[0]].copy()
    for i in j[1:]:
        c = np.vdot(acc, g_tab[i])
        acc += g_tab[i] * np.conj(c) / max(abs(c), 1e-30)
    return acc / max(np.sqrt(np.mean(np.abs(acc) ** 2)), 1e-30)


def listing(t, sources):
    """This instant's set_lanes "model" items: per source above the horizon, one per channel
    with a learned response and one for the rest of its bands."""
    out = []
    for s in sources:
        los, los1 = enu(s["sat"], [t, t + 1.0])
        if los[2] <= 0.0:
            continue
        base = {
            "name": s["name"],
            "t_utc": t,
            "los": [float(x) for x in los],
            "los_rate": [float(x) for x in los1 - los],
        }
        learned = set()
        for fid, (lt, gt) in sorted(s["resp"].items()):
            if not any(lo <= fid <= hi for lo, hi in s["fids"]):
                continue
            g = response(lt, gt, los)
            if g is None:
                continue
            learned.add(fid)
            out.append(
                dict(
                    base,
                    fids=[[fid, fid]],
                    g=[[round(float(x.real), 4), round(float(x.imag), 4)] for x in g],
                )
            )
        rest = []
        for lo, hi in s["fids"]:
            f = lo
            while f <= hi:
                if f in learned:
                    f += 1
                    continue
                g0 = f
                while f <= hi and f not in learned:
                    f += 1
                rest.append([g0, f - 1])
        if rest:
            out.append(dict(base, fids=rest))
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("sources", help="JSON source list")
    ap.add_argument("--t", type=float, default=None, help="unix time (default now)")
    a = ap.parse_args()
    import time

    t = time.time() if a.t is None else a.t
    for it in listing(t, load_sources(a.sources)):
        el = math.degrees(math.asin(it["los"][2]))
        print(
            "%-12s el %5.1f  fids %s%s"
            % (
                it["name"],
                el,
                ",".join("%d-%d" % tuple(r) for r in it["fids"]),
                "  (learned response)" if "g" in it else "",
            )
        )


if __name__ == "__main__":
    main()
