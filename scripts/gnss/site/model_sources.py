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

A group entry lists a constellation's satellites while a chain does not hold them: {"name",
"group": {"library": guowang_1202_db.json, "elements": glob of OMM or TLE files (the newest is
read), "status": the broker's <chain>/get_status URL, "mask": horizon file (optional),
"mask_margin_deg", "el_min_deg", "el_max_deg", "nodes": [node, ...] (optional)}, "bands_mhz"}.
Each cycle, every library satellite marked transmitting that is above the elevation cut (the
mask less its margin, at least el_min_deg) and below el_max_deg gets one entry, unless the
broker holds its code present and locked and it is the highest satellite carrying that code
(the broker's own choice among code-mates). el_max_deg keeps the lanes to the rise and set: a
satellite that passes high without a lock is one that is not transmitting there, and its lane
would take a strip of sky through the beam for nothing. A rising GuoWang satellite is above
CHORD's terrain for about two minutes before its first lock (12-12: median 118 s), and that
time was most of the projected 1202 MHz residual. The model lane's X-to-Y relation is not the
satellite's (the phase table is from an unpolarised source), so its effect rests on the node's
in-channel measurement, which takes the two halves as separate pointers. Without a lock list
younger than GROUP_STATUS_MAX_AGE_S the group lists nothing. "nodes" keeps the group's entries
to those nodes (lane_relay.py), for a canary.

A group with "gate" ({"on_ratio", "off_ratio", "window_s", "min_reads", "min_n", "dwell_s",
"decide", "decoy_dlm"}, each optional) projects a satellite only once the fleet sees it
transmitting in the group's bands. Its entries are named "<group>/<satellite>", each with a decoy
"<group>/<satellite>/decoy" that is never projected: the same track moved by decoy_dlm in both
direction cosines towards the zenith. The array's first grating lobes are 0.038 and 0.028 away
in direction cosine (6.3 and 8.5 m spacings at 1.25 GHz), so 0.012 puts the decoy 0.017 from
the satellite and at least 0.020 from each lobe, five or more of the array's 0.0032
resolution: it sees the same sky but neither the satellite nor its aliases. The nodes with
lane_model_measure_every measure both (GnssN2Project: the sum of z^2 outside the basis' other
lanes) and lane_relay.py feeds the fleet's sums, one read per cycle, to gate_update. A read's
ratio is the track's mean z^2 over its decoy's, when each has min_n measurements. In daylight a
decoy reads 15-100 with spikes to thousands and a track swings tenfold within seconds
(cx43 12-12 20:51Z), so a thermal error model does not hold and the decision rests on the
median of the window's ratios: with min_reads of them in the last window_s, a satellite is
projected from a median of on_ratio until it falls to off_ratio, at most once per dwell_s. It
starts unprojected. With "decide": false every listed satellite is projected and the decisions
are only kept and logged, for a passive first look.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import urllib.request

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
GROUP_COARSE_S = 15.0  # every satellite of a group is placed this often,
GROUP_NEAR_DEG = 4.0  # and each cycle those within this of the elevation cut
GROUP_ELEMENTS_S = 600.0  # the newest element file is looked for this often
GROUP_STATUS_S = 2.0  # the broker's lock list is read this often (its cycle),
GROUP_STATUS_MAX_AGE_S = 6.0  # and not used when older than this
GROUP_STATUS_TIMEOUT_S = 0.3
GATE_DEFAULTS = {
    "on_ratio": 5.0,  # projected from this median ratio of track to decoy,
    "off_ratio": 2.0,  # until it falls to this
    "window_s": 30.0,  # over the reads of the last this many seconds
    "min_reads": 20,  # with at least this many,
    "min_n": 4,  # each of at least this many measurements on track and decoy
    "dwell_s": 30.0,  # and at most one change per this many seconds
    "decide": True,  # false: project every listed satellite, keep the decisions only
    "decoy_dlm": 0.012,  # the decoy's offset in each direction cosine
}


def fid_range(lo_mhz, hi_mhz):
    return int(math.ceil(lo_mhz / CH_MHZ)), int(math.floor(hi_mhz / CH_MHZ))


def load_sources(path):
    """The source list, each with its satellite and response table ({fid: (los, g)}) loaded."""
    from skyfield.api import load

    with open(path) as fh:
        src = json.load(fh)
    for s in src:
        if "group" in s:
            if not all(k in s for k in ("name", "bands_mhz")):
                raise ValueError("bad model source %r" % (s,))
            s["fids"] = [fid_range(lo, hi) for lo, hi in s["bands_mhz"]]
            s["resp"] = {}
            s["grp"] = Group(s["group"], name=s["name"])
            continue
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


_SKY = {}


def sky():
    """(timescale, site), made once."""
    if not _SKY:
        from skyfield.api import load, wgs84

        _SKY["ts"] = load.timescale()
        _SKY["site"] = wgs84.latlon(
            gp.SITE["lat"], gp.SITE["lon"], elevation_m=gp.SITE["h"]
        )
    return _SKY["ts"], _SKY["site"]


def enu(sat, t):
    """ENU unit lines of sight of `sat` at the unix times `t` ([n][3])."""
    ts, site = sky()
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


def locked_prns(rows):
    """The codes a broker get_status holds present and locked (its noise probes left out)."""
    return {
        int(r["prn"])
        for r in rows
        if r.get("prompt_lock") and r.get("fleet_present") and not r.get("noise_probe")
    }


def el_az(los):
    """(elevation, azimuth) in degrees of an ENU unit vector."""
    return (
        math.degrees(math.asin(max(-1.0, min(1.0, float(los[2]))))),
        math.degrees(math.atan2(float(los[0]), float(los[1]))) % 360.0,
    )


def decoy_los(los, dlm):
    """The decoy's line of sight: `los` moved by `dlm` in each direction cosine towards the
    zenith."""
    e = float(los[0]) - math.copysign(dlm, float(los[0]))
    n = float(los[1]) - math.copysign(dlm, float(los[1]))
    return np.array([e, n, math.sqrt(max(0.0, 1.0 - e * e - n * n))])


class Group:
    """A library's transmitting satellites, listed while they are up and not locked."""

    def __init__(self, spec, sats=None, name=""):
        self.spec = spec
        self.name = name
        self.gate = None
        if spec.get("gate") is not None:
            self.gate = dict(GATE_DEFAULTS, **spec["gate"])
        self.on = {}  # gated: satellite -> the decision (projected when "decide")
        self.hist = {}  # gated: satellite -> [(t, ratio of the read)]
        self.since = {}  # gated: satellite -> time of its last change
        self.score = (
            {}
        )  # gated: satellite -> (median ratio or None, reads) at the last update
        self.el_min = float(spec.get("el_min_deg", 0.0))
        self.el_max = float(spec.get("el_max_deg", 90.0))
        self.margin = float(spec.get("mask_margin_deg", 1.0))
        self.nodes = sorted(spec.get("nodes") or [])
        self.mask = None
        if spec.get("mask"):
            with open(spec["mask"]) as fh:
                m = json.load(fh)
            el = np.asarray(m["el_deg"], float)
            self.mask = (
                np.asarray(m["az_deg"], float),
                np.nan_to_num(el, nan=float(np.nanmedian(el))),
            )
        self.lib = {}  # catnum -> (name, prn)
        self.lib_mtime = None
        if spec.get("library"):
            self.read_library()
        self.sats = sats or []  # [(name, prn, satellite)]
        self.elements, self.elements_t = None, -1e18
        self.near, self.near_t = [], -1e18
        self.locked, self.locked_t, self.status_t = None, -1e18, -1e18

    def cut(self, az):
        """The elevation a satellite must clear at azimuth `az`."""
        if self.mask is None:
            return self.el_min
        m = float(np.interp(az % 360.0, self.mask[0], self.mask[1], period=360.0))
        return max(self.el_min, m - self.margin)

    def read_library(self):
        """The library's transmitting satellites, when its file changed: True if they were read.
        The first read raises on a bad file; a later one keeps the last list."""
        first = self.lib_mtime is None
        try:
            mtime = os.stat(self.spec["library"]).st_mtime_ns
            if mtime == self.lib_mtime:
                return False
            with open(self.spec["library"]) as fh:
                sats = json.load(fh)["satellites"]
            lib = {
                int(v["catnum"]): (name, int(v["g2_phase"]) + 1)
                for name, v in sats.items()
                if v.get("status") == "transmitting"
                and v.get("catnum")
                and v.get("g2_phase") is not None
            }
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            if first:
                raise
            return False  # read again at the next look
        self.lib, self.lib_mtime = lib, mtime
        return True

    def load_elements(self, t):
        """The satellites of the newest element file, when it changed."""
        if t - self.elements_t < GROUP_ELEMENTS_S or not self.spec.get("elements"):
            return
        self.elements_t = t
        if self.spec.get("library") and self.read_library():
            self.elements = None  # the satellites are matched to the new library
        files = sorted(glob.glob(self.spec["elements"]), key=os.path.getmtime)
        if not files or files[-1] == self.elements:
            return
        ts, _ = sky()
        sats = []
        for x in gp.read_elements(files[-1], ts, ""):
            ent = self.lib.get(int(x.model.satnum))
            if ent:
                sats.append((ent[0], ent[1], x))
        if sats:
            self.sats, self.elements, self.near_t = sats, files[-1], -1e18

    def read_status(self, t):
        """The broker's lock list, at most every GROUP_STATUS_S."""
        if t - self.status_t < GROUP_STATUS_S or not self.spec.get("status"):
            return
        self.status_t = t
        try:
            with urllib.request.urlopen(
                self.spec["status"], timeout=GROUP_STATUS_TIMEOUT_S
            ) as r:
                self.set_locked(locked_prns(json.load(r)), t)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # the list ages out and the group lists nothing

    def set_locked(self, prns, t):
        self.locked, self.locked_t = set(prns), t

    def listing(self, t, fids):
        self.load_elements(t)
        self.read_status(t)
        if self.locked is None or t - self.locked_t > GROUP_STATUS_MAX_AGE_S:
            return []
        if t - self.near_t >= GROUP_COARSE_S:
            self.near_t, self.near = t, []
            low = (
                self.el_min
                if self.mask is None
                else max(self.el_min, float(self.mask[1].min()) - self.margin)
            )
            for ent in self.sats:
                if el_az(enu(ent[2], [t])[0])[0] > low - GROUP_NEAR_DEG:
                    self.near.append(ent)
        up, top = [], {}
        for nm, prn, sat in self.near:
            los, los1 = enu(sat, [t, t + 1.0])
            el, az = el_az(los)
            if el <= 0.0:
                continue
            if prn not in top or el > top[prn][0]:
                top[prn] = (el, nm)
            if self.cut(az) <= el <= self.el_max:
                up.append((nm, prn, los, los1))
        out = []
        for nm, prn, los, los1 in up:
            if prn in self.locked and top[prn][1] == nm:
                continue
            item = {
                "name": nm,
                "t_utc": t,
                "los": [float(x) for x in los],
                "los_rate": [float(x) for x in los1 - los],
                "fids": [list(r) for r in fids],
            }
            if self.nodes:
                item["nodes"] = self.nodes
            if self.gate is None:
                out.append(item)
                continue
            item["name"] = "%s/%s" % (self.name, nm)
            item["apply"] = self.on.setdefault(nm, False) or not self.gate["decide"]
            out.append(item)
            dl, dl1 = (decoy_los(x, self.gate["decoy_dlm"]) for x in (los, los1))
            out.append(
                dict(
                    item,
                    name=item["name"] + "/decoy",
                    los=[float(x) for x in dl],
                    los_rate=[float(x) for x in dl1 - dl],
                    apply=False,
                    decoy=True,
                )
            )
        return out

    def gate_update(self, stats, t):
        """One relay cycle's fleet sums, {entry name: (n, sum of z^2)}: each listed
        satellite's read, window, median ratio and decision. A satellite with no read for
        window_s is forgotten. Returns the changes, [(name, on, median ratio, reads)].
        """
        if self.gate is None:
            return []
        g, changed = self.gate, []
        for nm in list(self.on):
            key = "%s/%s" % (self.name, nm)
            n, z2 = stats.get(key, (0, 0.0))
            nd, zd = stats.get(key + "/decoy", (0, 0.0))
            h = self.hist.setdefault(nm, [])
            if n >= g["min_n"] and nd >= g["min_n"] and zd > 0.0:
                h.append((t, (z2 / n) / (zd / nd)))
            h[:] = [x for x in h if x[0] > t - g["window_s"]]
            self.since.setdefault(nm, t)
            if not h and t - self.since[nm] >= g["window_s"]:
                for d in (self.hist, self.on, self.score, self.since):
                    d.pop(nm, None)
                continue
            if len(h) < g["min_reads"]:
                self.score[nm] = (None, len(h))
                continue
            med = float(np.median([x[1] for x in h]))
            self.score[nm] = (med, len(h))
            was = self.on[nm]
            now = med >= g["on_ratio"] or (was and med > g["off_ratio"])
            if now != was and t - self.since[nm] >= g["dwell_s"]:
                self.on[nm], self.since[nm] = now, t
                changed.append((key, now, med, len(h)))
        return changed


def listing(t, sources):
    """This instant's set_lanes "model" items: per source above the horizon, one per channel
    with a learned response and one for the rest of its bands; per group, one per satellite
    that is up and not locked."""
    out = []
    for s in sources:
        if "grp" in s:
            out.extend(s["grp"].listing(t, s["fids"]))
            continue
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
