#!/usr/bin/env python3
"""gnss_rec_dirs: the directions against the orbit code, and what happens when a source fails.

High satellites from the recorded nav files in scripts/gnss/fixtures, GuoWang from made-up tables:
circular orbits 1100 km up that pass over the site.

    /home/kvand/gnss/venv/bin/python test_gnss_rec_dirs.py
"""

import json
import math
import os
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
import warnings

import numpy as np

import gnss_ephemeris as ge
import gnss_rec_dirs as rd
import kotekan_src

SITE = (49.3199845, -119.62262691, 528.4)
FIX = os.path.join(rd.HERE, "..", "..", "..", "scripts", "gnss", "fixtures")
CYCLE = 299792458.0 / 1202.025e6 / 74.0  # rad: one cycle over 74 m at 1202 MHz
W = 7.2921151467e-5


def setUpModule():
    rd._log = lambda msg: None


def nav(name):
    """(path, the middle of its records in unix time)."""
    p = os.path.join(FIX, name)
    toe = [e["toe_gpst"] for v in ge.parse_rinex_nav(p).values() for e in v]
    mid = sorted(toe)[len(toe) // 2]
    return p, float(int(mid)) + ge.GPS_EPOCH.timestamp() - ge.GPS_UTC_LEAP


def record(prn, catnum, t_over, t0, t1, tilt=0.0, **more):
    """A table record: a circular orbit, `tilt` rad beside the site's zenith at unix t_over."""
    up = np.array(ge._ecef_of_llh(*SITE))
    up /= np.linalg.norm(up)
    side = np.cross(up, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    a = math.cos(tilt) * up + math.sin(tilt) * side
    b = np.cross(side, a)
    r, n = 7.471e6, math.sqrt(3.986e14 / 7.471e6**3)
    pos, vel = [], []
    for k in range(int((t1 - t0) / 10.0) + 1):
        s = t0 + 10.0 * k - t_over
        p = r * (math.cos(n * s) * a + math.sin(n * s) * b)
        v = r * n * (math.cos(n * s) * b - math.sin(n * s) * a)
        v = v - np.cross([0.0, 0.0, W], p)
        c, q = math.cos(W * s), math.sin(W * s)
        turn = np.array([[c, q, 0.0], [-q, c, 0.0], [0.0, 0.0, 1.0]])
        pos.append((turn @ p).tolist())
        vel.append((turn @ v).tolist())
    g = lambda t: t - ge.GPS_EPOCH.timestamp() + ge.GPS_UTC_LEAP  # noqa: E731
    return dict(
        dict(prn=prn, catnum=catnum, name="S%d" % catnum, clk_s=0.0, dt=10.0),
        t0_gpst=g(t0),
        t1_gpst=g(t0 + 10.0 * (len(pos) - 1)),
        toe_gpst=g(t_over),
        pos=pos,
        vel=vel,
        **more,
    )


class Base(unittest.TestCase):
    T = 1.8e9

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="rec_dirs-")
        self.addCleanup(shutil.rmtree, self.dir)
        self.mtime = self.T

    def path(self, name):
        return os.path.join(self.dir, name)

    def put(self, name, records=None, raw=None):
        """A table file (or raw text) at `name`, with a new mtime each time."""
        self.mtime += 1.0
        with open(self.path(name), "w") as f:
            f.write(json.dumps({"records": records}) if raw is None else raw)
        os.utime(self.path(name), (self.mtime, self.mtime))

    def leo(self, *names):
        return rd.Grid(
            [
                rd.Source(
                    n,
                    lambda n=n: [self.path(n)],
                    rd.load_table("W"),
                    rd.STALE_TABLE_S,
                )
                for n in names
            ],
            rd.LEO_S,
        )

    def high(self, *paths):
        return rd.Grid(
            [rd.Source("broadcast", lambda: list(paths), rd.load_broadcast, 7200.0)],
            rd.HIGH_S,
        )

    def table(self, d, now, *span):
        rd.write(self.path("dirs.bin"), d.build(now, *span))
        return rd.Table(self.path("dirs.bin"))

    def states(self, t):
        return [s["state"].split(":")[0] for s in t.text["sources"]]


class Directions(Base):
    def against_predict(self, name, systems, limit):
        path, t = nav(name)
        d = rd.Directions(SITE, [self.high(path)])
        tab = self.table(d, t)
        seen = set()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eph = rd.load_broadcast([path])
            for x in np.linspace(t - 299.0, t + 299.0, 23):
                want = ge.predict_all(
                    eph, *SITE, float(x), -90.0, rd.MAX_AGE_S, health_gate=False
                )
                want_1s = ge.predict_all(
                    eph, *SITE, float(x) + 1.0, -90.0, rd.MAX_AGE_S, health_gate=False
                )
                for (sy, prn), v in want.items():
                    got = tab.at(sy, prn, x)
                    u, u1 = (self.unit(r[(sy, prn)]) for r in (want, want_1s))
                    self.assertLess(np.linalg.norm(got["u"] - u), limit, (sy, prn))
                    self.assertLess(np.linalg.norm(got["rate"] - (u1 - u)), 1e-6)
                    self.assertAlmostEqual(np.linalg.norm(got["u"]), 1.0, 12)
                    seen.add(sy)
        self.assertEqual(seen, set(systems))
        return tab, t

    def unit(self, v):
        el, az = math.radians(v["el"]), math.radians(v["az"])
        return np.array(
            [math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)]
        )

    def test_galileo(self):
        self.against_predict("brdc_gal_e14_20261031.rnx", "E", 1e-3 * CYCLE)

    def test_sbas(self):
        self.against_predict("brdc_sbas_20261212.rnx", "S", 1e-3 * CYCLE)

    def test_qzss_and_its_l6e_numbers(self):
        tab, t = self.against_predict("brdc_qzss_20261125.rnx", "J", 1e-3 * CYCLE)
        prns = sorted(set(tab.tracks["prn"].tolist()))
        for p in [p for p in prns if p < 203]:
            self.assertEqual(
                tab.at("J", p, t)["u"].tolist(), tab.at("J", p + 10, t)["u"].tolist()
            )

    def test_guowang(self):
        """The fastest pass, over the zenith, between the table's points."""
        T = self.T
        rec = record(600, 67244, T, T - 400, T + 400, source="nav")
        self.put("gw", [rec])
        d = rd.Directions(SITE, [self.leo("gw")])
        tab = self.table(d, T)
        eph = rd.load_table("W")([self.path("gw")])
        worst = 0.0
        for x in np.linspace(T - 299.7, T + 299.7, 301):
            got = tab.at("W", 600, x)
            v = ge.predict_all(eph, *SITE, float(x), -90.0)[("W", (600, 67244))]
            worst = max(worst, np.linalg.norm(got["u"] - self.unit(v)))
            self.assertEqual((got["catnum"], got["src"]), (67244, 1))
        self.assertLess(worst, 1e-3 * CYCLE)
        self.assertGreater(tab.at("W", 600, T)["u"][2], 0.9999)
        self.assertAlmostEqual(np.linalg.norm(tab.at("W", 600, T)["rate"]), 6.6e-3, 3)

    def test_the_span(self):
        T = self.T
        self.put("gw", [record(600, 1, T, T - 900, T + 900)])
        tab = self.table(rd.Directions(SITE, [self.leo("gw")]), T + 0.4)
        for x, there in ((-299.6, 1), (300.4, 1), (-302, 0), (303, 0)):
            self.assertEqual(tab.at("W", 600, T + x) is not None, bool(there), x)
        self.assertIsNone(tab.at("W", 601, T))
        self.assertIsNone(tab.at("X", 600, T))
        tab = self.table(rd.Directions(SITE, [self.leo("gw")]), T, T - 800, T - 700)
        self.assertIsNotNone(tab.at("W", 600, T - 750))
        self.assertIsNone(tab.at("W", 600, T))

    def test_two_satellites_on_one_code(self):
        T = self.T
        low = record(7, 111, T, T - 400, T + 400, tilt=0.12)
        top = record(7, 222, T, T - 400, T - 5, tilt=0.02, source="own")
        self.put("gw", [low, top])
        tab = self.table(rd.Directions(SITE, [self.leo("gw")]), T)
        a, b = tab.at("W", 7, T - 60), tab.at("W", 7, T + 60)
        self.assertEqual((a["catnum"], a["src"]), (222, 3))
        self.assertEqual((b["catnum"], b["src"]), (111, 4))
        self.assertEqual(tab.text["satellites"], {"W": 2})

    def test_beidou_geo_left_out(self):
        rec = [ge.EphRecords([{}])]
        parse, ge.parse_rinex_nav = (
            ge.parse_rinex_nav,
            lambda p: {("C", n): rec for n in (1, 5, 6, 58, 59, 63)},
        )
        try:
            self.assertEqual(sorted(rd.load_broadcast([])), [("C", 6), ("C", 58)])
        finally:
            ge.parse_rinex_nav = parse


class Failures(Base):
    def test_no_source_at_all_then_one(self):
        d = rd.Directions(SITE, [self.high(self.path("none")), self.leo("gw")])
        tab = self.table(d, self.T)
        self.assertEqual((len(tab.tracks), self.states(tab)), (0, ["missing"] * 2))
        self.put("gw", [record(600, 1, self.T, self.T - 400, self.T + 400)])
        tab = self.table(d, self.T + 10)
        self.assertEqual(self.states(tab), ["missing", "ok"])
        self.assertIsNotNone(tab.at("W", 600, self.T))

    def test_a_bad_file_leaves_the_last_records(self):
        T = self.T
        self.put("gw", [record(600, 1, T, T - 900, T + 900)])
        d = rd.Directions(SITE, [self.leo("gw")])
        first = self.table(d, T).at("W", 600, T + 100)["u"].tolist()
        broken = record(601, 2, T, T - 400, T + 400)
        del broken["vel"][3:]
        for raw in ("", "{", '{"records": []}', '{"records": [{"prn": "x"}]}'):
            self.put("gw", raw=raw)
            tab = self.table(d, T + 60)
            self.assertEqual(self.states(tab), ["unreadable"], raw)
            self.assertEqual(tab.at("W", 600, T + 100)["u"].tolist(), first)
            self.assertIsNotNone(tab.at("W", 600, T + 350))
        self.put("gw", [record(600, 1, T, T - 900, T + 900), broken])
        self.assertEqual(self.states(self.table(d, T + 60)), ["unreadable"])
        os.unlink(self.path("gw"))
        tab = self.table(d, T + 70)
        self.assertEqual(self.states(tab), ["missing"])
        self.assertIsNotNone(tab.at("W", 600, T + 360))
        # The records' own end is the end: no direction is made up after it.
        tab = self.table(d, T + 800)
        self.assertIsNotNone(tab.at("W", 600, T + 899))
        self.assertIsNone(tab.at("W", 600, T + 912))
        self.assertEqual(len(self.table(d, T + 1300).tracks), 0)

    def test_one_bad_source_does_not_stop_the_others(self):
        T = self.T
        self.put("gw", [record(600, 1, T, T - 900, T + 900)])
        d = rd.Directions(SITE, [self.leo("gw"), self.leo("gw")])
        d.grids[0].sources[0].predict = lambda *a: 1 / 0
        tab = self.table(d, T)
        self.assertIsNotNone(tab.at("W", 600, T))
        self.assertIn("ZeroDivision", tab.text["sources"][0]["error"])
        self.assertIsNone(tab.text["sources"][1]["error"])

    def test_after_an_error_the_new_records_are_used(self):
        T = self.T
        self.put("gw", [record(600, 1, T, T - 900, T + 900)])
        d = rd.Directions(SITE, [self.leo("gw")])
        old = self.table(d, T).at("W", 600, T + 100)
        self.put("gw", [record(600, 2, T + 1, T - 900, T + 900)])
        s = d.grids[0].sources[0]
        s.predict = lambda *a: 1 / 0
        self.assertEqual(self.table(d, T + 10).at("W", 600, T + 100)["catnum"], 1)
        del s.predict
        new = self.table(d, T + 20).at("W", 600, T + 100)
        self.assertEqual(new["catnum"], 2)
        self.assertGreater(np.linalg.norm(new["u"] - old["u"]), 1e-4)

    def test_no_direction_in_a_gap(self):
        T = self.T
        recs = [
            record(600, 1, T, a, b) for a, b in ((T - 400, T - 50), (T + 50, T + 400))
        ]
        self.put("gw", recs)
        tab = self.table(rd.Directions(SITE, [self.leo("gw")]), T)
        self.assertEqual(len(tab.tracks), 2)
        for x, there in ((-41, 1), (-38, 0), (0, 0), (48, 0), (51, 1)):
            self.assertEqual(tab.at("W", 600, T + x) is not None, bool(there), x)

    def test_the_seconds_between_two_records(self):
        """A decoded arc starts 4 s after the record before it ends: neither a hole nor the
        elements' direction."""
        T = self.T
        whole = record(600, 1, T, T - 400, T + 400, source="nav")
        self.put("whole", [whole])
        self.put(
            "gw",
            [
                record(600, 1, T, T - 400, T - 10, source="own"),
                record(600, 1, T, T - 6, T + 400, source="nav"),
            ],
        )
        self.put("tle", [record(600, 1, T + 2, T - 400, T + 400)])
        tab = self.table(rd.Directions(SITE, [self.leo("gw", "tle")]), T)
        true = self.table(rd.Directions(SITE, [self.leo("whole")]), T)
        self.assertEqual(len(tab.tracks), 1)
        for x in np.linspace(T - 20, T, 41):
            got = tab.at("W", 600, x)
            self.assertIn(got["src"], (1, 3))
            off = np.linalg.norm(got["u"] - true.at("W", 600, x)["u"])
            self.assertLess(off, 1e-4 * CYCLE)

    def test_the_second_file_fills_the_first(self):
        T = self.T
        self.put("nav", [record(600, 1, T, T - 400, T + 90, source="nav")])
        self.put(
            "tle",
            [
                record(600, 1, T + 0.5, T - 900, T + 900),
                record(8, 2, T, T - 900, T + 900),
            ],
        )
        d = rd.Directions(SITE, [self.leo("nav", "tle")])
        tab = self.table(d, T)
        self.assertEqual(tab.at("W", 600, T)["src"], 1)
        self.assertEqual(tab.at("W", 600, T + 200)["src"], 4)
        self.assertEqual(tab.at("W", 8, T)["src"], 4)
        self.assertEqual(len(tab.tracks), 2)  # no gap where the source changes
        os.unlink(self.path("nav"))
        d = rd.Directions(SITE, [self.leo("nav", "tle")])
        tab = self.table(d, T)
        self.assertEqual(tab.at("W", 600, T)["src"], 4)
        self.assertEqual(self.states(tab), ["missing", "ok"])

    def test_the_past_stays(self):
        """A new file starts at its own time: what was known before it is kept, the future it
        no longer has is not. Where both have a time, the new file is right."""
        T = self.T
        self.put(
            "gw",
            [
                record(600, 1, T, T - 900, T + 900),
                record(8, 2, T, T - 900, T + 900),
            ],
        )
        d = rd.Directions(SITE, [self.leo("gw")])
        before = self.table(d, T).at("W", 600, T - 200)["u"].tolist()
        self.put("gw", [record(600, 1, T, T - 30, T + 900)])
        tab = self.table(d, T + 10)
        self.assertEqual(tab.at("W", 600, T - 200)["u"].tolist(), before)
        self.assertIsNotNone(tab.at("W", 8, T + 9))
        self.assertIsNone(tab.at("W", 8, T + 60))
        self.put("gw", [record(600, 1, T + 1, T - 30, T + 900)])
        moved = self.table(d, T + 20)
        for x in (0, 100):
            u, v = (t.at("W", 600, T + x)["u"] for t in (tab, moved))
            self.assertGreater(np.linalg.norm(u - v), 1e-4)
        self.assertIsNone(self.table(d, T + 400).at("W", 8, T + 9))

    def test_stale_and_too_old(self):
        path, t = nav("brdc_qzss_20261125.rnx")
        local = self.path("nav.rnx")
        shutil.copy(path, local)
        last = max(e["toe_gpst"] for v in ge.parse_rinex_nav(local).values() for e in v)
        last += ge.GPS_EPOCH.timestamp() - ge.GPS_UTC_LEAP
        os.utime(local, (last, last))
        d = rd.Directions(SITE, [self.high(local)])
        tab = self.table(d, last + 5 * 3600.0)
        self.assertEqual(self.states(tab), ["stale"])
        self.assertGreater(len(tab.tracks), 0)
        tab = self.table(d, last + rd.MAX_AGE_S - 100)
        self.assertEqual(len(tab.tracks[tab.tracks["n"] < 60]), len(tab.tracks))
        self.assertEqual(len(self.table(d, last + rd.MAX_AGE_S + 400).tracks), 0)


class File(Base):
    def test_a_torn_file_is_refused(self):
        self.put("gw", [record(600, 1, self.T, self.T - 400, self.T + 400)])
        self.table(rd.Directions(SITE, [self.leo("gw")]), self.T)
        with open(self.path("dirs.bin"), "rb") as f:
            good = f.read()
        for bad in (b"", good[:50], good[:-1], good + b"x", b"X" + good[1:]):
            with open(self.path("bad"), "wb") as f:
                f.write(bad)
            with self.assertRaises(ValueError):
                rd.Table(self.path("bad"))
        self.assertEqual(sorted(os.listdir(self.dir)), ["bad", "dirs.bin", "gw"])

    def test_a_failed_write_leaves_the_old_file(self):
        rd.write(self.path("f"), b"old")
        with self.assertRaises(TypeError):
            rd.write(self.path("f"), "not bytes")
        with open(self.path("f"), "rb") as f:
            self.assertEqual(f.read(), b"old")
        self.assertEqual(os.listdir(self.dir), ["f"])

    def test_a_copy_of_the_element_model(self):
        """A new file is copied whole; one that is gone or damaged leaves the last copy."""
        src, to = self.path("model"), self.path("local/model.json")
        said, times = [], iter(range(9))

        def look(text=None):
            if text is not None:
                rd.write(src, text)
                # Two files of one size within a clock tick look the same.
                os.utime(src, (0, next(times)))
            with unittest.mock.patch.object(rd, "_log", said.append):
                c.look()
            if not os.path.exists(to):
                return None
            with open(to, "rb") as f:
                return f.read()

        c = rd.Copy(src, to)
        self.assertIsNone(look())
        self.assertEqual(look(b'{"a": 1}'), b'{"a": 1}')
        before = os.stat(to).st_ino
        look()
        self.assertEqual(os.stat(to).st_ino, before)  # not written again
        self.assertEqual(look(b'{"a": 2'), b'{"a": 1}')
        look()
        self.assertEqual(look(b'{"a": 3}'), b'{"a": 3}')
        os.unlink(src)
        self.assertEqual(look(), b'{"a": 3}')
        os.unlink(to)
        self.assertEqual(look(b'{"a": 3}'), b'{"a": 3}')
        self.assertEqual(
            ["not copied" in s for s in said],
            [True, False, True, False, True, False],
            said,
        )

    def test_the_configured_sources(self):
        site, grids = rd.sources()
        self.assertEqual(len(site), 3)
        names = [[s.name for s in g.sources] for g in grids]
        self.assertEqual(names[0], ["broadcast"])
        self.assertEqual([n[0][0] for n in names[1:]], ["W", "X"])
        self.assertTrue(all(len(n) == 2 for n in names[1:]), names)
        self.assertEqual([g.dt for g in grids], [10.0, 1.0, 1.0])

    def test_the_cpp_reader(self):
        """kotekan's gnssRecDirs.hpp gives this module's answers, to rounding."""
        hpp = kotekan_src.SRC and kotekan_src.gnss_cpp("gnssRecDirs.hpp")
        if not hpp or not os.path.exists(hpp):
            self.skipTest("this kotekan tree has no gnssRecDirs.hpp")
        cxx = shutil.which("g++")
        if cxx is None:
            if os.environ.get("GNSS_REQUIRE_CXX"):
                self.fail("no g++")
            self.skipTest("no g++")
        path, T = nav("brdc_qzss_20261125.rnx")
        self.put(
            "gw",
            [
                record(7, 111, T, T - 200, T + 400, tilt=0.12),
                record(7, 222, T, T - 400, T, tilt=0.02, source="own"),
            ],
        )
        tab = self.table(rd.Directions(SITE, [self.high(path), self.leo("gw")]), T)
        sats = {(k["sys"].decode(), int(k["prn"])) for k in tab.tracks}
        self.assertGreater(len(sats), 2)
        src = self.path("main.cpp")
        with open(src, "w") as f:
            f.write(
                '#include "gnssRecDirs.hpp"\n#include <cstdio>\n#include <cstdlib>\n'
                "int main(int, char** v) {\n"
                "    gnss::RecDirFile f(v[1]);\n"
                "    auto t = f.get();\n"
                '    if (!t) { std::printf("%s\\n", f.problem().c_str()); return 1; }\n'
                '    std::printf("%lld\\n", (long long)t->head().id);\n'
                "    char s; int p; double x; gnss::RecDirection d;\n"
                '    while (std::scanf(" %c %d %lf", &s, &p, &x) == 3)\n'
                "        if (t->at(s, p, x, d))\n"
                '            std::printf("%.17g %.17g %.17g %.17g %.17g %.17g %d %u\\n",\n'
                "                        d.u[0], d.u[1], d.u[2], d.rate[0], d.rate[1],\n"
                "                        d.rate[2], d.catnum, d.src);\n"
                '        else std::printf("none\\n");\n'
                "}\n"
            )
        exe = self.path("main")
        subprocess.run(
            [cxx, "-std=c++17", "-O1", "-Wall", "-Werror"]
            + ["-I", os.path.dirname(hpp), src, "-o", exe],
            check=True,
        )
        asked = [
            (sy, prn, x)
            for sy, prn in sorted(sats) + [("G", 1)]
            for x in np.linspace(T - 310, T + 310, 97).tolist()
        ]
        out = subprocess.run(
            [exe, self.path("dirs.bin")],
            input="\n".join("%s %d %.17g" % q for q in asked),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        self.assertEqual(int(out[0]), tab.id)
        self.assertEqual(len(out), len(asked) + 1)
        n = 0
        for q, line in zip(asked, out[1:]):
            want = tab.at(*q)
            self.assertEqual(line == "none", want is None, q)
            if want is None:
                continue
            got = line.split()
            np.testing.assert_allclose(
                [float(v) for v in got[:6]], [*want["u"], *want["rate"]], 0, 1e-15
            )
            self.assertEqual((int(got[6]), int(got[7])), (want["catnum"], want["src"]))
            n += 1
        self.assertGreater(n, 200)


if __name__ == "__main__":
    unittest.main()
