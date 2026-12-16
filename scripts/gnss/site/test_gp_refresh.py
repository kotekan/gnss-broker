#!/home/kvand/gnss/venv/bin/python3
"""gp_refresh.py: a good body writes the latest and a dated copy, an identical one writes no
dated copy, a bad body, a failed fetch or an active catalogue with less than half the latest's
objects keeps the latest copy (exit 1), and a latest copy younger than GP_MIN_AGE_S is not
fetched again. Nothing reaches CelesTrak: fetch is replaced."""
import fnmatch
import importlib.util
import os
import re
import shutil
import sys
import tempfile
import time
import unittest

TMP = tempfile.mkdtemp(prefix="gp_refresh_test_")
os.environ["GP_DIR"] = os.path.join(TMP, "gp")
os.environ["GP_LOG"] = os.path.join(TMP, "log")
os.environ.pop("GP_QUERIES", None)
os.environ["ORBIT_ARCHIVE_ROOT"] = os.path.join(TMP, "archive")
os.environ["ORBIT_ARCHIVE_LOG"] = os.path.join(TMP, "archive_log")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gp_refresh as gp  # noqa: E402
import orbit_archive as oa  # noqa: E402

# Rows of CelesTrak's FORMAT=csv bodies of 2026-12-16 01:45Z, CRLF as served.
HEADER = (
    b"OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,RA_OF_ASC_NODE,"
    b"ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,CLASSIFICATION_TYPE,NORAD_CAT_ID,"
    b"ELEMENT_SET_NO,REV_AT_EPOCH,BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT\r\n"
)
ACTIVE = [
    b"CALSPHERE 1,1964-063C,2026-12-15T13:55:41.058912,13.76797730,.00280571,90.2244,"
    b"75.9972,105.2544,321.9512,0,U,900,999,9638,.45584543E-3,.459E-5,0\r\n",
    b"CALSPHERE 2,1964-063E,2026-12-15T14:26:48.259680,13.52912547,.00203282,90.2374,"
    b"80.0799,63.8304,3.6074,0,U,902,999,88079,.81982651E-4,.63E-6,0\r\n",
    b"NAVSTAR 43 (USA 132),1997-035A,2026-12-15T04:27:38.136384,2.00565014,.0106923,"
    b"56.1039,91.5005,59.4841,301.5723,0,U,24876,999,21558,0,.9E-7,0\r\n",
    b"ISS (ZARYA),1998-067A,2026-12-15T12:22:07.478112,15.49884282,.0007068,51.6314,"
    b"122.6539,131.5705,228.5891,0,U,25544,999,59986,.10785E-3,.5681E-4,0\r\n",
]
LAST30 = [
    b"GUOWANG 31 OBJECT A,2026-284A,2026-12-15T08:36:18.344160,13.92824259,.00086099,"
    b"49.9977,139.3970,230.9306,129.0828,0,U,101668,999,15,-.1212346E-3,-.305E-5,0\r\n",
    b"GUOWANG 31 OBJECT B,2026-284B,2026-12-15T05:09:52.576704,13.92596155,.00097982,"
    b"50.0027,139.9817,231.2504,128.7521,0,U,101669,999,13,.302473E-6,-.147E-5,0\r\n",
    b"CZ-12 R/B,2026-284K,2026-12-15T15:03:42.361632,14.12489352,.0079644,49.9902,"
    b"138.1555,119.8337,241.0518,0,U,101677,999,19,.25533053E-1,.49077E-3,0\r\n",
]
ACTIVE_URL = gp.URL % "GROUP=active"
LAST30_URL = gp.URL % "GROUP=last-30-days"
HOUR = 3600.0
DATED = re.compile(r"^gp_(active|last30)_\d{8}T\d{6}Z\.csv$")


def body(rows, header=HEADER):
    return header + b"".join(rows)


class GpRefresh(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(gp.DIR, ignore_errors=True)
        if os.path.exists(gp.LOG):
            os.unlink(gp.LOG)
        gp.MIN_AGE_S = 0.0
        self.served = {ACTIVE_URL: body(ACTIVE), LAST30_URL: body(LAST30)}
        self.urls = []

        def fetch(url):
            self.urls.append(url)
            answer = self.served[url]
            if isinstance(answer, Exception):
                raise answer
            return answer

        gp.fetch = fetch

    def files(self):
        return sorted(os.listdir(gp.DIR)) if os.path.isdir(gp.DIR) else []

    def dated(self, name):
        return [f for f in self.files() if f.startswith("gp_%s_2" % name)]

    def latest(self, name):
        with open(os.path.join(gp.DIR, "gp_%s_latest.csv" % name), "rb") as f:
            return f.read()

    def run_main(self):
        rc = gp.main()
        with open(gp.LOG) as f:
            log = f.read().splitlines()
        os.unlink(gp.LOG)
        return rc, log

    def test_good_bodies_write_the_latest_and_a_dated_copy(self):
        rc, log = self.run_main()
        self.assertEqual(rc, 0, log)
        self.assertEqual(self.urls, [ACTIVE_URL, LAST30_URL])
        self.assertEqual(len(log), 1, log)
        self.assertIn(
            "gp_refresh: active updated (4 objects, was 0) -> gp_active_", log[0]
        )
        self.assertIn("; last30 updated (3 objects, was 0) -> gp_last30_", log[0])
        self.assertEqual(self.latest("active"), body(ACTIVE))
        self.assertEqual(self.latest("last30"), body(LAST30))
        for name in ("active", "last30"):
            (d,) = self.dated(name)
            self.assertRegex(d, DATED)
            with open(os.path.join(gp.DIR, d), "rb") as f:
                self.assertEqual(f.read(), self.latest(name))
        self.assertEqual(len(self.files()), 4, self.files())

    def test_identical_body_writes_no_dated_copy(self):
        t0 = time.time()
        self.assertTrue(gp.refresh("active", "GROUP=active", t0)[0])
        ok, note = gp.refresh("active", "GROUP=active", t0 + HOUR)
        self.assertTrue(ok and "active unchanged (4 objects)" in note, note)
        self.assertEqual(len(self.dated("active")), 1)
        latest = os.path.join(gp.DIR, "gp_active_latest.csv")
        self.assertAlmostEqual(os.path.getmtime(latest), t0 + HOUR, places=3)
        # A decayed object is not a failure: a changed body is a new dated copy.
        self.served[ACTIVE_URL] = body(ACTIVE[:3])
        ok, note = gp.refresh("active", "GROUP=active", t0 + 2 * HOUR)
        self.assertTrue(ok and "updated (3 objects, was 4)" in note, note)
        self.assertEqual(len(self.dated("active")), 2)
        self.assertEqual(self.latest("active"), body(ACTIVE[:3]))

    def test_bad_bodies_keep_the_latest(self):
        self.assertEqual(self.run_main()[0], 0)
        before = self.files()
        good = body(ACTIVE)
        for bad, why in (
            (b"<html><body>403 Forbidden</body></html>\n", "not OMM CSV"),
            (b"No GP data found\r\n", "not OMM CSV"),
            (good[: good.index(b"ISS (ZARYA)") + 40], "cut off"),
            (good[:-2], "cut off"),
            (body(ACTIVE[:3]) + ACTIVE[3][:40] + b"\r\n", "row 4 is not whole"),
            (body(ACTIVE[:1]) + ACTIVE[1].replace(b",0\r\n", b",0,7\r\n"), "not whole"),
            (body([]), "no objects"),
            (body(ACTIVE, HEADER.replace(b"BSTAR,", b"")), "no BSTAR"),
            (body([ACTIVE[0].replace(b".00280571", b"1.5")]), "sgp4 error"),
            (body([ACTIVE[0].replace(b"2026-12-15T", b"2026-12-15 ")]), "initialize"),
            (b"\xff\xfe" + good, "not text"),
            (OSError("HTTP Error 403: Forbidden"), "403"),
        ):
            self.served[ACTIVE_URL] = bad
            rc, log = self.run_main()
            self.assertEqual(rc, 1, why)
            self.assertEqual(len(log), 1, log)
            self.assertIn("active FAILED (", log[0])
            self.assertIn(why, log[0])
            self.assertIn("kept the latest copy", log[0])
            self.assertIn("last30 unchanged", log[0])
            self.assertEqual(self.latest("active"), good, why)
            self.assertEqual(self.files(), before, why)

    def test_active_below_half_keeps_the_latest(self):
        self.assertTrue(gp.refresh("active", "GROUP=active", time.time())[0])
        self.assertTrue(gp.refresh("last30", "GROUP=last-30-days", time.time())[0])
        self.served[ACTIVE_URL] = body(ACTIVE[:1])
        rc, log = self.run_main()
        self.assertEqual(rc, 1)
        self.assertIn(
            "active FAILED (1 objects, the latest copy has 4), kept the latest copy",
            log[0],
        )
        self.assertEqual(self.latest("active"), body(ACTIVE))
        # Half is enough, and last-30-days may thin out to one object.
        self.served[ACTIVE_URL] = body(ACTIVE[:2])
        self.served[LAST30_URL] = body(LAST30[:1])
        rc, log = self.run_main()
        self.assertEqual(rc, 0, log)
        self.assertIn("active updated (2 objects, was 4)", log[0])
        self.assertIn("last30 updated (1 objects, was 3)", log[0])

    def test_fresh_latest_is_not_fetched(self):
        gp.MIN_AGE_S = 20 * HOUR
        self.assertEqual(self.run_main()[0], 0)
        self.assertEqual(len(self.urls), 2)
        latest = os.path.join(gp.DIR, "gp_active_latest.csv")
        t = time.time() - 19 * HOUR
        os.utime(latest, (t, t))
        rc, log = self.run_main()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.urls), 2, self.urls)
        self.assertIn("active fresh (19.0 h, 4 objects)", log[0])
        self.assertIn("last30 fresh (0.0 h, 3 objects)", log[0])
        t = time.time() - 21 * HOUR
        os.utime(latest, (t, t))
        rc, log = self.run_main()
        self.assertEqual(self.urls[2:], [ACTIVE_URL])
        self.assertIn("active unchanged (4 objects)", log[0])
        self.assertLess(time.time() - os.path.getmtime(latest), 60)

    def test_queries(self):
        self.assertEqual(
            gp.QUERIES, [("active", "GROUP=active"), ("last30", "GROUP=last-30-days")]
        )
        self.assertEqual(
            gp.parse_queries("active=GROUP=active;gw31=INTDES=2026-284;"),
            [("active", "GROUP=active"), ("gw31", "INTDES=2026-284")],
        )
        for bad in ("", "active", "a_b=GROUP=x", "a=GROUP=x y", "a=X=1;a=X=2"):
            with self.assertRaises(ValueError, msg=bad):
                gp.parse_queries(bad)

    def test_the_archive_takes_the_dated_copies_only(self):
        base, globs, cadence = oa.SOURCES["gp-celestrak"][:3]
        saved = os.environ.pop("GP_DIR")
        try:
            spec = importlib.util.spec_from_file_location("gp_default", gp.__file__)
            default = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(default)
        finally:
            os.environ["GP_DIR"] = saved
        self.assertEqual(default.DIR, base)
        self.assertEqual(base, os.path.expanduser("~/.cache/celestrak_gp"))
        self.assertEqual(cadence, oa.SOURCES["tle-guowang"][2])
        self.assertEqual(self.run_main()[0], 0)
        taken = [f for f in self.files() if any(fnmatch.fnmatch(f, g) for g in globs)]
        self.assertEqual(taken, self.dated("active") + self.dated("last30"))
        self.assertEqual(len(taken), 2)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
