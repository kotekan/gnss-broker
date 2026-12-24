#!/usr/bin/env python3
"""Tests for gnss_abs_day.py and the solve of gnss_abs_gw.py.

Readiness (always run): the rules for exit 75 and exit 2, on made files.
The solve (run where the fixture is: a real day's geometry at FIXTURE on cx40, else skipped; about 2 min): data made
by gnss_abs_sim.py on that geometry: a made 10 mm error of the prior map must come back in the cells (slope > 0.8,
r > 0.7); with none made nothing may come back (|slope| < 0.1), which is the null of the first; and the made position
of the difference must be found to 2 cm.

    python3 -m unittest test_gnss_abs_day
"""
import calendar
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_abs_day as ad  # noqa: E402

FIXTURE = os.environ.get("ABS_FIXTURE", "/var/tmp/gnss-reduce/dtvtest/abs/abs_gw_1202_20261223.npz")


def piece(path, starts):
    with h5py.File(path, "w") as h:
        g = h.create_group("gw_1202/series")
        g["t"] = np.arange(1798000000.0, 1798000000.0 + len(starts))
        g["fe_utc0"] = np.array(starts, np.int64)


class Ready(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        os.makedirs(self.d.name + "/run/obs")
        self.env = dict(os.environ)
        os.environ["GNSS_STANDALONE_RUN"] = self.d.name + "/run"
        os.environ.pop("ABS_PARTIAL", None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env)
        self.d.cleanup()

    def run_day(self, day):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            rc = ad.main(["--day", day, "--out", self.d.name + "/o.h5", "--pieces", self.d.name])
        return rc, o.getvalue()

    def rows(self, day, mtime):
        p = self.d.name + "/run/obs/gw_1202_%s.jsonl" % day
        open(p, "w").write("{}\n")
        os.utime(p, (mtime, mtime))
        return p

    def test_standalone_rows(self):
        day = "20261223"
        end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
        p = self.d.name + "/run/obs/gw_1202_%s.jsonl" % day
        self.assertIn("no standalone rows", ad.standalone_ready(p, day))
        self.rows(day, end - 5)
        self.assertIn("still being written", ad.standalone_ready(p, day, now=end + 60))
        self.assertIsNone(ad.standalone_ready(p, day, now=end + 600))
        self.rows(day, end - 3600)                       # the file ends an hour before the day does
        self.assertIn("end before the day", ad.standalone_ready(p, day, now=end + 600))
        self.assertIsNone(ad.standalone_ready(p, day, now=end + 21600 + 1))   # six hours on: what there is
        os.environ["ABS_PARTIAL"] = "1"
        self.assertIsNone(ad.standalone_ready(p, day, now=end + 600))

    def test_exit_codes(self):
        day = "20261223"
        self.assertEqual(self.run_day("20991231")[0], 75)  # no standalone rows yet
        rc, o = self.run_day(day)                          # none 6 h after the day's end: given up
        self.assertEqual(rc, 2); self.assertIn("no standalone rows", o)
        self.rows(day, calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400 - 5)
        rc, o = self.run_day(day)
        self.assertEqual(rc, 75); self.assertIn("no phase pieces", o)
        piece(self.d.name + "/phase_gw_1202_%sT00.h5" % day, [7, 7, 7])
        piece(self.d.name + "/phase_gw_1202_%sT01.h5" % day, [7, 9])
        rc, o = self.run_day(day)
        self.assertEqual(rc, 2); self.assertIn("2 F-engine starts", o)
        self.assertFalse(os.path.exists(self.d.name + "/o.h5"))


@unittest.skipUnless(os.path.isfile(FIXTURE), "no real-day geometry at %s" % FIXTURE)
class Solve(unittest.TestCase):
    def test_made_error_and_null(self):
        env = dict(os.environ, ABS_PRIOR=ad.PRIOR)
        run = lambda *a: subprocess.run([sys.executable, "-B", "-W", "ignore", os.path.join(HERE, a[0])] + list(a[1:]), env=env, capture_output=True, text=True, check=True).stdout
        with tempfile.TemporaryDirectory(dir="/var/tmp") as d:
            for amp in (10, 0):
                run("gnss_abs_sim.py", d + "/s", "1", str(amp), FIXTURE)
                if amp:
                    os.rename(d + "/s_truth.npz", d + "/truth.npz")
                o = run("gnss_abs_gw.py", "--rows=" + d + "/s_0.npz", "--gold=" + ad.PRIOR, d + "/sol.npz")
                pos = [float(v) for v in re.search(r"\(east, north, up\): (\S+) (\S+) (\S+) m", o).groups()]
                c = run("gnss_abs_sim_check.py", d + "/truth.npz", d + "/sol.npz")
                slope, r = (float(v) for v in re.search(r"slope (\S+), r (\S+);", c).groups())
                if amp:
                    self.assertGreater(slope, 0.8); self.assertGreater(r, 0.7)
                else:
                    self.assertLess(abs(slope), 0.1)
                for p, q in zip(pos, (0.01, -0.57, -0.17)):
                    self.assertLess(abs(p - q), 0.02)
            # the h5 writer: attrs and the prior's sha256
            run("gnss_abs_h5.py", d + "/sol.npz", d + "/day.h5", "20261223", ad.PRIOR)
            with h5py.File(d + "/day.h5", "r") as h:
                self.assertEqual(h.attrs["version"], 1); self.assertEqual(h.attrs["day"], "20261223")
                self.assertEqual((h.attrs["program"], h.attrs["method"]), ("gnss_abs_day", "stream"))
                self.assertEqual(len(h.attrs["prior_sha256"]), 64); self.assertRegex(h.attrs["source_commit"], "^[0-9a-f]{40}$")
                self.assertIn("zeta", h["gw_1202"]); self.assertIn("rows", h["gw_1202"])
                self.assertTrue(h.attrs["solve_cells"].startswith("2 deg cells"))
            # the day product's kind of solve (no cell unknowns): same position, and the file says which kind it is
            o = run("gnss_abs_gw.py", "--rows=" + d + "/s_0.npz", "--gold=" + ad.PRIOR, "--cell=0", d + "/sol0.npz")
            pos = [float(v) for v in re.search(r"\(east, north, up\): (\S+) (\S+) (\S+) m", o).groups()]
            for p, q in zip(pos, (0.01, -0.57, -0.17)):
                self.assertLess(abs(p - q), 0.02)
            run("gnss_abs_h5.py", d + "/sol0.npz", d + "/day0.h5", "20261223", ad.PRIOR)
            with h5py.File(d + "/day0.h5", "r") as h:
                self.assertEqual(h.attrs["solve_cells"], "none"); self.assertNotIn("cell_m", h["gw_1202"])
                # the sky-binned copy: every sample is in exactly one entry, and the sums are the samples'
                g = h["gw_1202"]; hpg = g["hp"]; lev = g["level"][:]; zeta = g["zeta"][:].astype(complex)
                self.assertEqual(int(hpg["n1"][:].sum()), int((lev == 1).sum()))
                self.assertEqual(int(hpg["n0"][:].sum()), int((lev == 0).sum()))
                self.assertLess(abs(hpg["zsum"][:].sum() - zeta[lev == 1].sum()), 1e-3 * max(1, (lev == 1).sum()))
                self.assertEqual(hpg.attrs["nside"], 256); self.assertEqual(hpg.attrs["ordering"], "NESTED")
                self.assertEqual(len(np.unique(np.column_stack([hpg["catnum"][:], hpg["prn"][:], hpg["pix"][:]]), axis=0)), len(hpg["pix"]))


if __name__ == "__main__":
    unittest.main()
