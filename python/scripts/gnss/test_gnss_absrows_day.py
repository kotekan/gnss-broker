#!/usr/bin/env python3
"""Tests of gnss_absrows_day.py: when a day is ready, which F-engine start, where the rows come from, the standalone
broker restarts found in its rows, and the day-file writer. The steps on real rows are checked end to end by
scripts/gnss/site/absrows_e2e_check.sh (they need both receivers' rows and the standalone's gw_pass_fit).

    python3 -m unittest test_gnss_absrows_day"""
import calendar
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_absrows_day as ad  # noqa: E402


class Entry(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.env = dict(os.environ)

    def tearDown(self):
        os.environ.clear(); os.environ.update(self.env)
        self.d.cleanup()

    def touch(self, name, n=10, mtime=None):
        p = os.path.join(self.d.name, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "w").write("x" * n)
        if mtime:
            os.utime(p, (mtime, mtime))
        return p

    def test_ready(self):
        day = "20261223"; end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
        a, b = self.touch("a.jsonl", mtime=end + 5), self.touch("b.jsonl", mtime=end + 5)
        self.assertIn("no rows", ad.ready([a, self.d.name + "/missing.jsonl"], day, now=end + 900))
        self.assertIn("not over", ad.ready([a, b], day, now=end + 100))
        self.assertIsNone(ad.ready([a, b], day, now=end + 900))
        os.utime(b, (end + 850, end + 850))
        self.assertIn("still being written", ad.ready([a, b], day, now=end + 900))
        os.environ["ABS_PARTIAL"] = "1"
        self.assertIsNone(ad.ready([a, b], day, now=end - 5000))

    def test_fengine_start(self):
        p = os.path.join(self.d.name, "frame0.json")
        d0 = calendar.timegm(time.strptime("20261223", "%Y%m%d"))
        json.dump([{"frame0_int": d0 - 300000}, {"frame0_int": d0 - 5000}, {"frame0_int": d0 + 90000}], open(p, "w"))
        self.assertEqual(ad.fengine_start("20261223", p), [d0 - 5000])
        self.assertEqual(ad.fengine_start("20261224", p), [d0 - 5000, d0 + 90000])   # a start inside the day: two in force

    def test_rows_dirs(self):
        os.environ.pop("ABSROWS_CHORD_DIR", None); os.environ.pop("ABSROWS_SITE_DIR", None)
        nfs_c, nfs_s = self.d.name + "/nfs/c", self.d.name + "/nfs/s"
        ad.NFS_CHORD, ad.NFS_SITE = nfs_c, nfs_s
        os.environ["GNSS_OBS_STAGE"] = self.d.name + "/stage"
        self.touch("nfs/c/a.jsonl", 10); self.touch("nfs/s/b.jsonl", 20)
        self.assertEqual(ad.rows_dirs(["a.jsonl"], ["b.jsonl"])[3], "nfs")            # no mirror
        self.touch("stage/chord/a.jsonl", 10); self.touch("stage/standalone/b.jsonl", 19)
        self.assertEqual(ad.rows_dirs(["a.jsonl"], ["b.jsonl"])[2:], (10.0, "nfs"))   # the mirror is a byte behind
        self.touch("stage/standalone/b.jsonl", 20)
        self.assertEqual(ad.rows_dirs(["a.jsonl"], ["b.jsonl"]), (self.d.name + "/stage/chord", self.d.name + "/stage/standalone", 0.0, "mirror"))
        os.environ["ABSROWS_CHORD_DIR"], os.environ["ABSROWS_SITE_DIR"] = "/x", "/y"
        self.assertEqual(ad.rows_dirs(["a.jsonl"], ["b.jsonl"]), ("/x", "/y", 0.0, "given"))

    def test_site_breaks(self):
        # eight satellites, a row a second for an hour. 1800 s: the broker restarts (every counter back to 1, rows missing
        # for 15 s). 2700 s: samples lost, every counter one up. 900 s: ONE satellite starts from 1 again (it had been away)
        # and at 1200 s three satellites break within the same seconds (a common fade): neither is a break of all.
        t = np.arange(0.0, 3600.0); prn, tt, fa = [], [], []
        for p in range(1, 9):
            a = np.where(t < 1800, 40 + p, np.where(t < 2700, 1, 2))
            if p == 2:
                a = np.where(t < 900, 7, a); a[(t >= 900) & (t < 1800)] = 1
            if p in (3, 4, 5):
                a = np.where((t >= 1200) & (t < 1800), a + 1, a)
            keep = ~((t >= 1795) & (t < 1810))
            prn.append(np.full(keep.sum(), p)); tt.append(t[keep] + 1.0e9); fa.append(a[keep])
        b = ad.site_breaks(np.concatenate(prn), np.concatenate(tt), np.concatenate(fa))
        self.assertEqual(len(b), 2)
        self.assertLess(abs(b[0][0] - (1.0e9 + 1794 - 2)), 1.5); self.assertLess(abs(b[0][1] - (1.0e9 + 1810 + ad.SETTLE_S)), 1.5)
        self.assertLess(abs(b[1][0] - (1.0e9 + 2699 - 2)), 1.5); self.assertLess(abs(b[1][1] - (1.0e9 + 2700 + ad.DROP_S)), 1.5)
        self.assertEqual(ad.site_breaks(np.array([], int), np.array([]), np.array([], int)), [])


class Writer(unittest.TestCase):
    def test_h5(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            n = 5000
            z = dict(res=rng.normal(0, 0.01, n), el=rng.uniform(15, 89, n), az=rng.uniform(0, 360, n), prn=rng.integers(1, 30, n),
                     t=1.48e9 + np.sort(rng.uniform(0, 86400, n)), arc=rng.integers(0, 60, n), clk_t=1.48e9 + np.arange(100.0), clk_raw=np.zeros(100))
            np.savez(d + "/sol_res.npz", **z)
            json.dump(dict(n_sd=n, n_arcs=60, n_sats=29, sigma0_m=0.01, dENU_m=[0.1, 0.2, 0.3], window=["00:00", "24:00"]), open(d + "/sol.json", "w"))
            subprocess.run([sys.executable, "-B", os.path.join(HERE, "gnss_absrows_h5.py"), d + "/sol", d + "/o.h5", "20261223", "gps_l5"],
                           check=True, capture_output=True, env=dict(os.environ, ABSROWS_SITE_BREAK="2026-12-23T11:20:00Z/2026-12-23T11:30:00Z"))
            with h5py.File(d + "/o.h5", "r") as h:
                self.assertEqual((h.attrs["version"], h.attrs["day"], h.attrs["product"], h.attrs["signal"], h.attrs["method"], h.attrs["program"]), (1, "20261223", "abs", "gps_l5", "rows", "gnss_absrows_day"))
                self.assertIn("11:20:00", h.attrs["site_breaks"])
                g = h["gps_l5"]; hp_ = g["hp"]
                self.assertEqual(len(g["res_m"]), n)
                self.assertTrue(np.all(np.diff(g["arc"][:]) >= 0))                      # in arc order
                self.assertEqual(int(hp_["n"][:].sum()), n)                              # every sample in exactly one entry
                self.assertLess(abs(hp_["res_sum_m"][:].sum() - z["res"].sum()), 1e-9)
                self.assertLess(abs(hp_["res_sq_sum_m2"][:].sum() - (z["res"] ** 2).sum()), 1e-9)
                self.assertEqual(len(np.unique(np.column_stack([hp_["prn"][:], hp_["pix"][:]]), axis=0)), len(hp_["pix"]))
                self.assertEqual((hp_.attrs["nside"], hp_.attrs["ordering"]), (256, "NESTED"))


if __name__ == "__main__":
    unittest.main()
