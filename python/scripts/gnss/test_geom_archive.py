#!/usr/bin/env python3
"""Tests for gnss_geom_archive.py: what a row gets where the orbits have a gap, which days are
pinned, and what a provisional table holds.

    /home/kvand/gnss/venv-ft/bin/python test_geom_archive.py

Offline: the archive is a temporary directory of empty files with the archive's names, and the
orbit prediction is replaced by a fixed sky, so each test controls which satellite has a record
at which minute.
"""
import calendar
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_geom_archive as ga  # noqa: E402

DAY = "20261001"
D0 = calendar.timegm(time.strptime(DAY, "%Y%m%d"))
BORE = (180.0, 62.7)


def sky(calls=None, gap=(600, 660)):
    """predict_all stand-in. G1: every minute, drifting 0.1 deg of azimuth a minute at el 60.
    G2: no record for the minutes of the day in `gap`. R3: marked unhealthy, 1 deg from the
    boresight. C4: a pointing record. E5: below the horizon, nearer the boresight than any.
    """

    def predict_all(eph, lat, lon, alt, t, **kw):
        assert kw.get("health_gate") is False
        if calls is not None:
            calls.append(t)
        minute = (t - D0) / 60.0
        out = {
            ("G", 1): dict(
                el=60.0, az=100.0 + 0.1 * minute, range_m=2.0e7, toe_age_s=30.0
            ),
            ("R", 3): dict(
                el=61.7, az=180.0, range_m=1.9e7, toe_age_s=5.0, unhealthy=True
            ),
            ("C", 4): dict(
                el=30.0,
                az=10.0,
                range_m=2.2e7,
                toe_age_s=9.0,
                clk_sigma_s=1e-6,
                unhealthy=True,
            ),
            ("E", 5): dict(el=-62.7, az=0.0, range_m=3.0e7, toe_age_s=1.0),
            ("J", 194): dict(el=20.0, az=300.0, range_m=3.8e7, toe_age_s=2.0),
        }
        if not gap[0] <= minute < gap[1]:
            out[("G", 2)] = dict(el=45.0, az=200.0, range_m=2.1e7, toe_age_s=60.0)
        return out

    return predict_all


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="geomtest_")
        self.arch = os.path.join(self.tmp, "arch")
        self.pin = os.path.join(self.tmp, "pin")
        os.makedirs(self.arch)
        self.calls = []
        ps = [
            mock.patch.object(ga, "ARCH", self.arch),
            mock.patch.object(ga, "PIN", self.pin),
            mock.patch.object(ga.bc, "parse_rinex_nav", lambda paths: list(paths)),
            mock.patch.object(ga, "_library_at", lambda t: None),
            mock.patch.object(ga.bc, "predict_all", sky(self.calls)),
        ]
        for p in ps:
            p.start()
            self.addCleanup(p.stop)
        ga._TABLES.clear()
        ga._PROV_CHECK.clear()
        self.addCleanup(ga._TABLES.clear)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def daily(self, kind, stamp_unix, day_unix=D0):
        """An (empty) archived copy of the day's daily, named as the archive names it."""
        g = time.gmtime(day_unix)
        d = os.path.join(
            self.arch, "brdc-daily", "%04d" % g.tm_year, "%03d" % g.tm_yday
        )
        os.makedirs(d, exist_ok=True)
        name = "BRDC00WRD_%s_%04d%03d0000_01D_MN__%s.rnx.gz" % (
            kind,
            g.tm_year,
            g.tm_yday,
            time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(stamp_unix)),
        )
        open(os.path.join(d, name), "w").close()
        return os.path.join(d, name)

    def rows(self, sys_, prn, minutes, **kw):
        t = D0 + 60.0 * np.asarray(minutes, float)
        return ga.rows_geometry(
            DAY, sys_, np.full(len(t), prn), t, BORE, guowang=False, **kw
        )


class TestFinalDay(Base):
    def setUp(self):
        super().setUp()
        self.daily("S", D0 + 86400 - 300)  # the day's last copy: the day is final

    def test_interpolates_between_adjacent_minutes(self):
        # minute midpoints are at x.5: a row at minute 11.0 sits halfway between 10.5 and 11.5
        g = self.rows("G", 1, [10.5, 11.0, 11.5])
        np.testing.assert_allclose(g["az_deg"], [101.05, 101.10, 101.15], atol=1e-6)
        # unit vectors are interpolated, so el leaves the small circle by ~1e-5 deg mid-minute
        np.testing.assert_allclose(g["el_deg"], 60.0, atol=1e-4)
        np.testing.assert_allclose(g["range_m"], 2.0e7)
        self.assertEqual(g["orbit_src"].tolist(), [1, 1, 1])
        np.testing.assert_allclose(g["orbit_age_s"], 30.0)
        self.assertFalse(g["provisional"])
        self.assertIsNone(g["horizon"])

    def test_no_direction_inside_or_across_a_gap(self):
        # G2 has records up to the minute at midpoint 599.5 and from the one at 660.5. A row
        # needs a record at the grid point before it AND the one after it.
        g = self.rows("G", 2, [599.0, 599.5, 599.9, 630.0, 660.1, 660.5, 661.0])
        fin = np.isfinite(g["el_deg"])
        self.assertEqual(fin.tolist(), [True, False, False, False, False, True, True])
        self.assertEqual(g["orbit_src"].tolist(), [1, 0, 0, 0, 0, 1, 1])
        self.assertTrue(np.isnan(g["az_deg"][3]) and np.isnan(g["range_m"][3]))
        self.assertTrue(np.isnan(g["nadir_deg"][3]) and np.isnan(g["orbit_age_s"][3]))

    def test_unknown_satellite_has_no_direction(self):
        g = self.rows("G", 99, [100.0, 700.0])
        self.assertTrue(np.isnan(g["el_deg"]).all())
        self.assertEqual(g["orbit_src"].tolist(), [0, 0])

    def test_qzss_l6e_numbers_are_the_satellites_plus_ten(self):
        for prn in (194, 204):
            g = self.rows("J", prn, [100.0])
            np.testing.assert_allclose(g["el_deg"], 20.0, atol=1e-9)
        self.assertTrue(np.isnan(self.rows("J", 205, [100.0])["el_deg"]).all())
        self.assertTrue(np.isnan(self.rows("G", 204, [100.0])["el_deg"]).all())

    def test_unhealthy_is_kept_and_marked(self):
        g = self.rows("R", 3, [100.0])
        np.testing.assert_allclose(g["el_deg"], 61.7, atol=1e-9)
        self.assertEqual(g["orbit_src"].tolist(), [2])

    def test_pointing_record_is_marked_not_broadcast(self):
        g = self.rows("C", 4, [100.0])
        self.assertEqual(g["orbit_src"].tolist(), [3])

    def test_closest_counts_unhealthy_and_only_above_the_horizon(self):
        g = self.rows("G", 1, [100.0])
        self.assertEqual(g["closest_sat"].tolist(), [b"R3"])
        np.testing.assert_allclose(g["closest_sep_deg"], 1.0, atol=1e-6)

    def test_nadir_angle(self):
        g = self.rows("G", 1, [100.0])
        rs = np.sqrt(
            ga.R_SITE**2 + 2.0e7**2 + 2 * ga.R_SITE * 2.0e7 * np.sin(np.radians(60.0))
        )
        want = np.degrees(np.arcsin(ga.R_SITE * np.cos(np.radians(60.0)) / rs))
        np.testing.assert_allclose(g["nadir_deg"], want, atol=1e-4)

    def test_table_is_pinned_and_reused(self):
        self.rows("G", 1, [100.0])
        self.assertTrue(os.path.exists(os.path.join(self.pin, DAY, "sources.txt")))
        n = len(self.calls)
        self.assertEqual(n, 1440 + 7)  # one evaluation per minute, 3 min either side
        ga._TABLES.clear()  # a new process
        g = self.rows("G", 1, [10.5])
        self.assertEqual(len(self.calls), n)  # read from the pin directory
        np.testing.assert_allclose(g["az_deg"], 101.05, atol=1e-6)

    def test_pinned_sources_do_not_follow_the_archive(self):
        first = self.rows("G", 1, [100.0])["sources"]
        self.daily("S", D0 + 86400 + 7200)  # a later copy appears
        ga._TABLES.clear()
        self.assertEqual(self.rows("G", 1, [100.0])["sources"], first)

    def test_sources_newest_copy_day_first(self):
        self.daily("S", D0 + 3600)
        self.daily("R", D0 + 80000)
        self.daily("S", D0 - 60, day_unix=D0 - 86400)
        src = self.rows("G", 1, [100.0])["sources"]
        self.assertEqual(len(src), 3)
        want = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(D0 + 86400 - 300))
        self.assertTrue(src[0].startswith("daily brdc-daily/") and want in src[0])
        self.assertIn("BRDC00WRD_R_", src[1])
        self.assertIn("/273/", src[2])  # the day before (2026-09-30 = DOY 273)


class TestFinalRule(Base):
    def test_is_final(self):
        with mock.patch.object(ga.time, "time", lambda: D0 + 86400 + 3600.0):
            self.assertFalse(ga.is_final(DAY))  # no copy at all
            self.daily("S", D0 + 86400 - 1300)
            self.assertFalse(ga.is_final(DAY))  # the last copy is too early
            self.daily("R", D0 + 86400 - 60)
            self.assertFalse(ga.is_final(DAY))  # the R daily does not count
            self.daily("S", D0 + 86400 - 1100)
            self.assertTrue(ga.is_final(DAY))

    def test_old_day_is_final_whatever_the_archive_holds(self):
        with mock.patch.object(ga.time, "time", lambda: D0 + 4 * 86400 + 1.0):
            self.assertTrue(ga.is_final(DAY))

    def test_pin_refuses_a_day_that_is_not_final(self):
        with mock.patch.object(ga.time, "time", lambda: D0 + 7200.0):
            self.daily("S", D0 + 3600)
            with self.assertRaises(RuntimeError):
                ga.pin(DAY)
        self.assertFalse(os.path.exists(os.path.join(self.pin, DAY)))


class TestDayJustBegun(Base):
    """00:10Z: the archive has no copy of the day's own daily yet, only yesterday's (last copy 23:55Z)."""

    def setUp(self):
        super().setUp()
        self.now = D0 + 600.0
        p = mock.patch.object(ga.time, "time", lambda: self.now)
        p.start()
        self.addCleanup(p.stop)

    def test_no_copy_at_all_gives_no_direction(self):
        g = self.rows("G", 1, [5.5])
        self.assertTrue(g["provisional"])
        self.assertTrue(np.isnan(g["el_deg"]).all())

    def test_yesterdays_last_copy_carries_the_first_hours(self):
        self.daily("S", D0 - 300, day_unix=D0 - 86400)
        g = self.rows("G", 1, [5.5, 100.0, 114.0, 116.0])
        self.assertTrue(g["provisional"])
        self.assertEqual(g["horizon"], D0 - 300)
        self.assertEqual(np.isfinite(g["el_deg"]).tolist(), [True, True, True, False])  # to 23:55 + 2 h
        self.assertFalse(os.path.exists(self.pin))
        # the day's own first copy takes over when it is needed
        first = ga.table(DAY, BORE)
        self.daily("S", D0 + 1500)
        self.now = D0 + 1620.0
        g = self.rows("G", 1, [5.5, 116.0, 140.0])
        self.assertIsNot(ga.table(DAY, BORE), first)
        self.assertEqual(g["horizon"], D0 + 1500)
        self.assertTrue(np.isfinite(g["el_deg"]).all())

    def test_an_old_copy_of_yesterday_does_not_reach_the_day(self):
        self.daily("S", D0 - 6 * 3600, day_unix=D0 - 86400)
        self.assertTrue(np.isnan(self.rows("G", 1, [5.5])["el_deg"]).all())


class TestProvisional(Base):
    def setUp(self):
        super().setUp()
        self.now = D0 + 6 * 3600.0
        p = mock.patch.object(ga.time, "time", lambda: self.now)
        p.start()
        self.addCleanup(p.stop)
        self.daily("S", D0 + 5 * 3600)  # horizon 05:00

    def test_holds_horizon_plus_two_hours_and_pins_nothing(self):
        g = self.rows("G", 1, [10.5, 299.0, 419.0, 421.0, 1000.0])
        self.assertTrue(g["provisional"])
        self.assertEqual(g["horizon"], D0 + 5 * 3600)
        fin = np.isfinite(g["el_deg"]).tolist()
        self.assertEqual(fin, [True, True, True, False, False])
        self.assertEqual(g["orbit_src"].tolist(), [1, 1, 1, 0, 0])
        self.assertFalse(os.path.exists(self.pin))
        self.assertEqual(len(self.calls), 3 + 420)  # minutes up to 07:00 only

    def test_extends_when_a_newer_copy_is_needed(self):
        self.rows("G", 1, [10.5])
        first = ga.table(DAY, BORE)
        n = len(self.calls)
        self.rows("G", 1, [200.0])  # well inside the horizon: nothing to do
        self.assertIs(ga.table(DAY, BORE), first)
        self.assertEqual(len(self.calls), n)
        self.daily("S", D0 + 6 * 3600)  # the archive takes a newer copy
        self.now += 120.0
        g = self.rows("G", 1, [10.5, 450.0])  # 07:30 is past the old table's end
        second = ga.table(DAY, BORE)
        self.assertIsNot(second, first)
        self.assertEqual(g["horizon"], D0 + 6 * 3600)
        self.assertTrue(np.isfinite(g["el_deg"]).all())
        # minutes more than an hour before the old horizon are kept, the rest are redone
        self.assertEqual(len(self.calls) - n, (8 - 4) * 60)
        np.testing.assert_allclose(g["az_deg"][0], 101.05, atol=1e-6)

    def test_no_newer_copy_keeps_the_table(self):
        self.rows("G", 1, [10.5])
        first = ga.table(DAY, BORE)
        self.now += 120.0
        g = self.rows("G", 1, [450.0])
        self.assertIs(ga.table(DAY, BORE), first)
        self.assertTrue(np.isnan(g["el_deg"]).all())

    def test_final_day_replaces_the_provisional_table(self):
        self.rows("G", 1, [10.5])
        self.daily("S", D0 + 86400 - 60)
        self.now = D0 + 86400 + 600.0
        g = self.rows("G", 1, [10.5, 1000.0])
        self.assertFalse(g["provisional"])
        self.assertTrue(np.isfinite(g["el_deg"]).all())
        self.assertTrue(os.path.exists(os.path.join(self.pin, DAY, "sources.txt")))


if __name__ == "__main__":
    unittest.main()
