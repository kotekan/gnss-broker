#!/usr/bin/env python3
"""A GuoWang observables row with no nav-decoded record takes its TLE record's geometry: az/el
and which satellite it is (codes are shared), tagged geom_src "tle". sat_identity copies the
satellite from predict_all's output, which carries it for a TLE-table record.

Run: python3 test_obs_gw_geometry.py
"""
import math
import os
import sys
import unittest
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gnss_ephemeris import _ecef_of_llh, gpst_of_utc, predict_all  # noqa: E402
from gnss_observables import sat_identity  # noqa: E402

LAT, LON, ALT = 49.32, -119.62, 545.0


def overhead_record(t_gpst):
    """A TLE-table record (sys W) holding a satellite fixed 1000 km above the site."""
    rx = _ecef_of_llh(LAT, LON, ALT)
    up = (
        math.cos(math.radians(LAT)) * math.cos(math.radians(LON)),
        math.cos(math.radians(LAT)) * math.sin(math.radians(LON)),
        math.sin(math.radians(LAT)),
    )
    p = [rx[i] + 1.0e6 * up[i] for i in range(3)]
    return dict(
        sys="W",
        prn=270,
        health=0,
        catnum=67522,
        name="DIGUI-146",
        tle_epoch_gpst=t_gpst - 3600.0,
        toe_gpst=t_gpst,
        t0_gpst=t_gpst - 60.0,
        t1_gpst=t_gpst + 60.0,
        dt=60.0,
        pos=[p, p, p],
        vel=[[0.0] * 3] * 3,
        clk_s=0.0,
        clk_sigma_s=5e-6,
    )


class TestGwGeometry(unittest.TestCase):
    def test_tle_record_geometry_names_the_satellite(self):
        t = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
        rec = overhead_record(gpst_of_utc(t))
        v = predict_all({("W", 270): [rec]}, LAT, LON, ALT, t, mask_deg=-90.0)
        v = v.get(("W", 270))
        self.assertIsNotNone(v)
        self.assertGreater(v["el"], 89.0)
        want = {
            "catnum": 67522,
            "sat_name": "DIGUI-146",
            "tle_epoch_gpst": rec["tle_epoch_gpst"],
        }
        self.assertEqual(sat_identity(v), want)

    def test_brdc_geometry_names_no_satellite(self):
        self.assertEqual(sat_identity({"az": 10.0, "el": 20.0}), {})


if __name__ == "__main__":
    unittest.main()
