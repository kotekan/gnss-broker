#!/usr/bin/env python3
"""Tests for gnss_tec_chord.py: arc ids are unique across --pair sets.

    /home/kvand/gnss/venv-ft/bin/python test_tec_chord.py

gnss_tec_movie keys each arc on (sys, prn, arc) for its high-pass and its IONEX leveling, so
two pairs of one constellation must not hand out the same arc id for one satellite.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_tec_chord as gtc  # noqa: E402

DAY = "20261018"
T0 = 1792281600.0  # 2026-10-18 00:00 UTC
PRN = 11


def write_band(obs_dir, band, n=400, slip_at=None, slip_cycles=0.0):
    """One satellite, one fleet-ADR arc of n grid hops: carrier range only, no ionosphere;
    from hop slip_at on, the band's ADR carries slip_cycles more (a cycle slip)."""
    lam = gtc.C / gtc.FREQ[band]
    with open(os.path.join(obs_dir, "%s_%s.jsonl" % (band, DAY)), "w") as fh:
        for k in range(n):
            rho = 2.2e7 + 300.0 * k
            slip = slip_cycles if slip_at is not None and k >= slip_at else 0.0
            row = {
                "t": T0 + k * gtc.GRID_SECONDS,
                "prn": PRN,
                "fadr_g_hop": (k + 1) * gtc.GRID_HOPS,
                "fadr_g_dop_cycles": -rho / lam + slip,
                "fadr_arc": 1,
                "fadr_hop0": 1000,
                "cn0_kcoh_dbhz": 40.0,
                "az": 180.0,
                "el": 60.0,
            }
            fh.write(json.dumps(row) + "\n")


class TestArcIdsAcrossPairs(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        for band in ("gal_e5a", "gal_e5b", "gal_e6"):
            write_band(self.d, band)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_two_galileo_pairs_get_distinct_arc_ids(self):
        out = os.path.join(self.d, "tec")
        argv = [
            "gnss_tec_chord.py",
            "--obs-dir",
            self.d,
            "--day",
            DAY,
            "--since-h",
            "1e6",
            "--pair",
            "gal_e5a:gal_e6",
            "--pair",
            "gal_e5b:gal_e6",
            "--no-plot",
            "--out",
            out,
        ]
        log = io.StringIO()
        old = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(log):
                gtc.main()
        finally:
            sys.argv = old
        with open(out + "_arcs.json") as fh:
            summary = json.load(fh)
        self.assertEqual(len(summary), 2, log.getvalue())
        keys = [(s["sys"], s["prn"], s["arc"]) for s in summary]
        self.assertEqual(len(set(keys)), 2, keys)
        z = np.load(out + "_series.npz")
        self.assertEqual(
            len({(s, p, a) for s, p, a in zip(z["sys"], z["prn"], z["arc"])}), 2
        )
        # The per-pair line still counts that pair's arcs only.
        self.assertEqual(log.getvalue().count("  1 joint arc(s)"), 2, log.getvalue())


def run(obs_dir, pair, *extra):
    """gnss_tec_chord.main on obs_dir's files for one pair: (arcs summary, stdout)."""
    out = os.path.join(obs_dir, "tec")
    argv = ["gnss_tec_chord.py", "--obs-dir", obs_dir, "--day", DAY, "--since-h", "1e6"]
    argv += ["--pair", pair, "--no-plot", "--out", out] + list(extra)
    log = io.StringIO()
    old = sys.argv
    sys.argv = argv
    try:
        with contextlib.redirect_stdout(log):
            gtc.main()
    finally:
        sys.argv = old
    with open(out + "_arcs.json") as fh:
        return json.load(fh), log.getvalue()


class TestHalfCycleRepair(unittest.TestCase):
    """A data signal's half-cycle slip (L1 C/A, B1I, B3I: --repair-bands) is taken out and the
    arc goes on; a pilot band's jump, or any other jump, still cuts it; so does every jump
    with --no-repair-half-cycles."""

    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _pair(self, band_slipped, slip_cycles, other="gps_l5"):
        # 800 hops, the slip at 400: either piece of a cut arc is over --min-arc-s (300 s)
        write_band(self.d, other, n=800)
        write_band(self.d, band_slipped, n=800, slip_at=400, slip_cycles=slip_cycles)

    def test_data_band_half_cycle_slip_is_repaired(self):
        self._pair("gps_l1ca", 0.5)
        arcs, log = run(self.d, "gps_l5:gps_l1ca")
        self.assertEqual(len(arcs), 1, log)
        self.assertLess(arcs[0]["range_TECU"], 0.01, arcs)  # flat: the slip is out
        self.assertIn("half-cycle slips repaired: 1", log)

    def test_three_half_cycles_of_a_data_band(self):
        self._pair("gps_l1ca", -1.5)
        arcs, log = run(self.d, "gps_l5:gps_l1ca")
        self.assertEqual(len(arcs), 1, log)
        self.assertLess(arcs[0]["range_TECU"], 0.01, arcs)

    def test_pilot_band_jump_still_cuts(self):
        # half a cycle of L5, a pilot: a glitch there is not a bit flip
        write_band(self.d, "gps_l5", n=800, slip_at=400, slip_cycles=0.5)
        write_band(self.d, "gps_l1ca", n=800)
        arcs, log = run(self.d, "gps_l5:gps_l1ca")
        self.assertEqual(len(arcs), 2, log)
        self.assertNotIn("repaired", log)

    def test_other_jump_still_cuts(self):
        self._pair("gps_l1ca", 0.3)  # 5.7 cm on L1: no half-cycle multiple of L1 C/A
        arcs, log = run(self.d, "gps_l5:gps_l1ca")
        self.assertEqual(len(arcs), 2, log)
        self.assertNotIn("repaired", log)

    def test_repair_off(self):
        self._pair("gps_l1ca", 0.5)
        arcs, log = run(self.d, "gps_l5:gps_l1ca", "--no-repair-half-cycles")
        self.assertEqual(len(arcs), 2, log)

    def test_repair_bands_option(self):
        self._pair("gps_l2c", 0.5)
        self.assertEqual(len(run(self.d, "gps_l5:gps_l2c")[0]), 2)
        arcs, log = run(self.d, "gps_l5:gps_l2c", "--repair-bands", "gps_l2c")
        self.assertEqual(len(arcs), 1, log)


if __name__ == "__main__":
    unittest.main(verbosity=2)
