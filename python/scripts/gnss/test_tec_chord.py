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


GAL4 = gtc.CLOSURE_BANDS["gal"]


def four_bands(n, events=(), sky=None, noise_m=0.0015, seed=1):
    """Galileo's four pilots for one satellite over n grid hops, as load() returns them:
    range, a slant TEC (`sky`: hop index array -> TECU; default a slow ramp) and 1.5 mm of
    noise per band, plus `events`: (band, fn) with fn(hop index array) -> that band's own
    carrier term in m. Returns (data, the same without the events)."""
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    tec = 20.0 + 0.5 * k / 600.0 if sky is None else sky(k)
    data, clean = {}, {}
    for b in GAL4:
        f = gtc.FREQ[b]
        lam = gtc.C / f
        x = -(2.2e7 + 300.0 * k) + gtc.K / f**2 * tec + noise_m * rng.standard_normal(n)
        own = sum(fn(k) for bb, fn in events if bb == b) if events else 0.0
        for d, xx in ((data, x + own), (clean, x)):
            rows = [
                (xx[i] / lam, (1, 1000), T0 + i * gtc.GRID_SECONDS, 180.0, 60.0)
                for i in range(n)
            ]
            d[b] = {PRN: {(i + 1) * gtc.GRID_HOPS: r for i, r in enumerate(rows)}}
    return data, clean


def band_error_mm(data, clean, band):
    """What is left in `band` against the clean series over the hops it still has, mm:
    (largest departure from the median, hops kept)."""
    lam = gtc.C / gtc.FREQ[band]
    h = sorted(data[band][PRN])
    d = np.array([lam * (data[band][PRN][x][0] - clean[band][PRN][x][0]) for x in h])
    return 1e3 * float(np.abs(d - np.median(d)).max()), len(h)


def step(at, size_m, width=5):
    return lambda k: size_m * np.clip((k - at) / float(width), 0.0, 1.0)


class TestClosureRepair(unittest.TestCase):
    """--closure-repair: one band's carrier event among Galileo's four pilots is identified
    by the other three and the ionosphere's straight course, and taken out; what is not one
    band's is dropped from all four; the sky is left alone."""

    MAXGAP = int(30 * gtc.GRID_HOPS / gtc.GRID_SECONDS)

    def repair(self, data):
        ev = []
        st = gtc.closure_repair(data, GAL4, self.MAXGAP, 0.020, events=ev)
        return st, ev

    def test_basis(self):
        G = gtc.closure_basis([gtc.FREQ[b] for b in GAL4])
        np.testing.assert_allclose(G @ G.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(G @ np.ones(4), 0.0, atol=1e-12)  # free of range
        u = np.array([1.0 / gtc.FREQ[b] ** 2 for b in GAL4])
        np.testing.assert_allclose(G[:2] @ u, 0.0, atol=1e-30)  # and of the ionosphere
        # the four bands' steps: equal size, 109.5 deg apart
        np.testing.assert_allclose(
            G.T @ G, 0.75 * np.eye(4) - 0.25 * (1 - np.eye(4)), atol=1e-12
        )
        # in the closure plane alone E1C keeps 0.28 of its step, 18 deg from E6's
        q6, q1 = G[:2, 2], G[:2, 3]
        self.assertAlmostEqual(float(np.linalg.norm(q1)), 0.28, places=2)
        c = abs(float(q6 @ q1)) / float(np.linalg.norm(q6) * np.linalg.norm(q1))
        self.assertAlmostEqual(float(np.degrees(np.arccos(c))), 17.6, delta=0.5)

    def test_step_in_each_band_is_taken_out_of_that_band(self):
        sizes = {
            "gal_e5a": 0.030,
            "gal_e5b": -0.045,
            "gal_e6": 0.040,
            "gal_e1c": -0.070,
        }
        for band, size in sizes.items():
            for width in (1, 20):  # between two hops, and over 20 s
                data, clean = four_bands(900, [(band, step(450, size, width))])
                st, ev = self.repair(data)
                self.assertEqual(st["repaired " + band], 1, (band, dict(st)))
                self.assertEqual(st["events"], 1, (band, dict(st)))
                self.assertAlmostEqual(ev[0]["step_m"], size, delta=0.004)
                for b in GAL4:
                    worst, kept = band_error_mm(data, clean, b)
                    self.assertEqual(kept, 900)
                    # nowhere more than the other bands' noise through the median
                    self.assertLess(worst, 5.0, (band, width, b))

    def test_excursion_that_returns(self):
        # a 60 mm bump of ~40 s in E5b, no net step: read from its shape, not its ends
        bump = lambda k: 0.060 * np.exp(-0.5 * ((k - 450) / 15.0) ** 2)  # noqa: E731
        data, clean = four_bands(900, [("gal_e5b", bump)])
        st, ev = self.repair(data)
        self.assertEqual(st["repaired gal_e5b"], 1, dict(st))
        self.assertAlmostEqual(ev[0]["step_m"], 0.0, delta=0.004)
        self.assertLess(band_error_mm(data, clean, "gal_e5b")[0], 5.0)

    def test_whole_cycle_slip_is_not_smeared(self):
        # 3 cycles of E1C between two hops: the correction must follow it hop by hop
        lam = gtc.C / gtc.FREQ["gal_e1c"]
        data, clean = four_bands(900, [("gal_e1c", step(450, 3 * lam, width=1))])
        st, _ = self.repair(data)
        self.assertEqual(st["repaired gal_e1c"], 1, dict(st))
        self.assertLess(band_error_mm(data, clean, "gal_e1c")[0], 5.0)

    def test_two_bands_at_once_are_cut_from_all_four(self):
        data, clean = four_bands(
            900, [("gal_e5a", step(450, 0.040)), ("gal_e6", step(450, -0.040))]
        )
        st, ev = self.repair(data)
        self.assertEqual(st["cut"], 1, dict(st))
        for b in GAL4:
            hops = set(data[b][PRN])
            self.assertNotIn(451 * gtc.GRID_HOPS, hops)  # the event's hops are gone
            self.assertIn(300 * gtc.GRID_HOPS, hops)  # the rest is there, untouched
            self.assertEqual(
                data[b][PRN][300 * gtc.GRID_HOPS], clean[b][PRN][300 * gtc.GRID_HOPS]
            )
        # the hole is longer than --max-gap-s: every pair's arc ends at it
        gone = [i for i in range(1, 901) if i * gtc.GRID_HOPS not in data[GAL4[0]][PRN]]
        self.assertGreater(len(gone) * gtc.GRID_SECONDS, 30.0)

    def test_sky_is_left_alone(self):
        # the TEC bends by 0.5 TECU a minute and steps by 1 TECU: no band's own term moves
        def sky(k):
            return 20.0 + 0.5 * np.maximum(k - 300, 0) / 60.0 + 1.0 * (k >= 600)

        data, clean = four_bands(900, sky=sky)
        st, _ = self.repair(data)
        self.assertEqual(st["events"], 0, dict(st))
        self.assertEqual(data, clean)

    def test_long_event_drops_that_band_only(self):
        # E6 ramps 280 mm over 400 s: too long to bridge on a straight ionosphere
        ramp = lambda k: 0.280 * np.clip((k - 300) / 400.0, 0.0, 1.0)  # noqa: E731
        data, clean = four_bands(1100, [("gal_e6", ramp)])
        st, _ = self.repair(data)
        self.assertEqual(st["dropped gal_e6"], 1, dict(st))
        self.assertLess(len(data["gal_e6"][PRN]), 1100 - 350)
        for b in ("gal_e5a", "gal_e5b", "gal_e1c"):
            self.assertEqual(data[b], clean[b])

    def test_option_end_to_end(self):
        # files and main(): an E6 step cuts E5a x E6 without the repair, not with it
        d = tempfile.mkdtemp()
        try:
            for b in GAL4:
                write_band(d, b, n=900, slip_at=450, slip_cycles=0.17 * (b == "gal_e6"))
            arcs, log = run(d, "gal_e5a:gal_e6", "--step-m", "0.02")
            self.assertEqual(len(arcs), 2, log)
            arcs, log = run(d, "gal_e5a:gal_e6", "--step-m", "0.02", "--closure-repair")
            self.assertEqual(len(arcs), 1, log)
            self.assertIn("repaired e5a 0, e5b 0, e6 1, e1c 0", log)
            self.assertLess(arcs[0]["range_TECU"], 0.05, arcs)
            with open(os.path.join(d, "tec_closure.json")) as fh:
                ev = json.load(fh)
            self.assertEqual([e["what"] for e in ev], ["repaired"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_option_skipped_without_the_four_files(self):
        d = tempfile.mkdtemp()
        try:
            for b in ("gal_e5a", "gal_e6"):
                write_band(d, b, n=900)
            arcs, log = run(d, "gal_e5a:gal_e6", "--closure-repair")
            self.assertEqual(len(arcs), 1, log)
            self.assertIn("closure repair (gal) skipped", log)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class TestPerSat(unittest.TestCase):
    """--per-sat: a later pair forms only the hops an earlier one does not hold."""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        write_band(self.d, "gal_e5a", n=800)
        write_band(self.d, "gal_e6", n=800)
        write_band(self.d, "gal_e1c", n=400)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _arcs(self, *extra):
        out = os.path.join(self.d, "tec")
        argv = [
            "gnss_tec_chord.py",
            "--obs-dir",
            self.d,
            "--day",
            DAY,
            "--since-h",
            "1e6",
        ]
        argv += ["--pair", "gal_e5a:gal_e1c", "--pair", "gal_e5a:gal_e6", "--no-plot"]
        argv += ["--out", out] + list(extra)
        old = sys.argv
        sys.argv = argv
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                gtc.main()
        finally:
            sys.argv = old
        with open(out + "_arcs.json") as fh:
            return {s["pair"]: s["n"] for s in json.load(fh)}

    def test_independent(self):
        self.assertEqual(
            self._arcs(), {"gal_e5a x gal_e1c": 400, "gal_e5a x gal_e6": 800}
        )

    def test_per_sat(self):
        self.assertEqual(
            self._arcs("--per-sat"),
            {"gal_e5a x gal_e1c": 400, "gal_e5a x gal_e6": 400},
        )

    def test_best_list_is_ordered_per_system(self):
        first = {}
        for p in gtc.BEST_PAIRS:
            first.setdefault(gtc.SYSOF[p.split("_")[0]], p)
        self.assertEqual(first["G"], "gps_l5:gps_l1ca")
        self.assertEqual(first["E"], "gal_e5a:gal_e1c")


class TestPromptGate(unittest.TestCase):
    """#270: a data chain with no bit source is also admitted on its prompt C/N0."""

    ROWS = [
        # (cn0_kcoh, cn0_prompt, fleet_present): lit, kcoh low across the bits
        (5.0, 43.0, True),
        # kcoh passes on its own
        (20.0, None, False),
        # prompt too weak
        (5.0, 30.0, True),
        # fleet absent (a dead PRN's ADR)
        (5.0, 43.0, False),
        # no estimate at all
        (None, None, True),
    ]

    def _load(self, prompt_min):
        d = tempfile.mkdtemp()
        try:
            path = os.path.join(d, "gps_l1ca_%s.jsonl" % DAY)
            with open(path, "w") as fh:
                for k, (kc, cp, fp) in enumerate(self.ROWS):
                    row = {
                        "t": T0 + k,
                        "prn": PRN + k,
                        "fadr_g_hop": (k + 1) * gtc.GRID_HOPS,
                        "fadr_g_dop_cycles": 1.0,
                        "fadr_arc": 1,
                        "fadr_hop0": gtc.GRID_HOPS,
                        "cn0_kcoh_dbhz": kc,
                        "cn0_prompt_dbhz": cp,
                        "fleet_present": fp,
                    }
                    fh.write(json.dumps(row) + "\n")
            out, n, kept = gtc.load(path, 0.0, 15.0, prompt_min)
            return sorted(out), n, kept
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_kcoh_only(self):
        prns, n, kept = self._load(None)
        self.assertEqual((n, kept), (5, 1))
        self.assertEqual(prns, [PRN + 1])

    def test_prompt_admits_a_lit_present_row(self):
        prns, n, kept = self._load(35.0)
        self.assertEqual((n, kept), (5, 2))
        self.assertEqual(prns, [PRN, PRN + 1])

    def test_gated_bands(self):
        self.assertIn("gps_l1ca", gtc.PROMPT_GATED)
        self.assertNotIn("gps_l5", gtc.PROMPT_GATED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
