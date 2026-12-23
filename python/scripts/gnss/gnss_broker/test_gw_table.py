"""A constellation W (GuoWang) chain takes its geometry from the TLE table, never from BRDC.

    python3 -m gnss_broker.test_gw_table      # from python/scripts/gnss

A synthetic table (load_gw_table's layout): PRNs 11-14 pass in the first 300 s, then nothing,
then a second satellite on PRN 11's code. The almanac store reloads when the file changes and
keeps the last table when a read fails, the empty sky between passes is not bridged as a
collapse, dead reckoning takes the almanac's table, and the model-owned seeds drop between
passes, when the dead-reckon stage does not run.
"""

import json
import math
import os
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone

import gnss_ephemeris as ge
from gnss_broker import almanac
from gnss_broker import deadreckon as dr
from gnss_broker.detectors import ABSENT, PRESENT
from gnss_broker import sky

LAT, LON, ALT = 49.3199845, -119.62262691, 528.4
T0 = datetime(2026, 11, 3, 18, 0, tzinfo=timezone.utc)


def _rec(prn, name, t0, t1):
    """A satellite 1200 km above the site, held still from T0 + t0 to T0 + t1 (s)."""
    rx = ge._ecef_of_llh(LAT, LON, ALT)
    r = math.sqrt(sum(x * x for x in rx))
    pos = [x * (1.0 + 1.2e6 / r) for x in rx]
    g0 = ge.gpst_of_utc(T0) + t0
    n = int((t1 - t0) / 10.0) + 1
    return dict(
        prn=prn,
        name=name,
        t0_gpst=g0,
        t1_gpst=g0 + (n - 1) * 10.0,
        dt=10.0,
        toe_gpst=g0,
        clk_s=-1e-5,
        pos=[pos] * n,
        vel=[[0.0, 0.0, 0.0]] * n,
    )


def _pass_rec(prn, name, t1=600.0):
    """A satellite 1200 km up on a circular orbit, 400 km off the zenith of the site at T0 + 300 s."""
    rx = ge._ecef_of_llh(LAT, LON, ALT)
    r0 = math.sqrt(sum(x * x for x in rx))
    u = [x / r0 for x in rx]
    n = math.hypot(u[0], u[1])
    e = [-u[1] / n, u[0] / n, 0.0]
    c = [
        u[1] * e[2] - u[2] * e[1],
        u[2] * e[0] - u[0] * e[2],
        u[0] * e[1] - u[1] * e[0],
    ]
    R = r0 + 1.2e6
    q = 400e3 / R
    u = [math.cos(q) * a + math.sin(q) * b for a, b in zip(u, c)]
    w = math.sqrt(3.986004418e14 / R**3)
    rec = _rec(prn, name, 0.0, t1)
    ang = [w * (k * 10.0 - 300.0) for k in range(len(rec["pos"]))]
    rec["pos"] = [
        [R * (math.cos(a) * x + math.sin(a) * y) for x, y in zip(u, e)] for a in ang
    ]
    rec["vel"] = [
        [R * w * (math.cos(a) * y - math.sin(a) * x) for x, y in zip(u, e)] for a in ang
    ]
    return rec


TABLE = [_rec(p, "DIGUI-%d" % p, 0.0, 300.0) for p in (11, 12, 13, 14)] + [
    _rec(11, "DIGUI-99", 600.0, 900.0)
]


def _write(path, records, mtime):
    with open(path, "w") as fh:
        json.dump(dict(records=records), fh)
    os.utime(path, (mtime, mtime))


def _sky(store, t_s):
    return sky.brdc_predict(
        store, LAT, LON, ALT, "W", 1, T0 + timedelta(seconds=t_s), 1202.025e6
    )


class TestStore(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self._log = sky._log
        sky._log = self.logs.append
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "gw_ephem.json")

    def tearDown(self):
        sky._log = self._log
        self.dir.cleanup()

    def test_satellites_only_inside_their_segments(self):
        _write(self.path, TABLE, 1000.0)
        st = sky.gw_store(ge, self.path)
        self.assertEqual(sorted(st["eph"]), [("W", p) for p in (11, 12, 13, 14)])
        got = _sky(st, 100.0)
        self.assertEqual(sorted(got), [11, 12, 13, 14])
        self.assertGreater(got[11][2], 80.0)  # elevation
        self.assertEqual(got[11][4], -1e-5)  # the clock is clk_s
        # Between passes the sky is empty: four of four gone is not bridged as a collapse.
        self.assertEqual(_sky(st, 450.0), {})
        self.assertEqual(sorted(_sky(st, 700.0)), [11])

    def test_reload_on_change_and_keep_the_last_good_table(self):
        _write(self.path, TABLE, 1000.0)
        st = sky.gw_store(ge, self.path)
        eph = st["eph"]
        _sky(st, 100.0)
        self.assertIs(st["eph"], eph)  # unchanged file: no reload
        _write(self.path, [_rec(21, "DIGUI-21", 0.0, 300.0)], 2000.0)
        self.assertEqual(sorted(_sky(st, 100.0)), [21])
        eph = st["eph"]
        with open(self.path, "w") as fh:
            fh.write("{not json")
        os.utime(self.path, (3000.0, 3000.0))
        self.assertEqual(sorted(_sky(st, 100.0)), [21])
        self.assertIs(st["eph"], eph)
        self.assertIn("failed to load", self.logs[-1])
        os.remove(self.path)
        self.assertEqual(sorted(_sky(st, 100.0)), [21])

    def test_a_seeded_satellite_keeps_its_corrected_records_through_a_rewrite(self):
        corrected = [dict(r, corr=dict(clk_s=0.0)) for r in TABLE]
        _write(self.path, corrected, 1000.0)
        st = sky.gw_store(ge, self.path)
        old = st["eph"][("W", 11)]
        st["held_by"] = {"chain": {11}}
        moved = [dict(r, clk_s=-2e-5) for r in corrected]
        _write(self.path, moved, 2000.0)
        got = _sky(st, 100.0)
        self.assertIs(st["eph"][("W", 11)], old)
        self.assertEqual(got[11][4], -1e-5)  # held: the old clock
        self.assertEqual(got[12][4], -2e-5)  # not seeded: the rewrite at once
        self.assertIn("[11] keep", self.logs[-1])
        st["held_by"] = {"chain": set()}  # it loses its signal: no file change needed
        self.assertEqual(_sky(st, 100.0)[11][4], -2e-5)
        self.assertIn("all on the last table read", self.logs[-1])

    def test_a_seeded_satellite_takes_a_rewrite_of_uncorrected_records(self):
        # gw_nav_table.py: a decoded arc ends 600 s after its toe, and the next issue's arc
        # comes in a rewrite of the table while the satellite is tracked.
        first = [_rec(11, "DIGUI-11", 0.0, 300.0)]
        _write(self.path, first, 1000.0)
        st = sky.gw_store(ge, self.path)
        st["held_by"] = {"chain": {11}}
        self.assertEqual(sorted(_sky(st, 100.0)), [11])
        self.assertEqual(_sky(st, 400.0), {})  # past the first arc
        _write(self.path, first + [_rec(11, "DIGUI-11", 300.0, 600.0)], 2000.0)
        self.assertEqual(sorted(_sky(st, 400.0)), [11])
        self.assertEqual(len(st["eph"][("W", 11)]), 2)
        self.assertNotIn("keep their previous records", self.logs[-1])

    def test_a_first_correction_waits_for_a_tracked_satellite(self):
        _write(self.path, TABLE, 1000.0)
        st = sky.gw_store(ge, self.path)
        st["held_by"] = {"chain": {11}}
        _write(self.path, [dict(r, corr=dict(clk_s=1e-6)) for r in TABLE], 2000.0)
        got = _sky(st, 100.0)
        self.assertEqual(got[11][4], -1e-5)  # tracked on the elements alone: held
        self.assertAlmostEqual(got[12][4], -1e-5 + 1e-6, places=12)

    def test_a_shared_code_is_held_only_for_the_satellite_in_the_sky(self):
        # PRN 11 is DIGUI-11's code (0-300 s, decoded arcs) and DIGUI-99's (600-900 s, a
        # correction). While DIGUI-11 is tracked its next arc is taken; while DIGUI-99 is, a
        # new correction waits.
        arc = _rec(11, "DIGUI-11", 0.0, 100.0)
        later = dict(_rec(11, "DIGUI-99", 600.0, 900.0), corr=dict(clk_s=1e-6))
        _write(self.path, [arc, later], 1000.0)
        st = sky.gw_store(ge, self.path)
        st["held_by"] = {"chain": {11}}
        self.assertEqual(sorted(_sky(st, 50.0)), [11])
        _write(self.path, [arc, _rec(11, "DIGUI-11", 100.0, 300.0), later], 2000.0)
        self.assertEqual(sorted(_sky(st, 200.0)), [11])  # the next arc came through
        got = _sky(st, 700.0)
        _write(self.path, [arc, dict(later, corr=dict(clk_s=3e-6))], 3000.0)
        self.assertAlmostEqual(_sky(st, 700.0)[11][4], got[11][4], places=12)  # held
        st["held_by"] = {"chain": set()}
        self.assertAlmostEqual(_sky(st, 700.0)[11][4], got[11][4] + 2e-6, places=12)

    def _tracked(self, first, *rest, t_s=300.0):
        """PRN 11's (Doppler, clock) at T0 + t_s after each of the tables, tracked from the
        first on."""
        out = []
        st = None
        for k, rec in enumerate((first,) + rest):
            _write(self.path, [rec], 1000.0 * (k + 1))
            if st is None:
                st = sky.gw_store(ge, self.path)
                st["held_by"] = {"chain": {11}}
            v = _sky(st, t_s)[11]
            out.append((v[0], v[4]))
        return out

    def test_a_tracked_satellite_follows_the_standalones_terms(self):
        # DIGUI-170, 2026-12-23: the first-lock term, then the fitted shifts of 06:09, 06:11 and
        # 06:13. Near culmination the shift is worth ~2 m/s of range rate.
        base = _pass_rec(11, "DIGUI-170")
        first = dict(base, corr=dict(src="site-first-lock", along_dt_s=0.0, clk_s=0.0))
        fits = [
            dict(base, corr=dict(src="site-stream", along_dt_s=d, clk_s=1e-6))
            for d in (0.074, 0.085, 0.097)
        ]
        got = self._tracked(first, *fits)
        want = [self._tracked(r)[0] for r in [first] + fits]
        self.assertEqual(got, want)
        self.assertGreater(abs(got[3][0] - got[0][0]), 8.0)  # Hz: 2 m/s at 1202 MHz
        self.assertFalse(any("keep their previous" in m for m in self.logs))

    def test_a_fitted_term_is_not_given_up_for_a_first_lock_one(self):
        base = _pass_rec(11, "DIGUI-170")
        fit = dict(base, corr=dict(src="site-stream", along_dt_s=0.09, clk_s=1e-6))
        first = dict(base, corr=dict(src="site-first-lock", along_dt_s=0.0, clk_s=2e-6))
        newer = dict(base, corr=dict(src="site-stream", along_dt_s=0.095, clk_s=1e-6))
        got = self._tracked(fit, first, newer)
        self.assertEqual(got[1], got[0])
        self.assertEqual(got[2], self._tracked(newer)[0])
        # Another satellite's first lock on the same code holds nothing.
        fit, first = dict(fit, catnum=1), dict(first, catnum=2)
        self.assertEqual(self._tracked(fit, first)[1], self._tracked(first)[0])

    def test_a_tracked_satellite_takes_an_arc_but_not_the_bare_elements(self):
        base = _pass_rec(11, "DIGUI-170")
        fit = dict(base, corr=dict(src="site-stream", along_dt_s=0.09, clk_s=1e-6))
        got = self._tracked(fit, base)
        self.assertEqual(got[1], got[0])
        for source in ("nav", "own"):
            arc = dict(base, source=source, clk_s=-3e-6)
            got = self._tracked(fit, arc)
            self.assertEqual(got[1], self._tracked(arc)[0])

    def test_an_occasional_correction_is_still_held(self):
        base = _pass_rec(11, "CENTISPACE")
        old, new = (
            dict(base, corr=dict(src="live", along_dt_s=d, clk_s=0.0))
            for d in (0.0, 0.09)
        )
        got = self._tracked(old, new)
        self.assertEqual(got[1], got[0])

    def test_tracked_is_seeded_and_showing_signal(self):
        gone = [(0.0, 4.0, PRESENT), (6.0, None, ABSENT), (12.0, None, ABSENT)]
        hist = {
            11: [(t, 4.0, PRESENT) for t in (0.0, 2.0, 4.0)],  # present now
            12: gone[:2],  # present 6 s ago
            13: gone,  # present 12 s ago
            14: [(t, None, ABSENT) for t in (0.0, 2.0)],  # never
            15: [(4.0, 4.0, PRESENT)],  # present, not seeded
        }
        c = types.SimpleNamespace(
            seeds={11: 0, 12: 0, 13: 0, 14: 0, 16: 0},
            qpop=types.SimpleNamespace(hist=hist),
        )
        self.assertEqual(almanac.tracked_prns(c), {11, 12})
        c = types.SimpleNamespace(seeds={11: 0})  # no presence series: every seed
        self.assertEqual(almanac.tracked_prns(c), {11})

    def test_a_missing_table_predicts_nothing_until_it_lands(self):
        st = sky.gw_store(ge, self.path)
        self.assertEqual(st["eph"], {})
        self.assertEqual(_sky(st, 100.0), {})
        _write(self.path, TABLE, 1000.0)
        self.assertEqual(sorted(_sky(st, 100.0)), [11, 12, 13, 14])


def _ctx(store, pred):
    c = types.SimpleNamespace()
    c.args = types.SimpleNamespace(
        dr_constellation="W", almanac=False, dcb_bias=1, chip_rate_hz=2.046e6
    )
    c.brdc_alm = store
    c.dr_eph_mod = types.SimpleNamespace(gpst_of_utc=float)
    c.dr_state = {"eph": None, "eph_t": 0.0, "seeded": {11, 12}, "pin": {11: 0, 12: 0}}
    c.drp = types.SimpleNamespace(now_w=10000.0)
    c.lc_seg, c.code_len, c.utc0_sample0 = 1, 2046, 1.0
    c.pred = pred
    c.seeds = {11: {}, 12: {}, 20: {}}
    c.hold = types.SimpleNamespace(low_hits={11: 1, 20: 2})
    return c


class TestDeadReckon(unittest.TestCase):
    def setUp(self):
        self.logs = []
        self._log = dr._log
        dr._log = self.logs.append

    def tearDown(self):
        dr._log = self._log

    def test_the_model_is_the_almanac_table(self):
        st = {"eph": {("W", 11): []}}
        c = _ctx(st, {})
        res = dr._dr_reload(
            c, first=True
        )  # no fetch_brdc on the stub: BRDC would raise
        self.assertIsNone(res["error"])
        self.assertIs(res["eph"], st["eph"])
        dr._dr_apply_reload(c, res)
        self.assertIs(c.dr_state["eph"], st["eph"])

    def test_model_owned_seeds_drop_between_passes(self):
        c = _ctx({"eph": {}}, {})
        dr.stage_dead_reckon(c)
        self.assertEqual(
            sorted(c.seeds), [20]
        )  # 20 is the search's, stage_coast_drop's
        self.assertEqual(c.dr_state["seeded"], set())
        self.assertEqual(c.dr_state["pin"], {})
        self.assertEqual(c.hold.low_hits, {20: 2})

    def test_seeds_stay_during_a_pass_and_on_brdc_chains(self):
        c = _ctx({"eph": {}}, {11: (0.0,) * 9})
        dr.stage_dead_reckon(c)
        self.assertEqual(sorted(c.seeds), [11, 12, 20])
        c = _ctx({"eph": {}}, {})
        c.args.dr_constellation = "C"
        dr.stage_dead_reckon(c)
        self.assertEqual(sorted(c.seeds), [11, 12, 20])
        self.assertEqual(c.dr_state["seeded"], {11, 12})


class RangeAccelerationTest(unittest.TestCase):
    def test_a_leo_range_is_carried_quadratically(self):
        """A W prediction carries range_acc_mps2, and range + rate dt + acc dt^2 / 2 lands within a
        few metres (0.03 chip) of the range 5 s on, where the linear carry is ~400 m (~3 chips) off
        (cp_predicted). The rest is the jerk."""
        rx = ge._ecef_of_llh(LAT, LON, ALT)
        r0 = math.sqrt(sum(x * x for x in rx))
        u = [x / r0 for x in rx]
        e = [-u[1], u[0], 0.0]
        n = math.sqrt(sum(x * x for x in e))
        e = [x / n for x in e]
        R = r0 + 1.2e6
        w = math.sqrt(3.986004418e14 / R**3)  # circular orbit through the zenith
        g0 = ge.gpst_of_utc(T0)
        pos, vel = [], []
        for k in range(61):
            a = w * (k * 10.0 - 300.0)
            pos.append(
                [R * (math.cos(a) * ui + math.sin(a) * ei) for ui, ei in zip(u, e)]
            )
            vel.append(
                [R * w * (-math.sin(a) * ui + math.cos(a) * ei) for ui, ei in zip(u, e)]
            )
        rec = dict(prn=5, t0_gpst=g0, t1_gpst=g0 + 600.0, dt=10.0, toe_gpst=g0 + 300.0)
        rec.update(clk_s=0.0, pos=pos, vel=vel, sys="W", health=0)
        eph = {("W", 5): [rec]}
        t = T0 + timedelta(seconds=250.0)
        v0 = ge.predict_all(eph, LAT, LON, ALT, t, mask_deg=-90.0)[("W", 5)]
        v5 = ge.predict_all(
            eph, LAT, LON, ALT, t + timedelta(seconds=5.0), mask_deg=-90.0
        )
        lin = v0["range_m"] + 5.0 * v0["range_rate_mps"]
        quad = lin + 0.5 * v0["range_acc_mps2"] * 25.0
        self.assertGreater(abs(v5[("W", 5)]["range_m"] - lin), 100.0)
        self.assertLess(abs(v5[("W", 5)]["range_m"] - quad), 5.0)
        # ...and is marked a TLE table's (dead reckoning keeps its detections out of the
        # receiver-clock solve: its clock is a fitted theta).
        self.assertTrue(v0.get("tle_table"))


class DarkProbeTest(unittest.TestCase):
    def _stage(self, raw):
        from gnss_broker import almanac

        args = types.SimpleNamespace(
            almanac=True,
            doppler_sign=1,
            lat=LAT,
            lon=LON,
            alt=ALT,
            carrier_hz=1202.025e6,
            mask_deg=0.0,
            post_sat_geometry=0,
            bias_det_fresh_s=30.0,
            bias_min_snr=10.0,
            bias_min_sats=2,
            probe_dark=True,
            probe_dark_prns=[1, 2, 3],
        )
        ctx = types.SimpleNamespace(
            args=args,
            capable_t=None,
            capable=None,
            brdc_alm={},
            almanac_sats=[],
            alm_sys="W",
            alm_min_prn=1,
            alm_now=lambda: None,
            dll_combiners=[],
            geom_post_t=[0.0],
            transit_pd=None,
            publisher=None,
            cb=types.SimpleNamespace(ema=None, value=0.0),
            best={},
            det_fresh={},
            t0=1000.0,
        )
        saved = (almanac.brdc_predict, almanac._log_rl, almanac.timebase)
        almanac.brdc_predict = lambda *a: raw
        almanac._log_rl = lambda key, msg, every_s=10.0: None
        almanac.timebase = types.SimpleNamespace(observe=lambda c, log_rl: None)
        try:
            almanac.stage_almanac_predict(ctx)
        finally:
            almanac.brdc_predict, almanac._log_rl, almanac.timebase = saved
        return ctx

    def test_dark_prns_are_probes_with_an_empty_sky(self):
        """Between passes the table predicts nothing, and the dark PRNs are still probe rows."""
        ctx = self._stage({})
        self.assertEqual(ctx.pred, {})
        self.assertEqual(sorted(ctx.pred_dark), [1, 2, 3])
        self.assertEqual(ctx.pred_dark[1][2], -90.0)

    def test_a_predicted_prn_is_not_dark(self):
        row = (-1000.0, -120.0, 60.0, 1.3e6, 0.0, 180.0)
        ctx = self._stage({2: row})
        self.assertEqual(sorted(ctx.pred), [2])
        self.assertEqual(sorted(ctx.pred_dark), [1, 3])


if __name__ == "__main__":
    unittest.main()
