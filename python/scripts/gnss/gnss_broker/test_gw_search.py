"""gw_1202 and its search (gw_1202_search): the hints reach the horizon, a code two satellites
share is the higher one's everywhere, and a detected satellite takes a free slot first.

    python3 -m gnss_broker.test_gw_search      # from python/scripts/gnss

- stage_narrow_search hints every code of --detectors-prns whose satellite is up (el >= the
  mask, 0 deg on gw_1202) with the table's Doppler, a satellite half a degree up included, and
  nothing below the horizon, no probe, no code outside the list.
- gnss_ephemeris.tle_pick: of two satellites on one code with records covering now, the higher
  models the code (predict_all, so the hint, the seed and the model agree), whichever record is
  first or nearest its toe; gw_handover names the same one. predict_all's row names it
  (catnum, name, tle_epoch_gpst) and carries its clock line's rate.
- prnmap.rank_detected (--prn-admit-detected): a satellite detected in the last minute is ranked
  above every undetected one, so desired_map gives it a free slot first at any elevation, and
  never takes a slot from a satellite still wanted.
"""

import math
import types
import unittest
from datetime import datetime, timedelta, timezone

import gnss_ephemeris as ge
from gnss_broker import prnmap, searchhint
from gnss_broker.deadreckon import gw_handover
from gnss_broker.loopstate import NhOverlay

LAT, LON, ALT = 49.3199845, -119.62262691, 528.4
T0 = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)
CODES = [10, 124, 133, 188, 2028]


def _ctx(pred, mask_deg=0.0):
    c = types.SimpleNamespace(
        args=types.SimpleNamespace(
            narrow_search=True,
            almanac=True,
            search_margin_hz=300.0,
            search_margin_wide_hz=2000.0,
            interval=2.0,
            nh_hint=False,
            mask_deg=mask_deg,
            detectors_prns=CODES,
        ),
        pred=pred,
        unhealthy=set(),
        unpredicted=set(),
        warm={"i": 0, "t": float("-inf"), "cur": []},
        capable=None,
        cb=types.SimpleNamespace(ema=12.0, stale=False, value=12.0),
        utc0_sample0=0.0,
        nho=NhOverlay(),
        dr_state={"integ": {}},
        detectors=["http://localhost:12050/gw_1202_search"],
        t0=0.0,
    )
    # almanac.stage_almanac_predict's up-set
    c.up = {p for p, v in pred.items() if v[2] >= c.args.mask_deg}
    return c


def _hints(ctx):
    posts = []
    saved = (searchhint._post, searchhint._log, searchhint._log_rl)
    searchhint._post = lambda url, body: posts.append((url, body))
    searchhint._log = lambda msg: None
    searchhint._log_rl = lambda key, msg, every_s=0.0: None
    try:
        searchhint.stage_narrow_search(ctx)
    finally:
        searchhint._post, searchhint._log, searchhint._log_rl = saved
    ((url, body),) = posts
    assert url.endswith("/gw_1202_search/set_doppler_hints"), url
    return {h["prn"]: h for h in body}


class TestHints(unittest.TestCase):
    def test_every_code_up_is_hinted_from_the_horizon(self):
        pred = {
            10: (21000.0, -150.0, 0.4),  # rising, half a degree up
            124: (-300.0, -210.0, 62.0),
            133: (-26000.0, -40.0, -0.6),  # set
            188: (5000.0, 0.0, 0.0),  # on the horizon
            7: (100.0, 0.0, 30.0),  # not a library code
            1: (0.0, 0.0, -90.0),  # a dark probe
        }
        h = _hints(_ctx(pred))
        self.assertEqual(sorted(h), [10, 124, 188])
        self.assertEqual(h[10]["doppler_hz"], 21000.0 + 12.0)
        # the margin covers the Doppler's own change over a cycle
        self.assertEqual(h[10]["margin_hz"], 300.0 + 150.0 * 2.0)
        self.assertEqual(h[124]["margin_hz"], 300.0 + 210.0 * 2.0)

    def test_a_mask_would_have_withheld_the_rising_satellite(self):
        pred = {10: (21000.0, -150.0, 0.4), 124: (-300.0, -210.0, 62.0)}
        self.assertEqual(sorted(_hints(_ctx(pred, mask_deg=10.0))), [124])


def _enu(lat, lon):
    sl, cl = math.sin(math.radians(lat)), math.cos(math.radians(lat))
    so, co = math.sin(math.radians(lon)), math.cos(math.radians(lon))
    return (-so, co, 0.0), (-sl * co, -sl * so, cl), (cl * co, cl * so, sl)


def _rec(prn, catnum, name, up_m, east_m, toe_s, t0=0.0, t1=600.0):
    """A satellite held still at up_m above and east_m east of the site, T0 + t0 .. T0 + t1."""
    rx = ge._ecef_of_llh(LAT, LON, ALT)
    e, _n, u = _enu(LAT, LON)
    pos = [rx[i] + up_m * u[i] + east_m * e[i] for i in range(3)]
    g0 = ge.gpst_of_utc(T0)
    n = int((t1 - t0) / 10.0) + 1
    return dict(
        prn=prn,
        catnum=catnum,
        name=name,
        sys="W",
        health=0,
        t0_gpst=g0 + t0,
        t1_gpst=g0 + t0 + (n - 1) * 10.0,
        dt=10.0,
        toe_gpst=g0 + toe_s,
        tle_epoch_gpst=g0 - 20000.0 - catnum,
        clk_s=-1e-6,
        pos=[pos] * n,
        vel=[[0.0, 0.0, 0.0]] * n,
    )


HIGH = _rec(11, 65001, "DIGUI-1", 1.2e6, 0.0, toe_s=500.0)  # el ~90
LOW = _rec(11, 65002, "DIGUI-2", 3.0e5, 1.5e6, toe_s=100.0)  # el ~11, nearer its toe


class TestSharedCode(unittest.TestCase):
    def _row(self, recs, t_s=100.0):
        rows = ge.predict_all(
            {("W", 11): recs},
            LAT,
            LON,
            ALT,
            T0 + timedelta(seconds=t_s),
            mask_deg=-90.0,
            health_gate=False,
        )
        return rows[("W", 11)]

    def test_the_higher_satellite_models_the_code(self):
        for recs in ([HIGH, LOW], [LOW, HIGH]):
            v = self._row(recs)
            self.assertEqual(v["catnum"], 65001)
            self.assertGreater(v["el"], 80.0)
        # alone, the low one models it
        v = self._row([LOW])
        self.assertEqual((v["catnum"], v["name"]), (65002, "DIGUI-2"))
        self.assertLess(abs(v["el"] - math.degrees(math.atan2(3.0e5, 1.5e6))), 0.5)

    def test_one_satellite_keeps_the_nearest_toe(self):
        a = dict(HIGH, toe_gpst=HIGH["t0_gpst"] + 50.0, clk_s=-1e-6)
        b = dict(HIGH, toe_gpst=HIGH["t0_gpst"] + 400.0, clk_s=-2e-6)
        self.assertEqual(self._row([b, a], t_s=100.0)["sat_clk_s"], -1e-6)
        self.assertEqual(self._row([a, b], t_s=500.0)["sat_clk_s"], -2e-6)

    def test_the_row_names_its_satellite_and_clock_rate(self):
        v = self._row([dict(HIGH, corr=dict(clk_s=0.0, clk_rate=2e-11))])
        self.assertEqual(v["tle_epoch_gpst"], HIGH["tle_epoch_gpst"])
        self.assertEqual(v["clk_rate"], 2e-11)
        self.assertNotIn("clk_rate", self._row([HIGH]))  # no correction, no line

    def test_the_handover_names_the_same_satellite(self):
        ctx = types.SimpleNamespace(
            dr_state={"eph": {("W", 11): [LOW, HIGH]}},
            dr_eph_mod=ge,
            drp=types.SimpleNamespace(t_now_abs=100.0),
            utc0_sample0=T0.timestamp(),
            args=types.SimpleNamespace(lat=LAT, lon=LON, alt=ALT),
        )
        gw_handover(ctx)
        self.assertEqual(ctx.dr_state["gw_name"], {11: "DIGUI-1"})


class TestDetectedAdmission(unittest.TestCase):
    def test_detected_recently(self):
        ctx = types.SimpleNamespace(det_fresh={10: (5, 1000.0), 124: (9, 930.0)})
        self.assertEqual(prnmap.detected_recently(ctx, now=1050.0), {10})
        self.assertEqual(prnmap.detected_recently(types.SimpleNamespace(), 0.0), set())

    def test_a_detected_satellite_takes_a_free_slot_first(self):
        # One free slot (99 has no prediction) and two satellites want it: 30 at 25 deg, and
        # 31 rising at 0.5 deg, which the search has found.
        cur = [20, 21, 1, 99]
        el = {20: 40.0, 21: 30.0, 30: 25.0, 31: 0.5, 1: -40.0}
        want, unplaced = prnmap.desired_map(cur, el, 1, 0.0, -2.0)
        self.assertEqual((want, unplaced), ([20, 21, 1, 30], [31]))
        rank = prnmap.rank_detected(el, {31})
        want, unplaced = prnmap.desired_map(cur, el, 1, 0.0, -2.0, rank=rank)
        self.assertEqual((want, unplaced), ([20, 21, 1, 31], [30]))
        # Below every admit mask, it is wanted while detected.
        want, _ = prnmap.desired_map(cur, el, 1, 10.0, 0.0, rank=rank)
        self.assertEqual(want, [20, 21, 1, 31])

    def test_it_never_takes_a_slot_from_a_wanted_satellite(self):
        cur = [20, 21, 1]
        el = {20: 40.0, 21: 3.0, 31: 0.5, 1: -40.0}
        rank = prnmap.rank_detected(el, {31})
        want, unplaced = prnmap.desired_map(cur, el, 1, 0.0, -2.0, rank=rank)
        self.assertEqual((want, unplaced), ([20, 21, 1], [31]))

    def test_a_detection_below_the_horizon_is_noise(self):
        # 12-11: noise peaks on codes whose only satellite is far below the horizon took
        # tracker slots; a detection lifts a PRN only from DETECTED_MIN_EL_DEG up.
        el = {20: 40.0, 31: 0.5, 857: -36.0, 1375: -2.5, 32: -2.0}
        rank = prnmap.rank_detected(el, {31, 857, 1375, 32})
        self.assertEqual(rank[857], -36.0)
        self.assertEqual(rank[1375], -2.5)
        self.assertEqual(rank[31], 0.5 + prnmap.DETECTED_RANK_BOOST)
        self.assertEqual(rank[32], -2.0 + prnmap.DETECTED_RANK_BOOST)
        want, _ = prnmap.desired_map([20, 1, 2], el, 1, 0.0, -2.0, rank=rank)
        self.assertNotIn(857, want)
        self.assertNotIn(1375, want)

    def test_no_prediction_no_rank(self):
        el = {20: 40.0}
        self.assertIs(prnmap.rank_detected(el, {31}), el)
        self.assertEqual(
            prnmap.rank_detected(el, {20}), {20: 40.0 + prnmap.DETECTED_RANK_BOOST}
        )


if __name__ == "__main__":
    unittest.main()
