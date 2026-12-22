"""--dr-nav-symbols: the absolute symbol index a dead-reckoned seed carries for streamed data
symbols (nav_symbol_fields), and its move with the trim (stage_push_seeds)."""

import types
import unittest
from fractions import Fraction

from gnss_broker import deadreckon as dr

C = 299792458.0


def _ctx(constellation, code_len, chip_rate_hz, flag=True):
    c = types.SimpleNamespace()
    c.args = types.SimpleNamespace(
        dr_nav_symbols=flag,
        dr_constellation=constellation,
        hops_per_sec=1.0,
        chip_rate_hz=chip_rate_hz,
    )
    c.dr_eph_mod = types.SimpleNamespace(gpst_of_utc=float)
    c.utc0_sample0 = 1.4e9  # GPST of sample 0, seconds from the GPS epoch
    c.drp = types.SimpleNamespace(t_eph_age=0.0)
    c.code_len = code_len
    return c


class NavSymbolFields(unittest.TestCase):
    def test_l2c_index_is_gpst_over_20_ms(self):
        c = _ctx("G", 10230, 511500.0)
        # ref_hop 100 at 1 hop/s: receive at GPST 1.4e9 + 100; 0.07 s of flight, a 25 us clock
        v = dict(range_m=0.07 * C, range_rate_mps=0.0, sat_clk_s=25e-6)
        f = dr.nav_symbol_fields(c, v, 100, 0.0)
        t_sv = Fraction(1400000100) - Fraction(0.07 * C) / Fraction(C) + Fraction(25e-6)
        per = Fraction(10230, 511500)
        self.assertEqual(f["nav_frame_at_ref"], int(t_sv // per))
        self.assertAlmostEqual(
            f["nav_phase_at_ref"], float((t_sv % per) / per * 10230), places=6
        )
        self.assertEqual(f["nav_frame_chips"], 10230)

    def test_b2b_index_is_bdt_over_1_ms(self):
        c = _ctx("C", 10230, 10.23e6)
        v = dict(range_m=0.08 * C, range_rate_mps=0.0, sat_clk_s=-4e-4)
        f = dr.nav_symbol_fields(c, v, 100, 0.0)
        t_sv = (
            Fraction(1400000100)
            - Fraction(0.08 * C) / Fraction(C)
            + Fraction(-4e-4)
            - 14
        )
        self.assertEqual(f["nav_frame_at_ref"], int(t_sv // Fraction(1, 1000)))

    def test_off_without_the_flag(self):
        c = _ctx("G", 10230, 511500.0, flag=False)
        v = dict(range_m=2e7, range_rate_mps=0.0, sat_clk_s=0.0)
        self.assertIsNone(dr.nav_symbol_fields(c, v, 100, 0.0))

    def test_shipped_phase_moves_the_index_across_a_wrap(self):
        c = _ctx("G", 10230, 511500.0)
        # the model's phase 3 chips into a period; the shipped one 5 chips before its start
        v = dict(range_m=0.0, range_rate_mps=0.0, sat_clk_s=3 / 511500.0)
        base = dr.nav_symbol_fields(c, v, 100, 0.0)
        moved = dr.nav_symbol_fields(c, v, 100, 0.0, shipped_phase_chips=10225.0)
        self.assertEqual(moved["nav_frame_at_ref"], base["nav_frame_at_ref"] - 1)


class IndexAtTheShippedPhase(unittest.TestCase):
    """The tracker counts periods from code_phase_at_ref_chips, one hop after the first-sample
    phase the broker holds: the index is the period of that later phase."""

    def _true_index(self, t_sv_first, hop, chip_rate, per):
        return int((t_sv_first + Fraction(hop) / Fraction(int(chip_rate))) // per)

    def test_a_period_starting_inside_the_hop(self):
        chip_rate, L, hop = 10.23e6, 10230, 52.4
        c = _ctx("C", L, chip_rate)
        per = Fraction(1, 1000)
        for first in (10229.5, 10200.0, 10180.0, 10170.0, 3.0, 5000.0):
            # sat_clk puts the first-sample phase `first` chips into a period
            v = dict(range_m=0.0, range_rate_mps=0.0, sat_clk_s=first / chip_rate)
            f = dr.nav_symbol_fields(c, v, 100, 0.0, shipped_phase_chips=first, at_ref_chips=hop)
            t_sv = Fraction(1400000100) + Fraction(first / chip_rate) - 14
            want = self._true_index(t_sv, hop, chip_rate, per)
            self.assertEqual(f["nav_frame_at_ref"], want, first)
            self.assertAlmostEqual(f["nav_phase_at_ref"], (first + hop) % L, places=3)
            # the node's index for the reference hop: frame0 + whole periods of the shipped phase
            ar = (first + hop) % L
            self.assertEqual(f["nav_frame_at_ref"] + int(ar // L), want)

    def test_without_the_hop_the_index_lags_inside_it(self):
        c = _ctx("C", 10230, 10.23e6)
        v = dict(range_m=0.0, range_rate_mps=0.0, sat_clk_s=10200.0 / 10.23e6)
        old = dr.nav_symbol_fields(c, v, 100, 0.0, shipped_phase_chips=10200.0)
        new = dr.nav_symbol_fields(c, v, 100, 0.0, shipped_phase_chips=10200.0, at_ref_chips=52.4)
        self.assertEqual(new["nav_frame_at_ref"], old["nav_frame_at_ref"] + 1)

    def test_hop_matches_seed_phase_at_ref(self):
        from gnss_broker.fits import seed_phase_at_ref

        c = types.SimpleNamespace(
            args=types.SimpleNamespace(
                chip_rate_hz=10.23e6,
                hops_per_sec=1e6 / 5.12,
                carrier_hz=1207.14e6,
                code_doppler_sign=1.0,
            ),
            drp=types.SimpleNamespace(mod=10230.0),
        )
        for dop in (-3000.0, 0.0, 2500.0):
            self.assertAlmostEqual(
                dr._at_ref_hop_chips(c, dop),
                seed_phase_at_ref(100.0, dop, 10.23e6, 1e6 / 5.12, 1207.14e6, 1.0, 10230.0)
                - 100.0,
                places=9,
            )


def _push(seed, lc_seg, trim=0.0, code_len=10230):
    """stage_push_seeds on one seed: the posted copy."""
    from gnss_broker import seeding

    c = types.SimpleNamespace(
        seeds={7: dict(seed)},
        dls=types.SimpleNamespace(trim={7: trim} if trim else {}),
        lc_seg=lc_seg,
        code_len=code_len,
        jrc=None,
        probe_set=set(),
        args=types.SimpleNamespace(rrate_command=False),
        rr_cmd_new={},
        rf=types.SimpleNamespace(cmd_applied={}),
        payload=[],
    )
    seeding.stage_push_seeds(c)
    return c.payload[0]


class OverlayIndexOverLongPhase(unittest.TestCase):
    """L1C-P / B1C-P (lc_seg 1800, the at-ref phase mod 18 s): the node adds the at-ref phase's
    whole periods to nav_frame_at_ref, so the broker ships the index of phase 0's period.
    """

    def _seed(self, k, within):
        cp = k * 10230 + within
        return dict(
            code_phase_chips=cp,
            code_phase_at_ref_chips=cp,
            # the period at ref: absolute, k into the 18 s
            nav_frame_at_ref=1_000_000 + k,
            nav_phase_at_ref=within,
            nav_frame_chips=10230,
        )

    def test_index_of_phase_zero(self):
        d = _push(self._seed(850, 4321.5), 1800)
        self.assertEqual(d["nav_frame_at_ref"], 1_000_000)
        # what the node computes for the period at ref: the true one
        self.assertEqual(
            d["nav_frame_at_ref"] + int(d["code_phase_at_ref_chips"] // 10230),
            1_000_850,
        )

    def test_with_a_trim_across_a_period(self):
        d = _push(self._seed(850, 10229.0), 1800, trim=3.0)
        # the trim moves the period at ref on by one; the node's sum still lands on it
        self.assertEqual(
            d["nav_frame_at_ref"] + int(d["code_phase_at_ref_chips"] // 10230),
            1_000_851,
        )

    def test_b3i_symbol_is_the_bdt_bit(self):
        """bds_b3i (BDS_B3I_NH: lc_seg 20, a 20 ms D1 bit per NH period): the node's symbol
        index (gnssNavSymbolRing.hpp nav_symbol_index) is floor(BDT ms / 20), the site's sym0."""
        k, within, bdt_ms = 13, 4321.5, 20 * 5_000_000 + 13
        seed = dict(
            code_phase_chips=k * 10230 + within,
            code_phase_at_ref_chips=k * 10230 + within,
            nav_frame_at_ref=bdt_ms,
            nav_phase_at_ref=within,
            nav_frame_chips=10230,
        )
        d = _push(seed, 20)
        frame0, per = d["nav_frame_at_ref"], 20
        a, r = frame0 // per, frame0 % per
        node = a + int((r * 10230 + d["code_phase_at_ref_chips"]) // 204600)
        self.assertEqual(node, bdt_ms // 20)

    def test_b1i_symbol_is_the_bdt_bit(self):
        """bds_b1i (BDS_B1I_NH: lc_seg 20, B3I's D1 bit per NH period at 2046 chips a period):
        the node's symbol index is floor(BDT ms / 20), the site's B3I sym0."""
        k, within, bdt_ms = 13, 1234.5, 20 * 5_000_000 + 13
        seed = dict(
            code_phase_chips=k * 2046 + within,
            code_phase_at_ref_chips=k * 2046 + within,
            nav_frame_at_ref=bdt_ms,
            nav_phase_at_ref=within,
            nav_frame_chips=2046,
        )
        d = _push(seed, 20, code_len=2046)
        frame0, per = d["nav_frame_at_ref"], 20
        a, r = frame0 // per, frame0 % per
        node = a + int((r * 2046 + d["code_phase_at_ref_chips"]) // 40920)
        self.assertEqual(node, bdt_ms // 20)

    def test_one_period_chain_unchanged(self):
        s = self._seed(0, 4321.5)
        self.assertEqual(_push(s, 1)["nav_frame_at_ref"], 1_000_000)
        s = dict(s, nav_frame_at_ref=1_000_000)
        s.pop("code_phase_at_ref_chips")
        self.assertEqual(_push(s, 1800)["nav_frame_at_ref"], 1_000_000)


if __name__ == "__main__":
    unittest.main()
