#!/usr/bin/env python3
"""gw_nav_table's site terms: a pass term over a prior, a prior's record sigma growing with its
age, and a stale stream ignored."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gw_nav_table as T  # noqa: E402

G0 = 1480950000.0
EPOCH = 1480793561.646


def rec(t0, t1, catnum=67436, prn=1561):
    return dict(
        prn=prn,
        catnum=catnum,
        name="DIGUI-138",
        t0_gpst=t0,
        t1_gpst=t1,
        dt=10.0,
        toe_gpst=t0,
        tle_epoch_gpst=EPOCH,
        clk_s=2.4e-6,
        pos=[],
        vel=[],
    )


def term(first, to, clk_s=-2.33e-6, last_pass=False, **kw):
    t = dict(
        catnum=67436,
        gated=True,
        tle_epoch_gpst=EPOCH,
        first_lock_gpst=first,
        fit_to_gpst=to,
        ended=last_pass,
        clk_sigma_s=1e-7,
        last_pass=last_pass,
        corr=dict(
            along_dt_s=-0.47,
            dR_m=0.0,
            dN_m=0.0,
            clk_s=clk_s,
            clk_rate=0.0,
            clk_ref_gpst=to,
            src="site",
        ),
    )
    t.update(kw)
    return t


def last_pass(first, to, ref, **kw):
    return term(
        first,
        to,
        clk_s=-9.9e-6,
        last_pass=True,
        sigma_ref_gpst=ref,
        sigma0_s=0.05e-6,
        sigma_rate=0.16e-6 / 3600.0,
        **kw,
    )


NOW = 1798060000.0


def own(t0, t1, catnum=62973, clk_s=-0.383e-6):
    return dict(
        rec(t0, t1, catnum=catnum, prn=1234),
        clk_s=clk_s,
        clk_sigma_s=5e-8,
        source="own",
    )


def live(checks, age_s=10.0):
    return dict(generated_unix=NOW - age_s, sat_checks=checks)


def sat(catnum=62973, err_us=1.45, n=2, age_h=1.0):
    return dict(
        catnum=catnum,
        prn=1234,
        arc_err_us=err_us,
        n_issues=n,
        t_unix=NOW - age_h * 3600.0,
    )


class SenderClock(unittest.TestCase):
    """A sender whose broadcast clock the site measured off: DIGUI-13 (62973), 2026-12-23."""

    def build(self, recs, nav=(), checks=(), sats=()):
        return T.build(
            dict(records=recs),
            list(nav),
            [],
            list(checks),
            0.0,
            T.site_sats(live(list(sats)), NOW),
            NOW,
        )

    def test_own_orbit_record_takes_the_measured_error(self):
        r = self.build([own(G0, G0 + 600)], sats=[sat()])["records_corr"][0]
        self.assertAlmostEqual(
            r["clk_s"] + r["corr"]["clk_s"], -0.383e-6 - 1.45e-6, places=12
        )
        self.assertEqual(
            (r["corr"]["src"], r["corr"]["n_issues"], r["corr"]["age_h"]),
            ("site arc history", 2, 1.0),
        )
        self.assertEqual(r["corr"]["arc_err_us"], 1.45)
        self.assertEqual(r["clk_sigma_s"], T.SITE_ARC_SIGMA_S)

    def test_only_that_sender_and_only_a_measurement_that_counts(self):
        for sats in (
            [sat(catnum=1)],
            [sat(err_us=0.07)],
            [sat(n=1)],
            [sat(age_h=49.0)],
        ):
            doc = self.build([own(G0, G0 + 600)], sats=sats)
            self.assertNotIn("corr", doc["records_corr"][0])
            self.assertEqual(doc["site_corr"]["own"], 0)
        self.assertEqual(T.site_sats(live([sat()], age_s=T.SITE_STALE_S + 1), NOW), {})

    def test_tle_record_is_left_to_its_term(self):
        doc = self.build([rec(G0, G0 + 600, catnum=62973)], sats=[sat()])
        self.assertNotIn("corr", doc["records_corr"][0])

    def test_arc_takes_its_own_check_then_the_history(self):
        arc = dict(
            rec(G0, G0 + 700, catnum=62973, prn=1234), source="nav", clk_s=-0.4e-6
        )
        chk = lambda e, n: dict(catnum=62973, toe_gpst=G0, n_rows=n, arc_err_us=e)
        c = lambda **kw: self.build([], nav=[arc], **kw)["records_corr"][0].get("corr")
        self.assertEqual(c(sats=[sat()])["src"], "site arc history")
        self.assertEqual(
            c(sats=[sat()], checks=[chk(1.52, 50)])["src"], "site arc history"
        )  # too few rows yet
        own_check = c(sats=[sat()], checks=[chk(1.52, 300)])
        self.assertEqual(
            (own_check["src"], own_check["arc_err_us"]), ("site arc check", 1.52)
        )
        self.assertIsNone(
            c(sats=[sat()], checks=[chk(0.05, 300)])
        )  # this issue measured fine
        self.assertIsNone(c())


class SiteChecksAlone(unittest.TestCase):
    """--site-checks without --site-live: the sender checks reach a table that has no terms."""

    def test_a_table_with_no_terms_is_corrected(self):
        terms, checks, sats = T.site_checks(live([sat()]), None, NOW)
        self.assertEqual((terms, checks), ([], []))
        doc = T.build(
            dict(records=[own(G0, G0 + 600)]), [], terms, checks, 0.0, sats, NOW
        )
        self.assertEqual(doc["records_corr"][0]["corr"]["src"], "site arc history")
        self.assertEqual(doc["records"], [T.SENTINEL])

    def test_the_stream_terms_are_kept(self):
        t = [term(G0, G0 + 300)]
        self.assertIs(T.site_checks(live([sat()]), t, NOW)[0], t)

    def test_a_stale_file_gives_nothing(self):
        terms, checks, sats = T.site_checks(
            live([sat()], age_s=T.SITE_STALE_S + 1), None, NOW
        )
        self.assertEqual((terms, checks, sats), ([], [], {}))


class SiteTerms(unittest.TestCase):
    def test_pass_term_beats_prior(self):
        r = rec(G0, G0 + 600)
        t = T.site_term(
            [last_pass(G0 - 3600, G0 + 7200, G0 - 3600), term(G0 + 60, G0 + 300)], r
        )
        self.assertFalse(t["last_pass"])
        self.assertEqual(t["corr"]["clk_s"], -2.33e-6)

    def test_prior_sigma_grows_with_age(self):
        tle = dict(
            records=[rec(G0 + 1800, G0 + 2400), rec(G0 + 8 * 3600, G0 + 8 * 3600 + 600)]
        )
        doc = T.build(tle, [], [last_pass(G0, G0 + 9 * 3600, G0)])
        s = [r["clk_sigma_s"] for r in doc["records_corr"][:2]]
        self.assertAlmostEqual(
            s[0], 0.05e-6 + 0.16e-6 * 0.5, places=12
        )  # half an hour: seedable
        self.assertLess(s[0] * 2.046e6, 0.5)
        self.assertAlmostEqual(
            s[1], 0.05e-6 + 0.16e-6 * 8, places=12
        )  # 8 h: left to a search
        self.assertGreater(s[1] * 2.046e6, 0.5)

    def test_prior_sigma_capped(self):
        tle = dict(records=[rec(G0 + 400 * 3600, G0 + 400 * 3600 + 600)])
        doc = T.build(tle, [], [last_pass(G0, G0 + 500 * 3600, G0)])
        self.assertEqual(doc["records_corr"][0]["clk_sigma_s"], T.CLK_SIGMA_TLE_S)

    def test_record_without_term_keeps_tle_sigma(self):
        doc = T.build(
            dict(records=[rec(G0, G0 + 600, catnum=1)]), [], [term(G0, G0 + 300)]
        )
        self.assertEqual(doc["records_corr"][0]["clk_sigma_s"], T.CLK_SIGMA_TLE_S)
        self.assertNotIn("corr", doc["records_corr"][0])

    def test_feed_term_with_prior_key_is_a_pass_term(self):
        # gw_pass_feed's terms carry "prior": True when their fit used a prior; no sigma fields
        t = term(G0 + 60, G0 + 300)
        del t["last_pass"]
        t["prior"] = True
        doc = T.build(dict(records=[rec(G0, G0 + 600)]), [], [t])
        r = doc["records_corr"][0]
        self.assertEqual(r["clk_sigma_s"], 1e-7)
        self.assertEqual(r["corr"]["clk_s"], -2.33e-6)

    def test_stale_stream_ignored(self):
        now = 1796915431.9
        fresh = dict(generated_unix=now - 2, terms=[term(G0, G0 + 300)])
        self.assertEqual(len(T.stream_terms(fresh, now)), 1)
        self.assertEqual(T.stream_terms(dict(fresh, generated_unix=now - 60), now), [])
        self.assertEqual(T.stream_terms(None, now), [])


if __name__ == "__main__":
    unittest.main()
