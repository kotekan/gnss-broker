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
    return dict(prn=prn, catnum=catnum, name="DIGUI-138", t0_gpst=t0, t1_gpst=t1, dt=10.0, toe_gpst=t0,
                tle_epoch_gpst=EPOCH, clk_s=2.4e-6, pos=[], vel=[])


def term(first, to, clk_s=-2.33e-6, last_pass=False, **kw):
    t = dict(catnum=67436, gated=True, tle_epoch_gpst=EPOCH, first_lock_gpst=first, fit_to_gpst=to,
             ended=last_pass, clk_sigma_s=1e-7, last_pass=last_pass,
             corr=dict(along_dt_s=-0.47, dR_m=0.0, dN_m=0.0, clk_s=clk_s, clk_rate=0.0, clk_ref_gpst=to, src="site"))
    t.update(kw)
    return t


def last_pass(first, to, ref, **kw):
    return term(first, to, clk_s=-9.9e-6, last_pass=True, sigma_ref_gpst=ref, sigma0_s=0.05e-6,
                sigma_rate=0.16e-6 / 3600.0, **kw)


class SiteTerms(unittest.TestCase):
    def test_pass_term_beats_prior(self):
        r = rec(G0, G0 + 600)
        t = T.site_term([last_pass(G0 - 3600, G0 + 7200, G0 - 3600), term(G0 + 60, G0 + 300)], r)
        self.assertFalse(t["last_pass"])
        self.assertEqual(t["corr"]["clk_s"], -2.33e-6)

    def test_prior_sigma_grows_with_age(self):
        tle = dict(records=[rec(G0 + 1800, G0 + 2400), rec(G0 + 8 * 3600, G0 + 8 * 3600 + 600)])
        doc = T.build(tle, [], [last_pass(G0, G0 + 9 * 3600, G0)])
        s = [r["clk_sigma_s"] for r in doc["records_corr"][:2]]
        self.assertAlmostEqual(s[0], 0.05e-6 + 0.16e-6 * 0.5, places=12)  # half an hour: seedable
        self.assertLess(s[0] * 2.046e6, 0.5)
        self.assertAlmostEqual(s[1], 0.05e-6 + 0.16e-6 * 8, places=12)  # 8 h: left to a search
        self.assertGreater(s[1] * 2.046e6, 0.5)

    def test_prior_sigma_capped(self):
        tle = dict(records=[rec(G0 + 400 * 3600, G0 + 400 * 3600 + 600)])
        doc = T.build(tle, [], [last_pass(G0, G0 + 500 * 3600, G0)])
        self.assertEqual(doc["records_corr"][0]["clk_sigma_s"], T.CLK_SIGMA_TLE_S)

    def test_record_without_term_keeps_tle_sigma(self):
        doc = T.build(dict(records=[rec(G0, G0 + 600, catnum=1)]), [], [term(G0, G0 + 300)])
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
