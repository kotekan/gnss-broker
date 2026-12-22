"""--detectors-prns-from-table: the detection lists and the search follow the TLE table.

    python3 -m gnss_broker.test_tablecodes      # from python/scripts/gnss
"""

import types
import unittest

from gnss_broker import tablecodes as tc


def _rec(name, t0=0.0, t1=600.0):
    return {"name": name, "t0_gpst": t0, "t1_gpst": t1}


EPH = {
    ("X", 823): [_rec("CS2026-060 68353 P1"), _rec("CS2026-060 68358 P1")],
    ("X", 1209): [_rec("CS2026-060 68353 P2"), _rec("CS2026-060 68358 P2")],
    ("X", 25): [_rec("CS05 69582 P1", 5000.0, 5600.0)],
    ("X", 1365): [_rec("CS05 69582 P2", 5000.0, 5600.0)],
    ("X", 24): [_rec("CS2025-007 62577 P1", 1000.0, 1600.0)],
}


def _args():
    return types.SimpleNamespace(
        detectors_prns=[25, 1365, 24], detections_pair={25: 1365}, signal="cs_1176"
    )


class Lists(unittest.TestCase):
    def test_codes(self):
        """Two satellites on one pair of codes give that pair once; a lone pilot gives none."""
        pilots, pairs = tc.table_codes(EPH)
        self.assertEqual(pilots, {823, 25, 24})
        self.assertEqual(pairs, {823: 1209, 25: 1365})

    def test_ambiguous(self):
        self.assertEqual(tc.unambiguous({(1, 2), (1, 3), (4, 5), (6, 6)}), {4: 5})

    def test_learn_grows_only(self):
        """The configured lists stay, a new satellite's codes are added once, and a table without
        them takes nothing away. The parser's default lists are not written to."""
        a = _args()
        first = a.detectors_prns
        s = tc.TableCodes()
        s.learn(a, EPH)
        self.assertEqual(s.codes, [25, 1365, 24, 823, 1209])
        self.assertEqual(a.detections_pair, {25: 1365, 823: 1209})
        self.assertEqual(first, [25, 1365, 24])
        s.learn(a, {("X", 25): EPH[("X", 25)]})
        self.assertEqual(s.codes, [25, 1365, 24, 823, 1209])
        self.assertIn(823, s.pilots)

    def test_configured_pair_wins(self):
        a = _args()
        a.detections_pair = {823: 7}
        tc.TableCodes().learn(a, EPH)
        self.assertEqual(a.detections_pair, {823: 7, 25: 1365})

    def test_guowang_names(self):
        """A GuoWang record names no role: its table adds nothing."""
        a = _args()
        tc.TableCodes().learn(a, {("W", 5): [_rec("DIGUI-57")]})
        self.assertEqual(a.detectors_prns, [25, 1365, 24])


class Own(unittest.TestCase):
    """A code is seeded from detections only while a search can detect it."""

    def _own(self, held, t_gpst):
        a, s = _args(), tc.TableCodes()
        s.learn(a, EPH)
        if held is not None:
            s.held["ep"] = held
        s.own(a, ["ep"], t_gpst)
        return a.detectors_prns

    def test_held(self):
        self.assertEqual(self._own([823, 24], 300.0), [25, 1365, 24, 823, 1209])

    def test_no_place(self):
        """A pilot left out of a full search, and its partner, go to the model."""
        self.assertEqual(self._own([24, 1000], 300.0), [25, 1365, 24])

    def test_configured_pilot_without_place(self):
        self.assertEqual(self._own([823, 24], 5100.0), [24, 823, 1209])

    def test_list_unknown(self):
        """Before the search's list is known the chain runs on its configured lists."""
        self.assertEqual(self._own(None, 300.0), [25, 1365, 24])


class Search(unittest.TestCase):
    def test_place(self):
        """A rising pilot takes a spare first, then a set satellite's place, never a risen one's."""
        self.assertEqual(
            tc.search_list([25, 1000, 24], {25, 24, 823}, {823, 24}),
            ([25, 823, 24], []),
        )
        self.assertEqual(
            tc.search_list([25, 24], {25, 24, 823}, {823, 24}), ([823, 24], [])
        )
        self.assertEqual(
            tc.search_list([25, 24], {25, 24, 823}, {823, 24, 25}), ([25, 24], [823])
        )

    def _run(self, prns, t_gpst=300.0, cycles=(100.0, 101.0), fail=()):
        """The POSTs of stage_table_codes over `cycles`; those numbered in `fail` raise."""
        posts, gets = [], []

        def get(url, timeout=0):
            gets.append(url)
            return {"cs_1176_search": {"prns": list(prns)}}

        def post(url, body, timeout=0):
            posts.append((url, body["prns"]))
            if len(posts) - 1 in fail:
                raise OSError("down")

        saved = tc._get, tc._post, tc._log, tc._log_rl
        tc._get, tc._post = get, post
        tc._log = tc._log_rl = lambda *a, **k: None
        ctx = types.SimpleNamespace(
            args=_args(), detectors=["http://h:1/cs_1176_search"], t0=0.0
        )
        try:
            s = tc.TableCodes()
            for ctx.t0 in cycles:
                tc.stage_table_codes(ctx, s, EPH, t_gpst)
        finally:
            tc._get, tc._post, tc._log, tc._log_rl = saved
        self.assertEqual(set(gets), {"http://h:1/config"})
        return posts, len(gets)

    URL = "http://h:1/cs_1176_search/set_prns"

    def test_post(self):
        """The list goes whole, at its own size, once per POLL_S, and again to a search that may
        have restarted; its config is read once."""
        posts, n = self._run([25, 24], cycles=(100.0, 101.0, 131.0))
        self.assertEqual(posts, [(self.URL, [823, 24])] * 2)
        self.assertEqual(n, 1)

    def test_failed_post(self):
        """After a failed POST the config is read again, since the search may hold another size."""
        posts, n = self._run([25, 24], cycles=(100.0, 131.0), fail=(0,))
        self.assertEqual(posts, [(self.URL, [823, 24])] * 2)
        self.assertEqual(n, 2)

    def test_unchanged(self):
        """With every pilot in the sky held, or none up, the config's own list is given."""
        self.assertEqual(self._run([823, 24])[0], [(self.URL, [823, 24])])
        self.assertEqual(self._run([25, 24], t_gpst=9000.0)[0], [(self.URL, [25, 24])])


if __name__ == "__main__":
    unittest.main()
