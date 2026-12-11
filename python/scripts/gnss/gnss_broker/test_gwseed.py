"""The GuoWang seed export (--gw-seed-out, gnss_broker/gwseed.py): CHORD's tracked clocks in the
site receiver's clock-stream schema.

    python3 -m gnss_broker.test_gwseed      # from python/scripts/gnss

The sign is pinned end to end: a satellite whose clock is the record's plus d puts the replica
the DLL holds at the model's phase (deadreckon.gw_nav_frame, the code-phase convention
cp_predicted reduces) moved by d; the tracker residual (trkresid.residuals) of that phase is
f_chip * d; the term's corr.clk_s is the record's clock plus d; and the site's table builder
(guowang/gw_nav_table.build, the same as the site's) gives the record that clock at the term's
epoch (gnss_ephemeris._gw_clk). Then the schema the site reads, its 15 s staleness, the gating,
the pass's first lock, and a writer that never blocks its caller.
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from types import SimpleNamespace

import gnss_ephemeris as ge
from gnss_broker import gwseed, trkresid
from gnss_broker.deadreckon import gw_nav_frame

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "guowang"))
import gw_nav_table  # noqa: E402

F_CHIP = 2.046e6
F_C = 1202.025e6
L = 4092
HPS = 195312.5
G0 = 1481034000.0  # GPST of sample 0
T_NOW = 86400.0 * 3 + 123.456  # capture age of the residual's epoch, s
CLK_REC = -3.4314e-6  # the table record's clock (-theta)
CLK_RX = 1234.567  # the receiver clock, chips


def _row(**kw):
    v = dict(
        range_m=1.234567e6,
        range_rate_mps=-2400.0,
        sat_clk_s=CLK_REC,
        tgd_s=0.0,
        el=4.5,
        catnum=67530,
        name="DIGUI-154",
        tle_epoch_gpst=1481007452.848,
        clk_rate=0.0,
    )
    v.update(kw)
    return v


def _rng(v, t_abs):
    return v["range_m"] + v["range_rate_mps"] * (t_abs - T_NOW)


def _model(v, t_abs):
    """The model's code phase without the receiver clock, by the broker's own convention:
    gw_nav_frame's phase, which cp_predicted reduces mod the 2 ms frame."""
    return gw_nav_frame(
        G0,
        t_abs,
        _rng(v, t_abs),
        v["sat_clk_s"],
        0.0,
        F_CHIP,
        scale_s=0,
        modulus_s=None,
    )[1]


def _records(v, d, dop=-9600.0, n=8):
    """n records whose replica sits where a satellite with clock sat_clk_s + d puts it, plus
    the receiver clock: (hop, cp_arg, dop), cp_arg solved so phys_chips gives that phase.
    """
    hps = Fraction(HPS).limit_denominator(10**6)
    out = []
    for k in range(n):
        hop = int(round((T_NOW - 0.02 * k) * HPS))
        t_abs = hop / HPS
        want = (_model(dict(v, sat_clk_s=v["sat_clk_s"] + d), t_abs) + CLK_RX) % L
        base = trkresid.phys_chips(0.0, dop, hop, hps, F_CHIP, F_C, L)
        out.append((hop, (want - base) % L, dop))
    return out


def _residual(v, d):
    return trkresid.residuals(
        {831: _records(v, d)},
        {("W", 831): v},
        "W",
        _model,
        CLK_RX,
        0.0,
        T_NOW,
        HPS,
        F_CHIP,
        F_C,
        L,
    )


FLEET = {831: {"present": True, "coh_row": {"coherence_s": 0.8}}}


class TestSign(unittest.TestCase):
    def test_a_later_clock_is_a_positive_residual_and_adds_to_the_record(self):
        v = _row()
        for d in (0.37e-6, -0.21e-6, 3.1e-6, -45e-6):
            res = _residual(v, d)
            self.assertAlmostEqual(res[831]["chips"], F_CHIP * d, places=5)
            terms = gwseed.seed_terms(
                res, FLEET, {("W", 831): v}, "W", G0 + T_NOW, F_CHIP, gwseed.PassBook()
            )
            self.assertEqual(len(terms), 1)
            self.assertAlmostEqual(terms[0]["corr"]["clk_s"], CLK_REC + d, delta=1e-12)

    def test_the_site_table_takes_the_clock(self):
        # The site's own TLE record of the satellite carries its own theta; the term replaces it.
        v = _row()
        d = 0.37e-6
        terms = gwseed.seed_terms(
            _residual(v, d),
            FLEET,
            {("W", 831): v},
            "W",
            G0 + T_NOW,
            F_CHIP,
            gwseed.PassBook(),
        )
        rec = dict(
            prn=831,
            catnum=67530,
            name="DIGUI-154",
            clk_s=CLK_REC + 1.5e-6,
            tle_epoch_gpst=v["tle_epoch_gpst"],
            t0_gpst=G0 + T_NOW - 300.0,
            t1_gpst=G0 + T_NOW + 600.0,
            toe_gpst=G0 + T_NOW,
            dt=10.0,
            pos=[[7.0e6, 0.0, 0.0]] * 91,
            vel=[[0.0, 7.0e3, 0.0]] * 91,
        )
        doc = gw_nav_table.build(dict(records=[rec]), [], terms)
        (got,) = [r for r in doc["records_corr"] if r.get("catnum") == 67530]
        got = dict(got, sys="W")
        self.assertAlmostEqual(ge._gw_clk(got, G0 + T_NOW), CLK_REC + d, delta=1e-12)
        self.assertAlmostEqual(
            ge._gw_clk(got, G0 + T_NOW + 200.0), CLK_REC + d, delta=1e-12
        )
        self.assertEqual(got["clk_sigma_s"], terms[0]["clk_sigma_s"])
        # Another TLE epoch is another element set: the site leaves that record alone.
        other = dict(rec, tle_epoch_gpst=rec["tle_epoch_gpst"] + 2.0)
        doc = gw_nav_table.build(dict(records=[other]), [], terms)
        self.assertNotIn("corr", doc["records_corr"][0])

    def test_the_record_clock_is_the_tables_not_the_group_delay(self):
        v = _row(sat_clk_s=CLK_REC + 2e-9, tgd_s=2e-9)
        terms = gwseed.seed_terms(
            _residual(v, 0.0),
            FLEET,
            {("W", 831): v},
            "W",
            G0 + T_NOW,
            F_CHIP,
            gwseed.PassBook(),
        )
        self.assertAlmostEqual(terms[0]["corr"]["clk_s"], CLK_REC, delta=1e-12)


def _trk(chips=0.5, n=64, sd=0.05):
    return {831: {"chips": chips, "n": n, "sd": sd}}


def _terms(trk=None, fleet=None, pd=None, passes=None, t=G0 + T_NOW, probes=()):
    return gwseed.seed_terms(
        _trk() if trk is None else trk,
        FLEET if fleet is None else fleet,
        {("W", 831): _row()} if pd is None else pd,
        "W",
        t,
        F_CHIP,
        gwseed.PassBook() if passes is None else passes,
        probes,
    )


class TestSchemaAndGates(unittest.TestCase):
    def test_the_fields_the_site_reads(self):
        (t,) = _terms()
        doc = gwseed.seed_doc([t], now_unix=1796999717.0)
        self.assertEqual(doc["schema"], "chord-gw-seed/1")
        self.assertIsInstance(doc["terms"], list)
        self.assertEqual(doc["generated_unix"], 1796999717.0)
        self.assertIs(type(t["catnum"]), int)
        self.assertIs(type(t["prn"]), int)
        self.assertIs(t["gated"], True)
        self.assertIs(t["ended"], False)
        for k in ("first_lock_gpst", "fit_to_gpst", "tle_epoch_gpst", "clk_sigma_s"):
            self.assertIs(type(t[k]), float, k)
        self.assertEqual(t["fit_to_gpst"], G0 + T_NOW)
        self.assertEqual(t["tle_epoch_gpst"], _row()["tle_epoch_gpst"])
        c = t["corr"]
        self.assertEqual(
            sorted(c),
            sorted(
                [
                    "clk_s",
                    "clk_rate",
                    "clk_ref_gpst",
                    "along_dt_s",
                    "dR_m",
                    "dN_m",
                    "src",
                ]
            ),
        )
        self.assertEqual((c["along_dt_s"], c["dR_m"], c["dN_m"]), (0.0, 0.0, 0.0))
        self.assertEqual(
            (c["clk_rate"], c["clk_ref_gpst"], c["src"]), (0.0, G0 + T_NOW, "chord")
        )
        self.assertAlmostEqual(c["clk_s"], CLK_REC + 0.5 / F_CHIP, delta=1e-15)
        self.assertLessEqual(t["clk_sigma_s"], 0.24e-6)
        json.dumps(doc)  # plain JSON
        # The site's reader: its key for a rewrite, and its window over the record.
        gw_nav_table.site_key([t])
        self.assertIs(
            gw_nav_table.site_term(
                [t],
                dict(
                    catnum=67530,
                    tle_epoch_gpst=t["tle_epoch_gpst"],
                    t0_gpst=t["fit_to_gpst"] - 60.0,
                    t1_gpst=t["fit_to_gpst"] + 60.0,
                ),
            ),
            t,
        )

    def test_the_record_rate_is_carried(self):
        (t,) = _terms(pd={("W", 831): _row(clk_rate=1e-11)})
        self.assertEqual(t["corr"]["clk_rate"], 1e-11)

    def test_stale_after_fifteen_seconds(self):
        doc = gwseed.seed_doc(_terms(), now_unix=1000.0)
        self.assertEqual(len(gw_nav_table.stream_terms(doc, 1014.0)), 1)
        self.assertEqual(gw_nav_table.stream_terms(doc, 1016.0), [])

    def test_gates(self):
        def gated(**kw):
            (t,) = _terms(**kw)
            return t["gated"]

        self.assertTrue(gated())
        self.assertFalse(
            gated(fleet={831: {"present": False, "coh_row": {"coherence_s": 1.0}}})
        )
        self.assertFalse(
            gated(fleet={831: {"present": True, "coh_row": {"coherence_s": 0.0}}})
        )
        self.assertFalse(gated(fleet={831: {"present": True}}))
        self.assertFalse(gated(fleet={}))
        self.assertFalse(gated(trk=_trk(n=gwseed.MIN_RECORDS - 1)))
        # sd 2 chips over sqrt(4) is 0.49 us: over half a chip
        self.assertFalse(gated(trk=_trk(n=4, sd=2.0)))
        self.assertFalse(gated(pd={("W", 831): _row(tle_epoch_gpst=None)}))

    def test_sigma_floor_and_scatter(self):
        (t,) = _terms(trk=_trk(n=100, sd=0.0))
        self.assertEqual(t["clk_sigma_s"], gwseed.CLK_SIGMA_FLOOR_S)
        (t,) = _terms(trk=_trk(n=4, sd=0.8))
        self.assertAlmostEqual(t["clk_sigma_s"], 0.8 / 2.0 / F_CHIP)

    def test_no_term_without_a_satellite_or_for_a_probe(self):
        self.assertEqual(_terms(pd={("W", 831): _row(catnum=None)}), [])
        self.assertEqual(_terms(pd={}), [])
        self.assertEqual(_terms(probes={831}), [])

    def test_first_lock_is_this_passes(self):
        book = gwseed.PassBook()
        (a,) = _terms(passes=book, t=1000.0)
        (b,) = _terms(passes=book, t=1300.0)
        self.assertEqual((a["first_lock_gpst"], b["first_lock_gpst"]), (1000.0, 1000.0))
        (c,) = _terms(passes=book, t=1300.0 + gwseed.PASS_GAP_S + 1.0)
        self.assertEqual(c["first_lock_gpst"], 1300.0 + gwseed.PASS_GAP_S + 1.0)


class TestWriter(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "chord_gw_seed.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_atomic(self):
        gwseed.write_atomic(self.path, {"a": 1})
        gwseed.write_atomic(self.path, {"a": 2})
        with open(self.path) as fh:
            self.assertEqual(json.load(fh), {"a": 2})
        self.assertEqual(os.listdir(self.dir.name), ["chord_gw_seed.json"])

    def test_a_stalled_write_never_blocks_the_caller(self):
        started, release = threading.Event(), threading.Event()
        written = []

        def stalled(path, doc):
            started.set()
            release.wait(10.0)  # an NFS stall
            written.append(doc["n"])

        w = gwseed.SeedWriter(self.path, write=stalled)
        w.offer({"n": 1})
        self.assertTrue(started.wait(5.0))
        t0 = time.monotonic()
        for n in (2, 3, 4):
            w.offer({"n": n})
        self.assertLess(time.monotonic() - t0, 0.05)
        release.set()
        deadline = time.monotonic() + 5.0
        while w.written < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        # The newest document is written; those it superseded are dropped, not queued.
        self.assertEqual(written, [1, 4])
        self.assertEqual(w.dropped, 2)

    def test_a_failed_write_is_counted(self):
        def broken(path, doc):
            raise OSError("Stale file handle")

        w = gwseed.SeedWriter(self.path, write=broken)
        w.offer({"n": 1})
        deadline = time.monotonic() + 5.0
        while w.errors < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual((w.errors, w.last_err), (1, "Stale file handle"))

    def _ctx(self, trk):
        return SimpleNamespace(
            args=SimpleNamespace(gw_seed_out=self.path, chip_rate_hz=F_CHIP),
            drp=SimpleNamespace(t_now_abs=T_NOW, tag="W"),
            dllp=SimpleNamespace(trk=trk, fleet=FLEET),
            dr_state={"pd": {("W", 831): _row()}},
            utc0_sample0=1796999000.0,
            dr_eph_mod=ge,
            probe_set=set(),
        )

    def _wait_doc(self):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                with open(self.path) as fh:
                    return json.load(fh)
            except (OSError, ValueError):
                time.sleep(0.01)
        self.fail("no seed file")

    def test_the_stage_writes_the_cycle(self):
        logs = []
        saved = (gwseed._log, gwseed._log_rl)
        gwseed._log = logs.append
        gwseed._log_rl = lambda k, m, every_s=0.0: logs.append(m)
        try:
            terms = gwseed.stage_gw_seed(self._ctx(_trk()))
            doc = self._wait_doc()
        finally:
            gwseed._log, gwseed._log_rl = saved
        self.assertEqual(doc["schema"], gwseed.SCHEMA)
        self.assertLess(abs(time.time() - doc["generated_unix"]), 5.0)
        self.assertEqual([t["catnum"] for t in doc["terms"]], [67530])
        self.assertEqual(doc["terms"], json.loads(json.dumps(terms)))
        self.assertEqual(
            doc["terms"][0]["fit_to_gpst"], ge.gpst_of_utc(1796999000.0 + T_NOW)
        )
        self.assertTrue(any("GWSEED 1 term(s), 1 gated" in m for m in logs))

    def test_no_clock_writes_an_empty_list(self):
        saved = (gwseed._log, gwseed._log_rl)
        gwseed._log = lambda m: None
        gwseed._log_rl = lambda k, m, every_s=0.0: None
        try:
            gwseed.stage_gw_seed(self._ctx({}))
            doc = self._wait_doc()
        finally:
            gwseed._log, gwseed._log_rl = saved
        self.assertEqual(doc["terms"], [])

    def test_off_without_the_flag(self):
        ctx = self._ctx(_trk())
        ctx.args.gw_seed_out = None
        self.assertIsNone(gwseed.stage_gw_seed(ctx))
        self.assertFalse(os.path.exists(self.path))


if __name__ == "__main__":
    unittest.main()
