#!/usr/bin/env python3
"""The fold's power stage: what it spools is what gnss_l0_power.spool_halves reads back."""
import os
import tempfile
import unittest

import numpy as np

import gnss_cube_power as gp
import gnss_l0_power as lp
import gnss_rec_read as rr

T0 = 1798020000.0  # 2026-12-23T10:00:00Z


def frame(rng, prns, n_slot=6, n_bin=3, n_elem=128):
    a = dict(
        n_rec=np.zeros(n_slot, np.int32),
        prn=np.zeros(n_slot, np.int16),
        w=np.zeros((n_slot, n_bin), np.float32),
        energy=np.zeros((n_slot, n_bin), np.float32),
        incoh=np.zeros((n_slot, n_bin, n_elem), np.float32),
        freq_id_lo=np.array([6020, 6021, 6022]),
        freq_id_hi=np.array([6020, 6021, 6022]),
    )
    for i, p in enumerate(prns):
        s = 2 * i  # live slots among empty ones
        a["n_rec"][s], a["prn"][s] = 96, p
        a["w"][s] = 96
        a["energy"][s] = rng.uniform(1, 2, n_bin)
        a["incoh"][s] = rng.uniform(1, 2, (n_bin, n_elem))
    return a


class TestSpool(unittest.TestCase):
    def test_round_trip_hours_and_flushes(self):
        rng = np.random.default_rng(1)
        h = {"chain": "cx19//gnss1_gps_l5_n2assemble"}
        snd = "cx19_gnss1_gps_l5_n2assemble"
        with tempfile.TemporaryDirectory() as d:
            sp = gp.PowerSpool(d, log=lambda m: None, floor_gb=0)
            sent = []
            for k, t in enumerate(
                (T0 - 2.0, T0 + 1.0, T0 + 2.0, T0 + 3599.5, T0 + 3600.5)
            ):
                a = frame(rng, [3, 10][: 1 + k % 2])
                sp.add(h, a, t, "p5", snd, "20261223")
                sent.append((t, a))
                if k == 2:
                    sp.flush()  # the hour's rows come in two files
            sp.close()
            self.assertEqual(sp.stats["errors"], 0)
            self.assertEqual(
                sorted(os.listdir(d)), ["20261223T09", "20261223T10", "20261223T11"]
            )
            halves, files, problems = lp.spool_halves(
                d, "gps_l5", "20261223T10", T0, T0 + 3600, []
            )
            self.assertEqual(problems, [])
            self.assertEqual(len(files), 2)
            (k,) = halves
            self.assertEqual(k, ("cx19", 1, (6020, 6021, 6022)))
            e = halves[k]
            want = [(t, a) for t, a in sent if T0 <= t < T0 + 3600]
            n = sum(int((a["n_rec"] > 0).sum()) for _, a in want)
            self.assertEqual(len(e["t"]), n)
            live = [a["n_rec"] > 0 for _, a in want]
            np.testing.assert_array_equal(
                e["power"],
                np.concatenate([a["incoh"][m] for (_, a), m in zip(want, live)]),
            )
            np.testing.assert_array_equal(
                e["energy"],
                np.concatenate([a["energy"][m] for (_, a), m in zip(want, live)]),
            )
            np.testing.assert_array_equal(e["n"], 96)
            np.testing.assert_array_equal(
                e["t"],
                np.concatenate([np.full(m.sum(), t) for (t, _), m in zip(want, live)]),
            )
            # no table: no row has a direction, none is invented
            self.assertTrue(np.all(e["flags"] == rr.NO_DIRECTION))
            self.assertTrue(np.all(e["kind"] == 0))

    def test_a_bad_frame_is_counted_not_raised(self):
        with tempfile.TemporaryDirectory() as d:
            sp = gp.PowerSpool(d, log=lambda m: None, floor_gb=0)
            sp.add(
                {"chain": "cx19//gnss0_gps_l5_n2assemble"},
                {},
                T0,
                "p5",
                "s",
                "20261223",
            )
            sp.close()
            self.assertEqual(sp.stats["errors"], 1)
            self.assertEqual(os.listdir(d), [])

    def test_kind_follows_the_tracked_descriptors(self):
        import sys

        sys.path.insert(
            0, os.path.join(lp.HERE, "..", "..", "..", "scripts", "gnss", "site")
        )
        import nav_symbol_relay as nsr

        tr = lp.tracked()
        sets = (set(lp.PILOT), set(lp.UNWIPED), set(lp.RELAY_SINCE))
        for sig, d in tr.items():  # every tracked descriptor is in exactly one class
            self.assertEqual(sum(d in x for x in sets), 1, (sig, d))
        self.assertEqual(sorted(lp.KIND), sorted(tr))
        relayed = {d for sig in nsr.SIG_DESC for d in nsr.sig_descs(sig)}
        # what the relay sends and a node tracks is exactly the "not known" class
        self.assertEqual(relayed & set(tr.values()), set(lp.RELAY_SINCE))
        for sig, k in (
            ("gps_l2c", 0),
            ("qzss_l2c", 0),
            ("gps_l2pw", 1),
            ("gps_l1ca", 1),
        ):
            self.assertEqual(lp.kind_at(sig, np.array([1.8e9])).tolist(), [k], sig)
        t = np.array(
            [lp._unix("2026-12-12T01:00:00Z"), lp._unix("2026-12-12T02:00:00Z")]
        )
        np.testing.assert_array_equal(lp.kind_at("gw_1202", t), [1, 2])

    def test_an_hour_waits_until_every_sender_is_past_it(self):
        rng = np.random.default_rng(2)
        a_, b_ = "cx19_gnss0_gps_l5_n2assemble", "cx27_gnss1_gps_l5_n2assemble"
        with tempfile.TemporaryDirectory() as d:
            sp = gp.PowerSpool(d, log=lambda m: None, floor_gb=0)

            def put(snd, t):
                h = {"chain": snd.replace("_", "//", 1)}
                sp.add(h, frame(rng, [3]), t, "p5", snd, "20261223")
                sp.flush()

            ready = lambda: lp.spool_ready(d, "gps_l5", T0, T0 + 3600)  # noqa: E731
            put(a_, T0 + 10.0)
            put(b_, T0 + 10.0)
            self.assertFalse(ready())
            put(a_, T0 + 3600 + 500.0)  # one sender is past the hour, the other is not
            self.assertFalse(ready())
            put(b_, T0 + 3600 + 100.0)  # past the hour's end, not past the late margin
            self.assertFalse(ready())
            put(b_, T0 + 3600 + 421.0)
            self.assertTrue(ready())
            self.assertFalse(lp.spool_ready(d, "gps_l5", T0 + 3600, T0 + 7200))

    def test_a_senders_flushes_join_once_in_order(self):
        def h(t, split):
            power = np.ones((len(t), 2, 128), np.float32) * t[0]
            return dict(t=np.array(t, float), power=power, split=split)

        out = lp.join_halves(
            {"a": [h([1, 2], 0), h([3], 0), h([4, 5], 0)], "b": [h([9], 1)]}
        )
        self.assertEqual(out["a"]["t"].tolist(), [1, 2, 3, 4, 5])
        self.assertEqual(out["a"]["power"][:, 0, 0].tolist(), [1, 1, 3, 4, 4])
        self.assertEqual(out["a"]["power"].dtype, np.float32)
        self.assertEqual((out["a"]["split"], out["b"]["split"]), (0, 1))
        self.assertEqual(out["b"]["t"].tolist(), [9])

    def test_skipped_signals_are_not_spooled(self):
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as d:
            sp = gp.PowerSpool(d, log=lambda m: None, floor_gb=0, skip=("gw_1202",))
            for sig in ("gw_1202", "gps_l5"):
                snd = "cx19_gnss0_%s_n2assemble" % sig
                h = {"chain": snd.replace("_", "//", 1)}
                sp.add(h, frame(rng, [3]), T0, "p5", snd, "20261223")
            sp.close()
            self.assertEqual(os.listdir(os.path.join(d, "20261223T10")), ["gps_l5"])
            self.assertEqual(sp.stats["skipped"], 1)
            self.assertEqual(sp.stats["frames"], 1)
            self.assertEqual(sp.stats["errors"], 0)

    def test_nothing_is_spooled_below_the_disk_floor(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as d:
            msgs = []
            sp = gp.PowerSpool(d, log=msgs.append, floor_gb=1e9)
            snd = "cx19_gnss0_gps_l5_n2assemble"
            h = {"chain": snd.replace("_", "//", 1)}
            sp.add(h, frame(rng, [3, 10]), T0, "p5", snd, "20261223")
            sp.close()
            self.assertEqual(os.listdir(d), [])
            self.assertEqual(sp.stats["unspooled"], 2)
            self.assertEqual(len(msgs), 1)


if __name__ == "__main__":
    unittest.main()
