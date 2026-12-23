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
            sp = gp.PowerSpool(d, log=lambda m: None)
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
            sp = gp.PowerSpool(d, log=lambda m: None)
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

    def test_kind_table_covers_every_chain(self):
        import yaml

        cfg = os.path.join(
            lp.HERE, "..", "..", "..", "config", "gnss_chains_chord.yaml"
        )
        with open(cfg) as f:
            chains = yaml.safe_load(f)["chains"]
        self.assertEqual([c for c in chains if c not in lp.KIND], [])
        t = np.array(
            [lp._unix("2026-12-12T01:00:00Z"), lp._unix("2026-12-12T02:00:00Z")]
        )
        np.testing.assert_array_equal(lp.kind_at("gw_1202", t), [1, 2])


if __name__ == "__main__":
    unittest.main()
