"""The Receiver keeps the clock-mod-epoch record across a restart, under the same frame 0 only."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from gnss_broker.receiver import Receiver  # noqa: E402

FRAME0 = 1797022951.000004
# What a gated NH joint fit passed (seeding._nh_joint_guard).
G = {"dop_gate_hz": 250.0, "max_dop_resid_hz": 3.0, "margin": 2.0, "w_in": 600.0,
     "runner_seg": 0, "w_runner": 0.0, "w_alias": 0.0}


def _rx(path, frame0=FRAME0, log=None):
    rx = Receiver(log=log or (lambda m: None), clock_mod_store=path)
    rx.time_anchor(lambda: frame0, "gps_l5")
    return rx


class ClockModStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "clock_mod_epoch.json")

    def tearDown(self):
        self.dir.cleanup()

    def test_a_restart_under_the_same_frame0_takes_the_record_back(self):
        _rx(self.path).contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1000.0, healthy=True, guard=G)
        rec = _rx(self.path).clock_mod_epoch(0.002, exclude="gw_1202", t_now=1090.0)
        self.assertEqual((rec.src, rec.value, rec.extra["epoch_s"], rec.t), ("gps_l5", 2.0e-5, 0.02, 1000.0))
        self.assertIs(rec.extra["healthy"], True)
        # its own time: the consumers' age bound still judges it
        self.assertIsNone(_rx(self.path).clock_mod_epoch(0.002, t_now=1000.0 + 3601.0))

    def test_another_frame0_does_not(self):
        _rx(self.path).contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1000.0, healthy=True, guard=G)
        said = []
        rx = _rx(self.path, frame0=FRAME0 + 4986.0, log=said.append)
        self.assertIsNone(rx.clock_mod_epoch(0.002, t_now=1090.0))
        self.assertTrue(any("NOT restored" in m for m in said))

    def test_only_a_published_record_is_saved_and_once_a_minute(self):
        rx = _rx(self.path)
        rx.contribute_clock_mod_epoch("gps_l5", 9.0e-3, 0.02, 3, 1000.0, healthy=None)
        self.assertFalse(os.path.exists(self.path))
        rx.contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1002.0, healthy=True, guard=G)
        rx.contribute_clock_mod_epoch("gps_l5", 2.1e-5, 0.02, 5, 1004.0, healthy=True, guard=G)
        self.assertEqual(json.load(open(self.path))["t"], 1002.0)
        rx.contribute_clock_mod_epoch("gps_l5", 2.1e-5, 0.02, 5, 1062.0, healthy=True, guard=G)
        self.assertEqual(json.load(open(self.path))["seconds"], 2.1e-5)

    def test_an_unguarded_record_is_not_saved(self):
        rx = _rx(self.path)
        rx.contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1000.0, healthy=True)
        self.assertFalse(os.path.exists(self.path))
        rx.contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1002.0, healthy=True, guard=G)
        self.assertEqual(json.load(open(self.path))["guard"], G)

    def test_a_file_without_a_guard_is_not_restored(self):
        doc = {"anchor": FRAME0, "chain": "gps_l5", "seconds": 8.96e-3, "epoch_s": 0.02,
               "n_sats": 3, "t": 1000.0}
        with open(self.path, "w") as fh:
            json.dump(doc, fh)
        said = []
        self.assertIsNone(_rx(self.path, log=said.append).clock_mod_epoch(0.002, t_now=1001.0))
        self.assertTrue(any("NOT restored" in m and "guard" in m for m in said))
        doc["guard"] = G
        with open(self.path, "w") as fh:
            json.dump(doc, fh)
        rec = _rx(self.path).clock_mod_epoch(0.002, t_now=1001.0)
        self.assertEqual((rec.value, rec.extra["guard"]), (8.96e-3, G))

    def test_a_measurement_replaces_the_restored_record(self):
        _rx(self.path).contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1000.0, healthy=True, guard=G)
        rx = _rx(self.path)
        rx.contribute_clock_mod_epoch("gps_l5", 2.2e-5, 0.02, 6, 1100.0, healthy=True, guard=G)
        rec = rx.clock_mod_epoch(0.002, t_now=1101.0)
        self.assertEqual((rec.value, rec.t), (2.2e-5, 1100.0))
        self.assertNotIn("restored", rec.extra)

    def test_no_store_and_a_bad_file_change_nothing(self):
        rx = Receiver(log=lambda m: None)
        rx.time_anchor(lambda: FRAME0, "gps_l5")
        rx.contribute_clock_mod_epoch("gps_l5", 2.0e-5, 0.02, 5, 1000.0, healthy=True, guard=G)
        self.assertEqual(os.listdir(self.dir.name), [])
        with open(self.path, "w") as fh:
            fh.write("{not json")
        said = []
        self.assertIsNone(_rx(self.path, log=said.append).clock_mod_epoch(0.002, t_now=1001.0))
        self.assertTrue(any("not restored" in m for m in said))


if __name__ == "__main__":
    unittest.main()
