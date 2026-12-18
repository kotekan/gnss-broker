"""frame0 exact to the ns: the Time0 anchor and the broker's frame0 ledger entry.

    python -m gnss_broker.test_frame0_ledger        (from python/scripts/gnss)
"""
import json
import os
import tempfile
import threading
import unittest

from gnss_broker import frame0_ledger
from gnss_broker.receiver import Receiver
from gnss_broker.transport import Time0, time0_from_any

NS = 1797614717000003890  # the 12-18 F-engine start, as the nodes serve it


class TestTime0(unittest.TestCase):
    def test_exact_survives_where_the_double_rounds(self):
        t = Time0(NS)
        self.assertEqual(t.exact(), "1797614717.000003890")
        # the double alone is the old broker value: 2**-18 s past the second
        self.assertEqual("%.9f" % float(t), "1797614717.000003815")
        self.assertEqual(float(t), NS / 1e9)
        self.assertEqual(t + 1.0, NS / 1e9 + 1.0)  # arithmetic is the float's

    def test_from_any_keeps_the_integer(self):
        v, b = time0_from_any(["http://a"], "telescope/time0_ns", lambda u: {"time0_ns": NS})
        self.assertEqual((v.ns, b), (NS, "http://a"))
        v, _ = time0_from_any(["http://a"], "x", lambda u: {"time0_ns": str(NS)})
        self.assertEqual(v.ns, NS)

    def test_from_any_skips_dead_and_zero(self):
        def get(u):
            if "a" in u:
                raise OSError("down")
            if "b" in u:
                return {"time0_ns": 0}
            return {"time0_ns": NS}

        v, b = time0_from_any(["http://a", "http://b", "http://c"], "x", get)
        self.assertEqual((v.ns, b), (NS, "http://c"))
        with self.assertRaises(RuntimeError):
            time0_from_any(["http://b"], "x", get)

    def test_receiver_latches_the_exact_value(self):
        rx = Receiver(log=lambda *a: None)
        v = rx.time_anchor(lambda: Time0(NS), "gps_l5")
        self.assertEqual(v.ns, NS)
        self.assertIn("1797614717.000003890", rx.summary())


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = os.path.join(self.d, "frame0.json")
        self.logs = []

    def write(self, starts):
        with open(self.p, "w") as fh:
            json.dump(starts, fh)

    def read(self):
        with open(self.p) as fh:
            return json.load(fh)

    def rec(self, ns=NS):
        return frame0_ledger.record(self.p, ns, "from http://cx19:12048", self.logs.append)

    def test_adds_exact_and_sorted(self):
        self.write([{"frame0_int": 1797017965, "frame0_frac": 3.815e-06, "start_utc": "x"}])
        self.assertEqual(self.rec(), "added")
        s = self.read()
        self.assertEqual([e["frame0_int"] for e in s], [1797017965, 1797614717])
        self.assertEqual(s[-1]["frame0_ns"], NS)
        self.assertEqual(round(s[-1]["frame0_frac"] * 1e9), 3890)
        self.assertEqual(s[-1]["start_utc"], "2026-12-18T17:25:17Z")
        self.assertEqual(self.rec(), "present")
        self.assertEqual(len(self.read()), 2)

    def test_new_file(self):
        self.assertEqual(self.rec(), "added")
        self.assertEqual(len(self.read()), 1)

    def test_rounded_entry_is_left(self):
        old = [{"frame0_int": 1797614717, "frame0_frac": 3.815e-06, "start_utc": "x"}]
        self.write(old)
        self.assertEqual(self.rec(), "rounded")
        self.assertEqual(self.read(), old)

    def test_mismatch_writes_nothing(self):
        old = [{"frame0_int": 1797614717, "frame0_frac": 5.0e-06, "start_utc": "x"}]
        self.write(old)
        self.assertEqual(self.rec(), "mismatch")
        self.assertEqual(self.read(), old)
        self.assertTrue(any("MISMATCH" in m for m in self.logs))

    def test_errors_never_raise(self):
        with open(self.p, "w") as fh:
            fh.write("{not json")
        self.assertEqual(self.rec(), "error")
        self.assertEqual(frame0_ledger.record("/nonexistent/dir/f.json", NS, "", self.logs.append), "error")

    def test_concurrent_writers_add_once(self):
        out = []
        ts = [threading.Thread(target=lambda: out.append(self.rec())) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(out).count("added"), 1)
        self.assertEqual(len(self.read()), 1)


if __name__ == "__main__":
    unittest.main()
