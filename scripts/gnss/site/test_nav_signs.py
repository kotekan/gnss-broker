#!/usr/bin/env python3
"""nav_signs.py: a capture's symbols of one signal come back as they were received, once each."""
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_signs as N  # noqa: E402
import nav_symbol_relay as R  # noqa: E402


def rec(prn, sym0, signs, conf=None, resolved=True, stream=1, sig=9, **kw):
    body = R.pack(0, "W", sig, prn, stream, resolved, sym0, signs, conf=conf, **kw)[4:]
    return struct.pack("<dI", 1.8e9, len(body)) + body


class NavSigns(unittest.TestCase):
    def capture(self, *recs):
        fd, path = tempfile.mkstemp(suffix=".bin")
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as fh:
            fh.write(b"".join(recs))
        return path

    def lines(self, path):
        return [json.loads(x) for x in N.extract(path).decode().splitlines()]

    def test_round_trip(self):
        k = 449_000_000_000
        path = self.capture(
            rec(703, k, [1, -1, -1], conf=[255, 16, 40]),
            rec(5, 7, [-1, -1], sig=1),  # another signal
            rec(288, k, [-1], conf=[80]),
            rec(703, k + 3, [-1, 1, 1, 1, 1, 1, -1], conf=[48] * 7),
            rec(703, k + 10, []),  # a heartbeat
        )
        self.assertEqual(
            N.symbols(N.extract(path), 703),
            [(k, 1, 255 / 16, True), (k + 1, -1, 1.0, True), (k + 2, -1, 2.5, True)]
            + [
                (k + 3 + i, s, 3.0, True) for i, s in enumerate([-1, 1, 1, 1, 1, 1, -1])
            ],
        )
        head, *runs = self.lines(path)
        self.assertEqual(
            (head["records"], head["symbols"], head["repeats"]), (3, 11, 0)
        )
        self.assertEqual([(r["prn"], r["n"]) for r in runs], [(288, 1), (703, 10)])

    def test_run_ends_at_a_gap_and_where_resolved_changes(self):
        path = self.capture(
            rec(703, 100, [1, 1], resolved=False),
            rec(703, 102, [-1, 1]),
            rec(703, 110, [1]),
            rec(703, 111, [1], stream=2),
        )
        runs = self.lines(path)[1:]
        self.assertEqual(
            [(r["stream"], r["sym0"], r["n"], r["resolved"]) for r in runs],
            [(1, 100, 2, 0), (1, 102, 2, 1), (1, 110, 1, 1), (2, 111, 1, 1)],
        )
        self.assertIsNone(runs[0]["conf"])

    def test_repeats_kept_once(self):
        a, b = [1, -1, 1, -1], [1, -1, -1]
        path = self.capture(
            rec(703, 100, a, conf=[32] * 4),
            rec(703, 100, a, conf=[32] * 4),
            rec(703, 102, b, conf=[64] * 3),
        )
        data = N.extract(path)
        self.assertEqual(json.loads(data.split(b"\n")[0])["repeats"], 6)
        self.assertEqual(
            [(k, s, c) for k, s, c, _ in N.symbols(data)],
            [
                (100, 1, 2.0),
                (101, -1, 2.0),
                (102, 1, 2.0),
                (103, -1, 2.0),
                (104, -1, 4.0),
            ],
        )

    def test_records_split_across_reads_and_a_cut_off_tail(self):
        recs = [
            rec(703, 100 + 5 * i, [1, -1, 1, 1, -1], conf=[i] * 5) for i in range(40)
        ]
        path = self.capture(b"".join(recs)[:-3])
        whole = N.extract(path)
        head = json.loads(whole.split(b"\n")[0])
        self.assertEqual(
            (head["symbols"], head["lost_bytes"]), (39 * 5, len(recs[0]) - 3)
        )
        chunk = N.CHUNK
        self.addCleanup(setattr, N, "CHUNK", chunk)
        for N.CHUNK in (1, 37, len(recs[0]), 1000):
            self.assertEqual(N.extract(path), whole)

    def test_a_cut_off_record_in_the_middle(self):
        """The relay killed in a write, then appending: every whole record is still read."""
        recs = [rec(703, 100 + 2 * i, [1, -1], conf=[32] * 2) for i in range(6)]
        for cut in range(1, len(recs[2])):
            path = self.capture(*recs[:2], recs[2][:cut], *recs[3:])
            got = [k for k, *_ in N.symbols(N.extract(path))]
            self.assertEqual(got, [100, 101, 102, 103] + list(range(106, 112)), cut)
            self.assertEqual(self.lines(path)[0]["lost_bytes"], cut)

    def test_another_version_is_refused(self):
        bad = bytearray(rec(703, 1, [1]) * 2)
        bad[12 + 4] = 2
        with self.assertRaises(ValueError):
            N.extract(self.capture(bytes(bad)))


if __name__ == "__main__":
    unittest.main(verbosity=1)
