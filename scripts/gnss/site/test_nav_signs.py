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


def gw(path):
    """The kept file of GuoWang's signs."""
    [(sig, data)] = N.extract(path, {9})
    assert sig == 9
    return data


class NavSigns(unittest.TestCase):
    def capture(self, *recs):
        fd, path = tempfile.mkstemp(suffix=".bin")
        self.addCleanup(os.remove, path)
        with os.fdopen(fd, "wb") as fh:
            fh.write(b"".join(recs))
        return path

    def lines(self, path):
        return [json.loads(x) for x in gw(path).decode().splitlines()]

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
            N.symbols(gw(path), 703),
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
        data = gw(path)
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
        whole = gw(path)
        head = json.loads(whole.split(b"\n")[0])
        self.assertEqual(
            (head["symbols"], head["lost_bytes"]), (39 * 5, len(recs[0]) - 3)
        )
        chunk = N.CHUNK
        self.addCleanup(setattr, N, "CHUNK", chunk)
        for N.CHUNK in (1, 37, len(recs[0]), 1000):
            self.assertEqual(gw(path), whole)

    def test_a_cut_off_record_in_the_middle(self):
        """The relay killed in a write, then appending: every whole record is still read."""
        recs = [rec(703, 100 + 2 * i, [1, -1], conf=[32] * 2) for i in range(6)]
        for cut in range(1, len(recs[2])):
            path = self.capture(*recs[:2], recs[2][:cut], *recs[3:])
            got = [k for k, *_ in N.symbols(gw(path))]
            self.assertEqual(got, [100, 101, 102, 103] + list(range(106, 112)), cut)
            self.assertEqual(self.lines(path)[0]["lost_bytes"], cut)

    def test_another_version_is_refused(self):
        bad = bytearray(rec(703, 1, [1]) * 2)
        bad[12 + 4] = 2
        with self.assertRaises(ValueError):
            gw(self.capture(bytes(bad)))

    def test_every_signal_in_one_pass(self):
        path = self.capture(
            rec(25, 7, [-1, -1], sig=1),
            rec(703, 100, [1, -1], conf=[32] * 2),
            rec(201, 50, [], sig=11, values=[26, 207, 0]),
            rec(30, 9, [1] * 9 + [-1] * 8, conf=list(range(17)), sig=2),
            rec(5, 1, [1], sig=3),  # a signal nobody asks for
            rec(201, 53, [], sig=11, values=[255]),
        )
        got = dict(N.extract(path, {1, 2, 9, 11, 13}))
        self.assertEqual(list(got), [1, 2, 9, 11, 13])
        self.assertEqual(N.symbols(got[1]), [(7, -1, None, True), (8, -1, None, True)])
        want = [(9 + i, 1 if i < 9 else -1, i / 16, True) for i in range(17)]
        self.assertEqual(N.symbols(got[2]), want)
        self.assertEqual(got[9], gw(path))
        self.assertEqual(
            N.symbols(got[11], 201),
            [(50 + i, v, None, True) for i, v in enumerate([26, 207, 0, 255])],
        )
        self.assertEqual(
            len(got[13].splitlines()), 1
        )  # none in this hour: the first line only

    def test_values_with_confidence(self):
        body = bytearray(R.pack(1, "J", 12, 211, 0, True, 5, [], values=[9, 200])[4:])
        body[R.HEAD.size + 1 : R.HEAD.size + 1] = bytes([32, 80])
        struct.pack_into("<H", body, 18, 2 | 4 | 1)
        path = self.capture(struct.pack("<dI", 1.8e9, len(body)) + bytes(body))
        [(_, data)] = N.extract(path, {12})
        self.assertEqual(N.symbols(data), [(5, 9, 2.0, True), (6, 200, 5.0, True)])

    def test_a_file_saved_before_there_were_values(self):
        old = {
            "prn": 703,
            "stream": 1,
            "sym0": 5,
            "resolved": 1,
            "signs": "Ag==",
            "conf": None,
            "n": 2,
        }
        data = b'{"sig": 9}\n' + json.dumps(old).encode() + b"\n"
        self.assertEqual(N.symbols(data), [(5, 1, None, True), (6, -1, None, True)])


if __name__ == "__main__":
    unittest.main(verbosity=1)
