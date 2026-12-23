"""Tests for gnss_rec_yield.py on files of the made-up sky (gnss_rec_sky.py).

    python3 -m unittest test_gnss_rec_yield        (a few seconds)
"""

import json
import os
import subprocess
import sys
import time
import unittest

import gnss_rec_read as rr
import gnss_rec_sky as rs
import gnss_rec_yield as ry
from test_gnss_rec_read import Base, pack_file


class Yield(Base):
    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.dir, "a.grd")
        pack_file(self.path, self.sums(rs.example(4.0)))
        self.files = rr.read([self.path])
        f = self.files[0]
        s = f.sources[0]
        first = min(float(r["start"][0]) for _, r in f.halves)
        self.t0 = (
            int((float(s["utc0"]) + first / float(s["sample_rate"])) // 3600) * 3600
        )

    def test_all_rows_of_the_hour(self):
        """With every row in the hour the counts are the file's own (summary())."""
        s = rr.summary(self.path)
        h = ry.halves(self.files, self.t0, self.t0 + 3600)
        self.assertEqual(
            [
                (x["node"], x["half"], x["received"], x["expected"], x["windows"])
                for x in h
            ],
            [
                (x["node"], x["half"], x["received"], x["expected"], x["windows"])
                for x in s["halves"]
            ],
        )
        c = ry.chains(self.files, self.t0, self.t0 + 3600)
        self.assertEqual(
            [(x["chain"], x["kind"], x["rows"], x["wiped"], x["unwiped"]) for x in c],
            [
                (x["chain"], x["kind"], x["rows"], x["wiped"], x["unwiped"])
                for x in s["kinds"]
            ],
        )
        for x in c:
            self.assertEqual(sum(x["dir_src"].values()), x["rows"])
            # a row has a direction or flag 2, never both
            self.assertEqual("0" in x["dir_src"], bool(x["flags"] & rr.NO_DIRECTION))

    def test_another_hour_is_empty(self):
        self.assertEqual(ry.chains(self.files, self.t0 + 3600, self.t0 + 7200), [])
        for x in ry.halves(self.files, self.t0 + 3600, self.t0 + 7200):
            self.assertEqual((x["windows"], x["received"]), (0, 0))
            self.assertEqual(x["gaps"], [[self.t0 + 3600.0, 3600.0]])

    def test_gaps(self):
        """The time before a half's first window and after its last are gaps, in seconds."""
        h = ry.halves(self.files, self.t0, self.t0 + 3600)[0]
        self.assertEqual(
            len(h["gaps"]), 2
        )  # before the first window and after the last
        self.assertAlmostEqual(
            sum(g[1] for g in h["gaps"]) + h["windows"] * 1.00663, 3600, 0
        )

    def test_program(self):
        out = os.path.join(self.dir, "y.json")
        hour = time.strftime("%Y-%m-%dT%H", time.gmtime(self.t0))
        cmd = [
            sys.executable,
            ry.__file__,
            "--hour",
            hour,
            "--out",
            out,
            "--prometheus",
            "",
        ]
        subprocess.run(cmd + [self.path], check=True)
        with open(out) as fh:
            y = json.load(fh)
        self.assertEqual(
            (y["hour"], y["files"], y["lost_samples"]), (hour, [["a.grd", ""]], None)
        )
        self.assertTrue(y["halves"] and y["chains"])
        day = os.path.join(self.dir, "day.json")
        subprocess.run(
            [sys.executable, ry.__file__, "--add", "--out", day, out, out], check=True
        )
        with open(day) as fh:
            self.assertEqual(json.load(fh), {"hours": [y, y]})


if __name__ == "__main__":
    unittest.main()
