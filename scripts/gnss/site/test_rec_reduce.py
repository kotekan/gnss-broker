#!/usr/bin/env python3
"""Tests for rec_reduce.py: which hours are ready and which files they get, the order, a piece
made once, a program that fails or writes nothing, giving up and trying again, the run's budget.

    python3 test_rec_reduce.py        (a few seconds)
"""
import argparse
import calendar
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rec_reduce as rd  # noqa: E402

# A product's program: writes its arguments as the piece, or does what BEHAVE says.
PROGRAM = r"""
import json, os, sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
with open(os.environ["CALLS"], "a") as fh:
    fh.write(a[a.index("--hour") + 1] + "\n")
how = open(os.environ["BEHAVE"]).read().strip()
if how == "fail":
    sys.exit("no such satellite")
if how != "nothing":
    json.dump(a, open(out, "w"))
"""


def unix(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))


class TestReduce(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="rec_reduce-")
        self.addCleanup(shutil.rmtree, self.d)
        self.dir, self.out = os.path.join(self.d, "sums"), os.path.join(self.d, "out")
        self.calls, self.behave = os.path.join(self.d, "calls"), os.path.join(
            self.d, "behave"
        )
        prog = os.path.join(self.d, "prog.py")
        with open(prog, "w") as fh:
            fh.write(PROGRAM)
        self.products = os.path.join(self.d, "products.json")
        with open(self.products, "w") as fh:
            json.dump(
                [{"name": "p", "ext": "json", "argv": [sys.executable, prog]}], fh
            )
        os.environ["CALLS"], os.environ["BEHAVE"] = self.calls, self.behave
        self.how("ok")
        # three whole hours and the open file of the fourth
        for name, written in (
            ("rec_20261223T140000Z.grd", "2026-12-23T14:59:58"),
            ("rec_20261223T150000Z.grd", "2026-12-23T15:59:58"),
            ("rec_20261223T160000Z.grd", "2026-12-23T16:59:58"),
            ("rec_20261223T170000Z.grd.part", "2026-12-23T17:20:00"),
        ):
            p = os.path.join(self.dir, "20261223", name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").close()
            os.utime(p, (unix(written), unix(written)))

    def how(self, text):
        with open(self.behave, "w") as fh:
            fh.write(text)

    def run_at(self, when, **kw):
        a = argparse.Namespace(
            dir=self.dir,
            out=self.out,
            products=self.products,
            hours=46,
            budget_s=3000.0,
            timeout_s=60.0,
        )
        vars(a).update(kw)
        return rd.run(a, now=unix(when), clock=lambda: unix(when))

    def called(self):
        try:
            with open(self.calls) as fh:
                return fh.read().split()
        except OSError:
            return []

    def piece(self, hour):
        return os.path.join(self.out, "20261223", "p_20261223T%s.json" % hour)

    def test_ready(self):
        """An hour is ready LATE_S after its end, not before."""
        late = rd.gnss_rec_read.LATE_S
        end = unix("2026-12-23T17:00:00")
        self.assertEqual(rd.ready_hours(end + late - 1, 2)[0], end - 7200)
        self.assertEqual(rd.ready_hours(end + late, 2), [end - 3600, end - 7200])

    def test_files(self):
        """An hour gets the files written in it and the next one, open or not."""
        names = [
            os.path.basename(p)
            for p in rd.files_of(self.dir, unix("2026-12-23T16:00:00"))
        ]
        self.assertEqual(
            names, ["rec_20261223T160000Z.grd", "rec_20261223T170000Z.grd.part"]
        )
        self.assertEqual(rd.files_of(self.dir, unix("2026-12-23T19:00:00")), [])

    def test_made_once_newest_first(self):
        r = self.run_at("2026-12-23T17:10:00")
        # 13Z too: the first file can hold its last rows
        self.assertEqual(self.called(), ["2026-12-23T%d" % h for h in (16, 15, 14, 13)])
        self.assertEqual((r["made"], r["waiting"], r["failed"]), (4, 0, []))
        args = json.load(open(self.piece("16")))
        self.assertEqual(
            args[:4], ["--hour", "2026-12-23T16", "--out", self.piece("16") + ".tmp"]
        )
        self.assertEqual(
            [os.path.basename(p) for p in args[4:]],
            ["rec_20261223T160000Z.grd", "rec_20261223T170000Z.grd.part"],
        )
        self.assertFalse(os.path.exists(self.piece("16") + ".tmp"))
        r = self.run_at("2026-12-23T17:20:00")
        self.assertEqual((r["made"], len(self.called())), (0, 4))
        self.assertEqual(
            json.load(open(os.path.join(self.out, "reduce.json")))["waiting"], 0
        )

    def test_not_ready(self):
        r = self.run_at("2026-12-23T17:05:00")
        self.assertEqual(self.called(), ["2026-12-23T%d" % h for h in (15, 14, 13)])
        self.assertEqual(r["made"], 3)

    def test_failure_is_counted_then_given_up(self):
        for how in ("fail", "nothing"):
            self.how(how)
            r = self.run_at("2026-12-23T17:10:00", hours=1)
            self.assertEqual((r["made"], r["waiting"], len(r["failed"])), (0, 1, 1))
            self.assertFalse(os.path.exists(self.piece("16")))
            self.assertFalse(os.path.exists(self.piece("16") + ".tmp"))
        failed = json.load(open(self.piece("16") + ".failed"))
        self.assertEqual(failed["n"], 2)
        self.assertIn("without a piece", failed["why"])
        self.how("fail")
        r = self.run_at("2026-12-23T17:30:00", hours=1)
        self.assertIn("no such satellite", r["failed"][0])
        r = self.run_at("2026-12-23T17:40:00", hours=1)
        self.assertEqual(
            (r["given_up"], r["failed"], r["waiting"]), (["p_20261223T16.json"], [], 0)
        )
        self.assertEqual(len(self.called()), 3)
        os.unlink(self.piece("16") + ".failed")
        self.how("ok")
        r = self.run_at("2026-12-23T17:50:00", hours=1)
        self.assertEqual((r["made"], r["given_up"]), (1, []))

    def test_success_clears_the_count(self):
        self.how("fail")
        r = self.run_at("2026-12-23T17:10:00", hours=1)
        self.assertIn("no such satellite", r["failed"][0])
        self.how("ok")
        self.run_at("2026-12-23T17:20:00", hours=1)
        self.assertTrue(os.path.exists(self.piece("16")))
        self.assertFalse(os.path.exists(self.piece("16") + ".failed"))

    def test_budget(self):
        """A run that is out of time leaves the older hours waiting, and says how long."""
        r = self.run_at("2026-12-23T17:10:00", budget_s=-1.0)
        self.assertEqual((r["made"], r["waiting"], self.called()), (0, 4, []))
        self.assertEqual(r["oldest_waiting_h"], round(3 + 10 / 60, 2))


if __name__ == "__main__":
    unittest.main()
