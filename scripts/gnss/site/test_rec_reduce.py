#!/usr/bin/env python3
"""Tests for rec_reduce.py: which hours are ready and which files they get, the order, a piece
made once, a program that fails or writes nothing, giving up and trying again, the run's budget,
a low disk; the day file, its copy to cs00 and what is deleted then; the order of a day's work
(copies, then the added files, then the day products) and the days' own budget.

    python3 test_rec_reduce.py        (a few seconds)
"""
import argparse
import calendar
import fcntl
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
    fh.write((a[a.index("--hour") + 1] if "--hour" in a else "add") + "\n")
how = open(os.environ["BEHAVE"]).read().strip()
if how == "fail" or (how == "dayfail" and "--day" in a):
    sys.exit("no such satellite")
if how == "later":
    sys.exit(75)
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
        self.pointings = os.path.join(self.d, "pointings.yaml")
        self.root = os.path.join(self.d, "cs00", "beam", "v1")
        os.makedirs(os.path.dirname(self.root))
        self.prog = prog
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
        if not os.path.exists(self.pointings):
            with open(self.pointings, "w") as fh:
                fh.write("- id: p9_test\n  from: 2026-12-01T00:00:00Z\n  to:\n")
        a = argparse.Namespace(
            dir=self.dir,
            out=self.out,
            products=self.products,
            hours=46,
            budget_s=3000.0,
            timeout_s=60.0,
            root="",
            lock=os.path.join(self.d, "archive.lock"),
            pointings=self.pointings,
            keep_h=2.0,
            floor_gb=0.0,
            mbps=0.0,
        )
        clock = kw.pop("clock", lambda: unix(when))
        vars(a).update(kw)
        return rd.run(a, now=unix(when), clock=clock)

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
        self.assertIn("without a file", failed["why"])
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

    def test_not_ready_is_not_a_failure(self):
        self.how("later")
        for _ in range(5):
            r = self.run_at("2026-12-23T17:10:00", hours=1)
            self.assertEqual((r["made"], r["waiting"], r["failed"]), (0, 1, []))
        self.assertFalse(os.path.exists(self.piece("16") + ".failed"))
        self.how("ok")
        r = self.run_at("2026-12-23T17:10:00", hours=1)
        self.assertEqual(r["made"], 1)

    def test_inputs_replace_the_stream_files(self):
        self.set_products(inputs=["/some/root/{pointing}"])
        shutil.rmtree(self.dir)  # no stream files at all
        self.run_at("2026-12-23T17:10:00", hours=1)
        args = json.load(open(self.piece("16")))
        self.assertEqual(args[-1], "/some/root/p9_test")
        self.assertFalse(any(x.endswith(".grd") or x.endswith(".part") for x in args))

    def test_spent_input_is_removed_after_the_piece(self):
        spool = os.path.join(self.d, "spool")
        keep = os.path.join(spool, "20261223T16", "other_sig")
        os.makedirs(os.path.join(spool, "20261223T16", "sig"))
        os.makedirs(keep)
        self.set_products(signal="sig", spent=spool + "/{hour}/{signal}")
        self.how("later")
        self.run_at("2026-12-23T17:10:00", hours=1)
        self.assertTrue(os.path.isdir(os.path.join(spool, "20261223T16", "sig")))
        self.how("ok")
        self.run_at("2026-12-23T17:10:00", hours=1)
        self.assertFalse(os.path.exists(os.path.join(spool, "20261223T16", "sig")))
        self.assertTrue(os.path.isdir(keep))
        os.rmdir(keep)
        os.makedirs(os.path.join(spool, "20261223T16", "sig"))
        self.run_at("2026-12-23T17:10:00", hours=1)
        self.assertFalse(os.path.exists(os.path.join(spool, "20261223T16")))  # empty hour: gone

    def test_spent_input_written_after_the_day_is_copied_is_removed(self):
        """The fold may write an hour's input after the day is copied: still removed."""
        spool = os.path.join(self.d, "spool")
        self.set_products(signal="sig", add=True, spent=spool + "/{hour}/{signal}")
        self.run_at("2026-12-23T17:10:00")
        self.run_at("2026-12-24T00:08:00", root=self.root)
        self.run_at("2026-12-24T02:09:00", root=self.root)
        late = os.path.join(spool, "20261223T16", "sig")
        os.makedirs(late)
        self.run_at("2026-12-24T02:19:00", root=self.root)
        self.assertFalse(os.path.exists(late))

    def test_lanes_run_side_by_side(self):
        """Products marked "lanes" run two at a time, each under taskset to its lane's cpus."""
        tset = os.path.join(self.d, "taskset")
        with open(tset, "w") as fh:  # a stand-in taskset: note the cpus, sleep, run the rest
            fh.write("#!/bin/sh\necho \"$2 $(date +%s.%N)\" >> " + os.path.join(self.d, "lanes")
                     + "\nsleep 0.5\nshift 2\nexec \"$@\"\n")
        os.chmod(tset, 0o755)
        self.addCleanup(os.environ.__setitem__, "PATH", os.environ["PATH"])
        os.environ["PATH"] = self.d + os.pathsep + os.environ["PATH"]
        with open(self.products, "w") as fh:
            json.dump([{"name": "q", "signal": "s%d" % i, "ext": "json", "lanes": True,
                        "argv": [sys.executable, self.prog]} for i in range(4)], fh)
        t0 = time.time()
        r = self.run_at("2026-12-23T17:10:00", hours=1, lanes=("26,58", "27,59"))
        self.assertEqual(r["made"], 4)
        with open(os.path.join(self.d, "lanes")) as fh:
            cpus = sorted(l.split()[0] for l in fh)
        self.assertEqual(cpus, ["26,58", "26,58", "27,59", "27,59"])
        self.assertLess(time.time() - t0, 1.9)  # four 0.5 s jobs, two at a time

    def test_since(self):
        self.set_products(since=unix("2026-12-23T16:00:00"))
        self.run_at("2026-12-23T17:10:00", hours=3)
        self.assertEqual(self.called(), ["2026-12-23T16"])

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

    def test_low_disk(self):
        """Below the floor no program is started, and the hours wait."""
        r = self.run_at("2026-12-23T17:10:00", floor_gb=1e9)
        self.assertEqual(
            (r["made"], r["waiting"], r["disk"], self.called()), (0, 4, True, [])
        )

    # -- days ----------------------------------------------------------------------------
    def set_products(self, **more):
        with open(self.products, "w") as fh:
            json.dump(
                [
                    {
                        "name": "p",
                        "ext": "json",
                        "argv": [sys.executable, self.prog],
                        **more,
                    }
                ],
                fh,
            )

    def day_file(self, stem="p"):
        return os.path.join(self.out, "days", "%s_20261223.json" % stem)

    def test_day_file(self):
        """Made once the day is over and no hour waits, from the pieces in order; again when a
        piece is newer."""
        self.set_products(add=True)
        self.run_at("2026-12-23T17:10:00")
        self.assertFalse(os.path.exists(self.day_file()))
        shutil.rmtree(self.dir)  # no more files; the pieces stay
        # the day is over, but its last rows may still come
        self.run_at("2026-12-24T00:06:00")
        self.assertFalse(os.path.exists(self.day_file()))
        r = self.run_at("2026-12-24T00:08:00", keep_h=1e6)
        with open(self.day_file()) as fh:
            args = json.load(fh)
        self.assertEqual(args[:3], ["--add", "--out", self.day_file() + ".tmp"])
        self.assertEqual(args[3:], [self.piece("%02d" % h) for h in (13, 14, 15, 16)])
        self.assertEqual((r["made"], r["copied"]), (1, 0))
        self.assertEqual(self.run_at("2026-12-24T00:20:00", keep_h=1e6)["made"], 0)
        late = os.path.getmtime(self.day_file()) + 5
        os.utime(self.piece("14"), (late, late))
        self.assertEqual(self.run_at("2026-12-24T00:30:00", keep_h=1e6)["made"], 1)

    def test_no_day_file_while_an_hour_waits(self):
        self.set_products(add=True)
        self.run_at("2026-12-23T17:10:00")
        os.unlink(self.piece("15"))
        os.unlink(os.path.join(self.dir, "20261223", "rec_20261223T170000Z.grd.part"))
        self.how("fail")
        r = self.run_at("2026-12-24T00:08:00")
        self.assertEqual(r["waiting"], 1)
        self.assertFalse(os.path.exists(self.day_file()))

    def test_to_cs00_then_deleted_here(self):
        """The day file goes to cs00 under the declared pointing; --keep-h later the pieces and
        the day file are deleted here, not before."""
        self.set_products(add=True, signal="gw_1202")
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        with open(self.calls) as fh:
            self.assertEqual(len(fh.read().split()), 4)
        there = os.path.join(self.root, "p9_test", "p", "gw_1202_20261223.json")
        r = self.run_at("2026-12-24T00:08:00", root=self.root)
        self.assertEqual((r["made"], r["copied"], r["failed"]), (1, 1, []))
        with open(there) as a, open(self.day_file("p_gw_1202")) as b:
            self.assertEqual(a.read(), b.read())
        day = os.path.join(self.out, "20261223")
        self.assertEqual(len(os.listdir(day)), 4)
        r = self.run_at("2026-12-24T02:07:00", root=self.root)
        self.assertEqual((r["copied"], len(os.listdir(day))), (0, 4))
        self.run_at("2026-12-24T02:09:00", root=self.root)
        self.assertFalse(os.path.exists(day))
        self.assertFalse(os.path.exists(self.day_file("p_gw_1202")))
        self.assertTrue(os.path.exists(there))
        with open(os.path.join(self.out, "days.json")) as fh:
            self.assertEqual(json.load(fh)["p_gw_1202_20261223.json"]["root"], there)

    def test_a_copied_day_is_not_made_again(self):
        """Its pieces are deleted --keep-h after the copy while the stream's files of the day are
        still here: the hours are not made again, nor the day."""
        self.set_products(add=True, signal="gw_1202")
        self.run_at("2026-12-23T17:10:00")
        self.run_at("2026-12-24T00:08:00", root=self.root)
        self.run_at("2026-12-24T02:09:00", root=self.root)
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))
        n = len(self.called())
        r = self.run_at("2026-12-24T02:19:00", root=self.root)
        self.assertEqual((r["made"], r["copied"], r["failed"]), (0, 0, []))
        self.assertEqual(len(self.called()), n)
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))

    def test_leftovers_of_a_copied_day_are_deleted_not_copied(self):
        """Pieces and a day file made again after the copy (as on 12-24) are deleted, and nothing
        is sent to cs00 over the copy."""
        self.set_products(add=True, signal="gw_1202")
        self.run_at("2026-12-23T17:10:00")
        self.run_at("2026-12-24T00:08:00", root=self.root)
        there = os.path.join(self.root, "p9_test", "p", "gw_1202_20261223.json")
        with open(there) as fh:
            first = fh.read()
        with open(self.day_file("p_gw_1202"), "a") as fh:
            fh.write(" ")  # a day file made again, not the copy
        r = self.run_at("2026-12-24T02:19:00", root=self.root)
        self.assertEqual((r["made"], r["copied"], r["failed"]), (0, 0, []))
        self.assertFalse(os.path.exists(self.day_file("p_gw_1202")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))
        with open(there) as fh:
            self.assertEqual(fh.read(), first)

    def two(self, **day):
        with open(self.products, "w") as fh:
            json.dump(
                [
                    {"name": "p", "ext": "json", "argv": [sys.executable, self.prog],
                     "add": True},
                    {"name": "d", "ext": "json", "argv": [sys.executable, self.prog],
                     "kind": "day", **day},
                ],
                fh,
            )

    def test_day_kind(self):
        """Made once from the whole day (--day, --pieces), never per hour; copied to cs00; the
        day's pieces are kept until it is done, then deleted as before."""
        self.two()
        self.run_at("2026-12-23T17:10:00")
        have = os.listdir(os.path.join(self.out, "20261223"))
        self.assertTrue(have and all(n.startswith("p_") for n in have), have)
        self.how("later")
        r = self.run_at("2026-12-24T00:08:00", root=self.root)
        self.assertFalse(os.path.exists(self.day_file("d")))
        self.assertEqual(r["failed"], [])
        r = self.run_at("2026-12-24T03:08:00", root=self.root)  # past --keep-h: still kept
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "20261223"))), sorted(have))
        self.how("ok")
        r = self.run_at("2026-12-24T03:18:00", root=self.root)
        with open(self.day_file("d")) as fh:
            argv = json.load(fh)
        self.assertEqual(argv[argv.index("--day") + 1], "20261223")
        self.assertEqual(argv[argv.index("--pieces") + 1], os.path.join(self.out, "20261223"))
        self.assertTrue(os.path.exists(os.path.join(self.root, "p9_test", "d", "all_20261223.json")))
        self.run_at("2026-12-24T05:19:00", root=self.root)
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))
        self.assertFalse(os.path.exists(self.day_file("d")))
        n = len(self.called())
        r = self.run_at("2026-12-24T05:29:00", root=self.root)
        self.assertEqual((r["made"], len(self.called())), (0, n))

    def test_day_kind_passes_the_signal_only_when_asked(self):
        """pass_signal: the day product gets --signal (gnss_absrows_day.py); without it, none
        (gnss_abs_day.py takes no --signal)."""
        for ask, want in ((True, ["--signal", "gps_l5"]), (False, [])):
            self.setUp()
            self.two(signal="gps_l5", **({"pass_signal": True} if ask else {}))
            self.run_at("2026-12-23T17:10:00")
            self.how("ok")
            self.run_at("2026-12-24T00:08:00", root=self.root)
            with open(self.day_file("d_gps_l5")) as fh:
                argv = json.load(fh)
            got = argv[argv.index("--signal"):argv.index("--signal") + 2] if "--signal" in argv else []
            self.assertEqual(got, want)

    def test_day_kind_given_up_frees_the_pieces(self):
        self.two()
        self.run_at("2026-12-23T17:10:00")
        self.how("dayfail")
        for m in range(0, 50, 10):
            r = self.run_at("2026-12-24T00:%02d:00" % (8 + m), root=self.root)
        self.assertIn("d_20261223.json", r["given_up"])
        self.run_at("2026-12-24T03:08:00", root=self.root)
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))

    def slow_days(self, when, cost_s):
        """A clock for run_at that starts at `when` and goes on by cost_s with every day
        product's program."""
        t = [unix(when)]
        make = rd.make
        self.addCleanup(setattr, rd, "make", make)

        def slow(cmd, *more):
            t[0] += cost_s if "--day" in cmd else 0.0
            return make(cmd, *more)

        rd.make = slow
        return lambda: t[0]

    def copies(self):
        """The names of the day files as they go to cs00, in order."""
        order, archive = [], rd.rec_archive.archive
        self.addCleanup(setattr, rd.rec_archive, "archive", archive)

        def noting(path, *more):
            order.append(os.path.basename(path))
            return archive(path, *more)

        rd.rec_archive.archive = noting
        return order

    def test_made_files_are_copied_before_the_day_products_run(self):
        """12-25: day files made hours before waited behind solves that used the run's time. A
        made file is copied first, whether the solve takes the whole budget or fails."""
        for how in ("ok", "dayfail"):
            self.setUp()
            there = os.path.join(self.root, "p9_test", "p", "all_20261223.json")
            self.two()
            self.run_at("2026-12-23T17:10:00")
            shutil.rmtree(self.dir)
            with open(self.products) as fh:
                both = json.load(fh)
            with open(self.products, "w") as fh:  # the add product alone: its day file is made
                json.dump(both[:1], fh)
            self.assertEqual(self.run_at("2026-12-24T00:18:00", keep_h=1e6)["made"], 1)
            with open(self.products, "w") as fh:
                json.dump(both, fh)
            self.how(how)
            order = self.copies()
            r = self.run_at("2026-12-24T00:28:00", root=self.root, day_budget_s=3000.0,
                            clock=self.slow_days("2026-12-24T00:28:00", 4000.0))
            self.assertEqual(order, ["p_20261223.json"])
            self.assertTrue(os.path.exists(there))
            # the solve that was started is finished, its copy is the next run's first work
            self.assertEqual(os.path.exists(self.day_file("d")), how == "ok")
            self.assertEqual((r["made"], r["copied"]), (int(how == "ok"), 1))
            if how == "ok":
                r = self.run_at("2026-12-24T01:40:00", root=self.root)
                self.assertEqual((r["made"], r["copied"], order[1:]), (0, 1, ["d_20261223.json"]))

    def test_small_files_are_copied_first(self):
        """One huge day file does not hold back the small ones, whatever the products' order."""
        with open(self.products, "w") as fh:
            json.dump([{"name": "p", "signal": sg, "ext": "json", "add": True,
                        "argv": [sys.executable, self.prog]} for sg in ("big", "mid", "small")]
                      + [{"name": "d", "ext": "json", "kind": "day",
                          "argv": [sys.executable, self.prog]}], fh)
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        self.run_at("2026-12-24T00:08:00", keep_h=1e6)  # all made, cs00 away
        for stem, n in (("p_big", 5000), ("p_mid", 500), ("d", 50000)):
            with open(self.day_file(stem), "a") as fh:
                fh.write(" " * n)
        order = self.copies()
        r = self.run_at("2026-12-24T00:18:00", root=self.root, keep_h=1e6)
        self.assertEqual((r["made"], r["copied"], r["failed"]), (0, 4, []))
        self.assertEqual(order, ["p_%s_20261223.json" % sg for sg in ("small", "mid", "big")]
                         + ["d_20261223.json"])

    def test_the_days_have_their_own_budget(self):
        """A run whose hours used the run's budget still makes and copies the day files; with
        the days' budget used too, nothing is started."""
        self.two()
        self.run_at("2026-12-23T17:10:00")
        os.unlink(self.piece("13"))  # an hour that waits for its piece would hold the day back:
        shutil.rmtree(self.dir)      # no files, so none waits
        n = len(self.called())
        r = self.run_at("2026-12-24T00:08:00", root=self.root, budget_s=-1.0, day_budget_s=-1.0)
        self.assertEqual((r["made"], r["copied"], len(self.called())), (0, 0, n))
        r = self.run_at("2026-12-24T00:18:00", root=self.root, budget_s=-1.0)
        self.assertEqual((r["made"], r["copied"], r["failed"]), (2, 2, []))
        # and the other way: the days' budget does not stop the hours
        self.setUp()
        r = self.run_at("2026-12-23T17:10:00", day_budget_s=-1.0)
        self.assertEqual(r["made"], 4)

    def test_copied_day_keeps_its_pieces_while_a_day_product_is_not_done(self):
        """The add file is copied at once, but the pieces (the day product's input) and the day
        file stay past --keep-h until the day product is finished, and nothing is made again."""
        self.two()
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        have = sorted(os.listdir(os.path.join(self.out, "20261223")))
        self.how("dayfail")
        r = self.run_at("2026-12-24T00:08:00", root=self.root)
        self.assertEqual((r["made"], r["copied"], len(r["failed"])), (1, 1, 1))
        n = len(self.called())
        r = self.run_at("2026-12-24T03:08:00", root=self.root)  # past --keep-h, the solve fails
        self.assertEqual((r["made"], r["copied"], len(self.called())), (0, 0, n + 1))
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "20261223"))), have)
        self.assertTrue(os.path.exists(self.day_file()))
        self.how("ok")
        r = self.run_at("2026-12-24T03:18:00", root=self.root)  # solved and copied: free now
        self.assertEqual((r["made"], r["copied"]), (1, 1))
        self.assertFalse(os.path.exists(os.path.join(self.out, "20261223")))
        self.assertFalse(os.path.exists(self.day_file()))
        self.assertTrue(os.path.exists(self.day_file("d")))  # its own --keep-h runs from its copy

    def test_signal_goes_to_the_program(self):
        self.set_products(signal="gw_1202")
        self.run_at("2026-12-23T17:10:00", hours=1)
        with open(
            os.path.join(self.out, "20261223", "p_gw_1202_20261223T16.json")
        ) as fh:
            self.assertEqual(
                json.load(fh)[:4], ["--signal", "gw_1202", "--hour", "2026-12-23T16"]
            )

    def test_add_argv_makes_the_day_file(self):
        """A product whose pieces come from one program and are added by another (12-25: the 25
        spool power day files failed three times on a program without --add and were given up)."""
        other = os.path.join(self.d, "adder.py")
        mark = os.path.join(self.d, "added")
        with open(self.prog) as fh, open(other, "w") as out:
            out.write("open(%r, 'w').close()\n" % mark + fh.read())
        with open(self.products, "w") as fh:
            json.dump([{"name": "p", "ext": "json", "add": True,
                        "argv": [sys.executable, self.prog],
                        "add_argv": [sys.executable, other]}], fh)
        self.run_at("2026-12-23T17:10:00")
        self.assertFalse(os.path.exists(mark))  # the pieces are argv's
        r = self.run_at("2026-12-24T00:08:00")
        self.assertEqual(r["failed"], [])
        self.assertTrue(os.path.exists(mark))  # the day file is add_argv's
        with open(self.day_file()) as fh:
            self.assertIn("--add", json.load(fh))

    def test_the_copy_waits_for_the_lock(self):
        """Another holder frees the lock within --lock-wait-s: the day file is copied in this run."""
        import threading

        self.set_products(add=True)
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        lock = open(os.path.join(self.d, "archive.lock"), "w")
        fcntl.flock(lock, fcntl.LOCK_EX)
        threading.Timer(0.5, lambda: fcntl.flock(lock, fcntl.LOCK_UN)).start()
        r = self.run_at("2026-12-24T00:08:00", root=self.root, lock_wait_s=10.0)
        lock.close()
        self.assertEqual((r["made"], r["copied"], r["failed"]), (1, 1, []))

    def test_cs00_busy_or_taken(self):
        """While rec_archive.py copies nothing is copied; another file of the name is kept."""
        self.set_products(add=True)
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        with open(os.path.join(self.d, "archive.lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            r = self.run_at("2026-12-24T00:08:00", root=self.root)
            self.assertEqual((r["made"], r["copied"], r["failed"]), (1, 0, []))
        there = os.path.join(self.root, "p9_test", "p", "all_20261223.json")
        os.makedirs(os.path.dirname(there))
        with open(there, "w") as fh:
            fh.write("another day's file")
        r = self.run_at("2026-12-24T03:00:00", root=self.root)
        self.assertEqual(r["copied"], 0)
        self.assertIn("another file", r["failed"][0])
        self.assertEqual(len(os.listdir(os.path.join(self.out, "20261223"))), 4)
        with open(there) as fh:
            self.assertEqual(fh.read(), "another day's file")

    def test_cs00_away(self):
        self.set_products(add=True)
        self.run_at("2026-12-23T17:10:00")
        shutil.rmtree(self.dir)
        r = self.run_at(
            "2026-12-24T00:08:00", root=os.path.join(self.d, "gone", "beam", "v1")
        )
        self.assertIn("not mounted", r["failed"][0])
        self.assertTrue(os.path.exists(self.day_file()))


if __name__ == "__main__":
    unittest.main()
