#!/usr/bin/env python3
"""Tests for gnss_day_plots.py: what it waits for and when it stops waiting, where it finds a day file, what a missing
file or a failing script does to the page, the page and the tar. The figure scripts are replaced by a small one.

    python3 -m unittest test_gnss_day_plots        (a second)
"""
import calendar
import contextlib
import fcntl
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_day_plots as dp  # noqa: E402

DAY = "20261225"
END = calendar.timegm((2026, 12, 26, 0, 0, 0))
# writes a PNG header and its numbers at every .png argument; fails when the file FAIL names a part of them
FIG = r"""
import os, sys
fail = [x for x in os.environ.get("FAIL", "").split(",") if x]
bad = os.environ.get("FAIL_REDUCE")
if bad and bad in sys.argv[-1] and "band_cache" in sys.argv[0]:
    sys.exit("bad file")
if "clock_rows" in sys.argv[0] and not os.path.isdir(sys.argv[3]):
    sys.exit("no rows")
if "band_cache" in sys.argv[0]:
    path = os.path.basename(sys.argv[2].rsplit(":", 1)[0])[:-3]
    open(sys.argv[1] + "/band_" + path + ".npz", "w")
for p in sys.argv[1:]:
    if p.endswith(".npz") and "=" not in p and not os.path.exists(p):
        open(p, "w")
    if p.endswith(".png"):
        if any(x in os.path.basename(p) for x in fail):
            sys.exit("no pixels")
        open(p, "wb").write(b"\x89PNG\r\n\x1a\n" + b"\0" * 8 + (640).to_bytes(4, "big") + (480).to_bytes(4, "big"))
        open(p + ".txt", "w").write("7 satellites & more")
"""


class Case(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.base, self.pages = os.path.join(self.d, "reduce"), os.path.join(
            self.d, "pages"
        )
        self.proj, self.scripts = os.path.join(self.d, "proj"), os.path.join(
            self.d, "scripts"
        )
        for p in (
            self.base + "/days",
            self.base + "/" + DAY,
            self.pages,
            self.proj + "/" + DAY + "/figs",
            self.scripts,
        ):
            os.makedirs(p)
        for (
            n
        ) in "band_cache band_solve cplx_solve clock_rows power_maps power_health abs_gw abs_band phase_health inputs input_health input_beam clock_fig".split():
            self.put(os.path.join(self.scripts, n + ".py"), FIG)
        self.out = os.path.join(self.d, "plots.tar")
        for p in (
            mock.patch.object(dp, "SCRIPTS", self.scripts),
            mock.patch.object(dp, "bore", lambda files: ""),
        ):
            p.start()
            self.addCleanup(p.stop)

    def put(self, path, text=""):
        with open(path, "w") as f:
            f.write(text)

    def all_there(self, but=()):
        os.makedirs(self.d + "/obs", exist_ok=True)
        for s in dp.wanted(DAY):
            if s not in but:
                self.put(os.path.join(self.base, "days", s + ".h5"))
        self.put(
            os.path.join(self.proj, DAY, "night.json"), json.dumps({"tag": "1225a"})
        )
        for s, _ in dp.PROJ_FIGS:
            self.put(os.path.join(self.proj, DAY, "figs", s % "1225a"), "x" * 24)

    def run_(self, at, *more, **env):
        with (
            mock.patch.object(dp.time, "time", lambda: at),
            mock.patch.dict(os.environ, env),
        ):
            return dp.main(
                [
                    "--day",
                    DAY,
                    "--pieces",
                    os.path.join(self.base, DAY),
                    "--out",
                    self.out,
                    "--pages",
                    self.pages,
                    "--proj",
                    self.proj,
                    "--obs",
                    self.d + "/obs",
                    "--root",
                    "",
                ]
                + list(more)
            )

    def html(self):
        with open(os.path.join(self.pages, DAY, "index.html")) as f:
            return f.read()

    def test_waits_while_a_day_file_may_still_come(self):
        self.all_there(but=["abs_gal_e6_" + DAY])
        self.assertEqual(self.run_(END + 3600), dp.NOT_READY)
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual(os.listdir(self.pages), [])

    def test_waits_for_the_night(self):
        self.all_there()
        shutil.rmtree(os.path.join(self.proj, DAY))
        self.assertEqual(self.run_(END + 3600), dp.NOT_READY)

    def night(self, **status):
        self.all_there()
        shutil.rmtree(os.path.join(self.proj, DAY, "figs"))
        os.remove(os.path.join(self.proj, DAY, "night.json"))
        if status:
            self.put(os.path.join(self.proj, DAY, "status.json"), json.dumps(status))

    def test_a_refused_night_is_not_waited_for(self):
        self.night(state="refused", rc=1, why="no calibration for <that> start")
        self.assertEqual(self.run_(END + 5 * 3600), 0)
        t = self.html()
        self.assertEqual(t.count("<img "), 13)
        self.assertEqual(t.count("refused: no calibration for &lt;that&gt; start"), 2)

    def test_a_running_night_is_waited_for_a_dead_one_not(self):
        host = dp.socket.gethostname()
        self.night(state="running", host=host, pid=os.getpid())
        with mock.patch.object(dp, "alive", lambda status: True):
            self.assertEqual(self.run_(END + 9 * 3600), dp.NOT_READY)
        self.assertEqual(self.run_(END + 5 * 3600), 0)  # this pid is no proj_night
        self.assertIn("projection died while it ran", self.html())

    def test_only_its_own_host_can_call_a_night_dead(self):
        self.assertTrue(dp.alive({"host": "elsewhere", "pid": 1}))
        self.assertFalse(dp.alive({"host": dp.socket.gethostname(), "pid": 2**22 + 1}))
        self.assertFalse(dp.alive({"host": dp.socket.gethostname()}))

    def test_a_night_that_never_started(self):
        self.night()
        self.assertEqual(self.run_(END + 5 * 3600), dp.NOT_READY)
        self.assertEqual(self.run_(END + 6 * 3600 + 1), 0)
        self.assertIn("projection did not start", self.html())

    def test_a_night_that_ended_without_a_figure(self):
        self.all_there()
        os.remove(os.path.join(self.proj, DAY, "figs", "s_full_1225a.png"))
        self.assertEqual(self.run_(END + 5 * 3600), 0)
        t = self.html()
        self.assertEqual(t.count("<img "), 14)
        self.assertIn("it made no such figure", t)

    def test_a_file_the_runner_gave_up_is_not_waited_for(self):
        lost = "power_gps_l5_" + DAY
        self.all_there(but=[lost])
        path = os.path.join(self.base, "days", lost + ".h5.failed")
        self.put(path, json.dumps({"n": 2}))
        self.assertEqual(self.run_(END + 3600), dp.NOT_READY)
        self.put(path, json.dumps({"n": 3}))
        self.assertEqual(self.run_(END + 3600), 0)
        t = self.html()
        self.assertIn("no day file " + lost, t)
        self.assertIn('src="maps_1176.png"', t)  # the band's other signals are there

    def test_after_the_wait_the_page_is_made_with_what_there_is(self):
        self.all_there(but=["phase_gw_1202_" + DAY])
        self.assertEqual(self.run_(END + 13 * 3600), 0)
        self.assertIn('src="clock.png"', self.html())  # without its part below 1 s

    def test_nothing_at_all_is_an_error(self):
        self.assertEqual(self.run_(END + 13 * 3600), 1)
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual([x for x in os.listdir(self.pages) if x[0] != "."], [])

    def test_a_day_file_already_on_cs00_is_read_there(self):
        stem = "abs_gw_1202_" + DAY
        self.all_there(but=[stem])
        far = os.path.join(self.d, "gw_1202.h5")
        self.put(far)
        self.put(
            os.path.join(self.base, "days.json"),
            json.dumps({stem + ".h5": {"root": far}}),
        )
        self.assertEqual(self.run_(END + 3600), 0)
        self.assertIn('src="abs_gw.png"', self.html())

    def test_page_and_tar(self):
        self.all_there()
        self.assertEqual(self.run_(END + 3600), 0)
        t = self.html()
        self.assertEqual(t.count("<img "), 15)
        self.assertIn("7 satellites &amp; more", t)
        self.assertIn('width="640" height="480"', t)
        with tarfile.open(self.out) as tar:
            names = tar.getnames()
        self.assertIn(DAY + "/index.html", names)
        self.assertEqual(sum(n.endswith(".png") for n in names), 15)
        with open(os.path.join(self.pages, "index.html")) as f:
            self.assertIn(DAY + "/index.html", f.read())
        self.assertFalse(os.path.exists(os.path.join(self.base, "plots-work")))
        self.assertEqual([x for x in os.listdir(self.pages) if x[0] == "."], [])

    def test_a_failing_script_leaves_the_rest(self):
        self.all_there()
        self.assertEqual(self.run_(END + 3600, FAIL="clock,maps_1279"), 0)
        t = self.html()
        self.assertEqual(t.count("<img "), 13)
        self.assertIn("the script failed: no pixels", t)

    def test_a_band_map_without_a_code_that_could_not_be_reduced(self):
        self.all_there()
        self.assertEqual(self.run_(END + 3600, FAIL_REDUCE="gal_e6"), 0)
        t = self.html()
        self.assertIn('src="maps_1279.png"', t)  # from BeiDou B3I alone
        self.assertIn("Power of gal_e6, so it is in no map", t)
        self.assertIn("bad file", t)

    def test_a_second_run_replaces_the_page(self):
        self.all_there()
        self.run_(END + 3600, FAIL="clock")
        self.assertEqual(self.run_(END + 7200), 0)
        self.assertEqual(self.html().count("<img "), 15)

    def test_every_figure_of_the_page_has_a_step(self):
        self.all_there()
        a = mock.Mock(day=DAY, root="", pointing="p", days_dir=self.base)
        files = {s: "/x/%s.h5" % s for s in dp.wanted(DAY)}
        names = {n for n, _, _ in dp.steps(a, files, self.d + "/w", "/new", {})} | {
            n[:-4] for _, n in dp.PROJ_FIGS
        }
        self.assertEqual(
            {n for _, _, _, figs in dp.make_html.SECTIONS for n, _ in figs} - names,
            set(),
        )


class Flagged(unittest.TestCase):
    """The site's bad-input list of a day, from the relay's log."""

    def test_share_of_the_day(self):
        sys.path.insert(0, os.path.join(HERE, "dayplots"))
        from common import flagged

        with tempfile.NamedTemporaryFile("w", suffix=".log") as f:
            for t, bad in (
                ("2026-12-24T10:00:00Z", [4, 15]),
                ("2026-12-25T06:00:00Z", [4, 87]),
                ("2026-12-25T18:00:00Z", [4]),
            ):
                f.write("%s CHANGE: x\n" % t)
                f.write('%s   body {"bad_inputs": %s, "start_time": 1.5}\n' % (t, bad))
            f.flush()
            self.assertEqual(flagged(DAY, f.name), {4: 1.0, 15: 0.25, 87: 0.5})
            self.assertEqual(flagged("2026-12-26", f.name), {4: 1.0})
            self.assertIsNone(flagged("20261224", f.name))  # not from its start
        self.assertIsNone(flagged(DAY, "/nonexistent"))


class Cs00(unittest.TestCase):
    """dayplots/cs00.py: whose reads are paced and locked."""

    def setUp(self):
        import cs00

        self.m = cs00
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.lock = os.path.join(self.d, "archive.lock")
        self.path = os.path.join(self.d, "a.h5")
        self.now, self.slept, self.free = 1000.0, [], []
        fake = mock.Mock(realpath=os.path.realpath)
        fake.File = lambda path, mode: contextlib.nullcontext(path)
        for p in (
            mock.patch.dict(sys.modules, h5py=fake),
            mock.patch.object(cs00.time, "time", lambda: self.now),
            mock.patch.object(cs00.time, "sleep", self.sleep),
        ):
            p.start()
            self.addCleanup(p.stop)

    def sleep(self, s):
        self.slept.append(s)
        self.free.append(self.is_free())
        self.now += s

    def is_free(self):
        with open(self.lock, "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
            except BlockingIOError:
                return False

    def test_a_local_file_has_neither(self):
        p = self.m.Pace(25, self.lock)
        with p.open(self.path):
            self.assertTrue(self.is_free())
            p.add(1e12)
        self.assertEqual(self.slept, [])

    def test_a_file_on_cs00_is_paced_under_the_lock_in_short_holds(self):
        p = self.m.Pace(25, self.lock)
        with mock.patch.object(self.m, "FAR", os.path.realpath(self.d)):
            with p.open(self.path):
                self.assertFalse(self.is_free())
                for _ in range(130):  # 13 GB: 520 s at 25 MB/s
                    p.add(100e6)
                self.assertFalse(self.is_free())
        self.assertTrue(self.is_free())
        self.assertAlmostEqual(sum(self.slept), 520 + 2 * self.m.REST_S, delta=3)
        rests = [s for s, free in zip(self.slept, self.free) if free]
        self.assertEqual(rests, [self.m.REST_S] * 2)

    def test_the_lock_is_given_back_when_a_script_fails(self):
        p = self.m.Pace(25, self.lock)
        with mock.patch.object(self.m, "FAR", os.path.realpath(self.d)):
            with self.assertRaises(ValueError):
                with p.open(self.path):
                    raise ValueError
        self.assertTrue(self.is_free())

    def test_no_figure_script_opens_a_file_past_it(self):
        for n in sorted(os.listdir(os.path.join(HERE, "dayplots"))):
            if n.endswith(".py") and n != "cs00.py":
                with open(os.path.join(HERE, "dayplots", n)) as f:
                    self.assertNotIn("h5py.File(", f.read(), n)


if __name__ == "__main__":
    unittest.main()
