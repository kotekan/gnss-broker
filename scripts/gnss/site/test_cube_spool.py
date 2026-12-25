#!/usr/bin/env python3
"""Tests for cube_spool.py: the budget of done/ and its order, the overflow to the archive, the
refused files, the archiver's stop when the disk is low, and a kill between any two steps.
test_cube_staging_loop.py runs it under the loop.

    python3 test_cube_spool.py        (about 15 s)
"""
import contextlib
import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "cube_spool.py")
# Runs the tool and ends the process, as a kill does (no finally, no flush), just before the
# KILL_AT-th of the calls that change something on a disk.
KILLED = r"""
import os, runpy, sys
left = int(os.environ["KILL_AT"])
def arm(name):
    fn = getattr(os, name)
    def f(*a, **k):
        global left
        left -= 1
        if left == 0:
            os._exit(9)
        return fn(*a, **k)
    setattr(os, name, f)
for name in ("fsync", "utime", "rename", "replace", "unlink"):
    arm(name)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def raw(i):
    return "gnss_cube_v2_%07d.raw" % i


@unittest.skipUnless(
    os.path.isdir("/dev/shm")
    and os.stat("/dev/shm").st_dev != os.stat(tempfile.gettempdir()).st_dev,
    "needs a second file system",
)
class SpoolCase(unittest.TestCase):
    """The spool on /dev/shm, the archive in the temporary directory; files of 1 kB, limits in
    kB (1e-6 GB)."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_spool-")
        self.addCleanup(shutil.rmtree, self.d, True)
        self.spool = tempfile.mkdtemp(prefix="test_cube_spool-", dir="/dev/shm")
        self.addCleanup(shutil.rmtree, self.spool, True)
        self.root = os.path.join(self.d, "root")
        for d in ("raw", "done"):
            os.makedirs(os.path.join(self.spool, d))
        for d in ("l0", "raw_v1", "raw_done", "raw_refused"):
            os.makedirs(os.path.join(self.root, d))
        self.manifest = os.path.join(self.root, "l0", "manifest.jsonl")
        open(self.manifest, "w").close()
        # Stands in for systemctl.
        self.bin = os.path.join(self.d, "bin")
        os.makedirs(self.bin)
        self.stopped = os.path.join(self.d, "stopped")
        with open(os.path.join(self.bin, "systemctl"), "w") as f:
            f.write('#!/bin/sh\necho "$* $XDG_RUNTIME_DIR" >> %s\n' % self.stopped)
        os.chmod(os.path.join(self.bin, "systemctl"), 0o755)
        self.children = []

    def tearDown(self):
        for p in self.children:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()

    def argv(self, command, *more):
        args = ["--spool", self.spool, "--root", self.root, "--disk-floor-gb", "0",
                "--stop-free-gb", "0", "--overflow-mbps", "0", "--yield-s", "0"]
        more = list(map(str, more))
        n = 0 if not more or more[0].startswith("--") else 1  # set-aside's directory
        return [TOOL, command, *more[:n], *args, *more[n:]]

    def env(self, **env):
        return dict(os.environ, PATH=self.bin + ":" + os.environ["PATH"], **env)

    def run_tool(self, command, *more, rc=0):
        # To a file, as in the crontab line: an overflow the guard starts writes there too, and
        # would hold a pipe open.
        with tempfile.TemporaryFile("w+", dir=self.d) as f:
            r = subprocess.run([sys.executable, *self.argv(command, *more)], env=self.env(),
                               stdout=f, stderr=f, timeout=30)
            f.seek(0)
            out = f.read()
        self.assertEqual(r.returncode, rc, out)
        return out

    def set_aside(self, *more, rc=0):
        return self.run_tool("set-aside", self.path("raw"), *more, rc=rc)

    def path(self, *p):
        return os.path.join(self.spool, *p)

    def whole_gb(self):
        """The size of the spool's file system: a floor no file system can keep free."""
        st = os.statvfs(self.spool)
        return st.f_blocks * st.f_frsize / 1e9

    def make(self, first, n, d=None, size=1000):
        for i in range(first, first + n):
            p = os.path.join(d or self.path("raw"), raw(i))
            with open(p, "w") as f:
                f.write(str(i % 10) * size)
            os.utime(p, (1000 + i, 1000 + i))

    def fold(self, d, everything=False):
        """What compact leaves: a manifest line for each closed file it has not seen."""
        names = sorted(n for n in os.listdir(d) if n.endswith(".raw"))
        with open(self.manifest) as f:
            seen = {json.loads(l)["file"] for l in f}
        with open(self.manifest, "a") as f:
            for n in names if everything else names[:-1]:
                if n not in seen:
                    e = {"file": n, "size": os.path.getsize(os.path.join(d, n))}
                    f.write(json.dumps(e) + "\n")

    def record(self, i, **entry):
        with open(self.manifest, "a") as f:
            f.write(json.dumps(dict(file=raw(i), **entry)) + "\n")

    def ls(self, *p):
        return sorted(os.listdir(os.path.join(*p)))

    def state(self):
        with open(self.path("guard.json")) as f:
            return json.load(f)

    def wait_overflow(self):
        """Until the overflow a guard started has ended."""
        with open(self.path("overflow.lock"), "a") as f:
            for _ in range(200):
                time.sleep(0.05)
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return
                except BlockingIOError:
                    pass
        self.fail("the overflow did not end")


class TestSetAside(SpoolCase):
    def test_folded_files_go_to_done_and_the_oldest_leave_it(self):
        self.make(0, 8)
        self.fold(self.path("raw"))
        self.set_aside("--done-max-gb", 4.5e-6)
        self.assertEqual(self.ls(self.path("raw")), [raw(7)])
        self.assertEqual(self.ls(self.path("done")), [raw(i) for i in (3, 4, 5, 6)])
        self.assertEqual(os.path.getmtime(self.path("done", raw(3))), 1003)
        self.assertEqual(self.ls(self.root, "raw_done"), [])

    def test_oldest_is_by_the_archiver_s_time_not_by_name(self):
        self.make(0, 5)
        os.utime(self.path("raw", raw(0)), (5000, 5000))
        os.utime(self.path("raw", raw(4)), (6000, 6000))
        self.fold(self.path("raw"))
        self.set_aside("--done-max-gb", 2e-6)
        self.assertEqual(self.ls(self.path("done")), [raw(0), raw(3)])

    def test_done_shrinks_to_leave_the_disk_its_floor(self):
        self.make(0, 6)
        self.fold(self.path("raw"))
        self.set_aside("--disk-floor-gb", self.whole_gb())
        self.assertEqual(self.ls(self.path("done")), [], "no disk has all of itself free")
        self.assertEqual(self.ls(self.path("raw")), [raw(5)], "raw files are never trimmed")

    def test_only_what_the_manifest_records_at_its_size_moves(self):
        self.make(0, 6)
        self.record(0, size=1000)
        self.record(1, size=999)
        self.record(2)
        self.record(4, size=1000)
        out = self.set_aside()
        self.assertEqual(self.ls(self.path("done")), [raw(0), raw(4)])
        self.assertIn("SET ASIDE REFUSED %s: 1000 B, 999 B when folded" % raw(1), out)
        self.assertIn("2 folded and 0 refused raw file(s) of %s, 1 to fold" % self.path("raw"),
                      out)

    def test_a_file_put_in_done_by_hand_is_never_deleted(self):
        self.make(0, 3)
        self.make(7, 1, self.path("done"))
        os.utime(self.path("done", raw(7)), (1, 1))
        self.fold(self.path("raw"))
        out = self.set_aside("--done-max-gb", 0)
        self.assertEqual(self.ls(self.path("done")), [raw(7)])
        self.assertIn("1 file(s) not in folded.json", out)

    def test_a_refused_file_is_copied_to_the_archive(self):
        self.make(0, 3)
        self.record(0, size=1000, refused="mtime gate")
        out = self.set_aside()
        self.assertIn("refused file %s (mtime gate) kept in" % raw(0), out)
        self.assertEqual(self.ls(self.path("raw")), [raw(1), raw(2)])
        self.assertEqual(self.ls(self.root, "raw_refused"), [raw(0)])
        to = os.path.join(self.root, "raw_refused", raw(0))
        self.assertEqual((os.path.getmtime(to), os.path.getsize(to)), (1000, 1000))

    @unittest.skipIf(os.getuid() == 0, "root writes anywhere")
    def test_a_refused_file_stays_when_the_archive_takes_no_writes(self):
        self.make(0, 4)
        self.record(0, size=1000, refused="mtime gate")
        self.record(1, size=1000)
        d = os.path.join(self.root, "raw_refused")
        os.chmod(d, 0o555)
        self.addCleanup(os.chmod, d, 0o755)
        out = self.set_aside()
        self.assertIn("SET ASIDE FAILED " + raw(0), out)
        self.assertEqual(self.ls(self.path("raw")), [raw(0), raw(2), raw(3)])
        self.assertEqual(self.ls(self.path("done")), [raw(1)])
        os.chmod(d, 0o755)
        self.set_aside()
        self.assertEqual(self.ls(d), [raw(0)])

    def test_another_file_of_the_name_is_never_overwritten(self):
        self.make(0, 4)
        self.record(0, size=1000, refused="mtime gate")
        self.record(1, size=1000)
        others = (os.path.join(self.root, "raw_refused", raw(0)), self.path("done", raw(1)))
        for p in others:
            with open(p, "w") as f:
                f.write("older")
        out = self.set_aside()
        self.assertEqual(out.count("exists (a renumbered archiver?); kept"), 2)
        self.assertEqual(self.ls(self.path("raw")), [raw(i) for i in range(4)])
        for p in others:
            self.assertEqual(os.path.getsize(p), 5)

    def test_a_refused_file_in_both_places_ends_in_one(self):
        """An overflow killed between its rename and its unlink leaves the file in raw/ and in
        raw_v1; the fold then refuses it."""
        old = os.path.join(self.root, "raw_v1")
        self.make(0, 3)
        self.make(0, 1, old)
        self.record(0, size=1000, refused="mtime gate")
        self.set_aside()
        self.assertNotIn("REFUSED", self.run_tool("set-aside", old, "--all"))
        self.assertEqual(self.ls(old), [])
        self.assertEqual(self.ls(self.root, "raw_refused"), [raw(0)])

    def test_refused_files_are_paced(self):
        self.make(0, 4, size=1_000_000)
        for i in range(3):
            self.record(i, size=1_000_000, refused="mtime gate")
        t0 = time.time()
        self.set_aside("--overflow-mbps", 4)
        self.assertGreater(time.time() - t0, 0.7)

    def test_a_lost_folded_json_is_written_again_from_the_manifest(self):
        self.make(0, 5)
        self.fold(self.path("raw"))
        self.set_aside()
        with open(self.path("folded.json"), "w") as f:
            f.write("{")
        self.run_tool("guard", "--done-max-gb", 1e-6)
        self.assertIn("4 file(s) not in folded.json", self.state()["errors"][0])
        self.assertEqual(len(self.ls(self.path("done"))), 4)
        self.set_aside()
        self.run_tool("guard", "--done-max-gb", 1e-6)
        self.assertEqual(self.state()["errors"], [])
        self.assertEqual(self.ls(self.path("done")), [raw(3)])

    def test_an_empty_directory_and_a_lone_file(self):
        self.assertIn("0 to fold", self.set_aside())
        self.make(0, 1)
        self.record(0, size=1000)
        self.set_aside()
        self.assertEqual(self.ls(self.path("raw")), [raw(0)])

    def test_the_restarted_archiver_numbers_on(self):
        """The highest number stays in raw/ whatever the mtimes say, for GnssCubeWrite to resume
        after; its next file leaves the one before free to go."""
        self.make(0, 3)
        os.utime(self.path("raw", raw(1)), (9000, 9000))
        self.fold(self.path("raw"))
        self.set_aside()
        self.assertEqual(self.ls(self.path("raw")), [raw(1), raw(2)])
        self.make(3, 1)
        os.utime(self.path("raw", raw(3)))
        self.fold(self.path("raw"))
        self.set_aside()
        self.assertEqual(self.ls(self.path("raw")), [raw(3)])

    def test_exit_status_3_asks_for_another_pass_only_after_progress(self):
        self.make(0, 6)
        self.set_aside("--again-at", 1, rc=0)
        self.record(0, size=1000)
        self.set_aside("--again-at", 4, rc=3)
        self.record(1, size=1000)
        self.set_aside("--again-at", 4, rc=0)

    def test_a_directory_of_the_archive_is_set_aside_there(self):
        old = os.path.join(self.root, "raw_v1")
        self.make(0, 4, old)
        self.fold(old, everything=True)
        self.run_tool("set-aside", old, "--done-max-gb", 0)
        self.assertEqual(self.ls(old), [raw(3)])
        self.run_tool("set-aside", old, "--done-max-gb", 0, "--all")
        self.assertEqual(self.ls(old), [])
        self.assertEqual(self.ls(self.root, "raw_done"), [raw(i) for i in range(4)])
        self.assertEqual(self.ls(self.path("done")), [])


class TestOverflow(SpoolCase):
    def test_the_oldest_unfolded_files_move_until_the_limit_holds(self):
        self.make(0, 8)
        self.record(1, size=1000)  # folded, not yet set aside: not the overflow's
        with open(os.path.join(self.root, "raw_v1", raw(5) + ".part"), "w") as f:
            f.write("left by a kill")
        self.run_tool("overflow", "--raw-max-gb", 3.5e-6, "--turn-files", 2)
        # 0, 2, 3 of the six closed unfolded files (7 is the newest) go; 3 kB stay.
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0), raw(2), raw(3)])
        self.assertEqual(self.ls(self.path("raw")), [raw(i) for i in (1, 4, 5, 6, 7)])
        to = os.path.join(self.root, "raw_v1", raw(2))
        self.assertEqual((os.path.getmtime(to), os.path.getsize(to)), (1002, 1000))

    def test_a_low_disk_overflows_below_the_limit_too(self):
        self.make(0, 4)
        self.run_tool("overflow", "--disk-floor-gb", 1e9)
        self.assertEqual(self.ls(self.path("raw")), [raw(3)])

    def test_emptying_raw_after_the_archiver_has_left(self):
        self.make(0, 4)
        self.record(1, size=1000)
        self.run_tool("overflow", "--raw-max-gb", 0, "--all")
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0), raw(2), raw(3)])
        self.assertEqual(self.ls(self.path("raw")), [raw(1)], "folded: the set-aside's")

    def test_the_pace(self):
        self.make(0, 3, size=1_000_000)
        t0 = time.time()
        self.run_tool("overflow", "--raw-max-gb", 0, "--overflow-mbps", 4)
        self.assertGreater(time.time() - t0, 0.5)

    def test_a_name_that_is_taken_stays(self):
        self.make(0, 4)
        with open(os.path.join(self.root, "raw_v1", raw(0)), "w") as f:
            f.write("older")
        out = self.run_tool("overflow", "--raw-max-gb", 0)
        self.assertIn("OVERFLOW REFUSED " + raw(0), out)
        self.assertEqual(self.ls(self.path("raw")), [raw(0), raw(3)])
        self.assertEqual(os.path.getsize(os.path.join(self.root, "raw_v1", raw(0))), 5)

    def test_an_archive_that_is_not_mounted_takes_nothing(self):
        self.make(0, 4)
        root = self.path("cs00")
        os.makedirs(os.path.join(root, "raw_v1"))
        out = self.run_tool("overflow", "--raw-max-gb", 0, "--root", root, rc=1)
        self.assertIn("not mounted", out)
        self.assertEqual(self.ls(root, "raw_v1"), [])
        self.assertEqual(len(self.ls(self.path("raw"))), 4)

    @unittest.skipIf(os.getuid() == 0, "root writes anywhere")
    def test_an_archive_that_takes_no_writes(self):
        self.make(0, 4)
        d = os.path.join(self.root, "raw_v1")
        os.chmod(d, 0o555)
        self.addCleanup(os.chmod, d, 0o755)
        out = self.run_tool("overflow", "--raw-max-gb", 0, "--turn-files", 2)
        self.assertIn("OVERFLOW FAILED " + raw(0), out)
        self.assertEqual(out.count("FAILED"), 2, "one turn, and no more files than it may move")
        self.assertEqual(len(self.ls(self.path("raw"))), 4)
        os.chmod(d, 0o755)
        self.run_tool("overflow", "--raw-max-gb", 0)
        self.assertEqual(self.ls(d), [raw(0), raw(1), raw(2)])

    @unittest.skipIf(os.getuid() == 0, "root reads anything")
    def test_a_file_that_cannot_be_read_does_not_hold_up_the_others(self):
        self.make(0, 5)
        os.chmod(self.path("raw", raw(0)), 0)  # stands in for an error of the disk
        out = self.run_tool("overflow", "--raw-max-gb", 0, "--turn-files", 2)
        self.assertIn("OVERFLOW FAILED " + raw(0), out)
        self.assertEqual(self.ls(self.path("raw")), [raw(0), raw(4)])
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(1), raw(2), raw(3)])

    def test_a_kill_at_any_step_loses_no_file_and_folds_none_twice(self):
        old = os.path.join(self.root, "raw_v1")
        for first in ("raw", "archive"):  # which copy the loop reaches first afterwards
            kills = 0
            for at in range(1, 100):
                self.make(0, 4)
                self.record(1, size=1000, refused="mtime gate")
                # overflow moves 0 and 2, or set-aside moves 0 and copies 1
                steps = [("overflow", "--raw-max-gb", 0)]
                if at % 2:
                    self.record(0, size=1000)
                    steps = [("set-aside", self.path("raw"))]
                r = subprocess.run(
                    [sys.executable, "-c", KILLED, *self.argv(*steps[0])],
                    env=self.env(KILL_AT=str((at + 1) // 2)), capture_output=True, timeout=30)
                places = (self.path("raw"), self.path("done"), old,
                          os.path.join(self.root, "raw_refused"))
                for i in range(4):
                    whole = 0
                    for d in places:
                        p = os.path.join(d, raw(i))
                        if os.path.exists(p):
                            with open(p) as f:
                                self.assertEqual(f.read(), str(i) * 1000, p)
                            self.assertEqual(os.path.getmtime(p), 1000 + i)
                            whole += 1
                    self.assertGreaterEqual(whole, 1, "file %d lost at step %d" % (i, at))
                turns = [(self.path("raw"), False), (old, True)]
                for d, everything in turns if first == "raw" else turns[::-1]:
                    self.fold(d, everything)
                    self.run_tool("set-aside", d, *(["--all"] if everything else []))
                self.assertEqual(self.ls(self.path("raw")), [raw(3)], at)
                self.assertEqual(self.ls(old), [n for n in self.ls(old) if n.endswith(".part")])
                self.assertEqual(self.ls(self.root, "raw_refused"), [raw(1)])
                with open(self.manifest) as f:
                    names = [json.loads(l)["file"] for l in f]
                self.assertEqual(sorted(names), [raw(i) for i in range(3)], "each file once")
                for d in (*places, os.path.join(self.root, "raw_done")):
                    for n in os.listdir(d):
                        os.unlink(os.path.join(d, n))
                open(self.manifest, "w").close()
                if r.returncode == 0 and at > 20:
                    break
                self.assertIn(r.returncode, (0, 9), r.stderr)
                kills += r.returncode == 9
            self.assertLess(at, 99)
            self.assertGreaterEqual(kills, 14, "8 steps of the overflow, 6 of the set-aside")

    def test_a_kill_in_the_middle_of_a_file(self):
        self.make(0, 2)
        big = self.path("raw", raw(0))
        os.truncate(big, 80 << 20)
        os.utime(big, (1000, 1000))
        p = subprocess.Popen(
            [sys.executable, *self.argv("overflow", "--raw-max-gb", 0, "--overflow-mbps", 40)],
            stdout=subprocess.PIPE)
        self.children.append(p)
        part = os.path.join(self.root, "raw_v1", raw(0) + ".part")
        while not (os.path.exists(part) and os.path.getsize(part)):
            time.sleep(0.01)
        p.send_signal(signal.SIGKILL)
        p.wait()
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0) + ".part"])
        self.assertEqual(os.path.getsize(big), 80 << 20)
        self.run_tool("overflow", "--raw-max-gb", 0)
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0)])
        self.assertEqual(self.ls(self.path("raw")), [raw(1)])


class TestGuard(SpoolCase):
    def done(self, n, listed=True):
        self.make(0, n, self.path("done"))
        with open(self.path("folded.json"), "w") as f:
            json.dump({raw(i): 1000 for i in range(n)} if listed else {}, f)

    def test_it_trims_done_and_says_what_it_saw(self):
        self.done(5)
        self.make(5, 3)
        out = self.run_tool("guard", "--done-max-gb", 3e-6)
        self.assertEqual(self.ls(self.path("done")), [raw(i) for i in (2, 3, 4)])
        self.assertRegex(out, r"deleted the oldest 2 of 5 file\(s\)")
        st = self.state()
        self.assertLess(abs(st["t"] - time.time()), 30)
        self.assertEqual((st["raw"], st["overflow"], st["stopped"], st["errors"]),
                         (2000, None, False, []))
        self.assertFalse(os.path.exists(self.stopped))

    def test_an_empty_spool(self):
        self.assertEqual(self.run_tool("guard"), "")
        self.assertEqual(self.state()["errors"], [])

    def test_it_starts_the_overflow(self):
        self.make(0, 6)
        self.run_tool("guard", "--raw-max-gb", 2e-6)
        self.wait_overflow()
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0), raw(1), raw(2)])
        self.assertLess(abs(self.state()["overflow"] - time.time()), 30)
        t = self.state()["overflow"]
        self.run_tool("guard", "--raw-max-gb", 2e-6)
        self.assertEqual(self.state()["overflow"], t, "the time of the last one is kept")

    def test_a_copy_in_the_spool_needs_nothing_else(self):
        """As the crontab line runs it: python -I, the tool copied to the local disk, HOME there.
        No path of the checkout, of the home or of the caller's PYTHONPATH is opened, by the
        overflow it starts neither."""
        tool = shutil.copy(TOOL, self.spool)
        self.make(0, 4)
        trace = os.path.join(self.d, "trace")
        argv = [tool] + self.argv("guard", "--raw-max-gb", 0)[1:]
        python = os.path.realpath("/usr/bin/python3")
        cmd = ["strace", "-f", "-qq", "-e", "trace=file", "-o", trace, python, "-I", *argv]
        if not shutil.which("strace"):
            cmd = cmd[7:]
        env = {"PATH": self.bin + ":/usr/bin:/bin", "HOME": self.spool,
               "PYTHONPATH": os.path.join(self.d, "elsewhere")}
        with open(os.path.join(self.d, "log"), "w") as log:
            subprocess.run(cmd, env=env, cwd=self.spool, stdout=log, stderr=log, timeout=30,
                           check=True)
        self.wait_overflow()
        self.assertEqual(self.ls(self.root, "raw_v1"), [raw(0), raw(1), raw(2)])
        if os.path.exists(trace):
            with open(trace) as f:
                text = f.read()
            for path in (HERE, os.path.expanduser("~"), "elsewhere"):
                self.assertNotIn(path, text)

    def test_a_busy_loop_keeps_the_overflow_waiting_not_the_guard(self):
        self.make(0, 6)
        with open(self.path("lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t0 = time.time()
            self.run_tool("guard", "--raw-max-gb", 0)
            self.assertLess(time.time() - t0, 5)
            time.sleep(0.5)
            self.assertEqual(len(self.ls(self.path("raw"))), 6)
        self.wait_overflow()
        self.assertEqual(self.ls(self.path("raw")), [raw(5)])

    def test_a_hanging_archive_blocks_neither_the_guard_nor_the_stop(self):
        """The manifest is a FIFO nobody writes to: opening it hangs, as cs00 would. The guard runs
        under cron's flock, which the hanging overflow must not have inherited."""
        os.unlink(self.manifest)
        os.mkfifo(self.manifest)
        self.done(3)
        self.make(3, 6)
        cron = ["flock", "-n", "-E", "77", self.path("guard.lock"), sys.executable]
        log = os.path.join(self.d, "log")
        for _ in range(3):
            with open(log, "a") as f:
                t0 = time.time()
                r = subprocess.run(
                    [*cron, *self.argv("guard", "--raw-max-gb", 0, "--done-max-gb", 0,
                                       "--stop-free-gb", 1e9)],
                    env=self.env(), stdout=f, stderr=f, timeout=10)
                self.assertEqual(r.returncode, 0)
                self.assertLess(time.time() - t0, 5)
            time.sleep(0.5)
        self.assertEqual(self.ls(self.path("done")), [])
        with open(self.stopped) as f:
            self.assertEqual(len(f.readlines()), 3)
        mine = []
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open("/proc/%s/cmdline" % pid) as f:
                    words = f.read().split("\0")
            except OSError:
                continue
            if "overflow" in words and self.spool in words:
                mine.append(int(pid))
        self.assertEqual(len(mine), 1, "one overflow hangs, no pile")
        os.kill(mine[0], signal.SIGKILL)

    def test_a_low_disk_stops_the_archiver_and_says_how_to_start_it(self):
        self.make(0, 3)
        out = self.run_tool("guard", "--stop-free-gb", 1e9, "--unit", "some.service")
        with open(self.stopped) as f:
            self.assertEqual(f.read(), "--user stop some.service /run/user/%d\n" % os.getuid())
        with open(self.path("ARCHIVER_STOPPED")) as f:
            self.assertIn("systemctl --user start some.service", f.read())
        self.assertIn("ALARM", out)
        self.assertTrue(self.state()["stopped"])
        # Still low: stopped again (somebody may have started it), said once.
        self.assertNotIn("ALARM", self.run_tool("guard", "--stop-free-gb", 1e9))
        # Room again, not started: the flag stays. A newer raw file ends it.
        self.run_tool("guard")
        self.assertTrue(self.state()["stopped"])
        self.make(3, 1)
        t = time.time() + 5
        os.utime(self.path("raw", raw(3)), (t, t))
        self.run_tool("guard")
        self.assertFalse(self.state()["stopped"])

    def test_done_goes_before_the_archiver_is_stopped(self):
        """The floor is above the stop: done/ is emptied for it in the same run, first."""
        self.done(3)
        self.run_tool("guard", "--disk-floor-gb", self.whole_gb())
        self.assertEqual(self.ls(self.path("done")), [])
        self.assertFalse(os.path.exists(self.stopped))

    def test_a_failing_trim_does_not_keep_the_stop_from_running(self):
        shutil.rmtree(self.path("done"))
        out = self.run_tool("guard", "--stop-free-gb", 1e9)
        self.assertIn("guard: trim", out)
        self.assertTrue(os.path.exists(self.stopped))
        self.assertEqual(len(self.state()["errors"]), 1)

    def test_a_failing_stop_is_an_error_and_is_tried_again(self):
        with open(os.path.join(self.bin, "systemctl"), "w") as f:
            f.write("#!/bin/sh\nexit 1\n")
        self.run_tool("guard", "--stop-free-gb", 1e9)
        self.assertIn("stop_archiver", self.state()["errors"][0])
        self.assertFalse(os.path.exists(self.path("ARCHIVER_STOPPED")))

    def test_room(self):
        self.run_tool("room", "--start-free-gb", 0)
        self.assertIn("GB free for", self.run_tool("room", "--start-free-gb", 1e9, rc=1))
        shutil.rmtree(self.spool)  # before the first start
        self.run_tool("room", "--start-free-gb", 0)


class TestFleetHealth(SpoolCase):
    """fleet_health.py's check_cube on the same files."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, HERE)
        import fleet_health

        cls.check = staticmethod(fleet_health.check_cube)

    def bad(self):
        return sorted(k for k, r in self.check(self.spool, 7200, self.path("loop.log")).items() if r["bad"])

    def live(self, ages, **state):
        """Raw files last written `ages` seconds ago, oldest first, and a guard's last run."""
        now = time.time()
        for i, age in enumerate(ages):
            self.make(i, 1)
            os.utime(self.path("raw", raw(i)), (now - age, now - age))
        st = dict(dict(t=now, overflow=None, stopped=False, errors=[]), **state)
        with open(self.path("guard.json"), "w") as f:
            json.dump(st, f)

    def setUp(self):
        super().setUp()
        import cube_spool

        floor, cube_spool.DISK_FLOOR_GB = cube_spool.DISK_FLOOR_GB, 0
        self.addCleanup(setattr, cube_spool, "DISK_FLOOR_GB", floor)
        self.module = cube_spool

    def test_quiet_before_the_archiver_writes_here(self):
        self.assertEqual(self.check(self.path("raw"), 7200, "none"), {})
        self.assertEqual(self.check(os.path.join(self.d, "nowhere"), 7200, "none"), {})

    def test_a_healthy_spool(self):
        self.live([108 * 60, 4000, 9, 1])
        self.assertEqual(self.bad(), [])

    def test_each_fault(self):
        self.live([7300, 9, 1])
        self.assertEqual(self.bad(), ["fold"])
        self.live([20, 9, 1], t=time.time() - 1000)
        self.assertEqual(self.bad(), ["guard"])
        self.live([20, 9, 1], overflow=time.time() - 1800)
        self.assertEqual(self.bad(), ["guard"])
        self.live([20, 9, 1], overflow=time.time() - 4000)
        self.assertEqual(self.bad(), [])
        self.live([20, 9, 1], errors=["trim: x"])
        self.assertEqual(self.bad(), ["guard"])
        self.live([400, 390, 380], stopped=True)
        self.assertEqual(self.bad(), ["archiver", "guard"])
        os.unlink(self.path("guard.json"))
        self.live([20, 9, 1])
        self.module.DISK_FLOOR_GB = 1e9
        self.assertEqual(self.bad(), ["disk"])

    def test_the_last_phase_stage(self):
        """In the words of gnss_cube_phase.py's summary() and gnss_cube_compact.py's phase_stage()."""
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "python", "scripts", "gnss"))
        import gnss_cube_phase

        def ran(errors):
            stats = dict.fromkeys(("frames", "windows", "nodir", "rows", "skipped", "offgrid"), 7)
            stage = mock.Mock(stats=dict(stats, errors=errors), seconds=1.0, flush_seconds=1.0,
                              el_min_deg=0.0)
            stage.dirs.seconds = 1.0
            # summary() adds its NO DIRECTIONS line to the stage's own usual line
            stage._summary_line = lambda: gnss_cube_phase.PhaseStage._summary_line(stage)
            return gnss_cube_phase.PhaseStage.summary(stage) + "\n"

        self.live([20, 9, 1])
        off = "phase stage OFF for this pass: KeyError('x')\n"
        skipped = "phase stage: cx43//gnss0_sbas_l1_n2assemble skipped (no orbit system)\n"
        for lines, bad in (
            ([ran(0)], []),
            ([ran(3)], ["phase"]),
            ([ran(10)], ["phase"]),
            ([ran(0), off], ["phase"]),
            ([off, ran(3), ran(0), skipped], []),
        ):
            with open(self.path("loop.log"), "w") as f:
                f.write("x" * 1200000 + "\n" + "".join(lines) + "== 2026-12-22T00:00:00Z pause\n")
            self.assertEqual(self.bad(), bad, lines)

    def test_a_hanging_archive_does_not_keep_an_alarm_from_the_log(self):
        import fleet_health as fh

        self.live([7300, 9, 1], stopped=True)
        never = threading.Event()
        self.addCleanup(never.set)
        log = os.path.join(self.d, "health.log")
        fake = dict(
            check_nodes=lambda *a: {}, check_pin=lambda *a: ({}, []),
            check_clock=lambda *a: {"bad": False}, check_broker_start=lambda *a: {"bad": False},
            check_choco=lambda *a: {"bad": False},
            # check_recv1 as it is, on a mount that never answers
            check_recv1=fh.bounded(lambda *a: never.wait(), 0.2),
        )
        argv = ["fleet_health.py", "--nodes", "x", "--cube-spool", self.spool, "--log", log,
                "--status", os.path.join(self.d, "status"),
                "--persist-flag", os.path.join(self.d, "flag")]
        with mock.patch.multiple(fh, **fake), mock.patch.object(sys, "argv", argv):
            fh.main()
        with open(log) as f:
            text = f.read()
        for what in ("cube fold", "cube guard", "recv1: {\"issue\": \"cs00 does not answer"):
            self.assertIn("ALERT " + what, text)

    def test_recv1_is_bounded_and_says_what_it_did(self):
        import fleet_health as fh

        root = os.path.join(self.d, "n2")
        self.assertEqual(fh.check_recv1(root, 300), {"bad": True, "issue": "no acquisition"})
        os.makedirs(os.path.join(root, "acq_20261222_000000"))
        open(os.path.join(root, "acq_20261222_000000", "vis_0"), "w").close()
        self.assertFalse(fh.check_recv1(root, 300)["bad"])
        never = threading.Event()
        self.addCleanup(never.set)
        with mock.patch.object(fh.glob, "glob", lambda *a: never.wait()), \
             mock.patch.object(threading.Thread, "join", lambda t, s: self.assertEqual(s, 20.0)):
            self.assertIn("does not answer", fh.check_recv1(root, 300)["issue"])

    def test_two_spools_two_guards(self):
        spill = os.path.join(self.d, "disk")
        os.makedirs(os.path.join(spill, "raw"))

        def disk_guard(**state):
            with open(os.path.join(spill, "guard.json"), "w") as f:
                json.dump(dict(dict(t=time.time(), overflow=None, stopped=False, errors=[],
                                    floor=0), **state), f)

        def bad():
            r = self.check(self.spool, 7200, self.path("loop.log"), [spill])
            return sorted(k for k, v in r.items() if v["bad"]), r

        self.live([20, 9, 1], floor=0)
        disk_guard()
        self.assertEqual(bad()[0], [])
        self.make(0, 3, os.path.join(spill, "raw"))
        b, r = bad()
        self.assertEqual((b, r["spill"][spill]["files"]), ([], 3))
        disk_guard(t=time.time() - 1000)
        b, r = bad()
        self.assertEqual(b, ["guard"])
        self.assertIn(spill + ": the guard has not run", r["guard"]["issues"][0])
        disk_guard(errors=["trim: x"])
        self.assertEqual(bad()[0], ["guard"])
        os.unlink(os.path.join(spill, "guard.json"))
        self.assertEqual(bad()[0], ["guard"])
        disk_guard(floor=1e9)
        self.assertEqual(bad()[0], ["disk"])
        disk_guard()
        self.live([20, 9, 1], t=time.time() - 1000, floor=0)
        self.assertEqual(bad()[0], ["guard"])
        # Each spool's floor is its guard's: the tmpfs's is not the disk's.
        self.live([20, 9, 1], floor=1e9)
        self.assertEqual(bad()[0], ["disk"])

    def test_no_guard_at_all(self):
        self.live([20, 9, 1])
        os.unlink(self.path("guard.json"))
        self.assertEqual(self.bad(), ["guard"])


class TestSpill(SpoolCase):
    """RAM first, the disk as spill: the spool on /dev/shm stands in for the tmpfs, and a spool in
    the temporary directory for the disk's, which takes the overflow (--overflow-dir)."""

    def setUp(self):
        super().setUp()
        self.spill = os.path.join(self.d, "disk")
        for d in ("raw", "done"):
            os.makedirs(os.path.join(self.spill, d))

    def spill_to(self, *more, rc=0):
        return self.run_tool("overflow", "--overflow-dir", os.path.join(self.spill, "raw"),
                             *more, rc=rc)

    def test_the_oldest_unfolded_files_spill_to_the_disk_not_to_cs00(self):
        self.make(0, 6)
        self.record(1, size=1000)  # folded, not yet set aside: stays for the set-aside
        os.utime(self.path("raw", raw(2)), (9000, 9000))  # the newest: may be written
        self.spill_to("--raw-max-gb", 0)
        self.assertEqual(self.ls(self.spill, "raw"), [raw(0), raw(3), raw(4)])
        self.assertEqual(self.ls(self.path("raw")), [raw(1), raw(2), raw(5)],
                         "the newest and the highest-numbered stay with the archiver")
        self.assertEqual(self.ls(self.root, "raw_v1"), [])
        p = os.path.join(self.spill, "raw", raw(3))
        self.assertEqual(os.path.getmtime(p), 1003)
        with open(p) as f:
            self.assertEqual(f.read(), "3" * 1000)

    def test_only_past_the_limit_and_oldest_first(self):
        self.make(0, 6)
        self.spill_to("--raw-max-gb", 2.5e-6)  # 5 closed files of 1 kB: 3 go
        self.assertEqual(self.ls(self.spill, "raw"), [raw(0), raw(1), raw(2)])

    def test_a_spill_directory_on_the_same_file_system_is_refused(self):
        self.make(0, 4)
        same = self.path("other")
        os.makedirs(same)
        out = self.run_tool("overflow", "--raw-max-gb", 0, "--overflow-dir", same, rc=1)
        self.assertIn("not on another file system", out)
        self.assertEqual(self.ls(same), [])
        self.assertEqual(len(self.ls(self.path("raw"))), 4)

    def test_a_missing_spill_directory_is_refused(self):
        self.make(0, 4)
        out = self.spill_to("--raw-max-gb", 0, "--overflow-dir", os.path.join(self.d, "no"),
                            rc=1)
        self.assertIn("OVERFLOW REFUSED", out)
        self.assertEqual(len(self.ls(self.path("raw"))), 4)

    def test_a_full_disk_takes_no_spill(self):
        self.make(0, 4)
        out = self.spill_to("--raw-max-gb", 0, "--dest-floor-gb", 1e9)
        self.assertIn("OVERFLOW HELD", out)
        self.assertEqual(self.ls(self.spill, "raw"), [])
        self.assertEqual(len(self.ls(self.path("raw"))), 4)

    def test_the_guard_spills_with_the_options_it_was_given(self):
        self.make(0, 5)
        self.run_tool("guard", "--raw-max-gb", 0, "--overflow-dir",
                      os.path.join(self.spill, "raw"))
        self.wait_overflow()
        self.assertEqual(self.ls(self.spill, "raw"), [raw(i) for i in range(4)])
        self.assertEqual(self.ls(self.root, "raw_v1"), [])

    def test_folded_spill_is_set_aside_into_the_disk_spool_s_done(self):
        # The archive on /dev/shm here, so that raw_refused is on another file system than the
        # disk spool, as cs00 is.
        root = self.path("root")
        for d in ("l0", "raw_refused"):
            os.makedirs(os.path.join(root, d))
        self.root, self.manifest = root, os.path.join(root, "l0", "manifest.jsonl")
        open(self.manifest, "w").close()
        self.make(0, 4, os.path.join(self.spill, "raw"))
        self.fold(os.path.join(self.spill, "raw"), everything=True)
        self.record(9, size=1000)  # a file of the tmpfs: not the spill's business
        out = self.run_tool("set-aside", os.path.join(self.spill, "raw"), "--spool", self.spill,
                            "--all")
        self.assertIn("set aside 4 folded", out)
        self.assertEqual(self.ls(self.spill, "raw"), [])
        self.assertEqual(self.ls(self.spill, "done"), [raw(i) for i in range(4)])
        self.assertEqual(self.ls(self.path("done")), [])
        with open(os.path.join(self.spill, "folded.json")) as f:
            self.assertEqual(json.load(f), {raw(i): 1000 for i in range(4)})

    def test_the_disk_guard_sees_the_archiver_write_elsewhere(self):
        self.make(0, 2, os.path.join(self.spill, "raw"))
        flag = os.path.join(self.spill, "ARCHIVER_STOPPED")
        with open(flag, "w") as f:
            f.write("stopped\n")
        os.utime(flag, (5000, 5000))
        argv = ["guard", "--spool", self.spill, "--archiver-dir", self.path("raw")]
        self.run_tool(*argv)
        self.assertTrue(os.path.exists(flag), "nothing written since the stop")
        self.make(7, 1)
        os.utime(self.path("raw", raw(7)))  # now
        self.run_tool(*argv)
        self.assertFalse(os.path.exists(flag))

    def test_room_on_the_tmpfs(self):
        out = self.run_tool("room", "--limits", "ram", "--start-free-gb", 1e9, rc=1)
        self.assertIn("GB free for " + self.spool, out)
        self.run_tool("room", "--limits", "ram", "--start-free-gb", 0)

    def module(self):
        sys.path.insert(0, HERE)
        import cube_spool

        return cube_spool

    def seed(self, *more, now=None):
        """room's seed in this process, at `now` (default SEED_T0: the clock says 0)."""
        m = self.module()
        a = m.parse(["room", "--spool", self.spool, "--stem", "gnss_cube_v2", *map(str, more)])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            m.seed(a, m.SEED_T0 if now is None else now)
        return out.getvalue()

    def mark(self):
        with open(os.path.join(self.spill, "numbering.json")) as f:
            return json.load(f)["prefixes"]

    def test_the_guard_keeps_the_mark_per_stem(self):
        mark = os.path.join(self.spill, "numbering.json")
        self.make(3, 4)  # 3..6
        self.run_tool("guard", "--mark", mark)
        self.assertEqual(self.mark(), {"gnss_cube_v2_": 6})
        # A stray file of another stem is the newest: the archiver's stem keeps its number.
        p = self.path("raw", "test_0000001.raw")
        open(p, "w").close()
        self.run_tool("guard", "--mark", mark)
        self.assertEqual(self.mark(), {"gnss_cube_v2_": 6, "test_": 1})
        # A reboot: the mark never goes down.
        shutil.rmtree(self.path("raw"))
        os.makedirs(self.path("raw"))
        self.make(0, 1)
        self.run_tool("guard", "--mark", mark)
        self.assertEqual(self.mark(), {"gnss_cube_v2_": 6, "test_": 1})

    def test_room_seeds_an_emptied_tmpfs_past_everything_it_knows(self):
        mark = os.path.join(self.spill, "numbering.json")
        self.make(3, 4)
        self.run_tool("guard", "--mark", mark)
        self.assertEqual(self.seed("--mark", mark), "", "raw/ holds the stem: no seed")
        shutil.rmtree(self.spool)  # a reboot
        self.make(40, 1, os.path.join(self.spill, "done"))  # the disk has a higher number
        self.assertIn("seeded", self.seed("--mark", mark, "--seed-margin", 10))
        self.assertEqual(self.ls(self.path("raw")), [raw(50)])
        self.assertEqual(os.path.getsize(self.path("raw", raw(50))), 0)
        self.assertEqual(self.seed("--mark", mark), "", "one seed")

    def test_without_a_mark_the_clock_seeds(self):
        """The mark lost, or never kept: one number every SEED_S s since SEED_T0."""
        shutil.rmtree(self.path("raw"))
        m = self.module()
        self.seed("--mark", os.path.join(self.spill, "none"), now=m.SEED_T0 + 4 * 12345)
        self.assertEqual(self.ls(self.path("raw")), [raw(12345)])
        shutil.rmtree(self.path("raw"))
        self.seed(now=m.SEED_T0 + 4 * 777)
        self.assertEqual(self.ls(self.path("raw")), [raw(777)])

    def test_a_mark_far_behind_is_overtaken_by_the_clock(self):
        """The tmpfs's guard dead for 3.6 h before the reboot: its mark is 1500 files behind."""
        mark = os.path.join(self.spill, "numbering.json")
        self.make(3, 4)
        self.run_tool("guard", "--mark", mark)  # 6
        shutil.rmtree(self.spool)
        m = self.module()
        # The archiver wrote up to 1506, at 8.75 s a file from SEED_T0.
        self.seed("--mark", mark, now=m.SEED_T0 + 8.75 * 1507)
        n = int(self.ls(self.path("raw"))[0][-11:-4])
        self.assertGreater(n, 1506)

    def test_a_clock_before_seed_t0(self):
        m = self.module()
        shutil.rmtree(self.path("raw"))
        with self.assertRaises(SystemExit) as e:
            self.seed(now=m.SEED_T0 - 100)
        self.assertIn("the clock is wrong", str(e.exception.code))
        self.assertEqual(self.ls(self.path("raw")), [], "no seed, no negative number")
        # With a disk file to seed from, the clock is ignored and said so.
        self.make(40, 1, os.path.join(self.spill, "done"))
        mark = os.path.join(self.spill, "numbering.json")
        out = self.seed("--mark", mark, "--seed-margin", 10, now=m.SEED_T0 - 100)
        self.assertIn("ignored", out)
        self.assertEqual(self.ls(self.path("raw")), [raw(50)])

    def test_the_seed_is_never_below_1(self):
        shutil.rmtree(self.path("raw"))
        self.seed(now=self.module().SEED_T0)
        self.assertEqual(self.ls(self.path("raw")), [raw(1)])

    def test_a_reused_name_of_another_size_overflows_too(self):
        self.make(0, 4)
        self.record(0, size=1000, mtime=1000.0)  # this one: stays for the set-aside
        self.record(1, size=777, mtime=500.0)  # an earlier file of that name and another size
        self.record(2, size=777, mtime=1002.0)  # this one, grown since its fold: the fold's matter
        self.spill_to("--raw-max-gb", 0)
        self.assertEqual(self.ls(self.spill, "raw"), [raw(1), raw(2)])
        self.assertEqual(self.ls(self.path("raw")), [raw(0), raw(3)])

    def test_the_stem_is_the_archiver_s_not_the_newest_file_s(self):
        shutil.rmtree(self.path("raw"))
        os.makedirs(self.path("raw"))
        open(self.path("raw", "test_0000001.raw"), "w").close()
        self.seed(now=self.module().SEED_T0 + 40)
        self.assertEqual(self.ls(self.path("raw")), [raw(10), "test_0000001.raw"])

    def test_room_with_a_stem_from_the_command_line(self):
        shutil.rmtree(self.spool)
        out = self.run_tool("room", "--start-free-gb", 0, "--stem", "gnss_cube_v2")
        self.assertIn("seeded", out)
        self.assertEqual(len(self.ls(self.path("raw"))), 1)

    def test_no_seed_without_a_stem(self):
        shutil.rmtree(self.path("raw"))
        self.run_tool("room", "--start-free-gb", 0)
        self.assertFalse(os.path.exists(self.path("raw")), "room as before")
        self.run_tool("guard")
        self.assertEqual(self.ls(self.spill), ["done", "raw"], "no mark without --mark")

    def test_another_file_of_a_folded_name_is_never_set_aside(self):
        """The net: the manifest's entry is that file only at its size and its mtime."""
        self.make(0, 4)
        self.record(0, size=1000, mtime=1000.0)  # this one
        self.record(1, size=1000, mtime=1001.4)  # within 1 s
        self.record(2, size=1000, mtime=500.0)  # an earlier file of that name
        out = self.set_aside()
        self.assertEqual(self.ls(self.path("done")), [raw(0), raw(1)])
        self.assertIn("SET ASIDE REFUSED %s: another file of this name was folded" % raw(2), out)
        self.assertIn("1 to fold", out)
        with open(self.path("folded.json")) as f:
            self.assertNotIn(raw(2), json.load(f))
        # and it is unfolded for the overflow, so it cannot fill the tmpfs
        self.spill_to("--raw-max-gb", 0)
        self.assertEqual(self.ls(self.spill, "raw"), [raw(2)])

    def test_a_floor_beyond_the_file_system_empties_nothing(self):
        self.make(0, 4)
        self.fold(self.path("raw"))
        out = self.set_aside("--disk-floor-gb", 1e12)
        self.assertEqual(self.ls(self.path("done")), [raw(0), raw(1), raw(2)])
        self.assertIn("more than", out)
        self.run_tool("guard", "--disk-floor-gb", 1e12)
        self.assertIn("more than", self.state()["errors"][0])
        self.assertEqual(len(self.ls(self.path("done"))), 3)

    def test_the_highest_number_past_seven_digits(self):
        m = self.module()
        files = [m.Raw("gnss_cube_v3_9999999.raw", 1, 5), m.Raw("gnss_cube_v3_10000000.raw", 1, 1),
                 m.Raw("gnss_cube_v3_9999998.raw", 1, 2)]
        self.assertEqual([f.name for f in m.closed(sorted(files))], ["gnss_cube_v3_9999998.raw"])

class TestOptions(unittest.TestCase):
    """Without the new options everything is as it was; --limits ram changes only defaults."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, HERE)
        import cube_spool

        cls.m = cube_spool

    def test_the_defaults_are_the_disk_s(self):
        for command in ("guard", "overflow", "set-aside", "room"):
            a = self.m.parse([command])
            self.assertEqual(
                (a.spool, a.done_max_gb, a.raw_max_gb, a.disk_floor_gb, a.start_free_gb,
                 a.stop_free_gb, a.overflow_dir, a.dest_floor_gb, a.archiver_dir, a.mark,
                 a.stem),
                ("/var/tmp/kvand-cube", 1000, 700, 1200, 800, 600, None, 0, None, None, None))

    def test_ram(self):
        a = self.m.parse(["guard", "--limits", "ram", "--spool", "/mnt/x"])
        self.assertEqual(
            (a.done_max_gb, a.raw_max_gb, a.disk_floor_gb, a.start_free_gb, a.stop_free_gb,
             a.overflow_dir, a.dest_floor_gb),
            (300, 200, 100, 80, 40, "/var/tmp/kvand-cube/raw", 800))
        self.assertEqual(a.stem, "gnss_cube_v3")
        a = self.m.parse(["guard", "--limits", "ram", "--done-max-gb", "5", "--overflow-dir",
                          "/y"])
        self.assertEqual((a.done_max_gb, a.overflow_dir, a.raw_max_gb), (5, "/y", 200))


class TestLimits(unittest.TestCase):
    def test_the_limits_come_in_their_order(self):
        with open(TOOL) as f:
            v = {k: float(n) for k, n in re.findall(r"^([A-Z_]+) = (\d+)\b", f.read(), re.M)}
        self.assertGreater(v["DISK_FLOOR_GB"], v["START_FREE_GB"])
        self.assertGreater(v["START_FREE_GB"], v["STOP_FREE_GB"])
        self.assertGreater(v["OVERFLOW_MBPS"], 26, "faster than the archiver writes")
        # 3445 GB is what cx40's disk has free with an empty spool: with done/ and raw/ at their
        # limits the floor still holds.
        self.assertGreater(3445 - v["DONE_MAX_GB"] - v["RAW_MAX_GB"], v["DISK_FLOOR_GB"])

    def test_the_ram_limits_come_in_their_order(self):
        with open(TOOL) as f:
            v = {k: float(n) for k, n in re.findall(r"^RAM_([A-Z_]+) = (\d+)\b", f.read(), re.M)}
        # The overflow keeps the floor free, so the archiver can always start again.
        self.assertGreater(v["DISK_FLOOR_GB"], v["START_FREE_GB"])
        self.assertGreater(v["START_FREE_GB"], v["STOP_FREE_GB"])
        self.assertGreaterEqual(600 - v["DONE_MAX_GB"] - v["RAW_MAX_GB"], v["DISK_FLOOR_GB"],
                                "the 600 GB tmpfs")


if __name__ == "__main__":
    unittest.main()
