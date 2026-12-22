#!/usr/bin/env python3
"""Tests for cube_spool.py: the budget of done/ and its order, the overflow to the archive, the
refused files, the archiver's stop when the disk is low, and a kill between any two steps.
test_cube_staging_loop.py runs it under the loop.

    python3 test_cube_spool.py        (about 15 s)
"""
import fcntl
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
        self.set_aside("--disk-floor-gb", 1e9)
        self.assertEqual(self.ls(self.path("done")), [], "no disk has 1e9 GB free")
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
        self.run_tool("guard", "--disk-floor-gb", 1e9)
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

    def test_no_guard_at_all(self):
        self.live([20, 9, 1])
        os.unlink(self.path("guard.json"))
        self.assertEqual(self.bad(), ["guard"])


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


if __name__ == "__main__":
    unittest.main()
