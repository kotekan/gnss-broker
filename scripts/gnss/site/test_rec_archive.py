#!/usr/bin/env python3
"""Tests for rec_archive.py: what is copied and when, what may be deleted, a file of the same name
with other content, a damaged copy, a low disk, and a kill before every call that changes a disk.

    python3 test_rec_archive.py        (a few seconds)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rec_archive as ra  # noqa: E402

# Runs the tool and ends the process, as a kill does, just before the KILL_AT-th call that
# changes a disk.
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
for name in ("fsync", "utime", "rename", "replace", "unlink", "makedirs"):
    arm(name)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
A = "sums/20261223/rec_20261223T010000Z.grd"
B = "sums/20261223/rec_20261223T020000Z.grd"
T = "dirs/20261223/dirs_1797989049106.bin"


class TestArchive(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.dir, self.root = os.path.join(self.d, "local"), os.path.join(self.d, "cs00", "rec")
        os.makedirs(os.path.dirname(self.root))
        os.makedirs(self.dir)
        self.now = time.time()

    def tearDown(self):
        shutil.rmtree(self.d)

    def put(self, name, age_h=1.0, content=None):
        p = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(content or (name.encode() * 1000))
        os.utime(p, (self.now - age_h * 3600,) * 2)
        return p

    def go(self, **kw):
        a = dict(dir=self.dir, root=self.root, keep_h=48.0, floor_gb=0.0, mbps=0)
        return ra.run(argparse.Namespace(**{**a, **kw}), self.now)

    def far(self, name):
        try:
            with open(os.path.join(self.root, name), "rb") as fh:
                return fh.read()
        except FileNotFoundError:
            return None

    def here(self, name):
        return os.path.exists(os.path.join(self.dir, name))

    def test_finished_files_are_copied_once_and_kept(self):
        for n in (A, T):
            self.put(n)
        self.put(B + ".part")
        self.put(B, age_h=0.0)  # written this moment
        r = self.go()
        self.assertEqual((r["copied"], r["deleted"], r["waiting"]), (2, 0, 0))
        self.assertEqual(self.far(A), A.encode() * 1000)
        self.assertEqual(self.far(T), T.encode() * 1000)
        self.assertIsNone(self.far(B))
        self.assertTrue(self.here(A) and self.here(T) and self.here(B) and self.here(B + ".part"))
        self.assertEqual(self.go()["copied"], 0)

    def test_an_old_file_goes_only_after_its_copy(self):
        self.put(A, age_h=49)
        with mock.patch.object(ra, "copy", side_effect=OSError("cs00")):
            r = self.go()
        self.assertEqual((r["deleted"], r["waiting"], len(r["errors"])), (0, 1, 1))
        self.assertAlmostEqual(r["oldest_waiting_h"], 49, places=1)
        self.assertTrue(self.here(A))
        r = self.go()
        self.assertEqual((r["copied"], r["deleted"]), (1, 1))
        self.assertFalse(self.here(A))
        self.assertEqual(self.far(A), A.encode() * 1000)
        with open(os.path.join(self.dir, "archived.json")) as fh:
            self.assertEqual(json.load(fh), {})

    def test_another_file_of_the_name_is_not_written_over(self):
        self.put(A, age_h=49)
        for other in (b"x" * len(A.encode() * 1000), b"short"):
            p = os.path.join(self.root, A)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(other)
            r = self.go()
            self.assertEqual((r["clash"], r["deleted"]), ([A], 0))
            self.assertEqual(self.far(A), other)
            self.assertTrue(self.here(A))

    def test_a_damaged_copy_deletes_nothing(self):
        self.put(A, age_h=49)

        def bad(src, dst, mbps):
            shutil.copy2(src, dst)
            with open(dst, "r+b") as fh:
                fh.write(b"?")

        with mock.patch.object(ra, "copy", side_effect=bad):
            r = self.go()
        self.assertEqual((r["clash"], r["deleted"]), ([A], 0))
        self.assertTrue(self.here(A))

    def test_a_copy_that_went_or_a_file_that_changed_is_not_deleted(self):
        p = self.put(A)
        self.go()
        os.unlink(os.path.join(self.root, A))
        r = self.go(keep_h=0.5)
        self.assertEqual((r["deleted"], len(r["errors"])), (0, 1))
        self.assertTrue(self.here(A))
        self.put(B)
        self.go()
        p = self.put(B, content=b"other")
        r = self.go(keep_h=0.5)
        self.assertEqual(r["clash"], [B])
        self.assertTrue(os.path.exists(p))

    def test_a_low_disk_takes_the_oldest_archived_first(self):
        for n, h in ((B, 1), (A, 2)):
            self.put(n, age_h=h)
        free = iter([10e9, 30e9, 30e9])
        with mock.patch.object(ra, "free_bytes", side_effect=lambda d: next(free)):
            r = self.go(floor_gb=20)
        self.assertEqual(r["deleted"], 1)
        self.assertFalse(self.here(A))
        self.assertTrue(self.here(B))

    def test_no_mount_is_an_error_and_makes_no_directory(self):
        self.put(A)
        with self.assertRaises(OSError):
            self.go(root=os.path.join(self.d, "gone", "rec"))
        self.assertFalse(os.path.exists(os.path.join(self.d, "gone")))

    def test_a_kill_before_any_step_loses_nothing(self):
        want = {n: n.encode() * 1000 for n in (A, T)}
        cmd = [sys.executable, "-c", KILLED, os.path.join(HERE, "rec_archive.py"), "--dir", self.dir,
               "--root", self.root, "--mbps", "0", "--floor-gb", "0"]
        for at in range(1, 40):
            shutil.rmtree(self.dir)
            shutil.rmtree(self.root, ignore_errors=True)
            os.makedirs(self.dir)
            for n in want:
                self.put(n, age_h=49)
            rc = subprocess.run(cmd, env=dict(os.environ, KILL_AT=str(at))).returncode
            for n, data in want.items():
                self.assertTrue(self.here(n) or self.far(n) == data, "%s at step %d" % (n, at))
            subprocess.run(cmd, env=dict(os.environ, KILL_AT="0"), check=True, stdout=subprocess.DEVNULL)
            for n, data in want.items():
                self.assertEqual(self.far(n), data)
                self.assertFalse(self.here(n))
            if rc == 0:
                break
        self.assertGreater(at, 10)
        self.assertEqual(rc, 0)


class DigestPace(unittest.TestCase):
    def test_the_read_back_is_paced_and_gives_the_same_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f")
            with open(p, "wb") as fh:
                fh.write(os.urandom(3 << 20))
            fast = ra.digest(p)
            t = time.monotonic()
            slow = ra.digest(p, mbps=6.0)  # 3.1 MB at 6 MB/s: about half a second
            self.assertGreater(time.monotonic() - t, 0.4)
            self.assertEqual(fast, slow)

if __name__ == "__main__":
    unittest.main()
