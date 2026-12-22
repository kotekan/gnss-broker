#!/usr/bin/env python3
"""Tests for cube_staging_loop.sh with a stand-in for the fold: which raw files a pass sets aside
and where, that the next pass follows, and that a stop takes effect after the running fold.

    python3 test_cube_staging_loop.py        (about 10 s)
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LOOP = os.path.join(HERE, "cube_staging_loop.sh")
# Stands in for the python that runs the fold: "compact" records every raw file but the newest in
# the manifest, as refused when its name is in $REFUSE; anything else (the loop's own
# `python - STAGE ...`) goes to the real interpreter.
FAKE = r"""#!/bin/bash
if [ "${3:-}" != compact ]; then exec "%s" "$@"; fi
stage=$5; m=$7/l0/manifest.jsonl
echo "FOLD"
sleep "${FOLD_S:-0.1}"
for f in $(ls "$stage" | grep '\.raw$' | head -n -1); do
    grep -qs "\"$f\"" "$m" && continue
    case " ${REFUSE:-} " in
        *" $f "*) echo "{\"file\": \"$f\", \"refused\": \"test\"}" >> "$m" ;;
        *) echo "{\"file\": \"$f\"}" >> "$m" ;;
    esac
done
echo "FOLDED"
"""


def raw(i):
    return "gnss_cube_v1_%07d.raw" % i


class TestLoop(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_staging_loop-")
        self.root = os.path.join(self.d, "root")
        self.stage = os.path.join(self.root, "raw_v1")
        for d in (self.stage, os.path.join(self.root, "l0")):
            os.makedirs(d)
        self.py = os.path.join(self.d, "fakepy")
        with open(self.py, "w") as f:
            f.write(FAKE % sys.executable)
        os.chmod(self.py, 0o755)
        self.log = os.path.join(self.d, "log")
        self.p = None

    def tearDown(self):
        if self.p and self.p.poll() is None:
            os.killpg(self.p.pid, signal.SIGKILL)
            self.p.wait()
        shutil.rmtree(self.d, ignore_errors=True)

    def make(self, first, n, where=None):
        for i in range(first, first + n):
            p = os.path.join(where or self.stage, raw(i))
            with open(p, "w") as f:
                f.write("x")
            os.utime(p, (1000 + i, 1000 + i))

    def start(self, stage=None, **env):
        args = [
            self.py,
            "tool",
            stage or self.stage,
            self.root,
            "0",
            "1",
            "1",
            "1",
            "0",
            "0",
        ]
        with open(self.log, "w") as f:
            self.p = subprocess.Popen(
                ["/bin/bash", LOOP, *args],
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=dict(os.environ, **env),
            )

    def text(self):
        with open(self.log) as f:
            return f.read()

    def passes(self, n, timeout=20):
        end = time.time() + timeout
        while self.text().count("GB free") < n:
            self.assertLess(time.time(), end, "timed out:\n" + self.text())
            time.sleep(0.05)

    def ls(self, sub):
        return sorted(os.listdir(os.path.join(self.root, sub)))

    def stop(self):
        os.kill(self.p.pid, signal.SIGTERM)  # the loop alone, as KillMode=mixed does
        self.p.wait(20)
        self.assertEqual(self.p.returncode, 0)
        self.assertIn("stopped on SIGTERM after a complete step", self.text())

    def test_folded_files_are_set_aside_and_the_next_pass_follows(self):
        self.make(0, 5)
        self.start()
        self.passes(1)
        self.assertEqual(self.ls("raw_done"), [raw(i) for i in range(4)])
        self.assertEqual(
            self.ls("raw_v1"), [raw(4)], "the file being written must stay"
        )
        self.make(5, 2)
        self.passes(3)
        self.assertEqual(self.ls("raw_done"), [raw(i) for i in range(6)])
        self.assertEqual(self.ls("raw_v1"), [raw(6)])
        self.stop()
        mtime = os.path.getmtime(os.path.join(self.root, "raw_done", raw(2)))
        self.assertEqual(mtime, 1002, "a later --redo needs the archiver's mtime")

    def test_the_newest_by_mtime_stays_too(self):
        self.make(0, 5)
        os.utime(os.path.join(self.stage, raw(1)), (9000, 9000))
        self.start()
        self.passes(1)
        self.stop()
        self.assertEqual(self.ls("raw_v1"), [raw(1), raw(4)])

    def test_a_refused_file_is_kept_apart_and_named(self):
        self.make(0, 4)
        self.start(REFUSE=raw(1))
        self.passes(1)
        self.stop()
        self.assertEqual(self.ls("raw_refused"), [raw(1)])
        self.assertEqual(self.ls("raw_done"), [raw(0), raw(2)])
        self.assertIn("refused file %s (test) kept" % raw(1), self.text())

    def test_the_last_manifest_line_of_a_name_wins(self):
        self.make(0, 3)
        with open(os.path.join(self.root, "l0", "manifest.jsonl"), "w") as f:
            f.write(json.dumps({"file": raw(0), "refused": "once"}) + "\n")
            f.write(json.dumps({"file": raw(0)}) + "\n")
        self.start()
        self.passes(1)
        self.stop()
        self.assertEqual(self.ls("raw_done"), [raw(0), raw(1)])

    def test_a_file_that_changed_since_its_fold_stays(self):
        self.make(0, 4)
        with open(os.path.join(self.root, "l0", "manifest.jsonl"), "w") as f:
            f.write(json.dumps({"file": raw(0), "size": 1}) + "\n")
            f.write(json.dumps({"file": raw(1), "size": 5}) + "\n")
        self.start()
        self.passes(1)
        self.stop()
        self.assertEqual(self.ls("raw_done"), [raw(0), raw(2)])
        self.assertIn(
            "SET ASIDE REFUSED %s: 1 B, 5 B when folded" % raw(1), self.text()
        )

    def test_an_existing_name_is_never_overwritten(self):
        self.make(0, 4)
        done = os.path.join(self.root, "raw_done")
        os.makedirs(done)
        with open(os.path.join(done, raw(1)), "w") as f:
            f.write("older")
        self.start()
        self.passes(1)
        self.stop()
        self.assertEqual(self.ls("raw_v1"), [raw(1), raw(3)])
        with open(os.path.join(done, raw(1))) as f:
            self.assertEqual(f.read(), "older")
        self.assertIn("SET ASIDE REFUSED " + raw(1), self.text())

    @unittest.skipUnless(
        os.path.isdir("/dev/shm")
        and os.stat("/dev/shm").st_dev != os.stat(tempfile.gettempdir()).st_dev,
        "needs a second file system",
    )
    def test_another_file_system_moves_nothing(self):
        other = tempfile.mkdtemp(prefix="test_cube_staging_loop-", dir="/dev/shm")
        self.addCleanup(shutil.rmtree, other, True)
        self.make(0, 4, other)
        self.start(stage=other)
        self.passes(1)
        self.stop()
        self.assertEqual(sorted(os.listdir(other)), [raw(i) for i in range(4)])
        self.assertIn("is not on the file system", self.text())

    def test_a_stop_waits_for_the_fold_and_moves_nothing_after_it(self):
        self.make(0, 4)
        self.start(FOLD_S="2")
        while "FOLD\n" not in self.text():
            time.sleep(0.05)
        self.stop()
        self.assertIn("FOLDED", self.text())
        self.assertEqual(self.ls("raw_v1"), [raw(i) for i in range(4)])
        self.assertEqual(self.text().count("FOLD\n"), 1)


if __name__ == "__main__":
    unittest.main()
