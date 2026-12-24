#!/usr/bin/env python3
"""Tests for cube_staging_loop.sh with a stand-in for the fold: which raw files a pass sets aside
and where, that the next pass follows, that a stop takes effect after the running fold, and, with
the raw files on a local spool, the order of the two directories and the lock shared with
cube_spool.py overflow (test_cube_spool.py has the rest of that tool).

    python3 test_cube_staging_loop.py        (about 40 s)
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
import time
import unittest

SECOND_FS = unittest.skipUnless(
    os.path.isdir("/dev/shm")
    and os.stat("/dev/shm").st_dev != os.stat(tempfile.gettempdir()).st_dev,
    "needs a second file system",
)
RUN = "/run/user/%d" % os.getuid()
THIRD_FS = unittest.skipUnless(
    os.path.isdir("/dev/shm") and os.path.isdir(RUN)
    and len({os.stat(d).st_dev for d in ("/dev/shm", RUN, tempfile.gettempdir())}) == 3,
    "needs three file systems",
)
HERE = os.path.dirname(os.path.abspath(__file__))
LOOP = os.path.join(HERE, "cube_staging_loop.sh")
# Stands in for the python that runs the fold: "compact" records the raw files (less the newest
# without --include-open, at most --max-files) with their size in the manifest, as refused when
# the name is in $REFUSE, and says so when one it was to fold is gone; at $BAD it fails. Anything
# else (the loop's own `python cube_spool.py ...`) goes to the real interpreter.
FAKE = r"""#!/bin/bash
if [ "${3:-}" != compact ]; then exec "%s" "$@"; fi
stage=$5; m=$7/l0/manifest.jsonl; n=1000000; open=1; order=cat
while [ $# -gt 0 ]; do
    case $1 in
        --max-files) n=$2 ;; --include-open) open=0 ;; --newest-first) order=tac ;;
    esac
    shift
done
echo "FOLD"
todo=
for f in $(ls "$stage" | grep '\.raw$' | head -n -$open | $order); do
    grep -qs "\"$f\"" "$m" && continue
    [ "$n" -gt 0 ] || break
    todo="$todo $f"; n=$((n - 1))
done
sleep "${FOLD_S:-0.1}"
for f in $todo; do
    [ "$f" != "${BAD:-}" ] || exit 1
    [ -e "$stage/$f" ] || echo "VANISHED $f"
    size=$(stat -c %%s "$stage/$f")
    case " ${REFUSE:-} " in
        *" $f "*) echo "{\"file\": \"$f\", \"size\": $size, \"refused\": \"test\"}" >> "$m" ;;
        *) echo "{\"file\": \"$f\", \"size\": $size}" >> "$m" ;;
    esac
    echo "folded $f of $stage"
done
echo "FOLDED"
"""


def raw(i, series=1):
    return "gnss_cube_v%d_%07d.raw" % (series, i)


class TestLoop(unittest.TestCase):
    loop = LOOP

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

    def make(self, first, n, where=None, series=1):
        for i in range(first, first + n):
            p = os.path.join(where or self.stage, raw(i, series))
            with open(p, "w") as f:
                f.write("x")
            os.utime(p, (1000 + i, 1000 + i))

    def start(self, stage=None, backlog=None, spool=None, pause="1", **env):
        args = [
            self.py,
            "tool",
            stage or self.stage,
            self.root,
            "2" if backlog else "0",
            pause,
            "1",
            "1",
            "0",
            "0",
            backlog or os.path.join(self.root, "raw"),
            spool or "",
        ]
        with open(self.log, "w") as f:
            self.p = subprocess.Popen(
                ["/bin/bash", self.loop, *args],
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

    def paused(self, timeout=40):
        end = time.time() + timeout
        while "pause 60 s" not in self.text():
            self.assertLess(time.time(), end, "timed out:\n" + self.text())
            time.sleep(0.05)

    def where(self, sub):
        return os.path.join(self.root, sub)

    def ls(self, sub):
        return sorted(os.listdir(self.where(sub)))

    def folded(self):
        return [l.split()[1] for l in self.text().splitlines() if l.startswith("folded ")]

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
        mtime = os.path.getmtime(os.path.join(self.where("raw_done"), raw(2)))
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
            f.write(json.dumps({"file": raw(0), "size": 1, "refused": "once"}) + "\n")
            f.write(json.dumps({"file": raw(0), "size": 1}) + "\n")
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
        done = self.where("raw_done")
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

    @SECOND_FS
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

    def test_a_pass_is_bounded_and_the_next_follows_without_a_pause(self):
        self.make(0, 8)
        self.start(pause="60", PASS_FILES="3")
        self.passes(2)  # a pause between them would time this out
        self.stop()
        self.assertEqual(self.folded(), [raw(i) for i in range(6)], "oldest first, 3 a pass")
        self.assertEqual(self.ls("raw_done"), [raw(i) for i in range(6)])

    def test_a_file_the_fold_stops_at_does_not_hold_up_the_newer_ones(self):
        self.make(0, 10)
        self.start(PASS_FILES="4", BAD=raw(2))
        self.passes(4)
        self.stop()
        # Oldest first to the bad file; from the newest at once; oldest first again after that
        # good pass and the pause; and from the newest to the bad file.
        self.assertEqual(self.folded(), [raw(i) for i in (0, 1, 8, 7, 6, 5, 4, 3)])
        self.assertEqual(self.ls("raw_v1"), [raw(2), raw(9)])
        text = self.text()
        self.assertGreater(text.index("pause"), text.index("folded " + raw(8)))
        self.assertIn("FOLD FAILED", text)

    def test_a_fold_that_always_fails_does_not_spin(self):
        self.make(0, 4)
        self.start(pause="60", PASS_FILES="9", BAD=raw(0))
        self.paused()
        self.stop()
        self.assertEqual(self.text().count("FOLD\n"), 2, "from the oldest, from the newest")
        self.assertEqual(self.ls("raw_v1"), [raw(0), raw(3)])

    def test_a_fold_that_gets_nowhere_does_not_spin(self):
        self.make(0, 6)
        # Named in the manifest at another size: never folded again, never set aside.
        with open(os.path.join(self.root, "l0", "manifest.jsonl"), "w") as f:
            for i in range(5):
                f.write(json.dumps({"file": raw(i), "size": 7}) + "\n")
        self.start(pause="60", PASS_FILES="2")
        self.passes(1)
        time.sleep(1.5)
        self.stop()
        self.assertEqual(self.text().count("FOLD\n"), 1)


@SECOND_FS
class TestLocalSpool(TestLoop):
    """STAGE is <spool>/raw on another file system than the archive, and raw_v1 there the backlog.
    What TestLoop asks of a pass holds here too, with done/ for raw_done."""

    test_another_file_system_moves_nothing = None

    def setUp(self):
        super().setUp()
        self.spool = tempfile.mkdtemp(prefix="test_cube_staging_loop-", dir="/dev/shm")
        self.addCleanup(shutil.rmtree, self.spool, True)
        self.old, self.stage = self.stage, os.path.join(self.spool, "raw")
        os.makedirs(self.stage)
        # The real scripts, but for the floor under the disk: a test host's is lower.
        site = os.path.join(self.d, "site")
        os.makedirs(site)
        self.loop = shutil.copy(LOOP, site)
        with open(os.path.join(HERE, "cube_spool.py")) as f:
            text = f.read()
        self.assertIn("\nDISK_FLOOR_GB = 1200 ", text)
        self.tool = os.path.join(site, "cube_spool.py")
        with open(self.tool, "w") as f:
            f.write(text.replace("\nDISK_FLOOR_GB = 1200 ", "\nDISK_FLOOR_GB = 0 "))

    def start(self, stage=None, backlog=None, spool=None, pause="1", **env):
        super().start(stage, backlog or self.old, spool or self.spool, pause, **env)

    def where(self, sub):
        if sub == "raw_done":
            return os.path.join(self.spool, "done")
        return self.stage if sub == "raw_v1" else super().where(sub)

    def test_the_old_series_is_folded_to_its_last_file_behind_the_new_one(self):
        self.make(0, 5, self.old)
        self.make(0, 6, series=2)
        os.utime(os.path.join(self.stage, raw(5, 2)))  # the archiver writes there now
        self.start(pause="60", PASS_FILES="3")
        self.paused()
        self.stop()
        new, old = [raw(i, 2) for i in range(5)], [raw(i) for i in (4, 3, 2, 1, 0)]
        # Steps of 2 old files, each behind a pass over the stage.
        self.assertEqual(self.folded(), new[:3] + old[:2] + new[3:] + old[2:])
        self.assertEqual(self.text().count("compact backlog"), 3)
        self.assertEqual(os.listdir(self.old), [])
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "raw_done"))), sorted(old))
        self.assertEqual(self.ls("raw_done"), new)
        self.assertEqual(self.ls("raw_v1"), [raw(5, 2)])

    def test_a_backlog_directory_still_written_to_keeps_its_newest(self):
        self.make(0, 3, self.old)
        os.utime(os.path.join(self.old, raw(2)))  # now
        self.start()
        self.passes(3)
        self.stop()
        self.assertEqual(os.listdir(self.old), [raw(2)])

    def test_with_a_silent_archiver_the_newest_old_file_stays_too(self):
        """Nobody has written anywhere for 10 min: the archiver may be back in the old directory
        (a rollback) with a file open and its senders silent."""
        self.make(0, 3, self.old)
        self.make(0, 2, series=2)
        self.start()
        self.passes(4)
        self.stop()
        self.assertEqual(os.listdir(self.old), [raw(2)])
        self.assertNotIn(raw(2), self.folded())

    def overflow(self):
        return subprocess.Popen(
            [sys.executable, self.tool, "overflow", "--spool", self.spool, "--root", self.root,
             "--raw-max-gb", "0", "--turn-files", "2", "--yield-s", "0.2"],
            stdout=subprocess.PIPE, text=True)

    def test_an_overflow_and_the_fold_never_meet(self):
        self.make(0, 20, series=2)
        os.utime(os.path.join(self.stage, raw(19, 2)))  # the archiver writes there now
        self.start(FOLD_S="0.5", PASS_FILES="4")
        moved = 0
        for _ in range(4):
            time.sleep(0.4)
            p = self.overflow()
            moved += p.communicate(timeout=30)[0].count("overflow: 2 of")
        end = time.time() + 40
        while len(self.folded()) < 19 and time.time() < end:
            time.sleep(0.05)
        self.passes(self.text().count("GB free") + 2)
        self.stop()
        self.assertGreater(moved, 0, "the overflow never had its turn")
        self.assertNotIn("VANISHED", self.text())
        self.assertEqual(sorted(self.folded()), [raw(i, 2) for i in range(19)], "each file once")
        self.assertEqual(os.listdir(self.old), [])
        done = self.ls("raw_done") + os.listdir(os.path.join(self.root, "raw_done"))
        self.assertEqual(sorted(done), [raw(i, 2) for i in range(19)])

    def test_the_loop_waits_for_the_lock_and_a_stop_ends_the_wait(self):
        self.make(0, 4, series=2)
        with open(os.path.join(self.spool, "lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.start()
            time.sleep(1)
            self.assertNotIn("FOLD", self.text())
            self.stop()
        self.assertNotIn("FOLD", self.text())

    def test_a_killed_loop_keeps_the_lock_until_its_fold_ends(self):
        self.make(0, 4, series=2)
        self.start(FOLD_S="2")
        while "FOLD\n" not in self.text():
            time.sleep(0.05)
        self.p.kill()  # the loop alone
        self.p.wait()
        with open(os.path.join(self.spool, "lock"), "w") as lock:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_EX)
        self.assertIn("FOLDED", self.text())


@THIRD_FS
class TestSpill(TestLocalSpool):
    """RAM first, the disk as spill: STAGE is <spool>/raw on /dev/shm (the tmpfs), SPILL_SPOOL a
    spool on a third file system (the disk), and the archive in the temporary directory. With
    nothing in the spill, all that TestLocalSpool asks holds unchanged."""

    def setUp(self):
        super().setUp()
        self.spill = tempfile.mkdtemp(prefix="test_cube_staging_loop-", dir=RUN)
        self.addCleanup(shutil.rmtree, self.spill, True)
        os.makedirs(os.path.join(self.spill, "raw"))

    def start(self, stage=None, backlog=None, spool=None, pause="1", **env):
        env.setdefault("SPILL_SPOOL", self.spill)
        super().start(stage, backlog, spool, pause, **env)

    def sp(self, *p):
        return sorted(os.listdir(os.path.join(self.spill, *p)))

    def test_the_spill_is_folded_after_the_stage_and_before_the_backlog(self):
        self.make(0, 5, os.path.join(self.spill, "raw"), series=2)
        self.make(5, 4, series=2)
        self.make(0, 3, self.old)
        self.start(pause="60")
        self.paused()
        self.stop()
        stage, spill = [raw(i, 2) for i in (5, 6, 7)], [raw(i, 2) for i in range(5)]
        self.assertEqual(self.folded(), stage + spill + [raw(1), raw(0)])
        self.assertEqual(self.sp("raw"), [], "the newest and highest-numbered spill go too")
        self.assertEqual(self.sp("done"), spill)
        self.assertEqual(self.ls("raw_done"), stage)
        self.assertEqual(self.ls("raw_v1"), [raw(8, 2)], "the archiver's file stays")
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, "raw_done"))),
                         [raw(0), raw(1)])
        text = self.text()
        self.assertLess(text.index("compact spill"), text.index("compact backlog"))

    def test_a_spill_pass_is_bounded_and_the_stage_comes_between(self):
        self.make(0, 5, os.path.join(self.spill, "raw"), series=2)
        self.make(10, 2, series=2)
        self.start(pause="60", PASS_FILES="2")
        self.paused()
        self.stop()
        f = self.folded()
        self.assertEqual(sorted(f), sorted([raw(i, 2) for i in (0, 1, 2, 3, 4, 10)]))
        self.assertEqual(f[0], raw(10, 2))
        self.assertGreaterEqual(self.text().count("compact spill"), 3, "2 files a step")
        self.assertEqual(self.sp("raw"), [])

    def test_the_spill_waits_for_its_lock_and_a_stop_ends_the_wait(self):
        self.make(0, 3, os.path.join(self.spill, "raw"), series=2)
        self.make(5, 3, series=2)
        with open(os.path.join(self.spill, "lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.start()
            self.passes(1)
            time.sleep(1)
            self.assertNotIn("compact spill", self.text())
            self.stop()
        self.assertEqual(self.sp("raw"), [raw(i, 2) for i in range(3)])
        self.assertEqual(self.ls("raw_done"), [raw(5, 2), raw(6, 2)], "the stage was folded")

    def test_each_spool_is_trimmed_by_its_own_limits(self):
        """SPOOL_LIMITS=ram: the tmpfs's set-aside uses the RAM_ limits (done/ at most 0 here),
        the spill's those of the disk (done/ at most 1000 GB)."""
        with open(self.tool) as f:
            text = f.read()
        for name in ("RAM_DONE_MAX_GB", "RAM_DISK_FLOOR_GB"):
            text, n = re.subn(r"^%s = \d+" % name, name + " = 0", text, flags=re.M)
            self.assertEqual(n, 1, name)
        with open(self.tool, "w") as f:
            f.write(text)
        self.make(0, 3, os.path.join(self.spill, "raw"), series=2)
        self.make(5, 3, series=2)
        self.start(pause="60", SPOOL_LIMITS="ram")
        self.paused()
        self.stop()
        self.assertEqual(self.ls("raw_done"), [], "trimmed to the RAM limit")
        self.assertIn("done/: deleted the oldest 2", self.text())
        self.assertEqual(self.sp("done"), [raw(i, 2) for i in range(3)])

    def test_a_spill_still_written_to_is_left(self):
        self.make(0, 3, os.path.join(self.spill, "raw"), series=2)
        os.utime(os.path.join(self.spill, "raw", raw(2, 2)))  # now
        self.make(5, 3, series=2)
        self.start(pause="60")
        self.paused()
        self.stop()
        self.assertIn("SPILL NOT FOLDED", self.text())
        self.assertEqual(self.sp("raw"), [raw(i, 2) for i in range(3)])

    def test_the_spill_as_stage_is_refused(self):
        self.start(stage=os.path.join(self.spill, "raw"), spool=self.spill)
        self.p.wait(20)
        self.assertEqual(self.p.returncode, 2)
        self.assertIn("REFUSED", self.text())

    def test_without_spill_spool_the_spill_is_not_touched(self):
        self.make(0, 3, os.path.join(self.spill, "raw"), series=2)
        self.make(5, 3, series=2)
        self.start(pause="60", SPILL_SPOOL="")
        self.paused()
        self.stop()
        self.assertNotIn("spill", self.text())
        self.assertEqual(self.sp("raw"), [raw(i, 2) for i in range(3)])


if __name__ == "__main__":
    unittest.main()
