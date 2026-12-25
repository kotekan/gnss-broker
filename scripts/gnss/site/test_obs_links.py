"""obs_links.py: links are made only onto existing files, nothing that exists is ever replaced."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest import mock

import obs_links as ol

def read(path):
    with open(path) as fh:
        return fh.read()


NOW = 1798241400.0  # 2026-12-25 23:30:00 UTC
TODAY, NEXT, YDAY = "20261225", "20261226", "20261224"


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.link = os.path.join(self.tmp.name, "home", "obs")
        self.target = os.path.join(self.tmp.name, "disk", "chord", "obs")
        os.makedirs(self.link)
        # three chains, two of them with element rows; one chain only yesterday
        for n in ("gps_l5", "gal_e6", "cs_1176", "elem_gps_l5", "elem_gal_e6", "rf_chan"):
            self.put("%s_%s.jsonl" % (n, TODAY))
        self.put("qzss_l5_%s.jsonl" % YDAY)
        self.put("old_x_20261201.jsonl")
        os.makedirs(os.path.join(self.link, "elem_ref"))
        self.put(os.path.join("elem_ref", "gps_l5_%s.jsonl" % TODAY))

    def put(self, name, text="row\n", d=None):
        with open(os.path.join(d or self.link, name), "w") as fh:
            fh.write(text)

    def go(self, *argv, free=5000.0, expect=0):
        out = io.StringIO()
        with mock.patch.object(ol, "free_gb", lambda p: free), contextlib.redirect_stdout(out):
            rc = ol.main(["--link-dir", self.link, "--target-dir", self.target, "--now", str(NOW)] + list(argv))
        self.assertEqual(rc, expect, out.getvalue())
        self.out = out.getvalue()
        p = ol.status_path(self.target)
        return json.loads(read(p)) if os.path.exists(p) else None

    def tree(self):
        got = {}
        for d, _, files in os.walk(self.tmp.name):
            for f in files:
                p = os.path.join(d, f)
                got[p] = os.readlink(p) if os.path.islink(p) else read(p)
        return got

    def nxt(self, chain):
        return "%s_%s.jsonl" % (chain, NEXT)

    def test_names_from_existing_files(self):
        self.assertEqual(
            ol.derive(self.link, NOW), (["cs_1176", "gal_e6", "gps_l5", "qzss_l5"], ["gal_e6", "gps_l5"])
        )
        st = self.go()
        want = sorted(self.nxt(c) for c in "cs_1176 gal_e6 gps_l5 qzss_l5 elem_gal_e6 elem_gps_l5".split())
        self.assertEqual(sorted(st["made"]), want)
        self.assertEqual((st["day"], st["chains"], st["elem_chains"]), (NEXT, 4, 2))
        self.assertEqual(st["errors"] + st["skipped"] + st["kept"] + st["removed_stale"], [])
        for n in want:
            p = os.path.join(self.link, n)
            self.assertTrue(os.path.islink(p))
            self.assertEqual(os.readlink(p), os.path.join(self.target, n))
            self.assertTrue(os.path.isfile(os.path.join(self.target, n)))
            self.assertEqual(os.path.getsize(p), 0)

    def test_parse(self):
        self.assertEqual(ol.parse("gps_l5_20261225.jsonl"), (False, "gps_l5", "20261225"))
        self.assertEqual(ol.parse("elem_gw_1202_20261225.jsonl"), (True, "gw_1202", "20261225"))
        for n in ("rf_chan_20261225.jsonl", "elem_rf_chan_20261225.jsonl", "gps_l5_20261225.jsonl.zst",
                  "gps_l5_20260910.corrupt.txt", "elem_ref", "gps_l5.jsonl", "elem_elem_a_20261225.jsonl"):
            self.assertIsNone(ol.parse(n), n)

    def test_rf_chan_and_subdirectories_untouched(self):
        self.go("--today")
        self.assertFalse(os.path.lexists(os.path.join(self.link, self.nxt("rf_chan"))))
        self.assertFalse(os.path.islink(os.path.join(self.link, "rf_chan_%s.jsonl" % TODAY)))
        self.assertEqual(os.listdir(os.path.join(self.link, "elem_ref")), ["gps_l5_%s.jsonl" % TODAY])
        self.assertFalse(any("rf_chan" in f or "elem_ref" in f for f in os.listdir(self.target)))

    def test_link_only_after_directory_and_target(self):
        seen, real = [], os.symlink

        def symlink(target, link):
            seen.append((os.path.isdir(os.path.dirname(target)), os.path.isfile(target)))
            real(target, link)

        with mock.patch.object(ol.os, "symlink", symlink):
            self.go()
        self.assertEqual(len(seen), 6)
        self.assertTrue(all(d and f for d, f in seen))

    def test_no_link_when_the_target_cannot_be_made(self):
        os.makedirs(os.path.dirname(self.target))
        self.put("obs", "a file where the directory should be", d=os.path.dirname(self.target))
        st = self.go(expect=1)
        self.assertEqual(st["made"], [])
        self.assertEqual(len(st["errors"]), 6)
        self.assertFalse(any(os.path.islink(os.path.join(self.link, f)) for f in os.listdir(self.link)))

    def test_existing_file_and_link_left_alone_and_reported(self):
        self.put(self.nxt("gps_l5"), "early rows\n")
        os.symlink("/somewhere/else.jsonl", os.path.join(self.link, self.nxt("gal_e6")))
        os.makedirs(self.target)
        self.put(self.nxt("cs_1176"), "kept rows\n", d=self.target)  # a target with rows already
        st = self.go()
        self.assertEqual(
            sorted((s["name"], s["reason"]) for s in st["skipped"]),
            [(self.nxt("gal_e6"), "a link to /somewhere/else.jsonl"), (self.nxt("gps_l5"), "a regular file")],
        )
        self.assertEqual(len(st["made"]), 4)
        self.assertEqual(read(os.path.join(self.link, self.nxt("gps_l5"))), "early rows\n")
        self.assertFalse(os.path.islink(os.path.join(self.link, self.nxt("gps_l5"))))
        self.assertEqual(os.readlink(os.path.join(self.link, self.nxt("gal_e6"))), "/somewhere/else.jsonl")
        self.assertEqual(read(os.path.join(self.link, self.nxt("cs_1176"))), "kept rows\n")  # not truncated

    def test_file_that_appears_while_linking_is_kept(self):
        self.lost_race()

    def lost_race(self):
        real = os.symlink

        def symlink(target, link):
            if "cs_1176" in link:
                with open(link, "w") as fh:  # the writer got there first
                    fh.write("first row\n")
            real(target, link)

        with mock.patch.object(ol.os, "symlink", symlink):
            st = self.go()
        self.assertEqual(st["skipped"], [{"name": self.nxt("cs_1176"), "reason": "appeared while the link was made"}])
        self.assertEqual(read(os.path.join(self.link, self.nxt("cs_1176"))), "first row\n")
        self.assertEqual(st["errors"], [])
        return st

    def test_lost_race_removes_the_empty_target_it_made(self):
        st = self.lost_race()
        self.assertFalse(os.path.lexists(os.path.join(self.target, self.nxt("cs_1176"))))
        self.assertEqual(sorted(os.listdir(self.target)), sorted(st["made"]))  # the other five stay

    def test_lost_race_keeps_a_target_that_was_there(self):
        os.makedirs(self.target)
        self.put(self.nxt("cs_1176"), "", d=self.target)  # empty, but not this run's
        self.put(self.nxt("elem_gps_l5"), "rows\n", d=self.target)
        real = os.symlink

        def symlink(target, link):
            if "cs_1176" in link or "elem_gps_l5" in link:
                self.put(os.path.basename(link), "first row\n")
            real(target, link)

        with mock.patch.object(ol.os, "symlink", symlink):
            st = self.go()
        self.assertEqual(len(st["skipped"]), 2)
        self.assertEqual(read(os.path.join(self.target, self.nxt("cs_1176"))), "")
        self.assertEqual(read(os.path.join(self.target, self.nxt("elem_gps_l5"))), "rows\n")

    def test_second_run_is_a_no_op(self):
        first = self.go()
        with open(os.path.join(self.link, self.nxt("gps_l5")), "a") as fh:
            fh.write("a row\n")
        before = self.tree()
        st = self.go()
        self.assertEqual(st["made"], [])
        self.assertEqual(sorted(st["kept"]), sorted(first["made"]))
        after = self.tree()
        after.pop(ol.status_path(self.target)), before.pop(ol.status_path(self.target))
        self.assertEqual(after, before)

    def test_next_day_list_follows_the_links(self):
        self.go()
        st = self.go("--now", str(NOW + 86400))  # qzss_l5 has no file of 12-25 or 12-26 but its link
        self.assertEqual(len(st["made"]), 6)
        self.assertTrue(os.path.islink(os.path.join(self.link, "qzss_l5_20261227.jsonl")))

    def test_only(self):
        st = self.go("--only", "gps_l5,cs_1176")
        self.assertEqual(sorted(st["made"]), sorted([self.nxt("gps_l5"), self.nxt("cs_1176"), self.nxt("elem_gps_l5")]))
        self.assertEqual(sorted(os.listdir(self.target)), sorted(st["made"]))
        st = self.go("--only", "gps_l9", expect=1)
        self.assertEqual(st["made"], [])
        self.assertIn("gps_l9", st["errors"][0])

    def test_chains_and_config(self):
        st = self.go("--chains", "gps_l5,new_one", "--dry-run")
        self.assertIsNone(st)
        for n in (self.nxt("gps_l5"), self.nxt("new_one"), self.nxt("elem_gps_l5")):
            self.assertIn("made " + n, self.out)
        self.assertNotIn("gal_e6", self.out)
        cfg = os.path.join(self.tmp.name, "c.json")
        self.put(cfg, json.dumps({"chains": ["aa_1", "bb_2"], "elem": ["bb_2"]}))
        st = self.go("--config", cfg)
        self.assertEqual(sorted(st["made"]), sorted([self.nxt("aa_1"), self.nxt("bb_2"), self.nxt("elem_bb_2")]))

    def test_floor_guard(self):
        st = self.go("--today", "--floor-gb", "1700", "--day-gb", "70", free=1769.0)
        self.assertTrue(st["held_for_floor"])
        self.assertEqual(st["made"], [])
        self.assertEqual(st["free_gb"], 1769.0)
        self.assertIn("HELD", self.out)
        self.assertFalse(os.path.exists(self.target))
        self.assertFalse(any(os.path.islink(os.path.join(self.link, f)) for f in os.listdir(self.link)))
        st = self.go(free=1771.0)
        self.assertFalse(st["held_for_floor"])
        self.assertEqual(len(st["made"]), 6)

    def test_stale_links(self):
        os.makedirs(self.target)
        other = os.path.join(self.tmp.name, "other")
        os.makedirs(other)

        def link(name, d=self.target, target_exists=False):
            if target_exists:
                self.put(name, d=d)
            os.symlink(os.path.join(d, name), os.path.join(self.link, name))
            return name

        old_gone = link("gps_l5_20261217.jsonl")
        old_elem_gone = link("elem_gps_l5_20261217.jsonl")
        old_there = link("gal_e6_20261217.jsonl", target_exists=True)
        recent_gone = link("gps_l5_20261223.jsonl")  # two days back exactly: stays
        elsewhere = link("cs_1176_20261217.jsonl", d=other)
        self.put("qzss_l5_20261217.jsonl", "rows\n")  # a regular file of the same age
        st = self.go()
        self.assertEqual(sorted(st["removed_stale"]), sorted([old_gone, old_elem_gone]))
        for n in (old_gone, old_elem_gone):
            self.assertFalse(os.path.lexists(os.path.join(self.link, n)))
        for n in (old_there, recent_gone, elsewhere):
            self.assertTrue(os.path.islink(os.path.join(self.link, n)), n)
        self.assertEqual(read(os.path.join(self.link, "qzss_l5_20261217.jsonl")), "rows\n")
        self.assertEqual(read(os.path.join(self.link, "old_x_20261201.jsonl")), "row\n")
        self.assertEqual(self.go("--stale-days", "1")["removed_stale"], [recent_gone])

    def test_stale_removal_goes_on_below_the_floor(self):
        os.makedirs(self.target)
        os.symlink(os.path.join(self.target, "gps_l5_20261217.jsonl"), os.path.join(self.link, "gps_l5_20261217.jsonl"))
        st = self.go(free=10.0)
        self.assertTrue(st["held_for_floor"])
        self.assertEqual(st["removed_stale"], ["gps_l5_20261217.jsonl"])

    def test_append_through_the_link_lands_in_the_target(self):
        self.go()
        for _ in range(2):  # the broker's way: opened by name at every write
            with open(os.path.join(self.link, self.nxt("elem_gps_l5")), "a") as fh:
                fh.write('{"t":1}\n')
        self.assertEqual(read(os.path.join(self.target, self.nxt("elem_gps_l5"))), '{"t":1}\n{"t":1}\n')
        self.assertTrue(os.path.islink(os.path.join(self.link, self.nxt("elem_gps_l5"))))

    def test_dry_run_changes_nothing(self):
        os.symlink(os.path.join(self.target, "gps_l5_20261217.jsonl"), os.path.join(self.link, "gps_l5_20261217.jsonl"))
        before = self.tree()
        st = self.go("--dry-run", "--today")
        self.assertIsNone(st)
        self.assertEqual(self.tree(), before)
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "disk")))
        self.assertIn("DRY RUN", self.out)
        self.assertIn("7 made", self.out)  # 6 of tomorrow + today's qzss_l5
        self.assertIn("made qzss_l5_%s.jsonl" % TODAY, self.out)
        self.assertIn("stale link gps_l5_20261217.jsonl", self.out)

    def test_today_never_replaces(self):
        before = {f: read(os.path.join(self.link, f)) for f in os.listdir(self.link) if f.endswith(".jsonl")}
        st = self.go("--today")
        self.assertEqual(len(st["made"]), 7)
        self.assertIn("qzss_l5_%s.jsonl" % TODAY, st["made"])  # nothing was there: linked
        for f, text in before.items():
            p = os.path.join(self.link, f)
            self.assertFalse(os.path.islink(p), f)
            self.assertEqual(read(p), text)
        self.assertFalse(os.path.exists(os.path.join(self.target, "gps_l5_%s.jsonl" % TODAY)))
        self.assertEqual(self.go("--today")["made"], [])

    def test_without_today_no_link_for_today(self):
        st = self.go()
        self.assertFalse(os.path.lexists(os.path.join(self.link, "qzss_l5_%s.jsonl" % TODAY)))
        self.assertTrue(all(NEXT in n for n in st["made"]))

    def test_no_names_is_an_error(self):
        for f in os.listdir(self.link):
            if TODAY in f or YDAY in f:
                os.remove(os.path.join(self.link, f))
        st = self.go(expect=1)
        self.assertEqual(st["made"], [])
        self.assertIn("no names", st["errors"][0])

    def test_one_instance(self):
        import fcntl

        os.makedirs(os.path.dirname(self.target))
        with open(os.path.join(os.path.dirname(self.target), "links.lock"), "w") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            with self.assertRaises(SystemExit):
                self.go()
        self.assertFalse(os.path.exists(self.target))

    def test_free_gb_of_a_path_not_made_yet(self):
        self.assertGreater(ol.free_gb(self.target), 0)
        self.assertFalse(os.path.exists(self.target))


if __name__ == "__main__":
    unittest.main()
