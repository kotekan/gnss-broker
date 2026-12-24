"""obs_mirror.py: appended bytes only, whole lines only, today and yesterday, the floor."""

import calendar
import json
import os
import tempfile
import unittest

import obs_mirror as om

NOW = calendar.timegm((2026, 12, 24, 12, 0, 0))


def put(p, data, mode="ab"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, mode) as f:
        f.write(data)


def get(p):
    with open(p, "rb") as f:
        return f.read()


class Mirror(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src, self.out = self.tmp.name + "/src", self.tmp.name + "/out"
        self.sources = [
            {"dir": self.src + "/obs", "to": "chord", "names": ["a_{day}.jsonl"]},
            {"dir": self.src + "/gw", "to": "gw", "names": ["decoded.jsonl"]},
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def cycle(self, free=lambda p: 5000.0, now=NOW):
        return om.cycle(self.sources, self.out, 1700.0, lambda n: None, now, free)

    def test_only_what_was_appended_and_only_whole_lines(self):
        s, d = self.src + "/obs/a_20261224.jsonl", self.out + "/chord/a_20261224.jsonl"
        put(
            s, b'{"t": 1}\n{"t": 2}\n{"t":'
        )  # the writer is in the middle of the third line
        st = self.cycle()
        self.assertEqual(get(d), b'{"t": 1}\n{"t": 2}\n')
        self.assertEqual((st["copied_bytes"], st["behind_bytes"]), (18, 5))
        put(s, b' 3}\n{"t": 4}\n')
        st = self.cycle()
        self.assertEqual(get(d), get(s))
        self.assertEqual((st["copied_bytes"], st["behind_bytes"]), (18, 0))
        self.assertEqual(self.cycle()["copied_bytes"], 0)  # nothing new: nothing read
        with open(self.out + "/mirror.json") as f:
            self.assertEqual(json.load(f)["files"], 1)

    def test_a_block_boundary_inside_a_line_loses_nothing(self):
        s, d = self.src + "/obs/a_20261224.jsonl", self.out + "/chord/a_20261224.jsonl"
        old, om.BLOCK = om.BLOCK, 7
        try:
            put(s, b"0123456789\nabcdefghij\nxyz")
            self.cycle()
            self.assertEqual(get(d), b"0123456789\nabcdefghij\n")
            put(s, b"\n")
            self.cycle()
            self.assertEqual(get(d), get(s))
        finally:
            om.BLOCK = old

    def test_a_rewritten_source_is_copied_again(self):
        s, d = self.src + "/obs/a_20261224.jsonl", self.out + "/chord/a_20261224.jsonl"
        put(s, b"one\ntwo\nthree\n")
        self.cycle()
        put(s, b"new\n", "wb")
        self.cycle()
        self.assertEqual(get(d), b"new\n")

    def test_a_source_rewritten_and_grown_past_its_copy_is_copied_again(self):
        s, d = self.src + "/obs/a_20261224.jsonl", self.out + "/chord/a_20261224.jsonl"
        put(s, b"one\ntwo\n")
        self.cycle()
        put(s, b"ONE\nTWO\nTHREE\nFOUR\n", "wb")  # another file under the name, longer
        self.cycle()
        self.assertEqual(get(d), get(s))

    def test_today_and_yesterday_stay_older_days_go_undated_files_stay(self):
        for day in ("20261222", "20261223", "20261224"):
            put(self.src + "/obs/a_%s.jsonl" % day, b"x\n")
            put(self.out + "/chord/a_%s.jsonl" % day, b"x\n")
        put(self.src + "/obs/b_20261224.jsonl", b"not listed\n")
        put(self.src + "/gw/decoded.jsonl", b"d\n")
        st = self.cycle()
        self.assertEqual(
            sorted(os.listdir(self.out + "/chord")),
            ["a_20261223.jsonl", "a_20261224.jsonl"],
        )
        self.assertEqual(os.listdir(self.out + "/gw"), ["decoded.jsonl"])
        self.assertEqual(st["expired_files"], 1)
        st = self.cycle(
            now=NOW + 10 * 86400
        )  # the undated file is never taken for an old day
        self.assertEqual(os.listdir(self.out + "/gw"), ["decoded.jsonl"])
        self.assertEqual(os.listdir(self.out + "/chord"), [])

    def test_below_the_floor_nothing_is_copied_but_old_days_still_go(self):
        put(self.src + "/obs/a_20261224.jsonl", b"x\n" * 1000)
        put(self.out + "/chord/a_20261220.jsonl", b"old\n")
        st = self.cycle(free=lambda p: 1700.0)
        self.assertTrue(st["held_for_floor"])
        self.assertEqual(
            (st["copied_bytes"], st["behind_bytes"], st["expired_files"]), (0, 2000, 1)
        )
        self.assertFalse(os.path.exists(self.out + "/chord/a_20261224.jsonl"))
        st = self.cycle()
        self.assertEqual((st["held_for_floor"], st["behind_bytes"]), (False, 0))

    def test_how_far_behind_is_said_per_day(self):
        put(self.src + "/obs/a_20261223.jsonl", b"closed\n")
        put(self.src + "/obs/a_20261224.jsonl", b"whole\npart")
        put(self.src + "/gw/decoded.jsonl", b"d\n")
        st = self.cycle()
        self.assertEqual(
            st["behind_by_day"], {"20261223": 0, "20261224": 4, "undated": 0}
        )
        self.assertEqual(st["behind_bytes"], 4)

    def test_the_ram_disk_when_it_is_mounted_else_the_disk_each_with_its_floor(self):
        real = os.path.ismount
        try:
            os.path.ismount = lambda p: p == om.RAM
            self.assertEqual(om.place(), (om.RAM + "/obs", om.RAM_FLOOR_GB))
            os.path.ismount = lambda p: False
            self.assertEqual(om.place(), (om.OUT, om.FLOOR_GB))
        finally:
            os.path.ismount = real
        self.assertEqual(om.place(om.RAM + "/x"), (om.RAM + "/x", om.RAM_FLOOR_GB))
        self.assertEqual(om.place("/var/tmp/x"), ("/var/tmp/x", om.FLOOR_GB))
        self.assertEqual(om.place("/var/tmp/x", 5.0), ("/var/tmp/x", 5.0))

    def test_the_default_list_names_what_the_daily_jobs_read(self):
        names = {n for s in om.SOURCES for n in s["names"]}
        for n in (
            "gps_l1ca_{day}.jsonl",
            "elem_gps_l5_{day}.jsonl",
            "gw_1202_{day}.jsonl",
            "decoded.jsonl",
        ):
            self.assertIn(n, names)
        self.assertNotIn(
            "elem_gps_l1ca_{day}.jsonl", names
        )  # no standalone code: no solve reads it
        self.assertEqual(len(om.SITE), 17)


if __name__ == "__main__":
    unittest.main()
