#!/usr/bin/env python3
"""orbit_archive.py: a changed file is saved once per cadence, an unchanged one never again, a
half-written JSON waits for the next run, and at() returns the copy that was current at a time."""
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import unittest

TMP = tempfile.mkdtemp(prefix="orbit_archive_test_")
os.environ["ORBIT_ARCHIVE_ROOT"] = os.path.join(TMP, "archive")
os.environ["ORBIT_ARCHIVE_LOG"] = os.path.join(TMP, "log")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orbit_archive as oa  # noqa: E402

ALL_NAV_SIGNS = dict(oa.NAV_SIGNS)


def write(path, obj, mtime):
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))
    os.utime(path, (mtime, mtime))


class OrbitArchive(unittest.TestCase):
    def setUp(self):
        self.src = tempfile.mkdtemp(dir=TMP)
        shutil.rmtree(oa.ROOT, ignore_errors=True)
        oa.SOURCES.clear()
        oa.NAV_SIGNS.clear()
        oa.SOURCES["t-fast"] = (self.src, ["*.json"], 0, "test")
        oa.SOURCES["t-slow"] = (self.src, ["slow/*.json"], 3600, "test")
        os.makedirs(os.path.join(self.src, "slow"))

    def test_saved_on_change_only(self):
        p = os.path.join(self.src, "a.json")
        t0 = 1796000000.0
        write(p, {"v": 1}, t0)
        oa.collect(["t-fast"])
        oa.collect(["t-fast"])  # unchanged: not saved again
        write(p, {"v": 2}, t0 + 600)
        oa.collect(["t-fast"])
        es = oa.entries("t-fast", t0 - 1, t0 + 700)
        self.assertEqual([e["mtime"] for e in es], [t0, t0 + 600])
        path, e = oa.at("t-fast", t0 + 300, "a.json")
        self.assertEqual(json.loads(oa.read(path)), {"v": 1})
        path, e = oa.at("t-fast", t0 + 600, "a.json")
        self.assertEqual(json.loads(oa.read(path)), {"v": 2})
        self.assertEqual(oa.at("t-fast", t0 - 1, "a.json"), (None, None))

    def test_cadence_and_subdir_name(self):
        p = os.path.join(self.src, "slow", "b.json")
        now = time.time()
        write(p, {"v": 1}, now - 10)
        oa.collect(["t-slow"])
        write(p, {"v": 2}, now - 5)
        oa.collect(["t-slow"])  # changed, but inside the cadence
        es = oa.entries("t-slow", now - 100, now)
        self.assertEqual(len(es), 1)
        self.assertEqual(es[0]["name"], "slow__b.json")

    def test_half_written_json_waits(self):
        p = os.path.join(self.src, "c.json")
        write(p, '{"v": ', 1796000000.0)
        oa.collect(["t-fast"])
        self.assertEqual(oa.entries("t-fast", 1795999000.0, 1796001000.0), [])
        write(p, {"v": 3}, 1796000100.0)
        oa.collect(["t-fast"])
        self.assertEqual(len(oa.entries("t-fast", 1795999000.0, 1796001000.0)), 1)

    def nav_signs(self, extract):
        for name, sig in (("s-a", 1), ("s-b", 9)):
            oa.SOURCES[name] = (self.src, ["*.bin"], 0, "test")
            oa.NAV_SIGNS[name] = sig
        real = oa.nav_signs.extract
        self.addCleanup(setattr, oa.nav_signs, "extract", real)
        oa.nav_signs.extract = extract
        return time.time()

    def test_nav_signs(self):
        """One still capture per run, oldest first, every signal in one pass; read again only
        for a signal not saved yet or after the capture changed; after the other sources.
        """
        read = []

        def extract(p, sigs):
            read.append((os.path.basename(p), sorted(sigs)))
            with open(p) as fh:
                text = fh.read()
            for sig in sorted(sigs):
                yield sig, ("%s %d" % (text, sig)).encode()

        now = self.nav_signs(extract)
        for name, age in (("h1.bin", 7200), ("h2.bin", 3600), ("h3.bin", 5)):
            write(os.path.join(self.src, name), name, now - age)
        # h1 has signal 9 already, from when it was the only one kept
        oa.save_state("s-b", {"h1.jsonl": {"mtime": round(now - 7200, 3)}})
        write(os.path.join(self.src, "a.json"), {"v": 1}, now - 10)
        for _ in range(4):
            oa.collect(["s-a", "s-b", "t-fast"])
        self.assertEqual(read, [("h1.bin", [1]), ("h2.bin", [1, 9])])
        names = [
            [e["name"] for e in oa.entries(s, now - 9000, now)] for s in ("s-a", "s-b")
        ]
        self.assertEqual(names, [["h1.jsonl", "h2.jsonl"], ["h2.jsonl"]])
        self.assertEqual(oa.read(oa.at("s-b", now)[0]), b"h2.bin 9")
        self.assertEqual(len(oa.entries("t-fast", now - 100, now)), 1)
        write(os.path.join(self.src, "h2.bin"), "more", now - 1800)
        oa.collect(["s-a", "s-b"])
        self.assertEqual(oa.read(oa.at("s-a", now)[0]), b"more 1")

    def test_nav_signs_error_of_any_kind(self):
        """The next capture and the other sources are still saved, what the bad one gave before
        it failed is kept, and the log names it."""

        def extract(p, sigs):
            for sig in sorted(sigs):
                if p.endswith("h1.bin") and sig == 9:
                    struct.unpack_from("<I", b"")
                yield sig, b"ok"

        now = self.nav_signs(extract)
        for name, age in (("h1.bin", 7200), ("h2.bin", 3600)):
            write(os.path.join(self.src, name), name, now - age)
        write(os.path.join(self.src, "a.json"), {"v": 1}, now - 10)
        oa.collect(["s-a", "s-b", "t-fast"])
        names = [
            [e["name"] for e in oa.entries(s, now - 9000, now)] for s in ("s-a", "s-b")
        ]
        self.assertEqual(names, [["h1.jsonl", "h2.jsonl"], ["h2.jsonl"]])
        self.assertEqual(len(oa.entries("t-fast", now - 100, now)), 1)
        with open(oa.LOG) as fh:
            self.assertIn("h1.bin: error: ", fh.read())

    def test_a_source_for_every_signal_the_relay_sends_on(self):
        import nav_symbol_relay as nsr

        self.assertEqual(sorted(ALL_NAV_SIGNS.values()), sorted(nsr.SIG_DESC))
        self.assertEqual(ALL_NAV_SIGNS["nav-signs-gw"], 9)
        self.assertIsNone(oa.NAV_SIGNS_ERROR)

    def test_gz_stored_as_is(self):
        oa.SOURCES["t-gz"] = (self.src, ["*.rnx.gz"], 0, "test")
        p = os.path.join(self.src, "BRDC_X.rnx.gz")
        with open(p, "wb") as fh:
            fh.write(b"\x1f\x8bnot really gzip")
        os.utime(p, (1796000000.0, 1796000000.0))
        oa.collect(["t-gz"])
        path, e = oa.at("t-gz", 1796000001.0)
        self.assertTrue(path.endswith("BRDC_X__20261130T005320Z.rnx.gz"), path)
        self.assertEqual(oa.read(path), b"\x1f\x8bnot really gzip")


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
