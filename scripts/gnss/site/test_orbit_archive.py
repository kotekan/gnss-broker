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


def write(path, obj, mtime):
    with open(path, "w") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))
    os.utime(path, (mtime, mtime))


class OrbitArchive(unittest.TestCase):
    def setUp(self):
        self.src = tempfile.mkdtemp(dir=TMP)
        shutil.rmtree(oa.ROOT, ignore_errors=True)
        oa.SOURCES.clear()
        oa.EXTRACTS.clear()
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

    def test_extract_source(self):
        """One still file per run, oldest first; read once; again only after it changed."""
        read = []

        def fn(p):
            read.append(os.path.basename(p))
            if "bad" in p:
                raise ValueError("bad capture")
            with open(p) as fh:
                return fh.read().upper().encode()

        oa.SOURCES["t-ext"] = (self.src, ["*.bin"], 0, "test")
        oa.EXTRACTS["t-ext"] = (fn, ".jsonl")
        now = time.time()
        for name, age in (("h1.bin", 7200), ("h2.bin", 3600), ("h3.bin", 5)):
            write(os.path.join(self.src, name), name, now - age)
        for _ in range(4):
            oa.collect(["t-ext"])
        self.assertEqual(read, ["h1.bin", "h2.bin"])
        es = oa.entries("t-ext", now - 9000, now)
        self.assertEqual([e["name"] for e in es], ["h1.jsonl", "h2.jsonl"])
        path, _ = oa.at("t-ext", now - 3000)
        self.assertTrue(path.endswith(".jsonl.zst"), path)
        self.assertEqual(oa.read(path), b"H2.BIN")
        write(os.path.join(self.src, "h2.bin"), "more", now - 1800)
        oa.collect(["t-ext"])
        self.assertEqual(oa.read(oa.at("t-ext", now)[0]), b"MORE")
        # a file that cannot be read stops neither the next file nor the other sources
        write(os.path.join(self.src, "bad.bin"), "x", now - 7200)
        write(os.path.join(self.src, "h3.bin"), "h3.bin", now - 700)
        write(os.path.join(self.src, "a.json"), {"v": 1}, now - 10)
        oa.collect(["t-ext", "t-fast"])
        self.assertEqual(oa.read(oa.at("t-ext", now)[0]), b"H3.BIN")
        self.assertEqual(len(oa.entries("t-fast", now - 100, now)), 1)

    def test_extract_error_of_any_kind(self):
        """The next file and the source after it are still saved, and the log names the file."""

        def fn(p):
            if p.endswith("h1.bin"):
                struct.unpack_from("<I", b"")
            return b"ok"

        oa.SOURCES["a-ext"] = (self.src, ["*.bin"], 0, "test")
        oa.EXTRACTS["a-ext"] = (fn, ".jsonl")
        now = time.time()
        for name, age in (("h1.bin", 7200), ("h2.bin", 3600)):
            write(os.path.join(self.src, name), name, now - age)
        write(os.path.join(self.src, "a.json"), {"v": 1}, now - 10)
        oa.collect(["a-ext", "t-fast"])
        self.assertEqual(
            [e["name"] for e in oa.entries("a-ext", now - 9000, now)], ["h2.jsonl"]
        )
        self.assertEqual(len(oa.entries("t-fast", now - 100, now)), 1)
        with open(oa.LOG) as fh:
            self.assertIn("a-ext: h1.bin: error: ", fh.read())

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
