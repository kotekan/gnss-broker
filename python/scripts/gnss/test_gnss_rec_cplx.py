#!/usr/bin/env python3
"""Tests for gnss_rec_cplx.py on a file of the made-up sky (gnss_rec_sky.py): a known response comes back, a satellite that
sends nothing gives none, and pieces add.

    python3 -m unittest test_gnss_rec_cplx        (about 20 s)
"""
import argparse
import contextlib
import io
import os
import sys
import unittest

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import gnss_rec_cplx as rc
import gnss_rec_read as rr
import gnss_rec_sky as rs
from test_gnss_rec_read import Base, pack_file

unit = lambda x: x / np.maximum(np.abs(x), 1e-30)  # noqa: E731
SECONDS = 8.0


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


class Cplx(Base):
    @classmethod
    def setUpClass(cls):
        cls.sky = rs.example(SECONDS)

    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.dir, "a.grd")
        pack_file(self.path, self.sums(self.sky))
        f = rr.read([self.path])[0]
        t = np.concatenate(
            [
                float(f.sources[src]["utc0"])
                + rows["start"] / float(f.sources[src]["sample_rate"])
                for src, _, rows in f.blocks
            ]
        )
        self.t0, self.t1 = float(t.min()) - 1.0, float(t.max()) + 2.0
        self.piece = os.path.join(self.dir, "piece.h5")
        quiet(rc.piece, [self.path], self.t0, self.t1, self.piece)

    def sat(self, h, sig, catnum):
        """Sums over the entries of one satellite: (dsum [chan, 128], qsum [chan], esum [chan], dw [128], dabs [128], rows)."""
        m = h[sig]["map"]
        k = np.flatnonzero(m["catnum"][:] == catnum)
        return (
            m["dsum"][:][k].sum(0),
            m["qsum"][:][k].sum(0),
            m["esum"][:][k].sum(0),
            m["dw"][:][k].sum(0),
            m["dabs"][:][k].sum(0),
            int(m["nrow"][:][k].sum()),
        )

    def rows_of(self, sig, t0=None, t1=None):
        """The file's complex rows the piece should hold: (d, q, energy, catnum) of every block, by plain reading."""
        out = []
        for f in rr.read([self.path]):
            for src, parts, rows in f.blocks:
                s = f.sources[src]
                if s["chain"] != sig.encode() or not parts & rr.COMPLEX:
                    continue
                t = float(s["utc0"]) + rows["start"] / float(s["sample_rate"])
                el = np.degrees(np.arcsin(np.clip(rows["u"][:, 2], -1, 1)))
                k = (
                    (t >= (self.t0 if t0 is None else t0))
                    & (t < (self.t1 if t1 is None else t1))
                    & (rows["flags"] == 0)
                    & (rows["catnum"] > 0)
                    & (el > rc.EL_MIN)
                )
                out.append(
                    (tuple(int(x) for x in s["freq_id"][: int(s["n_chan"])]), rows[k])
                )
        return out

    def test_a_known_response_comes_back(self):
        """The strong satellite's sums, through one_reference(), are every input's gain against the array sum."""
        sky = self.sky
        with h5py.File(self.piece, "r") as h:
            d, q, e, dw, dabs, n = self.sat(h, "gw_1202", 60001)
            g = h["gw_1202"]["ref"][list(h["gw_1202"]["ref"])[0]]["g"][:]
        self.assertGreater(n, 8)
        want = sky.gain["gw_1202"] / sky.b(
            "gw_1202"
        )  # the response of an input against the array sum
        d1, big = rr.one_reference(d, q, g)
        ok = e > 0.01 * e.max()
        got = (
            (d1[ok] * e[ok][:, None]).sum(0) / (big[ok, 0] * e[ok]).sum()
            if big.ndim == 2
            else (d1[ok] * e[ok][:, None]).sum(0) / (big[ok] * e[ok]).sum()
        )
        live = np.isfinite(got) & (np.abs(sky.gain["gw_1202"]) > 0)
        self.assertGreater(live.sum(), 120)
        z = unit(got[live]) * np.conj(unit(want[live]))
        self.assertGreater(np.abs(z.mean()), 0.98)  # the pattern over the inputs
        self.assertLess(
            np.abs(np.angle(z.mean())), 0.05
        )  # and no phase of its own: D has none to give
        np.testing.assert_allclose(np.abs(got[live]), np.abs(want[live]), rtol=0.25)
        # the rows of one satellite add coherently, input by input
        y = np.arange(64, 128)
        self.assertGreater(np.median(np.abs(dw[y]) / dabs[y]), 0.9)

    def test_a_satellite_that_sends_nothing_gives_none(self):
        """The null that can fail: the code-mate that nobody sees has rows, a direction and entries, and no response."""
        sky = self.sky
        with h5py.File(self.piece, "r") as h:
            if 60004 not in set(h["cs_1176"]["map"]["catnum"][:].tolist()):
                self.skipTest("the unseen satellite has no complex rows in this sky")
            d, q, e, dw, dabs, n = self.sat(h, "cs_1176", 60004)
            ds, qs, es, dws, dabss, ns = self.sat(h, "cs_1176", 60003)
        want = sky.gain["cs_1176"] * np.conj(sky.b("cs_1176"))
        y = np.arange(64, 128)
        seen = np.abs((unit(dws[y]) * np.conj(unit(want[y]))).mean())
        dark = np.abs((unit(dw[y]) * np.conj(unit(want[y]))).mean())
        self.assertGreater(seen, 0.9)
        self.assertLess(dark, 0.5)
        self.assertLess(
            np.median(np.abs(dw[y]) / dabs[y]), np.median(np.abs(dws[y]) / dabss[y])
        )

    def test_the_piece_is_the_plain_sum_of_the_rows(self):
        for sig in ("gw_1202", "cs_1176"):
            with h5py.File(self.piece, "r") as h:
                m = h[sig]["map"]
                fid = m["freq_id"][:].tolist()
                d, q, e, n = (
                    m["dsum"][:].sum(0),
                    m["qsum"][:].sum(0),
                    m["esum"][:].sum(0),
                    int(m["nrow"][:].sum()),
                )
                keys = np.stack([m[x][:] for x in rc.KEYS], 1)
            td, tq, te, tn = (
                np.zeros_like(d, dtype=complex),
                np.zeros_like(q),
                np.zeros_like(e),
                0,
            )
            for fids, rows in self.rows_of(sig):
                c = [fid.index(x) for x in fids]
                td[c] += rows["d"].sum(0)
                tq[c] += rows["q"].sum(0)
                te[c] += rows["energy"].sum(0)
                tn += len(rows)
            self.assertEqual(n, tn)
            np.testing.assert_allclose(d, td, rtol=0, atol=2e-5 * np.abs(td).max())
            np.testing.assert_allclose(q, tq, rtol=1e-9, atol=1e-9 * np.abs(tq).max())
            np.testing.assert_allclose(e, te, rtol=1e-9)
            self.assertEqual(len(np.unique(keys, axis=0)), len(keys))
            self.assertTrue(
                (np.lexsort(keys.T[::-1]) == np.arange(len(keys))).all()
            )  # sorted, as --add needs

    def test_two_pieces_add_to_the_whole(self):
        mid = 0.5 * (self.t0 + self.t1)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rc.piece, [self.path], self.t0, mid, pa, label="a")
        quiet(rc.piece, [self.path], mid, self.t1, pb, label="b")
        quiet(rc.add, argparse.Namespace(files=[pa, pb], out=day))
        with h5py.File(day, "r") as s, h5py.File(self.piece, "r") as w:
            self.assertEqual(list(s.attrs["pieces"]), ["a", "b"])
            for sig in w:
                a, b = s[sig]["map"], w[sig]["map"]
                for x in rc.KEYS + ("nrow", "nrec", "prn", "freq_id"):
                    np.testing.assert_array_equal(a[x][:], b[x][:], err_msg=x)
                for x in (
                    "dsum",
                    "qsum",
                    "esum",
                    "dw",
                    "dabs",
                    "tsum",
                    "usum",
                    "bore_deg",
                ):
                    np.testing.assert_allclose(
                        a[x][:],
                        b[x][:],
                        rtol=2e-5,
                        atol=2e-5 * np.abs(b[x][:]).max(),
                        err_msg=x,
                    )
                self.assertEqual(sorted(a.parent["ref"]), sorted(b.parent["ref"]))

    def test_pieces_of_another_pointing_do_not_add(self):
        mid = 0.5 * (self.t0 + self.t1)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rc.piece, [self.path], self.t0, mid, pa, label="a")
        quiet(rc.piece, [self.path], mid, self.t1, pb, label="b")
        with h5py.File(pa, "r") as h:
            want = rc.pointing_at(self.t0)
            self.assertIsNotNone(want)
            self.assertEqual(
                (float(h.attrs["pointing_az"]), float(h.attrs["pointing_el"])), want
            )
            self.assertEqual(float(h["gw_1202"]["map"].attrs["pointing_el"]), want[1])
        with h5py.File(pb, "a") as h:
            h.attrs["pointing_el"] = float(h.attrs["pointing_el"]) + 5.0
        with self.assertRaises(SystemExit) as e:
            quiet(rc.add, argparse.Namespace(files=[pa, pb], out=day))
        self.assertIn("pointing", str(e.exception))
        self.assertFalse(os.path.exists(day))  # nothing is left behind

    def test_a_version_1_piece_adds(self):
        """Version 1 wrote kind 1 for the pilots (cs_1176); with a version-2 piece it adds to the whole, all of kind 0."""
        mid = 0.5 * (self.t0 + self.t1)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rc.piece, [self.path], self.t0, mid, pa, label="a")
        quiet(rc.piece, [self.path], mid, self.t1, pb, label="b")
        with h5py.File(pa, "a") as h:  # as version 1 wrote it
            h.attrs["version"] = 1
            self.assertGreater(len(h["cs_1176"]["map"]["kind"]), 0)
            h["cs_1176"]["map"]["kind"][:] = 1
        quiet(rc.add, argparse.Namespace(files=[pa, pb], out=day))
        with h5py.File(day, "r") as s, h5py.File(self.piece, "r") as w:
            self.assertEqual(int(s.attrs["version"]), 2)
            for sig in w:
                a, b = s[sig]["map"], w[sig]["map"]
                self.assertEqual(set(a["kind"][:].tolist()), {0})
                for x in rc.KEYS + ("nrow", "nrec", "prn", "freq_id"):
                    np.testing.assert_array_equal(a[x][:], b[x][:], err_msg=x)
                for x in ("dsum", "qsum", "esum", "dw", "dabs", "tsum", "usum"):
                    np.testing.assert_allclose(
                        a[x][:],
                        b[x][:],
                        rtol=2e-5,
                        atol=2e-5 * np.abs(b[x][:]).max(),
                        err_msg=x,
                    )
        # a version-1 file with two kinds in one signal cannot be mapped: refused, nothing written
        with h5py.File(pa, "a") as h:
            k = h["cs_1176"]["map"]["kind"][:]
            k[: len(k) // 2] = 0
            h["cs_1176"]["map"]["kind"][:] = k
        os.remove(day)
        with self.assertRaises(SystemExit) as e:
            quiet(rc.add, argparse.Namespace(files=[pa, pb], out=day))
        self.assertIn("two kinds", str(e.exception))
        self.assertFalse(os.path.exists(day))

    def test_another_nside_or_version_is_refused(self):
        mid = 0.5 * (self.t0 + self.t1)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rc.piece, [self.path], self.t0, mid, pa, label="a")
        for name, value in (("nside", 128), ("version", 3)):
            quiet(rc.piece, [self.path], mid, self.t1, pb, label="b")
            with h5py.File(pb, "a") as h:
                h.attrs[name] = value
            with self.assertRaises(SystemExit):
                quiet(rc.add, argparse.Namespace(files=[pa, pb], out=day))
            self.assertFalse(os.path.exists(day))

    def test_rows_with_a_flag_and_dark_probes_stay_out(self):
        with h5py.File(self.piece, "r") as h:
            cats = set(h["gw_1202"]["map"]["catnum"][:].tolist())
            self.assertTrue(
                cats <= {60001, 60002, 60005}
            )  # 5000 has no catalogue number and no direction
            self.assertEqual(set(h["gw_1202"]["map"]["kind"][:].tolist()), {0})
            self.assertEqual(
                set(h["cs_1176"]["map"]["kind"][:].tolist()), {0}
            )  # pilots too: kind 1 is flag 8, never here
            m = h["gw_1202"]["map"]
            el = np.degrees(
                np.arcsin(m["usum"][:, 2] / np.linalg.norm(m["usum"][:], axis=1))
            )
            self.assertTrue((el > rc.EL_MIN).all())
            self.assertEqual(int(m.attrs["nside"]), 256)


if __name__ == "__main__":
    unittest.main()
