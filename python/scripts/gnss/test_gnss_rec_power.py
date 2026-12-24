#!/usr/bin/env python3
"""Tests for gnss_rec_power.py on a made-up sky (gnss_rec_sky.py): a known signal over noise comes back, a satellite that
sends nothing gives none, rows without their symbols removed stay apart, pieces add, and --add refuses a mix.

    python3 -m unittest test_gnss_rec_power        (about 20 s)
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
import gnss_rec_power as rp
import gnss_rec_read as rr
import gnss_rec_sky as rs
from test_gnss_rec_read import Base, pack_file

SECONDS, SNR, TINY = 10.0, 30.0, 1e-3
SIG, DARK, UNWIPED, PILOT, PROBES = 60001, 60002, 60005, 60003, (1, 2, 3)


def sky():
    """One chain. A strong satellite; one with a direction that sends (almost) nothing; one whose symbols are never
    removed; three dark probes. All have the same noise: a Sat's noise is amp / snr, so the silent ones have a tiny
    amplitude and the same ratio."""
    chains = {
        "gw_1202": ([6153, 6169, 6185], 0, dict(model_key="1202", needs_signs=True)),
        "cs_1176": (
            [6021, 6037],
            2,
            dict(model_key="cs1176"),
        ),  # needs no symbols removed
    }
    yes = lambda k: True  # noqa: E731
    sats = [
        rs.Sat("gw_1202", 779, SIG, snr=SNR, wiped=yes, track=rs.overhead(3)),
        rs.Sat(
            "gw_1202",
            1403,
            DARK,
            snr=SNR * TINY,
            amp=TINY,
            wiped=yes,
            track=rs.overhead(8, 0.011, 2.0, 60.0),
        ),
        rs.Sat(
            "gw_1202",
            311,
            UNWIPED,
            snr=SNR,
            symbols="short",
            track=rs.overhead(5, 0.012, 1.0, 40.0),
        ),
        rs.Sat("cs_1176", 4, PILOT, snr=SNR, track=rs.overhead(-20, 0.012, 4.0, 70.0)),
    ] + [rs.Sat("gw_1202", p, snr=SNR * TINY, amp=TINY, wiped=yes) for p in PROBES]
    n = int(np.ceil(SECONDS * rs.FS / rs.FRAME))
    return rs.Sky(chains, sats, [("cx19", 0), ("cx19", 1)], n, seed=3)


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


class Power(Base):
    @classmethod
    def setUpClass(cls):
        cls.sky = sky()
        cls.keep = (rp.BIN_S, rp.PROBE_MIN)
        rp.BIN_S, rp.PROBE_MIN = (
            4.0,
            3,
        )  # a made-up sky lasts seconds: short bins, few probe rows

    @classmethod
    def tearDownClass(cls):
        rp.BIN_S, rp.PROBE_MIN = cls.keep

    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.dir, "a.grd")
        pack_file(self.path, self.sums(self.sky))
        t = np.concatenate([self.utc(s, rows) for s, _, rows in self.blocks()])
        self.t0 = rp.BIN_S * np.floor(t.min() / rp.BIN_S)
        self.t1 = rp.BIN_S * (np.floor(t.max() / rp.BIN_S) + 1)
        self.piece = os.path.join(self.dir, "piece.h5")
        quiet(rp.piece, [self.path], self.t0, self.t1, self.piece, label="whole")

    def blocks(self):
        return [
            (f.sources[src], parts, rows)
            for f in rr.read([self.path])
            for src, parts, rows in f.blocks
        ]

    @staticmethod
    def utc(s, rows):
        return float(s["utc0"]) + rows["start"] / float(s["sample_rate"])

    def per_record(self, catnum=None, prn=None):
        """(energy per record [row, chan], power per record [row, chan, 128]) of some rows of half 0, by plain reading."""
        e, p = [], []
        for s, _, rows in self.blocks():
            if int(s["half"]) != 0 or s["chain"] != b"gw_1202":
                continue
            k = (
                (rows["catnum"] == catnum)
                if catnum is not None
                else np.isin(rows["prn"], prn) & (rows["catnum"] == 0)
            )
            k &= (rows["n"] > 0).all(1)
            e.append(rows["energy"][k] / rows["n"][k])
            p.append(rows["power"][k] / rows["n"][k][:, :, None])
        return np.concatenate(e), np.concatenate(p)

    def mean_s(self, h, catnum, kind=0):
        """xsum / wsum over the entries of a satellite: [chan, 128]."""
        m = h["gw_1202"]["map"]
        k = np.flatnonzero((m["catnum"][:] == catnum) & (m["kind"][:] == kind))
        self.assertGreater(len(k), 0)
        with np.errstate(all="ignore"):
            return m["xsum"][:][k].sum(0) / m["wsum"][:][k].sum(0), int(
                m["nrow"][:][k].sum()
            )

    def test_a_known_signal_over_noise_comes_back(self):
        """s of the strong satellite is what the sky says: |gain|^2 over the noise, times the row's energy over the
        probes' (the pedestal is the probes' median of power x energy)."""
        sky = self.sky
        sigma2 = (abs(sky.b("gw_1202")) / (SNR * np.sqrt(len(sky.in_sum())))) ** 2
        es, _ = self.per_record(catnum=SIG)
        ep, pp = self.per_record(prn=PROBES)
        # the sky's noise is what the probes show, and it does not depend on the energy here
        self.assertAlmostEqual(np.median(pp) / sigma2, 1.0, delta=0.05)
        want = (np.abs(sky.gain["gw_1202"]) ** 2 / sigma2 + 1.0)[None, :] * (
            es.mean(0) / np.median(ep, 0)
        )[:, None] - 1.0
        with h5py.File(self.piece, "r") as h:
            got, n = self.mean_s(h, SIG)
            got = got[
                h["gw_1202"]["map"]["half"][:] == 0
            ]  # the channels of the half the plain reading took
            self.assertEqual(float(h.attrs["pointing_el"]), rp.pointing_at(self.t0)[1])
            self.assertEqual(h["gw_1202"]["map"].attrs["ordering"], "NESTED")
        self.assertGreater(n, 10)
        live = np.abs(sky.gain["gw_1202"]) > 0
        self.assertGreater(np.median(want[:, live]), 5.0)
        r = got[:, live] / want[:, live]
        self.assertAlmostEqual(float(np.median(r)), 1.0, delta=0.08)
        self.assertGreater(
            np.corrcoef(got[:, live].ravel(), want[:, live].ravel())[0, 1], 0.95
        )  # the pattern over the inputs

    def test_a_satellite_that_sends_nothing_gives_none(self):
        """The null that can fail: it has rows, a direction and entries, and no signal."""
        with h5py.File(self.piece, "r") as h:
            dark, n = self.mean_s(h, DARK)
            seen, _ = self.mean_s(h, SIG)
        self.assertGreater(n, 10)
        self.assertLess(abs(float(np.nanmedian(dark))), 0.2)
        self.assertGreater(
            float(np.nanmedian(seen)), 20 * abs(float(np.nanmedian(dark)))
        )

    def test_rows_with_their_symbols_left_in_stay_apart(self):
        """The satellite whose symbols are not removed is of the other kind only, and reads lower than its like."""
        with h5py.File(self.piece, "r") as h:
            m = h["gw_1202"]["map"]
            cat, kind = m["catnum"][:], m["kind"][:]
            self.assertEqual(set(kind[cat == UNWIPED].tolist()), {1})
            self.assertEqual(set(kind[cat == SIG].tolist()), {0})
            self.assertTrue(
                set(cat.tolist()) <= {SIG, DARK, UNWIPED}
            )  # the probes have no direction: no entries
            low, _ = self.mean_s(h, UNWIPED, 1)
            full, _ = self.mean_s(h, SIG)
            el = np.degrees(
                np.arcsin(m["usum"][:, 2] / np.linalg.norm(m["usum"][:], axis=1))
            )
            self.assertTrue((el > rp.EL_MIN).all())
            p = h["gw_1202"]["pedestal"]
            self.assertTrue((p["n_probe"][:] >= rp.PROBE_MIN).all())
            np.testing.assert_array_equal(p["used"][:], p["probe"][:])
        self.assertLess(float(np.nanmedian(low)), 0.7 * float(np.nanmedian(full)))

    def test_the_series_is_the_plain_sum_over_channels_and_halves(self):
        with h5py.File(self.piece, "r") as h:
            g = h["gw_1202"]
            ped, t0s = g["pedestal/used"][:], g["pedestal/t0"][:]
            pf = list(
                zip(
                    g["pedestal/freq_id"][:].tolist(),
                    g["pedestal/node"][:].tolist(),
                    g["pedestal/half"][:].tolist(),
                )
            )
            S = g["series"]
            j = np.flatnonzero(S["catnum"][:] == SIG)[3]
            t, got, nch, nrs = (
                float(S["t"][j]),
                S["ssum"][j],
                S["nchan"][j],
                int(S["nrec_sum"][j]),
            )
        want, cnt, rec = np.zeros(128), np.zeros(128), 0
        for s, _, rows in self.blocks():
            k = np.flatnonzero(
                (rows["catnum"] == SIG) & (np.abs(self.utc(s, rows) - t) < 0.2)
            )
            for r in rows[k]:
                c = [
                    pf.index((int(x), bytes(s["node"]), int(s["half"])))
                    for x in s["freq_id"][: int(s["n_chan"])]
                ]
                b = int(np.searchsorted(t0s, t, "right")) - 1
                n = r["n"].astype(float)
                P = r["power"] / n[:, None] * (r["energy"] / n)[:, None]
                want += (P / ped[b, c] - 1.0).sum(0)
                cnt += len(c)
                rec += int(r["n"].max())
        self.assertGreater(rec, 0)
        np.testing.assert_allclose(got, want, rtol=2e-4, atol=1e-3)
        np.testing.assert_array_equal(nch, cnt)
        self.assertEqual(nrs, rec)

    def test_a_signal_that_needs_no_symbols_removed_is_absolute(self):
        """cs_1176: its records count as not wiped (n_unwiped > 0) and have no flag, so its entries are kind 0."""
        cs = [rows for s, _, rows in self.blocks() if s["chain"] == b"cs_1176"]
        self.assertTrue((np.concatenate([r["n_unwiped"] for r in cs]) > 0).all())
        self.assertFalse((np.concatenate([r["flags"] for r in cs]) & rr.NO_SIGNS).any())
        with h5py.File(self.piece, "r") as h:
            m = h["cs_1176"]["map"]
            self.assertGreater(len(m["kind"]), 0)
            self.assertEqual(set(m["kind"][:].tolist()), {0})
            self.assertEqual(set(m["catnum"][:].tolist()), {PILOT})
            self.assertEqual(set(h["cs_1176"]["series"]["kind"][:].tolist()), {0})

    def test_a_row_with_a_doubtful_time_reaches_nothing(self):
        """The node goes on with an old start time after an F-engine start: those rows carry flag 1 and a wrong
        time. A piece wide enough to hold that time must not have them, in any group."""
        T = 1798000000.0
        old = T - 96 * rs.REC * 1000 / rs.FS
        epochs = [
            (0, T, old, 96 * rs.REC * 1000),
            (30, T, old, 96 * rs.REC * 3),
            (54, T + 9, None, 96 * rs.REC * 4),
        ]
        chains = {
            "gw_1202": ([6153, 6169, 6185], 0, dict(model_key="1202", needs_signs=True))
        }
        sat = rs.Sat(
            "gw_1202", 779, SIG, snr=SNR, wiped=lambda k: True, track=rs.overhead(3)
        )
        sky_ = rs.Sky(chains, [sat], n_frame=96, epochs=epochs)
        d = os.path.join(self.dir, "doubt")
        os.mkdir(d)
        path, out = os.path.join(d, "a.grd"), os.path.join(d, "p.h5")
        pack_file(path, self.sums(sky_, cfg=sky_.write(d)))
        got = [
            (self.utc(f.sources[src], r), r["flags"])
            for f in rr.read([path])
            for src, _, r in f.blocks
        ]
        times, flags = np.concatenate([g[0] for g in got]), np.concatenate(
            [g[1] for g in got]
        )
        bad = flags & rr.DOUBTFUL != 0
        self.assertGreater(bad.sum(), 0)
        self.assertGreater((~bad).sum(), 0)
        t0 = rp.BIN_S * np.floor((times.min() - 10) / rp.BIN_S)
        t1 = rp.BIN_S * np.ceil((times.max() + 10) / rp.BIN_S)
        self.assertTrue(
            ((times[bad] >= t0) & (times[bad] < t1)).all()
        )  # the piece's span holds their times
        quiet(rp.piece, [path], t0, t1, out)
        with h5py.File(out, "r") as h:
            g = h["gw_1202"]
            self.assertEqual(int(g.attrs["rows"]), int((~bad).sum()))
            self.assertEqual(
                int(g["pedestal/n_all"][:].sum()), int((~bad).sum()) * 3
            )  # rows x channels
            self.assertEqual(int(g["map/nrow"][:].sum()), int((~bad).sum()))

    def halves(self):
        mid = self.t0 + rp.BIN_S * round((self.t1 - self.t0) / rp.BIN_S / 2)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rp.piece, [self.path], self.t0, mid, pa, label="a")
        quiet(rp.piece, [self.path], mid, self.t1, pb, label="b")
        return pa, pb, day

    def test_two_pieces_add_to_the_whole(self):
        pa, pb, day = self.halves()
        quiet(rp.add, argparse.Namespace(files=[pa, pb], out=day))
        with h5py.File(day, "r") as s, h5py.File(self.piece, "r") as w:
            self.assertEqual(list(s.attrs["pieces"]), ["a", "b"])
            a, b = s["gw_1202"], w["gw_1202"]
            for x in (
                "catnum",
                "pix",
                "kind",
                "nrow",
                "nrec",
                "prn",
                "freq_id",
                "half",
            ):
                np.testing.assert_array_equal(a["map"][x][:], b["map"][x][:], err_msg=x)
            for x in ("wsum", "xsum", "esum", "tsum", "usum"):
                np.testing.assert_allclose(
                    a["map"][x][:],
                    b["map"][x][:],
                    rtol=2e-5,
                    atol=2e-5 * np.abs(b["map"][x][:]).max(),
                    err_msg=x,
                )
            for x in ("all", "probe", "used", "n_all", "n_probe", "t0"):
                np.testing.assert_allclose(
                    a["pedestal"][x][:], b["pedestal"][x][:], rtol=1e-6, err_msg=x
                )
            ka = np.lexsort(
                (a["series/kind"][:], a["series/catnum"][:], a["series/t"][:])
            )
            kb = np.lexsort(
                (b["series/kind"][:], b["series/catnum"][:], b["series/t"][:])
            )
            for x in ("t", "catnum", "ssum", "nchan", "nrec_sum"):
                np.testing.assert_allclose(
                    a["series"][x][:][ka],
                    b["series"][x][:][kb],
                    rtol=2e-5,
                    atol=1e-4,
                    err_msg=x,
                )

    def test_pieces_of_another_pointing_nside_or_version_do_not_add(self):
        for name, value in (("pointing_el", 5.0), ("nside", 128), ("version", 1)):
            pa, pb, day = self.halves()
            with h5py.File(pb, "a") as h:
                h.attrs[name] = (
                    h.attrs[name] + value if name == "pointing_el" else value
                )
            with self.assertRaises(SystemExit) as e:
                quiet(rp.add, argparse.Namespace(files=[pa, pb], out=day))
            self.assertIn("pointing", str(e.exception))
            self.assertFalse(os.path.exists(day))


class Median(unittest.TestCase):
    def test_the_fast_median_is_numpys_value_for_value(self):
        rng = np.random.default_rng(5)
        for rows in (1, 2, 7, 600, 601, 1500):
            a = rng.normal(1.0, 0.3, (rows, 5, 128)).astype(np.float32)
            a[rng.random(rows) < 0.3, 1] = np.nan  # whole cells, as P has them
            a[:, 2] = np.nan  # a channel with nothing
            holes = rng.random((rows, 128)) < 0.1  # not whole cells: the slow way
            a[:, 3][holes] = np.nan
            a[0, 4, 3] = np.inf
            with np.errstate(all="ignore"), self.assertWarns(RuntimeWarning):
                want = np.nanmedian(a, 0)
            got = rp.nanmedian0(a)
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(np.array_equal(got, want, equal_nan=True), rows)
        none = rp.nanmedian0(np.zeros((0, 2, 128), np.float32))
        self.assertTrue(np.isnan(none).all())


if __name__ == "__main__":
    unittest.main()
