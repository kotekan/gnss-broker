#!/usr/bin/env python3
"""Tests for gnss_rec_phase.py on a made-up sky (gnss_rec_sky.py) whose channels lie on a line: the phase at the carrier,
the slope, the frequency and the time come back; noise alone gives no fit; windows join; pieces add.

    python3 -m unittest test_gnss_rec_phase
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
sys.path.insert(0, HERE)
os.environ["GNSS_IRIG"] = "off"  # the made-up sky has no time code; its own test is below
import gnss_rec_read as rr  # noqa: E402
import gnss_rec_sky as rs  # noqa: E402
import gnss_rec_phase as rp  # noqa: E402
from test_gnss_rec_read import Base, pack_file  # noqa: E402

SECONDS = 6.3
LINE = {60001: (0.31, 4.0e-8), 60002: (0.77, -1.2e-6), 60003: (0.12, 2.0e-7)}  # catnum: (phase at the carrier, slope s)
wrap = lambda x, m=1.0: (np.asarray(x, float) + m / 2) % m - m / 2  # noqa: E731


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def make_sky():
    """Two halves with the same 12 channels 195 kHz apart; a strong satellite, one whose code is 1.2 us off, and one
    whose data symbols are never removed (a random sign in every record)."""
    chains = {"gw_1202": (list(range(6148, 6160)), 0, dict(model_key="1202", needs_signs=True)),
              "cs_1176": ([6020, 6021, 6022, 6023], 0, dict(model_key="cs1176"))}
    yes = lambda k: True  # noqa: E731
    sats = [rs.Sat("gw_1202", 779, 60001, snr=3.0, symbols="short", wiped=yes, track=rs.overhead(3)),
            rs.Sat("gw_1202", 1403, 60002, snr=2.0, symbols="short", wiped=yes, carrier_error_hz=-1.6, steps=False, track=rs.overhead(8, 0.011, 2.0, 60.0)),
            rs.Sat("cs_1176", 4, 60003, snr=3.0, symbols="record", carrier_error_hz=0.2, steps=False, track=rs.overhead(-20, 0.012, 4.0, 70.0))]
    sky = rs.Sky(chains, sats, [("cx19", 0), ("cx19", 1)], int(np.ceil(SECONDS * rs.FS / rs.FRAME)), seed=3)
    for i, s in enumerate(sats):  # the channels on a line through the carrier (the sky's own are random)
        f = np.array(chains[s.chain][0]) * rs.FS / rs.FFT_LEN
        sky.chan_phase[id(s)] = (LINE[s.catnum][0] + LINE[s.catnum][1] * (f - sky.f0[i])) % 1.0
    return sky


class Phase(Base):
    @classmethod
    def setUpClass(cls):
        cls.sky = make_sky()

    def setUp(self):
        super().setUp()
        self.path = os.path.join(self.dir, "a.grd")
        pack_file(self.path, self.sums(self.sky))
        f = rr.read([self.path])[0]
        self.src = f.sources[0]
        t = np.concatenate([float(f.sources[src]["utc0"]) + rows["start"] / float(f.sources[src]["sample_rate"]) for src, _, rows in f.blocks])
        self.t0, self.t1 = float(t.min()) - 1.0, float(t.max()) + 2.0
        self.piece = os.path.join(self.dir, "piece.h5")
        quiet(rp.piece, [self.path], self.t0, self.t1, self.piece)

    def cols(self, path, sig, catnum):
        with h5py.File(path, "r") as h:
            s = h[sig]["series"]
            k = np.flatnonzero(s["catnum"][:] == catnum)
            return {x: s[x][:][k] for x in s if x != "freq_id"}, s["freq_id"][:]

    def truth(self, catnum, n_mid):
        """(the sky's number of the record n_mid is the middle of, the carrier phase there less b's, the frequency)"""
        sky = self.sky
        i = [s.catnum for s in sky.sats].index(catnum)
        s = sky.sats[i]
        km = sky.record_of(float(self.src["start_utc"]), float(self.src["utc0"]), int(n_mid) - rs.REC // 2)  # n_mid is a record's middle
        self.assertEqual(km % 96, 48)
        hz = sky.signal_hz(s, km)
        ph = sky.signal_phase(s, km, 0) - sky.chan_phase[id(s)][0] + LINE[catnum][0] + LINE[catnum][1] * (hz - sky.f0[i])
        return km, ph - np.angle(sky.b(s.chain)) / (2 * np.pi), hz

    def test_the_phase_at_the_carrier_comes_back(self):
        for sig, cat, tol_tau in (("gw_1202", 60001, 2e-8), ("gw_1202", 60002, 4e-8)):
            c, band = self.cols(self.piece, sig, cat)
            self.assertGreaterEqual(len(c["phi"]), 5)
            # 60002's replica takes a new carrier only once a second, so the rows' tones lag the carrier by up to
            # 0.6 s of its rate: the rate from the tones is then wrong and the wide search (bit 2) may be needed
            self.assertTrue(((c["mode"] & ~(2 if cat == 60002 else 0)) == 0).all(), c["mode"])
            self.assertTrue((c["kind"] == 0).all())
            self.assertTrue((c["nhalf"] == 2).all())
            for j in range(len(c["phi"])):
                km, ph, hz = self.truth(cat, c["n_mid"][j])
                self.assertLess(abs(wrap(c["phi"][j] - ph)), 6 * c["sig"][j] + 2e-3, (cat, j))
                self.assertLess(abs(c["tau"][j] - LINE[cat][1]), tol_tau, (cat, j))
                self.assertLess(abs(c["freq"][j] - hz), 0.05)
                self.assertLess(abs(c["rate"][j] + 60.0), 2.0)
                # the time: utc0 + n_mid / fs is the sky's time of that record
                self.assertLess(abs(c["t"][j] - (self.sky.t0 + (km + 0.5) * rs.REC / rs.FS)), 2e-6)
            # every channel by itself: phi + arg(zc) is that channel's phase
            s = self.sky.sats[[x.catnum for x in self.sky.sats].index(cat)]
            ids = list(self.sky.chains[sig][0])
            for j in (0, len(c["phi"]) - 1):
                km, ph, hz = self.truth(cat, c["n_mid"][j])
                for ch, fid in enumerate(ids):
                    b = list(band).index(fid)
                    want = self.sky.signal_phase(s, km, ch) - np.angle(self.sky.b(sig)) / (2 * np.pi)
                    got = c["phi"][j] + np.angle(c["zc"][j, b]) / (2 * np.pi)
                    self.assertLess(abs(wrap(got - want)), 0.02, (cat, j, ch))

    def test_a_code_that_is_far_off_costs_nothing(self):
        """1.2 us of slope: the channels cannot be added before it is known, and the window still fits plainly."""
        c, _ = self.cols(self.piece, "gw_1202", 60002)
        self.assertTrue((np.abs(c["tau"] + 1.2e-6) < 4e-8).all())
        self.assertTrue((c["coh"] > 0.9).all())
        self.assertTrue((c["rms"] < 0.08).all())

    def test_symbols_left_in_give_the_phase_modulo_half_a_cycle(self):
        c, _ = self.cols(self.piece, "cs_1176", 60003)
        self.assertGreaterEqual(len(c["phi"]), 5)
        self.assertTrue(((c["mode"] & 1) == 1).all(), c["mode"])  # from the squares
        self.assertTrue(((c["mode"] & 12) == 0).all(), c["mode"])
        step = rs.FS / rs.REC / 2  # the squares cannot tell f from f + 47.7 Hz; this replica's tone lags by up to 37 Hz
        for j in range(len(c["phi"])):
            km, ph, hz = self.truth(60003, c["n_mid"][j])
            self.assertLess(abs(wrap(c["phi"][j] - ph, 0.5)), 6 * c["sig"][j] + 4e-3, j)
            self.assertLess(abs(c["tau"][j] - 2.0e-7), 1.5e-7)  # 4 channels over 0.6 MHz hold the slope loosely
            self.assertLess(abs(wrap(c["freq"][j] - hz, step)), 0.05)
            self.assertLess(abs(c["rate"][j] + 60.0), 2.0)
        ph, arc, miss = rp.connect(c["n_mid"], float(c["fs"][0]), c["phi"], c["freq"], c["rate"], period=0.5)
        self.assertEqual(arc.max(), 0)  # and the windows join all the same: a step of 47.7 Hz is whole cycles from one to the next
        self.assertLess(np.nanmax(np.abs(miss)), 0.03)

    def test_windows_join(self):
        c, _ = self.cols(self.piece, "gw_1202", 60001)
        ph, arc, miss = rp.connect(c["n_mid"], float(c["fs"][0]), c["phi"], c["freq"], c["rate"], period=0.5)
        self.assertEqual(arc.max(), 0)
        self.assertLess(np.nanmax(np.abs(miss)), 0.03)
        # against the sky's own phase, which falls by 60 Hz/s: the same change from the first window to each other
        i = [s.catnum for s in self.sky.sats].index(60001)
        tm = [np.longdouble((self.truth(60001, n)[0] + 0.5) * rs.REC) / np.longdouble(rs.FS) for n in c["n_mid"]]
        true = np.array([float((np.longdouble(self.sky.f0[i]) * (t - tm[0]) - 30 * (t * t - tm[0] * tm[0]))) for t in tm])
        self.assertLess(np.abs((ph - ph[0]) - true).max(), 0.02)

    def test_noise_alone_gives_no_fit(self):
        """The null: 60 windows of noise are all marked (mode bit 4); with a signal in the same noise all fit."""
        rng = np.random.default_rng(5)
        J, K, C, L, fs = 4, 96, 6, rs.REC, rs.FS
        start = 96 * L * 1000
        freq = 1202.0e6 + 195312.5 * (np.arange(J * C).reshape(J, C) - 12)
        tone = dict(tone_sample=np.full(J, start + L // 2), tone_phase=rng.random(J), tone_freq=np.full(J, 1202.01e6))
        t = (np.arange(K) - 47.5) * L / fs
        flagged, fitted = 0, 0
        for trial in range(60):
            noise = rng.standard_normal((J, K, C, 2)) * 3000
            z = np.rint(noise).astype(np.int16)
            got = rp.solve(z, np.ones((J, C)), np.ones((J, C)), freq, tone["tone_sample"], tone["tone_phase"], tone["tone_freq"], start, L, fs, -60.0)
            flagged += got is None or bool(got["mode"] & 4)
            # the same noise with a signal three times as strong per record, 0.7 Hz off the tone and falling
            sig = 9000 * np.exp(2j * np.pi * (0.2 + 0.7 * t - 30 * t * t))[None, :, None] * np.exp(-2j * np.pi * tone["tone_phase"])[:, None, None]
            z = np.rint(noise + np.stack([np.broadcast_to(sig.real, (J, K, C)), np.broadcast_to(sig.imag, (J, K, C))], -1)).astype(np.int16)
            got = rp.solve(z, np.ones((J, C)), np.ones((J, C)), freq, tone["tone_sample"], tone["tone_phase"], tone["tone_freq"], start, L, fs, -60.0)
            fitted += got is not None and got["mode"] == 0 and abs(got["rate"] + 60.0) < 1.0
        self.assertEqual(flagged, 60)
        self.assertEqual(fitted, 60)

    def test_two_pieces_add_to_the_whole(self):
        mid = 0.5 * (self.t0 + self.t1)
        pa, pb, day = (os.path.join(self.dir, n) for n in ("a.h5", "b.h5", "day.h5"))
        quiet(rp.piece, [self.path], self.t0, mid, pa, label="a")
        quiet(rp.piece, [self.path], mid, self.t1, pb, label="b")
        quiet(rp.add, argparse.Namespace(files=[pa, pb], out=day))
        with h5py.File(day, "r") as s, h5py.File(self.piece, "r") as w:
            self.assertEqual(list(s.attrs["pieces"]), ["a", "b"])
            for sig in w:
                a, b = s[sig]["series"], w[sig]["series"]
                for x in rp.KEYS + ("nhalf", "nchan", "halves", "flip", "ref_half", "freq_id"):
                    np.testing.assert_array_equal(a[x][:], b[x][:], err_msg=x)
                keys = np.stack([a[x][:] for x in rp.KEYS], 1)
                self.assertTrue((np.lexsort(keys.T[::-1]) == np.arange(len(keys))).all())
                # a window at a piece's edge has one neighbour less for its first rate: the same fit, not the same bits
                self.assertLess(np.abs(wrap(a["phi"][:] - b["phi"][:])).max(), 2e-3)
                self.assertLess(np.abs(a["freq"][:] - b["freq"][:]).max(), 0.02)
                self.assertEqual(list(a.attrs["halves"]), list(b.attrs["halves"]))
        with h5py.File(pb, "a") as h:
            h.attrs["irig"] = "170,0.2,0.2,7168"
        os.remove(day)
        with self.assertRaises(SystemExit) as e:  # pieces made with another time-code model do not add
            quiet(rp.add, argparse.Namespace(files=[pa, pb], out=day))
        self.assertIn("time-code", str(e.exception))
        self.assertFalse(os.path.exists(day))

    def test_a_common_delay_of_the_records_comes_back(self):
        """Three satellites share a delay pattern of the sampling (no mean, slope or curvature in the window): the
        time-error rows return it in picoseconds with its sign; a pattern in ONE satellite alone comes back at under a
        third (a third by its count, less because a satellite that scatters more weighs less)."""
        rng = np.random.default_rng(7)
        J, K, C, L, fs = 2, 96, 4, rs.REC, rs.FS
        start = 96 * L * 1000
        freq = 1202.0e6 + 195312.5 * (np.arange(J * C).reshape(J, C) - 4)
        t = (np.arange(K) - 48) * L / fs
        pat = rng.standard_normal(K) * 30e-12  # s: the samples of record k are this late
        pat -= np.polyval(np.polyfit(t, pat, 2), t)
        fc = 1202.01e6

        def window(delay, f_off, rate, seed):
            r_ = np.random.default_rng(seed)
            tone = dict(ts=np.full(J, start + L // 2), tp=r_.random(J), tf=np.full(J, fc))
            ph = 0.3 + f_off * t - 0.5 * rate * t * t - fc * delay  # late samples read the phase low
            sig = 9000 * np.exp(2j * np.pi * ph)[None, :, None] * np.exp(-2j * np.pi * (tone["tp"][:, None, None] + fc * (np.arange(K) * L / fs)[None, :, None]))
            z = np.rint(r_.standard_normal((J, K, C, 2)) * 300 + np.stack([np.broadcast_to(sig.real, (J, K, C)), np.broadcast_to(sig.imag, (J, K, C))], -1)).astype(np.int16)
            return rp.solve(z, np.ones((J, C)), np.ones((J, C)), freq, tone["ts"], tone["tp"], tone["tf"], start, L, fs, -rate)

        for name, delays, scale in (("common", [pat, pat, pat], 1.0), ("one satellite's own", [pat, 0 * pat, 0 * pat], 1 / 3)):
            clk = {}
            for i, d in enumerate(delays):
                got = window(d, 0.7 + i, 40.0 + 10 * i, 11 + i)
                self.assertEqual(got["mode"], 0)
                rp.clock_add(clk, (1.7e9, got["first"], K, L, fs), got, np.arange(J), J, None, fc)
            tab = rp.clock_table(clk, ["a/0", "a/1"])
            self.assertEqual(tab["resid_ps"].shape, (1, K))
            self.assertTrue((tab["nsat"] == 3).all())
            self.assertTrue((tab["model_ps"] == 0).all())
            slope = np.polyfit(pat * 1e12, tab["resid_ps"][0].astype(float), 1)[0]
            if scale == 1.0:
                self.assertLess(abs(slope - 1.0), 0.05, name)
            else:
                self.assertTrue(0.0 < slope < 0.34, (name, slope))
            if scale == 1.0:
                self.assertLess(np.abs(tab["resid_ps"][0] - pat * 1e12).std(), 1.0)  # ps
                # the stated error is the size of what is left: the pull has unit scatter, within a factor
                # (robust: with three satellites the error itself is known from two differences, and the pull has long tails)
                pull = (tab["resid_ps"][0] - pat * 1e12) / tab["err_ps"][0]
                rob = 1.4826 * np.median(np.abs(pull - np.median(pull)))
                self.assertTrue(0.6 < rob < 1.7, rob)
            else:
                # one satellite off by itself: the error must grow with it (it is the scatter between satellites)
                big = np.abs(pat) > 30e-12
                self.assertGreater(np.median(tab["err_ps"][0][big]), 3 * np.median(tab["err_ps"][0][np.abs(pat) < 5e-12]))

    def test_stretches_to_leave_out(self):
        """A satellite whose code is far off for a while, one whose records hold no phase for a whole pass, and good ones."""
        t0 = 1798070400.0  # an hour's start
        n = 300
        t = t0 + np.arange(n) * 1.0066
        col = dict(t=np.concatenate([t, t, t, t0 + 5000 + np.arange(40) * 1.0066]), catnum=np.r_[np.full(n, 1), np.full(n, 2), np.full(n, 3), np.full(40, 3)],
                   prn=np.r_[np.full(n, 11), np.full(n, 22), np.full(n, 33), np.full(40, 33)], tau=np.full(3 * n + 40, -1.0e-8), mode=np.zeros(3 * n + 40, np.int8))
        col["tau"][100:160] = -1.4e-6          # satellite 1: 60 windows far off
        col["tau"][200:205] = 3.0e-7           # and 5 windows: too few to list
        col["mode"][n + np.arange(n)[::10]] = 4  # satellite 2: a tenth without a fit, as any satellite may have
        col["mode"][2 * n: 3 * n] = 4          # satellite 3: no fit in its first pass ...
        col["mode"][2 * n + np.arange(0, n, 50)] = 0  # ... but for a few windows; its second pass (40 windows) is good
        rows = rp.leave_out(col)
        self.assertEqual([(r[0], r[4]) for r in rows], [(1, 1), (3, 2)])
        far, nofit = rows
        self.assertEqual((far[1], far[5]), (11, 60))
        self.assertAlmostEqual(far[2], t[100]); self.assertAlmostEqual(far[3], t[159]); self.assertAlmostEqual(far[6], -1.4e-6)
        self.assertEqual(nofit[5], n); self.assertAlmostEqual(nofit[6], 1 - 6 / n)
        self.assertAlmostEqual(nofit[2], t[0]); self.assertAlmostEqual(nofit[3], t[-1])
        # and it is in the files: the made-up sky has nothing to leave out
        with h5py.File(self.piece, "r") as h:
            self.assertEqual(len(h["gw_1202"]["leave_out"]["catnum"]), 0)

    def test_the_time_code_phasors_are_the_brokers(self):
        """irig_turn() gives the broker's model for each record's own span, also across a UTC second."""
        model, spec = rp.irig_model("170,0.2,0.2,7168")
        self.assertEqual(spec, "170,0.2,0.2,7168")
        fs, L, fc, utc0 = 3.2e9, rs.REC, 1202.0e6, 1797796781.000004
        first = int(3.2e9 * 5000.97)  # 30 ms before a whole second after utc0's own
        got = rp.irig_turn(model, utc0, first, 8, L, fs, fc)
        for k in range(8):
            t = utc0 + (first + k * L) / fs
            base = int(np.floor(t))
            want = model.phasor(t - base, t - base + L / fs, fc, base)
            self.assertLess(abs(got[k] - want), 2e-4, k)  # a float64 time is good to 0.24 us: 2e-4 of the phasor at most
        self.assertGreater(np.ptp(np.angle(got)), 0.05)  # and it is not a constant
        self.assertEqual(rp.irig_model("off"), (None, "off"))


if __name__ == "__main__":
    unittest.main()
