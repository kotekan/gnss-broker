#!/usr/bin/env python3
"""Tests for gnss_p12_cplx.py on phase12 files made by the phase stage itself from frames with a known answer
(test_cube_phase.py's): every element carries its model phasor, so its response against the array sum of the three
dishes is model / 3. A satellite whose elements have no stable phase gives none; pieces add; an hour that is still
being written is not reduced.

    python3 -m unittest test_gnss_p12_cplx
"""
import argparse
import contextlib
import glob
import io
import os
import shutil
import sys
import tempfile
import time
import unittest

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_cube_compact as cc  # noqa: E402
import gnss_cube_phase as gp  # noqa: E402
import test_cube_phase as tcp  # noqa: E402
import gnss_p12_cplx as pc  # noqa: E402

T0, DAY = tcp.T0, tcp.DAY
unit = lambda x: x / np.maximum(np.abs(x), 1e-30)  # noqa: E731


def quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


def geometry(day, sy, prn, t):
    """PRN 3 moves across the sky (a degree in 100 s), PRN 7 stands still, PRN 5 too (the one without a stable phase)."""
    prn, t = np.asarray(prn), np.asarray(t, float)
    u = np.full((len(t), 3), np.nan)
    for p, (az, el) in ((3, (40.0, 60.0)), (7, (250.0, 25.0)), (5, (120.0, 50.0))):
        m = prn == p
        a = np.radians(az + 0.01 * (t[m] - T0) * (1.0 if p == 3 else 0.0))
        e = np.radians(el)
        u[m] = np.column_stack([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.full(int(m.sum()), np.sin(e))])
    return u, np.where(np.isfinite(u[:, 0]), 1, 0).astype(np.int8), False


def stage_geometry(day, sy, prn, t):
    return geometry(day, sy, prn, t)[:2]


class P12(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_p12_cplx-")
        self.addCleanup(shutil.rmtree, self.d, True)
        tcp.DIRS[5] = (120.0, 50.0)
        self.addCleanup(tcp.DIRS.pop, 5, None)
        rng = np.random.default_rng(2)
        # two senders (GPU halves) of one signal; windows of the first minutes of two hours
        for chain in ("cx19//gnss0_gps_l5_n2assemble", "cx19//gnss1_gps_l5_n2assemble"):
            st = gp.PhaseStage(h5py, self.d, tcp.POS, tcp.bands(), stage_geometry, log=lambda *a: None)
            for i in list(range(0, 120)) + list(range(3600, 3660)):
                h, a = tcp.frame(i, prns=(3, 7, 5), chain=chain)
                # the frames steer every satellite to tcp.DIRS; PRN 3 moves here, so give it the wave of where it is
                u = geometry(DAY, "G", [3], [T0 + i + 0.5])[0][0]
                fhz = tcp.FREQ_ID * 3200.0e6 / 16384.0
                wave = np.exp(-2j * np.pi * fhz[:, None] * (np.vstack([tcp.POS, tcp.POS]) @ u / gp.C_M_S)[None, :])
                c3 = tcp.MODEL * wave * np.exp(1j * rng.uniform(0, 2 * np.pi))
                a["coh_re"][0], a["coh_im"][0] = c3.real, c3.imag
                # PRN 5: as strong, every element with its own random phase in every window
                c5 = np.exp(2j * np.pi * rng.random((tcp.N_BIN, tcp.N_ELEM)))
                a["coh_re"][2], a["coh_im"][2] = c5.real, c5.imag
                st.add(h, a, T0 + i, "p0", cc.sender_name(h["chain"]), DAY)
                if i % 37 == 36:
                    st.flush()
            st.flush()
            st.close()
        self.root = os.path.join(self.d, "phase12", "p0")
        self.piece = os.path.join(self.d, "piece.h5")

    def run_piece(self, t0, t1, out, **kw):
        return quiet(pc.piece, self.root, t0, t1, out, geometry=geometry, force=kw.pop("force", True), **kw)

    def test_the_model_comes_back(self):
        self.assertEqual(self.run_piece(T0, T0 + 3600, self.piece, label="h0"), 0)
        with h5py.File(self.piece, "r") as h:
            self.assertEqual(sorted(h), ["gps_l5"])
            m = h["gps_l5"]["map"]
            prn = m["prn"][:]
            self.assertEqual(sorted(h["gps_l5"].attrs["senders"]), ["cx19_gnss0_gps_l5_n2assemble", "cx19_gnss1_gps_l5_n2assemble"])
            for p in (3, 7):
                k = prn == p
                resp = m["cw"][:][k].sum(0) / m["ww"][:][k].sum()
                np.testing.assert_allclose(resp, tcp.MODEL / tcp.N_DISH, atol=2e-4)  # the element against the sum of 3 dishes
                self.assertEqual(int(m["nwin"][:][k].sum()), 2 * 120)  # two senders, 120 windows
                np.testing.assert_allclose(np.abs(m["cw"][:][k]) / m["cabs"][:][k], 1.0, atol=1e-4)
            # PRN 3 crosses pixels (a degree in 100 s), PRN 7 stays in one
            self.assertGreater((prn == 3).sum(), 2)
            self.assertEqual((prn == 7).sum(), 1)
            # the array sums: X against X is real and positive, and Y is as large (the frames give both the model)
            ab = m["ab"][:][prn == 7][0]
            self.assertLess(abs(np.angle(ab[0])), 1e-4)
            self.assertAlmostEqual(abs(ab[1]) / abs(ab[0]), 1.0, places=3)
            # time and direction of an entry
            t = m["tsum"][:] / m["nwin"][:]
            self.assertTrue(((t > T0) & (t < T0 + 125)).all())
            el = np.degrees(np.arcsin(m["usum"][:, 2] / np.linalg.norm(m["usum"][:], axis=1)))
            np.testing.assert_allclose(el[prn == 7], 25.0, atol=0.01)
            keys = np.stack([m[x][:] for x in pc.KEYS], 1)
            self.assertTrue((np.lexsort(keys.T[::-1]) == np.arange(len(keys))).all())
            self.assertEqual(sorted(h["gps_l5"]["ref"]), [str(int(m["ref_id"][0]))])

    def test_a_satellite_without_a_stable_phase_gives_none(self):
        """The null that can fail: PRN 5 is as strong as the others, has a direction, rows and an entry, and no response
        on the Y inputs. Its X inputs DO show the model: their own part of the array sum (with 3 dishes a third of it;
        the header's note), which is why the null is read on Y."""
        self.run_piece(T0, T0 + 3600, self.piece)
        with h5py.File(self.piece, "r") as h:
            m = h["gps_l5"]["map"]
            k = m["prn"][:] == 5
            self.assertEqual(k.sum(), 1)
            cw, cabs = m["cw"][:][k][0], m["cabs"][:][k][0]
            y = np.arange(tcp.N_DISH, tcp.N_ELEM)
            self.assertLess(np.median(np.abs(cw[y]) / cabs[y]), 0.35)  # its rows do not add; the others' read 1.00
            k7 = m["prn"][:] == 7
            self.assertGreater(np.median(np.abs(m["cw"][:][k7][0][y]) / m["cabs"][:][k7][0][y]), 0.99)
            # and its size against the array sum is far under a real response's 1/3
            self.assertLess(np.abs(cw[y] / m["ww"][:][k][0]).max(), 0.1)
            x = np.arange(tcp.N_DISH)
            self.assertGreater(np.abs((unit(cw[x]) * np.conj(unit(tcp.MODEL[x]))).mean()), 0.9)  # the own part, as said

    def test_two_hours_add(self):
        a, b, day, whole = (os.path.join(self.d, n) for n in ("a.h5", "b.h5", "day.h5", "whole.h5"))
        self.run_piece(T0, T0 + 3600, a, label="h0")
        self.run_piece(T0 + 3600, T0 + 7200, b, label="h1")
        self.run_piece(T0, T0 + 7200, whole, label="both")
        quiet(pc.add, argparse.Namespace(files=[a, b], out=day))
        with h5py.File(day, "r") as s, h5py.File(whole, "r") as w:
            self.assertEqual(list(s.attrs["pieces"]), ["h0", "h1"])
            x, y = s["gps_l5"]["map"], w["gps_l5"]["map"]
            self.assertEqual(int(x["nplain"][:].sum()), 0)
            for c in pc.KEYS + ("nwin", "nrow", "nplain", "orbit_src", "provisional"):
                np.testing.assert_array_equal(x[c][:], y[c][:], err_msg=c)
            for c in ("cw", "cabs", "ww", "ab", "tsum", "usum"):
                np.testing.assert_allclose(x[c][:], y[c][:], rtol=2e-5, atol=2e-5 * np.abs(y[c][:]).max(), err_msg=c)
            self.assertEqual(int(x["nwin"][:][x["prn"][:] == 7].sum()), 2 * 180)
        with h5py.File(b, "a") as h:
            h.attrs["nside"] = 128
        os.remove(day)
        with self.assertRaises(SystemExit):
            quiet(pc.add, argparse.Namespace(files=[a, b], out=day))

    def test_the_channels_are_kept_on_request(self):
        self.run_piece(T0, T0 + 3600, self.piece, channels=True)
        with h5py.File(self.piece, "r") as h:
            m = h["gps_l5"]["map"]
            self.assertEqual(m["csum"].shape[1:], (tcp.N_BIN, tcp.N_ELEM))
            np.testing.assert_allclose(m["freq_hz"][:], tcp.FREQ_ID * 3200.0e6 / 16384.0)
            # the bins with their energy as weight are the combined sum
            np.testing.assert_allclose((m["csum"][:] * tcp.ENERGY[None, :, None]).sum(1), m["cw"][:], rtol=1e-4, atol=1e-3)
            k = m["prn"][:] == 7
            np.testing.assert_allclose(m["csum"][:][k][0] / m["wsum"][:][k][0][:, None], np.tile(tcp.MODEL / tcp.N_DISH, (tcp.N_BIN, 1)), atol=2e-4)

    def test_an_hour_still_being_written_is_not_reduced(self):
        """The files' rows end at 01:01 and were written just now: the hour 01 is not ready, the hour 00 is."""
        self.assertEqual(self.run_piece(T0, T0 + 3600, self.piece, force=False), 0)
        os.remove(self.piece)
        self.assertEqual(self.run_piece(T0 + 3600, T0 + 7200, self.piece, force=False), pc.NOT_READY)
        self.assertFalse(os.path.exists(self.piece))
        # a sender that has not written for over 2 h does not hold the hour back
        old = time.time() - 3 * 3600
        for p in glob.glob(os.path.join(self.root, "*", "*.h5")):
            os.utime(p, (old, old))
        self.assertEqual(self.run_piece(T0 + 3600, T0 + 7200, self.piece, force=False), 0)

    def test_the_last_hour_of_a_day_is_ready_when_the_next_day_has_begun(self):
        """Rows after midnight go to the next day's file, so the day's last hour cannot wait for one in its own."""
        import calendar
        day_end = calendar.timegm(time.strptime(DAY, "%Y%m%d")) + 86400
        files = sorted(glob.glob(os.path.join(self.root, "*", DAY + ".h5")))
        nxt = [os.path.join(os.path.dirname(p), time.strftime("%Y%m%d", time.gmtime(day_end + 43200)) + ".h5") for p in files]
        now = time.time()
        late = lambda t1: quiet(pc.reduce_signal, files, t1 - 3600, t1, geometry, pc.pointing_at(T0), False)[3]  # noqa: E731
        self.assertEqual(len(late(day_end)), 2)                       # written just now, no next day: waits
        for p in nxt:
            open(p, "wb").close()
        self.assertEqual(len(late(day_end)), 2)                       # the next day exists, this one written just now: waits
        for p in files:
            os.utime(p, (now - 900, now - 900))
        self.assertEqual(late(day_end), [])                           # quiet for 15 min and rolled over: ready
        self.assertEqual(len(late(T0 + 7200)), 2)                     # an hour inside the day still waits for its row
        os.remove(nxt[0])
        self.assertEqual(len(late(day_end)), 1)                       # each sender by its own next day

    def test_rows_without_energy_are_added_plainly_and_counted(self):
        for p in glob.glob(os.path.join(self.root, "*", "*.h5")):
            with h5py.File(p, "a") as f:
                f["rows"]["esum"][:] = 0
        self.run_piece(T0, T0 + 3600, self.piece)
        with h5py.File(self.piece, "r") as h:
            m = h["gps_l5"]["map"]
            np.testing.assert_array_equal(m["nplain"][:], m["nrow"][:])
            k = m["prn"][:] == 7
            np.testing.assert_allclose(m["cw"][:][k][0] / m["ww"][:][k][0], tcp.MODEL / tcp.N_DISH, atol=2e-4)

    def test_rows_a_flush_has_not_finished_are_left(self):
        """A column that is shorter than the others (a flush in progress): only the rows every column has are read."""
        p = sorted(glob.glob(os.path.join(self.root, "*", "*.h5")))[0]
        with h5py.File(p, "a") as f:
            n = f["rows"]["csum"].shape[0]
            f["rows"]["esum"].resize(n - 3, axis=0)
        d, at, refs, fhz, last, mtime = pc.sender_rows(p, T0, T0 + 7200)
        self.assertEqual(len(d["prn"]), n - 3)
        self.assertEqual(d["csum"].shape[0], d["esum"].shape[0])


    def test_the_read_is_paced(self):
        """With the rate set low the same read takes as long as its bytes ask for, and gives the same rows."""
        p = sorted(glob.glob(os.path.join(self.root, "*", "*.h5")))[0]
        fast = pc.sender_rows(p, T0, T0 + 7200)[0]
        nbytes = sum(v.nbytes for v in fast.values())
        old = pc.RATE, list(pc._READ)
        try:
            pc.RATE, pc._READ[0], pc._READ[1] = nbytes / 0.5, 0.0, None  # so that this file takes half a second
            t = time.time()
            slow = pc.sender_rows(p, T0, T0 + 7200)[0]
            self.assertGreater(time.time() - t, 0.4)
        finally:
            pc.RATE, pc._READ[0], pc._READ[1] = old[0], old[1][0], old[1][1]
        for c in fast:
            np.testing.assert_array_equal(fast[c], slow[c])

if __name__ == "__main__":
    unittest.main()
