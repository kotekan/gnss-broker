#!/usr/bin/env python3
"""Tests for gnss_cube_phase.py: what the phase stage adds, writes and survives.

    /home/kvand/gnss/venv/bin/python test_cube_phase.py

Offline: the satellite directions are a synthetic callable and the frames are built so the
answer is known exactly: every element carries its model phasor times the plane wave of its
satellite times a phase common to the window, so a steered, referenced element is its model
phasor and a block's sum is that times the number of windows. Needs h5py (venv, not venv-ft).
"""
import contextlib
import glob
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from argparse import Namespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_cube_compact as cc  # noqa: E402
import gnss_cube_phase as gp  # noqa: E402

import h5py  # noqa: E402

T0 = 1797552000.0  # 2026-12-18 00:00:00 UTC, also the F-engine epoch of the frames
DAY = "20261218"
SR = 3.2e9
N_DISH, N_BIN = 3, 2
N_ELEM = 2 * N_DISH
CHAIN = "cx19//gnss0_gps_l5_n2assemble"
FREQ_ID = np.array([6000, 6016], dtype=np.int32)
POS = np.array([[0.0, 0.0, 0.0], [6.3, 0.0, 0.1], [0.0, 8.5, -0.2]])
MODEL = np.exp(1j * np.array([0.3, -1.1, 2.0, 0.7, -2.5, 1.4]))
# prn -> (az, el) deg; PRN 11 has no direction
DIRS = {3: (40.0, 60.0), 7: (250.0, 25.0), 9: (10.0, -5.0)}


def unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def geometry(day, sy, prn, t):
    """Fixed directions for the PRNs of DIRS, none for any other."""
    u = np.full((len(t), 3), np.nan)
    src = np.zeros(len(t), np.int8)
    for p, (az, el) in DIRS.items():
        m = np.asarray(prn) == p
        u[m] = unit(az, el)
        src[m] = 1
    return u, src


NEW = ("asum", "phi0", "esum", "nx", "nre")  # the columns tool_version 2 added
ENERGY = np.array(
    [2.0, 3.0], dtype=np.float32
)  # replica energy of the two bins, per window


def phi0_of(idx, prns):
    """The NCO phase a frame ships for each PRN (rad): any value, different per window and PRN."""
    return (
        np.remainder(0.37 * idx + 0.1 * np.asarray(prns, float) + np.pi, 2 * np.pi)
        - np.pi
    )


def common_phase(idx, j, seed=None):
    """The phase frame() gives every element of its j-th PRN in window idx."""
    rng = np.random.default_rng(idx if seed is None else seed)
    return [rng.uniform(0, 2 * np.pi) for _ in range(j + 1)][j]


def frame(idx, prns=(3, 7), chain=CHAIN, seed=None):
    """One window, dated T0 + idx s, in which every listed PRN is live."""
    rng = np.random.default_rng(idx if seed is None else seed)
    n = len(prns)
    w0 = int(round(idx * SR))
    h = dict(
        version=3,
        idx=idx,
        wstart0=w0,
        wstart1=w0 + int(SR) - 1,
        dropped=0,
        n_prn=n,
        n_bin=N_BIN,
        n_elem=N_ELEM,
        win_samples=SR,
        sample_rate=SR,
        gpu=0,
        bin_width=1,
        max_prn=n,
        max_bins=N_BIN,
        chain=chain,
        utc0=T0,
    )
    fhz = FREQ_ID * 3200.0e6 / 16384.0
    coh = np.zeros((n, N_BIN, N_ELEM), complex)
    for i, p in enumerate(prns):
        u = unit(*DIRS[p]) if p in DIRS else unit(0.0, 45.0)
        delay = np.vstack([POS, POS]) @ u / gp.C_M_S
        wave = np.exp(-2j * np.pi * fhz[:, None] * delay[None, :])
        coh[i] = MODEL * wave * np.exp(1j * rng.uniform(0, 2 * np.pi))
    a = dict(
        phi0=phi0_of(idx, prns),
        freq_id_lo=FREQ_ID,
        freq_id_hi=FREQ_ID,
        prn=np.array(prns, dtype=np.int32),
        n_rec=np.full(n, 8, dtype=np.int32),
        n_reanchor=np.zeros(n, dtype=np.int32),
        w=np.ones((n, N_BIN), dtype=np.float32),
        energy=np.tile(ENERGY, (n, 1)),
        coh_re=coh.real.astype(np.float32),
        coh_im=coh.imag.astype(np.float32),
        incoh=np.ones((n, N_BIN, N_ELEM), dtype=np.float32),
    )
    return h, a


def bands():
    return {"l5": np.column_stack([MODEL.real, MODEL.imag])}


class StageCase(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_phase-")
        self.log = []

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def stage(self, geom=geometry, **kw):
        return gp.PhaseStage(
            h5py, self.d, POS, bands(), geom, log=self.log.append, **kw
        )

    def feed(self, st, idxs, **kw):
        for i in idxs:
            h, a = frame(i, **kw)
            st.add(h, a, T0 + i, "p0", cc.sender_name(h["chain"]), DAY)

    def rows(self, st):
        """{(blk, prn): summed columns} over every row of the one file `st` wrote."""
        st.close()
        (p,) = glob.glob(os.path.join(self.d, "phase12", "**", "*.h5"), recursive=True)
        out = {}
        with h5py.File(p, "r") as f:
            r = {k: f["rows"][k][:] for k in f["rows"]}
        for i in range(len(r["blk"])):
            k = (int(r["blk"][i]), int(r["prn"][i]))
            o = out.setdefault(k, dict(nwin=0, nodir=0, csum=0, aband=0, wsum=0, n=0))
            o.update({c: o.get(c, 0) for c in NEW})
            for c in (
                "nwin",
                "nodir",
                "csum",
                "aband",
                "wsum",
                "asum",
                "phi0",
                "esum",
                "nx",
                "nre",
            ):
                o[c] = o[c] + r[c][i]
            self.assertEqual(
                o.get("wmask", 0) & int(r["wmask"][i]), 0
            )  # no window twice
            o["wmask"] = o.get("wmask", 0) | int(r["wmask"][i])
            o["n"] += 1
            o["utc0_ms"] = min(o.get("utc0_ms", r["utc0_ms"][i]), r["utc0_ms"][i])
        return out


class TestSums(StageCase):
    def test_block_sum_is_the_model_times_the_windows(self):
        st = self.stage()
        self.feed(st, range(24, 48))  # blocks 2 and 3, whole
        st.flush()
        rows = self.rows(st)
        self.assertEqual(sorted(rows), [(2, 3), (2, 7), (3, 3), (3, 7)])
        for r in rows.values():
            self.assertEqual((r["nwin"], r["wmask"]), (12, 0xFFF))
            np.testing.assert_allclose(
                r["csum"], 12 * np.tile(MODEL, (N_BIN, 1)), atol=2e-4
            )
            np.testing.assert_allclose(r["aband"], 12 * N_DISH, atol=2e-4)
            np.testing.assert_allclose(r["wsum"], 12 * N_DISH, atol=2e-4)
        self.assertEqual(rows[(2, 3)]["utc0_ms"], int(round((T0 + 24) * 1000)))

    def test_a_block_split_by_a_flush_adds_up(self):
        st = self.stage()
        self.feed(st, range(24, 31))
        st.flush()
        self.feed(st, range(31, 36))
        st.flush()
        r = self.rows(st)[(2, 3)]
        self.assertEqual((r["n"], r["nwin"], r["wmask"]), (2, 12, 0xFFF))
        np.testing.assert_allclose(
            r["csum"], 12 * np.tile(MODEL, (N_BIN, 1)), atol=2e-4
        )

    def test_order_of_windows_does_not_matter(self):
        st = self.stage()
        self.feed(st, list(range(35, 23, -1)))  # the fold can walk backwards
        st.flush()
        r = self.rows(st)[(2, 7)]
        self.assertEqual(r["nwin"], 12)
        self.assertEqual(r["utc0_ms"], int(round((T0 + 24) * 1000)))

    def test_unsteered_sum_would_not_be_the_model(self):
        """The frames are not trivially aligned: without the steering the sum collapses."""
        h, a = frame(24)
        raw = (a["coh_re"] + 1j * a["coh_im"])[0]
        self.assertGreater(np.abs(raw / MODEL - (raw / MODEL)[0, 0]).max(), 0.5)


class TestArraySum(StageCase):
    """asum, phi0, esum, nx: the array sum itself, window by window."""

    def expect(self, idxs, j, blk):
        """asum [bin, 12] and phi0 [12] of block blk for the j-th PRN of frame()'s default."""
        a = np.zeros((N_BIN, gp.BLOCK_WINDOWS), complex)
        p = np.zeros(gp.BLOCK_WINDOWS)
        for i in idxs:
            if i // gp.BLOCK_WINDOWS == blk:
                a[:, i % gp.BLOCK_WINDOWS] = N_DISH * np.exp(1j * common_phase(i, j))
                p[i % gp.BLOCK_WINDOWS] = phi0_of(i, (3, 7))[j]
        return a, p

    def test_each_window_keeps_its_own_array_sum(self):
        st = self.stage()
        self.feed(st, range(24, 48))
        st.flush()
        rows = self.rows(st)
        for (blk, prn), r in rows.items():
            a, p = self.expect(range(24, 48), (3, 7).index(prn), blk)
            np.testing.assert_allclose(r["asum"], a, atol=2e-4)
            np.testing.assert_allclose(r["phi0"], p, atol=1e-12)
            np.testing.assert_allclose(r["esum"], 12 * ENERGY, rtol=1e-6)
            np.testing.assert_array_equal(r["nx"], np.full(12, N_DISH))
            # the windows differ in phase, so their plain sum is not the block's amplitude
            self.assertLess(np.abs(r["asum"].sum(1)).max(), 0.9 * 12 * N_DISH)

    def test_windows_not_seen_are_zero(self):
        st = self.stage()
        idxs = [24, 25, 29, 35]
        self.feed(st, idxs)
        st.flush()
        r = self.rows(st)[(2, 7)]
        a, p = self.expect(idxs, 1, 2)
        np.testing.assert_allclose(r["asum"], a, atol=2e-4)
        np.testing.assert_allclose(r["phi0"], p, atol=1e-12)
        gone = [k for k in range(12) if not (r["wmask"] >> k) & 1]
        self.assertEqual(len(gone), 8)
        self.assertEqual(np.abs(r["asum"][:, gone]).max(), 0.0)
        np.testing.assert_array_equal(r["nx"][gone], 0)
        np.testing.assert_allclose(r["esum"], 4 * ENERGY, rtol=1e-6)

    def test_a_block_split_by_a_flush_adds_up(self):
        st = self.stage()
        self.feed(st, range(24, 31))
        st.flush()
        self.feed(st, range(31, 36))
        st.flush()
        r = self.rows(st)[(2, 3)]
        a, p = self.expect(range(24, 36), 0, 2)
        self.assertEqual(r["n"], 2)
        np.testing.assert_allclose(r["asum"], a, atol=2e-4)
        np.testing.assert_allclose(r["phi0"], p, atol=1e-12)

    def test_an_input_without_data_is_not_counted(self):
        st = self.stage()
        for i in range(24, 36):
            h, a = frame(i)
            if i == 30:
                a["coh_re"][:, :, 1] = 0.0  # X input of dish 1: nothing in this window
                a["coh_im"][:, :, 1] = 0.0
            st.add(h, a, T0 + i, "p0", cc.sender_name(h["chain"]), DAY)
        st.flush()
        r = self.rows(st)[(2, 3)]
        want = np.full(12, N_DISH)
        want[6] = N_DISH - 1
        np.testing.assert_array_equal(r["nx"], want)

    def test_a_file_begun_without_the_columns_gets_them(self):
        st = self.stage()
        self.feed(st, range(24, 36))
        st.flush()
        st.close()
        (p,) = glob.glob(os.path.join(self.d, "phase12", "**", "*.h5"), recursive=True)
        with h5py.File(p, "a") as f:  # as version 1 left it
            n_old = f["rows/blk"].shape[0]
            for c in NEW:
                del f["rows"][c]
            del f.attrs["asum_from_row"]
            f.attrs["tool_version"] = 1
        st = self.stage()
        self.feed(st, range(36, 48))
        self.assertEqual(st.flush(), 2)
        st.close()
        self.assertEqual(st.stats["errors"], 0)
        with h5py.File(p, "r") as f:
            n = f["rows/blk"].shape[0]
            self.assertEqual({f["rows"][c].shape[0] for c in f["rows"]}, {n})
            self.assertEqual((n_old, n, int(f.attrs["asum_from_row"])), (2, 4, 2))
            self.assertEqual(int(f.attrs["tool_version"]), gp.VERSION)
            self.assertEqual(np.abs(f["rows/asum"][:n_old]).max(), 0.0)
            new = np.flatnonzero(f["rows/blk"][:] == 3)
            np.testing.assert_allclose(
                np.abs(f["rows/asum"][:][new]), N_DISH, atol=2e-4
            )
            self.assertEqual(f["rows/csum"].shape[0], n)

    def one_block_file(self):
        st = self.stage()
        self.feed(st, range(24, 36))
        st.flush()
        st.close()
        (p,) = glob.glob(os.path.join(self.d, "phase12", "**", "*.h5"), recursive=True)
        return p

    def append_block_3(self):
        st = self.stage()
        self.feed(st, range(36, 48))
        n = st.flush()
        st.close()
        self.assertEqual((n, st.stats["errors"]), (2, 0))

    def check_aligned(self, p, n_rows, n_without):
        with h5py.File(p, "r") as f:
            self.assertEqual({f["rows"][c].shape[0] for c in f["rows"]}, {n_rows})
            self.assertEqual(sorted(f["rows"]), sorted(c for c, _, _ in gp.ROWS))
            has = f["rows/nx"][:].sum(1) > 0
            self.assertEqual(int((~has).sum()), n_without)
            new = np.flatnonzero(f["rows/blk"][:] == 3)
            self.assertTrue(has[new].all())
            np.testing.assert_allclose(
                np.abs(f["rows/asum"][:][new]), N_DISH, atol=2e-4
            )
            return dict(f.attrs)

    def test_an_upgrade_cut_short_is_finished_at_the_next_open(self):
        p = self.one_block_file()
        with h5py.File(
            p, "a"
        ) as f:  # version 1; the fold died after the first new column
            for c in NEW[1:]:
                del f["rows"][c]
            del f.attrs["asum_from_row"]
            f.attrs["tool_version"] = 1
            f["rows/asum"][:] = 0
        self.append_block_3()
        at = self.check_aligned(p, 4, 2)
        self.assertEqual((int(at["asum_from_row"]), int(at["tool_version"])), (2, 2))

    def test_rows_appended_by_version_1_afterwards_stay_aligned(self):
        p = self.one_block_file()
        with h5py.File(
            p, "a"
        ) as f:  # a fold of the old version adds a row, old columns only
            for name, _, _ in gp.ROWS:
                if name not in NEW:
                    ds = f["rows"][name]
                    ds.resize(ds.shape[0] + 1, axis=0)
                    ds[-1] = ds[0]
            f["rows/blk"][-1] = 9
        self.append_block_3()
        at = self.check_aligned(p, 5, 1)
        self.assertEqual(int(at["asum_from_row"]), 0)

    def test_a_file_whose_creation_was_cut_short(self):
        p = self.one_block_file()
        with h5py.File(p, "a") as f:  # only the attributes and one empty column made it
            for c in list(f["rows"]):
                if c != "blk":
                    del f["rows"][c]
            f["rows/blk"].resize(0, axis=0)
            del f["freq_hz"], f["ref"], f.attrs["asum_from_row"]
        self.append_block_3()
        at = self.check_aligned(p, 2, 0)
        self.assertEqual(int(at["asum_from_row"]), 0)
        with h5py.File(p, "r") as f:
            self.assertIn("freq_hz", f)
            self.assertEqual(len(f["ref"]), 1)

    def test_a_fresh_acquisition_inside_a_window_is_marked(self):
        st = self.stage()
        for i in range(24, 36):
            h, a = frame(i)
            if i == 27:
                a["n_reanchor"][1] = 1  # PRN 7 restarted in this window
            st.add(h, a, T0 + i, "p0", cc.sender_name(h["chain"]), DAY)
        st.flush()
        rows = self.rows(st)
        want = np.zeros(12, int)
        want[3] = 1
        np.testing.assert_array_equal(rows[(2, 7)]["nre"], want)
        np.testing.assert_array_equal(rows[(2, 3)]["nre"], np.zeros(12, int))


class TestWindowMask(StageCase):
    def test_mask_names_the_windows_in_the_sum(self):
        st = self.stage()
        self.feed(
            st, [24, 25, 29, 35, 36]
        )  # block 2 lacks most windows, block 3 has one
        st.flush()
        rows = self.rows(st)
        self.assertEqual(rows[(2, 3)]["wmask"], 0b100000100011)
        self.assertEqual((rows[(3, 7)]["wmask"], rows[(3, 7)]["nwin"]), (1, 1))

    def test_a_window_off_the_grid_is_left_out(self):
        st = self.stage()
        self.feed(st, range(24, 36))
        h, a = frame(36)
        h["wstart0"] += 12345  # as the first window after a start
        st.add(h, a, T0 + 36 + 12345 / SR, "p0", cc.sender_name(h["chain"]), DAY)
        st.flush()
        self.assertEqual(sorted(self.rows(st)), [(2, 3), (2, 7)])
        self.assertEqual(st.stats["offgrid"], 1)


class TestLeftOut(StageCase):
    def test_no_direction_and_below_the_horizon(self):
        st = self.stage()
        # 9 is below the horizon, 11 has no direction
        self.feed(st, range(24, 36), prns=(3, 9, 11))
        st.flush()
        rows = self.rows(st)
        # a block with nothing added is not written
        self.assertEqual(sorted(rows), [(2, 3)])
        self.assertEqual(st.stats["nodir"], 24)

    def test_a_pass_without_one_direction_says_so_on_a_line_of_its_own(self):
        st = self.stage()
        self.feed(st, range(24, 36), prns=(3, 9, 11))
        st.flush()
        self.assertNotIn("NO DIRECTIONS", st.summary())  # some windows were added: the one line only
        self.assertEqual(len(st.summary().splitlines()), 1)
        st = self.stage()
        self.feed(st, range(24, 36), prns=(9, 11))
        st.flush()
        lines = st.summary().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^phase stage: \d+ frames .* errors$")  # the line fleet_health reads, unchanged
        self.assertEqual(lines[1], "phase stage NO DIRECTIONS: 0 of 24 windows had a direction, no rows written")
        self.assertEqual(len(self.stage().summary().splitlines()), 1)  # no frames at all: nothing to say

    def test_elevation_floor(self):
        st = self.stage(el_min_deg=30.0)
        self.feed(st, range(24, 36))  # prn 7 is at 25 deg
        st.flush()
        self.assertEqual(sorted(self.rows(st)), [(2, 3)])

    def test_chain_without_a_system_is_skipped(self):
        st = self.stage()
        self.feed(st, range(24, 36), chain="cx19//gnss0_gw_1202_n2assemble")
        self.assertEqual(st.flush(), 0)
        self.assertEqual(st.stats["skipped"], 12)
        self.assertEqual(len(self.log), 1)


class TestReference(StageCase):
    def test_a_changed_model_gets_its_own_ref_id(self):
        st = self.stage()
        self.feed(st, range(24, 30))
        st.flush()
        st.close()
        other = {"l5": np.column_stack([MODEL.imag, MODEL.real])}
        st = gp.PhaseStage(h5py, self.d, POS, other, geometry, log=self.log.append)
        self.feed(st, range(30, 36))
        st.flush()
        st.close()
        (p,) = glob.glob(os.path.join(self.d, "phase12", "**", "*.h5"), recursive=True)
        with h5py.File(p, "r") as f:
            ids = f["rows/ref_id"][:]
            self.assertEqual(len(set(ids.tolist())), 2)
            self.assertEqual(
                sorted(f["ref"]), sorted(str(i) for i in set(ids.tolist()))
            )


class TestProvisional(StageCase):
    def test_rows_say_when_the_table_was_provisional(self):
        def early(day, sy, prn, t):
            return geometry(day, sy, prn, t) + (True,)

        for geom, want in ((geometry, 0), (early, 1)):
            shutil.rmtree(os.path.join(self.d, "phase12"), ignore_errors=True)
            st = self.stage(geom=geom)
            self.feed(st, range(24, 36))
            st.flush()
            st.close()
            (p,) = glob.glob(
                os.path.join(self.d, "phase12", "**", "*.h5"), recursive=True
            )
            with h5py.File(p, "r") as f:
                self.assertEqual(set(f["rows/provisional"][:].tolist()), {want})


class TestFailures(StageCase):
    def test_a_failing_geometry_never_raises(self):
        def broken(day, sy, prn, t):
            raise RuntimeError("no orbit archive")

        st = self.stage(geom=broken)
        self.feed(st, range(24, 36))
        self.assertEqual(st.flush(), 0)
        self.assertEqual(st.stats["errors"], 12)
        self.assertLessEqual(len(self.log), 5)


class TestInTheFold(unittest.TestCase):
    """cmd_compact with --phase-model: L0 unchanged, phase12 written beside it."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_phase-")
        self.raw = os.path.join(self.d, "raw")
        os.makedirs(self.raw)
        self.frames = {}
        self._iter, self._geom = cc.raw.iter_frames, gp.archive_geometry
        cc.raw.iter_frames = lambda path, want_arrays=True, expand=True: list(
            self.frames[os.path.basename(path)]
        )
        gp.archive_geometry = lambda: geometry
        self.model = os.path.join(self.d, "model.json")
        self.positions = os.path.join(self.d, "positions.json")
        with open(self.model, "w") as fh:
            json.dump({"bands": {k: v.tolist() for k, v in bands().items()}}, fh)
        with open(self.positions, "w") as fh:
            p = {str(i): POS[i].tolist() for i in range(N_DISH)}
            json.dump({"positions_by_dish": p}, fh)

    def tearDown(self):
        cc.raw.iter_frames, gp.archive_geometry = self._iter, self._geom
        shutil.rmtree(self.d, ignore_errors=True)

    def compact(self, out, **kw):
        args = Namespace(
            raw=self.raw,
            out=os.path.join(self.d, out),
            pointings=os.path.join(self.d, "no_pointings.yaml"),
            include_open=True,
            redo=False,
            batch=1,
            mtime_tol=60.0,
            newest_first=True,
            max_files=0,
            readers=1,
        )
        vars(args).update(kw)
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            cc.cmd_compact(args)
        return args.out

    def test_phase_files_beside_an_unchanged_l0(self):
        # one block over two raw files
        for k, (a, b) in enumerate(((24, 31), (31, 36))):
            name = "cube_%04d.raw" % k
            p = os.path.join(self.raw, name)
            with open(p, "wb") as fh:
                fh.write(b"\0" * 64)
            os.utime(p, (T0 + b, T0 + b))
            self.frames[name] = [frame(i) for i in range(a, b)]
        plain = self.compact("plain")
        staged = self.compact(
            "staged",
            phase_model=self.model,
            phase_positions=self.positions,
            phase_el_min=0.0,
        )
        self.assertEqual(
            glob.glob(os.path.join(plain, "phase12", "**"), recursive=True), []
        )

        def l0(root):
            (p,) = glob.glob(os.path.join(root, "l0", "**", "*.h5"), recursive=True)
            with h5py.File(p, "r") as f:
                return f["rows/idx"][:], f["rows/coh"][:]

        for x, y in zip(l0(plain), l0(staged)):
            np.testing.assert_array_equal(x, y)
        (p,) = glob.glob(os.path.join(staged, "phase12", "**", "*.h5"), recursive=True)
        self.assertTrue(
            p.endswith(os.path.join("cx19_gnss0_gps_l5_n2assemble", DAY + ".h5"))
        )
        with h5py.File(p, "r") as f:
            self.assertEqual(f.attrs["format"], "gnss_cube_phase")
            self.assertEqual(int(f["rows/nwin"][:].sum()), 24)  # 2 PRNs x 12 windows
            self.assertEqual(f["rows/csum"].shape[1:], (N_BIN, N_ELEM))
            (rid,) = set(f["rows/ref_id"][:].tolist())
            ref = f["ref"][str(rid)]
            np.testing.assert_allclose(ref["phasor"][:], np.conj(MODEL), atol=1e-6)
            np.testing.assert_allclose(ref["positions_enu_m"][:], POS)


class TestBadInputs(TestInTheFold):
    def test_missing_model_leaves_the_fold_running(self):
        p = os.path.join(self.raw, "cube_0000.raw")
        with open(p, "wb") as fh:
            fh.write(b"\0" * 64)
        os.utime(p, (T0 + 36, T0 + 36))
        self.frames["cube_0000.raw"] = [frame(i) for i in range(24, 36)]
        out = self.compact(
            "nomodel",
            phase_model=os.path.join(self.d, "absent.json"),
            phase_positions=self.positions,
            phase_el_min=0.0,
        )
        self.assertEqual(
            len(glob.glob(os.path.join(out, "l0", "**", "*.h5"), recursive=True)), 1
        )
        self.assertEqual(
            glob.glob(os.path.join(out, "phase12", "**"), recursive=True), []
        )


if __name__ == "__main__":
    unittest.main()
