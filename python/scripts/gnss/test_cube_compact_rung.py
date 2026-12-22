#!/usr/bin/env python3
"""Tests for gnss_cube_compact.py rung: a rung file exists only once it is complete.

    /home/kvand/gnss/venv/bin/python test_cube_compact_rung.py

cubecompact_loop.sh decides whether a day's rungs are done by counting the rung files that
exist, so a cut that dies mid-file must leave no file under the rung's name. Needs h5py, so it
runs in venv, not venv-ft.
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from argparse import Namespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_cube_compact as cc  # noqa: E402
from test_cube_compact import T0, frame  # noqa: E402

import h5py  # noqa: E402
import numpy as np  # noqa: E402

N_WIN = 30  # windows in the L0 file: blocks 0, 1 and 2 of a rung12


class TestRungWrite(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_compact_rung-")
        day = cc.utc_day(T0)
        rel = os.path.join("unknown", cc.sender_name(frame(0)[0]["chain"]), day + ".h5")
        self.l0 = os.path.join(self.d, "l0", rel)
        self.dst = os.path.join(self.d, "rung12", rel)
        lf = cc.L0File(h5py, self.l0, frame(0)[0], T0, "frame", "unknown", day)
        for i in range(N_WIN):
            h, a = frame(i)
            lf.add(h, a, cc.frame_utc(h, T0))
        lf.flush(["a.raw"])
        lf.close()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def rung(self, n=(12,), skip_done=False):
        args = Namespace(
            files=[self.l0],
            n=list(n),
            out=self.d,
            l0_root=self.d,
            skip_done=skip_done,
            max_read_mbps=0.0,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            cc.cmd_rung(args)

    def test_complete_cut(self):
        # The control: an uninterrupted cut leaves the rung, with one row per (block, slot).
        self.rung()
        with h5py.File(self.dst, "r") as g:
            self.assertEqual(g["rows/blk"].shape[0], 3 * 2)
            self.assertEqual(g["blk/n_win_present"][:].tolist(), [12, 12, 6])

    def test_cut_killed_mid_file_leaves_no_rung(self):
        orig = h5py.Group.create_dataset
        calls = []

        def dies_partway(group, *args, **kw):
            calls.append(args[0] if args else kw.get("name"))
            if len(calls) == 4:
                raise OSError("killed mid-file")
            return orig(group, *args, **kw)

        h5py.Group.create_dataset = dies_partway
        try:
            with self.assertRaises(OSError):
                self.rung()
        finally:
            h5py.Group.create_dataset = orig
        self.assertFalse(
            os.path.exists(self.dst), "a partial rung file exists under its real name"
        )

    def test_sums_are_the_add_at_sums(self):
        # The cut sums each (block, slot, prn) group in file order; np.add.at in row order is
        # the reference, and the two agree bit for bit.
        self.rung(n=(12, 60))
        with h5py.File(self.l0, "r") as f:
            rows = {k: f["rows/" + k][:] for k in f["rows"]}
        with h5py.File(self.dst, "r") as g:
            ref = int(g.attrs["ref_elem"])
        for n in (12, 60):
            key = np.stack([rows["idx"] // n, rows["slot"], rows["prn"]], axis=1)
            uk, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.ravel()
            want = {}
            for k in ("w", "energy", "incoh"):
                want[k] = np.zeros((len(uk),) + rows[k].shape[1:])
                np.add.at(want[k], inv, rows[k].astype(np.float64))
            c = rows["coh"].astype(np.complex128)
            want["cohpow"] = np.zeros(want["incoh"].shape)
            np.add.at(want["cohpow"], inv, c.real ** 2 + c.imag ** 2)
            want["cohref"] = np.zeros(c.shape[1:], np.complex128)[None].repeat(
                len(uk), 0
            )
            np.add.at(want["cohref"], inv, c * np.conj(c[:, :, ref : ref + 1]))
            dst = self.dst.replace("rung12", "rung%d" % n)
            with h5py.File(dst, "r") as g:
                self.assertEqual(g["rows/blk"][:].tolist(), uk[:, 0].tolist())
                for k, v in want.items():
                    got = g["rows/" + k][:]
                    self.assertTrue(
                        np.array_equal(got, v.astype(got.dtype)), "%s rung%d" % (k, n)
                    )

    def test_the_reference_and_the_mean_time_are_recorded(self):
        self.rung()
        with h5py.File(self.dst, "r") as g:
            a = g.attrs
            self.assertIn("rung_reference", a["ref_rule"])
            self.assertEqual(len(a["ref_k_all"]), a["n_elem"])
            self.assertEqual(len(a["ref_q_all"]), a["n_elem"])
            k_all = a["ref_k_all"]
            self.assertAlmostEqual(float(a["ref_k"]), float(k_all[a["ref_elem"]]))
            self.assertEqual((int(a["ref_weak"]), len(a["ref_low"])), (0, 0))
            t0, t1, tm = (g["rows/" + k][:] for k in ("utc0", "utc1", "utc_mean"))
            self.assertTrue(np.allclose(tm, (t0 + t1) / 2, atol=1e-6))  # whole blocks

    def test_one_read_cuts_both_rungs(self):
        self.rung(n=(12, 60))
        with h5py.File(self.dst.replace("rung12", "rung60"), "r") as g:
            self.assertEqual(g.attrs["rung_n"], 60)
            self.assertEqual(g["blk/n_win_present"][:].tolist(), [N_WIN])

    def test_skip_done_skips_only_a_rung_newer_than_its_l0(self):
        self.rung()
        os.utime(self.dst, (1e9, 1e9))
        self.rung(skip_done=True)
        self.assertNotEqual(os.path.getmtime(self.dst), 1e9, "an older rung was skipped")
        t = os.path.getmtime(self.l0)
        os.utime(self.dst, (t + 1, t + 1))
        self.rung(skip_done=True)
        self.assertEqual(os.path.getmtime(self.dst), t + 1, "a newer rung was re-cut")


def ref_rows(dead=(0, 5), burst=5, n_blk=40, signal=3.0, seed=0, nb=3, ne=16):
    """L0 rows of one satellite, 12 windows a block. Every input sees the signal with its own
    phase and the window's common phase; the dead inputs see noise only, and one of them has
    rare windows of very large power (a dish pointed at a passing satellite)."""
    rng = np.random.default_rng(seed)
    R = n_blk * 12
    noise = rng.standard_normal((R, nb, ne)) + 1j * rng.standard_normal((R, nb, ne))
    amp = np.full(ne, signal)
    amp[list(dead)] = 0.0
    common = np.exp(2j * np.pi * rng.random(R))
    coh = amp * np.exp(2j * np.pi * rng.random(ne)) * common[:, None, None]
    coh = coh + noise / np.sqrt(2)
    hot = rng.random(R) < 0.02
    coh[hot, :, burst] += 300.0 * common[hot, None]
    return dict(
        idx=np.arange(R),
        slot=np.zeros(R, np.int64),
        prn=np.full(R, 7, np.int64),
        coh=coh.astype(np.complex64),
        incoh=(np.abs(coh) ** 2 + 1).astype(np.float32),
    )


class TestReference(unittest.TestCase):
    def test_a_dead_input_with_bursts_wins_the_power_and_loses_the_reference(self):
        rows = ref_rows()
        brightest = int(np.argmax(rows["incoh"].sum(axis=(0, 1))))
        self.assertEqual(brightest, 5)  # what the old rule took
        ref, K, info = cc.rung_reference(rows)
        self.assertEqual(ref, 1)  # the first input with the signal: 0 is dead too
        self.assertEqual(info["low"].tolist(), [0, 5])
        self.assertFalse(info["weak"])
        self.assertGreater(K[1] - info["floor"], 0.4)
        self.assertLess(max(K[0], K[5]) - info["floor"], 0.05)

    def test_the_reference_is_the_same_input_from_file_to_file(self):
        refs = {cc.rung_reference(ref_rows(seed=s))[0] for s in range(1, 7)}
        self.assertEqual(refs, {1})

    def test_no_input_standing_out_is_flagged_not_hidden(self):
        ref, K, info = cc.rung_reference(ref_rows(signal=0.0, burst=5))
        self.assertTrue(info["weak"])
        self.assertLess(K.max() - info["floor"], cc.REF_WEAK)

    def test_an_input_that_gains_the_signal_in_the_day_is_not_the_reference(self):
        # dish 34 on 2026-12-17: nothing in the morning, the brightest input by the evening
        rows = ref_rows(dead=(5,), burst=5, n_blk=80)
        late = rows["idx"] >= 30 * 12
        rng = np.random.default_rng(3)
        common = rows["coh"][late][:, :, 1:2] / np.abs(rows["coh"][late][:, :, 1:2])
        rows["coh"][late, :, 0] = (20.0 * common[:, :, 0]).astype(np.complex64)
        rows["coh"][~late, :, 0] = (
            rng.standard_normal((int((~late).sum()), 3))
            + 1j * rng.standard_normal((int((~late).sum()), 3))
        ).astype(np.complex64)
        ref, K, info = cc.rung_reference(rows)
        # over the whole file it has the signal, and the old rule's power
        self.assertGreater(K[0] - info["floor"], 0.3)
        self.assertEqual(ref, 1)
        self.assertEqual(info["low"].tolist(), [0, 5])
        self.assertFalse(info["weak"])

    def many(self, signal):
        return [
            cc.rung_reference(ref_rows(signal=signal, n_blk=160, seed=s))
            for s in range(6)
        ]

    def test_a_faint_chain_is_weak_and_still_keeps_one_reference(self):
        # the signal in one window of one input is under the noise: the stretches cannot be
        # judged, the whole sample can, and the reference must not wander from file to file
        for signal in (0.45, 0.5, 0.6):
            out = self.many(signal)
            self.assertEqual({ref for ref, _, _ in out}, {1}, signal)
            self.assertTrue(all(i["weak"] and not len(i["low"]) for _, _, i in out))
            self.assertTrue(all(0 < i["level"] < cc.REF_WEAK for _, _, i in out))

    def test_a_chain_just_over_the_weak_level_names_exactly_the_dead_inputs(self):
        for signal in (0.8, 1.0):
            out = self.many(signal)
            self.assertEqual({ref for ref, _, _ in out}, {1}, signal)
            self.assertEqual({tuple(i["low"].tolist()) for _, _, i in out}, {(0, 5)})
            self.assertFalse(any(i["weak"] for _, _, i in out))

    def test_a_file_with_no_block_to_judge_by_keeps_the_brightest(self):
        rows = ref_rows(n_blk=3)
        rows["idx"] = rows["idx"] * 12  # one window per block
        ref, K, info = cc.rung_reference(rows)
        self.assertEqual((info["blocks"], info["weak"]), (0, True))
        self.assertEqual(ref, int(np.argmax(rows["incoh"].sum(axis=(0, 1)))))

    def test_the_mean_time_is_of_the_windows_present(self):
        rows = ref_rows(n_blk=1)
        keep = np.array([0, 1, 5])
        rows = {k: v[keep] for k, v in rows.items()}
        R = len(keep)
        rows.update(
            n_rec=np.ones(R, np.int64),
            n_reanchor=np.zeros(R, np.int64),
            w=np.ones(R),
            energy=np.ones(R),
            utc=T0 + keep.astype(float),
        )
        _, out = cc.rung_rows([12], rows, 1)[12]
        self.assertEqual(out["n_win"].tolist(), [3])
        self.assertAlmostEqual(out["utc_mean"][0], T0 + 2.0, places=5)
        mid = (out["utc0"][0] + out["utc1"][0]) / 2
        self.assertAlmostEqual(mid, T0 + 2.5, places=5)


class TestRefcheck(unittest.TestCase):
    """refcheck reads attrs only, so the rung files here hold nothing else."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_refcheck-")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def rung(self, sender, day, ref, low=None, weak=0):
        p = os.path.join(self.d, "rung12", "p0", sender, day + ".h5")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with h5py.File(p, "w") as g:
            g.attrs["ref_elem"] = ref
            if low is not None:  # cut by rung_reference
                g.attrs["ref_rule"] = "rung_reference"
                g.attrs["ref_low"] = np.array(low, np.int16)
                g.attrs["ref_weak"] = weak

    def check(self, day, **kw):
        a = dict(day=day, n=12, out=self.d, prev=None, low=[], show=8, json=None)
        a.update(kw)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                cc.cmd_refcheck(Namespace(**a))
                code = 0
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_a_day_cut_by_the_new_rule_is_ok(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[5, 9])
        code, text = self.check("20261222")
        self.assertEqual(code, 0)
        self.assertIn("OK", text)
        self.assertIn("low inputs [5, 9]", text)

    def test_an_old_file_against_a_low_input_is_raised(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[5, 9])
        # two files cut by the old rule: one against a dish without signal, one a live input
        self.rung("d", "20261222", 5)
        self.rung("e", "20261222", 3)
        js = os.path.join(self.d, "refcheck.json")
        code, text = self.check("20261222", json=js)
        self.assertEqual(code, 1)
        self.assertIn("ATTENTION", text)
        self.assertIn("1 old-rule files have cohref against a low input", text)
        with open(js) as f:
            st = json.load(f)
        self.assertEqual((st["ok"], len(st["bad"]), st["old_rule"]), (False, 1, 2))

    def test_a_file_cut_by_the_new_rule_is_never_told_to_re_cut(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[5, 9])
        self.rung("faint", "20261222", 5, low=[], weak=1)  # its pick is a dead dish
        self.rung("odd", "20261222", 9, low=[5])  # dish 9 serves this chain
        code, text = self.check("20261222")
        self.assertEqual(code, 0)
        self.assertIn("OK", text)
        self.assertIn("1 weak", text)

    def test_a_day_of_old_files_is_judged_by_the_list_given(self):
        self.rung("a", "20261217", 34)
        self.rung("b", "20261217", 54)
        code, text = self.check("20261217")
        self.assertEqual(code, 1)  # nothing to judge by is not OK
        self.assertIn("no file can judge the inputs", text)
        code, text = self.check("20261217", low=[1, 23, 34])
        self.assertEqual(code, 1)
        self.assertIn("from --low", text)
        self.assertIn("1 old-rule files have cohref against a low input", text)
        self.assertEqual(self.check("20261217", low=[1, 23])[0], 0)

    def test_a_day_without_files_is_not_ok(self):
        code, text = self.check("20200101")
        self.assertEqual(code, 1)
        self.assertIn("ATTENTION", text)
        self.assertIn("no rung file for the day", text)

    def test_a_day_of_weak_files_is_not_ok_and_asks_for_no_re_cut(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[], weak=1)
        code, text = self.check("20261222")
        self.assertEqual(code, 1)
        self.assertIn("no file can judge the inputs", text)
        self.assertIn("3 of the 3 new-rule files are weak", text)
        self.assertNotIn("re-cut them", text)

    def test_most_files_weak_is_raised_even_when_some_can_judge(self):
        self.rung("a", "20261222", 0, low=[5])
        for s in ("b", "c", "d"):
            self.rung(s, "20261222", 0, low=[], weak=1)
        code, text = self.check("20261222")
        self.assertEqual(code, 1)
        self.assertIn("3 of the 4 new-rule files are weak", text)

    def test_one_weak_chain_does_not_name_the_fleet_s_dead_dishes(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[5])
        self.rung("w", "20261222", 0, low=list(range(1, 16)), weak=1)
        code, text = self.check("20261222")
        self.assertEqual(code, 0)
        self.assertIn("low inputs [5]", text)

    def test_a_dish_that_lost_the_signal_since_yesterday_is_raised(self):
        for s in ("a", "b", "c"):
            self.rung(s, "20261222", 0, low=[5])
            self.rung(s, "20261223", 0, low=[5, 9])
        code, text = self.check("20261223", prev="20261222")
        self.assertEqual(code, 1)
        self.assertIn("lost [9], back []", text)


EPOCH_B = T0 + 5000.0  # a second F-engine start, 5000 s after the first


class TestTwoStarts(unittest.TestCase):
    """idx counts windows since the F-engine start. A day with two starts holds windows with
    the same idx hours apart (20261219: 46 % of the day's windows): here idx 6..23 occurs in
    both epochs. Neither a rung block nor a row's time may come from idx alone."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="test_cube_compact_rung2-")
        day = cc.utc_day(T0)
        rel = os.path.join("unknown", cc.sender_name(frame(0)[0]["chain"]), day + ".h5")
        self.l0 = os.path.join(self.d, "l0", rel)
        self.dst = os.path.join(self.d, "rung12", rel)
        self.want_utc = []  # each L0 row's own window UTC, in file order
        # one raw file per epoch, as the compactor meets them: the file is opened on each utc0
        for src, utc0, idxs in (
            ("a.raw", T0, range(0, 24)),
            ("b.raw", EPOCH_B, range(6, 30)),
        ):
            lf = cc.L0File(h5py, self.l0, frame(0)[0], utc0, "frame", "unknown", day)
            for i in idxs:
                h, a = frame(i, utc0=utc0)
                a["incoh"] = a["incoh"] * (1.0 if utc0 == T0 else 100.0)
                lf.add(h, a, cc.frame_utc(h, utc0))
                # two live slots per window
                self.want_utc += [cc.frame_utc(h, utc0)] * 2
            lf.flush([src])
            lf.close()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def rung(self):
        args = Namespace(
            files=[self.l0],
            n=[12],
            out=self.d,
            l0_root=self.d,
            skip_done=False,
            max_read_mbps=0.0,
        )
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cc.cmd_rung(args)
        return out.getvalue()

    def test_blocks_of_two_epochs_stay_apart(self):
        self.rung()
        with h5py.File(self.dst, "r") as g:
            r = {k: g["rows/" + k][:] for k in g["rows"]}
            blk = {k: g["blk/" + k][:] for k in g["blk"]}
        # epoch A: blocks 0, 1 whole; epoch B: block 0 has idx 6..11, block 1 whole, block 2
        # has idx 24..29. Two slots each.
        rows = list(zip(r["fe_utc0"].tolist(), r["blk"].tolist(), r["n_win"].tolist()))
        want = [
            (T0, 0, 12),
            (T0, 1, 12),
            (EPOCH_B, 0, 6),
            (EPOCH_B, 1, 12),
            (EPOCH_B, 2, 6),
        ]
        self.assertEqual(rows, [w for w in want for _ in range(2)])
        self.assertLessEqual(int(r["n_win"].max()), 12)
        np.testing.assert_array_equal(
            r["utc0"][::2], [T0, T0 + 12, EPOCH_B + 6, EPOCH_B + 12, EPOCH_B + 24]
        )
        np.testing.assert_array_equal(
            r["utc1"][::2], [T0 + 11, T0 + 23, EPOCH_B + 11, EPOCH_B + 23, EPOCH_B + 29]
        )
        # the sums hold one epoch's windows only: incoh is 1 per window in A, 100 in B
        np.testing.assert_array_equal(
            r["incoh"][::2, 0, 0], [12.0, 12.0, 600.0, 1200.0, 600.0]
        )
        self.assertEqual(blk["blk"].tolist(), [0, 1, 0, 1, 2])
        self.assertEqual(blk["fe_utc0"].tolist(), [T0, T0, EPOCH_B, EPOCH_B, EPOCH_B])
        self.assertEqual(blk["n_win_present"].tolist(), [12, 12, 6, 12, 6])

    def test_beam_cube_reads_each_row_at_its_own_window(self):
        import gnss_beam_cube as bc

        _, t, prn, P = bc._h5_rows(self.l0)
        np.testing.assert_array_equal(t, self.want_utc)
        # and the power goes with it: epoch B's rows are the 100x ones
        np.testing.assert_array_equal(P[:, 0, 0] == 100.0, np.asarray(t) >= EPOCH_B)

    def test_rows_out_of_step_with_the_window_table_are_refused(self):
        # Without win/n_live the rows can only be matched by idx value, which is ambiguous here.
        with h5py.File(self.l0, "a") as f:
            del f["win/n_live"]
        self.assertIn("name more than one window: not written", self.rung())
        self.assertFalse(os.path.exists(self.dst))
        import gnss_beam_cube as bc

        with self.assertRaises(SystemExit):
            bc._h5_rows(self.l0)


class TestRowWindows(unittest.TestCase):
    def test_by_position_when_the_rows_follow_the_table(self):
        pos = cc.raw.l0_row_windows([5, 6, 5], [1, 1, 2], [5, 6, 5, 5])
        self.assertEqual(pos.tolist(), [0, 1, 2, 2])

    def test_by_value_when_they_do_not_and_every_idx_is_one_window(self):
        self.assertEqual(
            cc.raw.l0_row_windows([5, 6, 7], None, [7, 5, 5, 6]).tolist(), [2, 0, 0, 1]
        )
        self.assertEqual(
            cc.raw.l0_row_windows([7, 5, 6], [1, 1, 1], [7, 5, 5, 6]).tolist(),
            [0, 1, 1, 2],
        )

    def test_refuses_what_it_cannot_time(self):
        with self.assertRaises(ValueError):
            cc.raw.l0_row_windows([5, 6, 5], None, [5, 6, 5])
        with self.assertRaises(ValueError):
            cc.raw.l0_row_windows([5, 6, 7], None, [5, 9])


if __name__ == "__main__":
    unittest.main()
