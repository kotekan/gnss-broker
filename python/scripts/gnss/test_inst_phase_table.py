#!/usr/bin/env python3
"""Tests for inst_phase_table on a synthetic calibration.

    /home/kvand/gnss/venv/bin/python3 test_inst_phase_table.py

The table holds each input's instrumental phase with the geometry toward the calibrator taken
off, so carrying a vector between two channels by it gives the vector the instrument would have
measured there. Turned to another F-engine start it adds 2 pi f n Ts per input, and it refuses
a start whose steps are not measured.

The live table needs no measured start: it is turned by the steps that fit the trackers' element
models of the present start. The case replayed is 2026-12-19: two starts 20 min apart that were
never measured, then others whose pol_step was not set by hand.
"""
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elem_shared_ref  # noqa: E402
import fengine_steps  # noqa: E402
import inst_phase_table as ipt  # noqa: E402

N = 8
K = np.arange(4096, 4096 + 600)  # 1100.0-1217.0 MHz
F = (K + 1536) * ipt.CH_HZ


def synthetic_cal(rng):
    """Instrumental phase = a delay per input plus a slow ripple, times the geometric phase toward
    the calibrator at transit (dec 22 deg)."""
    pos = rng.uniform(-30, 30, (N, 3))
    pos[:, 2] = 0.0
    dec = math.radians(22.0)
    geo = pos @ ipt.enu(0.0, dec) / ipt.C
    tau = rng.uniform(-3e-9, 3e-9, N)
    ripple = np.radians(8.0) * np.sin(
        2 * np.pi * F[:, None] / 40e6 + rng.uniform(0, 6.3, N)
    )
    inst = 2 * np.pi * F[:, None] * tau[None, :] + ripple
    G = np.exp(1j * (inst + 2 * np.pi * np.outer(F, geo)))
    cal = {
        "G": G.astype(np.complex64),
        "ok_g": np.ones(G.shape, bool),
        "kept": np.ones((len(K), 2), bool),
        "k": K,
        "pos": pos,
        "dec": dec,
        "ha_on": 0.0,
        "t_tr": 1795600000.0,
    }
    return cal, inst


class TestTable(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(246)
        self.cal, self.inst = synthetic_cal(self.rng)
        self.d = tempfile.mkdtemp()
        self.frame0 = os.path.join(self.d, "frame0.json")
        with open(self.frame0, "w") as fh:
            json.dump([{"frame0_int": 1795500000}, {"frame0_int": 1795700000}], fh)
        self.tab = ipt.build(self.cal, self.frame0, 1100.0, 1217.0)

    def test_knots_and_start(self):
        self.assertEqual(self.tab["made_frame0"], 1795500000)
        df = np.diff(self.tab["fids"]) * ipt.CH_HZ / 1e6
        self.assertTrue((df >= ipt.KNOT_MHZ).all())

    def test_carry_gives_the_instrument_at_the_target(self):
        for src, dst in ((100, 160), (300, 120), (50, 550)):
            v = np.exp(1j * self.inst[src])
            got = ipt.carry(self.tab, v, int(K[src] + 1536), int(K[dst] + 1536))
            err = np.angle(got * np.exp(-1j * self.inst[dst]))
            err -= np.angle(np.mean(np.exp(1j * err)))
            self.assertLess(np.degrees(np.abs(err)).max(), 1.5)

    def test_turned_adds_the_steps(self):
        steps = [0, 4, -3, 0, 0, 1, 0, 0]
        table = {"adc_sample_ns": 0.3125, "n_inputs": N, "rows": []}
        fengine_steps.add_start(table, 1795500000, "a")
        fengine_steps.add_start(table, 1795700000, "b")
        with self.assertRaises(ValueError):
            ipt.turned(self.tab, table, 1795700000)
        table["rows"][-1]["steps"] = steps
        with self.assertRaises(ValueError):  # the pol_step is needed too
            ipt.turned(self.tab, table, 1795700000)
        table["rows"][-1]["pol_step"] = 2
        out = ipt.turned(self.tab, table, 1795700000)
        self.assertEqual(
            (out["made_frame0"], out["turned_from"]), (1795700000, 1795500000)
        )
        fid = out["fids"][10]
        want = [s + (2 if i >= N // 2 else 0) for i, s in enumerate(steps)]
        d = ipt.phase_at(out, fid) - ipt.phase_at(self.tab, fid)
        turn = 2 * np.pi * fid * ipt.CH_HZ * np.array(want) * 0.3125e-9
        self.assertLess(np.abs(np.angle(np.exp(1j * (d - turn)))).max(), 1e-3)


class TestLive(unittest.TestCase):
    """update_live on 128 inputs and the bands the fleet holds models for."""

    NI = 128
    MADE, FIRST, SECOND, NOW = 1797380148, 1797657914, 1797659131, 1797796781
    DARK = (5, 70)  # no signal in any band

    def setUp(self):
        self.rng = np.random.default_rng(1219)
        self.d = tempfile.mkdtemp()
        self.source = os.path.join(self.d, "current.json")
        self.live = ipt.live_path(self.source)
        self.freqs = elem_shared_ref.band_freqs()
        # Knots every 2 MHz under the bands, and two beside L1, as in the real table.
        self.fids = [f for f in range(6000, 6601, 10)] + [8061, 8071]
        delay = self.rng.uniform(-3e-9, 3e-9, self.NI)
        ph = 2 * np.pi * np.outer(np.array(self.fids) * ipt.CH_HZ, delay)
        ph += np.radians(10.0) * np.sin(
            np.array(self.fids)[:, None] / 60.0 + self.rng.uniform(0, 6.3, self.NI)
        )
        self.save_source(ph, self.MADE)
        # Each band's models carry a constant of their own per pol half: the fleet's pin.
        self.pin = {b: self.rng.uniform(-np.pi, np.pi, 2) for b in self.freqs}
        self.moved = np.zeros(self.NI, dtype=int)
        self.moved[0:8], self.moved[16:24], self.moved[40:43] = -5, -4, 8
        self.moved[64:70], self.moved[90:96], self.moved[110] = 4, 3, -11
        self.table = {"adc_sample_ns": 0.3125, "n_inputs": self.NI, "rows": []}
        for start in (self.MADE, self.FIRST, self.SECOND, self.NOW):
            fengine_steps.add_start(self.table, start, "utc")
        self.table["rows"][-1]["steps"] = [0] * self.NI  # pol_step null: set by hand

    def save_source(self, ph, made):
        tab = {
            "made_frame0": made,
            "adc_sample_ns": 0.3125,
            "n_inputs": self.NI,
            "fids": self.fids,
            "phase_deg": np.degrees(np.angle(np.exp(1j * ph))).round(3).tolist(),
            "t_tr_utc": "2026-12-16T07:54:50Z",
        }
        with open(self.source, "w") as fh:
            json.dump(tab, fh)
        self.tab = tab

    def models(self, steps, noise_deg=8.0, tab=None):
        """Each band's element models under a start `steps` samples after the table's."""
        out = {}
        for band, f in self.freqs.items():
            fid = f / ipt.CH_HZ
            if not self.fids[0] < fid < self.fids[-1]:
                continue
            ph = ipt.phase_at(tab or self.tab, fid)
            ph = ph + fengine_steps.phase(steps, f, 0.3125)
            ph += np.repeat(self.pin[band], self.NI // 2)
            ph += np.radians(noise_deg) * self.rng.standard_normal(self.NI)
            out[band] = np.exp(-1j * ph)
            out[band][list(self.DARK)] = np.nan
        return out

    def update(self, models, start=NOW, after=1000.0):
        return ipt.update_live(
            self.source, self.live, models, self.freqs, self.table, start, start + after
        )

    def steps(self):
        with open(self.live) as fh:
            return json.load(fh)["follow"]["steps"]

    def want(self, moved=None):
        """The steps with each half's zero at its largest group, None where no band reads."""
        moved = self.moved if moved is None else moved
        return [None if i in self.DARK else int(n) for i, n in enumerate(moved)]

    def test_a_table_over_starts_that_were_never_measured(self):
        with self.assertRaises(ValueError):
            ipt.turned(self.tab, self.table, self.NOW)
        lines, notes = self.update(self.models(self.moved))
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual(self.steps(), self.want())
        self.assertEqual(
            (out["made_frame0"], out["turned_from"]), (self.NOW, self.MADE)
        )
        fid = out["fids"][30]
        d = ipt.phase_at(out, fid) - ipt.phase_at(self.tab, fid)
        d -= 2 * np.pi * fid * ipt.CH_HZ * self.moved * 0.3125e-9
        d = np.delete(d, self.DARK)
        self.assertLess(np.abs(np.angle(np.exp(1j * d))).max(), 1e-3)
        q = out["follow"]["quality"]
        self.assertEqual((q["read"], q["within"]), ([63, 63], [63, 63]))
        self.assertLess(max(q["median_rms_deg"]), 12.0)
        self.assertEqual(len(notes), 1)
        # what the models cannot tell is said, from the first start the rows do not reach
        self.assertEqual(out["follow"]["pol_known_frame0"], self.MADE)
        self.assertEqual(len(lines), 1)
        self.assertIn("pol_step", lines[0])

    def test_a_step_common_to_all_inputs_does_not_matter(self):
        self.update(self.models(self.moved + 6))
        self.assertEqual(self.steps(), self.want())

    def test_the_rows_give_the_step_between_the_halves(self):
        """Where every start since the table is measured, the zeros and pol_step are theirs."""
        rows = np.array(self.moved)
        for r in self.table["rows"][1:]:
            r.update(steps=[0] * self.NI, pol_step=0)
        self.table["rows"][-1].update(steps=rows.tolist(), pol_step=7)
        lines, _ = self.update(self.models(self.moved))
        half = np.repeat([0, 7], self.NI // 2)
        want = [int(n) for n in self.moved + half]  # the rows read the dark inputs too
        self.assertEqual((self.steps(), lines), (want, []))
        with open(self.live) as fh:
            self.assertEqual(json.load(fh)["follow"]["pol_known_frame0"], self.NOW)

    def test_a_wrong_band_moves_no_step(self):
        m = self.models(self.moved)
        old = self.models(0 * self.moved)
        for band in ("qzss_l2c", "l2oc"):  # noise, and the phase of an earlier start
            m[band] = np.exp(1j * self.rng.uniform(-np.pi, np.pi, self.NI))
        m["cs1176"] = old["cs1176"]
        self.update(m)
        self.assertEqual(self.steps(), self.want())
        with open(self.live) as fh:
            out = json.load(fh)["follow"]["quality"]["bands_out"]
        for half in out:
            self.assertLessEqual({"qzss_l2c", "l2oc"}, set(half))

    def test_steps_eight_samples_apart(self):
        """8 samples is one cycle at 400 MHz. An input with noise between two such steps takes
        the one most passes are sure of, whichever the first pass read."""
        i = 41
        wrong = np.array(self.moved)
        wrong[i] = 0
        self.update(self.models(wrong))
        self.assertEqual(self.steps()[i], 0)
        for k in range(1, 4):
            self.update(self.models(self.moved), after=1000.0 + 300 * k)
        self.assertEqual(self.steps(), self.want())

    def test_a_new_start_never_gets_the_old_live_table(self):
        self.update(self.models(0 * self.moved), start=self.SECOND)
        self.assertIsNotNone(ipt.load_live(self.live, self.SECOND))
        self.assertIsNone(ipt.load_live(self.live, self.NOW))
        # no models under the new start yet: no table, and the old one is still not offered
        lines, _ = self.update({}, after=300.0)
        self.assertIn("no instrumental phase table", lines[0])
        self.assertIsNone(ipt.load_live(self.live, self.NOW))
        self.update(self.models(self.moved))
        self.assertEqual(self.steps(), self.want())

    def test_models_that_still_hold_the_old_phase(self):
        """They fit the last start's steps perfectly. Not one input moved: not believed until
        STILL_S, long after the models have forgotten."""
        before = np.zeros(self.NI, dtype=int)
        before[10:14] = 3
        self.update(self.models(before), start=self.SECOND)
        lines, _ = self.update(self.models(before))
        self.assertIn("no input has moved", lines[0])
        self.assertIsNone(ipt.load_live(self.live, self.NOW))
        self.update(self.models(before), after=ipt.STILL_S)
        self.assertEqual(self.steps(), self.want(before))

    def test_an_input_not_read_now_keeps_its_last_step(self):
        self.update(self.models(self.moved), start=self.SECOND)
        now = np.array(self.moved)
        now[30:33] = 2
        m = self.models(now)
        for v in m.values():
            v[17] = np.nan
        self.update(m)
        self.assertEqual(self.steps(), self.want(now))

    def test_models_that_leave_the_table_under_the_same_start(self):
        self.update(self.models(self.moved))
        now = np.array(self.moved)
        now[24:56], now[70:100] = 6, -7
        lines, _ = self.update(self.models(now), after=2000.0)
        self.assertIn("fitted again", lines[0])
        out = ipt.load_live(self.live, self.NOW)["follow"]
        self.assertEqual((out["checked"], out["poor"]), (self.NOW + 2000.0, ""))
        d = np.array(out["steps"], dtype=float) - now
        for half in (d[:64], d[64:]):
            self.assertEqual(len(set(half[np.isfinite(half)])), 1)

    def test_models_that_no_table_fits_are_reported_and_the_table_stays(self):
        self.update(self.models(self.moved))
        lines, _ = self.update(self.models(self.moved, noise_deg=90.0), after=2000.0)
        self.assertIn("do not follow", lines[0])
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual(out["follow"]["steps"], self.want())
        self.assertEqual(out["follow"]["checked"], self.NOW + 1000.0)
        self.assertIn("follow it", out["follow"]["poor"])
        self.update(self.models(self.moved), after=2300.0)
        out = ipt.load_live(self.live, self.NOW)["follow"]
        self.assertEqual((out["checked"], out["poor"]), (self.NOW + 2300.0, ""))

    def test_two_bands_are_too_few(self):
        """A boresight transit freezes all but the GLONASS bands."""
        m = {b: v for b, v in self.models(self.moved).items() if b in ("l2of", "l3oc")}
        lines, _ = self.update(m)
        self.assertIn("2 bands", lines[0])
        self.assertFalse(os.path.exists(self.live))
        self.update(self.models(self.moved))
        with open(self.live) as fh:
            was = fh.read()
        with self.assertRaises(ValueError):
            self.update(m, after=2000.0)
        with open(self.live) as fh:
            self.assertEqual(fh.read(), was)

    def test_a_new_calibration_replaces_the_source(self):
        self.update(self.models(self.moved))
        ph = np.radians(np.array(self.tab["phase_deg"]))
        ph += np.pi * np.array(self.fids)[:, None] * ipt.CH_HZ * 1e-9
        good = self.models(self.moved)
        # one that the models do not follow is reported and not taken
        self.save_source(self.rng.uniform(-np.pi, np.pi, ph.shape), self.NOW)
        lines, _ = self.update(good, after=1300.0)
        self.assertIn("is not used", lines[0])
        self.assertEqual(self.steps(), self.want())
        # one made under the present start is taken as it is
        turn = [
            fengine_steps.phase(self.moved, k * ipt.CH_HZ, 0.3125) for k in self.fids
        ]
        self.save_source(ph + np.array(turn), self.NOW)
        lines, notes = self.update(good, after=1600.0)
        self.assertEqual((lines, len(notes)), ([], 1))
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual(out["follow"]["steps"], [0] * self.NI)
        d = np.array(out["phase_deg"]) - np.array(self.tab["phase_deg"])
        self.assertLess(np.abs(d).max(), 0.01)
        self.assertEqual(out["follow"]["pol_known_frame0"], self.NOW)


if __name__ == "__main__":
    unittest.main(verbosity=2)
