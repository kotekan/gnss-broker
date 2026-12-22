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

    def save_source(self, ph, made=MADE):
        deg = np.degrees(np.angle(np.exp(1j * ph))).round(3).tolist()
        tab = {
            "made_frame0": made,
            "adc_sample_ns": 0.3125,
            "n_inputs": self.NI,
            "fids": self.fids,
            "phase_deg": [[None if p != p else p for p in row] for row in deg],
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

    def update(self, models, start=NOW, after=3000.0):
        """One pass, by default at a time when a start is believed though nothing moved."""
        return ipt.update_live(
            self.source, self.live, models, self.freqs, self.table, start, start + after
        )

    def votes(self, i):
        """The steps the passes kept were sure of for input i."""
        return ipt._votes(self.follow()["passes"], self.NI)[i]

    def passes(self, n, moved, first=3000.0, **kw):
        """`n` passes 5 min apart from models at `moved`; the lines of each."""
        return [
            self.update(self.models(moved), after=first + 300.0 * k, **kw)[0]
            for k in range(n)
        ]

    def follow(self):
        with open(self.live) as fh:
            return json.load(fh)["follow"]

    def steps(self):
        return self.follow()["steps"]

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
        self.passes(1, wrong)
        self.assertEqual(self.steps()[i], 0)
        self.passes(3, self.moved, 3300.0)
        self.assertEqual(self.steps(), self.want())
        self.passes(1, wrong, 4200.0)
        self.assertEqual(self.steps(), self.want())

    def test_inputs_that_move_under_one_start(self):
        """The frame0 file missed a start (12-19 17:13:57Z: 48-51 by -8, 54-55 by +8). However
        long the table has been up, the passes before the start do not hold the old steps for
        more than half an hour, and a line says at once which inputs moved."""
        self.passes(1, self.moved)
        with open(self.live) as fh:  # that pass, 30 times over
            live = json.load(fh)
        (t, since, steps), = live["follow"]["passes"]
        live["follow"]["passes"] = [[t + 300.0 * k, since, steps] for k in range(30)]
        with open(self.live, "w") as fh:
            json.dump(live, fh)
        now = np.array(self.moved)
        now[48:52], now[54:56] = -8, 8
        self.assertEqual(self.follow()["moved"], {})
        at = 3000.0 + 30 * 300
        lines = self.passes(1, now, at)
        self.assertEqual(len(self.follow()["passes"]), 2 * ipt.VOTES)
        self.assertEqual(len(self.votes(48)), ipt.VOTES)
        self.assertIn("inputs 48, 49, 50, 51, 54, 55 changed their step", lines[0][0])
        self.passes(ipt.VOTES // 2 - 1, now, at + 300)
        self.assertEqual(self.steps(), self.want(now))
        # the line is gone after a pass or two; which inputs and when stays in the table
        self.assertEqual(self.passes(1, now, at + 7200)[0][1:], [])
        moved = self.follow()["moved"]
        self.assertEqual(set(moved), {"48", "49", "50", "51", "54", "55"})
        self.assertLessEqual(max(moved.values()), self.NOW + at + 600)
        # until the next start
        fengine_steps.add_start(self.table, self.NOW + 86400, "utc")
        self.update(self.models(self.moved), start=self.NOW + 86400)
        self.assertEqual(self.follow()["moved"], {})

    def test_one_input_that_changes_its_step_is_no_new_start(self):
        self.passes(4, self.moved)
        now = np.array(self.moved)
        now[41] = 0
        for lines in self.passes(2, now, 4200.0):
            self.assertFalse([x for x in lines if "changed their step" in x])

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
        self.passes(4, before, start=self.SECOND)
        lines, _ = self.update(self.models(before), after=1000.0)
        self.assertIn("no input is seen to have moved", lines[0])
        self.assertIsNone(ipt.load_live(self.live, self.NOW))
        self.update(self.models(before), after=ipt.STILL_S)
        self.assertEqual(self.steps(), self.want(before))

    def test_an_input_with_noise_is_no_sign_of_a_start(self):
        """Input 41 has gone back and forth between two steps 8 apart, 43 is as quiet as the
        others: neither alone shows that the models have learned the new start, two quiet ones
        do."""
        flips = np.array(self.moved)
        flips[41] = 0
        for k, moved in enumerate((self.moved, self.moved, flips, self.moved)):
            self.passes(1, moved, 3000.0 + 300 * k, start=self.SECOND)
        both = np.array(flips)
        both[43] = 1
        for moved in (flips, both):
            lines, _ = self.update(self.models(moved), after=1000.0)
            self.assertIn("no input is seen to have moved", lines[0])
            self.assertIsNone(ipt.load_live(self.live, self.NOW))
        now = np.array(self.moved)
        now[44:46] = 1  # as at 2026-12-20 19:59:41Z
        self.update(self.models(now), after=1000.0)
        self.assertEqual(self.steps(), self.want(now))

    def test_a_first_table_waits_too(self):
        """With no table from before the start there is nothing to see a move against."""
        lines, _ = self.update(self.models(self.moved), after=1000.0)
        self.assertIn("no input is seen to have moved", lines[0])
        self.assertFalse(os.path.exists(self.live))

    def test_a_source_of_the_last_start_knows_what_moved(self):
        """A calibration made under the last start has the steps 0 there, but its passes are
        voted on like any other's, so the next start need not wait."""
        self.save_source(np.radians(self.tab["phase_deg"]), self.SECOND)
        self.passes(3, 0 * self.moved, start=self.SECOND)
        self.assertEqual(self.steps(), [0] * self.NI)
        self.assertEqual(self.votes(44), [0, 0, 0])
        self.update(self.models(self.moved), after=1000.0)
        self.assertEqual(self.steps(), self.want())

    def test_a_start_the_frame0_file_shows_late(self):
        """The file shows a start 3-14 min after it. By then a pass has read models that hold
        half of the old phase and half of the new, or already the new one, and the table was
        fitted to them under the old start, or to models in motion by steps that nobody took
        (odd). The new start's table still comes with the first pass that is AFTER_START_S past
        it: what moved is seen against the passes before it."""
        before = np.zeros(self.NI, dtype=int)
        before[10:14] = 3
        now = np.array(before)
        now[24:56], now[70:100] = 6, -7
        old, new = self.models(before), self.models(now)
        both = {b: old[b] / abs(old[b]) + new[b] / abs(new[b]) for b in old}
        odd = 3 * ((np.arange(self.NI) + 1) // 2 % 2)
        odd[60:64] = odd[124:] = 0
        odd = self.models(before + odd)
        early = self.NOW - self.SECOND  # the new start, by the old one's clock
        for between in (both, new, odd):
            self.passes(4, before, early - 1300.0, start=self.SECOND)
            self.update(between, start=self.SECOND, after=early + 300.0)
            self.update(between, start=self.SECOND, after=early + 600.0)
            self.assertIsNone(ipt.load_live(self.live, self.NOW))
            self.update(new, after=1000.0)
            self.assertIsNotNone(ipt.load_live(self.live, self.NOW))
            d = np.array(self.steps(), dtype=float) - now
            for half in (d[:64], d[64:]):
                self.assertEqual(len(set(half[np.isfinite(half)])), 1)
            os.remove(self.live)

    def test_a_late_start_still_needs_a_move(self):
        """The same, but the models have learned nothing of the new start."""
        early = self.NOW - self.SECOND
        self.passes(6, self.moved, early - 1300.0, start=self.SECOND)
        lines, _ = self.update(self.models(self.moved), after=1000.0)
        self.assertIn("no input is seen to have moved", lines[0])

    def test_a_table_first_shown_long_after_the_start(self):
        """The frame0 file shows a start hours late: no pass from before it is kept, and the
        table was fitted to the new start under the old one's name. It goes on."""
        early = self.NOW - self.SECOND
        now = np.array(self.moved)
        now[24:56], now[70:100] = 6, -7
        self.passes(1, self.moved, early - 300.0, start=self.SECOND)
        self.passes(2 * ipt.VOTES, now, early + 900.0, start=self.SECOND)
        lines, _ = self.update(self.models(now), after=900.0 + 600.0 * ipt.VOTES)
        self.assertFalse([x for x in lines if "no instrumental" in x])
        self.assertIsNotNone(ipt.load_live(self.live, self.NOW))

    def test_an_input_not_read_since_the_start_has_no_phase(self):
        """Its step is one of the start before. It gets a phase with the first pass that reads
        it, and keeps it when a later one does not."""
        self.update(self.models(self.moved), start=self.SECOND)
        now = np.array(self.moved)
        now[16:24] = 2
        less = self.models(now)
        for v in less.values():
            v[17:20] = np.nan
        self.update(less)
        want = self.want(now)
        self.assertEqual(self.steps(), want[:17] + [None] * 3 + want[20:])
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual({p for row in out["phase_deg"] for p in row[17:20]}, {None})
        q = out["follow"]["quality"]
        self.assertEqual((q["astray"], q["unread"]), ([], [5, 17, 18, 19, 70]))
        self.update(self.models(now), after=3300.0)
        self.assertEqual(self.steps(), want)
        self.update(less, after=3600.0)
        self.assertEqual(self.steps(), want)

    def test_an_input_not_read_whose_step_the_rows_hold(self):
        self.update(self.models(0 * self.moved), start=self.SECOND)
        for r in self.table["rows"][1:]:
            r.update(steps=[0] * self.NI, pol_step=0)
        self.table["rows"][-1].update(steps=self.moved.tolist())
        m = self.models(self.moved)
        for v in m.values():
            v[17:20] = np.nan
        self.update(m)
        self.assertEqual(self.steps(), self.moved.tolist())

    def starts(self, n):
        """`n` more starts, a day apart, in each of which runs of 2-8 inputs of both halves
        move by up to 5 samples: (frame0_int, the steps since NOW), over and over."""
        total = np.zeros(self.NI, dtype=int)
        for k in range(1, n + 1):
            for i in self.rng.choice(self.NI, 10, replace=False):
                to = min(i + self.rng.integers(2, 9), 64 if i < 64 else self.NI)
                total[i:to] += self.rng.integers(-5, 6)
            start = self.NOW + 86400 * k
            fengine_steps.add_start(self.table, start, "utc")
            yield start, total

    def source_that_lacks_inputs(self):
        """A source made under NOW without 23 of the inputs; which."""
        lost = self.rng.choice(self.NI, 23, replace=False)
        ph = np.radians(self.tab["phase_deg"])
        ph[:, lost] = np.nan
        self.save_source(ph, self.NOW)
        return lost

    def off(self, moved):
        """The inputs with a phase whose step is not that of `moved`, but for one common step
        in each half."""
        d = np.array(self.steps(), dtype=float) - moved
        out = []
        for h in (d[:64], d[64:]):
            read = h[np.isfinite(h)]
            out += (read[read != np.median(read)]).tolist()
        return out

    def test_twelve_starts_from_a_source_that_lacks_inputs(self):
        """As inst_phase/current.json of 2026-12-22: made under the present start, 105 of 128
        inputs in it. Each start splits the boards further, and the inputs that are not in it
        move like the others."""
        lost = self.source_that_lacks_inputs()
        self.passes(3, 0 * self.moved)
        self.assertEqual([self.steps()[i] for i in lost], [None] * 23)
        shares = []
        for start, total in self.starts(12):
            lines = self.passes(3, total, 1000.0, start=start)
            self.assertIsNotNone(ipt.load_live(self.live, start), lines)
            self.assertEqual(self.off(total), [])
            held = np.delete(total, lost)
            shares.append(np.mean(held[1:] == held[:-1]))
        self.assertLess(min(shares), ipt.MIN_TOGETHER)

    def test_twelve_starts_without_a_table_from_them(self):
        """A calibration of twelve starts ago, not used before or used until then. The step
        table tells how it is split since, though the pol_steps are not set; until the last of
        its rows is measured the calibration is not believed."""
        lost = self.source_that_lacks_inputs()
        was = np.zeros(self.NI, dtype=int)
        for start, total in self.starts(12):
            self.table["rows"][-1]["steps"] = (total - was).tolist()
            was = total.copy()
        self.assertLess(np.mean(total[1:] == total[:-1]), ipt.MIN_TOGETHER)
        row = self.table["rows"][-1]
        steps, good = row["steps"], self.models(total)
        for used, pol_step in ((False, None), (True, None), (False, 0)):
            if used:
                self.update(self.models(0 * total))
            row["steps"] = None
            lines, _ = self.update(good, start=start)
            self.assertIn("moved as the input before did", lines[0])
            row["steps"] = steps
            for r in self.table["rows"]:
                r["pol_step"] = pol_step
            self.update(good, start=start)
            self.assertIsNotNone(ipt.load_live(self.live, start))
            self.assertEqual(self.off(total), [])
            self.assertEqual([self.steps()[i] for i in lost], [None] * 23)
            os.remove(self.live)

    def test_the_live_table_can_take_the_place_of_its_source(self):
        """What to do before the code that keeps it is taken back: turned() then needs no step
        from before the present start, and update_live goes on from it at the next."""
        self.update(self.models(self.moved))
        os.replace(self.live, self.source)
        with open(self.source) as fh:
            live = json.load(fh)
        out = ipt.turned(live, self.table, self.NOW)
        self.assertEqual(out["phase_deg"], live["phase_deg"])
        self.passes(3, self.moved)
        self.assertEqual(self.steps(), [0 if s is not None else s for s in self.want()])
        start, total = next(self.starts(1))
        self.passes(1, self.moved + total, 1000.0, start=start)
        self.assertEqual(self.off(total), [])

    def test_models_that_leave_the_table_under_the_same_start(self):
        self.update(self.models(self.moved))
        now = np.array(self.moved)
        now[24:56], now[70:100] = 6, -7
        lines, _ = self.update(self.models(now), after=3300.0)
        self.assertIn("fitted again", lines[0])
        out = ipt.load_live(self.live, self.NOW)["follow"]
        self.assertEqual((out["checked"], out["poor"]), (self.NOW + 3300.0, ""))
        d = np.array(out["steps"], dtype=float) - now
        for half in (d[:64], d[64:]):
            self.assertEqual(len(set(half[np.isfinite(half)])), 1)

    def test_models_that_no_table_fits_are_reported_and_the_table_stays(self):
        self.update(self.models(self.moved))
        lines, _ = self.update(self.models(self.moved, noise_deg=90.0), after=3300.0)
        self.assertIn("do not follow", lines[0])
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual(out["follow"]["steps"], self.want())
        self.assertEqual(out["follow"]["checked"], self.NOW + 3000.0)
        self.assertIn("follow it", out["follow"]["poor"])
        self.update(self.models(self.moved), after=3600.0)
        out = ipt.load_live(self.live, self.NOW)["follow"]
        self.assertEqual((out["checked"], out["poor"]), (self.NOW + 3600.0, ""))

    def test_models_of_noise_make_no_first_table(self):
        """An input that no step explains is read and does not follow; it is not left out of
        the count."""
        for noise in (60.0, 90.0):
            lines, _ = self.update(self.models(self.moved, noise_deg=noise))
            self.assertIn("inputs read in 0-63 follow it", lines[0])
            self.assertFalse(os.path.exists(self.live))

    def test_exchanged_inputs_are_sent_without_a_phase(self):
        """Eight inputs re-cabled under one start. They are said to be off the table once,
        with those that no step explains in its quality, and the passes count on."""
        self.passes(3, self.moved)
        pairs = [(10, 30), (11, 31), (12, 32), (13, 33)]
        for k in range(4):
            m = self.models(self.moved)
            for v in m.values():
                for i, j in pairs:
                    v[[i, j]] = v[[j, i]]
            lines, _ = self.update(m, after=3900.0 + 300 * k)
            self.assertEqual(any("fitted again" in x for x in lines), k == 0)
        out = ipt.load_live(self.live, self.NOW)
        q, steps = out["follow"]["quality"], out["follow"]["steps"]
        self.assertEqual(out["follow"]["poor"], "")
        self.assertTrue(q["astray"])
        self.assertLessEqual(set(q["astray"]), {i for p in pairs for i in p})
        self.assertEqual([steps[i] for i in q["astray"]], [None] * len(q["astray"]))
        row = out["phase_deg"][20]
        self.assertEqual([row[i] for i in q["astray"]], [None] * len(q["astray"]))
        self.assertEqual(q["read"][0] - q["within"][0], len(q["astray"]))
        self.assertEqual(max(len(self.votes(i)) for i in range(self.NI)), 4)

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
            self.update(m, after=3300.0)
        with open(self.live) as fh:
            self.assertEqual(fh.read(), was)

    def test_a_new_calibration_replaces_the_source(self):
        self.update(self.models(self.moved))
        ph = np.radians(np.array(self.tab["phase_deg"]))
        ph += np.pi * np.array(self.fids)[:, None] * ipt.CH_HZ * 1e-9
        good = self.models(self.moved)
        # one that the models do not follow is reported and not taken
        self.save_source(self.rng.uniform(-np.pi, np.pi, ph.shape), self.NOW)
        lines, _ = self.update(good, after=3300.0)
        self.assertIn("is not used", lines[0])
        self.assertEqual(self.steps(), self.want())
        # one made under the present start is taken as it is
        turn = [
            fengine_steps.phase(self.moved, k * ipt.CH_HZ, 0.3125) for k in self.fids
        ]
        self.save_source(ph + np.array(turn), self.NOW)
        lines, notes = self.update(good, after=3600.0)
        self.assertEqual((lines, len(notes)), ([], 1))
        out = ipt.load_live(self.live, self.NOW)
        self.assertEqual(out["follow"]["steps"], [0] * self.NI)
        d = np.array(out["phase_deg"]) - np.array(self.tab["phase_deg"])
        self.assertLess(np.abs(d).max(), 0.01)
        self.assertEqual(out["follow"]["pol_known_frame0"], self.NOW)

    def test_a_bad_calibration_of_an_earlier_start_is_not_used(self):
        """It has to be turned, so the fit may choose every input's step. Random phases are
        explained for a few inputs only; the inputs in another order, or whole boards
        exchanged, are explained well enough, but by steps no start makes."""
        self.update(self.models(self.moved))
        ph = np.radians(np.array(self.tab["phase_deg"]))
        half = np.arange(self.NI // 2)
        order = np.concatenate([h + self.rng.permutation(half) for h in (0, 64)])
        boards = np.concatenate([h + self.rng.permutation(8) for h in (0, 8)])
        boards = (8 * boards[:, None] + np.arange(8)).ravel()
        good = self.models(self.moved)
        for k, wrong in enumerate(
            (self.rng.uniform(-np.pi, np.pi, ph.shape), ph[:, order], ph[:, boards], -ph)
        ):
            self.save_source(wrong, self.SECOND)
            lines, _ = self.update(good, after=3300.0 + 300 * k)
            self.assertIn("is not used", lines[0])
            self.assertEqual(self.steps(), self.want())

    def test_a_live_file_update_live_did_not_write(self):
        """Somebody's copy of a table, or half a file: none, and the next pass writes one."""
        self.update(self.models(self.moved))
        with open(self.live) as fh:
            good = fh.read()
        self.assertIsNotNone(ipt.load_live(self.live, self.NOW))
        less = json.loads(good)
        del less["follow"]["passes"]
        by_hand = json.dumps(dict(self.tab, made_frame0=self.NOW))
        for text in (by_hand, json.dumps(less), "{}", "[]", "null", good[:5000]):
            with open(self.live, "w") as fh:
                fh.write(text)
            self.assertIsNone(ipt.load_live(self.live))
            self.update(self.models(self.moved))
            self.assertIsNotNone(ipt.load_live(self.live, self.NOW))


if __name__ == "__main__":
    unittest.main(verbosity=2)
