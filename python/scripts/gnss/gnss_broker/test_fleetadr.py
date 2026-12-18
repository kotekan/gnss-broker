"""The fleet ADR (fleetadr): recovers the received carrier phase from commanded increments and
prompt phasors across instances, survives overlay flips, straddles and per-instance rotations,
breaks honestly on gaps, and never uses an increment that does not span its own step.

    python3 -m unittest gnss_broker.test_fleetadr
"""
import cmath
import math
import random
import unittest
from fractions import Fraction

from gnss_broker import fleetadr as fa

HPR = 2048
HPS = float(fa.HPS)
FC = 1176.45e6
HOP0 = 86_466_125_824


class Sky(object):
    """A satellite as the tracker sees it: a commanded phase that is slightly wrong in rate, a
    true received phase, twelve instances with private rotations, an overlay that flips."""

    def __init__(self, n_inst=12, resid_hz=0.3, noise_rad=0.0, seed=1):
        random.seed(seed)
        self.dop_cmd = -2182.9
        self.resid_hz = resid_hz  # true minus commanded carrier rate
        self.phi0 = [random.uniform(-math.pi, math.pi) for _ in range(n_inst)]
        self.amp = [random.uniform(0.5, 1.5) for _ in range(n_inst)]
        self.noise = noise_rad
        self.chip = 1.0
        self.fold_step = -0.97  # rad per record, the assembler's in-frame fold
        self.bad_boundary = 0.0  # extra (wrong) fold at each frame's first record

    def t(self, hop):
        return hop / HPS

    def phi_res(self, hop):
        """Phi_rx - Phi_cmd: what the prompt's phase carries (cycles). Kept analytic: the two
        phases are ~5e14 cycles, and their difference in doubles would carry 0.06-cycle
        rounding."""
        t = self.t(hop)
        return self.resid_hz * t + 0.05 * math.sin(2 * math.pi * t / 30.0)

    def record(self, hop, prev_hop, insts=None, straddle=0.0, flip=False):
        """per_inst dict for `hop`: the record's Doppler (slot 1) and S_i from the phasors."""
        if flip:
            self.chip = -self.chip
        # arg(A) = 2pi (Phi_cmd - Phi_rx)
        ang = -2 * math.pi * self.phi_res(hop)
        # bad_boundary models a wrong fold at each frame's first record; the rotation
        # accumulates, so it mis-rotates that record and every record after it
        nfr = (hop - HOP0) // (4 * HPR)
        ang -= self.bad_boundary * nfr
        out = {}
        for i in insts if insts is not None else range(len(self.phi0)):
            a = self.amp[i] * cmath.exp(
                1j * (ang + random.gauss(0.0, self.noise) - self.phi0[i])
            )
            if straddle > 0.0:
                H = straddle * a * self.chip
                T = (
                    (1.0 - straddle) * a * (-self.chip)
                )  # the chip flips inside the record
            else:
                H, T = a * self.chip, 0.0
            S = H * H + T * T  # as exported: the instance's constant stays in
            out[i] = (self.dop_cmd, 0.0, S)
        return out


def dop_only(sky, hop, hop0):
    """The received phase between two hops with the nominal f_c*dt removed: the commanded
    Doppler's advance plus what the residual did."""
    return (
        sky.dop_cmd * (sky.t(hop) - sky.t(hop0)) + sky.phi_res(hop) - sky.phi_res(hop0)
    )


def run(sky, hops, st=None, kw=None):
    st = st or fa.SatAdr()
    kw = kw or {}
    prev = None
    for hop in hops:
        rec = sky.record(hop, prev, **kw.get(hop, {}))
        fa.fold_record(st, hop, rec, HPR)
        prev = hop
    return st


class TestFold(unittest.TestCase):
    def test_recovers_the_received_phase(self):
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(400)]
        st = run(sky, hops)
        self.assertEqual(st.arc, 1)
        self.assertEqual(st.n, 400)
        want = dop_only(sky, hops[-1], hops[0])
        self.assertLess(abs(st.adr - want), 1e-3, (st.adr, want))

    def test_overlay_flips_and_straddles_do_not_matter(self):
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(300)]
        kw = {}
        for k, h in enumerate(hops):
            if k % 7 == 3:
                kw[h] = {
                    "flip": True,
                    "straddle": 0.5,
                }  # the |2f-1| null of a linear sum
            elif k % 5 == 1:
                kw[h] = {"straddle": 0.3}
        st = run(sky, hops, kw=kw)
        want = dop_only(sky, hops[-1], hops[0])
        self.assertEqual(st.n, 300)
        self.assertLess(abs(st.adr - want), 1e-3)

    def test_fleet_sum_beats_one_instance(self):
        sky = Sky(noise_rad=0.3)
        hops = [HOP0 + k * HPR for k in range(300)]
        st_all = run(sky, hops)
        random.seed(1)
        sky1 = Sky(noise_rad=0.3)
        st_one = fa.SatAdr()
        prev = None
        for hop in hops:
            fa.fold_record(st_one, hop, sky1.record(hop, prev, insts=[0, 1]), HPR)
            prev = hop
        want = dop_only(sky, hops[-1], hops[0])
        self.assertLess(abs(st_all.adr - want), abs(st_one.adr - want))
        self.assertLess(abs(st_all.adr - want), 0.05)

    def test_varying_instance_weights_do_not_random_walk(self):
        """Prompt amplitudes swing record to record (where the secondary chip flips inside the
        record decides |S|), so a fleet increment formed from the weighted sum of cross-products
        does not telescope and its sum random-walks. Per-instance phases do telescope: with white
        per-record noise the fleet error must stay at the single-record level after thousands
        of records, not grow as sqrt(N)."""

        class Flicker(Sky):
            def record(self, hop, prev_hop, **kw):
                out = Sky.record(self, hop, prev_hop, **kw)
                return {
                    i: (v[0], v[1], v[2] * random.uniform(0.05, 1.0) ** 2)
                    for i, v in out.items()
                }

        sky = Flicker(noise_rad=0.3)
        hops = [HOP0 + k * HPR for k in range(4000)]
        st = run(sky, hops)
        err = st.adr - dop_only(sky, hops[-1], hops[0])
        # 12 instances at 0.3 rad -> ~0.05 cycles each on the squared phasor; a random walk
        # over 4000 records would be ~0.9 cycles here
        self.assertLess(abs(err), 0.12, err)

    def test_clustered_half_cycle_slips_do_not_walk_the_median(self):
        """A weak satellite's instances slip by exactly +-0.5 cycle (the squared phasor's
        ambiguity), and they slip together: a common disturbance pushes several over the wrap in
        the same record, in the same direction. Re-seating them to a median taken with the
        slipped values still in the sorted list moves that median by their ranks, and the fleet
        phase random-walks. Repairing each slip by whole half-cycles first leaves the median
        where the unslipped majority puts it. (An even split, half the fleet slipping together,
        is undecidable by any median; it is rare and not tested.)"""
        errs = []
        for seed in (1, 2, 3, 4, 5):

            class Clustered(Sky):
                def record(self, hop, prev_hop, **kw):
                    out = Sky.record(self, hop, prev_hop, **kw)
                    if random.random() < 0.01:
                        for i in random.sample(
                            range(12), random.choice((2, 2, 3, 3, 4))
                        ):
                            v = out[i]
                            out[i] = (v[0], v[1], -v[2])  # S -> -S: a half-cycle slip
                    return out

            sky = Clustered(noise_rad=0.15, seed=seed)
            hops = [HOP0 + k * HPR for k in range(8000)]
            st = run(sky, hops)
            errs.append(st.adr - dop_only(sky, hops[-1], hops[0]))
        # judged on the rms over seeds: a walk is a distribution, not one draw. The bound sits
        # between the repair (~0.02) and a rank-moving re-seat (~0.09).
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        self.assertLess(
            rms, 0.04, "rms %.3f over seeds %s" % (rms, [round(e, 3) for e in errs])
        )

    def test_commanded_trim_does_not_enter_the_adr(self):
        """The export is relative to the model Doppler: the assembler rotates the commanded
        carrier trim back out. Slot 19 must therefore be recorded (trim_cycles) but never added
        to the accumulated phase."""

        class Trimmed(Sky):
            def record(self, hop, prev_hop, **kw):
                out = Sky.record(self, hop, prev_hop, **kw)
                return {i: (v[0], 0.004, v[2]) for i, v in out.items()}

        sky = Trimmed()
        hops = [HOP0 + k * HPR for k in range(400)]
        st = run(sky, hops)
        self.assertAlmostEqual(st.adr, dop_only(sky, hops[-1], hops[0]), places=3)
        self.assertAlmostEqual(st.trim, 0.004 * 399, places=6)

    def test_gap_breaks_the_arc(self):
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(50)] + [
            HOP0 + k * HPR for k in range(60, 100)
        ]
        st = run(sky, hops)
        self.assertEqual(st.arc, 2)
        self.assertEqual(st.last_break["hop"], HOP0 + 60 * HPR)
        self.assertEqual(st.hop0, HOP0 + 60 * HPR)
        want = dop_only(sky, hops[-1], st.hop0)
        self.assertLess(abs(st.adr - want), 1e-3)

    def test_a_short_fleet_gap_is_bridged_by_vouching_increments(self):
        """Every instance skipped one record, so each was present at the fleet's previous
        record and vouches for the two-record step: the arc continues and the phase is still
        right."""
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(100) if k != 40]
        st = run(sky, hops)
        self.assertEqual(st.arc, 1)
        want = dop_only(sky, hops[-1], hops[0])
        self.assertLess(abs(st.adr - want), 1e-3)

    def test_an_instance_that_skipped_cannot_vouch(self):
        """Instance 0 misses record 40; at record 41 its increment spans two records while
        the fleet's step is one. Its value must not enter -- median or not."""
        sky = Sky(n_inst=3)
        hops = [HOP0 + k * HPR for k in range(100)]
        st = fa.SatAdr()
        prev = {i: None for i in range(3)}
        for k, hop in enumerate(hops):
            insts = [1, 2] if k == 40 else [0, 1, 2]
            rec = {}
            for i in insts:
                r = sky.record(hop, prev[i], insts=[i])[i]
                rec[i] = r
                prev[i] = hop
            fa.fold_record(st, hop, rec, HPR)
        want = dop_only(sky, hops[-1], hops[0])
        self.assertEqual(st.arc, 1)
        self.assertLess(abs(st.adr - want), 1e-3)

    def test_no_voucher_ends_the_arc(self):
        """Instances 0-2 all missed record 40 but 3-5 were there: at 41 the fleet step is
        one record and only 3-5 can vouch. If those are also absent at 41, nobody covers
        the step and the arc must end rather than guess."""
        sky = Sky(n_inst=6)
        hops = [HOP0 + k * HPR for k in range(60)]
        st = fa.SatAdr()
        prev = {i: None for i in range(6)}
        for k, hop in enumerate(hops):
            insts = [3, 4, 5] if k == 40 else ([0, 1, 2] if k == 41 else range(6))
            rec = {}
            for i in insts:
                rec[i] = sky.record(hop, prev[i], insts=[i])[i]
                prev[i] = hop
            fa.fold_record(st, hop, rec, HPR)
        self.assertEqual(st.arc, 2)
        self.assertEqual(st.hop0, hops[41])

    def test_instance_constants_may_differ_by_anything(self):
        """Each instance's exported prompt carries its own arbitrary constant; the increment
        must not depend on them (a phasor sum would)."""
        random.seed(5)
        sky = Sky(n_inst=12)
        sky.phi0 = [random.uniform(-math.pi, math.pi) for _ in sky.phi0]
        hops = [HOP0 + k * HPR for k in range(200)]
        st = run(sky, hops)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_too_few_instances_is_not_a_measurement(self):
        sky = Sky(n_inst=1)
        st = run(sky, [HOP0 + k * HPR for k in range(10)])
        self.assertIsNone(st.hop)
        self.assertEqual(st.n, 0)

    @staticmethod
    def _fade(rec, insts, power, phase_noise):
        """The instances' prompts scaled to `power` of their level; phase_noise True makes
        the phase a random angle (a prompt with no signal in it)."""
        out = {}
        for i, v in rec.items():
            if i in insts:
                s = v[2] * power
                if phase_noise:
                    s = abs(s) * cmath.exp(1j * random.uniform(-math.pi, math.pi))
                v = (v[0], v[1], s)
            out[i] = v
        return out

    def test_a_brownout_ends_the_arc(self):
        """A bright satellite crossing the beam takes every prompt 20 dB down for 300 records
        while the trackers hold their keys: the phases are noise and must not be folded. The
        arc ends there and the arc that starts when the signal returns is right."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(700)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if 200 <= k < 500:
                rec = self._fade(rec, range(12), 0.01, True)
            fa.fold_record(st, hop, rec, HPR)
            prev = hop
        self.assertEqual(st.arc, 2)
        self.assertEqual(st.hop0, hops[500])
        # the first SILENT_MIN_REC - 1 records of the brownout still fold
        self.assertEqual(st.last_break["dark_rec"], 300 - fa.SILENT_MIN_REC + 1)
        self.assertEqual(st.last_break["silent_rec"], 300 - fa.SILENT_MIN_REC + 1)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[500])), 1e-3)

    def test_a_one_record_dip_is_not_silence(self):
        """A seed re-pin costs every instance one record of correlation at once (20 dB down,
        phase still measured): the record is folded, nothing is silent, the arc goes on."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(600)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if k % 50 == 25:
                rec = self._fade(rec, range(12), 0.01, False)
            fa.fold_record(st, hop, rec, HPR)
            prev = hop
            self.assertEqual(st.n_silent, 0)
        self.assertEqual(st.arc, 1)
        self.assertIsNone(st.last_break)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_a_fade_inside_the_margin_keeps_the_arc(self):
        """A 5 dB fade still carries the signal: the arc continues and the phase is right."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(700)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if 200 <= k < 500:
                rec = self._fade(rec, range(12), 0.3, False)
            fa.fold_record(st, hop, rec, HPR)
            prev = hop
        self.assertEqual(st.arc, 1)
        self.assertEqual(st.n_silent, 0)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_a_coherent_dip_is_not_silence(self):
        """A strong satellite's prompts drop 14 dB for 300 records with the phase still measured
        (every instance steps together): nothing is silent and the arc goes on."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(700)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if 200 <= k < 500:
                rec = self._fade(rec, range(12), 0.2, False)
            fa.fold_record(st, hop, rec, HPR)
            prev = hop
            self.assertEqual(st.n_silent, 0)
        self.assertEqual(st.arc, 1)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_one_instance_losing_the_signal_keeps_the_arc(self):
        """One instance loses the signal for 200 records while eleven keep it: the record is
        not silent, and the median of the instances' phases keeps the arc right."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(500)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if 100 <= k < 300:
                rec = self._fade(rec, [0], 0.01, True)
            fa.fold_record(st, hop, rec, HPR)
            prev = hop
            self.assertEqual(st.n_silent, 0)
        self.assertEqual(st.arc, 1)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_the_longest_gap_bridged_is_max_gap_rec(self):
        """A fleet gap of max_gap_rec records is one step every instance vouches for. One
        record more and no Doppler covers it: the arc ends, and the break says why."""
        for gap, arcs in ((3, 1), (4, 2)):
            sky = Sky(n_inst=4)
            hops = [HOP0 + k * HPR for k in range(120)]
            hops += [hops[-1] + gap * HPR + k * HPR for k in range(30)]
            st = run(sky, hops)
            self.assertEqual(st.arc, arcs, gap)
            if arcs == 1:
                self.assertIsNone(st.last_break)
                self.assertEqual((st.hop0, st.n), (hops[0], 150))
                self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)
                continue
            self.assertEqual(
                st.last_break,
                {
                    "hop": hops[120],
                    "n_rec": 120,
                    "gap_rec": 4.0,
                    "dark_rec": 0,
                    "silent_rec": 0,
                    "noenergy_rec": 0,
                    "n_usable": 4,
                    "n_vouch": 0,
                    "inst_lag_rec": [4.0, 4.0, 4.0],
                },
            )
            self.assertEqual((st.hop0, st.n, st.n_inst), (hops[120], 30, 4))
            self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[120])), 1e-3)

    def test_an_instance_that_leaves_rejoins_at_the_fleet_phase(self):
        """An instance that stops arriving loses its own phase and the arc goes on with the
        rest. Back, it was not there at the previous record, so it cannot vouch for its first
        step: it takes the fleet's phase and counts again from the next record."""
        sky = Sky(n_inst=4)
        hops = [HOP0 + k * HPR for k in range(100)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            insts = [0, 1, 2] if 40 <= k < 60 else [0, 1, 2, 3]
            fa.fold_record(st, hop, sky.record(hop, prev, insts=insts), HPR)
            prev = hop
            self.assertEqual(sorted(st.inst_x), insts)
            self.assertEqual(st.n_inst, len(insts))
            if 40 <= k < 60:  # its last record stays remembered, at the hop it was seen
                self.assertEqual(st.inst_prev[3][0], hops[39])
            if k == 60:
                self.assertEqual(st.inst_x[3], st.res)
        self.assertEqual((st.arc, st.n), (1, 100))
        self.assertIsNone(st.last_break)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_an_excursion_left_after_the_repair_is_reseated(self):
        """Slips are undone by whole half-cycles against the first median and the median is
        taken again. An instance still more than 0.3 cycle from the new one, slipped or not,
        is on an excursion and takes the fleet's phase."""
        st = fa.SatAdr()
        rec = {i: (-2000.0, 0.0, 1 + 0j) for i in range(5)}
        fa.fold_record(st, HOP0, rec, HPR)
        fa.fold_record(st, HOP0 + HPR, rec, HPR)
        # the first median is 0.62: instances 0, 1, 3 and 4 are more than 0.3 away and step by
        # half cycles to 0.5, 0.81, 0.43 and 0.43; the median is then 0.5, and 0.81 is 0.31 off
        st.inst_x = dict(enumerate((0.0, 0.31, 0.62, 0.93, 0.93)))
        fa.fold_record(st, HOP0 + 2 * HPR, rec, HPR)  # the same prompts: no increment
        for i, want in enumerate((0.5, 0.5, 0.62, 0.43, 0.43)):
            self.assertAlmostEqual(st.inst_x[i], want, places=12)
        self.assertAlmostEqual(st.res, 0.5, places=12)
        self.assertEqual((st.arc, st.n), (1, 3))


class FakeClient(object):
    def __init__(self, frames):  # {win: {inst: TelemFrame}}
        self.f = frames

    def windows(self, chain, lag=1):
        return sorted(self.f)[:-lag] if lag else sorted(self.f)

    def frame_set(self, chain, win):
        return dict(self.f.get(win, {}))


class TestFrames(unittest.TestCase):
    """Through real TelemFrames (test_telem's builder) and the window ring."""

    def test_windows_fold_to_the_published_phase(self):
        import sys
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import test_telem
        from gnss_broker import telem

        sky = Sky(n_inst=2)
        n_rec = 4
        frames = {}
        for win in range(100, 112):
            for i, inst in enumerate(("cx19.0", "cx20.0")):
                rows = {}
                for r in range(n_rec):
                    hop = (win * n_rec + r) * HPR
                    # the frame carries A (not S): rebuild the phasor the builder expects
                    ang = -2 * math.pi * sky.phi_res(hop) - sky.phi0[i]
                    A = sky.amp[i] * cmath.exp(1j * ang)
                    rows[(r, 0, telem.REC_P_RE)] = 2.0 * A.real
                    rows[(r, 0, telem.REC_P_IM)] = 2.0 * A.imag
                    rows[(r, 0, telem.REC_PHI0)] = sky.fold_step * ((hop - HOP0) // HPR)
                    rows[(r, 0, telem.REC_DOPPLER)] = sky.dop_cmd
                    rows[(r, 0, telem.REC_TRIM_INC)] = 0.0
                    # a basis in force on the second sender only, from the last two windows
                    if i == 1 and win >= 110:
                        rows[(r, 0, telem.REC_PROJ_COST)] = 0.25
                        rows[(r, 0, telem.REC_PROJ_K)] = 2.0
                        rows[(r, 0, telem.REC_PROJ_SRC)] = 6.0
                    else:
                        rows[(r, 0, telem.REC_PROJ_COST)] = -1.0
                raw = test_telem._make_frame(
                    inst=inst,
                    win=win,
                    n_rec=n_rec,
                    n_prn=1,
                    hops_per_record=HPR,
                    rows=rows,
                )
                frames.setdefault(win, {})[inst] = telem.TelemFrame(
                    telem._HDR.unpack_from(raw, 0), raw, 0.0
                )
        # the builder's PRN in row 0 is 1
        fl = fa.FleetAdr(hpr=HPR)
        n = fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        self.assertEqual(n, 12)
        pub = fl.publish(FC, 1000.0)
        self.assertIn(1, pub)
        st = fl.sats[1]
        self.assertEqual(st.arc, 1)
        self.assertEqual(st.n, 12 * n_rec)
        want = dop_only(sky, st.hop, st.hop0)
        # float32 phasors and Doppler in the frame: ~1e-6 cycles each, no accumulation
        self.assertLess(abs(st.adr - want), 1e-3, (st.adr, want))
        self.assertEqual(pub[1]["hop"], (112 * n_rec - 1) * HPR)
        self.assertLess(abs(pub[1]["dop_cycles"] - want), 1e-3)
        full = float(Fraction(want) + Fraction(st.hop - st.hop0) / fa.HPS * int(FC))
        self.assertLess(abs(pub[1]["cycles"] - full), 1e-2)
        # the projection slots ride through: windows 110 and 111 carry it, and both senders have
        # delivered 111, so it is folded too
        self.assertAlmostEqual(pub[1]["proj_b"], 0.25, places=6)
        self.assertEqual(pub[1]["proj_k"], 2)
        self.assertEqual(pub[1]["proj_src"], 6)

    @staticmethod
    def _frames(
        sky,
        wins,
        n_rec=4,
        row=None,
        insts=("cx19.0", "cx20.0"),
        present=None,
        data=None,
    ):
        """{win: {inst: TelemFrame}} for the senders carrying PRN 1 in row 0. row(win, r) may
        return extra {slot: value} for that record, present(win, inst) the frame's mask of
        filled record slots (None: all), data(win, r) the data signs the prompt carries,
        (head sign, tail sign, head share): a share below 1 exports a head segment."""
        import sys
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import test_telem
        from gnss_broker import telem

        frames = {}
        for win in wins:
            for i, inst in enumerate(insts):
                rows = {}
                for r in range(n_rec):
                    hop = (win * n_rec + r) * HPR
                    ang = -2 * math.pi * sky.phi_res(hop) - sky.phi0[i]
                    A = sky.amp[i] * cmath.exp(1j * ang)
                    if data:
                        sh, st, hf = data(win, r)
                        H = sh * hf * A
                        A = H + st * (1.0 - hf) * A
                        if hf < 1.0:
                            rows[(r, 0, telem.REC_PH_RE)] = 2.0 * H.real
                            rows[(r, 0, telem.REC_PH_IM)] = 2.0 * H.imag
                            rows[(r, 0, telem.REC_PH_ENERGY)] = 2.0 * hf
                    rows[(r, 0, telem.REC_P_RE)] = 2.0 * A.real
                    rows[(r, 0, telem.REC_P_IM)] = 2.0 * A.imag
                    rows[(r, 0, telem.REC_DOPPLER)] = sky.dop_cmd
                    rows[(r, 0, telem.REC_TRIM_INC)] = 0.0
                    rows[(r, 0, telem.REC_PROJ_COST)] = -1.0
                    for slot, v in (row(win, r) if row else {}).items():
                        rows[(r, 0, slot)] = v
                raw = test_telem._make_frame(
                    inst=inst,
                    win=win,
                    n_rec=n_rec,
                    n_prn=1,
                    hops_per_record=HPR,
                    present=present(win, inst) if present else None,
                    rows=rows,
                )
                frames.setdefault(win, {})[inst] = telem.TelemFrame(
                    telem._HDR.unpack_from(raw, 0), raw, 0.0
                )
        return frames

    def test_an_epoch_reset_restarts_the_fold(self):
        """An F-engine re-base restarts the window counter. The windows of the new epoch are all
        below the last one folded, and must still be folded: a new arc, not a dark chain."""
        sky = Sky(n_inst=2)
        lines = []
        fl = fa.FleetAdr(hpr=HPR, log=lines.append)
        old = FakeClient(self._frames(sky, range(100, 112)))
        self.assertEqual(fl.fold_windows(old, "gps_l5", {1}, now=1000.0), 12)
        self.assertEqual(fl.fold_windows(old, "gps_l5", {1}, now=1001.0), 0)
        new = FakeClient(self._frames(sky, range(0, 12)))
        self.assertEqual(fl.fold_windows(new, "gps_l5", {1}, now=1002.0), 12)
        st = fl.sats[1]
        self.assertEqual((st.arc, st.hop0, st.n), (1, 0, 12 * 4))
        self.assertLess(abs(st.adr - dop_only(sky, st.hop, st.hop0)), 1e-3)
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("FADR EPOCH RESET gps_l5:"), lines)

    def test_a_break_counts_records_that_arrived_without_energy(self):
        """Records that arrived with no prompt energy (a zero row, or no row shipped) never reach
        the fold. The break counts them apart from the gap, so a stretch the trackers did not
        despread reads differently from telemetry that never came: window 130 has zero rows,
        131 is missing, 132 ships no row for the PRN."""
        from gnss_broker import telem

        def row(win, r):
            if win == 130:
                return {telem.REC_P_ENERGY: 0.0}
            if win == 132:
                return {telem.REC_PRN: 2.0}
            return {}

        sky = Sky(n_inst=2)
        frames = self._frames(sky, [w for w in range(100, 138) if w != 131], row=row)
        lines = []
        fl = fa.FleetAdr(hpr=HPR, log=lines.append)
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        b = fl.sats[1].last_break
        self.assertEqual(b["hop"], 133 * 4 * HPR)
        self.assertEqual((b["gap_rec"], b["dark_rec"], b["noenergy_rec"]), (13, 0, 8))
        self.assertEqual(len(lines), 1)
        self.assertIn(" 1:gap13/dark0/silent0/noenergy8/", lines[0])

    @staticmethod
    def _bits(win, r, n_rec=4, bit_rec=5, edge_every=3):
        """A data sign per bit_rec records, random, and on every edge_every-th bit edge the
        record carries the edge inside it (head share 0.4, the two segments' signs differ)."""
        k = win * n_rec + r
        b = k // bit_rec

        def sign(j):
            return 1.0 if random.Random(j).random() < 0.5 else -1.0

        if k % bit_rec == 0 and b % edge_every == 0:
            return (sign(b - 1), sign(b), 0.4)
        return (sign(b), sign(b), 1.0)

    def test_a_data_chain_carries_its_unsigned_records(self):
        """full_cycle 2: every fifth record lacked its data signs (REC_SIGNS 0) and carries one,
        some of them with the bit edge inside the record. The signs fold takes those steps on the
        squared prompts and follows the sky through them in one arc; the pilot's plain fold, fed
        the same records, does not."""
        from gnss_broker import telem

        def unsigned(win, r):
            return (win * 4 + r) % 5 == 0

        def row(win, r):
            return {telem.REC_SIGNS: 0.0 if unsigned(win, r) else 1.0}

        def data(win, r):
            return self._bits(win, r) if unsigned(win, r) else (1.0, 1.0, 1.0)

        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 140), row=row, data=data)
        fl = fa.FleetAdr(hpr=HPR, log=[].append, full_cycle=2)
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        st = fl.sats[1]
        self.assertEqual(st.arc, 1)
        self.assertEqual(st.n, 40 * 4)
        self.assertLess(abs(st.adr - dop_only(sky, st.hop, st.hop0)), 1e-3)
        pilot = fa.FleetAdr(hpr=HPR, log=[].append, full_cycle=1)
        pilot.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        sp = pilot.sats[1]
        self.assertTrue(
            sp.arc > 1 or abs(sp.adr - dop_only(sky, sp.hop, sp.hop0)) > 1e-2,
            (sp.arc, sp.adr - dop_only(sky, sp.hop, sp.hop0)),
        )

    def test_runs_of_unsigned_records_keep_one_arc(self):
        """12-16: the records lacked their data signs in runs of whole windows (gaps of 1025 and
        1518 records in the break lines), and the signs fold left them out, so every run broke
        the arc (15-22 breaks per sat-h). Runs of 256 and 380 windows, bits and edges in them:
        one arc, no flip, and the same phase as the sky folded with every record signed (the
        frames' float32 Doppler leaves a few millicycles against the analytic phase over 3600
        records, in both)."""
        from gnss_broker import telem

        runs = [(130, 386), (500, 880)]  # [start, end) windows without the data signs

        def fold(runs):
            def unsigned(win, r):
                return any(a <= win < b for a, b in runs)

            def row(win, r):
                return {telem.REC_SIGNS: 0.0 if unsigned(win, r) else 1.0}

            def data(win, r):
                if unsigned(win, r):
                    return self._bits(win, r, bit_rec=20)
                return (1.0, 1.0, 1.0)

            frames = self._frames(Sky(n_inst=2), wins, row=row, data=data)
            fl = fa.FleetAdr(hpr=HPR, log=[].append, full_cycle=2)
            fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
            return fl.sats[1]

        wins = range(100, 1000)
        st, ref = fold(runs), fold([])
        self.assertEqual((st.arc, ref.arc), (1, 1))
        self.assertEqual(st.n, len(wins) * 4)
        self.assertEqual(st.n_flip, 0)
        self.assertLess(abs(st.adr - ref.adr), 1e-6, (st.adr, ref.adr))
        self.assertLess(abs(st.adr - dop_only(Sky(n_inst=2), st.hop, st.hop0)), 1e-2)

    def test_a_frame_decodes_to_the_slots_of_its_rows(self):
        """records_of_frame against the frame's own row(): only the wanted PRNs and the filled
        record slots, a row without prompt energy left out, S from the head and the tail."""
        import sys
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import test_telem
        from gnss_broker import telem

        rows = {}
        for r in range(4):
            for p in range(3):
                rows[(r, p, telem.REC_DOPPLER)] = -1500.0 - 10 * p - r
                rows[(r, p, telem.REC_P_RE)] = 0.5 + p - 0.1 * r
                rows[(r, p, telem.REC_P_IM)] = -0.3 * (r + 1)
                rows[(r, p, telem.REC_TRIM_INC)] = 0.001 * (r + 1)
                rows[(r, p, telem.REC_PROJ_COST)] = -1.0 if p == 0 else 0.125 * r
                rows[(r, p, telem.REC_PROJ_K)] = float(p)
                rows[(r, p, telem.REC_PROJ_SRC)] = float(r)
            rows[(r, 1, telem.REC_PH_RE)] = 0.2  # PRN 2 is segmented: a head, so a tail
            rows[(r, 1, telem.REC_PH_IM)] = 0.1 * r
            rows[(r, 1, telem.REC_PH_ENERGY)] = 0.25  # its head's share of the replica energy
        rows[(3, 0, telem.REC_P_ENERGY)] = 0.0
        raw = test_telem._make_frame(n_rec=4, n_prn=3, present=0b1101, rows=rows)
        f = telem.TelemFrame(telem._HDR.unpack_from(raw, 0), raw, 0.0)
        got = fa.records_of_frame(f, {1, 2, 9})  # PRN 3 is carried but not wanted
        self.assertEqual(
            {prn: sorted(v) for prn, v in got.items()}, {1: [0, 2], 2: [0, 2, 3]}
        )
        for prn, recs in got.items():
            for r, v in recs.items():
                a = f.row(r, prn)
                e = a[telem.REC_P_ENERGY]
                A = complex(a[telem.REC_P_RE] / e, a[telem.REC_P_IM] / e)
                H = complex(a[telem.REC_PH_RE] / e, a[telem.REC_PH_IM] / e)
                self.assertEqual(H != 0, prn == 2)
                H = H if prn == 2 else A
                want = (
                    a[telem.REC_DOPPLER],
                    a[telem.REC_TRIM_INC],
                    H * H + (A - H) * (A - H),
                    a[telem.REC_PROJ_COST],
                    prn - 1,
                    r,
                    A,
                    a[telem.REC_ANG0],
                    a[telem.REC_PHI0],
                    H,
                    (a[telem.REC_PH_ENERGY] / e) if prn == 2 else 1.0,
                )
                self.assertEqual(v, want, (prn, r))
                self.assertEqual(
                    [type(x) for x in v],
                    [float, float, complex, float, int, int, complex, float, float, complex, float],
                )
        # full_cycle: S is the prompt itself, head or no head
        for prn, recs in fa.records_of_frame(f, {1, 2}, full_cycle=True).items():
            for r, v in recs.items():
                self.assertEqual(v[2], v[6], (prn, r))
        self.assertEqual(fa.records_of_frame(f, {9}), {})

    def test_a_sender_with_a_hole_skips_one_step(self):
        """One of three senders misses a record. The other two fold it, and at the next record
        the one that skipped cannot vouch: the arc goes on, every record counted."""
        sky = Sky(n_inst=3)
        insts = ("cx19.0", "cx20.0", "cx21.0")
        frames = self._frames(
            sky,
            range(100, 131),
            insts=insts,
            present=lambda win, inst: 0b1011
            if (win, inst) == (110, "cx21.0")
            else None,
        )
        seen = {}  # hop -> instances behind the record
        fold = fa.fold_record

        def spy(st, hop, per_inst, *a, **k):
            ok = fold(st, hop, per_inst, *a, **k)
            seen[hop] = (st.n_inst, sorted(st.inst_x))
            return ok

        fl = fa.FleetAdr(hpr=HPR, log=self.fail)
        fa.fold_record = spy
        try:
            fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        finally:
            fa.fold_record = fold
        hole = (110 * 4 + 2) * HPR
        self.assertEqual(seen[hole], (2, ["cx19.0", "cx20.0"]))
        self.assertEqual(seen[hole + HPR], (3, sorted(insts)))
        st = fl.sats[1]
        self.assertEqual((st.arc, st.n, st.n_inst), (1, 31 * 4, 3))
        self.assertIsNone(st.last_break)
        self.assertLess(abs(st.adr - dop_only(sky, st.hop, st.hop0)), 1e-3)

    def test_a_sender_dropping_out_leaves_too_few_and_the_arc_ends(self):
        """One of two senders stops for three windows. Its twelve records fold dark (one
        instance is not a measurement), and when it returns the step is thirteen records, more
        than max_gap_rec: a new arc, and the break line names the dark records."""
        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 140))
        for win in (130, 131, 132):
            del frames[win]["cx20.0"]
        lines = []
        fl = fa.FleetAdr(hpr=HPR, log=lines.append)
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        st = fl.sats[1]
        self.assertEqual(
            st.last_break,
            {
                "hop": 133 * 4 * HPR,
                "n_rec": 30 * 4,
                "gap_rec": 13.0,
                "dark_rec": 12,
                "silent_rec": 0,
                "noenergy_rec": 0,
                "n_usable": 2,
                "n_vouch": 0,
                "inst_lag_rec": [13.0, 1.0],
                "logged": True,
            },
        )
        self.assertEqual((st.arc, st.hop0, st.n), (2, 133 * 4 * HPR, 7 * 4))
        self.assertLess(abs(st.adr - dop_only(sky, st.hop, st.hop0)), 1e-3)
        self.assertEqual(len(lines), 1)
        self.assertIn(
            " 1:gap13/dark12/silent0/noenergy0/usable2/vouch0/lag13,1", lines[0]
        )
        pub = fl.publish(FC, 1000.0)
        self.assertEqual((pub[1]["arc"], pub[1]["n_rec"], pub[1]["n_inst"]), (2, 28, 2))

    def test_a_late_sender_is_waited_for(self):
        """One of two senders is behind: its frames for windows 111-120 have not arrived when
        the fold runs. The fold stops at 110 instead of folding those windows with one sender
        (dark records, then a break as it catches up), and folds them once they arrive."""
        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 121))
        held = {w: dict(f) for w, f in frames.items()}
        for w in range(111, 121):
            del held[w]["cx20.0"]
        fl = fa.FleetAdr(hpr=HPR, log=self.fail)
        n = fl.fold_windows(FakeClient(held), "gps_l5", {1}, now=1000.0)
        self.assertEqual((n, fl.last_win), (11, 110))
        n = fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1001.0)
        self.assertEqual(n, 10)
        st = fl.sats[1]
        self.assertEqual((st.arc, st.n, st.n_inst), (1, 21 * 4, 2))
        self.assertIsNone(st.last_break)
        self.assertLess(abs(st.adr - dop_only(sky, st.hop, st.hop0)), 1e-3)

    def test_a_stopped_sender_is_not_waited_for(self):
        """A sender that stopped (newest window more than wait_win behind) does not hold the
        chain: the fold runs on with the others."""
        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 201))
        for w in range(111, 201):
            del frames[w]["cx20.0"]
        fl = fa.FleetAdr(hpr=HPR, log=lambda line: None)
        n = fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        self.assertEqual((n, fl.last_win), (101, 200))

    def test_late_senders_are_logged(self):
        """With a 3-window bound: cx20.0 is 5 windows behind, past the bound, so windows 106-110
        are folded without it; its frames for them arrive later. One FADR LATE line, a minute
        on, names it as folded without and as late, and how far behind."""
        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 111))
        held = {w: dict(f) for w, f in frames.items()}
        for w in range(106, 111):
            del held[w]["cx20.0"]
        lines = []
        fl = fa.FleetAdr(hpr=HPR, log=lines.append, wait_win=3)
        self.assertEqual(fl.fold_windows(FakeClient(held), "gps_l5", {1}, 1000.0), 11)
        self.assertEqual(fl.fold_windows(FakeClient(frames), "gps_l5", {1}, 1030.0), 0)
        self.assertEqual([line for line in lines if line.startswith("FADR LATE")], [])
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1061.0)
        late = [line for line in lines if line.startswith("FADR LATE")]
        self.assertEqual(len(late), 1, lines)
        self.assertIn("windows folded without a sender: cx20.0 5;", late[0])
        self.assertIn("cx20.0 5 (up to 4 windows behind)", late[0])

    def test_a_non_finite_record_is_left_out_and_the_chain_still_publishes(self):
        """A NaN Doppler or prompt would make the arc's phase NaN, and the publish of every
        satellite on the chain fails on one NaN arc. Such a record is a record the sender did not
        ship; a non-finite projection slot only loses the projection of that row."""
        from gnss_broker import telem

        def row(win, r):
            if win == 110 and r == 1:
                return {telem.REC_DOPPLER: float("nan")}
            if win == 111 and r == 2:
                return {telem.REC_P_RE: float("inf")}
            if win == 112:
                return {
                    telem.REC_PROJ_K: float("nan"),
                    telem.REC_PROJ_SRC: float("inf"),
                }
            return {}

        sky = Sky(n_inst=2)
        frames = self._frames(sky, range(100, 130), row=row)
        got = fa.records_of_frame(frames[110]["cx19.0"], {1})[1]
        self.assertEqual(sorted(got), [0, 2, 3])
        self.assertEqual(
            sorted(fa.records_of_frame(frames[111]["cx19.0"], {1})[1]), [0, 1, 3]
        )
        self.assertEqual(
            fa.records_of_frame(frames[112]["cx19.0"], {1})[1][0][3:6], (0.0, 0, 0)
        )
        lines = []
        fl = fa.FleetAdr(hpr=HPR, log=lines.append)
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        pub = fl.publish(1176.45e6, now=1000.0)
        self.assertTrue(math.isfinite(pub[1]["cycles"]))
        # One missing record is bridged (max_gap_rec), so the arc is the one begun at window 100.
        self.assertEqual(lines, [])
        self.assertEqual(fl.sats[1].hop0, 100 * 4 * HPR)
   

class FullCycleAndAbsolute(unittest.TestCase):
    """The plain-prompt fold (full_cycle) and the absolute fraction (abs, abs0)."""

    @staticmethod
    def _plain(rec):
        """A squared record (Sky.record, no straddle) back to its plain prompt: S = a^2 with
        a = amp exp(i ang), so a = sqrt(S) up to the sign, which is the chip's; Sky keeps chip 1
        unless told to flip."""
        return {i: (v[0], v[1], cmath.sqrt(v[2])) for i, v in rec.items()}

    def test_the_plain_fold_recovers_the_received_phase(self):
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(400)]
        st = fa.SatAdr()
        for hop in hops:
            # cmath.sqrt picks the root with a non-negative real part, so build the plain prompt
            # from the sky directly rather than from S
            ang = -2 * math.pi * sky.phi_res(hop)
            rec = {
                i: (sky.dop_cmd, 0.0, sky.amp[i] * cmath.exp(1j * (ang - sky.phi0[i])))
                for i in range(len(sky.phi0))
            }
            fa.fold_record(st, hop, rec, HPR, full_cycle=True)
        self.assertEqual((st.arc, st.n), (1, 400))
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_a_whole_cycle_slip_on_one_instance_is_repaired(self):
        """One instance's prompt steps +0.6 cycles in one record and stays there: its plain
        increment wraps to -0.4, so it sits one cycle below the fleet. The repair takes the
        whole cycle off before the median, and the arc does not move."""
        sky = Sky()
        hops = [HOP0 + k * HPR for k in range(200)]
        st = fa.SatAdr()
        for k, hop in enumerate(hops):
            ang = -2 * math.pi * sky.phi_res(hop)
            rec = {}
            for i in range(len(sky.phi0)):
                extra = 2 * math.pi * 0.6 if (i == 3 and k >= 100) else 0.0
                a = sky.amp[i] * cmath.exp(1j * (ang - sky.phi0[i] + extra))
                rec[i] = (sky.dop_cmd, 0.0, a)
            fa.fold_record(st, hop, rec, HPR, full_cycle=True)
        self.assertEqual(st.arc, 1)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)

    def test_the_plain_fold_keeps_a_sign_the_squared_fold_cannot_see(self):
        """Every instance's prompt turns by half a cycle over 20 records (a null's sign change,
        slowly). The plain fold follows it as +0.5 cycles; the squared fold too, as long as each
        record's step stays under a quarter cycle: both agree here, which is the point of the
        module note (the folds differ only in what they repair)."""
        sky = Sky(resid_hz=0.0)
        hops = [HOP0 + k * HPR for k in range(100)]
        sts = {True: fa.SatAdr(), False: fa.SatAdr()}
        for k, hop in enumerate(hops):
            turn = math.pi * min(max(k - 40, 0), 20) / 20.0
            ang = -2 * math.pi * sky.phi_res(hop) - turn
            for full, st in sts.items():
                rec = {}
                for i in range(len(sky.phi0)):
                    a = sky.amp[i] * cmath.exp(1j * (ang - sky.phi0[i]))
                    rec[i] = (sky.dop_cmd, 0.0, a if full else a * a)
                fa.fold_record(st, hop, rec, HPR, full_cycle=full)
        want = dop_only(sky, hops[-1], hops[0]) + 0.5
        for full, st in sts.items():
            self.assertLess(abs(st.adr - want), 1e-3, (full, st.adr, want))

    @staticmethod
    def _plain_rec(sky, hop, insts=None, scale=1.0, noise=False, sign=1.0):
        """Plain prompts (full_cycle's S); scale is amplitude, noise replaces the phase."""
        ang = -2 * math.pi * sky.phi_res(hop)
        rec = {}
        for i in insts if insts is not None else range(len(sky.phi0)):
            ph = random.uniform(-math.pi, math.pi) if noise else ang - sky.phi0[i]
            rec[i] = (sky.dop_cmd, 0.0, sign * scale * sky.amp[i] * cmath.exp(1j * ph))
        return rec

    def test_silence_keeps_its_operating_point_in_the_plain_fold(self):
        """Prompts replaced by noise 12 and 16 dB down for 300 records: both folds go silent
        within SILENT_MIN_REC records and start a right arc when the signal returns. Read as
        amplitude the plain prompt's level would need twice the dB drop (review, 12-13)."""
        for db in (12.0, 16.0):
            for full in (True, False):
                random.seed(5)
                sky = Sky(n_inst=12)
                hops = [HOP0 + k * HPR for k in range(700)]
                st = fa.SatAdr()
                for k, hop in enumerate(hops):
                    bad = 200 <= k < 500
                    scale = 10 ** (-db / 20) if bad else 1.0
                    rec = self._plain_rec(sky, hop, scale=scale, noise=bad)
                    if not full:
                        rec = {i: (v[0], v[1], v[2] * v[2]) for i, v in rec.items()}
                    fa.fold_record(st, hop, rec, HPR, full_cycle=full)
                # the plain fold may also end the arc on the noise's first records (a fleet
                # step past a quarter cycle, before the silence verdict lands): honest, and no
                # noise is folded
                self.assertEqual(st.hop0, hops[500], (db, full))
                self.assertLessEqual(st.arc, 4 if full else 2, (db, full))
                self.assertGreaterEqual(st.last_break["silent_rec"], 300 - 10, (db, full))
                self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[500])), 1e-3)

    def test_a_fleet_wide_sign_change_ends_a_plain_arc(self):
        """Every instance's prompt changes sign at record 400 at full power. The squared fold
        never sees it; the plain fold cannot tell +0.5 from -0.5 (each instance's side is set by
        noise), so it ends the arc there and counts it, rather than fold half a cycle."""
        for full in (True, False):
            random.seed(7)
            sky = Sky(n_inst=12, noise_rad=0.02)
            hops = [HOP0 + k * HPR for k in range(700)]
            st = fa.SatAdr()
            for k, hop in enumerate(hops):
                rec = self._plain_rec(sky, hop, sign=-1.0 if k >= 400 else 1.0)
                if not full:
                    rec = {i: (v[0], v[1], v[2] * v[2]) for i, v in rec.items()}
                fa.fold_record(st, hop, rec, HPR, full_cycle=full)
            if full:
                self.assertEqual((st.arc, st.hop0, st.n_flip), (2, hops[400], 1))
                self.assertTrue(st.last_break.get("flip"))
                want = dop_only(sky, hops[-1], hops[400])
            else:
                self.assertEqual((st.arc, st.n_flip), (1, 0))
                want = dop_only(sky, hops[-1], hops[0])
            self.assertLess(abs(st.adr - want), 0.01, (full, st.adr, want))

    def test_fleet_abs_is_the_received_fraction(self):
        """Instances with arbitrary phi0 (NCO origin plus gauge) and a common replica anchor
        ang0: ((ang0 - phi0) - arg A)/2pi is the received phase's fraction on every instance, and
        the squared period folds a sign flip away."""
        random.seed(3)
        for truth in (0.07, 0.43, 0.81):
            ang0 = random.uniform(0, 2 * math.pi)
            insts = []
            for i in range(12):
                phi0 = random.uniform(-math.pi, math.pi)
                # Phi_rx = Phi_cmd - arg(A)/2pi in the replica's reference (exp(+i phi0) A)
                A = random.uniform(0.5, 1.5) * cmath.exp(
                    1j * (ang0 - 2 * math.pi * truth - phi0 + random.gauss(0, 0.01))
                )
                insts.append((A, ang0, phi0))
            frac, spread, n = fa.fleet_abs(insts, 1.0)
            self.assertEqual(n, 12)
            self.assertLess(abs((frac - truth + 0.5) % 1.0 - 0.5), 0.003, (frac, truth))
            self.assertLess(spread, 0.005)
            flipped = [(-A if k % 3 == 0 else A, a0, p0) for k, (A, a0, p0) in enumerate(insts)]
            frac2, _s, _n = fa.fleet_abs(flipped, 0.5)
            self.assertLess(abs((frac2 - truth % 0.5 + 0.25) % 0.5 - 0.25), 0.003)
        # NaN anchors and empty prompts are left out
        self.assertIsNone(fa.fleet_abs([(1j, float("nan"), 0.0), (0j, 1.0, 0.0)]))

    def test_frames_publish_the_absolute_fraction(self):
        """Through TelemFrames carrying REC_ANG0 and REC_PHI0: abs at the publish hop and abs0 at
        the arc's first record are the received phase's fraction (commanded plus residual). The
        producer keeps the export continuous: the kernel's anchor jumps at re-pins and phi0
        jumps with it, and an inter-pol gauge g turns phi0 by +g and the export by -g. The fold
        follows the export, so abs0 + cycles - abs is the gauge's change, nothing else."""
        import sys
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import test_telem
        from gnss_broker import telem

        sky = Sky(n_inst=3)
        n_rec = 4
        insts = ("cx19.0", "cx20.0", "cx21.0")

        def cmd_frac(hop):
            # the commanded phase's fraction at the record: nominal f_c t plus the commanded
            # Doppler's advance, from absolute sample 0 (exact in rationals)
            t = Fraction(hop) / fa.HPS
            return float((t * int(FC) + t * Fraction(sky.dop_cmd)) % 1)

        def gauge(hop):
            return 0.8 * math.sin(2 * math.pi * (hop - HOP0) / (40.0 * HPR))  # radians

        def build(full):
            frames = {}
            for win in range(100, 120):
                for i, inst in enumerate(insts):
                    rows = {}
                    for r in range(n_rec):
                        hop = (win * n_rec + r) * HPR
                        repin = 0.37 * ((hop - HOP0) // (3 * HPR))  # the anchor's steps
                        ang0 = 2 * math.pi * cmd_frac(hop) + repin
                        phi0 = repin + sky.phi0[i] + gauge(hop)
                        # the export: continuous, the instance's constant in, the gauge's -g in
                        ph = -2 * math.pi * sky.phi_res(hop) - sky.phi0[i] - gauge(hop)
                        A = sky.amp[i] * cmath.exp(1j * ph)
                        rows[(r, 0, telem.REC_P_RE)] = 2.0 * A.real
                        rows[(r, 0, telem.REC_P_IM)] = 2.0 * A.imag
                        rows[(r, 0, telem.REC_DOPPLER)] = sky.dop_cmd
                        rows[(r, 0, telem.REC_TRIM_INC)] = 0.0
                        rows[(r, 0, telem.REC_PROJ_COST)] = -1.0
                        rows[(r, 0, telem.REC_ANG0)] = (ang0 + math.pi) % (2 * math.pi) - math.pi
                        rows[(r, 0, telem.REC_PHI0)] = (phi0 + math.pi) % (2 * math.pi) - math.pi
                    raw = test_telem._make_frame(
                        inst=inst, win=win, n_rec=n_rec, n_prn=1, hops_per_record=HPR, rows=rows
                    )
                    frames.setdefault(win, {})[inst] = telem.TelemFrame(
                        telem._HDR.unpack_from(raw, 0), raw, 0.0
                    )
            return frames

        for full in (True, False):
            fl = fa.FleetAdr(hpr=HPR, full_cycle=full)
            fl.fold_windows(FakeClient(build(full)), "gps_l5", {1}, now=1000.0)
            pub = fl.publish(FC, 1000.0)[1]
            mod = 1.0 if full else 0.5
            self.assertEqual((pub["full_cycle"], pub["abs_mod"]), (full, mod))
            st = fl.sats[1]
            for got, hop in ((pub["abs"], st.hop), (pub["abs0"], st.hop0)):
                want = (cmd_frac(hop) + sky.phi_res(hop)) % mod
                # float32 slots: ~1e-6 rad on the angles, ~1e-7 on the prompt
                err = (got[0] - want + mod / 2) % mod - mod / 2
                self.assertLess(abs(err), 1e-4, (full, got, want))
                self.assertEqual(got[2], 3)
                self.assertLess(got[1], 1e-4)
            # the fold's own phase since hop0 plus abs0 lands on abs, up to the gauge's change
            dg = (gauge(st.hop) - gauge(st.hop0)) / (2 * math.pi)
            drift = (pub["abs0"][0] + pub["cycles"] - dg - pub["abs"][0]) % mod
            self.assertLess(min(drift, mod - drift), 2e-3, (full, drift, dg))


class OneInstance(unittest.TestCase):
    """A one-receiver instrument (min_inst 1, the bladeRF): its own hop rate and record length,
    and no instances to agree, so silence is judged on one instance's steps over
    SOLO_POOL_REC records."""

    BHPS = Fraction(1920000)
    BHPR = 1920

    def fold(self, st, rec, n, hop0=1920 * 10**6):
        out = []
        for k in range(n):
            hop = hop0 + k * self.BHPR
            out.append(
                fa.fold_record(
                    st,
                    hop,
                    rec(hop),
                    self.BHPR,
                    hps=self.BHPS,
                    min_inst=1,
                    grid_hops=1920000,
                )
            )
        return out

    def test_steady_carrier_is_one_arc(self):
        sky = Sky(n_inst=1, noise_rad=0.3, seed=3)
        st = fa.SatAdr()
        ok = self.fold(st, lambda hop: sky.record(hop, None, insts=[0]), 3000)
        self.assertTrue(all(ok[1:]), "every record after the first extends the arc")
        self.assertFalse(st.silent)
        self.assertEqual(st.n, 3000)
        self.assertTrue(st.grid, "1 s grid hops are snapshotted at the receiver's rate")

    def test_noise_goes_silent_then_a_carrier_starts_a_new_arc(self):
        rng = random.Random(5)

        def noise(hop):
            return {0: (-2182.9, 0.0, cmath.exp(1j * rng.uniform(-math.pi, math.pi)))}

        st = fa.SatAdr()
        ok = self.fold(st, noise, 400)
        self.assertTrue(st.silent, "noise steps disagree over the pool")
        self.assertLess(
            ok.count(True), 80, "the arc stopped extending within tens of records"
        )
        arc = st.arc
        sky = Sky(n_inst=1, noise_rad=0.3, seed=4)
        self.fold(
            st,
            lambda hop: sky.record(hop, None, insts=[0]),
            600,
            hop0=1920 * 10**6 + 400 * 1920,
        )
        self.assertFalse(st.silent, "a steady carrier leaves silence")
        self.assertGreater(st.arc, arc, "and starts a new arc")
        self.assertGreater(st.n, 400)


class PulseSky(Sky):
    """Sky with what CHORD shows (12-13): a model Doppler off by `resid_hz`, and a phase excursion
    common to every instance, +step cycles over [a, b) ms of every 100 ms of absolute time."""

    T0 = 1797022951.0 + 3.815e-6  # frame 0, UTC s
    A_MS, B_MS, STEP = 93.2, 98.8, 0.2

    def start_ms(self, hop):
        return ((self.T0 % 0.1) * 1e3 + float(Fraction(hop * 1000) / fa.HPS % 100)) % 100.0

    def excursion(self, hop):
        """What a record starting at `hop` reads: arg of the record's mean phasor, cycles."""
        s = self.start_ms(hop)
        rec = HPR * 1e3 / HPS
        ov = 0.0
        for sh in (-100.0, 0.0, 100.0):
            ov += max(0.0, min(s + rec, self.B_MS + sh) - max(s, self.A_MS + sh))
        return cmath.phase((rec - ov) + ov * cmath.exp(2j * math.pi * self.STEP)) / (2 * math.pi)

    def phi_res(self, hop):
        return Sky.phi_res(self, hop) + self.excursion(hop)

    def smooth(self, hop, hop0):
        """the received Doppler-only phase without the excursion: what a consumer wants"""
        return (
            self.dop_cmd * (self.t(hop) - self.t(hop0))
            + Sky.phi_res(self, hop)
            - Sky.phi_res(self, hop0)
        )


class RateAidAndSkip(unittest.TestCase):
    """The rate-aided unwrap and the skip window (fleetadr module note)."""

    def fold(self, sky, hops, **kw):
        st = fa.SatAdr()
        prev = None
        for hop in hops:
            fa.fold_record(st, hop, sky.record(hop, prev), HPR, **kw)
            prev = hop
        return st

    def clean_hops(self, sky, n):
        """n consecutive hops, starting on the first record after an excursion (so the records the
        rate is first read from are clean) and ending outside one"""
        h0 = HOP0
        while not (abs(sky.excursion(h0 - HPR)) > 1e-9 and abs(sky.excursion(h0)) < 1e-9):
            h0 += HPR
        hops = [h0 + k * HPR for k in range(n)]
        while abs(sky.excursion(hops[-1])) > 1e-9:
            hops.append(hops[-1] + HPR)
        return hops

    def test_a_standing_rate_with_a_common_excursion_slips_the_plain_unwrap(self):
        """Model 16 Hz off (0.168 cycle a record) and the common excursion on top (+-0.10): the
        squared fold's quarter cycle is crossed on every instance at once, and always the same way.
        Unwrapped about the standing rate, nothing slips. Either sign of the residual. (On
        GuoWang's half-zeroed replica the excursion reaches 0.15 and 8-10 Hz is enough.)"""
        for hz in (16.0, -16.0):
            sky = PulseSky(n_inst=16, resid_hz=hz)
            hops = self.clean_hops(sky, 2000)
            want = sky.smooth(hops[-1], hops[0])
            plain = self.fold(sky, hops)
            self.assertEqual(plain.arc, 1)
            err = plain.adr - want
            self.assertGreater(abs(err), 2.0, "the plain unwrap slips many half cycles: %r" % err)
            self.assertLess(abs(err - 0.5 * round(err / 0.5)), 1e-2, "by half cycles")
            self.assertLess(err * hz, 0.0, "every slip the same way, against the residual rate")
            sky = PulseSky(n_inst=16, resid_hz=hz)
            aided = self.fold(sky, hops, rate_aid=True)
            self.assertEqual(aided.arc, 1)
            self.assertLess(abs(aided.adr - want), 2e-3, (aided.adr, want))
            self.assertLess(abs(abs(aided.rate) - 16.0 * HPR / HPS), 0.01, aided.rate)

    def test_the_aided_fold_is_the_plain_fold_at_a_small_rate(self):
        hops = [HOP0 + k * HPR for k in range(600)]
        a = self.fold(Sky(), hops)
        b = self.fold(Sky(), hops, rate_aid=True)
        self.assertEqual(a.adr, b.adr)
        self.assertEqual((a.arc, a.n), (b.arc, b.n))

    def test_the_aided_fold_starts_inside_a_standing_rate(self):
        """An arc that starts with the model already 15 Hz off (0.157 a record) has no estimate for
        its first records: they unwrap plainly, which holds below a quarter cycle, and the rate is
        in force within RATE_MIN records of clean increments."""
        sky = Sky(n_inst=16, resid_hz=15.0)
        hops = [HOP0 + k * HPR for k in range(300)]
        st = self.fold(sky, hops, rate_aid=True)
        self.assertEqual(st.arc, 1)
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[0])), 1e-3)
        self.assertLess(abs(abs(st.rate) - 15.0 * HPR / HPS), 0.005)

    def test_noise_still_ends_the_arc_under_rate_aid(self):
        """The brownout of TestFold, aided: silence is judged as before, and the estimate made
        from noise is dropped with the arc when the gap is long."""
        sky = Sky(n_inst=12)
        hops = [HOP0 + k * HPR for k in range(700)]
        st = fa.SatAdr()
        prev = None
        for k, hop in enumerate(hops):
            rec = sky.record(hop, prev)
            if 200 <= k < 500:
                rec = TestFold._fade(rec, range(12), 0.01, True)
            fa.fold_record(st, hop, rec, HPR, rate_aid=True)
            prev = hop
        self.assertEqual(st.arc, 2)
        self.assertEqual(st.hop0, hops[500])
        self.assertLess(abs(st.adr - dop_only(sky, hops[-1], hops[500])), 1e-3)

    def test_the_window_is_absolute_time(self):
        f = fa.FleetAdr(skip_ms=(93.0, 99.0, 100.0))
        self.assertTrue(f._clean(HOP0), "no frame-0 time yet: nothing is skipped")
        f.set_t0(PulseSky.T0)
        sky = PulseSky()
        hops = [HOP0 + k * HPR for k in range(20000)]
        dirty = [h for h in hops if not f._clean(h)]
        rec = HPR * 1e3 / HPS
        self.assertLess(abs(len(dirty) / 20000.0 - (6.0 + rec) / 100.0), 0.01)
        for h in hops[:3000]:
            s = sky.start_ms(h)
            inside = (93.0 - rec) < s < 99.0
            self.assertEqual(f._clean(h), not inside, s)
            if f._clean(h):
                self.assertLess(abs(sky.excursion(h)), 1e-9, "the mask covers the excursion")
        with self.assertRaises(ValueError):
            fa.FleetAdr(skip_ms=(99.0, 93.0, 100.0))

    def test_rows_and_grid_come_from_records_outside_the_window(self):
        """The live state at a record on the excursion is ~0.1 cycle off; the published row is the
        last record before it, exact, and no grid snapshot sits on a masked record."""
        sky = PulseSky(n_inst=16, resid_hz=0.3)
        f = fa.FleetAdr(skip_ms=(93.0, 99.0, 100.0), rate_aid=True)
        f.set_t0(PulseSky.T0)
        hops = [HOP0 + k * HPR for k in range(3000)]
        # end on the record with the largest excursion
        last = max(range(2900, 3000), key=lambda k: abs(sky.excursion(hops[k])))
        hops = hops[: last + 1]
        st = f.sats[7] = fa.SatAdr()
        prev = None
        for hop in hops:
            fa.fold_record(
                st, hop, sky.record(hop, prev), HPR, rate_aid=True, clean=f._clean(hop), grid_hops=4 * HPR
            )
            prev = hop
            st.t = 1.0
        self.assertGreater(abs(sky.excursion(hops[-1])), 0.09)
        self.assertGreater(abs(st.adr - sky.smooth(hops[-1], hops[0])), 0.09, "the live state is on it")
        row = f.publish(FC, 1.0)[7]
        self.assertLess(row["hop"], hops[-1])
        self.assertGreaterEqual(row["hop"], hops[-1] - 2 * HPR)
        self.assertTrue(f._clean(row["hop"]))
        self.assertLess(abs(row["dop_cycles"] - sky.smooth(row["hop"], hops[0])), 2e-3)
        self.assertEqual(row["n_rec"], (row["hop"] - hops[0]) // HPR + 1)
        nominal = float(Fraction(row["hop"] - hops[0]) / fa.HPS * Fraction(int(FC)))
        self.assertLess(abs(row["cycles"] - nominal - row["dop_cycles"]), 0.02)
        for gh in (g[0] for g in st.grid):
            self.assertTrue(f._clean(gh))
        for g in row["g_hist"]:
            self.assertLess(abs(g[1] - sky.smooth(g[0], hops[0])), 2e-3)
        # without the window the row is the live record
        f2 = fa.FleetAdr(rate_aid=True)
        f2.sats[7] = st
        self.assertEqual(f2.publish(FC, 1.0)[7]["hop"], hops[-1])


class TimeCode(unittest.TestCase):
    """The IRIG-B time code on the sampling phase, taken out per record (fleetadr module note, irigcode)."""

    T0 = 1797022951.0 + 3.89e-6

    def test_frames_fold_and_publish_without_the_time_code(self):
        from gnss_broker import irigcode

        model = irigcode.IrigModel()
        hps = float(fa.HPS)

        class CodeSky(Sky):
            def phi_res(s, hop):
                t = TimeCode.T0 + hop / hps
                # what the record reads: the code's excursion (the received phase advanced)
                return Sky.phi_res(s, hop) - model.excursion(t, HPR / hps, FC)

        wins = range(4000, 4058)  # ~2.4 s of records, every marker and many bits; the last record on a marker
        for on in (False, True):
            sky = CodeSky(n_inst=2)
            frames = TestFrames._frames(sky, wins)
            fl = fa.FleetAdr(hpr=HPR, irig=model if on else None, carrier_hz=FC)
            fl.set_t0(self.T0)
            fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
            st = fl.sats[1]
            self.assertEqual(st.arc, 1)
            err = []
            hops = [(w * 4 + r) * HPR for w in wins for r in range(4)]
            # the accumulator at the end, against the phase without the code (the record ends where the code is
            # low or high; the worst record over the window tells which)
            smooth = sky.dop_cmd * (hops[-1] - hops[0]) / hps + Sky.phi_res(sky, hops[-1]) - Sky.phi_res(sky, hops[0])
            exc_end = model.excursion(self.T0 + hops[-1] / hps, HPR / hps, FC)
            exc_0 = model.excursion(self.T0 + hops[0] / hps, HPR / hps, FC)
            self.assertGreater(abs(exc_end - exc_0), 0.05, "the test must end on a different level of the code")
            if on:
                self.assertLess(abs(st.adr - smooth), 2e-3, (st.adr, smooth))
            else:
                # without the correction the fold carries the code's excursion at both ends
                self.assertLess(abs(st.adr - (smooth - (exc_end - exc_0))), 2e-3)
        # and the rotation is the identity without a frame-0 time
        fl = fa.FleetAdr(hpr=HPR, irig=model, carrier_hz=FC)
        self.assertIsNone(fl._irig_rot(hops[0]))


class TimeCodeSegmentsAndGuard(unittest.TestCase):
    """The squared fold's per-segment correction, and the guard that follows the site's changes (module note)."""

    T0 = 1797022951.0 + 3.89e-6

    def test_a_straddling_squared_record_is_corrected_per_segment(self):
        """A record whose head (30%) holds a marker and whose tail carries the opposite sign: S rebuilt from
        segments rotated by their own means reads the clean phase; the whole-record rotation squared does not."""
        from gnss_broker import irigcode

        model = irigcode.IrigModel()
        hps = float(fa.HPS)
        dur = HPR / hps
        fl = fa.FleetAdr(hpr=HPR, irig=model, carrier_hz=FC)
        fl.set_t0(self.T0)
        # of ~2 s of records, the one whose head (30%) and tail read the most different excursions
        hf = 0.3

        def split(h):
            base, t = fl._rec_time(h)  # record times after a whole second, as the fold keeps them
            return abs(cmath.phase(model.phasor(t, t + hf * dur, FC, base) / model.phasor(t + hf * dur, t + dur, FC, base)))

        hop = max((HOP0 + k * HPR for k in range(200)), key=split)
        base, t = fl._rec_time(hop)
        pH = model.phasor(t, t + hf * dur, FC, base)
        pT = model.phasor(t + hf * dur, t + dur, FC, base)
        self.assertGreater(abs(cmath.phase(pH / pT)) / (2 * math.pi), 0.1, "the segments read different excursions")
        Ht, Tt = 0.3 * cmath.exp(0.7j), -0.7 * cmath.exp(0.7j)  # the overlay flips at the boundary
        H, T = Ht * pH, Tt * pT  # as measured (unit-normalised phasors: phase only)
        A = H + T
        rec = {0: (0.0, 0.0, H * H + T * T, -1.0, 0, 0, A, 0.0, 0.0, H, hf)}
        out, exc = fl._irig_correct(hop, {1: rec})
        S2 = out[1][0][2]
        clean = Ht * Ht + Tt * Tt
        self.assertLess(abs(cmath.phase(S2 / clean)) / (4 * math.pi), 1e-9)
        rot = model.phasor(t, t + dur, FC, base).conjugate()
        whole = (H * H + T * T) * rot * rot
        self.assertGreater(abs(cmath.phase(whole / clean)) / (4 * math.pi), 0.02, "the whole-record rotation is off")
        self.assertEqual(set(exc), {"model", "off", "date0"})

    def _run(self, truth, periods=5, dates=7168):
        """fold frames whose records carry `truth`'s excursion (an IrigModel or None) through a FleetAdr whose
        configured model has date shift `dates`; returns the log lines and the model in force at the end"""
        from gnss_broker import irigcode

        hps = float(fa.HPS)

        class CodeSky(Sky):
            def phi_res(s, hop):
                if truth is None:
                    return Sky.phi_res(s, hop)
                t = self.T0 + hop / hps
                return Sky.phi_res(s, hop) - cmath.phase(truth.phasor(t, t + HPR / hps, FC)) / (2 * math.pi)

        lines = []
        fl = fa.FleetAdr(hpr=HPR, irig=irigcode.IrigModel(date_shift_days=dates), carrier_hz=FC, log=lines.append)
        fl.set_t0(self.T0)
        sky = CodeSky(n_inst=2, noise_rad=0.02, seed=7)
        w0, per = 4000, 120  # 120 windows (480 records, ~5 s of records) per guard period
        for p in range(periods + 1):
            frames = TestFrames._frames(sky, range(w0 + p * per, w0 + (p + 1) * per))
            fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0 + 61.0 * p)
        return lines, fl.irig_active

    def setUp(self):
        self._n = fa.GUARD_MIN_N
        fa.GUARD_MIN_N = 300

    def tearDown(self):
        fa.GUARD_MIN_N = self._n

    def test_the_guard_keeps_a_model_that_fits(self):
        from gnss_broker import irigcode

        lines, act = self._run(irigcode.IrigModel())
        self.assertEqual(act, "model")
        self.assertFalse([x for x in lines if "SWITCH" in x or "WARN" in x], lines)
        self.assertTrue([x for x in lines if x.startswith("FADR IRIG gps_l5: in force 'model'")], lines)

    def test_the_guard_turns_the_correction_off_when_the_code_goes_away(self):
        lines, act = self._run(None)
        self.assertEqual(act, "off")
        self.assertTrue([x for x in lines if "FADR IRIG SWITCH" in x and "'off'" in x], lines)

    def test_the_guard_follows_a_corrected_date(self):
        from gnss_broker import irigcode

        lines, act = self._run(irigcode.IrigModel(date_shift_days=0), periods=7)
        self.assertEqual(act, "date0")


class TimeCodePrecision(unittest.TestCase):
    """12-13 18:35Z: a squared record whose code-period boundary sits ns from its start made a head segment shorter
    than an absolute double resolves (~0.24 us at today's epoch): line_mean divided by zero and the whole fold of
    gw_1202, gps_l1ca, glo_l1of/l2of and bds_b1i failed. Record times are now relative to a whole second, and a
    model fault passes the hop through uncorrected."""

    T0 = 1797022951.0 + 3.89e-6

    def fl(self, **kw):
        from gnss_broker import irigcode

        f = fa.FleetAdr(hpr=HPR, irig=irigcode.IrigModel(), carrier_hz=1202.025e6, **kw)
        f.set_t0(self.T0)
        return f

    def test_record_times_keep_their_precision(self):
        f = self.fl()
        for k in (0, 1, 12345, 10**7 + 3):
            hop = HOP0 + k * HPR
            base, off = f._rec_time(hop)
            self.assertTrue(0.0 <= off < 1.0)
            self.assertLess(abs((base + off) - (self.T0 + hop / float(fa.HPS))), 1e-6)

    def test_a_boundary_ns_from_the_record_start_does_not_fail(self):
        f = self.fl()
        for hf in (1.000001e-6, 1e-5, 0.5, 1 - 1e-5, 1 - 1.000001e-6):
            for k in range(300):
                rec = {i: (0.0, 0.0, 1 + 0j, -1.0, 0, 0, 1 + 0j, 0.0, 0.0, 0.4 + 0.1j, hf) for i in range(4)}
                out, exc = f._irig_correct(HOP0 + k * HPR, {1: rec})
                for v in out[1].values():
                    self.assertTrue(math.isfinite(v[2].real) and math.isfinite(v[6].imag))
        self.assertEqual(f._irig_err, 0)

    def test_a_model_fault_folds_the_hop_uncorrected(self):
        lines = []
        f = self.fl(log=lines.append)

        def boom(*a, **k):
            raise ZeroDivisionError("test")

        f.irig.phasor = boom
        rec = {i: (0.0, 0.0, 1 + 0j, -1.0, 0, 0, 1 + 0j, 0.0, 0.0, 1 + 0j, 1.0) for i in range(4)}
        out, exc = f._irig_correct(HOP0, {1: rec})
        self.assertIs(out[1], rec)
        self.assertIsNone(exc)
        self.assertTrue(lines and lines[0].startswith("FADR IRIG ERROR (1 so far)"), lines)
        # and through fold_windows: the chain still folds
        sky = Sky(n_inst=2)
        frames = TestFrames._frames(sky, range(4000, 4012))
        n = f.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        self.assertEqual(n, 12)
        self.assertEqual(f.sats[1].arc, 1)


class PathBHead(unittest.TestCase):
    """CHORD's N^2 path exports the record head x sqrt(hf), clipped where the pack's latched scale overdrives it
    (fleetadr module note). head_scale rescales it before the segments are formed; a clipped record, or one whose
    frame lost the record the scale was latched on, is passed on unsplit and corrected as one."""

    T0 = 1797022951.0 + 3.89e-6

    @staticmethod
    def _frame(hfs, a=0.8 + 0.6j, flip=-1.0, export="path-b", present=None, inst="cx19.0", win=100):
        """one frame of PRN 1 records: true head hf x a, tail (1 - hf) x a x flip (an overlay that changes sign at
        the boundary), the head exported as path B does (x sqrt(hf)) or exactly ('true'). Returns the frame and
        {r: (true H, true T)}."""
        import sys
        import os

        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import test_telem
        from gnss_broker import telem

        rows, truth = {}, {}
        for r, hf in enumerate(hfs):
            Ht, Tt = hf * a, (1.0 - hf) * a * flip
            A = Ht + Tt
            He = Ht * (math.sqrt(hf) if export == "path-b" else 1.0)
            rows[(r, 0, telem.REC_P_ENERGY)] = 1.0
            rows[(r, 0, telem.REC_P_RE)] = A.real
            rows[(r, 0, telem.REC_P_IM)] = A.imag
            rows[(r, 0, telem.REC_PH_RE)] = He.real
            rows[(r, 0, telem.REC_PH_IM)] = He.imag
            rows[(r, 0, telem.REC_PH_ENERGY)] = hf
            truth[r] = (Ht, Tt)
        raw = test_telem._make_frame(n_rec=len(hfs), n_prn=1, present=present, rows=rows, inst=inst, win=win)
        return telem.TelemFrame(telem._HDR.unpack_from(raw, 0), raw, 0.0), truth

    def test_the_head_is_rescaled_and_s_is_the_two_segment_sum(self):
        f, truth = self._frame([0.30, 0.33, 0.36, 0.39])  # drives up to sqrt(0.39 / 0.30) = 1.14
        counts = {}
        got = fa.records_of_frame(f, {1}, head_scale=True, counts=counts)[1]
        for r, (Ht, Tt) in truth.items():
            v = got[r]
            self.assertLess(abs(v[9] - Ht), 1e-6, r)
            self.assertLess(abs(v[2] - (Ht * Ht + Tt * Tt)), 1e-6, r)
            self.assertAlmostEqual(v[10], [0.30, 0.33, 0.36, 0.39][r], places=6)
        self.assertEqual(counts, {"scaled": 4})
        # without head_scale the same frame decodes to the composite: S is not the segments' sum
        raw = fa.records_of_frame(f, {1})[1]
        Ht, Tt = truth[0]
        self.assertGreater(abs(raw[0][2] - (Ht * Ht + Tt * Tt)), 0.05)

    def test_a_head_the_pack_overdrove_is_passed_on_unsplit(self):
        """record 0 latched the scale at hf 0.10; record 1's head is driven sqrt(0.9 / 0.1) = 3x and clipped"""
        f, truth = self._frame([0.10, 0.90, 0.11, 0.12])
        counts = {}
        got = fa.records_of_frame(f, {1}, head_scale=True, counts=counts)[1]
        plain = fa.records_of_frame(f, {1})[1]
        v = got[1]
        self.assertEqual(v[10], 1.0)
        self.assertEqual(v[9], v[6])  # H = A
        self.assertEqual(v[2], plain[1][2])  # S as exported
        for r in (0, 2, 3):
            self.assertLess(abs(got[r][9] - truth[r][0]), 1e-6, r)
        self.assertEqual(counts, {"scaled": 3, "unsplit": 1})

    def test_a_frame_that_lost_the_latch_record_is_passed_on_unsplit(self):
        f, _ = self._frame([0.30, 0.33, 0.36, 0.39], present=0b1110)
        got = fa.records_of_frame(f, {1}, head_scale=True)[1]
        self.assertEqual(sorted(got), [1, 2, 3])
        self.assertTrue(all(v[10] == 1.0 and v[9] == v[6] for v in got.values()))

    def test_the_option_names_every_sender_or_some_nodes(self):
        self.assertIsNone(fa.FleetAdr(hpr=HPR).head_scale)
        self.assertIs(fa.FleetAdr(hpr=HPR, head_scale="path-b").head_scale, True)
        self.assertEqual(fa.FleetAdr(hpr=HPR, head_scale="path-b:cx19, cx27").head_scale, frozenset({"cx19", "cx27"}))
        with self.assertRaises(ValueError):
            fa.FleetAdr(hpr=HPR, head_scale="sqrt")
        # through the fold: only cx19's records are rescaled
        frames = {}
        for w in range(100, 103):
            for inst in ("cx19.0", "cx20.0"):
                frames.setdefault(w, {})[inst] = self._frame([0.30, 0.33, 0.36, 0.39], inst=inst, win=w)[0]
        fl = fa.FleetAdr(hpr=HPR, head_scale="path-b:cx19")
        fl.fold_windows(FakeClient(frames), "gps_l5", {1}, now=1000.0)
        self.assertEqual(fl.head_counts, {"scaled": 3 * 4})

    def test_the_corrected_phase_is_clean_only_with_the_head_rescaled(self):
        """the per-segment test's record (head 30% in a marker, the overlay flipping at the boundary), exported as
        path B does: rescaled, the correction reads the clean phase; as exported it does not."""
        from gnss_broker import irigcode

        model = irigcode.IrigModel()
        hps = float(fa.HPS)
        dur = HPR / hps
        fl = fa.FleetAdr(hpr=HPR, irig=model, carrier_hz=FC, head_scale="path-b")
        fl.set_t0(self.T0)
        hf = 0.3

        def split(h):
            base, t = fl._rec_time(h)
            return abs(cmath.phase(model.phasor(t, t + hf * dur, FC, base) / model.phasor(t + hf * dur, t + dur, FC, base)))

        hop = max((HOP0 + k * HPR for k in range(200)), key=split)
        base, t = fl._rec_time(hop)
        pH = model.phasor(t, t + hf * dur, FC, base)
        pT = model.phasor(t + hf * dur, t + dur, FC, base)
        Ht, Tt = 0.3 * cmath.exp(0.7j), -0.7 * cmath.exp(0.7j)
        H, T = Ht * pH, Tt * pT  # as received
        A = H + T
        clean = Ht * Ht + Tt * Tt
        for scale, want_clean in ((True, True), (False, False)):
            He = H * math.sqrt(hf)  # as path B exports it
            if scale:
                Hd = He / math.sqrt(hf)  # what records_of_frame makes of it
            else:
                Hd = He
            Td = A - Hd
            rec = {0: (0.0, 0.0, Hd * Hd + Td * Td, -1.0, 0, 0, A, 0.0, 0.0, Hd, hf)}
            out, _ = fl._irig_correct(hop, {1: rec})
            err = abs(cmath.phase(out[1][0][2] / clean)) / (4 * math.pi)
            if want_clean:
                self.assertLess(err, 1e-9)
            else:
                self.assertGreater(err, 0.01)

    def test_an_unsplit_instance_is_rotated_as_one_and_the_split_ones_per_segment(self):
        """one instance unsplit (hf 1) among split ones: it gets the whole-record rotation, S2 = S r^2; the split
        instances keep the per-segment rotation of the hop's median split"""
        from gnss_broker import irigcode

        model = irigcode.IrigModel()
        fl = fa.FleetAdr(hpr=HPR, irig=model, carrier_hz=FC)
        fl.set_t0(self.T0)
        hop = HOP0 + 37 * HPR
        A = 0.6 + 0.8j
        H = 0.3 * A
        T = A - H
        split = (0.0, 0.0, H * H + T * T, -1.0, 0, 0, A, 0.0, 0.0, H, 0.3)
        recs = {1: {0: (0.0, 0.0, A * A, -1.0, 0, 0, A, 0.0, 0.0, A, 1.0), 1: split, 2: split}}
        out, exc = fl._irig_correct(hop, recs)
        r = cmath.exp(-2j * math.pi * exc["model"])
        self.assertLess(abs(out[1][0][2] - A * A * r * r), 1e-12)
        base, t = fl._rec_time(hop)
        dur = HPR / float(fa.HPS)
        rH = model.phasor(t, t + 0.3 * dur, FC, base).conjugate()
        rT = model.phasor(t + 0.3 * dur, t + dur, FC, base).conjugate()
        want = (H * rH) ** 2 + (T * rT) ** 2
        for i in (1, 2):
            self.assertLess(abs(out[1][i][2] - want), 1e-12, i)

    def test_a_record_skipped_before_the_first_decoded_one_leaves_the_frame_unsplit(self):
        """record 0 of PRN 1 has no prompt energy in the telemetry but may have run on the node, where the pack
        latched its scale: the frame's later records are passed on unsplit"""
        from gnss_broker import telem

        f, _ = self._frame([0.30, 0.33, 0.36, 0.39])
        off = telem._HDR_BYTES + telem.REC_P_ENERGY * 4  # record 0, PRN row 0
        buf = bytearray(f._buf)
        buf[off:off + 4] = bytes(4)
        f2 = telem.TelemFrame(telem._HDR.unpack_from(bytes(buf), 0), bytes(buf), 0.0)
        got = fa.records_of_frame(f2, {1}, head_scale=True)[1]
        self.assertEqual(sorted(got), [1, 2, 3])
        self.assertTrue(all(v[10] == 1.0 and v[9] == v[6] for v in got.values()))
