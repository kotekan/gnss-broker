"""The C++ fleet ADR fold (native/fadr.cpp) against the Python one: the same bits in every published
field, the same arc ends, guard sums and log lines, on every stream the Python fold's own tests use
and on random ones.

    python3 -m gnss_broker.test_fadr_native
"""
import cmath
import math
import os
import random
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import test_telem as wire  # noqa: E402
from gnss_broker import fleetadr as fa  # noqa: E402
from gnss_broker import irigcode, native, telem  # noqa: E402
from gnss_broker import test_fleetadr as tf  # noqa: E402

FC = 1176.45e6
T0 = 1797022951.0 + 3.89e-6
BREAK = ("hop", "n_rec", "gap_rec", "dark_rec", "silent_rec", "noenergy_rec", "n_usable", "n_vouch")
_Fold = fa.FleetAdr  # before a test puts Paired in its place


class Paired(_Fold):
    """FleetAdr with the C++ fold beside it; any difference is an AssertionError."""

    n_pass = 0

    def __init__(self, *a, log=None, **k):
        self.lines = []
        super().__init__(*a, log=self._line, **k)
        self._user_log, self.other = log, None
        if self.skip is None:
            self.other_lines = []
            self.other = fa.NativeFleetAdr(*a, log=self.other_lines.append, **k)

    def _line(self, x):
        self.lines.append(x)
        if self._user_log is not None:
            self._user_log(x)

    def set_t0(self, t0):
        super().set_t0(t0)
        if self.other is not None:
            self.other.set_t0(t0)

    def fold_windows(self, client, chain, prns, now):
        n = super().fold_windows(client, chain, prns, now)
        if self.other is None:
            return n
        assert self.other.fold_windows(client, chain, prns, now) == n
        Paired.n_pass += 1
        a, b = super().publish(FC, now), self.other.publish(FC, now)
        assert list(a) == list(b), (list(a), list(b))
        for p in a:
            for key in a[p]:
                assert repr(a[p][key]) == repr(b[p][key]), (p, key, a[p][key], b[p][key])
        assert list(self.sats) == list(self.other.sats)
        for p, s in self.sats.items():
            t = self.other.sats[p]
            assert (s.silent, s.arc, s.hop, s.n) == (t.silent, t.arc, t.hop, t.n)
            for i in s.inst_prev:
                lvl, x = s.lvl.get(i, (0.0, 0)), s.inst_x.get(i)
                want = (lvl[0], lvl[1], x is not None, x or 0.0, s.rate, s.run, s.dark, s.noenergy)
                got = self.other.probe(p, i)
                assert want == got, (p, i, want, got)
            if t.last_break is not None:  # the C++ side holds only this pass's
                for key in BREAK + ("inst_lag_rec", "flip"):
                    assert repr(s.last_break.get(key)) == repr(t.last_break.get(key)), (p, key)
        assert repr(self._g) == repr(self.other._g), (self._g, self.other._g)
        assert self.irig_active == self.other.irig_active
        assert self.head_counts == self.other.head_counts
        assert self.lines == self.other_lines, (self.lines[-1:], self.other_lines[-1:])
        return n


class Client(object):
    """The ring of a TelemClient: windows arrive one by one, senders apart."""

    def __init__(self):
        self.ring = {}

    def windows(self, chain, lag=1):
        return sorted(self.ring)

    def frame_set(self, chain, win):
        return dict(self.ring.get(win, {}))


def stream(rng, n_pass, insts, prns, unsigned=False, hpr=2048, wins_per_pass=12):
    """Yields (client, now) per pass: satellites with a steady carrier, private phases per sender,
    noise from none to all of the signal, sign flips, fades, straddled records, and now and then a
    lost record, a late or absent sender, a gap, a row without energy or with a bad slot, a
    satellite that sets, an F-engine re-base."""
    T = telem
    c = Client()
    sat = {
        p: dict(
            f=rng.uniform(-12, 12),
            dop=rng.uniform(-4e3, 4e3),
            noise=rng.choice([0.0, 0.05, 0.3, 1.0]),
            amp=rng.uniform(0.3, 2.0),
            flips=rng.random() < 0.5,
        )
        for p in prns
    }
    ph = {(i, p): rng.uniform(-3, 3) for i in insts for p in prns}
    held = {i: [] for i in insts}  # frames a late sender still owes
    win, now, sign = 500_000, 1000.0, {p: 1.0 for p in prns}
    hps = float(fa.HPS)
    for n in range(n_pass):
        if n == n_pass * 2 // 3 and rng.random() < 0.3:
            c.ring.clear()
            for q in held.values():
                q.clear()
            win = 1000
        if rng.random() < 0.05:
            win += rng.choice([1, 5, 18, 60])
        fade = {p for p in prns if rng.random() < 0.08}
        gone = {i for i in insts if rng.random() < 0.05}
        late = {i for i in insts if rng.random() < 0.1}
        for _ in range(wins_per_pass):
            win += 1
            per = {}
            for r in range(4):
                hop = (win * 4 + r) * hpr
                for p in prns:
                    if sat[p]["flips"] and rng.random() < 0.3:
                        sign[p] = -sign[p]
                    hf = rng.choice([1.0, 1.0, 1.0, 0.3, 0.7, 1e-7, 0.999])
                    per[r, p] = (hop, sign[p], hf, rng.choice([1.0, -1.0]) if hf < 1.0 else 1.0)
            for i in insts:
                rows = {}
                order = [p for p in prns if rng.random() > 0.01]
                rng.shuffle(order)
                for r in range(4):
                    for k, p in enumerate(order):
                        s = sat[p]
                        hop, sg, hf, flip = per[r, p]
                        a = 2 * math.pi * s["f"] * hop / hps + ph[i, p]
                        e = rng.uniform(0.8, 1.2)
                        g = s["amp"] * (0.05 if p in fade else 1.0) * e
                        z = sg * cmath.rect(g, -a) + cmath.rect(s["noise"] * g, rng.uniform(-3.1, 3.1))
                        H, tail = z * hf, z * (1 - hf) * flip
                        A = H + tail
                        v = {
                            T.REC_PRN: p, T.REC_DOPPLER: s["dop"] + 0.01 * hop / hps % 50,
                            T.REC_P_RE: A.real, T.REC_P_IM: A.imag, T.REC_P_ENERGY: e,
                            T.REC_PH_RE: H.real, T.REC_PH_IM: H.imag, T.REC_PH_ENERGY: e * hf,
                            T.REC_TRIM_INC: rng.uniform(-1e-3, 1e-3),
                            T.REC_SIGNS: 0.0 if unsigned and rng.random() < 0.2 else 1.0,
                            T.REC_ANG0: rng.uniform(-3, 3), T.REC_PHI0: rng.uniform(-3, 3),
                            T.REC_PROJ_COST: rng.choice([-1.0, 0.25, 0.1]),
                            T.REC_PROJ_K: float(rng.randrange(4)), T.REC_PROJ_SRC: float(rng.randrange(8)),
                        }  # fmt: skip
                        x = rng.random()
                        if x < 0.004:
                            v[T.REC_P_ENERGY] = rng.choice([0.0, -1.0, float("nan")])
                        elif x < 0.008:
                            bad = rng.choice([T.REC_DOPPLER, T.REC_P_RE, T.REC_PH_IM, T.REC_TRIM_INC])
                            v[bad] = rng.choice([float("nan"), float("inf")])
                        elif x < 0.012:
                            v[T.REC_PROJ_COST] = float("nan")
                        elif x < 0.016:
                            v[T.REC_PH_ENERGY] = float("inf")
                        elif x < 0.020:
                            v[T.REC_PHI0] = float("nan")
                        elif x < 0.024:  # an unsegmented tracker, or no prompt at all
                            for q in (T.REC_PH_RE, T.REC_PH_IM, T.REC_PH_ENERGY):
                                v[q] = 0.0
                            if x < 0.022:
                                v[T.REC_P_RE] = v[T.REC_P_IM] = 0.0
                        rows.update({(r, k, q): y for q, y in v.items()})
                if i in gone or not order:
                    continue
                raw = wire._make_frame(
                    inst=i, win=win, n_prn=len(order), hops_per_record=hpr, rows=rows,
                    present=15 if rng.random() > 0.02 else rng.randrange(16),
                )  # fmt: skip
                f = telem.TelemFrame(telem._HDR.unpack_from(raw, 0), raw, 0.0)
                held[i].append((win, f))
            for i in insts:
                if i not in late:
                    for w, f in held[i]:
                        c.ring.setdefault(w, {})[i] = f
                    held[i].clear()
        for w in sorted(c.ring)[:-64]:
            del c.ring[w]
        if rng.random() < 0.02:
            p = rng.choice(prns)
            sat[p]["amp"], sat[p]["noise"] = 0.0 if rng.random() < 0.5 else 1e-3, 1.0
        now += rng.choice([2.0, 2.0, 2.0, 2.0, 61.0])
        yield c, now


class NativeFold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        native.build()

    def run_stream(self, seed, n_pass, insts, prns, unsigned=False, hpr=2048, **k):
        rng = random.Random(seed)
        fl = Paired(hpr=hpr, carrier_hz=FC, **k)
        fl.set_t0(T0)
        want = set(prns[:-1])  # the last one is carried and not wanted
        for c, now in stream(rng, n_pass, insts, prns, unsigned, hpr):
            fl.fold_windows(c, "gps_l5", want | {31}, now)
        return fl

    def test_random_streams(self):
        insts = ["cx%d.%d" % (n, g) for n in (19, 27, 42, 43) for g in (0, 1)]
        seed, arcs, silent, active = 0, 0, 0, set()
        old = fa.GUARD_MIN_N
        fa.GUARD_MIN_N = 30
        try:
            for full_cycle in (0, 1, 2):
                for rate_aid in (False, True):
                    for irig in (None, irigcode.IrigModel()):
                        for head in ("", "path-b", "path-b:cx19,cx42"):
                            seed += 1
                            fl = self.run_stream(
                                seed, 24, insts, [1, 3, 7, 12, 30], unsigned=full_cycle == 2,
                                full_cycle=full_cycle, rate_aid=rate_aid, irig=irig, head_scale=head,
                            )  # fmt: skip
                            arcs += sum(s.arc for s in fl.sats.values())
                            active.add(fl.irig_active)
                            silent += sum("silent" in x for x in fl.lines)
        finally:
            fa.GUARD_MIN_N = old
        self.assertGreater(arcs, 300)
        self.assertGreater(len(active), 2, active)  # the guard switched on some

    def test_one_receiver(self):
        """The site's shape: one sender, 1 ms records, its own hop rate and a 1 s grid."""
        from fractions import Fraction

        for seed in range(6):
            self.run_stream(
                100 + seed, 60, ["sa.0"], [2, 5, 9], hpr=196 if seed % 2 else 2048, min_inst=1,
                hps=Fraction(196875) if seed % 2 else fa.HPS, grid_s=1.0, rate_aid=bool(seed & 2),
            )  # fmt: skip

    def test_a_long_arc_with_slips(self):
        """Many passes of one bright and one noisy satellite: the level's average warms up and the
        weak one goes silent and comes back."""
        insts = ["cx%d.%d" % (n, g) for n in (19, 27, 42, 43) for g in (0, 1)]
        for seed in (7, 8, 9):
            self.run_stream(seed, 150, insts, [4, 11, 30], rate_aid=True, irig=irigcode.IrigModel())

    def test_a_wrong_source_or_struct_gives_no_library(self):
        old, fa.NativeFleetAdr._lib = fa.NativeFleetAdr._lib, None
        sat = fa._Sat
        try:
            fa._Sat = fa._Call
            self.assertIsNone(fa.NativeFleetAdr.lib())
        finally:
            fa._Sat, fa.NativeFleetAdr._lib = sat, old
        self.assertIsNotNone(fa.NativeFleetAdr.lib())

    def test_the_shadow_reports_no_difference_and_finds_one(self):
        lines = []
        fl = fa.ShadowFleetAdr(hpr=2048, carrier_hz=FC, irig=irigcode.IrigModel(), log=lines.append)
        fl.set_t0(T0)
        rng = random.Random(3)
        for c, now in stream(rng, 40, ["cx19.0", "cx19.1", "cx27.0"], [1, 3]):
            fl.fold_windows(c, "gps_l5", {1, 3}, now)
            fl.publish(FC, now)
        got = [x for x in lines if x.startswith("FADR NATIVE")]
        self.assertTrue(got and all(" 0 differ;" in x and "guard same" in x for x in got), got)
        fl.other.sats[1].adr += 1e-9
        fl.publish(FC, now + 61.0)
        self.assertIn(" 1 differ; first: prn 1", [x for x in lines if x.startswith("FADR NATIVE")][-1])


def load_tests(loader, tests, pattern):
    """This file's tests, and every test of the Python fold with the C++ one paired to it."""
    suite = unittest.TestSuite(loader.loadTestsFromTestCase(NativeFold))
    skip = {
        # puts a fault into the Python model, which the C++ one has no counterpart of
        "test_a_model_fault_folds_the_hop_uncorrected",
    }
    for name in dir(tf):
        cls = getattr(tf, name)
        if not (isinstance(cls, type) and issubclass(cls, unittest.TestCase)):
            continue

        class Pair(cls):
            def setUp(self):
                native.build()
                fa.FleetAdr = Paired
                super().setUp()

            def tearDown(self):
                super().tearDown()
                fa.FleetAdr = _Fold

        Pair.__name__ = Pair.__qualname__ = "Paired" + name
        for t in loader.getTestCaseNames(cls):
            if t not in skip:
                suite.addTest(Pair(t))
    return suite


if __name__ == "__main__":
    unittest.main()
