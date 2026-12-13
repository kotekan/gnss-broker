"""The IRIG-B time-code model (irigcode): the frame for a known second, the exact record mean, the excursion's scale.

    python3 -m unittest gnss_broker.test_irigcode
"""
import calendar
import math
import unittest

from gnss_broker import irigcode as ic


def bcd(w, idx):
    return sum(w[e] << i for i, e in enumerate(idx))


class Frame(unittest.TestCase):
    def test_a_known_second(self):
        """12-13 16:36:25 UTC as the generator sends it: time of day UTC, date 1024 weeks back (2007-04-29)."""
        t = calendar.timegm((2026, 12, 13, 16, 36, 25))
        w = ic.frame(t)
        self.assertEqual([e for e in range(100) if w[e] == 2], list(ic.MARKERS))
        self.assertEqual(bcd(w, [1, 2, 3, 4]) + 10 * bcd(w, [6, 7, 8]), 25)
        self.assertEqual(bcd(w, [10, 11, 12, 13]) + 10 * bcd(w, [15, 16, 17]), 36)
        self.assertEqual(bcd(w, [20, 21, 22, 23]) + 10 * bcd(w, [25, 26]), 16)
        self.assertEqual(bcd(w, [30, 31, 32, 33]) + 10 * bcd(w, [35, 36, 37, 38]) + 100 * bcd(w, [40, 41]), 119)
        self.assertEqual(bcd(w, [50, 51, 52, 53]) + 10 * bcd(w, [55, 56, 57, 58]), 7)
        sod = 16 * 3600 + 36 * 60 + 25
        self.assertEqual(bcd(w, list(range(80, 89))) + (bcd(w, list(range(90, 98))) << 9), sod)
        self.assertEqual(sum(1 for e in range(1, 76) if w[e] == 1) % 2, 0, "even parity over 1-74 with 75")
        for e in list(range(60, 75)) + [76, 77, 78, 98]:
            if e not in ic.MARKERS:
                self.assertEqual(w[e], 0, e)

    def test_the_date_shift_is_a_parameter(self):
        t = calendar.timegm((2026, 12, 13, 0, 0, 0))
        w = ic.frame(t, date_shift_days=0)
        self.assertEqual(bcd(w, [30, 31, 32, 33]) + 10 * bcd(w, [35, 36, 37, 38]) + 100 * bcd(w, [40, 41]), 347)
        self.assertEqual(bcd(w, [50, 51, 52, 53]) + 10 * bcd(w, [55, 56, 57, 58]), 26)


class RecordMean(unittest.TestCase):
    def numeric(self, m, u, v, dt=2e-6):
        """the low-passed line's mean over [u, v), by brute force on a fine grid from 20 ms before u"""
        g0 = u - 0.02
        n = int((v - g0) / dt)
        al = math.exp(-dt / m.tau)
        acc, tot, cnt = 0.0, 0.0, 0
        pulses = []
        for sec in range(int(math.floor(g0)), int(math.floor(v)) + 1):
            pulses += [(sec + a, sec + b) for a, b in m.pulses(sec)]
        for k in range(n):
            t = g0 + (k + 0.5) * dt
            x = 1.0 if any(a <= t < b for a, b in pulses if a - 0.01 < t < b + 0.01) else 0.0
            acc = al * acc + (1 - al) * x
            if t >= u:
                tot += acc
                cnt += 1
        return tot / cnt

    def test_closed_form_matches_brute_force(self):
        m = ic.IrigModel()
        t = calendar.timegm((2026, 12, 13, 16, 36, 25))
        for off in (0.0921, 0.9952, 0.5003, 0.0005):
            u = t + off
            self.assertAlmostEqual(m.line_mean(u, u + 0.010486), self.numeric(m, u, u + 0.010486), places=3)

    def test_the_excursion_is_a_delay(self):
        m = ic.IrigModel(delay_ps=184.5)
        t = calendar.timegm((2026, 12, 13, 16, 36, 25)) + 0.0905  # all inside marker 9 (90-98 ms)
        x = m.line_mean(t, t + 0.0050)
        self.assertGreater(x, 0.9)
        th = 2 * math.pi * 1176.45e6 * 184.5e-12
        want = math.atan2(x * math.sin(th), 1 - x + x * math.cos(th)) / (2 * math.pi)
        self.assertAlmostEqual(m.excursion(t, 0.005, 1176.45e6), want)
        # fully high reads the whole delay; half high reads half the angle of the chord
        u = calendar.timegm((2026, 12, 13, 16, 36, 25)) + 0.0920
        self.assertAlmostEqual(m.excursion(u, 0.004, 1176.45e6), 1176.45e6 * 184.5e-12, places=3)

    def test_only_the_reaching_elements_are_read(self):
        """the indexed scan equals a scan of every pulse of the seconds around the record"""
        m = ic.IrigModel()
        t = calendar.timegm((2026, 12, 13, 16, 36, 25))

        def full(u, v):
            acc, tail = 0.0, 10 * m.tau
            for sec in range(int(math.floor(u)) - 1, int(math.floor(v)) + 1):
                for a, b in m.pulses(sec):
                    if sec + a < v and sec + b + tail > u:
                        acc += m._I(v, sec + a, sec + b) - m._I(u, sec + a, sec + b)
            return acc / (v - u)

        for k in range(400):
            u = t + 0.0024 * k - 0.004
            # equal but for a pulse whose 10-tau tail ends exactly at u (e^-10 of it: ~1e-6)
            self.assertAlmostEqual(m.line_mean(u, u + 0.010486), full(u, u + 0.010486), places=5)

    def test_spec(self):
        self.assertIsNone(ic.from_spec(""))
        m = ic.from_spec("184.5,0.2,0.2,7168")
        self.assertAlmostEqual(m.delay_s, 184.5e-12)
        with self.assertRaises(ValueError):
            ic.from_spec("184.5,0.2")


if __name__ == "__main__":
    unittest.main()
