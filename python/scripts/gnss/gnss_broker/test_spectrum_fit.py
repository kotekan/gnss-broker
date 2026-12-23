"""The spectrum delay fit (fleet.fit_spectrum_delay): finds the delay it was given, on every sender's
private phase, and a cached ramp table changes nothing.

    python3 -m gnss_broker.test_spectrum_fit
"""
import cmath
import random
import unittest

from gnss_broker import fleet

CHIP, WIDTH = 10.23e6, 195312.5


def points(rng, tau_chips, amp, drop=0.0):
    out = []
    for i in range(16):
        ph = rng.uniform(-3, 3)
        for k in range(7):
            f = 5972 + 16 * k + i
            if rng.random() < drop:
                continue
            a = amp * cmath.exp(-2j * cmath.pi * (f - 5972) * WIDTH * tau_chips / CHIP + 1j * ph)
            out.append((f, a + complex(rng.gauss(0, 1), rng.gauss(0, 1)), rng.uniform(0.5, 2), i))
    return out


class SpectrumFit(unittest.TestCase):
    def test_finds_the_delay(self):
        rng = random.Random(1)
        for tau in (-1.2, -0.3, 0.0, 0.4, 1.0):
            t, peak, floor, n, n_inst = fleet.fit_spectrum_delay(points(rng, tau, 20.0), CHIP, WIDTH)
            self.assertAlmostEqual(t, tau, delta=0.03)
            # at zero delay a sender's phases are equal, so the shuffled null folds like the data
            if tau:
                self.assertGreater(peak, 2 * floor)
            self.assertEqual((n, n_inst), (112, 16))

    def test_the_cached_ramps_change_nothing(self):
        rng = random.Random(2)
        for n in range(20):
            p = points(rng, rng.uniform(-1, 1), rng.choice([0.0, 1.0, 5.0]), drop=0.01 * (n % 3))
            fleet._ramps.cache_clear()
            cold = fleet.fit_spectrum_delay(p, CHIP, WIDTH)
            hits = fleet._ramps.cache_info().hits
            self.assertEqual(repr(cold), repr(fleet.fit_spectrum_delay(p, CHIP, WIDTH)))
            self.assertEqual(fleet._ramps.cache_info().hits, hits + 2)


if __name__ == "__main__":
    unittest.main()
