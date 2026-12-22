"""The az/el rates posted for the element steering (sky.arc_rates).

    python3 -m gnss_broker.test_arc_rates     (from python/scripts/gnss)

A circular pass at 1100 km, culminating at 45 to 89.9 deg. The posted (az, el, rates) go through
the assembler's own arithmetic (gnssElemSteer.hpp update() and refresh(): chain rule, linear
extrapolation, renormalise), and the direction is compared with the true one over the post's life.
"""

import math
import sys
import unittest

from gnss_broker.sky import arc_rates

GM, RE, H = 3.986e14, 6.371e6, 1.1e6
W = math.sqrt(GM / (RE + H) ** 3)
CYCLES = 74.0 / 0.2494  # the longest baseline in wavelengths at 1202 MHz
DT = 4.0  # brdc_predict's step


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def truth(t, tilt):
    r = RE + H
    return unit(
        [
            r * math.sin(W * t),
            r * math.sin(tilt) * math.cos(W * t),
            r * math.cos(tilt) * math.cos(W * t) - RE,
        ]
    )


def azel(e):
    return math.degrees(math.atan2(e[0], e[1])) % 360.0, math.degrees(math.asin(e[2]))


def tilt_for(max_el):
    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if azel(truth(0.0, mid))[1] > max_el else (lo, mid)
    return lo


def node(az, el, daz, del_, age):
    a, h, da, dh = (math.radians(x) for x in (az, el, daz, del_))
    e = [math.cos(h) * math.sin(a), math.cos(h) * math.cos(a), math.sin(h)]
    d = [
        -math.sin(h) * math.sin(a) * dh + math.cos(h) * math.cos(a) * da,
        -math.sin(h) * math.cos(a) * dh - math.cos(h) * math.sin(a) * da,
        math.cos(h) * dh,
    ]
    return unit([x + y * age for x, y in zip(e, d)])


def differences(az0, el0, az1, el1, dt):
    """What brdc_predict did before: differences of az and el."""
    return ((az1 - az0 + 540.0) % 360.0 - 180.0) / dt, (el1 - el0) / dt


def worst(rates, max_el, age=1.0):
    """The largest turn, in cycles over 1 s, that the extrapolated track gets wrong."""
    tilt, bad = tilt_for(max_el), 0.0
    for i in range(-240, 241):
        t = 0.5 * i
        p0, p1 = azel(truth(t, tilt)), azel(truth(t + DT, tilt))
        r = rates(p0[0], p0[1], p1[0], p1[1], DT)
        err = [
            [x - y for x, y in zip(node(p0[0], p0[1], r[0], r[1], a), truth(t + a, tilt))]
            for a in (age - 0.5, age + 0.5)
        ]
        bad = max(bad, CYCLES * math.dist(err[0], err[1]))
    return bad


class ArcRates(unittest.TestCase):
    def test_leo_passes(self):
        for max_el in (45.0, 60.0, 75.0, 85.0, 89.0, 89.9):
            self.assertLess(worst(arc_rates, max_el), 0.02, max_el)

    def test_the_old_differences_fail_it(self):
        self.assertGreater(worst(differences, 85.0), 0.2)

    def test_slow_satellite_as_before(self):
        # An MEO far from the zenith: the same rates to 1e-6 deg/s.
        a, b = (120.0, 40.0), (120.024, 40.016)
        new, old = arc_rates(*a, *b, DT), differences(*a, *b, DT)
        self.assertAlmostEqual(new[0], old[0], 5)
        self.assertAlmostEqual(new[1], old[1], 5)

    def test_across_north_and_at_rest(self):
        r = arc_rates(359.99, 30.0, 0.01, 30.0, 1.0)
        self.assertAlmostEqual(r[0], 0.02, 6)
        self.assertEqual(arc_rates(10.0, 20.0, 10.0, 20.0, 4.0), (0.0, 0.0))

    def test_at_the_zenith(self):
        # Leaving along its own azimuth: el falls at the arc's rate, at 90 deg too.
        for el0 in (90.0, 89.9999):
            az_rate, el_rate = arc_rates(0.0, el0, 0.0, 88.0, 4.0)
            self.assertAlmostEqual(el_rate, (88.0 - el0) / 4.0, 6, el0)
            self.assertAlmostEqual(az_rate, 0.0, 6)


if __name__ == "__main__":
    sys.exit(not unittest.main(exit=False).result.wasSuccessful())
