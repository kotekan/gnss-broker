#!/usr/bin/env python3
"""gnss_absmap_day.py on small made-up days: two chains of one band, one clock, constants per arc, a sky with a null in it."""
import os
import sys
import tempfile
import unittest

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_absmap_day as am  # noqa: E402

R = np.pi / 180


def sky(el, az):
    """a phase that goes once round a null at el 60, az 180"""
    x, y = (90 - el) * np.sin(az * R), (90 - el) * np.cos(az * R)
    return np.angle((x - 0) + 1j * (y + 30)) * 0.5 + np.angle(1 + 0.8 * np.exp(1j * (x / 9 + y / 14)))


def make(root, day, t0, seed, chains=("gal_e5a", "bds_b2a")):
    """tracks across the sky; per chain a clock with an IF line of its own, as the day files carry it"""
    rng = np.random.default_rng(seed)
    grid = np.arange(t0, t0 + 20000, 5.0)
    clock = np.cumsum(rng.normal(0, 2e-3, len(grid))) - 40.0 * (grid - t0)
    for i, c in enumerate(chains):
        lam = am.C / am.MHZ[c] / 1e6
        cm = clock + (3.0 + i) * (grid - t0) + 100 * i
        q = {k: [] for k in ("t", "prn", "el", "az", "arc", "res_m")}
        for s in range(16):
            a, off = rng.uniform(0, np.pi), rng.uniform(-45, 45)
            u = np.linspace(-55, 55, len(grid))
            x, y = u * np.cos(a) - off * np.sin(a), u * np.sin(a) + off * np.cos(a)
            za, az = np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360
            k = za < 70
            r = np.unwrap(sky(90 - za[k], az[k])) / 2 / np.pi * lam
            for n, v in (("t", grid[k]), ("prn", np.full(k.sum(), s + 1)), ("el", 90 - za[k]), ("az", az[k]), ("arc", np.full(k.sum(), s)),
                         ("res_m", r + rng.normal(0, 2) + rng.normal(0, 3e-3, k.sum()))):
                q[n].append(v)
        with h5py.File(os.path.join(root, "%s_%s.h5" % (c, day)), "w") as f:
            f.attrs["dENU_m"] = np.zeros(3)
            g = f.create_group(c)
            for n, v in q.items():
                g[n] = np.concatenate(v)
            g["clk_t"], g["clk_m"] = grid, cm


class TestAbsmap(unittest.TestCase):
    def test_not_all_chains_there_is_not_ready(self):
        with tempfile.TemporaryDirectory() as d:
            make(d, "20991231", 1e9, 1)
            self.assertEqual(am.main(["--day", "20991231", "--root", d, "--out", d + "/o.h5"]), am.NOT_READY)

    def test_levels_come_out_across_a_null(self):
        with tempfile.TemporaryDirectory() as d:
            make(d, "20261201", 1.48e9, 1)
            make(d, "20261202", 1.48e9 + 86400, 2)
            v = am.load(d, ["20261201", "20261202"])
            self.assertLess(np.abs(np.diff(v["y"][v["arc"] == 0])).max(), 0.5)  # the common clock (40 m/s) is out
            truth = np.exp(1j * sky(v["el"], v["az"]))
            le = am.level_errors(am.solve(v, 12), v, truth)["1176"]
            self.assertLess(le[0], 5.0)
            self.assertGreater(le[2], 0.95)
            # NULL: another sky is not found by the score
            wrong = am.level_errors(am.solve(v, 2), v, np.exp(1j * sky(v["el"], (v["az"] + 60) % 360)))["1176"]
            self.assertGreater(wrong[0], 10.0)  # the right sky: under 5
            self.assertLess(wrong[2], 0.9)

    def test_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            make(d, "20261201", 1.48e9, 3)
            v = am.load(d, ["20261201"])
            par = v["prn"] % 2
            full, halves = am.solve(v, 4), [am.solve(am.take(v, par == h), 4) for h in (0, 1)]
            am.write(d + "/o.h5", "20261201", ["20261201"], v, full, halves, par, {"1176": (12.0, 0.01, 0.9)})
            with h5py.File(d + "/o.h5", "r") as f:
                g = f["1176"]
                self.assertEqual(g.attrs["levels_trusted"], 0)
                self.assertEqual(len(g["pix"]), len(g["phase_mm"]))
                self.assertLessEqual(g["sat/n"][:].sum(), len(v["y"]))
                self.assertNotIn("1207", f)


if __name__ == "__main__":
    unittest.main()
