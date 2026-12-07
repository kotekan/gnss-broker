#!/usr/bin/env python3
"""Tests for gnss_tec_template.py: the template of an arc comes from the passes that run
along it, levelled where they overlap; build / score / apply through their files.

    /home/kvand/gnss/venv/bin/python test_tec_template.py
"""
import calendar
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_tec_chord as gtc  # noqa: E402
import gnss_tec_template as gtt  # noqa: E402

T0 = float(calendar.timegm((2026, 12, 1, 0, 0, 0)))
PAIR = "gal_e5a x gal_e1c"
DAY = 86400.0


def field(u):
    """A direction-dependent error (TECU) with structure on a scale of degrees."""
    return 0.3 * np.sin(40.0 * u[:, 0]) * np.cos(30.0 * u[:, 1])


def track(k, az0=100.0, el0=40.0, daz=0.2, del_=0.1):
    """Directions along a straight track in (az, el), k in units of 30-s samples."""
    k = np.asarray(k, float)
    return gtt.unit(az0 + daz * k, el0 + del_ * k)


def stretch(k, t0, const=0.0, prn=11, **kw):
    """One stored stretch on samples k of a track, starting at t0."""
    u = track(k, **kw)
    return (0, prn, t0 + 30.0 * (np.asarray(k, float) - k[0]), field(u) + const, u)


def run_template(rows, k=np.arange(80), min_lag_h=12.0, history_days=0.0):
    st = gtt.Store.from_rows([PAIR], rows)
    t = T0 + 30.0 * np.asarray(k, float)
    ok = gtt.usable(st, t[0], t[-1], min_lag_h * 3600.0, history_days * DAY)
    return gtt.template(track(k), t, st, ok, 0.3, 240.0)


class Template(unittest.TestCase):
    def test_passes_along_the_track_give_the_error(self):
        # three earlier days of the same track, each with its own constant; the arc lies
        # half a sample further along, so the stored error is read between samples
        rows = [
            stretch(np.arange(80), T0 - d * DAY, c)
            for d, c in ((1, 5.0), (2, -3.0), (3, 0.7))
        ]
        k = np.arange(79) + 0.5
        tm, cnt, piece = run_template(rows, k)
        self.assertTrue((piece == piece[0]).all() and piece[0] >= 0)
        self.assertTrue((cnt == 3).all())
        f = field(track(k))
        self.assertLess(np.abs((tm - tm.mean()) - (f - f.mean())).max(), 0.003)

    def test_a_track_that_only_crosses_is_not_used(self):
        # through the arc's sample 40, at a large angle to it
        k = np.arange(80)
        rows = [
            stretch(
                k,
                T0 - DAY,
                az0=108.0 + 0.3 * 40,
                el0=44.0 - 0.2 * 40,
                daz=-0.3,
                del_=0.2,
            )
        ]
        d = np.sqrt(((rows[0][4][40] - track(k)[40]) ** 2).sum())
        self.assertLess(d, 1e-9)
        tm, cnt, piece = run_template(rows)
        self.assertTrue((piece == -1).all() and np.isnan(tm).all() and not cnt.any())

    def test_overlapping_passes_are_levelled(self):
        rows = [
            stretch(np.arange(0, 50), T0 - DAY, 4.0),
            stretch(np.arange(30, 80), T0 - 2 * DAY, -6.0),
        ]
        tm, cnt, piece = run_template(rows)
        self.assertTrue((piece == 0).all())
        self.assertTrue((cnt[32:48] == 2).all() and (cnt[:29] == 1).all())
        f = field(track(np.arange(80)))
        # no step where the second pass sets in (the two constants differ by 10)
        self.assertLess((tm - f).std(), 0.005)

    def test_passes_that_do_not_overlap_make_two_pieces(self):
        rows = [
            stretch(np.arange(0, 30), T0 - DAY, 4.0),
            stretch(np.arange(50, 80), T0 - 2 * DAY, -6.0),
        ]
        tm, cnt, piece = run_template(rows)
        self.assertTrue((piece[33:47] == -1).all() and np.isnan(tm[33:47]).all())
        self.assertNotEqual(piece[10], piece[70])
        self.assertEqual(len(set(piece[piece >= 0].tolist())), 2)

    def test_a_run_between_two_pieces_joins_them(self):
        f = np.cos(np.arange(80) / 7.0)
        runs = [
            (np.arange(0, 35), f[0:35] + 4.0),
            (np.arange(45, 80), f[45:80] - 6.0),
            (np.arange(33, 55), f[33:55] + 1.0),
        ]
        tm, cnt, piece = gtt.level(80, runs)
        self.assertTrue((piece == piece[0]).all() and piece[0] >= 0)
        self.assertLess((tm - f).std(), 1e-9)

    def test_min_lag_and_history(self):
        k = np.arange(80)
        rows = [
            stretch(k, T0 + 2 * 3600.0, prn=12),  # another satellite two hours on
            stretch(k, T0 - DAY),
            stretch(k, T0 - 5 * DAY),
            stretch(k, T0 + DAY),
        ]
        st = gtt.Store.from_rows([PAIR], rows)
        t1 = T0 + 79 * 30.0
        self.assertEqual(
            gtt.usable(st, T0, t1, 12 * 3600.0, 0.0).tolist(), [False, True, True, True]
        )
        self.assertEqual(
            gtt.usable(st, T0, t1, 12 * 3600.0, 2 * DAY).tolist(),
            [False, True, False, False],
        )

    def test_neighbours_are_all_and_only_those_within_the_radius(self):
        rng = np.random.default_rng(3)
        su = gtt.unit(rng.uniform(0, 360, 4000), rng.uniform(10, 90, 4000))
        u = gtt.unit(rng.uniform(0, 360, 300), rng.uniform(10, 90, 300))
        rmax = 0.03
        i, j, d = gtt.neighbours(u, su, rmax)
        full = np.sqrt(((u[:, None, :] - su[None, :, :]) ** 2).sum(2))
        want = set(zip(*np.nonzero(full <= rmax)))
        self.assertGreater(len(want), 100)
        self.assertEqual(set(zip(i.tolist(), j.tolist())), want)
        self.assertLess(np.abs(d - full[i, j]).max(), 1e-12)


def iono(t, day):
    """The sky's slant TEC over a pass (TECU): the same for us and for the station."""
    x = (t - t[0]) / 2400.0
    return 12.0 + (3.0 + day) * x - 4.0 * x * x


def write_day(d, day, n=2400):
    """One satellite's 40-min pass on `day` (the same track every day, 236 s earlier):
    our series with the direction error in it, and the station's RINEX file."""
    t = T0 + day * DAY + 3600.0 - 236.0 * day + np.arange(n, dtype=float)
    k = np.arange(n) / 30.0
    az, el = 100.0 + 0.2 * k, 40.0 + 0.1 * k
    x = iono(t, day) + field(gtt.unit(az, el))
    pre = os.path.join(d, "s%d" % day)
    np.savez_compressed(
        pre + "_series.npz",
        t=t,
        sys=np.array(["E"] * n),
        prn=np.full(n, 11, np.int16),
        arc=np.zeros(n, np.int32),
        tecu=x - x.mean(),
        az=az,
        el=el,
    )
    with open(pre + "_arcs.json", "w") as fh:
        json.dump(
            [
                {
                    "pair": PAIR,
                    "sys": "E",
                    "prn": 11,
                    "arc": 0,
                    "n": n,
                    "starts_at": "start",
                    "noise_TECU": 0.01,
                }
            ],
            fh,
        )
    # the station: 30-s epochs on the GPS second, carriers rho - I in cycles
    te = np.arange(np.ceil((t[0] + 18.0) / 30.0), (t[-1] + 18.0) // 30.0 + 1) * 30.0
    tu = te - 18.0
    tec = np.interp(tu, t, iono(t, day))
    rho = 2.3e7 + 100.0 * (tu - tu[0])
    rnx = os.path.join(d, "ref%d.rnx" % day)
    with open(rnx, "w") as fh:
        fh.write(
            "%-60s%s\n"
            % ("     3.04           OBSERVATION DATA    M", "RINEX VERSION / TYPE")
        )
        fh.write("%-60s%s\n" % ("E    2 L1C L5Q", "SYS / # / OBS TYPES"))
        fh.write("%-60s%s\n" % ("    18", "LEAP SECONDS"))
        fh.write("%-60s%s\n" % ("", "END OF HEADER"))
        for q, tg in enumerate(te):
            g = time.gmtime(tg)
            fh.write(
                "> %04d %02d %02d %02d %02d%11.7f  0  1\n"
                % (g.tm_year, g.tm_mon, g.tm_mday, g.tm_hour, g.tm_min, g.tm_sec)
            )
            obs = ""
            for band in ("gal_e1c", "gal_e5a"):
                f = gtc.FREQ[band]
                obs += "%14.3f  " % ((rho[q] - gtc.K * tec[q] / f**2) * f / gtc.C)
            fh.write("E11" + obs + "\n")
    return pre, rnx, t


def cli(*argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gtt.main(list(argv))
    return buf.getvalue()


class Files(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.days = [write_day(self.d, day) for day in range(4)]

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def build(self, days, out, *more):
        return cli(
            "build",
            "--ref",
            *[self.days[k][1] for k in days],
            "--series",
            *[self.days[k][0] for k in days],
            "--out",
            os.path.join(self.d, out),
            *more,
        )

    def test_reference_arcs_break_at_a_loss_of_lock(self):
        ep = gtt.read_ref(self.days[0][1], {"E": {"L1C", "L5Q"}})
        self.assertEqual(len(ep), 80)
        self.assertAlmostEqual(ep[0][0] % 30.0, 12.0)  # the GPS second, in UTC
        arcs = gtt.ref_arcs(ep, "gal_e5a", "gal_e1c")[11]
        self.assertEqual([len(a[0]) for a in arcs], [80])
        # the station's TEC is the sky's, up to the arc's constant
        t = self.days[0][2]
        want = np.interp(arcs[0][0], t, iono(t, 0))
        self.assertLess((arcs[0][1] - want).std(), 0.01)
        v = dict(ep[40][1]["E11"])
        v["L5Q"] = (v["L5Q"][0], 1)
        ep[40] = (ep[40][0], {"E11": v})
        arcs = gtt.ref_arcs(ep, "gal_e5a", "gal_e1c")[11]
        self.assertEqual([len(a[0]) for a in arcs], [40, 40])

    def test_build_stores_our_error_against_the_station(self):
        log = self.build([0, 1, 2], "st.npz")
        self.assertIn("3 stretches", log)
        st = gtt.Store.load(os.path.join(self.d, "st.npz"))
        self.assertEqual(st.pairs, [PAIR])
        self.assertEqual(len(st.lo), 3)
        for lo, hi in zip(st.lo, st.hi):
            e, f = st.e[lo:hi], field(st.u[lo:hi])
            self.assertLess(((e - e.mean()) - (f - f.mean())).std(), 0.01)

    def test_after_and_before_bound_what_is_stored(self):
        t = self.days[0][2]
        mid = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t[0] + 1200.0))
        self.build([0], "a.npz", "--after", mid)
        self.build([0], "b.npz", "--before", mid)
        a = gtt.Store.load(os.path.join(self.d, "a.npz"))
        b = gtt.Store.load(os.path.join(self.d, "b.npz"))
        cut = float(int(t[0] + 1200.0))
        self.assertTrue(len(a.t) >= 20 and (a.t >= cut).all())
        self.assertTrue(len(b.t) >= 20 and (b.t < cut).all())
        self.assertEqual(len(a.t) + len(b.t), 80)

    def test_add_to_keeps_the_other_days_and_replaces_a_day_built_again(self):
        self.build([0, 1, 2], "all.npz")
        self.build([0], "inc.npz")
        self.build([1, 2], "inc.npz", "--add-to", os.path.join(self.d, "inc.npz"))
        self.build([1], "inc.npz", "--add-to", os.path.join(self.d, "inc.npz"))
        a = gtt.Store.load(os.path.join(self.d, "all.npz"))
        b = gtt.Store.load(os.path.join(self.d, "inc.npz"))
        self.assertEqual(len(b.lo), 3)
        self.assertTrue(np.array_equal(a.t, b.t) and np.allclose(a.e, b.e))

    def test_apply_takes_the_error_out(self):
        self.build([0, 1, 2], "st.npz")
        out = os.path.join(self.d, "out")
        log = cli(
            "apply",
            "--store",
            os.path.join(self.d, "st.npz"),
            "--series",
            self.days[3][0],
            "--out",
            out,
        )
        self.assertIn("1 arcs -> 1 pieces", log)
        S = np.load(out + "_series.npz")
        with open(out + "_arcs.json") as fh:
            arcs = json.load(fh)
        self.assertEqual(len(arcs), 1)
        self.assertEqual((arcs[0]["source_arc"], arcs[0]["template_passes"]), (0, 3))
        self.assertGreater(len(S["t"]), 2300)
        sky = iono(self.days[3][2], 3)
        sky = np.interp(S["t"], self.days[3][2], sky)
        self.assertLess((S["tecu"] - (sky - sky.mean())).std(), 0.01)
        src = np.load(self.days[3][0] + "_series.npz")
        raw = np.interp(S["t"], src["t"], src["tecu"]) - (sky - sky.mean())
        self.assertGreater(raw.std(), 0.1)  # the error that was in it

    def gauge_day(self, hole=None):
        """Day 3 as the new convention exports it, and the log of its gauge: each band's
        carrier is turned by arg w0, which runs through several turns over the pass."""
        pre, _, t = self.days[3]
        g = {
            "gal_e5a": 2.5 * np.sin((t - t[0]) / 300.0) + 0.004 * (t - t[0]),
            "gal_e1c": -1.5 * np.cos((t - t[0]) / 400.0),
        }
        gdir = os.path.join(self.d, "gauge")
        os.makedirs(gdir, exist_ok=True)
        term = 0.0
        for band, sign in (("gal_e5a", 1.0), ("gal_e1c", -1.0)):
            term = term + sign * gtc.C / gtc.FREQ[band] * g[band] / (2.0 * np.pi)
            path = os.path.join(gdir, "%s_%s.jsonl" % (band, gtt.day_of(t[0])))
            with open(path, "w") as fh:
                for k in range(0, len(t), 2):
                    if hole and hole[0] <= k < hole[1]:
                        continue
                    w = (g[band][k] + np.pi) % (2.0 * np.pi) - np.pi
                    fh.write(json.dumps({"t": t[k], "w": {"11": [w, 0.5]}}) + "\n")
        fa, fb = gtc.FREQ["gal_e5a"], gtc.FREQ["gal_e1c"]
        src = dict(np.load(pre + "_series.npz"))
        x = src["tecu"] + term / (gtc.K * (1.0 / fa**2 - 1.0 / fb**2))
        src["tecu"] = x - x.mean()
        new = os.path.join(self.d, "new3")
        np.savez_compressed(new + "_series.npz", **src)
        shutil.copy(pre + "_arcs.json", new + "_arcs.json")
        return new, gdir

    def sky_error(self, out):
        """Per output arc, the rms of (series - the sky's TEC), means removed."""
        S = np.load(out + "_series.npz")
        t = self.days[3][2]
        res = []
        for k in np.unique(S["arc"]):
            m = S["arc"] == k
            sky = np.interp(S["t"][m], t, iono(t, 3))
            res.append(float((S["tecu"][m] - (sky - sky.mean())).std()))
        return res, S

    def test_apply_turns_a_new_convention_series_back_by_the_logged_gauge(self):
        self.build([0, 1, 2], "st.npz")
        st = os.path.join(self.d, "st.npz")
        new, gdir = self.gauge_day()
        out = os.path.join(self.d, "out")
        cli("apply", "--store", st, "--series", new, "--out", out)
        res, _ = self.sky_error(out)
        self.assertGreater(res[0], 0.3)  # the old store on the new convention as it is
        log = cli(
            "apply", "--store", st, "--series", new, "--out", out, "--gauge-dir", gdir
        )
        # the log is at 2 s: the pass's last sample lies past its last line
        self.assertIn("no gauge on 1 samples", log)
        res, S = self.sky_error(out)
        self.assertEqual(len(res), 1)
        self.assertLess(res[0], 0.01)
        self.assertGreater(len(S["t"]), 2300)

    def test_a_hole_in_the_gauge_log_cuts_the_arc(self):
        self.build([0, 1, 2], "st.npz")
        new, gdir = self.gauge_day(hole=(1000, 1060))
        out = os.path.join(self.d, "out")
        log = cli(
            "apply",
            "--store",
            os.path.join(self.d, "st.npz"),
            "--series",
            new,
            "--out",
            out,
            "--gauge-dir",
            gdir,
        )
        self.assertIn("1 arcs -> 2 pieces", log)
        res, S = self.sky_error(out)
        self.assertEqual(len(res), 2)
        self.assertLess(max(res), 0.01)
        k = np.round(S["t"] - self.days[3][2][0]).astype(int)
        self.assertFalse(((k > 1000) & (k < 1058)).any())

    def test_apply_leaves_the_day_itself_out_of_its_template(self):
        # a stored day processed again must not be corrected with its own stretch
        self.build([3], "st.npz")
        with self.assertRaises(SystemExit):
            cli(
                "apply",
                "--store",
                os.path.join(self.d, "st.npz"),
                "--series",
                self.days[3][0],
                "--out",
                os.path.join(self.d, "out"),
            )

    def test_score_reports_what_the_template_leaves(self):
        self.build([0, 1, 2, 3], "st.npz")
        log = cli("score", "--store", os.path.join(self.d, "st.npz"))
        row = [ln for ln in log.splitlines() if ln.strip().startswith("ALL")][0]
        self.assertIn("(100 %)", row)
        before, after = row.split(":")[1].split("TECU")[0].split("->")
        self.assertGreater(float(before), 0.05)
        self.assertLess(float(after), 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
