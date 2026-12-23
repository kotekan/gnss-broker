#!/usr/bin/env python3
"""gnss_rec_read and gnss_rec_sky: the file's layout, the sums against the known answers of a
made-up sky, and the numpy version of the sums against kotekan's.

    /home/kvand/gnss/venv/bin/python test_gnss_rec_read.py

The last needs kotekan's test program: GNSS_REC_SUM_FILE=<build>/tests/boost/gnss_rec_sum_file.
Without it those tests are skipped.
"""

import contextlib
import copy
import glob
import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
import warnings

import numpy as np

import gnss_rec_read as rr
import gnss_rec_sky as rs

PROGRAM = os.environ.get("GNSS_REC_SUM_FILE")
REC, FRAME, FS = rs.REC, rs.FRAME, rs.FS
all_wiped = lambda k: True  # noqa: E731
GW = ([6153, 6169, 6185, 6201, 6217, 6233], 0)
CS = ([6021, 6037], 2)


def gw(**more):
    return {"gw_1202": (*GW, dict(model_key="1202", needs_signs=True, **more))}


def cs(**more):
    return {"cs_1176": (*CS, dict(model_key="cs1176", **more))}


def frames_for(windows):
    return int(round(windows * 96 / 4))


# -- a file written by hand, from the byte offsets of SPEC.md section 4 -----------------------
def block(kind, source, rows, parts=0):
    n = len(rows)
    size = len(rows[0])
    head = struct.pack(
        "<8I", 0x31425247, kind, 32 + n * size, source, n, size, parts, 0
    )
    return head + b"".join(rows)


def pack_row(r, n_chan):
    """(parts, bytes) of a row of Sums."""
    parts = (1 if "d" in r else 0) | (2 if "z" in r else 0)
    b = struct.pack(
        "<qqddd3d",
        *(r[k] for k in ("start", "tone_sample", "tone_phase")),
        r["tone_freq"],
        r["cp_seed"],
        *r["u"],
    )
    b += struct.pack(
        "<3ffqII",
        *r["u_rate"],
        r["fcar_report"],
        r["table_id"],
        r["ref_id"],
        r["pos_id"],
    )
    b += struct.pack(
        "<ii6H",
        r["prn"],
        r["catnum"],
        r["slot"],
        r["dir_rec"],
        r["n_wiped"],
        r["n_unwiped"],
        r["n_fresh"],
        r["n_repin"],
    )
    b += struct.pack("<BbBB", r["dir_src"], 0, r["flags"], 0)
    b += (
        r["rec"].tobytes()
        + r["energy"].astype("<f8").tobytes()
        + r["n"].astype("<i8").tobytes()
    )
    if parts & 1:
        b += r["q"].astype("<f8").tobytes()
    if parts & 2:
        z = np.stack([r["z"].real, r["z"].imag], -1)
        scale = np.abs(z).max(axis=(0, 2)) / 32767.0
        b += scale.astype("<f8").tobytes()
    b += r["power"].astype("<f4").tobytes()
    if parts & 1:
        b += r["d"].astype("<c8").tobytes()
    if parts & 2:
        b += (
            np.rint(z / np.where(scale > 0, scale, 1.0)[None, :, None])
            .astype("<i2")
            .tobytes()
        )
    want = 120 + len(r["rec"]) + 16 * n_chan + 512 * n_chan
    want += (8 + 1024) * n_chan * (parts & 1) + (8 + 4 * len(r["rec"])) * n_chan * (
        parts >> 1
    )
    assert len(b) == want
    return parts, b


def pack_file(path, sums, extra=b""):
    """The rows of a Sums as the process writes them. -> where each block ends."""
    text = json.dumps({"config": sums.cfg, "positions": {"what": "test"}}).encode()
    text += b" " * (-len(text) % 8)
    parts = [
        struct.pack(
            "<8sIId16sIIII",
            b"GNSSRECD",
            1,
            1592 + len(text),
            1.798e9,
            b"made-up",
            sums.pos_id,
            64,
            96,
            len(text),
        ),
        sums.pos.tobytes(),
        text,
    ]
    ends = [sum(map(len, parts))]

    def put(b):
        parts.append(b)
        ends.append(ends[-1] + len(b))

    sources, refs = {}, set()

    def source(s):
        chain, ids = s.get("chain", ""), s.get("freq_id", ())
        key = (s["node"], s["half"], s["start_utc"], s["utc0"], chain)
        if key not in sources:
            sources[key] = len(sources)
            b = struct.pack(
                "<16s16s16siiIIdddqIIII",
                s["node"].encode(),
                b"node-code",
                chain.encode(),
                s["half"],
                7,
                len(ids),
                s.get("n_win", 1),
                s["start_utc"],
                s["utc0"],
                FS,
                0,
                16384,
                2048,
                128,
                0,
            )
            put(
                block(
                    1,
                    sources[key],
                    [b + struct.pack("<64i", *ids, *[0] * (64 - len(ids)))],
                )
            )
        return sources[key]

    for r in sums.rows:
        src = source(r["source"])
        if r["ref_id"] and r["ref_id"] not in refs:
            refs.add(r["ref_id"])
            g = sums._model(r["source"]["chain"])[0].astype("<c8")
            put(
                block(
                    2,
                    0,
                    [struct.pack("<II16s", r["ref_id"], 128, b"key") + g.tobytes()],
                )
            )
        kind, b = pack_row(r, len(r["n"]))
        put(block(3, src, [b], kind))
    for w in sums.half_rows:
        b = struct.pack(
            "<q10Q", w["start"], w["frame_first"], w["frame_last"], *[0] * 8
        )
        b += struct.pack("<fHHII", 0.1, 96, w["n_received"], w["flags"], 0)
        put(block(4, source(w["source"]), [b]))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"".join(parts) + extra)
    return ends


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="rec_read-")
        self.addCleanup(shutil.rmtree, self.dir)

    def sums(self, sky, frames=None, cfg=None):
        cfg = cfg or sky.write(self.dir)
        s = rs.Sums(cfg)
        for b, clock in frames if frames is not None else sky.frames():
            s.tick(clock)
            s.frame(b, clock)
        s.stop()
        return s

    def series(self, sums, name="a.grd", **choose):
        p = os.path.join(self.dir, name)
        pack_file(p, sums)
        return rr.select([p], **choose)

    # -- against the sky's answers ----------------------------------------------------------
    def right(self, sky, s, i, tol=1e-3, half_cycle=False, what="dqp"):
        """Row i of Series s is what the sky says; -> the numbers in the sky of its records."""
        r = s.rows[i]
        src = s.source
        h = sky.halves.index((src["node"].decode(), int(src["half"])))
        # A row without a direction has no catalogue number.
        (sat,) = [
            x
            for x in sky.sats
            if (x.chain.encode(), x.prn) == (src["chain"], r["prn"])
            and r["catnum"] in (0, x.catnum)
        ]
        j = sky.sats.index(sat)
        has = np.flatnonzero(r["rec"])
        mid = s.samples(i)[has]
        ks = [
            sky.record_of(
                float(src["start_utc"]), float(src["utc0"]), int(m) - REC // 2
            )
            for m in mid
        ]
        self.assertEqual(len(has), r["n_wiped"] + r["n_unwiped"])
        d, q, p = sky.answer(sat, sky.strength[h, j][ks])
        for c in range(len(s.freq_id)):
            self.assertEqual(r["n"][c], len(has))
            if "p" in what:
                self.assertLess(np.abs(r["power"][c] - p).max(), tol * p.max())
            if "d" in what:
                self.assertLess(np.abs(r["d"][c] - d).max(), tol * np.abs(d).max())
            if "q" in what:
                self.assertLess(abs(r["q"][c] - q), tol * q)
        if s.parts & 2:
            phi = s.phase(i)
            self.assertTrue(np.isnan(phi[r["rec"] == 0]).all())
            for c in range(len(s.freq_id)):
                off = phi[has, c] + np.angle(sky.b(sat.chain)) / (2 * np.pi)
                off = off - sky.signal_phase(sat, np.array(ks), c)
                m = 0.5 if half_cycle else 1.0
                off = (off + m / 2) % m - m / 2
                self.assertLess(np.abs(off).max(), 1e-3)
        return ks


class Layout(Base):
    def test_offsets(self):
        """Section 4's byte offsets."""
        o = lambda t: {n: t.fields[n][1] for n in t.names}  # noqa: E731
        self.assertEqual(
            [t.itemsize for t in (rr.HEAD, rr.SOURCE, rr.REF, rr.SUM, rr.HALF)]
            + [rr.BLOCK.size],
            [1592, 368, 1048, 120, 104, 32],
        )
        want = dict(
            magic=0,
            version=8,
            head_bytes=12,
            t_open=16,
            code=24,
            pos_id=40,
            n_dish=44,
            window_records=48,
            text_bytes=52,
            pos=56,
        )
        self.assertEqual(o(rr.HEAD), want)
        want = dict(
            node=0,
            code=16,
            chain=32,
            half=48,
            chain_id=52,
            n_chan=56,
            n_win=60,
            start_utc=64,
            utc0=72,
            sample_rate=80,
            first_sample=88,
            fft_len=96,
            hops_per_record=100,
            n_input=104,
            flags=108,
            freq_id=112,
        )
        self.assertEqual(o(rr.SOURCE), want)
        self.assertEqual(o(rr.REF), dict(ref_id=0, n_input=4, model_key=8, g=24))
        want = dict(
            start=0,
            tone_sample=8,
            tone_phase=16,
            tone_freq=24,
            cp_seed=32,
            u=40,
            u_rate=64,
            fcar_report=76,
            table_id=80,
            ref_id=88,
            pos_id=92,
            prn=96,
            catnum=100,
            slot=104,
            dir_rec=106,
            n_wiped=108,
            n_unwiped=110,
            n_fresh=112,
            n_repin=114,
            dir_src=116,
            sign_state=117,
            flags=118,
            zero=119,
        )
        self.assertEqual(o(rr.SUM), want)
        want = dict(
            start=0,
            frame_first=8,
            frame_last=16,
            n_packed=24,
            n_off=32,
            n_late=40,
            n_full=48,
            n_mismatch=56,
            n_error=64,
            n_row_cut=72,
            n_cell_shifted=80,
            lag_s=88,
            n_expected=92,
            n_received=94,
            flags=96,
            zero=100,
        )
        self.assertEqual(o(rr.HALF), want)
        sizes = [
            rr.row_dtype(1, n, p).itemsize for n, p in ((6, 3), (6, 0), (2, 3), (2, 0))
        ]
        self.assertEqual(sizes, [11928, 3384, 4120, 1272])

    def test_a_file_cut_anywhere(self):
        """Every whole block before the cut, no exception, and the reader says that it stopped."""
        sky = rs.Sky(
            cs(), [rs.Sat("cs_1176", 4, 9, track=rs.overhead())], n_frame=frames_for(2)
        )
        s = self.sums(sky)
        p = os.path.join(self.dir, "a.grd")
        ends = pack_file(p, s)
        with open(p, "rb") as f:
            data = f.read()
        whole = rr.RecFile(p)
        self.assertEqual(
            (whole.problem, len(whole.blocks), len(whole.halves)), ("", 2, 2)
        )
        self.assertEqual(whole.text["config"]["chains"], s.cfg["chains"])
        self.assertEqual(
            len(ends), 1 + 2 + 1 + 2 + 2
        )  # head, sources, model, rows, half rows
        cut = os.path.join(self.dir, "cut.grd")
        kinds = lambda f: (
            len(f.sources),
            len(f.refs),
            len(f.blocks),
            len(f.halves),
        )  # noqa: E731
        seen = {ends[-1]: kinds(whole)}
        for n in range(ends[-3], ends[-1]):
            with open(cut, "wb") as f:
                f.write(data[:n])
            f = rr.RecFile(cut)
            self.assertEqual(f.problem == "", n in ends, n)
            seen.setdefault(max(e for e in ends if e <= n), kinds(f))
            self.assertEqual(kinds(f), seen[max(e for e in ends if e <= n)])
        self.assertEqual(
            list(seen.values()), [(2, 1, 2, 2), (2, 1, 2, 0), (2, 1, 2, 1)]
        )
        for n in ends[:-1]:  # and at the end of every other block
            with open(cut, "wb") as f:
                f.write(data[:n])
            self.assertEqual(rr.RecFile(cut).problem, "")
        # In the middle of the largest block.
        with open(cut, "wb") as f:
            f.write(data[: ends[3] + 700])
        with self.assertWarnsRegex(UserWarning, "ends inside a block"):
            self.assertEqual(len(rr.select([cut])), 1)
        for n in (0, 1000, 1700):
            with open(cut, "wb") as f:
                f.write(data[:n])
            with self.assertRaises(ValueError):
                rr.RecFile(cut)
            with self.assertWarnsRegex(UserWarning, "left out"):
                self.assertEqual(rr.select([cut]), [])

    def test_damage(self):
        sky = rs.Sky(
            cs(), [rs.Sat("cs_1176", 4, 9, track=rs.overhead())], n_frame=frames_for(2)
        )
        p = os.path.join(self.dir, "a.grd")
        ends = pack_file(p, self.sums(sky))
        with open(p, "rb") as f:
            data = bytearray(f.read())
        for at, value in ((0, 0), (4, 9), (8, 77), (12, 40), (16, 9), (20, 8), (24, 1)):
            bad = bytearray(data)
            bad[ends[3] + at] = value
            with open(p, "wb") as f:
                f.write(bad)
            f = rr.RecFile(p)
            self.assertNotEqual(f.problem, "", at)
            self.assertEqual((len(f.sources), len(f.blocks)), (1, 1), at)

    def test_find(self):
        for n in (
            "20261222/rec_20261222T100000Z.grd",
            "20261222/rec_20261222T110000Z.grd",
            "20261222/rec_20261222T230001Z.grd",
            "20261223/rec_20261223T000000Z.grd.part",
        ):
            os.makedirs(os.path.join(self.dir, os.path.dirname(n)), exist_ok=True)
            open(os.path.join(self.dir, n), "w").close()
        at = rr._opened("rec_20261222T000000Z.grd")
        self.assertEqual(at, 1797897600.0)
        got = lambda a, b: [
            os.path.basename(p)[4:15]
            for p in rr.find(at + a * 3600, at + b * 3600, self.dir)
        ]  # noqa: E731, E501
        self.assertEqual(got(10.2, 10.5), ["20261222T10"])
        # Rows of 10:59 may have been finished after 11:00.
        self.assertEqual(got(10.2, 10.99), ["20261222T10", "20261222T11"])
        self.assertEqual(got(23.5, 23.999), ["20261222T23", "20261223T00"])
        # A file left behind by a crash whose name was taken.
        for n in (
            "rec_20261222T100000Z_1.grd",
            "rec_20261222T100000Z_12.grd",
            "rec_20261222T100000Z.grd.old",
        ):
            open(os.path.join(self.dir, "20261222", n), "w").close()
        self.assertEqual(got(10.2, 10.5), ["20261222T10"] * 3)
        self.assertEqual(got(11.2, 11.5), ["20261222T11"])


class Known(Base):
    """The numpy version of the sums, through a file and the reader, against the answers."""

    def test_no_noise(self):
        sats = [
            rs.Sat("gw_1202", 779, 60001, wiped=all_wiped, track=rs.overhead(2)),
            rs.Sat(
                "gw_1202",
                780,
                60002,
                wiped=all_wiped,
                amp=3.0,
                carrier_error_hz=-1.6,
                steps=False,
                track=rs.overhead(2, 0.012, 3.0, 50.0),
            ),
            rs.Sat("cs_1176", 4, 60003, amp=30.0, track=rs.overhead(1, 0.012, 1.0)),
        ]
        sky = rs.Sky({**gw(), **cs()}, sats, n_frame=frames_for(3))
        s = self.sums(sky)
        a = self.series(s)
        self.assertEqual(
            [(x.name, len(x.rows), x.parts) for x in a],
            [("cx19/0 gw_1202", 6, 3), ("cx19/0 cs_1176", 3, 3)],
        )
        for x in a:
            self.assertEqual(x.refs[int(x.rows["ref_id"][0])][1][16], 0)
            for i in range(len(x.rows)):
                self.assertEqual(len(self.right(sky, x, i)), 96)
        r = a[0].rows
        self.assertEqual(r["n_fresh"][r["prn"] == 779].tolist(), [1, 0, 0])
        self.assertEqual(r["n_repin"][r["prn"] == 779].tolist(), [95, 96, 96])
        self.assertTrue((r["dir_rec"] == 47).all())
        # The satellite with 30 times the amplitude did not fit int16 as it was.
        h = rs.unpack_frame(sky.frames()[-1][0])
        self.assertTrue(h[4]["shift"].any() and h[0]["n_cell_shifted"] > 0)

    def test_noise(self):
        """No bias at any signal strength."""
        track = rs.overhead(12)
        for snr in (0.35, 0.7, 1.4):
            sat = rs.Sat("gw_1202", 7, 1, snr=snr, wiped=all_wiped, track=track)
            sky = rs.Sky(gw(), [sat], n_frame=frames_for(24), seed=5)
            (x,) = self.series(self.sums(sky))
            d, q, _ = sky.answer(sat, np.ones(96))
            r = x.rows["d"] @ np.diag(np.conj(d) / np.abs(d) ** 2)
            out = [
                r[..., sky.in_sum()].mean(-1).real,
                r[..., 64:].mean(-1).real,
                x.rows["q"] / q,
            ]
            for name, v in zip(("X", "Y", "Q"), out):
                mean, err = v.mean(), v.std() / np.sqrt(v.size)
                self.assertLess(abs(mean - 1.0), 4 * err, (snr, name, mean, err))
                if snr > 0.5:
                    self.assertLess(err, 0.03, (snr, name))

    def an_old_model(self, spread, seed, snr=None, windows=1):
        """(a sky whose element model is wrong by phases of `spread` rad rms, its row or rows)"""
        sat = rs.Sat(
            "cs_1176", 4, 3, snr=snr, wiped=all_wiped, track=rs.overhead(windows / 2)
        )
        sky = rs.Sky(cs(), [sat], n_frame=frames_for(windows), seed=seed)
        off = np.random.default_rng(seed).standard_normal(128)
        sky.model["cs_1176"] = sky.model["cs_1176"] * np.exp(1j * spread * off)
        (x,) = self.series(self.sums(sky), flags=0)
        return sky, x

    def test_one_reference(self):
        """With an old element model D has a phase error on the X inputs; one_reference() finds
        G conj(b) from D, Q and the model alone, or says that it cannot."""
        solved = 0
        for spread, seed in ((0, 1), (0.3, 2), (1, 3), (1.5, 4), (1.5, 5), (99, 6)):
            sky, x = self.an_old_model(spread, seed)
            self.right(sky, x, 0, what="dp")
            r, b, on = x.rows[0], sky.b("cs_1176"), sky.in_sum()
            h, power = rr.one_reference(r["d"], r["q"], x.refs[int(r["ref_id"])][1])
            other = np.setdiff1d(np.arange(128), on)
            self.assertTrue((h[:, other] == r["d"][:, other]).all())
            if abs(b) < 5.5:
                self.assertTrue(np.isnan(h[:, on]).all() and np.isnan(power).all())
                continue
            solved += 1
            want = 96 * sky.gain["cs_1176"] * np.conj(b)
            self.assertLess(np.abs(h / want - 1).max(), 2e-3, (spread, abs(b)))
            self.assertLess(np.abs(power / (96 * abs(b) ** 2) - 1).max(), 1e-3)
            # As it is in the file, the phase of an X input is wrong by thousandths of a cycle.
            turn = lambda d: np.abs(np.angle(d / want))[:, on].max() / (  # noqa: E731
                2 * np.pi
            )
            self.assertLess(turn(h), 1e-4)
            if spread >= 1:
                self.assertGreater(turn(r["d"]), 3e-3)
        self.assertGreaterEqual(solved, 5)

    def test_one_reference_with_noise(self):
        """The sums of many rows give the same; and there is no answer where there is no signal."""
        sky, x = self.an_old_model(1.0, 3, snr=20.0, windows=24)
        g, on, b = x.refs[int(x.rows["ref_id"][0])][1], sky.in_sum(), sky.b("cs_1176")
        d, q = x.rows["d"].sum(0, np.complex128), x.rows["q"].sum(0)
        turn = lambda d: (  # noqa: E731
            np.angle(d * b / sky.gain["cs_1176"])[:, on] / (2 * np.pi)
        )
        h, power = rr.one_reference(d, q, g)
        before, after = turn(d).std(), turn(h).std()
        self.assertLess(after, 0.5 * before, (before, after))
        h, power = rr.one_reference(np.zeros((3, 2, 128)), np.zeros((3, 2)), g)
        self.assertEqual((h.shape, power.shape), ((3, 2, 128), (3, 2)))
        self.assertTrue(np.isnan(power).all() and np.isnan(h[..., on]).all())
        h, power = rr.one_reference(d, -q, g)
        self.assertTrue(np.isnan(power).all() and np.isnan(h[..., on]).all())

    def test_random_signs(self):
        """A sign common to a record changes neither D nor Q; the phase is known to half a cycle."""
        sat = rs.Sat("cs_1176", 4, 3, symbols="record", track=rs.overhead(1))
        sky = rs.Sky(cs(), [sat], n_frame=frames_for(2))
        (x,) = self.series(self.sums(sky))
        for i in range(2):
            self.right(sky, x, i, half_cycle=True)

    def test_symbols_come_and_go(self):
        """40 of 96 records with their symbols removed: two rows, and D from the 40 alone."""
        first_40 = lambda k: k % 96 < 40  # noqa: E731
        sat = rs.Sat(
            "gw_1202", 7, 1, symbols="short", wiped=first_40, track=rs.overhead(1)
        )
        sky = rs.Sky(gw(), [sat], n_frame=frames_for(1))
        yes, no = sorted(self.series(self.sums(sky)), key=lambda s: -s.parts)
        self.assertEqual(
            (yes.parts, no.parts, len(yes.rows), len(no.rows)), (3, 0, 1, 1)
        )
        a, b = yes.rows[0], no.rows[0]
        self.assertEqual((a["n_wiped"], a["n_unwiped"], a["flags"]), (40, 0, 0))
        self.assertEqual(
            (b["n_wiped"], b["n_unwiped"], b["flags"], b["ref_id"]), (0, 56, 8, 0)
        )
        self.assertEqual((a["dir_rec"], b["dir_rec"]), (39, 47))
        self.assertAlmostEqual(
            float(b["u"] @ b["u"]), 1.0, 12
        )  # the direction is stored
        self.assertEqual(self.right(sky, yes, 0), list(range(40)))
        self.right(sky, no, 0, what="p")
        # On a signal without short symbols both kinds have D, and together they are the whole.
        sat = rs.Sat("cs_1176", 4, 1, wiped=first_40, track=rs.overhead(1))
        sky = rs.Sky(cs(), [sat], n_frame=frames_for(1))
        (x,) = self.series(self.sums(sky))
        self.assertEqual(x.rows["n_wiped"].tolist(), [40, 0])
        for i in (0, 1):
            self.right(sky, x, i)
        d, q, p = sky.answer(sat, np.ones(96))
        self.assertLess(np.abs(x.rows["d"].sum(0) - d).max(), 1e-3 * np.abs(d).max())

    def test_what_is_missing(self):
        """No direction, no model, a damaged one: power alone, the same power."""
        sat = rs.Sat("gw_1202", 7, 1, wiped=all_wiped, track=rs.overhead(1))
        sky = rs.Sky(gw(), [sat], n_frame=frames_for(1))
        cfg, frames = sky.write(self.dir), sky.frames()
        good = self.sums(sky, frames, cfg).rows[0]
        self.assertEqual((good["flags"], good["dir_src"]), (0, 1))
        bad = os.path.join(self.dir, "bad")
        with open(cfg["model_file"]) as f:
            model = json.load(f)
        model["bands"]["1202"][3][1] = float("nan")
        with open(bad, "w") as f:
            json.dump(model, f)
        for flag, change in (
            (2, dict(dirs_file=bad)),
            (4, dict(model_file=bad)),
            (4, dict(model_file=self.dir + "/none")),
            (6, dict(model_file=bad, dirs_file=self.dir + "/none")),
            (4, dict(chains={"gw_1202": dict(model_key="nobody", needs_signs=True)})),
            (4, dict(left_out_inputs=list(range(64)))),
        ):
            (r,) = self.sums(sky, frames, {**cfg, **change}).rows
            self.assertEqual((r["flags"], r["ref_id"], "d" in r), (flag, 0, False))
            self.assertEqual(r["power"].tolist(), good["power"].tolist())
            self.assertEqual(r["catnum"], 0 if flag & 2 else 1)
        self.assertEqual(
            self.sums(sky, frames, {**cfg, "chains": {"gw_1202": dict(on=False)}}).rows,
            [],
        )
        self.assertEqual(self.sums(sky, frames, {**cfg, "chains": {}}).rows, [])

    def test_new_files_are_used_from_the_next_window_on(self):
        sat = rs.Sat("gw_1202", 7, 1, wiped=all_wiped, track=rs.overhead(1))
        sky = rs.Sky(gw(), [sat], n_frame=frames_for(4))
        cfg = sky.write(self.dir)
        path = cfg["model_file"]
        with open(path) as f:
            model = json.load(f)
        os.unlink(path)
        s = rs.Sums(cfg)
        for i, (b, clock) in enumerate(sky.frames()):
            if i == 30:  # in the second window
                with open(path, "w") as f:
                    json.dump(model, f)
            if i == 50:  # in the third
                model["bands"]["1202"][5] = [0.0, 0.0]
                with open(path + ".new", "w") as f:
                    json.dump(model, f)
                os.replace(path + ".new", path)
                with open(cfg["dirs_file"], "wb") as f:
                    f.write(b"nonsense")
            s.frame(b, clock)
        s.stop()
        self.assertEqual([r["flags"] for r in s.rows], [4, 4, 0, 0])
        self.assertEqual(len({r["ref_id"] for r in s.rows}), 3)
        self.assertEqual({r["table_id"] for r in s.rows}, {int(sky.t0 * 1e3)})

    def test_channels_and_broken_records(self):
        """A satellite on some of the channels, a record that did not run, one without a phase,
        and a channel without replica energy."""
        faults = {5: "idle", 6: "no phase", 7: "no energy"}
        sat = rs.Sat(
            "gw_1202",
            7,
            1,
            wiped=all_wiped,
            track=rs.overhead(1),
            chans=(1, 4),
            fault=faults.get,
        )
        sky = rs.Sky(gw(), [sat], n_frame=frames_for(1))
        s = self.sums(sky)
        self.assertEqual(s.counts, {"skipped": 1})
        (x,) = self.series(s)
        r = x.rows[0]
        self.assertEqual(r["n"].tolist(), [0, 93, 0, 0, 94, 0])
        self.assertEqual(np.flatnonzero(r["rec"] == 0).tolist(), [5, 6])
        for c, n in ((1, 93), (4, 94)):
            d, q, p = sky.answer(sat, np.ones(n))
            self.assertLess(np.abs(r["d"][c] - d).max(), 1e-3 * np.abs(d).max())
            self.assertLess(np.abs(r["power"][c] - p).max(), 1e-3 * p.max())
        self.assertEqual(np.abs(r["d"][[0, 2, 3, 5]]).max(), 0.0)
        gone = np.isnan(x.phase(0))
        self.assertEqual(gone.sum(0).tolist(), [96, 3, 96, 96, 2, 96])

    def test_two_satellites_on_one_code(self):
        """The higher one is taken; when they change places, the window has two rows."""
        a = rs.Sat("gw_1202", 7, 1, wiped=all_wiped, track=rs.overhead(0.0, 0.3))
        b = rs.Sat(
            "gw_1202",
            7,
            2,
            wiped=all_wiped,
            seen=lambda k: False,
            track=rs.overhead(1.0, 0.3),
        )
        sky = rs.Sky(gw(), [a, b], n_frame=frames_for(1))
        rows = sorted(self.sums(sky).rows, key=lambda r: r["catnum"])
        self.assertEqual([r["catnum"] for r in rows], [1, 2])
        self.assertEqual(sum(r["n_wiped"] for r in rows), 96)


class Time(Base):
    def sky(self, epochs=None, n=2, **more):
        sat = rs.Sat("cs_1176", 4, 9, track=rs.overhead(1))
        return rs.Sky(cs(), [sat], n_frame=frames_for(n), epochs=epochs, **more)

    def test_lost_frames_and_a_window_not_at_its_beginning(self):
        """The records also need not begin on the grid that sample 0 starts."""
        T, off = 1798000000.0, 700 * rs.FFT_LEN
        lost = lambda h, i: i in (3, 4, 30)  # noqa: E731
        sky = self.sky([(0, T, None, 96 * REC * 50 + 12 * REC + off)], lost=lost)
        s = self.sums(sky)
        (x,) = self.series(s)
        self.assertEqual(x.rows["n_unwiped"].tolist(), [96 - 12 - 8, 96 - 4, 12])
        places = np.flatnonzero(x.rows["rec"][0]).tolist()
        self.assertEqual(places, [k for k in range(12, 96) if not 24 <= k < 32])
        for i in range(3):
            self.right(sky, x, i)
        got = rr.half_rows([self.dir + "/a.grd"])[
            ("cx19", 0, T, float(x.source["utc0"]))
        ]
        self.assertEqual(got["n_received"].tolist(), [76, 92, 12])
        self.assertAlmostEqual(x.utc[0] + (12 * REC + off) / FS, T, 5)
        self.assertAlmostEqual(x.record_utc(0)[12], T + 0.5 * REC / FS, 5)

    def test_the_f_engine_starts_again(self):
        """The node goes on with the old start time: the time is doubtful until it has a new one."""
        T = 1798000000.0
        old = T - 96 * REC * 1000 / FS
        epochs = [
            (0, T, old, 96 * REC * 1000),
            (30, T, old, 96 * REC * 3),
            (54, T + 9, None, 96 * REC * 4),
        ]
        sky = self.sky(epochs, 4)
        s = self.sums(sky)
        self.assertEqual(s.counts, {"epochs": 2})
        good, doubt, after = [], [], []
        for x in self.series(s):
            for i, r in enumerate(x.rows):
                {1: doubt}.get(
                    int(r["flags"]), after if x.source["start_utc"] > T else good
                ).append((x, i))
        self.assertEqual(
            [[int(x.rows["n"][i][0]) for x, i in v] for v in (good, doubt, after)],
            [[96, 24], [96], [96, 72]],
        )
        for x, i in good + after:
            self.right(sky, x, i)
        for x, i in doubt:
            self.right(sky, x, i, what="p")
            self.assertEqual(
                (x.parts, x.rows["catnum"][i], x.rows["u"][i].tolist()),
                (0, 0, [0, 0, 0]),
            )
        self.assertEqual(len(rr.utc0_of(rr.RecFile(self.dir + "/a.grd").sources)), 2)

    def test_a_wrong_start_time(self):
        """1024 weeks early, an hour off, none at all; and the switch for old data."""
        T = 1798000000.0
        seq = 96 * REC * 1000
        true = T - seq / FS
        for utc0, flag in (
            (true - 1024 * 7 * 86400, 1),
            (true + 3600, 1),
            (0.0, 1),
            (true - 290, 0),
            (true - 310, 1),
            (true + 4.9, 0),
            (true + 5.2, 1),
        ):
            sky = self.sky([(0, T, utc0, seq)], 1)
            cfg, frames = sky.write(self.dir), sky.frames()
            got = {r["flags"] & 1 for r in self.sums(sky, frames, cfg).rows}
            self.assertEqual(got, {flag}, utc0 - true)
            got = {
                r["flags"] & 1
                for r in self.sums(sky, frames, {**cfg, "check_clock": False}).rows
            }
            self.assertEqual(got, {int(utc0 <= 0)}, utc0 - true)

    def test_repeated_and_silent(self):
        sky = self.sky()
        cfg, frames = sky.write(self.dir), sky.frames()
        once = self.sums(sky, frames, cfg)
        s = self.sums(sky, frames[:30] + frames[20:30] + frames[30:], cfg)
        self.assertEqual(s.counts, {"repeated": 10})
        self.assertEqual(
            [r["d"].tolist() for r in s.rows], [r["d"].tolist() for r in once.rows]
        )
        s = rs.Sums(cfg)
        for b, clock in frames[:30]:
            s.frame(b, clock)
        s.tick(clock + 119.0)
        self.assertEqual((len(s.rows), len(s.half_rows)), (1, 1))
        s.tick(clock + 120.0)
        self.assertEqual((len(s.rows), len(s.half_rows)), (2, 2))

    def test_long_rows(self):
        """12 windows in a row are the sum of twelve rows of one."""
        sats = [rs.Sat("cs_1176", 4, 9, snr=2.0, track=rs.overhead(6))]
        lost = lambda h, i: i % 17 == 3  # noqa: E731
        sky = rs.Sky(
            cs(),
            sats,
            n_frame=frames_for(12),
            lost=lost,
            epochs=[(0, 5.0, None, 960 * REC * 12)],
        )
        cfg, frames = sky.write(self.dir), sky.frames()
        ones = self.sums(sky, frames, cfg).rows
        cfg["chains"] = {"cs_1176": dict(model_key="cs1176", n_win=12, phase=False)}
        s = self.sums(sky, frames, cfg)
        (r,) = s.rows
        self.assertEqual((len(ones), len(r["rec"]), "z" in r), (12, 1152, False))
        self.assertEqual(
            r["rec"].tolist(), np.concatenate([o["rec"] for o in ones]).tolist()
        )
        for k in ("d", "q", "power", "energy", "n"):
            both = sum(o[k] for o in ones)
            self.assertLess(np.abs(r[k] - both).max(), 1e-9 * np.abs(both).max(), k)
        (x,) = self.series(s)
        self.assertEqual(
            (x.parts, int(x.source["n_win"]), len(x.rows["rec"][0])), (1, 12, 1152)
        )
        with self.assertRaises(ValueError):
            x.phase(0)


class Adding(Base):
    def test_a_window_split_by_a_restart(self):
        """Two processes, one after the other: their pieces add up to the unbroken sum."""
        sky = rs.example(3.2)
        cfg, frames = sky.write(self.dir), sky.frames()
        whole = self.sums(sky, frames, cfg)
        for cut in (58, 71):  # before and after the middle of the second window
            self._split(cfg, frames, cut)
        self.assertEqual(len(whole.half_rows), len(sky.halves) * 4)

    def _split(self, cfg, frames, cut):
        p = [os.path.join(self.dir, n) for n in ("a.grd", "b.grd", "c.grd")]
        for path, part in zip(p, (frames[:cut], frames[cut:], frames)):
            pack_file(path, self.sums(None, part, cfg))
        ends = [(s.name, s.parts) for s in rr.select(p[2:])]
        n = 0
        for s, name in zip(rr.select(p[:2]), ends):
            self.assertEqual((s.name, s.parts), name)
            got = rr.add(s)
            (want,) = [x for x in rr.select(p[2:]) if (x.name, x.parts) == name]
            n += len(s.rows) - len(got.rows)
            self.assertEqual(len(got.rows), len(want.rows))
            self.assertEqual(got.parts, want.parts & 1)
            for k in got.rows.dtype.names:
                a, b = got.rows[k], want.rows[k]
                if a.dtype.kind in "iu":
                    self.assertEqual(a.tolist(), b.tolist(), k)
                else:
                    self.assertLessEqual(np.abs(a - b).max(), 1e-6 * np.abs(b).max(), k)
        self.assertGreaterEqual(n, 8)
        a, b = rr.half_rows(p[:2]), rr.half_rows(p[2:])
        self.assertEqual(list(a), list(b))
        for k in a:
            for f in ("start", "n_received", "frame_first", "frame_last"):
                self.assertEqual(a[k][f].tolist(), b[k][f].tolist())

    def test_what_does_not_add(self):
        sky = rs.example(1.0)
        s = self.sums(sky)
        (x,) = self.series(s, chain="cs_1176", half=1)
        two = lambda y: rr.Series(
            x.source, x.parts, np.concatenate([x.rows, y]), x.refs
        )  # noqa: E731
        # The same records twice are not two pieces.
        with self.assertWarnsRegex(UserWarning, "same records"):
            self.assertEqual(len(rr.add(two(x.rows)).rows), 2)
        for field, value in (
            ("ref_id", 5),
            ("pos_id", 5),
            ("catnum", 5),
            ("prn", 5),
            ("start", 0),
            ("flags", 1),
        ):
            y = x.rows.copy()
            y[field] = value
            y["rec"] = 0
            self.assertEqual(len(rr.add(two(y)).rows), 2, field)
        y = x.rows.copy()
        y["rec"] = 0
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(len(rr.add(two(y)).rows), 1)

    def test_select_and_join(self):
        """Halves whose sample counts differ are put together by their time."""
        s = self.sums(rs.example(2.0))
        for r in s.rows + s.half_rows:
            if r["source"]["half"] == 1:
                r["source"]["utc0"] += 2e-4
        x = self.series(s, chain="gw_1202", flags=0)
        self.assertEqual([y.name for y in x], ["cx19/0 gw_1202", "cx19/1 gw_1202"])
        got = rr.join(x)
        self.assertEqual(len(rr.utc0_of(x)), 1)
        self.assertEqual({k[2] for k in got}, {311, 779, 1403})
        for (e, start, prn, cat), rows in got.items():
            self.assertEqual([i for i, _ in rows], [0, 1])
            for i, j in rows:
                self.assertEqual(
                    (x[i].rows["prn"][j], x[i].rows["start"][j]), (prn, start)
                )
        for r in s.rows + s.half_rows:
            if r["source"]["half"] == 1:
                r["source"]["utc0"] += 2e-3
        x = self.series(s, chain="gw_1202", flags=0)
        self.assertEqual(
            (len(rr.utc0_of(x)), {len(v) for v in rr.join(x).values()}), (2, {1})
        )
        utc = x[0].utc
        y = self.series(
            s, chain="gw_1202", half=0, prn=[779], t0=utc[-1] - 0.1, t1=utc[-1] + 0.1
        )
        self.assertEqual([len(z.rows) for z in y], [1])
        self.assertEqual(self.series(s, node="cx20"), [])
        # A row whose time is doubtful is put together with none.
        n = 0
        for r in s.rows:
            if r["source"]["half"] == 1 and r["prn"] == 779:
                r["source"]["utc0"], r["flags"] = x[0].source["utc0"], 1
                n += 1
        x = self.series(s, chain="gw_1202")
        rows = [ij for v in rr.join(x).values() for ij in v]
        self.assertEqual(len(rows), sum(len(y.rows) for y in x) - n)
        self.assertFalse(any(x[i].rows["flags"][j] & 1 for i, j in rows))

    def test_show(self):
        p = os.path.join(self.dir, "a.grd")
        pack_file(p, self.sums(rs.example(2.0)), extra=b"GRB1 and an end")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rr.show(p)
        for text in (
            "ends inside a block",
            "gw_1202",
            "no direction, symbols",
            "complex",
            "cx19/1",
        ):
            self.assertIn(text, out.getvalue())

    def test_summary(self):
        """The numbers show() prints, as values that json can write."""
        p = os.path.join(self.dir, "a.grd")
        pack_file(p, self.sums(rs.example(2.0)))
        s = json.loads(json.dumps(rr.summary(p)))
        self.assertEqual(s["problem"], "")
        self.assertEqual(
            {(h["node"], h["half"]) for h in s["halves"]}, {("cx19", 0), ("cx19", 1)}
        )
        for h in s["halves"]:
            self.assertTrue(0 < h["received"] <= h["expected"])
        f = rr.RecFile(p)
        rows = sum(len(r) for _, _, r in f.blocks)
        self.assertEqual(sum(k["rows"] for k in s["kinds"]), rows)
        self.assertIn(
            ("gw_1202", "complex"), {(k["chain"], k["kind"]) for k in s["kinds"]}
        )


class Config(unittest.TestCase):
    def test_the_receivers_config(self):
        """config/gnss_rec_sum.yaml (what it shares with the nodes: test_gen_chord_gnss_config.py)."""
        import yaml

        conf = os.path.join(rs.rd.HERE, "..", "..", "..", "config")
        with open(os.path.join(conf, "gnss_rec_sum.yaml")) as f:
            cfg = yaml.safe_load(f)
        c = cfg["gnss_rec_sum"]
        on = {k for k, v in c["chains"].items() if v["on"]}
        self.assertEqual(on, {"gw_1202", "cs_1176"})
        self.assertEqual(len(c["chains"]), 10)
        for name, v in c["chains"].items():
            self.assertIn(name.split("_")[0], rs.rd.SYSTEMS)
            self.assertEqual(v.get("needs_signs", False), name == "gw_1202")
            self.assertEqual(v.get("n_win", 1), 1 if name in on else 12)
            self.assertEqual(v.get("phase", True), name in on)
            self.assertIsInstance(v["model_key"], str)
        self.assertEqual(c["dirs_file"], rs.rd.DEFAULT_OUT)
        self.assertEqual(c["base_dir"], rr.BASE)
        self.assertEqual(c["file_s"], rr.FILE_S)
        # The numpy version reads the same block, and finds all its files.
        c = dict(
            c, positions_file=os.path.join(conf, os.path.basename(c["positions_file"]))
        )
        s = rs.Sums(c)
        self.assertEqual(s.pos.shape, (64, 3))
        # The original of the copy that gnss-rec-dirs.service makes (gnss_rec_dirs.Copy).
        c["model_file"] = "/home/kvand/gnss/fixtures/cube_phase_ref/current.json"
        if not os.path.exists(c["model_file"]):
            self.skipTest("no element model here")
        for name in c["chains"]:
            g, ref_id = s._model(name)
            self.assertEqual((g[16], g[80]), (0, 0), name)
            self.assertGreater(np.count_nonzero(g[:64]), 40, name)


class Program(Base):
    """The numpy version against kotekan's, on the same frames."""

    INTEGERS = (
        "start tone_sample table_id ref_id pos_id prn catnum slot dir_rec n_wiped n_unwiped "
        "n_fresh n_repin dir_src sign_state flags"
    ).split()

    def setUp(self):
        if not PROGRAM:
            self.skipTest("GNSS_REC_SUM_FILE is not set")
        super().setUp()

    def run_program(self, cfg, frames):
        """The files it wrote for these frames, and its state."""
        os.makedirs(cfg["base_dir"], exist_ok=True)
        was = set(glob.glob(cfg["base_dir"] + "/*/*"))
        with open(self.dir + "/config.json", "w") as f:
            json.dump(cfg, f)
        with open(self.dir + "/frames.bin", "wb") as f:
            f.writelines(b for b, _ in frames)
        p = subprocess.run(
            [PROGRAM, self.dir + "/config.json", self.dir + "/frames.bin"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        files = sorted(set(glob.glob(cfg["base_dir"] + "/*/*")) - was)
        self.assertTrue(files and all(f.endswith(".grd") for f in files), files)
        return files, json.loads(p.stdout.strip().splitlines()[-1])

    def same(self, sky, frames=None, cfg=None):
        cfg = cfg or sky.write(self.dir)
        frames = sky.frames() if frames is None else frames
        files, _ = self.run_program(cfg, frames)
        # The program takes the end of each frame, as the frame gives it, for the clock.
        end = lambda h: float(h["utc0"]) + (int(h["seq0"]) + FRAME) / FS  # noqa: E731
        mine = self.sums(sky, [(b, end(rs.unpack_frame(b)[0])) for b, _ in frames], cfg)
        got = {}
        for path in files:
            f = rr.RecFile(path)
            self.assertEqual(f.problem, "")
            self.assertEqual(f.pos.tolist(), sky.pos.tolist())
            for src, parts, rows in f.blocks:
                s = rr.Series(f.sources[src], parts, rows, f.refs)
                for i in range(len(s.rows)):
                    got.setdefault(self._key(s.source, s.rows[i]), []).append((s, i))
        want = {}
        for r in mine.rows:
            want.setdefault(self._key(r["source"], r), []).append(r)
        self.assertEqual(
            {k: len(v) for k, v in got.items()}, {k: len(v) for k, v in want.items()}
        )
        for k, rows in want.items():
            for r, (s, i) in zip(rows, got[k]):
                self._same_row(r, s, i)
        self._same_halves(files, mine)
        return files, mine

    def _same_halves(self, files, mine):
        who = ("node", "half", "start_utc", "utc0")
        got, want = {}, {}
        for key, rows in rr.half_rows(files).items():
            for w in rows:
                got[*key, int(w["start"]), int(w["flags"])] = [
                    int(w[k])
                    for k in ("n_received", "frame_first", "frame_last", *rr.COUNTERS)
                ]
                self.assertEqual(w["n_expected"], 96)
                self.assertEqual(w["lag_s"], 0.0)
        for w in mine.half_rows:
            want[*(w["source"][k] for k in who), w["start"], w["flags"]] = [
                w["n_received"],
                w["frame_first"],
                w["frame_last"],
                *w["counters"],
            ]
        self.assertEqual(got, want)

    @staticmethod
    def _key(source, r):
        t = lambda x: x.decode() if isinstance(x, bytes) else x  # noqa: E731
        who = [t(source[k]) for k in ("node", "half", "start_utc", "utc0", "chain")]
        return (
            *who,
            *(int(r[k]) for k in ("start", "prn", "catnum", "flags")),
            bool(r["n_wiped"]),
        )

    def _same_row(self, r, s, i):
        g = s.rows[i]
        self.assertEqual(s.freq_id.tolist(), list(r["source"]["freq_id"]))
        for k in ("first_sample", "flags", "n_win"):
            self.assertEqual(int(s.source[k]), r["source"][k], k)
        self.assertEqual(s.parts, (1 if "d" in r else 0) | (2 if "z" in r else 0))
        for k in self.INTEGERS:
            self.assertEqual(int(g[k]), int(r.get(k, 0)), k)
        for k in ("rec", "n"):
            self.assertEqual(g[k].tolist(), r[k].tolist(), k)
        for k in ("power", "d", "q", "energy"):
            if k in r:
                self.assertLessEqual(
                    np.abs(g[k] - r[k]).max(), 1e-6 * np.abs(r[k]).max(), k
                )
        self.assertLess(np.abs(g["u"] - r["u"]).max(), 1e-12)
        self.assertLess(np.abs(g["u_rate"] - r["u_rate"]).max(), 1e-8)
        turn = float(g["tone_phase"]) - r["tone_phase"]
        self.assertLess(abs(turn - round(turn)), 1e-6)
        self.assertEqual(float(g["tone_freq"]), r["tone_freq"])
        self.assertEqual(float(g["cp_seed"]), r["cp_seed"])
        if "z" in r:
            scale = (
                np.abs(np.stack([r["z"].real, r["z"].imag])).max(axis=(0, 1)) / 32767.0
            )
            self.assertLessEqual(np.abs(g["z_scale"] - scale).max(), 1e-5 * scale.max())
            scale[scale == 0.0] = 1.0  # a channel without a value
            z = np.stack([r["z"].real, r["z"].imag], -1) / scale[None, :, None]
            self.assertLessEqual(np.abs(g["z"] - z).max(), 2.0)
            model, want = s.refs[int(g["ref_id"])][1], s.source["chain"]
            self.assertEqual(want.decode(), r["source"]["chain"])
            self.assertEqual(np.count_nonzero(model[:64]), 63)

    def test_something_of_everything(self):
        self.same(rs.example(6.0))

    def test_epochs(self):
        """An F-engine start under a running node, a node's own start, a start time that moves."""
        T = 1798000000.0
        old = T - 96 * REC * 1000 / FS
        sky = rs.example(6.0, seed=3)
        sky.epochs = [(0, T, old, 96 * REC * 1000), (40, T, old, 96 * REC * 3)]
        for i, start in ((70, T + 9), (100, T + 14)):
            seq = 96 * REC * i + (i % 3) * REC
            sky.epochs.append((i, start, T + (i * FRAME - seq) / FS, seq))
        _, mine = self.same(sky)
        self.assertEqual(mine.counts["epochs"], 6)

    def test_restart(self):
        sky = rs.example(4.0, seed=4)
        cfg, frames = sky.write(self.dir), sky.frames()
        a, _ = self.same(sky, frames[:101], cfg)
        b, _ = self.same(sky, frames[101:], cfg)
        self.assertFalse(set(a) & set(b))
        whole = copy.deepcopy(cfg)
        whole["base_dir"] = self.dir + "/whole"
        c, _ = self.run_program(whole, frames)
        for s in rr.select(a + b):
            (want,) = [
                x for x in rr.select(c) if (x.name, x.parts) == (s.name, s.parts)
            ]
            got = rr.add(s)
            self.assertEqual(got.rows["rec"].tolist(), want.rows["rec"].tolist())
            for k in ("power", "d", "q"):
                if k in got.rows.dtype.names:
                    top = np.abs(want.rows[k]).max()
                    self.assertLessEqual(
                        np.abs(got.rows[k] - want.rows[k]).max(), 1e-6 * top
                    )

    def test_long_rows(self):
        sky = rs.example(14.0, seed=6)
        for name, (_, _, c) in sky.chains.items():
            c.update(n_win=12, phase=False)
        self.same(sky)


if __name__ == "__main__":
    unittest.main()
