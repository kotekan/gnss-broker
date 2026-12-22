#!/usr/bin/env python3
"""A made-up sky for the 10-ms record stream, and a second opinion on the sums made of it.

  Sky      frames as the nodes send them (kotekan gnssRecStream.hpp) from known satellites, dish
           phases, carriers and data symbols, with whatever faults are asked for; the direction
           table, element model and dish positions that go with them; and the right answers
  Sums     the sums of kotekan's GnssRecSum, plainly and slowly, from section 1 to 3 of
           builds/rec-stream/SPEC.md and not from the C++, so that the two can check each other

    gnss_rec_sky.py DIR [--seconds S]    writes DIR/frames.bin and what goes with it, for
                                         kotekan's  gnss_rec_sum_file DIR/config.json DIR/frames.bin

test_gnss_rec_read.py uses all of it.
"""
import argparse
import json
import os
import zlib

import numpy as np

import gnss_rec_dirs as rd

FFT_LEN, HOPS, N_REC, N_INPUT, FS = 16384, 2048, 4, 128, 3.2e9
REC = FFT_LEN * HOPS  # samples of a record
FRAME = REC * N_REC
WINDOW = 96  # records
C_M_S = 299792458.0
POSITIONS = os.path.join(
    rd.HERE,
    "..",
    "..",
    "..",
    "config",
    "elem_positions_taua_20261024_by_dish_gh20261215.json",
)

# The frame: gnssRecStream.hpp's structs, and PrnCtl of gnssGpuChain.hpp.
HEADER = np.dtype(
    [
        (n, "<u4")
        for n in "magic version bytes header_bytes chain_bytes row_bytes cell_bytes n_chain n_freq "
        "n_row n_cell off_chain off_freq off_row off_cell off_value n_input n_rec "
        "hops_per_record fft_len lanes".split()
    ]
    + [("half", "<i4"), ("node", "S16"), ("code", "S16")]
    + [("start_utc", "<f8"), ("sample_rate", "<f8"), ("utc0", "<f8"), ("seq0", "<i8")]
    + [
        (n, "<u8")
        for n in "frame_no n_packed n_off n_late n_full n_mismatch n_error n_row_cut "
        "n_cell_shifted".split()
    ]
)
CHAIN = np.dtype(
    [
        ("name", "S16"),
        ("chain_id", "<i4"),
        ("n_prn", "<i4"),
        ("sent", "<i4"),
        ("n_chan", "<i4"),
    ]
    + [
        ("first_freq", "<u4"),
        ("first_row", "<u4"),
        ("n_row", "<u4"),
        ("n_row_live", "<u4"),
    ]
    + [("conj_mask", "<u8")]
)
ROW = np.dtype(
    [("run", "u1"), ("reanchored", "u1"), ("prn", "<u2"), ("job0", "<i4")]
    + [("fcar_report", "<f4"), ("n_owned", "<f4"), ("cp_seed", "<f8"), ("f_nco", "<f8")]
    + [("chan_mask", "<u8"), ("ctrim_hz", "<f8"), ("ang0", "<f8"), ("phi_ddop", "<f8")]
    + [("fcar", "<f8"), ("dcyc", "<f8"), ("rot", "<f4", 8)]
    + [("window_start", "<i8"), ("chain", "<u2"), ("slot", "<u2"), ("rec", "<u2")]
    + [("n_cell", "<u2"), ("first_cell", "<u4"), ("reserved", "<u4")]
)
CELL = np.dtype(
    [("scale", "<f8"), ("energy", "<f8"), ("chan", "<i4"), ("shift", "<i4")]
)
COUNTERS = HEADER.names[-8:]
MAGIC = 0x31535247  # "GRS1"
RUN, RUN_SIGNS = 1, 2
assert [t.itemsize for t in (HEADER, CHAIN, ROW, CELL)] == [224, 56, 136, 24]


def pack_frame(head, chains, rows):
    """A frame's bytes. head: values of HEADER. chains: [(name, id, slots, freq_ids, conj_mask)].
    rows, in order of chain, slot, record: [(chain number, slot, record, {values of ROW},
    [(channel, scale, energy, shift, values[128, 2]), ...])]."""
    h, c = np.zeros(1, HEADER), np.zeros(len(chains), CHAIN)
    freqs = []
    r = np.zeros(len(rows), ROW)
    cells, values = [], []
    for i, (k, slot, rec, ctl, got) in enumerate(rows):
        for n, v in ctl.items():
            r[i][n] = v
        r[i]["chain"], r[i]["slot"], r[i]["rec"] = k, slot, rec
        r[i]["first_cell"], r[i]["n_cell"] = len(cells), len(got)
        for chan, scale, energy, shift, v in got:
            cells.append((scale, energy, chan, shift))
            values.append(v)
    for i, (name, cid, n_prn, ids, conj) in enumerate(chains):
        mine = np.flatnonzero(r["chain"] == i)
        first = int(mine[0]) if len(mine) else 0
        c[i] = (
            name,
            cid,
            n_prn,
            1,
            len(ids),
            len(freqs),
            first,
            len(mine),
            len(mine),
            conj,
        )
        freqs += list(ids)
    n_freq = len(freqs)
    freqs = np.array(freqs + [0] * (n_freq % 2), "<i4")
    cells = np.array(cells, CELL)
    values = np.array(values, "<i2").reshape(-1, N_INPUT, 2)
    off = np.cumsum([HEADER.itemsize, c.nbytes, freqs.nbytes, r.nbytes, cells.nbytes])
    start = (int(off[4]) + 63) // 64 * 64
    layout = dict(
        magic=MAGIC,
        version=1,
        bytes=start + values.nbytes,
        header_bytes=HEADER.itemsize,
        chain_bytes=CHAIN.itemsize,
        row_bytes=ROW.itemsize,
        cell_bytes=CELL.itemsize,
        n_chain=len(c),
        n_freq=n_freq,
        n_row=len(r),
        n_cell=len(cells),
        off_chain=off[0],
        off_freq=off[1],
        off_row=off[2],
        off_cell=off[3],
        off_value=start,
        n_input=N_INPUT,
        n_rec=N_REC,
        hops_per_record=HOPS,
        fft_len=FFT_LEN,
        lanes=1,
        sample_rate=FS,
    )
    for n, v in {**layout, **head}.items():
        h[n] = v
    parts = [h.tobytes(), c.tobytes(), freqs.tobytes(), r.tobytes(), cells.tobytes()]
    return b"".join(parts + [b"\0" * (start - int(off[4])), values.tobytes()])


def unpack_frame(b):
    """(header, chains, freq_ids, rows, cells, values[cell, 128, 2]) of a frame's bytes."""
    h = np.frombuffer(b, HEADER, 1)[0]
    table = lambda t, n, o: np.frombuffer(b, t, int(h[n]), int(h[o]))  # noqa: E731
    values = np.frombuffer(
        b, "<i2", int(h["n_cell"]) * N_INPUT * 2, int(h["off_value"])
    )
    return (
        h,
        table(CHAIN, "n_chain", "off_chain"),
        table("<i4", "n_freq", "off_freq"),
        table(ROW, "n_row", "off_row"),
        table(CELL, "n_cell", "off_cell"),
        values.reshape(-1, N_INPUT, 2),
    )


def frames_of(b):
    """The frames in a string of frames."""
    o = 0
    while o < len(b):
        n = int(np.frombuffer(b, HEADER, 1, o)[0]["bytes"])
        yield b[o : o + n]
        o += n


class Sat:
    """A satellite on one chain: its place, signal and data, and how the nodes follow it.

    snr      amplitude over noise of the array sum of one record; None: no noise
    carrier_error_hz   the replica's carrier minus the signal's
    steps    the replica takes a new carrier, trim and phase in every record; else once a second,
             and its phase then goes on through the record
    symbols  None: no data; "record": a random sign for each record that is left in it; "short":
             symbols shorter than a record, so a record that is not wiped keeps a random part of
             its strength
    wiped    f(number of the record in the sky) -> whether the node removed the symbols
    track    f(seconds) -> (east, north, up), or None: nobody knows where it is
    chans    the channels it covers, as indices into the chain's; None: all
    fault    f(number of the record) -> None, or what is wrong with it: "idle" (the slot did not
             run), "no phase" (ang0 is not a number), "no energy" (none on its first channel)
    """

    def __init__(
        self,
        chain,
        prn,
        catnum=0,
        snr=None,
        amp=1.0,
        carrier_error_hz=0.7,
        steps=True,
        symbols=None,
        wiped=lambda k: False,
        seen=lambda k: True,
        track=None,
        slot=None,
        chans=None,
        fault=lambda k: None,
    ):
        self.chain, self.prn, self.catnum, self.snr, self.amp = (
            chain,
            prn,
            catnum,
            snr,
            amp,
        )
        self.err, self.steps, self.symbols, self.wiped = (
            carrier_error_hz,
            steps,
            symbols,
            wiped,
        )
        self.seen, self.track, self.slot = seen, track, slot
        self.chans, self.fault = chans, fault


def overhead(t_top=30.0, rate=0.012, azimuth=0.6, elevation_deg=80.0):
    """The track of a satellite that is highest at t_top and turns at `rate` rad/s."""
    e, a = np.radians(elevation_deg), azimuth
    top = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
    along = np.array([np.cos(a), -np.sin(a), 0.0])
    return (
        lambda t: np.cos(rate * (t - t_top)) * top + np.sin(rate * (t - t_top)) * along
    )


class Sky:
    """See the module's text.

    chains   {name: (freq_ids, conj_mask, {settings of the chain in GnssRecSum's config})}
    sats     [Sat]; in a chain's slots in this order, with an empty slot after each
    halves   [(node, half)]
    t0       unix time of the sky's first record
    epochs   [(first frame, start_utc, utc0, first sample)], for all halves: from that frame on
             the node says this. utc0 None: the true one. Default: one epoch.
    lost     f(half number, frame) -> whether that frame does not arrive
    """

    def __init__(
        self,
        chains,
        sats,
        halves=(("cx19", 0),),
        n_frame=72,
        t0=1798000000.0,
        epochs=None,
        lost=lambda h, i: False,
        left_out=(16, 80),
        seed=1,
    ):
        self.chains, self.sats, self.halves, self.n_frame = (
            chains,
            sats,
            list(halves),
            n_frame,
        )
        self.t0, self.lost, self.left_out = t0, lost, list(left_out)
        self.seed = seed
        first = 96 * REC * 1000
        self.epochs = []
        for i, start_utc, utc0, seq in epochs or [(0, t0 - 5000.0, None, first)]:
            true = t0 + (i * FRAME - seq) / FS
            self.epochs.append((i, start_utc, true if utc0 is None else utc0, seq))
        with open(POSITIONS) as f:
            by_dish = json.load(f)["positions_by_dish"]
        self.pos = np.array([by_dish[str(d)] for d in range(64)], float)
        rng = np.random.default_rng(seed)
        # What each input does to the signal, by chain; and the model of it: the phases alone.
        self.gain, self.model = {}, {}
        for name in chains:
            a = 1.0 + 0.2 * rng.standard_normal(N_INPUT)
            g = np.maximum(a, 0.2) * np.exp(2j * np.pi * rng.random(N_INPUT))
            self.gain[name] = g
            self.model[name] = g / np.abs(g)
        # The carrier on the sky, as the node's fcar has it, and a Doppler shift.
        self.f0 = [
            np.mean(chains[s.chain][0]) * FS / FFT_LEN + rng.uniform(-3e4, 3e4)
            for s in sats
        ]
        self.phi0 = rng.random(len(sats))
        # Channels of a satellite have different phases.
        self.chan_phase = {id(s): rng.random(len(chains[s.chain][0])) for s in sats}
        self.arrays = {}

    # -- the right answers ------------------------------------------------------------------
    def signal_phase(self, s, k, chan):
        """[cycles] The signal's phase at the middle of record k of the sky. Its frequency is
        f0 at the sky's start and falls by 60 Hz/s."""
        i = self.sats.index(s)
        t = np.longdouble((np.asarray(k) * 2 + 1) * (REC // 2)) / np.longdouble(FS)
        turn = (
            np.longdouble(self.phi0[i]) + self.f0[i] * t - np.longdouble(30.0) * t * t
        )
        return np.asarray((turn + self.chan_phase[id(s)][chan]) % 1.0, float)

    def signal_hz(self, s, k):
        return self.f0[self.sats.index(s)] - 60.0 * (k + 0.5) * REC / FS

    def in_sum(self):
        """The X inputs of the array sum."""
        return np.array([e for e in range(64) if e not in self.left_out])

    def b(self, chain):
        """The response of the array sum."""
        x = self.in_sum()
        return np.vdot(self.model[chain][x], self.gain[chain][x])

    def answer(self, s, strengths):
        """(D[128], Q, P[128]) without noise, for one channel: strengths = the |s| of the
        records in the row."""
        g, big = self.model[s.chain], self.gain[s.chain]
        x, b = self.in_sum(), self.b(s.chain)
        w = float(np.sum(np.square(strengths)))
        d = big * np.conj(b)
        d[x] = big[x] * np.conj(b - np.conj(g[x]) * big[x])
        q = abs(b) ** 2 - np.sum(np.abs(big[x]) ** 2)
        return w * d, w * q, w * np.abs(big) ** 2

    # -- the frames -------------------------------------------------------------------------
    def epoch(self, i):
        return max((e for e in self.epochs if e[0] <= i), key=lambda e: e[0])

    def record_of(self, start_utc, utc0, sample):
        """The number in the sky of the record that begins at a sample of an epoch."""
        for i, a, u, seq in self.epochs:
            if a == start_utc and u == utc0 and sample >= seq:
                k = i * N_REC + (sample - seq) // REC
                if self.epoch(k // N_REC)[3] == seq:
                    return k
        raise KeyError((start_utc, utc0, sample))

    def frames(self):
        """[(bytes, UTC of the frame's true end)] in order of arrival. self.strength[half number,
        satellite][record] is what was left of the signal's amplitude."""
        self.strength = {}
        out = [[] for _ in range(self.n_frame)]
        for h in range(len(self.halves)):
            self._half(h, out)
        return [f for frames in out for f in frames]

    def _half(self, h, out):
        rng = np.random.default_rng([self.seed, h])
        names = list(self.chains)
        steer = [self._steering(s) for s in self.sats]
        follow = [None] * len(self.sats)
        strength = [np.zeros(self.n_frame * N_REC) for _ in self.sats]
        for j in range(len(self.sats)):
            self.strength[h, j] = strength[j]
        slots, used = [], {n: 0 for n in names}
        for s in self.sats:
            slots.append(used[s.chain] if s.slot is None else s.slot)
            used[s.chain] = slots[-1] + 2
        order = sorted(
            range(len(self.sats)),
            key=lambda j: (names.index(self.sats[j].chain), slots[j]),
        )
        count = dict.fromkeys(("n_packed", "n_late", "n_cell_shifted"), 0)
        last = None
        for i in range(self.n_frame):
            first, start_utc, utc0, seq = self.epoch(i)
            if start_utc != last:
                count, frame_no, last = dict.fromkeys(count, 0), 0, start_utc
            rows = []
            for j in order:
                s = self.sats[j]
                for r in range(N_REC):
                    k = i * N_REC + r
                    if s.seen(k):
                        ctl, cells = self._record(
                            s, k, rng, follow, j, steer[j], strength[j]
                        )
                        ctl["window_start"] = seq + (i - first) * FRAME + r * REC
                        count["n_cell_shifted"] += sum(c[3] > 0 for c in cells)
                        rows.append((names.index(s.chain), slots[j], r, ctl, cells))
            node, half = self.halves[h]
            head = dict(
                node=node, code="made-up", half=half, start_utc=start_utc, utc0=utc0
            )
            head.update(count, seq0=seq + (i - first) * FRAME, frame_no=frame_no)
            table = [
                (n, c + 1, max(used[n], 1), self.chains[n][0], self.chains[n][1])
                for c, n in enumerate(names)
            ]
            frame_no += 1
            # Every second lost frame is lost in the node, the others on the way.
            lost = self.lost(h, i)
            count["n_late" if lost and i % 2 else "n_packed"] += 1
            if not lost:
                out[i].append(
                    (pack_frame(head, table, rows), self.t0 + (i + 1) * FRAME / FS)
                )

    def _steering(self, s):
        """[record, chan, 64] The phase of the wave at each dish, against the origin."""
        if s.track is None:
            return None
        t = (np.arange(self.n_frame * N_REC) + 0.5) * REC / FS
        u = np.array([s.track(x) for x in t])
        f = np.array(self.chains[s.chain][0]) * FS / FFT_LEN
        return np.exp(
            -2j * np.pi * f[None, :, None] * (u @ self.pos.T)[:, None, :] / C_M_S
        )

    def _record(self, s, k, rng, follow, j, steer, strength):
        """(values of ROW, cells) of record k as the node sends it."""
        ids, conj, _ = self.chains[s.chain]
        wiped = bool(s.wiped(k))
        fresh = follow[j] is None
        if fresh or s.steps or k % 100 == 37:
            ctrim = rng.uniform(-3.0, 3.0)
            fcar = self.signal_hz(s, k) + s.err - ctrim
            ang0 = rng.uniform(-np.pi, np.pi)
        else:
            # The replica goes on: n0 of this record is one record after the last one's.
            fcar, ctrim, ang0 = follow[j]
            ang0 += 2 * np.pi * (((fcar + ctrim) * (REC / FS)) % 1.0)
        follow[j] = (fcar, ctrim, ang0)
        replica = ang0 / (2 * np.pi) + (fcar + ctrim) * (REC // 2 - (FFT_LEN - 1)) / FS
        sign = 1.0
        if s.symbols == "short" and not wiped:
            sign = rng.uniform(-1.0, 1.0)
        elif s.symbols == "record":
            sign = rng.choice([-1.0, 1.0])
        strength[k] = abs(sign) * s.amp
        noise = 0.0
        if s.snr is not None:
            noise = s.amp * abs(self.b(s.chain)) / (s.snr * np.sqrt(len(self.in_sum())))
        e0 = HOPS * rng.uniform(0.5, 1.5)
        scale = 7.0 / (3.0 * np.sqrt(e0 / HOPS))
        cells = []
        fault = s.fault(k)
        covered = range(len(ids)) if s.chans is None else s.chans
        for c in covered:
            turn = replica - self.signal_phase(s, k, c)
            a = sign * s.amp * self.gain[s.chain] * np.exp(2j * np.pi * float(turn))
            if steer is not None:
                a = a * np.tile(steer[k, c], 2)
            if s.snr is not None:
                a = a + noise * np.sqrt(0.5) * (
                    rng.standard_normal(N_INPUT) + 1j * rng.standard_normal(N_INPUT)
                )
            if (conj >> c) & 1:
                a = np.conj(a)
            energy = e0 * rng.uniform(0.9, 1.1)
            v = np.stack([a.real, a.imag], -1) * scale * energy
            shift = max(0, int(np.ceil(np.log2(np.abs(v).max() / 32767.0 + 1e-9))))
            if fault == "no energy" and c == covered[0]:
                energy = 0.0
            cells.append(
                (c, scale, energy, shift, np.rint(v / (1 << shift)).astype("<i2"))
            )
        ctl = dict(
            run=0 if fault == "idle" else RUN | (RUN_SIGNS if wiped else 0),
            reanchored=1 if fresh else 3 if s.steps else 0,
            prn=s.prn,
            fcar_report=fcar - round(fcar, -5),
            cp_seed=rng.uniform(0, 1e4),
            chan_mask=sum(1 << c for c in covered),
            ctrim_hz=ctrim,
            ang0=np.nan if fault == "no phase" else ang0,
            fcar=fcar,
        )
        return ctl, cells

    # -- the files beside them --------------------------------------------------------------
    def write(self, d, **settings):
        """dirs.bin, model.json, positions.json and config.json, the settings of GnssRecSum's
        config for them, in the directory d. -> the settings."""
        t0, t1 = self.t0 - 60.0, self.t0 + self.n_frame * FRAME / FS + 60.0
        tracks, points, n = [], [], 0
        for s in self.sats:
            if s.track is None:
                continue
            sysc = rd.SYSTEMS[s.chain.split("_")[0]]
            dt = rd.LEO_S if sysc in "WX" else rd.HIGH_S
            t = np.arange(np.floor(t0 / dt), np.ceil(t1 / dt) + 1) * dt
            if (sysc, s.prn, s.catnum) in [(x[6].decode(), x[2], x[3]) for x in tracks]:
                continue
            p = np.zeros(len(t), rd.POINT)
            p["u"], p["src"] = [s.track(x - self.t0) for x in t], 1
            p["rate"] = np.gradient(p["u"], dt, axis=0)
            tracks.append((t[0], dt, s.prn, s.catnum, n, len(t), sysc.encode(), b""))
            points.append(p)
            n += len(t)
        text = json.dumps(
            {"made": "a made-up sky", "satellites": {}, "sources": []}
        ).encode()
        head = (rd.MAGIC, rd.VERSION, rd.HEAD.size, int(self.t0 * 1e3), 0.0, 0.0, 0.0)
        data = [
            rd.HEAD.pack(*head, len(tracks), n, len(text), 0),
            np.array(tracks, rd.TRACK),
        ]
        rd.write(
            os.path.join(d, "dirs.bin"), b"".join([*map(bytes, data + points), text])
        )
        bands = {}
        for name, (_, _, cfg) in self.chains.items():
            g = 0.7 * self.model[name]  # the size of an entry must not matter
            bands[cfg["model_key"]] = [[z.real, z.imag] for z in g.tolist()]
        self._json(d, "model.json", {"t": "made up", "bands": bands})
        by_dish = {str(i): p for i, p in enumerate(self.pos.tolist())}
        self._json(
            d,
            "positions.json",
            {"what": "for a made-up sky", "positions_by_dish": by_dish},
        )
        cfg = dict(
            base_dir=os.path.join(d, "sums"),
            dirs_file=os.path.join(d, "dirs.bin"),
            model_file=os.path.join(d, "model.json"),
            positions_file=os.path.join(d, "positions.json"),
            chains={name: c[2] for name, c in self.chains.items()},
            left_out_inputs=self.left_out,
            min_free_gb=0,
        )
        cfg.update(settings)
        self._json(d, "config.json", cfg)
        return cfg

    @staticmethod
    def _json(d, name, x):
        with open(os.path.join(d, name), "w") as f:
            json.dump(x, f)


class Sums:
    """The sums, record by record. frame() takes a frame and the clock's time, tick() the time
    alone, stop() ends it.

    rows     finished rows: dicts with the fields of the file's SumRow (gnss_rec_read.SUM), the
             arrays of the row (z as complex numbers, not scaled), and `source`, a dict
    half_rows   dicts: source, start, n_received, flags, frame_first, frame_last, counters
    counts   records and frames that were not used, by reason
    """

    def __init__(self, cfg):
        self.cfg = cfg
        with open(cfg["positions_file"]) as f:
            p = json.load(f)["positions_by_dish"]
        self.pos = np.array([p[str(d)] for d in range(64)], "<f8")
        self.pos_id = zlib.crc32(self.pos.tobytes())
        self.dirs = self.dirs_sig = None
        self.models, self.model_sig = {}, None
        self.halves = {}
        self.rows, self.half_rows, self.counts = [], [], {}

    def _count(self, what):
        self.counts[what] = self.counts.get(what, 0) + 1

    # -- what comes from files --------------------------------------------------------------
    @staticmethod
    def _sig(path):
        try:
            st = os.stat(path)
            return st.st_ino, st.st_mtime_ns
        except OSError:
            return None

    def _table(self):
        """The newest direction table that could be read."""
        sig = self._sig(self.cfg["dirs_file"])
        if sig is not None and sig != self.dirs_sig:
            self.dirs_sig = sig
            try:
                self.dirs = rd.Table(self.cfg["dirs_file"])
            except (OSError, ValueError):
                pass
        return self.dirs

    def _model(self, chain):
        """(g[128], id) of a chain, or None."""
        sig = self._sig(self.cfg["model_file"])
        if sig is not None and sig != self.model_sig:
            self.model_sig = sig
            try:
                with open(self.cfg["model_file"]) as f:
                    self.models = json.load(f)["bands"]
            except (OSError, ValueError, KeyError):
                pass
        try:
            a = np.array(self.models[self.cfg["chains"][chain]["model_key"]], float)
        except (KeyError, ValueError):
            return None
        if a.shape != (N_INPUT, 2) or not np.isfinite(a).all():
            return None
        z = a[:, 0] + 1j * a[:, 1]
        size = np.abs(z)
        g = np.where(size < 1e-30, 0.0, z / np.maximum(size, 1e-30)).astype("<c8")
        g[list(self.cfg.get("left_out_inputs", []))] = 0.0
        if not g[:64].any():
            return None
        return g.astype(complex), zlib.crc32(g.tobytes())

    # -- time -------------------------------------------------------------------------------
    def frame(self, data, clock):
        h, chains, freqs, rows, cells, values = unpack_frame(data)
        key = (h["node"].decode(), int(h["half"]))
        on = {}
        for i, c in enumerate(chains):
            name = c["name"].decode()
            if self.cfg["chains"].get(name, {"on": False}).get("on", True):
                f = freqs[c["first_freq"] : c["first_freq"] + c["n_chan"]]
                on[i] = (name, tuple(f.tolist()), int(c["conj_mask"]))
        who = (float(h["start_utc"]), float(h["utc0"]))
        lists = {n: f for n, f, _ in on.values()}
        seq0, frame_no = int(h["seq0"]), int(h["frame_no"])
        s = self.halves.get(key)
        if s and who[0] == s["who"][0] and frame_no <= s["frame_no"]:
            return self._count("repeated")
        back = bool(s) and who == s["who"] and seq0 <= s["seq0"]
        if s is None or who != s["who"] or lists != s["lists"] or back:
            if s:
                self._close(s)
                self._count("epochs")
            lost_time = back or (bool(s) and who == s["who"] and s["lost_time"])
            s = dict(
                who=who,
                lists=lists,
                lost_time=lost_time,
                first=seq0,
                groups={},
                windows={},
            )
            s["source"] = dict(node=key[0], half=key[1], start_utc=who[0], utc0=who[1])
            s["source"].update(first_sample=seq0, flags=2 if back else 0)
            self.halves[key] = s
        s.update(seq0=seq0, frame_no=frame_no, clock=clock)
        self._close(s, seq0)
        doubtful = s["lost_time"] or who[1] <= 0
        if self.cfg.get("check_clock", True):
            lag = clock - (who[1] + (seq0 + int(h["n_rec"]) * REC) / FS)
            doubtful = doubtful or not -5.0 <= lag <= 300.0
        for r in range(int(h["n_rec"])):
            start = (seq0 + r * REC) // (WINDOW * REC) * WINDOW * REC
            w = s["windows"].setdefault(
                start,
                dict(
                    source=s["source"],
                    start=start,
                    n_received=0,
                    flags=0,
                    frame_first=frame_no,
                ),
            )
            w["n_received"] += 1
            w["flags"] |= int(doubtful)
            w["frame_last"] = frame_no
            w["counters"] = [int(h[n]) for n in COUNTERS]
        for row in rows:
            if int(row["chain"]) in on and row["run"] & RUN:
                c0, n = int(row["first_cell"]), int(row["n_cell"])
                chain = on[int(row["chain"])]
                self._record(
                    s, chain, row, cells[c0 : c0 + n], values[c0 : c0 + n], doubtful
                )

    def tick(self, clock):
        for s in self.halves.values():
            if clock - s["clock"] >= self.cfg.get("close_after_s", 120.0):
                self._close(s)

    def stop(self):
        for s in self.halves.values():
            self._close(s)

    def _close(self, s, seq0=None):
        """Finish what ended before sample seq0; without it, everything."""
        for where in (s["groups"], s["windows"]):
            for k in list(where):
                end = where[k]["start"] + WINDOW * REC * where[k].get("n_win", 1)
                if seq0 is None or seq0 >= end:
                    done = where.pop(k)
                    if where is s["windows"]:
                        self.half_rows.append(done)
                    else:
                        for r in done["rows"].values():
                            self._finish(r)

    # -- the sums ---------------------------------------------------------------------------
    def _record(self, s, chain, row, cells, values, doubtful):
        name, freq_ids, conj = chain
        cfg = self.cfg["chains"][name]
        n_win, n_chan = cfg.get("n_win", 1), len(freq_ids)
        if not np.isfinite(row["ang0"]):
            return self._count("skipped")
        w = int(row["window_start"])
        span = WINDOW * REC * n_win
        start = w // span * span
        k = (w - start) // REC
        mid = w + REC // 2
        g = s["groups"].get((name, start))
        if g is None:
            g = dict(
                start=start,
                n_win=n_win,
                rows={},
                table=self._table(),
                model=self._model(name),
            )
            s["groups"][name, start] = g
        flags, where = 0, None
        if doubtful:
            flags |= 1
        else:
            if g["table"] is not None:
                sysc = rd.SYSTEMS.get(name.split("_")[0], "?")
                where = g["table"].at(sysc, int(row["prn"]), s["who"][1] + mid / FS)
            if where is None:
                flags |= 2
        if g["model"] is None:
            flags |= 4
        wiped = bool(row["run"] & RUN_SIGNS)
        if cfg.get("needs_signs", False) and not wiped:
            flags |= 8
        key = (int(row["prn"]), where["catnum"] if where else 0, wiped, flags)
        freq = float(row["fcar"]) + float(row["ctrim_hz"])
        phase = (
            float(row["ang0"]) / (2 * np.pi) + freq * (REC // 2 - (FFT_LEN - 1)) / FS
        )
        t = g["rows"].get(key)
        if t is None:
            t = dict(
                source=dict(s["source"], chain=name, freq_id=freq_ids, n_win=n_win)
            )
            t["source"]["flags"] |= int(cfg.get("needs_signs", False))
            t.update(
                start=start,
                prn=key[0],
                catnum=key[1],
                flags=flags,
                slot=int(row["slot"]),
            )
            t.update(tone_sample=mid, tone_phase=phase % 1.0, tone_freq=freq)
            t.update(
                cp_seed=float(row["cp_seed"]), fcar_report=float(row["fcar_report"])
            )
            t.update(pos_id=self.pos_id, ref_id=0 if flags else g["model"][1])
            t.update(
                table_id=g["table"].id if where else 0,
                u=np.zeros(3),
                u_rate=np.zeros(3),
            )
            t.update(dir_src=0, dir_rec=0, n_wiped=0, n_unwiped=0, n_fresh=0, n_repin=0)
            t["rec"] = np.zeros(WINDOW * n_win, np.uint8)
            t["energy"], t["n"] = np.zeros(n_chan), np.zeros(n_chan, int)
            t["power"] = np.zeros((n_chan, N_INPUT))
            t["T"], t["S"] = np.zeros((n_chan, N_INPUT), complex), np.zeros(n_chan)
            t["z"] = (
                np.zeros((WINDOW * n_win, n_chan), complex)
                if cfg.get("phase", True)
                else None
            )
            t["g"], t["best"] = None if flags else g["model"][0], None
            g["rows"][key] = t
        if t["rec"][k]:
            return self._count("skipped")
        again = int(row["reanchored"])
        t["rec"][k] = 1 + 2 * wiped + 4 * (again == 1) + 8 * (again == 3)
        t["n_wiped" if wiped else "n_unwiped"] += 1
        t["n_fresh"] += again == 1
        t["n_repin"] += again == 3
        off_middle = abs(2 * k + 1 - WINDOW * n_win)
        if t["best"] is None or off_middle < t["best"]:
            t["best"] = off_middle
            if where:
                t.update(u=where["u"], u_rate=where["rate"], dir_src=where["src"])
                t["dir_rec"] = k
        for cell, v in zip(cells, values):
            if not cell["energy"] > 0:
                continue
            c = int(cell["chan"])
            a = (v[:, 0] + 1j * v[:, 1].astype(float)) * 2.0 ** int(cell["shift"])
            a = a / cell["scale"] / cell["energy"]
            if (conj >> c) & 1:
                a = np.conj(a)
            t["power"][c] += np.abs(a) ** 2
            t["energy"][c] += cell["energy"]
            t["n"][c] += 1
            if flags:
                continue
            f = freq_ids[c] * FS / FFT_LEN
            turns = f * (self.pos @ where["u"]) / C_M_S
            a = a * np.exp(2j * np.pi * np.tile(turns, 2))
            r = np.sum(np.conj(t["g"][:64]) * a[:64])
            t["T"][c] += a * np.conj(r)
            t["S"][c] += abs(r) ** 2
            if t["z"] is not None:
                tone = t["tone_phase"] + t["tone_freq"] * (
                    (mid - t["tone_sample"]) / FS
                )
                t["z"][k, c] = np.conj(r) * np.exp(2j * np.pi * (phase - tone))

    def _finish(self, t):
        g, d, s = t.pop("g"), t.pop("T"), t.pop("S")
        del t["best"]
        if g is None:
            del t["z"]
        else:
            x = g[:64]
            d[:, :64] -= x * t["power"][:, :64]
            t["d"] = d
            t["q"] = s - np.sum(np.abs(x) ** 2 * t["power"][:, :64], axis=1)
            if t["z"] is None:
                del t["z"]
        self.rows.append(t)


def example(seconds=5.0, seed=1):
    """A sky with something of everything: two halves, both chains, satellites on one code, one
    whose symbols come and go, one that nobody knows, lost frames."""
    chains = {
        "gw_1202": ([6153, 6169, 6185], 0, dict(model_key="1202", needs_signs=True)),
        "cs_1176": ([6021, 6037], 2, dict(model_key="cs1176")),
    }
    all_wiped = lambda k: True  # noqa: E731
    sats = [
        Sat(
            "gw_1202",
            779,
            60001,
            snr=3.0,
            symbols="short",
            wiped=all_wiped,
            track=overhead(3),
        ),
        Sat(
            "gw_1202",
            1403,
            60002,
            snr=1.0,
            symbols="short",
            wiped=lambda k: k % 250 < 140,
            carrier_error_hz=-1.6,
            steps=False,
            track=overhead(8, 0.011, 2.0, 60.0),
        ),
        Sat("gw_1202", 5000),
        # It covers two of the three channels, and now and then something is wrong with a record.
        Sat(
            "gw_1202",
            311,
            60005,
            snr=5.0,
            amp=20.0,
            wiped=all_wiped,
            chans=(1, 2),
            fault=lambda k: {5: "idle", 50: "no phase", 95: "no energy"}.get(k % 130),
            track=overhead(5, 0.012, 1.0, 40.0),
        ),
        Sat(
            "cs_1176",
            4,
            60003,
            snr=2.0,
            carrier_error_hz=0.2,
            steps=False,
            symbols="record",
            track=overhead(-20, 0.012, 4.0, 70.0),
        ),
        # Another one with its code, which is the higher of the two from 2.5 s on.
        Sat(
            "cs_1176",
            4,
            60004,
            seen=lambda k: False,
            track=overhead(25, 0.012, 5.0, 70.0),
        ),
    ]
    n = int(np.ceil(seconds * FS / FRAME))
    lost = lambda h, i: i % (23 + h) == 7  # noqa: E731
    return Sky(chains, sats, [("cx19", 0), ("cx19", 1)], n, lost=lost, seed=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    sky = example(a.seconds)
    sky.write(os.path.abspath(a.dir))
    frames = sky.frames()
    with open(os.path.join(a.dir, "frames.bin"), "wb") as f:
        f.writelines(b for b, _ in frames)
    print(
        "%d frames, %.0f MB, in %s"
        % (len(frames), sum(len(b) for b, _ in frames) / 1e6, a.dir)
    )


if __name__ == "__main__":
    main()
