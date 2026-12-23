#!/usr/bin/env python3
"""Reads the files of the 10-ms record stream: the 1-s sums that the process on cx40 (kotekan's
GnssRecSum) makes of the nodes' prompt correlations.

Files are /var/tmp/gnss-rec/sums/<day>/rec_<day>T<time>Z.grd, one an hour, named by the clock when
they were opened; an open one ends in .grd.part and can be read as well, and one that a crashed
process left can have a _1 or more behind the Z. A file may end inside a
block, after a crash or while it is written: everything before that is good, and RecFile.problem
says what is missing. Rows are in the order in which they were finished, up to two minutes after
their data, so the rows of a time may be in the next file: find() takes that into account.

A ROW is one satellite in one window (96 records of 10.486 ms, 1.00663 s; `n_win` windows for high
satellites) on one GPU half of a node, for each of the half's channels of that signal:
  power[chan, input]   P = SUM |A|^2 over the row's records, inputs 0-63 X and 64-127 Y, dish =
                       input mod 64. Unit of the 1-s cube's `incoh`.
  energy[chan], n[chan]  SUM of the replica's energy, and the number of records
and, in rows with flags == 0 only:
  d[chan, input]       D, the steered and carrier-free sum: every record turned to the satellite's
                       direction and multiplied by the conjugate of R, the sum of the X inputs of
                       the same channel, each with its phase from the element model g (`refs`).
                       For a signal s with response G: b = SUM conj(g_j) G_j over the X inputs of
                       R, and D_e = SUM |s|^2 G_e conj(b). An X input of R has its own part taken
                       out: D_e = SUM |s|^2 G_e conj(b - conj(g_e) G_e). one_reference() puts the
                       signal of that part back, so that every input is against the same b.
  q[chan]              Q = SUM |s|^2 (|b|^2 - SUM |g_j|^2 |G_j|^2), the power of the array sum
                       without its own noise. For the Y inputs, and for the X inputs after
                       one_reference(), D / Q is the response of an input against the array, but
                       for the second term (1/60 with a good model).
  z[record, chan]      with z_scale, the phase that was removed; see phase()
D and Q have no bias from noise at any signal strength. Q can be negative without signal, and also
with it, if the model is so wrong that the X inputs cancel each other.

flags: 1 the time is doubtful (F-engine or node start time wrong), 2 no direction known, 4 no
element model, 8 the data symbols were not removed on a signal whose symbols are shorter than a
record. A row holds records of one kind only, so a window can have several rows, each with its
own count: n_wiped records had their data symbols removed, n_unwiped did not; one of them is 0.

What a user must know:
  - LOST VOLTAGE PACKETS ARE INVISIBLE HERE. They look like weaker signal in P, D and Q; neither
    `n` nor `energy` shows them. See the node's kotekan_processpacketmask_lost_samples_total
    for that time (gnss_rec_yield.py reads it for every hour).
    Lost frames do show: fewer records, and half_rows() says how many of 96 came and why.
  - The phase of gw_1202 has an open half cycle: whether all symbols of a stretch were removed
    with the right sign is not known here (sign_state is 0). It can turn inside a pass.
  - cs_1176: use the first code of a satellite (the pilot) for phase. The second one may carry
    data in bursts, which weakens its D.
  - Rows add only if both ref_id and pos_id are equal: D is against the array sum made with that
    element model. After an F-engine start the model is old until somebody replaces it. The Y
    inputs' D gets noisier then but not wrong. An X input's D also gets a PHASE error, because
    the part taken out has another phase than the rest: up to 0.01 cycles where the model is off
    by 1 rad rms, up to 0.05 at 1.5 rad, and any phase where |b| falls below about 5.
    one_reference() takes it out again as long as |b| is larger than that.
  - A satellite is `prn` and `catnum`: GuoWang and CentiSpace satellites share codes. `slot` is
    where a node had it and means nothing else.
  - Satellites below the horizon (u[2] < 0) are in the files like all others.
  - Between halves join on UTC, never on `start`: sample counts begin again at an F-engine start.
    join() does it. In rows with flag 1 the UTC is what the node said, and wrong; join() leaves
    them out.
  - After a restart of the process a window can be there twice. add() makes one row of the pieces.
  - z still holds the observatory's time code. While the IRIG-B line is high the samples are
    about 170 ps late, so the phase() of a record is off by up to 0.2 cycle on a pattern set by
    UTC: 0.04 cycle rms from record to record, alike for every satellite, channel and half.
    Nothing in the stream takes it out. Take it out per record with gnss_broker/irigcode.py and
    the fadr-irig numbers of the chains file: multiply exp(2 pi i phase()) by
    IrigModel.phasor(t, t + record, carrier, base) for the record's first sample, NOT by its
    conjugate (z turns the other way than the broker's prompt). D, Q and the power are not
    touched by it: the time code is common to the inputs.

    gnss_rec_read.py --show FILE [FILE ...]     what files hold

    files = find(t0, t1)
    for s in select(files, chain="gw_1202", prn=779, flags=0):
        s = add(s)
        s.rows["d"]        # [row, chan, 128] complex
        s.utc, s.freq_hz   # start of each row, unix s; [chan]

The layout, byte for byte: section 4 of builds/rec-stream/SPEC.md, and kotekan's gnssRecFile.hpp.
"""
import argparse
import glob
import json
import os
import struct
import warnings
from datetime import datetime, timezone

import numpy as np

BASE = "/var/tmp/gnss-rec/sums"
MAGIC, VERSION = b"GNSSRECD", 1
WINDOW = 96  # records
N_INPUT = 128
FILE_S = 3600.0
# A row reaches the file this long after its data at most: the process takes frames up to 300 s
# old, and waits 120 s for a half that fell silent.
LATE_S = 420.0
# Two epochs are the same if their UTC of sample 0 agrees to this. Each node works it out alone.
SAME_UTC0_S = 1e-3

HEAD = np.dtype(
    [
        ("magic", "S8"),
        ("version", "<u4"),
        ("head_bytes", "<u4"),  # offset of the first block
        ("t_open", "<f8"),
        ("code", "S16"),
        ("pos_id", "<u4"),
        ("n_dish", "<u4"),
        ("window_records", "<u4"),
        ("text_bytes", "<u4"),
        ("pos", "<f8", (64, 3)),
    ]
)
# magic, type, bytes with this head, source, n_row, row_bytes, parts, 0
BLOCK = struct.Struct("<8I")
BLOCK_MAGIC = 0x31425247  # "GRB1"
T_SOURCE, T_REF, T_SUM, T_HALF = 1, 2, 3, 4
SOURCE = np.dtype(
    [
        ("node", "S16"),
        ("code", "S16"),
        ("chain", "S16"),
        ("half", "<i4"),
        ("chain_id", "<i4"),
        ("n_chan", "<u4"),
        ("n_win", "<u4"),
        ("start_utc", "<f8"),
        ("utc0", "<f8"),
        ("sample_rate", "<f8"),
        ("first_sample", "<i8"),
        ("fft_len", "<u4"),
        ("hops_per_record", "<u4"),
        ("n_input", "<u4"),
        ("flags", "<u4"),  # 1 needs_signs, 2 the epoch began with a step back
        ("freq_id", "<i4", 64),
    ]
)
REF = np.dtype(
    [("ref_id", "<u4"), ("n_input", "<u4"), ("model_key", "S16"), ("g", "<c8", N_INPUT)]
)
SUM = np.dtype(
    [
        ("start", "<i8"),
        ("tone_sample", "<i8"),
        ("tone_phase", "<f8"),
        ("tone_freq", "<f8"),
        ("cp_seed", "<f8"),
        ("u", "<f8", 3),
        ("u_rate", "<f4", 3),
        ("fcar_report", "<f4"),
        ("table_id", "<i8"),
        ("ref_id", "<u4"),
        ("pos_id", "<u4"),
        ("prn", "<i4"),
        ("catnum", "<i4"),
        ("slot", "<u2"),
        ("dir_rec", "<u2"),
        ("n_wiped", "<u2"),
        ("n_unwiped", "<u2"),
        ("n_fresh", "<u2"),
        ("n_repin", "<u2"),
        ("dir_src", "u1"),
        ("sign_state", "i1"),
        ("flags", "u1"),
        ("zero", "u1"),
    ]
)
HALF = np.dtype(
    [
        ("start", "<i8"),
        ("frame_first", "<u8"),
        ("frame_last", "<u8"),
        ("n_packed", "<u8"),
        ("n_off", "<u8"),
        ("n_late", "<u8"),
        ("n_full", "<u8"),
        ("n_mismatch", "<u8"),
        ("n_error", "<u8"),
        ("n_row_cut", "<u8"),
        ("n_cell_shifted", "<u8"),
        ("lag_s", "<f4"),
        ("n_expected", "<u2"),
        ("n_received", "<u2"),
        ("flags", "<u4"),
        ("zero", "<u4"),
    ]
)
# What a node counted since it started, in every HalfRow.
COUNTERS = HALF.names[3:11]
DOUBTFUL, NO_DIRECTION, NO_REFERENCE, NO_SIGNS = 1, 2, 4, 8
FLAG_NAMES = (
    (1, "time doubtful"),
    (2, "no direction"),
    (4, "no model"),
    (8, "symbols"),
)
COMPLEX, PHASE = 1, 2  # `parts` of a block


def row_dtype(n_win, n_chan, parts):
    """A row with its arrays."""
    k = WINDOW * n_win
    f = [(n, SUM[n]) for n in SUM.names]
    f += [("rec", "u1", (k,)), ("energy", "<f8", (n_chan,)), ("n", "<i8", (n_chan,))]
    if parts & COMPLEX:
        f.append(("q", "<f8", (n_chan,)))
    if parts & PHASE:
        f.append(("z_scale", "<f8", (n_chan,)))
    f.append(("power", "<f4", (n_chan, N_INPUT)))
    if parts & COMPLEX:
        f.append(("d", "<c8", (n_chan, N_INPUT)))
    if parts & PHASE:
        f.append(("z", "<i2", (k, n_chan, 2)))
    return np.dtype(f)


class RecFile:
    """One file, whole, cut short or still open. The rows stay in the file (mapped, not read)
    until they are used. ValueError if it does not begin like one.

    head       HEAD
    text       the process's settings ("config") and what the positions file says ("positions")
    sources    [SOURCE, ...]: a half in one epoch with one chain, or without one for its half rows
    refs       {ref_id: (model key, g[128])}, the element models of the array sums
    blocks     [(source number, parts, rows)], rows of row_dtype
    halves     [(source number, HALF rows)]
    problem    why the reader stopped before the end of the file, else ""
    """

    def __init__(self, path):
        self.path = path
        if os.path.getsize(path) < HEAD.itemsize:
            raise ValueError("%s: too short" % path)
        b = np.memmap(path, np.uint8, "r")
        self.head = np.frombuffer(b, HEAD, 1)[0]
        if self.head["magic"] != MAGIC or self.head["version"] != VERSION:
            raise ValueError(
                "%s: not a record sum file of version %d" % (path, VERSION)
            )
        o = int(self.head["head_bytes"])
        if o != HEAD.itemsize + int(self.head["text_bytes"]) or o > len(b):
            raise ValueError("%s: ends inside its head" % path)
        self.text = json.loads(bytes(b[HEAD.itemsize : o]))
        self.pos = self.head["pos"]
        self.sources, self.refs, self.blocks, self.halves = [], {}, [], []
        self.problem = ""
        self._dtypes = {}
        while o < len(b) and not self.problem:
            o = self._block(b, o)

    def _block(self, b, o):
        """Take the block at `o`; where the next one is."""
        if len(b) - o < BLOCK.size:
            self.problem = "ends inside a block at byte %d" % o
            return o
        magic, kind, size, src, n, row_bytes, parts, _ = BLOCK.unpack_from(b, o)
        if magic != BLOCK_MAGIC or size != BLOCK.size + n * row_bytes:
            self.problem = "no block at byte %d" % o
            return o
        if size > len(b) - o:
            self.problem = "ends inside a block at byte %d" % o
            return o
        dtype = {T_SOURCE: SOURCE, T_REF: REF, T_HALF: HALF}.get(kind)
        if kind in (T_SUM, T_HALF) and src >= len(self.sources):
            self.problem = "rows of an unknown source at byte %d" % o
            return o
        if kind == T_SUM:
            dtype = self._dtypes.get((src, parts))
            if dtype is None:
                s = self.sources[src]
                dtype = row_dtype(int(s["n_win"]), int(s["n_chan"]), parts)
                self._dtypes[src, parts] = dtype
        if dtype is None or dtype.itemsize != row_bytes:
            self.problem = "a block of another layout at byte %d" % o
            return o
        rows = np.frombuffer(b, dtype, n, o + BLOCK.size)
        if kind == T_SOURCE:
            if src != len(self.sources) or n != 1:
                self.problem = "source %d out of order at byte %d" % (src, o)
                return o
            self.sources.append(rows[0])
        elif kind == T_REF:
            for r in rows:
                self.refs[int(r["ref_id"])] = (r["model_key"].decode(), r["g"])
        elif kind == T_SUM:
            self.blocks.append((src, parts, rows))
        else:
            self.halves.append((src, rows))
        return o + size


def _opened(path):
    """The time in a file's name, unix s."""
    name = os.path.basename(path)[4:19]
    return (
        datetime.strptime(name, "%Y%m%dT%H%M%S")
        .replace(tzinfo=timezone.utc)
        .timestamp()
    )


def find(t0, t1, base=BASE):
    """The files that can hold rows of the times t0 to t1 (unix s), in order."""
    files = sorted(
        (_opened(p), p)
        for e in ("grd", "grd.part")
        for z in ("Z.", "Z_[0-9]*.")
        for p in glob.glob(os.path.join(base, "[0-9]*", "rec_*" + z + e))
    )
    return [p for t, p in files if t0 - FILE_S <= t <= t1 + LATE_S]


def read(files):
    """The files (paths or RecFiles) as RecFiles. Files that cannot be read, and files with an
    end missing, are named in a warning."""
    out = []
    for f in files:
        if not isinstance(f, RecFile):
            try:
                f = RecFile(f)
            except (OSError, ValueError) as e:
                warnings.warn("left out: %s" % e)
                continue
            if f.problem:
                warnings.warn("%s %s" % (f.path, f.problem))
        out.append(f)
    return out


def record_samples(s):
    """Samples in a record of source `s`."""
    return int(s["fft_len"]) * int(s["hops_per_record"])


class Series:
    """The rows of one half, epoch and chain with the same arrays.

    source     SOURCE: node, half, chain, utc0, freq_id, ...
    parts      1 with q and d, 2 with z_scale and z
    rows       structured array, fields of row_dtype; sorted by start, prn, catnum, ...
    freq_hz    [chan]
    utc        [row] start of the row's time, unix s
    refs       {ref_id: (model key, g[128])}
    """

    def __init__(self, source, parts, rows, refs):
        self.source, self.parts, self.refs = source, parts, refs
        self.rows = rows[np.lexsort([rows[k] for k in reversed(ROW_KEY)])]
        n = int(source["n_chan"])
        self.freq_id = source["freq_id"][:n]
        self.freq_hz = (
            self.freq_id * float(source["sample_rate"]) / float(source["fft_len"])
        )

    @property
    def name(self):
        s = self.source
        return "%s/%d %s" % (s["node"].decode(), s["half"], s["chain"].decode())

    @property
    def utc(self):
        s = self.source
        return float(s["utc0"]) + self.rows["start"] / float(s["sample_rate"])

    def samples(self, i):
        """The sample at the middle of each record place of row i, received or not. The records of
        a row all begin the same distance after a whole number of records from its start.
        """
        r, n = self.rows[i], record_samples(self.source)
        start = int(r["start"])
        off = (int(r["tone_sample"]) - n // 2 - start) % n
        return start + off + n // 2 + n * np.arange(len(r["rec"]), dtype=np.int64)

    def record_utc(self, i):
        """Unix time of the middle of each record place of row i."""
        s = self.source
        return float(s["utc0"]) + self.samples(i) / float(s["sample_rate"])

    def phase(self, i):
        """[record, chan] The carrier phase of the array sum at the middle of each record of row
        i, in cycles from 0 to 1; NaN where there is none. It is the satellite's phase at the
        origin of the dish positions MINUS the array sum's own phase: phase() + arg(b) / 2 pi is
        the satellite's phase, with b = SUM conj(g_j) G_j as at the top of this file.

        A channel at f also has (f - carrier) x (the code delay of the replica less that of the
        signal), in s, in it: a slope over the channels that follows the code loop's error. For
        the carrier's phase fit a line over the channels, of both halves if there are two, and
        take it at the carrier."""
        if not self.parts & PHASE:
            raise ValueError("%s: these rows have no phase" % self.name)
        r = self.rows[i]
        t = (self.samples(i) - int(r["tone_sample"])) / float(
            self.source["sample_rate"]
        )
        tone = float(r["tone_phase"]) + float(r["tone_freq"]) * t
        z = r["z"].astype(float)
        out = (tone[:, None] + np.arctan2(z[..., 1], z[..., 0]) / (2 * np.pi)) % 1.0
        out[(z == 0).all(-1)] = np.nan
        return out


# What makes two rows of a series the same sum. A row's records either all had their symbols
# removed or none had, so n_wiped > 0 is part of it.
ROW_KEY = (
    "start",
    "prn",
    "catnum",
    "n_unwiped",
    "flags",
    "ref_id",
    "pos_id",
    "tone_sample",
)


def _keys(rows):
    k = [rows[n] for n in ROW_KEY[:3]] + [rows["n_wiped"] > 0]
    return list(zip(*(x.tolist() for x in k + [rows[n] for n in ROW_KEY[4:7]])))


def select(
    files, chain=None, prn=None, node=None, half=None, flags=None, t0=None, t1=None
):
    """The chosen rows of some files, copied: [Series, ...], one per half, epoch, chain, list of
    channels and kind of row (`parts`). prn and flags may be lists; t0 <= start of the row < t1,
    unix s. An epoch goes on through a restart of the process and of the node, for as long as
    the UTC of sample 0 stays the same."""
    found = (
        {}
    )  # (node, half, chain, channels, parts) -> [[source, [rows, ...], refs], ...]
    for f in read(files):
        use = []
        for s in f.sources:
            use.append(
                (chain is None or s["chain"] == chain.encode())
                and (node is None or s["node"] == node.encode())
                and (half is None or s["half"] == half)
            )
        for src, parts, rows in f.blocks:
            if not use[src]:
                continue
            s = f.sources[src]
            ok = np.ones(len(rows), bool)
            if prn is not None:
                ok &= np.isin(rows["prn"], prn)
            if flags is not None:
                ok &= np.isin(rows["flags"], flags)
            if t0 is not None or t1 is not None:
                t = float(s["utc0"]) + rows["start"] / float(s["sample_rate"])
                ok &= (t >= (t0 if t0 is not None else -np.inf)) & (
                    t < (t1 if t1 is not None else np.inf)
                )
            if not ok.any():
                continue
            n = int(s["n_chan"])
            key = (
                s["node"],
                int(s["half"]),
                s["chain"],
                tuple(s["freq_id"][:n]),
                parts,
            )
            epochs = found.setdefault(key, [])
            for e in epochs:
                if abs(float(e[0]["utc0"]) - float(s["utc0"])) <= SAME_UTC0_S:
                    break
            else:
                e = [s, [], {}]
                epochs.append(e)
            e[1].append(rows[ok])
            e[2].update(f.refs)
    return [
        Series(s, key[-1], np.concatenate(rows), refs)
        for key, epochs in found.items()
        for s, rows, refs in epochs
    ]


def _middle(row):
    """How far the record whose direction a row gives is from the middle of the row's time."""
    return abs(2 * int(row["dir_rec"]) + 1 - len(row["rec"])), int(row["dir_rec"])


def add(s):
    """`s` with the pieces of each window made one row, as if the process had not been restarted
    in it. The stored phase is not added (each piece has its own tone): the result has no z, take
    phase() from the pieces. Two rows that both claim a record are not pieces of one window: they
    are left as they are, with a warning."""
    names = [n for n in s.rows.dtype.names if n not in ("z", "z_scale")]
    dtype = row_dtype(int(s.source["n_win"]), len(s.freq_id), s.parts & COMPLEX)
    groups = {}
    for i, k in enumerate(_keys(s.rows)):
        groups.setdefault(k, []).append(i)
    out = np.zeros(len(s.rows), dtype)
    n = 0
    for idx in groups.values():
        rows = s.rows[idx]
        if (np.count_nonzero(rows["rec"], axis=0) > 1).any():
            warnings.warn(
                "%s: %d rows with the same records at %d"
                % (s.name, len(idx), rows["start"][0])
            )
            for name in names:
                out[name][n : n + len(rows)] = rows[name]
            n += len(rows)
            continue
        o = out[n]
        first = rows[int(np.argmin(rows["tone_sample"]))]
        for name in names:
            o[name] = first[name]
        near = min(rows, key=_middle)
        for name in ("u", "u_rate", "dir_src", "dir_rec", "table_id"):
            o[name] = near[name]
        for name in (
            "n_wiped",
            "n_unwiped",
            "n_fresh",
            "n_repin",
            "rec",
            "energy",
            "n",
            "q",
            "d",
            "power",
        ):
            if name in names:
                wide = (
                    np.complex128
                    if name == "d"
                    else np.float64 if name == "power" else None
                )
                o[name] = rows[name].sum(axis=0, dtype=wide)
        n += 1
    return Series(s.source, s.parts & COMPLEX, out[:n], s.refs)


def one_reference(d, q, g):
    """(D, B): D with every input against the same reference, and B = SUM |s|^2 |b|^2, the power
    of the array sum with the X inputs' own parts in it. d [..., 128], q [...] of rows with the
    element model g [128] (refs[ref_id][1]); add up rows first, a sum is better than its parts.

    An X input of R has D_x = H_x - g_x |H_x|^2 / B with H_x = SUM |s|^2 G_x conj(b), and
    B = Q + SUM |H_x|^2 / B. That gives H_x from the stored numbers alone, whatever the phases of
    g. It has one good solution only while the array sum is much stronger than an input in it,
    |b| > 5 |G|; below that, and where there is no signal, the X inputs and B are NaN.
    """
    d = np.asarray(d, complex)
    q = np.asarray(q, float)[..., None]
    x = np.flatnonzero(g[:64])
    gx, dx = np.asarray(g, complex)[x], d[..., x]
    c, a = (np.conj(gx) * dx).real, np.abs(dx) ** 2

    def own(b):
        """|H_x|^2 / B of each input for B = b: the smaller root of t^2 + (2c - b) t + a = 0."""
        y = b - 2 * c
        return 2 * a / (y + np.sqrt(np.maximum(y * y - 4 * a, 0)))

    with np.errstate(all="ignore"):
        # B - SUM own(B) grows with B; all roots are real from `lo` on.
        lo = np.max(2 * c + 2 * np.sqrt(a), axis=-1, keepdims=True)
        most = own(lo).sum(-1, keepdims=True)
        good = lo - most <= q
        hi = np.maximum(lo, q + most)
        for _ in range(60):
            b = (lo + hi) / 2
            low = b - own(b).sum(-1, keepdims=True) < q
            lo, hi = np.where(low, b, lo), np.where(low, hi, b)
        t = own(hi)
        good &= hi > 25 * t.mean(-1, keepdims=True)
    out = d.copy()
    out[..., x] = np.where(good, dx + gx * t, np.nan)
    return out, np.where(good, hi, np.nan)[..., 0]


def join(series):
    """Rows of the same satellite and time on different halves: {(epoch, start, prn, catnum):
    [(number of the series, number of the row), ...]}. `epoch` counts the different UTCs of
    sample 0, in the order of utc0_of(series). Rows with flag 1 are left out: their time is not
    known, and could be that of another row by chance."""
    epochs = utc0_of(series)
    out = {}
    for i, s in enumerate(series):
        e = int(np.argmin(np.abs(np.array(epochs) - float(s.source["utc0"]))))
        r = s.rows
        for j, k in enumerate(
            zip(*(r[n].tolist() for n in ("start", "prn", "catnum")))
        ):
            if not r["flags"][j] & DOUBTFUL:
                out.setdefault((e, *k), []).append((i, j))
    return out


def utc0_of(series):
    """The different UTCs of sample 0 among series or SOURCEs, in order: more than one at the same
    time means that a node has the time wrong, or has missed an F-engine start."""
    out = []
    for t in sorted(
        float((s.source if isinstance(s, Series) else s)["utc0"]) for s in series
    ):
        if not out or t - out[-1] > SAME_UTC0_S:
            out.append(t)
    return out


def half_rows(files):
    """What came of each half: {(node, half, start_utc, utc0): HALF rows by time}. n_received of
    n_expected records came; a window with no row had no frame at all. The counters are the
    node's own since start_utc: the differences between two rows say what became of the frames
    in between. A window split by a restart is one row again."""
    found = {}
    for f in read(files):
        for src, rows in f.halves:
            s = f.sources[src]
            key = (
                s["node"].decode(),
                int(s["half"]),
                float(s["start_utc"]),
                float(s["utc0"]),
            )
            found.setdefault(key, []).append(rows)
    out = {}
    for key, parts in sorted(found.items()):
        rows = np.concatenate(parts)
        rows = rows[np.lexsort((rows["frame_last"], rows["flags"], rows["start"]))]
        same = (np.diff(rows["start"]) == 0) & (np.diff(rows["flags"].astype(int)) == 0)
        for i in np.flatnonzero(same):
            rows[i + 1]["n_received"] += rows[i]["n_received"]
            rows[i + 1]["frame_first"] = rows[i]["frame_first"]
        out[key] = rows[np.append(~same, True)]
    return out


def _utc(t, fmt="%Y-%m-%dT%H:%M:%SZ"):
    try:
        return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime(fmt)
    except (ValueError, OverflowError, OSError):
        return "%r" % t


def flag_text(flags):
    return ", ".join(t for b, t in FLAG_NAMES if flags & b) or "complex"


def summary(path):
    """What a file holds, as plain values: the file's state, its element models, per half the
    records that came of those expected, and per chain the rows by kind (flag_text)."""
    f = RecFile(path)
    h = f.head
    halves = []
    for (node, half, start, utc0), r in half_rows([f]).items():
        halves.append(
            {
                "node": node,
                "half": half,
                "from": utc0 + r["start"][0] / float(f.sources[0]["sample_rate"]),
                "received": int(r["n_received"].sum()),
                "expected": int(r["n_expected"].sum()),
                "windows": len(r),
                "doubtful": int((r["flags"] & 1).sum()),
                "counters": {c[2:]: int(r[c][-1] - r[c][0]) for c in COUNTERS},
            }
        )
    kinds = {}
    for src, parts, rows in f.blocks:
        k = f.sources[src]["chain"].decode()
        for fl in np.unique(rows["flags"]):
            r = rows[rows["flags"] == fl]
            c = kinds.setdefault((k, int(fl)), [0, set(), 0, 0])
            c[0] += len(r)
            c[1] |= set(zip(r["prn"].tolist(), r["catnum"].tolist()))
            c[2] += int(r["n_wiped"].sum())
            c[3] += int(r["n_unwiped"].sum())
    return {
        "file": path,
        "opened": float(h["t_open"]),
        "code": h["code"].decode(),
        "pos_id": int(h["pos_id"]),
        "problem": f.problem,
        "models": [
            [int(i), str(key), int(np.count_nonzero(g[:64]))]
            for i, (key, g) in sorted(f.refs.items())
        ],
        "start_times": [float(t) for t in utc0_of(f.sources)],
        "halves": halves,
        "kinds": [
            {
                "chain": chain,
                "flags": fl,
                "kind": flag_text(fl),
                "rows": n,
                "satellites": len(sats),
                "wiped": wiped,
                "unwiped": not_wiped,
            }
            for (chain, fl), (n, sats, wiped, not_wiped) in sorted(kinds.items())
        ],
    }


def show(path):
    s = summary(path)
    print(
        "%s: opened %s, code %s, positions %08x"
        % (path, _utc(s["opened"]), s["code"], s["pos_id"])
    )
    print("  %s" % (s["problem"] or "whole"))
    for i, key, n_x in s["models"]:
        print("  model %08x: %s, %d X inputs" % (i, key, n_x))
    if len(s["start_times"]) > 1:
        print(
            "  %d DIFFERENT START TIMES: %s"
            % (len(s["start_times"]), ", ".join("%.6f" % t for t in s["start_times"]))
        )
    for h in s["halves"]:
        print(
            "  %s/%d from %s: %d of %d records in %d windows%s; %s"
            % (
                h["node"],
                h["half"],
                _utc(h["from"]),
                h["received"],
                h["expected"],
                h["windows"],
                ", TIME DOUBTFUL in %d" % h["doubtful"] if h["doubtful"] else "",
                ", ".join("%s %d" % (c, n) for c, n in h["counters"].items() if n),
            )
        )
    for k in s["kinds"]:
        print(
            "  %-9s %-28s %7d rows, %3d satellites, %d records with symbols removed, %d without"
            % (
                k["chain"],
                k["kind"],
                k["rows"],
                k["satellites"],
                k["wiped"],
                k["unwiped"],
            )
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--show", metavar="FILE", nargs="+", required=True)
    for p in ap.parse_args().show:
        show(p)


if __name__ == "__main__":
    main()
