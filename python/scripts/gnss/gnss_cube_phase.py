#!/usr/bin/env python3
"""gnss_cube_phase.py (12-22, dtv): the phase stage of the cube fold (builds/pipeline_plan/PLAN.md).

The fold (gnss_cube_compact.py cmd_compact) sees every (sender, 1-s window) frame once, with each
live satellite's per-element sums coh[bin, element] in memory. PhaseStage.add(), called beside
L0File.add(), steers each satellite's window to its direction, puts every element on the phase of the
steered X-pol array sum of its own channel, and adds the result into the 12-window blocks rung 12
uses (blk = window idx // 12). PhaseStage.flush(), called where the L0 files flush, appends the
blocks to <out>/phase12/<pointing>/<sender>/<day>.h5 and forgets them (close() ends a pass), so the stage holds one
flush interval of block sums (about 1/12 of what the L0 writer holds) and no second read of the
1-s rows is ever needed for per-element phase.

Rows of a file (one per (F-engine epoch, block, satellite) and flush):
  blk, prn, fe_utc0   the key: block id, satellite, and the F-engine epoch the window idx counts from
  utc0_ms             UTC ms of the first window added to this row
  nwin, nodir         windows added / not added (no direction, or the satellite below el_min)
  orbit_src           the geometry's mark (1 broadcast, 2 marked unhealthy, 3 predicted)
  provisional         1: steered with a table made before the day's final broadcast file was archived
  ref_id              which ref/<ref_id>/ (element phasors, positions) formed the array sum
  wmask               bit k set: window idx = 12 blk + k is in the sums; its start is exactly
                      fe_utc0 + (12 blk + k) * win_samples / sample_rate, which is how a row joins
                      to 1-s products (blocks are often not whole: the archiver drops windows)
  csum [bin, element] SUM over windows of the steered element against the X-pol array sum of its bin
  aband [bin, pol]    SUM of the array sum of each bin against the X-pol sum over this sender's bins
  wsum [bin]          SUM of |X-pol array sum|
  asum [bin, 12]      the steered X-pol array sum itself, one value per window: column k is
                      window idx = 12 blk + k (zero where the wmask bit is clear)
  phi0 [12]           the sender's NCO phase at each window's first record (rad, as shipped;
                      zero where the wmask bit is clear)
  esum [bin]          SUM of the replica energy of the bin (the frame's `energy`)
  nx [12]             X-pol inputs with a nonzero coherent sum in each window (on the live
                      array all 64: a dark input ships noise, not zeros)
  nre [12]            fresh acquisitions inside each window (the frame's n_reanchor)
A block that straddles a flush or a day is written as two rows with the same key. Every column
but utc0_ms, orbit_src, provisional and wmask is a plain sum, so a reader adds rows with equal
(fe_utc0, blk, prn, ref_id) and ORs their wmask.

csum is blind to the phase all inputs share; asum keeps it. A window's coherent sums are in the
frame of the sender's carrier NCO (kotekan gnssRecordChain: every record is rotated by
exp(-i phi), and phi restarts at a fresh acquisition and steps at a re-pin), so windows do not
add: each has its own column. asum[:, k] * exp(+i phi0[k]) is the array sum in the replica's
own reference at the window's first record (gnssRecord.hpp REC_PHI0), which is common to all
senders; that instant is exactly fe_utc0 + (12 blk + k) * win_samples / sample_rate, because a
window that starts off the grid is not added. Setting it against another receiver's carrier
also needs the tracker's commanded carrier, which is in the tracking rows, not here. The sum's
phase centre is the origin of ref/<ref_id>/positions_enu_m. A bin's values are in units of
1/energy of its replica (A = G / E_c in the frame), so bins are combined with esum.
phi0 is the phase at a window's FIRST record: where nre is not zero the NCO restarted inside
the window and its asum mixes two references, so leave that window out. (A re-pin is carried
through by the node and is not counted.)
A window has its array sum where nx is not zero. Rows written before these columns existed
have zeros in them: a file begun by version 1 gets the columns at its next append, and its
attribute asum_from_row is the number of rows it held then.

The array sum is formed with one fixed phasor per element (an element model's): without it the
instrument phases add at random and the reference is no better than one element. The phasors and
the positions used are stored under ref/<ref_id>/ and every row names its ref_id, because a row's
phases are against THAT array sum: after the model file changes (it should only after the
instrument's phases did, e.g. an F-engine restart), rows carry a new ref_id and do not add to
rows of the old one. Chains whose system has no orbit here (GuoWang, CHORD's own combs) are skipped: a LEO
moves too far within a 1-s unsteered window, its per-element phase comes from node-steered rows.

A failure inside the stage never reaches the fold: add() and flush() catch, count and report it.
The stage has no manifest of its own: a raw file folded twice (compact --redo) is added twice, so
delete a day's phase12 files together with its L0 before folding it again.
"""
import calendar
import json
import os
import time
import zlib

import numpy as np

C_M_S = 299792458.0
BLOCK_WINDOWS = 12
VERSION = 2  # 2: asum, phi0, esum, nx
SYSTEMS = {"gps": "G", "gal": "E", "bds": "C", "glo": "R", "qzss": "J"}
ROWS = (
    ("blk", np.int64, ()),
    ("prn", np.int16, ()),
    ("fe_utc0", np.float64, ()),
    ("utc0_ms", np.int64, ()),
    ("nwin", np.int16, ()),
    ("nodir", np.int16, ()),
    ("orbit_src", np.int8, ()),
    ("provisional", np.int8, ()),
    ("ref_id", np.int64, ()),
    ("wmask", np.uint16, ()),
    ("csum", np.complex64, ("b", "e")),
    ("aband", np.complex64, ("b", 2)),
    ("wsum", np.float32, ("b",)),
    ("asum", np.complex64, ("b", BLOCK_WINDOWS)),
    ("phi0", np.float64, (BLOCK_WINDOWS,)),
    ("esum", np.float32, ("b",)),
    ("nx", np.int16, (BLOCK_WINDOWS,)),
    ("nre", np.int16, (BLOCK_WINDOWS,)),
)


def chain_signal(chain):
    """'cx19//gnss0_bds_b2b_n2assemble' -> 'bds_b2b' (the fold's chain label -> the signal)."""
    stage = chain.partition("/")[2].strip("/")
    name = stage[: -len("_n2assemble")] if stage.endswith("_n2assemble") else stage
    return name.split("_", 1)[1] if "_" in name else name


def _unit(z):
    return z / np.maximum(np.abs(z), 1e-30)


def archive_geometry(bore=(180.0, 62.70)):
    """The default direction source: gnss_geom_archive.py (the orbit archive only).
    -> f(day, system letter, prn[R], t_unix[R]) -> (unit vectors ENU [R, 3], NaN without an
    orbit; orbit_src [R]; True when the day's table was provisional, i.e. made before the
    day's final broadcast file was archived)."""
    import gnss_geom_archive as ga

    def f(day, sys_, prn, t):
        g = ga.rows_geometry(day, sys_, prn, t, bore, guowang=False)
        el, az = np.radians(g["el_deg"]), np.radians(g["az_deg"])
        u = np.column_stack(
            [np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
        )
        return u, np.asarray(g["orbit_src"], np.int8), bool(g.get("provisional", False))

    return f


class DirectionCache:
    """Each satellite's direction through a day on a GRID_S grid, made by one call of the
    geometry and read by linear interpolation, so a frame costs one table lookup in place of
    a geometry call. gnss_geom_archive is itself linear between minute midpoints, which are grid
    points here, so nothing is lost. A grid point without an orbit is NaN."""

    GRID_S = 10.0
    KEEP_DAYS = 3

    def __init__(self, geometry):
        self.geometry = geometry
        self.days = (
            {}
        )  # day -> {system: [{prn: row}, [tracks], [srcs], table, src table]}
        self.t0 = {}  # day -> unix time of grid point 0
        self.provisional = {}  # day -> a track of the day came from a provisional table
        self.seconds = 0.0  # spent in the geometry

    def _system(self, day, sy):
        d = self.days.get(day)
        if d is None:
            while len(self.days) >= self.KEEP_DAYS:  # the fold walks the days in order
                self.days.pop(next(iter(self.days)))
            d = self.days[day] = {}
            self.t0[day] = calendar.timegm(time.strptime(day, "%Y%m%d")) - 60.0
            self.provisional[day] = False
        s = d.get(sy)
        if s is None:
            s = d[sy] = [{}, [], [], None, None]
        return s

    def _track(self, day, sy, s, prn):
        t_start = time.time()
        tg = self.t0[day] + self.GRID_S * np.arange(int(86520.0 / self.GRID_S) + 2)
        out = self.geometry(day, sy, np.full(len(tg), prn), tg)
        self.seconds += time.time() - t_start
        if len(out) > 2 and out[2]:
            self.provisional[day] = True
        s[0][prn] = len(s[1])
        s[1].append(np.asarray(out[0], float))
        s[2].append(np.asarray(out[1], np.int8))
        s[3] = s[4] = None

    def at(self, day, sy, prns, t):
        """-> (unit vectors [len(prns), 3], orbit_src) at unix time t."""
        s = self._system(day, sy)
        for p in prns:
            if p not in s[0]:
                self._track(day, sy, s, p)
        if s[3] is None:
            s[3], s[4] = np.stack(s[1]), np.stack(s[2])
        rows = [s[0][p] for p in prns]
        x = (t - self.t0[day]) / self.GRID_S
        j = int(x)
        if not 0 <= j < s[3].shape[1] - 1:
            return np.full((len(rows), 3), np.nan), np.zeros(len(rows), np.int8)
        v = s[3][rows, j] * (1.0 - (x - j)) + s[3][rows, j + 1] * (x - j)
        u = v / np.sqrt((v * v).sum(1))[:, None]
        src = np.maximum(s[4][rows, j], s[4][rows, j + 1])
        return u, np.where(np.isfinite(u[:, 0]), src, 0).astype(np.int8)


class PhaseStage:
    """See the module docstring. positions: [n_dish, 3] ENU metres, elements i and i + n_dish
    share dish i. model: {signal band: [n_elem, 2] (re, im)} element phasors. geometry: a
    callable as archive_geometry() returns."""

    def __init__(
        self, h5py, out, positions, model, geometry, el_min_deg=0.0, log=print
    ):
        self.h5py, self.out, self.log = h5py, out, log
        self.dirs = DirectionCache(geometry)
        self.pos = np.asarray(positions, float)
        self.model = {k: np.asarray(v, float) for k, v in model.items()}
        self.sin_min = float(np.sin(np.radians(el_min_deg)))
        self.el_min_deg = float(el_min_deg)
        self.acc = {}  # (pointing, sender, day) -> {(fe_utc0, blk, prn): row lists}
        self.meta = {}  # (pointing, sender, day) -> attributes of a new file
        self.senders = {}  # chain -> (system, band, fhz, phasor) or None (skipped)
        self.stats = dict(
            frames=0, windows=0, nodir=0, rows=0, errors=0, skipped=0, offgrid=0
        )
        self.seconds = 0.0  # spent in add(), the geometry included
        self.flush_seconds = 0.0
        self.files = {}  # (pointing, sender, day) -> open h5py.File

    # -- one sender's constants ------------------------------------------------------------
    def _sender(self, h, a):
        chain = h["chain"]
        if chain in self.senders:
            return self.senders[chain]
        sig = chain_signal(chain)
        sy = SYSTEMS.get(sig.split("_")[0])
        band = sig if sig in self.model else sig.split("_", 1)[-1]
        info = None
        if sy is None or band not in self.model:
            self.log(
                "phase stage: %s skipped (no orbit system or element model)" % chain
            )
        elif h["n_elem"] != 2 * len(self.pos) or len(self.model[band]) != h["n_elem"]:
            self.log("phase stage: %s skipped (%d elements)" % (chain, h["n_elem"]))
        else:
            g = self.model[band]
            lo = np.asarray(a["freq_id_lo"], float)
            hi = np.asarray(a["freq_id_hi"], float)
            # freq id k is at k * 3200/16384 MHz
            fhz = 0.5 * (lo + hi) * 3200.0e6 / 16384.0
            gc = np.conj(_unit(g[:, 0] + 1j * g[:, 1])).astype(np.complex64)
            info = (sy, band, fhz, gc)
        self.senders[chain] = info
        return info

    # -- one (sender, window) frame --------------------------------------------------------
    def add(self, h, a, utc, pointing, sender, day):
        t_start = time.time()
        try:
            self._add(h, a, utc, pointing, sender, day)
        except Exception as e:  # noqa: BLE001  (the fold must not die of this)
            self.stats["errors"] += 1
            if self.stats["errors"] <= 5:
                self.log("phase stage: add failed for %s (%r)" % (h.get("chain"), e))
        self.seconds += time.time() - t_start

    def _add(self, h, a, utc, pointing, sender, day):
        info = self._sender(h, a)
        if info is None:
            self.stats["skipped"] += 1
            return
        sy, band, fhz, gc = info
        live = np.nonzero(a["n_rec"] > 0)[0]
        if not len(live):
            return
        if int(h["wstart0"]) % int(round(h["win_samples"])):
            # the first window after a start can begin off the window grid: its time is not
            # the one its idx says, so it has no place in a block (a handful per sender-day)
            self.stats["offgrid"] += 1
            return
        self.stats["frames"] += 1
        nd = len(self.pos)
        prn = [int(p) for p in np.asarray(a["prn"])[live]]
        tc = utc + 0.5 * h["win_samples"] / h["sample_rate"]
        u, src = self.dirs.at(day, sy, prn, tc)
        ok = np.isfinite(u[:, 0]) & (u[:, 2] >= self.sin_min)
        fk = (pointing, sender, day)
        rows = self.acc.setdefault(fk, {})
        if fk not in self.meta:
            self.meta[fk] = dict(
                chain=h["chain"],
                signal=chain_signal(h["chain"]),
                system=sy,
                band=band,
                n_bin=int(h["n_bin"]),
                n_elem=int(h["n_elem"]),
                freq_hz=fhz,
                ref_phasor=gc,
                ref_id=zlib.crc32(gc.tobytes() + self.pos.tobytes()),
                win_samples=h["win_samples"],
                sample_rate=h["sample_rate"],
            )
        blk = int(h["idx"]) // BLOCK_WINDOWS
        kw = int(h["idx"]) - blk * BLOCK_WINDOWS
        bit = 1 << kw
        fe = float(h.get("utc0") or 0.0)
        c = None
        if ok.any():
            g = live[ok]
            c = a["coh_re"][g].astype(np.float32) + 1j * a["coh_im"][g].astype(
                np.float32
            )
            nx = int(np.count_nonzero(np.any(c[:, :, :nd], axis=(0, 1))))
            p0 = np.asarray(a["phi0"], float)[g]
            en = np.asarray(a["energy"], np.float32)[g]
            nr = np.asarray(a["n_reanchor"])[g]
            # one phasor per (slot, bin, dish): both polarisations of a dish share it
            turns = fhz[None, :, None] * (u[ok] @ self.pos.T / C_M_S)[:, None, :]
            ph = np.exp(2j * np.pi * (turns - np.floor(turns)).astype(np.float32))
            c[:, :, :nd] *= ph
            c[:, :, nd:] *= ph
            rx = (c[:, :, :nd] * gc[:nd]).sum(2)
            ry = (c[:, :, nd:] * gc[nd:]).sum(2)
            ab = np.stack([rx, ry], 2) * np.conj(_unit(rx.sum(1)))[:, None, None]
            c *= np.conj(_unit(rx))[:, :, None]
            wa = np.abs(rx).astype(np.float32)
        j = 0
        prov = int(self.dirs.provisional.get(day, False))
        for i in range(len(live)):
            r = rows.get((fe, blk, prn[i]))
            if r is None:
                r = rows[(fe, blk, prn[i])] = [utc, 0, 0, 0, None, None, None, 0, 0]
                r += [None, np.zeros(BLOCK_WINDOWS), None, np.zeros(BLOCK_WINDOWS, int)]
                r.append(np.zeros(BLOCK_WINDOWS, int))
            r[7] = max(r[7], prov)
            r[0] = min(r[0], utc)
            r[3] = max(r[3], int(src[i]))
            if not ok[i]:
                r[2] += 1
                self.stats["nodir"] += 1
                continue
            if r[4] is None:
                r[4], r[5], r[6] = c[j].copy(), ab[j].astype(np.complex64), wa[j].copy()
                r[9] = np.zeros((rx.shape[1], BLOCK_WINDOWS), np.complex64)
                r[11] = en[j].copy()
            else:
                r[4] += c[j]
                r[5] += ab[j]
                r[6] += wa[j]
                r[11] += en[j]
            r[9][:, kw] += rx[j]
            r[10][kw] += p0[j]
            r[12][kw] += nx
            r[13][kw] += int(nr[j])
            r[1] += 1
            r[8] |= bit
            j += 1
            self.stats["windows"] += 1

    # -- write what has been added and forget it -------------------------------------------
    def flush(self):
        try:
            return self._flush()
        except Exception as e:  # noqa: BLE001
            self.stats["errors"] += 1
            self.log(
                "phase stage: flush failed (%r); %d files' rows dropped"
                % (e, len(self.acc))
            )
            self.acc = {}
            self.close()
            return 0

    def _open(self, fk, m):
        """The (pointing, sender, day) file, kept open between flushes as the L0 files are
        (an open and a close per file and flush is slow on the archive's NFS)."""
        f = self.files.get(fk)
        if f is not None:
            return f
        path = os.path.join(self.out, "phase12", fk[0], fk[1], fk[2] + ".h5")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        f = self.files[fk] = self.h5py.File(path, "a")
        if "format" not in f.attrs:  # a new file
            f.attrs.update(
                format="gnss_cube_phase",
                tool_version=VERSION,
                chain=m["chain"],
                sender=fk[1],
                pointing=fk[0],
                day=fk[2],
                signal=m["signal"],
                system=m["system"],
                band=m["band"],
                block_windows=BLOCK_WINDOWS,
                win_samples=m["win_samples"],
                sample_rate=m["sample_rate"],
                el_min_deg=self.el_min_deg,
                created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                units="csum, aband, wsum, esum: linear sums over a block's windows, "
                "float32 as shipped; asum, phi0, nx, nre: one value per window; rows with equal "
                "(fe_utc0, blk, prn, ref_id) add",
            )
        self._columns(f, m)
        return f

    @staticmethod
    def _columns(f, m):
        """Every column of ROWS present and as long as the longest. A new file gets them empty.
        A file begun by version 1, one whose upgrade or creation was cut short, or one a
        version-1 fold appended to afterwards gets the missing columns and the missing rows
        as zeros, so that a flush always appends to columns of one length."""
        if "freq_hz" not in f:
            f.create_dataset("freq_hz", data=m["freq_hz"])
        f.require_group("ref")
        g = f.require_group("rows")
        n = max([g[name].shape[0] for name, _, _ in ROWS if name in g], default=0)
        dims = {"b": m["n_bin"], "e": m["n_elem"]}
        for name, dt, inner in ROWS:
            if name in g:
                if g[name].shape[0] < n:
                    g[name].resize(n, axis=0)
                continue
            sh = tuple(dims.get(x, x) for x in inner)
            per = max(1, int(np.prod(sh)) * np.dtype(dt).itemsize)
            g.create_dataset(
                name,
                shape=(n,) + sh,
                maxshape=(None,) + sh,
                dtype=dt,
                chunks=(max(1, min(4096, (1 << 20) // per)),) + sh,
            )
        if (
            "asum_from_row" not in f.attrs
        ):  # written last: its absence means "not done yet"
            f.attrs["asum_from_row"] = n
            f.attrs["tool_version"] = VERSION

    def _flush(self):
        t_start = time.time()
        n = 0
        days = set()
        for fk in sorted(self.acc):
            rows = {k: r for k, r in self.acc[fk].items() if r[1] > 0}
            if not rows:
                continue
            m = self.meta[fk]
            keys = sorted(rows)
            f = self._open(fk, m)
            days.add(fk[2])
            if str(m["ref_id"]) not in f["ref"]:
                r = f["ref"].create_group(str(m["ref_id"]))
                r.create_dataset("phasor", data=m["ref_phasor"])
                r.create_dataset("positions_enu_m", data=self.pos)
            cols = dict(
                blk=[k[1] for k in keys],
                prn=[k[2] for k in keys],
                fe_utc0=[k[0] for k in keys],
                utc0_ms=[int(round(rows[k][0] * 1000.0)) for k in keys],
                nwin=[rows[k][1] for k in keys],
                nodir=[rows[k][2] for k in keys],
                orbit_src=[rows[k][3] for k in keys],
                provisional=[rows[k][7] for k in keys],
                wmask=[rows[k][8] for k in keys],
                ref_id=[m["ref_id"]] * len(keys),
                csum=[rows[k][4] for k in keys],
                aband=[rows[k][5] for k in keys],
                wsum=[rows[k][6] for k in keys],
                asum=[rows[k][9] for k in keys],
                phi0=[rows[k][10] for k in keys],
                esum=[rows[k][11] for k in keys],
                nx=[rows[k][12] for k in keys],
                nre=[rows[k][13] for k in keys],
            )
            for name, dt, _ in ROWS:
                ds = f["rows"][name]
                n0 = ds.shape[0]
                ds.resize(n0 + len(keys), axis=0)
                ds[n0:] = np.asarray(cols[name], dtype=dt)
            f.attrs["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            f.flush()
            n += len(keys)
        # as the fold: keep the handles of the days just written, close the others
        for fk in [fk for fk in self.files if fk[2] not in days]:
            self.files.pop(fk).close()
        self.acc = {}
        self.stats["rows"] += n
        self.flush_seconds += time.time() - t_start
        return n

    def close(self):
        """Close every file (after the last flush of a pass)."""
        for fk in list(self.files):
            try:
                self.files.pop(fk).close()
            except Exception as e:  # noqa: BLE001
                self.stats["errors"] += 1
                self.log("phase stage: close failed for %s (%r)" % (fk[1], e))

    def summary(self):
        """One line on how the pass went; a second, "phase stage NO DIRECTIONS: ...", when windows came and not one
        of them had a direction (12-25: the geometry's horizon ended before the frames; nothing was written)."""
        s = self.stats
        none = ""
        if s["windows"] == 0 and s["nodir"] > 0:
            none = "\nphase stage NO DIRECTIONS: 0 of %d windows had a direction, no rows written" % s["nodir"]
        return self._summary_line() + none

    def _summary_line(self):
        s = self.stats
        return (
            "phase stage: %d frames in %.1f s (%.1f s of it geometry) + %.1f s of "
            "flushes, %d windows added, %d without a direction or below %.0f deg, %d rows "
            "written, %d frames of skipped chains, %d off the window grid, %d errors"
            % (
                s["frames"],
                self.seconds,
                self.dirs.seconds,
                self.flush_seconds,
                s["windows"],
                s["nodir"],
                self.el_min_deg,
                s["rows"],
                s["skipped"],
                s["offgrid"],
                s["errors"],
            )
        )


def load_inputs(positions_json, model_json):
    """-> (positions [n_dish, 3], {band: [n_elem, 2]}) from the broker's by-dish position file
    and an element model snapshot (elem_ref's model JSON)."""
    p = json.load(open(positions_json))["positions_by_dish"]
    pos = np.array([p[str(i)] for i in range(len(p))], float)
    return pos, json.load(open(model_json))["bands"]
