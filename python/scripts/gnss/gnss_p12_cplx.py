#!/usr/bin/env python3
"""gnss_p12_cplx.py: complex map sums for the signals that are not in the 10-ms stream (the MEO and QZSS codes), from the
cube fold's phase stage (phase12), one data hour at a time (dtv, 2026-12-23/24; KV: the MEO complex maps).

    gnss_p12_cplx.py --hour 2026-12-23T16 --out PIECE.tmp [--signal bds_b3i ...] [--channels] ROOT
    gnss_p12_cplx.py --add PIECE [PIECE ...] --out DAYFILE

ROOT is <cube>/phase12/<pointing>: one directory per sender (node, GPU half, signal), one file per day
(gnss_cube_phase.py). A row there is one satellite's 12-window block of one sender:
  csum [bin, element]  SUM over the windows of the steered element against the X-pol array sum of its bin
                       (the sum's phase only: element x conj(sum / |sum|)), wsum [bin] = SUM |array sum|.
So csum / wsum is the element's response against the array sum, the same thing the stream's D gives for the LEO
signals (gnss_rec_cplx.py), made from 1-s coherent sums because a MEO moves 0.1 deg in a block. It is blind to the phase
all inputs share; that part is the array against the standalone (the gold maps), and element against standalone is
the product of the two.
A piece holds per signal (group /<signal>/map) ENTRIES = (prn, nside-256 NESTED pixel, ref_id, fe_utc0), sorted:
  cw [entry, element], ww [entry]   SUM over rows, senders and bins of energy x csum and energy x wsum (energy = the
                       bin's replica energy per window). A bin's values are in units of 1 / its replica energy
                       (noise as 1/energy), so bins add with the energy as weight. THE RESPONSE of an entry or of
                       any sum of entries is cw / ww.
  ab [entry, 2]        SUM of energy x aband: the X and the Y array sum against the X sum (the Y sum's phase against X).
  cabs [entry, element]  SUM over rows of |energy-weighted csum|: |cw| / cabs is 1 where an entry's rows add coherently.
  nplain               rows that had no energy stored (written before 12-23 16:36Z): their bins were added plainly, and
                       cw / ww of such rows is in other units than the rest: do not add entries with and without.
  nwin, nrow, tsum, usum, bore_deg, orbit_src, provisional   windows; rows; SUM of the rows' mid times x windows (unix s);
                       SUM of unit vectors x windows (east, north, up); angle of the mean direction from the pointing;
                       the worst orbit mark of the rows; whether any row was steered with a provisional table.
  with --channels also csum [entry, channel, element], wsum, esum [entry, channel] per frequency channel (freq_hz):
                       about 100 times the size; the phase12 files keep the channels anyway.
  /<signal>/ref/<ref_id>   the element phasors and dish positions that formed the array sum.
THE X INPUTS' OWN PART. The array sum is made of the X inputs, and the stage does not take an input's own part out
of it (the stream's D does). So an X input's csum has a term |its own noise|^2 x its model phasor: a satellite with
no signal at all still shows the model on the X inputs, at 1/N of the sum. With a signal the term is the share
noise / (signal + noise) of the ARRAY SUM's power in a 1-s window, under 1 % for any satellite that is tracked
(64 inputs add coherently); the Y inputs have none of it. Judge a doubtful entry by its Y inputs.
THE KEY: entries add over satellites' passes and days as they are, but not across what changes the array sum: the
element model or the positions (ref_id) and the F-engine start (fe_utc0, rounded to a second). The sum's phase centre
is the origin of the positions (as the stream's), NOT the tracker's reference element.
The direction of a row is taken at the middle of its windows from the orbit archive (gnss_cube_phase.
archive_geometry), as the stage itself steered; rows below 5 deg are left out.
THE READ IS PACED: at most P12_RATE_MBPS (25) MB/s on average from the archive, in steps of 512 rows.
READING LIVE FILES: the fold appends to today's files and flushes each one whole; a reader that comes in between sees
columns of unequal length, so only the rows that every column has are used. An hour is READY when every sender that
wrote in the last 2 h has a row after the hour's end; otherwise the program ends with status 75 and writes nothing
(--force to reduce what is there)."""
import argparse
import calendar
import glob
import os
import sys
import time

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py  # noqa: E402
import healpy as hp  # noqa: E402
import numpy as np  # noqa: E402

GNSS_PY = os.path.dirname(os.path.abspath(__file__))

NSIDE, EL_MIN, VERSION = 256, 5.0, 1
KEYS = ("prn", "pix", "ref_id", "fe_utc0")
ZIP = dict(compression="gzip", compression_opts=1, shuffle=True)
COLS = ("blk", "prn", "fe_utc0", "utc0_ms", "nwin", "orbit_src", "provisional", "ref_id", "wmask", "csum", "aband", "wsum", "esum")
NOT_READY = 75
RATE = float(os.environ.get("P12_RATE_MBPS", "25")) * 1e6  # the read from cs00 is held to this (KV: cs00 traffic low; a
_READ = [0.0, None]  # burst of a few hundred MB/s into cx40 trips the stream's guard). bytes read so far, time of the first


def pace(nbytes):
    """Sleeps so that the bytes read so far do not exceed RATE on average."""
    if _READ[1] is None:
        _READ[1] = time.time()
    _READ[0] += nbytes
    wait = _READ[0] / RATE - (time.time() - _READ[1])
    if wait > 0:
        time.sleep(wait)


def pointing_at(t):
    import gnss_rec_cplx as rc

    return rc.pointing_at(t)


def sender_rows(path, t0, t1):
    """The rows of one sender's day file whose first window lies in [t0, t1): (dict of arrays, attrs, refs, the
    latest first-window time in the file [unix s], the file's last write [unix s]). None where the file cannot be read."""
    for attempt in range(3):
        try:
            with h5py.File(path, "r") as f:
                r = f["rows"]
                n = min(r[c].shape[0] for c in COLS)  # a flush in progress: the rows every column has
                u = r["utc0_ms"][:n] / 1000.0
                at = dict(f.attrs)
                refs = {int(k): (f["ref"][k]["phasor"][:], f["ref"][k]["positions_enu_m"][:]) for k in f["ref"]}
                fhz = f["freq_hz"][:]
                m = np.flatnonzero((u >= t0) & (u < t1) & (r["nwin"][:n] > 0))
                d = None
                pace(8 * n)
                if len(m):
                    i0, i1 = int(m[0]), int(m[-1]) + 1  # rows are nearly in time order: one slice, then the mask
                    d = {}
                    for c in COLS:  # column by column, in steps of 512 rows, so that the pace holds within a file
                        parts = []
                        for a0 in range(i0, i1, 512):
                            parts.append(r[c][a0:min(a0 + 512, i1)])
                            pace(parts[-1].nbytes)
                        d[c] = np.concatenate(parts)[m - i0]
                return d, at, refs, fhz, (float(u.max()) if n else -np.inf), os.path.getmtime(path)
        except (OSError, KeyError, ValueError):
            time.sleep(2.0)
    return None


def _rolled_over(path, t1, mtime, quiet_s=600.0):
    """An hour that ends at the end of the file's day never sees "a row after the hour's end" in this file: those rows
    go to the next day's. -> True when t1 is the day's end, the sender's next day file exists and this one has not
    been written for quiet_s (a flush comes every few minutes, so the day's last rows are in)."""
    import calendar
    day = os.path.basename(path)[:-3]
    try:
        end = calendar.timegm(time.strptime(day, "%Y%m%d")) + 86400
    except ValueError:
        return False
    nxt = os.path.join(os.path.dirname(path), time.strftime("%Y%m%d", time.gmtime(end + 43200)) + ".h5")
    return t1 >= end and os.path.exists(nxt) and time.time() - mtime >= quiet_s


def reduce_signal(files, t0, t1, geometry, point, channels):
    """files: the day files of one signal's senders. -> (dict of arrays for the map group or None, refs, notes)"""
    import gnss_rec_cplx as rc

    parts, refs, used, late, band = [], {}, [], [], set()
    meta = None
    for p in files:
        got = sender_rows(p, t0, t1)
        if got is None:
            late.append(os.path.basename(os.path.dirname(p)) + ": unreadable")
            continue
        d, at, rf, fhz, last, mtime = got
        if last < t1 and time.time() - mtime < 7200.0 and not _rolled_over(p, t1, mtime):
            late.append("%s: rows only to %s" % (at.get("sender", p), time.strftime("%H:%M:%S", time.gmtime(max(last, 0)))))
        if d is None:
            continue
        refs.update(rf)
        meta = meta or at
        band.update(float(x) for x in fhz)
        used.append((str(at["sender"]), len(d["prn"])))
        ws, sr = float(at["win_samples"]), float(at["sample_rate"])
        # the middle of the row's windows: window idx = 12 blk + k starts exactly at fe_utc0 + idx * win_samples / sample_rate
        bits = (d["wmask"][:, None].astype(np.int64) >> np.arange(12)[None, :]) & 1
        kmean = (bits * np.arange(12)[None, :]).sum(1) / np.maximum(bits.sum(1), 1)
        tm = d["fe_utc0"] + (12.0 * d["blk"] + kmean + 0.5) * ws / sr
        # a bin's weight: its replica energy per window (esum is the sum over the row's windows, as csum is, so esum
        # itself would weigh a row by the square of its windows)
        en = d["esum"].astype(np.float64) / np.maximum(d["nwin"], 1)[:, None]
        plain = ~(en > 0).any(1)  # rows written before the stage kept the energy (12-23 16:36Z): the bins added plainly
        en[plain] = 1.0
        parts.append(dict(prn=d["prn"].astype(np.int64), ref_id=d["ref_id"].astype(np.int64), fe=np.round(d["fe_utc0"]).astype(np.int64), tm=tm,
                          nwin=d["nwin"].astype(np.int64), src=d["orbit_src"].astype(np.int64), prov=d["provisional"].astype(np.int64), plain=plain.astype(np.int64),
                          cw=(d["csum"] * en[:, :, None]).sum(1), ww=(d["wsum"] * en).sum(1), ab=(d["aband"] * en[:, :, None]).sum(1),
                          csum=d["csum"] if channels else None, wsum=d["wsum"] if channels else None, esum=d["esum"] if channels else None, fhz=fhz))
    if not parts:
        return None, refs, used, late, meta
    band = sorted(band)
    cat = lambda x: np.concatenate([p[x] for p in parts])  # noqa: E731
    prn, tm = cat("prn"), cat("tm")
    day = time.strftime("%Y%m%d", time.gmtime(t0))
    u, src, prov = geometry(day, str(meta["system"]), prn, tm)
    el = np.degrees(np.arcsin(np.clip(u[:, 2], -1, 1)))
    az = np.degrees(np.arctan2(u[:, 0], u[:, 1])) % 360
    keep = np.flatnonzero(np.isfinite(el) & (el > EL_MIN))
    if not len(keep):
        return None, refs, used, late, meta
    pix = hp.ang2pix(NSIDE, np.radians(90 - el[keep]), np.radians(az[keep]), nest=True).astype(np.int64)
    key = np.stack([prn[keep], pix, cat("ref_id")[keep], cat("fe")[keep]], 1)
    U, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    nw = cat("nwin")[keep].astype(float)
    cw = cat("cw")[keep]
    out = dict(cw=np.zeros((len(U), cw.shape[1]), complex), cabs=np.zeros((len(U), cw.shape[1])), ww=np.zeros(len(U)), ab=np.zeros((len(U), 2), complex),
               nwin=np.zeros(len(U), np.int64), nrow=np.zeros(len(U), np.int64), nplain=np.zeros(len(U), np.int64), tsum=np.zeros(len(U)), usum=np.zeros((len(U), 3)),
               orbit_src=np.zeros(len(U), np.int64), provisional=np.zeros(len(U), np.int64))
    np.add.at(out["cw"], inv, cw)
    np.add.at(out["cabs"], inv, np.abs(cw))
    np.add.at(out["ww"], inv, cat("ww")[keep])
    np.add.at(out["ab"], inv, cat("ab")[keep])
    np.add.at(out["nwin"], inv, cat("nwin")[keep])
    np.add.at(out["nrow"], inv, 1)
    np.add.at(out["nplain"], inv, cat("plain")[keep])
    np.add.at(out["tsum"], inv, tm[keep] * nw)
    np.add.at(out["usum"], inv, u[keep] * nw[:, None])
    np.maximum.at(out["orbit_src"], inv, cat("src")[keep])
    np.maximum.at(out["provisional"], inv, np.maximum(cat("prov")[keep], int(bool(prov))))
    for jx, x in enumerate(KEYS):
        out[x] = U[:, jx]
    out["bore_deg"] = rc.bore(out["usum"], point)
    if channels:
        nb, ne = len(band), cw.shape[1]
        out["csum"], out["wsum"], out["esum"] = np.zeros((len(U), nb, ne), np.complex64), np.zeros((len(U), nb)), np.zeros((len(U), nb))
        at_ = 0
        for p in parts:
            m = len(p["prn"])
            k = keep[(keep >= at_) & (keep < at_ + m)] - at_
            if len(k):
                ci = [band.index(float(x)) for x in p["fhz"]]
                tgt = inv[np.searchsorted(keep, k + at_)]
                for b_, c_ in enumerate(ci):
                    np.add.at(out["csum"][:, c_, :], tgt, p["csum"][k][:, b_, :])
                    np.add.at(out["wsum"][:, c_], tgt, p["wsum"][k][:, b_])
                    np.add.at(out["esum"][:, c_], tgt, p["esum"][k][:, b_])
            at_ += m
        out["freq_hz"] = np.array(band)
    return out, refs, used, late, meta


def write_map(g, out, refs):
    mg = g.create_group("map")
    mg.attrs.update(nside=NSIDE, ordering="NESTED")
    for x, v in out.items():
        if x in ("cw", "ab"):
            v = v.astype(np.complex64)
        elif x in ("cabs", "bore_deg"):
            v = v.astype(np.float32)
        if v.ndim >= 2 and len(v):
            mg.create_dataset(x, data=v, chunks=(min(len(v), 1024),) + v.shape[1:], **ZIP)
        else:
            mg[x] = v
    rg = g.create_group("ref")
    for rid, (ph, pos) in refs.items():
        r = rg.create_group(str(int(rid)))
        r["phasor"], r["positions_enu_m"] = ph, pos


def signals_of(root):
    """{signal: [sender directory, ...]} from the names <node>_gnss<half>_<signal>_n2assemble."""
    import gnss_cube_phase as gp

    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if os.path.isdir(d):
            out.setdefault(gp.chain_signal("x//" + os.path.basename(d).split("_", 1)[1]), []).append(d)
    return out


def piece(root, t0, t1, out, signal=None, label="", geometry=None, channels=False, force=False):
    """The piece of the rows whose first window lies in [t0, t1) (unix s). -> 0, or NOT_READY with nothing written."""
    import gnss_cube_phase as gp

    T = time.time()
    geometry = geometry or gp.archive_geometry()
    point = pointing_at(t0)
    day = time.strftime("%Y%m%d", time.gmtime(t0))
    sig = signals_of(root)
    todo = [s for s in sorted(sig) if not signal or s in signal]
    res, notready = {}, []
    for s in todo:
        files = [p for p in (os.path.join(d, day + ".h5") for d in sig[s]) if os.path.exists(p)]
        if not files:
            continue
        m, refs, used, late, meta = reduce_signal(files, t0, t1, geometry, point, channels)
        if late:
            notready += late
        res[s] = (m, refs, used, meta)
        print("%s %s: %d senders, %d rows, %d entries, %.0f s%s" % (label, s, len(used), sum(n for _, n in used), 0 if m is None else len(m["prn"]),
                                                                    time.time() - T, "; NOT READY: " + "; ".join(late[:3]) if late else ""), flush=True)
    if notready and not force:
        return NOT_READY
    import gnss_rec_cplx as rc

    with h5py.File(out, "w") as h:
        h.attrs.update(product="p12_cplx", version=VERSION, hour=label, t0=t0, t1=t1, root=root, nside=NSIDE, el_min=EL_MIN, channels=int(channels),
                       pointing=os.path.basename(os.path.normpath(root)), not_ready=notready or ["none"], note=__doc__, **rc.point_attrs(point))
        for s, (m, refs, used, meta) in res.items():
            g = h.create_group(s)
            g.attrs.update(senders=[u_ for u_, _ in used], rows=sum(n for _, n in used), system=str(meta["system"]) if meta else "", band=str(meta["band"]) if meta else "")
            if m is not None:
                write_map(g, m, refs)
    return 0


def add(a):
    """The pieces' entries added by key. Pieces of another version, pixel size, pointing or with / without channels are refused."""
    import gnss_rec_cplx as rc

    P = [h5py.File(p, "r") for p in a.files]
    same = lambda p: (int(p.attrs["version"]), int(p.attrs["nside"]), int(p.attrs["channels"]), str(p.attrs["pointing"]),  # noqa: E731
                      "%.4f %.4f" % (float(p.attrs["pointing_az"]), float(p.attrs["pointing_el"])))
    odd = [f for f, p in zip(a.files, P) if same(p) != same(P[0])]
    if odd:
        sys.exit("p12_cplx --add: %s differ(s) from %s in version, nside, channels or pointing; nothing written" % (", ".join(odd), a.files[0]))
    point = None if np.isnan(float(P[0].attrs["pointing_az"])) else (float(P[0].attrs["pointing_az"]), float(P[0].attrs["pointing_el"]))
    with h5py.File(a.out, "w") as o:
        o.attrs.update({k: v for k, v in P[0].attrs.items() if k not in ("hour", "t0", "t1", "not_ready")})
        o.attrs.update(pieces=[str(p.attrs["hour"]) for p in P], t0=min(float(p.attrs["t0"]) for p in P), t1=max(float(p.attrs["t1"]) for p in P),
                       not_ready=sorted({str(x) for p in P for x in p.attrs["not_ready"]}))
        for sig in sorted({s for p in P for s in p}):
            G = [p[sig] for p in P if sig in p]
            g = o.create_group(sig)
            g.attrs.update(senders=sorted({str(x) for q in G for x in q.attrs["senders"]}), rows=sum(int(q.attrs["rows"]) for q in G),
                           system=str(G[0].attrs["system"]), band=str(G[0].attrs["band"]))
            Q = [q["map"] for q in G if "map" in q]
            if not Q:
                continue
            K = [np.stack([q[x][:] for x in KEYS], 1).astype(np.int64) for q in Q]
            U, inv = np.unique(np.concatenate(K), axis=0, return_inverse=True)
            inv = inv.ravel()
            out = {x: U[:, jx] for jx, x in enumerate(KEYS)}
            band = sorted({float(f) for q in Q if "freq_hz" in q for f in q["freq_hz"][:]})
            at = 0
            for q, k in zip(Q, K):
                i = inv[at: at + len(k)]
                at += len(k)
                for x in ("cw", "cabs", "ww", "ab", "nwin", "nrow", "nplain", "tsum", "usum"):
                    v = q[x][:]
                    if x not in out:
                        out[x] = np.zeros((len(U),) + v.shape[1:], np.complex128 if np.iscomplexobj(v) else (np.int64 if v.dtype.kind in "iu" else np.float64))
                    np.add.at(out[x], i, v)
                for x in ("orbit_src", "provisional"):
                    out.setdefault(x, np.zeros(len(U), np.int64))
                    np.maximum.at(out[x], i, q[x][:])
                if band:
                    ci = [band.index(float(f)) for f in q["freq_hz"][:]]
                    for x in ("csum", "wsum", "esum"):
                        v = q[x][:]
                        if x not in out:
                            out[x] = np.zeros((len(U), len(band)) + v.shape[2:], v.dtype)
                        for b_, c_ in enumerate(ci):
                            np.add.at(out[x][:, c_], i, v[:, b_])
            out["bore_deg"] = rc.bore(out["usum"], point)
            if band:
                out["freq_hz"] = np.array(band)
            refs = {}
            for q in G:
                if "ref" in q:
                    for rid in q["ref"]:
                        refs[int(rid)] = (q["ref"][rid]["phasor"][:], q["ref"][rid]["positions_enu_m"][:])
            write_map(g, out, refs)
            print("%s: %d entries from %d pieces" % (sig, len(U), len(Q)), flush=True)
    for p in P:
        p.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hour")
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", action="append")
    ap.add_argument("--channels", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.add:
        add(a)
    elif a.hour:
        t0 = calendar.timegm(time.strptime(a.hour, "%Y-%m-%dT%H"))
        st = piece(a.files[0], t0, t0 + 3600, a.out, a.signal, a.hour, channels=a.channels, force=a.force)
        if st:
            print("%s: not ready, nothing written" % a.hour, flush=True)
        sys.exit(st)
    else:
        ap.error("--hour or --add")


if __name__ == "__main__":
    main()
