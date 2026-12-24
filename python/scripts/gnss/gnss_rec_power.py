#!/usr/bin/env python3
"""gnss_rec_power.py: power products from the 10-ms stream's 1-s sums (.grd), one data hour at a time.

    gnss_rec_power.py --hour 2026-12-23T16 [--signal SIGNAL] --out PIECE.tmp FILE_H [FILE_H+1 ...]
    gnss_rec_power.py --add --out DAYFILE PIECE [PIECE ...]

A piece holds, per signal (group /<signal>):
  pedestal/   (a channel is a freq_id on one node and half: freq_id, node, half name it, here and in map/)
              the noise per 5-min bin, channel and input: probe (median of P over the rows of the dark probes: codes no
              satellite sends, catnum 0, no direction, and rows of a satellite more than 5 deg below the horizon), all (median over every row of the half in the bin), used (probe
              where the bin has PROBE_MIN probe rows, else all), n_all, n_probe (rows), freq_id, node, half.
              The probes are the reference because the all-row median holds signal: in gw_1202's strong channels most
              slots carry a satellite well above the noise (12-23 10Z: probe / all median 0.95, 0.40 at the 5th percentile).
  map/        entries (catnum, prn, nside-256 NESTED pixel, kind; catnum is 0 for the systems whose satellites have
              a code each): wsum, xsum [entry, channel, input], esum [entry, channel], with
              P = (power / n) (energy / n), s = (P - N) / N with N = pedestal/used of the row's bin, w = n (records) where s
              exists: xsum = SUM w s, wsum = SUM w, esum = SUM n (energy / n).
              WHY P: the node scales its correlations so that a signal has the same amplitude in every channel; the noise in
              power / n then goes as 1 / (energy / n), from channel to channel AND from row to row (measured 12-23: slope
              -0.94 to -1.15 row to row). Times energy / n it is the same for every row of a channel, which a median over
              rows needs. s is then the signal over the noise of that row and channel, and it grows with the row's energy:
              s summed over channels is the C/N0-like total; xsum / esum is the signal in the node's units (for beams).
              kind 1: the row has flag 8, data symbols shorter than a record that were not removed, so its power
              reads low; kind 0: every other row (absolute). A signal that needs no symbols removed (cs_1176) is
              kind 0 although its records count as n_unwiped.
              Per entry also nrow, nrec (records), tsum (SUM of row mid times, unix s; mean = tsum / nrow), usum (SUM of
              the rows' east-north-up unit vectors), prn. No orbit is used: range, the rule about another satellite
              near the pointing and anything else from orbits is applied by the daily step from tsum and catnum.
  series/     one row per (catnum, prn, kind, window): ssum [row, input] = s summed plainly over the channels of all halves
              that had the window, nchan [row, input] = how many channels that is; nrec_sum = records summed over those halves; t (window start, unix s), nrec (largest count of a channel),
              nhalf, el, az (deg, from u).
Rows left out: flag 1 (time doubtful); for map and series also rows without a direction or below EL_MIN, and cells
whose pedestal is below FLOOR_MIN of the input's hour median (a dropout).
Pieces are plain sums: --add adds entries of equal key, concatenates series and pedestals. It refuses pieces that
differ in nside, version or pointing; the pointing is the one the site declares for the piece's time
(gnss_transit_arcs.boresight_at) and is in the attributes. The 5-min bins lie on a fixed grid of unix time."""
import argparse, calendar, os, sys, time
import numpy as np, h5py, healpy as hp

import gnss_rec_read as rr

NSIDE, EL_MIN, FLOOR_MIN, BIN_S, VERSION, PROBE_MIN = 256, 5.0, 0.2, 300.0, 5, 30
PROBE_EL = (
    -5.0
)  # deg: a satellite this far below the horizon is dark, its rows count as probe rows
ADDS = (
    4,
    5,
)  # piece versions --add takes; a day is of one version (4 has the same map layout)
Z = dict(compression="gzip", compression_opts=1, shuffle=True)


def half_rows(files, chain, t0, t1):
    """{(node, half, freq_ids): dict of arrays} for one chain, rows with t0 <= start < t1 and without flag 1; the
    pieces of a window split by a restart are added."""
    got = {}
    for f in files:
        for src, parts, rows in f.blocks:
            s = f.sources[src]
            if s["chain"] != chain:
                continue
            n = int(s["n_chan"])
            sr = float(s["sample_rate"])
            t = float(s["utc0"]) + rows["start"] / sr
            m = np.flatnonzero(
                (t >= t0) & (t < t1) & (rows["flags"] & rr.DOUBTFUL == 0)
            )
            if not len(m):
                continue
            k = (
                s["node"].decode(),
                int(s["half"]),
                tuple(int(x) for x in s["freq_id"][:n]),
            )
            win = rr.WINDOW * int(s["n_win"]) * rr.record_samples(s) / sr
            d = dict(
                t=t[m],
                win=np.full(len(m), win),
                power=np.asarray(rows["power"][m], np.float64),
                energy=np.asarray(rows["energy"][m]),
                n=np.asarray(rows["n"][m]),
                **{
                    q: np.asarray(rows[q][m])
                    for q in ("prn", "catnum", "flags", "n_unwiped", "u", "start")
                },
            )
            got.setdefault(k, []).append(d)
    out = {}
    for k, ds in got.items():
        d = {q: np.concatenate([x[q] for x in ds]) for q in ds[0]}
        kind = (d["flags"] & rr.NO_SIGNS != 0).astype(np.int64)
        key = np.stack(
            [
                np.round(d["t"] * 8).astype(np.int64),
                d["prn"].astype(np.int64),
                d["catnum"].astype(np.int64),
                kind,
            ],
            1,
        )
        u, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        st = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        e = {q: d[q][o][st] for q in ("t", "win", "prn", "catnum", "flags", "u")}
        for q in ("power", "energy", "n"):
            e[q] = np.add.reduceat(d[q][o], st, axis=0)
        e["kind"] = kind[o][st]
        e["split"] = len(d["t"]) - len(st)
        out[k] = e
    return out


def reduce_signal(files, chain, t0, t1, g):
    return reduce_halves(half_rows(files, chain, t0, t1), t0, t1, g)


def nanmedian0(a):
    """np.nanmedian(a, 0) of a [row, channel, 128] array, value for value. P's NaNs are whole
    (row, channel) cells, so the rows that count are the same for a channel's 128 bins: one
    np.median per channel instead of one call per bin. A channel where that does not hold
    goes the slow way."""
    out = np.full(a.shape[1:], np.nan, a.dtype)
    bad = np.isnan(a)
    some, every = bad.any(2), bad.all(2)
    for c in range(a.shape[1]):
        if not np.array_equal(some[:, c], every[:, c]):
            out[c] = np.nanmedian(a[:, c], 0)
        elif not every[:, c].all():
            out[c] = np.median(np.ascontiguousarray(a[~some[:, c], c].T), 1)
    return out


def reduce_halves(halves, t0, t1, g):
    """The sums of one signal into group g, from any source. halves: {(node, half, freq_ids): dict} with one row
    per (window, satellite): t (window start, unix s), win (s), power [row, channel, 128], energy and n [row, channel],
    prn, catnum, flags (rr's), u [row, 3], kind. Returns the number of rows."""
    if not halves:
        return 0
    band = sorted({(f, k[0], k[1]) for k in halves for f in k[2]})
    ci = {f: i for i, f in enumerate(band)}
    b0 = int(np.floor(t0 / BIN_S))
    nb = max(1, int(np.ceil(t1 / BIN_S)) - b0)  # a channel = (freq_id, node, half)
    ped = {
        q: np.full((nb, len(band), 128), np.nan, np.float32)
        for q in ("all", "probe", "used")
    }
    cnt = {q: np.zeros((nb, len(band)), np.int32) for q in ("n_all", "n_probe")}
    node = np.zeros(len(band), "S8")
    half = np.zeros(len(band), np.int8)
    M, S, nrows, split = [], [], 0, 0
    for (nd, hf, fids), e in sorted(halves.items()):
        c = [ci[f, nd, hf] for f in fids]
        node[c] = nd.encode()
        half[c] = hf
        nrows += len(e["t"])
        split += e["split"]
        with np.errstate(all="ignore"):
            nn = np.maximum(e["n"], 1).astype(np.float64)
            ee = e["energy"] / nn  # replica energy per record
            P = np.where(
                ((e["energy"] > 0) & (e["n"] > 0))[:, :, None],
                e["power"] * (ee / nn)[:, :, None],
                np.nan,
            ).astype(np.float32)
        tb = np.clip(np.floor(e["t"] / BIN_S).astype(int) - b0, 0, nb - 1)
        el = np.degrees(np.arcsin(np.clip(e["u"][:, 2], -1, 1)))
        nodir = e["flags"] & rr.NO_DIRECTION != 0
        probe = ((e["catnum"] == 0) & nodir) | (~nodir & (el < PROBE_EL))
        N = np.full_like(P, np.nan)
        for b in np.unique(tb):
            m = tb == b
            with np.errstate(all="ignore"):
                fa = nanmedian0(P[m])
                ped["all"][b, c] = fa
                cnt["n_all"][b, c] = m.sum()
                if (m & probe).sum() >= PROBE_MIN:
                    fa = nanmedian0(P[m & probe])
                    ped["probe"][b, c] = fa
                    cnt["n_probe"][b, c] = (m & probe).sum()
            ped["used"][b, c] = fa
            N[m] = fa[None]
        with np.errstate(all="ignore"):
            med = np.nanmedian(ped["used"][:, c], 0)
            s = (P - N) / N
            s[~(N > FLOOR_MIN * med[None])] = np.nan
        del P, N
        az = np.degrees(np.arctan2(e["u"][:, 0], e["u"][:, 1])) % 360
        keep = np.flatnonzero(~nodir & (el > EL_MIN))
        if not len(keep):
            continue
        s = s[keep]
        fin = np.isfinite(s)
        w = np.where(fin, e["n"][keep][:, :, None], 0).astype(np.float32)
        s = np.nan_to_num(s)
        x = s * w
        en = (ee * e["n"])[keep]
        el, az = el[keep], az[keep]
        tm = e["t"][keep] + 0.5 * e["win"][keep]
        nrec = e["n"][keep].max(1)
        pix = hp.ang2pix(NSIDE, np.radians(90 - el), np.radians(az), nest=True)
        key = np.stack(
            [
                e["catnum"][keep].astype(np.int64),
                e["prn"][keep].astype(np.int64),
                pix.astype(np.int64),
                e["kind"][keep],
            ],
            1,
        )
        u, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        st = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        red = lambda a: np.add.reduceat(a[o], st, axis=0)  # noqa: E731
        M.append(
            dict(
                key=u,
                c=c,
                w=red(w),
                x=red(x),
                en=red(en),
                nrow=red(np.ones(len(keep), np.int32)),
                nrec=red(nrec.astype(np.int64)),
                tsum=red(tm),
                usum=red(e["u"][keep]),
            )
        )
        S.append(
            dict(
                key=np.stack(
                    [
                        np.round(e["t"][keep] * 8).astype(np.int64),
                        e["catnum"][keep].astype(np.int64),
                        e["prn"][keep].astype(np.int64),
                        e["kind"][keep],
                    ],
                    1,
                ),
                ssum=s.sum(1),
                nchan=fin.sum(1).astype(np.float32),
                nrec=nrec,
                el=el,
                az=az,
            )
        )
        del w, x, s, fin
    p = g.create_group("pedestal")
    for q in ped:
        p.create_dataset(q, data=ped[q], **Z)
    for q in cnt:
        p.create_dataset(q, data=cnt[q], **Z)
    p["freq_id"] = np.array([b[0] for b in band], np.int32)
    p["node"] = node
    p["half"] = half
    p["t0"] = BIN_S * (b0 + np.arange(nb))
    g.attrs.update(rows=nrows, split_windows_joined=split, halves=len(halves))
    if not M:
        return nrows
    # entries of all halves
    U = np.unique(np.concatenate([m["key"] for m in M]), axis=0)
    look = {tuple(k): i for i, k in enumerate(U.tolist())}
    ws = np.zeros((len(U), len(band), 128), np.float32)
    xs = np.zeros_like(ws)
    sc = {
        q: np.zeros(len(U), dt)
        for q, dt in (
            ("nrow", np.int32),
            ("nrec", np.int64),
            ("tsum", np.float64),
        )
    }
    us = np.zeros((len(U), 3))
    nh = np.zeros(len(U), np.int32)
    es = np.zeros((len(U), len(band)))
    for m in M:
        i = np.array([look[tuple(k)] for k in m["key"].tolist()])
        ws[np.ix_(i, m["c"])] += m["w"]
        xs[np.ix_(i, m["c"])] += m["x"]
        for q in ("nrow", "nrec", "tsum"):
            sc[q][i] += m[q]
        us[i] += m["usum"]
        nh[i] += 1
        es[np.ix_(i, m["c"])] += m["en"]
    mg = g.create_group("map")
    n = min(256, len(U))
    mg["catnum"] = U[:, 0].astype(np.int32)
    mg["prn"] = U[:, 1].astype(np.int32)
    mg["pix"] = U[:, 2].astype(np.int32)
    mg["kind"] = U[:, 3].astype(np.int8)
    mg["usum"] = us
    mg["nhalf_rows"] = nh
    mg.create_dataset("esum", data=es, **Z)
    for q in sc:
        mg[q] = sc[q]
    mg.create_dataset("wsum", data=ws, chunks=(n, len(band), 128), **Z)
    mg.create_dataset("xsum", data=xs, chunks=(n, len(band), 128), **Z)
    mg["freq_id"] = np.array([b[0] for b in band], np.int32)
    mg["node"] = node
    mg["half"] = half
    mg.attrs.update(nside=NSIDE, ordering="NESTED")
    del ws, xs
    K = np.concatenate([s["key"] for s in S])
    U, inv = np.unique(K, axis=0, return_inverse=True)
    inv = inv.ravel()
    sg = g.create_group("series")
    a = {q: np.zeros((len(U), 128), np.float32) for q in ("ssum", "nchan")}
    for q in a:
        np.add.at(a[q], inv, np.concatenate([s[q] for s in S]))
        sg.create_dataset(q, data=a[q], **Z)
    nr = np.zeros(len(U), np.int32)
    np.maximum.at(nr, inv, np.concatenate([s["nrec"] for s in S]).astype(np.int32))
    nh = np.bincount(inv, minlength=len(U))
    el = np.zeros(len(U), np.float32)
    az = np.zeros(len(U), np.float32)
    el[inv] = np.concatenate([s["el"] for s in S])
    az[inv] = np.concatenate([s["az"] for s in S])
    sg["t"] = U[:, 0] / 8.0
    sg["catnum"] = U[:, 1].astype(np.int32)
    sg["prn"] = U[:, 2].astype(np.int32)
    sg["kind"] = U[:, 3].astype(np.int8)
    nrs = np.zeros(len(U), np.int64)
    np.add.at(nrs, inv, np.concatenate([s_["nrec"] for s_ in S]).astype(np.int64))
    sg["nrec_sum"] = nrs
    sg["nrec"] = nr
    sg["nhalf"] = nh.astype(np.int16)
    sg["el"] = el
    sg["az"] = az
    return nrows


def pointing_at(t):
    """(az, el) of the boresight at unix time t as the site declares it, or None."""
    import gnss_transit_arcs as gta

    b = gta.boresight_at(t)
    return None if b is None else (float(b[0]), float(b[1]))


def piece(paths, t0, t1, out, signal=None, label=""):
    """The piece of the rows with t0 <= start < t1 (unix s) of some files."""
    T = time.time()
    files = rr.read(paths)
    chains = sorted({s["chain"] for f in files for s in f.sources if s["chain"]})
    pt = pointing_at(t0)
    with h5py.File(out, "w") as h:
        h.attrs.update(
            product="rec_power",
            version=VERSION,
            hour=label,
            t0=t0,
            t1=t1,
            files=[os.path.basename(f.path) for f in files],
            problems=[f.path + ": " + f.problem for f in files if f.problem]
            or ["none"],
            nside=NSIDE,
            el_min=EL_MIN,
            floor_min=FLOOR_MIN,
            bin_s=BIN_S,
            probe_min=PROBE_MIN,
            pointing_az=np.nan if pt is None else pt[0],
            pointing_el=np.nan if pt is None else pt[1],
            pos=files[0].pos if files else 0,
            note=__doc__,
        )
        for c in chains:
            if signal and c.decode() not in signal:
                continue
            n = reduce_signal(files, c, t0, t1, h.create_group(c.decode()))
            print(
                "%s %s: %d rows, %.0f s" % (label, c.decode(), n, time.time() - T),
                flush=True,
            )


def hour(a):
    t0 = calendar.timegm(time.strptime(a.hour, "%Y-%m-%dT%H"))
    piece(a.files, t0, t0 + 3600, a.out, a.signal, a.hour)


def add(a):
    with h5py.File(a.out, "w") as o:
        P = [h5py.File(p, "r") for p in a.files]
        same = lambda p: (
            int(p.attrs["nside"]),
            int(p.attrs["version"]),
            "%.4f %.4f"
            % (float(p.attrs["pointing_az"]), float(p.attrs["pointing_el"])),
        )  # noqa: E731
        odd = [os.path.basename(f) for f, p in zip(a.files, P) if same(p) != same(P[0])]
        if int(P[0].attrs["version"]) not in ADDS:
            sys.exit(
                "rec_power --add: version %d pieces are not added"
                % int(P[0].attrs["version"])
            )
        if odd:  # maps of another pointing, pixel size or version never add
            o.close()
            os.remove(a.out)
            sys.exit(
                "rec_power --add: %s differ(s) from %s in nside, version or pointing; nothing written"
                % (", ".join(odd), os.path.basename(a.files[0]))
            )
        o.attrs.update(
            {
                k: v
                for k, v in P[0].attrs.items()
                if k not in ("hour", "t0", "t1", "files", "problems", "version")
            }
        )
        o.attrs["version"] = int(P[0].attrs["version"])
        o.attrs["pieces"] = [str(p.attrs["hour"]) for p in P]
        for sig in sorted({k for p in P for k in p}):
            Q = [p[sig] for p in P if sig in p]
            g = o.create_group(sig)
            chans = lambda q, grp: list(
                zip(
                    q[grp + "/freq_id"][:].tolist(),
                    q[grp + "/node"][:].tolist(),
                    q[grp + "/half"][:].tolist(),
                )
            )  # noqa: E731
            band = sorted({b for q in Q for b in chans(q, "pedestal")})
            ci = {f: i for i, f in enumerate(band)}
            bid = dict(
                freq_id=np.array([b[0] for b in band], np.int32),
                node=np.array([b[1] for b in band], "S8"),
                half=np.array([b[2] for b in band], np.int8),
            )
            pg = g.create_group("pedestal")
            nb = sum(len(q["pedestal/t0"]) for q in Q)
            for name, fill, dt in (
                ("all", np.nan, np.float32),
                ("probe", np.nan, np.float32),
                ("used", np.nan, np.float32),
                ("n_all", 0, np.int32),
                ("n_probe", 0, np.int32),
            ):
                sh = (
                    (nb, len(band), 128)
                    if name in ("all", "probe", "used")
                    else (nb, len(band))
                )
                d = np.full(sh, fill, dt)
                i = 0
                for q in Q:
                    x = q["pedestal/" + name][:]
                    c = [ci[b] for b in chans(q, "pedestal")]
                    d[i : i + len(x), c] = x
                    i += len(x)
                pg.create_dataset(name, data=d, **Z)
            pg["t0"] = np.concatenate([q["pedestal/t0"][:] for q in Q])
            for k_, v_ in bid.items():
                pg[k_] = v_
            Qm = [q for q in Q if "map" in q]
            if not Qm:
                continue
            K = [
                np.stack(
                    [
                        q["map/catnum"][:],
                        q["map/prn"][:],
                        q["map/pix"][:],
                        q["map/kind"][:],
                    ],
                    1,
                ).astype(np.int64)
                for q in Qm
            ]
            U = np.unique(np.concatenate(K), axis=0)
            look = {tuple(k): i for i, k in enumerate(U.tolist())}
            I = [np.array([look[tuple(k)] for k in k_.tolist()]) for k_ in K]
            mg = g.create_group("map")
            n = min(256, len(U))
            mg["catnum"] = U[:, 0].astype(np.int32)
            mg["prn"] = U[:, 1].astype(np.int32)
            mg["pix"] = U[:, 2].astype(np.int32)
            mg["kind"] = U[:, 3].astype(np.int8)
            mg.attrs.update(nside=NSIDE, ordering="NESTED")
            for k_, v_ in bid.items():
                mg[k_] = v_
            for name in ("nrow", "nrec", "tsum", "usum", "nhalf_rows"):
                x0 = Qm[0]["map/" + name]
                d = np.zeros((len(U),) + x0.shape[1:], x0.dtype)
                for q, i in zip(Qm, I):
                    np.add.at(d, i, q["map/" + name][:])
                mg[name] = d
            for name in ("wsum", "xsum", "esum"):
                d = np.zeros(
                    (len(U), len(band)) + Qm[0]["map/" + name].shape[2:],
                    Qm[0]["map/" + name].dtype,
                )
                for q, i in zip(Qm, I):
                    c = [ci[b] for b in chans(q, "map")]
                    x = q["map/" + name][:]
                    o_ = np.argsort(i)
                    d[np.ix_(i[o_], c)] += x[o_]  # keys are unique within a piece
                mg.create_dataset(name, data=d, chunks=(n,) + d.shape[1:], **Z)
                del d
            sg = g.create_group("series")
            Qs = [q for q in Qm if "series" in q]
            for name in Qs[0]["series"]:
                sg.create_dataset(
                    name, data=np.concatenate([q["series/" + name][:] for q in Qs]), **Z
                )
            print(
                "%s: %d entries, %d series rows" % (sig, len(U), len(sg["t"])),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour")
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", action="append")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    (add if a.add else hour)(a)
