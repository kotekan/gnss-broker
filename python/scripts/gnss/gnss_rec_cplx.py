#!/usr/bin/env python3
"""gnss_rec_cplx.py: complex map sums from the 10-ms stream's 1-s sums (.grd), one data hour at a time (dtv, 2026-12-23).

    gnss_rec_cplx.py --hour 2026-12-23T16 --out PIECE.tmp FILE_H [FILE_H+1 ...]
    gnss_rec_cplx.py --add PIECE [PIECE ...] --out DAYFILE

The power products are rec_power.py's (thinking); this keeps the same entries and adds what holds phase.
A piece holds, per signal (group /<signal>/map), ENTRIES = (catnum, nside-256 NESTED pixel, kind, ref_id, pos_id,
fe_utc0), sorted in that order:
  dsum [entry, channel, input]  SUM of the rows' D exactly as the file holds it (c8). D_e = SUM |s|^2 G_e conj(b): the
                                input against the steered X sum b of its channel. NOT passed through one_reference():
                                apply gnss_rec_read.one_reference(dsum, qsum, g) to a SUM of entries, never to one row
                                (it needs the signal, and its X inputs are NaN where the sum is weak).
  qsum, esum [entry, channel]   SUM of Q (power of the array sum without its own noise) and of the replica energy.
  dw [entry, input], dabs [entry, input]   SUM over rows of W = SUM_channels energy * D, and SUM over rows of |W|.
                                |dw| / dabs is 1 where the rows of an entry add coherently. From the raw D, so the X
                                inputs lack their own part (about 1/60 of the amplitude): a quick look, not the product.
  nrow, nrec, tsum, usum, prn, bore_deg   rows; records; SUM of row mid times (unix s); SUM of the rows' east-north-up
                                unit vectors; the code; the angle of the mean direction from the pointing (deg).
  /<signal>/ref/<ref_id>        the element model g [128] that formed b, and its key.
kind: ALWAYS 0 HERE. It is the power product's column (rec_power.py): 1 = the row has flag 8, its data symbols were
not removed and its power reads low. Only rows with flags == 0 have D, so every other row is left out here and no
entry of this product is of kind 1; the column stays so that the two products' entries match key for key.
(Version 1, the pieces of 2026-12-23, wrote 1 for rows with n_unwiped > 0, which were cs_1176's pilots: nothing is
lost in those. --add takes a version-1 file and sets its kind to 0.)

WHY THE KEY IS SO LONG. D has no phase that the inputs share: the carrier, the clocks, the ionosphere and a wrong
symbol sign all drop out of G_e conj(b). So entries add over passes, satellites and days as they are. What they must
not be added across is what changes b: the element model (ref_id), the positions (pos_id) and the F-engine start
(fe_utc0, the UTC of sample 0, rounded to a second). The set of inputs that carry signal changes b too and is NOT in the key: it has to
come from the record of the array. Entries near the pointing (bore_deg small) come from overloaded samples; the
pointing is the one the site declares for the piece's time (gnss_transit_arcs.boresight_at) and is in the attributes.
--add refuses pieces that differ in nside, version or pointing.
CHANNELS: D and Q of a channel are in units of 1 / the replica's energy in it, so the channels at the edge of a signal
hold large noise. dsum and qsum stay per channel; combine channels only with esum as the weight.
Pieces are plain sums: --add adds entries of equal key, block by block, without holding a day in memory."""
import argparse
import calendar
import os
import sys
import time

import h5py
import healpy as hp
import numpy as np

import gnss_rec_read as rr

NSIDE, EL_MIN, VERSION = 256, 5.0, 2
Z = dict(compression="gzip", compression_opts=1, shuffle=True)
KEYS = ("catnum", "pix", "kind", "ref_id", "pos_id", "fe_utc0")
BLOCK = 2048  # entries handled at a time by --add


def _unit(az, el):
    a, e = np.radians(az), np.radians(el)
    return np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])


def half_rows(files, chain, t0, t1):
    """{(node, half, freq_ids, fe): dict of arrays} of the complex rows of one chain with t0 <= start < t1; the pieces
    of a window split by a restart of the process are added."""
    got, refs = {}, {}
    for f in files:
        refs.update(f.refs)
        for src, parts, rows in f.blocks:
            s = f.sources[src]
            if s["chain"] != chain or not parts & rr.COMPLEX:
                continue
            n, sr = int(s["n_chan"]), float(s["sample_rate"])
            t = float(s["utc0"]) + rows["start"] / sr
            m = np.flatnonzero(
                (t >= t0) & (t < t1) & (rows["flags"] == 0) & (rows["catnum"] > 0)
            )
            if not len(m):
                continue
            k = (
                s["node"].decode(),
                int(s["half"]),
                tuple(int(x) for x in s["freq_id"][:n]),
                int(round(float(s["utc0"]))),
            )
            win = rr.WINDOW * int(s["n_win"]) * rr.record_samples(s) / sr
            d = dict(
                t=t[m],
                win=np.full(len(m), win),
                d=np.asarray(rows["d"][m]),
                q=np.asarray(rows["q"][m], float),
                energy=np.asarray(rows["energy"][m], float),
                n=np.asarray(rows["n"][m]),
                **{
                    x: np.asarray(rows[x][m])
                    for x in ("prn", "catnum", "n_unwiped", "u", "ref_id", "pos_id")
                },
            )
            got.setdefault(k, []).append(d)
    out = {}
    for k, ds in got.items():
        d = {x: np.concatenate([y[x] for y in ds]) for x in ds[0]}
        kind = np.zeros(
            len(d["t"]), np.int64
        )  # see the header: 1 would be flag 8, and such rows have no D
        key = np.stack(
            [
                np.round(d["t"] * 8).astype(np.int64),
                d["prn"].astype(np.int64),
                d["catnum"].astype(np.int64),
                kind,
                d["ref_id"].astype(np.int64),
                d["pos_id"].astype(np.int64),
            ],
            1,
        )
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        st = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        e = {
            x: d[x][o][st]
            for x in ("t", "win", "prn", "catnum", "u", "ref_id", "pos_id")
        }
        for x in ("d", "q", "energy", "n"):
            e[x] = np.add.reduceat(d[x][o], st, axis=0)
        e["kind"], e["split"] = kind[o][st], len(d["t"]) - len(st)
        out[k] = e
    return out, refs


def reduce_signal(files, chain, t0, t1, g, point):
    halves, refs = half_rows(files, chain, t0, t1)
    if not halves:
        return 0, 0
    band = sorted({f for k in halves for f in k[2]})
    ci = {f: i for i, f in enumerate(band)}
    M, nrows, split = [], 0, 0
    for (nd, hf, fids, fe), e in sorted(halves.items()):
        nrows += len(e["t"])
        split += e["split"]
        el = np.degrees(np.arcsin(np.clip(e["u"][:, 2], -1, 1)))
        az = np.degrees(np.arctan2(e["u"][:, 0], e["u"][:, 1])) % 360
        keep = np.flatnonzero(el > EL_MIN)
        if not len(keep):
            continue
        pix = hp.ang2pix(
            NSIDE, np.radians(90 - el[keep]), np.radians(az[keep]), nest=True
        )
        key = np.stack(
            [
                e["catnum"][keep].astype(np.int64),
                pix.astype(np.int64),
                e["kind"][keep],
                e["ref_id"][keep].astype(np.int64),
                e["pos_id"][keep].astype(np.int64),
                np.full(len(keep), fe, np.int64),
            ],
            1,
        )
        u, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        st = np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0])
        red = lambda a: np.add.reduceat(a[o], st, axis=0)  # noqa: E731
        d, en = e["d"][keep], e["energy"][keep]
        w = (d * en[:, :, None]).sum(
            1
        )  # [row, input]: the channels of this half with the replica energy as weight
        M.append(
            dict(
                key=u,
                c=[ci[f] for f in fids],
                d=red(d),
                q=red(e["q"][keep]),
                e=red(en),
                dw=red(w),
                dabs=red(np.abs(w)),
                nrow=red(np.ones(len(keep), np.int64)),
                nrec=red(e["n"][keep].max(1).astype(np.int64)),
                tsum=red(e["t"][keep] + 0.5 * e["win"][keep]),
                usum=red(e["u"][keep]),
                prn=e["prn"][keep][o][st],
            )
        )
    g.attrs.update(rows=nrows, split_windows_joined=split, halves=len(halves))
    rg = g.create_group("ref")
    for rid, (name, gg) in refs.items():
        r = rg.create_group(str(int(rid)))
        r["g"] = np.asarray(gg, np.complex64)
        r.attrs["model_key"] = name if isinstance(name, str) else name.decode()
    if not M:
        return nrows, 0
    U = np.unique(np.concatenate([m["key"] for m in M]), axis=0)
    look = {tuple(k): i for i, k in enumerate(U.tolist())}
    nb = len(band)
    ds = np.zeros((len(U), nb, 128), np.complex64)
    qs, es = np.zeros((len(U), nb)), np.zeros((len(U), nb))
    dw, dabs = np.zeros((len(U), 128), np.complex128), np.zeros((len(U), 128))
    sc = {
        x: np.zeros(len(U), dt)
        for x, dt in (
            ("nrow", np.int64),
            ("nrec", np.int64),
            ("tsum", np.float64),
            ("prn", np.int32),
        )
    }
    us = np.zeros((len(U), 3))
    for m in M:
        i = np.array(
            [look[tuple(k)] for k in m["key"].tolist()]
        )  # increasing, unique within a half
        ds[np.ix_(i, m["c"])] += m["d"]
        qs[np.ix_(i, m["c"])] += m["q"]
        es[np.ix_(i, m["c"])] += m["e"]
        dw[i] += m["dw"]
        dabs[i] += m["dabs"]
        for x in ("nrow", "nrec", "tsum"):
            sc[x][i] += m[x]
        us[i] += m["usum"]
        sc["prn"][i] = m["prn"]
    write_map(g.create_group("map"), U, band, ds, qs, es, dw, dabs, sc, us, point)
    return nrows, len(U)


def pointing_at(t):
    """(az, el) of the boresight at unix time t as the site declares it (gnss_transit_arcs), or None."""
    import gnss_transit_arcs as gta

    b = gta.boresight_at(t)
    return None if b is None else (float(b[0]), float(b[1]))


def bore(us, point):
    """The angle of each mean direction from the pointing, deg; NaN where no pointing is declared."""
    if point is None:
        return np.full(len(us), np.nan, np.float32)
    n = us / np.maximum(np.linalg.norm(us, axis=1), 1e-30)[:, None]
    return np.degrees(np.arccos(np.clip(n @ _unit(*point), -1, 1))).astype(np.float32)


def point_attrs(point):
    return dict(
        pointing_az=np.nan if point is None else point[0],
        pointing_el=np.nan if point is None else point[1],
    )


def write_map(mg, U, band, ds, qs, es, dw, dabs, sc, us, point):
    n = max(1, min(256, len(U)))
    for j, x in enumerate(KEYS):
        mg[x] = U[:, j]
    mg["freq_id"] = np.array(band, np.int32)
    mg.attrs.update(nside=NSIDE, ordering="NESTED", **point_attrs(point))
    for x in sc:
        mg[x] = sc[x]
    mg["usum"] = us
    mg["bore_deg"] = bore(us, point)
    mg.create_dataset("dsum", data=ds, chunks=(n, len(band), 128), **Z)
    mg.create_dataset("qsum", data=qs, **Z)
    mg.create_dataset("esum", data=es, **Z)
    mg.create_dataset("dw", data=dw.astype(np.complex64), **Z)
    mg.create_dataset("dabs", data=dabs.astype(np.float32), **Z)


def piece(paths, t0, t1, out, signal=None, label=""):
    """The piece of the rows with t0 <= start < t1 (unix s) of some files."""
    T = time.time()
    files = rr.read(paths)
    chains = sorted({s["chain"] for f in files for s in f.sources if s["chain"]})
    point = pointing_at(
        t0
    )  # of the piece's own time: a piece after a repointing must not carry the old one
    with h5py.File(out, "w") as h:
        h.attrs.update(
            product="rec_cplx",
            version=VERSION,
            hour=label,
            t0=t0,
            t1=t1,
            files=[os.path.basename(f.path) for f in files],
            problems=[f.path + ": " + f.problem for f in files if f.problem]
            or ["none"],
            nside=NSIDE,
            el_min=EL_MIN,
            note=__doc__,
            **point_attrs(point),
        )
        for c in chains:
            if signal and c.decode() not in signal:
                continue
            n, ne = reduce_signal(files, c, t0, t1, h.create_group(c.decode()), point)
            print(
                "%s %s: %d complex rows, %d entries, %.0f s"
                % (label, c.decode(), n, ne, time.time() - T),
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
            "%.4f %.4f"
            % (float(p.attrs["pointing_az"]), float(p.attrs["pointing_el"])),
        )  # noqa: E731
        odd = [
            f
            for f, p in zip(a.files, P)
            if same(p) != same(P[0]) or int(p.attrs["version"]) not in (1, VERSION)
        ]
        if odd:  # maps of another pointing, pixel size or layout never add
            o.close()
            os.remove(a.out)
            sys.exit(
                "rec_cplx --add: %s differ(s) from %s in nside, version or pointing; nothing written"
                % (", ".join(odd), a.files[0])
            )
        point = (
            None
            if np.isnan(float(P[0].attrs["pointing_az"]))
            else (float(P[0].attrs["pointing_az"]), float(P[0].attrs["pointing_el"]))
        )
        o.attrs.update(
            {
                k: v
                for k, v in P[0].attrs.items()
                if k not in ("hour", "t0", "t1", "files", "problems")
            }
        )
        o.attrs["pieces"] = [str(p.attrs["hour"]) for p in P]
        o.attrs["version"] = VERSION
        for sig in sorted({k for p in P for k in p}):
            g = o.create_group(sig)
            rg = g.create_group("ref")
            for p in P:
                if sig in p and "ref" in p[sig]:
                    for rid in p[sig]["ref"]:
                        if rid not in rg:
                            p.copy(p[sig]["ref"][rid], rg, rid)
            Q = [p[sig]["map"] for p in P if sig in p and "map" in p[sig]]
            if not Q:
                continue
            band = sorted({int(f) for q in Q for f in q["freq_id"][:]})
            ci = {f: i for i, f in enumerate(band)}
            K = [np.stack([q[x][:] for x in KEYS], 1).astype(np.int64) for q in Q]
            for k, q in zip(
                K, Q
            ):  # a version-1 file: its kind (1 for pilots) becomes 0. One value per signal there,
                if (
                    int(q.file.attrs["version"]) == 1
                ):  # so the entries stay sorted and none falls on another
                    if len(k) and np.ptp(k[:, KEYS.index("kind")]):
                        o.close()
                        os.remove(a.out)
                        sys.exit(
                            "rec_cplx --add: %s is of version 1 and has two kinds in %s; nothing written"
                            % (q.file.filename, sig)
                        )
                    k[:, KEYS.index("kind")] = 0
            U, inv = np.unique(np.concatenate(K), axis=0, return_inverse=True)
            inv = inv.ravel()
            I, j = [], 0
            for (
                k
            ) in (
                K
            ):  # the rows of a piece are sorted as U is, so each piece's targets increase
                I.append(inv[j : j + len(k)])
                j += len(k)
            mg = g.create_group("map")
            for jx, x in enumerate(KEYS):
                mg[x] = U[:, jx]
            mg["freq_id"] = np.array(band, np.int32)
            mg.attrs.update({k: v for k, v in Q[0].attrs.items()})
            small = {
                x: np.zeros(
                    (len(U),) + Q[0][x].shape[1:],
                    (
                        np.complex128
                        if x == "dw"
                        else np.float64 if x in ("dabs", "tsum", "usum") else np.int64
                    ),
                )
                for x in ("nrow", "nrec", "tsum", "usum", "dw", "dabs")
            }
            prn = np.zeros(len(U), np.int32)
            for q, i in zip(Q, I):
                for x in small:
                    np.add.at(small[x], i, q[x][:])
                prn[i] = q["prn"][:]
            for x in ("nrow", "nrec", "tsum", "usum"):
                mg[x] = small[x]
            mg["prn"] = prn
            mg["bore_deg"] = bore(small["usum"], point)
            mg.create_dataset("dw", data=small["dw"].astype(np.complex64), **Z)
            mg.create_dataset("dabs", data=small["dabs"].astype(np.float32), **Z)
            nb, n = len(band), max(1, min(256, len(U)))
            big = {
                "dsum": mg.create_dataset(
                    "dsum",
                    shape=(len(U), nb, 128),
                    dtype=np.complex64,
                    chunks=(n, nb, 128),
                    **Z,
                ),
                "qsum": mg.create_dataset(
                    "qsum", shape=(len(U), nb), dtype=np.float64, **Z
                ),
                "esum": mg.create_dataset(
                    "esum", shape=(len(U), nb), dtype=np.float64, **Z
                ),
            }
            for a0 in range(0, len(U), BLOCK):
                a1 = min(len(U), a0 + BLOCK)
                acc = {
                    "dsum": np.zeros((a1 - a0, nb, 128), np.complex64),
                    "qsum": np.zeros((a1 - a0, nb)),
                    "esum": np.zeros((a1 - a0, nb)),
                }
                for q, i in zip(Q, I):
                    lo, hi = np.searchsorted(i, [a0, a1])
                    if hi <= lo:
                        continue
                    c = [ci[int(f)] for f in q["freq_id"][:]]
                    for x in acc:
                        acc[x][np.ix_(i[lo:hi] - a0, c)] += q[x][lo:hi]
                for x in acc:
                    big[x][a0:a1] = acc[x]
            print("%s: %d entries from %d pieces" % (sig, len(U), len(Q)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour")
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", action="append")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    (add if a.add else hour)(a)
