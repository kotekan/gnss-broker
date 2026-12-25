#!/usr/bin/env python3
"""band_cache.py CACHE_DIR FILE:SIGNAL [FILE:SIGNAL ...]: reduce power day files (gnss_rec_power.py, version 5) to what
the combined band map needs, one .npz per signal in CACHE_DIR. Reads are paced (DAYPLOT_MBPS, default 11 MB/s).

Kept per map entry (satellite, nside-256 NESTED pixel, kind): pix, kind, catnum, prn, nrow, tmean (unix s), dur (s),
W = wsum summed over the channels [entry, input], and two sums of xsum over the channels:
  X    as stored: signal over the noise OF THAT MOMENT (the pedestal of the row's 5-min bin);
  Xq   signal over the QUIET noise: xsum times pedestal(bin) / quiet pedestal, per channel and input, where the quiet
       pedestal is the running median of pedestal/used over +-QUIET_BINS bins (one hour each side). A satellite in the
       main beam raises the pedestal of its whole band for about 20 minutes (12 dB at 1.3 deg, 12-24), so X reads low
       for it and for every other satellite of the band at that time; Xq does not.
       The bin is the entry's own: an entry's rows are taken as one run of dur = nrow / halves x 1.0066 s around tmean,
       and bins are weighted by their share of that run. Entries longer than LONG_S (satellites that stay in a pixel)
       keep Xq = X and are flagged long.
Kept from the series: t, prn, catnum, el, az per window (no sums), for the times a satellite is near the pointing.
Also qmax [bin] = median over channels and inputs of pedestal / quiet pedestal, with its bin times."""
import os, sys, numpy as np, h5py
from common import Pace, read

QUIET_BINS, LONG_S, WIN_S = 12, 900.0, 1.0066


def cache_name(cdir, path):
    return os.path.join(cdir, "band_%s.npz" % os.path.basename(path)[:-3])


def quiet_ratio(used):
    """pedestal / running median of the pedestal over +-QUIET_BINS bins, [bin, channel, input]; nan where no pedestal."""
    nb = used.shape[0]
    R = np.full(used.shape, np.nan, np.float32)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for b in range(nb):
                ref = np.nanmedian(used[max(0, b - QUIET_BINS) : b + QUIET_BINS + 1], 0)
                R[b] = used[b] / ref
    return R


def build(cdir, path, sig, pace):
    out = cache_name(cdir, path)
    if os.path.exists(out):
        return out
    with h5py.File(path, "r") as f:
        g = f[sig + "/map"]
        p = f[sig + "/pedestal"]
        n = g["pix"].shape[0]
        small = {k: g[k][:] for k in ("pix", "kind", "catnum", "prn", "nrow", "tsum")}
        key = lambda q: list(
            zip(q["freq_id"][:].tolist(), q["node"][:].tolist(), q["half"][:].tolist())
        )
        if key(g) != key(p):
            raise SystemExit("%s: map and pedestal channels differ" % path)
        halves = len(set(zip(g["node"][:].tolist(), g["half"][:].tolist())))
        t0 = p["t0"][:]
        o = np.argsort(t0)
        t0 = t0[o]
        used = read(p["used"], pace, block=32)[o]
        bin_s = float(f.attrs["bin_s"])
        R = quiet_ratio(used)
        del used
        tmean = small["tsum"] / np.maximum(small["nrow"], 1)
        dur = small["nrow"] / halves * WIN_S
        long_ = dur > LONG_S
        X = np.zeros((n, 128), np.float32)
        Xq = np.zeros((n, 128), np.float32)
        W = np.zeros((n, 128), np.float32)
        per = (g["xsum"].id.get_storage_size() + g["wsum"].id.get_storage_size()) / max(
            n, 1
        )
        blk = g["xsum"].chunks[0] if g["xsum"].chunks else 256
        for i in range(0, n, blk):
            x = g["xsum"][i : i + blk].astype(np.float64)
            W[i : i + blk] = g["wsum"][i : i + blk].sum(1, dtype=np.float64)
            pace.add(per * len(x))
            X[i : i + blk] = x.sum(1)
            for j in range(len(x)):
                e = i + j
                if long_[e]:
                    Xq[e] = X[e]
                    continue
                a, b = tmean[e] - dur[e] / 2, tmean[e] + dur[e] / 2
                k0 = np.searchsorted(t0, a, "right") - 1
                k1 = np.searchsorted(t0, b, "right") - 1
                sc = np.zeros(x.shape[1:])
                wt = np.zeros(x.shape[1:])
                for k in range(max(k0, 0), min(k1, len(t0) - 1) + 1):
                    if t0[k] + bin_s <= a or t0[k] >= b:
                        continue
                    share = min(b, t0[k] + bin_s) - max(a, t0[k])
                    r = R[k]
                    okr = np.isfinite(r)
                    sc += np.where(okr, share * r, 0.0)
                    wt += np.where(okr, share, 0.0)
                with np.errstate(all="ignore"):
                    sc = np.where(wt > 0, sc / wt, 1.0)
                Xq[e] = (x[j] * sc).sum(0)
        s = f[sig + "/series"]
        ser = {"s_" + k: read(s[k], pace) for k in ("t", "prn", "catnum", "el", "az")}
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            qmax = np.nanmedian(R, axis=(1, 2))
        att = dict(
            version=int(f.attrs["version"]),
            pieces=len(f.attrs["pieces"]) if "pieces" in f.attrs else 1,
            nchan=g["xsum"].shape[1],
            halves=halves,
            source=str(f.attrs.get("source", "stream")),
        )
    np.savez(
        out + ".tmp.npz",
        X=X,
        Xq=Xq,
        W=W,
        tmean=tmean,
        dur=dur,
        long=long_,
        q_t0=t0,
        q_ratio=qmax,
        **small,
        **ser,
        **att,
    )
    os.replace(out + ".tmp.npz", out)
    return out


def hot_entries(z, use=None, hot_db=3.0, th_min=10.0):
    """Entries farther than th_min deg from the pointing whose rows were taken while the signal's noise was more than
    hot_db over quiet (largest of the bins the entry's run of rows touches). The quiet-noise sums use the bin's median
    noise, which under a satellite crossing the main beam changes several-fold within a bin, so faint pixels of those
    minutes are not reliable. Entries that stay in a pixel (long) are never hot."""
    import healpy as hp
    from common import BORE

    use = np.ones(len(z["pix"]), bool) if use is None else use
    t0, q = z["q_t0"], np.nan_to_num(z["q_ratio"], nan=1.0)
    ka = np.clip(
        np.searchsorted(t0, z["tmean"][use] - z["dur"][use] / 2, "right") - 1,
        0,
        len(t0) - 1,
    )
    kb = np.clip(
        np.searchsorted(t0, z["tmean"][use] + z["dur"][use] / 2, "right") - 1,
        0,
        len(t0) - 1,
    )
    qe = np.maximum(q[ka], q[kb])
    qe[z["long"][use]] = 1.0
    th, ph = hp.pix2ang(256, z["pix"][use], nest=True)
    el = np.pi / 2 - th
    e0, a0 = np.radians(BORE[1]), np.radians(BORE[0])
    sep = np.degrees(
        np.arccos(
            np.clip(
                np.sin(el) * np.sin(e0) + np.cos(el) * np.cos(e0) * np.cos(ph - a0),
                -1,
                1,
            )
        )
    )
    return (qe > 10 ** (hot_db / 10)) & (sep > th_min)


if __name__ == "__main__":
    cdir = sys.argv[1]
    os.makedirs(cdir, exist_ok=True)
    pace = Pace()
    for a in sys.argv[2:]:
        path, sig = a.rsplit(":", 1)
        before = pace.n
        o = build(cdir, path, sig, pace)
        print(
            "%s: %s, read %.2f GB"
            % (sig, os.path.basename(o), (pace.n - before) / 1e9),
            flush=True,
        )
    print("total read %.2f GB" % (pace.n / 1e9))
