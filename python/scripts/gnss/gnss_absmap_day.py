#!/usr/bin/env python3
"""One sky map per band of CHORD's array beam phase against the standalone receiver, all systems together: day product "absmap".

    gnss_absmap_day.py --day YYYYMMDD --out FILE.h5 [--days 7] [--root DIR] [--pieces OUT/DAY]

Reads the nine chain files (gnss_absrows_day.py; their res_m is good up to one constant per arc) of the day and of those of the
days before it that have the same declared pointing: the runner's own copy, OUT/days/abs_<chain>_<day>.h5, where it is still
there, else DIR/<pointing>/abs/<chain>_<day>.h5 on cs00, copied beside --out in one short hold of the archive lock that every
reader and writer of cs00 on this host shares. Attr days says which days went in. It solves, for all chains and days at once,

    y(sample) = clock(day, t) + line(chain, day) + constant(arc) - E . p + map_band(direction)        (metres, modulo a wavelength)

  clock  ONE per day for all chains: it is one pair of receivers. The chains' own clocks agree to 4-5 mm about a line each
         (the line is the IF ramp of the standalone; 12-24). Piecewise linear, a knot every KNOT_S.
  map    a PHASOR per HEALPix cell (nside 64, bilinear), not millimetres: around a null the phase has no single value in mm,
         and arcs that pass it on different sides then disagree by a wavelength for good. Solved by Gauss-Newton rounds.
What the data cannot give: the map's mean and its tilt over the sky (they trade with the clock and the baseline p). Both are
taken out, by band.

HOW GOOD THE LEVELS BETWEEN TRACKS ARE is measured in every run, not assumed: the same solve on the same samples with a known
sky (the GuoWang map of config/abs), a random clock, random constants and 5 mm of noise. That is attr level_err_mm (robust, per
arc) and level_wild (share of arcs beyond 60 mm) of each band; levels_trusted = 1 when they are under 10 mm and 5 %. Two days
gave 34 mm with a clock per chain and a map in mm, 8-15 mm with this solve (1176, 1207, 1270 MHz, by the draw of the noise; L2C
alone 14-32 mm). More days should lower it (not tested 12-25). The known sky is kinder than the real one: it has no value on the
steps of its own phase, and those samples are left out.

FILE: /<band> (1176 1207 1270 1227): pix (nside 64, NESTED, horizon frame: ang2pix(90 deg - el, az)), phase_mm, n (samples),
err_mm (half the rms difference of the maps of odd and even PRNs over the surrounding nside-16 cell; NaN where a half is
missing). /<band>/sat: signal (index into attr signals), prn, pix, n, dsum, dsq: the samples' departure in mm from the map made
of the OTHER half of the satellites, after each arc's constant. The carrier is the trackers' sum of both polarisations, not X.

Exit 75 = the day's chain files are not all there yet, or the lock was held for LOCK_WAIT_S. Exit 2 = none of the bands could be made."""
import argparse
import calendar
import fcntl
import os
import shutil
import subprocess
import sys
import time

import gnss_cube_compact
import h5py
import healpy as hp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/mnt/cs00/data/kvand/gnss_beam/v1"
LOCK = "/var/tmp/gnss-rec/archive.lock"
LOCK_WAIT_S = 900.0
KNOWN_SKY = os.path.normpath(os.path.join(HERE, "..", "..", "..", "config", "abs", "gold_cplx_sky_e5_20261222.npz"))
C, R = 299792458.0, np.pi / 180
MHZ = dict(gps_l5=1176.45, gal_e5a=1176.45, bds_b2a=1176.45, gal_e5b=1207.14, bds_b2b=1207.14, glo_l3oc=1202.025, gal_e6=1278.75,
           bds_b3i=1268.52, gps_l2c=1227.6)
SIGNALS = list(MHZ)
BANDS = ("1176", "1207", "1270", "1227")
BAND = dict(gps_l5=0, gal_e5a=0, bds_b2a=0, gal_e5b=1, bds_b2b=1, glo_l3oc=1, gal_e6=2, bds_b3i=2, gps_l2c=3)
NS, KNOT_S, EL_MIN, ROUNDS = 64, 30.0, 10.0, 32
NP = 12 * NS**2
RIDGE, CLK_BEND_M, NOISE_M = 0.02, 10e-3, 6e-3
NOT_READY, CANNOT = 75, 2

unit = lambda v: v / np.maximum(np.abs(v), 1e-12)  # noqa: E731
robust = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731


def enu(el, az):
    return np.column_stack([np.cos(el * R) * np.sin(az * R), np.cos(el * R) * np.cos(az * R), np.sin(el * R)])


def csum(i, v, n):
    return np.bincount(i, v.real, n) + 1j * np.bincount(i, v.imag, n)


def chain_line(ref, ct, cm):
    """The slope (m/s) of a chain's clock less the first chain's: the median of the slopes over ever longer unbroken stretches."""
    k = np.searchsorted(ref[0], ct).clip(1, len(ref[0]) - 1)
    ok = (ref[0][k] - ref[0][k - 1] < 7) & (ct > ref[0][0]) & (ct < ref[0][-1])
    t, d = ct[ok], (cm - np.interp(ct, *ref))[ok]
    near = np.diff(t) < 7
    slope = np.median(np.diff(d)[near] / np.diff(t)[near])
    for span in (600.0, 3600.0, 20000.0):
        v = d - slope * t
        piece = np.r_[0, np.cumsum(np.abs(np.diff(v)) > 0.06)]
        fits = [(np.polyfit(t[m] - t[m].mean(), v[m], 1)[0], m.sum()) for m in (piece == p for p in np.unique(piece))
                if m.sum() > 50 and np.ptp(t[m]) > 0.3 * span]
        if fits:
            f = np.array(fits)
            slope += np.average(np.clip(f[:, 0], *np.percentile(f[:, 0], [20, 80])), weights=f[:, 1])
    return slope


def common_clock(clocks):
    """-> f(t): the day's clock from the chains' (each less its line): per second the median of their rates, summed up."""
    s0, s1 = min(int(t[0]) for t, _ in clocks), max(int(t[-1]) for t, _ in clocks) + 2
    rates = np.full((len(clocks), s1 - s0), np.nan)
    for i, (t, m) in enumerate(clocks):
        dt = np.diff(t)
        r = np.where(dt < 7, np.diff(m) / dt, np.nan)
        q = np.searchsorted(t, np.arange(s0, s1) + 0.5) - 1
        g = (q >= 0) & (q < len(r))
        rates[i, g] = r[q[g]]
    fin = np.isfinite(rates).any(axis=0)
    rate = np.zeros(s1 - s0)
    rate[fin] = np.nanmedian(rates[:, fin], axis=0)
    rate[~fin] = np.interp(np.flatnonzero(~fin), np.flatnonzero(fin), rate[fin])
    total = np.r_[0, np.cumsum(rate)]
    return lambda t: np.interp(t, np.arange(s0, s1 + 1), total)


def same_pointing(epochs, days):
    """-> (the pointing at the end of the last of the days, those of the days that have it from start to end)"""
    t0 = {d: calendar.timegm(time.strptime(d, "%Y%m%d")) for d in days}
    ids = {d: {gnss_cube_compact.pointing_at(epochs, t0[d] + s) for s in (0, 86399)} for d in days}
    point = gnss_cube_compact.pointing_at(epochs, t0[days[-1]] + 86399)
    return point, [d for d in days if ids[d] == {point}]


def find(days, local, remote):
    """-> {(chain, day): path}: the runner's copy where there is one, else cs00's"""
    out = {}
    for d in days:
        for c in SIGNALS:
            for p in ([os.path.join(local, "abs_%s_%s.h5" % (c, d))] if local else []) + [os.path.join(remote, "%s_%s.h5" % (c, d))]:
                if os.path.isfile(p):
                    out[c, d] = p
                    break
    return out


def bring(files, remote, work, lock_path, wait_s):
    """Copy the files that are on cs00 into work, in one hold of the lock; -> files with the local paths, None when it stays held."""
    far = {k: p for k, p in files.items() if p.startswith(remote + os.sep)}
    if not far:
        return files
    os.makedirs(work, exist_ok=True)
    with open(lock_path, "a") as lock:
        until = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= until:
                    return None
                time.sleep(min(5.0, max(0.05, until - time.monotonic())))
        near = {k: shutil.copyfile(p, os.path.join(work, os.path.basename(p))) for k, p in far.items()}
    return {**files, **near}


def load(files, days):
    """-> dict of arrays, one entry per arc and KNOT_S: y (m, the day's clock out), t, el, az, arc, line (chain and day), band, sig, lam, prn, day"""
    out = {k: [] for k in "y t el az arc line band sig lam prn day".split()}
    narc = nline = 0
    for nd, day in enumerate(days):
        ref, got = None, []
        for c in SIGNALS:
            if (c, day) not in files:
                continue
            with h5py.File(files[c, day], "r") as f:
                g = f[c]
                t, prn, el, az, arc, res = (g[k][:].astype(float) for k in ("t", "prn", "el", "az", "arc", "res_m"))
                ct, cm, p = g["clk_t"][:], g["clk_m"][:], np.asarray(f.attrs["dENU_m"], float)[:3]
            ref = ref or (ct, cm)
            cm = cm - chain_line(ref, ct, cm) * (ct - ref[0][0])
            j = np.searchsorted(ct, t).clip(0, len(ct) - 1)
            j -= (j > 0) & (np.abs(ct[np.maximum(j - 1, 0)] - t) < np.abs(ct[j] - t))
            keep = np.flatnonzero((el > EL_MIN) & (np.abs(ct[j] - t) < 0.5))
            keep = keep[np.unique(np.column_stack([arc[keep], t[keep] // KNOT_S]), axis=0, return_index=True)[1]]
            y = (res - enu(el, az) @ p + cm[j])[keep]
            got.append((c, (ct, cm), dict(y=y, t=t[keep], el=el[keep], az=az[keep], prn=prn[keep].astype(int), arc0=arc[keep])))
        clock = common_clock([k for _, k, _ in got])
        for c, _, v in got:
            n = len(v["y"])
            v["y"] = v["y"] - clock(v["t"])
            v["arc"] = narc + np.unique(v.pop("arc0"), return_inverse=True)[1]
            v.update(line=np.full(n, nline), band=np.full(n, BAND[c]), sig=np.full(n, SIGNALS.index(c)), lam=np.full(n, C / MHZ[c] / 1e6), day=np.full(n, nd))
            narc, nline = v["arc"].max() + 1, nline + 1
            for k in out:
                out[k].append(v[k])
    return {k: np.concatenate(v) for k, v in out.items()}


def take(d, m):
    e = {k: v[m] for k, v in d.items()}
    for k in ("arc", "line"):
        e[k] = np.unique(e[k], return_inverse=True)[1]
    return e


def solve(d, rounds=ROUNDS, log=None):
    """-> dict(cells = band * NP + pix, M = phasor per cell, amp <= 1; hits; r = residual per sample, m)"""
    n, w = len(d["y"]), np.sqrt(np.sin(d["el"] * R))
    lam, arc, k = d["lam"], d["arc"], 2 * np.pi / d["lam"]
    na, nl, rows = arc.max() + 1, d["line"].max() + 1, np.arange(n)
    x = (d["t"] - d["t"].min()) / KNOT_S
    i0, fr = np.floor(x).astype(np.int64), x - np.floor(x)
    knots, inv = np.unique(np.r_[i0, i0 + 1], return_inverse=True)
    nk = len(knots)
    pix, W = hp.get_interp_weights(NS, (90 - d["el"]) * R, d["az"] * R, nest=True)
    cells, pc = np.unique((pix + d["band"] * NP).ravel(), return_inverse=True)
    pc, nc, ng = pc.reshape(pix.shape), len(cells), 3 + nl
    A = sp.hstack([sp.csr_matrix((np.r_[1 - fr, fr], (np.r_[rows, rows], inv)), shape=(n, nk)), sp.csr_matrix((np.ones(n), (rows, arc)), shape=(n, na)),
                   sp.csr_matrix(-enu(d["el"], d["az"])), sp.csr_matrix(((d["t"] - d["t"].mean()) / 86400, (rows, d["line"])), shape=(n, nl)),
                   sp.csr_matrix((W.ravel(), (np.tile(rows, 4), pc.ravel())), shape=(n, nc))]).tocsr()
    nb = nk + na + ng  # the unknowns before the map's
    A0 = A[:, :nb]
    j = np.flatnonzero((np.diff(knots[:-1]) == 1) & (np.diff(knots[1:]) == 1))
    s = NOISE_M / CLK_BEND_M
    bend = sp.csr_matrix((np.repeat([s, -2 * s, s], len(j)), (np.tile(np.arange(len(j)), 3), np.r_[j, j + 1, j + 2])), shape=(len(j), A.shape[1]))
    ridge = sp.csr_matrix((np.full(nc, RIDGE**0.5), (np.arange(nc), nb + np.arange(nc))), shape=(nc, A.shape[1]))

    def step(r, x0, wt):
        M_ = sp.vstack([sp.diags(wt) @ A, bend, ridge]).tocsr()
        cn = np.sqrt(np.asarray(M_.multiply(M_).sum(0)).ravel())
        cn[cn == 0] = 1.0
        rhs = np.r_[wt * r, -(bend @ x0), -(ridge @ x0)]
        return spl.lsmr(M_ @ sp.diags(1 / cn), rhs, atol=1e-7, btol=1e-7, maxiter=4000)[0] / cn

    z, lcell = np.exp(1j * k * d["y"]), np.array([lam[d["band"] == b].mean() if (d["band"] == b).any() else 1.0 for b in range(4)])[cells // NP]
    hits = np.bincount(pc.ravel(), (W * w**2).ravel(), nc)
    xc = np.zeros(nb)
    o = np.argsort(arc, kind="stable")
    xc[nk : nk + na] = [np.median(q) for q in np.split(d["y"][o], np.cumsum(np.bincount(arc))[:-1])]
    dx = step(d["y"] - A0 @ xc, np.r_[xc, np.zeros(nc)], w)  # first the arcs as they come, unwrapped by their own solve
    xc, M = xc + dx[:nb], np.exp(2j * np.pi * dx[nb:] / lcell)
    resid = lambda: np.angle(z * np.conj(np.exp(1j * k * (A0 @ xc)) * (M[pc] * W).sum(0))) / k  # noqa: E731
    for it in range(rounds):
        r, amp = resid(), np.abs((M[pc] * W).sum(0))
        wt = w * np.minimum(1, amp / 0.5) / np.maximum(1, np.abs(r) / (0.03 if it < 5 else 0.015))
        dx = step(r, np.r_[xc, np.zeros(nc)], wt)
        xc = xc + dx[:nb]
        M = M * np.exp(2j * np.pi * np.clip(dx[nb:], -lcell / 6, lcell / 6) / lcell)
        if it % 2:  # and half way to the samples' own mean per cell, whose length says how well they agree
            v = w**2 * z * np.conj(np.exp(1j * k * (A0 @ xc)))
            M = 0.5 * unit(M) + 0.5 * csum(pc.ravel(), (W * v).ravel(), nc) / np.maximum(hits, 1e-9)
        if log and it in (0, rounds - 1):
            print("      %s round %d: residual %.1f mm robust" % (log, it + 1, 1e3 * robust(resid())), flush=True)
    return dict(cells=cells, M=M, hits=hits, r=resid(), n=np.bincount(pc.ravel(), W.ravel(), nc))


def at(m, d):
    """The map m at the samples of d: phasor, 0 where one of the four cells is not in it."""
    pix, W = hp.get_interp_weights(NS, (90 - d["el"]) * R, d["az"] * R, nest=True)
    p = pix + d["band"] * NP
    j = np.searchsorted(m["cells"], p).clip(0, len(m["cells"]) - 1)
    ok = (m["cells"][j] == p).all(0)
    return np.where(ok, (m["M"][j] * W).sum(0), 0)


def flatten(e, U, w):
    """e (phasors) less the constant and the tilt that make its weighted mean longest. U = directions / wavelength."""
    f = lambda p: -np.abs(np.sum(w * e * np.exp(-2j * np.pi * (U @ p))))  # noqa: E731
    best = min((minimize(f, np.array(p0), method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-4, fatol=1e-6 * w.sum()))
                for p0 in ((0, 0, 0), (0.1, 0, 0), (-0.1, 0, 0), (0, 0.1, 0), (0, -0.1, 0))), key=lambda q: q.fun)
    e = e * np.exp(-2j * np.pi * (U @ best.x))
    return e * np.conj(unit(np.sum(w * e))), -best.fun / w.sum()


def known_sky(d, path, seed=1):
    """The samples of d where the known map has a value, with that map, a random clock, constants and noise in place of y."""
    g = np.load(path)
    fin = np.isfinite(g["phase"])
    G = np.zeros((184, 184), complex)
    G[np.floor(g["x"][fin]).astype(int) + 92, np.floor(g["y"][fin]).astype(int) + 92] = np.exp(2j * np.pi * g["phase"][fin])
    x, y = (90 - d["el"]) * np.sin(d["az"] * R) + 91.5, (90 - d["el"]) * np.cos(d["az"] * R) + 91.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = x - i, y - j
    v = G[i, j] * (1 - a) * (1 - b) + G[i + 1, j] * a * (1 - b) + G[i, j + 1] * (1 - a) * b + G[i + 1, j + 1] * a * b
    e, v = take(d, np.abs(v) > 0.5), unit(v[np.abs(v) > 0.5])
    rng, y = np.random.default_rng(seed), np.zeros(len(v))
    o = np.lexsort((e["t"], e["arc"]))
    for q in np.split(o, np.flatnonzero(np.diff(e["arc"][o])) + 1):
        y[q] = np.unwrap(np.angle(v[q])) / 2 / np.pi * e["lam"][q]
    s = np.arange(e["t"].min(), e["t"].max() + 2 * KNOT_S, KNOT_S)
    y += np.interp(e["t"], s, np.cumsum(rng.normal(0, 7e-3, len(s)))) + rng.normal(0, 3, e["arc"].max() + 1)[e["arc"]] + rng.normal(0, 5e-3, len(y))
    e["y"] = y - enu(e["el"], e["az"]) @ np.array([0.2, -0.4, 0.45])
    return e, v


def level_errors(m, d, truth):
    """Per band: (robust error of an arc's level in mm, share beyond 60 mm, |mean| of map against truth)"""
    out, b = {}, at(m, d)
    for i, name in enumerate(BANDS):
        k = (d["band"] == i) & (np.abs(b) > 0)
        if k.sum() < 500:
            continue
        w = np.sin(d["el"][k] * R)
        e, mean = flatten(unit(b[k]) * np.conj(truth[k]), enu(d["el"][k], d["az"][k]) / d["lam"][k][:, None], w)
        a = np.unique(d["arc"][k], return_inverse=True)[1]
        n = np.bincount(a)
        mm = (np.angle(csum(a, e, len(n))) / 2 / np.pi * 1e3 * d["lam"][k].mean())[n >= 10]
        out[name] = (float(robust(mm)), float((np.abs(mm - np.median(mm)) > 60).mean()), float(mean))
    return out


def band_map(m, i):
    """-> pix, phasor (mean and tilt out), n of band i"""
    k = (m["cells"] // NP == i) & (m["n"] >= 1)
    pix = m["cells"][k] % NP
    th, ph = hp.pix2ang(NS, pix, nest=True)
    lam = C / np.mean([MHZ[c] for c in SIGNALS if BAND[c] == i]) / 1e6
    return pix, flatten(unit(m["M"][k]), enu(90 - th / R, ph / R) / lam, m["n"][k])[0], m["n"][k], lam


def write(path, day, days, point, d, full, halves, parity, levels):
    lens = {}
    with h5py.File(path, "w") as f:
        try:
            sha = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        except OSError:
            sha = ""
        f.attrs.update(version=1, day=day, days=",".join(days), pointing=point, product="absmap", program="gnss_absmap_day", source_commit=sha, doc=__doc__,
                       signals=",".join(SIGNALS), pol="tracker sum, X and Y", known_sky=os.path.basename(KNOWN_SKY), nside=NS, ordering="NESTED")
        for i, name in enumerate(BANDS):
            if not (d["band"] == i).any():
                continue
            pix, e, n, lam = band_map(full, i)
            mm = np.angle(e) / 2 / np.pi * lam * 1e3
            # the halves against each other, on their common cells
            (p0, e0, _, _), (p1, e1, _, _) = (band_map(h, i) for h in halves)
            both, a, b = np.intersect1d(p0, p1, return_indices=True)
            err = np.full(len(pix), np.nan)
            if len(both) > 50:
                th, ph = hp.pix2ang(NS, both, nest=True)
                q, _ = flatten(e0[a] * np.conj(e1[b]), enu(90 - th / R, ph / R) / lam, np.ones(len(both)))
                dd = np.angle(q) / 2 / np.pi * lam * 1e3 / 2
                big = 12 * (NS // 4) ** 2
                cnt = np.bincount(both >> 4, minlength=big)
                rms = np.sqrt(np.bincount(both >> 4, dd**2, big) / np.maximum(cnt, 1))
                err = np.where(cnt[pix >> 4] >= 4, rms[pix >> 4], np.nan)
            g = f.create_group(name)
            for k, v in (("pix", pix.astype(np.int32)), ("phase_mm", mm.astype(np.float32)), ("n", np.round(n).astype(np.int32)), ("err_mm", err.astype(np.float32))):
                g.create_dataset(k, data=v, compression="gzip")
            le = levels.get(name, (np.nan, np.nan, np.nan))
            ok = int(le[0] < 10 and le[1] < 0.05)
            g.attrs.update(nside=NS, ordering="NESTED", level_err_mm=le[0], level_wild=le[1], known_sky_mean=le[2], levels_trusted=ok, wavelength_mm=lam * 1e3,
                           signals=",".join(c for c in SIGNALS if BAND[c] == i), samples=int((d["band"] == i).sum()), arcs=len(np.unique(d["arc"][d["band"] == i])))
            # every satellite against the other half's map
            rows = []
            for h in (0, 1):
                s = take(d, (d["band"] == i) & (parity == h))
                if not len(s["y"]):
                    continue
                e = np.exp(2j * np.pi * (s["y"] - h_model(s, full, d, (d["band"] == i) & (parity == h))) / s["lam"]) * np.conj(unit(at(halves[1 - h], s)))
                k = np.abs(at(halves[1 - h], s)) > 0
                if k.sum() < 100:
                    continue
                s, e = take(s, k), e[k]
                e, _ = flatten(e, enu(s["el"], s["az"]) / s["lam"][:, None], np.ones(len(e)))
                e = e * np.conj(unit(csum(s["arc"], e, s["arc"].max() + 1)))[s["arc"]]
                rows.append((s["sig"], s["prn"], hp.ang2pix(NS, (90 - s["el"]) * R, s["az"] * R, nest=True), np.angle(e) / 2 / np.pi * s["lam"] * 1e3))
            if rows:
                sg, prn, px, v = (np.concatenate(q) for q in zip(*rows))
                key, inv = np.unique(np.column_stack([sg, prn, px]), axis=0, return_inverse=True)
                inv = inv.ravel()
                t = g.create_group("sat")
                for k, q in (("signal", key[:, 0]), ("prn", key[:, 1]), ("pix", key[:, 2]), ("n", np.bincount(inv))):
                    t.create_dataset(k, data=q.astype(np.int32), compression="gzip")
                t.create_dataset("dsum", data=np.bincount(inv, v), compression="gzip")
                t.create_dataset("dsq", data=np.bincount(inv, v**2), compression="gzip")
            lens[name] = (len(pix), le, ok)
    return lens


def h_model(s, full, d, m):
    """The part of the samples m of d that is not map in the full solve: y less residual less map there (modulo a wavelength)."""
    return s["y"] - full["r"][m] - np.angle(at(full, s)) / 2 / np.pi * s["lam"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--days", type=int, default=7, help="the day and up to this many less one before it")
    ap.add_argument("--root", default=os.environ.get("GNSS_ABS_ROOT", ROOT), help="the beam products' root on cs00")
    ap.add_argument("--pieces", help="given by the runner: OUT/DAY; the finished day files are in OUT/days")
    ap.add_argument("--pointings", default=gnss_cube_compact.DEFAULT_POINTINGS)
    ap.add_argument("--lock", default=LOCK)
    ap.add_argument("--lock-wait-s", type=float, default=LOCK_WAIT_S)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    a = ap.parse_args(argv)
    start = calendar.timegm(time.strptime(a.day, "%Y%m%d"))
    days = [time.strftime("%Y%m%d", time.gmtime(start - 86400 * i)) for i in range(a.days - 1, -1, -1)]
    point, days = same_pointing(gnss_cube_compact.load_pointings(a.pointings), days)
    if point == "unknown" or a.day not in days:
        print("CANNOT: no one pointing is declared for the whole of %s" % a.day)
        return CANNOT
    remote = os.path.join(a.root, point, "abs")
    files = find(days, a.pieces and os.path.join(os.path.dirname(os.path.normpath(a.pieces)), "days"), remote)
    missing = [c for c in SIGNALS if (c, a.day) not in files]
    late = time.time() > start + 2 * 86400  # from a day after the day's end what there is is taken
    if missing and (not late or len(missing) == len(SIGNALS)):
        print("NOT READY: no %s of %s in %s" % (" ".join(missing), a.day, remote))
        return CANNOT if late else NOT_READY
    work = a.out + ".work"
    try:
        files = bring(files, remote, work, a.lock, a.lock_wait_s)
        if files is None:
            print("NOT READY: %s held for %.0f s" % (a.lock, a.lock_wait_s))
            return NOT_READY
        return run(a, [d for d in days if any(d == k[1] for k in files)], point, files)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run(a, days, point, files):
    t0 = time.time()
    d = load(files, days)
    print("ABSMAP %s: %d samples, %d arcs, days %s" % (a.day, len(d["y"]), d["arc"].max() + 1, " ".join(days)), flush=True)
    full = solve(d, a.rounds, "all satellites")
    parity = d["prn"] % 2
    halves = [solve(take(d, parity == h), a.rounds, ("even", "odd")[h] + " PRNs") for h in (0, 1)]
    e, truth = known_sky(d, KNOWN_SKY)
    levels = level_errors(solve(e, a.rounds, "known sky"), e, truth)
    lens = write(a.out, a.day, days, point, d, full, halves, parity, levels)
    for name, (n, le, ok) in lens.items():
        print("   %s MHz: %d cells; known sky: levels %.1f mm, %.0f %% beyond 60 mm, |mean| %.3f -> %s" % (
            name, n, le[0], 100 * le[1], le[2], "trusted" if ok else "NOT trusted"))
    print("ABSMAP %s DONE, %.0f s, %d bytes" % (a.day, time.time() - t0, os.path.getsize(a.out)))
    return 0 if lens else CANNOT


if __name__ == "__main__":
    sys.exit(main())
