#!/usr/bin/env python3
"""gnss_rec_phase.py: the carrier phase of the array sum, one value per satellite and 1-s window, from the 10-ms stream's
sums (.grd), one data hour at a time (dtv, 2026-12-23).

    gnss_rec_phase.py --hour 2026-12-23T16 --out PIECE.tmp FILE_H [FILE_H+1 ...]
    gnss_rec_phase.py --add PIECE [PIECE ...] --out DAYFILE

WHAT IT IS. A row of the stream holds, per record (10.5 ms) and channel, Z = the steered X sum of the array against
the replica, and the row's tone. tone(n) + arg(Z)/2 pi is the phase of the satellite's carrier as the array sum sees
it (gnss_rec_read.Series.phase): the satellite's phase at the origin of the dish positions MINUS the phase of the
sum's own response b = SUM conj(g_j) G_j. Every node holds other channels of the same sum, so a satellite's window
has up to 16 rows (halves). Here they become ONE phase:
  1. All rows of a window are referred to one line (the tone of the row with the most replica energy, taken at the
     window's middle sample n_mid), and the observatory's time code is taken out of every record as the broker's
     fleet carrier does (irig_model(); the piece's attribute `irig` holds the model's numbers, "off" for none).
  2. A quadratic in time is fitted to the phase of the records: first on ONE channel (the strongest of the
     strongest row): frequency from an FFT (the rate from the tones of the windows before and after, +- a small
     search), phase through sums of 8 records, then two rounds on the single records. The channels cannot be added
     before the slope over them is known: it reaches MICROSECONDS on satellites whose code loop is off (the
     channels are 195 kHz wide, so each still correlates fully). With the slope from that first fit all rows and
     channels are added (weight 1 / error^2) and the quadratic is fitted again.
     If the records do not hold one phase (a data-symbol sign turned inside the window) the same is done on the
     squares: `mode` bit 1, and the phase is then known modulo HALF a cycle only.
  3. Every channel is turned by that quadratic and averaged over the window: m_c with its error from the scatter of
     the records.
  4. A line over the channels of all halves: m_c = a exp(2 pi i (phi0 + tau (f_c - f_carrier))), weight 1 / error^2.
     tau is the code delay of the replica less that of the signal (the code loop's error); the phase is the line's
     value AT THE CARRIER.
A piece holds per signal (group /<signal>/series), sorted by (catnum, prn, kind, fe_utc0, n_mid):
  n_mid, utc0, fs      the sample the phase is given at (the middle of the window's record 48, 5 ms after the window's
                       own middle: see solve()), the UTC of sample 0 and the sample rate. TIME IS utc0 + n_mid / fs
                       AND MUST BE FORMED IN PARTS: a unix time in a float64 is good to 0.24 us, which at a LEO
                       Doppler of 30 kHz is 0.007 cycle. `t` (float64) is for plots and joins only.
  phi                  [cycle, 0..1) the carrier phase at n_mid.
  freq, rate           [Hz, Hz/s] the carrier's frequency at n_mid and its rate over the window. connect() below joins
                       the windows of a pass with them. Records 10.5 ms apart cannot tell f from f + 95.4 Hz, so
                       freq is the one next to where the row's tone puts the carrier: right while the tone is within
                       47 Hz of the carrier at its own sample (24 Hz for a window from the squares). phi does not
                       depend on that choice (it is given at a record's middle), nor does connect().
  tau, sig, coh        [s] the slope; [cycle] the formal error of phi; |SUM| / SUM| | over the channels (1 = a line).
  rms, nrec            [cycle] scatter of the single records about the quadratic (channels added), and how many.
                       A window with fewer than half its records gives no row.
  snr                  amplitude / error of the whole window (all channels).
  nhalf, nchan         rows (halves) of the window and channels with a value.
  mode                 bit 1: from the squares (modulo half a cycle); 2: the rate was searched widely; 4: NO FIT (the
                       records do not hold a phase: leave the row out); 8: tau at the search's edge.
  n_fresh, n_repin     sums over the rows (records after a new acquisition; replica re-pins: harmless here).
  halves, flip, ref_half   bit masks over the names in the attribute `halves` (sorted): the halves that gave a row, and
                       those found half a cycle from the line beyond doubt (5 sigma) and turned: none is expected (the
                       halves share the symbols' sign); ref_half is the strongest row's place in the names.
  u, bore_deg          the direction (east, north, up) and its angle from the declared pointing.
  catnum, prn, kind, ref_id, pos_id, fe_utc0    as in gnss_rec_cplx.py (kind is always 0). The phase has b's phase in it: a new element model
                       (ref_id), new positions (pos_id) or a new F-engine start (fe_utc0) steps it, so they are in the
                       window's key and a window with two models gives two rows.
  zc, vc [row, channel]  m_c exp(-2 pi i phi0): each channel against the fitted carrier phase, amplitude in the
                       stream's units (signal alike in all channels, noise as 1/energy), and its error^2. Kept so that
                       the line can be fitted again otherwise; 0 where a channel has no value.
/<signal>/leave_out lists the stretches of a satellite a map should not use (the code far off; no phase in the
records): see leave_out() below. A second group, /<signal>/time_error, holds the delay of the array's time base at every record: see TE_NOTE below.
gw_1202: the common sign of the data symbols is not known (sign_state 0), so even with mode 0 the phase of a PASS is
known modulo half a cycle: connect(period=0.5). cs_1176: never wiped; use the pilot code.
Nothing here takes a model of the orbit, the clock or the ionosphere out: this is the measurement."""
import argparse
import calendar
import importlib.util
import math
import os
import re
import sys
import time

import h5py
import numpy as np

GNSS_PY = os.path.dirname(os.path.abspath(__file__))
import gnss_rec_read as rr  # noqa: E402

VERSION = 1
NFFT = 2048
BAD = 0.15  # [cycle] records about the fit: above this the window has no single phase. For the squares it is the
# scatter of the DOUBLED phase that is held against it (noise alone gives 0.29 there, and half of that would pass).
BLOCK = 8  # records added for the first unwrapping
TAU_MAX, TAU_STEP = 2.5e-6, 2.0e-8  # [s] the search for the slope: channels 195 kHz apart repeat at 5.12 us
RATE_NEAR = (-12.0, -6.0, 0.0, 6.0, 12.0)  # [Hz/s] around the tones' rate
RATE_WIDE = np.arange(-720.0, 721.0, 3.0)  # [Hz/s] when the tones give none or the fit fails
KEYS = ("catnum", "prn", "kind", "fe_utc0", "ref_id", "pos_id", "n_mid")
ZIP = dict(compression="gzip", compression_opts=1, shuffle=True)
LD = np.longdouble
FIELDS = (("n_mid", "i8"), ("utc0", "f8"), ("fs", "f8"), ("t", "f8"), ("phi", "f8"), ("freq", "f8"), ("rate", "f4"), ("tau", "f4"),
          ("sig", "f4"), ("coh", "f4"), ("rms", "f4"), ("snr", "f4"), ("nrec", "i2"), ("nhalf", "i2"), ("nchan", "i2"), ("mode", "i1"),
          ("n_fresh", "i4"), ("n_repin", "i4"), ("catnum", "i8"), ("prn", "i4"), ("kind", "i1"), ("ref_id", "i8"), ("pos_id", "i8"),
          ("fe_utc0", "i8"), ("ref_half", "i1"), ("flip", "i8"), ("halves", "i8"), ("bore_deg", "f4"))


# ---- the time code ---------------------------------------------------------------------------------------------------
def irig_model(spec=None):
    """(the broker's model of the IRIG-B time code's imprint on the sampling phase, its spec), or (None, "off").
    The spec is the broker's own setting (fadr-irig in config/gnss_chains_chord.yaml), GNSS_IRIG in its place;
    "off" for none. While the observatory's time-code line is high the samples are ~170 ps late, so a record's phase
    is high by up to 0.2 cycle on a pattern set by UTC, alike for every satellite, channel and half."""
    if spec is None:
        spec = os.environ.get("GNSS_IRIG")
    if spec is None:
        path = os.path.join(GNSS_PY, "..", "..", "..", "config", "gnss_chains_chord.yaml")
        try:
            with open(path) as f:
                spec = re.search(r'^\s*fadr-irig:\s*"([^"]*)"', f.read(), re.M).group(1)
        except (OSError, AttributeError):
            sys.exit("no fadr-irig in %s: set GNSS_IRIG (\"off\" for no model)" % path)
    if spec in ("", "off"):
        return None, "off"
    sp = importlib.util.spec_from_file_location("irigcode", os.path.join(GNSS_PY, "gnss_broker", "irigcode.py"))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod.from_spec(spec), spec


def irig_turn(model, utc0, first, K, L, fs, fc):
    """[K] the phasors that take the time code out of the K records of L samples that begin at sample `first`:
    the broker's fleet carrier does the same to each record (fleetadr._irig_rot)."""
    u0 = int(math.floor(utc0))
    out, n_s = np.empty(K, complex), int(round(fs))
    for k in range(K):
        sec, rem = divmod(int(first) + k * L, n_s)
        t = (utc0 - u0) + rem / fs
        out[k] = model.phasor(t, t + L / fs, fc, u0 + sec)  # NOT conjugated: Z turns the other way than the broker's prompt
    return out


# ---- the estimator -------------------------------------------------------------------------------------------------
def _peak(z, idx, K):
    """(height, frequency in cycles per record place) of the FFT peak of records z at places idx of K."""
    g = np.zeros(K, complex)
    g[idx] = z
    F = np.abs(np.fft.fft(g, NFFT))
    j = int(np.argmax(F))
    return F[j], (j if j < NFFT // 2 else j - NFFT) / NFFT


def _wrap(x):
    return (x + 0.5) % 1.0 - 0.5


def fit_series(z, w, t, idx, K, dt, rates, m, f_near):
    """A quadratic through the phase of a series. z: records whose phase is m times the wanted one (m = 2: squares),
    weights w, times t [s], places idx of K, spacing dt. rates: [Hz/s] of the wanted phase to try.
    f_near(rate) -> [Hz] where the frequency is expected: records 10.5 ms apart cannot tell f from f + 95.4 Hz
    (47.7 Hz for the squares), and a LEO's carrier moves by more than that from the row's tone within a window, so
    the FFT's frequency is moved by whole steps of that to the one next to f_near.
    -> (c [3] cycles, highest power first; rms [cycle] of the records about it, in the wanted phase)"""
    best = None
    for r in rates:
        zr = z * np.exp(-1j * np.pi * m * r * t * t)
        h, f = _peak(zr, idx, K)
        if best is None or h > best[0]:
            best = (h, f, r, zr)
    _, f, r, zr = best
    f0 = f / dt / m  # Hz of the wanted phase
    f0 += np.round((f_near(r) - f0) * dt * m) / (dt * m)
    y = zr * np.exp(-2j * np.pi * m * f0 * (t - t[0]))
    # through sums of BLOCK records: unwrapped plainly, a first quadratic
    cut = np.array_split(np.arange(len(y)), max(len(y) // BLOCK, 1))
    yb = np.array([(y[c] * w[c]).sum() for c in cut])
    tb = np.array([(t[c] * w[c]).sum() / w[c].sum() for c in cut])
    pb = np.unwrap(np.angle(yb)) / (2 * np.pi)
    deg = min(2, len(tb) - 1)
    p = np.zeros(3)
    p[2 - deg:] = np.polyfit(tb, pb, deg, w=np.abs(yb) / np.abs(yb).max()) if deg > 0 else [pb[0]]
    # two rounds on the single records, about the fit so far (no unwrapping needed). A QUADRATIC, not a cubic: a
    # LEO's range has a third derivative (up to 0.03 cycle at a window's ends), but a cubic per window joins the
    # windows worse (06Z of 12-23: a step misses by 0.0072 cycle robust with it, 0.0055 without; connect() below
    # allows for the third derivative from the change of the rate).
    for _ in range(2):
        res = _wrap(np.angle(y) / (2 * np.pi) - np.polyval(p, t))
        ok = np.abs(res) < 0.3
        if ok.sum() >= 12:
            p = p + np.polyfit(t[ok], res[ok], 2, w=w[ok])
    res = _wrap(np.angle(y) / (2 * np.pi) - np.polyval(p, t)) / m
    rms = float(np.sqrt((w * w * res * res).sum() / (w * w).sum()))
    return np.array([p[0] / m + 0.5 * r, p[1] / m + f0, p[2] / m - f0 * t[0]]), rms


def channel_means(W, have, c, t, m):
    """Every channel turned by the quadratic c and averaged over the window: (mean [J, C], error^2 of it, usable).
    m = 2: from the squares, brought back to the phase itself (half the angle, the branch next to the fit)."""
    V = W * np.exp(-2j * np.pi * np.polyval(c, t))[:, :, None]
    if m == 2:
        V = V * V / np.maximum(np.abs(V), 1e-300)
    V = np.where(have, V, 0)
    n = have.sum(1)
    mc = V.sum(1) / np.maximum(n, 1)
    vc = (np.abs(np.where(have, V - mc[:, None, :], 0)) ** 2).sum(1) / np.maximum(n * (n - 1), 1)
    if m == 2:
        mc, vc = np.abs(mc) * np.exp(0.5j * np.angle(mc)), vc / 4
    return mc, vc, (n >= 8) & (vc > 0)


def channel_line(mc, vc, use, df):
    """The line over the channels: m_c = a exp(2 pi i (phi0 + tau df_c)), weight 1 / error^2.
    -> (tau [s], SUM of m_c exp(-2 pi i tau df_c) / error^2, whether tau is at the search's edge)"""
    wgt = (mc[use] / vc[use])
    d = df[use]
    taus = np.arange(-TAU_MAX, TAU_MAX + TAU_STEP / 2, TAU_STEP)
    S = np.abs((wgt[None, :] * np.exp(-2j * np.pi * taus[:, None] * d[None, :])).sum(1))
    j = int(np.argmax(S))
    edge = j == 0 or j == len(taus) - 1
    tau = taus[j] if edge else taus[j] + 0.5 * (S[j - 1] - S[j + 1]) / (S[j - 1] - 2 * S[j] + S[j + 1]) * TAU_STEP
    return tau, (wgt * np.exp(-2j * np.pi * tau * d)).sum(), edge


def solve(z, zs, energy, freq, tone_sample, tone_phase, tone_freq, start, L, fs, rate0, turn=None):
    """One window of one satellite. z [J, K, C, 2] int16, zs [J, C], energy [J, C], freq [J, C] (NaN: none),
    tone_* [J], start (sample), L samples per record, rate0 [Hz/s] or NaN, turn(first sample of a row's records)
    -> [K] phasors that take the time code out. -> dict, or None with too little."""
    J, K, C, _ = z.shape
    Z = (z[..., 0].astype(float) + 1j * z[..., 1]) * zs[:, None, :]
    have = (z != 0).any(-1) & (energy > 0)[:, None, :]
    if have.sum() < 12:
        return None
    off = (tone_sample - L // 2 - start) % L
    nk = start + off[:, None] + L // 2 + L * np.arange(K, dtype=np.int64)[None, :]  # [J, K] middle sample of each record place
    r = int(np.argmax((energy * have.any(1)).sum(1)))
    # The phase is given at the MIDDLE OF A RECORD (number K/2 of the strongest row), not at the window's middle,
    # which is where two records meet: at a record's middle a frequency that is off by a step of 95.4 Hz (above)
    # leaves the phase as it is, between two records it would move it by half a cycle.
    n_mid = int(nk[r, K // 2])
    f_ref = LD(tone_freq[r])
    p_ref = (LD(tone_phase[r]) + f_ref * LD(n_mid - int(tone_sample[r])) / LD(fs)) % 1  # the reference line at n_mid
    psi = LD(1) * tone_phase[:, None] - p_ref + (tone_freq.astype(LD)[:, None] * (nk - tone_sample[:, None]).astype(LD) - f_ref * (nk - n_mid).astype(LD)) / LD(fs)
    W = Z * np.exp(2j * np.pi * np.asarray(psi % 1, float))[:, :, None]  # every record against the reference line
    if turn is not None:
        W = W * np.array([turn(int(start) + int(o)) for o in off])[:, :, None]
    t = (nk - n_mid) / fs  # [J, K] s from the middle
    dt = L / fs
    # 2a. a first quadratic from ONE channel, the strongest of the strongest row. The channels cannot be added yet:
    #     the slope over them is not known, and it reaches microseconds where the code loop is off.
    cr = int(np.argmax(energy[r] * have[r].any(0)))
    i0 = np.flatnonzero(have[r, :, cr])
    if len(i0) < K // 2:  # the phase is given at the window's middle: with under half the records it would be a guess
        return None
    w0, x0 = W[r, i0, cr], t[r][i0]
    sq0 = w0 * w0 / np.maximum(np.abs(w0), 1e-300)
    one = np.ones(len(i0))
    near = [rate0 + x for x in RATE_NEAR] if np.isfinite(rate0) else None
    tries = ([(w0, near, 1, 0), (sq0, near, 2, 1)] if near else []) + [(w0, RATE_WIDE, 1, 2), (sq0, RATE_WIDE, 2, 3)]
    t_tone = float(int(tone_sample[r]) - n_mid) / fs
    at_tone = lambda rate: -rate * t_tone  # noqa: E731  the reference line has the carrier's frequency at the tone's sample
    got = None
    for y, rates, m_, bits in tries:  # the first that holds one phase
        c_, rms_ = fit_series(y, one, x0, i0, K, dt, rates, m_, at_tone)
        if got is None or rms_ * m_ < got[1] * got[2]:
            got = (c_, rms_, m_, bits)
        if rms_ * m_ < BAD:
            break
    c, rms, m, mode = got
    nrec = len(i0)
    if rms * m >= BAD:
        mode |= 4
    else:
        # 2b. with the slope from that, all rows and channels added (weight 1 / error^2), and the quadratic again
        mc, vc, use = channel_means(W, have, c, t, m)
        if use.any():
            tau1, _, _ = channel_line(mc, vc, use, freq - (float(f_ref) + c[1]))
            main = np.flatnonzero(off == off[r])  # the rows that share the reference's record places
            wj = np.where(use, 1.0 / np.where(use, vc, 1.0), 0.0)[main]
            turn = np.exp(-2j * np.pi * m * tau1 * np.where(use, freq - (float(f_ref) + c[1]), 0.0))[main]
            Y = W[main] * W[main] / np.maximum(np.abs(W[main]), 1e-300) if m == 2 else W[main]
            ew = wj[:, None, :] * have[main]
            ek = ew.sum((0, 2))
            idx = np.flatnonzero(ek > 0.3 * ek.max())
            if len(idx) >= 12:
                y = (Y * turn[:, None, :] * ew).sum((0, 2))[idx] / ek[idx]
                c2, rms2 = fit_series(y, np.sqrt(ek[idx] / ek.max()), t[r][idx], idx, K, dt, [2 * c[0]], m, lambda rate: c[1])
                if rms2 * m < BAD:
                    c, rms, nrec = c2, rms2, len(idx)
    # 3. every channel turned by the quadratic and averaged over the window
    mc, vc, use = channel_means(W, have, c, t, m)
    if not use.any():
        return None
    # 4. the line over the channels, at the carrier
    f_car = float(f_ref) + c[1]
    df = freq - f_car
    tau, sm, edge = channel_line(mc, vc, use, df)
    if edge:
        mode |= 8
    #    a row that sits half a cycle from the line (its data symbols removed with the other sign): none is expected;
    #    if one is there beyond doubt (5 sigma) it is turned and counted
    rows_ = (np.where(use, mc / np.where(use, vc, 1.0), 0) * np.exp(-2j * np.pi * tau * np.where(use, df, 0.0))).sum(1)
    sgm = np.sqrt(np.where(use, 1.0 / np.where(use, vc, 1.0), 0).sum(1))
    sign = np.where(((rows_ * np.conj(sm)).real < 0) & (np.abs(rows_) > 5 * sgm) & (m == 1), -1.0, 1.0)
    if (sign < 0).any():
        sm = (sign * rows_).sum()
    sw = (1.0 / vc[use]).sum()
    phi0 = np.angle(sm) / (2 * np.pi)
    phi = float((p_ref + LD(c[2]) + LD(phi0)) % 1)
    # the single records against the fit: all rows and channels added with the slope taken out (weight 1 / error^2),
    # so that 1 is a record on the fit and its angle is the record's phase less the window's quadratic
    main = np.flatnonzero(off == off[r])
    ew = (np.where(use, 1.0 / np.where(use, vc, 1.0), 0.0) * sign[:, None])[main][:, None, :] * have[main]
    Y = W[main] * np.exp(-2j * np.pi * (np.polyval(c, t[main])[:, :, None] + (tau * np.where(use, df, 0.0))[main][:, None, :] + phi0))
    rk = (Y * Y / np.maximum(np.abs(Y), 1e-300) if m == 2 else Y)
    rkh = (rk * ew).sum(2)  # [row, K] the same per row (half)
    rwh = np.abs(ew).sum(2)
    rk = rkh.sum(0) / max(abs(sm), 1e-300)
    rw = rwh.sum(0) / sw
    return dict(n_mid=n_mid, phi=phi, freq=f_car, rate=2 * c[0], tau=tau, sig=float(np.sqrt(sw / 2) / max(abs(sm), 1e-300) / (2 * np.pi)),
                coh=float(abs(sm) / (np.abs(mc[use]) / vc[use]).sum()), rms=rms, snr=float(abs(sm) / np.sqrt(sw)), nrec=nrec, nhalf=J, nchan=int(use.sum()), mode=mode,
                use=use, mc=mc * sign[:, None] * np.exp(-2j * np.pi * phi0), vc=vc, sign=sign, ref=r, rk=rk, rw=rw, first=int(start) + int(off[r]),
                rkh=rkh, rwh=rwh, main=main, squares=m == 2)


def connect(n_mid, fs, phi, freq, rate, period=1.0, gap_s=3.5):
    """Joins the windows of ONE satellite (sorted by n_mid) into a phase without wraps.
    The step from a window to the next, 2h apart: h (f1 + f2) + (13/30) h^2 (r1 - r2). Each window's quadratic is
    taken half way to the other; a third derivative j of the phase, which the quadratics lack, makes each fitted
    frequency read high by (3/20) (j/6) (2h)^2, so of its part (j/6) h^3 only 2/5 is left to add, and j itself is
    (r2 - r1) / 2h: together that turns the plain 1/2 into 13/30 (06Z of 12-23: a step misses by 0.0055 cycle robust
    with 13/30, 0.0082 with 1/2, 0.0106 with 1/3). period 0.5 where the common sign is not known.
    -> (phase [cycle], arc [number, a new one after a gap or a miss over period / 4],
        miss [cycle] of each step, NaN at the start of an arc)"""
    out, arc, miss = np.array(phi, float), np.zeros(len(phi), int), np.full(len(phi), np.nan)
    for i in range(1, len(phi)):
        h = 0.5 * float(n_mid[i] - n_mid[i - 1]) / fs
        pred = out[i - 1] + h * (freq[i - 1] + freq[i]) + (13.0 / 30.0) * h * h * (float(rate[i - 1]) - float(rate[i]))
        e = (phi[i] - pred + period / 2) % period - period / 2
        if 2 * h > gap_s or abs(e) > period / 4:
            arc[i] = arc[i - 1] + 1
            continue
        arc[i], miss[i], out[i] = arc[i - 1], e, pred + e
    return out, arc, miss


# ---- the rows of an hour -------------------------------------------------------------------------------------------
def gather(files, chain, t0, t1, keep=None):
    """The rows with phase of one chain with t0 <= start < t1, flags 0 and a direction, by (K, L, fs):
    {(K, L, fs): dict of arrays, z padded to the widest half}, the band (freq ids), the element models."""
    parts_, halves, refs = {}, [], dict()
    for f in files:
        refs.update(f.refs)
        for src, parts, rows in f.blocks:
            s = f.sources[src]
            if s["chain"] != chain or not parts & rr.PHASE or (keep is not None and not keep(s["node"].decode(), int(s["half"]))):
                continue
            sr = float(s["sample_rate"])
            t = float(s["utc0"]) + rows["start"] / sr
            m = np.flatnonzero((t >= t0) & (t < t1) & (rows["flags"] == 0) & (rows["catnum"] > 0))
            if not len(m):
                continue
            n = int(s["n_chan"])
            hk = (s["node"].decode(), int(s["half"]), tuple(int(x) for x in s["freq_id"][:n]), float(s["utc0"]), float(s["fft_len"]))
            if hk not in halves:
                halves.append(hk)
            d = {x: np.asarray(rows[x][m]) for x in ("start", "tone_sample", "tone_phase", "tone_freq", "u", "catnum", "prn", "ref_id", "pos_id",
                                                     "n_fresh", "n_repin", "n_unwiped", "energy", "z_scale", "z")}
            d["hid"] = np.full(len(m), halves.index(hk))
            key = (d["z"].shape[1], rr.record_samples(s), sr)
            parts_.setdefault(key, []).append(d)
    band = sorted({f for h in halves for f in h[2]})
    out = {}
    for key, ds in parts_.items():
        C = max(d["z"].shape[2] for d in ds)
        for d in ds:
            c = d["z"].shape[2]
            if c < C:
                d["z"] = np.concatenate([d["z"], np.zeros(d["z"].shape[:2] + (C - c, 2), d["z"].dtype)], 2)
                for x in ("energy", "z_scale"):
                    d[x] = np.concatenate([d[x], np.zeros((len(d[x]), C - c))], 1)
        e = {x: np.concatenate([d[x] for d in ds]) for x in ds[0]}
        e["freq"] = np.full((len(halves), C), np.nan)
        e["cidx"] = np.full((len(halves), C), -1)
        for i, h in enumerate(halves):
            e["freq"][i, : len(h[2])] = np.array(h[2]) * key[2] / h[4]
            e["cidx"][i, : len(h[2])] = [band.index(x) for x in h[2]]
        e["utc0"] = np.array([h[3] for h in halves])
        out[key] = e
    return out, band, refs, ["%s/%d" % (h[0], h[1]) for h in halves]


def tone_rates(e, fs, win_s):
    """[row] Hz/s: the rate of the replica's frequency from the windows before and after, same half and satellite."""
    o = np.lexsort([e["tone_sample"], e["prn"], e["catnum"], e["hid"]])
    ts, tf = e["tone_sample"][o] / fs, e["tone_freq"][o]
    same = (e["hid"][o][1:] == e["hid"][o][:-1]) & (e["catnum"][o][1:] == e["catnum"][o][:-1]) & (e["prn"][o][1:] == e["prn"][o][:-1])
    gap = np.diff(ts)
    d = np.where(same & (gap > 0.2 * win_s) & (gap < 2.5 * win_s), np.diff(tf) / np.where(gap > 0, gap, 1), np.nan)
    both = np.stack([np.r_[np.nan, d], np.r_[d, np.nan]])
    rate = np.full(len(o), np.nan)
    ok = np.isfinite(both).any(0)
    rate[ok] = np.nanmean(both[:, ok], 0)
    out = np.empty(len(o))
    out[o] = rate
    return out


def series(files, chain, t0, t1, point, keep=None, irig=None):
    """-> (dict of columns, zc [row, band], vc [row, band], band, refs, rows read, halves' names).
    keep(node, half): the halves to use (all without it). irig: the time-code model, None for none."""
    import gnss_rec_cplx as rc

    batches, band, refs, hnames = gather(files, chain, t0, t1, keep)
    names = sorted(set(hnames))
    bit = np.array([names.index(x) for x in hnames])  # a half's place in the sorted names, by gather's number
    rows, zcs, vcs, nread = [], [], [], 0
    clk = {}  # (utc0, first sample, K, L, fs) -> the records' common phase: see clock_add()
    for (K, L, fs), e in batches.items():
        nread += len(e["start"])
        fe = np.round(e["utc0"]).astype(np.int64)[e["hid"]]
        kind = np.zeros(len(fe), np.int64)  # as in gnss_rec_cplx.py: 1 would be flag 8, and such rows have no phase
        # halves join on the UTC of sample 0 to 1 ms and the window's first sample (the stream's rule)
        key = np.stack([e["catnum"].astype(np.int64), e["prn"].astype(np.int64), kind, fe, e["ref_id"].astype(np.int64), e["pos_id"].astype(np.int64),
                        e["start"].astype(np.int64), np.round(e["utc0"] * 1000).astype(np.int64)[e["hid"]]], 1)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind="stable")
        st = np.r_[np.flatnonzero(np.r_[True, np.diff(inv[o]) > 0]), len(o)]
        rate0 = tone_rates(e, fs, K * L / fs)
        fc, turns = float(np.median(e["tone_freq"])), {}  # the time code's phasors, the same for all satellites of a window

        def turn_of(u0):
            def f(first):
                if (u0, first) not in turns:
                    turns[u0, first] = irig_turn(irig, u0, first, K, L, fs, fc)
                return turns[u0, first]
            return f

        for a, b in zip(st[:-1], st[1:]):
            i = o[a:b]
            r0 = rate0[i]
            got = solve(e["z"][i], e["z_scale"][i], e["energy"][i], e["freq"][e["hid"][i]], e["tone_sample"][i].astype(np.int64), e["tone_phase"][i],
                        e["tone_freq"][i], int(e["start"][i[0]]), L, fs, float(np.median(r0[np.isfinite(r0)])) if np.isfinite(r0).any() else np.nan,
                        None if irig is None else turn_of(float(e["utc0"][e["hid"][i[0]]])))
            if got is None:
                continue
            k = key[i[0]]
            u = e["u"][i].mean(0)
            utc0 = float(e["utc0"][e["hid"][i[0]]])
            hb = bit[e["hid"][i]]
            got.update(catnum=k[0], prn=k[1], kind=k[2], fe_utc0=k[3], ref_id=k[4], pos_id=k[5], utc0=utc0, fs=fs, t=utc0 + got["n_mid"] / fs,
                       ref_half=int(hb[got["ref"]]), flip=int(sum({1 << int(x) for x in hb[got["sign"] < 0]})), halves=int(sum({1 << int(x) for x in hb})),
                       n_fresh=int(e["n_fresh"][i].sum()), n_repin=int(e["n_repin"][i].sum()), u=u / max(np.linalg.norm(u), 1e-30))
            zc, vc = np.zeros(len(band), complex), np.zeros(len(band))
            ci = e["cidx"][e["hid"][i]]
            for jj, cc in zip(*np.nonzero(got["use"])):  # a channel twice (a window split by a restart): by their errors
                b_ = ci[jj, cc]
                w0, w1 = (1.0 / vc[b_] if vc[b_] > 0 else 0.0), 1.0 / got["vc"][jj, cc]
                zc[b_] = (zc[b_] * w0 + got["mc"][jj, cc] * w1) / (w0 + w1)
                vc[b_] = 1.0 / (w0 + w1)
            rows.append(got)
            clock_add(clk, (utc0, got["first"], K, L, fs), got, hb, len(names),
                      None if irig is None else turn_of(utc0)(got["first"]), fc)
            zcs.append(zc.astype(np.complex64))
            vcs.append(vc.astype(np.float32))
    if not rows:
        return None, None, None, band, refs, nread, names, None
    col = {x: np.array([r[x] for r in rows], dt) for x, dt in FIELDS if x != "bore_deg"}
    col["u"] = np.array([r["u"] for r in rows], np.float32)
    col["bore_deg"] = rc.bore(col["u"].astype(float), point)
    o = np.lexsort([col[x] for x in reversed(KEYS)])
    return {x: v[o] for x, v in col.items()}, np.array(zcs)[o], np.array(vcs)[o], band, refs, nread, names, clock_table(clk, names)


# ---- the time base at the records' cadence ---------------------------------------------------------------------------
TE_SLOPE, TE_MODE = 2e-7, 0  # a satellite goes in while its window fits plainly and its code is within 200 ns


def clock_add(clk, key, got, hb, nh, turn, fc):
    """Adds one satellite's window to the common phase of its records. A record's phasor against its own satellite's
    quadratic (1 = on the fit) is added over the satellites with the square of the window's amplitude / error as
    weight; the same per half."""
    if got["mode"] != TE_MODE or abs(got["tau"]) > TE_SLOPE:
        return
    K = len(got["rk"])
    e = clk.setdefault(key, dict(z=np.zeros(K, complex), w=np.zeros(K), n=np.zeros(K, np.int16), sats=[], turn=turn, fc=fc))
    w = got["snr"] ** 2
    ok = got["rw"] > 0.5 * got["rw"].max()
    zk = np.where(ok, got["rk"] / np.maximum(got["rw"], 1e-300), 0)
    e["z"] += w * zk
    e["w"] += np.where(ok, w, 0)
    e["n"] += ok
    e["sats"].append((w, ok, np.angle(zk) / (2 * np.pi)))  # each satellite's own value, for the scatter between them


def clock_table(clk, names):
    """-> dict of arrays, one row per window, sorted by time; None without any.
    resid_ps [window, record]: the delay of the time base that the broker's time-code model leaves, picoseconds: minus
    the common phase / the carrier. model_ps: the model's own delay for the record (0 with the model off).
    The time base's delay at a record is model_ps + resid_ps."""
    if not clk:
        return None
    keys = sorted(clk, key=lambda k: (k[0] + k[1] / k[4]))
    K = max(k[2] for k in keys)
    n = len(keys)
    out = dict(first=np.zeros(n, np.int64), utc0=np.zeros(n), fs=np.zeros(n), rec=np.zeros(n, np.int64), fc=np.zeros(n),
               resid_ps=np.full((n, K), np.nan, np.float32), model_ps=np.zeros((n, K), np.float32), nsat=np.zeros((n, K), np.int16),
               weight=np.zeros((n, K), np.float32), err_ps=np.full((n, K), np.nan, np.float32))
    for i, k in enumerate(keys):
        e = clk[k]
        kk = k[2]
        out["first"][i], out["utc0"][i], out["fs"][i], out["rec"][i], out["fc"][i] = k[1], k[0], k[4], k[3], e["fc"]
        ok = e["w"] > 0
        out["resid_ps"][i, :kk] = np.where(ok, -np.angle(e["z"]) / (2 * np.pi) / e["fc"] * 1e12, np.nan)
        if e["turn"] is not None:
            out["model_ps"][i, :kk] = np.angle(e["turn"]) / (2 * np.pi) / e["fc"] * 1e12
        out["nsat"][i, :kk], out["weight"][i, :kk] = e["n"], e["w"]
        # the error of the mean from the scatter BETWEEN the satellites (their own phase noise is most of it, and it is
        # the same in every GPU half, so the halves' scatter would not show it): weighted, with the count's correction
        mean = np.angle(e["z"]) / (2 * np.pi)
        sw, sw2, ss = np.zeros(kk), np.zeros(kk), np.zeros(kk)
        for w, okk, ph in e["sats"]:
            d = np.where(okk, (ph - mean + 0.5) % 1.0 - 0.5, 0.0)
            sw += np.where(okk, w, 0); sw2 += np.where(okk, w * w, 0); ss += w * d * d
        nn = e["n"].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = ss / sw * nn / np.maximum(nn - 1, 1)  # of one satellite
            err = np.sqrt(var * sw2) / sw               # of the weighted mean
        out["err_ps"][i, :kk] = np.where(nn >= 2, err / e["fc"] * 1e12, np.nan)
    return out


def write_clock(g, clock, names):
    cg = g.create_group("time_error")
    cg.attrs["halves"] = names
    cg.attrs["note"] = TE_NOTE
    for x, v in clock.items():
        cg.create_dataset(x, data=v, **ZIP)


TE_NOTE = """The delay of CHORD's time base at every 10.5-ms record, from the carrier phase common to the satellites in view.
One row per 1-s window, 96 records each. Record k of a row begins at sample first + k * rec and lasts rec samples; its
UTC is utc0 + (first + k * rec) / fs (form it in parts: a float64 unix time is good to 0.24 us).
  model_ps   the broker's model of the observatory time code's pull on the sampling (irigcode.py; attribute `irig` of
             the file): how late the samples of this record are, picoseconds.
  resid_ps   what the model leaves, picoseconds, from the satellites: minus (the phase common to them) / carrier.
  The delay of the time base at the record is model_ps + resid_ps. Use resid_ps alone to judge the model.
  nsat, weight   satellites in the mean and the sum of their weights (window amplitude / error, squared).
  err_ps     the error of resid_ps, from the scatter BETWEEN the satellites of the record (NaN with one satellite).
             The time base is one for all GPU halves (they process the same samples), so no value per half is kept;
             and the halves' scatter would not show the error, most of which is each satellite's own phase noise.
WHAT IT IS NOT. Every satellite's records are taken against that satellite's own quadratic over the window, so resid_ps
has no mean, no slope and no curvature within a window: it holds what is faster than about a second. Slower changes of
the time base are in the windows' own phases (group series) together with the orbits and the satellites' clocks.
It gives changes, not the offset of the time base. It exists only while satellites of this signal are tracked; with
few satellites a record's value is one satellite's own phase noise (about 6 ps rms each at 1202 MHz).
A satellite goes in only where its window fits plainly (mode 0) and its code is within 200 ns."""


# ---- what the maps should leave out ------------------------------------------------------------------------------------
LO_FAR, LO_NOFIT, LO_GAP, LO_MIN = 1.0e-7, 0.5, 20.0, 10


def leave_out(col):
    """Stretches of a satellite that a map should not use, from the series itself: [(catnum, prn, t0, t1, kind, n,
    value)], sorted by satellite and time; t0, t1 unix s of the first and last window.
      kind 1  the code is far off: the slope over the channels is more than 100 ns from the hour's median over all
              satellites, for 10 windows or more (holes under 20 s joined); value = the slope furthest out [s].
              The carrier still fits there, but the node's own sums over channels do not hold.
      kind 2  the records hold no phase: over half the windows of a pass (holes under 60 s joined, 20 windows or
              more) have no fit; value = that share. Such a pass adds only noise to the complex sums."""
    t, cat, prn, tau, mode = col["t"], col["catnum"], col["prn"], col["tau"].astype(float), col["mode"]
    fit = (mode & 4) == 0
    hr = (t // 3600).astype(np.int64)
    med = {h: np.median(tau[fit & (hr == h)]) for h in np.unique(hr[fit])}
    far = fit & (np.abs(tau - np.array([med.get(h, np.nan) for h in hr])) > LO_FAR)
    out = []
    for c in np.unique(cat):
        k = np.flatnonzero(cat == c)
        k = k[np.argsort(t[k])]
        f = k[far[k]]
        if len(f):
            for r in np.split(f, np.flatnonzero(np.diff(t[f]) > LO_GAP) + 1):
                if len(r) >= LO_MIN:
                    out.append((int(c), int(prn[r[0]]), float(t[r[0]]), float(t[r[-1]]), 1, len(r), float(tau[r][np.argmax(np.abs(tau[r] - med[hr[r[0]]]))])))
        for r in np.split(k, np.flatnonzero(np.diff(t[k]) > 60.0) + 1):
            if len(r) >= 20 and (~fit[r]).mean() > LO_NOFIT:
                out.append((int(c), int(prn[r[0]]), float(t[r[0]]), float(t[r[-1]]), 2, len(r), float((~fit[r]).mean())))
    return sorted(out, key=lambda x: (x[0], x[2], x[4]))


def write_leave_out(g, rows):
    lg = g.create_group("leave_out")
    lg.attrs["note"] = leave_out.__doc__
    for j, (name, dt) in enumerate((("catnum", "i8"), ("prn", "i4"), ("t0", "f8"), ("t1", "f8"), ("kind", "i1"), ("n", "i4"), ("value", "f8"))):
        lg[name] = np.array([r[j] for r in rows], dt)


def write_series(g, col, zc, vc, band, refs, names):
    sg = g.create_group("series")
    sg.attrs["halves"] = names
    for x, v in col.items():
        sg.create_dataset(x, data=v, **ZIP)
    sg.create_dataset("zc", data=zc, chunks=(min(len(zc), 4096), zc.shape[1]), **ZIP)
    sg.create_dataset("vc", data=vc, chunks=(min(len(vc), 4096), vc.shape[1]), **ZIP)
    sg["freq_id"] = np.array(band, np.int64)
    rg = g.create_group("ref")
    for rid, (name, gg) in refs.items():
        r = rg.create_group(str(int(rid)))
        r["g"] = np.asarray(gg, np.complex64)
        r.attrs["model_key"] = name if isinstance(name, str) else name.decode()


def piece(paths, t0, t1, out, signal=None, label=""):
    """The piece of the rows with t0 <= start < t1 (unix s) of some files."""
    import gnss_rec_cplx as rc

    T = time.time()
    files = rr.read(paths)
    chains = sorted({s["chain"] for f in files for s in f.sources if s["chain"]})
    point = rc.pointing_at(t0)
    irig, spec = irig_model()
    with h5py.File(out, "w") as h:
        h.attrs.update(product="rec_phase", version=VERSION, hour=label, t0=t0, t1=t1, files=[os.path.basename(f.path) for f in files],
                       problems=[f.path + ": " + f.problem for f in files if f.problem] or ["none"], note=__doc__, irig=spec, **rc.point_attrs(point))
        for c in chains:
            if signal and c.decode() not in signal:
                continue
            col, zc, vc, band, refs, nread, names, clock = series(files, c, t0, t1, point, irig=irig)
            g = h.create_group(c.decode())
            g.attrs.update(rows=nread, windows=0 if col is None else len(col["phi"]))
            if col is not None:
                write_series(g, col, zc, vc, band, refs, names)
                write_leave_out(g, leave_out(col))
            if clock is not None:
                write_clock(g, clock, names)
            print("%s %s: %d rows with phase, %d windows, %d without a fit, %.0f s" % (
                label, c.decode(), nread, 0 if col is None else len(col["phi"]), 0 if col is None else int((col["mode"] & 4 > 0).sum()), time.time() - T), flush=True)


def hour(a):
    t0 = calendar.timegm(time.strptime(a.hour, "%Y-%m-%dT%H"))
    piece(a.files, t0, t0 + 3600, a.out, a.signal, a.hour)


def add(a):
    """The pieces' windows in one file, sorted. Pieces of another version or pointing are refused."""
    P = [h5py.File(p, "r") for p in a.files]
    same = lambda p: (int(p.attrs["version"]), str(p.attrs["irig"]), "%.4f %.4f" % (float(p.attrs["pointing_az"]), float(p.attrs["pointing_el"])))  # noqa: E731
    odd = [f for f, p in zip(a.files, P) if same(p) != same(P[0])]
    if odd:
        sys.exit("rec_phase --add: %s differ(s) from %s in version, time-code model or pointing; nothing written" % (", ".join(odd), a.files[0]))
    with h5py.File(a.out, "w") as o:
        o.attrs.update({k: v for k, v in P[0].attrs.items() if k not in ("hour", "t0", "t1", "files", "problems")})
        o.attrs.update(pieces=[str(p.attrs["hour"]) for p in P], t0=min(float(p.attrs["t0"]) for p in P), t1=max(float(p.attrs["t1"]) for p in P),
                       problems=sorted({x for p in P for x in p.attrs["problems"]}))
        for sig in sorted({s for p in P for s in p}):
            S = [p[sig] for p in P if sig in p and "series" in p[sig]]
            g = o.create_group(sig)
            g.attrs.update(rows=sum(int(p[sig].attrs["rows"]) for p in P if sig in p), windows=sum(len(s["series"]["phi"]) for s in S))
            if not S:
                continue
            band = sorted({int(f) for s in S for f in s["series"]["freq_id"][:]})
            names = sorted({str(x) for s in S for x in s["series"].attrs["halves"]})
            col = {x: np.concatenate([s["series"][x][:] for s in S]) for x in [f for f, _ in FIELDS] + ["u"]}
            at = 0
            for s in S:  # the halves' bits in the day's list of names
                old = [names.index(str(x)) for x in s["series"].attrs["halves"]]
                m = len(s["series"]["phi"])
                for x in ("flip", "halves"):
                    v = col[x][at: at + m]
                    col[x][at: at + m] = sum(((v >> i) & 1) << j for i, j in enumerate(old))
                col["ref_half"][at: at + m] = np.array(old, col["ref_half"].dtype)[col["ref_half"][at: at + m]]
                at += m
            n = len(col["phi"])
            zc, vc, at = np.zeros((n, len(band)), np.complex64), np.zeros((n, len(band)), np.float32), 0
            for s in S:
                ci = [band.index(int(f)) for f in s["series"]["freq_id"][:]]
                m = len(s["series"]["phi"])
                zc[at: at + m, ci], vc[at: at + m, ci] = s["series"]["zc"][:], s["series"]["vc"][:]
                at += m
            od = np.lexsort([col[x] for x in reversed(KEYS)])
            refs = {}
            for s in S:
                for rid in s["ref"]:
                    refs[int(rid)] = (s["ref"][rid].attrs["model_key"], s["ref"][rid]["g"][:])
            write_series(g, {x: v[od] for x, v in col.items()}, zc[od], vc[od], band, refs, names)
            write_leave_out(g, leave_out({x: v[od] for x, v in col.items()}))
            T = [s.parent["time_error"] for s in [x_["series"] for x_ in S] if "time_error" in s.parent]
            if T:  # the time-error rows: one after the other
                K_ = max(t_["resid_ps"].shape[1] for t_ in T)
                ck = {}
                for x in ("first", "utc0", "fs", "rec", "fc"):
                    ck[x] = np.concatenate([t_[x][:] for t_ in T])
                for x, fill in (("resid_ps", np.nan), ("err_ps", np.nan), ("model_ps", 0.0), ("nsat", 0), ("weight", 0.0)):
                    ck[x] = np.concatenate([np.pad(t_[x][:].astype(float), ((0, 0), (0, K_ - t_[x].shape[1])), constant_values=fill) for t_ in T]).astype(T[0][x].dtype)
                ot = np.argsort(ck["utc0"] + ck["first"] / ck["fs"], kind="stable")
                write_clock(g, {x: v[ot] for x, v in ck.items()}, names)
            print("%s: %d windows from %d pieces" % (sig, n, len(S)), flush=True)
    for p in P:
        p.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hour")
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", action="append")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.add:
        add(a)
    elif a.hour:
        hour(a)
    else:
        ap.error("--hour or --add")


if __name__ == "__main__":
    main()
