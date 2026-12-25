#!/usr/bin/env python3
"""clock_fig.py CLOCK_ROWS.npz PHASE_FILE|- OUT.png: CHORD's clock against GNSS time over one UTC day, each constellation by
itself, and how far single satellites are from the common clock.

The clock of a constellation, per 10 s: the changes from the carrier (median over its satellites of the step between two
bins, same arc), the level from the code (median over the satellites), the two joined by a running median over half an
hour. The common clock is the median of the MEO constellations. GuoWang satellites differ from each other by about 10 ns
(their broadcast clocks and code delays), so there one constant per satellite is taken out first.
The level holds CHORD's own receive delay: changes count, not the zero."""
import sys, time, numpy as np
from common import *

CH = [
    ("gps_l5", "GPS L5", "#1f6fb4"),
    ("gal_e5a", "Galileo E5a", "#c8552b"),
    ("bds_b2a", "BeiDou B2a", "#2a8f5c"),
    ("glo_l3oc", "GLONASS L3OC", "#7a4fb0"),
    ("gw_1202", "GuoWang 1202", "#a87a00"),
]
NS = 0.299792458  # m per ns
EL, NB, HALF = 15.0, 8640, 90
mad = lambda x: 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))


def by_bin(b, y, nmin, f=np.median):
    """f of y per 10-s bin where at least nmin satellites are there."""
    m = np.full(NB, np.nan)
    o = np.argsort(b, kind="stable")
    u, s, n = np.unique(b[o], return_index=True, return_counts=True)
    for uu, ss, nn in zip(u, s, n):
        if nn >= nmin:
            m[uu] = f(y[o][ss : ss + nn])
    return m


def smooth(x, half):
    """Running median over +- half bins, nan where fewer than a tenth of them are there."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - half) : i + half + 1]
        w = w[np.isfinite(w)]
        if len(w) > half / 5:
            out[i] = np.median(w)
    return out


def steps(sat, arc, t, y, b):
    """(bin of the earlier, step per 10 s) between a satellite's neighbouring bins on one carrier arc."""
    o = np.lexsort((t, sat))
    i, j = o[:-1], o[1:]
    k = (sat[i] == sat[j]) & (arc[i] == arc[j]) & (b[j] - b[i] == 1)
    i, j = i[k], j[k]
    return b[i], (y[j] - y[i]) / (t[j] - t[i]) * 10.0


def clock(z, c):
    """One constellation's clock and its satellites' code residuals."""
    g = lambda k: z[c + "/" + k]
    k = g("el") > EL
    b, sat, code = g("bin")[k].astype(int), g("sat")[k], g("code")[k] / NS
    if c.startswith("gw"):
        for _ in range(
            3
        ):  # one constant per satellite about the constellation's median
            m = by_bin(b, code, 3)
            r = code - m[b]
            for s in np.unique(sat):
                q = sat == s
                v = np.nanmedian(r[q])
                code[q] -= v if np.isfinite(v) else 0.0
    med = by_bin(b, code, 3)
    bi, st = steps(sat, g("arc")[k], g("tcarr")[k], g("carr")[k] / NS, b)
    d = by_bin(bi, st, 3)
    c0 = np.r_[0.0, np.cumsum(np.nan_to_num(d))[:-1]]
    # a gap of the carrier leaves an unknown step: the level is found again after it
    seg = np.r_[0, np.cumsum(~np.isfinite(d))[:-1]]
    y = np.full(NB, np.nan)
    for s in np.unique(seg):
        q = np.flatnonzero(seg == s)
        if len(q) >= 6:
            y[q] = c0[q] + smooth(med[q] - c0[q], HALF)
    return y, d, b, sat, code, g("el")[k]


def change(y, lags):
    """rms of the change over each lag (bins), robust."""
    out = []
    for L in lags:
        d = y[L:] - y[:-L]
        out.append(mad(d) if np.isfinite(d).sum() > 200 else np.nan)
    return np.array(out)


def fast_change(z, taus):
    """rms change of the clock over 1 to 8 s, from every row of the first chain."""
    t, sat, y, arc = (z["fast/" + k] for k in ("t", "sat", "carr", "arc"))
    t0 = float(z["t0"])
    e = np.round((t - t0) * 5).astype(np.int64)  # rows of one pass share their time
    out = []
    o = np.lexsort((t, sat))
    t, sat, y, arc, e = t[o], sat[o], y[o] / NS, arc[o], e[o]
    for tau in taus:
        sep = np.flatnonzero(np.r_[True, sat[1:] != sat[:-1], True])
        E, D = [], []
        for a, b in zip(sep[:-1], sep[1:]):
            j = a + np.searchsorted(t[a:b], t[a:b] + tau - 0.6)
            i = np.arange(a, b)
            ok = j < b
            i, j = i[ok], j[ok]
            ok = (np.abs(t[j] - t[i] - tau) < 0.6) & (arc[i] == arc[j])
            E.append(e[i[ok]])
            D.append((y[j[ok]] - y[i[ok]]) * tau / (t[j[ok]] - t[i[ok]]))
        E, D = np.concatenate(E), np.concatenate(D)
        o = np.argsort(E, kind="stable")
        u, s, n = np.unique(E[o], return_index=True, return_counts=True)
        m = np.array([np.median(D[o][x : x + k]) for x, k in zip(s, n) if k >= 4])
        out.append(mad(m) if len(m) > 200 else np.nan)
    return np.array(out)


def records(path):
    """(lags s, rms change ns with the time code, without it) from the 10.5-ms records of the phase day file."""
    pace = Pace()
    with pace.open(path) as f:
        g = f[[k for k in f if "time_error" in f[k]][0] + "/time_error"]
        res, mod = read(g["resid_ps"], pace), read(g["model_ps"], pace)
        ns = read(g["nsat"], pace)
        dt = float(np.median(g["rec"][:] / g["fs"][:]))
    ok = np.isfinite(res).all(1) & np.isfinite(mod).all(1) & (np.median(ns, 1) >= 4)
    res, mod = res[ok].astype(float), mod[ok].astype(float)
    L = np.array([1, 2, 4, 8, 16])
    f = lambda v: np.array(
        [np.sqrt(np.mean((v[:, k:] - v[:, :-k]) ** 2)) / 1e3 for k in L]
    )
    return L * dt, f(res + mod), f(res)


def main():
    src, phase, out = sys.argv[1:4]
    z = np.load(src)
    day = time.strftime("%Y-%m-%d", time.gmtime(float(z["t0"])))
    hr = (np.arange(NB) + 0.5) / 360
    R = {c: clock(z, c) for c, _, _ in CH if c + "/t" in z.files}
    meo = [c for c in R if c != "gw_1202"]
    # the common clock: the mean carrier step of the MEO constellations, levelled on the median of their clocks
    lev = {c: np.nanmedian(R[c][0] - R[meo[0]][0]) for c in R}
    Y = np.array([R[c][0] - lev[c] for c in meo])
    with np.errstate(all="ignore"):
        com = np.nanmedian(Y, 0)
    zero = np.nanmedian(com)
    big = np.flatnonzero(np.abs(np.nan_to_num(np.diff(com))) > 30)

    fig = plt.figure(figsize=(11.5, 11.2))
    gs = fig.add_gridspec(
        4,
        len(CH),
        hspace=0.5,
        wspace=0.12,
        height_ratios=[1.35, 0.8, 0.75, 1.05],
        top=0.895,
        left=0.07,
        right=0.97,
        bottom=0.05,
    )
    a = fig.add_subplot(gs[0, :])
    span = np.nanpercentile(com, 99.5) - np.nanpercentile(com, 0.5)
    off = max(20.0, 0.45 * span)
    for i, (c, lab, col) in enumerate(CH):
        if c not in R:
            continue
        a.plot(hr, R[c][0] - lev[c] - zero - i * off, color=col, lw=1.0)
        a.text(24.1, -i * off, lab, color=INK, fontsize=8, va="center")
    a.set_xlim(0, 24)
    a.set_xticks(range(0, 25, 3))
    a.set_ylabel("ns, one line below the other")
    a.set_xlabel("UTC hour")
    a.grid(color=GRID, lw=0.5)
    a.set_title(
        "CHORD's clock minus GNSS time, each constellation by itself (lines %d ns apart)"
        % off,
        loc="left",
    )
    a.set_xlim(0, 26.6)
    notes = []
    for i, (c, lab, col) in enumerate(CH):
        b = fig.add_subplot(gs[1, i])
        b.grid(color=GRID, lw=0.5)
        b.set_title(lab, fontsize=9, loc="left")
        b.set_ylim(-22, 22)
        b.set_xlim(0, 24)
        b.set_xticks(range(0, 25, 6))
        b.set_xlabel("UTC hour")
        if i:
            b.set_yticklabels([])
        else:
            b.set_ylabel("ns from the common clock")
        if c not in R:
            b.text(12, 0, "no rows", ha="center", color=MUTED)
            continue
        y, d, bn, sat, code, el = R[c]
        r = code - lev[c] - com[bn]
        g5 = sat.astype(np.int64) * 1000 + bn // 30  # single satellites, 5 min
        o = np.argsort(g5, kind="stable")
        u, s, n = np.unique(g5[o], return_index=True, return_counts=True)
        m = np.array([np.nanmedian(r[o][x : x + k]) for x, k in zip(s, n)])
        b.plot(
            (u % 1000 + 0.5) / 12,
            m,
            ls="",
            marker="o",
            ms=1.3,
            mew=0,
            color="#9aa5b1",
            rasterized=True,
        )
        e = y - lev[c] - com
        w = e[: NB // 30 * 30].reshape(-1, 30)
        w = np.where(np.isfinite(w).sum(1) >= 10, np.nanmedian(w, 1), np.nan)
        b.plot((np.arange(len(w)) + 0.5) / 12, w, color=col, lw=1.4)
        notes.append((lab, mad(e), mad(r), len(np.unique(sat))))
    # every satellite: its mean and scatter about the common clock
    a = fig.add_subplot(gs[2, :])
    x0, ticks, far = 0, [], 0
    for c, lab, col in CH:
        if c not in R:
            continue
        y, d, bn, sat, code, el = R[c]
        raw = z[c + "/code"][z[c + "/el"] > EL] / NS  # GuoWang's own constants left in
        r = raw - com[bn]
        r = r - np.nanmedian(r)
        ids = np.unique(sat)
        ids = np.array([s for s in ids if np.isfinite(r[sat == s]).sum() >= 30])
        if not len(ids):
            continue
        m = np.array([np.nanmedian(r[sat == s]) for s in ids])
        w = np.array([mad(r[sat == s]) for s in ids])
        o = np.argsort(m)
        step = 1.0 if c != "gw_1202" else 0.45
        x = x0 + np.arange(len(ids)) * step
        a.errorbar(
            x,
            m[o],
            w[o],
            ls="",
            marker="o",
            ms=2.6,
            lw=0.7,
            color=col,
            ecolor=col,
            alpha=0.9,
        )
        ticks.append((x.mean(), "%s (%d)" % (lab, len(ids))))
        for p in [0, -1] if c != "gw_1202" else []:
            a.annotate(
                "%d" % ids[o][p],
                (x[p], m[o][p]),
                xytext=(0, -9 if p == 0 else 6),
                textcoords="offset points",
                ha="center",
                fontsize=6.5,
                color=MUTED,
            )
        far += int((np.abs(m) > 45).sum())
        x0 = x[-1] + 4
    a.set_xlim(-2, x0 - 2)
    a.set_ylim(-45, 45)
    a.axhline(0, color=GRID, lw=0.8, zorder=0)
    a.set_xticks([t for t, _ in ticks], [t for _, t in ticks])
    a.tick_params(axis="x", length=0)
    a.grid(axis="y", color=GRID, lw=0.5)
    a.set_ylabel("ns")
    a.set_title(
        "Every satellite: its mean over the day and its scatter, about its constellation (sorted; PRN at the ends%s)"
        % ("; %d beyond the scale" % far if far else ""),
        loc="left",
    )
    # size of the changes
    a = fig.add_subplot(gs[3, :3])
    lags = np.array([1, 2, 3, 6, 12, 30, 60, 180, 360, 1080])
    a.plot(lags * 10, change(com, lags), color=INK, lw=1.6, marker="o", ms=3)
    a.text(
        12000,
        change(com, lags)[-1],
        " CHORD’s clock",
        fontsize=8,
        va="center",
        color=INK,
    )
    if "fast/t" in z.files:
        tf = np.array([2.0, 4.0, 6.0, 8.0])
        cf = fast_change(z, tf)
        a.plot(tf, cf, color=INK, lw=1.6, marker="o", ms=3)
    pair = [c for c in ("gps_l5", "gal_e5a") if c in R]
    if len(pair) == 2:
        dd = change(R[pair[0]][0] - R[pair[1]][0], lags) / np.sqrt(2)
        a.plot(lags * 10, dd, color="#1f6fb4", lw=1.2, marker="o", ms=2.5)
        a.text(
            12000,
            dd[-1],
            " GPS against Galileo (÷√2)",
            fontsize=8,
            va="center",
            color=INK,
        )
    if phase != "-":
        lt, full, left = records(phase)
        a.plot(lt, left, color=INK, lw=1.6, marker="o", ms=3)
        a.plot(lt, full, color="#c8552b", lw=1.2, ls="--", marker="o", ms=2.5)
        a.text(
            lt[-1] * 1.25, full[-1], "with the IRIG time code", fontsize=8, va="center"
        )
        a.text(lt[-1] * 1.25, left[-1], "without it", fontsize=8, va="center")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.007, 2e5)
    a.set_xticks(
        [0.01, 0.1, 1, 10, 60, 600, 3600, 10800],
        ["10 ms", "0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "3 h"],
        fontsize=7.5,
    )
    a.minorticks_off()
    a.grid(color=GRID, lw=0.5)
    a.set_ylabel("typical change, ns")
    a.set_xlabel("time between the two readings")
    a.set_title("How much the clock changes in a given time", loc="left")
    fig.suptitle(
        "CHORD's clock against GNSS time, %s" % day,
        x=0.07,
        y=0.968,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.945,
        "From the trackers' code and carrier of every satellite above %d°; the IRIG time code's pull is out of the carrier. "
        "The zero holds CHORD's own receive delay: changes count, not the level." % EL,
        fontsize=8,
        color=MUTED,
        va="top",
    )
    b = fig.add_subplot(gs[3, 3:])
    b.axis("off")
    rowsT = [("", "line", "one sat.", "sats")] + [
        (l, "%.1f ns" % e, "%.1f ns" % r, "%d" % n) for l, e, r, n in notes
    ]
    for i, r in enumerate(rowsT):
        for j, s in enumerate(r):
            b.text(
                (0.16, 0.62, 0.84, 1.0)[j],
                0.95 - 0.13 * i,
                s,
                fontsize=8,
                color=MUTED if i == 0 else INK,
                ha="left" if j == 0 else "right",
                transform=b.transAxes,
            )
    b.text(
        0.16,
        0.95 - 0.13 * len(rowsT) - 0.03,
        "line: scatter of the constellation's clock\nabout the common one, over the day\none sat.: scatter of single satellites' code\n(GuoWang: one constant per satellite out)",
        fontsize=7,
        color=MUTED,
        va="top",
        transform=b.transAxes,
    )
    fig.savefig(out)
    s = "Level %s ns; range over the day %.0f ns. " % (format(round(zero), ","), span)
    s += "; ".join(
        "%s %.1f ns about the common clock, single satellites %.1f ns" % (l, e, r)
        for l, e, r, _ in notes
    )
    s += "."
    if len(big):
        s += " Steps over 30 ns: " + ", ".join(
            "%02d:%02d (%+.0f ns)" % (i // 360, i % 360 // 6, com[i + 1] - com[i])
            for i in big[:6]
        )
        s += "."
    fact(out, s)
    print(out, s)


if __name__ == "__main__":
    main()
