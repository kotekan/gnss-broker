#!/usr/bin/env python3
"""abs_band.py WORK DAY OUT.png OUT.npz ABS_DIR [ABS_DIR...]: one map per band of the array's phase against the standalone
receiver, from all the MEO satellites together (product "abs", files <ABS_DIR>/<chain>_<day>.h5, DAY and up to NDAY - 1 days
before it; the pattern belongs to the pointing, so days add).

The day files hold each track up to one constant per arc. sd_map_it.py (dtv, unchanged) solves for one phase per sky pixel
together with those constants and a clock per epoch: tracks cross, and the crossings level them. What it cannot know is the
map's mean and its tilt over the sky (they trade with the clocks and the baseline): both are taken out here.
How well a map REPEATS is measured each time: the odd and the even satellites are solved separately and compared. That is
not its error: both halves lose the same in the solve. Checked 2026-12-25 at 1207 MHz with a known sky (the GuoWang
multi-night map put on the MEO tracks of 12-23 and 12-24, no noise): the halves repeat to 6 mm, but only the shape along
each track comes back (5 mm); the level from track to track is off by 34 mm (robust), and the map against its own sky
scatters by 31 mm, where no map at all gives 36. So read the maps along tracks, not across them."""
import os, subprocess, sys
import numpy as np, healpy as hp
from common import *

BANDS = [
    (
        "1176",
        "1176.45 MHz",
        1176.45,
        [("gps_l5", "GPS L5"), ("gal_e5a", "Galileo E5a"), ("bds_b2a", "BeiDou B2a")],
    ),
    (
        "1207",
        "1202 to 1207 MHz",
        1206.3,
        [
            ("gal_e5b", "Galileo E5b"),
            ("bds_b2b", "BeiDou B2b"),
            ("glo_l3oc", "GLONASS L3OC"),
        ],
    ),
    (
        "1270",
        "1269 to 1279 MHz",
        1273.6,
        [("gal_e6", "Galileo E6"), ("bds_b3i", "BeiDou B3I")],
    ),
]
NS, NMIN, NDAY, ZOOM, LIM = 64, 3, 7, 15.0, 60.0
HERE = os.path.dirname(os.path.abspath(__file__))
TH, PH = hp.pix2ang(NS, np.arange(12 * NS * NS))
EL = 90 - np.degrees(TH)
U = np.stack([np.sin(TH) * np.sin(PH), np.sin(TH) * np.cos(PH), np.cos(TH)], 1)
RING2NEST = hp.ring2nest(NS, np.arange(12 * NS * NS))
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))


def to_res(path, chain, out, half=None):
    """A chain's day file as the _res.npz that sd_map_it.py reads (as dtv's h5_to_res.py); half: 0 or 1, by PRN."""
    pace = Pace()
    with pace.open(path) as f:
        pace.add(os.path.getsize(path))
        g = f[chain]
        k = np.ones(len(g["t"]), bool) if half is None else g["prn"][:] % 2 == half
        a = {x: g[x][:][k].astype(float) for x in ("t", "arc", "el", "az", "res_m")}
        prn = g["prn"][:][k]
    if not k.any():
        return None
    ep = np.unique(np.round(a["t"]).astype(np.int64), return_inverse=True)[1]
    arc = np.unique(a["arc"], return_inverse=True)[1]
    np.savez(
        out,
        sd=a["res_m"],
        E=np.zeros((len(ep), 3)),
        dENU=np.zeros(3),
        ep=ep,
        arc=arc,
        el=a["el"],
        az=a["az"],
        prn=prn,
    )
    return out


def solve(files, out):
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    r = subprocess.run(
        [
            sys.executable,
            "-B",
            HERE + "/sd_map_it.py",
            "--nside",
            "16",
            "--ridge",
            "3",
            "--nside2",
            "128",
            "--ridge2",
            "3",
            "--tol",
            "1e-7",
            "--train",
            *files,
            "--out",
            out,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise SystemExit("sd_map_it.py: " + r.stderr[-600:])
    B = np.load(out + ".npz")["B"]
    n1 = 12 * 16 * 16
    v = sum(
        (b[p] * w).sum(0)
        for b, (p, w) in (
            (B[:n1], hp.get_interp_weights(16, TH, PH)),
            (B[n1:], hp.get_interp_weights(128, TH, PH)),
        )
    )
    n, sats, arcs = np.zeros(len(TH)), set(), 0
    for f in files:
        z = np.load(f)
        n += np.bincount(
            hp.ang2pix(NS, np.radians(90 - z["el"]), np.radians(z["az"])),
            minlength=len(n),
        )
        sats |= {
            (os.path.basename(f).split("_")[0], int(p)) for p in np.unique(z["prn"])
        }
        arcs += int(z["arc"].max()) + 1
    return 1e3 * v, n, len(sats), arcs, int(n.sum())


def flat(v, k):
    """v over the pixels k without its mean and tilt (robust)."""
    B = np.c_[np.ones(k.sum()), U[k]]
    y = v[k]
    g = np.ones(len(y), bool)
    for _ in range(5):
        c = np.linalg.lstsq(B[g], y[g], rcond=None)[0]
        r = y - B @ c
        g = np.abs(r) < 4 * mad(r)
    return r


def main():
    work, day, png, npz = sys.argv[1:5]
    dirs = sys.argv[5:]
    os.makedirs(work, exist_ok=True)
    d0 = np.datetime64("%s-%s-%s" % (day[:4], day[4:6], day[6:]))
    days = [str(d0 - np.timedelta64(k, "D")).replace("-", "") for k in range(NDAY)]
    find = lambda c, d: next(
        (p for p in ("%s/%s_%s.h5" % (r, c, d) for r in dirs) if os.path.exists(p)),
        None,
    )
    save, shown, notes, errs = {}, None, [], []
    fig = plt.figure(figsize=(11.5, 11.4))
    gs = fig.add_gridspec(
        3, 3, hspace=0.2, wspace=0.16, top=0.855, bottom=0.1, left=0.07, right=0.97
    )
    for col, (band, blab, mhz, chains) in enumerate(BANDS):
        have = [(c, d, find(c, d)) for d in days for c, _ in chains]
        have = [x for x in have if x[2]]
        used = sorted({d for _, d, _ in have})
        if not any(d == day for _, d, _ in have):
            continue
        res = {
            (c, d, h): to_res(p, c, "%s/%s_%s_%s_res.npz" % (work, c, d, h), h)
            for c, d, p in have
            for h in (None, 0, 1)
        }
        pick = lambda ds, h: [
            res[c, d, h] for c, d, _ in have if d in ds and res[c, d, h]
        ]
        one = solve(pick([day], None), work + "/map_%s_day" % band)
        al = (
            solve(pick(used, None), work + "/map_%s_all" % band)
            if len(used) > 1
            else one
        )
        rep = {}
        for lab, ds in (("day", [day]), ("all", used)):
            a, b = (
                solve(pick(ds, h), work + "/map_%s_%s_h%d" % (band, lab, h))
                for h in (0, 1)
            )
            k = (a[1] >= NMIN) & (b[1] >= NMIN) & (EL > 10)
            rep[lab] = (
                int(k.sum()),
                float(np.corrcoef(flat(a[0], k), flat(b[0], k))[0, 1]),
                mad(flat(a[0] - b[0], k)) / 2,
            )
            x = np.full(len(TH), np.nan)
            x[k] = flat(a[0] - b[0], k)
            save["halfdiff_%s_%s" % (band, lab)] = x.astype("f4")
        notes.append("%s: r = %.2f" % (blab, rep["all"][1]))
        errs.append(
            "%s %.0f mm this day alone, %.0f mm together"
            % (blab, rep["day"][2], rep["all"][2])
        )
        for row, (m_, zoom, ttl) in enumerate(
            (
                (one, None, "%s, this day" % blab),
                (al, None, "%d day%s together" % (len(used), "s" * (len(used) > 1))),
                (al, ZOOM, "around the pointing"),
            )
        ):
            k = (m_[1] >= NMIN) & (EL > 5)
            v = flat(m_[0], k)
            ax = fig.add_subplot(gs[row, col])
            if zoom:
                ax.set_facecolor("#eef0f2")
            s = sky(
                ax,
                RING2NEST[k],
                v,
                nside=NS,
                down=NS,
                cmap="RdBu_r",
                vmin=-LIM,
                vmax=LIM,
                zoom=zoom,
            )
            shown = s
            ax.set_title(ttl, fontsize=10, loc="left", pad=15)
            r = rep["day" if row == 0 else "all"]
            sub = (
                (
                    "%d satellites, %d arcs, %s pixels; repeats to %.0f mm"
                    % (m_[2], m_[3], format(int(k.sum()), ","), r[2])
                )
                if row < 2
                else " + ".join(n for _, n in chains)
            )
            ax.text(
                0,
                1.012,
                sub,
                transform=ax.transAxes,
                color=MUTED,
                fontsize=7.5,
                va="bottom",
            )
            if zoom and col:
                ax.set_ylabel("")
            print(
                "%s row %d days %d: %d samples, sats %d arcs %d pixels %d, map scatter %.1f mm; halves: n %d r %.3f error of the whole %.1f mm"
                % (band, row, len(used), m_[4], m_[2], m_[3], k.sum(), mad(v), *r)
            )
        for lab, m_ in (("day", one), ("all", al)):
            k = (m_[1] >= NMIN) & (EL > 5)
            x = np.full(len(TH), np.nan)
            x[k] = flat(m_[0], k)
            save["mm_%s_%s" % (band, lab)] = x.astype("f4")
            save["n_%s_%s" % (band, lab)] = m_[1].astype("i4")
        save["halves_%s" % band] = np.array([rep["day"], rep["all"]])
        save["days_%s" % band] = used
    if shown is None:
        raise SystemExit("no day file of the nine MEO chains for %s" % day)
    cb = fig.colorbar(
        shown, cax=fig.add_axes([0.3, 0.05, 0.4, 0.011]), orientation="horizontal"
    )
    cb.outline.set_visible(False)
    cb.set_label(
        "carrier phase, array minus standalone, mm of path (one wavelength is 235 to 255 mm)"
    )
    fig.suptitle(
        "CHORD array against the standalone receiver: all MEO satellites of a band, %s"
        % d0,
        x=0.07,
        y=0.972,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.945,
        "One phase per 0.9° pixel, solved together with one constant per arc and a clock per epoch. The map's mean and its tilt over the sky are not measured and are taken out.\n"
        "Odd and even satellites solved separately agree (days together): %s.\n"
        "Repeats to: half the scatter of their difference. This is not the error: on a known sky the shape along a track was right to 5 mm,\n"
        "the level between tracks only to about 34 mm. Cross = pointing; grey = fewer than %d samples."
        % ("; ".join(notes), NMIN),
        color=MUTED,
        fontsize=8,
        va="top",
    )
    fig.savefig(png)
    fact(
        png,
        "Days used: %s. How well the map repeats, odd against even satellites: %s."
        % (
            ", ".join(
                sorted({d for k in save if k.startswith("days_") for d in save[k]})
            ),
            "; ".join(errs),
        ),
    )
    np.savez_compressed(npz, nside=NS, ordering="RING", nmin=NMIN, doc=__doc__, **save)
    print(png)


if __name__ == "__main__":
    main()
