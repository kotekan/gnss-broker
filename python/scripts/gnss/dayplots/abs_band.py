#!/usr/bin/env python3
"""abs_band.py ABSMAP.h5 OUT.png DAY: the array's phase against the standalone receiver from all the navigation satellites of a
band together (dtv's day product "absmap", gnss_absmap_day.py: one clock for the nine chains, the map as phasors, the day and
the days before it). One column per band: the sky, the 15 deg around the pointing, and how well the odd and the even satellites
agree. The map's mean and its tilt over the sky are not in it.
Its levels between tracks are tested in every run on a known sky; the page gives that number and says when it is not good."""
import sys, h5py, numpy as np
from common import *

BANDS = [
    ("1176", "1176 MHz", "GPS L5, Galileo E5a, BeiDou B2a"),
    ("1207", "1202 to 1207 MHz", "Galileo E5b, BeiDou B2b, GLONASS L3OC"),
    ("1227", "1227 MHz", "GPS L2C"),
    ("1270", "1269 to 1279 MHz", "Galileo E6, BeiDou B3I"),
]
NS, NMIN, ZOOM, ERR = 64, 3, 15.0, 30.0


def level(g):
    """What the test on a known sky says of a band's levels."""
    mm, wild = float(g.attrs["level_err_mm"]), 100 * float(g.attrs["level_wild"])
    return "%.0f mm, %.0f %% of arcs beyond 60 mm" % (mm, wild)


def main():
    path, out, day = sys.argv[1:4]
    fig = plt.figure(figsize=(13.5, 11.2))
    gs = fig.add_gridspec(
        3, 4, hspace=0.2, wspace=0.1, top=0.865, bottom=0.085, left=0.05, right=0.97
    )
    bars, words, sure = {}, [], []
    pace = Pace()
    with pace.open(path) as f:
        pace.add(os.path.getsize(path))
        days = f.attrs["days"].split(",")
        for c, (band, label, who) in enumerate(BANDS):
            if band not in f:
                words.append("%s: no map" % label)
                continue
            g = f[band]
            k = g["n"][:] >= NMIN
            pix, mm, err = (g[x][:][k] for x in ("pix", "phase_mm", "err_mm"))
            deg = 360 * mm / float(g.attrs["wavelength_mm"])
            nsat = len(np.unique(g["sat/signal"][:] * 1000 + g["sat/prn"][:]))
            kw = dict(nside=NS, down=NS)
            tw = dict(cmap="twilight", vmin=-180, vmax=180, **kw)
            ax = fig.add_subplot(gs[0, c])
            bars[0] = sky(ax, pix, deg, **tw)
            ax.set_title(label, loc="left", pad=16)
            ax.text(
                0,
                1.015,
                who,
                transform=ax.transAxes,
                color=MUTED,
                fontsize=7.5,
                va="bottom",
            )
            ax = fig.add_subplot(gs[1, c])
            ax.set_facecolor("#eef0f2")
            sky(ax, pix, deg, zoom=ZOOM, labels=False, **tw)
            near = angle(pix, NS).min()
            ax.set_title("15° around the pointing", loc="left")
            if near > ZOOM:
                ax.text(
                    0,
                    0,
                    "no satellite within %.0f°" % near,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=MUTED,
                )
            ax = fig.add_subplot(gs[2, c])
            b = np.isfinite(err)
            bars[2] = sky(ax, pix[b], err[b], cmap="viridis", vmin=0, vmax=ERR, **kw)
            ax.set_title("odd against even satellites", loc="left")
            words.append(
                "%s: %d satellites, %d arcs, repeats to %.0f mm, levels on a known sky %s"
                % (label, nsat, g.attrs["arcs"], np.nanmedian(err), level(g))
            )
            if g.attrs["levels_trusted"]:
                sure.append(label)
    if not bars:
        raise SystemExit("no band in %s" % path)
    for r, (x, lab, ticks) in enumerate(
        (
            (
                0.08,
                "phase, array minus standalone, deg (upper two rows)",
                [-180, -90, 0, 90, 180],
            ),
            (
                0.56,
                "half the difference of the two maps, mm of path (lowest row)",
                None,
            ),
        )
    ):
        cb = fig.colorbar(
            bars[2 * r],
            cax=fig.add_axes([x, 0.047, 0.36, 0.01]),
            orientation="horizontal",
            ticks=ticks,
        )
        cb.outline.set_visible(False)
        cb.set_label(lab, fontsize=8)
        cb.ax.tick_params(labelsize=7.5)
    fig.suptitle(
        "Navigation satellites: the array's phase against the standalone receiver, %s"
        % day,
        x=0.05,
        y=0.977,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.05,
        0.95,
        "Days together: %s. X and Y as the trackers add them. The map's mean and its tilt over the sky are not measured and are taken out. Cross = pointing; blank = fewer than %d samples.\n"
        "Levels between tracks good enough by the test on a known sky (under 10 mm, under 5 %% of arcs beyond 60 mm): %s."
        % (
            ", ".join("%s-%s-%s" % (d[:4], d[4:6], d[6:]) for d in days),
            NMIN,
            ", ".join(sure) or "none of the bands yet",
        ),
        color=MUTED,
        fontsize=8,
        va="top",
        linespacing=1.4,
    )
    fig.savefig(out)
    fact(out, "; ".join(words) + ".")
    print(out, "; ".join(words))


if __name__ == "__main__":
    main()
