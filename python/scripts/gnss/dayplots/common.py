"""Shared by the figure scripts of gnss_day_plots.py: the sky plot, paced reads, the pointing, a figure's numbers."""

import os, time, numpy as np, healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# az, el of the pointing, deg: from the driver, which reads them in the day's power files
BORE = tuple(float(x) for x in os.environ.get("DAYPLOT_BORE", "180.0,62.68").split(","))
INK, MUTED, GRID = "#1f2933", "#52606d", "#d9dee3"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)


def fact(out, text):
    """The day's numbers of a figure, one or two sentences: the page puts them under it (<figure>.txt)."""
    with open(out + ".txt", "w") as f:
        f.write(text + "\n")


class Pace:
    """Sleeps so that the stored bytes read stay under mbps on average (no burst after a hold)."""

    def __init__(self, mbps=None):
        # DAYPLOT_MBPS: set high where the file is on the host's own disk (cx40); 11 = KV's cap for cs00 on a 1G host
        mbps = float(os.environ.get("DAYPLOT_MBPS", 11.0)) if mbps is None else mbps
        self.rate, self.t0, self.n = mbps * 1e6, time.time(), 0

    def add(self, nbytes):
        self.n += nbytes
        late = (time.time() - self.t0) - self.n / self.rate
        if late > 5.0:
            self.t0 += late - 5.0
        time.sleep(max(0.0, -late))


def read(ds, pace, block=None, sel=None):
    """A dataset read in row blocks, paced by its stored size."""
    n = ds.shape[0]
    if n == 0:
        return ds[()]
    per = ds.id.get_storage_size() / n
    block = block or max(1, int(4e6 / max(per, 1)))
    out = []
    for i in range(0, n, block):
        a = ds[i : i + block]
        pace.add(per * len(a))
        out.append(a if sel is None else sel(a))
    return np.concatenate(out)


def sky(
    ax,
    pix,
    val,
    nside=256,
    down=64,
    cmap="viridis",
    vmin=None,
    vmax=None,
    zoom=None,
    s=None,
):
    """Values per NESTED pixel on a polar plot of the sky (centre = zenith, north up, east right), or, with zoom
    (deg), on a flat patch around the pointing. Pixels are averaged down to nside `down` first.
    """
    if down != nside:
        f = (nside // down) ** 2
        p2 = pix // f
        u, inv = np.unique(p2, return_inverse=True)
        ok = np.isfinite(val)
        num = np.bincount(inv[ok], val[ok], len(u))
        den = np.bincount(inv[ok], minlength=len(u))
        pix, val, nside = u, np.where(den > 0, num / np.maximum(den, 1), np.nan), down
    th, ph = hp.pix2ang(
        nside, pix, nest=True
    )  # theta = zenith angle, phi = azimuth east of north
    el, az = 90 - np.degrees(th), np.degrees(ph)
    if zoom is None:
        r = 90 - el
        x, y = r * np.sin(np.radians(az)), r * np.cos(np.radians(az))
        m = ax.scatter(
            x,
            y,
            c=val,
            s=s or 2.2 * (64 / nside) ** 2,
            marker="s",
            linewidths=0,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        t = np.linspace(0, 2 * np.pi, 361)
        for rr_ in (30, 60, 85):
            ax.plot(rr_ * np.sin(t), rr_ * np.cos(t), color=GRID, lw=0.5, zorder=0)
            ax.text(
                -rr_ * 0.707 - 1,
                -rr_ * 0.707 - 1,
                "%d°" % (90 - rr_),
                color=MUTED,
                fontsize=6,
                ha="right",
                va="top",
            )
        for lab, (dx, dy) in dict(N=(0, 1), E=(1, 0), S=(0, -1), W=(-1, 0)).items():
            ax.text(
                93 * dx, 93 * dy, lab, ha="center", va="center", color=MUTED, fontsize=8
            )
        bx = (90 - BORE[1]) * np.sin(np.radians(BORE[0]))
        by = (90 - BORE[1]) * np.cos(np.radians(BORE[0]))
        ax.plot([bx], [by], marker="+", color="white", ms=7, mew=1.2)
        ax.plot([bx], [by], marker="+", color=INK, ms=5, mew=0.6)
        ax.set_xlim(-97, 97)
        ax.set_ylim(-97, 97)
    else:
        # the sky around the pointing as an azimuthal equidistant map centred on it: distance from the centre = the
        # angle from the pointing, x toward east, y toward the zenith (v1 used (az - az0) cos(el), el - el0, which
        # bends the sky away from the centre and had east and west exchanged for a pointing to the south)
        e_, a0 = np.radians(BORE[1]), np.radians(BORE[0])
        bvec = np.array([np.cos(e_) * np.sin(a0), np.cos(e_) * np.cos(a0), np.sin(e_)])
        ex = np.array([1.0, 0, 0]) - bvec[0] * bvec
        ex /= np.linalg.norm(ex)
        ey = np.array([0, 0, 1.0]) - bvec[2] * bvec
        ey -= (ey @ ex) * ex
        ey /= np.linalg.norm(ey)
        er, ar = np.radians(el), np.radians(az)
        v = np.stack([np.cos(er) * np.sin(ar), np.cos(er) * np.cos(ar), np.sin(er)], 1)
        rho = np.arccos(np.clip(v @ bvec, -1, 1))
        px, py = v @ ex, v @ ey
        nrm = np.maximum(np.hypot(px, py), 1e-12)
        dx = np.degrees(rho) * px / nrm
        dy = np.degrees(rho) * py / nrm
        k = (np.abs(dx) < zoom) & (np.abs(dy) < zoom) & (rho < np.pi / 2)
        m = ax.scatter(
            dx[k],
            dy[k],
            c=val[k],
            s=s or 9.0 * (15 / zoom) ** 2 * (256 / nside) ** 2,
            marker="s",
            linewidths=0,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        tt = np.linspace(0, 2 * np.pi, 181)
        for rr_ in (5, 10, 20):
            if rr_ < zoom:
                ax.plot(
                    rr_ * np.cos(tt),
                    rr_ * np.sin(tt),
                    color="white",
                    lw=0.4,
                    alpha=0.6,
                    zorder=3,
                )
        ax.axhline(0, color=GRID, lw=0.5, zorder=0)
        ax.axvline(0, color=GRID, lw=0.5, zorder=0)
        ax.set_xlim(-zoom, zoom)
        ax.set_ylim(-zoom, zoom)
        ax.set_xlabel("deg from the pointing, toward east", fontsize=8)
        ax.set_ylabel("deg toward zenith", fontsize=8)
    ax.set_aspect("equal")
    if zoom is None:
        ax.axis("off")
    return m


def pixel_size(fig, *marks):
    """Call last: gives each scatter of sky() the size its pixels have on the paper. marks: (scatter, axes, nside, whole),
    whole = True for the whole-sky plot, where the horizon is stretched sideways by r / sin r.
    """
    fig.canvas.draw()
    for m, ax, nside, whole in marks:
        side = np.degrees(np.sqrt(4 * np.pi / (12 * nside**2)))
        ppd = (
            ax.get_window_extent().width / fig.dpi * 72 / abs(np.diff(ax.get_xlim())[0])
        )  # points per degree
        xy = np.asarray(m.get_offsets())
        r = (
            np.radians(np.clip(np.hypot(xy[:, 0], xy[:, 1]), 0.1, 90))
            if whole
            else np.full(len(xy), 1e-3)
        )
        m.set_sizes((1.06 * side * ppd) ** 2 * r / np.sin(r))
