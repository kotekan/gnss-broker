"""Shared by the figure scripts of gnss_day_plots.py: the sky plot, paced reads, the pointing, a figure's numbers."""

import calendar, json, os, sys, time, numpy as np, healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cs00 import Pace, read  # noqa: F401  the figure scripts take them from here

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gnss_arraymap  # noqa: E402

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


class Array:
    """Which dish each of the 128 inputs is on a UTC day (gnss_arraymap): name[i] "G03 X", dish[i] "G03", there[i] False for an
    input taken off the array, north[i] True in rows G and H (the other LNA), order = the inputs by polarisation and row.
    """

    def __init__(self, day):
        day = day.replace("-", "")
        day = "%s-%s-%s" % (day[:4], day[4:6], day[6:])
        try:
            e = gnss_arraymap.for_day(day)
        except gnss_arraymap.Straddle:  # changed within the day: as it was at its end
            e = gnss_arraymap.at(gnss_arraymap.day_span(day)[1].timestamp() - 1)
        E = [e.element(index=i) for i in range(128)]
        self.pol = np.arange(128) // 64
        self.dish = [x.dish_name for x in E]
        self.there = np.array([not x.removed for x in E])
        self.name = ["%s %s" % (n, "XY"[p]) for n, p in zip(self.dish, self.pol)]
        x, y = np.array([x.enu_m[:2] for x in E]).T
        self.row, self.col = np.round(y / 8.5).astype(int), np.round(x / 6.3).astype(
            int
        )
        self.north = self.row >= 6
        self.order = np.lexsort((self.col, self.row, self.pol))


def flagged(day, path=None):
    """{input: share of the UTC day it was on the site's bad-input list} from the log of gnss_bad_inputs_relay.py, which
    holds every list it passed on ("<time>  body {...}"); None when the log does not reach back to the day.
    """
    day = day.replace("-", "")
    t0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
    lists = []
    try:
        with open(path or os.environ.get("DAYPLOT_FLAGS", "")) as f:
            for l in f:
                when, _, body = l.partition("  body ")
                if body:
                    t = calendar.timegm(
                        time.strptime(when.strip(), "%Y-%m-%dT%H:%M:%SZ")
                    )
                    lists.append((t, json.loads(body)["bad_inputs"]))
    except OSError:
        pass
    if not lists or lists[0][0] > t0:
        return None
    share = {}
    for (t, bad), end in zip(lists, [t for t, _ in lists[1:]] + [np.inf]):
        s = (min(end, t0 + 86400) - max(t, t0)) / 86400
        for i in bad if s > 0 else []:
            share[i] = share.get(i, 0.0) + s
    return share


def fact(out, text):
    """The day's numbers of a figure, one or two sentences: the page puts them under it (<figure>.txt)."""
    with open(out + ".txt", "w") as f:
        f.write(text + "\n")


def axes():
    """Unit vectors (east, north, up): the pointing, and east and zenith on the sky at the pointing."""
    e, a = np.radians(BORE[1]), np.radians(BORE[0])
    b = np.array([np.cos(e) * np.sin(a), np.cos(e) * np.cos(a), np.sin(e)])
    ex = np.array([1.0, 0, 0]) - b[0] * b
    ex /= np.linalg.norm(ex)
    ey = np.array([0, 0, 1.0]) - b[2] * b
    ey -= (ey @ ex) * ex
    return b, ex, ey / np.linalg.norm(ey)


def angle(pix, nside=256):
    """deg from the pointing of NESTED pixels."""
    t, p = hp.pix2ang(nside, pix, nest=True)
    v = np.stack([np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), np.cos(t)], 1)
    return np.degrees(np.arccos(np.clip(v @ axes()[0], -1, 1)))


def coarser(pix, val, nside, down):
    """The mean of the finite values in the larger NESTED pixels of nside `down`: (pixels, values)."""
    if down == nside:
        return pix, val
    u, inv = np.unique(pix // (nside // down) ** 2, return_inverse=True)
    ok = np.isfinite(val)
    num = np.bincount(inv[ok], val[ok], len(u))
    den = np.bincount(inv[ok], minlength=len(u))
    return u, np.where(den > 0, num / np.maximum(den, 1), np.nan)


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
    labels=True,
):
    """Values per NESTED pixel as an image of the sky: polar (centre = zenith, north up, east right), or, with zoom
    (deg), centred on the pointing: distance from the centre = the angle from the pointing, x toward east, y toward
    the zenith. Pixels are averaged to nside `down` first. Every point of the image takes the value of the pixel it is
    in, so a gap in the picture is a gap in the data.
    """
    pix, val = coarser(np.asarray(pix), np.asarray(val, float), nside, down)
    full = np.full(12 * down**2, np.nan)
    full[pix] = val
    R, n = (90.0, 900) if zoom is None else (float(zoom), 600)
    g = (np.arange(n) + 0.5) / n * 2 * R - R
    x, y = np.meshgrid(g, g)
    r = np.hypot(x, y)
    if zoom is None:
        th, ph = np.radians(np.minimum(r, 90.0)), np.arctan2(x, y)
        off = r > 90
    else:
        b, ex, ey = axes()
        k = np.sin(np.radians(r)) / np.maximum(r, 1e-9)
        v = np.cos(np.radians(r))[..., None] * b
        v = v + (k * x)[..., None] * ex + (k * y)[..., None] * ey
        th = np.arccos(np.clip(v[..., 2], -1, 1))
        ph = np.arctan2(v[..., 0], v[..., 1])
        off = th > np.pi / 2
    img = full[hp.ang2pix(down, th, ph % (2 * np.pi), nest=True)]
    img[off] = np.nan
    m = ax.imshow(
        img,
        origin="lower",
        extent=(-R, R, -R, R),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    t = np.linspace(0, 2 * np.pi, 361)
    if zoom is None:
        for q in (30, 60, 90):
            ax.plot(q * np.sin(t), q * np.cos(t), color=GRID, lw=0.5, zorder=0)
        for lab, (dx, dy) in dict(N=(0, 1), E=(1, 0), S=(0, -1), W=(-1, 0)).items():
            ax.text(
                95 * dx, 95 * dy, lab, ha="center", va="center", color=MUTED, fontsize=8
            )
        bx = (90 - BORE[1]) * np.sin(np.radians(BORE[0]))
        by = (90 - BORE[1]) * np.cos(np.radians(BORE[0]))
        ax.plot([bx], [by], marker="+", color="white", ms=7, mew=1.2)
        ax.plot([bx], [by], marker="+", color=INK, ms=5, mew=0.6)
        ax.set_xlim(-99, 99)
        ax.set_ylim(-99, 99)
        ax.axis("off")
    else:
        for q in (5, 10, 20):
            if q < zoom:
                ax.plot(q * np.cos(t), q * np.sin(t), color=MUTED, lw=0.4, alpha=0.6)
        if labels:
            ax.set_xlabel("deg toward east", fontsize=8)
            ax.set_ylabel("deg toward zenith", fontsize=8)
    ax.set_aspect("equal")
    return m
