#!/usr/bin/env python3
"""band_map.py CACHE_DIR OUT.png TITLE FILE:SIGNAL [FILE:SIGNAL ...] [--hot DB] [--veto DEG] [--raw] [--save NPZ]

One signal-over-noise map from every satellite of every system in a band (the power day files of gnss_rec_power.py,
reduced by band_cache.py), for the median X input and the median Y input.

A plain sum over satellites paints each track at its satellite's own level (transmit power, code, symbols removed or
not). So first ONE LEVEL PER (signal, satellite, kind) is solved together with a coarse beam, by median polish as
in the old cube maps (gnss_beam_cube.prn_gain_table): cells of 5 deg in angle from the pointing by 45 deg around
it, outside 10 deg (inside, the beam is too steep for a cell median); value = median signal over noise of the
satellite's pixels in the cell, all live inputs; log value = level(satellite) + beam(cell). Levels are centred on
their median, so the map reads as the median satellite of the band.

Map per pixel and input: SUM g x / SUM g^2 w over the levelled satellites (g = the level as a ratio; x, w = the day
file's xsum, wsum over channels): each satellite's signal over noise divided by its level, weighted by g^2 w, the
inverse variance when the error of s does not depend on the level.

The noise is the QUIET noise (band_cache.py's Xq): the day file's own signal over noise divides by the noise of the
moment, which a satellite in the main beam raises for its whole band (12 dB at 1.3 deg on 12-24), so the main beam
and everything else seen at that time read low. --raw uses the day file's sums as stored; the profile panel shows
the stored kind as a grey line either way.

LEFT OUT (--hot DB, default 3; 0 = keep all): pixels farther than 10 deg from the pointing taken while their signal's
noise was more than DB over quiet. The quiet-noise step uses the 5-min bin's median noise, but under a satellite
crossing the main beam the noise changes several-fold within a bin, so a faint pixel of those minutes is off by a
good part of the noise (12-24: such pixels scatter 2.1 to 3.0 dB about the fit against 1.6 to 2.0 dB otherwise).

NOT applied: range and the satellites' transmit patterns (for navigation satellites the two nearly cancel on the
ground by design; neither is in the day files). --veto DEG leaves out entries taken while ANOTHER satellite of the
band was within DEG of the pointing (from the series' directions); without it the script only measures what such
entries do."""
import os, sys, numpy as np, healpy as hp
from common import *
from band_cache import cache_name

argv = sys.argv[1:]
veto = None
save = None
hot_db = 3.0
raw = "--raw" in argv
while "--hot" in argv:
    i = argv.index("--hot")
    hot_db = float(argv[i + 1])
    del argv[i : i + 2]
if raw:
    argv.remove("--raw")
while "--veto" in argv:
    i = argv.index("--veto")
    veto = float(argv[i + 1])
    del argv[i : i + 2]
while "--save" in argv:
    i = argv.index("--save")
    save = argv[i + 1]
    del argv[i : i + 2]
cdir, out, title = argv[:3]
DTH, DPH, TH_MIN, NMIN, SMIN, NEAR = 5.0, 45.0, 10.0, 4, 0.03, 4.0


def code(c):
    """l1ca -> L1 C/A, e5a -> E5a, b1c -> B1C."""
    return (
        "L1 C/A"
        if c == "l1ca"
        else c[:-1].upper() + (c[-1] if c[-1] in "ab" else c[-1].upper())
    )


SYS = dict(
    gps="GPS", gal="Galileo", bds="BeiDou", qzss="QZSS", sbas="SBAS", glo="GLONASS"
)

# ---- entries of every signal
E = dict(
    sig=[], sysm=[], pix=[], kind=[], cat=[], prn=[], tmean=[], nrow=[], long=[], qe=[]
)
Xs = []
Xr = []
Ws = []
near_t = []
sigs = []
pieces = set()
qtab = {}
for a in argv[3:]:
    path, sig = a.rsplit(":", 1)
    z = np.load(cache_name(cdir, path))
    n = len(z["pix"])
    sigs.append(sig)
    pieces.add(int(z["pieces"]))
    k = z["kind"]
    use = (
        k == 0 if (k == 0).any() else np.ones(n, bool)
    )  # as power_map.py: kind 0 where the signal has it
    for q, v in (
        ("pix", z["pix"]),
        ("kind", k),
        ("cat", z["catnum"]),
        ("prn", z["prn"]),
        ("tmean", z["tmean"]),
        ("nrow", z["nrow"]),
        ("long", z["long"]),
    ):
        E[q].append(v[use])
    E["sig"].append(np.full(use.sum(), len(sigs) - 1))
    E["sysm"].append(np.full(use.sum(), sig.split("_")[0]))
    # the signal's noise over quiet in each entry's time (largest of the bins its run of rows touches)
    t0_, q_ = z["q_t0"], np.nan_to_num(z["q_ratio"], nan=1.0)
    bs = float(np.median(np.diff(t0_))) if len(t0_) > 1 else 300.0
    ka = np.clip(
        np.searchsorted(t0_, z["tmean"][use] - z["dur"][use] / 2, "right") - 1,
        0,
        len(t0_) - 1,
    )
    kb = np.clip(
        np.searchsorted(t0_, z["tmean"][use] + z["dur"][use] / 2, "right") - 1,
        0,
        len(t0_) - 1,
    )
    qe = np.maximum(q_[ka], q_[kb])
    qe[z["long"][use]] = 1.0
    E["qe"].append(qe)
    Xs.append(z["X" if raw else "Xq"][use])
    Xr.append(z["X"][use])
    Ws.append(z["W"][use])
    for t_, q_ in zip(
        z["q_t0"], z["q_ratio"]
    ):  # the band's noise over quiet, per 5-min bin: the largest of the signals
        if np.isfinite(q_):
            qtab[float(t_)] = max(qtab.get(float(t_), 0.0), float(q_))
    # when is a satellite of this signal within NEAR deg of the pointing (1-s windows)
    el, az = np.radians(z["s_el"]), np.radians(z["s_az"])
    e0, a0 = np.radians(BORE[1]), np.radians(BORE[0])
    sep = np.degrees(
        np.arccos(
            np.clip(
                np.sin(el) * np.sin(e0) + np.cos(el) * np.cos(e0) * np.cos(az - a0),
                -1,
                1,
            )
        )
    )
    m = sep < (veto or NEAR)
    near_t.append(
        np.stack(
            [
                z["s_t"][m],
                np.full(m.sum(), hash(sig.split("_")[0]) % 1000, float),
                z["s_prn"][m].astype(float),
            ],
            1,
        )
    )
E = {q: np.concatenate(v) for q, v in E.items()}
X = np.concatenate(Xs).astype(np.float64)
XR = np.concatenate(Xr).astype(np.float64)
W = np.concatenate(Ws).astype(np.float64)
del Xs, Xr, Ws
qt = np.array(sorted(qtab))
qv = np.array([qtab[t_] for t_ in qt])
near_t = np.concatenate(near_t)
n = len(E["pix"])
sysid = np.array([hash(s) % 1000 for s in E["sysm"]], float)

# ---- geometry of each entry's pixel about the pointing
th_, ph_ = hp.pix2ang(256, E["pix"], nest=True)
el = np.pi / 2 - th_
az = ph_
e0, a0 = np.radians(BORE[1]), np.radians(BORE[0])
bvec = np.array([np.cos(e0) * np.sin(a0), np.cos(e0) * np.cos(a0), np.sin(e0)])
ex = np.array([1.0, 0, 0]) - bvec[0] * bvec
ex /= np.linalg.norm(ex)
ey = np.array([0, 0, 1.0]) - bvec[2] * bvec
ey -= (ey @ ex) * ex
ey /= np.linalg.norm(ey)
v = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], 1)
theta = np.degrees(np.arccos(np.clip(v @ bvec, -1, 1)))
phi = np.degrees(np.arctan2(v @ ey, v @ ex)) % 360

# ---- live inputs, one value per entry
with np.errstate(all="ignore"):
    Sin = np.where(W > 0, X / W, np.nan)
med_in = np.nanmedian(Sin, 0)
alive = med_in > 0.02 * np.nanmedian(med_in)
with np.errstate(all="ignore"):
    s = X[:, alive].sum(1) / W[:, alive].sum(1)

# ---- another satellite near the pointing at the entry's mean time? (entries of a few seconds: MEO pixels)
other = np.zeros(n, bool)
if len(near_t):
    o = np.argsort(near_t[:, 0])
    nt = near_t[o]
    lo = np.searchsorted(nt[:, 0], E["tmean"] - 3.0)
    hi = np.searchsorted(nt[:, 0], E["tmean"] + 3.0)
    for i in np.flatnonzero(hi > lo):
        w = nt[lo[i] : hi[i]]
        other[i] = bool(((w[:, 1] != sysid[i]) | (w[:, 2] != E["prn"][i])).any())
keep = ~other if veto else np.ones(n, bool)
hotentry = (
    (E["qe"] > 10 ** (hot_db / 10)) & (theta > 10.0)
    if hot_db > 0
    else np.zeros(n, bool)
)
keep &= ~hotentry

# ---- levels: median polish of log10 median(s) per (unit, cell)
ukey = np.stack([E["sig"], E["cat"], E["prn"], E["kind"]], 1)
units, uidx = np.unique(ukey, axis=0, return_inverse=True)
uidx = uidx.ravel()
cell = (theta // DTH).astype(int) * 100 + (phi // DPH).astype(int)
fit = keep & (theta >= TH_MIN) & np.isfinite(s)
pair, pinv = np.unique(np.stack([uidx[fit], cell[fit]], 1), axis=0, return_inverse=True)
pinv = pinv.ravel()
sf = s[fit]
val = np.full(len(pair), np.nan)
order = np.argsort(pinv, kind="stable")
bounds = np.flatnonzero(np.diff(pinv[order])) + 1
for j, idx in enumerate(np.split(order, bounds)):
    if len(idx) >= NMIN:
        mval = np.median(sf[idx])
        if mval > SMIN:
            val[pinv[idx[0]]] = np.log10(mval)
ok = np.isfinite(val)
pu, pc, pv = pair[ok, 0], pair[ok, 1], val[ok]
cells, ci = np.unique(pc, return_inverse=True)
alpha = np.zeros(len(units))
beta = np.zeros(len(cells))
b0 = np.array(
    [np.median(pv[ci == c]) for c in range(len(cells))]
)  # no levels at all: the cells' medians
for _ in range(30):
    for c in range(len(cells)):
        m = ci == c
        beta[c] = np.median(pv[m] - alpha[pu[m]])
    for u in np.unique(pu):
        m = pu == u
        alpha[u] = np.median(pv[m] - beta[ci[m]])
nshare = np.array([len(np.unique(pu[ci == c])) for c in range(len(cells))])
ucells = np.array(
    [int(((pu == u) & (nshare[ci] >= 2)).sum()) for u in range(len(units))]
)  # cells shared with another unit
lev = ucells >= 3
alpha -= np.median(alpha[lev])
g = 10**alpha
res0 = 10 * (pv - b0[ci])
res1 = 10 * (pv - alpha[pu] - beta[ci])
mm = lev[pu] & (nshare[ci] >= 2)
uerr = np.array(
    [
        (
            1.4826
            * np.median(np.abs(res1[pu == u] - np.median(res1[pu == u])))
            / np.sqrt(max((pu == u).sum(), 1))
            if (pu == u).any()
            else np.nan
        )
        for u in range(len(units))
    ]
)
print(
    "signals %s: %d entries, %d units (signal, satellite, kind), %d levelled; %d (unit, cell) values in %d cells (median %d units per cell)"
    % (
        ",".join(sigs),
        n,
        len(units),
        lev.sum(),
        len(pv),
        len(cells),
        int(np.median(nshare)),
    )
)
print(
    "scatter between satellites sharing a cell: %.2f dB without levels, %.2f dB with (1.48 MAD: %.2f -> %.2f)"
    % (
        res0[mm].std(),
        res1[mm].std(),
        1.4826 * np.median(np.abs(res0[mm] - np.median(res0[mm]))),
        1.4826 * np.median(np.abs(res1[mm])),
    )
)
for i in np.argsort(units[:, 0] * 1000 + units[:, 2]):
    u = units[i]
    print(
        "  %-9s prn %3d kind %d: %s, %3d cells, %5d entries"
        % (
            sigs[u[0]],
            u[2],
            u[3],
            (
                ("ok  level %+6.2f dB +- %.2f" % (10 * alpha[i], uerr[i]))
                if lev[i]
                else "NOT levelled (fewer than 3 cells shared with another satellite): left out"
            ),
            ucells[i],
            (uidx == i).sum(),
        )
    )

# ---- what do entries taken with another satellite near the pointing look like? residual of each entry against the fit
cmap_ = {c: k for k, c in enumerate(cells)}
cix = np.array([cmap_.get(c, -1) for c in cell])
far = (theta >= 15) & (cix >= 0) & lev[uidx] & np.isfinite(s) & (s > SMIN)
print(
    "left out as hot (noise more than %.0f dB over quiet, beyond 10 deg): %d of %d entries; their residual to the fit: median %+.2f dB, 1.48 MAD %.2f"
    % (
        hot_db,
        hotentry.sum(),
        n,
        *(
            (
                lambda r_: (
                    np.nanmedian(r_),
                    1.4826 * np.nanmedian(np.abs(r_ - np.nanmedian(r_))),
                )
            )(
                10
                * (
                    np.log10(s[far & hotentry])
                    - alpha[uidx[far & hotentry]]
                    - beta[cix[far & hotentry]]
                )
            )
            if (far & hotentry).any()
            else (np.nan, np.nan)
        ),
    )
)
far &= keep
r = np.full(n, np.nan)
r[far] = 10 * (np.log10(s[far]) - alpha[uidx[far]] - beta[cix[far]])
print(
    "entries beyond 15 deg, residual to the fit (dB): with another satellite within %.0f deg of the pointing: n %d median %+.2f, 1.48 MAD %.2f; without: n %d median %+.2f, 1.48 MAD %.2f"
    % (
        veto or NEAR,
        (far & other).sum(),
        np.nanmedian(r[far & other]) if (far & other).any() else np.nan,
        (
            1.4826 * np.nanmedian(np.abs(r[far & other] - np.nanmedian(r[far & other])))
            if (far & other).any()
            else np.nan
        ),
        (far & ~other).sum(),
        np.nanmedian(r[far & ~other]),
        1.4826 * np.nanmedian(np.abs(r[far & ~other] - np.nanmedian(r[far & ~other]))),
    )
)
lowS = far & (s < 0.3)
print(
    "  the same for entries with s < 0.3: with n %d median %+.2f; without n %d median %+.2f"
    % (
        (lowS & other).sum(),
        np.nanmedian(r[lowS & other]) if (lowS & other).any() else np.nan,
        (lowS & ~other).sum(),
        np.nanmedian(r[lowS & ~other]),
    )
)

# ---- the map
inmap = keep & lev[uidx]
up, inv = np.unique(E["pix"][inmap], return_inverse=True)
inv = inv.ravel()
num = np.zeros((len(up), 128))
den = np.zeros((len(up), 128))
gg = g[uidx[inmap]][:, None]
np.add.at(num, inv, gg * X[inmap])
np.add.at(den, inv, gg**2 * W[inmap])
nsat = np.zeros(len(up))
np.add.at(nsat, inv, 1.0)
with np.errstate(all="ignore"):
    S = np.where(den > 0, num / den, np.nan)
    P0n = np.zeros((len(up), 128))
    np.add.at(P0n, inv, gg * XR[inmap])
    S0 = np.where(
        den > 0, P0n / den, np.nan
    )  # the same sum over the noise of the moment (as stored)
ax_in = alive.copy()
ax_in[64:] = False
ay_in = alive.copy()
ay_in[:64] = False
mx = np.nanmedian(S[:, ax_in], 1)
my = np.nanmedian(S[:, ay_in], 1)
m0 = np.nanmedian(S0[:, ax_in], 1)
tp, pp = hp.pix2ang(256, up, nest=True)
vp = np.stack([np.sin(tp) * np.sin(pp), np.sin(tp) * np.cos(pp), np.cos(tp)], 1)
thp = np.degrees(np.arccos(np.clip(vp @ bvec, -1, 1)))
sats = len(np.unique(np.stack([sysid[inmap], E["prn"][inmap]], 1), axis=0))
if save:
    np.savez(
        save,
        pix=up,
        mx=mx,
        my=my,
        m0=m0,
        theta=thp,
        nsat=nsat,
        units=units,
        alpha=alpha,
        lev=lev,
        uerr=uerr,
        sigs=np.array(sigs),
        alive=alive,
    )

db = lambda q: 10 * np.log10(np.maximum(q, 1e-4))
import time as _time

hot = qv > 10**0.1  # 5-min bins with the band's noise more than 1 dB over quiet
print(
    "band noise over quiet: %d of %d 5-min bins above 1 dB; largest x %.1f (%.1f dB) at %s UTC"
    % (
        hot.sum(),
        len(qv),
        qv.max(),
        10 * np.log10(qv.max()),
        _time.strftime("%H:%M", _time.gmtime(qt[np.argmax(qv)])),
    )
)
fig = plt.figure(figsize=(11.5, 8.4))
gs = fig.add_gridspec(
    2, 4, height_ratios=[1.25, 1], hspace=0.34, wspace=0.45, top=0.825
)
vmax = np.nanpercentile(db(mx), 99.8)
vmin = vmax - 45
noise_word = "moment's" if raw else "quiet"
a = fig.add_subplot(gs[0, 0:2])
m = sky(a, up, db(mx), cmap="viridis", vmin=vmin, vmax=vmax)
a.set_title("Median X input, whole sky")
cb = fig.colorbar(m, ax=a, location="left", fraction=0.035, pad=0.03)
cb.outline.set_visible(False)
cb.set_label("signal / %s noise per channel, dB" % noise_word)
# around the pointing on a scale of its own: the main beam is far above the rest of the sky
zin = thp < 17
zmax = np.nanmax(db(np.concatenate([mx[zin], my[zin]]))) if zin.any() else vmax
zmin = zmax - 40
a1 = fig.add_subplot(gs[0, 2])
mz = sky(a1, up, db(mx), down=256, zoom=12, cmap="viridis", vmin=zmin, vmax=zmax)
a1.set_title("X, around the pointing")
a2 = fig.add_subplot(gs[0, 3])
sky(a2, up, db(my), down=256, zoom=12, cmap="viridis", vmin=zmin, vmax=zmax)
a2.set_title("Y, around the pointing")
a2.set_ylabel("")
for a_ in (a1, a2):
    a_.set_xlabel("deg toward east", fontsize=8)
cb = fig.colorbar(mz, ax=[a1, a2], fraction=0.04, pad=0.03)
cb.outline.set_visible(False)
cb.set_label("dB (own scale)")

# profile against the angle from the pointing
a = fig.add_subplot(gs[1, 0:2])
edges = np.concatenate(
    [np.arange(0, 10, 0.5), np.arange(10, 30, 1.0), np.arange(30, 152.5, 2.5)]
)
mid = 0.5 * (edges[1:] + edges[:-1])
bi = np.digitize(thp, edges) - 1
CX, CY = "#1f5fa8", "#c2571a"
prof = {}
for vals, col, lab in ((m0, MUTED, "X0"), (mx, CX, "X"), (my, CY, "Y")):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = np.array(
            [
                [
                    (
                        np.nanpercentile(vals[bi == b], p_)
                        if (bi == b).sum() >= 8
                        else np.nan
                    )
                    for p_ in (16, 50, 84)
                ]
                for b in range(len(mid))
            ]
        )
    okb = np.isfinite(q[:, 1])
    prof[lab] = (mid[okb], db(q[okb, 1]))
    if lab == "X0":
        if not raw:
            a.plot(mid[okb], db(q[okb, 1]), color=col, lw=1.0, ls=(0, (4, 2)))
            j = np.flatnonzero(okb)[0]
            a.annotate(
                "X over the noise of the moment\n(as stored in the day files)",
                (mid[j], db(q[j, 1])),
                xytext=(0.04, 0.14),
                textcoords="axes fraction",
                color=MUTED,
                fontsize=7.5,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5),
            )
        continue
    a.fill_between(mid[okb], db(q[okb, 0]), db(q[okb, 2]), color=col, alpha=0.15, lw=0)
    a.plot(mid[okb], db(q[okb, 1]), color=col, lw=1.6)
    j = np.flatnonzero(okb)[-1]
    a.text(
        mid[j] * 1.04,
        db(q[j, 1]) + (1.8 if lab == "X" else -1.8),
        lab,
        color=INK,
        fontsize=9,
        va="center",
        fontweight="bold",
    )
a.set_xscale("log")
a.set_xlim(0.25, 200)
a.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
a.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50", "100"])
a.set_xlabel("angle from the pointing, deg")
a.set_ylabel("signal / noise per channel, dB")
a.grid(color=GRID, lw=0.5)
a.set_axisbelow(True)
a.set_title(
    "Median over pixels at each angle (band: 16th to 84th percentile)",
    fontsize=9,
    fontweight="normal",
    loc="left",
)

# levels per satellite, by signal
a = fig.add_subplot(gs[1, 2:4])
names = []
for u_ in sorted(set(range(len(sigs))), key=lambda q_: sigs[q_]):
    mu = (units[:, 0] == u_) & lev
    if not mu.any():
        continue
    x0 = len(names)
    sy, cd = sigs[u_].split("_", 1)
    names.append("%s\n%s" % (SYS.get(sy, sy), code(cd)))
    jit = np.linspace(-0.3, 0.3, mu.sum()) if mu.sum() > 1 else np.zeros(1)
    oo = np.argsort(units[mu, 2])
    a.errorbar(
        x0 + jit,
        10 * alpha[mu][oo],
        yerr=uerr[mu][oo],
        fmt="o",
        ms=3.2,
        color=CX,
        ecolor=MUTED,
        elinewidth=0.6,
        mew=0,
    )
a.axhline(0, color=MUTED, lw=0.6)
a.set_xticks(range(len(names)))
a.set_xticklabels(names, fontsize=7.5)
a.set_xlim(-0.6, len(names) - 0.4)
a.set_ylabel("level against the median satellite, dB")
a.grid(axis="y", color=GRID, lw=0.5)
a.set_axisbelow(True)
a.set_title(
    "One level per satellite and signal (%d of %d solved), in PRN order"
    % (lev.sum(), len(units)),
    fontsize=9,
    fontweight="normal",
    loc="left",
)
fig.suptitle(
    title, x=0.06, ha="left", y=0.985, fontsize=13, fontweight="bold", color=INK
)
sub = [
    "%d satellites, %d sky pixels (0.23°), %d of 128 inputs with signal; %d hourly pieces. Cross = pointing. No range or transmit-pattern term."
    % (sats, len(up), alive.sum(), max(pieces)),
    "Each satellite is divided by its own level before the sum, so the map reads as the band's median satellite. "
    "Satellites sharing a 5° × 45° cell agree to %.1f dB with the levels, %.1f dB without."
    % (
        1.4826 * np.median(np.abs(res1[mm])),
        1.4826 * np.median(np.abs(res0[mm] - np.median(res0[mm]))),
    ),
    (
        (
            "Noise = the quiet noise of each channel and input. A satellite near the pointing raised the band's noise by more than 1 dB in %d of %d five-minute bins (most: %.0f dB at %s UTC)."
            % (
                hot.sum(),
                len(qv),
                10 * np.log10(qv.max()),
                _time.strftime("%H:%M", _time.gmtime(qt[np.argmax(qv)])),
            )
        )
        if not raw
        else "Noise = the noise of the moment (as stored)."
    ),
]
if hot_db > 0:
    sub.append(
        "Left out: %d pixels beyond 10° from the pointing taken while the noise was more than %.0f dB over quiet (faint pixels of those minutes are not reliable)."
        % (hotentry.sum(), hot_db)
    )
if veto:
    sub.append(
        "Left out: pixels taken while another satellite was within %.0f° of the pointing (%d)."
        % (veto, (other & lev[uidx]).sum())
    )
fig.text(
    0.06, 0.945, "\n".join(sub), color=MUTED, fontsize=8, va="top", linespacing=1.35
)
fig.savefig(out)
print(
    out,
    "pixels",
    len(up),
    "sats",
    sats,
    "peak X dB %.1f at %.2f deg (as stored: %.1f)"
    % (np.nanmax(db(mx)), thp[np.nanargmax(mx)], np.nanmax(db(m0))),
)
for lab in ("X", "X0"):
    th_, v_ = prof[lab]
    print(
        "profile %-2s:" % lab,
        " ".join(
            "%.1f°:%.1f" % (t_, q_)
            for t_, q_ in zip(th_, v_)
            if t_ < 12 or abs(t_ % 10) < 1.3
        ),
    )
lv = {}
for i in np.flatnonzero(lev):
    lv.setdefault(sigs[units[i][0]], []).append((10 * alpha[i], int(units[i][2])))
nm = lambda sg: "%s %s" % (
    SYS.get(sg.split("_", 1)[0], sg.split("_", 1)[0]),
    code(sg.split("_", 1)[1]),
)
low = sorted((v_, nm(sg), p_) for sg, q_ in lv.items() for v_, p_ in q_)[:4]
fact(
    out,
    "%d satellites (%s), %s pixels. Median level per signal: %s; lowest: %s. The band's noise was more than 1 dB over quiet in %d of %d five-minute bins."
    % (
        sats,
        ", ".join(
            "%s %d" % (nm(sg), len({p_ for _, p_ in q_})) for sg, q_ in lv.items()
        ),
        format(len(up), ","),
        ", ".join(
            "%s %+.1f dB" % (nm(sg), np.median([v_ for v_, _ in q_]))
            for sg, q_ in lv.items()
        ),
        ", ".join("%s PRN %d %+.1f dB" % (s_, p_, v_) for v_, s_, p_ in low),
        hot.sum(),
        len(qv),
    ),
)
