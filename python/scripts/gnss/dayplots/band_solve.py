#!/usr/bin/env python3
"""band_solve.py CACHE_DIR OUT.npz FILE:SIGNAL [FILE:SIGNAL ...] [--hot DB] [--veto DEG] [--raw]

One signal-over-noise map per input from every satellite of every system in a band (the power day files of
gnss_rec_power.py, reduced by band_cache.py), and how far each satellite is from the map made without it.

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
and everything else seen at that time read low. --raw uses the day file's sums as stored.

LEFT OUT (--hot DB, default 3; 0 = keep all): pixels farther than 10 deg from the pointing taken while their signal's
noise was more than DB over quiet. The quiet-noise step uses the 5-min bin's median noise, but under a satellite
crossing the main beam the noise changes several-fold within a bin, so a faint pixel of those minutes is off by a
good part of the noise (12-24: such pixels scatter 2.1 to 3.0 dB about the fit against 1.6 to 2.0 dB otherwise).

NOT applied: range and the satellites' transmit patterns (for navigation satellites the two nearly cancel on the
ground by design; neither is in the day files). --veto DEG leaves out entries taken while ANOTHER satellite of the
band was within DEG of the pointing (from the series' directions).

OUT: pix (nside 256 NESTED), theta (deg from the pointing), S [pixel, input] signal over quiet noise per channel, nsat;
units [signal index, catnum, prn, kind], alpha (log10 level), lev (levelled?), uerr (dB), sigs; alive [input];
dev_*: per levelled satellite and nside-64 pixel that another satellite shares, dB of the satellite over the map made
without it, for the X inputs and the Y inputs (dev_unit, dev_pix, dev_theta, dev_x, dev_y); q_t, q_ratio the band's
noise over quiet per 5-min bin; att: the counts the figure prints."""
import os, sys, numpy as np, healpy as hp
from common import *
from band_cache import cache_name

argv = sys.argv[1:]
veto = None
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
cdir, out = argv[:2]
DTH, DPH, TH_MIN, NMIN, SMIN, NEAR = 5.0, 45.0, 10.0, 4, 0.03, 4.0


# ---- entries of every signal
E = dict(
    sig=[], sysm=[], pix=[], kind=[], cat=[], prn=[], tmean=[], nrow=[], long=[], qe=[]
)
Xs = []
Ws = []
near_t = []
sigs = []
pieces = set()
qtab = {}
for a in argv[2:]:
    path, sig = a.rsplit(":", 1)
    z = np.load(cache_name(cdir, path))
    n = len(z["pix"])
    sigs.append(sig)
    pieces.add(int(z["pieces"]))
    k = z["kind"]
    use = (
        k == 0 if (k == 0).any() else np.ones(n, bool)
    )  # kind 0 (data symbols removed) where the signal has it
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
W = np.concatenate(Ws).astype(np.float64)
del Xs, Ws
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
if not inmap.any():
    raise SystemExit("no satellite of %s could be levelled" % ",".join(sigs))
up, inv = np.unique(E["pix"][inmap], return_inverse=True)
inv = inv.ravel()
gg = g[uidx[inmap]][:, None]
num, den = np.zeros((2, len(up), 128))
np.add.at(num, inv, gg * X[inmap])
np.add.at(den, inv, gg**2 * W[inmap])
nsat = np.bincount(inv, minlength=len(up))
with np.errstate(all="ignore"):
    S = np.where(den > 0, num / den, np.nan)
tp, pp = hp.pix2ang(256, up, nest=True)
vp = np.stack([np.sin(tp) * np.sin(pp), np.sin(tp) * np.cos(pp), np.cos(tp)], 1)
thp = np.degrees(np.arccos(np.clip(vp @ bvec, -1, 1)))
# ---- each satellite against the map without it, in nside-64 pixels
p64 = E["pix"][inmap] >> 4
key, ki = np.unique(uidx[inmap].astype(np.int64) << 32 | p64, return_inverse=True)
ki = ki.ravel()
ku, kp = key >> 32, key & 0xFFFFFFFF
pp64, pi = np.unique(kp, return_inverse=True)
# a satellite with two codes in the band is left out with both
_, usat = np.unique(
    np.stack(
        [[sysid[uidx == u][0] for u in range(len(units))], units[:, 1], units[:, 2]], 1
    ),
    axis=0,
    return_inverse=True,
)
_, si = np.unique(usat.ravel()[ku].astype(np.int64) << 32 | kp, return_inverse=True)
dev = {}
for nm, use_in in (("x", np.arange(128) < 64), ("y", np.arange(128) >= 64)):
    m = alive & use_in
    a1 = np.bincount(ki, (gg * X[inmap][:, m]).sum(1), len(key))
    a2 = np.bincount(ki, (gg**2 * W[inmap][:, m]).sum(1), len(key))
    r1 = np.bincount(pi, a1, len(pp64))[pi] - np.bincount(si, a1)[si]
    r2 = np.bincount(pi, a2, len(pp64))[pi] - np.bincount(si, a2)[si]
    with np.errstate(all="ignore"):
        q = 10 * np.log10((a1 / a2) / (r1 / r2))
    dev[nm] = np.where((r2 > 1e-9 * a2) & np.isfinite(q), q, np.nan)
k = np.isfinite(dev["x"]) | np.isfinite(dev["y"])
t6, p6 = hp.pix2ang(64, kp, nest=True)
v6 = np.stack([np.sin(t6) * np.sin(p6), np.sin(t6) * np.cos(p6), np.cos(t6)], 1)
np.savez(
    out,
    pix=up,
    theta=thp,
    S=S.astype(np.float32),
    nsat=nsat,
    units=units,
    alpha=alpha,
    lev=lev,
    uerr=uerr,
    sigs=np.array(sigs),
    alive=alive,
    dev_unit=ku[k],
    dev_pix=kp[k],
    dev_theta=np.degrees(np.arccos(np.clip(v6 @ bvec, -1, 1)))[k],
    dev_x=dev["x"][k],
    dev_y=dev["y"][k],
    q_t=qt,
    q_ratio=qv,
    sats=len(
        np.unique(np.stack([sysid[inmap], E["cat"][inmap], E["prn"][inmap]], 1), axis=0)
    ),
    pieces=max(pieces),
    hot=hotentry.sum(),
    hot_db=hot_db,
    agree=1.4826 * np.median(np.abs(res1[mm])),
    agree0=1.4826 * np.median(np.abs(res0[mm] - np.median(res0[mm]))),
)
print(out, "pixels", len(up), "satellite pixels with another satellite", k.sum())
