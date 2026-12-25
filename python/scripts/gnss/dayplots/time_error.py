#!/usr/bin/env python3
"""time_error.py FILE SIGNAL OUT.png: the day's time-error series (gnss_rec_phase.py, group time_error) as pictures."""
import sys, time, numpy as np, h5py
from common import *

path, sig, out = sys.argv[1:4]
pace = Pace()
with h5py.File(path, "r") as f:
    g = f[sig + "/time_error"]
    d = {
        k: read(g[k], pace)
        for k in (
            "model_ps",
            "resid_ps",
            "nsat",
            "err_ps",
            "first",
            "rec",
            "utc0",
            "fs",
        )
    }
t = d["utc0"] + d["first"] / d["fs"]
o = np.argsort(t)
d = {k: v[o] for k, v in d.items()}
t = t[o]
res, mod, ns = d["resid_ps"].astype(float), d["model_ps"].astype(float), d["nsat"]
dt = float(np.median(d["rec"] / d["fs"]))
day0 = np.floor(t[0] / 86400) * 86400
hr = (t - day0) / 3600
nsw = np.median(ns, 1)
ok = np.isfinite(res).all(1) & np.isfinite(mod).all(1)
rr_ = np.sqrt(np.nanmean(res**2, 1))
rm = np.sqrt(np.nanmean((mod - np.nanmean(mod, 1)[:, None]) ** 2, 1))
C1, C2, C3 = "#1f6fb4", "#c8552b", "#52606d"
fig = plt.figure(figsize=(11.5, 8.6))
gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.22, height_ratios=[1, 1, 1], top=0.86)
# (a) three seconds of records
a = fig.add_subplot(gs[0, :])
run = np.flatnonzero(
    ok[:-2]
    & ok[1:-1]
    & ok[2:]
    & (np.abs(np.diff(t)[:-1] - 96 * dt) < 1e-3)
    & (np.abs(np.diff(t)[1:] - 96 * dt) < 1e-3)
    & (nsw[:-2] >= 6)
)
i = run[len(run) // 2]
x = np.arange(3 * 96) * dt
m3 = mod[i : i + 3].ravel()
r3 = res[i : i + 3].ravel()
a.plot(x, m3 - m3.mean(), color=C2, lw=1.4, label="time-code model")
a.plot(
    x,
    m3 - m3.mean() + r3,
    color=C1,
    lw=0,
    marker="o",
    ms=2.2,
    label="model + what the satellites add (the time-base delay)",
)
a.plot(x, r3 - 110, color=C3, lw=0.8, label="what the model leaves (shifted down)")
a.set_xlabel("seconds from %s UTC" % time.strftime("%H:%M:%S", time.gmtime(t[i])))
a.set_ylabel("delay, ps")
a.set_title("Three seconds at 10.5 ms per record (%d satellites)" % int(nsw[i]))
a.set_ylim(-135, 150)
a.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
a.grid(color=GRID, lw=0.5)
# (b) rms per 5 min
a = fig.add_subplot(gs[1, 0])
b = np.floor(hr * 12).astype(int)
ub = np.unique(b)
q = lambda v: np.array(
    [
        (
            np.sqrt(np.mean(v[(b == k) & ok] ** 2))
            if ((b == k) & ok).sum() > 20
            else np.nan
        )
        for k in ub
    ]
)
a.plot(ub / 12, q(rm), color=C2, lw=1.2, label="time-code model")
a.plot(ub / 12, q(rr_), color=C1, lw=1.2, label="left after the model")
a.set_ylabel("rms per record, ps")
a.set_xlabel("UTC hour")
a.set_title("Through the day, 5-min bins")
a.set_ylim(0, None)
a.legend(frameon=False, fontsize=8)
a.grid(color=GRID, lw=0.5)
# (c) satellites in the mean
a = fig.add_subplot(gs[1, 1])
a.plot(ub / 12, [np.median(nsw[b == k]) for k in ub], color=C3, lw=1.2)
a.set_ylabel("satellites in the mean")
a.set_xlabel("UTC hour")
a.set_title("Satellites per record (median)")
a.set_ylim(0, None)
a.grid(color=GRID, lw=0.5)
# (d) spectrum
a = fig.add_subplot(gs[2, 0])
fr = np.fft.rfftfreq(96, dt)[1:]
P = (
    lambda v: np.median(
        np.abs(np.fft.rfft(v[ok] - v[ok].mean(1)[:, None], axis=1))[:, 1:] ** 2, 0
    )
    * 2
    * dt
    / 96
)
a.loglog(fr, np.sqrt(P(mod)), color=C2, lw=1.2, label="time-code model")
a.loglog(fr, np.sqrt(P(res)), color=C1, lw=1.2, label="left after the model")
a.axvspan(fr[0] * 0.9, 2.0, color=GRID, alpha=0.6, lw=0)
a.text(
    1.02,
    a.get_ylim()[0] * 1.3,
    "below ~2 Hz removed\nby construction",
    fontsize=6.5,
    color=MUTED,
    va="bottom",
)
a.set_xlim(fr[0] * 0.9, fr[-1] * 1.1)
a.set_xlabel("Hz")
a.set_ylabel("ps / sqrt(Hz), median window")
a.set_title("Spectrum within a 1-s window")
a.legend(frameon=False, fontsize=8)
a.grid(color=GRID, lw=0.5, which="both")
# (e) residual rms against satellites
a = fig.add_subplot(gs[2, 1])
ks = [k for k in range(1, 13) if ((nsw == k) & ok).sum() > 50]
a.plot(
    ks,
    [np.median(rr_[(nsw == k) & ok]) for k in ks],
    color=C1,
    marker="o",
    ms=4,
    lw=1.2,
)
for k in ks:
    lo, hi = np.percentile(rr_[(nsw == k) & ok], [16, 84])
    a.plot([k, k], [lo, hi], color=C1, lw=1)
a.set_xlabel("satellites in the mean")
a.set_ylabel("rms left after the model, ps")
a.set_title("Residual by satellites in the mean (median, 16-84 %)")
a.set_ylim(0, None)
a.grid(color=GRID, lw=0.5)
tot = np.sqrt(np.mean(rr_[ok] ** 2))
totm = np.sqrt(np.mean(rm[ok] ** 2))
fig.suptitle(
    "Time error per 10.5-ms record from GuoWang 1202 MHz, %s"
    % time.strftime("%Y-%m-%d", time.gmtime(t[0])),
    x=0.06,
    y=0.97,
    ha="left",
    fontsize=13,
    fontweight="bold",
    color=INK,
)
fig.text(
    0.06,
    0.935,
    "%d one-second windows (%.1f h with satellites tracked), %s to %s UTC. Model %.1f ps rms; %.1f ps rms left (stated error from the scatter between satellites: %.1f ps).\nThe delay of the time base is model + what is left. Each satellite's records are taken against its own quadratic over the window, so what is left has no mean, slope or curvature within a second: changes only, no absolute offset."
    % (
        len(t),
        len(t) * 96 * dt / 3600,
        time.strftime("%H:%M", time.gmtime(t[0])),
        time.strftime("%H:%M", time.gmtime(t[-1])),
        totm,
        tot,
        np.sqrt(np.nanmean(d["err_ps"][ok].astype(float) ** 2)),
    ),
    color=MUTED,
    fontsize=8,
    va="top",
)
fig.savefig(out)
print(
    out,
    "windows",
    len(t),
    "model rms %.2f resid rms %.2f" % (totm, tot),
    "read GB %.2f" % (pace.n / 1e9),
)
fact(
    out,
    "%s one-second windows; time-code model %.1f ps rms, %.1f ps rms left after it."
    % (format(len(t), ","), totm, tot),
)
