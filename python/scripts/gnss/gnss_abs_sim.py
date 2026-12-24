#!/usr/bin/env python3
"""gnss_abs_sim.py OUT_PREFIX (env ABS_PRIOR = the prior map) SEED AMP_MM DAY.npz [DAY.npz ...]   (12-24, dtv) can the solve of abs_gw.py find what the prior map
has wrong? The real days' geometry (their rows: satellites, seconds, arcs, directions) with MADE data:
  d = clock of the second (a random walk, 0.3 m per second) + a constant per arc pair + u . (0.01, -0.57, -0.17) m
      + lambda x (prior map + ERR) + 6 mm noise,
ERR = a smooth made error of the prior (AMP_MM rms, waves of 8-30 deg on the sky). Writes OUT_PREFIX_<i>.npz (rows only)
for `abs_gw.py --rows=...` and OUT_PREFIX_truth.npz (the waves). abs_sim_check.py compares the solve's cells with ERR."""
import sys
import numpy as np
pre, seed, amp = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]) * 1e-3
rng = np.random.default_rng(seed)
LAM = 299792458.0 / 1202.025e6
import os
g_ = np.load(os.environ["ABS_PRIOR"])
k_ = np.isfinite(g_["phase"])
G = np.full((182, 182), np.nan + 0j)
G[np.floor(g_["x"][k_]).astype(int) + 91, np.floor(g_["y"][k_]).astype(int) + 91] = np.exp(2j * np.pi * g_["phase"][k_])
nw = 12
kx, ky = [], []
for _ in range(nw):
    wl, th = rng.uniform(8, 30), rng.uniform(0, 2 * np.pi)
    kx.append(2 * np.pi / wl * np.cos(th)); ky.append(2 * np.pi / wl * np.sin(th))
kx, ky, ph = np.array(kx), np.array(ky), rng.uniform(0, 2 * np.pi, nw)
err = lambda x, y: amp * np.sqrt(2.0 / nw) * np.cos(np.outer(x, kx) + np.outer(y, ky) + ph).sum(1)
np.savez(pre + "_truth.npz", kx=kx, ky=ky, ph=ph, amp=amp, nw=nw)
for i, f in enumerate(sys.argv[4:]):
    R = np.load(f, allow_pickle=True)["rows"].copy()
    el, az = R[:, 4], np.radians(R[:, 5]); za = 90 - el
    x, y = za * np.sin(az), za * np.cos(az)
    # the prior exactly as abs_gw.py reads it (so that the made data hold prior + ERR and nothing else)
    xs, ys = x - 0.5, y - 0.5
    i0, j0 = np.floor(xs).astype(int), np.floor(ys).astype(int); fx, fy = xs - i0, ys - j0
    i0, j0 = np.clip(i0 + 91, 0, 180), np.clip(j0 + 91, 0, 180)
    zz = (1 - fx) * (1 - fy) * G[i0, j0] + fx * (1 - fy) * G[i0 + 1, j0] + (1 - fx) * fy * G[i0, j0 + 1] + fx * fy * G[i0 + 1, j0 + 1]
    gp = np.where(np.abs(zz) > 0.3, np.angle(zz) / (2 * np.pi), 0.0)
    # unwrapped along each arc pair, as a carrier would be
    _, arc = np.unique(R[:, [0, 6, 7, 8]], axis=0, return_inverse=True); arc = arc.ravel()
    o = np.lexsort((R[:, 2], arc))
    gu = gp.copy()
    b = np.r_[0, np.flatnonzero(np.diff(arc[o]) != 0) + 1, len(o)]
    for s, e in zip(b[:-1], b[1:]):
        gu[o[s:e]] = np.unwrap(2 * np.pi * gp[o[s:e]]) / (2 * np.pi)
    uh, ei = np.unique(R[:, 1], return_inverse=True)
    clock = np.cumsum(rng.normal(0, 0.3, len(uh)))
    u = np.column_stack([np.cos(np.radians(el)) * np.sin(az), np.cos(np.radians(el)) * np.cos(az), np.sin(np.radians(el))])
    R[:, 3] = clock[ei] + rng.normal(0, 50.0, arc.max() + 1)[arc] + u @ np.array([0.01, -0.57, -0.17]) + LAM * gu + err(x, y) + rng.normal(0, 0.006, len(R))
    np.savez("%s_%d.npz" % (pre, i), rows=R)
    print("%s_%d.npz: %d rows, made error %.2f mm rms over them" % (pre, i, len(R), 1e3 * err(x, y).std()))
