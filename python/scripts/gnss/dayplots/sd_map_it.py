#!/usr/bin/env python3
"""sd_map_it.py = builds/beammaps_1210/sd_map.py with an iterative solver (LSMR), for fine pixels (12-17, dtv).
Joint sky fit of CHORD-minus-site carrier single differences (sd_solve.py *_res.npz, one band): one
phase per sky pixel B(pix) (nside --nside, bilinear over the 4 nearest pixels) solved together with every
solve's per-epoch clocks and per-arc constants. The baseline correction stays at each solve's own fit.
Gauge: a weak ridge on B (B's mean and its linear part over the sky are degenerate with the clocks and
with the baseline). Weights sin(el).

A hold-out test says whether B is a sky-fixed pattern: B is fitted on one set of solves (--train) and
applied to the others, whose clocks and arc constants are re-fitted with and without it; a real pattern
lowers the held-out residual.

    sd_map.py --train A_res.npz ... --test B_res.npz ... [--nside 16] [--out PREFIX]
"""
import argparse
import math

import healpy as hp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True)
ap.add_argument("--test", nargs="*", default=[])
ap.add_argument("--nside", type=int, default=16)
ap.add_argument("--ridge", type=float, default=1e-3)
ap.add_argument("--out", default="")
ap.add_argument("--tol", type=float, default=1e-9)
ap.add_argument("--nside2", type=int, default=0, help="a second, finer pixel level fitted jointly (its own --ridge2)")
ap.add_argument("--ridge2", type=float, default=1.0)
ap.add_argument("--per-file", action="store_true", help="also test each --test file alone")
ap.add_argument("--maxiter", type=int, default=200000)
a = ap.parse_args()
NPIX1 = 12 * a.nside ** 2; NPIX2 = 12 * a.nside2 ** 2
NPIX = NPIX1 + NPIX2


def load(files):
    d = {k: [] for k in ("sd", "ep", "arc", "el", "az")}
    ep_off = arc_off = 0
    for f in files:
        z = np.load(f)
        d["sd"].append(z["sd"] + z["E"] @ z["dENU"])  # the solve's baseline correction applied (its model term is -E.dENU)
        d["ep"].append(z["ep"].astype(np.int64) + ep_off)
        d["arc"].append(z["arc"].astype(np.int64) + arc_off)
        d["el"].append(z["el"])
        d["az"].append(z["az"])
        ep_off += int(z["ep"].max()) + 1
        arc_off += int(z["arc"].max()) + 1
    d = {k: np.concatenate(v) for k, v in d.items()}
    _, d["ep"] = np.unique(d["ep"], return_inverse=True)
    _, d["arc"] = np.unique(d["arc"], return_inverse=True)
    return d


def design(d, with_b):
    n = len(d["sd"])
    rows = np.arange(n)
    ne, na = d["ep"].max() + 1, d["arc"].max() + 1
    blocks = [sp.csr_matrix((np.ones(n), (rows, d["ep"])), shape=(n, ne)),
              sp.csr_matrix((np.ones(n), (rows, d["arc"])), shape=(n, na))]
    if with_b:
        pix, wts = hp.get_interp_weights(a.nside, np.radians(90 - d["el"]), np.radians(d["az"]))
        blocks.append(sp.csr_matrix((wts.T.ravel(), (np.repeat(rows, 4), pix.T.ravel())), shape=(n, NPIX1)))
        if a.nside2:
            pix, wts = hp.get_interp_weights(a.nside2, np.radians(90 - d["el"]), np.radians(d["az"]))
            blocks.append(sp.csr_matrix((wts.T.ravel(), (np.repeat(rows, 4), pix.T.ravel())), shape=(n, NPIX2)))
    return sp.hstack(blocks).tocsr(), ne, na


def solve(d, with_b, b_fixed=None):
    """LSMR on the weighted design (12-17: the sparse direct solve of sd_map.py does not finish at nside >= 32 on the pooled set).
    Only the pixels with data are unknowns; the ridge on B enters as extra rows."""
    y = d["sd"].copy()
    if b_fixed is not None:
        pix, wts = hp.get_interp_weights(a.nside, np.radians(90 - d["el"]), np.radians(d["az"]))
        y = y - (b_fixed[:NPIX1][pix] * wts).sum(0)
        if a.nside2:
            pix, wts = hp.get_interp_weights(a.nside2, np.radians(90 - d["el"]), np.radians(d["az"]))
            y = y - (b_fixed[NPIX1:][pix] * wts).sum(0)
    A, ne, na = design(d, with_b)
    cols = np.arange(A.shape[1])
    if with_b:
        used = np.flatnonzero(np.asarray(abs(A[:, ne + na:]).sum(0)).ravel() > 0) + ne + na
        cols = np.r_[np.arange(ne + na), used]
        A = A[:, cols]
    sw = np.sqrt(np.sin(np.radians(d["el"])))
    Aw = sp.diags(sw) @ A; yw = sw * y
    if with_b:
        npx = A.shape[1] - ne - na
        rr = np.where(cols[ne + na:] < ne + na + NPIX1, a.ridge, a.ridge2)
        R = sp.hstack([sp.csr_matrix((npx, ne + na)), sp.diags(np.sqrt(rr))])
        Aw = sp.vstack([Aw, R]).tocsr(); yw = np.r_[yw, np.zeros(npx)]
    # column scaling (Jacobi) speeds LSMR up a lot on clock + arc + pixel systems
    cn = np.sqrt(np.asarray(Aw.multiply(Aw).sum(0)).ravel()); cn[cn == 0] = 1.0
    sol = spl.lsmr(Aw @ sp.diags(1.0 / cn), yw, atol=a.tol, btol=a.tol, maxiter=a.maxiter)
    xs = sol[0] / cn
    x = np.zeros(ne + na + (NPIX if with_b else 0)); x[cols] = xs
    res = y - A @ xs
    w = sw ** 2
    s0 = math.sqrt(np.sum(w * res ** 2) / np.sum(w))
    return x, res, s0, ne, na


tr = load(a.train)
x0, r0, s00, _, _ = solve(tr, False)
x1, r1, s01, ne, na = solve(tr, True)
B = x1[ne + na:]
hit = np.bincount(hp.get_interp_weights(a.nside, np.radians(90 - tr["el"]), np.radians(tr["az"]))[0].ravel(), minlength=NPIX1)
print("train: %d SDs, %d epochs, %d arcs; weighted rms without B %.1f mm, with B %.1f mm; B over %d pixels (nside %d), rms %.1f mm"
      % (len(tr["sd"]), ne, na, 1e3 * s00, 1e3 * s01, int((hit > 0).sum()), a.nside, 1e3 * np.sqrt(np.mean(B[:NPIX1][hit > 0] ** 2))))
if a.test:
    te = load(a.test)
    _, _, t0, _, _ = solve(te, False)
    _, _, t1, _, _ = solve(te, False, b_fixed=B)
    print("held out: %d SDs; rms with clocks + arcs only %.1f mm, with the training B applied %.1f mm (%+.1f%% variance)"
          % (len(te["sd"]), 1e3 * t0, 1e3 * t1, 100 * (t1 ** 2 - t0 ** 2) / t0 ** 2))
    if a.per_file:
        for f in a.test:
            te1 = load([f])
            _, _, u0, _, _ = solve(te1, False)
            _, _, u1, _, _ = solve(te1, False, b_fixed=B)
            print("held out %s: %d SDs; %.1f -> %.1f mm (%+.1f%% variance)" % (f.split("/")[-1].replace("_res.npz", ""), len(te1["sd"]), 1e3 * u0, 1e3 * u1, 100 * (u1 ** 2 - u0 ** 2) / u0 ** 2))
if a.out:
    np.savez(a.out + ".npz", B=B, hit=hit, nside=a.nside)
