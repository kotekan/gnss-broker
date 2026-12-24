#!/usr/bin/env python3
"""abs_sim_check.py TRUTH.npz SOLVED.npz [WMIN=20]   (12-24, dtv) the cells of an abs_gw.py solve on made data against the
made error of the prior. A constant and a plane in the direction (the position unknown) cannot be told from the map
by this solve, so both are fitted out of truth and solve alike before they are compared."""
import sys
import numpy as np
T, S = np.load(sys.argv[1]), np.load(sys.argv[2], allow_pickle=True)
wmin = float(sys.argv[3]) if len(sys.argv) > 3 else 20
x, y, m, w = S["cell_x"], S["cell_y"], S["cell_m"], S["cell_w"]
tr = float(T["amp"]) * np.sqrt(2.0 / int(T["nw"])) * np.cos(np.outer(x, T["kx"]) + np.outer(y, T["ky"]) + T["ph"]).sum(1)
g = w >= wmin
za = np.radians(np.hypot(x[g], y[g])); az = np.arctan2(x[g], y[g])
A = np.column_stack([np.ones(g.sum()), np.sin(za) * np.sin(az), np.sin(za) * np.cos(az), np.cos(za)])
a = tr[g] - A @ np.linalg.lstsq(A, tr[g], rcond=None)[0]
b = m[g] - A @ np.linalg.lstsq(A, m[g], rcond=None)[0]
print("%s: %d cells with weight >= %g: made error %.2f mm rms, solved %.2f mm; solved on made: slope %+.3f, r %+.3f; solved minus made %.2f mm rms" % (
    sys.argv[2].split("/")[-1], g.sum(), wmin, 1e3 * a.std(), 1e3 * b.std(), (a * b).sum() / (a * a).sum(), np.corrcoef(a, b)[0, 1], 1e3 * (b - a).std()))
