#!/usr/bin/env python3
"""gnss_abs_gw.py GWS_CHORD.npz GWGRID_STANDALONE.npz --gold=GOLD.npz [T0 T1 gps s] OUT.npz   (12-24, dtv; KV: the complex maps
against the standalone as a daily product). The array sum of the 10-ms stream against the standalone, sample by sample, for
one day of GuoWang 1202 MHz. From sd_clock2.py (same inputs, same solve):
  d = phase range CHORD (stream's phase series through gw_chord_model.py) minus the standalone's, at CHORD's seconds.
  1. With a PRIOR map (--gold, range / lambda in cycles, dish 0 frame) taken out along each arc: one clock per second, one
     constant per arc pair, the position and time tag of the difference, AND one unknown per 2-deg sky cell for what the
     prior has wrong (--cell=DEG, 0 for none), robustly. The prior is there to count the cycles along an arc and to make
     the clock; without the cell unknowns the day is pulled toward the prior (12-23: a prior moved by (11, 7) deg came
     back in the day at 0.42 of its size).
  2. EVERY sample of a second that has a clock, with or without a prior value: r = d - clock - position terms. Within a
     piece (satellite, CHORD arc, standalone arc) r is the array's pattern along the track plus ONE unknown constant.
  3. Levelled: a piece's constant is the circular mean of r / lambda - prior over its samples that have a prior
     (>= 30 of them), so the day sits on the prior's zero; pieces without that many stay unlevelled (level 0) and are
     kept, for a later solve over days.
OUT: per sample cat, prn, hop, t (gps s), el, az, piece, level, zeta = exp(2 pi i (r / lambda - piece constant)) in the
PRIOR'S FRAME AND SIGN (range / lambda = +arg(b / standalone); phase referred to dish 0 because the solved position is
taken out), prior (cycles, NaN where none); the clock series; the solved terms. Input e against the standalone is
zeta x D_e of the complex sums (rec_cplx / p12cplx) of the same pixel."""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla
C, LAM = 299792458.0, 299792458.0 / 1202.025e6
ROWS = [v.split("=")[1].split(",") for v in sys.argv if v.startswith("--rows=")]
mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))
outp = [v for v in sys.argv[1:] if v.endswith(".npz") and not v.startswith("--")][2 if not ROWS else 0:]
if ROWS:
    # several days solved as one: each day file's matched differences, seconds and arcs kept apart by the day's number
    Rs = []
    for i_, f_ in enumerate(ROWS[0]):
        r_ = np.load(f_, allow_pickle=True)["rows"].copy()
        r_[:, 1] += i_ * 2.0 ** 40; r_[:, 6] += i_ * 1e6
        Rs.append(r_)
    R = np.concatenate(Rs)
    print("%d day files, %d matched differences" % (len(Rs), len(R)))
else:
    a, b = ({k: z[k] for k in z.files} for z in (np.load(sys.argv[1]), np.load(sys.argv[2])))  # as dicts: an npz re-reads an array at every a["x"]
    num = [v for v in sys.argv[3:] if not v.endswith(".npz") and not v.startswith("--")]
    T0, T1 = (float(num[0]), float(num[1])) if len(num) >= 2 else (b["t"].min(), b["t"].max())
    # the range rate of every CHORD sample, from the satellite positions of the model: a time tag that is off by dt moves the
    # difference by (range rate) x dt, 7 mm per microsecond for a LEO, so dt is a fourth unknown beside the position
    def ecef(lat, lon, h):
        a_, f = 6378137.0, 1 / 298.257223563
        e2 = f * (2 - f); sl, cl = np.sin(np.radians(lat)), np.cos(np.radians(lat))
        N = a_ / np.sqrt(1 - e2 * sl * sl)
        return np.array([(N + h) * cl * np.cos(np.radians(lon)), (N + h) * cl * np.sin(np.radians(lon)), (N * (1 - e2) + h) * sl])
    rho = np.linalg.norm(a["sx"] - ecef(49.31996774, -119.62262484, 532.53), axis=1)
    rr = np.full(len(rho), np.nan)
    o_ = np.lexsort((a["t"], a["arc"], a["prn"]))
    g_ = np.gradient(rho[o_], a["t"][o_])
    edge = np.r_[True, (np.diff(a["arc"][o_]) != 0) | (np.diff(a["prn"][o_]) != 0) | (np.diff(a["t"][o_]) > 1.5)]
    g_[edge | np.r_[edge[1:], True]] = np.nan
    rr[o_] = g_
    rows, SEP = [], []
    for prn in np.unique(a["prn"]):
        ka = np.flatnonzero((a["prn"] == prn) & (a["t"] >= T0) & (a["t"] <= T1) & np.isfinite(a["y"]) & np.isfinite(rr))
        kb = np.flatnonzero((b["prn"] == prn) & np.isfinite(b["y"]))
        if len(ka) < 20 or len(kb) < 20:
            continue
        kb = kb[np.argsort(b["t"][kb])]
        tb, yb, ab, xb = b["t"][kb], b["y"][kb], b["arc"][kb], b["sx"][kb]
        for i in ka:
            t = a["t"][i]
            j = np.searchsorted(tb, t)
            if j < 2 or j > len(tb) - 2:
                continue
            s = slice(j - 2, j + 2)
            if tb[j + 1] - tb[j - 2] > 4.5 or len(set(ab[s])) != 1:
                continue
            x = tb[s] - t
            # cubic through the four (Lagrange at 0); y moves by km over them, so take the first out before
            w = np.array([np.prod([(0 - x[m]) / (x[k] - x[m]) for m in range(4) if m != k]) for k in range(4)])
            ys = yb[s][0] + (w * (yb[s] - yb[s][0])).sum()
            # the same code is used by several GuoWang satellites: is it the same satellite in both? its place in the two
            # models, the standalone's taken to CHORD's instant
            SEP.append(float(np.linalg.norm(a["sx"][i] - (w[:, None] * xb[s]).sum(0))))
            if SEP[-1] > 2000.0:
                continue
            rows.append((prn, a["hop"][i], t, a["y"][i] - ys, a["el"][i], a["az"][i], a["arc"][i], ab[j], a["cat"][i], rr[i]))
    R = np.array(rows)
    SEP = np.array(SEP)
    print("matched by code and time: %d; the satellite's place in the two models differs by under 100 m in %d, 100 m - 2 km in %d, over 2 km (another satellite with the same code: left out) in %d" % (
        len(SEP), (SEP < 100).sum(), ((SEP >= 100) & (SEP <= 2000)).sum(), (SEP > 2000).sum()))
# satellites whose broadcast clock cannot be trusted (--leave=FILE.json: cat, from, to in UTC): out of the solve and of
# the day's series. The rows of a day file keep them (they are taken out again here when days are solved together).
LEAVE = [v.split("=")[1] for v in sys.argv if v.startswith("--leave=")]
if LEAVE:
    import calendar, json, time
    gps = lambda u_: -np.inf if u_ is None else calendar.timegm(time.strptime(u_, "%Y-%m-%dT%H:%M:%SZ")) - 315964800 + 18
    drop = np.zeros(len(R), bool)
    for e_ in json.load(open(LEAVE[0]))["leave"]:
        lo_, hi_ = gps(e_.get("from")), -gps(None) if e_.get("to") is None else gps(e_["to"])
        m_ = (R[:, 8] == e_["cat"]) & (R[:, 2] >= lo_) & (R[:, 2] <= hi_)
        if m_.any():
            print("left out: %d samples of %d (%s)" % (m_.sum(), e_["cat"], e_["why"][:60]))
        drop |= m_
else:
    drop = np.zeros(len(R), bool)
ROWS_OUT = R.copy()
R = R[~drop]
prn, hop, t, d, el, az = R[:, 0].astype(int), R[:, 1].astype(np.int64), R[:, 2], R[:, 3], R[:, 4], R[:, 5]
u = np.column_stack([np.cos(np.radians(el)) * np.sin(np.radians(az)), np.cos(np.radians(el)) * np.cos(np.radians(az)), np.sin(np.radians(el)), R[:, 9] * 1e-6])
if "--no4" in sys.argv:  # test: no time tag unknown
    u[:, 3] = 0.0
_, arc = np.unique(R[:, [0, 6, 7, 8]], axis=0, return_inverse=True); arc = arc.ravel()
# THE ARRAY'S OWN PHASE over the sky is in the difference: tenths of a cycle and more between sidelobes, half a cycle
# across a null. It is what the gold map (CHORD minus standalone, gwabs_1220) measured; taken out here from that map,
# unwrapped along each arc; where the map has no value or a step it cannot be sure of, the arc ends.
GOLD = [v for v in sys.argv if v.startswith("--gold=")]
CELL_SIGMA = float(([v.split("=")[1] for v in sys.argv if v.startswith("--cell-sigma=")] + ["0.03"])[0])  # m
CELL = float(([v.split("=")[1] for v in sys.argv if v.startswith("--cell=")] + ["2"])[0])  # deg; 0: no map unknowns
RAW = dict(prn=prn.copy(), hop=hop.copy(), t=t.copy(), d=d.copy(), el=el.copy(), az=az.copy(), u=u.copy(), arc=arc.copy(), cat=R[:, 8].astype(np.int64))
if GOLD:
    f, dx, dy = (GOLD[0].split("=")[1].split(",") + ["0", "0"])[:3]
    g_ = np.load(f)
    k_ = np.isfinite(g_["phase"])
    G = np.full((182, 182), np.nan + 0j)
    G[np.floor(g_["x"][k_]).astype(int) + 91, np.floor(g_["y"][k_]).astype(int) + 91] = np.exp(2j * np.pi * g_["phase"][k_])
    za = 90.0 - el
    xs, ys = za * np.sin(np.radians(az)) + float(dx) - 0.5, za * np.cos(np.radians(az)) + float(dy) - 0.5
    i0, j0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - i0, ys - j0
    i0, j0 = np.clip(i0 + 91, 0, 180), np.clip(j0 + 91, 0, 180)
    zz = (1 - fx) * (1 - fy) * G[i0, j0] + fx * (1 - fy) * G[i0 + 1, j0] + (1 - fx) * fy * G[i0, j0 + 1] + fx * fy * G[i0 + 1, j0 + 1]
    gp = np.where(np.abs(zz) > 0.3, np.angle(zz) / (2 * np.pi), np.nan)
    RAW["prior"] = gp.copy()
    new, nxt, used = np.full(len(d), -1), 0, 0
    for a_ in np.unique(arc):
        k = np.flatnonzero(arc == a_)
        k = k[np.argsort(t[k])]
        fin = np.isfinite(gp[k])
        stp = np.r_[False, np.abs(np.diff(gp[k]) - np.round(np.diff(gp[k]))) > 0.25] | np.r_[False, ~fin[:-1]]
        seg = np.cumsum(stp | ~fin)
        for sg in np.unique(seg[fin]):
            q = k[fin & (seg == sg)]
            if len(q) < 30:
                continue
            d[q] = d[q] - LAM * np.unwrap(2 * np.pi * gp[q]) / (2 * np.pi)
            new[q] = nxt; nxt += 1; used += len(q)
    print("gold map %s moved by (%s, %s) deg taken out: %d of %d samples have it, in %d pieces" % (f.split("/")[-1], dx, dy, used, len(d), nxt))
    arc = new
keep = (el >= 10) & (arc >= 0)
def cut(m):
    global prn, hop, t, d, el, az, u, arc
    prn, hop, t, d, el, az, u, arc = (v[m] for v in (prn, hop, t, d, el, az, u, arc))
cut(keep)
for _ in range(2):  # arcs of a minute or more, seconds with 3 or more satellites
    _, ai = np.unique(arc, return_inverse=True); cut(np.bincount(ai)[ai] >= 60)
    _, ei = np.unique(hop, return_inverse=True); cut(np.bincount(ei)[ei] >= 3)
print("%d samples of %d satellites in %d arc pairs over %.0f min; %d seconds, satellites per second median %d" % (
    len(d), len(np.unique(prn)), len(np.unique(arc)), (t.max() - t.min()) / 60, len(np.unique(hop)), np.median(np.bincount(np.unique(hop, return_inverse=True)[1]))))
def solve(m, pos=None, its=6):
    """-> (hops, clock [m] per hop, position, residuals on m, weights)"""
    uh, ei = np.unique(hop[m], return_inverse=True); ua, ai = np.unique(arc[m], return_inverse=True)
    n = m.sum(); r = np.arange(n); ne, na = len(uh), len(ua)
    cols = [sp.csr_matrix((np.ones(n), (r, ei)), shape=(n, ne)), sp.csr_matrix((np.ones(n), (r, ai)), shape=(n, na))]
    y = d[m].copy()
    if pos is None:
        cols.append(sp.csr_matrix(u[m]))
    else:
        y = y - u[m] @ pos
    # what the prior map has wrong, as one unknown per 2-deg sky cell: without it the clock of a second (3-4 satellites)
    # takes a share of every error of the prior and the day comes out pulled toward the prior
    za_ = 90 - el[m]
    cid = ((np.floor(za_ * np.sin(np.radians(az[m])) / CELL) + 100) * 1000 + np.floor(za_ * np.cos(np.radians(az[m])) / CELL) + 100).astype(np.int64)
    uc_, ci_ = np.unique(cid, return_inverse=True)
    if CELL > 0:
        cols.append(sp.csr_matrix((np.ones(n), (r, ci_)), shape=(n, len(uc_))))
    A = sp.hstack(cols).tocsr()
    # every sample has exactly one clock unknown, so the clocks are eliminated exactly (their block of the normal
    # matrix is diagonal) and what is left (arc constants, position, cells: a few thousand) is solved dense.
    # A direct sparse solve of the whole system with the cells in took more than an hour (fill-in).
    E, B = A[:, :ne].tocsr(), A[:, ne:].tocsr()
    w = np.ones(n)
    global WEAK, CELLS
    # the clock difference is tens of km: take each second's median out first, or the elimination loses the millimetres
    # ... and each arc's (the carrier constants are thousands of km), in turn, so that the unknowns left are small and
    # the small ridge cannot pull on them (with constants of 2e6 m a ridge of 1e-6 left 2 m of residual)
    def gmed(v, gi):
        o = np.argsort(gi, kind="stable")
        return np.array([np.median(p) for p in np.split(v[o], np.cumsum(np.bincount(gi))[:-1])])
    y0 = np.zeros(ne)
    for _ in range(6):
        y = y - gmed(y, ai)[ai]
        h_ = gmed(y, ei); y0 += h_; y = y - h_[ei]
    # a cell is held to the prior with CELL_SIGMA against a sample's 10 mm: where the day's tracks cannot tell a cell's
    # error from the clock or an arc's constant (a few tens of directions each day), the prior stands
    ncell = len(uc_) if CELL > 0 else 0
    hold = np.zeros(B.shape[1]); hold[B.shape[1] - ncell:] = (0.010 / CELL_SIGMA) ** 2
    for it_ in range(its):
        W = sp.diags(w)
        de = np.maximum(np.asarray(E.T @ w).ravel(), 1e-12)
        EB = (E.T @ W @ B).tocsr()
        Nbb = (B.T @ W @ B).toarray()
        S = Nbb - (EB.T @ sp.diags(1 / de) @ EB).toarray()
        rhs = B.T @ (w * y) - EB.T @ ((E.T @ (w * y)) / de)
        S[np.diag_indices_from(S)] += 1e-6 * np.maximum(np.diag(Nbb), 1e-9) + hold
        xb = sla.solve(S, rhs, assume_a="pos")
        if "--debug" in sys.argv:
            print("it", it_, "|y| max %.3g med %.3g  |xb| max %.3g  diagS min %.3g max %.3g  solve err %.3g" % (np.abs(y).max(), np.median(np.abs(y)), np.abs(xb).max(), np.diag(S).min(), np.diag(S).max(), np.abs(S @ xb - rhs).max()), "mad res", mad(y - B @ xb - ((E.T @ (w * (y - B @ xb))) / de)[ei]))
        xe = (E.T @ (w * (y - B @ xb))) / de
        x = np.r_[xe, xb]
        res = y - A @ x
        x = np.r_[xe + y0, xb]
        w = np.minimum(1, 3 * mad(res) / np.maximum(np.abs(res), 1e-12)) ** 2
    S[np.diag_indices_from(S)] -= hold
    ev = np.linalg.eigvalsh(S / np.sqrt(np.outer(np.diag(Nbb), np.diag(Nbb)) + 1e-30))
    CELLS = (uc_, xb[B.shape[1] - ncell:], np.asarray(B[:, B.shape[1] - ncell:].T @ w).ravel()) if ncell else None
    WEAK = (int((ev < 1e-4).sum()), int((ev < 1e-2).sum()), S.shape[0], na, B.shape[1] - na - (u.shape[1] if pos is None else 0))
    npos = u.shape[1]
    return uh, x[:ne], (x[ne + na:ne + na + npos] if pos is None else pos), res, w, ei
allm = np.ones(len(d), bool)
uh, clk, pos, res, w, ei = solve(allm)
print("first pass: residual %.2f mm robust" % (1e3 * mad(res)))
# The two receivers' clocks differ by a changing amount (here 100 us and more), and one receiver's model was made at
# instants that are off by it: that moves the difference by (range rate) x (clock difference / c), another amount for
# every satellite. The clock difference of the first pass is good to a metre (3 ns), which is enough: a fifth column
# = range rate x clock / c with a free factor (1, -1 or 0 says whose instants were off, or none).
u = np.column_stack([u, u[:, 3] * 1e6 * clk[ei] / C * (0.0 if "--no5" in sys.argv else 1.0)])
POSFIX = [v.split("=")[1] for v in sys.argv if v.startswith("--pos=")]  # test: hold east,north,up[,time tag us]
uh, clk, pos, res, w, ei = solve(allm, pos=np.array(([float(x) for x in POSFIX[0].split(",")] + [0, 0])[:5]) if POSFIX else None)
if "--bytime" in sys.argv:  # test: where in time and on which satellites the residual sits
    hb = ((t - t.min()) // 1800).astype(int)
    for b_ in np.unique(hb):
        k_ = hb == b_
        worst = sorted(((1e3 * mad(res[k_ & (prn == p_)]), p_, (k_ & (prn == p_)).sum()) for p_ in np.unique(prn[k_]) if (k_ & (prn == p_)).sum() > 100), reverse=True)[:4]
        print("BYTIME +%3d min: n %5d robust %.1f mm, weight<0.5 %.0f %%; worst %s" % (b_ * 30, k_.sum(), 1e3 * mad(res[k_]), 100 * (w[k_] < 0.5).mean(), " ".join("%d:%.0f" % (p_, r_) for r_, p_, n_ in worst)))
print("factor on (range rate x clock difference / c): %+.4f" % pos[4])
print("unknowns after the clocks: %d (arc constants %d, cells %d); directions the data hold weakly (scaled eigenvalue < 1e-4, < 1e-2): %d, %d" % (WEAK[2], WEAK[3], WEAK[4], WEAK[0], WEAK[1]))
print("ALL: residual %.2f mm robust (rms of the well-weighted %.2f mm); position of the difference (east, north, up): %+.3f %+.3f %+.3f m; time tag of the difference %+.3f us" % (
    1e3 * mad(res), 1e3 * res[w > 0.5].std(), pos[0], pos[1], pos[2], pos[3]))
for lo, hi in ((10, 20), (20, 40), (40, 90)):
    k = (el >= lo) & (el < hi)
    print("   el %2d-%2d: %6d samples, %.2f mm robust" % (lo, hi, k.sum(), 1e3 * mad(res[k])))
# 2. every sample of a second with a clock
q = RAW
ih = np.searchsorted(uh, q["hop"]); ih = np.clip(ih, 0, len(uh) - 1)
has = (uh[ih] == q["hop"]) & (q["el"] >= 5)
u5 = np.column_stack([q["u"], q["u"][:, 3] * 1e6 * clk[ih] / C])
r = (q["d"] - clk[ih] - u5 @ pos) / LAM
# 3. one constant per piece from the samples with a prior
piece, level, const = q["arc"].copy(), np.zeros(len(r), np.int8), np.zeros(len(r))
for a_ in np.unique(piece[has]):
    k_ = np.flatnonzero(has & (piece == a_))
    f_ = np.isfinite(q["prior"][k_])
    m_ = np.exp(2j * np.pi * (r[k_][f_] - q["prior"][k_][f_])).mean() if f_.sum() >= 30 else 0
    if abs(m_) > 0.5:
        const[k_], level[k_] = np.angle(m_) / (2 * np.pi), 1
    else:
        const[k_] = np.angle(np.exp(2j * np.pi * r[k_]).mean()) / (2 * np.pi)
zeta = np.exp(2j * np.pi * (r - const))
k_ = has & (level == 1) & np.isfinite(q["prior"])
dz = np.angle(zeta[k_] * np.exp(-2j * np.pi * q["prior"][k_])) / (2 * np.pi)
print("ABS: %d samples with a clock (of %d); levelled %d in %d pieces, unlevelled %d in %d; with a prior value %d: day minus prior %.2f mm robust, rms %.2f mm; WITHOUT a prior value (new sky) %d" % (
    has.sum(), len(r), (has & (level == 1)).sum(), len(np.unique(piece[has & (level == 1)])), (has & (level == 0)).sum(), len(np.unique(piece[has & (level == 0)])),
    k_.sum(), 1e3 * LAM * mad(dz), 1e3 * LAM * dz.std(), (has & (level == 1) & ~np.isfinite(q["prior"])).sum()))
# does the day show the prior's structure, or only its level? 2-deg cells: the day's cell means against the prior's, each
# piece's own mean out (so the level cannot make it); NULL: the prior moved by (11, 7) deg comes from a second run
za = 90 - q["el"]; cx, cy = np.floor(za * np.sin(np.radians(q["az"])) / 2), np.floor(za * np.cos(np.radians(q["az"])) / 2)
cell = ((cx + 100) * 1000 + cy + 100).astype(np.int64)
uc, ci = np.unique(cell[k_], return_inverse=True)
zc = np.bincount(ci, zeta[k_].real) + 1j * np.bincount(ci, zeta[k_].imag); pc = np.bincount(ci, np.cos(2 * np.pi * q["prior"][k_])) + 1j * np.bincount(ci, np.sin(2 * np.pi * q["prior"][k_])); nc = np.bincount(ci)
g2 = nc >= 20
x_, y_ = np.angle(zc[g2]), np.angle(pc[g2])
print("ABS: 2-deg cells with 20 or more samples: %d; phasor correlation of the day's cells with the prior's: %.3f; difference %.2f mm rms" % (
    g2.sum(), abs(np.mean(np.exp(1j * (x_ - y_)))), 1e3 * LAM * np.std(np.angle(np.exp(1j * (x_ - y_)))) / (2 * np.pi)))
tt = np.array([t[hop == h][0] for h in uh])
ck = clk - np.polyval(np.polyfit(tt - tt[0], clk, 1), tt - tt[0])
if outp:
    np.savez(outp[0], cat=q["cat"][has], prn=q["prn"][has], hop=q["hop"][has], t=q["t"][has], el=q["el"][has], az=q["az"][has], piece=piece[has], level=level[has],
             zeta=zeta[has].astype(np.complex64), prior=q["prior"][has], clock_hop=uh, clock_t=tt, clock_m=clk, clock_nsat=np.bincount(ei), pos=pos,
             doc=__doc__, prior_file=GOLD[0], lam=LAM, rows=ROWS_OUT,
             solve_cells="none" if CELLS is None else "%g deg cells held to the prior with sigma %g m" % (CELL, CELL_SIGMA),
             solve_cell_deg=CELL, solve_cell_sigma_m=CELL_SIGMA if CELLS is not None else 0.0,
             rows_doc="rows: per matched difference prn, hop (CHORD, n_mid/16384), t gps s, d = CHORD minus standalone phase range m (nothing taken out), el, az, CHORD arc, standalone arc, catalogue number, range rate m/s",
             **({} if CELLS is None else dict(cell_deg=CELL, cell_x=(CELLS[0] // 1000 - 100 + 0.5) * CELL, cell_y=(CELLS[0] % 1000 - 100 + 0.5) * CELL, cell_m=CELLS[1], cell_w=CELLS[2],
                                              cell_doc="what the solve found the prior to have wrong, per cell of cell_deg on (x east, y north) deg of zenith angle: cell_m metres of range (add cell_m / lam cycles to the prior), cell_w = summed weights; held to 0 with --cell-sigma")))
    print("ABS DONE", outp[0])
