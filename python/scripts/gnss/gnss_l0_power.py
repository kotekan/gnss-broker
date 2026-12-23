#!/usr/bin/env python3
"""gnss_l0_power.py: the power product (gnss_rec_power.py) of a past day, from the cube's 1-s archive (L0).

    gnss_l0_power.py --hour 2026-12-10T10 --signal gw_1202 --out PIECE.tmp [--l0 ROOT] [--mbps 12]
    gnss_l0_power.py --dirs 2026-12-10T10 --out TABLE          only the direction table of that hour

The sums are gnss_rec_power.reduce_halves, the same code as for the 10-ms stream; this file only reads L0 rows into
the form that function takes. Pieces of a day are added with gnss_rec_power.py --add. Differences from a stream piece,
all in the attributes (source = "l0"):
  power       rows/incoh, the same sum of |correlation|^2 over the records of a 1.0066-s window; energy = rows/energy,
              n = rows/w (records per channel). A row's time is its window's, by POSITION in the window table
              (gnss_cube_read.l0_row_windows).
  direction   from a table made by gnss_rec_dirs.py for that hour out of the ORBIT ARCHIVE: the day's (and the day
              before's) final merged broadcast file, and the GuoWang and CentiSpace tables the broker had at the middle
              of the hour. So catnum, shared codes and "no direction" follow the stream's rules. A row whose code has no
              satellite in the table is a probe row (noise only), as are rows more than 5 deg below the horizon.
  kind        L0 never recorded whether a row's data symbols were removed. kind comes from KIND below, per signal and
              time: 0 = no symbols to remove, 1 = symbols certainly not removed (power reads low), 2 = NOT KNOWN (some
              rows had them removed, some not). kind 2 is good for ratios between dishes, not for levels.
Read only on the archive; --mbps paces the reads (the bytes of the row ranges read)."""
import argparse, calendar, glob, os, subprocess, sys, tempfile, time
import numpy as np, h5py

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gnss_rec_power as rp  # noqa: E402
import gnss_rec_read as rr  # noqa: E402
import gnss_rec_dirs as rd  # noqa: E402
from gnss_cube_read import l0_row_windows  # noqa: E402

L0 = "/mnt/cs00/data/kvand/gnss_cube/l0/p5_taua_20261024"
ARCHIVE = "/mnt/cs00/data/kvand/orbit_archive"
ORBIT_ARCHIVE = os.path.join(
    HERE, "..", "..", "..", "scripts", "gnss", "site", "orbit_archive.py"
)
T_WIN = rr.WINDOW * 2**25 / 3.2e9
GAP_ROWS = 2048  # row runs closer than this are read as one range


def _unix(s):
    return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))


# {signal: [(from unix s, kind)]}. The last entry at or before a row's time holds. A signal not listed is refused.
# 0: the replica has no data symbols shorter than a record (a pilot, or symbols that long), nothing to remove.
# 1: it has them and the node was sent none: the power reads low.
# 2: NOT KNOWN per row: the nav-symbol relay sends this signal's symbols (scripts/gnss/site/nav_symbol_relay.py
#    SIG_DESC, from the commit named), but which satellites and records took them is not in the cube's frames.
# Dates of 2: when the relay's table gained the signal. PROVISIONAL: which chains are 0 and which 1 is taken from
# the signal names (pilot components 0; L1 C/A, SBAS L1 1), to be checked against the chains' descriptors.
_RELAY = {
    "2026-12-09T04:05:00Z": (
        "gps_l2c",
        "qzss_l2c",
        "bds_b2b",
        "bds_b3i",
        "glo_l2p",
        "qzss_l6d",
        "qzss_l6e",
    ),
    "2026-12-10T18:20:00Z": ("glo_l2of", "glo_l1of"),
    "2026-12-12T01:25:00Z": ("gw_1202",),
    "2026-12-12T02:06:00Z": ("sbas_l5",),
    "2026-12-21T02:30:00Z": ("bds_b1i",),
}
KIND = {s_: [(0, 1), (_unix(t_), 2)] for t_, ss in _RELAY.items() for s_ in ss}
KIND.update({s_: [(0, 1)] for s_ in ("gps_l1ca", "sbas_l1")})
KIND.update(
    {
        s_: [(0, 0)]
        for s_ in (
            "cs_1176",
            "gps_l5",
            "gal_e5a",
            "bds_b2a",
            "gal_e5b",
            "glo_l3oc",
            "gal_e6",
            "gps_l2pw",
            "glo_l2oc",
            "gal_e1c",
            "bds_b1c",
            "gps_l1c",
            "qzss_l5",
        )
    }
)


def kind_at(signal, t):
    if signal not in KIND:
        sys.exit("gnss_l0_power: no rule yet for the kind of %s rows" % signal)
    k = np.zeros(len(t), np.int64)
    for t_from, v in KIND[signal]:
        k[t >= t_from] = v
    return k


def dirs_table(t0, t1, out, archive=ARCHIVE):
    """A direction table for t0..t1 (unix s) from the archive's sources of that time; returns rd.Table."""
    mid = 0.5 * (t0 + t1)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(mid))
    brdc = []
    for off in (-86400, 0):
        g = time.gmtime(mid + off)
        f = sorted(
            glob.glob(
                "%s/brdc-daily/%d/%03d/BRDC00WRD_R_%d%03d0000_01D_MN__*.rnx.gz"
                % (archive, g.tm_year, g.tm_yday, g.tm_year, g.tm_yday)
            )
        )
        brdc += f[-1:]  # the last copy of a day's file is the whole day
    tabs = {"gw": [], "cs": []}
    with tempfile.TemporaryDirectory() as tmp:
        # the tables are forecasts made every few minutes to an hour: the copies current at the start and at the
        # middle of the hour, the broker's before the site's own (as the live table's order of preference)
        for key, src, name in (
            ("gw", "broker-gw", "gw_ephem.json"),
            ("cs", "broker-cs", "cs_ephem.json"),
            ("cs", "site-cs", "cs_ephem.json"),
        ):
            for i, when in enumerate((t0, mid)):
                p = os.path.join(tmp, "%s_%d.json" % (src, i))
                at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(when))
                r = subprocess.run(
                    [
                        sys.executable,
                        ORBIT_ARCHIVE,
                        "at",
                        src,
                        at,
                        "--name",
                        name,
                        "-o",
                        p,
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode == 0 and os.path.exists(p):
                    tabs[key].append(p)
        cmd = [sys.executable, os.path.join(HERE, "gnss_rec_dirs.py")]
        cmd += ["--span", "%.3f" % (t0 - 60), "%.3f" % (t1 + 60), "--out", out]
        cmd += [
            "--brdc",
            ",".join(brdc),
            "--gw",
            ",".join(tabs["gw"]),
            "--cs",
            ",".join(tabs["cs"]),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit("gnss_l0_power: no direction table: " + r.stderr[-400:])
    used = dict(
        brdc=[os.path.basename(b) for b in brdc],
        at=stamp,
        **{k: len(v) for k, v in tabs.items()},
    )
    return rd.Table(out), used


def kept_tables(d, t0, t1):
    """[(from, to, Table)] of the live direction tables kept under d/<day>/dirs_<unix ms>.bin that serve
    t0..t1: each for the times from its making to the next one's (the first also for what is before it).
    """
    got = []
    for day in sorted(
        {time.strftime("%Y%m%d", time.gmtime(x)) for x in (t0 - 600, t1 + 600)}
    ):
        for p in glob.glob(os.path.join(d, day, "dirs_*.bin")):
            got.append((int(os.path.basename(p)[5:-4]) / 1e3, p))
    got.sort()
    use = [g for g in got if t0 - 600 <= g[0] <= t1 + 300]
    out = []
    for i, (made, p) in enumerate(use):
        try:
            tab = rd.Table(p)
        except (OSError, ValueError):
            continue
        end = use[i + 1][0] if i + 1 < len(use) else np.inf
        out.append((-np.inf if not out else made, end, tab))
    return out


def directions(tabs, sysc, prn, t):
    """u [row, 3], catnum, found for rows (prn, t) from [(from, to, Table)]: each table serves its own span."""
    u = np.zeros((len(t), 3))
    cat = np.zeros(len(t), np.int64)
    found = np.zeros(len(t), bool)
    for t_from, t_to, tab in tabs:
        m = np.flatnonzero((t >= t_from) & (t < t_to))
        if len(m):
            u[m], cat[m], found[m] = directions_one(tab, sysc, prn[m], t[m])
    return u, cat, found


def directions_one(tab, sysc, prn, t):
    """The same from one table: Table.at for arrays (the higher satellite of a code)."""
    u = np.zeros((len(t), 3))
    cat = np.zeros(len(t), np.int64)
    found = np.zeros(len(t), bool)
    tr = tab.tracks
    for i in np.flatnonzero(tr["sys"] == sysc.encode()):
        k = tr[i]
        m = np.flatnonzero(prn == k["prn"])
        if not len(m):
            continue
        x = (t[m] - k["t0"]) / k["dt"]
        ok = (x >= 0.0) & (x <= k["n"] - 1)
        m, x = m[ok], x[ok]
        if not len(m):
            continue
        j = np.minimum(x.astype(np.int64), int(k["n"]) - 2)
        pts = tab.points[int(k["first"]) : int(k["first"]) + int(k["n"])]["u"].astype(
            float
        )
        f = (x - j)[:, None]
        v = (1.0 - f) * pts[j] + f * pts[j + 1]
        v /= np.linalg.norm(v, axis=1)[:, None]
        better = ~found[m] | (v[:, 2] > u[m, 2])
        u[m[better]] = v[better]
        cat[m[better]] = int(k["catnum"])
        found[m[better]] = True
    return u, cat, found


class Pace:
    def __init__(self, mbps):
        self.rate, self.t0, self.n = mbps * 1e6, time.time(), 0

    def add(self, nbytes):
        self.n += nbytes
        if self.rate > 0:
            late = (time.time() - self.t0) - self.n / self.rate
            if late > 5.0:  # held up (a slow mount, a stop): no burst to catch up
                self.t0 += late - 5.0
            time.sleep(max(0.0, -late))


def _runs(m):
    """Row index ranges [(lo, hi)] covering the sorted indices m, runs closer than GAP_ROWS joined."""
    cut = np.flatnonzero(np.diff(m) > GAP_ROWS)
    lo = np.r_[m[0], m[cut + 1]]
    hi = np.r_[m[cut], m[-1]] + 1
    return list(zip(lo.tolist(), hi.tolist()))


def half_of(signal, tt, d, tabs):
    """Rows of one sender (tt = window starts; d: incoh, energy, w, prn) as reduce_halves takes them. The one
    step from archive rows to the sums' input, whatever the rows come from."""
    sysc = rd.SYSTEMS[signal.split("_")[0]]
    prn = np.asarray(d["prn"]).astype(np.int64)
    u, cat, found = directions(tabs, sysc, prn, tt + 0.5 * T_WIN)
    return dict(
        t=tt,
        win=np.full(len(tt), T_WIN),
        power=np.asarray(d["incoh"], np.float64),
        energy=np.asarray(d["energy"], np.float64),
        n=np.rint(d["w"]).astype(np.int64),
        prn=prn,
        catnum=cat,
        flags=np.where(found, 0, rr.NO_DIRECTION).astype(np.int64),
        u=u,
        kind=kind_at(signal, tt),
        split=0,
    )


def add_half(out, k, e):
    if (
        k in out
    ):  # more rows of a sender: a second file of the day, or another flush of the fold
        o = out[k]
        e = {q: (np.concatenate([o[q], e[q]]) if q != "split" else 0) for q in e}
    out[k] = e


def spool_halves(root, signal, label, t0, t1, tabs):
    """The same from the fold's spool (gnss_cube_power.py): <root>/<YYYYmmddTHH>/<signal>/<sender>.*.npz."""
    out, files, problems = {}, [], []
    for p in sorted(glob.glob("%s/%s/%s/*.npz" % (root, label, signal))):
        try:
            with np.load(p) as z:
                d = {q: z[q] for q in ("incoh", "energy", "w", "prn")}
                t, fid = z["t"], z["freq_id"]
                node, half = str(z["node"]), int(z["half"])
        except (OSError, ValueError, KeyError) as e:
            problems.append("%s: %s" % (p, e))
            continue
        m = (t >= t0) & (t < t1)
        files.append(os.path.basename(p))
        if m.any():
            d = {q: v[m] for q, v in d.items()}
            add_half(
                out,
                (node, half, tuple(int(x) for x in fid)),
                half_of(signal, t[m], d, tabs),
            )
    return out, files, problems


def l0_halves(root, signal, t0, t1, tabs, pace):
    """The rows of [t0, t1) of every sender of one signal, as gnss_rec_power.reduce_halves takes them."""
    days = sorted({time.strftime("%Y%m%d", time.gmtime(x)) for x in (t0, t1 - 1e-3)})
    out, files, problems = {}, [], []
    for day in days:
        for p in sorted(glob.glob("%s/*_%s_n2assemble/%s*.h5" % (root, signal, day))):
            sender = os.path.basename(os.path.dirname(p))
            node, half = sender.split("_")[0], int(sender.split("_")[1][-1])
            try:
                with h5py.File(p, "r", locking=False) as f:
                    if f.attrs.get("format") != "gnss_cube_l0":
                        raise ValueError("not L0")
                    w = f["win"]
                    pos = l0_row_windows(
                        w["idx"][:],
                        w["n_live"][:] if "n_live" in w else None,
                        f["rows/idx"][:],
                        p,
                    )
                    t = w["utc"][:][pos]
                    m = np.flatnonzero((t >= t0) & (t < t1))
                    if not len(m):
                        continue
                    lo_f, hi_f = w["freq_id_lo"][0], w["freq_id_hi"][0]
                    if not np.array_equal(lo_f, hi_f):
                        raise ValueError("bins of more than one channel")
                    r = f["rows"]
                    got = {q: [] for q in ("incoh", "energy", "w", "prn")}
                    for lo, hi in _runs(m):
                        sel = m[(m >= lo) & (m < hi)] - lo
                        for q in got:
                            a = r[q][lo:hi]
                            pace.add(a.nbytes)
                            got[q].append(a[sel])
                    d = {q: np.concatenate(v) for q, v in got.items()}
            except (OSError, ValueError, KeyError) as e:
                problems.append("%s: %s" % (p, e))
                continue
            files.append(p[len(root) + 1 :])
            k = (node, half, tuple(int(x) for x in lo_f))
            add_half(out, k, half_of(signal, t[m], d, tabs))
    return out, files, problems


def piece(a):
    t0 = calendar.timegm(time.strptime(a.hour, "%Y-%m-%dT%H"))
    t1 = t0 + 3600
    T = time.time()
    if a.dirs_kept:
        tabs = kept_tables(a.dirs_kept, t0, t1)
        used = dict(kept=a.dirs_kept, tables=len(tabs))
        if not tabs:
            sys.exit(
                "gnss_l0_power: %s: no kept direction table in %s"
                % (a.hour, a.dirs_kept)
            )
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tab, used = dirs_table(t0, t1, os.path.join(tmp, "dirs.bin"), a.archive)
        tabs = [(-np.inf, np.inf, tab)]
    label = time.strftime("%Y%m%dT%H", time.gmtime(t0))
    pace = Pace(a.mbps)
    pt = rp.pointing_at(t0)
    with h5py.File(a.out, "w") as h:
        files, problems, rows = [], [], {}
        for sig in a.signal:
            sysc = rd.SYSTEMS[sig.split("_")[0]]
            if not any(np.any(x[2].tracks["sys"] == sysc.encode()) for x in tabs):
                # without it every row would count as a noise probe and the pedestal would hold signal
                h.close()
                os.remove(a.out)
                sys.exit(
                    "gnss_l0_power: %s: the archive gives no orbit of system %s (%s)"
                    % (a.hour, sysc, used)
                )
            if a.spool:
                halves, f, pr = spool_halves(a.spool, sig, label, t0, t1, tabs)
            else:
                halves, f, pr = l0_halves(a.l0, sig, t0, t1, tabs, pace)
            files += f
            problems += pr
            rows[sig] = (
                rp.reduce_halves(halves, t0, t1, h.create_group(sig)) if halves else 0
            )
            del halves
            print(
                "%s %s: %d rows, %.0f s, %.2f GB read"
                % (a.hour, sig, rows[sig], time.time() - T, pace.n / 1e9),
                flush=True,
            )
        h.attrs.update(
            product="rec_power",
            source="fold" if a.spool else "l0",
            version=rp.VERSION,
            hour=a.hour,
            t0=t0,
            t1=t1,
            files=files or ["none"],
            problems=problems or ["none"],
            nside=rp.NSIDE,
            el_min=rp.EL_MIN,
            floor_min=rp.FLOOR_MIN,
            bin_s=rp.BIN_S,
            probe_min=rp.PROBE_MIN,
            pointing_az=np.nan if pt is None else pt[0],
            pointing_el=np.nan if pt is None else pt[1],
            directions=repr(used),
            kind_rule=repr({s: KIND.get(s) for s in a.signal}),
            note=__doc__ + "\n\n" + rp.__doc__,
        )
    for p in problems:
        print("PROBLEM " + p, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hour")
    ap.add_argument("--dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--signal", action="append")
    ap.add_argument("--l0", default=L0)
    ap.add_argument("--archive", default=ARCHIVE)
    ap.add_argument(
        "--spool", help="the fold's spool (gnss_cube_power.py) in place of the L0 files"
    )
    ap.add_argument(
        "--dirs-kept",
        help="the live direction tables kept by gnss_rec_dirs.py --keep, in place of the archive",
    )
    ap.add_argument("--mbps", type=float, default=12.0)
    a = ap.parse_args()
    if a.dirs:
        t0 = calendar.timegm(time.strptime(a.dirs, "%Y-%m-%dT%H"))
        print(dirs_table(t0, t0 + 3600, a.out, a.archive)[1])
    else:
        piece(a)
