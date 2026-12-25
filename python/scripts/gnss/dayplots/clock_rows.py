#!/usr/bin/env python3
"""clock_rows.py OUT.npz DAY OBS_DIR CHAIN...: CHORD's clock as each satellite shows it, from the trackers' rows of one UTC day
(<OBS_DIR>/<chain>_<day>.jsonl). Per satellite and 10 s: the code range minus the model with CHORD's clock left in
(code_resid_m where code_resid_clk is true; orbit, satellite clock, troposphere, ionosphere and the array's code delay are in the
model), and the carrier's (carr_resid_m, per arc up to a constant; the time code's imprint is out of it). For the
first chain also every row's carrier, about one a second. Only the present satellites have such rows.

The rows are plain JSON lines of 2.3 kB; the few fields are found with regular expressions, about 100 MB/s."""
import calendar, os, re, sys, time
import numpy as np

BIN = 10.0
NUM = rb"(-?[0-9.eE+-]+|null)"
FIELDS = b"t prn code_resid_m carr_resid_m carr_arc az el iono_m".split()
RX = [re.compile(rb'"' + f + rb'": ?' + NUM) for f in FIELDS]
CATNUM = re.compile(rb'"catnum": ?([0-9]+)')
CLK = (b'"code_resid_clk":true', b'"code_resid_clk": true')
NAMES = "t sat code carr arc az el iono".split()


def num(m):
    return float("nan") if m is None or m.group(1) == b"null" else float(m.group(1))


def rows(path):
    """[row, field] of the rows with the clock left in; the satellite is the catalogue number where a code is shared."""
    out = []
    with open(path, "rb", buffering=1 << 22) as f:
        for l in f:
            if CLK[0] not in l and CLK[1] not in l:
                continue
            v = [num(r.search(l)) for r in RX]
            m = CATNUM.search(l)
            if m:
                v[1] = float(m.group(1))
            out.append(v)
    a = np.array(out).reshape(-1, len(RX))
    return a[np.isfinite(a[:, 2])]


def bins(a, t0):
    """Per satellite and 10 s: medians, but for the carrier, its arc and its time the last row's."""
    b = np.floor((a[:, 0] - t0) / BIN).astype(np.int64)
    ok = (b >= 0) & (b < 86400 / BIN)
    a, b = a[ok], b[ok]
    key = a[:, 1].astype(np.int64) * 100000 + b
    o = np.lexsort((a[:, 0], key))
    u, s = np.unique(key[o], return_index=True)
    e = np.r_[s[1:], len(o)]
    q = np.array([np.median(a[o[x:y]], 0) for x, y in zip(s, e)]).reshape(-1, len(RX))
    last = a[o[e - 1]] if len(e) else a[:0]
    d = {n: q[:, i] for i, n in enumerate(NAMES)}
    d.update(carr=last[:, 3], arc=last[:, 4], tcarr=last[:, 0], n=e - s, bin=u % 100000)
    d["sat"] = u // 100000
    return d


if __name__ == "__main__":
    out, day, src = sys.argv[1:4]
    t0 = calendar.timegm(time.strptime(day, "%Y%m%d"))
    save = {}
    for i, c in enumerate(sys.argv[4:]):
        path = os.path.join(src, "%s_%s.jsonl" % (c, day))
        if not os.path.exists(path):
            print("%s: no rows" % c, flush=True)
            continue
        T = time.time()
        a = rows(path)
        d = bins(a, t0)
        save.update({c + "/" + k: v for k, v in d.items()})
        if i == 0:
            save.update(
                {"fast/" + n: a[:, NAMES.index(n)] for n in ("t", "sat", "carr", "arc")}
            )
        print(
            "%s: %d rows, %d satellites [%.0f s]"
            % (c, len(a), len(np.unique(d["sat"])), time.time() - T),
            flush=True,
        )
    if not save:
        sys.exit("no rows of %s in %s" % (day, src))
    np.savez_compressed(out, t0=t0, bin_s=BIN, **save)
    print(out)
