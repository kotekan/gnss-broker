"""GuoWang clocks as CHORD tracks them, for the site receiver's table (--gw-seed-out).

A GuoWang table record knows its satellite's clock only to the library's theta (clk_sigma_s,
microseconds), so the site receiver seeds a satellite from its own search or from a per-pass
term that measured the clock. CHORD's fleet locks a rising satellite early (gw_1202_search,
then the DLL on the whole fleet's comb), and once it is locked the tracker's code residual
measures that satellite's clock. This writes each locked satellite's clock, every cycle, in the
site's clock-stream schema (the site's gw_nav_table --site-stream reads it), so the site seeds
the satellite from CHORD's lock and its nav bits flow.

The clock. The model places the code at (gps_distributed_broker.cp_predicted)

    cp_model(t) = f_chip * (t0 + t - range/c + clk_rec)        (chips, mod the 2 ms frame)

where clk_rec is the record's clock (predict_all's sat_clk_s: the table's clk_s plus its
correction's offset and line, gnss_ephemeris._gw_clk, and no group delay for W): a code that
starts later (a larger clock) arrives at a larger phase. The tracker code residual
(trkresid.residuals) is

    chips = wrap(cp_phys - cp_model - clk_rx)

with the receiver clock clk_rx removed. A satellite whose clock is clk_rec + d puts the replica
the DLL holds at cp_phys = f_chip * (t0 + t - range/c + clk_rec + d) + clk_rx, so chips =
f_chip * d, and

    clock = clk_rec + chips / f_chip                                    (s)

the satellite's whole clock in the table's convention (the site's record takes clk_s 0 and this
as corr.clk_s, gw_nav_table.build), at fit_to_gpst = the residual's epoch, with the record's own
clock rate (0 unless its correction carries a line). The residual is wrapped to +-1 ms and the
theta is known to microseconds, so no period is ambiguous. What it carries besides the
satellite's clock: the array code delay is in the model (gdv_m), and CHORD's GuoWang code delay
against its GPS clock is in the residual, as the site's is in its own (on 12-09 both read the
broadcast arcs 0.07-0.09 us late against the same 0.47 us offset).

A term is gated (the site takes only gated terms) when the fleet is present on the satellite
and its deep fold is coherent (coherence_s > 0), the residual rests on MIN_RECORDS records, and
clk_sigma_s, the residual's scatter over sqrt(n) with a CLK_SIGMA_FLOOR_S floor, is at most
CLK_SIGMA_GATE_S. first_lock_gpst is when this pass first had the satellite present.

The file is written atomically (tmp + rename) by a daemon thread that takes the newest document
from a one-deep slot: the chain only replaces the slot, so a stalled NFS write holds the writer
and never the cycle, and a backlog is dropped rather than queued. The site ignores the file
once generated_unix is 15 s old, so a stopped broker cannot leave a stale clock in force.
"""

import json
import math
import os
import threading
import time

from gnss_broker.transport import _log, _log_rl

SCHEMA = "chord-gw-seed/1"
# The site seeds a record from a term whose clk_sigma_s is at most half a 2.046 Mcps chip.
CLK_SIGMA_GATE_S = 0.24e-6
# The residual's scatter is mostly float32 quantization, and what is common to every satellite
# (CHORD's code delay against the site's) is not in it: no term claims better than this.
CLK_SIGMA_FLOOR_S = 50e-9
# Records a gated term rests on (the coherent-row fallback is a single record).
MIN_RECORDS = 4
# A satellite not present this long starts a new pass (first_lock_gpst). A GuoWang pass is
# 10-20 minutes; the next pass of the same satellite comes ~100 minutes later.
PASS_GAP_S = 600.0


class PassBook(object):
    """catnum -> [first, last] GPST this pass the satellite was present."""

    def __init__(self):
        self.p = {}

    def seen(self, catnum, t):
        """Record a present sighting at t; returns this pass's first sighting."""
        e = self.p.get(catnum)
        if e is None or t - e[1] > PASS_GAP_S:
            e = self.p[catnum] = [t, t]
        e[1] = t
        return e[0]

    def prune(self, t):
        for k in [k for k, e in self.p.items() if t - e[1] > PASS_GAP_S]:
            del self.p[k]


def seed_terms(trk, fleet, pd, tag, t_ref_gpst, chip_rate_hz, passes, probes=()):
    """The terms of one cycle. Pure but for `passes` (a PassBook).

    trk: {prn: {"chips", "sd", "n"}} (trkresid.tracker_residuals: present, healthy, not probes);
    fleet: {prn: {"present", "coh_row": {"coherence_s"}}} (ctx.dllp.fleet); pd: {(tag, prn):
    predict_all row} the residual was measured against (its catnum, name, tle_epoch_gpst,
    sat_clk_s, tgd_s, clk_rate, el); t_ref_gpst the residual's epoch. A PRN whose row names no
    satellite (no catnum) has no term."""
    out = []
    for prn, r in sorted(trk.items()):
        if prn in probes:
            continue
        v = pd.get((tag, prn))
        if v is None or v.get("catnum") is None:
            continue
        f = fleet.get(prn) or {}
        present = bool(f.get("present"))
        coherent = float((f.get("coh_row") or {}).get("coherence_s", 0.0) or 0.0) > 0.0
        n = int(r.get("n", 0) or 0)
        sigma = max(
            CLK_SIGMA_FLOOR_S,
            float(r.get("sd", 0.0) or 0.0) / math.sqrt(max(n, 1)) / chip_rate_hz,
        )
        clk_rec = float(v["sat_clk_s"]) - float(v.get("tgd_s", 0.0) or 0.0)
        clk = clk_rec + float(r["chips"]) / chip_rate_hz
        catnum = int(v["catnum"])
        first = passes.seen(catnum, t_ref_gpst) if present else t_ref_gpst
        term = dict(
            catnum=catnum,
            prn=int(prn),
            gated=bool(
                present
                and coherent
                and n >= MIN_RECORDS
                and sigma <= CLK_SIGMA_GATE_S
                and v.get("tle_epoch_gpst") is not None
            ),
            first_lock_gpst=float(first),
            fit_to_gpst=float(t_ref_gpst),
            ended=False,
            clk_sigma_s=float(sigma),
            corr=dict(
                clk_s=float(clk),
                clk_rate=float(v.get("clk_rate", 0.0) or 0.0),
                clk_ref_gpst=float(t_ref_gpst),
                along_dt_s=0.0,
                dR_m=0.0,
                dN_m=0.0,
                src="chord",
            ),
            # Extras, for a reader: the site reads none of them.
            el_deg=round(float(v.get("el", 0.0)), 2),
            fleet_present=present,
            coherent=coherent,
            n_records=n,
            resid_chips=round(float(r["chips"]), 4),
            sd_chips=round(float(r.get("sd", 0.0) or 0.0), 4),
            clk_rec_s=clk_rec,
        )
        if v.get("tle_epoch_gpst") is not None:
            term["tle_epoch_gpst"] = float(v["tle_epoch_gpst"])
        if v.get("name"):
            term["name"] = v["name"]
        out.append(term)
    passes.prune(t_ref_gpst)
    return out


def seed_doc(terms, now_unix=None):
    return dict(
        schema=SCHEMA,
        generated_unix=time.time() if now_unix is None else float(now_unix),
        terms=list(terms),
    )


def write_atomic(path, doc):
    """doc as JSON at path, through a temporary file renamed over it: a reader sees the old
    file or the new one, never part of one."""
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w") as fh:
        json.dump(doc, fh)
    os.replace(tmp, path)


class SeedWriter(object):
    """The one thread that writes `path`. offer() replaces the pending document and returns at
    once; the thread writes the newest one it finds, so documents offered while a write is
    stalled are superseded, not queued."""

    def __init__(self, path, write=write_atomic):
        self.path = path
        self._write = write
        self._cv = threading.Condition()
        self._slot = None
        self.written = 0
        self.dropped = 0
        self.errors = 0
        self.last_err = None
        self._t = threading.Thread(target=self._run, name="gw-seed-writer", daemon=True)
        self._t.start()

    def offer(self, doc):
        with self._cv:
            if self._slot is not None:
                self.dropped += 1
            self._slot = doc
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while self._slot is None:
                    self._cv.wait()
                doc, self._slot = self._slot, None
            try:
                self._write(self.path, doc)
                self.written += 1
            except Exception as e:
                self.errors += 1
                self.last_err = str(e)


_WRITERS = {}
_WRITERS_LOCK = threading.Lock()


def writer_for(path):
    """The process's writer for path (and its pass book), made on first use."""
    with _WRITERS_LOCK:
        w = _WRITERS.get(path)
        if w is None:
            w = _WRITERS[path] = (SeedWriter(path), PassBook())
            _log("GWSEED: writing GuoWang clocks to %s (%s)" % (path, SCHEMA))
        return w


def stage_gw_seed(ctx):
    """--gw-seed-out: this cycle's terms to the writer. Called after the tracker residual
    (fleetdll); a failure costs the loop nothing. Writes an empty term list while there is no
    epoch or clock, so the file's age says whether the broker is running."""
    path = getattr(ctx.args, "gw_seed_out", None)
    if not path:
        return None
    writer, passes = writer_for(path)
    terms = []
    t_abs = getattr(ctx.drp, "t_now_abs", None)
    pd = (ctx.dr_state or {}).get("pd") or {}
    if t_abs is not None and ctx.utc0_sample0 and ctx.dllp.trk:
        t_ref = ctx.dr_eph_mod.gpst_of_utc(ctx.utc0_sample0 + t_abs)
        terms = seed_terms(
            ctx.dllp.trk,
            ctx.dllp.fleet or {},
            pd,
            ctx.drp.tag,
            t_ref,
            ctx.args.chip_rate_hz,
            passes,
            ctx.probe_set or (),
        )
    writer.offer(seed_doc(terms))
    _log_rl(
        "gwseed",
        "GWSEED %d term(s), %d gated -> %s (written %d, superseded %d, errors %d%s): %s"
        % (
            len(terms),
            sum(1 for t in terms if t["gated"]),
            path,
            writer.written,
            writer.dropped,
            writer.errors,
            ", last: %s" % writer.last_err if writer.errors else "",
            " ".join(
                "%d/%d%s %+.3fus s%.0fns"
                % (
                    t["prn"],
                    t["catnum"],
                    "" if t["gated"] else "(ungated)",
                    t["corr"]["clk_s"] * 1e6,
                    t["clk_sigma_s"] * 1e9,
                )
                for t in terms
            ),
        ),
        every_s=60.0,
    )
    return terms
