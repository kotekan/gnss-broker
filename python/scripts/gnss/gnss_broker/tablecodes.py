"""--detectors-prns-from-table: a TLE-table chain's detection lists follow its table (--gw-table).

A satellite added to the table reaches a chain's tracker slots by itself (prnmap), but its
detections do not count until --detectors-prns and --detections-pair name its codes and the
search holds its pilot. With this option the broker adds to both lists the codes of the table's
records, named "<group> <norad> P1" (pilot) and "... P2" (the partner at the same code epoch),
and gives the search the pilots that are up or about to rise.

The lists only grow while the broker runs: the table holds a satellite only around its passes,
and the configured lists stay the floor. The search holds as many PRNs as its config gave it
(it refuses a map of another size), so a pilot that needs a place takes that of a code no
satellite of the table is up on, and never that of one in the sky.
"""

from .prnmap import refusal
from .transport import _get, _log, _log_rl, _post, log_tag

LOOKAHEAD_S = 900.0  # a pilot goes to the search this long before its pass
POLL_S = 30.0  # the search is given its list this often
TIMEOUT_S = 2.0


def table_codes(eph):
    """({pilot PRN}, {pilot PRN: partner PRN}) of a table's records ({(sys, prn): [record]}).
    Records named otherwise are left out, and so is the pair of a PRN paired two ways.
    """
    by_sat = {}
    for (_sys, prn), recs in eph.items():
        for r in recs:
            head, _, role = str(r.get("name") or "").rpartition(" ")
            if head and role in ("P1", "P2"):
                by_sat.setdefault(head, {})[role] = int(prn)
    pilots = {v["P1"] for v in by_sat.values() if "P1" in v}
    found = {(v["P1"], v["P2"]) for v in by_sat.values() if len(v) == 2}
    return pilots, unambiguous(found)


def unambiguous(pairs):
    """{pilot: partner} of `pairs`, without those that share a PRN with another."""
    n = {}
    for p, q in pairs:
        for x in {p, q}:
            n[x] = n.get(x, 0) + 1
    return {p: q for p, q in pairs if p != q and n[p] == 1 and n[q] == 1}


def in_sky(eph, t_gpst, ahead_s=LOOKAHEAD_S):
    """The PRNs with a record covering any time from t_gpst to ahead_s later."""
    return {
        int(prn)
        for (_sys, prn), recs in eph.items()
        if any(
            r["t0_gpst"] <= t_gpst + ahead_s and r["t1_gpst"] >= t_gpst for r in recs
        )
    }


def search_list(held, pilots, sky):
    """(the search's next list, the pilots left out): `held` with each pilot of `pilots` in the
    sky and not held put in the place of a code that is not in the sky."""
    out = list(held)
    want = sorted((pilots & sky) - set(out))
    free = [i for i, p in enumerate(out) if p not in sky]
    # A place that is no pilot's (a spare) goes first.
    free.sort(key=lambda i: (out[i] in pilots, i))
    for i, p in zip(free, want):
        out[i] = p
    return out, want[len(free) :]


def config_list(ep):
    """The PRN list a search started on, from its kotekan's /config. The search serves no list."""
    base, _, stage = ep.rpartition("/")
    return [int(p) for p in _get(base + "/config", timeout=TIMEOUT_S)[stage]["prns"]]


class TableCodes:
    """One chain's state: what the table has added, and what the search holds."""

    def __init__(self):
        self.eph = None
        self.pilots = set()
        self.floor = None  # the configured --detectors-prns
        self.codes = []  # those and the table's
        self.poll_t = float("-inf")
        self.held = {}  # search -> the list it was last given

    def learn(self, args, eph):
        """Add the table's codes to the chain's, and its pairs to args.detections_pair."""
        if eph is self.eph:
            return
        self.eph = eph
        pilots, pairs = table_codes(eph)
        self.pilots |= pilots
        have = dict(args.detections_pair or {})
        used = set(have) | set(have.values())
        add = {p: q for p, q in pairs.items() if p not in used and q not in used}
        if self.floor is None:
            self.floor = set(args.detectors_prns)
            self.codes = list(args.detectors_prns)
        codes = set(pilots) | set(pairs) | set(pairs.values())
        new = sorted(codes - set(self.codes))
        self.codes += new
        if add:
            args.detections_pair = {**have, **add}
        if new or add:
            _log(
                "TABLE CODES %s: detections taken for PRN %s, pairs %s (from the table)"
                % (
                    log_tag() or args.signal,
                    ", ".join(map(str, new)) or "none new",
                    ", ".join("%d:%d" % x for x in sorted(add.items())) or "none new",
                )
            )

    def search(self, ctx, t_gpst):
        """Put the pilots in the sky on every search that lacks them. The list is posted again
        every POLL_S, changed or not: a restarted search is back on its config's, a
        restarted broker does not know what the search holds, and one that holds the list
        already ignores it."""
        if ctx.t0 - self.poll_t < POLL_S:
            return
        self.poll_t = ctx.t0
        sky = in_sky(self.eph, t_gpst)
        for ep in ctx.detectors:
            if ep not in self.held:
                try:
                    self.held[ep] = config_list(ep)
                except Exception as e:
                    _log_rl(
                        "tablecodes-get",
                        "TABLE CODES: no PRN list in the config of %s (%s)" % (ep, e),
                        every_s=600.0,
                    )
                    continue
            held = self.held[ep]
            new, left = search_list(held, self.pilots, sky)
            if left:
                _log_rl(
                    "tablecodes-full",
                    "TABLE CODES: %s has no free place for pilot(s) %s" % (ep, left),
                    every_s=600.0,
                )
            try:
                _post(ep + "/set_prns", {"prns": new}, timeout=TIMEOUT_S)
            except Exception as e:
                # Down, or restarted with a list of another size: read its config again.
                self.held.pop(ep)
                _log_rl(
                    "tablecodes-post",
                    "TABLE CODES: %s did not take %s (%s)" % (ep, new, refusal(e)),
                    every_s=60.0,
                )
                continue
            self.held[ep] = new
            if new != held:
                _log(
                    "TABLE CODES: %s takes pilot(s) %s for %s"
                    % (
                        ep,
                        ", ".join(str(b) for a, b in zip(held, new) if a != b),
                        ", ".join(str(a) for a, b in zip(held, new) if a != b),
                    )
                )

    def own(self, args, detectors, t_gpst):
        """args.detectors_prns: the codes whose detections can come. A code named there takes its
        seed from detections alone, so a pilot in the sky that no search holds, and its partner,
        are left to the model; so are the table's codes while no search's list is known.
        """
        held = [set(self.held[ep]) for ep in detectors if ep in self.held]
        if held:
            out = (self.pilots & in_sky(self.eph, t_gpst)) - set.union(*held)
        else:
            out = self.pilots - self.floor
        pairs = args.detections_pair or {}
        out |= {pairs[p] for p in out if p in pairs}
        if not held:
            out -= self.floor
        args.detectors_prns = [p for p in self.codes if p not in out]


def stage_table_codes(ctx, state, eph, t_gpst):
    """Once a cycle, after the table is read and before the search is hinted."""
    if not eph:
        return
    state.learn(ctx.args, eph)
    if ctx.detectors:
        state.search(ctx, t_gpst)
    state.own(ctx.args, ctx.detectors, t_gpst)
