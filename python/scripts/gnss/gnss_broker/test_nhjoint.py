"""--nh-joint: the joint overlay fit -- the verdict traps, not the plumbing.

Unlike test_nhdebounce this imports the real helpers from seeding.py (they are standalone
functions). The inline apply and referee glue in the seed loop is not covered here; on sky it
shows in the NH-JOINT lines and the nhjapp/nhjref log keys.

    python3 -m gnss_broker.test_nhjoint

@author Keith Vanderlinde
"""

import sys
import types

from gnss_broker.loopstate import CpTracking
from gnss_broker.receiver import Receiver
from gnss_broker.seeding import (
    _nh_joint_consensus,
    _nh_joint_pred_chips,
    _nh_joint_snap,
    _nh_joint_vote,
    _nh_model_offset,
)

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


CODE_LEN = 10230.0
LC_SEG = 20
LLC = CODE_LEN * LC_SEG
CHIP_RATE = 10.23e6
T0 = 1788200000.0


def mk_ctx(delta_true_chips=0.0):
    a = types.SimpleNamespace(
        chip_rate_hz=CHIP_RATE,
        hops_per_sec=195312.5,
        almanac=True,
        nh_joint="apply",
        nh_joint_min_prns=3,
        nh_joint_min_snr=30.0,
        nh_joint_window_s=600.0,
        nh_joint_tol_chips=1500.0,
        period_check_snr=60.0,
    )
    ctx = types.SimpleNamespace(
        args=a,
        lc_seg=LC_SEG,
        lc_epoch=0.02,
        code_len=CODE_LEN,
        utc0_sample0=T0,
        cpt=CpTracking(),
        pred={},
        drp=types.SimpleNamespace(now_w=T0 + 100.0),
    )
    # 8 satellites with distinct delays and sat clocks
    for i, prn in enumerate((1, 3, 4, 6, 9, 23, 27, 32)):
        ctx.pred[prn] = (
            0.0,
            0.0,
            45.0,
            (0.067 + 0.0025 * i) * 3.0e8,
            (-3e-4 + 8e-5 * i),
        )
    ctx._delta = delta_true_chips
    return ctx


def true_ph(ctx, prn, ref_hop, err_chips=0.0):
    """A measured phase consistent with the common offset (plus per-sat noise)."""
    t_ref = ctx.utc0_sample0 + ref_hop / ctx.args.hops_per_sec
    return (_nh_joint_pred_chips(ctx, prn, t_ref) + ctx._delta + err_chips) % LLC


def dev(a, b):
    return ((a - b + LLC / 2) % LLC) - LLC / 2


def test_consensus_resolves():
    ctx = mk_ctx(delta_true_chips=74679.0)  # receiver clock +7.3 ms
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx,
            prn,
            true_ph(ctx, prn, 1000 + j, (-2, 1, 0, 2, -1)[j]),
            1000 + j,
            120.0,
            ctx.drp.now_w,
        )
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "five agreeing sats resolve")
    check(
        c and abs(dev(c[0], 74679.0)) < 5.0,
        "resolved offset within 5 chips of truth (got %s)" % (c and dev(c[0], 74679.0)),
    )


def test_min_prns_falsifier():
    ctx = mk_ctx(delta_true_chips=50000.0)
    for prn in (1, 3):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 120.0, ctx.drp.now_w)
    check(
        _nh_joint_consensus(ctx, ctx.drp.now_w) is None,
        "two sats cannot resolve (min_prns)",
    )


def test_split_votes_do_not_resolve():
    ctx = mk_ctx(delta_true_chips=30000.0)
    for prn in (1, 3, 4):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 100.0, ctx.drp.now_w)
    for prn in (6, 9, 23):  # a second population half an epoch away
        _nh_joint_vote(
            ctx,
            prn,
            (true_ph(ctx, prn, 1000) + LLC / 2) % LLC,
            1000,
            100.0,
            ctx.drp.now_w,
        )
    check(
        _nh_joint_consensus(ctx, ctx.drp.now_w) is None,
        "a 50/50 split does not resolve (weight fraction)",
    )


def test_boundary_is_not_special():
    # receiver clock exactly on a segment boundary: an integer vote would split 50/50
    # between adjacent labels; the continuous consensus must still resolve one value.
    ctx = mk_ctx(delta_true_chips=0.5 * CODE_LEN)
    errs = (-30.0, 25.0, -20.0, 30.0, -25.0, 20.0)
    for j, prn in enumerate((1, 3, 4, 6, 9, 23)):
        _nh_joint_vote(
            ctx,
            prn,
            true_ph(ctx, prn, 1000 + j, errs[j]),
            1000 + j,
            100.0,
            ctx.drp.now_w,
        )
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "boundary-straddling clock still resolves")
    check(
        c and abs(dev(c[0], 0.5 * CODE_LEN)) < 35.0, "...to the true continuous offset"
    )


def test_noisy_sat_is_carried():
    ctx = mk_ctx(delta_true_chips=74679.0)
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, ctx.drp.now_w
        )
    # fine phase right, segment pure noise (7 periods off)
    prn, wrong = 27, 7
    ph_meas = (true_ph(ctx, prn, 2000) + wrong * CODE_LEN) % LLC
    _nh_joint_vote(
        ctx, prn, ph_meas, 2000, 40.0, ctx.drp.now_w
    )  # its vote is an outlier
    c = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c is not None, "consensus survives one noise vote")
    snapped, k = _nh_joint_snap(ctx, prn, ph_meas, 2000, c[0])
    check(
        k == -wrong,
        "the noisy sat's segment is corrected by %+d (got %+d)" % (-wrong, k),
    )
    check(
        abs(dev(snapped, true_ph(ctx, prn, 2000))) < 1.0,
        "...keeping its measured fine phase",
    )


def test_consensus_kept_when_votes_expire():
    ctx = mk_ctx(delta_true_chips=12345.0)
    for j, prn in enumerate((1, 3, 4, 6)):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000), 1000, 100.0, ctx.drp.now_w)
    c1 = _nh_joint_consensus(ctx, ctx.drp.now_w)
    check(c1 is not None, "resolves")
    later = ctx.drp.now_w + 2 * ctx.args.nh_joint_window_s
    c2 = _nh_joint_consensus(ctx, later)
    check(
        c2 is not None and c2[0] == c1[0],
        "a resolved consensus is KEPT when the votes age out (run constant)",
    )
    check(not ctx.cpt.nh_votes, "...while the stale votes themselves are pruned")


def test_no_cycle_time_does_not_kill_the_chain():
    """#200 (10-18 02:39:24Z): the anchor latched late, a detection reached the joint fit
    before the dead-reckon pass first stamped drp.now_w, and `now - t` on None killed gps_l5,
    the clock source, so no clock ever bootstrapped."""
    ctx = mk_ctx(delta_true_chips=74679.0)
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        _nh_joint_vote(
            ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, ctx.drp.now_w
        )
    ok = True
    try:
        c = _nh_joint_consensus(ctx, None)
    except TypeError:
        ok, c = False, None
    check(ok, "a consensus with no cycle time (now_w None) does not raise")
    check(
        c is ctx.cpt.nh_common,
        "... and changes nothing: the standing consensus comes back",
    )
    ctx.cpt.nh_votes[11] = (None, 0.0, 100.0)  # a vote stamped before now_w existed
    try:
        _nh_joint_consensus(ctx, ctx.drp.now_w)
        ok = True
    except TypeError:
        ok = False
    check(
        ok and 11 not in ctx.cpt.nh_votes,
        "a vote stamped None is pruned, not subtracted",
    )


def test_model_mode_takes_the_clock_record():
    """--nh-joint model (SBAS L5's 2 ms Manchester pair, searched in 1 ms windows): the offset is
    the receiver clock from a sibling's clock-mod-epoch record, so a detection reporting the
    wrong half is snapped to prediction plus clock, and nothing resolves without the record."""
    lc_epoch, code_len = 0.002, 10230.0
    ctx = types.SimpleNamespace(
        args=types.SimpleNamespace(chip_rate_hz=CHIP_RATE, hops_per_sec=195312.5),
        lc_seg=2,
        lc_epoch=lc_epoch,
        code_len=code_len,
        utc0_sample0=T0,
        pred={133: (0.0, 0.0, 30.0, 0.1265 * 3.0e8, 2e-8)},
        chain_id="sbas_l5",
        t0=T0 + 100.0,
        rx=None,
    )
    check(_nh_model_offset(ctx) is None, "no receiver, no offset")
    ctx.rx = Receiver()
    check(_nh_model_offset(ctx) is None, "no clock-mod-epoch record, no offset")
    clk_s = 228.15e-6  # gps_l5's receiver clock mod 20 ms
    ctx.rx.contribute_clock_mod_epoch("gps_l5", clk_s, 0.02, 7, T0 + 90.0)
    off = _nh_model_offset(ctx)
    check(
        off is not None and abs(off[0] - clk_s * CHIP_RATE) < 1e-6,
        "the offset is the record's clock in chips mod 2 ms (got %s)" % (off and off[0]),
    )
    ref_hop = 2000
    t_ref = T0 + ref_hop / ctx.args.hops_per_sec
    truth = (_nh_joint_pred_chips(ctx, 133, t_ref) + off[0] + 0.3) % (2 * code_len)
    wrong = (truth + code_len) % (2 * code_len)  # the other half of the pair
    ph, k = _nh_joint_snap(ctx, 133, wrong, ref_hop, off[0])
    check(
        k != 0 and abs(((ph - truth + code_len) % (2 * code_len)) - code_len) < 1e-6,
        "the wrong half is moved one period onto the truth, fine phase kept",
    )
    ph, k = _nh_joint_snap(ctx, 133, truth, ref_hop, off[0])
    check(k == 0, "the right half stays")


class _Rx(object):
    """Receiver stub: the clock-mod-epoch records a chain contributes."""

    def __init__(self):
        self.recs = []
        self.pending = []

    def contribute_clock_mod_epoch(self, chain, value_s, epoch_s, n, t, healthy=None):
        self.recs.append((t, value_s))

    def contribute_clock_pending(self, chain, t):
        self.pending.append(t)


def _vote_all(ctx, delta, now, prns=(1, 3, 4, 6, 9)):
    ctx._delta = delta
    for j, prn in enumerate(prns):
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, now)


def test_record_published_only_when_settled():
    """The clock-mod-epoch record goes out only once the consensus has stood for
    nh_joint_settle_s with no move and no disputed cycle (12-06 14:09-14:26Z: after a node
    cycle the offset moved between 2, 6 and 18 ms every few seconds, and the chains with
    longer codes bootstrapped on a wrong period)."""
    from gnss_broker.clockhealth import nh_joint_settled

    ctx = mk_ctx()
    ctx.args.nh_joint_settle_s = 60.0
    ctx.rx, ctx.chain_id = _Rx(), "gps_l5"
    t = ctx.drp.now_w
    _vote_all(ctx, 208.0, t)
    _nh_joint_consensus(ctx, t)
    check(
        ctx.cpt.nh_common is not None and not ctx.rx.recs,
        "resolved, but not published at once",
    )
    _vote_all(ctx, 208.0, t + 30.0)
    _nh_joint_consensus(ctx, t + 30.0)
    check(not ctx.rx.recs and not nh_joint_settled(ctx.cpt, t + 30.0), "nor at 30 s")
    check(
        ctx.rx.pending == [t, t + 30.0],
        "while it is withheld the record is said to be coming, each cycle (%s)"
        % (ctx.rx.pending,),
    )
    _vote_all(ctx, 208.0, t + 61.0)
    _nh_joint_consensus(ctx, t + 61.0)
    check(
        len(ctx.rx.recs) == 1 and abs(ctx.rx.recs[0][1] * CHIP_RATE - 208.0) < 5.0,
        "published once it has stood 60 s (%s)" % (ctx.rx.recs,),
    )
    check(ctx.rx.pending[-1] == t + 30.0, "and no longer said to be coming")
    # a move of two code periods (2 ms): the count starts again
    n = len(ctx.rx.recs)
    _vote_all(ctx, 208.0 + 2 * CODE_LEN, t + 70.0)
    _nh_joint_consensus(ctx, t + 70.0)
    _vote_all(ctx, 208.0 + 2 * CODE_LEN, t + 120.0)
    _nh_joint_consensus(ctx, t + 120.0)
    check(len(ctx.rx.recs) == n, "a moved offset is withheld for 60 s")
    _vote_all(ctx, 208.0 + 2 * CODE_LEN, t + 131.0)
    _nh_joint_consensus(ctx, t + 131.0)
    check(len(ctx.rx.recs) == n + 1, "...and published after them")
    # a disputed cycle: the satellites split over three periods, no quorum
    n = len(ctx.rx.recs)
    for j, prn in enumerate((1, 3, 4, 6, 9)):
        ctx._delta = 208.0 + (2, 2, 6, 18, 13)[j] * CODE_LEN
        _nh_joint_vote(ctx, prn, true_ph(ctx, prn, 1000 + j), 1000 + j, 120.0, t + 140.0)
    _nh_joint_consensus(ctx, t + 140.0)
    check(
        ctx.cpt.nh_ok_since is None and not nh_joint_settled(ctx.cpt, t + 140.0),
        "a disputed cycle unsettles it",
    )
    check(ctx.rx.pending[-1] == t + 140.0, "and the record is said to be coming again")
    _vote_all(ctx, 208.0 + 2 * CODE_LEN, t + 150.0)
    _nh_joint_consensus(ctx, t + 150.0)
    check(len(ctx.rx.recs) == n, "agreement again: withheld until it has stood 60 s")
    _vote_all(ctx, 208.0 + 2 * CODE_LEN, t + 211.0)
    _nh_joint_consensus(ctx, t + 211.0)
    check(len(ctx.rx.recs) == n + 1, "...then published")


def main():
    for fn in (
        test_consensus_resolves,
        test_min_prns_falsifier,
        test_split_votes_do_not_resolve,
        test_boundary_is_not_special,
        test_noisy_sat_is_carried,
        test_consensus_kept_when_votes_expire,
        test_no_cycle_time_does_not_kill_the_chain,
        test_model_mode_takes_the_clock_record,
        test_record_published_only_when_settled,
    ):
        print(fn.__name__)
        fn()
    print("\n%s (%d failure(s))" % ("FAIL" if _fails else "ALL PASS", len(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
