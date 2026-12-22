"""Scheduled seeds (--seed-at-lead-s) and the second Doppler rate (--dr-doppler-rate2).

    python3 -m gnss_broker.test_seed_at_hop     (from python/scripts/gnss)

at_hop is one F-engine hop for a whole pass's payload, a lead after the POST on the hop axis.
doppler_rate2_hz_s2 is the second difference of the model's range rate over the three epochs
the rate uses, shipped at the seed's label; fits.tracker_phase_at and dr_seed_phys carry its
code term, (f_chip/f_carrier) * rate2 * dt^3 / 6, as gnss::propagate_seed does. With both off
a seed is what it was. dr_seed runs on test_jointsource's chain.

@author Keith Vanderlinde
"""

import ast
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnss_broker import cli, seeding  # noqa: E402
from gnss_broker import test_jointsource as tj  # noqa: E402
from gnss_broker.fits import dr_seed_phys, held_phase, tracker_phase_at  # noqa: E402

C = 299792458.0
PRN = 3

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def test_at_hop():
    print("at_hop: a lead after the POST on the hop axis")
    hps = tj.HPS
    check(seeding.seed_at_hop(1000.0, 1.4, 0.0, hps) is None, "lead 0: unscheduled")
    check(seeding.seed_at_hop(None, 1.4, 1.0, hps) is None, "no hop axis: unscheduled")
    h = seeding.seed_at_hop(1000.0, 1.4, 1.0, hps)
    check(
        isinstance(h, int) and h == int(round(1002.4 * hps)),
        "axis 1000 s, 1.4 s into the pass, lead 1 s: hop of 1002.4 s (%r)" % h,
    )


def _pass_hop(t0, list_update_s, pass_s, axis_t0, lead):
    """The at_hop the broker's main() gives a pass, from its own statements: the axis read at
    t0, the instance lists refreshed for list_update_s, then pass_s until the POSTs."""
    body = [
        n
        for n in ast.walk(tj._main_tree())
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in ("_into", "_at_hop")
    ]
    names = [n.targets[0].id for n in body]
    if names != ["_into", "_at_hop"]:
        raise AssertionError("main() assigns %r" % names)
    ns = dict(
        t0=t0,
        t_wall=t0 + list_update_s,
        time=types.SimpleNamespace(time=lambda: t0 + list_update_s + pass_s),
        _TR=types.SimpleNamespace(mode=None),
        _ctx=None,
        axis_now=lambda ctx: axis_t0,
        seeding=seeding,
        args=types.SimpleNamespace(seed_at_lead_s=lead, hops_per_sec=tj.HPS),
    )
    return tj._run_nodes(body, ns)["_at_hop"]


def test_pass_time():
    print("the pass's time counts from the axis reading, the instance lists' refresh included")
    for upd in (0.0, 4.0):
        h = _pass_hop(1.7e9, upd, 1.4, 1000.0, 0.5)
        want = 1000.0 + upd + 1.4 + 0.5
        check(
            abs(h / tj.HPS - want) < 1e-4,
            "lists refreshed in %.0f s: hop of %.3f s (want %.3f)" % (upd, h / tj.HPS, want),
        )


def test_lead_check():
    print("--seed-at-lead-s must be shorter than the pass interval")
    for lead, ok in ((0.0, True), (0.5, True), (1.9, True), (2.0, False), (3.0, False)):
        try:
            cli.check_seed_lead(types.SimpleNamespace(seed_at_lead_s=lead, interval=2.0))
            got = True
        except SystemExit:
            got = False
        check(got == ok, "lead %.1f s, interval 2 s: %s" % (lead, "taken" if got else "refused"))


def test_phase_mirrors():
    print("the tracker's phase: the second rate adds (f_chip/f_carrier) * rate2 * dt^3 / 6")
    k = tj.REF / tj.CARR
    # 100 s after sample 0: dr_seed_phys rebuilds the phase through t * f_chip, whose ulp a
    # day in (1e-4 chips) would hide the term.
    h0 = int(100.0 * tj.HPS)
    geo = (tj.HPS, tj.REF, tj.CARR, 1.0, tj.MOD)
    for name, extra in (("cp0", {}), ("at-ref phase", {"code_phase_at_ref_chips": 77.0})):
        seed = dict(
            doppler_hz=-900.0,
            code_phase_chips=4321.0,
            code_phase_rate=0.0,
            ref_hop=h0,
            doppler_rate_hz_s=-30.0,
            **extra,
        )
        seed2 = dict(seed, doppler_rate2_hz_s2=0.6)
        for dt in (-3.0, 0.0, 2.1, 10.0):
            h1 = h0 + int(round(dt * tj.HPS))
            want = k * 0.6 * ((h1 - h0) / tj.HPS) ** 3 / 6.0
            for fn in (tracker_phase_at, held_phase) + ((dr_seed_phys,) if not extra else ()):
                d = fn(seed2, h1, *geo) - fn(seed, h1, *geo)
                d = (d + tj.MOD / 2.0) % tj.MOD - tj.MOD / 2.0
                check(
                    abs(d - want) < 1e-6,
                    "%s seed, %s, dt %+.1f s: %+.6f chips (want %+.6f)"
                    % (name, fn.__name__, dt, d, want),
                )


def _model(ctx, t0):
    """A range rate with curvature at t0 - 2, t0, t0 + 2 s, where dr_seed reads it."""
    rr = lambda t: 1200.0 - 9.0 * (t - t0) + 0.04 * (t - t0) ** 2  # noqa: E731
    key = ("G", PRN)
    ctx.dr_state["pd0"] = {key: {"el": 40.0, "range_rate_mps": rr(t0 - 2.0)}}
    ctx.drp.pd = {key: {"el": 40.0, "range_rate_mps": rr(t0)}}
    ctx.drp.pd2 = {key: {"el": 40.0, "range_rate_mps": rr(t0 + 2.0)}}
    dm, d0, dp = (-rr(t) / C * tj.CARR for t in (t0 - 2.0, t0, t0 + 2.0))
    return d0, (dp - dm) / 4.0, (dp - 2.0 * d0 + dm) / 4.0


def _born(rate2, lead):
    """One satellite born on the curved model, then slewed: (ctx, D0, rate, rate2, seeds)."""
    _o, _c, _l, ctx = tj.run_dr_seed(
        tj.make_rx("fed"), None, {}, prns=(PRN,), argkw={"dr_doppler_rate2": rate2}
    )
    d0, r, r2 = _model(ctx, ctx.drp.t_now_abs)
    ctx.drp.t_fc_abs = ctx.drp.t_now_abs + lead
    ctx.seeds.clear()
    ctx.dr_state["seeded"].clear()
    ctx.dr_state["pin"].clear()
    tj._rerun(ctx)
    birth = dict(ctx.seeds[PRN])
    ctx.sig_of = lambda st: 10.0  # locked and model-owned: the next pass slews it
    lines, _ = tj._rerun(ctx)
    slewed = [m for m in lines if m.startswith("dead-reckon SLEW PRN %d" % PRN)]
    return d0, r, r2, birth, dict(ctx.seeds[PRN]), slewed


def test_dr_seed_rate2():
    print("dr_seed: the second difference of the model's range rate, at the label")
    for lead in (0.0, 1.0):
        d0, r, r2, birth, slew, slewed = _born(True, lead)
        check(bool(slewed), "lead %.0f s: the second pass slewed the seed" % lead)
        for name, sd in (("birth", birth), ("slew", slew)):
            check(
                abs(sd["doppler_rate2_hz_s2"] - r2) < 1e-9 and abs(r2) > 0.1,
                "lead %.0f s, %s: rate2 %+.4f Hz/s^2 (model %+.4f)"
                % (lead, name, sd["doppler_rate2_hz_s2"], r2),
            )
            check(
                abs(sd["doppler_rate_hz_s"] - (r + r2 * lead)) < 1e-9,
                "lead %.0f s, %s: rate at the label %+.4f Hz/s (model %+.4f)"
                % (lead, name, sd["doppler_rate_hz_s"], r + r2 * lead),
            )
            want = d0 + r * lead + 0.5 * r2 * lead * lead
            check(
                abs(sd["doppler_hz"] - want) < 1e-9,
                "lead %.0f s, %s: Doppler at the label %+.4f Hz (model %+.4f)"
                % (lead, name, sd["doppler_hz"], want),
            )
    d0, r, r2, birth, slew, _s = _born(False, 1.0)
    check(
        "doppler_rate2_hz_s2" not in birth
        and "doppler_rate2_hz_s2" not in slew
        and abs(birth["doppler_rate_hz_s"] - r) < 1e-9
        and abs(birth["doppler_hz"] - (d0 + r * 1.0)) < 1e-9,
        "option off: no rate2 key, the rate and Doppler as before",
    )


def main():
    test_at_hop()
    test_pass_time()
    test_lead_check()
    test_phase_mirrors()
    test_dr_seed_rate2()
    if _fails:
        print("\nFAILED %d check(s):" % len(_fails))
        for f in _fails:
            print("  " + f)
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
