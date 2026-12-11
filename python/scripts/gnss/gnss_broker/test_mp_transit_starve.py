"""Model primacy's starvation exit does not run on transit time.

    python3 -m gnss_broker.test_mp_transit_starve     (from python/scripts/gnss)

Inside the transit cone seeding skips every other PRN's detection on purpose, so a model-primary
(flipped) satellite gets none there. Its starvation clock (model_primacy_starve_s) used to keep
running, so in a transit longer than that the satellite left primacy mid-transit with nothing to
re-anchor it, and its frozen search seed slid off the signal (GPS L5, 12-11: 340 silent fleet-ADR
breaks at el >= 15, against 0 on E5a and 1 on B2a over the same transits; dtv's trace of PRN 27).
The checks drive instr_model_primacy on a minimal context.
"""

import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnss_broker import instruments  # noqa: E402
from gnss_broker.transport import _now  # noqa: E402

PRN = 27
_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def ctx_with(last_det_age_s):
    return NS(
        args=NS(
            model_primacy_max=4,
            model_primacy_starve_s=600.0,
            model_primacy_exit_p95=0.5,
            model_primacy_p95=0.3,
            model_primacy_min_n=20,
            dr_clock_transit_freeze_deg=2.0,
        ),
        dllp=NS(
            innov_pub={
                str(PRN): {
                    "minnov_chips": 0.0,
                    "minnov_p95_10m": 0.1,
                    "minnov_n_10m": 50,
                }
            }
        ),
        mp_flipped={PRN},
        mp_last_det={PRN: _now() - last_det_age_s},
        mp_cooldown={},
        dr_state={"seeded": {PRN}, "pin": {PRN: 0.0}},
        dr_untrusted={},
        probe_set=set(),
        cp_held=set(),
    )


def run(cone, age):
    saved = instruments._in_transit_cone
    instruments._in_transit_cone = lambda ctx: cone
    try:
        ctx = ctx_with(age)
        instruments.instr_model_primacy(ctx)
    finally:
        instruments._in_transit_cone = saved
    return ctx


def test_starves_outside_a_transit():
    ctx = run(None, 700.0)
    check(
        PRN not in ctx.mp_flipped,
        "700 s without a detection, no transit: the referee starves and the PRN exits",
    )


def test_holds_through_a_transit():
    ctx = run((1.0, ("C", 20)), 700.0)
    check(
        PRN in ctx.mp_flipped,
        "700 s without a detection inside the transit cone: the PRN stays model-primary",
    )
    check(PRN in ctx.dr_state["seeded"], "its seed stays the model's")
    check(_now() - ctx.mp_last_det[PRN] < 5.0, "the starvation clock restarts from now")


def test_a_bad_referee_still_exits_in_a_transit():
    saved = instruments._in_transit_cone
    instruments._in_transit_cone = lambda ctx: (1.0, ("C", 20))
    try:
        ctx = ctx_with(10.0)
        ctx.dllp.innov_pub[str(PRN)]["minnov_p95_10m"] = 0.9
        instruments.instr_model_primacy(ctx)
    finally:
        instruments._in_transit_cone = saved
    check(
        PRN not in ctx.mp_flipped,
        "a MINNOV p95 over the exit bar still exits inside the cone",
    )


def main():
    for fn in (
        test_starves_outside_a_transit,
        test_holds_through_a_transit,
        test_a_bad_referee_still_exits_in_a_transit,
    ):
        print(fn.__name__)
        fn()
    print("\n%s (%d failure(s))" % ("FAIL" if _fails else "ALL PASS", len(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
