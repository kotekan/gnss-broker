"""The detections the publisher re-serves are every detector's, not the last one's.

    python3 -m gnss_broker.test_last_dets     (from python/scripts/gnss)

With several --detectors the broker polls each one per cycle, and the publisher's
/get_detections must carry all of their lists. Checked on fits.merge_detections and on the
broker's detection poll, which must assign last_dets once per cycle from it, after the loop
over detectors.

@author Keith Vanderlinde
"""

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnss_broker import fits  # noqa: E402

BROKER = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "gps_distributed_broker.py",
)

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def test_merge():
    merge = getattr(fits, "merge_detections", None)
    check(merge is not None, "fits.merge_detections exists")
    if merge is None:
        return
    a, b, c = {"prn": 3}, {"prn": 5}, {"prn": 9}
    check(
        merge([[a], [b, c], []]) == [a, b, c], "three detectors -> all of their lists"
    )
    check(merge([[], None, [b]]) == [b], "an empty or missing list adds nothing")
    check(
        merge([[], []]) == [],
        "no detections anywhere -> empty (the caller keeps the last)",
    )


def test_poll_site():
    """In main(), last_dets is assigned outside the `for d_ep in detectors` loop, from
    merge_detections."""
    with open(BROKER) as f:
        tree = ast.parse(f.read(), BROKER)
    loops = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and ast.unparse(n.iter) == "detectors"
    ]
    check(len(loops) == 1, "one loop over the detectors (%d)" % len(loops))
    in_loop = [
        n
        for lp in loops
        for n in ast.walk(lp)
        if isinstance(n, ast.Assign)
        and any(ast.unparse(t).startswith("last_dets") for t in n.targets)
    ]
    check(not in_loop, "nothing inside it assigns last_dets (%d)" % len(in_loop))
    merged = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "merge_detections"
    ]
    check(len(merged) == 1, "the poll merges the lists with merge_detections")


def test_pair():
    """--detections-pair (CentiSpace-1: the search holds each satellite's pilot only): a pilot's
    detection seeds its partner when the partner has none; a partner's own detection stands;
    a missing pilot fills nothing."""
    pair = getattr(fits, "pair_detections", None)
    check(pair is not None, "fits.pair_detections exists")
    if pair is None:
        return
    d25, d1365, d53 = (40.0, 100.0, 7.0), (35.0, 99.0, 8.0), (30.0, -50.0, 3.0)
    best = {25: d25, 53: d53}
    filled = pair(best, {25: 1365, 53: 1368, 239: 1696})
    check(
        best[1365] == d25 and best[1368] == d53,
        "each pilot's detection seeds its partner",
    )
    check(
        1696 not in best and sorted(filled) == [1365, 1368],
        "no pilot detection, no partner",
    )
    best = {25: d25, 1365: d1365}
    check(
        pair(best, {25: 1365}) == [] and best[1365] == d1365,
        "a partner's own detection stands",
    )
    best = {25: d25}
    check(pair(best, None) == [] and best == {25: d25}, "no pairs: nothing changes")
    from gnss_broker.cli import parse_detections_pair

    check(
        parse_detections_pair("25:1365, 1437:226") == {25: 1365, 1437: 226},
        "--detections-pair parses PILOT:PARTNER items",
    )
    for bad in ("25:25", "25:1365,25:1368", "25:1365,1365:226", "25"):
        try:
            parse_detections_pair(bad)
            check(False, "--detections-pair refuses %r" % bad)
        except Exception:
            check(True, "--detections-pair refuses %r" % bad)


def main():
    for fn in (test_merge, test_poll_site, test_pair):
        print(fn.__name__)
        fn()
    print("\n%s (%d failure(s))" % ("FAIL" if _fails else "ALL PASS", len(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
