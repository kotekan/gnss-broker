#!/usr/bin/env python3
"""gnss_ephemeris.with_qzss_l6e: every QZSS record is also filed under its L6E PRN (+10), the
same records, and nothing else changes."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gnss_ephemeris as ge  # noqa: E402

fails = []


def check(ok, msg):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", msg))
    if not ok:
        fails.append(msg)


j09, j02, g5 = [{"toe": 1}], [{"toe": 2}], [{"toe": 3}]
eph = {("J", 201): j09, ("J", 194): j02, ("G", 5): g5, ("J", 211): [{"toe": 9}]}
out = ge.with_qzss_l6e(eph)
check(out[("J", 204)] is j02, "194's records are filed under 204 too, not copied")
check(out[("J", 211)] == [{"toe": 9}], "a key already present is left as it is")
check(out[("G", 5)] is g5 and ("G", 15) not in out, "other systems are untouched")
check(
    eph == {("J", 201): j09, ("J", 194): j02, ("G", 5): g5, ("J", 211): [{"toe": 9}]},
    "the input is not modified",
)
check(
    ("J", 211) in ge.HEALTH_GATE_EXEMPT,
    "QZS-7's L6E PRN passes the health gate as 201 does",
)
print("%d FAILED" % len(fails) if fails else "all passed")
sys.exit(1 if fails else 0)
