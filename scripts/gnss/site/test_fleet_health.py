#!/usr/bin/env python3
"""fleet_health.py's inst_phase check, on made-up status files of the lane relay.

    /home/kvand/gnss/venv/bin/python scripts/gnss/site/test_fleet_health.py

From 2026-12-19 the relay sent no instrumental phase table for 3.4 days and nothing said so.
Nothing here reaches a node.
"""
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fleet_health  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def main():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "current.json")

    def judge(age=0.0, start_age=86400.0, **phase):
        """The check on a relay status `age` old, with this inst_phase."""
        now = time.time()
        p = {
            "from": "live",
            "start": now - start_age,
            "knots": 130,
            "why_none": "",
            "checked": now - 100.0,
            "poor": "",
        }
        p.update(phase)
        with open(path, "w") as fh:
            json.dump({"t": now - age, "inst_phase": p}, fh)
        return fleet_health.check_inst_phase(path, 2700.0, 1800.0)

    try:
        r = judge()
        check(r["bad"] is False and "issue" not in r, "a live table is good (%s)" % r)
        none = {"from": None, "knots": 0, "why_none": "the steps are not measured"}
        r = judge(**none)
        check(
            r["bad"] is True and "steps are not measured" in r["issue"],
            "no table a day after the start is bad, with the relay's reason",
        )
        check(judge(start_age=1500.0, **none)["bad"] is False, "25 min after it is not")
        check(judge(start_age=2800.0, **none)["bad"] is True, "47 min after it is")
        check(judge(poor="3 of 60 follow it")["bad"] is True, "a poor table is bad")
        old = time.time() - 2000.0
        check(judge(checked=old)["bad"] is True, "one not checked for 33 min is bad")
        rows = {"from": "steps", "checked": None, "poor": None}
        check(judge(**rows)["bad"] is True, "a table nobody checks is bad")
        check(
            judge(start_age=1500.0, **rows)["bad"] is False,
            "but does until the live one can be there",
        )
        check(judge(age=2000.0)["bad"] is True, "a relay that stopped is bad")
        with open(path, "w") as fh:
            json.dump({"t": time.time(), "inst_phase": None}, fh)
        r = fleet_health.check_inst_phase(path, 2700.0, 1800.0)
        check(r["bad"] is True, "a relay without a table is bad")
        os.remove(path)
        r = fleet_health.check_inst_phase(path, 2700.0, 1800.0)
        check(r["bad"] is True, "so is one without a status")
    finally:
        shutil.rmtree(d)
    print("FAILED: %s" % ", ".join(_fails) if _fails else "all passed")
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
