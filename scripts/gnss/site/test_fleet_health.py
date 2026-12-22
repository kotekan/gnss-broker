#!/usr/bin/env python3
"""fleet_health.py's inst_phase check, on made-up status files of the lane relay, and its rec
check, on made-up metrics of the record stream's receiver and nodes.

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


def node_metrics(packed, off):
    """What a node's /metrics says of its record stream, among other things. kotekan leaves out a
    counter that was never raised."""
    line = 'kotekan_gnss_rec_stream_frames_total{stage_name="/gnss%d_rec_stream",result="%s"} %s\n'
    text = 'kotekan_gnss_n2project_frames_total{stage_name="/gnss0_x"} 1234\n'
    for half in (0, 1):
        text += line % (half, "packed", packed[half]) if packed[half] else ""
        text += line % (half, "off", off)
        text += line % (half, "late", 3)
    return text.encode()


def rec():
    """check_rec: silent until a unit is enabled or a node sends, then one line for each thing."""
    d = tempfile.mkdtemp()
    links = os.path.join(d, "units", "default.target.wants")
    os.makedirs(links)
    os.makedirs(os.path.join(d, "sums", "20261222"))
    table = os.path.join(d, "dirs.bin")
    old = os.path.join(d, "sums", "20261222", "rec_20261222T100000Z.grd")
    new = os.path.join(d, "sums", "20261222", "rec_20261222T110000Z.grd.part")
    met = {"up": True, "ages": {}, "writing": 1}
    real = fleet_health.get

    def answer(url, timeout=5.0):
        if not met["up"]:
            raise OSError("connection refused")
        assert url == "http://h:1/metrics"
        text = 'kotekan_gnss_rec_sum_writing{stage_name="/gnss_rec_sum"} %d\n' % met["writing"]
        for (n, h), age in met["ages"].items():
            text += (
                'kotekan_gnss_rec_sum_half_age_seconds{stage_name="/gnss_rec_sum",node="%s",'
                'half="%s"} %s\n' % (n, h, age)
            )
        return text.encode()

    def look(senders=()):
        r = fleet_health.check_rec(
            list(senders), d, os.path.join(d, "units"), "http://h:1", 60.0, 60.0, 300.0
        )
        return r, sorted(k for k, v in r.items() if v["bad"])

    def touch(path, age=0.0):
        with open(path, "w"):
            pass
        os.utime(path, (time.time() - age,) * 2)

    try:
        fleet_health.get = answer
        check(look() == ({}, []), "nothing is said of a stream that is not there")
        touch(table, 1e6)
        check(look() == ({}, []), "nor of one that was tried and is not enabled")
        os.symlink("x", os.path.join(links, "gnss-rec-dirs.service"))
        r, bad = look()
        check(bad == ["table"] and set(r) == {"table"}, "an old table is bad (%s)" % r)
        touch(table, 25.0)
        check(look()[1] == [], "one of 25 s is not")
        os.symlink("x", os.path.join(links, "gnss-rec-sum.service"))
        r, bad = look()
        check(
            bad == [] and set(r) == {"table", "receiver"},
            "a receiver that waits for nodes that are switched off is good (%s)" % r,
        )
        met["up"] = False
        r, bad = look()
        check(bad == ["receiver"], "one that does not answer is not (%s)" % r)
        met["up"] = True

        two = [("cx19", "0"), ("cx27", "1")]
        met["ages"] = {two[0]: 0.4, two[1]: 1.2, ("cx42", "0"): 9e5}
        touch(old, 3700.0)
        touch(new, 2.0)
        r, bad = look(two)
        check(bad == [] and r["file"]["newest"].endswith("110000Z.grd.part"), "all is well (%s)" % r)
        met["ages"][two[1]] = 61.0
        r, bad = look(two)
        check(
            bad == ["frames"] and r["frames"]["none_from"] == ["cx27/1 61 s ago"],
            "a GPU that sends and does not arrive is named (%s)" % r["frames"],
        )
        del met["ages"][two[1]]
        r, bad = look(two)
        check(r["frames"]["none_from"] == ["cx27/1 never"], "also if it never came")
        met["ages"][two[1]] = float("nan")
        check(look(two)[1] == ["frames"], "an age that is not a number is bad")
        met["ages"][two[1]] = 0.1
        touch(old, 1.0)
        touch(new, 400.0)
        r, bad = look(two)
        check(bad == ["file"] and r["file"]["age_s"] == 400, "a newest file that rests is bad")
        touch(new)
        met["writing"] = 0
        r, bad = look(two)
        check(bad == ["file"] and "disk" in r["file"]["issue"], "so is a stage that cannot write")
        met["writing"] = 1
        for n in ("dirs", "sum"):
            os.remove(os.path.join(links, "gnss-rec-%s.service" % n))
        os.remove(table)
        met["up"] = False
        r, bad = look(two)
        check(
            bad == ["receiver", "table"] and r["receiver"]["senders"] == 2,
            "nodes that send with nobody there: both are bad, enabled or not (%s)" % r,
        )

        # Which nodes send, from two looks at their metrics.
        looks = []
        for packed, off in (((0, 0), 900), ((50, 0), 950), ((7200, 10), 950), ((7300, 10), 950)):
            fleet_health.get = lambda url, timeout=5.0: (
                b'{"running": true}' if url.endswith("/status") else node_metrics(packed, off)
            )
            prev = looks[-1] if looks else {}
            looks.append(fleet_health.check_nodes(["cx19"], prev))
        check(
            looks[2]["cx19"]["rec_stream"]
            == {"0/packed": 7200.0, "0/off": 950.0, "1/packed": 10.0, "1/off": 950.0},
            "the node's counters are kept (%s)" % looks[2]["cx19"],
        )
        on = [fleet_health.rec_senders(b, a) for a, b in zip([{}] + looks, looks)]
        check(
            on == [[], [], [("cx19", "0"), ("cx19", "1")], [("cx19", "0")]],
            "a GPU sends if it packed and was not off in between (%s)" % on,
        )
        node = {"cx19": {"running": False, "error": "x"}}
        check(
            fleet_health.rec_senders(node, looks[2]) == []
            and fleet_health.rec_senders(looks[2], node) == [],
            "a node that did not answer is not judged",
        )
    finally:
        fleet_health.get = real
        shutil.rmtree(d)


def main():
    rec()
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
            "pol_known_frame0": now - start_age,
            "astray": [62],
            "unread": [5],
            "moved": {},
        }
        p.update(phase)
        with open(path, "w") as fh:
            json.dump({"t": now - age, "inst_phase": p}, fh)
        return fleet_health.check_inst_phase(path, 3000.0, 1800.0)

    try:
        r = judge()
        check(
            r["bad"] is False and "issue" not in r and "notice" not in r,
            "a live table is good (%s)" % r,
        )
        check(
            (r["astray"], r["unread"]) == ([62], [5]),
            "the inputs that do not follow it, and those not read, are listed",
        )
        r = judge(pol_known_frame0=1797380148)
        check(
            r["bad"] is False and "since the start 1797380148" in r["notice"],
            "an unknown step between the pol halves is said, and is not bad",
        )
        moved = {"54": 1797700800.0, "9": 1797700500.0}
        r = judge(moved=moved)
        check(
            r["bad"] is False
            and "inputs 9, 54 changed" in r["notice"]
            and "last at 2026-12-19T17:20Z" in r["notice"],
            "inputs that moved under one start are said, and are not bad (%s)" % r["notice"],
        )
        r = judge(moved=moved, pol_known_frame0=1797380148)
        check(
            "1797380148" in r["notice"] and "inputs 9, 54" in r["notice"],
            "both notices are given",
        )
        none = {"from": None, "knots": 0, "why_none": "the steps are not measured"}
        r = judge(**none)
        check(
            r["bad"] is True and "steps are not measured" in r["issue"],
            "no table a day after the start is bad, with the relay's reason",
        )
        check(judge(start_age=1500.0, **none)["bad"] is False, "25 min after it is not")
        check(judge(start_age=3100.0, **none)["bad"] is True, "52 min after it is")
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
        r = fleet_health.check_inst_phase(path, 3000.0, 1800.0)
        check(r["bad"] is True, "a relay without a table is bad")
        os.remove(path)
        r = fleet_health.check_inst_phase(path, 3000.0, 1800.0)
        check(r["bad"] is True, "so is one without a status")
    finally:
        shutil.rmtree(d)
    print("FAILED: %s" % ", ".join(_fails) if _fails else "all passed")
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
