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


def node_metrics(packed, off, late=(3, 3)):
    """What a node's /metrics says of its record stream, among other things. kotekan leaves out a
    counter that was never raised."""
    line = 'kotekan_gnss_rec_stream_frames_total{stage_name="/gnss%d_rec_stream",result="%s"} %s\n'
    text = 'kotekan_gnss_n2project_frames_total{stage_name="/gnss0_x"} 1234\n'
    for half in (0, 1):
        text += line % (half, "packed", packed[half]) if packed[half] else ""
        text += line % (half, "off", off)
        text += line % (half, "late", late[half])
    return text.encode()


def archive():
    """check_archive: silent without finished files, then it wants recent runs and no long wait."""
    d, now = tempfile.mkdtemp(), time.time()
    day = os.path.join(d, "sums", "20261223")
    os.makedirs(day)
    last = {"at": now - 600, "waiting": 0, "oldest_waiting_h": 0.0, "clash": [], "kept": 48, "free_gb": 2500}

    def look(**more):
        with open(os.path.join(d, "archive.json"), "w") as fh:
            json.dump({**last, **more}, fh)
        return fleet_health.check_archive(d, now)

    try:
        check(fleet_health.check_archive(d, now) is None, "archive: no finished file, no line")
        old = os.path.join(day, "rec_20261223T010000Z.grd")
        open(old, "w").close()
        os.utime(old, (now - 9000,) * 2)
        r = fleet_health.check_archive(d, now)
        check(r["bad"] and "never run" in r["issue"], "a finished file and no run is bad")
        check(not look()["bad"], "a recent run with nothing waiting is good")
        check(look(at=now - 9000)["bad"], "a last run hours ago is bad")
        check(not look(waiting=2, oldest_waiting_h=1.5)["bad"], "a short wait is not")
        check(look(waiting=9, oldest_waiting_h=7.0)["bad"], "a long one is")
        check(look(clash=["sums/x.grd"])["bad"], "so is another file of the name on cs00")
    finally:
        shutil.rmtree(d)


def site_archive():
    """check_site_archive: fresh and clean is good; old, missing, or with a clash, an error or a
    file kept past expiry is bad."""
    d, now = tempfile.mkdtemp(), time.time()
    path = os.path.join(d, "obs_archive_status.json")
    ok = {"at": now - 3600, "archived": 3, "clash": [], "errors": [], "kept_past_expiry": [],
          "waiting": 0}

    def look(age=600.0, **more):
        with open(path, "w") as fh:
            json.dump({**ok, **more}, fh)
        os.utime(path, (now - age,) * 2)
        return fleet_health.check_site_archive(path, now)

    try:
        check(fleet_health.check_site_archive(path, now)["bad"], "site archive: no status is bad")
        check(not look()["bad"], "a fresh clean status is good")
        check(look(age=27 * 3600)["bad"], "one 27 h old is bad")
        check(look(clash=["a"])["bad"], "a clash is bad")
        check(look(errors=["b"])["bad"], "an error is bad")
        check(look(kept_past_expiry=["c"])["bad"], "a file kept past expiry is bad")
    finally:
        shutil.rmtree(d)


def site_rows():
    """check_site_rows: no file says nothing; fresh and quiet is good; an alarm, a stop or 25 min
    of silence is bad."""
    d, now = tempfile.mkdtemp(), time.time()
    path = os.path.join(d, "rows_guard.json")

    def look(age=60.0, **more):
        with open(path, "w") as fh:
            json.dump({"at": now - age, "free_gb": 2600, "alarm": False, "stopped": False, **more},
                      fh)
        os.utime(path, (now - age,) * 2)
        return fleet_health.check_site_rows(path, now)

    try:
        check(not fleet_health.check_site_rows(path, now)["bad"], "site rows: no file is not bad")
        check(not look()["bad"], "a fresh quiet guard is good")
        check(look(age=1500.0)["bad"], "one 25 min old is bad")
        check(look(alarm=True)["bad"], "an alarm is bad")
        check(look(stopped=True)["bad"], "a stopped writer is bad")
        with open(path, "w") as fh:
            fh.write("{torn")
        check(fleet_health.check_site_rows(path, now)["bad"], "an unreadable file is bad")
    finally:
        shutil.rmtree(d)


def reduce():
    """check_reduce: silent without finished files, then it wants recent runs, no long wait and
    no piece given up."""
    d, now = tempfile.mkdtemp(), time.time()
    day, out = os.path.join(d, "sums", "20261223"), os.path.join(d, "out")
    os.makedirs(day)
    os.makedirs(out)
    last = {"ended": now - 600, "waiting": 0, "oldest_waiting_h": 0.0, "failed": [], "given_up": []}

    def look(**more):
        with open(os.path.join(out, "reduce.json"), "w") as fh:
            json.dump({**last, **more}, fh)
        return fleet_health.check_reduce(out, d, now)

    try:
        check(fleet_health.check_reduce(out, d, now) is None, "reduce: no finished file, no line")
        old = os.path.join(day, "rec_20261223T010000Z.grd")
        open(old, "w").close()
        os.utime(old, (now - 9000,) * 2)
        r = fleet_health.check_reduce(out, d, now)
        check(r["bad"] and "never run" in r["issue"], "a finished file and no run is bad")
        check(not look()["bad"], "a recent run with nothing waiting is good")
        check(look(ended=now - 9000)["bad"], "a last run hours ago is bad")
        check(not look(waiting=2, oldest_waiting_h=1.5, failed=["x: exit 1"])["bad"],
              "a short wait and a failure that is tried again are not")
        check(look(waiting=9, oldest_waiting_h=7.0)["bad"], "a long wait is")
        check(look(given_up=["yield_20261223T01.json"])["bad"], "so is a piece given up")
        check(look(disk=True)["bad"], "and a disk below the floor")
    finally:
        shutil.rmtree(d)


def rec():
    """check_rec: silent until a unit is enabled or a node sends, then one line for each thing."""
    d = tempfile.mkdtemp()
    links = os.path.join(d, "units", "default.target.wants")
    os.makedirs(links)
    os.makedirs(os.path.join(d, "sums", "20261222"))
    table = os.path.join(d, "dirs.bin")
    old = os.path.join(d, "sums", "20261222", "rec_20261222T100000Z.grd")
    new = os.path.join(d, "sums", "20261222", "rec_20261222T110000Z.grd.part")
    met = {"up": True, "ages": {}, "writing": 1, "records": {}}
    real = fleet_health.get

    def answer(url, timeout=5.0):
        if not met["up"]:
            raise OSError("connection refused")
        assert url == "http://h:1/metrics"
        text = 'kotekan_gnss_rec_sum_writing{stage_name="/gnss_rec_sum"} %d\n' % met["writing"]
        for k, age in met["ages"].items():
            text += (
                'kotekan_gnss_rec_sum_half_age_seconds{stage_name="/gnss_rec_sum",node="%s",'
                'half="%s"} %s\n' % (*k.split("/"), age)
            )
        for (chain, kind), n in met["records"].items():
            text += (
                'kotekan_gnss_rec_sum_records_total{stage_name="/gnss_rec_sum",chain="%s",'
                'kind="%s"} %d\n' % (chain, kind, n)
            )
        return text.encode()

    def look(senders=(), prev=None, off=(), **more):
        rec = {k: {"packed": 7200} for k in senders}
        rec.update({k.replace("_", "/"): v for k, v in more.items()})
        r = fleet_health.check_rec(
            rec, prev or {}, set(off), d, os.path.join(d, "units"), "http://h:1", 60.0, 60.0, 300.0
        )
        return r, sorted(k for k, v in r.items() if v["bad"])

    def touch(path, age=0.0):
        with open(path, "w"):
            pass
        os.utime(path, (time.time() - age,) * 2)

    try:
        fleet_health.get = answer
        check(look() == ({}, []), "nothing is said of a stream that is not there")
        r = look(cx19_0={"off": 7200}, cx19_1={"off": 7200})
        check(r == ({}, []), "nor of one that is switched off on the nodes")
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

        two = ["cx19/0", "cx27/1"]
        met["ages"] = {two[0]: 0.4, two[1]: 1.2, "cx42/0": 9e5}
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
        # A process that starts again in the second in which the one before opened its file.
        left = new.replace("Z.grd.part", "Z_1.grd")
        touch(left, 400.0)
        touch(new, 1.0)
        r, bad = look(two)
        check(bad == [] and r["file"]["age_s"] <= 2, "one left by a crash is not taken for it (%s)" % r)
        os.remove(left)
        touch(new)
        met["writing"] = 0
        r, bad = look(two)
        check(bad == ["file"] and "disk" in r["file"]["issue"], "so is a stage that cannot write")
        met["writing"] = 1

        # What becomes of the records: counted from one look to the next, over all chains.
        def records(gw, cs, **more):
            met["records"] = {("gw_1202", "complex"): gw, ("cs_1176", "complex"): cs}
            met["records"].update({("gw_1202", k): n for k, n in more.items()})
            r, bad = look(two, prev=records.last)
            records.last = r
            return bad, r["receiver"].get("issues")

        records.last = {}
        check(records(0, 5, no_signs=900)[0] == [], "the first look at the records says nothing")
        check(records(0, 9, no_signs=1900)[0] == [], "one chain with only power is no fault")
        bad, why = records(0, 9, no_signs=2900)
        check(bad == ["receiver"] and why == ["only power, no complex sums"], "all chains are (%s)" % why)
        check(records(0, 9, no_signs=2900)[0] == [], "nothing at all is another check's")
        bad, why = records(7, 9, no_signs=3900, doubtful=100)
        check(bad == ["receiver"] and "wrong time" in why[0], "so are records of a wrong time (%s)" % why)
        bad, why = records(8, 9, no_signs=3900, doubtful=100, no_reference=5)
        check(bad == ["receiver"] and "element model" in why[0], "or without a model (%s)" % why)
        check(records(3, 2, no_signs=5)[0] == [], "after a restart it counts from 0")
        met["records"] = {}

        # Which GPUs should send.
        off, on = {"off": 7200}, {"packed": 7200}
        r, bad = look(cx19_0=on, cx19_1=on, cx27_0=off, cx27_1=off)
        met["ages"].update({"cx19/1": 1, "cx27/0": 1})
        check("senders" not in bad and r["senders"]["sending"] == 2, "nodes not yet switched on are no fault")
        r, bad = look(cx19_0=on, cx19_1=on, cx27_0=on, cx27_1=on, prev=r)
        check(bad == [] and set(r["senders"]["sent"]) == {"cx19/0", "cx19/1", "cx27/0", "cx27/1"},
              "all four send and are remembered (%s)" % r["senders"])
        r, bad = look(cx19_0=on, cx19_1=on, cx27_0=off, cx27_1=off, prev=json.loads(json.dumps(r)))
        check(
            bad == ["senders"] and r["senders"]["issues"] == ["cx27/0: off 7200", "cx27/1: off 7200"],
            "a node that is off after a restart is named (%s)" % r["senders"],
        )
        r, bad = look(cx19_0=off, cx19_1=off, cx27_0=off, cx27_1=off, prev=r)
        check(bad == ["senders"] and len(r["senders"]["issues"]) == 4, "also when none is left that sends")
        x, bad = look(cx19_0=on, cx19_1=on, cx27_0=off, cx27_1=off, prev=r, off=["cx27"])
        check(bad == [], "a node that is off on purpose is not (%s)" % x["senders"])
        x, bad = look(cx19_0=on, cx19_1=on, prev=r)
        check(bad == [], "one that does not answer is the node check's")
        r, bad = look(cx19_0=on, cx19_1={"off": 7190, "error": 10})
        check(bad == ["senders"] and "error 10" in r["senders"]["issues"][0],
              "a GPU whose stage switched itself off is named with the errors (%s)" % r["senders"])
        r, bad = look(cx19_0={"packed": 6000, "late": 1200}, cx19_1={"packed": 7000, "late": 200})
        check(bad == ["senders"] and r["senders"]["issues"] == ["cx19/0: late 1200, packed 6000"],
              "so is one that drops more than a tenth of its frames (%s)" % r["senders"])
        r, bad = look(cx19_0={"late": 7200}, cx19_1={"mismatch": 7200})
        check("senders" in bad and len(r["senders"]["issues"]) == 2, "or that packs none at all")
        r, bad = look(cx19_0={"off": 7000, "packed": 100, "late": 100}, cx19_1={"off": 7200})
        check(bad == [], "a stream that is just switched on is not judged (%s)" % r)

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
            == {
                "0/packed": 7200.0, "0/off": 950.0, "0/late": 3.0,
                "1/packed": 10.0, "1/off": 950.0, "1/late": 3.0,
            },
            "the node's counters are kept (%s)" % looks[2]["cx19"],
        )
        on = [
            fleet_health.rec_senders(fleet_health.rec_rose(b, a)) for a, b in zip([{}] + looks, looks)
        ]
        check(
            on == [[], [], ["cx19/0", "cx19/1"], ["cx19/0"]],
            "a GPU sends if it packed and was not off in between (%s)" % on,
        )
        rec = fleet_health.rec_rose(looks[1], looks[3])
        check(
            rec == {"cx19/0": {"packed": 50.0, "off": 950.0, "late": 3.0}, "cx19/1": {"off": 950.0, "late": 3.0}},
            "after a restart of the node its counters start from 0 (%s)" % rec,
        )
        node = {"cx19": {"running": False, "error": "x"}}
        check(
            fleet_health.rec_rose(node, looks[2]) == {} and fleet_health.rec_rose(looks[2], node) == {},
            "a node that did not answer is not judged",
        )
    finally:
        fleet_health.get = real
        shutil.rmtree(d)


def phase_lines():
    """The fold's last word on its phase stage: a pass without one direction says so on a line of
    its own after the usual one, and that line is what the check must see (12-25: 27 min of
    phase12 not written after midnight, every pass "0 errors")."""
    d = tempfile.mkdtemp()
    try:
        log = os.path.join(d, "loop.log")
        ok = "phase stage: 100 frames in 1.0 s, 5 windows added, 3 rows written, 0 errors"
        no = "phase stage NO DIRECTIONS: 0 of 812 windows had a direction, no rows written"
        with open(log, "w") as fh:
            fh.write("x\n%s\n%s\ny\n" % (ok, no))
        last = fleet_health.last_phase_stage(log)
        check(last == no, "a pass without directions is the last word (got %r)" % last)
        check(not last.endswith(", 0 errors"), "and it is bad")
        with open(log, "a") as fh:
            fh.write(ok + "\n")
        check(fleet_health.last_phase_stage(log) == ok, "a later good pass clears it")
    finally:
        shutil.rmtree(d)


def main():
    archive()
    site_archive()
    site_rows()
    reduce()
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
    phase_lines()
    print("FAILED: %s" % ", ".join(_fails) if _fails else "all passed")
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
