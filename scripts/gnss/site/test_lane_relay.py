#!/usr/bin/env python3
"""lane_relay.py's owner parse against the names a node serves.

    python3 scripts/gnss/site/test_lane_relay.py

A lane's owner is the assembler's kotekan unique_name, which starts with '/', plus
"/lane/<prn>" (GnssGpuRecordAssemble).
"""
import concurrent.futures
import math
import os
import sys
import tempfile
import types

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lane_relay  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def test_parse_owner():
    check(
        lane_relay.parse_owner("/gnss1_gps_l2c_n2assemble/lane/11") == ("gps_l2c", 11),
        "an owner names its chain",
    )
    check(
        lane_relay.parse_owner("/gnss0_gps_l5_n2assemble/lane/26") == ("gps_l5", 26)
        and lane_relay.parse_owner("/gnss0_sbas_l5_n2assemble/lane/131")
        == ("sbas_l5", 131),
        "GPS and SBAS L5 are two chains",
    )
    check(
        lane_relay.parse_owner("gnss1_gal_e6_n2assemble/lane/3") == ("gal_e6", 3),
        "no leading slash",
    )
    check(
        lane_relay.parse_owner("/gnss1_l2c_n2assemble/lane/11") == ("gps_l2c", 11)
        and lane_relay.parse_owner("/gnss0_n2assemble/lane/26") == ("gps_l5", 26)
        and lane_relay.parse_owner("/gnss0_l5_n2assemble/lane/131") == ("sbas_l5", 131),
        "a node on a config with the band tags: untagged = GPS L5, l5 = SBAS L5",
    )
    check(
        lane_relay.parse_owner("/gnss1_gps_l2c_n2combine/lane/11") == (None, None),
        "not an assembler",
    )


def test_transfer_table_refuses_an_unknown_chain():
    chains = {"gps_l5": None, "gps_l2c": None, "gal_e6": None}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fleet.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(
                {"common": {"fleet-lane-transfer": ["gps_l2c:1217.4-1237.8"]}}, fh
            )
        t = lane_relay.transfer_table(path, chains)
        check(
            list(t) == ["gps_l2c"] and t["gps_l2c"][0][0] == 6234,
            "a chain's targets are keyed by its broker key (%s)" % t,
        )
        with open(path, "w") as fh:
            yaml.safe_dump(
                {"common": {"fleet-lane-transfer": ["l2c:1217.4-1237.8"]}}, fh
            )
        try:
            lane_relay.transfer_table(path, chains)
            check(False, "a band tag is refused")
        except SystemExit as e:
            check(
                "not a chain the fleet builds" in str(e),
                "a band tag is refused: %s" % e,
            )


def test_repo_tables_name_chains():
    k = lane_relay.K
    chains = lane_relay.gnss_fleet.Fleet(
        os.path.join(k, lane_relay.FLEET), os.path.join(k, lane_relay.NODES)
    ).tracker_signals()
    for key in ("fleet-lane-transfer", "fleet-lane-transfer-bright"):
        t = lane_relay.transfer_table(os.path.join(k, lane_relay.FLEET), chains, key)
        check(
            set(t) <= set(chains),
            "the manifest's %s names chains (%s)" % (key, sorted(t)),
        )


def test_inst_stage():
    asm = {"kotekan_stage": "GnssGpuRecordAssemble"}
    cfg = {
        "gnss0_gps_l5_n2assemble": {"channel_ids": [1, 2, 3]},
        "gnss0_sbas_l5_n2assemble": {
            "channel_ids": [6103, 6119],
            "lane_transfer_freq_ids": [6110],
        },
        "gnss0_gps_l2c_n2assemble": {
            "channel_ids": [6285],
            "lane_transfer_freq_ids": [6250],
        },
        "gnss1_gal_e6_n2assemble": {
            "channel_ids": [6541, 6557],
            "lane_transfer_freq_ids": [6480],
        },
        "gnss1_gal_e5b_n2assemble": {
            "channel_ids": [6151, 6167, 6183],
            "lane_transfer_freq_ids": [6200],
        },
    }
    for v in cfg.values():
        v.update(asm)
    check(
        lane_relay.inst_stage(cfg, 0) == "gnss0_sbas_l5_n2assemble",
        "SBAS L5 when the GPS one transfers nothing",
    )
    check(
        lane_relay.inst_stage(cfg, 1) == "gnss1_gal_e5b_n2assemble",
        "else the most lane channels",
    )
    cfg["gnss0_gps_l5_n2assemble"]["lane_transfer_freq_ids"] = [6000]
    check(
        lane_relay.inst_stage(cfg, 0) == "gnss0_gps_l5_n2assemble",
        "the GPS L5 one first",
    )
    hosted = {
        "gnss%d_records"
        % g: dict(
            asm,
            chains={
                k[: -len("_n2assemble")]: {x: y for x, y in v.items() if x not in asm}
                for k, v in cfg.items()
                if k.startswith("gnss%d" % g)
            },
        )
        for g in (0, 1)
    }
    check(
        [lane_relay.inst_stage(hosted, g) for g in (0, 1)]
        == [lane_relay.inst_stage(cfg, g) for g in (0, 1)],
        "the same from the rows of record hosts",
    )
    check(
        lane_relay.inst_stage(
            {"gnss0_gps_l2c_n2assemble": cfg["gnss0_gps_l2c_n2assemble"]}, 0
        )
        is None,
        "one lane channel serves no estimate",
    )
    stage = {"source": "lanes"}
    own = lane_relay.Gpu("node-a", 0, stage, 3, "gnss0_gps_l5_n2assemble")
    by_chain = lane_relay.Gpu(
        "node-a",
        0,
        stage,
        3,
        "gnss0_gps_l5_n2assemble",
        lane_relay.gnss_fleet.config_host_bases(hosted, "http://node-a:12048"),
    )
    check(
        own.inst_url == "http://node-a:12048/gnss0_gps_l5_n2assemble/get_lane_inst"
        and by_chain.inst_url
        == "http://node-a:12048/gnss0_records/get_lane_inst?chain=gps_l5",
        "get_lane_inst at the row's own path, or by chain from its record host (%s)"
        % by_chain.inst_url,
    )
    unhosted = lane_relay.Gpu(
        "node-a",
        0,
        stage,
        3,
        "gnss0_gps_l5_n2assemble",
        lane_relay.gnss_fleet.config_host_bases(cfg, "http://node-a:12048"),
    )
    check(
        unhosted.inst_url
        == "http://node-a:12048/gnss0_gps_l5_n2assemble/get_lane_inst",
        "a config without record hosts: the row's own path (%s)" % unhosted.inst_url,
    )


def test_model_gate():
    """A gated group's decoys and "apply" go only to GPUs that measure; a GPU's sums are
    taken whole after a list reached it (the node restarted them), else less the last read.
    """
    grp = [
        {"name": "gw/A", "fids": [[6450, 6460]], "apply": True},
        {"name": "gw/A/decoy", "fids": [[6450, 6460]], "apply": False, "decoy": True},
        {"name": "gw/B", "fids": [[6450, 6460]], "apply": False},
    ]
    meas, old = _Unit("cx43/0", [6455]), _Unit("cx44/0", [6455])
    meas.measures = True
    check(
        lane_relay.model_for(meas, grp)
        == [
            {"name": "gw/A", "fids": [[6450, 6460]], "apply": True},
            {"name": "gw/A/decoy", "fids": [[6450, 6460]], "apply": False},
            {"name": "gw/B", "fids": [[6450, 6460]], "apply": False},
        ],
        "a measuring GPU gets every entry, the decoy marker left behind",
    )
    check(
        lane_relay.model_for(old, grp)
        == [
            {"name": "gw/A", "fids": [[6450, 6460]]},
            {"name": "gw/B", "fids": [[6450, 6460]]},
        ],
        "a GPU that does not measure: no decoys and no apply (all projected, as before)",
    )
    r1 = [{"name": "gw/A", "n": 30, "z2": 60.0}, {"name": "gw/B", "n": 30, "z2": 31.0}]
    d, last = lane_relay.model_sums(r1, None, False)
    check(
        d == {"gw/A": (30, 60.0), "gw/B": (30, 31.0)}, "the first read is taken whole"
    )
    r2 = [{"name": "gw/A", "n": 50, "z2": 90.0}, {"name": "gw/B", "n": 50, "z2": 52.0}]
    d, last = lane_relay.model_sums(r2, last, False)
    check(
        d == {"gw/A": (20, 30.0), "gw/B": (20, 21.0)},
        "no list since: the last read is taken off (%s)" % d,
    )
    r3 = [{"name": "gw/A", "n": 12, "z2": 13.0}]
    d, last = lane_relay.model_sums(r3, last, True)
    check(
        d == {"gw/A": (12, 13.0)}, "a list reached it: the node restarted, taken whole"
    )


def test_inst_errors_are_logged():
    """A failed get_lane_inst is logged, rate-limited, naming the url, as set_lanes is."""
    relay = lane_relay.Relay.__new__(lane_relay.Relay)
    relay.a = types.SimpleNamespace(inst_period=0.0, inst_phase="")
    relay.phase, relay.phase_why = None, ""
    relay.collect = lambda: ({}, {}, {})
    relay.bright = {}
    relay.inst_t = -1e9
    unit = types.SimpleNamespace(
        name="node-a/0",
        source=True,
        inst_url="http://node-a:12048/gnss0_records/get_lane_inst?chain=gps_l5",
    )
    relay.units = [unit]
    relay.get_inst = lambda u: (u, {"error": "HTTPError 404"})
    relay.pool = concurrent.futures.ThreadPoolExecutor(1)
    logged = []
    relay.rl = lambda key, msg, every: logged.append((key, msg))
    try:
        status = relay.cycle(post=False)
    finally:
        relay.pool.shutdown()
    check(
        logged
        == [(("inst", "node-a/0"), "get_lane_inst %s: HTTPError 404" % unit.inst_url)]
        and status["inst"]["instances"] == 0,
        "get_lane_inst's failure is logged with its url (%s)" % logged,
    )


class _Unit:
    def __init__(self, name, live):
        self.name, self.node, self.live = name, name.split("/")[0], live
        self.measures = False

    def wants(self, ranges):
        return lane_relay.Gpu.wants(self, ranges)


def test_bright_transfer():
    best = {
        ("bds_b3i", 14): ({"power": 400.0}, "cx51/1"),
        ("bds_b3i", 21): ({"power": 10.0}, "cx27/0"),
        ("bds_b3i", 22): ({"power": 8.0}, "cx27/0"),
        ("glo_l2of", 4): ({"power": 50.0}, "cx27/0"),
    }
    powers = {"bds_b3i": [400.0, 10.0, 8.0, 12.0], "glo_l2of": [50.0, 40.0]}
    b = lane_relay.bright_lanes(best, powers, 15.0)
    check(
        b == {("bds_b3i", 14)},
        "only the lane 15 dB above its band's median (%s)" % sorted(b),
    )
    check(
        lane_relay.bright_lanes(best, powers, 20.0) == set(),
        "a higher gate passes none",
    )
    check(("glo_l2of", 4) not in b, "fewer than 3 lanes in a band: no gate")

    relay = lane_relay.Relay.__new__(lane_relay.Relay)
    relay.table = {"glo_l2of": [[6339, 6440]]}
    relay.bright = {"bds_b3i": [[6234, 6450]], "glo_l2of": [[6234, 6338]]}
    src = _Unit("cx51/1", [6237, 6301, 6390, 6494])
    other = _Unit("cx27/0", [6240, 6400])
    lane = {
        "freq_id": 6494,
        "t_utc": 0.0,
        "los": [0, 0, 1],
        "los_rate": [0, 0, 0],
        "coh": 0.9,
        "power": 400.0,
        "owner": "/gnss1_bds_b3i_n2assemble/lane/14",
        "q": [[1, 0]],
    }
    best = {("bds_b3i", 14): (lane, src)}
    body = relay.body_for(src, best, None, {("bds_b3i", 14)})
    check(
        len(body["lanes"]) == 1 and body["lanes"][0]["fids"] == [[6234, 6450]],
        "a bright lane goes back to its own GPU, with only the bright targets",
    )
    check(
        relay.body_for(src, best, None, set())["lanes"] == [],
        "not bright: a band with no transfer table sends nothing",
    )
    lane2 = dict(lane, owner="/gnss0_glo_l2of_n2assemble/lane/4", freq_id=6390)
    best2 = {("glo_l2of", 4): (lane2, src)}
    body = relay.body_for(other, best2, None, {("glo_l2of", 4)})
    check(
        body["lanes"][0]["fids"] == [[6339, 6440], [6234, 6338]],
        "another GPU gets the fleet targets plus the bright ones",
    )
    body = relay.body_for(src, best2, None, {("glo_l2of", 4)})
    check(
        body["lanes"][0]["fids"] == [[6234, 6338]], "its own GPU only the bright ones"
    )


def test_served_lane():
    """A lane its GPU only serves (L1 C/A) goes back to that GPU too; of one satellite's
    L1 C/A and L2C lanes only L2C's goes to the shared L2 targets."""
    relay = lane_relay.Relay.__new__(lane_relay.Relay)
    relay.table = {"gps_l1ca": [[6181, 6390]], "gps_l2c": [[6181, 6390]]}
    relay.bright = {}
    relay.sys = {"gps_l1ca": "G", "gps_l2c": "G"}
    src, other = _Unit("cx43/0", [6237, 6301]), _Unit("cx43/1", [6285, 6301])
    l1 = {
        "freq_id": 8070,
        "t_utc": 0.0,
        "los": [0, 0, 1],
        "los_rate": [0, 0, 0],
        "coh": 0.9,
        "power": 40.0,
        "owner": "/gnss0_gps_l1ca_n2assemble/lane/19",
        "q": [[1, 0]],
    }
    best = {("gps_l1ca", 19): (l1, src)}
    body = relay.body_for(src, best, None, set(), keep=relay.nearest(best))
    check(
        len(body["lanes"]) == 1 and body["lanes"][0]["fids"] == [[6181, 6390]],
        "a lane measured on a channel its GPU does not project goes back to it",
    )
    l1b = dict(l1, owner="/gnss0_gps_l1ca_n2assemble/lane/5")
    l2 = dict(l1, owner="/gnss1_gps_l2c_n2assemble/lane/5", freq_id=6285)
    best = {
        ("gps_l1ca", 19): (l1, src),
        ("gps_l1ca", 5): (l1b, src),
        ("gps_l2c", 5): (l2, other),
    }
    keep = relay.nearest(best)
    check(
        keep == {("gps_l1ca", 19), ("gps_l2c", 5)},
        "L1 C/A's lane only for the satellite with no L2C lane (%s)" % sorted(keep),
    )
    body = relay.body_for(other, best, None, set(), keep=keep)
    check(
        sorted(L["id"].rsplit("/", 1)[1] for L in body["lanes"]) == ["19"],
        "L2C's own GPU gets L1 C/A's lane of the other satellite only",
    )


def test_inst_phase():
    """The phase table goes along turned to the newest start, an empty one while the steps
    since its start are not measured, and an unchanged one only every PHASE_REPOST_S."""
    import json
    import fengine_steps

    d = tempfile.mkdtemp()
    tab = {
        "made_frame0": 100,
        "adc_sample_ns": 0.3125,
        "n_inputs": 4,
        "fids": [6000, 6010],
        "phase_deg": [[0.0, 10.0, None, -20.0], [5.0, 15.0, 30.0, -15.0]],
        "t_tr_utc": "x",
    }
    paths = {k: os.path.join(d, k + ".json") for k in ("tab", "frame0", "steps")}
    json.dump(tab, open(paths["tab"], "w"))
    json.dump([{"frame0_int": 100}, {"frame0_int": 200}], open(paths["frame0"], "w"))
    steps = {"adc_sample_ns": 0.3125, "n_inputs": 4, "rows": []}
    fengine_steps.add_start(steps, 100, "a")
    fengine_steps.add_start(steps, 200, "b")
    fengine_steps.save(steps, paths["steps"])
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.a = types.SimpleNamespace(
        inst_phase=paths["tab"], frame0=paths["frame0"], steps=paths["steps"]
    )
    r.phase, r.phase_why, r.phase_sent = None, "", {}
    u = types.SimpleNamespace(name="cx43/0")
    check(r.phase_due(u) is None, "nothing read, nothing sent")
    r.phase = r.read_phase()
    check(
        r.phase == {} and "not measured" in r.phase_why,
        "an unmeasured start clears the table (%s)" % r.phase_why,
    )
    steps["rows"][-1]["steps"] = [0, 4, 0, -1]
    steps["rows"][-1]["pol_step"] = 0
    fengine_steps.save(steps, paths["steps"])
    r.phase = r.read_phase()
    check(
        r.phase.get("made_frame0") == 200 and r.phase_why == "",
        "turned to the newest start",
    )
    turn = 360.0 * 6000 * 195312.5 * 4 * 0.3125e-9
    got = r.phase["phase_deg"][0][1]
    check(
        abs((got - 10.0 - turn + 180.0) % 360.0 - 180.0) < 0.01,
        "input 1 turned by its 4 samples",
    )
    check(r.phase["phase_deg"][0][2] is None, "an empty entry stays empty")
    body = r.body_for(u, {}, None, (), r.phase_due(u))
    check(body.get("inst_phase") == r.phase, "the table goes in the body")
    key = json.dumps(r.phase, sort_keys=True)
    r.phase_sent[u.name] = (key, lane_relay.time.monotonic())
    check(r.phase_due(u) is None, "an unchanged table is not sent again at once")
    r.phase_sent[u.name] = (
        key,
        lane_relay.time.monotonic() - lane_relay.PHASE_REPOST_S,
    )
    check(r.phase_due(u) == r.phase, "but is after PHASE_REPOST_S")


def test_live_phase_table():
    """The live table of the present start goes out before anything else; one of an earlier start
    never does. With no table the protect and model lists go out empty, and the status says so.
    """
    import json

    d = tempfile.mkdtemp()
    source = os.path.join(d, "current.json")
    frame0, steps = os.path.join(d, "frame0.json"), os.path.join(d, "steps.json")
    tab = {
        "made_frame0": 100,
        "adc_sample_ns": 0.3125,
        "n_inputs": 2,
        "fids": [6000],
        "phase_deg": [[0.0, 10.0]],
    }
    follow = {
        "sha1": "x",
        "steps": [0, 1],
        "passes": [[1.0, 1.0, [0, 1]]],
        "checked": 1.0,
        "poor": "",
        "pol_known_frame0": 100,
        "quality": {
            "score": [0.97, 0.98],
            "median_rms_deg": [9.0, 10.0],
            "astray": [1],
            "unread": [0],
        },
        "moved": {"1": 250.0},
    }

    def dump(path, obj):
        with open(path, "w") as fh:
            json.dump(obj, fh)

    dump(source, tab)
    dump(frame0, [{"frame0_int": 100}, {"frame0_int": 200}])
    dump(steps, {"adc_sample_ns": 0.3125, "n_inputs": 2, "rows": []})
    live = lane_relay.inst_phase_table.live_path(source)
    dump(live, dict(tab, made_frame0=200, phase_deg=[[0.0, 55.0]], follow=follow))
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.a = types.SimpleNamespace(
        inst_phase=source,
        frame0=frame0,
        steps=steps,
        inst_period=0.0,
        timeout=1.0,
        protect_cut_jy=6.7,
    )
    r.rl = lane_relay.RateLimited()
    r.phase, r.phase_why, r.phase_sent, r.inst_t = None, "", {}, -1e9
    r.units, r.bright = [], {}
    r.psrc, r.msrc = [{"name": "Sun"}], [{"name": "SVN49"}]
    r.collect = lambda: ({}, {}, {})
    r.make_protect = lambda t=None: [{"name": "Sun"}]
    r.make_model = lambda t=None: [{"name": "SVN49", "fids": [[6255, 6255]]}]
    r.protect_why, r.model_stats = [], {}

    class Pool:
        map = staticmethod(lambda f, xs: [f(x) for x in xs])

    r.pool = Pool()
    st = r.cycle(post=False)
    p = st["inst_phase"]
    check(
        r.phase["phase_deg"] == [[0.0, 55.0]] and r.phase["made_frame0"] == 200,
        "the live table goes out",
    )
    check(
        (p["from"], p["start"], p["knots"], p["poor"], p["withheld"])
        == ("live", 200, 1, "", [])
        and p["median_rms_deg"] == [9.0, 10.0]
        and (p["astray"], p["unread"], p["pol_known_frame0"]) == ([1], [0], 100)
        and p["moved"] == {"1": 250.0},
        "the status says which table and how good (%s)" % p,
    )
    check(
        st["protect"]["sent"] == ["Sun"] and st["model"] == ["SVN49"],
        "with a table both lists go out",
    )
    dump(frame0, [{"frame0_int": 100}, {"frame0_int": 200}, {"frame0_int": 300}])
    st = r.cycle(post=False)
    p = st["inst_phase"]
    check(
        r.phase == {} and p["knots"] == 0 and p["from"] is None and p["start"] == 300,
        "a live table of an earlier start is never used",
    )
    check(
        p["why_none"] != "" and p["withheld"] == ["protect", "model"],
        "the status says why there is none and what is held back (%s)" % p,
    )
    check(
        r.protect == [] and r.model == [] and st["protect"]["sent"] == [],
        "without a table both lists go out empty",
    )
    u = _Unit("cx43/0", [6255])
    u.protect = u.model = True
    body = r.body_for(u, {}, None, (), r.phase_due(u), None, r.protect, r.model)
    check(
        body["protect"] == [] and body["model"] == [] and body["inst_phase"] == {},
        "the nodes are cleared of the table and of both lists",
    )
    dump(live, dict(tab, made_frame0=300, follow=follow))
    r.cycle(post=False)
    check(r.phase["made_frame0"] == 300, "the new start's live table goes out")
    with open(live, "w") as fh:
        fh.write("{")
    r.cycle(post=False)
    check(r.phase == {}, "a live file that cannot be read is none")
    rows = [
        {
            "frame0_int": t,
            "prev_frame0_int": t0,
            "start_utc": "x",
            "steps": [0, 0],
            "pol_step": 0,
        }
        for t, t0 in ((100, None), (200, 100), (300, 200))
    ]
    dump(steps, {"adc_sample_ns": 0.3125, "n_inputs": 2, "rows": rows})
    dump(live, dict(tab, made_frame0=300, phase_deg=[[0.0, 55.0]]))
    p = r.cycle(post=False)["inst_phase"]
    check(
        p["from"] == "steps" and r.phase["phase_deg"] == tab["phase_deg"],
        "a table somebody copied to live.json is none either: --inst-phase goes out",
    )
    r.a.inst_phase = ""
    st = r.cycle(post=False)
    check(
        st["protect"]["sent"] == ["Sun"] and st["model"] == ["SVN49"],
        "without --inst-phase the lists go out as before",
    )


def test_model():
    """--model: each lane_model GPU gets the emitters whose channels meet its live ones; []
    clears; the field is left out when the list cannot be made."""
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.rl = lane_relay.RateLimited()
    r.msrc, r.model, r.model_names = [{"name": "SVN49"}], None, None
    items = [
        {"name": "SVN49", "fids": [[6255, 6255]], "g": [[1.0, 0.0]]},
        {"name": "SVN49", "fids": [[6250, 6254], [6256, 6260]]},
    ]
    saved = lane_relay.model_sources.listing
    lane_relay.model_sources.listing = lambda t, src: items
    try:
        got = r.make_model(1.8e9)
    finally:
        lane_relay.model_sources.listing = saved
    check(got == items, "the listing is this cycle's field")
    rx, rx2, other = (
        _Unit("cx43/0", [6255]),
        _Unit("cx43/1", [6252]),
        _Unit("cx44/0", [6255]),
    )
    rx.model, rx2.model, other.model = True, True, False
    check(
        r.body_for(rx, {}, None, model=got).get("model") == items[:1],
        "a GPU on the learned channel only gets its entry with g",
    )
    check(
        r.body_for(rx2, {}, None, model=got).get("model") == items[1:],
        "a GPU off the learned channel gets the band's entry only",
    )
    check(
        "model" not in r.body_for(other, {}, None, model=got),
        "a GPU without lane_model none",
    )
    check(
        r.body_for(rx, {}, None, model=[]).get("model") == [],
        "nothing up -> [] (clears the node's list)",
    )
    check(
        "model" not in r.body_for(rx, {}, None, model=None), "None leaves the field out"
    )
    lane_relay.model_sources.listing = lambda *x: (_ for _ in ()).throw(
        RuntimeError("boom")
    )
    try:
        check(r.make_model(1.8e9) is None, "a failed ephemeris -> None (left out)")
    finally:
        lane_relay.model_sources.listing = saved
    # one source failing leaves the others listed
    r.msrc = [{"name": "SVN49"}, {"name": "guowang"}]

    def one(t, src):
        if src[0]["name"] == "guowang":
            raise RuntimeError("boom")
        return items[1:]

    lane_relay.model_sources.listing = one
    try:
        check(r.make_model(1.8e9) == items[1:], "a failed source leaves the others")
    finally:
        lane_relay.model_sources.listing = saved
    # a group kept to some nodes: only their GPUs get it, and "nodes" does not travel
    grp = [
        {"name": "DIGUI-56", "fids": [[6250, 6260]], "nodes": ["cx43"]},
        {"name": "SVN49", "fids": [[6250, 6260]]},
    ]
    other.model = True
    check(
        lane_relay.model_for(rx, grp)
        == [{"name": "DIGUI-56", "fids": [[6250, 6260]]}, grp[1]],
        "a node of the group's list gets its entries, without the list",
    )
    check(lane_relay.model_for(other, grp) == [grp[1]], "another node does not")


def test_protect():
    """--protect: the listed sources go to lane_protect GPUs only; [] clears when none is
    listed; the field is left out when the list cannot be made."""
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.a = types.SimpleNamespace(protect=True, protect_sources="", protect_cut_jy=6.7)
    r.rl = lane_relay.RateLimited()
    r.psrc = lane_relay.protect_sources.SOURCES
    r.protect, r.protect_why, r.protect_names = None, [], None
    t_tr = 1796201390.0  # 2026-12-02 08:49:50Z, Tau A's transit
    got = r.make_protect(t_tr)
    check(
        got is not None and [p["name"] for p in got] == ["Tau A"],
        "at Tau A's transit (night) the list is Tau A (%s)"
        % (got and [p["name"] for p in got]),
    )
    check(
        {w["name"] for w in r.protect_why} == {s["name"] for s in r.psrc},
        "every source's reading is kept for the status",
    )
    rx, other = _Unit("cx43/0", [6000]), _Unit("cx44/0", [6000])
    rx.protect, other.protect = True, False
    check(
        r.body_for(rx, {}, None, protect=got).get("protect") == got,
        "a lane_protect GPU gets it",
    )
    check(
        "protect" not in r.body_for(other, {}, None, protect=got),
        "another GPU does not",
    )
    check(
        "protect" not in r.body_for(rx, {}, None, protect=None),
        "None (not made) leaves the field out: the node's list ages out",
    )
    quiet = r.make_protect(t_tr + 6 * 3600.0)  # 14:50Z: the Sun down, Tau A set
    check(quiet == [], "nothing listed -> [] (clears the node's list)")
    check(
        r.body_for(rx, {}, None, protect=quiet).get("protect") == [], "and [] is sent"
    )
    saved = lane_relay.protect_sources.listing
    lane_relay.protect_sources.listing = lambda *x: (_ for _ in ()).throw(
        RuntimeError("boom")
    )
    try:
        check(r.make_protect(t_tr) is None, "an ephemeris error leaves the field out")
    finally:
        lane_relay.protect_sources.listing = saved
    r.psrc = None
    check(r.make_protect(t_tr) is None, "without --protect nothing is made")


def test_comb_worst_case_asks_the_projectors():
    """Under comb-worst-case a GPU's live channels are its config's (the whole band) on the
    comb its projector answers; none until it answers planned; the tap is asked when the
    projector serves no comb; a rewiring is followed after COMB_REFRESH_S."""
    stage = {"source": "carried", "fleet_lanes": True, "live_freq_ids": list(range(6000, 6064))}
    a = lane_relay.Gpu("cx19", 0, stage, None, None)
    b = lane_relay.Gpu("cx19", 1, stage, None, None)
    check(a.live == [] and a.combs == [], "no comb until the stages answer: receives nothing")
    served = {
        a.base + "/comb": {"planned": True, "residue": [4], "chains": {}},
        b.comb_urls[1] + "/comb": {"planned": False, "residue": [], "chains": {}},
    }

    def http_json(u, body=None, timeout=1.0):
        if u not in served:
            raise OSError("404")
        return served[u]

    relay = lane_relay.Relay.__new__(lane_relay.Relay)
    relay.discover = True
    relay.units = [a, b]
    relay.a = types.SimpleNamespace(timeout=1.0)
    relay.pool = concurrent.futures.ThreadPoolExecutor(1)
    logged = []
    relay.rl = lambda key, msg, every: logged.append((key, msg))
    real = lane_relay.http_json
    lane_relay.http_json = http_json
    try:
        relay.refresh_combs(0.0)
        check(
            a.combs == [4] and a.live == list(range(6004, 6064, 16)),
            "the projector's comb sets the live channels (%s)" % a.live,
        )
        check(b.live == [] and logged, "an unplanned GPU receives nothing and is noted")
        served[b.comb_urls[1] + "/comb"] = {"planned": True, "residue": [9], "chains": {}}
        served[a.base + "/comb"] = {"planned": True, "residue": [5], "chains": {}}
        relay.refresh_combs(11.0)
        check(b.combs == [9] and a.combs == [4], "after the retry the tap's comb; a planned GPU waits")
        relay.refresh_combs(61.0)
        check(a.combs == [5], "after the refresh a rewiring is followed")
    finally:
        lane_relay.http_json = real
    check(
        lane_relay.Gpu("cx19", 0, stage, 4, None).live == list(range(6004, 6064, 16)),
        "without the flag the table's comb, as before",
    )


T_TR = 1796201390.0  # 2026-12-02 08:49:50Z, Tau A's transit
L2C_LANE = {
    "owner": "/gnss0_gps_l2c_n2assemble/lane/11",
    "freq_id": 6285,
    "t_utc": 0.0,
    "los": [0.0, 0.0, 1.0],
    "los_rate": [0.0, 0.0, 0.0],
    "coh": 0.9,
    "power": 1.0,
    "q": [[1.0, 0.0]],
}


def _gpu(node, g, comb, plan):
    """A projecting GPU as the generated configs have it, with or without lane_plan_buf."""
    stage = {
        "source": "lanes",
        "fleet_lanes": True,
        "lane_protect": True,
        "lane_model": True,
        "live_freq_ids": list(range(6100, 6400)),
    }
    if plan:
        stage["lane_plan_buf"] = "gnss%d_lane_plan_buf" % g
    return lane_relay.Gpu(node, g, stage, comb, None)


def _relay(units, lanes=(), msrc=None, to_planned=False):
    """A relay over `units` whose first unit's get_lanes answers `lanes`; its posts are kept,
    not sent. Returns (relay, the GPUs asked get_lanes, the posts)."""
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.a = types.SimpleNamespace(
        inst_period=1e9, inst_phase="", protect_cut_jy=6.7, timeout=1.0
    )
    r.rl = lambda key, msg, every: None
    r.units = units
    r.pool = concurrent.futures.ThreadPoolExecutor(2)
    r.inst_t, r.inst, r.inst_n = lane_relay.time.monotonic(), None, 0
    r.phase, r.phase_why, r.phase_sent = None, "", {}
    r.psrc = lane_relay.protect_sources.SOURCES
    r.protect, r.protect_why, r.protect_names = None, [], None
    r.msrc, r.model, r.model_names = msrc, None, None
    r.model_stats, r.model_last, r.model_reset = {}, {}, {}
    r.table, r.bright, r.sys = {"gps_l2c": [[6181, 6390]]}, {}, {"gps_l2c": "G"}
    r.lanes_to_planned = to_planned
    gets, posts = [], []

    def get(u):
        gets.append(u.name)
        return u, {"ready": True, "n": 1, "lanes": list(lanes) if u is units[0] else []}

    def post(u, body):
        posts.append((u.name, body))
        return u, {"ready": True}

    r.get, r.post = get, post
    return r, gets, posts


def test_planned_gpus_get_no_lanes():
    """A GPU with lane_plan_buf gets "lanes": [] beside its protected sources; a GPU without
    the plan gets its lanes as before, so get_lanes is still read; --lanes-to-planned posts
    the lanes to both."""
    plan, other = _gpu("cx43", 0, 0, True), _gpu("cx44", 0, 8, False)
    r, gets, posts = _relay([plan, other], [L2C_LANE])
    try:
        status = r.cycle(post=True, t=T_TR)
    finally:
        r.pool.shutdown()
    body = dict(posts)
    check(
        sorted(gets) == ["cx43/0", "cx44/0"] and status["lanes_read"],
        "a GPU without the plan: get_lanes is read",
    )
    check(
        body["cx43/0"]["lanes"] == []
        and status["receivers"]["cx43/0"] == {"sent": 0, "ready": True, "plan": True},
        "the GPU on the plan gets no lanes (%s)" % status["receivers"]["cx43/0"],
    )
    best = {("gps_l2c", 11): (L2C_LANE, plan)}
    want = r.body_for(other, best, None, set(), keep=r.nearest(best))["lanes"]
    check(
        body["cx44/0"]["lanes"] == want
        and [L["id"] for L in want] == ["cx43/" + L2C_LANE["owner"]]
        and "plan" not in status["receivers"]["cx44/0"],
        "the GPU without the plan gets the lane, as before",
    )
    check(
        all([p["name"] for p in b["protect"]] == ["Tau A"] for b in body.values()),
        "both get the protected sources",
    )
    r, gets, posts = _relay([plan, other], [L2C_LANE], to_planned=True)
    try:
        status = r.cycle(post=True, t=T_TR)
    finally:
        r.pool.shutdown()
    body = dict(posts)
    check(
        [L["fids"] for L in body["cx43/0"]["lanes"]] == [[[6181, 6390]]]
        and "plan" not in status["receivers"]["cx43/0"],
        "--lanes-to-planned: the GPU on the plan gets the lane too",
    )


def test_all_planned_reads_no_lanes():
    """Every receiver on the plan and no gated model group: get_lanes is not read, and every
    receiver still gets the protected sources and the modelled emitters. A gated group needs
    the GPUs' measurements, so then get_lanes is read."""
    units = [_gpu("cx43", 0, 0, True), _gpu("cx43", 1, 8, True)]
    item = {"name": "SVN49", "los": [0.0, 0.0, 1.0], "los_rate": [0.0, 0.0, 0.0]}
    saved = lane_relay.model_sources.listing
    lane_relay.model_sources.listing = lambda t, src: [
        dict(item, t_utc=t, fids=[[6112, 6197]])
    ]
    r, gets, posts = _relay(units, [L2C_LANE], msrc=[{"name": "SVN49"}])
    try:
        status = r.cycle(post=True, t=T_TR)
        check(
            gets == [] and not status["lanes_read"] and status["sources"] == {},
            "get_lanes is not read",
        )
        check(
            sorted(n for n, _ in posts) == ["cx43/0", "cx43/1"]
            and all(
                b["lanes"] == []
                and [p["name"] for p in b["protect"]] == ["Tau A"]
                and [m["name"] for m in b["model"]] == ["SVN49"]
                for _, b in posts
            ),
            "each receiver gets no lanes, the protected sources and the modelled emitters",
        )
        grp = lane_relay.model_sources.Group({"gate": {}}, sats=[], name="gw")
        r.msrc.append({"name": "gw", "fids": [[6112, 6197]], "resp": {}, "grp": grp})
        status = r.cycle(post=True, t=T_TR + 1.0)
        check(
            sorted(gets) == ["cx43/0", "cx43/1"] and status["lanes_read"],
            "a gated group: get_lanes is read for its measurements",
        )
    finally:
        lane_relay.model_sources.listing = saved
        r.pool.shutdown()


def test_lists_follow_the_sky_without_lanes():
    """With every receiver on the plan, each cycle still posts every receiver the protected
    sources and the modelled emitters placed at that cycle's time, the same fields as with
    --lanes-to-planned. A satellite below the horizon at the start is listed once it rises;
    one that sets, or whose code locks, leaves the list; the protected sources follow the
    Sun and Tau A."""
    MS = lane_relay.model_sources
    sky = {  # name: (prn, azimuth, elevation at T_TR, deg/s)
        "RISER": (1, 120.0, -8.0, 0.02),  # near the cut after ~200 s, up from 400 s
        "SETTER": (2, 250.0, 10.0, -0.02),  # down at 500 s
        "LOCKER": (3, 200.0, 20.0, 0.0),  # its code locked from 600 to 900 s
        "HIGH": (4, 300.0, 40.0, 0.0),  # above el_max
    }

    def enu(sat, ts):
        _, az, el0, rate = sky[sat]
        a = math.radians(az)
        out = []
        for t in ts:
            e = math.radians(el0 + rate * (t - T_TR))
            out.append(
                [math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)]
            )
        return np.array(out)

    def run(to_planned):
        g = MS.Group({"el_max_deg": 30.0}, sats=[(n, v[0], n) for n, v in sky.items()])
        msrc = [{"name": "gw", "fids": [[6112, 6197]], "resp": {}, "grp": g}]
        units = [_gpu("cx43", 0, 0, True), _gpu("cx43", 1, 8, True)]
        r, gets, posts = _relay(units, [L2C_LANE], msrc, to_planned)
        times = [T_TR + k for k in range(0, 1200, 2)]
        times += [T_TR + 6 * 3600.0, T_TR + 11 * 3600.0]
        seen = []
        try:
            for t in times:
                g.set_locked({3} if 600 <= t - T_TR < 900 else set(), t)
                del posts[:]
                r.cycle(post=True, t=t)
                seen.append((t, dict(posts)))
        finally:
            r.pool.shutdown()
        return seen, gets

    saved = MS.enu
    MS.enu = enu
    try:
        seen, gets = run(False)
        old, old_gets = run(True)
    finally:
        MS.enu = saved
    check(
        gets == [] and len(old_gets) == 2 * len(old),
        "get_lanes never read on the plan (%d reads with --lanes-to-planned)"
        % len(old_gets),
    )
    check(
        all(sorted(b) == ["cx43/0", "cx43/1"] for _, b in seen)
        and all(x["lanes"] == [] for _, b in seen for x in b.values()),
        "every cycle posts every receiver, without lanes",
    )
    check(
        all(
            it["t_utc"] == t
            for t, b in seen
            for x in b.values()
            for it in x["model"] + x["protect"]
        ),
        "each cycle's lists are made at its own time",
    )
    check(
        all(
            {k: (b[k]["protect"], b[k]["model"]) for k in b}
            == {k: (ob[k]["protect"], ob[k]["model"]) for k in ob}
            for (_, b), (_, ob) in zip(seen, old)
        ),
        "the protect and model fields are those of --lanes-to-planned at every cycle",
    )
    names = {
        round(t - T_TR): sorted(m["name"] for m in b["cx43/0"]["model"])
        for t, b in seen
    }
    check(names[0] == ["LOCKER", "SETTER"], "at the start: %s" % names[0])
    check(
        names[450] == ["LOCKER", "RISER", "SETTER"],
        "a satellite below the horizon at the start is listed once up (%s)" % names[450],
    )
    first = min((k for k, n in names.items() if "RISER" in n), default=None)
    check(
        first is not None and 400 < first <= 420,
        "within a cycle of clearing the horizon (%s s)" % first,
    )
    check(names[550] == ["LOCKER", "RISER"], "one that set leaves (%s)" % names[550])
    check(
        names[700] == ["RISER"] and names[1000] == ["LOCKER", "RISER"],
        "a satellite leaves while its code is locked and returns after",
    )
    check(all("HIGH" not in n for n in names.values()), "above el_max: never listed")
    prot = {
        round(t - T_TR): sorted(p["name"] for p in b["cx43/0"]["protect"])
        for t, b in seen
    }
    check(
        prot[0] == ["Tau A"] and prot[6 * 3600] == [] and prot[11 * 3600] == ["Sun"],
        "the protected sources: Tau A at its transit, none 6 h later, the Sun at noon "
        "(%s, %s, %s)" % (prot[0], prot[6 * 3600], prot[11 * 3600]),
    )


def test_phase_key_once_per_table():
    """phase_due compares the table as a string made once per table read, not per receiver."""
    r = lane_relay.Relay.__new__(lane_relay.Relay)
    r.phase, r.phase_sent = {"made_frame0": 1, "fids": [6000], "phase_deg": [[0.0]]}, {}
    calls = []
    real = lane_relay.json.dumps

    def dumps(*x, **k):
        calls.append(1)
        return real(*x, **k)

    lane_relay.json.dumps = dumps
    try:
        due = [r.phase_due(types.SimpleNamespace(name="g%d" % i)) for i in range(16)]
        r.phase = dict(r.phase)
        r.phase_due(types.SimpleNamespace(name="g0"))
    finally:
        lane_relay.json.dumps = real
    check(
        all(d is not None for d in due) and len(calls) == 2,
        "16 receivers, one string; a new table, one more (%d)" % len(calls),
    )


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        print(t.__name__)
        try:
            t()
        except Exception as e:
            check(False, "%s raised %s: %s" % (t.__name__, type(e).__name__, e))
    if _fails:
        print("\n%d FAILED" % len(_fails))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
