#!/usr/bin/env python3
"""gnss_fleet.py and gen_fleet.py's fleet checks: slots and ports from the list's order, role
off, the stock hosts, each chain's instances by the covering rule, the chains yaml's `fleet`
expansion, and the --check gate against hand-written endpoint lists.

    python3 config/test_gnss_fleet.py

Hermetic: the node table and the signal descriptors are the repo's (no network).
"""
import os
import sys
import tempfile

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "gnss"))
import gnss_fleet as gf  # noqa: E402
import gen_fleet  # noqa: E402

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


#: The combs these tests' expectations are written against (the site table of 10-17 .. 12-07). The F-engine can
#: move every comb at a start (12-08), so the tests pin them, as six() pins the node list.
COMBS = {
    "cx19": [4, 14],
    "cx27": [0, 8],
    "cx42": [5, 12],
    "cx43": [6, 15],
    "cx44": [2, 10],
    "cx47": [3, 11],
    "cx51": [7, 13],
    "cx52": [1, 9],
}


def site():
    """The repo's node table with COMBS in place of the site's wiring."""
    with open(gf.NODE_FILE) as fh:
        t = yaml.safe_load(fh)
    for h, c in COMBS.items():
        t["nodes"][h] = dict(t["nodes"].get(h) or {}, gpu_offsets_mod16=list(c))
    return t


def manifest(nodes, extra=None):
    """A manifest with the repo's common block and these nodes."""
    with open(gf.MANIFEST) as fh:
        man = yaml.safe_load(fh)
    man["nodes"] = nodes
    # The tests place the W dumps per node (six(): cx51 alone); the repo's common may set them
    # for every node (12-18).
    man["common"].pop("pw-relay", None)
    # The tests pin their own switches: comb-worst-case and single-config off unless a test turns
    # them on (the repo's common has them on since 12-18).
    man["common"]["comb-worst-case"] = False
    man["common"]["single-config"] = False
    man.update(extra or {})
    return man


SIX = ["cx19", "cx27", "cx42", "cx43", "cx44", "cx51"]


def six():
    """The 10-25 six-node fleet, fixed here so the tests do not follow the repo's list; cx51
    takes the W dumps, so gps_l2pw (built only on such a node) has instances."""
    return gf.Fleet(
        manifest({h: ({"pw-relay": "10.222.0.56"} if h == "cx51" else {}) for h in SIX}),
        site(),
    )


def eight():
    """six() with cx47 and cx52: every comb's node, which L2C's twelve contiguous channels
    (6280-6291, #268) need for its derived spacing."""
    return gf.Fleet(
        manifest(
            {
                h: ({"pw-relay": "10.222.0.56"} if h == "cx51" else {})
                for h in SIX + ["cx47", "cx52"]
            }
        ),
        site(),
    )


def refused(man, needle):
    try:
        gf.Fleet(man, site())
    except gf.FleetError as e:
        return needle in str(e)
    return False


def test_slots_ports_and_roles():
    fl = gf.Fleet(manifest({"cx19": {}, "cx42": {"role": "off"}, "cx43": {}}), site())
    check(fl.hosts == ["cx19", "cx43"], "role off leaves the fleet (%s)" % fl.hosts)
    check(
        [fl.search_port_base(h) for h in ("cx19", "cx42", "cx43")]
        == [11040, 11042, 11044],
        "ports follow the slot, and an off node keeps its slot",
    )
    check(
        fl.stock == ["cx27", "cx42", "cx44", "cx47", "cx51", "cx52"],
        "stock = the site's hosts not in the fleet, role off included (%s)" % fl.stock,
    )
    check(
        fl.gen_flags("cx42") == {} and "role" not in fl.gen_flags("cx19"),
        "role is not a generator flag",
    )
    # The repo's manifest as it stands: under its single-config (12-18) every node sends to the
    # base port; the slots, which the ports followed before, are kept either way.
    live = gf.Fleet(None, None)
    want = (
        [11040] * 6
        if live.single_config()
        else [11040, 11042, 11044, 11046, 11048, 11050]
    )
    check(
        live.hosts[:6] == SIX
        and [live.slots[h] for h in SIX] == list(range(6))
        and [live.search_port_base(h) for h in SIX] == want,
        "the repo's first six nodes keep their slots and ports (%s)"
        % [live.search_port_base(h) for h in live.hosts],
    )


def test_refusals():
    check(
        refused(manifest({"cx19": {"search-port-base": 11040}}), "derived"),
        "a hand-written search-port-base is refused",
    )
    m = manifest({"cx19": {}})
    m["common"] = dict(m["common"], **{"search-port-base": 11040})
    check(refused(m, "common sets search-port-base"), "...in common too")
    check(
        refused(manifest({"cx99": {}}), "not in the site's node table"),
        "a host without combs in the node table is refused",
    )
    check(
        refused(manifest({"cx19": {"role": "spare"}}), "role"),
        "an unknown role is refused",
    )
    check(
        refused(manifest({"cx19": {"role": "off"}}), "every node is role off"),
        "a fleet with no GNSS node is refused",
    )


def test_instances():
    fl = six()
    l2c = fl.instances("gps_l2c")
    check(
        l2c
        == [("cx19", 1), ("cx27", 0), ("cx27", 1), ("cx42", 1), ("cx43", 1), ("cx44", 0),
            ("cx44", 1), ("cx51", 1)],
        "L2C (12 channels, +-1.02 MHz) lives on the GPUs that hold its channels (%s)" % l2c,
    )
    l5 = fl.instances("gps_l5")
    check(
        len(l5) == 12 and l5[:2] == [("cx19", 0), ("cx19", 1)],
        "L5 on every GPU, slot-major",
    )
    fl2 = gf.Fleet(manifest({"cx44": {}, "cx47": {}, "cx52": {}}), site())
    check(
        fl2.instances("gps_l2c")
        == [("cx44", 0), ("cx44", 1), ("cx47", 0), ("cx47", 1), ("cx52", 0), ("cx52", 1)],
        "a joining host's chains follow its combs (each holds two of 6280-6291: %s)"
        % fl2.instances("gps_l2c"),
    )
    # The upper L-band chains on the 150-1600 MHz band: B1I's 22 channels reach every comb,
    # L1 C/A's 11 miss the combs 8-12 (cx27, cx52, cx44, cx47 and cx42 GPU 1).
    eight = gf.Fleet(manifest({h: {} for h in SIX + ["cx47", "cx52"]}), site())
    check(
        len(eight.instances("bds_b1i")) == 16,
        "B1I on all sixteen GPUs (%s)" % eight.instances("bds_b1i"),
    )
    l1 = eight.instances("gps_l1ca")
    check(
        len(l1) == 11
        and not {("cx27", 1), ("cx52", 1), ("cx44", 1), ("cx47", 1), ("cx42", 1)}
        & set(l1),
        "L1 C/A on eleven GPUs, none on the combs 8-12 (%s)" % l1,
    )
    try:
        fl.instances("gal_e1b")
        check(False, "a chain no node builds is refused")
    except gf.FleetError as e:
        check("no node builds it" in str(e), "a chain no node builds is refused")


def chains_cfg():
    return {
        "common": {"rest-url": "fleet", "interval": 2},
        "chains": {
            "gps_l5": {
                "signal": "gps_l5",
                "trackers": "fleet",
                "combiner": "fleet",
                "rf-stats-endpoints": "fleet",
            },
            "gps_l2c": {
                "signal": "gps_l2c",
                "trackers": "fleet",
                "combiner": "fleet",
                "spectrum-endpoints": None,
                "dll-combiners": "http://x:1/y",
            },
        },
    }


def test_expand():
    cfg = chains_cfg()
    out = gf.expand_chains(cfg, six())
    c = out["chains"]
    check(cfg["common"]["rest-url"] == "fleet", "the input is not modified")
    check(out["common"]["rest-url"] == "http://cx19:12048", "rest-url: the first host")
    check(
        c["gps_l5"]["trackers"].split(",")[:2]
        == [
            "http://cx19:12048/gnss0_gps_l5_inject",
            "http://cx19:12048/gnss1_gps_l5_inject",
        ]
        and len(c["gps_l5"]["trackers"].split(",")) == 12,
        "the primary's trackers carry its chain key like every chain's",
    )
    check(
        c["gps_l5"]["rf-stats-endpoints"].split(",")[0]
        == "http://cx19:12048/gnss0_srch_tap",
        "rf-stats-endpoints are the search taps",
    )
    check(
        c["gps_l2c"]["combiner"] == "gnss1_gps_l2c_n2combine",
        "combiner: bare, the chain's GPU on rest-url's host (%s)"
        % c["gps_l2c"]["combiner"],
    )
    check(
        c["gps_l2c"]["spectrum-endpoints"] is None
        and c["gps_l2c"]["dll-combiners"] == "http://x:1/y",
        "null and hand values are left alone",
    )
    s = site()  # cx44 on two combs L2C's 6280-6291 miss, so the rest-url host lacks the chain
    s["nodes"]["cx44"]["gpu_offsets_mod16"] = [4, 5]
    fl = gf.Fleet(manifest({"cx44": {}, "cx51": {}}), s)
    c = gf.expand_chains(chains_cfg(), fl)["chains"]
    check(
        c["gps_l2c"]["combiner"] == "http://cx51:12048/gnss1_gps_l2c_n2combine",
        "combiner: a URL when rest-url's host lacks the chain (%s)"
        % c["gps_l2c"]["combiner"],
    )
    plain = {"chains": {"a": {"trackers": "http://h:1/t"}}}
    check(
        gf.expand_chains(plain, lambda: check(False, "fleet built for nothing"))
        == plain,
        "a yaml without `fleet` needs no fleet list",
    )


def test_load_chains_uses_the_fleet_beside_it():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "gnss_fleet_chord.yaml"), "w") as fh:
            yaml.safe_dump(manifest({"cx44": {}}), fh)
        s = site()  # cx44 on two combs L2C's 6280-6291 miss
        s["nodes"]["cx44"]["gpu_offsets_mod16"] = [4, 5]
        with open(os.path.join(d, "chord_gnss_node.yaml"), "w") as fh:
            yaml.safe_dump(s, fh)
        path = os.path.join(d, "chains.yaml")
        cfg = chains_cfg()
        with open(path, "w") as fh:
            yaml.safe_dump(cfg, fh)
        try:
            gf.load_chains(path)
            check(False, "a chain no fleet GPU holds is refused")
        except gf.FleetError as e:
            check(
                "gps_l2c: no GPU of the fleet (cx44)" in str(e),
                "a chain no fleet GPU holds is refused, naming it",
            )
        del cfg["chains"]["gps_l2c"]
        with open(path, "w") as fh:
            yaml.safe_dump(cfg, fh)
        out = gf.load_chains(path)
    check(
        out["chains"]["gps_l5"]["trackers"].startswith("http://cx44:12048/"),
        "load_chains reads the fleet list beside the chains file",
    )


def test_repo_chains_follow_the_fleet():
    fl = eight()
    probs = gen_fleet.check_chains(fl)
    check(probs == [], "the repo's chains yaml follows the fleet (%s)" % probs)
    # The repo's manifest as it stands, its switches whatever they are (comb-worst-case on, 12-18).
    with open(gf.MANIFEST) as fh:
        probs = gen_fleet.check_chains(gf.Fleet(yaml.safe_load(fh)))
    check(probs == [], "the repo's chains yaml follows the repo's own manifest (%s)" % probs)
    with tempfile.TemporaryDirectory() as d:
        cfg = chains_cfg()
        cfg["chains"]["gps_l5"][
            "trackers"
        ] = "http://cx19:12048/gnss{0..1}_gps_l5_inject"
        cfg["chains"]["gps_l5"]["dll-combiners"] = "fleet"
        cfg["chains"]["gps_l2c"][
            "dll-combiners"
        ] = "http://cx40:12048/gnss0_gps_l2c_n2combine"
        path = os.path.join(d, "chains.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(cfg, fh)
        probs = gen_fleet.check_chains(fl, path)
    check(
        any("trackers is written by hand" in p for p in probs),
        "--check refuses a hand-written endpoint list",
    )
    check(
        any("cx40, which is not in the fleet list" in p for p in probs),
        "--check names a host outside the fleet",
    )
    with tempfile.TemporaryDirectory() as d:
        cfg = chains_cfg()
        cfg["common"]["node-hosts"] = "http://node-a:12048/gnss0_records"
        path = os.path.join(d, "chains.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(cfg, fh)
        probs = gen_fleet.check_chains(fl, path)
    check(
        any("node-hosts is written by hand" in p for p in probs),
        "--check refuses hand-written node hosts (%s)" % probs,
    )


def test_host_bases():
    """The manifest's host flags, as the generator resolves them (true in common or on the node,
    never unset by the other), give each node's hosted stages and its halves' host bases; no
    flag, no host, and the chains yaml's node-hosts expands to null."""
    cfg = dict(chains_cfg(), common={"rest-url": "fleet", "node-hosts": "fleet"})
    a, b, c = SIX[0], SIX[4], SIX[5]  # nodes of the site table

    def unhosted(m):
        """m with the repo's common block's host flags left out."""
        m["common"] = {k: v for k, v in m["common"].items() if k not in gf.HOST_FLAGS}
        return m

    plain = gf.Fleet(unhosted(manifest({a: {}, b: {}})), site())
    check(
        plain.hosted(a) == [] and plain.host_bases() == [], "no host flag: no host",
    )
    check(
        gf.expand_chains(cfg, plain)["common"]["node-hosts"] is None,
        "no host: node-hosts null, so the broker gets no --node-hosts",
    )
    m = unhosted(
        manifest(
            {
                a: {"inject-host": True, "combine-host": True},
                b: {"record-host": False},
                c: {},
            }
        )
    )
    m["common"] = dict(m["common"], **{"record-host": True})
    fl = gf.Fleet(m, site())
    check(
        fl.hosted(a) == ["inject", "n2assemble", "n2combine"]
        and fl.hosted(b) == ["n2assemble"]
        and fl.hosted(c) == ["n2assemble"],
        "common and node flags together; a node's false does not unset common's true",
    )
    want = {
        "http://%s:12048/gnss%d_%s" % (a, g, h)
        for g in (0, 1)
        for h in ("inject", "records", "combine")
    } | {"http://%s:12048/gnss%d_records" % (n, g) for n in (b, c) for g in (0, 1)}
    got = fl.host_bases()
    check(
        set(got) == want and len(got) == len(want),
        "every node's halves, each hosted stage (%s)" % got,
    )
    check(
        gf.expand_chains(cfg, fl)["common"]["node-hosts"].split(",") == got,
        "node-hosts: fleet expands to them",
    )
    sys.path.insert(0, os.path.join(ROOT, "python", "scripts", "gnss"))
    from gnss_broker import node_api

    check(
        {stage: name for stage, name in gf.HOST_FLAGS.values()} == node_api.HOSTS,
        "the host names are the broker's (node_api.HOSTS)",
    )


def test_config_host_bases():
    """A generated config's hosts that serve their rows by chain: the record and combine hosts
    by their names, an inject host by its rows' half."""
    asm = {"kotekan_stage": "GnssGpuRecordAssemble"}
    cfg = {
        "gnss0_records": dict(asm, chains={"gnss0_gps_l5": {}}),
        "gnss1_gps_l5_n2assemble": asm,
        "gnss1_combine": {"kotekan_stage": "GnssCoherentCombiner", "chains": {}},
        "gnss0_gps_l5_n2combine": {"kotekan_stage": "GnssCoherentCombiner"},
        "gnss0_n2dual": {
            "commands": [
                {"name": "cudaGnssInject", "chains": {"gnss0_gps_l5": {}}},
                {"name": "cudaCorrelatorDual"},
            ]
        },
        "gnss1_n2dual": {"commands": [{"name": "cudaGnssInject"}]},
        "gnss0_telem": {"kotekan_stage": "GnssTelemPack", "chains": {}},
    }
    got = gf.config_host_bases(cfg, "http://node-a:12048")
    check(
        got
        == [
            "http://node-a:12048/gnss0_inject",
            "http://node-a:12048/gnss0_records",
            "http://node-a:12048/gnss1_combine",
        ],
        "the hosted inject, records and combine, no other (%s)" % got,
    )


def test_built_instances_matches_derived():
    want = {"gps_l5": {0, 1}, "gps_l2c": {1}, "gal_e5a": {0}}
    asm = {"kotekan_stage": "GnssGpuRecordAssemble"}

    def config(names):
        return "# header\n" + yaml.safe_dump(
            dict({n + "_n2assemble": asm for n in names}, gnss1_gal_e5a_n2combine={})
        )

    keys = ["gnss0_gps_l5", "gnss1_gps_l5", "gnss1_gps_l2c", "gnss0_gal_e5a"]
    got = gen_fleet.built_instances(config(keys))
    check(
        got == want,
        "one record assembler per chain instance is read from a config (%s)" % got,
    )
    got = gen_fleet.built_instances(
        config(["gnss0", "gnss1", "gnss1_l2c", "gnss0_e5a"])
    )
    check(got == want, "and from a config with the band tags (%s)" % got)
    hosted = {
        "gnss%d_records"
        % g: dict(asm, chains={k: {} for k in keys if k.startswith("gnss%d" % g)})
        for g in (0, 1)
    }
    got = gen_fleet.built_instances("# header\n" + yaml.safe_dump(hosted))
    check(got == want, "and from the rows of record hosts (%s)" % got)
    s = site()  # cx44 on two combs L2C's 6280-6291 miss (#268 widened L2C onto its 2 and 10)
    s["nodes"]["cx44"]["gpu_offsets_mod16"] = [4, 5]
    fl = gf.Fleet(manifest({h: {} for h in SIX}), s)
    d = gen_fleet.derived_instances(fl, "cx44")
    check(
        "gps_l2c" not in d and d["gps_l5"] == {0, 1},
        "cx44 is derived without L2C, with L5 on both GPUs",
    )


def test_chains_are_the_table():
    """The chains the nodes build are the chains table's rows, the primary first, and the
    manifest's common may not carry the old extra-signal list beside them."""
    fl = six()
    sig = fl.tracker_signals()
    check(
        list(sig) == [r.key for r in fl.chains]
        and sig["gps_l5"] == ("GPS_L5_Q_NH", "_gps_l5")
        and sig["glo_l2of"] == ("GLO_L2OF_MC", "_glo_l2of"),
        "tracker_signals: every row, primary first, descriptor and tag (%s)"
        % list(sig),
    )
    m = manifest({"cx19": {}})
    m["common"] = dict(m["common"], **{"extra-signal": ["GAL_E5A_Q_CS:2"]})
    check(refused(m, "common sets extra-signal"), "an extra-signal list is refused")
    m = manifest({"cx19": {}})
    del m["chains"]
    check(refused(m, "no chains"), "a manifest without chains is refused")
    m = manifest({"cx19": {}})
    m["chains"] = m["chains"][1:]
    check(
        refused(m, "the first chains row is gal_e5a, but the node table's primary"),
        "a first row that is not the node table's primary is refused",
    )


def test_broker_dll_spacing_is_the_tables():
    """load_chains gives every chain its row's dll-spacing, and refuses a dll-spacing written
    in the chains yaml (a second copy that can drift from the node taps) or a chain without a
    row; gen_fleet --check names a row the broker runs no chain for."""
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "gnss_fleet_chord.yaml"), "w") as fh:
            # The four hosts whose combs hold L2C's 6284-6287 and none of its other channels
            # (#268's 6280-6291 leaves the 10-25 six with a gap, refused).
            yaml.safe_dump(manifest({h: {} for h in ("cx19", "cx42", "cx43", "cx51")}), fh)
        with open(os.path.join(d, "chord_gnss_node.yaml"), "w") as fh:
            yaml.safe_dump(site(), fh)
        path = os.path.join(d, "chains.yaml")

        def load(cfg):
            with open(path, "w") as fh:
                yaml.safe_dump(cfg, fh)
            try:
                return gf.load_chains(path)
            except gf.FleetError as e:
                return str(e)

        out = load(chains_cfg())
        check(
            out["chains"]["gps_l2c"]["dll-spacing"] == 0.5
            and out["chains"]["gps_l5"]["dll-spacing"] == 0.5,
            "each chain's dll-spacing is its row's, L2C's derived from the four nodes' four "
            "channels (%s)" % out["chains"]["gps_l2c"]["dll-spacing"],
        )
        cfg = chains_cfg()
        cfg["chains"]["gps_l2c"]["dll-spacing"] = 0.33
        got = load(cfg)
        check(
            "chains.gps_l2c sets dll-spacing" in str(got),
            "a dll-spacing in the chains yaml is refused (%s)" % got,
        )
        cfg = chains_cfg()
        cfg["common"]["dll-spacing"] = 0.5
        got = load(cfg)
        check("common sets dll-spacing" in str(got), "...in common too (%s)" % got)
        cfg = chains_cfg()
        cfg["chains"]["gps_l9"] = {"signal": "gps_l9"}
        got = load(cfg)
        check(
            "chains.gps_l9: gps_l9 has no row" in str(got),
            "a chain without a row is refused (%s)" % got,
        )
        cfg = chains_cfg()
        cfg["common"]["signal"] = "gps_l2c"
        cfg["chains"]["l2c_b"] = {}
        got = load(cfg)
        check(
            not isinstance(got, str) and got["chains"]["l2c_b"]["dll-spacing"] == 0.5,
            "a chain without its own signal takes common's row (%s)"
            % (got if isinstance(got, str) else got["chains"]["l2c_b"]),
        )
    probs = gen_fleet.check_chains(eight())
    check(probs == [], "the repo's chains yaml runs every row (%s)" % probs)
    with tempfile.TemporaryDirectory() as d:
        with open(gen_fleet.CHAINS) as fh:
            raw = yaml.safe_load(fh)
        del raw["chains"]["glo_l2of"]
        raw["chains"]["gps_l2c"]["dll-spacing"] = 0.4
        raw["chains"]["gal_e5a"]["node-hosts"] = "fleet"
        path = os.path.join(d, "chains.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(raw, fh)
        probs = gen_fleet.check_chains(six(), path)
    check(
        any("chains.gps_l2c sets dll-spacing" in p for p in probs)
        and any("row glo_l2of" in p for p in probs)
        and any("chains.gal_e5a: node-hosts is the fleet's" in p for p in probs),
        "--check names a hand dll-spacing, a row without a broker chain and a chain's "
        "own node-hosts (%s)" % probs,
    )


def off(*hosts):
    """The repo's manifest with these hosts set role "off" (quoted: a bare off is YAML false)."""
    man = manifest({})
    with open(gf.MANIFEST) as fh:
        man["nodes"] = yaml.safe_load(fh)["nodes"]
    for h in hosts:
        man["nodes"][h] = {"role": "off"}
    return man


def test_l2c_spacing_follows_the_fleet():
    """L2C's row says dll-spacing-chips `fleet`: the spacing comes from the count of contiguous
    L2C channels the fleet's nodes hold, 0.17 for the committed eight nodes' twelve (+-1.02 MHz,
    #268) and 0.5 with cx27, cx44, cx47 and cx52 off (four), the same in the broker's chains
    (load_chains) and the table the taps take (Fleet.table). A gap, an FDMA row or an
    unresolved row is refused."""
    import gnss_chain_table as ct

    raw = {r.key: r for r in ct.load()}
    check(raw["gps_l2c"].dll_spacing_chips == ct.FLEET, "L2C's row says fleet")
    check(
        [gf.dirichlet_spacing(n, 511.5e3, 195312.5) for n in (2, 3, 4, 5, 6, 7)]
        == [1.0, 0.67, 0.5, 0.4, 0.33, 0.29],
        "the Dirichlet spacing reproduces 0.4 on five channels and 0.33 on six",
    )
    live = gf.Fleet(None, None)
    l2c = {r.key: r for r in live.chains}["gps_l2c"]
    check(
        live.chain_channels(l2c) == list(range(6280, 6292))
        and live.dll_spacing(l2c) == 0.17,
        "the committed eight nodes hold 6280-6291: 0.17 (%s, %s)"
        % (live.chain_channels(l2c), live.dll_spacing(l2c)),
    )
    table = {r.key: r.dll_spacing_chips for r in live.table()}
    l2c_keys = ("gps_l2c", "qzss_l2c")
    check(
        all(table[k] == 0.17 for k in l2c_keys)
        and all(table[k] == raw[k].dll_spacing_chips for k in raw if k not in l2c_keys),
        "Fleet.table resolves GPS and QZSS L2C and leaves every written row as it is",
    )
    fl = gf.Fleet(off("cx27", "cx44", "cx47", "cx52"), site())
    check(
        fl.chain_channels(l2c) == [6284, 6285, 6286, 6287]
        and fl.dll_spacing(l2c) == 0.5,
        "cx27, cx44, cx47 and cx52 off (both ends) leave four channels: 0.5 (%s, %s)"
        % (fl.chain_channels(l2c), fl.dll_spacing(l2c)),
    )
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "gnss_fleet_chord.yaml"), "w") as fh:
            yaml.safe_dump(off("cx27", "cx44", "cx47", "cx52"), fh)
        with open(os.path.join(d, "chord_gnss_node.yaml"), "w") as fh:
            yaml.safe_dump(site(), fh)
        path = os.path.join(d, "chains.yaml")
        with open(path, "w") as fh:
            yaml.safe_dump(chains_cfg(), fh)
        out = gf.load_chains(path)
    check(
        out["chains"]["gps_l2c"]["dll-spacing"] == 0.5,
        "the broker's chains take the same 0.5 from the manifest beside them",
    )
    try:
        gf.Fleet(off("cx19"), site()).dll_spacing(l2c)
        got = None
    except gf.FleetError as e:
        got = str(e)
    check(
        got is not None and "6284 6285 6287 6288" in got and "are not contiguous" in got,
        "cx19 off leaves a gap at 6286, refused (%s)" % got,
    )
    l2of = {r.key: r for r in live.chains}["glo_l2of"]._replace(
        dll_spacing_chips="fleet"
    )
    try:
        live.dll_spacing(l2of)
        got = None
    except gf.FleetError as e:
        got = str(e)
    check(
        got is not None and "an FDMA chain" in got,
        "an FDMA row cannot say fleet (%s)" % got,
    )
    check(ct.validate(ct.load()) == [], "the table with a fleet row validates")
    try:
        gf.table_keys(chains_cfg(), live.chains)
        got = None
    except gf.FleetError as e:
        got = str(e)
    check(
        got is not None and "no fleet list was given" in got,
        "table_keys refuses a fleet row without a fleet to derive it from (%s)" % got,
    )
    out = gf.table_keys(chains_cfg(), live.chains, fleet=fl)
    check(
        out["chains"]["gps_l2c"]["dll-spacing"] == 0.5,
        "...and derives it from the one it is given",
    )


def test_check_spacing():
    """gen_fleet --check reads every injector's spacing, plain or hosted, and names one the
    broker's law would not take: here the eight-node 0.17 against the four-host fleet's 0.5."""
    text = (
        "# header\n"
        "gnss0_n2dual:\n  commands:\n  - name: cudaGnssInject\n    chains:\n"
        "      gnss0_gps_l2c: {signal: GPS_L2C_CM, dll_spacing: 0.17}\n"
        "      gnss0_gps_l5: {signal: GPS_L5_Q_NH, dll_spacing: 0.5}\n"
        "gnss1_n2dual:\n  commands:\n"
        "  - {name: cudaGnssInject, signal: GAL_E1C_CS, dll_spacing: 0.2}\n"
    )
    check(
        gen_fleet.tap_spacings(text)
        == {"gps_l2c": {0.17}, "gps_l5": {0.5}, "gal_e1c": {0.2}},
        "hosted rows and a plain command are both read",
    )
    check(
        gen_fleet.check_spacing(gf.Fleet(None, None), {"cx19": text}) == [],
        "the eight nodes' taps match their own fleet",
    )
    got = gen_fleet.check_spacing(
        gf.Fleet(off("cx27", "cx44", "cx47", "cx52"), site()), {"cx19": text}
    )
    check(
        got == ["cx19: gps_l2c dll spacing 0.17, the chains table says 0.5"],
        "taps built for another node set are named (%s)" % got,
    )
    got = gen_fleet.check_spacing(gf.Fleet(None, None), {"cx19": "a: 1\n"})
    check(
        got == ["cx19: its config has no cudaGnssInject to read a spacing from"],
        "a config without injectors is named, not passed (%s)" % got,
    )


def test_stage_chain():
    """stage_chain reads the chain from a stage name of either generation: the broker key, or
    the band tag that came before it (no tag = the primary, l5 = SBAS L5), and no chain from a
    host's name."""
    cases = [
        ("gnss0_gal_e5a_n2assemble", "n2assemble", "gal_e5a"),
        ("gnss0_e5a_n2assemble", "n2assemble", "gal_e5a"),
        ("gnss0_gps_l5_n2assemble", "n2assemble", "gps_l5"),
        ("gnss0_n2assemble", "n2assemble", "gps_l5"),
        ("gnss1_sbas_l5_n2assemble", "n2assemble", "sbas_l5"),
        ("gnss1_l5_n2assemble", "n2assemble", "sbas_l5"),
        ("gnss1_qzss_l5_n2assemble", "n2assemble", "qzss_l5"),
        ("gnss1_qzss_l2c_n2assemble", "n2assemble", "qzss_l2c"),
        ("gnss1_l2c_n2assemble", "n2assemble", "gps_l2c"),
        ("gnss1_gw_1202_n2combine", "n2combine", "gw_1202"),
        ("gnss1_1202_n2combine", "n2combine", "gw_1202"),
        ("/gnss1_glo_l2of_n2assemble", "n2assemble", "glo_l2of"),
        ("cx19//gnss0_n2assemble", "n2assemble", "gps_l5"),
        ("cx19_gnss0_b2b_n2assemble", "n2assemble", "bds_b2b"),
        ("cx19_gnss0_bds_b2b_n2assemble", "n2assemble", "bds_b2b"),
        ("gnss0_gal_e5a_n2assemble_tiles", "n2assemble", None),
        ("gnss0_gal_e5a_n2combine", "n2assemble", None),
        ("gnss0_gps_l9_n2assemble", "n2assemble", None),
        ("gnss0_x_n2assemble", "n2assemble", None),
        ("node-a/gnss1_gal_e5b_n2combine", "n2combine", "gal_e5b"),
        ("gnss0_n2combine", "n2combine", "gps_l5"),
        ("gnss1_n2ctl", "n2ctl", "gps_l5"),
        ("/gnss0_telem_pack", "telem_pack", "gps_l5"),
        ("gnss0_gps_l5_inject", "inject", "gps_l5"),
        ("gnss0_e5a_inject", "inject", "gal_e5a"),
        # A host's name is no chain's, though the untagged primary once had it.
        ("gnss0_inject", "inject", None),
        ("/gnss1_inject", "inject", None),
        ("gnss0_records", "records", None),
        ("gnss0_combine", "combine", None),
        ("gnss1_telem", "telem", None),
        ("gnss0_telem_send", "telem_send", None),
        ("node-a//gnss1_cube_send", "cube_send", None),
        ("gnss0_gps_l5_telem_send", "telem_send", "gps_l5"),
    ]
    for name, stage, want in cases:
        got = gf.stage_chain(name, stage)
        check(got == want, "stage_chain(%r, %r) = %r (%r)" % (name, stage, want, got))
    check(
        gf.signal_tag("GAL_E5A_Q_CS") == "_gal_e5a"
        and gf.signal_tag("SBAS_L5_I_MC") == "_sbas_l5"
        and gf.signal_tag("QZSS_L5_Q_NH") == "_qzss_l5"
        and gf.signal_tag("QZSS_L2C_CM") == "_qzss_l2c"
        and gf.signal_tag("GPS_L5_Q") == "_gps_l5",
        "signal_tag is _ and the broker chain key",
    )


def test_check_instances_names_a_mismatch():
    m = manifest({"cx44": {}}, {"common": {}})
    m["chains"] = m["chains"][:1]
    fl = gf.Fleet(m, site())
    asm = {"kotekan_stage": "GnssGpuRecordAssemble"}
    text = "# h\n" + yaml.safe_dump({"gnss0_n2assemble": asm, "gnss1_n2assemble": asm})
    check(
        gen_fleet.check_instances(fl, {"cx44": text}) == [], "a matching node is quiet"
    )
    text = "# h\n" + yaml.safe_dump({"gnss0_n2assemble": asm})
    probs = gen_fleet.check_instances(fl, {"cx44": text})
    check(
        len(probs) == 1 and probs[0].startswith("cx44: the generator builds"),
        "a GPU the generator did not build is named (%s)" % probs,
    )


def test_assembler_rows():
    """assembler_rows reads a record assembler as a stage of its own or as a row of a host, by
    the stage it stands for, its block the host's keys overlaid with its own and its worker's
    cores, so both forms read alike; a host's `stage_chain` reads no chain."""
    one = {
        "gnss0_gal_e5a_n2assemble": {
            "kotekan_stage": "GnssGpuRecordAssemble",
            "cpu_affinity": [33],
            "prns": [1],
            "elem_proj_sys": "E",
        },
        "gnss0_gps_l5_n2assemble": {
            "kotekan_stage": "GnssGpuRecordAssemble",
            "cpu_affinity": [32],
            "prns": [2],
            "elem_proj_sys": "E",
        },
        "gnss0_gps_l5_n2combine": {"kotekan_stage": "GnssCoherentCombiner"},
        "gnss0_gps_l5_n2rec_buf": {"kotekan_buffer": "standard"},
    }
    hosted = {
        "gnss0_records": {
            "kotekan_stage": "GnssGpuRecordAssemble",
            "cpu_affinity": [32, 33],
            "elem_proj_sys": "E",
            "chains": {"gnss0_gps_l5": {"prns": [2]}, "gnss0_gal_e5a": {"prns": [1]}},
            "workers": [
                {"rows": ["gnss0_gps_l5"], "cpu_affinity": [32]},
                {"rows": ["gnss0_gal_e5a"], "cpu_affinity": [33]},
            ],
        },
        "gnss0_gps_l5_n2combine": {"kotekan_stage": "GnssCoherentCombiner"},
    }
    want = [(k, v) for k, v in sorted(one.items()) if k.endswith("_n2assemble")]
    check(gf.assembler_rows(one) == want, "assembler_rows: the stages of their own")
    check(gf.assembler_rows(hosted) == want, "assembler_rows: the host's rows alike")
    del hosted["gnss0_records"]["workers"]
    check(
        [b["cpu_affinity"] for _, b in gf.assembler_rows(hosted)] == [[32, 33]] * 2,
        "assembler_rows: rows without workers on the host's cores",
    )
    check(
        gf.stage_chain("gnss0_records", "n2assemble") is None,
        "stage_chain reads no chain from a record host's name",
    )


def test_combiner_rows():
    """combiner_rows reads a combiner as a stage of its own or as a row of a host, by the stage
    it stands for, as assembler_rows reads the assemblers, and neither reads the other's."""
    one = {
        "gnss0_gal_e5a_n2combine": {
            "kotekan_stage": "GnssCoherentCombiner",
            "cpu_affinity": [41],
            "in_bufs": ["gnss0_gal_e5a_n2rec_buf"],
            "n_prn": 32,
            "record_export": 128,
        },
        "gnss0_gps_l5_n2combine": {
            "kotekan_stage": "GnssCoherentCombiner",
            "cpu_affinity": [35],
            "in_bufs": ["gnss0_gps_l5_n2rec_buf"],
            "n_prn": 32,
            "record_export": 128,
        },
        "gnss0_gps_l5_n2assemble": {"kotekan_stage": "GnssGpuRecordAssemble"},
    }
    hosted = {
        "gnss0_combine": {
            "kotekan_stage": "GnssCoherentCombiner",
            "cpu_affinity": [35, 41],
            "record_export": 128,
            "chains": {
                "gnss0_gps_l5": {"in_bufs": ["gnss0_gps_l5_n2rec_buf"], "n_prn": 32},
                "gnss0_gal_e5a": {"in_bufs": ["gnss0_gal_e5a_n2rec_buf"], "n_prn": 32},
            },
            "workers": [
                {"rows": ["gnss0_gps_l5"], "cpu_affinity": [35]},
                {"rows": ["gnss0_gal_e5a"], "cpu_affinity": [41]},
            ],
        },
        "gnss0_gps_l5_n2assemble": {"kotekan_stage": "GnssGpuRecordAssemble"},
    }
    want = [(k, v) for k, v in sorted(one.items()) if k.endswith("_n2combine")]
    check(gf.combiner_rows(one) == want, "combiner_rows: the stages of their own")
    check(gf.combiner_rows(hosted) == want, "combiner_rows: the host's rows alike")
    check(
        gf.assembler_rows(hosted)
        == [("gnss0_gps_l5_n2assemble", hosted["gnss0_gps_l5_n2assemble"])],
        "assembler_rows reads no combiner row",
    )
    check(
        gf.stage_chain("gnss0_combine", "n2combine") is None,
        "stage_chain reads no chain from a combine host's name",
    )


def test_live_comb_reads_the_frames():
    """live_comb takes each GPU's comb from its n2_buffer frame's freq_id; a node that does
    not answer, or a frame outside the science band, gives no verdict."""
    import io
    import json
    import urllib.request

    sb = site()["science_band"]
    frames = {"n2_buffer_0": 7668, "n2_buffer_1": 7678}
    asked = []

    def fake(url, timeout=None):
        asked.append(url)
        name = url.rsplit("name=", 1)[1]
        if name not in frames:
            raise OSError("refused")
        return io.BytesIO(json.dumps({"metadata": {"freq_id": frames[name]}}).encode())

    real = urllib.request.urlopen
    urllib.request.urlopen = fake
    try:
        check(
            gf.live_comb("cx19", 12048, sb) == [4, 14],
            "both GPUs' combs from the frames",
        )
        check(
            asked[0] == "http://cx19:12048/buffer_frame?name=n2_buffer_0",
            "asked on the node's REST port (%s)" % asked[0],
        )
        frames["n2_buffer_1"] = 0
        check(
            gf.live_comb("cx19", 12048, sb) is None, "a freq_id outside the band: none"
        )
        del frames["n2_buffer_1"]
        check(
            gf.live_comb("cx19", 12048, sb) is None, "a GPU that does not answer: none"
        )
    finally:
        urllib.request.urlopen = real


def test_write_combs_edits_one_line():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "n.yaml")
        with open(gf.NODE_FILE) as fh:
            orig = fh.read()
        with open(p, "w") as fh:
            fh.write(orig)
        gf.write_combs(p, {"cx19": [4, 12], "cx99": [0, 1]})
        with open(p) as fh:
            new = fh.read()
        got = yaml.safe_load(new)["nodes"]
        changed = [
            (a, b) for a, b in zip(orig.splitlines(), new.splitlines()) if a != b
        ]
    check(
        got["cx19"]["gpu_offsets_mod16"] == [4, 12]
        and got["cx99"]["gpu_offsets_mod16"] == [0, 1]
        and got["cx27"]["gpu_offsets_mod16"]
        == yaml.safe_load(orig)["nodes"]["cx27"]["gpu_offsets_mod16"]
        and "bringup_order" in got,
        "the host's comb is set, a new host added, the rest kept",
    )
    check(
        len(new.splitlines()) == len(orig.splitlines()) + 1
        and len(changed) >= 1
        and all("cx19" in a for a, _ in changed[:1]),
        "only cx19's line changes and one line is added (comments kept)",
    )


def test_check_combs():
    fl = six()
    real = gf.comb_report
    gf.comb_report = lambda fleet, hosts, timeout=4.0: [
        ("cx19", [4, 14], [4, 12]),
        ("cx27", [0, 8], [0, 8]),
        ("cx42", [5, 12], None),
    ]
    try:
        probs = gen_fleet.check_combs(fl, ["cx19", "cx27", "cx42"])
    finally:
        gf.comb_report = real
    check(
        len(probs) == 1
        and probs[0].startswith("cx19: the node table says combs [4, 14]")
        and "[4, 12]" in probs[0],
        "a moved comb fails, a node that does not answer only notes (%s)" % probs,
    )


def test_pw_relay_in_common_builds_l2pw_on_every_node():
    man = manifest({h: {} for h in SIX})
    check(eight().instances("gps_l2pw") and all(
        h == "cx51" for h, _ in six().instances("gps_l2pw")
    ), "a node's own pw-relay builds gps_l2pw there alone")
    check(
        not gf.Fleet(man, site()).instances("gps_l2pw"),
        "no pw-relay anywhere: no gps_l2pw",
    )
    man["common"]["pw-relay"] = "10.225.1.40"
    hosts = {h for h, _ in gf.Fleet(man, site()).instances("gps_l2pw")}
    check(hosts == set(SIX), "pw-relay in common builds gps_l2pw on every node (%s)" % sorted(hosts))


def test_comb_worst_case_puts_every_chain_on_both_gpus():
    """common: comb-worst-case: every chain is derived on both GPUs of every node, whatever the
    combs; without it the covering rule leaves the narrow chains off some GPUs, as before."""
    s = site()
    s["nodes"]["cx44"]["gpu_offsets_mod16"] = [4, 5]  # combs L2C's channels miss
    man = manifest({h: {} for h in SIX})
    man["common"]["pw-relay"] = "10.225.1.40"
    off = gf.Fleet(man, s)
    check(
        "gps_l2c" not in gen_fleet.derived_instances(off, "cx44"),
        "flag off: cx44 on [4, 5] is derived without L2C",
    )
    man["common"]["comb-worst-case"] = True
    on = gf.Fleet(man, s)
    bad = sorted(
        (h, c)
        for h in SIX
        for c, gpus in (
            (c, gen_fleet.derived_instances(on, h).get(c)) for c in on.tracker_signals()
        )
        if gpus != {0, 1}
    )
    check(
        not bad,
        "flag on: all %d chains on both GPUs of every node (missing %s)"
        % (len(on.tracker_signals()), bad[:4]),
    )


def wc_fleet(hosts=None, combs=None):
    """eight()'s nodes (or `hosts`) under common: comb-worst-case."""
    man = manifest({h: {} for h in (hosts or SIX + ["cx47", "cx52"])})
    man["common"]["comb-worst-case"] = True
    return gf.Fleet(man, site(), combs=combs)


def test_comb_worst_case_takes_the_frames_combs():
    """Under the flag the frames' combs stand for the table's (set_live_combs); without it they
    are ignored, as the configs are then built from the table."""
    l2c = next(r for r in eight().chains if r.key == "gps_l2c")
    base = eight()
    # A permutation of the combs among the nodes: the fleet holds the same 16 residues.
    perm = {h: COMBS[o] for h, o in zip(sorted(COMBS), sorted(COMBS)[1:] + sorted(COMBS)[:1])}
    on = wc_fleet(combs=perm)
    check(
        on.offsets("cx19") == perm["cx19"] and on.offsets("cx19") != COMBS["cx19"],
        "flag on: a host's combs are its frames' (%s)" % on.offsets("cx19"),
    )
    check(
        on.chain_channels(l2c) == base.chain_channels(l2c)
        and on.dll_spacing(l2c) == base.dll_spacing(l2c),
        "the combs moved between nodes, the fleet's set kept: L2C's channels and spacing "
        "unchanged (%s)" % on.dll_spacing(l2c),
    )
    off_ = gf.Fleet(manifest({h: {} for h in SIX + ["cx47", "cx52"]}), site(), combs=perm)
    check(
        off_.offsets("cx19") == COMBS["cx19"] and not off_.live_combs,
        "flag off: the frames' combs are not taken",
    )
    # cx47 and cx52 off (their combs 1, 3, 9, 11 out of the fleet): L2C's channels have a gap.
    six_on = wc_fleet(SIX)
    got = None
    try:
        six_on.dll_spacing(l2c)
    except gf.FleetError as e:
        got = str(e)
    check(
        got and "not contiguous" in got,
        "flag on, six nodes: the spacing follows the fleet's combs, a gap refused (%s)" % got,
    )
    # The frames move cx19 onto cx47's combs: L2C's channels follow them.
    moved = wc_fleet(SIX, combs={"cx19": COMBS["cx47"]})
    check(
        moved.chain_channels(l2c) != six_on.chain_channels(l2c),
        "flag on: a host's frames move the fleet's channels (%s -> %s)"
        % (six_on.chain_channels(l2c), moved.chain_channels(l2c)),
    )
    real = os.environ.get(gf.COMBS_ENV)
    os.environ[gf.COMBS_ENV] = '{"cx19": [3, 11]}'
    try:
        env_on = wc_fleet()
        env_off = eight()
    finally:
        if real is None:
            del os.environ[gf.COMBS_ENV]
        else:
            os.environ[gf.COMBS_ENV] = real
    check(
        env_on.offsets("cx19") == [3, 11] and env_off.offsets("cx19") == COMBS["cx19"],
        "a generator child takes the frames' combs from %s under the flag only" % gf.COMBS_ENV,
    )


def test_comb_worst_case_expansion_asks_comb_discovery():
    out_off = gf.expand_chains(chains_cfg(), six())
    out_on = gf.expand_chains(chains_cfg(), wc_fleet(SIX))
    check(
        gf.COMB_DISCOVERY not in out_off["common"],
        "flag off: the expansion carries no comb-discovery (the broker runs as before)",
    )
    check(
        out_on["common"].get(gf.COMB_DISCOVERY) is True,
        "flag on: common gets comb-discovery: true (the broker's --comb-discovery)",
    )
    t = out_on["chains"]["gps_l2c"]["trackers"].split(",")
    check(
        len(t) == 12 and out_on["chains"]["gps_l2c"]["combiner"] == "gnss0_gps_l2c_n2combine",
        "flag on: L2C on both GPUs of all six, its combiner on rest-url's GPU 0 (%d, %s)"
        % (len(t), out_on["chains"]["gps_l2c"]["combiner"]),
    )


def test_check_combs_under_comb_worst_case():
    """Under the flag a node whose combs moved is a note, not a failure; the fleet's set of
    combs moving is one (a fleet-derived DLL spacing would differ between taps and broker);
    the frames' combs are handed to the generator runs."""
    real, env = gf.comb_report, os.environ.get(gf.COMBS_ENV)
    swapped = dict(COMBS, cx19=COMBS["cx27"], cx27=COMBS["cx19"])
    try:
        gf.comb_report = lambda fleet, hosts, timeout=4.0: [
            (h, COMBS[h], swapped[h] if h != "cx42" else None) for h in hosts
        ]
        fl = wc_fleet()
        probs = gen_fleet.check_combs(fl, ["cx19"])
        handed = os.environ.get(gf.COMBS_ENV)
        check(
            probs == [] and fl.offsets("cx19") == COMBS["cx27"]
            and fl.offsets("cx42") == COMBS["cx42"],
            "two nodes swapped combs: no failure, the frames' taken, a silent node keeps the "
            "table's (%s)" % probs,
        )
        check(
            handed and '"cx19": [0, 8]' in handed and "cx42" not in handed,
            "the frames' combs go to the generator runs (%s)" % handed,
        )
        gf.comb_report = lambda fleet, hosts, timeout=4.0: [
            (h, COMBS[h], [3, 11] if h == "cx52" else COMBS[h]) for h in hosts
        ]
        probs = gen_fleet.check_combs(wc_fleet(), ["cx19"])
        check(
            len(probs) == 1 and "[1, 9]" not in probs[0] and "frames hold combs" in probs[0],
            "the fleet's set of combs moved (cx52 on cx47's): one line (%s)" % probs,
        )
    finally:
        gf.comb_report = real
        if env is None:
            os.environ.pop(gf.COMBS_ENV, None)
        else:
            os.environ[gf.COMBS_ENV] = env


def test_aggregator_cmd_comb_worst_case():
    fl = wc_fleet(SIX)
    man = {"aggregator": {"base": "/b.yaml", "out": "agg.yaml"}}
    cmd, _ = gen_fleet.aggregator_cmd(man, fl, "/tmp/x")
    cmd_off, _ = gen_fleet.aggregator_cmd(
        {"aggregator": {"base": "/b.yaml", "out": "agg.yaml"}}, six(), "/tmp/x"
    )
    check(
        cmd[-1] == "--comb-worst-case" and "--comb-worst-case" not in cmd_off,
        "the aggregator is generated for any comb under the flag only",
    )


def test_single_config():
    """common: single-config (with comb-worst-case): every node's search port is the fleet's
    base, the aggregator is given the bare hosts with --single-config and that port; refused
    without comb-worst-case and in a node's own entry."""
    man = manifest({h: {} for h in SIX})
    man["common"]["comb-worst-case"] = True
    man["common"]["single-config"] = True
    fl = gf.Fleet(man, site())
    check(
        fl.single_config()
        and {fl.search_port_base(h) for h in SIX} == {gf.SEARCH_PORT_BASE},
        "every node sends to the fleet's base port (%s)"
        % sorted({fl.search_port_base(h) for h in SIX}),
    )
    cmd, _ = gen_fleet.aggregator_cmd(
        {"aggregator": {"base": "/b.yaml", "out": "agg.yaml"}}, fl, "/tmp/x"
    )
    i = cmd.index("--aggregator-instance")
    check(
        cmd[i + 1 : i + 1 + len(SIX)] == SIX
        and "--single-config" in cmd
        and cmd[cmd.index("--search-port-base") + 1] == str(gf.SEARCH_PORT_BASE),
        "the aggregator takes the bare hosts, --single-config and the base port (%s)"
        % cmd[i + 1 :],
    )
    off = six()
    cmd_off, _ = gen_fleet.aggregator_cmd(
        {"aggregator": {"base": "/b.yaml", "out": "agg.yaml"}}, off, "/tmp/x"
    )
    check(
        not off.single_config()
        and "--single-config" not in cmd_off
        and [off.search_port_base(h) for h in SIX[:2]] == [11040, 11042],
        "without it the slots' ports, as before",
    )
    man2 = manifest({h: {} for h in SIX})
    man2["common"]["single-config"] = True
    try:
        gf.Fleet(man2, site())
        got = None
    except gf.FleetError as e:
        got = str(e)
    check(got is not None and "comb-worst-case" in got, "refused without comb-worst-case (%s)" % got)
    man3 = manifest({h: ({"single-config": True} if h == "cx19" else {}) for h in SIX})
    man3["common"]["comb-worst-case"] = True
    try:
        gf.Fleet(man3, site())
        got = None
    except gf.FleetError as e:
        got = str(e)
    check(got is not None and "common:" in got, "refused in a node's entry (%s)" % got)


def test_aggregator_cmd():
    fl = gf.Fleet(manifest({"cx19": {}, "cx42": {"role": "off"}, "cx43": {}}), site())
    man = {
        "aggregator": {
            "out": "agg.yaml",
            "base": "base/live_config_20260730.json",
            "flags": {"rest-port": 12050, "aggregator-extra-search": ["A", "B:1"]},
        }
    }
    cmd, out = gen_fleet.aggregator_cmd(man, fl, "/tmp/x")
    i = cmd.index("--aggregator-instance")
    check(
        cmd[i + 1 : i + 3] == ["cx19:11040", "cx43:11044"]
        and cmd[cmd.index("--node") + 1] == "cx19",
        "the aggregator's feeds are the fleet's hosts at their slots' ports (%s)"
        % cmd[i + 1 : i + 3],
    )
    check(
        cmd.count("--aggregator-extra-search") == 2 and out == "/tmp/x/agg.yaml",
        "its flags come from the manifest",
    )


def main():
    os.chdir(ROOT)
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
