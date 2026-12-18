"""--comb-discovery: the stages' GET /comb read, the idle instances kept out of the lists.

    python3 -m gnss_broker.test_comb_discovery

Under the fleet's comb-worst-case every chain is listed on every GPU; an instance whose GPU holds
none of its chain's channels answers planned with n = 0 (combs.py). The lists the context holds
are rewritten in place to the instances that hold channels or are not yet planned, the status
source's failover follows them, and an instance that stops answering keeps its last word.
"""

import sys

from gnss_broker import combs, node_api, transport

_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def reply(residue, chains, planned=True):
    return {
        "planned": planned,
        "residue": residue if planned else [],
        "chains": {
            c: {"freq_ids": f, "local_channels": list(range(len(f))), "n": len(f), "max_chan": 7}
            for c, f in chains.items()
        },
    }


def url(node, gpu, chain, stage):
    return "http://%s:12048/gnss%d_%s_%s" % (node, gpu, chain, stage)


def test_parse():
    r = combs.parse(reply([9], {"gps_l1ca": [], "gps_l5": [5913, 5929]}), "gps_l5")
    check(
        r == {"planned": True, "residue": [9], "freq_ids": [5913, 5929], "n": 2},
        "a hosting stage's entry for the chain (%s)" % r,
    )
    r = combs.parse(reply([9], {"gps_l1ca": []}), "gps_l1ca")
    check(r["n"] == 0 and r["freq_ids"] == [], "an idle chain: n 0")
    r = combs.parse(reply([4], {"whatever_name": [6004]}), "gps_l5")
    check(r["freq_ids"] == [6004], "a single-chain stage: its one entry, whatever its key")
    r = combs.parse({"planned": True, "residue": [4]}, "gps_l5")
    check(
        r["residue"] == [4] and r["freq_ids"] is None,
        "a stage with no chains (a tap): residue only",
    )
    r = combs.parse(reply([], {}, planned=False), "gps_l5")
    check(r["planned"] is False, "not planned: not known yet")
    check(combs.parse({"error": "x"}) is None, "not a comb reply: None")


def fake_fleet():
    """cx19 GPU0 on residue 4 (L1 C/A holds channels), GPU1 on 9 (L1 C/A idle); cx27 GPU0 not
    planned yet, GPU1 does not answer."""
    served = {}
    for g, res, n in ((0, [4], [6004]), (1, [9], [])):
        for st in ("n2combine", "inject"):
            served[url("cx19", g, "gps_l1ca", st)] = reply(res, {"gps_l1ca": n})
    for st in ("n2combine", "inject"):
        served[url("cx27", 0, "gps_l1ca", st)] = reply([], {}, planned=False)
    return served


def make_get(served, calls):
    def get(u):
        calls.append(u)
        base = u.rsplit("/" + combs.STAGE_VERB, 1)[0]
        if base not in served:
            raise OSError("down")
        return served[base]

    return get


def test_lists_in_place():
    served = fake_fleet()
    calls = []
    now = [0.0]
    cmap = combs.CombMap(make_get(served, calls), clock=lambda: now[0])
    insts = [("cx19", 0), ("cx19", 1), ("cx27", 0), ("cx27", 1)]
    comb_l = [url(n, g, "gps_l1ca", "n2combine") for n, g in insts]
    trk_l = [url(n, g, "gps_l1ca", "inject") for n, g in insts]
    ctx_comb, ctx_trk = comb_l, trk_l  # the context's references
    ll = combs.LiveLists(cmap, {"dll_combiners": comb_l, "trackers": trk_l})
    split = ll.update()
    check(
        ctx_comb == [comb_l[0], url("cx27", 0, "gps_l1ca", "n2combine"),
                     url("cx27", 1, "gps_l1ca", "n2combine")]
        and ctx_comb is comb_l,
        "the idle instance leaves the list in place; unplanned and silent ones stay (%s)"
        % ctx_comb,
    )
    check(
        split["trackers"] == [url("cx19", 1, "gps_l1ca", "inject")]
        and len(ctx_trk) == 3,
        "the tracker list follows the same split (%s)" % split,
    )
    asked = [c for c in calls if "cx19" in c]
    check(
        all("n2combine" in c for c in asked),
        "a planned answer from the combiner stands for the instance's other endpoints",
    )
    check(cmap.gpu_combs() == {"cx19": {0: [4], 1: [9]}}, "per-GPU residues %s" % cmap.gpu_combs())
    check(ll.update() is None, "nothing due, nothing changed: None")
    # The F-engine moves cx19 GPU1 onto residue 4 (L1 C/A now holds channels there), and cx27
    # GPU0 is planned idle.
    for st in ("n2combine", "inject"):
        served[url("cx19", 1, "gps_l1ca", st)] = reply([4], {"gps_l1ca": [6004]})
        served[url("cx27", 0, "gps_l1ca", st)] = reply([12], {"gps_l1ca": []})
    now[0] = 11.0
    ll.update()
    check(
        url("cx27", 0, "gps_l1ca", "n2combine") not in ctx_comb
        and url("cx19", 1, "gps_l1ca", "n2combine") not in ctx_comb,
        "after RETRY_S only the unplanned are asked again (cx27/0 out, cx19/1 not yet back)",
    )
    now[0] = 61.0
    ll.update()
    check(
        url("cx19", 1, "gps_l1ca", "n2combine") in ctx_comb
        and ctx_comb.index(url("cx19", 1, "gps_l1ca", "n2combine")) == 1,
        "after REFRESH_S a rewiring brings the instance back, in the expansion's order",
    )
    # Every instance idle: a chain the fleet does not hold; the lists stay whole.
    for n, g in insts:
        for st in ("n2combine", "inject"):
            served[url(n, g, "gps_l1ca", st)] = reply([12], {"gps_l1ca": []})
    now[0] = 200.0
    ll.update()
    check(len(ctx_comb) == 4, "never emptied on the stages' word")


def test_failover_candidates():
    fo = transport.Failover(["a", "b", "c"])
    fo.i = 1
    fo.set_candidates(["c", "b"])
    check(fo.current == "b", "stays on the current source when it is still live")
    fo.set_candidates(["c"])
    check(fo.current == "c" and fo.candidates == ["c"], "moves off an idle one")
    fo.set_candidates([])
    check(fo.candidates == ["c"], "an empty list changes nothing")


def test_hosted_rows_asked_by_chain():
    """A half that hosts its rows answers by chain; the verb goes where node_api puts it."""
    node_api.set_hosts(["http://cx19:12048/gnss0_combine"])
    try:
        u = node_api.url(url("cx19", 0, "gps_l5", "n2combine"), combs.STAGE_VERB)
    finally:
        node_api.set_hosts([])
    check(
        u == "http://cx19:12048/gnss0_combine/comb?chain=gps_l5",
        "a hosted row's comb is asked of its host by chain (%s)" % u,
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
        print("\nGATE BAD: %d failed" % len(_fails))
        return 1
    print("\nGATE GOOD: comb discovery")
    return 0


if __name__ == "__main__":
    sys.exit(main())
