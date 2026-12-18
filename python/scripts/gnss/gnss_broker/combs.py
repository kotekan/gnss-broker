"""Run-time combs: which channels each chain instance holds, asked of the stages themselves.

Under the fleet manifest's `common: comb-worst-case` (config/gnss_comb_worst_case.py) every node
runs one config for any comb: every chain on both GPUs, every channel list over the whole band,
and each stage finds at start which channels its GPU's frames carry. The fleet expansion
(config/gnss_fleet.py) then lists every chain on every GPU, and an instance whose GPU holds none
of its chain's channels (gps_l1ca and sbas_l1 on residues 8-12, gps_l2c and qzss_l2c on 4-7)
runs idle: it answers, and its records carry n_chan = 0. The broker passes `--comb-discovery`
(gnss_fleet.expand_chains adds `comb-discovery: true` to the chains yaml's common block under the
flag) and keeps its own lists to the instances that hold channels (CombMap.partition).

The stage interface (kotekan kv/gnss-comb-discovery), isolated in STAGE_VERB and parse() so a
rename is one edit here:

    GET <stage>/comb -> {"planned": bool,
                         "residue": [the combs (freq_id mod 16) the frames carry; [] until planned],
                         "chains": {<chain>: {"freq_ids": [...], "local_channels": [...],
                                              "n": int, "max_chan": int}}}

A single-chain stage has one entry under "chains"; a stage hosting several rows (gnss<g>_combine)
one per chain. planned = false is "not known yet": the instance is kept (as without the flag)
and asked again, never failed. Which stages serve the verb is not fixed: an instance is asked at
each of its chain's own endpoints in turn (the combiner, the tracker, the assembler, the tap) and
the first planned answer stands for its GPU.

Without the flag nothing here is called: the broker's lists are the expansion's, as before.
"""

import re
import threading
import time

from . import node_api

#: The stages' comb verb: GET <stage>/comb.
STAGE_VERB = "comb"
#: Seconds a planned answer stands before the instance is asked again (a rewiring at the
#: F-engine moves the combs; a node restart replans them).
REFRESH_S = 60.0
#: Seconds before an unplanned or unreachable instance is asked again.
RETRY_S = 10.0

_INST = re.compile(r"//([\w.-]+):\d+/gnss(\d)_")


def inst_key(url):
    """node/gpu ("cx19/1") of a node stage URL, else None (a search, the gather)."""
    m = _INST.search(url or "")
    return "%s/%s" % m.groups() if m else None


def chain_of(url):
    """The broker chain of a row URL (http://n:p/gnss<g>_<chain>_<stage>), else None."""
    r = node_api.row(url)
    return r[2] if r else None


def parse(reply, chain=None):
    """A stage's /comb reply -> {"planned", "residue", "freq_ids", "n"} for `chain`, or None.

    `freq_ids` and `n` are the chain's entry (`chain` None, or a stage with one entry: that
    entry); None for both when the reply names no such chain (a tap, which serves only the
    residue). An unplanned reply has planned False and nothing else to read."""
    if not isinstance(reply, dict) or "planned" not in reply:
        return None
    out = {
        "planned": bool(reply.get("planned")),
        "residue": sorted(int(r) for r in (reply.get("residue") or [])),
        "freq_ids": None,
        "n": None,
    }
    chains = reply.get("chains") or {}
    ent = chains.get(chain) if chain else None
    if ent is None and len(chains) == 1:
        ent = next(iter(chains.values()))
    if isinstance(ent, dict):
        fids = [int(f) for f in (ent.get("freq_ids") or [])]
        out["freq_ids"] = fids
        out["n"] = int(ent.get("n", len(fids)))
    return out


def fetch(url, get, chain=None):
    """GET <url>/comb, parsed (parse()); None when the stage does not answer or serves no comb.
    `chain` defaults to the row's own chain (chain_of)."""
    try:
        reply = get(node_api.url(url, STAGE_VERB))
    except Exception:
        return None
    return parse(reply, chain if chain is not None else chain_of(url))


class CombMap(object):
    """Per instance URL, the newest comb its stage answered, and per GPU the residue.

    Shared by the chains of one broker process (one lock). `get` is the broker's _get, so a
    transcript records and replays the reads like every other."""

    def __init__(self, get, refresh_s=REFRESH_S, retry_s=RETRY_S, clock=time.monotonic):
        self.get, self.refresh_s, self.retry_s, self.clock = get, refresh_s, retry_s, clock
        self.lock = threading.Lock()
        self.by_url = {}  # url -> (parse() result or None, asked at)
        self.by_gpu = {}  # node/gpu -> residue list, from any planned answer

    def _due(self, url, now):
        ent = self.by_url.get(url)
        if ent is None:
            return True
        res, t = ent
        wait = self.refresh_s if res and res["planned"] else self.retry_s
        return now - t >= wait

    def refresh(self, groups):
        """Ask the due instances. `groups` is [[url, ...], ...]: each group the endpoints of one
        instance in the order to try them (its combiner, tracker, assembler, ...); the first
        planned answer is kept for every URL of the group."""
        now = self.clock()
        for urls in groups:
            urls = [u for u in urls if u]
            if not urls or not any(self._due(u, now) for u in urls):
                continue
            best = None
            for u in urls:
                r = fetch(u, self.get, chain_of(urls[0]) or chain_of(u))
                if r is None:
                    continue
                if r["planned"] and r["freq_ids"] is not None:
                    best = r
                    break
                if best is None or (r["planned"] and not best["planned"]):
                    best = r
            with self.lock:
                for u in urls:
                    self.by_url[u] = (best, now)
                if best and best["planned"] and best["residue"]:
                    k = inst_key(urls[0])
                    if k:
                        self.by_gpu[k] = list(best["residue"])

    def state(self, url):
        """'live' (holds channels), 'idle' (planned, holds none) or 'unknown'."""
        with self.lock:
            ent = self.by_url.get(url)
        res = ent[0] if ent else None
        if not res or not res["planned"] or res["freq_ids"] is None:
            return "unknown"
        return "live" if (res["n"] or 0) > 0 else "idle"

    def freq_ids(self, url):
        with self.lock:
            ent = self.by_url.get(url)
        res = ent[0] if ent else None
        return list(res["freq_ids"]) if res and res["freq_ids"] is not None else None

    def partition(self, urls):
        """(kept, idle): kept are the live and the unknown (an instance not yet planned is kept,
        as it would be without the flag), in their order; idle are the planned with no channel."""
        kept, idle = [], []
        for u in urls:
            (idle if self.state(u) == "idle" else kept).append(u)
        return kept, idle

    def gpu_combs(self):
        """{node: {gpu: residue list}} from the planned answers."""
        out = {}
        with self.lock:
            for k, res in self.by_gpu.items():
                node, gpu = k.split("/")
                out.setdefault(node, {})[int(gpu)] = list(res)
        return out


_shared = []
_shared_lock = threading.Lock()


def shared(get):
    """The process-wide CombMap (one per broker process, every chain's thread)."""
    with _shared_lock:
        if not _shared:
            _shared.append(CombMap(get))
        return _shared[0]


def group_instances(*lists):
    """[[url, ...]] per instance (node/gpu and chain) over the broker's endpoint lists, each
    group in the order the lists are given (so the combiner is asked first)."""
    groups = {}
    for lst in lists:
        for u in lst or []:
            k = (inst_key(u), chain_of(u))
            if k[0] is None:
                continue
            groups.setdefault(k, [])
            if u not in groups[k]:
                groups[k].append(u)
    return list(groups.values())


class LiveLists(object):
    """The broker's endpoint lists kept to the instances that hold channels.

    `lists` is {name: the list object the chain's context holds}; each is rewritten IN PLACE
    (context.py: stable containers are mutated, never rebound) to its live and unknown
    members, in the expansion's order, from the full lists captured here. update() returns
    {name: [idle urls]} when the split changed since the last call, else None."""

    def __init__(self, cmap, lists, order=None):
        self.cmap = cmap
        self.lists = lists
        self.full = {k: list(v) for k, v in lists.items()}
        self.order = order or list(lists)
        self.last = None

    def update(self):
        self.cmap.refresh(group_instances(*(self.full[k] for k in self.order)))
        split = {}
        for k, lst in self.lists.items():
            kept, idle = self.cmap.partition(self.full[k])
            if not kept and self.full[k]:
                # Never empty a list on the stages' word: an instance that answers idle
                # everywhere is a chain this fleet does not hold, and the lists stay as they are.
                kept, idle = list(self.full[k]), []
            lst[:] = kept
            split[k] = idle
        if split == self.last:
            return None
        self.last = split
        return split
