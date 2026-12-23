#!/usr/bin/env python3
"""Lane relay: the chains' lane directions carried between the projecting nodes
(docs/CHORD_FLEET_LANES.md).

  run  [--period S] [--inst-period S] [--to NODE,..] [--from NODE,..] [--status DIR] [--once]
       Every period: GET gnss_n2_project/proj_<g>/get_lanes from every projecting GPU, keep
       the copy of best coherence of each (chain, PRN), take the target channels from the
       fleet file's fleet-lane-transfer table (by broker chain: gal_e6, gps_l2c, ...), and
       POST .../set_lanes to every receiving GPU the lanes whose targets meet its live
       channels, less the ones it measured itself on a channel it projects (a lane it only
       serves, L1 C/A's, goes back to it too). Of two chains of one satellite whose targets
       overlap, only the lane measured nearer them goes out (L2C's, not L1 C/A's, at L2).
       A lane whose power is fleet-lane-transfer-bright-db (15) above its chain's median also
       goes to the fleet-lane-transfer-bright targets (a close pass's sidelobes), on every
       GPU including its own.
       Every inst-period the instrumental delays (get_lane_inst) of one transferring
       assembler per GPU (inst_stage) are pooled and sent along. With --inst-phase, the
       instrumental phase table (inst_phase_table.py) for the current F-engine start goes along
       too, when it changes and every PHASE_REPOST_S: live.json beside the file given, which
       the watch (elem_shared_ref.py) keeps, else the file itself turned by the step table.
       With neither (at least the first quarter hour after a start) an empty one clears it on the
       nodes, which carry the lanes by the pooled delays. Those are no absolute phase, and the
       directions of "protect" and "model" below are made from one, so both lists then go out
       empty: a direction that is wrong on every input leaves its source in and takes something
       else out. DIR/current.json's "inst_phase" says which table went out and how good it is
       ("astray": the inputs read that do not follow it, sent without a phase; "unread": those
       the models do not read, which have none either until they are, unless their step under
       this start is known), or why none did ("withheld": the lists sent empty). A table whose
       "pol_known_frame0" is not the present "start" goes out all the same, though the step
       between the pol halves is then not known and a modelled lane, one vector over both, may be
       wrong between them: the nodes measure it in the channel where they detect it, each half on
       its own (model_sources.py), and a protected source's halves are separate vectors there. --to limits the receivers (a
       canary), --from the sources. With --protect, every set_lanes to a GPU whose config has
       lane_protect also carries "protect": the bright sources protect_sources.py lists now (Sun,
       Moon, Tau A, IC 443, 3C 409 while their apparent flux reaches --protect-cut-jy), each a
       line of sight and its rate, so GnssN2Project's in-channel update leaves them as the
       carried lanes did. [] when none is listed (it clears the node's); omitted when the list
       cannot be made (the
       node's ages out after fleet_lane_max_age_s). With --model FILE, every set_lanes to a GPU
       whose config has lane_model also carries "model": the emitters of FILE no chain tracks
       (model_sources.py), those above the horizon whose bands meet its live channels, each a
       line of sight, its rate and its channels, with a learned response where one is held;
       [] when none is up, omitted when the list cannot be made. A gated group's satellites
       (model_sources.py "gate") are projected only once the GPUs whose get_lanes reports
       "model" (lane_model_measure_every) see them transmitting: those GPUs get every entry,
       decoys and "apply" included; the others get the group's satellites without the gate,
       as before. DIR/current.json's "gate" holds each gated satellite's state and score.
       A GPU whose config has lane_plan_buf takes its lanes from the gather's lane plan
       (docs/CHORD_FLEET_LANE_PLAN.md) and does not use the posted ones (GnssN2Project
       fleet_on), so its set_lanes carries "lanes": [] and the rest as above, at the same
       cadence. While every receiver takes the plan and no model group is gated, get_lanes is
       not read. --lanes-to-planned posts the lanes to those GPUs too.
  show One cycle, printed: per GPU what it serves and what it would receive. Nothing posted.

Under the fleet manifest's comb-worst-case (one node config for any comb) the node table's
combs are not read: each GPU's comb is asked of its projector, GET .../proj_<g>/comb (then its
search tap's), every COMB_REFRESH_S, and its live channels are the config's live_freq_ids (the
whole band then) on the combs it answers; a GPU not yet planned receives nothing until it is.

Reads config/gnss_fleet_chord.yaml (fleet-lane-transfer), config/chord_gnss_node.yaml
(gpu_offsets_mod16), the generated node configs (live_freq_ids, source, fleet_lanes) and the
nodes' REST, nothing else: it never touches the control path. A node that stops answering
drops out of the set; a receiver that stops hearing from the relay ages the set out on its
own (fleet_lane_max_age_s). DIR/current.json is rewritten every cycle.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import yaml

K = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, os.path.join(K, "config"))
sys.path.insert(0, os.path.join(K, "python", "scripts", "gnss"))
import gnss_fleet  # noqa: E402
import fengine_steps  # noqa: E402
import inst_phase_table  # noqa: E402
import model_sources  # noqa: E402
import protect_sources  # noqa: E402
from gnss_broker import combs as stage_combs  # noqa: E402
from gnss_broker import node_api  # noqa: E402
from gnss_broker import transport  # noqa: E402

FLEET = "config/gnss_fleet_chord.yaml"
NODES = "config/chord_gnss_node.yaml"
GEN = "config/generated/chord_gnss_%s_multi.yaml"
PORT = 12048
CH_MHZ = 0.1953125
OWNER = re.compile(r"^(/?gnss\d+_\w+)/lane/(\d+)$")
LOG_EVERY_S = 60.0
ERR_EVERY_S = 300.0
PHASE_REPOST_S = 300.0  # an unchanged phase table is posted again this often
COMB_REFRESH_S = 60.0  # comb-worst-case: a planned GPU's comb is asked again this often
COMB_RETRY_S = 10.0  # ... and one not yet planned or not answering this often


def log(msg):
    sys.stdout.write(
        "%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), msg)
    )
    sys.stdout.flush()


class RateLimited:
    def __init__(self):
        self.last = {}

    def __call__(self, key, msg, every_s):
        now = time.monotonic()
        if now - self.last.get(key, -1e9) >= every_s:
            self.last[key] = now
            log(msg)


def http_json(url, body=None, timeout=1.0):
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip() else {}


def transfer_table(fleet_path, chains, key="fleet-lane-transfer"):
    """KEY CHAIN:LO-HI (MHz) -> {chain: [[lo_fid, hi_fid], ...]}, the channels centred inside
    [LO, HI], as the generator reads lane-transfer. A CHAIN not in `chains` is refused."""
    common = (yaml.safe_load(open(fleet_path)) or {}).get("common", {}) or {}
    out = {}
    for spec in common.get(key, []) or []:
        chain, _, band = str(spec).partition(":")
        chain = chain.strip()
        lo, _, hi = band.partition("-")
        lo_f = int(-(-float(lo) // CH_MHZ))  # ceil
        hi_f = int(float(hi) // CH_MHZ)
        if not chain or hi_f < lo_f:
            raise SystemExit("%s: bad entry %r" % (key, spec))
        if chain not in chains:
            raise SystemExit(
                "%s: %r names %r, not a chain the fleet builds; name one by its broker "
                "key: %s" % (key, spec, chain, ", ".join(sorted(chains)))
            )
        out.setdefault(chain, []).append([lo_f, hi_f])
    return out


def bright_lanes(best, powers, gate_db):
    """The (chain, prn) keys of best whose power is gate_db above the median of every lane
    of their chain this cycle; none for a chain with fewer than 3 lanes."""
    out = set()
    for key, (L, _src) in best.items():
        p = sorted(powers.get(key[0], []))
        if len(p) >= 3 and L.get("power", 0.0) >= p[len(p) // 2] * 10.0 ** (
            gate_db / 10.0
        ):
            out.add(key)
    return out


def gpu_offsets(nodes_path):
    nodes = (yaml.safe_load(open(nodes_path)) or {}).get("nodes", {}) or {}
    return {
        n: list(v["gpu_offsets_mod16"])
        for n, v in nodes.items()
        if isinstance(v, dict) and "gpu_offsets_mod16" in v
    }


def model_for(u, model):
    """The modelled emitters GPU `u` gets: those whose bands meet its live channels, and of a
    group kept to some nodes ("nodes", model_sources.py) only where u's node is one. A GPU
    that does not measure them gets no decoys and no "apply": every satellite is projected.
    """
    out = []
    for m in model:
        if not u.wants(m["fids"]) or (m.get("nodes") and u.node not in m["nodes"]):
            continue
        if m.get("decoy") and not u.measures:
            continue
        drop = ("nodes", "decoy") if u.measures else ("nodes", "decoy", "apply")
        out.append({k: v for k, v in m.items() if k not in drop})
    return out


def model_sums(reply, last, reset):
    """A GPU's get_lanes "model" as {name: (n, sum of z^2)} since the previous read: the node
    restarts its sums when it takes a new list (`reset`), else the previous read `last` is
    taken off."""
    now = {}
    for m in reply:
        n0, z0 = now.get(m["name"], (0, 0.0))
        now[m["name"]] = (n0 + int(m["n"]), z0 + float(m["z2"]))
    if reset or last is None:
        return now, now
    delta = {}
    for k, (n, z2) in now.items():
        pn, pz = last.get(k, (0, 0.0))
        if n >= pn:
            delta[k] = (n - pn, max(0.0, z2 - pz))
    return delta, now


def model_label(s):
    """A model source's name for the startup line."""
    if "grp" in s:
        on = ", on " + ",".join(s["grp"].nodes) if s["grp"].nodes else ""
        return "%s (up and not locked%s)" % (s["name"], on)
    return s["name"] + (" (learned response)" if s["resp"] else "")


class Gpu:
    """One projecting GPU: a source when its stage publishes lanes, a receiver with
    fleet_lanes."""

    def __init__(self, node, gpu, stage, offset, inst, hosts=()):
        self.node, self.gpu = node, gpu
        self.name = "%s/%d" % (node, gpu)
        self.source = stage.get("source", "eigen") != "eigen"
        self.receiver = bool(stage.get("fleet_lanes", False))
        # lane_plan_buf: its lanes come from the gather's lane plan, not set_lanes
        self.plan = bool(stage.get("lane_plan_buf"))
        # lane_protect: its set_lanes carries the protected sources (--protect)
        self.protect = bool(stage.get("lane_protect", False))
        # lane_model: its set_lanes carries the modelled emitters (--model)
        self.model = bool(stage.get("lane_model", False))
        # its get_lanes reports the model sources' measurements (lane_model_measure_every)
        self.measures = False
        self.all_live = [int(f) for f in (stage.get("live_freq_ids", []) or [])]
        # offset None (comb-worst-case): no comb until the stages answer one (set_combs)
        self.set_combs([] if offset is None else [offset])
        self.comb_t = None  # when the comb was last asked (comb-worst-case)
        self.base = "http://%s:%d/gnss_n2_project/proj_%d" % (node, PORT, gpu)
        self.comb_urls = [
            self.base,
            "http://%s:%d/gnss%d_srch_tap" % (node, PORT, gpu),
        ]
        # By chain where the node's config hosts its assemblers (gnss_broker/node_api.py).
        self.inst_url = inst and node_api.url(
            "http://%s:%d/%s" % (node, PORT, inst), "get_lane_inst", hosts=hosts
        )

    def set_combs(self, residues):
        """The GPU's live channels: the config's live_freq_ids on these combs."""
        self.combs = sorted(int(r) for r in residues)
        self.live = sorted(f for f in self.all_live if f % 16 in self.combs)

    def wants(self, ranges):
        for lo, hi in ranges:
            for f in self.live:
                if lo <= f <= hi:
                    return True
        return False


def inst_stage(cfg, gpu):
    """The assembler on this GPU that serves get_lane_inst, or None: one with lane transfers
    and at least two lane channels (GnssGpuRecordAssemble's _inst_on), a stage of its own or a
    row of gnss<g>_records (gnss_fleet.assembler_rows). The GPS L5 one first, then SBAS L5,
    then the one with the most channels."""
    names = []
    for k, v in gnss_fleet.assembler_rows(cfg):
        if not re.match(r"^gnss%d_" % gpu, k):
            continue
        chain = gnss_fleet.stage_chain(k, "n2assemble")
        if not chain or not v.get("lane_transfer_freq_ids"):
            continue
        if (
            len(v.get("channel_ids") or []) < 2
            or v.get("lane_transfer_inst_slope") is False
        ):
            continue
        names.append(
            ({"gps_l5": 0, "sbas_l5": 1}.get(chain, 2), -len(v["channel_ids"]), k)
        )
    return min(names)[2] if names else None


def gpus(root, offsets, only_from=None, only_to=None):
    """The projecting GPUs of the generated configs. `offsets` None (comb-worst-case): every
    config's, with no comb until its stages answer one (Relay.refresh_combs)."""
    out = []
    for path in sorted(glob.glob(os.path.join(root, GEN % "cx*"))):
        node = re.sub(r".*chord_gnss_(cx\d+)_multi\.yaml$", r"\1", path)
        if offsets is not None and node not in offsets:
            continue
        cfg = yaml.safe_load(open(path)) or {}
        proj = cfg.get("gnss_n2_project", {}) or {}
        hosts = gnss_fleet.config_host_bases(cfg, "http://%s:%d" % (node, PORT))
        for g in (0, 1):
            stage = proj.get("proj_%d" % g)
            if not isinstance(stage, dict):
                continue
            off = None if offsets is None else offsets[node][g]
            u = Gpu(node, g, stage, off, inst_stage(cfg, g), hosts)
            if only_from is not None and node not in only_from:
                u.source = False
            if only_to is not None and node not in only_to:
                u.receiver = False
            out.append(u)
    return out


def parse_owner(owner):
    """A lane owner ("<assembler unique_name>/lane/<prn>") -> (chain, prn), or (None, None)."""
    m = OWNER.match(owner)
    chain = m and gnss_fleet.stage_chain(m.group(1), "n2assemble")
    if not chain:
        return None, None
    return chain, int(m.group(2))


def pool_inst(replies):
    """Element-wise median over the warm instances of their delays, each referenced to its
    own median (a delay common to every element is not measured)."""
    rows = []
    for r in replies:
        if not isinstance(r, dict) or not r.get("warm") or not r.get("delay_ns"):
            continue
        d = [float(x) for x in r["delay_ns"]]
        med = sorted(d)[len(d) // 2]
        rows.append([x - med for x in d])
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        return [], len(rows)
    n = len(rows[0])
    out = []
    for i in range(n):
        col = sorted(r[i] for r in rows)
        out.append(round(col[len(col) // 2], 3))
    return out, len(rows)


class Relay:
    def __init__(self, a):
        self.a = a
        self.rl = RateLimited()
        fleet = gnss_fleet.Fleet(
            os.path.join(a.root, FLEET), os.path.join(a.root, NODES)
        )
        chains = fleet.tracker_signals()
        self.sys = {r.key: r.proj_sys for r in fleet.chains}
        self.table = transfer_table(os.path.join(a.root, FLEET), chains)
        self.bright = transfer_table(
            os.path.join(a.root, FLEET), chains, "fleet-lane-transfer-bright"
        )
        common = (yaml.safe_load(open(os.path.join(a.root, FLEET))) or {}).get(
            "common", {}
        )
        self.bright_db = float(
            (common or {}).get("fleet-lane-transfer-bright-db", 15.0)
        )
        # comb-worst-case: the combs are the stages' (refresh_combs), not the node table's.
        self.discover = fleet.comb_worst_case()
        self.offsets = None if self.discover else gpu_offsets(os.path.join(a.root, NODES))
        self.only_from = set(a.only_from.split(",")) if a.only_from else None
        self.only_to = set(a.only_to.split(",")) if a.only_to else None
        self.units = gpus(a.root, self.offsets, self.only_from, self.only_to)
        self.inst = (
            None  # the pooled delays (ns), sent on inst cycles; None = never read
        )
        self.inst_t = -1e9
        self.inst_n = 0
        self.phase = (
            None  # the turned table's set_lanes field; {} clears; None = not read
        )
        self.phase_why = ""
        self.phase_info = {}  # the status's words on it (read_phase)
        self.phase_sent = {}  # receiver name -> (table key, monotonic time of the post)
        # --protect: the sources (protect_sources.py), this cycle's set_lanes "protect" field
        # (None = not made: the field is left out) and why each source is in or out
        self.psrc = None
        if getattr(a, "protect", False):
            self.psrc = (
                protect_sources.load_sources(a.protect_sources)
                if a.protect_sources
                else protect_sources.SOURCES
            )
        self.protect, self.protect_why, self.protect_names = None, [], None
        # --model: the emitters (model_sources.py) and this cycle's "model" field
        self.msrc = (
            model_sources.load_sources(a.model) if getattr(a, "model", None) else None
        )
        self.model, self.model_names = None, None
        # gated groups: the fleet's measurements this cycle, {name: (n, z2)}; per GPU the last
        # read and whether a model list has reached it since (the node then restarted its sums)
        self.model_stats, self.model_last, self.model_reset = {}, {}, {}
        self.lanes_to_planned = bool(getattr(a, "lanes_to_planned", False))
        self.pool = concurrent.futures.ThreadPoolExecutor(max(4, 2 * len(self.units)))
        log(
            "lane relay: %d GPU(s), %d source(s), %d receiver(s); transfers %s"
            % (
                len(self.units),
                sum(u.source for u in self.units),
                sum(u.receiver for u in self.units),
                ", ".join(
                    "%s:%s" % (t, ",".join("%d-%d" % (lo, hi) for lo, hi in r))
                    for t, r in sorted(self.table.items())
                )
                or "(none: nothing will be posted)",
            )
        )
        planned = [u.name for u in self.units if u.receiver and u.plan]
        if planned:
            log(
                "lane relay: %s take the gather's lane plan: %s"
                % (
                    ", ".join(planned),
                    (
                        "lanes posted anyway (--lanes-to-planned)"
                        if self.lanes_to_planned
                        else "no lanes posted to them"
                    ),
                )
            )
        if self.psrc is not None:
            log(
                "lane relay: protecting %s above %.1f Jy apparent, to %s"
                % (
                    ", ".join(s["name"] for s in self.psrc),
                    a.protect_cut_jy,
                    ", ".join(u.name for u in self.units if u.receiver and u.protect)
                    or "(no lane_protect GPU: nothing will carry it)",
                )
            )
        if self.msrc is not None:
            log(
                "lane relay: modelling %s, to %s"
                % (
                    ", ".join(model_label(s) for s in self.msrc),
                    ", ".join(u.name for u in self.units if u.receiver and u.model)
                    or "(no lane_model GPU: nothing will carry it)",
                )
            )
        if self.bright:
            log(
                "lane relay: %.0f dB above the band median also to %s"
                % (
                    self.bright_db,
                    ", ".join(
                        "%s:%s" % (t, ",".join("%d-%d" % (lo, hi) for lo, hi in r))
                        for t, r in sorted(self.bright.items())
                    ),
                )
            )

    def get(self, u):
        try:
            return u, http_json(u.base + "/get_lanes", timeout=self.a.timeout)
        except (
            Exception
        ) as e:  # noqa: BLE001 -- a dead node is a row in the status, not a crash
            return u, {"error": repr(e)[:100]}

    def get_inst(self, u):
        try:
            return u, http_json(u.inst_url, timeout=self.a.timeout)
        except Exception as e:  # noqa: BLE001
            return u, {"error": repr(e)[:100]}

    def post(self, u, body):
        try:
            return u, http_json(u.base + "/set_lanes", body, timeout=self.a.timeout)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:120]
            e.close()
            return u, {"error": "HTTP %d %s" % (e.code, msg)}
        except Exception as e:  # noqa: BLE001
            return u, {"error": repr(e)[:100]}

    def ask_comb(self, u):
        """(u, residue list) from the first of u's stages that answers planned, else (u, None)."""
        for url in u.comb_urls:
            r = stage_combs.fetch(
                url, lambda q: http_json(q, timeout=self.a.timeout), chain=""
            )
            if r and r["planned"] and r["residue"]:
                return u, r["residue"]
        return u, None

    def refresh_combs(self, now=None):
        """comb-worst-case: ask each due GPU its comb and set its live channels from it. A GPU
        that answers no planned comb keeps the one it had (none at start) and is asked again
        after COMB_RETRY_S."""
        if not getattr(self, "discover", False):
            return
        now = time.monotonic() if now is None else now
        due = []
        for u in self.units:
            wait = COMB_REFRESH_S if u.combs else COMB_RETRY_S
            if u.comb_t is None or now - u.comb_t >= wait:
                due.append(u)
        for u, res in self.pool.map(self.ask_comb, due):
            u.comb_t = now
            if res is None:
                self.rl(
                    ("comb", u.name),
                    "comb %s: no planned comb yet (%s)"
                    % (u.name, "keeps %s" % u.combs if u.combs else "receives nothing"),
                    ERR_EVERY_S,
                )
                continue
            if res != u.combs:
                log("comb %s: %s -> %s" % (u.name, u.combs or "-", res))
                u.set_combs(res)

    def lanes_for(self, u):
        """Whether u's set_lanes carries lanes: not when it takes the gather's lane plan,
        unless --lanes-to-planned."""
        return getattr(self, "lanes_to_planned", False) or not getattr(u, "plan", False)

    def reads_lanes(self):
        """Whether a cycle reads get_lanes: some receiver gets lanes, or a gated model group
        needs the GPUs' measurements of it."""
        if any(getattr(u, "receiver", False) and self.lanes_for(u) for u in self.units):
            return True
        return any(
            "grp" in s and s["grp"].gate is not None
            for s in getattr(self, "msrc", None) or []
        )

    def collect(self):
        """Every source's lanes: {(chain, prn): (lane, source Gpu)}, the best coherence, and
        {chain: [power of every lane]}."""
        srcs = [u for u in self.units if u.source]
        status = {}
        best = {}
        powers = {}
        stats = {}
        for u, r in self.pool.map(self.get, srcs):
            if "error" in r:
                status[u.name] = {"error": r["error"]}
                self.rl(
                    ("get", u.name),
                    "get_lanes %s: %s" % (u.name, r["error"]),
                    ERR_EVERY_S,
                )
                continue
            lanes = r.get("lanes", []) or []
            status[u.name] = {
                "ready": bool(r.get("ready")),
                "lanes": len(lanes),
                "n": r.get("n"),
            }
            u.measures = "model" in r
            if u.measures:
                d, self.model_last[u.name] = model_sums(
                    r["model"] or [],
                    self.model_last.get(u.name),
                    self.model_reset.pop(u.name, False),
                )
                for k, (n, z2) in d.items():
                    n0, z0 = stats.get(k, (0, 0.0))
                    stats[k] = (n0 + n, z0 + z2)
            for L in lanes:
                tag, prn = parse_owner(L.get("owner", ""))
                if tag is None or (tag not in self.table and tag not in self.bright):
                    continue
                powers.setdefault(tag, []).append(float(L.get("power", 0.0)))
                key = (tag, prn)
                if key not in best or L["coh"] > best[key][0]["coh"]:
                    best[key] = (L, u)
        self.model_stats = stats
        return best, status, powers

    def read_phase(self):
        """The inst_phase field for set_lanes, for the newest F-engine start: the live table
        (inst_phase_table.update_live), else --inst-phase turned by the step table, else {}
        (clear) with the reason in phase_why. phase_info tells the status which it is."""
        self.phase_info = {"start": None, "from": None}
        try:
            with open(self.a.frame0) as fh:
                start = json.load(fh)[-1]["frame0_int"]
            self.phase_info["start"] = start
            live = inst_phase_table.live_path(self.a.inst_phase)
            tab, source = inst_phase_table.load_live(live, start), "live"
            if tab is not None:
                follow = tab["follow"]
                for k in ("sha1", "checked", "poor", "pol_known_frame0", "moved"):
                    self.phase_info[k] = follow[k]
                for k in inst_phase_table.QUALITY:
                    self.phase_info[k] = follow["quality"][k]
            else:
                source = "steps"
                with open(self.a.inst_phase) as fh:
                    tab = json.load(fh)
                tab = inst_phase_table.turned(
                    tab, fengine_steps.load(self.a.steps), start
                )
        except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
            self.phase_why = repr(e)[:160]
            return {}
        self.phase_why, self.phase_info["from"] = "", source
        return {
            "made_frame0": tab["made_frame0"],
            "fids": tab["fids"],
            "phase_deg": tab["phase_deg"],
        }

    def withhold(self):
        """Empty this cycle's protect and model lists while there is no phase table to turn
        their directions by; [] clears them on the nodes at once. Returns the names of the
        lists emptied, for the status."""
        if not self.a.inst_phase or self.phase:
            return []
        out = []
        if getattr(self, "psrc", None) is not None:
            self.protect = []
            out.append("protect")
        if getattr(self, "msrc", None) is not None:
            self.model = []
            out.append("model")
        return out

    def phase_key(self):
        """The phase field as a string to compare with phase_sent, made once per table."""
        if getattr(self, "_phase_of", None) is not self.phase:
            self._phase_of = self.phase
            self._phase_key = json.dumps(self.phase, sort_keys=True)
        return self._phase_key

    def phase_due(self, u):
        """The phase field to send u this cycle, or None."""
        if self.phase is None:
            return None
        key = self.phase_key()
        last = self.phase_sent.get(u.name)
        if last and last[0] == key and time.monotonic() - last[1] < PHASE_REPOST_S:
            return None
        return self.phase

    def nearest(self, best):
        """The keys of best whose lanes go to the table's targets: of two chains of one
        satellite whose targets overlap, the one measured nearer the overlap."""
        keep = set(best)
        for (tag, prn), (L, _src) in best.items():
            for (tag2, prn2), (L2, _src2) in best.items():
                if (
                    prn2 != prn
                    or tag2 == tag
                    or self.sys.get(tag2) != self.sys.get(tag)
                ):
                    continue
                for lo, hi in self.table.get(tag, []):
                    for lo2, hi2 in self.table.get(tag2, []):
                        if max(lo, lo2) > min(hi, hi2):
                            continue
                        mid = 0.5 * (max(lo, lo2) + min(hi, hi2))
                        if abs(L2["freq_id"] - mid) < abs(L["freq_id"] - mid):
                            keep.discard((tag, prn))
        return keep

    def make_protect(self, t=None):
        """This cycle's "protect" field, or None (left out) when it cannot be made: no
        common boresight declared (config/pointings.yaml), or the ephemeris failed."""
        # no --protect (or a Relay built by hand)
        if getattr(self, "psrc", None) is None:
            return None
        t = time.time() if t is None else t
        try:
            import gnss_transit_arcs

            bore = gnss_transit_arcs.boresight_at(t)
            if bore is None:
                self.rl(
                    "protect", "protect: no common boresight declared now", ERR_EVERY_S
                )
                self.protect_why = []
                return None
            listing = protect_sources.listing(
                t,
                protect_sources.boresight_enu(*bore),
                self.a.protect_cut_jy,
                self.psrc,
            )
        except Exception as e:  # noqa: BLE001 -- never let the list stop the lanes
            self.rl("protect", "protect: %s: %s" % (type(e).__name__, e), ERR_EVERY_S)
            self.protect_why = []
            return None
        self.protect_why = [w for _, w in listing]
        out = [it for items, _ in listing for it in items]
        names = sorted(w["name"] for items, w in listing if items)
        if names != self.protect_names:
            log(
                "protect: %s"
                % (
                    ", ".join(
                        "%s (%.0f Jy apparent)" % (w["name"], w["app_jy"])
                        for items, w in listing
                        if items
                    )
                    or "none listed"
                )
            )
            self.protect_names = names
        return out

    def make_model(self, t=None):
        """This cycle's "model" field, or None (left out) when there is no --model or the
        ephemeris failed."""
        if getattr(self, "msrc", None) is None:
            return None
        t = time.time() if t is None else t
        out, failed = [], 0
        for s in self.msrc:  # one source's failure leaves the others listed
            try:
                out.extend(model_sources.listing(t, [s]))
            except Exception as e:  # noqa: BLE001 -- never let the list stop the lanes
                failed += 1
                self.rl(
                    "model/" + s["name"],
                    "model %s: %s: %s" % (s["name"], type(e).__name__, e),
                    ERR_EVERY_S,
                )
        if failed == len(self.msrc):
            return None
        names = sorted(set(m["name"] for m in out if not m.get("decoy")))
        if names != self.model_names:
            log("model: %s" % (", ".join(names) or "none up"))
            self.model_names = names
        return out

    def gate_update(self, t=None):
        """The gated groups' decisions from this cycle's measurements."""
        t = time.time() if t is None else t
        for s in getattr(self, "msrc", None) or []:
            if "grp" not in s or s["grp"].gate is None:
                continue
            decide = s["grp"].gate["decide"]
            for key, on, med, reads in s["grp"].gate_update(self.model_stats, t):
                log(
                    "gate: %s %s%s (median track/decoy %.2f over %d reads)"
                    % (
                        key,
                        "on" if on else "off",
                        "" if decide else " (not deciding: projected anyway)",
                        med,
                        reads,
                    )
                )

    def gate_status(self):
        out = {}
        for s in getattr(self, "msrc", None) or []:
            if "grp" not in s or s["grp"].gate is None:
                continue
            g = s["grp"]
            for nm, on in sorted(g.on.items()):
                med, reads = g.score.get(nm, (None, 0))
                out["%s/%s" % (g.name, nm)] = {
                    "on": on,
                    "projected": on or not g.gate["decide"],
                    "ratio": None if med is None else round(med, 2),
                    "reads": reads,
                }
        return out

    def body_for(
        self, u, best, inst, bright=(), phase=None, keep=None, protect=None, model=None
    ):
        lanes = []
        for (tag, prn), (L, src) in sorted(best.items()):
            fids = []
            # A GPU's own lane reaches its targets through its own lane-transfer, unless it
            # was measured on a channel the GPU only serves.
            own = src is u and int(L["freq_id"]) in u.live
            if tag in self.table and not own and (keep is None or (tag, prn) in keep):
                fids += self.table[tag]
            if (tag, prn) in bright:
                fids += self.bright[tag]
            if not fids or not u.wants(fids):
                continue
            lanes.append(
                {
                    "id": "%s/%s" % (src.node, L["owner"]),
                    "f_src_hz": float(L["freq_id"]) * CH_MHZ * 1e6,
                    "t_utc": float(L.get("t_utc", 0.0)),
                    "los": [float(x) for x in L["los"]],
                    "los_rate": [float(x) for x in L["los_rate"]],
                    "coh": float(L["coh"]),
                    "power": float(L.get("power", 0.0)),
                    "fids": fids,
                    "q": [
                        [round(float(re_), 5), round(float(im), 5)]
                        for re_, im in L["q"]
                    ],
                }
            )
        body = {"t_utc": time.time(), "lanes": lanes}
        if inst is not None:
            body["inst_delay_ns"] = inst
        if phase is not None:
            body["inst_phase"] = phase
        if protect is not None and u.protect:
            body["protect"] = protect
        if model is not None and u.model:
            body["model"] = model_for(u, model)
        return body

    def cycle(self, post=True, t=None):
        """One cycle; the protected and modelled sources are placed at unix time t (now)."""
        t0 = time.monotonic()
        self.refresh_combs(t0)
        lanes_read = self.reads_lanes()
        if lanes_read:
            best, src_status, powers = self.collect()
        else:
            best, src_status, powers = {}, {}, {}
        bright = bright_lanes(best, powers, self.bright_db) if self.bright else set()
        inst = None
        if time.monotonic() - self.inst_t >= self.a.inst_period:
            self.inst_t = time.monotonic()
            replies = []
            for u, r in self.pool.map(
                self.get_inst, [u for u in self.units if u.source and u.inst_url]
            ):
                if isinstance(r, dict) and "error" in r:
                    self.rl(
                        ("inst", u.name),
                        "get_lane_inst %s: %s" % (u.inst_url, r["error"]),
                        ERR_EVERY_S,
                    )
                replies.append(r)
            self.inst, self.inst_n = pool_inst(replies)
            inst = self.inst
            if self.a.inst_phase:
                self.phase = self.read_phase()
                if self.phase_why:
                    self.rl(
                        "phase",
                        "no instrumental phase table: %s; protect and model go out empty"
                        % self.phase_why,
                        ERR_EVERY_S,
                    )
        t = time.time() if t is None else t
        self.protect = self.make_protect(t)
        self.gate_update(t)
        self.model = self.make_model(t)
        withheld = self.withhold()
        rx_status = {}
        if post:
            keep = self.nearest(best)
            jobs = [
                (
                    u,
                    self.body_for(
                        u,
                        best if self.lanes_for(u) else {},
                        inst,
                        bright,
                        self.phase_due(u),
                        keep,
                        self.protect,
                        self.model,
                    ),
                )
                for u in self.units
                if u.receiver
            ]
            for u, r in self.pool.map(lambda j: self.post(*j), jobs):
                body = next(b for v, b in jobs if v is u)
                n_sent = len(body["lanes"])
                if "error" not in r and "inst_phase" in body:
                    self.phase_sent[u.name] = (self.phase_key(), time.monotonic())
                if "error" in r:
                    rx_status[u.name] = {"error": r["error"], "sent": n_sent}
                    self.rl(
                        ("post", u.name),
                        "set_lanes %s: %s" % (u.name, r["error"]),
                        ERR_EVERY_S,
                    )
                else:
                    rx_status[u.name] = {"sent": n_sent, "ready": bool(r.get("ready"))}
                    if "model" in body:
                        self.model_reset[u.name] = True
                if not self.lanes_for(u):
                    rx_status[u.name]["plan"] = True
        status = {
            "t": time.time(),
            "cycle_s": round(time.monotonic() - t0, 3),
            "lanes_read": lanes_read,
            "sources": src_status,
            "lanes": [
                {
                    "tag": t,
                    "prn": p,
                    "from": src.name,
                    "coh": round(L["coh"], 3),
                    "freq_id": L["freq_id"],
                    "bright": (t, p) in bright,
                }
                for (t, p), (L, src) in sorted(best.items())
            ],
            "receivers": rx_status,
            "inst": {"instances": self.inst_n, "sent": inst is not None},
            "inst_phase": (
                None
                if self.phase is None
                else {
                    "made_frame0": self.phase.get("made_frame0"),
                    "knots": len(self.phase.get("fids", [])),
                    "why_none": self.phase_why,
                    "withheld": withheld,
                    **self.phase_info,
                }
            ),
            "protect": (
                None
                if getattr(self, "psrc", None) is None
                else {
                    # None: not made (left out); []: nothing listed (cleared)
                    "sent": self.protect and [p["name"] for p in self.protect],
                    "sources": self.protect_why,
                }
            ),
            "model": (
                None
                if getattr(self, "msrc", None) is None
                else sorted(
                    set(m["name"] for m in self.model or [] if not m.get("decoy"))
                )
            ),
            "gate": self.gate_status(),
        }
        return status

    def write_status(self, status):
        if not self.a.status:
            return
        os.makedirs(self.a.status, exist_ok=True)
        tmp = os.path.join(self.a.status, ".current.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(status, fh, indent=1)
        os.replace(tmp, os.path.join(self.a.status, "current.json"))

    def run(self):
        while True:
            t0 = time.monotonic()
            status = self.cycle(post=True)
            self.write_status(status)
            sent = [
                v.get("sent", 0)
                for v in status["receivers"].values()
                if "error" not in v
            ]
            if status["lanes_read"]:
                read = "sources %d ok / %d, %d lane(s) in %d band(s)" % (
                    sum("error" not in v for v in status["sources"].values()),
                    len(status["sources"]),
                    len(status["lanes"]),
                    len({l["tag"] for l in status["lanes"]}),
                )
            else:
                read = "get_lanes not read (every receiver takes the lane plan)"
            protect = (status["protect"] or {}).get("sent")
            self.rl(
                "cycle",
                "%s; posted to %d/%d receiver(s) (%s lanes each; protect %s, model %s),"
                " inst delays from %d instance(s); %.2f s"
                % (
                    read,
                    len(sent),
                    len(status["receivers"]),
                    ("%d-%d" % (min(sent), max(sent))) if sent else "-",
                    "-" if protect is None else len(protect),
                    "-" if status["model"] is None else len(status["model"]),
                    self.inst_n,
                    status["cycle_s"],
                ),
                LOG_EVERY_S,
            )
            if self.a.once:
                return
            time.sleep(max(0.05, self.a.period - (time.monotonic() - t0)))

    def show(self):
        self.cycle(post=False)
        best, sources, powers = self.collect()
        bright = bright_lanes(best, powers, self.bright_db) if self.bright else set()
        print("sources:")
        for name, v in sorted(sources.items()):
            print("  %-8s %s" % (name, v))
        print("lanes (%d):" % len(best))
        for (tag, prn), (L, src) in sorted(best.items()):
            print(
                "  %-6s %3d  from %-8s coh %.3f  freq_id %d%s"
                % (
                    tag,
                    prn,
                    src.name,
                    L["coh"],
                    L["freq_id"],
                    "  BRIGHT" if (tag, prn) in bright else "",
                )
            )
        print("receivers:")
        for u in self.units:
            if not u.receiver:
                continue
            body = self.body_for(u, best, None, bright, keep=self.nearest(best))
            print(
                "  %-8s %2d lane(s)%s: %s"
                % (
                    u.name,
                    len(body["lanes"]),
                    "" if self.lanes_for(u) else " (takes the lane plan: not posted)",
                    ", ".join(l["id"].split("/")[-1] for l in body["lanes"]),
                )
            )
        print(
            "inst delays: %d warm instance(s), %s"
            % (self.inst_n, "pooled" if self.inst else "none")
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=["run", "show"])
    ap.add_argument("--period", type=float, default=1.0, help="s between cycles (1.0)")
    ap.add_argument(
        "--inst-period", type=float, default=10.0, help="s between delay polls (10)"
    )
    ap.add_argument("--timeout", type=float, default=0.8, help="s per request (0.8)")
    ap.add_argument(
        "--to",
        dest="only_to",
        help="receivers: NODE,NODE (default every fleet_lanes GPU)",
    )
    ap.add_argument(
        "--from",
        dest="only_from",
        help="sources: NODE,NODE (default every projecting GPU)",
    )
    ap.add_argument(
        "--inst-phase",
        default="",
        help="instrumental phase table to send along (inst_phase_table.py; default none)",
    )
    ap.add_argument("--steps", default=fengine_steps.TABLE, help="the step table")
    ap.add_argument(
        "--frame0", default=inst_phase_table.FRAME0, help="the F-engine starts"
    )
    ap.add_argument(
        "--protect",
        action="store_true",
        help="send the protected sources (protect_sources.py) to lane_protect GPUs",
    )
    ap.add_argument(
        "--protect-cut-jy",
        type=float,
        default=protect_sources.CUT_JY,
        help="list a source while its apparent flux reaches this (default %(default)s Jy)",
    )
    ap.add_argument(
        "--protect-sources",
        default="",
        help="JSON source list in protect_sources.SOURCES's form (default the built-in five)",
    )
    ap.add_argument(
        "--model",
        default="",
        help="JSON list of emitters no chain tracks (model_sources.py), posted to lane_model GPUs",
    )
    ap.add_argument(
        "--lanes-to-planned",
        action="store_true",
        help="post lanes also to the GPUs that take the gather's lane plan (lane_plan_buf), "
        "which do not use them",
    )
    ap.add_argument("--status", help="directory for current.json")
    ap.add_argument("--once", action="store_true", help="run: one cycle")
    ap.add_argument(
        "--root",
        default=K,
        help="the checkout whose config/ and config/generated/ to read",
    )
    a = ap.parse_args()
    # Each node on its node-addrs address (gnss_broker/transport.py).
    with open(os.path.join(a.root, "config", "gnss_chains_chord.yaml")) as f:
        transport.install_dns_cache(transport.node_addrs(yaml.safe_load(f)))
    r = Relay(a)
    if a.mode == "show":
        r.show()
    else:
        r.run()


if __name__ == "__main__":
    main()
