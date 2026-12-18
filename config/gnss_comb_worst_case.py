"""--comb-worst-case: one node config whatever comb each GPU holds.

A GPU's comb (its freq_id mod 16, config/chord_gnss_node.yaml gpu_offsets_mod16) sets, for every
chain on it, which channels it despreads and so how many, and with that every frame size, record
layout and tap list the generator derives, and whether a narrow chain (L1 C/A, SBAS L1, L2C) is
built on that GPU at all. A rewiring at the F-engine moves the combs, so a config sized for one
comb is wrong after it.

With the flag the generator renders the node once per comb residue on each GPU (all 16, not just
the site's current combs) and composes one config from the renders (compose()):

  * every chain on every GPU: the chains a residue leaves out come from the renders that build
    them, with their cores from a render that builds every chain on both GPUs (the skeleton);
  * every comb-dependent count, byte size, frame size, depth and pacing at its maximum over the
    residues (MAX_KEYS, the frame_size expressions);
  * every channel list as the full band: freq_id lists as the union over the residues, and the
    lists that index the GPU's frame (LOCAL_KEYS) as the freq_ids those indices hold, so a list
    no longer names a local index. Which of them a GPU holds is found at run time;
  * the DTV subtraction's per-channel table as the union over the residues;
  * the layouts rebuilt from the per-chain maxima (recompute_layouts): each chain's gnss_row
    (fg_offset, ctl_offset, lane_base) and rec_row (offset, bytes, n_chan = max_chan), the
    half's fg_total, the rows' tiles and control frames and the record frame;
  * per chain, the knobs the run-time discovery reads: band_freq_ids (the chain's channels over
    the whole band) and max_chan (its most channels on one GPU over the 16 residues);
  * the mirror row (--mirror-relay, the generator's mirror_form) given by its band like a
    chain's: its gnss_rows entry, and the copies of it its cudaGnssMirrorInject command and
    GnssMirrorLanes stage carry, are the rebuilt row (channels the band's freq_ids, max_chan its
    most on one GPU); GnssMirrorLanes gets band_freq_ids and the half's fg_total, and the
    command's gnss_synth_channels (with _max) is the correlator's gnss_local_channels.

The output is the same for any comb (config/test_gen_chord_gnss_config.py checks it), so every
node's config differs from another's only in what names the node (its name, its ports).
"""
import copy
import re

from gnss_record_layout import rec_offsets

#: Count, byte and rate leaves taken at their maximum over the residues.
MAX_KEYS = {
    "n_chan",
    "n_channels",
    "bytes",
    "ctl_bytes",
    "frame_size",
    "num_frames",
    "max_pacing_rate_mbps",
    "num_local_freq",
}
#: Lists of local frame indices (positions in the GPU's comb): each becomes the freq_ids its
#: indices hold, unioned over the residues.
LOCAL_KEYS = {
    "chan_ids",
    "band_power_chans",
    "gnss_local_channels",
    "gnss_synth_channels",
    "beam_local_channels",
    "dtv_local_channels",
    "channels",
}
#: Lists of freq_ids: the union over the residues.
FID_KEYS = {
    "channel_ids",
    "beam_freq_ids",
    "lane_transfer_freq_ids",
    "lane_transfer_prn_freq_ids",
    "lane_serve_freq_ids",
    "freq_ids",
    "dtv_freq_ids",
}
#: The DTV subtraction's per-channel table: parallel lists keyed by dtv_freq_ids.
DTV_TABLE = ("dtv_freq_ids", "dtv_local_channels", "dtv_sources", "dtv_n_lag", "dtv_lag_min")
#: Layout leaves rebuilt after the merge (recompute_layouts), never maxed.
RECOMPUTED = {"offset", "fg_offset", "ctl_offset", "lane_base", "fg_total", "row"}
#: List-of-dict items are matched across renders by the first of these keys they carry.
ITEM_IDS = ("gnss_row", "gpu_mem", "out_buf", "rows", "name")
_SIZE_EXPR = re.compile(r"^samples_per_data_set \* (\d+) \* (\d+)$")


def gpu_of_path(path):
    """The GPU (0/1) a config path belongs to, or None for a node-wide one."""
    for p in path:
        m = re.match(r"(?:gnss|proj_|gpu_)([01])(?:_|$)", str(p))
        if m:
            return int(m.group(1))
    return None


def first_of_residue(cfg, r):
    """The comb's first science-band freq_id for residue r (gpu_of_channel's local index 0)."""
    lo = int(cfg["science_band"]["min_freq_id"])
    return lo + (r - lo) % 16


class Composer:
    """compose() over the renders: renders[i] is a parsed config, residues[i] its [gpu0, gpu1]
    combs; renders[skel] builds every chain on both GPUs."""

    def __init__(self, cfg, renders, residues, skel, dual_synth_lanes, lane_step):
        self.cfg, self.renders, self.residues, self.skel = cfg, renders, residues, skel
        self.dual_synth_lanes, self.lane_step = dual_synth_lanes, lane_step
        # Leaves that differ by comb and were taken from the skeleton (none expected but cores).
        self.kept = set()
        # {path: the most entries a list now over the whole band had in one render}
        self.maxlen = {}

    def to_fids(self, i, path, idx):
        g = gpu_of_path(path)
        if g is None:
            raise SystemExit(
                "--comb-worst-case: local channel list %s belongs to no GPU" % "/".join(map(str, path))
            )
        f0 = first_of_residue(self.cfg, self.residues[i][g])
        return [f0 + 16 * int(x) for x in idx]

    def merge(self, path, items):
        """items: [(render index, value)], the skeleton's first when it has the path."""
        vals = [v for _, v in items]
        if all(v == vals[0] for v in vals[1:]):
            return copy.deepcopy(vals[0])
        key = str(path[-1]) if path else ""
        if all(isinstance(v, dict) for v in vals):
            return self.merge_dict(path, items)
        if all(isinstance(v, list) for v in vals):
            if key in LOCAL_KEYS or re.match(r"gather_.*_channels$", key):
                self.maxlen[path] = max(len(v) for v in vals)
                return sorted({f for i, v in items for f in self.to_fids(i, path, v)})
            if key in FID_KEYS:
                self.maxlen[path] = max(len(v) for v in vals)
                return sorted({int(f) for _, v in items for f in v})
            if all(isinstance(x, dict) for v in vals for x in v):
                return self.merge_items(path, items)
        if key in MAX_KEYS:
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                return max(vals)
            if key == "frame_size" and all(isinstance(v, str) and _SIZE_EXPR.match(v) for v in vals):
                ms = [_SIZE_EXPR.match(v) for v in vals]
                if len({m.group(2) for m in ms}) == 1:
                    n = max(int(m.group(1)) for m in ms)
                    return "samples_per_data_set * %d * %s" % (n, ms[0].group(2))
        if key not in RECOMPUTED:
            self.kept.add("/".join(re.sub(r"^gnss[01]_", "gnss<g>_", str(p)) for p in path))
        return copy.deepcopy(vals[0])

    def merge_dict(self, path, items):
        out = {}
        if any(DTV_TABLE[0] in v for _, v in items):
            out.update(self.merge_dtv(path, items))
        keys = []
        for _, v in items:
            keys += [k for k in v if k not in keys and k not in out]
        for k in keys:
            out[k] = self.merge(path + (k,), [(i, v[k]) for i, v in items if k in v])
            # Beside a list now over the whole band, the most entries it had on one GPU: what
            # a stage sizes by. A chain's channel lists have max_chan (recompute_layouts).
            if path + (k,) in self.maxlen and k not in ("channel_ids", "channels"):
                out[k + "_max"] = self.maxlen[path + (k,)]
        return out

    def merge_dtv(self, path, items):
        table = {}
        for i, v in items:
            if DTV_TABLE[0] not in v:
                continue
            for j, f in enumerate(v["dtv_freq_ids"]):
                row = tuple(v[k][j] for k in DTV_TABLE[2:])
                if table.setdefault(int(f), row) != row:
                    raise SystemExit(
                        "--comb-worst-case: %s: freq_id %d takes two DTV settings %s, %s"
                        % ("/".join(map(str, path)), f, table[int(f)], row)
                    )
        fids = sorted(table)
        out = {"dtv_freq_ids": fids, "dtv_local_channels": list(fids)}
        out["dtv_freq_ids_max"] = max(len(v["dtv_freq_ids"]) for _, v in items if DTV_TABLE[0] in v)
        for n, k in enumerate(DTV_TABLE[2:]):
            out[k] = [table[f][n] for f in fids]
        return out

    @staticmethod
    def item_id(x):
        for k in ITEM_IDS:
            if k in x:
                v = x[k]
                # A command carrying its row whole (cudaGnssMirrorInject) is that row's on every
                # comb, whatever channels the row holds on one.
                if isinstance(v, dict) and "name" in v:
                    v = v["name"]
                return (k, repr(v))
        return None

    def merge_items(self, path, items):
        """A list of dicts, items matched by item_id, in the skeleton's order (an item the
        skeleton lacks goes after its predecessor in the render that has it)."""
        ids = [[self.item_id(x) for x in v] for _, v in items]
        if any(None in l or len(set(l)) != len(l) for l in ids):
            if len({len(v) for _, v in items}) != 1:
                raise SystemExit(
                    "--comb-worst-case: %s: lists of differing length with no item key"
                    % "/".join(map(str, path))
                )
            return [
                self.merge(path + (n,), [(i, v[n]) for i, v in items])
                for n in range(len(items[0][1]))
            ]
        order = list(ids[0])
        for l in ids[1:]:
            for n, k in enumerate(l):
                if k not in order:
                    order.insert(order.index(l[n - 1]) + 1 if n else 0, k)
        out = []
        for n, k in enumerate(order):
            have = [(i, v[l.index(k)]) for (i, v), l in zip(items, ids) if k in l]
            out.append(self.merge(path + (n,), have))
        return out

    def compose(self):
        r = self.renders
        order = [self.skel] + [i for i in range(len(r)) if i != self.skel]
        out = self.merge((), [(i, r[i]) for i in order])
        self.recompute_layouts(out)
        return out

    # ---- layouts ----------------------------------------------------------------------------
    def max_chan(self):
        """{row key gnss<g>_<tag>: its most channels on the GPU over the residues}."""
        out = {}
        for c in self.renders:
            for g in (0, 1):
                for k, row in (c.get("gnss%d_records" % g, {}).get("chains") or {}).items():
                    out[k] = max(out.get(k, 0), len(row.get("channel_ids") or []))
                for k, v in c.items():
                    m = re.match(r"(gnss%d_.+)_n2assemble$" % g, k)
                    if m and isinstance(v, dict) and "channel_ids" in v:
                        out[m.group(1)] = max(out.get(m.group(1), 0), len(v["channel_ids"]))
        # A row that is no chain's (the mirror row): its most channels in the half's gnss_rows.
        rows = {}
        for c in self.renders:
            for g in (0, 1):
                for row in (c.get("gnss%d_n2dual" % g) or {}).get("gnss_rows") or []:
                    rows[row["name"]] = max(rows.get(row["name"], 0), len(row["channels"]))
        for k, n in rows.items():
            out.setdefault(k, n)
        return out

    @staticmethod
    def _walk(x):
        """Every dict in x, x's own first."""
        if isinstance(x, dict):
            yield x
            for v in x.values():
                yield from Composer._walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from Composer._walk(v)

    def recompute_layouts(self, out):
        mc = self.max_chan()
        skel = self.renders[self.skel]
        for g in (0, 1):
            # Every chains row that lists channels: band_freq_ids and max_chan beside them.
            for blk in out.values():
                if not isinstance(blk, dict) or not isinstance(blk.get("chains"), dict):
                    continue
                for k, row in blk["chains"].items():
                    if k in mc and isinstance(row, dict) and "channel_ids" in row:
                        row["band_freq_ids"] = list(row["channel_ids"])
                        row["max_chan"] = mc[k]
            dual = out.get("gnss%d_n2dual" % g) or {}
            rows = dual.get("gnss_rows")
            if rows:
                fg = ctl = 0
                placed = []
                for n, row in enumerate(rows):
                    row["row"], row["fg_offset"], row["ctl_offset"] = n, fg, ctl
                    row["max_chan"] = mc[row["name"]]
                    fg += row["max_chan"]
                    ctl += row["ctl_bytes"]
                    # Lanes as merge_n2dual_gpu assigns them, on the chains' channels over the
                    # whole band: two chains that share a channel on any comb get disjoint
                    # ranges, so the assignment holds on every comb.
                    chans = set(row["channels"])
                    base = 0
                    while any(
                        q_ch & chans
                        and q["lane_base"] < base + row["lanes"]
                        and base < q["lane_base"] + q["lanes"]
                        for q, q_ch in placed
                    ):
                        base += self.lane_step
                    row["lane_base"] = base
                    placed.append((row, chans))
                used = max(q["lane_base"] + q["lanes"] for q, _ in placed)
                if used > self.dual_synth_lanes:
                    raise SystemExit(
                        "--comb-worst-case: gnss%d's chains need %d synth lanes on the whole "
                        "band, the dual correlator has %d: no lane assignment holds on every "
                        "comb" % (g, used, self.dual_synth_lanes)
                    )
                sk_rows = skel["gnss%d_n2dual" % g]["gnss_rows"]
                sk_fg = sum(len(x["channels"]) for x in sk_rows)
                per_chan = skel["gnss%d_rows_tiles_buf" % g]["frame_size"] // sk_fg
                out["gnss%d_rows_tiles_buf" % g]["frame_size"] = per_chan * fg
                out["gnss%d_rows_ctl_buf" % g]["frame_size"] = ctl
                by_name = {x["name"]: x for x in rows}
                rec = out.get("gnss%d_records" % g, {}).get("chains") or {}
                for k, a in rec.items():
                    if k in by_name:
                        a["gnss_row"] = copy.deepcopy(by_name[k])
                        a["fg_total"] = fg
                # Whatever carries a row of the half whole (the mirror row's
                # cudaGnssMirrorInject and GnssMirrorLanes): the rebuilt row; a stage on the
                # half's tiles: its fg_total; GnssMirrorLanes: the row's band.
                tiles = "gnss%d_rows_tiles_buf" % g
                for d in self._walk(out):
                    r = d.get("gnss_row")
                    if isinstance(r, dict) and r.get("name") in by_name:
                        d["gnss_row"] = copy.deepcopy(by_name[r["name"]])
                        if d.get("tiles_buf") == tiles and "fg_total" in d:
                            d["fg_total"] = fg
                        if d.get("kotekan_stage") == "GnssMirrorLanes":
                            d["band_freq_ids"] = list(d["gnss_row"]["channels"])
            # The half's record buffer: each row at its maximum, in gnss_rows order.
            rb = out.get("gnss%d_rec_buf" % g)
            hosts = [
                out.get("gnss%d_%s" % (g, h), {}).get("chains") or {}
                for h in ("records", "combine", "telem")
            ]
            if rb and rows:
                names = [x["name"] for x in rows]
                by = {}
                for h in hosts:
                    for k, a in h.items():
                        if "rec_row" in a:
                            by.setdefault(k, a["rec_row"])
                # The mirror row has no record row.
                names = [k for k in names if k in by]
                rr = [by[k] for k in names]
                for k, x in zip(names, rr):
                    x["n_chan"] = mc[k] if x["n_chan"] else 0
                offs, frame = rec_offsets([x["bytes"] for x in rr])
                for k, x, o in zip(names, rr, offs):
                    x["offset"] = o
                    for h in hosts:
                        if k in h and "rec_row" in h[k]:
                            h[k]["rec_row"] = dict(x)
                rb["frame_size"] = frame
