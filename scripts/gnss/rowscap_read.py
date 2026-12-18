#!/usr/bin/env python3
"""Read a --rows-capture: a GPU half's shared tiles and control-block arrays, gated together.

    rowscap_read.py DIR --node cx43 --gpu 0 --config chord_gnss_cx43_multi.yaml --chain gps_l5 \\
        [--files 0:10] [--out gps_l5.npz]
    rowscap_read.py DIR --node cx43 --gpu 0 --config ... --info

DIR holds the two rawFileWrite series of gnss<g>_rowscap_gate (config/gen_chord_gnss_config.py
--rows-capture), <node>_gnss<g>_rowstiles_NNNNNNN.raw and <node>_gnss<g>_rowsctl_NNNNNNN.raw,
frame for frame: [u32 metadata size][metadata][frame] each. The config is the node's generated
config AS IT RAN (snapshot it with the files): its gnss_rows list (lib/stages/gnss/gnssGpuRows.hpp)
says where each chain's channels sit on the tiles' channel axis (fg_offset) and where its control
block sits in the control array (ctl_offset, ctl_bytes).

A tiles frame is [n_rec][Fg_total][n_tile][16][16][2] int32, the antenna x replica correlations
of one 10.49 ms record per comb channel: lane L = lanes_per_slot * slot + k of a chain (k 0 = P,
1 = P_HEAD under two lanes) against antenna e is tile ((128 + L) / 16 - 8) * nlive16 + e / 16, cell
[(128 + L) % 16, e % 16] (gnssEplAssemble.cpp). A chain's control block is viscap_read.py's
(FrameHdr | winstart | PrnCtl | energy).

--out writes, for the chain's slots that ran at any record of the files read:
    row[R, chan, slot, elem] complex64   the P lane, raw tile units, V = synth * conj(antenna)
    t_utc[R]            the record's first sample, utc0 + winstart / sample_rate
    winstart[R]         its absolute F-engine sample
    prn[R, slot], run[R, slot], f_nco, fcar, cp_seed[R, slot]
    slot[slot]          the slot index of each kept column
    freq_id[chan]       absolute channel ids (the row's channel_ids), elem[elem] = 0..n_live-1
A band row (one with max_chan, gen_chord_gnss_config.py --comb-worst-case) holds max_chan places
on the channel axis, of which the first n, the control block's n_chan, carry the channels its
comb has, ascending by freq_id; its channels list the whole band, so --comb (freq_id % 16 of
the GPU's channels) names them, and without it freq_id is -1. A row with no channel on the comb
has nothing to read.
R counts records (4 per frame). viscap_read.decode() does the tile arithmetic; this adds the
shared arrays' addressing.
"""
import argparse
import glob
import os
import struct
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import viscap_read as V  # noqa: E402

SAMPLE_RATE = 3.2e9
NUM_ELEMENTS = 128


def find_rows(cfg, gpu):
    """(gnss_rows list, tiles frame bytes, ctl frame bytes) of a GPU half."""
    dual = cfg["gnss%d_n2dual" % gpu]
    rows = dual["gnss_rows"]
    tb = cfg["gnss%d_rows_tiles_buf" % gpu]["frame_size"]
    cb = cfg["gnss%d_rows_ctl_buf" % gpu]["frame_size"]
    return rows, int(tb), int(cb)


def channel_ids(cfg, row_name):
    """The absolute freq_ids of a row's channels, in its order: the channel_ids its injector
    carries (searched for, since the hosted forms move it)."""
    hit = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("gnss_row") == row_name and "channel_ids" in x:
                hit.append(x["channel_ids"])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(cfg)
    if not hit:
        sys.exit(
            "no injector row with gnss_row %s and channel_ids in the config" % row_name
        )
    return np.array(hit[0], np.int64)


def width(row):
    """A row's places on the tiles' channel axis: max_chan for a band row, else its channels."""
    return int(row.get("max_chan", len(row["channels"])))


def band_channels(row, comb):
    """The freq_ids a band row's comb carries, in plan_row order; None without a comb."""
    if comb is None:
        return None
    return sorted(int(c) for c in row["channels"] if int(c) % 16 == comb)


def frames_of(path, frame_bytes):
    """Yield the frames of one rawFileWrite file as memoryviews."""
    data = np.memmap(path, np.uint8, "r")
    off = 0
    while off + 4 <= len(data):
        (ms,) = struct.unpack_from("<I", data, off)
        off += 4 + ms
        if off + frame_bytes > len(data):
            print("  %s: truncated frame at %d" % (path, off), file=sys.stderr)
            return
        yield data[off : off + frame_bytes]
        off += frame_bytes


def series(d, node, gpu, kind):
    return sorted(glob.glob(os.path.join(d, "%s_gnss%d_%s_*.raw" % (node, gpu, kind))))


def read_chain(d, node, gpu, cfg, chain, files=None, max_frames=0, comb=None):
    """The chain's decoded records over a slice of the files: viscap_read.decode()'s dict plus
    freq_id, utc0, lanes. comb names a band row's channels (module note)."""
    rows, tb, cb = find_rows(cfg, gpu)
    sel = [r for r in rows if r["chain"] == chain or r["name"] == chain]
    if not sel:
        sys.exit(
            "chain %s is not a row of gnss%d (%s)"
            % (chain, gpu, ", ".join(r["chain"] for r in rows))
        )
    r = sel[0]
    fg_total = sum(width(x) for x in rows)
    band = "max_chan" in r
    n_chan, fg0 = None if band else len(r["channels"]), int(r["fg_offset"])
    tiles_f, ctl_f = series(d, node, gpu, "rowstiles"), series(d, node, gpu, "rowsctl")
    if files is not None:
        tiles_f, ctl_f = tiles_f[files], ctl_f[files]
    if not tiles_f or len(tiles_f) != len(ctl_f):
        sys.exit("%d tiles files, %d ctl files in %s" % (len(tiles_f), len(ctl_f), d))
    frames, utc0 = [], None
    n_tile = None
    for tp, cp in zip(tiles_f, ctl_f):
        for tbuf, cbuf in zip(frames_of(tp, tb), frames_of(cp, cb)):
            blk = np.asarray(
                cbuf[int(r["ctl_offset"]) : int(r["ctl_offset"]) + int(r["ctl_bytes"])]
            )
            h, win, ctl, energy = V.decode_ctl(blk.tobytes())
            n_rec = int(h["n_rec"])
            if n_chan is None:
                n_chan = int(h["n_chan"])
                if n_chan == 0:
                    sys.exit(
                        "%s has no channel on this comb: nothing to read" % r["name"]
                    )
                if n_chan > width(r):
                    sys.exit(
                        "control block of %s says %d channels, more than its max_chan %d"
                        % (r["name"], n_chan, width(r))
                    )
            if int(h["n_chan"]) != n_chan or int(h["n_prn"]) != int(r["n_prn"]):
                sys.exit(
                    "control block of %s says %d channels, %d slots; the config %d, %d"
                    % (
                        r["name"],
                        int(h["n_chan"]),
                        int(h["n_prn"]),
                        n_chan,
                        int(r["n_prn"]),
                    )
                )
            if n_tile is None:
                n_tile = tb // (n_rec * fg_total * 16 * 16 * 2 * 4)
                if n_rec * fg_total * n_tile * 2048 != tb:
                    sys.exit(
                        "tiles frame of %d bytes is not %d records x %d channels of whole tiles"
                        % (tb, n_rec, fg_total)
                    )
                utc0 = float(h["utc0"])
            t = np.frombuffer(tbuf, "<i4").reshape(n_rec, fg_total, n_tile, 16, 16, 2)[
                :, fg0 : fg0 + n_chan
            ]
            frames.append(
                (h, win[:n_rec].copy(), ctl[:n_rec].copy(), energy, np.array(t))
            )
            if max_frames and len(frames) >= max_frames:
                break
        if max_frames and len(frames) >= max_frames:
            break
    if not frames:
        sys.exit("no frames")
    lanes = V.lanes_per_slot_of(frames[0][0])
    # Every row gathers the same tiles per channel: its `lanes` synth lanes (not lanes per slot x
    # its slots) against the live antenna columns.
    nlive16 = n_tile // (int(r["lanes"]) // 16)
    with np.errstate(
        divide="ignore", invalid="ignore"
    ):  # the quantiser scale of an idle slot
        out = V.decode(frames, nlive16 * 16, 2048, False, False, int(r["lanes"]), 0)
    if not band:
        out["freq_id"] = channel_ids(cfg, r["name"])
    else:
        fids = band_channels(r, comb)
        if fids is not None and len(fids) != n_chan:
            sys.exit(
                "comb %d gives %s %d channels, its control block %d"
                % (comb, r["name"], len(fids), n_chan)
            )
        out["freq_id"] = np.array(fids if fids is not None else [-1] * n_chan, np.int64)
    out["utc0"], out["lanes"] = utc0, lanes
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dir")
    ap.add_argument("--node", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--config", required=True, help="the node's generated config as it ran"
    )
    ap.add_argument("--chain", default="gps_l5")
    ap.add_argument(
        "--files", default="", help="a:b slice of the file series (default all)"
    )
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument(
        "--comb",
        type=int,
        default=None,
        help="freq_id %% 16 of the GPU's channels: names a band row's channels",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--info",
        action="store_true",
        help="list the rows and the files, decode nothing",
    )
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    rows, tb, cb = find_rows(cfg, a.gpu)
    if a.info:
        tf, cf = (
            series(a.dir, a.node, a.gpu, "rowstiles"),
            series(a.dir, a.node, a.gpu, "rowsctl"),
        )
        print(
            "gnss%d: tiles frame %d B, ctl frame %d B; %d tiles files, %d ctl files"
            % (a.gpu, tb, cb, len(tf), len(cf))
        )
        for r in rows:
            print(
                "  row %2d %-12s chain_id %3d  %d channels at %3d  %d slots  ctl at %d"
                % (
                    r["row"],
                    r["chain"],
                    r["chain_id"],
                    width(r),
                    r["fg_offset"],
                    r["n_prn"],
                    r["ctl_offset"],
                )
            )
        return
    sl = None
    if a.files:
        lo, hi = (int(x) if x else None for x in a.files.split(":"))
        sl = slice(lo, hi)
    o = read_chain(a.dir, a.node, a.gpu, cfg, a.chain, sl, a.max_frames, a.comb)
    run = o["run"].astype(bool)
    keep = np.where(run.any(0))[0]
    row = o["vis_mixed"][:, :, keep, 1, :].astype(np.complex64)  # row 1 = the P lane
    t_utc = o["utc0"] + o["winstart"].astype(np.float64) / SAMPLE_RATE
    print(
        "%s gnss%d %s: %d records (%.1f s), %d channels, slots running %s, PRNs %s, %d antennas"
        % (
            a.node,
            a.gpu,
            a.chain,
            len(t_utc),
            t_utc[-1] - t_utc[0],
            row.shape[1],
            keep.tolist(),
            sorted({int(p) for p in o["prn"][:, keep][run[:, keep]]}),
            row.shape[-1],
        )
    )
    if a.out:
        np.savez(
            a.out,
            row=row,
            t_utc=t_utc,
            winstart=o["winstart"],
            prn=o["prn"][:, keep],
            run=run[:, keep],
            f_nco=o["f_nco"][:, keep],
            fcar=o["fcar"][:, keep],
            cp_seed=o["cp_seed"][:, keep],
            slot=keep,
            freq_id=o["freq_id"],
            elem=np.arange(row.shape[-1]),
        )
        print("wrote", a.out)


if __name__ == "__main__":
    main()
