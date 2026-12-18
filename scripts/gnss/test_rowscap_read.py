#!/usr/bin/env python3
"""rowscap_read.py against a synthetic capture: values planted at the offsets the node's
assembler reads (gnssEplAssemble.cpp: slice(r, c) + mix_k * 512 + 32 * ilo + 2 * jlo) come back
at their (record, channel, slot, antenna), for a row that is not the first on either array.

    python3 scripts/gnss/test_rowscap_read.py
"""
import os
import struct
import sys
import tempfile

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rowscap_read as R  # noqa: E402
import viscap_read as V  # noqa: E402

N_REC, N_PRN, LANES, NLIVE16 = 4, 32, 2, 8
N_TILE = (LANES * N_PRN // 16) * NLIVE16


def check(ok, what):
    print("  [%s] %s" % ("ok" if ok else "FAIL", what))
    if not ok:
        raise SystemExit(1)


def config():
    rows, fg, ctl = [], 0, 0
    for i, (chain, nch) in enumerate((("gps_l5", 7), ("gal_e5a", 7), ("bds_b2a", 6))):
        cb = V.ctl_frame_bytes(N_PRN, nch)
        rows.append(
            dict(
                name="gnss0_" + chain,
                chain=chain,
                chain_id=i + 1,
                row=i,
                channels=list(range(nch)),
                lane_base=64 * i,
                lanes=64,
                fg_offset=fg,
                ctl_offset=ctl,
                ctl_bytes=cb,
                n_prn=N_PRN,
            )
        )
        fg += nch
        ctl += cb
    cfg = {
        "gnss0_n2dual": {"gnss_rows": rows},
        "gnss0_rows_tiles_buf": {"frame_size": N_REC * fg * N_TILE * 2048},
        "gnss0_rows_ctl_buf": {"frame_size": ctl},
        "gnss0_inject": {
            "chains": {
                r["name"]: {
                    "gnss_row": r["name"],
                    "channel_ids": [6000 + 10 * r["row"] + k for k in r["channels"]],
                }
                for r in rows
            }
        },
    }
    return cfg, rows, fg


def ctl_block(row, seq0, slots, nch=None):
    """One row's control block: slots {slot: prn} run in every record; nch channels, by
    default the row's."""
    if nch is None:
        nch = len(row["channels"])
    b = bytearray(row["ctl_bytes"])
    h = np.zeros(1, V.HDR)
    h["n_rec"], h["n_prn"], h["n_chan"], h["seq0"], h["utc0"], h["lanes_per_slot"] = (
        N_REC,
        N_PRN,
        nch,
        seq0,
        1.7e9,
        LANES,
    )
    b[:48] = h.tobytes()
    b[48 : 48 + 8 * V.MAX_REC] = (
        seq0 + np.arange(V.MAX_REC, dtype="<i8") * 2048 * 16384
    ).tobytes()
    c = np.zeros((V.MAX_REC, N_PRN), V.PRNCTL)
    for s, prn in slots.items():
        c[:, s]["run"], c[:, s]["prn"], c[:, s]["job0"] = 1, prn, 4 * s
    b[48 + 8 * V.MAX_REC : 48 + 8 * V.MAX_REC + c.nbytes] = c.tobytes()
    return bytes(b)


def test_planted_values():
    cfg, rows, fg = config()
    row = rows[1]  # gal_e5a: fg_offset 7, a control block after gps_l5's
    plants = [
        (0, 0, 3, 0),
        (1, 2, 3, 17),
        (3, 6, 20, 127),
        (2, 4, 20, 64),
    ]  # (rec, chan, slot, antenna)
    with tempfile.TemporaryDirectory() as d:
        tiles = np.zeros((2, N_REC, fg, N_TILE, 16, 16, 2), "<i4")
        want = {}
        for f in range(2):
            for k, (r, c, s, e) in enumerate(plants):
                gi = R.NUM_ELEMENTS + LANES * s + 0  # the P lane
                mix_k = ((gi >> 4) - R.NUM_ELEMENTS // 16) * NLIVE16 + (e >> 4)
                flat = tiles[f, r, row["fg_offset"] + c].reshape(-1)
                off = mix_k * 512 + 32 * (gi & 15) + 2 * (e & 15)
                flat[off], flat[off + 1] = (
                    1000 * f + 10 * k + 1,
                    -(1000 * f + 10 * k + 2),
                )
                want[(f * N_REC + r, c, s, e)] = complex(flat[off], flat[off + 1])
        with open(
            os.path.join(d, "cxNN_gnss0_rowstiles_0000000.raw"), "wb"
        ) as ft, open(os.path.join(d, "cxNN_gnss0_rowsctl_0000000.raw"), "wb") as fc:
            for f in range(2):
                seq0 = 10 ** 12 + f * 8192 * 16384
                ft.write(struct.pack("<I", 0) + tiles[f].tobytes())
                fc.write(
                    struct.pack("<I", 8)
                    + b"metadata"
                    + b"".join(
                        ctl_block(x, seq0, {3: 11, 20: 30} if x is row else {0: 5})
                        for x in rows
                    )
                )
        o = R.read_chain(d, "cxNN", 0, cfg, "gal_e5a")
    vm = o["vis_mixed"]
    check(
        vm.shape == (2 * N_REC, 7, N_PRN, 4, 128),
        "vis_mixed is [records, channels, slots, rows, antennas] (%s)" % (vm.shape,),
    )
    check(
        all(vm[R_, c, s, 1, e] == v for (R_, c, s, e), v in want.items()),
        "every planted P-lane value is where it was put",
    )
    check(
        np.count_nonzero(vm[:, :, :, 1, :]) == len(want),
        "and nothing else is set on the P lane",
    )
    check(
        o["freq_id"].tolist() == [6010 + k for k in range(7)],
        "the channels are the row's own channel_ids",
    )
    check(
        set(np.unique(o["prn"][o["run"].astype(bool)]).tolist()) == {11, 30},
        "the slot -> PRN map is this row's control block",
    )
    check(
        np.all(np.diff(o["winstart"]) == 2048 * 16384),
        "records step 2048 hops through both frames",
    )


BAND = list(range(6000, 6090))  # comb 3 carries 6003 .. 6083: 6 of max_chan 7


def band_config():
    """Band rows (--comb-worst-case): channels the whole band, max_chan places each."""
    rows, ctl = [], 0
    for i, chain in enumerate(("gps_l5", "gal_e5a", "bds_b2a")):
        cb = V.ctl_frame_bytes(N_PRN, 7)
        rows.append(
            dict(
                name="gnss0_" + chain,
                chain=chain,
                chain_id=i + 1,
                row=i,
                channels=BAND,
                max_chan=7,
                lane_base=64 * i,
                lanes=64,
                fg_offset=7 * i,
                ctl_offset=ctl,
                ctl_bytes=cb,
                n_prn=N_PRN,
            )
        )
        ctl += cb
    cfg = {
        "gnss0_n2dual": {"gnss_rows": rows},
        "gnss0_rows_tiles_buf": {"frame_size": N_REC * 21 * N_TILE * 2048},
        "gnss0_rows_ctl_buf": {"frame_size": ctl},
    }
    return cfg, rows


def test_band_rows():
    cfg, rows = band_config()
    row = rows[1]
    n = 6
    with tempfile.TemporaryDirectory() as d:
        tiles = np.zeros((N_REC, 21, N_TILE, 16, 16, 2), "<i4")
        gi = R.NUM_ELEMENTS + LANES * 3  # slot 3's P lane, antenna 5
        mix_k = ((gi >> 4) - R.NUM_ELEMENTS // 16) * NLIVE16
        off = mix_k * 512 + 32 * (gi & 15) + 2 * 5
        for c in range(7):
            tiles[1, row["fg_offset"] + c].reshape(-1)[off] = 100 + c
        with open(os.path.join(d, "cxNN_gnss0_rowstiles_0000000.raw"), "wb") as ft:
            ft.write(struct.pack("<I", 0) + tiles.tobytes())
        with open(os.path.join(d, "cxNN_gnss0_rowsctl_0000000.raw"), "wb") as fc:
            fc.write(
                struct.pack("<I", 0)
                + b"".join(
                    ctl_block(x, 10**12, {3: 11}, nch=0 if i == 2 else n)
                    for i, x in enumerate(rows)
                )
            )
        o = R.read_chain(d, "cxNN", 0, cfg, "gal_e5a", comb=3)
        vm = o["vis_mixed"]
        check(
            vm.shape == (N_REC, n, N_PRN, 4, 128),
            "a band row reads the n channels its control block names (%s)"
            % (vm.shape,),
        )
        check(
            vm[1, :, 3, 1, 5].real.tolist() == [100 + c for c in range(n)],
            "at the max_chan stride, and the padding place is not read",
        )
        check(
            o["freq_id"].tolist() == [6003 + 16 * k for k in range(n)],
            "the comb names them, ascending",
        )
        check(
            R.read_chain(d, "cxNN", 0, cfg, "gal_e5a")["freq_id"].tolist() == [-1] * n,
            "without a comb they are unnamed",
        )
        try:
            R.read_chain(d, "cxNN", 0, cfg, "bds_b2a", comb=3)
            idle = False
        except SystemExit as e:
            idle = "no channel on this comb" in str(e)
        check(idle, "a row with no channel on the comb is refused, not read as data")


if __name__ == "__main__":
    test_planted_values()
    test_band_rows()
    print("rowscap_read: all ok")
