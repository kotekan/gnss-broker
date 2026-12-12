#!/usr/bin/env python3
"""Read GnssN2RowsSubtract's records (config/gen_chord_gnss_config.py --rows-subtract): per bin
and live channel, the sum of the projected N^2 blocks and the sum of the correction a replica
subtraction would make to them (lib/stages/gnss/GnssN2RowsSubtract.hpp).

    subrec_read.py FILE [FILE ...]            print each bin's span and per-channel counts

As a module, bins(paths) yields one dict per bin:
    seq0, seq1      the first and last frame seq added (F-engine hops)
    stations        int[n]
    freq_id[S], frames[S], vectors[S]
    proj[S, n, n], corr[S, n, n]   complex64, Hermitian-completed sums
so that the projected bin is proj / frames and with the subtraction (proj - corr) / frames, per
channel, in the n2k entry convention (gnss_n2proj::extract: V[a][b] for stations a, b).
"""
import struct
import sys

import numpy as np

MAGIC = 0x42555352  # "RSUB"


def _frames(path):
    """The frames of one rawFileWrite file: [uint32 metadata size][metadata][frame]."""
    data = np.memmap(path, np.uint8, "r")
    off = 0
    while off + 4 <= len(data):
        (ms,) = struct.unpack_from("<I", data, off)
        off += 4 + ms
        if off + 64 > len(data):
            return
        seq0, seq1 = struct.unpack_from("<qq", data, off)
        version, n, S, fpb, magic = struct.unpack_from("<5i", data, off + 16)
        if magic != MAGIC or version != 1:
            raise ValueError("%s: no record at byte %d" % (path, off))
        ntri = n * (n + 1) // 2
        size = 64 + (4 * n + 7) // 8 * 8 + S * (16 + 16 * ntri)
        if off + size > len(data):
            return
        yield data[off : off + size], (seq0, seq1, n, S, fpb)
        off += size


def bins(paths):
    for p in paths:
        for buf, (seq0, seq1, n, S, fpb) in _frames(p):
            ntri = n * (n + 1) // 2
            a, b = np.tril_indices(n)  # row by row, a >= b
            st = np.frombuffer(buf, "<i4", n, 64).copy()
            o = 64 + (4 * n + 7) // 8 * 8
            fid = np.zeros(S, int)
            frames = np.zeros(S, int)
            vec = np.zeros(S, int)
            proj = np.zeros((S, n, n), np.complex64)
            corr = np.zeros((S, n, n), np.complex64)
            for s in range(S):
                fid[s], frames[s], vec[s], _ = np.frombuffer(buf, "<i4", 4, o)
                for arr, k in ((proj, 0), (corr, 1)):
                    t = np.frombuffer(buf, "<c8", ntri, o + 16 + 8 * k * ntri)
                    # the upper triangle first, so the diagonal keeps t itself
                    arr[s, b, a] = np.conj(t)
                    arr[s, a, b] = t
                o += 16 + 16 * ntri
            yield dict(
                seq0=seq0,
                seq1=seq1,
                frames_per_bin=fpb,
                stations=st,
                freq_id=fid,
                frames=frames,
                vectors=vec,
                proj=proj,
                corr=corr,
            )


def main():
    for b in bins(sys.argv[1:]):
        live = b["frames"] > 0
        print(
            "seq %d..%d: %d channels with frames (median %d), vectors per frame median %.0f"
            % (
                b["seq0"],
                b["seq1"],
                live.sum(),
                int(np.median(b["frames"][live])) if live.any() else 0,
                np.median(b["vectors"][live] / b["frames"][live]) if live.any() else 0,
            )
        )


if __name__ == "__main__":
    main()
