#!/usr/bin/env python3
"""gnss_cube_power.py: the power stage of the cube fold.

The fold (gnss_cube_compact.py cmd_compact) sees every (sender, 1-s window) frame once, with each live
satellite's incoherent sums in memory. PowerSpool.add(), called beside L0File.add(), keeps what the power
product needs of them (prn, w, energy, incoh), and PowerSpool.flush(), called where the L0 files flush, writes
them to this host's disk:

    <spool>/<YYYYmmddTHH>/<signal>/<sender>.<unix ms>.<n>.npz        (written as .tmp, then renamed)

one file per (data hour, signal, sender) and flush, holding t (window start, unix s), prn, w [row, bin],
energy [row, bin], incoh [row, bin, element], freq_id [bin] and the sender's node and half. Nothing is
summed here: gnss_l0_power.py --spool makes the hour's piece from these files with the same code as for the
10-ms stream and for old days (gnss_rec_power.reduce_halves), and whoever made the piece removes the hour's
directory. So the archive on cs00 is never read back for the power maps, and the fold holds one flush
interval of rows.

Signals named in `skip` (the fold's --power-spool-skip) are not spooled: those of the 10-ms stream, whose power
maps are made from the stream.

A failure inside the stage never reaches the fold: add() and flush() catch, count and report it. Like the
phase stage it has no manifest of its own: a raw file folded twice (compact --redo) is spooled twice.
"""
import os
import time

import numpy as np

SPOOL = "/var/tmp/gnss-reduce/spool"
# rec_archive.py's floor: below it nothing is spooled, so the spool never stops the others
FLOOR_GB = 1700.0


def chain_signal(chain):
    """'cx19//gnss0_bds_b2b_n2assemble' -> 'bds_b2b' (the fold's chain label -> the signal)."""
    stage = chain.partition("/")[2].strip("/")
    name = stage[: -len("_n2assemble")] if stage.endswith("_n2assemble") else stage
    return name.split("_", 1)[1] if "_" in name else name


def node_half(chain):
    """'cx19//gnss0_bds_b2b_n2assemble' -> ('cx19', 0)."""
    host, _, stage = chain.partition("/")
    return host, int(stage.strip("/").split("_")[0][-1])


class PowerSpool:
    def __init__(self, root=SPOOL, log=print, floor_gb=FLOOR_GB, skip=()):
        self.root, self.log, self.floor = root, log, floor_gb * 1e9
        # signals not to spool: those whose power maps come from the 10-ms stream (nothing would read their files)
        self.skip = frozenset(skip)
        self.acc = (
            {}
        )  # (hour label, signal, sender) -> [list of frame tuples, freq_id, node, half]
        self.stats = dict(
            frames=0, rows=0, files=0, errors=0, bytes=0, unspooled=0, skipped=0
        )
        self.seconds = 0.0
        self.n = 0

    def add(self, h, a, utc, pointing, sender, day):
        t_start = time.time()
        try:
            live = np.nonzero(a["n_rec"] > 0)[0]
            if len(live):
                lo, hi = np.asarray(a["freq_id_lo"]), np.asarray(a["freq_id_hi"])
                if not np.array_equal(lo, hi):
                    raise ValueError("bins of more than one channel")
                sig = chain_signal(h["chain"])
                if sig in self.skip:
                    self.stats["skipped"] += 1
                    return
                hour = time.strftime("%Y%m%dT%H", time.gmtime(utc))
                k = (hour, sig, sender)
                if k not in self.acc:
                    self.acc[k] = [[], lo.astype(np.int32), *node_half(h["chain"])]
                self.acc[k][0].append(
                    (
                        np.full(len(live), utc),
                        np.asarray(a["prn"])[live].astype(np.int32),
                        np.asarray(a["w"], np.float32)[live],
                        np.asarray(a["energy"], np.float32)[live],
                        np.asarray(a["incoh"], np.float32)[live],
                    )
                )
                self.stats["frames"] += 1
                self.stats["rows"] += len(live)
        except Exception as e:  # noqa: BLE001  (the fold must not die of this)
            self.stats["errors"] += 1
            if self.stats["errors"] <= 5:
                self.log("power stage: add failed for %s (%r)" % (h.get("chain"), e))
        self.seconds += time.time() - t_start

    def flush(self):
        t_start = time.time()
        if self.acc and self._free() < self.floor:
            # the disk is the receiver's and the reduction's first: these rows are in L0 all the same
            if not self.stats["unspooled"]:
                self.log(
                    "power stage: less than %.0f GB free at %s, rows not spooled"
                    % (self.floor / 1e9, self.root)
                )
            self.stats["unspooled"] += sum(
                len(x[0]) for v in self.acc.values() for x in v[0]
            )
            self.acc.clear()
        for k in sorted(self.acc):
            (hour, signal, sender), (frames, fid, node, half) = k, self.acc[k]
            try:
                d = os.path.join(self.root, hour, signal)
                os.makedirs(d, exist_ok=True)
                self.n += 1
                p = os.path.join(
                    d, "%s.%d.%d.npz" % (sender, int(time.time() * 1e3), self.n)
                )
                with open(p + ".tmp", "wb") as f:
                    # not compressed: measured on an hour of cs_1176, zlib saves 14 % and takes 8x the time
                    np.savez(
                        f,
                        t=np.concatenate([x[0] for x in frames]),
                        prn=np.concatenate([x[1] for x in frames]),
                        w=np.concatenate([x[2] for x in frames]),
                        energy=np.concatenate([x[3] for x in frames]),
                        incoh=np.concatenate([x[4] for x in frames]),
                        freq_id=fid,
                        node=node,
                        half=half,
                    )
                os.replace(p + ".tmp", p)
                self.stats["files"] += 1
                self.stats["bytes"] += os.path.getsize(p)
            except Exception as e:  # noqa: BLE001
                self.stats["errors"] += 1
                if self.stats["errors"] <= 5:
                    self.log("power stage: flush failed for %s (%r)" % (k, e))
        self.acc.clear()
        self.seconds += time.time() - t_start

    def _free(self):
        d = self.root
        while not os.path.isdir(d):
            d = os.path.dirname(d) or "/"
        st = os.statvfs(d)
        return st.f_bavail * st.f_frsize

    def close(self):
        self.flush()

    def summary(self):
        s = self.stats
        return (
            "power stage: %d frames (%d more of skipped signals), %d rows (%d not spooled: "
            "disk floor), %d spool files, %.2f GB, %d errors, %.0f s"
            % (
                s["frames"],
                s["skipped"],
                s["rows"],
                s["unspooled"],
                s["files"],
                s["bytes"] / 1e9,
                s["errors"],
                self.seconds,
            )
        )
