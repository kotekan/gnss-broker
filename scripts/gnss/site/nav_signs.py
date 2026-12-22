#!/usr/bin/env python3
"""The data signs the nav relay received, one signal at a time, small enough to keep.

The relay's hourly capture (nav_symbol_relay.py, ~1 GB) holds every record of every signal and is
deleted after a day. extract() takes one signal's symbols from it: one JSON line per unbroken run
of a satellite's stream, repeats removed, under a first line that describes the file:

    {"sig": 9, "T_sym": 0.004, "capture": NAME, "records": N, "symbols": N, "repeats": N,
     "lost_bytes": N}
    {"prn": P, "stream": ID, "sym0": K, "n": N, "resolved": 0|1, "signs": B64, "conf": B64|null}

sym0 is the relay stream's symbol index (nav_symbol_relay.py), signs are bits (1 = -1, LSB first)
and conf one byte per symbol, |proj|/sigma x 16. These are the symbols as received: the relay
withholds some from the nodes (--min-conf, --prn-gate-conf), which conf says again. resolved 0
means the sign common to the whole run is not known; a GuoWang stream can stay so to its end.
orbit_archive.py keeps them (source nav-signs-gw).

    nav_signs.py CAPTURE [--sig 9] > OUT        extract
    symbols(data, prn) -> [(k, sign, sigma, resolved), ...]     read back
"""
import argparse
import base64
import json
import os
import struct
import sys

SIG_GW_1202 = 9
FRAME = struct.Struct("<dI")  # a capture record: arrival time, length
CHUNK = 1 << 26
MAGIC = b"NSYM"
FLAG_RESOLVED, FLAG_CONF, FLAG_VALUES = 1, 2, 4


def records(path, sig, head, lost):
    """The capture's records of one signal, as (header tuple, body). A relay killed in a write
    and restarted within the hour appends after a cut-off record: one with another record's
    magic inside its length is passed over. lost[0] is raised by the bytes passed over.
    """
    at_sig = struct.calcsize("<IHIB")
    need = FRAME.size + len(MAGIC)
    with open(path, "rb") as fh:
        buf, more = b"", True
        while more:
            more = fh.read(CHUNK)
            buf += more
            off, end = 0, len(buf)
            while off + need <= end:
                body = off + FRAME.size
                go = None
                if not buf.startswith(MAGIC, body):
                    k = buf.find(MAGIC, body + 1)
                    go = end - need + 1 if k < 0 else k - FRAME.size
                else:
                    nxt = body + FRAME.unpack_from(buf, off)[1]
                    if nxt + need > end and more:
                        break
                    if not buf.startswith(MAGIC, nxt + FRAME.size):
                        k = buf.find(MAGIC, body + 1, nxt + need - 1)
                        if k >= 0:
                            go = k - FRAME.size
                        elif nxt > end:
                            go = end
                if go is not None:
                    lost[0] += go - off
                    off = go
                    continue
                if buf[body + at_sig] == sig:
                    yield head.unpack_from(buf, body), buf[body:nxt]
                off = nxt
            buf = buf[off:]
    lost[0] += len(buf)


def extract(path, sig=SIG_GW_1202):
    """The kept form (above) of one signal in a capture file, as bytes."""
    import nav_symbol_relay as nsr  # needs yaml and gnss_broker: only where a capture is read

    runs, last, n_rec, lost = [], {}, 0, [0]
    for h, body in records(path, sig, nsr.HEAD, lost):
        _magic, ver, _seq, _sys, _sig, prn, stream, flags, n, sym0 = h[:10]
        if ver != 1 or flags & FLAG_VALUES:
            raise ValueError("%s: not a v1 sign record (%r)" % (path, h))
        if n == 0:
            continue
        n_rec += 1
        nb = (n + 7) // 8
        bits = int.from_bytes(body[nsr.HEAD.size : nsr.HEAD.size + nb], "little")
        has_conf = bool(flags & FLAG_CONF)
        key = (prn, stream)
        r = last.get(key)
        if r is None or (sym0, flags & FLAG_RESOLVED, has_conf) != (
            r["sym0"] + len(r["signs"]),
            r["resolved"],
            r["conf"] is not None,
        ):
            r = last[key] = dict(
                prn=prn,
                stream=stream,
                sym0=sym0,
                resolved=flags & FLAG_RESOLVED,
                signs=bytearray(),
                conf=bytearray() if has_conf else None,
            )
            runs.append(r)
        r["signs"] += bytes((bits >> i) & 1 for i in range(n))
        if has_conf:
            r["conf"] += body[nsr.HEAD.size + nb : nsr.HEAD.size + nb + n]
    lines, end, n_sym, n_rep = [], {}, 0, 0
    # A symbol sent twice in a stream is kept once, from the run that starts first.
    for r in sorted(runs, key=lambda r: (r["prn"], r["stream"], r["sym0"])):
        key = (r["prn"], r["stream"])
        cut = min(max(0, end.get(key, r["sym0"]) - r["sym0"]), len(r["signs"]))
        n_rep += cut
        s = r["signs"][cut:]
        if not s:
            continue
        r["sym0"] += cut
        end[key] = r["sym0"] + len(s)
        n_sym += len(s)
        packed = bytearray((len(s) + 7) // 8)
        for i, b in enumerate(s):
            packed[i >> 3] |= b << (i & 7)
        lines.append(
            dict(
                r,
                n=len(s),
                signs=base64.b64encode(packed).decode(),
                conf=(
                    None
                    if r["conf"] is None
                    else base64.b64encode(r["conf"][cut:]).decode()
                ),
            )
        )
    first = dict(
        sig=sig,
        T_sym=nsr.SIG_T[sig],
        capture=os.path.basename(path),
        records=n_rec,
        symbols=n_sym,
        repeats=n_rep,
        lost_bytes=lost[0],
    )
    return "".join(json.dumps(d) + "\n" for d in [first] + lines).encode()


def symbols(data, prn=None):
    """extract()'s bytes back as [(symbol index, sign +1/-1, sigma or None, resolved), ...] in
    time order, of one satellite (all of them without prn)."""
    out = []
    for line in data.decode().splitlines()[1:]:
        r = json.loads(line)
        if prn is not None and r["prn"] != prn:
            continue
        s = base64.b64decode(r["signs"])
        c = None if r["conf"] is None else base64.b64decode(r["conf"])
        out += [
            (
                r["sym0"] + i,
                -1 if (s[i >> 3] >> (i & 7)) & 1 else 1,
                None if c is None else c[i] / 16.0,
                bool(r["resolved"]),
            )
            for i in range(r["n"])
        ]
    return sorted(out, key=lambda x: x[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--sig", type=int, default=SIG_GW_1202)
    a = ap.parse_args()
    sys.stdout.buffer.write(extract(a.capture, a.sig))


if __name__ == "__main__":
    main()
