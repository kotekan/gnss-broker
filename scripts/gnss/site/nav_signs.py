#!/usr/bin/env python3
"""The data symbols the nav relay received, one file per signal, small enough to keep.

The relay's hourly capture (nav_symbol_relay.py, ~1 GB) holds every record of every signal and is
deleted after a day. extract() takes the signals the relay sends on to the chains (its SIG_DESC)
from it in one pass: per signal, one JSON line per unbroken run of a satellite's stream, repeats
removed, under a first line that describes the file:

    {"sig": 9, "T_sym": 0.004, "capture": NAME, "records": N, "symbols": N, "repeats": N,
     "lost_bytes": N}
    {"prn": P, "stream": ID, "sym0": K, "n": N, "resolved": 0|1, "signs": B64, "conf": B64|null}

sym0 is the relay stream's symbol index (nav_symbol_relay.py), signs are bits (1 = -1, LSB first)
and conf one byte per symbol, |proj|/sigma x 16. A run of values (QZSS L6) has signs null and
"values": B64, one byte per symbol. These are the symbols as received: the relay withholds some
from the nodes (--min-conf, --prn-gate-conf), which conf says again.

resolved is what the sender said of the stream's sign when the run was sent, not whether the
signs are right. On GuoWang a stream at 0 may be true or inverted for its whole life, one at 1 is
inverted for the seconds between a loop slip and its correction, and a rise of the bit turns
nothing: decode the messages (guowang1202_nav.decode_subframes) for the sense.
orbit_archive.py keeps the files, one source per signal (source_of).

    nav_signs.py CAPTURE --sig 9 > OUT          extract one signal
    symbols(data, prn) -> [(k, sign or value, sigma, resolved), ...]    read back
"""
import argparse
import base64
import json
import os
import struct
import sys

MAGIC = b"NSYM"
FRAME = "<dI"  # before each record in a capture: arrival time, length
CHUNK = 1 << 26
FLAG_RESOLVED, FLAG_CONF, FLAG_VALUES = 1, 2, 4
SIGN_BYTES = [bytes((b >> i) & 1 for i in range(8)) for b in range(256)]
TO_DIGITS = bytes.maketrans(b"\0\1", b"01")


def signals():
    """{signal code: name} of the streams the relay sends on to the chains."""
    import nav_symbol_relay as nsr  # needs yaml and gnss_broker: only where it is used

    return {sig: nsr.SIG_NAME[sig] for sig in nsr.SIG_DESC}


def source_of(name):
    """The orbit_archive.py source of a signal, by its relay name."""
    return "nav-signs-gw" if name == "GW_1202" else "nav-signs-" + name.lower()


def records(path, sigs, head, lost):
    """The capture's records of the signals in sigs, as (header tuple, offset of the symbols,
    buffer). head: the capture frame and the record's header in one. A relay killed in a write
    and restarted within the hour appends after a cut-off record: one with another record's
    magic inside its length is passed over. lost[0] is raised by the bytes passed over.
    """
    frame = struct.calcsize(FRAME)
    need = max(frame + len(MAGIC), head.size)
    magic = int.from_bytes(MAGIC, "little")
    unpack = head.unpack_from
    with open(path, "rb") as fh:
        buf, more = b"", True
        while more:
            more = fh.read(CHUNK)
            buf += more
            off, end = 0, len(buf)
            while off + need <= end:
                h = unpack(buf, off)
                nxt = off + frame + h[1]
                go = None
                if h[2] != magic:
                    k = buf.find(MAGIC, off + frame + 1)
                    go = end - need + 1 if k < 0 else k - frame
                else:
                    if nxt + need > end and more:
                        break
                    if not buf.startswith(MAGIC, nxt + frame):
                        k = buf.find(
                            MAGIC, off + frame + 1, nxt + frame + len(MAGIC) - 1
                        )
                        if k >= 0:
                            go = k - frame
                        elif nxt > end:
                            go = end
                if go is not None:
                    lost[0] += go - off
                    off = go
                    continue
                if h[6] in sigs:
                    yield h, off + head.size, buf
                off = nxt
            buf = buf[off:]
    lost[0] += len(buf)


def extract(path, sigs):
    """(signal, its kept form as bytes) of each signal in sigs, in turn. The capture is read
    once, before the first is given."""
    import nav_symbol_relay as nsr

    head = struct.Struct(FRAME + nsr.HEAD.format.lstrip("<"))
    runs = {sig: [] for sig in sigs}
    n_rec = dict.fromkeys(sigs, 0)
    last, lost = {}, [0]
    for h, at, buf in records(path, runs, head, lost):
        _t, _ln, _magic, ver, _seq, _sys, sig, prn, stream, flags, n, sym0 = h[:12]
        if ver != 1:
            raise ValueError("%s: a record of version %d" % (path, ver))
        if n == 0:
            continue
        n_rec[sig] += 1
        key = (sig, prn, stream)
        r = last.get(key)
        if r is None or r["flags"] != flags or sym0 != r["sym0"] + len(r["data"]):
            r = last[key] = dict(
                prn=prn,
                stream=stream,
                sym0=sym0,
                flags=flags,
                data=bytearray(),
                conf=bytearray(),
            )
            runs[sig].append(r)
        nb = (n + 7) // 8
        if not flags & FLAG_VALUES:
            if nb == 1:
                r["data"] += SIGN_BYTES[buf[at]][:n]
            else:
                r["data"] += b"".join([SIGN_BYTES[b] for b in buf[at : at + nb]])[:n]
        at += nb
        if flags & FLAG_CONF:
            r["conf"] += buf[at : at + n]
            at += n
        if flags & FLAG_VALUES:
            r["data"] += buf[at : at + n]
    last.clear()
    for sig in sorted(runs):
        first = dict(
            sig=sig,
            T_sym=nsr.SIG_T[sig],
            capture=os.path.basename(path),
            records=n_rec[sig],
        )
        yield sig, kept_form(first, runs.pop(sig), lost[0])


def b64(b):
    return base64.b64encode(b).decode()


def kept_form(first, runs, lost_bytes):
    """The file of one signal's runs, as bytes. runs is emptied."""
    # A symbol sent twice in a stream is kept once, from the run that starts first.
    runs.sort(key=lambda r: (r["prn"], r["stream"], r["sym0"]), reverse=True)
    lines, end, n_sym, n_rep = [], {}, 0, 0
    while runs:
        r = runs.pop()
        key = (r["prn"], r["stream"])
        n = len(r["data"])
        cut = min(max(0, end.get(key, r["sym0"]) - r["sym0"]), n)
        n_rep += cut
        n -= cut
        if n == 0:
            continue
        sym0 = r["sym0"] + cut
        end[key] = sym0 + n
        n_sym += n
        d, flags = r["data"][cut:], r["flags"]
        line = dict(
            prn=r["prn"],
            stream=r["stream"],
            sym0=sym0,
            resolved=flags & FLAG_RESOLVED,
            n=n,
        )
        if flags & FLAG_VALUES:
            line.update(signs=None, values=b64(d))
        else:
            bits = int(bytes(d[::-1]).translate(TO_DIGITS), 2)
            line["signs"] = b64(bits.to_bytes((n + 7) // 8, "little"))
        line["conf"] = b64(r["conf"][cut:]) if flags & FLAG_CONF else None
        lines.append(json.dumps(line).encode() + b"\n")
    first.update(symbols=n_sym, repeats=n_rep, lost_bytes=lost_bytes)
    return json.dumps(first).encode() + b"\n" + b"".join(lines)


def symbols(data, prn=None):
    """A kept file's bytes back as [(symbol index, sign +1/-1 or value, sigma or None, resolved),
    ...] in time order, of one satellite (all of them without prn)."""
    out = []
    for line in data.decode().splitlines()[1:]:
        r = json.loads(line)
        if prn is not None and r["prn"] != prn:
            continue
        if r["signs"] is None:
            x = base64.b64decode(r["values"])
        else:
            s = base64.b64decode(r["signs"])
            x = [-1 if (s[i >> 3] >> (i & 7)) & 1 else 1 for i in range(r["n"])]
        c = None if r["conf"] is None else base64.b64decode(r["conf"])
        out += [
            (
                r["sym0"] + i,
                x[i],
                None if c is None else c[i] / 16.0,
                bool(r["resolved"]),
            )
            for i in range(r["n"])
        ]
    return sorted(out, key=lambda x: x[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--sig", type=int, required=True, choices=sorted(signals()))
    a = ap.parse_args()
    for _sig, data in extract(a.capture, {a.sig}):
        sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
