#!/usr/bin/env python3
"""Mirror relay: the mirror stream from the independent receiver (GnssMirrorSend and
mirror_phase.py on kv/bladerf-mirror) to every node's GnssMirrorRecv.

  run   [--listen-mirr HOST:PORT] [--listen-mphs HOST:PORT] [--listen-wbit HOST:PORT]
        [--serve HOST] [--serve-mirr PORT] [--serve-mphs PORT] [--serve-wbit PORT] [--queue N]
        [--queue-wbit N] [--capture DIR] [--capture-mirr] [--capture-wbit] [--keep-hours H]
        Accept the sender's MIRR stream on --listen-mirr (127.0.0.1:12090, GnssMirrorSend's
        default) and its MPHS stream on --listen-mphs (127.0.0.1:12091); a new sender replaces
        the old. Serve every record whole and in order to each node connected on --serve-mirr
        (12092) and --serve-mphs (12093). A node more than --queue records behind is dropped,
        and reconnects. The same for the WBIT stream (the W dumps of the semi-codeless P(Y)
        chain, GnssPwDespread on kv/bladerf-gnss to the nodes' GnssPwRecv): --listen-wbit
        (127.0.0.1:12094) to --serve-wbit (12095), with its own lag allowance --queue-wbit
        (2048 records: every satellite sends 67 a second); captured only with --capture-wbit. The records are not changed: each node keeps its own channels. With
        --capture, every MPHS record (and with --capture-mirr every MIRR record, 74 GB an hour)
        goes with its arrival time to an hourly file in DIR; files older than H hours are
        deleted. Once a minute the log gives per stream the records in and out, the nodes, and
        the lag (GPS time on arrival less the newest record's last sample or model time).
  synth --frame0-unix-ns NS --tau-ns NS [--fids F0:N] [--prns P,..] [--to HOST] [--mirr-port P]
        [--mphs-port P] [--seconds S]
        A test sender: 2-bit noise on the grid of that F-engine start and receiver clock, one
        16 ms record of 3125 samples at a time in real time, and a model per --prns satellite
        every 0.2 s, to the relay's listen ports. No sky.
  parse FILE
        Print a capture file's records.

Records (u32 length, then the record; kv/bladerf-mirror gnssMirrorRecord.hpp and
mirror_phase.py), little-endian and packed:
  MIRR: u32 magic, u16 version 1, u16 flags, u32 seq, i64 gpst_s (even), i64 sample0 (5.12 us
  samples), i32 offset_ns, u16 first_freq_id, u16 n_chan, u32 n_samp, f64 t_out, f32 scale per
  channel, then each channel's samples at 2 bits per component, (n_samp + 1) / 2 bytes.
  MPHS: u32 magic, u16 version 1, u16 flags, u32 seq, u8 sys, u8 sig, u16 prn, u32 arc_id, i64
  gpst_s, i64 sample0, i32 offset_ns, i64 cycles_int, f64 cycles_frac, f64 hz, f64 hz_per_s,
  f64 t_out, f32 fit_rms_cycles, f32 fit_span_s (92 bytes with the length; prn 0 a heartbeat).
  WBIT: u32 magic, u16 version 1, u16 flags, u32 seq, u8 sys, u8 sig, u16 prn, u16 week, u16 N,
  i64 j0 (first dump's index in the week), u32 n_samp, f32 scale, f32 code_offset_chips, f32
  axis_cycles, f64 t_out (GPS s at sending), then a byte per dump (kotekan gnssPwRecord.hpp).
A capture record is the arrival time (f64 UTC) then the record with its length.
"""
import argparse
import collections
import glob
import os
import random
import socket
import struct
import sys
import threading
import time

MIRR_MAGIC = 0x5252494D
MPHS_MAGIC = 0x5348504D
WBIT_MAGIC = 0x54494257
MIRR_HEAD = struct.Struct("<IIHHIqqiHHId")  # with the length: 52 bytes
MPHS = struct.Struct("<IIHHIBBHIqqiqddddff")  # with the length: 92 bytes
HOP_NS = 5120
GPS_EPOCH_UNIX = 315964800
GPS_UTC_S = 18
MAX_RECORD = 16 << 20


def log(msg):
    sys.stdout.write(
        "%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), msg)
    )
    sys.stdout.flush()


def gps_now():
    return time.time() - GPS_EPOCH_UNIX + GPS_UTC_S


def record_time(rec):
    """The GPS time (s) a record speaks for: a MIRR's last sample, an MPHS's model time, a
    WBIT's sending time; None for a heartbeat."""
    magic = struct.unpack_from("<I", rec, 4)[0]
    if magic == WBIT_MAGIC:
        return struct.unpack_from("<d", rec, 4 + 44)[0]
    if magic == MIRR_MAGIC:
        f = MIRR_HEAD.unpack_from(rec)
        return f[5] + ((f[6] + f[10] - 1) * HOP_NS + f[7]) * 1e-9
    f = MPHS.unpack_from(rec)
    if f[7] == 0:
        return None
    return f[9] + (f[10] * HOP_NS + f[11]) * 1e-9


def read_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        b = conn.recv(n - len(buf))
        if not b:
            return None
        buf += b
    return bytes(buf)


def read_record(conn, magic):
    """One record with its length prefix, or None at the end. ValueError if malformed."""
    lp = read_exact(conn, 4)
    if lp is None:
        return None
    n = struct.unpack("<I", lp)[0]
    if n < 8 or n > MAX_RECORD:
        raise ValueError("length %d" % n)
    body = read_exact(conn, n)
    if body is None:
        return None
    if struct.unpack_from("<I", body)[0] != magic:
        raise ValueError("magic %08x" % struct.unpack_from("<I", body)[0])
    return lp + body


class Node:
    """One connected node: its queue and the thread that writes it."""

    def __init__(self, conn, peer, qmax):
        self.conn, self.peer, self.qmax = conn, peer, qmax
        self.q = collections.deque()
        self.cv = threading.Condition()
        self.alive = True
        self.sent = 0
        threading.Thread(target=self.write, daemon=True).start()

    def offer(self, rec):
        with self.cv:
            if len(self.q) >= self.qmax:
                self.alive = False  # too far behind: drop it, it reconnects
            else:
                self.q.append(rec)
            self.cv.notify()
        return self.alive

    def write(self):
        while True:
            with self.cv:
                while self.alive and not self.q:
                    self.cv.wait()
                if not self.alive:
                    break
                rec = self.q.popleft()
            try:
                self.conn.sendall(rec)
                self.sent += 1
            except OSError:
                break
        self.alive = False
        try:
            self.conn.close()
        except OSError:
            pass


class Stream:
    """One stream: the sender in, the nodes out."""

    def __init__(self, name, magic, a, capture, queue=None):
        self.name, self.magic, self.a, self.capture = name, magic, a, capture
        self.queue = a.queue if queue is None else queue
        self.lock = threading.Lock()
        self.nodes = []
        self.sender = None
        self.n_in = self.n_dropped = 0
        self.lag = None

    def serve_nodes(self, host, port):
        srv = socket.create_server((host, port))
        log("%s: serving nodes on %s:%d" % (self.name, host, port))
        while True:
            conn, peer = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with self.lock:
                self.nodes.append(Node(conn, peer, self.queue))
            log("%s: node %s:%d connected" % (self.name, peer[0], peer[1]))

    def take_senders(self, listen):
        host, port = listen.rsplit(":", 1)
        srv = socket.create_server((host, int(port)))
        log("%s: listening for the sender on %s" % (self.name, listen))
        while True:
            conn, peer = srv.accept()
            with self.lock:
                old, self.sender = self.sender, conn
            if old is not None:
                # A new sender replaces the old; shutdown wakes its reader's recv, which a
                # close from this thread does not.
                try:
                    old.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                old.close()
            log("%s: sender %s:%d connected" % (self.name, peer[0], peer[1]))
            threading.Thread(target=self.read_sender, args=(conn,), daemon=True).start()

    def read_sender(self, conn):
        why = "closed"
        try:
            while True:
                rec = read_record(conn, self.magic)
                if rec is None:
                    break
                self.take(rec)
        except (OSError, ValueError) as e:
            why = str(e)
        log("%s: sender gone (%s)" % (self.name, why))
        conn.close()

    def take(self, rec):
        t_arr = time.time()
        self.capture(self.name, t_arr, rec)
        t = record_time(rec)
        with self.lock:
            self.n_in += 1
            if t is not None:
                self.lag = gps_now() - t
            live = []
            for n in self.nodes:
                if n.offer(rec):
                    live.append(n)
                else:
                    self.n_dropped += 1
                    log(
                        "%s: node %s:%d dropped (behind)"
                        % (self.name, n.peer[0], n.peer[1])
                    )
            self.nodes = live

    def report(self):
        with self.lock:
            self.nodes = [n for n in self.nodes if n.alive]
            line = "%s: in %d, nodes %d (sent %s), dropped %d, lag %s s" % (
                self.name,
                self.n_in,
                len(self.nodes),
                ",".join(str(n.sent) for n in self.nodes) or "-",
                self.n_dropped,
                "%.3f" % self.lag if self.lag is not None else "-",
            )
            self.n_in = self.n_dropped = 0
        log(line)


class Capture:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.files = {}

    def __call__(self, name, t_arr, rec):
        if (
            not self.a.capture
            or (name == "mirr" and not self.a.capture_mirr)
            or (name == "wbit" and not self.a.capture_wbit)
        ):
            return
        hour = time.strftime("%Y%m%d_%H", time.gmtime(t_arr))
        with self.lock:
            f = self.files.get(name)
            if f is None or f[0] != hour:
                if f is not None:
                    f[1].close()
                    self.prune()
                os.makedirs(self.a.capture, exist_ok=True)
                path = os.path.join(self.a.capture, "mirror_%s_%s.bin" % (name, hour))
                f = self.files[name] = (hour, open(path, "ab"))
            f[1].write(struct.pack("<d", t_arr) + rec)
            f[1].flush()

    def prune(self):
        for p in glob.glob(os.path.join(self.a.capture, "mirror_*.bin")):
            if time.time() - os.path.getmtime(p) > self.a.keep_hours * 3600:
                os.remove(p)


def read_capture(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            t_arr, n = struct.unpack("<dI", head)
            body = f.read(n)
            if len(body) < n:
                return
            yield t_arr, head[8:] + body


def run(a):
    cap = Capture(a)
    streams = [
        (Stream("mirr", MIRR_MAGIC, a, cap), a.listen_mirr, a.serve_mirr),
        (Stream("mphs", MPHS_MAGIC, a, cap), a.listen_mphs, a.serve_mphs),
        (
            Stream("wbit", WBIT_MAGIC, a, cap, a.queue_wbit),
            a.listen_wbit,
            a.serve_wbit,
        ),
    ]
    for s, listen, port in streams:
        threading.Thread(target=s.take_senders, args=(listen,), daemon=True).start()
        threading.Thread(
            target=s.serve_nodes, args=(a.serve, port), daemon=True
        ).start()
    while True:
        time.sleep(60)
        for s, _, _ in streams:
            s.report()


def mirr_bytes(gpst_ns, first_fid, n_chan, n_samp, seq):
    """A MIRR record of 2-bit noise whose first sample is at GPS ns gpst_ns."""
    gpst_s = gpst_ns // 2_000_000_000 * 2
    rem = gpst_ns - gpst_s * 1_000_000_000
    cb = (n_samp + 1) // 2
    n = MIRR_HEAD.size - 4 + 4 * n_chan + n_chan * cb
    head = MIRR_HEAD.pack(
        n,
        MIRR_MAGIC,
        1,
        0,
        seq,
        gpst_s,
        rem // HOP_NS,
        rem % HOP_NS,
        first_fid,
        n_chan,
        n_samp,
        time.time(),
    )
    payload = random.randbytes(n_chan * cb)
    return head + struct.pack("<%df" % n_chan, *([0.5] * n_chan)) + payload


def mphs_bytes(seq, prn, t_ns, hz, cycles):
    gpst_s = t_ns // 2_000_000_000 * 2
    rem = t_ns - gpst_s * 1_000_000_000
    return MPHS.pack(
        88,
        MPHS_MAGIC,
        1,
        0,
        seq,
        ord("G"),
        1,
        prn,
        1,
        gpst_s,
        rem // HOP_NS,
        rem % HOP_NS,
        int(cycles // 1),
        cycles % 1.0,
        hz,
        0.0,
        time.time(),
        0.01,
        2.0,
    )


def wbit_bytes(seq, prn, j0, n_samp, t_out, axis_cycles=0.25, week=0):
    """A WBIT record (with its length) of n_samp dumps from week index j0, every dump +1 +1."""
    body = struct.pack(
        "<IHHIBBHHHqIfffd",
        WBIT_MAGIC, 1, 0, seq, ord("G"), 3, prn, week, 22, j0, n_samp, 1.0, 0.0,
        axis_cycles, t_out,
    ) + bytes([0x0A]) * n_samp  # fmt: skip
    return struct.pack("<I", len(body)) + body


def synth(a):
    """2-bit noise in real time on the grid of frame0 + tau, as a sender would."""
    frame0_gps = a.frame0_unix_ns - GPS_EPOCH_UNIX * 10**9 + GPS_UTC_S * 10**9
    base = frame0_gps + a.tau_ns
    f0, n_chan = (int(x) for x in a.fids.split(":"))
    prns = [int(p) for p in a.prns.split(",") if p]
    m = socket.create_connection((a.to, a.mirr_port))
    p = socket.create_connection((a.to, a.mphs_port))
    n_samp = 3125
    hop = (int(gps_now() * 1e9) - base) // HOP_NS
    t_end = time.time() + a.seconds
    seq = pseq = 0
    next_model = 0.0
    while time.time() < t_end:
        t_first = base + hop * HOP_NS
        wait = (t_first + n_samp * HOP_NS) * 1e-9 - gps_now()
        if wait > 0:
            time.sleep(wait)
        m.sendall(mirr_bytes(t_first, f0, n_chan, n_samp, seq))
        seq += 1
        hop += n_samp
        if time.time() >= next_model:
            for prn in prns:
                p.sendall(mphs_bytes(pseq, prn, t_first, 1000.0 + 10 * prn, 0.25 * prn))
                pseq += 1
            next_model = time.time() + 0.2
    m.close()
    p.close()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=["run", "synth", "parse"])
    ap.add_argument("file", nargs="?", help="parse: a capture file")
    ap.add_argument("--listen-mirr", default="127.0.0.1:12090")
    ap.add_argument("--listen-mphs", default="127.0.0.1:12091")
    ap.add_argument("--listen-wbit", default="127.0.0.1:12094")
    ap.add_argument("--serve", default="0.0.0.0", help="address the nodes connect to")
    ap.add_argument("--serve-mirr", type=int, default=12092)
    ap.add_argument("--serve-mphs", type=int, default=12093)
    ap.add_argument("--serve-wbit", type=int, default=12095)
    ap.add_argument(
        "--queue-wbit", type=int, default=2048, help="WBIT records a node may lag"
    )
    ap.add_argument("--capture-wbit", action="store_true", help="capture WBIT too")
    ap.add_argument("--queue", type=int, default=32, help="records a node may lag (32)")
    ap.add_argument("--capture", help="directory for the hourly capture files")
    ap.add_argument("--capture-mirr", action="store_true", help="capture MIRR too")
    ap.add_argument("--keep-hours", type=float, default=2.0, help="capture kept, h (2)")
    ap.add_argument("--frame0-unix-ns", type=int, help="synth: the F-engine start")
    ap.add_argument(
        "--tau-ns", type=int, default=14820, help="synth: receiver clock (14820)"
    )
    ap.add_argument("--fids", default="6180:211", help="synth: first freq_id:channels")
    ap.add_argument("--prns", default="", help="synth: satellites with models")
    ap.add_argument("--to", default="127.0.0.1", help="synth: the relay")
    ap.add_argument("--mirr-port", type=int, default=12090)
    ap.add_argument("--mphs-port", type=int, default=12091)
    ap.add_argument("--seconds", type=float, default=60.0)
    a = ap.parse_args()
    if a.mode == "run":
        run(a)
    elif a.mode == "synth":
        if a.frame0_unix_ns is None:
            ap.error("synth needs --frame0-unix-ns")
        synth(a)
    else:
        for t_arr, rec in read_capture(a.file):
            magic = struct.unpack_from("<I", rec, 4)[0]
            t = record_time(rec)
            print(
                "%.3f %s %d B %s"
                % (
                    t_arr,
                    "MIRR" if magic == MIRR_MAGIC else "MPHS",
                    len(rec),
                    "gps %.6f" % t if t is not None else "heartbeat",
                )
            )


if __name__ == "__main__":
    main()
