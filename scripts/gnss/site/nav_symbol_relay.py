#!/usr/bin/env python3
"""Nav-symbol relay: data symbols streamed from another receiver (the bladeRF receiver on the
gx10, through an SSH tunnel to this host) to the node chains that wipe them from their replicas
(gnssTrackChain.hpp, set_nav_symbols).

  run   [--listen HOST:PORT] [--capture DIR] [--keep-hours H] [--accept-unresolved]
        [--min-conf C] [--prn-gate-conf G] [--prn-gate-s S] [--conf-sigs SIG,SIG]
        Accept the sender on --listen (127.0.0.1:12080) and parse its records. Every
        --batch-ms, POST the new symbols of each signal to every chain row that takes them:
        the rows with set_nav_symbols_endpoint in the generated node configs, keyed by their
        `signal`. Only symbols whose sign the sender has resolved (CRC) go out, unless
        --accept-unresolved. Every record, with its arrival time, goes to an hourly capture
        file in DIR; files older than H hours are deleted. Once a minute the log gives, per
        signal, how old the symbols were on arrival (arrival - transmit time of their start)
        and what was dropped.
        Confidence (flag bit 1, |proj|/sigma): a symbol below --min-conf is withheld, and so is
        every symbol of a PRN whose record-median confidence, averaged over --prn-gate-s, is
        below --prn-gate-conf (it posts again above 1.5x that). A withheld symbol is missing
        at the node, whose records that need it despread unwiped (REC_SIGNS 0) rather than with
        a sign that may be wrong. Both are off at 0 (the default) and apply to --conf-sigs only
        (default every sign signal). --post-conf SIG,SIG also sends those signals' confidence
        (sigma per symbol, or per value on QZSS L6) as a row's "conf" array, for a node that
        masks by it (kotekan int26 nav_conf_min / set_nav_mask).
  parse FILE
        Print the records of a capture file.

Stream (agreed with the gx10 session, 2026-11-24), little-endian, one TCP connection, each
record after a u32 byte length:
  u32 magic 0x4D59534E ("NSYM"), u16 version 1, u32 seq (per connection), u8 sys (ASCII G E C
  R S W J), u8 sig (1 L2C_CM, 2 B2B_I, 3 L5_I, 4 E5A_I, 5 E5B_I, 6 B2A_D, 7 B3I_D1, 8 GLO_L2OF,
  9 GW_1202, 10 GLO_L2P, 11 QZSS_L6D, 12 QZSS_L6E), u16 prn, u32 stream_id, u16 flags (bit 0
  resolved, bit 1 conf, bit 2 values), u16 n, i64 sym0, f64 t_dec, f64 t_out, f64 rx_utc_sym0;
  then ceil(n/8) bytes of signs (bit 1 = -1, LSB first), with flag bit 1 n u8 conf
  (|proj|/sigma x 16), and with flag bit 2 n u8 values: a code-shift-keyed symbol's shift
  (QZSS L6: the code rotated by N = 0..255 chips; the sign bytes are then zero). n = 0 is a
  heartbeat. sym0 = floor(t / T_sym), t the satellite-clock transmit time in seconds since
  1980-01-06 on the system's own scale: GPST (QZSST too), GST, or BDT = GPST - 14 s. A capture
  record is the arrival time (f64 UTC) and the record's length and bytes.
"""

import argparse
import glob
import http.client
import json
import math
import os
import queue
import re
import socket
import struct
import sys
import threading
import time
import urllib.parse

import yaml

K = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
)
sys.path.insert(0, os.path.join(K, "python", "scripts", "gnss"))
from gnss_broker import transport  # noqa: E402

GEN = "config/generated/chord_gnss_%s_multi.yaml"
# Records held for the capture writer. It writes to NFS, which can stall for minutes;
# the receive thread never waits for it, and a record past this many is dropped and
# counted.
CAPTURE_QUEUE_MAX = 1000000
PORT = 12048
MAGIC = 0x4D59534E
HEAD = struct.Struct("<IHIBBHIHHqddd")
# The chain descriptor(s) of each stream signal CHORD wipes, and every signal's symbol period.
# GLONASS L2OF's symbols wipe L1OF too: the two FDMA C/A signals carry one navigation message on
# one time grid (the string's bits and time mark), and the satellite's L1-L2 delay is ns.
SIG_DESC = {
    1: "GPS_L2C_CM",
    2: "BDS_B2B_I",
    7: ("BDS_B3I_NH", "BDS_B1I_NH"),  # one D1 message on B3I and B1I
    8: ("GLO_L2OF_MC", "GLO_L1OF_MC"),
    9: "GW_1202",
    10: "GLO_L2P",
    11: "QZSS_L6D",
    12: "QZSS_L6E",
    13: "SBAS_L5_I_MC",
}


def sig_descs(sig):
    """The chain descriptors a stream signal's symbols go to (SIG_DESC), as a tuple."""
    d = SIG_DESC.get(sig)
    return () if d is None else (d,) if isinstance(d, str) else tuple(d)
# Code periods per streamed symbol, where the node's psi path takes one sign per period: a GuoWang
# ranging symbol is 4 ms, two 2 ms frames (GW_1202's code period), and 4 ms edges are even frames
# on GPST from the GPS epoch, so symbol k is frames 2k and 2k+1.
FRAMES_PER_SYMBOL = {9: 2}
# Signals whose symbols are values (flag bit 2), posted as "values" instead of "signs".
VALUE_SIGS = {11, 12}
# Signals whose unresolved symbols go out by default (--accept-unresolved-sigs): the wipe needs
# them coherent within a record
# only, and a sign common to a whole stream is a constant carrier phase the fleet loop takes up.
# The gx10 resolves GLONASS P's signs from the frame sync of the P message; a stream it has not
# locked to that yet comes unresolved.
ACCEPT_UNRESOLVED = {10}
SIG_NAME = {
    1: "L2C_CM",
    2: "B2B_I",
    3: "L5_I",
    4: "E5A_I",
    5: "E5B_I",
    6: "B2A_D",
    7: "B3I_D1",
    8: "GLO_L2OF",
    9: "GW_1202",
    10: "GLO_L2P",
    11: "L6D",
    12: "L6E",
    13: "SBAS_L5",
}
SIG_T = {
    1: 0.02,
    2: 0.001,
    3: 0.01,
    4: 0.02,
    5: 0.004,
    6: 0.005,
    7: 0.02,
    8: 0.01,
    9: 0.004,
    10: 0.004,
    11: 0.004,
    12: 0.004,
    13: 0.002,
}
CONF_SCALE = 16.0  # a conf byte is |proj|/sigma x 16
GPS_EPOCH_UNIX = 315964800.0
GPS_MINUS_UTC_S = 18.0  # leap seconds since the GPS epoch, unchanged since 2017
BDT_MINUS_GPST_S = -14.0


def log(msg):
    sys.stdout.write(
        "%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), msg)
    )
    sys.stdout.flush()


def pack(
    seq,
    sys_,
    sig,
    prn,
    stream_id,
    resolved,
    sym0,
    signs,
    t_dec=0.0,
    t_out=0.0,
    rx=0.0,
    values=None,
    conf=None,
):
    """One record, with its length prefix (the sender's side; for tests and replays). With
    `values`, the signs are zero and the values follow (flag bit 2). With `conf` (u8 per
    symbol, |proj|/sigma x 16), flag bit 1 and the bytes after the signs."""
    n = len(values) if values is not None else len(signs)
    bits = bytearray((n + 7) // 8)
    if values is None:
        for k, s in enumerate(signs):
            if s < 0:
                bits[k // 8] |= 1 << (k % 8)
    body = HEAD.pack(
        MAGIC,
        1,
        seq,
        ord(sys_),
        sig,
        prn,
        stream_id,
        (1 if resolved else 0) | (2 if conf is not None else 0) | (4 if values is not None else 0),
        n,
        sym0,
        t_dec,
        t_out,
        rx,
    ) + bytes(bits)
    if conf is not None:
        body += bytes(conf)
    if values is not None:
        body += bytes(values)
    return struct.pack("<I", len(body)) + body


def parse(body):
    """A record's fields; signs as a string of '+' and '-', values as a list (flag bit 2) or
    None."""
    (
        magic,
        ver,
        seq,
        sys_,
        sig,
        prn,
        stream_id,
        flags,
        n,
        sym0,
        t_dec,
        t_out,
        rx,
    ) = HEAD.unpack_from(body)
    if magic != MAGIC or ver != 1:
        raise ValueError("not an NSYM v1 record (magic %#x, version %d)" % (magic, ver))
    nb = (n + 7) // 8
    conf = n if flags & 2 else 0
    if len(body) < HEAD.size + nb + conf + (n if flags & 4 else 0):
        raise ValueError("record shorter than its %d symbols" % n)
    bits = body[HEAD.size : HEAD.size + nb]
    signs = "".join("-" if bits[k // 8] >> (k % 8) & 1 else "+" for k in range(n))
    cf = list(body[HEAD.size + nb : HEAD.size + nb + conf]) if conf else None
    values = None
    if flags & 4:
        at = HEAD.size + nb + conf
        values = list(body[at : at + n])
    return dict(
        seq=seq,
        sys=chr(sys_) if sys_ else "",
        sig=sig,
        prn=prn,
        stream_id=stream_id,
        resolved=bool(flags & 1),
        n=n,
        sym0=sym0,
        signs=signs,
        conf=cf,
        values=values,
        t_dec=t_dec,
        t_out=t_out,
        rx_utc=rx,
    )


def tx_unix(rec):
    """UTC (unix seconds) of the transmit time of the record's first symbol, or None."""
    T = SIG_T.get(rec["sig"])
    if T is None:
        return None
    gpst = rec["sym0"] * T - (BDT_MINUS_GPST_S if rec["sys"] == "C" else 0.0)
    return GPS_EPOCH_UNIX + gpst - GPS_MINUS_UTC_S


def targets(root, nodes=None):
    """{descriptor: [url, ...]}: every chain row with set_nav_symbols_endpoint, at the row's
    own path, which a node serves under --inject-host too."""
    out = {}
    for path in sorted(glob.glob(os.path.join(root, GEN % "cx*"))):
        node = re.sub(r".*chord_gnss_(cx\d+)_multi\.yaml$", r"\1", path)
        if nodes is not None and node not in nodes:
            continue
        cfg = yaml.safe_load(open(path)) or {}
        stack = [cfg]
        while stack:
            d = stack.pop()
            if isinstance(d, dict):
                ep = d.get("set_nav_symbols_endpoint")
                if ep and d.get("signal"):
                    out.setdefault(d["signal"], []).append(
                        "http://%s:%d%s" % (node, PORT, ep)
                    )
                stack.extend(d.values())
            elif isinstance(d, list):
                stack.extend(d)
    for desc in out:
        out[desc] = sorted(set(out[desc]))
    return out


class Target(threading.Thread):
    """One endpoint's POSTs, in order, from a bounded queue over one kept-alive connection:
    a slow node drops its own batches and nobody else's. After a second failure in a row (a
    node that is down or restarting) it waits, doubling from BACKOFF_MIN_S to
    BACKOFF_MAX_S, and drops what queued meanwhile: retried at the batch rate, 144 targets'
    failing connects held the GIL from the receive thread, which then fell behind on every
    signal."""

    BACKOFF_MIN_S = 0.5
    BACKOFF_MAX_S = 5.0

    def __init__(self, url, timeout):
        super().__init__(daemon=True)
        self.url, self.timeout = url, timeout
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.path = u.hostname, u.port, u.path
        self.name = "%s%s" % (self.host, self.path.rsplit("_inject/", 1)[0])
        self.conn = None
        self.q = queue.Queue(maxsize=50)
        self.sent = self.dropped = self.failed = 0
        self.stale = 0  # batches dropped while backing off from a down node
        self.logged = (0, 0, 0)  # dropped, failed, stale at the last report

    def offer(self, data):
        try:
            self.q.put_nowait(data)
        except queue.Full:
            self.dropped += 1

    def post(self, data):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(
                self.host, self.port, timeout=self.timeout
            )
        self.conn.request(
            "POST", self.path, body=data, headers={"Content-Type": "application/json"}
        )
        r = self.conn.getresponse()
        r.read()
        if r.status != 200:
            raise http.client.HTTPException("HTTP %d" % r.status)

    def run(self):
        fails, wait = 0, 0.0
        while True:
            data = self.q.get()
            try:
                self.post(data)
                self.sent += 1
                fails, wait = 0, 0.0
            except Exception:
                self.failed += 1
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
                fails += 1
                if fails < 2:
                    continue
                wait = min(max(2.0 * wait, self.BACKOFF_MIN_S), self.BACKOFF_MAX_S)
                time.sleep(wait)
                while True:  # stale by now
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                    self.stale += 1


class Relay:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.pending = {}  # descriptor -> rows
        self.ages = {}  # signal name -> ages (s) this minute
        self.counts = (
            {}
        )  # signal name -> [records, unresolved, symbols, kind mismatches]
        self.gaps = 0
        nodes = set(a.nodes.split(",")) if a.nodes else None
        self.urls = targets(a.root, nodes)
        self.targets = {
            d: [Target(u, a.timeout) for u in us] for d, us in self.urls.items()
        }
        for ts in self.targets.values():
            for t in ts:
                t.start()
        self.cap = None
        self.cap_hour = None
        sigs = getattr(a, "accept_unresolved_sigs", None)
        self.unresolved_sigs = (
            ACCEPT_UNRESOLVED if sigs is None else {int(x) for x in sigs.split(",") if x}
        )
        cs = getattr(a, "conf_sigs", None)
        self.conf_sigs = (
            None if not cs else {int(x) for x in cs.split(",") if x}
        )  # None: every sign signal
        self.cap_q = queue.Queue(maxsize=CAPTURE_QUEUE_MAX)
        self.cap_dropped = 0
        if a.capture:
            threading.Thread(target=self.capture_writer, daemon=True).start()

    def capture(self, t_arr, body):
        """Queue a record for the capture writer; the receiver never waits on disk."""
        if not self.a.capture:
            return
        try:
            self.cap_q.put_nowait((t_arr, body))
        except queue.Full:
            self.cap_dropped += 1

    def capture_writer(self):
        while True:
            t_arr, body = self.cap_q.get()
            try:
                self.write_capture(t_arr, body)
            except OSError as e:
                log("capture write failed: %s" % e)
            self.cap_q.task_done()

    def drain_capture(self, timeout):
        """Wait up to timeout s for the capture writer to empty its queue."""
        t_end = time.time() + timeout
        while self.cap_q.unfinished_tasks and time.time() < t_end:
            time.sleep(0.01)

    def write_capture(self, t_arr, body):
        hour = time.strftime("%Y%m%dT%H", time.gmtime(t_arr))
        if hour != self.cap_hour:
            if self.cap:
                self.cap.close()
            os.makedirs(self.a.capture, exist_ok=True)
            self.cap = open(
                os.path.join(self.a.capture, "nav_symbols_%s.bin" % hour), "ab"
            )
            self.cap_hour = hour
            cut = t_arr - self.a.keep_hours * 3600
            for f in glob.glob(os.path.join(self.a.capture, "nav_symbols_*.bin")):
                if os.path.getmtime(f) < cut:
                    os.remove(f)
        self.cap.write(struct.pack("<dI", t_arr, len(body)) + body)
        if self.cap_q.empty():
            self.cap.flush()

    def take(self, rec, t_arr):
        name = SIG_NAME.get(rec["sig"], str(rec["sig"]))
        c = self.counts.setdefault(name, [0, 0, 0, 0])
        c[0] += 1
        c[1] += 0 if rec["resolved"] else 1
        c[2] += rec["n"]
        tx = tx_unix(rec)
        if tx is not None:
            self.ages.setdefault(name, []).append(t_arr - tx)
        descs = [d for d in sig_descs(rec["sig"]) if d in self.targets]
        unresolved_ok = self.a.accept_unresolved or rec["sig"] in self.unresolved_sigs
        # A value signal's record without values, or values on a sign signal: a sender out of step
        # with this table. Counted (the minute's line shows it) and dropped.
        if (rec["sig"] in VALUE_SIGS) != (rec["values"] is not None):
            c[3] += 1
            return
        if descs and (rec["resolved"] or unresolved_ok):
            if rec["sig"] in VALUE_SIGS:
                row = dict(
                    prn=rec["prn"],
                    sym0=rec["sym0"],
                    values=rec["values"],
                    stream_id=rec["stream_id"],
                )
                if self.posts_conf(rec):
                    row["conf"] = [x / CONF_SCALE for x in rec["conf"]]
                rows = [row]
            else:
                k = FRAMES_PER_SYMBOL.get(rec["sig"], 1)
                rows = []
                post_conf = self.posts_conf(rec)
                for i, j in self.confident_runs(rec, name):
                    row = dict(
                        prn=rec["prn"],
                        sym0=(rec["sym0"] + i) * k,
                        signs="".join(c * k for c in rec["signs"][i:j]),
                        stream_id=rec["stream_id"],
                    )
                    if post_conf:
                        row["conf"] = [
                            x / CONF_SCALE for x in rec["conf"][i:j] for _ in range(k)
                        ]
                    rows.append(row)
            with self.lock:
                for desc in descs:
                    self.pending.setdefault(desc, []).extend(rows)

    def posts_conf(self, rec):
        """--post-conf SIG,SIG: this record's rows carry its symbols' confidence ("conf",
        sigma per symbol, or per value of a code-shift-keyed signal)."""
        sigs = getattr(self, "post_conf_sigs", None)
        if sigs is None:
            p = getattr(self.a, "post_conf", "") or ""
            sigs = {int(x) for x in str(p).split(",") if x.strip()}
            self.post_conf_sigs = sigs
        return bool(rec.get("conf")) and rec["sig"] in sigs

    def confident_runs(self, rec, name):
        """[(i, j), ...]: the record's symbol runs [i, j) that go out. All of it without conf
        or with the gate off; none while its PRN is gated; else the runs at or above
        --min-conf. Withheld symbols are counted per signal (and gated PRNs named) for the
        minute's line."""
        n, cf = rec["n"], rec.get("conf")
        mc = getattr(self.a, "min_conf", 0.0) or 0.0
        gc = getattr(self.a, "prn_gate_conf", 0.0) or 0.0
        sigs = getattr(self, "conf_sigs", None)
        if cf is None or (mc <= 0.0 and gc <= 0.0) or (sigs is not None and rec["sig"] not in sigs):
            return [(0, n)]
        if not hasattr(self, "gate"):
            self.gate, self.withheld = {}, {}
        w = self.withheld.setdefault(name, [0, set()])
        if gc > 0.0:
            key = (rec["sig"], rec["prn"])
            med = sorted(cf)[n // 2] / CONF_SCALE
            T = SIG_T.get(rec["sig"], 0.001)
            alpha = 1.0 - math.exp(-n * T / max(getattr(self.a, "prn_gate_s", 10.0), 1e-3))
            ema, gated = self.gate.get(key, (med, False))
            ema += alpha * (med - ema)
            gated = ema < 1.5 * gc if gated else ema < gc
            self.gate[key] = (ema, gated)
            if gated:
                w[0] += n
                w[1].add(rec["prn"])
                return []
        if mc <= 0.0:
            return [(0, n)]
        bar = mc * CONF_SCALE
        runs, i = [], None
        for j, c in enumerate(cf):
            if c >= bar:
                if i is None:
                    i = j
            else:
                w[0] += 1
                if i is not None:
                    runs.append((i, j))
                    i = None
        if i is not None:
            runs.append((i, n))
        return runs

    def dispatch(self):
        while True:
            time.sleep(self.a.batch_ms / 1000.0)
            with self.lock:
                batch, self.pending = self.pending, {}
            for desc, rows in batch.items():
                data = json.dumps(rows, separators=(",", ":")).encode()
                for t in self.targets[desc]:
                    t.offer(data)

    def report(self):
        while True:
            time.sleep(60.0)
            parts = []
            for name, c in sorted(self.counts.items()):
                ages = sorted(self.ages.get(name, []))
                q = lambda f: (
                    "%.0f" % (1e3 * ages[min(len(ages) - 1, int(f * len(ages)))])
                    if ages
                    else "-"
                )
                parts.append(
                    "%s %d rec %d sym (%d unresolved) age ms p50 %s p99 %s max %s%s"
                    % (
                        name,
                        c[0],
                        c[2],
                        c[1],
                        q(0.5),
                        q(0.99),
                        q(1.0),
                        " (%d DROPPED: values/signs mismatch)" % c[3] if c[3] else "",
                    )
                )
            wh = getattr(self, "withheld", {})
            if wh:
                parts.append(
                    "WITHHELD (conf) "
                    + ", ".join(
                        "%s %d sym%s" % (nm, v[0], " gated PRN %s" % ",".join(map(str, sorted(v[1]))) if v[1] else "")
                        for nm, v in sorted(wh.items())
                        if v[0]
                    )
                )
                self.withheld = {}
            self.counts, self.ages = {}, {}
            tg = [t for ts in self.targets.values() for t in ts]
            slow = []
            for t in tg:
                d, f = t.dropped - t.logged[0], t.failed - t.logged[1]
                st = t.stale - t.logged[2]
                t.logged = (t.dropped, t.failed, t.stale)
                if d or f or st:
                    slow.append("%s %d/%d/%d" % (t.name, d, f, st))
            if self.cap_dropped:
                log("capture: %d records dropped (writer behind)" % self.cap_dropped)
                self.cap_dropped = 0
            log(
                "NAVSYM 60s: %s | seq gaps %d | posts %d dropped %d failed %d over %d targets"
                " (totals) | dropped/failed/stale this minute: %s"
                % (
                    "; ".join(parts) or "nothing",
                    self.gaps,
                    sum(t.sent for t in tg),
                    sum(t.dropped for t in tg),
                    sum(t.failed for t in tg),
                    len(tg),
                    ", ".join(slow) or "none",
                )
            )

    def serve(self, conn):
        last = None
        buf = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                return
            buf += chunk
            off = 0
            while len(buf) - off >= 4:
                (ln,) = struct.unpack_from("<I", buf, off)
                if ln < HEAD.size or ln > 1 << 20:
                    raise ValueError("record length %d" % ln)
                if len(buf) - off < 4 + ln:
                    break
                body = buf[off + 4 : off + 4 + ln]
                off += 4 + ln
                t_arr = time.time()
                rec = parse(body)
                self.capture(t_arr, body)
                if last is not None and rec["seq"] != last + 1:
                    self.gaps += 1
                last = rec["seq"]
                if rec["n"]:
                    self.take(rec, t_arr)
            buf = buf[off:]

    def run(self):
        host, port = self.a.listen.rsplit(":", 1)
        for d, us in sorted(self.urls.items()):
            log("targets %s: %s" % (d, " ".join(us)))
        threading.Thread(target=self.dispatch, daemon=True).start()
        threading.Thread(target=self.report, daemon=True).start()
        srv = socket.create_server((host, int(port)))
        log("listening on %s" % self.a.listen)
        while True:
            conn, peer = srv.accept()
            log("sender connected from %s:%d" % peer)
            try:
                self.serve(conn)
                log("sender closed the connection")
            except Exception as e:
                log("sender connection dropped: %s" % e)
            finally:
                conn.close()


def read_capture(path):
    with open(path, "rb") as f:
        raw = f.read()
    off = 0
    while off + 12 <= len(raw):
        t_arr, ln = struct.unpack_from("<dI", raw, off)
        off += 12
        yield t_arr, parse(raw[off : off + ln])
        off += ln


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("mode", choices=["run", "parse"])
    ap.add_argument("file", nargs="?", help="parse: a capture file")
    ap.add_argument("--listen", default="127.0.0.1:12080")
    ap.add_argument(
        "--batch-ms", type=float, default=20.0, help="ms between POSTs (20)"
    )
    ap.add_argument("--timeout", type=float, default=0.5, help="s per POST (0.5)")
    ap.add_argument("--nodes", help="only these nodes: NODE,NODE (default every node)")
    ap.add_argument("--capture", help="directory for the hourly capture files")
    ap.add_argument(
        "--keep-hours", type=float, default=24.0, help="capture kept, h (24)"
    )
    ap.add_argument(
        "--accept-unresolved",
        action="store_true",
        help="also pass symbols whose sign the sender has not resolved",
    )
    ap.add_argument(
        "--accept-unresolved-sigs",
        default=",".join(str(x) for x in sorted(ACCEPT_UNRESOLVED)),
        help="signals (wire sig numbers, SIG,SIG) whose unresolved symbols pass: a sender "
        "must keep one sign for a stream's life or start a new stream_id (default: %(default)s)",
    )
    ap.add_argument(
        "--min-conf",
        type=float,
        default=0.0,
        help="withhold a symbol whose |proj|/sigma is below this (0: off)",
    )
    ap.add_argument(
        "--prn-gate-conf",
        type=float,
        default=0.0,
        help="withhold a PRN's symbols while its record-median |proj|/sigma, averaged over "
        "--prn-gate-s, is below this; it posts again above 1.5x (0: off)",
    )
    ap.add_argument(
        "--prn-gate-s", type=float, default=10.0, help="the PRN gate's averaging time, s (10)"
    )
    ap.add_argument(
        "--post-conf",
        default="",
        help="signals (wire sig numbers, SIG,SIG) whose rows carry each symbol's or value's "
        "confidence (|proj|/sigma) as a conf array (default: none)",
    )
    ap.add_argument(
        "--conf-sigs",
        default="",
        help="signals (wire sig numbers, SIG,SIG) the confidence gates apply to "
        "(default: every sign signal)",
    )
    ap.add_argument(
        "--root", default=K, help="the checkout whose config/generated/ to read"
    )
    a = ap.parse_args()
    if a.mode == "parse":
        for t_arr, rec in read_capture(a.file):
            print(json.dumps(dict(t_arr=t_arr, **rec)))
    else:
        # Each node on its node-addrs address (gnss_broker/transport.py).
        with open(os.path.join(a.root, "config", "gnss_chains_chord.yaml")) as f:
            transport.install_dns_cache(transport.node_addrs(yaml.safe_load(f)))
        Relay(a).run()


if __name__ == "__main__":
    main()
