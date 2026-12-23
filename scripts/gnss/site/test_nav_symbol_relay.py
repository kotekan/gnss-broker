#!/usr/bin/env python3
"""nav_symbol_relay: the record format, the age of a symbol, target discovery, the posting loop
(order, the bounded queue, failures and back-off, a dead node beside live ones, partial writes),
and one record from the sender's socket to a node endpoint."""

import http.server
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nav_symbol_relay as R  # noqa: E402


class Format(unittest.TestCase):
    def test_round_trip(self):
        signs = [1, -1, -1, 1, 1, 1, -1, 1, -1, -1, 1]
        rec = R.pack(7, "C", 2, 25, 3, True, 1_400_000_000_123, signs, 1.0, 2.0, 3.0)
        r = R.parse(rec[4:])
        self.assertEqual((r["seq"], r["sys"], r["sig"], r["prn"]), (7, "C", 2, 25))
        self.assertEqual((r["stream_id"], r["resolved"], r["n"]), (3, True, 11))
        self.assertEqual(r["sym0"], 1_400_000_000_123)
        self.assertEqual(r["signs"], "+--+++-+--+")
        self.assertEqual((r["t_dec"], r["t_out"], r["rx_utc"]), (1.0, 2.0, 3.0))

    def test_bad_magic(self):
        rec = bytearray(R.pack(1, "G", 1, 5, 0, True, 0, [1])[4:])
        rec[0] ^= 1
        with self.assertRaises(ValueError):
            R.parse(bytes(rec))

    def test_values_round_trip(self):
        # QZSS L6D: 4 ms CSK symbols, one shift 0..255 each; the sign bytes are zero
        vals = [26, 207, 252, 29, 0, 3, 255]
        rec = R.pack(9, "J", 11, 201, 4, True, 70_000_000_000_000, [], values=vals)
        r = R.parse(rec[4:])
        self.assertEqual((r["sys"], r["sig"], r["prn"], r["n"]), ("J", 11, 201, 7))
        self.assertEqual(r["values"], vals)
        self.assertEqual(r["signs"], "+" * 7)
        self.assertTrue(r["resolved"])

    def test_values_after_conf(self):
        # flag bit 1 (conf) and bit 2 (values): the values follow the conf bytes
        vals = [1, 2, 3]
        body = bytearray(R.pack(1, "J", 12, 211, 0, True, 5, [], values=vals)[4:])
        flags_at = 4 + 2 + 4 + 1 + 1 + 2 + 4
        body[flags_at] |= 2
        nb = (len(vals) + 7) // 8
        body[R.HEAD.size + nb : R.HEAD.size + nb] = bytes([9, 9, 9])
        self.assertEqual(R.parse(bytes(body))["values"], vals)

    def test_short_values(self):
        rec = R.pack(1, "J", 11, 201, 0, True, 5, [], values=[1, 2, 3])[4:]
        with self.assertRaises(ValueError):
            R.parse(rec[:-1])

    def test_sign_records_have_no_values(self):
        r = R.parse(R.pack(1, "G", 1, 5, 0, True, 0, [1, -1])[4:])
        self.assertIsNone(r["values"])

    def test_transmit_time(self):
        # B2b: index in BDT ms; 14 s behind GPST, then GPST - 18 s to UTC
        r = dict(sig=2, sys="C", sym0=1_400_000_000_000)
        self.assertAlmostEqual(R.tx_unix(r), R.GPS_EPOCH_UNIX + 1_400_000_000 + 14 - 18)
        r = dict(sig=1, sys="G", sym0=70_000_000_000)
        self.assertAlmostEqual(R.tx_unix(r), R.GPS_EPOCH_UNIX + 1_400_000_000 - 18)


class Targets(unittest.TestCase):
    def test_rows_with_the_endpoint(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "config", "generated"))
            cfg = {
                "gnss0_n2dual": {
                    "commands": [
                        {
                            "chains": {
                                "gnss0_bds_b2b": {
                                    "signal": "BDS_B2B_I",
                                    "set_nav_symbols_endpoint": "/gnss0_bds_b2b_inject/set_nav_symbols",
                                },
                                "gnss0_gal_e5b": {"signal": "GAL_E5B_Q"},
                            }
                        }
                    ]
                }
            }
            with open(os.path.join(root, R.GEN % "cx99"), "w") as f:
                json.dump(cfg, f)
            t = R.targets(root)
        self.assertEqual(list(t), ["BDS_B2B_I"])
        self.assertEqual(len(t["BDS_B2B_I"]), 1)
        self.assertTrue(
            t["BDS_B2B_I"][0].endswith("/gnss0_bds_b2b_inject/set_nav_symbols")
        )


class Take(unittest.TestCase):
    def relay(self):
        r = R.Relay.__new__(R.Relay)
        r.a = types.SimpleNamespace(accept_unresolved=False)
        r.unresolved_sigs = R.ACCEPT_UNRESOLVED
        r.lock = threading.Lock()
        r.pending, r.ages, r.counts = {}, {}, {}
        r.targets = {"QZSS_L6D": [], "GPS_L2C_CM": []}
        return r

    def test_values_and_signs_rows(self):
        r = self.relay()
        now = time.time()
        r.take(
            R.parse(R.pack(1, "J", 11, 201, 4, True, 7, [], values=[26, 207])[4:]), now
        )
        r.take(R.parse(R.pack(2, "G", 1, 5, 3, True, 8, [1, -1])[4:]), now)
        self.assertEqual(
            r.pending["QZSS_L6D"],
            [dict(prn=201, sym0=7, values=[26, 207], stream_id=4)],
        )
        self.assertEqual(
            r.pending["GPS_L2C_CM"], [dict(prn=5, sym0=8, signs="+-", stream_id=3)]
        )

    def test_guowang_symbols_post_as_frames(self):
        # A 4 ms GuoWang ranging symbol is two 2 ms frames: index and sign both doubled.
        r = self.relay()
        r.targets = dict(
            r.targets, GW_1202=["http://cx43:12048/gnss0_gw_1202_inject/set_nav_symbols"]
        )
        r.take(R.parse(R.pack(3, "W", 9, 703, 6, True, 1000, [1, -1, -1])[4:]), time.time())
        self.assertEqual(
            r.pending["GW_1202"], [dict(prn=703, sym0=2000, signs="++----", stream_id=6)]
        )

    def test_unresolved_guowang_passes_only_when_listed(self):
        # A restarted GW stream's head goes out unresolved; the relay passes it only for the
        # signals --accept-unresolved-sigs names (default: GLONASS P alone).
        rec = R.parse(R.pack(3, "W", 9, 703, 6, False, 1000, [1, -1])[4:])
        r = self.relay()
        r.targets = dict(r.targets, GW_1202=["http://cx43:12048/gnss0_gw_1202_inject/x"])
        r.take(rec, time.time())
        self.assertNotIn("GW_1202", r.pending)
        r.unresolved_sigs = {9, 10}
        r.take(rec, time.time())
        self.assertEqual(
            r.pending["GW_1202"], [dict(prn=703, sym0=2000, signs="++--", stream_id=6)]
        )

    def test_unresolved_sigs_from_the_option(self):
        a = types.SimpleNamespace(
            listen="127.0.0.1:0", batch_ms=10.0, timeout=1.0, nodes=None, capture=None,
            keep_hours=1.0, accept_unresolved=False, root=".", accept_unresolved_sigs="9,10",
        )
        orig = R.targets
        R.targets = lambda root, nodes=None: {}
        try:
            self.assertEqual(R.Relay(a).unresolved_sigs, {9, 10})
            del a.accept_unresolved_sigs
            self.assertEqual(R.Relay(a).unresolved_sigs, R.ACCEPT_UNRESOLVED)
        finally:
            R.targets = orig

    def test_sbas_l5_symbols_post_one_per_code_period(self):
        # A 2 ms SBAS L5 symbol is one SBAS_L5_I_MC code period: posted as streamed.
        r = self.relay()
        r.targets = dict(
            r.targets, SBAS_L5_I_MC=["http://cx43:12048/gnss0_sbas_l5_inject/set_nav_symbols"]
        )
        r.take(R.parse(R.pack(3, "S", 13, 133, 4, True, 5000, [1, -1, 1])[4:]), time.time())
        self.assertEqual(
            r.pending["SBAS_L5_I_MC"], [dict(prn=133, sym0=5000, signs="+-+", stream_id=4)]
        )

    def test_value_signal_without_values_is_dropped(self):
        r = self.relay()
        r.take(R.parse(R.pack(1, "J", 11, 201, 4, True, 7, [1, 1])[4:]), time.time())
        self.assertNotIn("QZSS_L6D", r.pending)
        self.assertEqual(r.counts["L6D"][3], 1)

    def test_values_on_a_sign_signal_are_dropped(self):
        r = self.relay()
        r.take(
            R.parse(R.pack(1, "G", 1, 5, 0, True, 8, [], values=[3, 200])[4:]),
            time.time(),
        )
        self.assertNotIn("GPS_L2C_CM", r.pending)
        self.assertEqual(r.counts["L2C_CM"][3], 1)


class Confidence(unittest.TestCase):
    """--min-conf / --prn-gate-conf: low-confidence symbols are withheld, so the node despreads
    the records that need them unwiped instead of with a sign that may be wrong."""

    def relay(self, **kw):
        r = Take.relay(Take())
        r.a = types.SimpleNamespace(accept_unresolved=False, **kw)
        r.conf_sigs = None
        r.targets = dict(r.targets, BDS_B2B_I=["x"], GW_1202=["y"])
        return r

    def rec(self, sig, prn, sym0, signs, conf, sys_="C"):
        return R.parse(R.pack(1, sys_, sig, prn, 7, True, sym0, signs, conf=conf)[4:])

    def test_conf_round_trip(self):
        r = self.rec(2, 25, 100, [1, -1, 1], [255, 16, 0])
        self.assertEqual(r["conf"], [255, 16, 0])
        self.assertIsNone(R.parse(R.pack(1, "C", 2, 25, 7, True, 100, [1])[4:])["conf"])

    def test_gates_off_post_the_record_whole(self):
        r = self.relay()
        r.take(self.rec(2, 25, 100, [1, -1, 1], [255, 0, 255]), time.time())
        self.assertEqual(
            r.pending["BDS_B2B_I"], [dict(prn=25, sym0=100, signs="+-+", stream_id=7)]
        )

    def test_low_symbols_are_withheld(self):
        r = self.relay(min_conf=2.0)
        rec = self.rec(2, 25, 100, [1, -1, 1, -1, 1, -1], [255, 255, 31, 255, 32, 0])
        r.take(rec, time.time())
        self.assertEqual(
            r.pending["BDS_B2B_I"],
            [
                dict(prn=25, sym0=100, signs="+-", stream_id=7),
                dict(prn=25, sym0=103, signs="-+", stream_id=7),
            ],
        )
        self.assertEqual(r.withheld["B2B_I"][0], 2)

    def test_guowang_frames_follow_the_runs(self):
        r = self.relay(min_conf=2.0)
        r.take(self.rec(9, 703, 1000, [1, -1, -1], [255, 0, 255], sys_="W"), time.time())
        self.assertEqual(
            r.pending["GW_1202"],
            [
                dict(prn=703, sym0=2000, signs="++", stream_id=7),
                dict(prn=703, sym0=2004, signs="--", stream_id=7),
            ],
        )

    def test_a_weak_prn_is_gated_and_comes_back_above_1p5x(self):
        # 1 ms B2b symbols, 1000 per record = 1 s; a 1 s average follows within a few records
        r = self.relay(prn_gate_conf=4.0, prn_gate_s=1.0)
        weak, mid, strong = [16] * 1000, [80] * 1000, [255] * 1000  # 1, 5, 15.9 sigma
        for k in range(6):
            r.take(self.rec(2, 32, 1000 * k, [1] * 1000, weak), time.time())
        self.assertTrue(r.gate[(2, 32)][1])
        n_before = len(r.pending.get("BDS_B2B_I", []))
        for k in range(6, 12):
            r.take(self.rec(2, 32, 1000 * k, [1] * 1000, mid), time.time())
        self.assertTrue(r.gate[(2, 32)][1], "5 sigma is above the gate but below 1.5x 4")
        self.assertEqual(len(r.pending.get("BDS_B2B_I", [])), n_before)
        for k in range(12, 18):
            r.take(self.rec(2, 32, 1000 * k, [1] * 1000, strong), time.time())
        self.assertFalse(r.gate[(2, 32)][1])
        self.assertGreater(len(r.pending["BDS_B2B_I"]), n_before)
        self.assertIn(32, r.withheld["B2B_I"][1])

    def test_post_conf_sends_sigma_per_frame(self):
        r = self.relay(min_conf=2.0, post_conf="9")
        r.take(self.rec(9, 703, 1000, [1, -1, -1], [255, 0, 64], sys_="W"), time.time())
        self.assertEqual(
            r.pending["GW_1202"],
            [
                dict(prn=703, sym0=2000, signs="++", stream_id=7, conf=[15.9375, 15.9375]),
                dict(prn=703, sym0=2004, signs="--", stream_id=7, conf=[4.0, 4.0]),
            ],
        )

    def test_post_conf_on_l6_values_only_where_listed(self):
        r = self.relay(post_conf="11")
        r.targets = dict(r.targets, QZSS_L6D=["z"])
        rec = R.parse(R.pack(1, "J", 11, 201, 4, True, 7, [], values=[26, 207], conf=[48, 8])[4:])
        r.take(rec, time.time())
        self.assertEqual(
            r.pending["QZSS_L6D"],
            [dict(prn=201, sym0=7, values=[26, 207], stream_id=4, conf=[3.0, 0.5])],
        )
        r2 = self.relay(post_conf="")
        r2.targets = dict(r2.targets, QZSS_L6D=["z"])
        r2.take(rec, time.time())
        self.assertNotIn("conf", r2.pending["QZSS_L6D"][0])
        r3 = self.relay(post_conf="11")
        r3.take(self.rec(2, 25, 100, [1, -1], [255, 0]), time.time())
        self.assertNotIn("conf", r3.pending["BDS_B2B_I"][0])

    def test_conf_sigs_limit_the_gates(self):
        r = self.relay(min_conf=2.0)
        r.conf_sigs = {9}
        r.take(self.rec(2, 25, 100, [1, -1], [255, 0]), time.time())
        self.assertEqual(
            r.pending["BDS_B2B_I"], [dict(prn=25, sym0=100, signs="+-", stream_id=7)]
        )


class Response(unittest.TestCase):
    def test_content_length_across_reads(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 3\r\n\r\n"
        self.assertIsNone(R.response(head[:20], False))
        self.assertIsNone(R.response(head + b"ab", False))
        self.assertEqual(R.response(head + b"abc", False), (200, False))
        self.assertEqual(R.response(head + b"abcd", False), (200, True))  # bytes unasked for

    def test_connection_close(self):
        r = b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        self.assertEqual(R.response(r, False), (200, True))

    def test_http10_body_ends_at_the_close(self):
        r = b"HTTP/1.0 200 OK\r\nServer: x\r\n\r\n"
        self.assertIsNone(R.response(r, False))
        self.assertEqual(R.response(r, True), (200, True))
        r = b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\nContent-Length: 0\r\n\r\n"
        self.assertEqual(R.response(r, False), (200, False))

    def test_errors(self):
        r = b"HTTP/1.1 400 Bad Request\r\nContent-Length: 40\r\n\r\n{"
        self.assertEqual(R.response(r, False), (400, True))
        with self.assertRaises(ConnectionError):
            R.response(b"HTTP/1.1 200 OK\r\nContent-Le", True)
        with self.assertRaises(ConnectionError):
            R.response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{", True)
        with self.assertRaises(ValueError):
            R.response(b"HTTP/1.1 2x0 OK\r\n\r\n", False)


class Node:
    """A node's REST server on 127.0.0.1, answering like kotekan's (HTTP/1.1, Content-Length),
    with got = [(monotonic arrival, client port, body), ...]. hang: never answers; close:
    answers with Connection: close; status(body): the status to answer; idle_s: closes a
    connection idle that long; delay_s: before each answer; read_after_s: before reading a
    body; rcvbuf: its sockets' receive buffer."""

    def __init__(self, hang=False, close=False, status=None, idle_s=None, delay_s=0.0,
                 read_after_s=0.0, rcvbuf=None):
        self.got = []
        node = self

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = idle_s

            def do_POST(self):
                time.sleep(read_after_s)
                body = self.rfile.read(int(self.headers["Content-Length"]))
                node.got.append((time.monotonic(), self.client_address[1], body))
                if hang:
                    time.sleep(30.0)
                    return
                time.sleep(delay_s)
                self.send_response(status(body) if status else 200)
                if close:
                    self.send_header("Connection", "close")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H, False)
        if rcvbuf:
            self.srv.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
        self.srv.server_bind()
        self.srv.server_activate()
        self.port = self.srv.server_port
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def url(self, path="/gnss0_x_inject/set_nav_symbols"):
        return "http://127.0.0.1:%d%s" % (self.port, path)

    def bodies(self):
        return [b for _, _, b in self.got]

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    return port


def drive(p, ts, secs, offer=None, until=None, period=0.02):
    """Run p for up to secs s as Relay.dispatch does, calling offer() every period, until
    until() holds."""
    t_end = time.monotonic() + secs
    t_next = time.monotonic()
    while not (until and until()):
        now = time.monotonic()
        if now >= t_end:
            break
        if now >= t_next:
            t_next += period
            if t_next <= now:
                t_next = now + period
            p.expire(ts, now)
            if offer:
                offer()
        p.poll(max(0.0, min(t_next, t_end) - time.monotonic()))


class Posting(unittest.TestCase):
    def setUp(self):
        self.nodes, self.posters = [], []

    def tearDown(self):
        for p in self.posters:
            for t in list(p.fds.values()):
                p.close(t)
            p.ep.close()
        for n in self.nodes:
            n.stop()

    def node(self, **kw):
        n = Node(**kw)
        self.nodes.append(n)
        return n

    def poster(self):
        p = R.Poster()
        self.posters.append(p)
        return p

    def test_batches_share_one_connection(self):
        n = self.node()
        t = R.Target(n.url("/gnss0_bds_b2b_inject/set_nav_symbols"), 1.0)
        p = self.poster()
        for k in range(3):
            p.offer(t, b"[%d]" % k)
        drive(p, [t], 2.0, until=lambda: t.sent + t.failed >= 3)
        self.assertEqual((t.sent, t.failed), (3, 0))
        self.assertEqual(n.bodies(), [b"[0]", b"[1]", b"[2]"])
        self.assertEqual(len({port for _, port, _ in n.got}), 1)
        self.assertEqual(t.name, "127.0.0.1/gnss0_bds_b2b")

    def test_order_and_the_bounded_queue(self):
        # One in flight and QUEUE_MAX queued behind it; the rest are dropped, counted.
        n = self.node(delay_s=0.002)
        t = R.Target(n.url(), 1.0)
        p = self.poster()
        bodies = [b"[%d]" % k for k in range(60)]
        for b in bodies:
            p.offer(t, b)
        drive(p, [t], 5.0, until=lambda: t.sent + t.failed >= 51)
        self.assertEqual(n.bodies(), bodies[:51])
        self.assertEqual((t.sent, t.dropped, t.failed), (51, 9, 0))

    def test_a_dead_target_does_not_delay_the_others(self):
        # A node that takes the request and never answers, and one that refuses connections,
        # beside a healthy one: every body reaches the healthy one, in order and on time.
        ok, hung = self.node(), self.node(hang=True)
        t_ok, t_hung = R.Target(ok.url(), 0.3), R.Target(hung.url(), 0.3)
        t_down = R.Target("http://127.0.0.1:%d/gnss0_x_inject/set_nav_symbols" % free_port(), 0.3)
        ts = [t_ok, t_hung, t_down]
        p = self.poster()
        offered = []

        def offer():
            b = b"[%.6f]" % time.monotonic()
            offered.append(b)
            for t in ts:
                p.offer(t, b)

        drive(p, ts, 2.0, offer)
        drive(p, ts, 1.0, until=lambda: t_ok.sent >= len(offered))
        self.assertEqual(ok.bodies(), offered)
        lag = max(t_arr - float(b[1:-1]) for t_arr, _, b in ok.got)
        self.assertLess(lag, 0.1)
        self.assertEqual((t_ok.failed, t_ok.dropped, t_ok.stale), (0, 0, 0))
        # 0.3 s timeouts, then back-offs of 0.5 and 1 s: a few requests, not one per batch
        self.assertGreaterEqual(t_hung.failed, 2)
        self.assertLessEqual(len(hung.got), 4)
        self.assertGreater(t_hung.stale + t_hung.dropped, 30)
        self.assertLessEqual(t_down.failed, 5)
        self.assertGreater(t_down.stale, 50)

    def test_a_down_node_is_not_retried_at_the_batch_rate(self):
        """A node that refuses connections (down or restarting) costs a few attempts, not
        one per batch."""
        t = R.Target("http://127.0.0.1:%d/gnss0_x_inject/set_nav_symbols" % free_port(), 0.5)
        p = self.poster()
        drive(p, [t], 2.0, lambda: p.offer(t, b"[]"))
        # 2 at once, then waits of 0.5 and 1 s: 3 or 4 attempts against ~100 batches
        self.assertLessEqual(t.failed, 5)
        self.assertGreater(t.stale, 50)
        self.assertEqual(t.dropped, 0)

    def test_one_failure_retries_at_once(self):
        n = self.node(status=lambda body: 500 if body == b"[1]" else 200)
        t = R.Target(n.url(), 0.5)
        p = self.poster()
        p.offer(t, b"[1]")
        p.offer(t, b"[2]")
        drive(p, [t], 2.0, until=lambda: t.sent + t.failed >= 2)
        self.assertEqual(n.bodies(), [b"[1]", b"[2]"])
        self.assertEqual((t.sent, t.failed, t.resume), (1, 1, 0.0))
        self.assertLess(n.got[1][0] - n.got[0][0], 0.1)
        self.assertNotEqual(n.got[0][1], n.got[1][1])  # a failure closes the connection

    def test_backoff_doubles_to_its_cap_and_ends_with_a_success(self):
        t = R.Target("http://127.0.0.1:%d/gnss0_x_inject/set_nav_symbols" % free_port(), 0.5)
        p = self.poster()
        waits = []
        for _ in range(7):
            p.fail(t)
            waits.append(t.wait)
        self.assertEqual(waits, [0.0, 0.5, 1.0, 2.0, 4.0, 5.0, 5.0])
        n = self.node()
        t2 = R.Target(n.url(), 0.5)
        t2.fails, t2.wait = 3, 2.0
        p.offer(t2, b"[]")
        drive(p, [t2], 2.0, until=lambda: t2.sent)
        self.assertEqual((t2.sent, t2.fails, t2.wait), (1, 0, 0.0))

    def test_reconnects_after_the_node_closes_an_idle_connection(self):
        n = self.node(idle_s=0.1)
        t = R.Target(n.url(), 0.5)
        p = self.poster()
        p.offer(t, b"[1]")
        drive(p, [t], 2.0, until=lambda: t.sent)
        drive(p, [t], 2.0, until=lambda: t.sock is None)  # the node's close, seen while idle
        p.offer(t, b"[2]")
        drive(p, [t], 2.0, until=lambda: t.sent >= 2)
        self.assertEqual((t.sent, t.failed), (2, 0))
        self.assertEqual(n.bodies(), [b"[1]", b"[2]"])
        self.assertNotEqual(n.got[0][1], n.got[1][1])

    def test_connection_close_answers(self):
        n = self.node(close=True)
        t = R.Target(n.url(), 0.5)
        p = self.poster()
        for k in range(3):
            p.offer(t, b"[%d]" % k)
        drive(p, [t], 2.0, until=lambda: t.sent + t.failed >= 3)
        self.assertEqual((t.sent, t.failed), (3, 0))
        self.assertEqual(len({port for _, port, _ in n.got}), 3)

    def test_partial_writes(self):
        # A body far past the socket buffers, to a node that reads it late: written in parts
        # as the socket drains, while the loop keeps serving.
        n = self.node(read_after_s=0.3, rcvbuf=65536)
        t = R.Target(n.url(), 2.0)
        p = self.poster()
        body = bytes(range(256)) * (64 * 1024)  # 16 MB
        p.offer(t, body)
        drive(p, [t], 2.0, until=lambda: t.off)
        self.assertLess(t.off, len(t.out))
        self.assertTrue(t.mask & R.select.EPOLLOUT)
        drive(p, [t], 5.0, until=lambda: t.sent + t.failed)
        self.assertEqual((t.sent, t.failed), (1, 0))
        self.assertEqual(n.bodies(), [body])
        self.assertEqual(t.mask, R.select.EPOLLIN)


class CaptureOffTheReceiveThread(unittest.TestCase):
    def test_a_stalled_capture_does_not_hold_up_the_records(self):
        """The capture writes to NFS, which can stall; the receiver keeps reading."""
        with tempfile.TemporaryDirectory() as cap:
            a = types.SimpleNamespace(
                listen="127.0.0.1:0",
                batch_ms=10.0,
                timeout=1.0,
                nodes=None,
                capture=cap,
                keep_hours=1.0,
                accept_unresolved=False,
                root=".",
            )
            orig = R.targets
            R.targets = lambda root, nodes=None: {}
            try:
                relay = R.Relay(a)
            finally:
                R.targets = orig
            stall = threading.Event()
            written = []

            def slow_write(t_arr, body):
                stall.wait(5.0)
                written.append(body)

            relay.write_capture = slow_write
            taken = []
            relay.take = lambda rec, t_arr: taken.append(rec["seq"])
            a_sock, b_sock = socket.socketpair()
            th = threading.Thread(target=relay.serve, args=(b_sock,), daemon=True)
            th.start()
            n = 200
            recs = [R.pack(i + 1, "C", 2, 25, 4, True, 1000 + i, [1]) for i in range(n)]
            a_sock.sendall(b"".join(recs))
            a_sock.close()
            th.join(2.0)
            self.assertFalse(th.is_alive())
            self.assertEqual(taken, list(range(1, n + 1)))
            self.assertLessEqual(len(written), 1)  # the writer is stuck on its first
            stall.set()
            relay.drain_capture(5.0)
            self.assertEqual(len(written), n)


class EndToEnd(unittest.TestCase):
    def test_resolved_symbols_reach_the_node(self):
        got = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                got.append(
                    (
                        self.path,
                        json.loads(
                            self.rfile.read(int(self.headers["Content-Length"]))
                        ),
                    )
                )
                self.send_response(200)
                self.end_headers()

            def log_message(self, *a):
                pass

        node = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=node.serve_forever, daemon=True).start()
        url = (
            "http://127.0.0.1:%d/gnss0_bds_b2b_inject/set_nav_symbols"
            % node.server_port
        )
        url_p = (
            "http://127.0.0.1:%d/gnss1_glo_l2p_inject/set_nav_symbols"
            % node.server_port
        )
        url_3 = (
            "http://127.0.0.1:%d/gnss0_bds_b3i_inject/set_nav_symbols"
            % node.server_port
        )
        url_1i = (
            "http://127.0.0.1:%d/gnss1_bds_b1i_inject/set_nav_symbols"
            % node.server_port
        )
        url_2of = (
            "http://127.0.0.1:%d/gnss0_glo_l2of_inject/set_nav_symbols"
            % node.server_port
        )
        url_1of = (
            "http://127.0.0.1:%d/gnss1_glo_l1of_inject/set_nav_symbols"
            % node.server_port
        )
        orig = R.targets
        R.targets = lambda root, nodes=None: {
            "BDS_B2B_I": [url],
            "GLO_L2P": [url_p],
            "BDS_B3I_NH": [url_3],
            "BDS_B1I_NH": [url_1i],
            "GLO_L2OF_MC": [url_2of],
            "GLO_L1OF_MC": [url_1of],
        }
        try:
            with tempfile.TemporaryDirectory() as cap:
                a = types.SimpleNamespace(
                    listen="127.0.0.1:0",
                    batch_ms=10.0,
                    timeout=1.0,
                    nodes=None,
                    capture=cap,
                    keep_hours=1.0,
                    accept_unresolved=False,
                    root=".",
                )
                relay = R.Relay(a)
                threading.Thread(target=relay.dispatch, daemon=True).start()
                a_sock, b_sock = socket.socketpair()
                th = threading.Thread(target=relay.serve, args=(b_sock,), daemon=True)
                th.start()
                a_sock.sendall(
                    R.pack(1, "C", 2, 25, 4, True, 1000, [1, -1, 1])
                    + R.pack(
                        2, "C", 2, 26, 4, False, 1000, [1, 1]
                    )  # unresolved: held back
                    + R.pack(3, "G", 1, 5, 0, True, 0, [])  # heartbeat
                    + R.pack(4, "G", 3, 9, 0, True, 500, [1])  # L5: no CHORD target
                    # GLONASS P: unresolved, and passed anyway (ACCEPT_UNRESOLVED).
                    + R.pack(5, "R", 10, 12, 7, False, 370000000000, [1, -1, -1])
                    # B3I D1: 20 ms symbols on BDT, resolved from the subframe preamble; the
                    # same message wipes B1I.
                    + R.pack(6, "C", 7, 24, 9, True, 70000000000, [-1, 1])
                    + R.pack(7, "C", 7, 25, 9, False, 70000000000, [1])  # held back
                    # GLONASS L2OF: one stream wipes both FDMA C/A chains, L2OF and L1OF.
                    + R.pack(8, "R", 8, 5, 11, True, 148000000000, [1, 1, -1])
                )
                a_sock.close()
                th.join(2.0)
                relay.drain_capture(2.0)
                t0 = time.time()
                while len(got) < 6 and time.time() - t0 < 2.0:
                    time.sleep(0.01)
                caps = [
                    r
                    for f in os.listdir(cap)
                    for _, r in R.read_capture(os.path.join(cap, f))
                ]
        finally:
            R.targets = orig
            node.shutdown()
        self.assertEqual(len(got), 6)
        posts = dict(got)
        self.assertEqual(
            posts["/gnss0_bds_b2b_inject/set_nav_symbols"],
            [dict(prn=25, sym0=1000, signs="+-+", stream_id=4)],
        )
        self.assertEqual(
            posts["/gnss1_glo_l2p_inject/set_nav_symbols"],
            [dict(prn=12, sym0=370000000000, signs="+--", stream_id=7)],
        )
        d1 = dict(prn=24, sym0=70000000000, signs="-+", stream_id=9)
        self.assertEqual(posts["/gnss0_bds_b3i_inject/set_nav_symbols"], [d1])
        self.assertEqual(posts["/gnss1_bds_b1i_inject/set_nav_symbols"], [d1])
        glo = dict(prn=5, sym0=148000000000, signs="++-", stream_id=11)
        self.assertEqual(posts["/gnss0_glo_l2of_inject/set_nav_symbols"], [glo])
        self.assertEqual(posts["/gnss1_glo_l1of_inject/set_nav_symbols"], [glo])
        self.assertEqual([r["seq"] for r in caps], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(relay.gaps, 0)


if __name__ == "__main__":
    unittest.main()
