#!/usr/bin/env python3
"""nav_symbol_relay: the record format, the age of a symbol, target discovery, and one record
from the sender's socket to a node endpoint."""

import http.client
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


class KeepAlive(unittest.TestCase):
    def test_batches_share_one_connection(self):
        peers = []

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                peers.append(self.client_address)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        node = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=node.serve_forever, daemon=True).start()
        t = R.Target(
            "http://127.0.0.1:%d/gnss0_bds_b2b_inject/set_nav_symbols"
            % node.server_port,
            1.0,
        )
        t.start()
        try:
            for _ in range(3):
                t.offer(b"[]")
            t0 = time.time()
            while t.sent + t.failed < 3 and time.time() - t0 < 2.0:
                time.sleep(0.01)
        finally:
            node.shutdown()
        self.assertEqual((t.sent, t.failed), (3, 0))
        self.assertEqual(len(set(peers)), 1)
        self.assertEqual(t.name, "127.0.0.1/gnss0_bds_b2b")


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


class TargetBackoff(unittest.TestCase):
    def test_a_down_node_is_not_retried_at_the_batch_rate(self):
        """A node that refuses connections (down or restarting) costs a few attempts, not
        one per batch: retried every batch, the failing connects starved the receiver."""
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()  # nothing listens there now
        t = R.Target("http://127.0.0.1:%d/gnss0_x_inject/set_nav_symbols" % port, 0.5)
        t.start()
        t_end = time.time() + 2.0
        while time.time() < t_end:
            t.offer(b"[]")
            time.sleep(0.02)
        # 2 at once, then waits of 0.5 and 1 s: 3 or 4 attempts against ~100 batches
        self.assertLessEqual(t.failed, 5)
        self.assertGreater(t.stale, 50)
        self.assertEqual(t.dropped, 0)

    def test_one_failure_retries_at_once(self):
        got = []

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                got.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = "http://127.0.0.1:%d/gnss0_x_inject/set_nav_symbols" % srv.server_port
            t = R.Target(url, 0.5)
            # the first POST fails
            t.conn = http.client.HTTPConnection("127.0.0.1", 1, timeout=0.5)
            t.start()
            t.offer(b"[1]")
            t.offer(b"[2]")
            t_end = time.time() + 2.0
            while len(got) < 1 and time.time() < t_end:
                time.sleep(0.01)
        finally:
            srv.shutdown()
        self.assertEqual(t.failed, 1)
        self.assertEqual(got, [b"[2]"])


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
