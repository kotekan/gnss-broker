#!/usr/bin/env python3
"""mirror_relay: the record layouts, a sender's records to two nodes in order, a node that
falls behind dropped, a new sender replacing the old, and the capture file."""
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mirror_relay as R  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Layout(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(R.MIRR_HEAD.size, 52)
        self.assertEqual(R.MPHS.size, 92)

    def test_mirr(self):
        t = 1480369220 * 10**9 + 12345 * R.HOP_NS + 790
        rec = R.mirr_bytes(t, 6180, 3, 5, 7)
        self.assertEqual(len(rec), 4 + 48 + 3 * 4 + 3 * 3)
        f = R.MIRR_HEAD.unpack_from(rec)
        self.assertEqual(f[0], len(rec) - 4)
        self.assertEqual(rec[4:8], b"MIRR")
        self.assertEqual((f[4], f[5], f[6], f[7]), (7, 1480369220, 12345, 790))
        self.assertEqual((f[8], f[9], f[10]), (6180, 3, 5))
        self.assertAlmostEqual(
            R.record_time(rec), 1480369220 + (12349 * R.HOP_NS + 790) * 1e-9
        )

    def test_mphs(self):
        t = 1480369221 * 10**9 + 77 * R.HOP_NS + 3350
        rec = R.mphs_bytes(3, 17, t, 4000.0, 2.75)
        self.assertEqual(rec[4:8], b"MPHS")
        f = R.MPHS.unpack_from(rec)
        self.assertEqual((f[0], f[7], f[9]), (88, 17, 1480369220))
        self.assertEqual(f[9] * 10**9 + f[10] * R.HOP_NS + f[11], t)
        self.assertEqual((f[12], f[13], f[14]), (2, 0.75, 4000.0))
        self.assertAlmostEqual(R.record_time(rec), t * 1e-9)


class Wbit(unittest.TestCase):
    """The W dump stream: relayed whole and in order with its own lag allowance, its time the
    record's sending time, and captured only on request."""

    def test_layout_and_time(self):
        r = R.wbit_bytes(7, 20, 123456789, 6975, 1480890000.25)
        self.assertEqual(len(r), 4 + 52 + 6975)
        self.assertEqual(struct.unpack_from("<I", r, 4)[0], R.WBIT_MAGIC)
        self.assertEqual(struct.unpack_from("<q", r, 4 + 20)[0], 123456789)
        self.assertEqual(R.record_time(r), 1480890000.25)

    def test_relayed_and_not_captured(self):
        tmp = tempfile.TemporaryDirectory()
        p = [free_port() for _ in range(2)]
        a = types.SimpleNamespace(
            queue=4, queue_wbit=64, capture=tmp.name, capture_mirr=False,
            capture_wbit=False, keep_hours=1.0,
        )  # fmt: skip
        s = R.Stream("wbit", R.WBIT_MAGIC, a, R.Capture(a), a.queue_wbit)
        self.assertEqual(s.queue, 64)
        threading.Thread(
            target=s.take_senders, args=("127.0.0.1:%d" % p[0],), daemon=True
        ).start()
        threading.Thread(
            target=s.serve_nodes, args=("127.0.0.1", p[1]), daemon=True
        ).start()
        time.sleep(0.2)
        node = socket.create_connection(("127.0.0.1", p[1]))
        node.settimeout(5)
        for _ in range(50):
            with s.lock:
                if len(s.nodes) == 1:
                    break
            time.sleep(0.05)
        snd = socket.create_connection(("127.0.0.1", p[0]))
        recs = [
            R.wbit_bytes(k, 5 + k % 2, 1000 + 6975 * k, 6975, R.gps_now())
            for k in range(20)
        ]
        for r in recs:
            snd.sendall(r)
        for r in recs:
            self.assertEqual(R.read_record(node, R.WBIT_MAGIC), r)
        snd.close()
        node.close()
        self.assertEqual(os.listdir(tmp.name), [])
        tmp.cleanup()


class Relay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        p = [free_port() for _ in range(4)]
        self.a = types.SimpleNamespace(
            listen_mirr="127.0.0.1:%d" % p[0],
            listen_mphs="127.0.0.1:%d" % p[1],
            serve="127.0.0.1",
            serve_mirr=p[2],
            serve_mphs=p[3],
            queue=4,
            capture=self.tmp.name,
            capture_mirr=True,
            keep_hours=1.0,
        )
        self.cap = R.Capture(self.a)
        self.s = R.Stream("mirr", R.MIRR_MAGIC, self.a, self.cap)
        threading.Thread(
            target=self.s.take_senders, args=(self.a.listen_mirr,), daemon=True
        ).start()
        threading.Thread(
            target=self.s.serve_nodes, args=("127.0.0.1", p[2]), daemon=True
        ).start()
        time.sleep(0.2)

    def tearDown(self):
        self.tmp.cleanup()

    def node(self):
        c = socket.create_connection(("127.0.0.1", self.a.serve_mirr))
        c.settimeout(5)
        return c

    def wait_nodes(self, n):
        for _ in range(50):
            with self.s.lock:
                if len(self.s.nodes) == n:
                    return
            time.sleep(0.05)
        self.fail("nodes never reached %d" % n)

    def test_two_nodes_in_order(self):
        n1, n2 = self.node(), self.node()
        self.wait_nodes(2)
        snd = socket.create_connection(
            ("127.0.0.1", int(self.a.listen_mirr.rsplit(":", 1)[1]))
        )
        recs = [
            R.mirr_bytes(10**18 + k * 3125 * R.HOP_NS, 6180, 2, 3125, k)
            for k in range(3)
        ]
        for r in recs:
            snd.sendall(r)
        for n in (n1, n2):
            for r in recs:
                got = R.read_record(n, R.MIRR_MAGIC)
                self.assertEqual(got, r)
        snd.close()
        n1.close()
        n2.close()
        caps = os.listdir(self.tmp.name)
        self.assertEqual(len(caps), 1)
        back = list(R.read_capture(os.path.join(self.tmp.name, caps[0])))
        self.assertEqual([r for _, r in back], recs)

    def test_slow_node_dropped(self):
        n1 = self.node()  # never reads
        n1.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        self.wait_nodes(1)
        snd = socket.create_connection(
            ("127.0.0.1", int(self.a.listen_mirr.rsplit(":", 1)[1]))
        )
        r = R.mirr_bytes(10**18, 6180, 211, 3125, 0)
        for _ in range(
            64
        ):  # 21 MB: far more than the socket buffers and the 4-record queue
            snd.sendall(r)
        for _ in range(100):
            with self.s.lock:
                if self.s.n_dropped:
                    break
            time.sleep(0.05)
        self.assertEqual(self.s.n_dropped, 1)
        snd.close()
        n1.close()

    def test_new_sender_replaces_the_old(self):
        n1 = self.node()
        self.wait_nodes(1)
        port = int(self.a.listen_mirr.rsplit(":", 1)[1])
        old = socket.create_connection(("127.0.0.1", port))
        old.sendall(R.mirr_bytes(10**18, 6180, 2, 5, 0))
        got = R.read_record(n1, R.MIRR_MAGIC)
        self.assertEqual(struct.unpack_from("<I", got, 12)[0], 0)
        new = socket.create_connection(("127.0.0.1", port))
        time.sleep(0.2)
        # the old sender's later records are not relayed: its connection is shut
        try:
            old.sendall(R.mirr_bytes(10**18, 6180, 2, 5, 99))
        except OSError:
            pass
        new.sendall(R.mirr_bytes(10**18, 6180, 2, 5, 1))
        got = R.read_record(n1, R.MIRR_MAGIC)
        self.assertEqual(struct.unpack_from("<I", got, 12)[0], 1)
        for c in (old, new, n1):
            c.close()

    def test_bad_magic_closes_the_sender(self):
        snd = socket.create_connection(
            ("127.0.0.1", int(self.a.listen_mirr.rsplit(":", 1)[1]))
        )
        snd.sendall(R.mphs_bytes(0, 5, 10**18, 0.0, 0.0))  # MPHS on the MIRR port
        snd.settimeout(5)
        self.assertEqual(snd.recv(1), b"")  # the relay closed it
        snd.close()


if __name__ == "__main__":
    unittest.main()
