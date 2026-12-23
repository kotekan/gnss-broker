"""The publisher's listen queue holds the polls of every chain's recorder.

    python3 -m gnss_broker.test_publish_queue

All recorders connect at the start of the same second. While the accepting thread is busy the
kernel queues the connections; one that does not fit is dropped and retried by TCP after 1 s.
"""

import socket

from gnss_broker.publish import FleetPublisher

CLIENTS = 60  # twice the chains of the larger broker


def _connected(port, n, timeout=0.5):
    """How many of `n` clients connect within `timeout` while nobody accepts."""
    socks = []
    for _ in range(n):
        s = socket.socket()
        s.setblocking(False)
        s.connect_ex(("127.0.0.1", port))
        socks.append(s)
    ok = 0
    for s in socks:
        s.settimeout(timeout)
        try:
            # A connected socket has a peer; one whose handshake was dropped times out here.
            s.connect(("127.0.0.1", port))
            ok += 1
        except OSError as e:
            ok += isinstance(e, OSError) and e.errno == 106  # EISCONN: already connected
        timeout = 0.01  # the first wait covers all of them
        s.close()
    return ok


def main():
    pub = FleetPublisher(0, lambda *a: None)
    pub._srv.shutdown()  # the listener stays open, nothing accepts
    port = pub._srv.server_address[1]
    ok = _connected(port, CLIENTS)
    pub._srv.server_close()
    assert ok == CLIENTS, "%d of %d simultaneous clients connected" % (ok, CLIENTS)
    print("ok: %d clients connect while the accepting thread is held" % ok)


if __name__ == "__main__":
    main()
