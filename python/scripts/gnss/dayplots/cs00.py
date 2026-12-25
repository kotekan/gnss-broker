"""Reads of day files for the figure scripts. A file on this host's own disk is read at full speed. One on cs00 is
read at DAYPLOT_MBPS (stored bytes, 11 MB/s when not set: the cap on a 1G host) and under rec_archive.py's lock, the
one lock for all of cx40's traffic with cs00, given back at least every HOLD_S so that the day copies get in."""

import contextlib
import fcntl
import os
import time

FAR = "/mnt/cs00/"
LOCK = "/var/tmp/gnss-rec/archive.lock"
HOLD_S, REST_S = 240.0, 20.0


class Pace:
    """with pace.open(path) as f: read a block, pace.add(its stored bytes), and so on."""

    def __init__(self, mbps=None, lock=None):
        mbps = float(os.environ.get("DAYPLOT_MBPS", 11.0)) if mbps is None else mbps
        self.rate, self.n, self.far = mbps * 1e6, 0, False
        self.lock = os.environ.get("DAYPLOT_LOCK", LOCK) if lock is None else lock
        self.held, self.since, self.due = None, 0.0, 0.0

    def take(self):
        # a host without the lock's directory does not share cx40's link to cs00
        if self.far and self.lock and os.path.isdir(os.path.dirname(self.lock)):
            self.held = open(self.lock, "a")
            fcntl.flock(self.held, fcntl.LOCK_EX)
        self.since = self.due = time.time()

    def give(self):
        if self.held is not None:
            self.held.close()  # and the lock with it
            self.held = None

    @contextlib.contextmanager
    def open(self, path):
        import h5py

        self.far = os.path.realpath(path).startswith(FAR)
        self.take()
        try:
            with h5py.File(path, "r") as f:
                yield f
        finally:
            self.give()

    def add(self, nbytes):
        """nbytes were just read: wait out their time at the rate, and let others in when the hold is long."""
        self.n += nbytes
        if not self.far:
            return
        now = time.time()
        self.due = max(self.due, now - 1.0) + nbytes / self.rate
        time.sleep(max(0.0, self.due - now))
        if self.held is not None and time.time() - self.since > HOLD_S:
            self.give()
            time.sleep(REST_S)
            self.take()


def read(ds, pace, block=None, sel=None):
    """A dataset read in row blocks, paced by its stored size."""
    import numpy as np

    n = ds.shape[0]
    if n == 0:
        return ds[()]
    per = ds.id.get_storage_size() / n
    block = block or max(1, int(4e6 / max(per, 1)))
    out = []
    for i in range(0, n, block):
        a = ds[i : i + block]
        pace.add(per * len(a))
        out.append(a if sel is None else sel(a))
    return np.concatenate(out)
