"""The IRIG-B time code's imprint on CHORD's sampling phase, predicted per record (12-13, dtv, thinking).

At DRAO the timing system's IRIG-B (DC level) line couples into the F-engine's sample clock: while the line is high every
input is delayed by ~185 ps, so the prompt of every tracked signal is advanced by f_c x 185 ps (0.21-0.24 cycle across
1176-1279 MHz) and returns when the line drops. It is common to all boards (so the N^2 covariance is blind to it) and
the root fix is at the F-engine/timing end; until then the fleet ADR takes it out of each record.

The line, per UTC second (the generator's time of day is UTC; its date is GPS-week-rolled 1024 weeks back): 100 elements
of 10 ms, each high from its start for 2 ms ('0'), 5 ms ('1') or 8 ms (a position marker: elements 0, 9, 19, ..., 99);
BCD seconds (1-4, 6-8), minutes (10-13, 15-17), hours (20-23, 25-26), day of year (30-33, 35-38, 40-41), year (50-53,
55-58), control elements 60-74 zero, IEEE 1344 even parity over elements 1-74 at 75, straight binary seconds of day bits
0-8 at 80-88 and 9-16 at 90-97. Fitted on 12-13 get_records (six chains, two GPUs): delay 181-187 ps on every chain,
line response a 0.2 ms delay and a first-order low-pass of 0.2 ms; record-to-record phase scatter 0.054 -> 0.008 cycle.

A record [u, v) reads the mean of the excursion over it: f_c x delay x (1/(v-u)) integral of the filtered line, done in
closed form per pulse (a first-order low-pass of a rectangle integrates exactly).
"""
import calendar
import math
import time

MARKERS = (0,) + tuple(range(9, 100, 10))
WIDTH = (0.002, 0.005, 0.008)  # '0', '1', marker


def frame(sec, date_shift_days=7168):
    """the 100 element kinds (0, 1, 2 = marker) of the code's frame for the UTC second starting at `sec` (int)"""
    sod = sec % 86400
    gm = time.gmtime(sec - date_shift_days * 86400)
    doy, yy = gm.tm_yday, gm.tm_year % 100
    w = [0] * 100
    for e in MARKERS:
        w[e] = 2
    s_, mi, hr = sod % 60, (sod // 60) % 60, (sod // 3600) % 24
    for base, val, nb in (
        (1, s_ % 10, 4),
        (6, s_ // 10, 3),
        (10, mi % 10, 4),
        (15, mi // 10, 3),
        (20, hr % 10, 4),
        (25, hr // 10, 2),
        (30, doy % 10, 4),
        (35, (doy // 10) % 10, 4),
        (40, doy // 100, 2),
        (50, yy % 10, 4),
        (55, yy // 10, 4),
    ):
        for b in range(nb):
            w[base + b] = (val >> b) & 1
    w[75] = sum(1 for e in range(1, 75) if w[e] == 1) & 1
    for b in range(9):
        w[80 + b] = (sod >> b) & 1
    for b in range(9, 17):
        w[90 + b - 9] = (sod >> b) & 1
    return w


class IrigModel(object):
    """Predicted phase excursion (cycles) of a record [t, t + dur) at carrier fc."""

    def __init__(self, delay_ps=184.5, resp_delay_ms=0.2, tau_ms=0.2, date_shift_days=7168):
        self.delay_s = float(delay_ps) * 1e-12
        self.d = float(resp_delay_ms) * 1e-3
        self.tau = float(tau_ms) * 1e-3
        self.shift = int(date_shift_days)
        self._pulses = {}  # second -> [(a, b)] pulse starts and ends, s, relative to the second

    def pulses(self, sec):
        p = self._pulses.get(sec)
        if p is None:
            w = frame(sec, self.shift)
            p = [(0.010 * e + self.d, 0.010 * e + self.d + WIDTH[k]) for e, k in enumerate(w)]
            self._pulses[sec] = p
            if len(self._pulses) > 8:
                for s in sorted(self._pulses)[:-4]:
                    del self._pulses[s]
        return p

    def _I(self, t, a, b):
        """integral over (-inf, t] of the low-passed unit pulse [a, b)"""
        tau = self.tau
        if t <= a:
            return 0.0
        if tau <= 0.0:
            return min(t, b) - a
        if t < b:
            return (t - a) - tau * (1.0 - math.exp(-(t - a) / tau))
        return (b - a) - tau * (1.0 - math.exp(-(b - a) / tau)) * math.exp(-(t - b) / tau)

    def line_mean(self, u, v):
        """mean over [u, v) of the low-passed line (0..1)"""
        acc = 0.0
        tail = 10.0 * self.tau
        for sec in range(int(math.floor(u - 0.0081 - tail - self.d)), int(math.floor(v)) + 1):
            for a, b in self.pulses(sec):
                a += sec
                b += sec
                if a >= v or b + tail < u:
                    continue
                acc += self._I(v, a, b) - self._I(u, a, b)
        return acc / (v - u)

    def excursion(self, t, dur, fc):
        """cycles the record [t, t + dur) at carrier fc (Hz) reads high"""
        return fc * self.delay_s * self.line_mean(t, t + dur)


def from_spec(spec):
    """'DELAY_PS,RESP_DELAY_MS,TAU_MS,DATE_SHIFT_DAYS' -> IrigModel, '' -> None"""
    if not spec:
        return None
    x = [float(v) for v in str(spec).split(",")]
    if len(x) != 4:
        raise ValueError("irig spec is DELAY_PS,RESP_DELAY_MS,TAU_MS,DATE_SHIFT_DAYS")
    return IrigModel(x[0], x[1], x[2], int(x[3]))
