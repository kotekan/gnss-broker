"""The IRIG-B time code's imprint on CHORD's sampling phase, predicted per record (12-13, dtv, thinking).

At DRAO the timing system's IRIG-B (DC level) line couples into the F-engine's sample clock: while the line is high every
input is delayed by ~170 ps, so the prompt of every tracked signal is advanced by f_c x 170 ps (0.20-0.22 cycle across
1176-1279 MHz) and returns when the line drops. It is common to all boards (so the N^2 covariance is blind to it) and
the root fix is at the F-engine/timing end; until then the fleet ADR takes it out of each record.
The delay read 181-187 ps per chain under the linear record phase and ~170 ps on E5a, E6, B3I and GuoWang alike under
the exact one (below), the form in use.

The line, per UTC second (the generator's time of day is UTC; its date is GPS-week-rolled 1024 weeks back): 100 elements
of 10 ms, each high from its start for 2 ms ('0'), 5 ms ('1') or 8 ms (a position marker: elements 0, 9, 19, ..., 99);
BCD seconds (1-4, 6-8), minutes (10-13, 15-17), hours (20-23, 25-26), day of year (30-33, 35-38, 40-41), year (50-53,
55-58), control elements 60-74 zero, IEEE 1344 even parity over elements 1-74 at 75, straight binary seconds of day bits
0-8 at 80-88 and 9-16 at 90-97. Fitted on 12-13 get_records (six chains, two GPUs): delay 181-187 ps on every chain,
line response a 0.2 ms delay and a first-order low-pass of 0.2 ms; record-to-record phase scatter 0.054 -> 0.008 cycle.

A record [u, v) reads the mean PHASOR over it, (1 - m) + m exp(i theta) with theta = 2 pi f_c x delay and m the
low-passed line's mean over the record (closed form per pulse: a first-order low-pass of a rectangle integrates
exactly). The two-level form is exact while the line is at 0 or 1 and off only over its 0.2-0.4 ms edges; the linear
m x theta it replaces was off by up to +-0.007 cycle at m = 0.2 / 0.8 (thinking's review).
"""
import cmath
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

    def __init__(self, delay_ps=170.0, resp_delay_ms=0.2, tau_ms=0.2, date_shift_days=7168):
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

    def line_mean(self, u, v, base=0):
        """mean over [u, v) of the low-passed line (0..1); only the elements that can reach [u, v) are read.
        u, v are seconds after the integer UTC second `base` (absolute times when base is 0). Pass a base for
        short segments: an absolute double at today's epoch resolves only ~0.24 us, so a segment of a few ns
        collapses to zero length (12-13 18:35Z: 'division by zero' failed the fold of every squared chain whose
        records straddle a boundary near their start)."""
        if not v > u:
            return self.line_mean(u, u + 1e-9, base) if v == u else 0.0
        acc = 0.0
        tail = 10.0 * self.tau
        lo = u - 0.0081 - tail - self.d  # the earliest pulse start whose pulse or tail reaches u
        e_lo = int(math.floor(lo * 100.0))
        e_hi = int(math.floor((v - self.d) * 100.0))
        for ge in range(e_lo, e_hi + 1):
            sec, e = divmod(ge, 100)
            a, b = self.pulses(base + sec)[e]
            a += sec
            b += sec
            if a >= v or b + tail < u:
                continue
            acc += self._I(v, a, b) - self._I(u, a, b)
        return acc / (v - u)

    def phasor(self, u, v, fc, base=0):
        """the unit phasor a segment [u, v) (after the UTC second `base`) at carrier fc (Hz) reads for the code:
        (1 - m) + m e^{i theta}, normalised"""
        m = min(1.0, max(0.0, self.line_mean(u, v, base)))
        z = (1.0 - m) + m * cmath.exp(2j * math.pi * fc * self.delay_s)
        return z / abs(z)

    def excursion(self, t, dur, fc, base=0):
        """cycles the record [t, t + dur) at carrier fc (Hz) reads high: the phase of its mean phasor"""
        return cmath.phase(self.phasor(t, t + dur, fc, base)) / (2.0 * math.pi)


def from_spec(spec):
    """'DELAY_PS,RESP_DELAY_MS,TAU_MS,DATE_SHIFT_DAYS' -> IrigModel, '' -> None"""
    if not spec:
        return None
    x = [float(v) for v in str(spec).split(",")]
    if len(x) != 4:
        raise ValueError("irig spec is DELAY_PS,RESP_DELAY_MS,TAU_MS,DATE_SHIFT_DAYS")
    return IrigModel(x[0], x[1], x[2], int(x[3]))
