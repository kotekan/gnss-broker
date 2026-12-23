"""Fleet ADR: the accumulated carrier phase at exact hops, from the telemetry records.

The observable. The tracker removes a commanded carrier phase Phi_cmd from the data and the
prompt carries what is left, so the received carrier phase is Phi_rx = Phi_cmd - arg(A)/2pi
(gnssRecord.hpp). Both halves are ambiguous on their own and both ambiguities die in the
per-record increment: the commanded advance over a record is known from the Doppler the
replica ran at, and the measured half is arg(A_k conj A_{k-1}), ~1e-3 cycles per record
while the carrier loop holds, against an unambiguous range of +-0.25.

Why not slot 15. The record's own commanded increment (REC_CPHASE) is float32, and on CHORD
the commanded phase is anchored at RF, so the increment is ~1.2e7 cycles per record and the
slot rounds it to whole cycles. An ADR folded from it (the C++ combiner's adr_cycles) is a
+-0.5 cycle per record random walk, not a carrier phase. The replica runs at a constant
f_c + dop within a record (propagate_seed per record, the re-pin step folded so the prompt
stays continuous), so the commanded advance over [k-1, k] is exactly
    (f_c + dop_{k-1}) * dt
with dop from slot 1 (float32, ~20 cycles of Doppler per record: ulp 2e-6) and dt from the
integer hops. The nominal f_c*dt is exact in rationals and kept out of the accumulator, which
therefore holds only the Doppler-integrated phase and never loses a double's precision.

The carrier trim is not in the export. The despread runs its replica at dop + ctrim, and the
assembler then rotates the exported prompt by the NCO phase it accumulates from f_nco = ctrim,
which takes the trim back out: what ships is the prompt relative to the model Doppler alone.
So the commanded advance the export is measured against is dop*dt, and slot 19 (the applied
trim's phase increment over the record) is carried here only as a record of what the carrier
loop commanded (`trim_cycles`). Adding it to the advance would put the trim into the ADR: a
geometry-free drift of lambda * d(trim)/dt between a trimmed band and an untrimmed one,
which no ionosphere makes.

Why it lives here. Every record in the telemetry carries its absolute hop and every chain
shares the one F-engine hop axis, so an ADR folded here is exact where it matters (pairing two
bands into the geometry-free combination needs equal epochs to ~1e-12 s, i.e. the same integer
hop) and common across all bands at once. Stamped with the arc's first hop too.

The increments are cross-products, not phasors. Every instance despreads the same seed with
the same fleet trim, so their prompts are one phasor seen through each instance's channel
subset, but each carries a different constant (the assembler's NCO origin is set per
instance), and that NCO is where the tracker folds the re-pin phase steps (Delta_dop*t_abs)
to keep the exported prompt continuous. REC_PHI0 is that accumulator, and it jumps by radians
every record. The comb's cross-instance rule (multiply by exp(+i*phi0)) puts instances on one
reference within a record; applied across records it re-injects the folded steps, and an ADR
built that way walks by hundreds of cycles. So the exported prompt is used as exported, and
each instance's per-record increment is
    arg( S_i(k) * conj(S_i(k-1)) ) / 4pi,    S_i = H_i^2 + T_i^2,
where H is the head amplitude and T = A - H: the instance's constant cancels in the product
and the fold stays folded. Squaring makes S sign-free (overlay pilots flip sign record to
record) and straddle-immune (both segments of a record that spans a secondary-chip transition
add in power). A record with no head (PH zero: a tracker that does not segment) is taken as
head == A, tail 0, and S reduces to A^2.

The fleet combine is a median of per-instance phases, not of increments. Consecutive
increments of one instance telescope: sum_k arg(S_i(k) conj S_i(k-1)) is the phase of S_i(k)
minus that of S_i(0), and the per-record noise does not accumulate. A fleet increment formed
first (the phase of sum_i S_i(k) conj S_i(k-1), or a median of the instances' increments)
does not telescope: its weights (|S_i|^2, which swing with where the secondary chip flips
inside each record) and its membership change every record, so each fleet increment carries
fresh noise and their sum is a random walk. So each vouching instance keeps its own
continuous residual phase, an instance that (re)joins is placed at the fleet's value, an
instance that slips by a half cycle (the squared phasor's period) is repaired by whole
half-cycles before the median is taken (see the note in fold_record), and the fleet residual
is the median of the instances' phases.

The broker does not re-fold the producer's phase. The assembler folds the replica's
per-record re-pin step into its NCO from a history shared across the pipeline's command
instances, so the exported prompt is continuous across frame boundaries as well as inside a
frame. A repair here keyed on REC_PHI0's per-record step cannot tell a wrong boundary fold
from a seed re-pin: at a re-pin the step is thousands of cycles modulo one, i.e. a random
angle, and a "repair" of a boundary that happens to be a re-pin record injects a random
half-cycle into the arc, a per-satellite rate error the loop's own estimators never see. A
wrong producer fold is a producer bug, fixed at the producer.

The whole-cycle fold (FleetAdr full_cycle). Squaring is needed only where the prompt can change
sign between records: an overlay or nav symbol the replica does not carry. On a pilot whose replica
carries its overlay (the chain table's adr-full-cycle) the exported prompt keeps its sign, so the
increment is arg(A_i(k) conj A_i(k-1)) / 2pi, unambiguous to +-0.5 cycles per record rather than
+-0.25, and a slip is a whole cycle, repaired by whole cycles. For steps under a quarter cycle the
two folds give the same increment; what changes is that a slip repair never moves the arc by half a
cycle, so the arc's fraction stays the received phase's. A fleet step past a quarter cycle (every
instance's prompt changing sign at once: a deep null, or a replica-side flip) ends the arc instead
of being folded as +-0.5 with its sign set by noise (n_flip counts them). A null the phase turns
through over several records is followed (each step under a quarter cycle); one taken in a single
record leaves two arcs, and the sign across it is what the next arc's abs0 carries, not the arc.
The silence verdict reads power in dB and the squared step's agreement in both folds, so it keeps
its operating point.

The signs fold (FleetAdr full_cycle 2). A data chain whose replica takes its data signs (streamed
symbols, nav pages) exports a sign-free prompt only on the records with REC_SIGNS set; the node
holds the symbols late now and then, and such a record may carry its data sign, in runs of whole
telemetry windows (~1 s, 12-16). Those records are folded, not left out: a step with one of them
at either end is taken on the squared prompts (H^2 + T^2, sign-free and straddle-immune), with
the same commanded increment as any other step; a step between two signed records is plain. An
arc therefore runs through a run of unsigned records at the squared fold's margin, and a slip
in it is repaired by half cycles. Only plain steps feed the rate estimate and the flip check,
and the absolute fraction is read from signed records only.

The absolute fraction (abs, abs0). Each record also carries the replica's carrier phase anchored
at absolute sample 0 (REC_ANG0, the kernel's anchor) and the rotation the export applied (REC_PHI0:
the assembler's NCO plus the inter-pol gauge). exp(+i phi0) A is the prompt in the replica's own
reference, common to every instance, and in the pol-0 convention, so per instance
    phi_i = ((ang0 - phi0) - arg A) / 2pi   (mod 1; mod 1/2 where the fold is squared)
is the received carrier phase's fraction against the replica's origin, the convention of
Phi_rx = Phi_cmd - arg(A)/2pi. It is not accumulated (the fold above stays the arc's phase); it is
published at the arc's first record (abs0) and at each publish hop (abs: the instances' circular
mean and spread), so a consumer can set an arc's fraction, check the fold against it, and see the
inter-pol gauge the fold carries (abs - frac(cycles) moves with it; abs does not).

The rate-aided unwrap (FleetAdr rate_aid). The export is measured against the model Doppler alone,
so a model that is off by f leaves f*T of residual in every record's increment, and the fold's
margin is what remains of the quarter cycle (squared) after it: 10 Hz over a 10.5 ms record is
0.105 of the 0.25. Anything common to the instances on top (they share the seed, the signal and
the F-engine) then crosses the margin on all of them at once, where the median cannot repair it:
12-13, GuoWang before closest approach, model 8-12 Hz off, half the 2-s rows slipped and every
slip had the sign opposite to the residual rate. With rate_aid each instance's increment is
unwrapped about the increment the standing residual rate predicts. The rate is the circular
mean of the last RATE_WIN fleet increments per record, each taken modulo the fold's period, so
it is read from what a plain unwrap sees and never from its own prediction (an estimate fed by
the increments it unwrapped confirms itself and runs away on noise: replay of 12-13 records).
It is in force only while those increments agree (mean resultant >= RATE_R_MIN, or RATE_R_EARLY
while fewer than RATE_SURE are held, over at least RATE_MIN of them): on noise, and for the first
RATE_MIN records of an arc, the unwrap is the plain one.
The margin is then spent on the change of the rate, not the rate; the rate itself stays
ambiguous by one period per record, as it always was.

The skip window (FleetAdr skip_ms, with the F-engine's frame-0 time). 12-13: for ~5.5 ms in
every 100 ms of absolute time (about 93-99 ms after each 0.1-s tick) the phase of every signal
on every instance is advanced ~0.2 cycle and returns; a record over it reads up to +0.10-0.12
cycle. The excursion returns, so the telescoping sum keeps every record, but a row or a grid
snapshot taken ON such a record carries it (the 10-14 mm per-row jitter common to all
satellites). With skip_ms = (start, end, period) in ms the published row is the state at the
last record that does not overlap the window, grid snapshots are not taken on records that do
(the same hops on every chain while the chains share a record length, as CHORD's do), and those
records' increments stay out of the rate estimate.
It is a mask on a known excursion, off by default, to be removed when the source is.

The time-code correction (FleetAdr irig, gnss_broker/irigcode.py). The timing system's IRIG-B line couples into
the F-engine's sample clock: while it is high every input is delayed ~170 ps and every tracked prompt is advanced by
f_c x 170 ps (0.20-0.22 cycle), common to all boards, on a pattern fixed by UTC (markers, BCD time, the generator's
week-rolled date, parity, straight binary seconds). irigcode predicts each record's excursion from its absolute start
time and the chain's carrier, and each instance's prompt (A, and S as squared or not) is rotated back by it before the
fold and the absolute fraction see it. It is the 10-14 mm per-row jitter common to all satellites, and the push that
tips a fold whose model Doppler is several Hz off into slips. A mitigation until the coupling is fixed at its source.
A record that straddles a code-period boundary (head share hf < 1) is corrected per segment on a squared fold: S = H^2 + T^2
with each segment rotated by its own mean, since a whole-record rotation squared is wrong where the two carry different
excursions (thinking's review). The model goes stale the moment the site changes the code (its date fixed, the coupling
fixed, the line disconnected for a test), so a guard scores the models against the data every minute and switches to the
one that fits (FADR IRIG lines in the log). The guard scores every model with whole-record excursions while the one in
force is applied per segment, so on straddling squared records the alternatives are scored slightly approximately; for a
relative switch at GUARD_GAIN that does not matter. A change at the site shows in the rows for ~GUARD_MIN minutes before
the switch (an IRIG on/off test: ~3 min each way).

The head on CHORD's N^2 path (FleetAdr head_scale, --fadr-head-scale path-b). There the record
assembler (gnssEplAssemble) divides every replica lane by the full-record scale, but the pack
(cudaGnssChordDespread's launch_pack44) scaled the head lane over its own m_head hops, so the
exported head is the true head x sqrt(hf). The pack also latches each slot's scale on the frame's
first running record and keeps it for the frame while taking each record's own m_head, so a record
whose head is longer than that first one's drives the head lane by sqrt(hf / hf_first) and clips
it once the drive passes ~1 (the 4-bit lanes hold 3 sigma). Unrescaled, T = A - H is the tail plus
part of the head, so S = H^2 + T^2 is not the two-segment sum, and the time-code correction turns
that composite by the tail's excursion: up to 0.27 cycle wrong where a short tail sits in a pulse,
which slips half cycles on the 10-ms-code chains (B1C, L1C), where head and tail are comparable
(12-14 capture: 28 / 21 slips in 300 s as deployed, 0 / 0 rescaled). With head_scale the decoder
divides the head by sqrt(hf); a record driven past HEAD_DRIVE_MAX, or one whose frame lost the
record the scale was latched on, is passed on unsplit (hf 1, S as exported) and that instance is
corrected by one rotation for the record (its S, the composite, is then off in amplitude only);
the split instances keep the per-segment rotation. Remove it once the nodes pack the head on the
prompt's scale.

Two folds, one definition. The decoding, the time-code correction, the fold and the guard's sums
exist twice: here, and in C++ (native/fadr.cpp, NativeFleetAdr), which gives the same bits and is what
--fadr-native 2 runs. A change to records_of_frame, _irig_correct_hop, _guard_score, fold_record or
fleet_abs is a change to both; test_fadr_native.py compares them on every stream the tests use, and
--fadr-native 1 on the live one.

The commanded increment must cover our step. The advance over (prev -> hop) needs the Doppler
the replica ran at from prev, so only instances that were present at prev can vouch for it;
if fewer than min_inst can, the arc ends: an increment we cannot account for is a break, not
a guess.
"""
import cmath
import ctypes
import math
import struct
import time
from fractions import Fraction

from gnss_broker import irigcode, native

from gnss_broker.telem import (
    _HDR_BYTES,
    REC_DOPPLER,
    REC_P_RE,
    REC_P_IM,
    REC_P_ENERGY,
    REC_PH_RE,
    REC_PH_IM,
    REC_PH_ENERGY,
    REC_TRIM_INC,
    REC_SIGNS,
    REC_ANG0,
    REC_PHI0,
    REC_PROJ_COST,
    REC_PROJ_K,
    REC_PROJ_SRC,
)

HPS = Fraction(390625, 2)  # F-engine hops per second (3.2e9 / 16384), exact
GRID_HOPS = 96 * 2048  # ~1.0066 s: a record hop common to every chain (see SatAdr.grid)
GRID_KEEP = 4  # grid snapshots retained per satellite (see SatAdr.grid)
EPOCH_MARGIN_WIN = 64  # windows: TelemClient's epoch_margin (see FleetAdr.fold_windows)
# How long a window waits for its slowest live sender: 48 windows, ~2 s at CHORD's 4-record frames,
# against a sender spread of up to ~27 windows in steady running (12-10). See FleetAdr.fold_windows.
WAIT_WIN = 48
LATE_LOG_S = 60.0  # one FADR LATE line per chain at most this often
# The rate-aided unwrap (module note): the residual's standing rate in cycles per record is the
# circular mean of the last RATE_WIN fleet increments (mod the period), in force while at least
# RATE_MIN are held and their mean resultant is RATE_R_MIN or more (signal with one record in six
# on the excursion ~0.8; 25 noise increments 0.2, 8 of them past 0.6 one time in ~20), RATE_R_EARLY
# while fewer than RATE_SURE are held (three noise increments pass 0.9 one time in ~50). An arc
# break shorter than RATE_KEEP_REC records keeps the rate until the new arc has its own.
RATE_WIN = 25
RATE_MIN = 3
RATE_SURE = 8
RATE_R_MIN = 0.6
RATE_R_EARLY = 0.9
RATE_KEEP_REC = 100
# The time-code correction's guard (FleetAdr._guard_tick): every GUARD_S of broker time it scores
# the record-to-record scatter of the fleet increments under the model in force, under no
# correction and under the generator's date unshifted, and switches to another after GUARD_MIN
# such periods in a row in which it scatters GUARD_GAIN or less of the one in force, on at least
# GUARD_MIN_N second differences.
GUARD_S = 60.0
GUARD_MIN = 3
GUARD_GAIN = 0.9
GUARD_MIN_N = 1000
# The path-B head (module note): a record whose head lane the pack drove past this, sqrt(hf / hf of the
# frame's first running record), clipped and is passed on unsplit. 12-14 replay: 1.2 and 2.0 alike.
HEAD_DRIVE_MAX = 1.2
FOUR_PI = 4.0 * math.pi
TWO_PI = 2.0 * math.pi
# The record slots the fold reads and a struct that unpacks just those from a row, skipping the
# slots between them as pad bytes. records_of_frame names them in this order, the slot order.
_ROW_SLOTS = (
    REC_DOPPLER,
    REC_P_RE,
    REC_P_IM,
    REC_P_ENERGY,
    REC_PH_RE,
    REC_PH_IM,
    REC_PH_ENERGY,
    REC_TRIM_INC,
    REC_SIGNS,
    REC_ANG0,
    REC_PHI0,
    REC_PROJ_COST,
    REC_PROJ_K,
    REC_PROJ_SRC,
)
assert list(_ROW_SLOTS) == sorted(_ROW_SLOTS)
_ROW = struct.Struct(
    "<"
    + "".join(
        "%dxf" % (4 * (s - p - 1)) for p, s in zip((-1,) + _ROW_SLOTS, _ROW_SLOTS)
    )
)


class SatAdr(object):
    """One satellite's running arc."""

    __slots__ = (
        "hop",
        "hop0",
        "adr",
        "trim",
        "res",
        "arc",
        "n",
        "n_inst",
        "inst_prev",
        "inst_x",
        "t",
        "grid",
        "dark",
        "dark_silent",
        "noenergy",
        "lvl",
        "n_silent",
        "silent",
        "run",
        "zq",
        "proj",
        "last_break",
        "abs0",
        "abs_last",
        "n_flip",
        "rq",
        "rz",
        "rate",
        "pclean",
        "pub",
    )

    def __init__(self):
        self.hop = None  # hop of the last record folded
        self.hop0 = None  # first hop of the current arc
        self.adr = (
            0.0  # Doppler-only cycles since hop0 (commanded minus residual, minus
        )
        # the nominal f_c*dt, which is added back exactly at publish)
        self.trim = 0.0  # commanded carrier-trim cycles over the same arc
        self.res = 0.0  # residual cycles over the same arc: model minus received
        self.arc = 0  # increments at every break
        self.n = 0  # records folded into this arc
        self.n_inst = 0  # instances behind the last record
        self.inst_prev = (
            {}
        )  # inst -> (hop, dop_hz, S_i, record) of that instance's last record seen
        self.inst_x = (
            {}
        )  # inst -> that instance's own continuous residual phase, cycles
        self.t = 0.0  # wall time of the last fold
        # The grid snapshots [(hop, adr, arc, n), ...], oldest first, at most GRID_KEEP of
        # them: the state at each recent record whose hop is a multiple of GRID_HOPS. Every
        # chain's records sit on hops that are multiples of the record length, so grid hops
        # are the same hops on every chain: the epochs at which two bands pair exactly. The
        # live value above is whatever hop this cycle ended on.
        #
        # A history, not the newest only. The fold and the publish run once per broker cycle
        # (--interval, 2 s in production) against this ~1.0066 s grid, so a single slot would
        # publish every other grid hop, each chain its own alternate, and bands would pair on
        # few of them. Four snapshots span ~4 s, so consecutive 2 s cycles overlap by two and
        # no hop is lost unless a cycle is more than GRID_KEEP grid hops late.
        self.grid = []
        self.dark = 0  # consecutive records with too few usable instances since the last good fold
        self.dark_silent = 0  # of those, records that silence (not absence) made dark
        # records since the last good fold whose telemetry arrived with no prompt energy on any
        # instance (counted in FleetAdr.fold_windows: they never reach the fold)
        self.noenergy = 0
        self.lvl = {}  # inst -> [level dB, records learned] of its prompt power |S_i|
        self.n_silent = 0  # instances in the last record when it was silent
        self.silent = (
            False  # the satellite's prompts have lost the signal (see fold_record)
        )
        self.run = 0  # records in a row towards entering or leaving silence
        self.zq = []  # min_inst 1: (z, n_r) of the last SOLO_POOL_REC records
        # this cycle's projection basis over the instances' records: [sum of b over records
        # with a basis in force, their count, the largest rank, the OR of the sources]
        self.proj = [0.0, 0, 0, 0]
        self.last_break = None  # why the last arc ended (see fold_record)
        # the absolute fraction (module note): (frac, spread, n) at the arc's first record, and
        # (per_inst, usable instances) of the record at self.hop, read only at publish (kept by
        # reference: the fold builds neither per record)
        self.abs0 = None
        self.abs_last = ({}, ())
        self.n_flip = 0  # full_cycle: arcs this satellite ended on a fleet-wide sign change
        # rate_aid: the unit phasors of the last fleet increments per record (mod the period),
        # their sum, and the standing residual rate each increment is unwrapped about (cycles
        # per record; 0 while the increments do not agree: module note)
        self.rq = []
        self.rz = 0j
        self.rate = 0.0
        self.pclean = False  # the last folded record did not overlap the skip window
        # the state at the last record outside the skip window, what a publish reads under
        # skip_ms: (hop, adr, trim, res, n, n_inst, n_silent, abs_last, arc)
        self.pub = None


DARK_DB = 10.0  # the instances' prompt power this far below their level is down
R_MIN = 0.5  # agreement of the instances' phase steps below this is noise (signal ~1, noise ~0.25)
R_MIN_INST = 6  # instances needed for an agreement or level verdict
SILENT_MIN_REC = 5  # records in a row to enter (or, still down, leave) silence (~50 ms)
# A one-instance receiver (min_inst 1) has no instances to agree: it judges one instance's
# steps over SOLO_POOL_REC records against SOLO_R_MIN instead. A steady carrier keeps its
# steps aligned at any frequency, its mean resultant exp(-sigma^2/2) for step noise sigma:
# ~0.7 at 37 dB-Hz in 1 ms records, 0.3 near 32 dB-Hz, where a 1 ms carrier slips half
# cycles anyway. Noise reaches 0.3 over 150 records with probability ~exp(-13.5).
SOLO_POOL_REC = 150
SOLO_R_MIN = 0.3
LVL_DECAY_DB_H = 20.0  # the level follows a fade slower than this (dB per hour)
LVL_EMA_REC = 10000  # records (~100 s) the level averages over, once warm
LVL_WARM_REC = 100  # records (~1 s) an instance must have been seen before it counts
BREAK_LOG_MIN_REC = 100  # an arc shorter than this (~1 s) ends without a log line


def fleet_abs(insts, mod=1.0):
    """(frac, spread, n): the instances' absolute fractions phi_i = ((ang0 - phi0) - arg A)/2pi
    (module note) as a circular mean on the period `mod` (1 cycle, or 0.5 where the fold is
    squared and A's sign is not the signal's), frac in [0, mod), spread the circular standard
    deviation in cycles, each instance weighted by |A|; None when no instance carries the slots.
    insts: (A, ang0, phi0)."""
    m = 1.0 / mod
    z = 0j
    w = 0.0
    n = 0
    for A, ang0, phi0 in insts:
        if not A or ang0 - ang0 != 0.0 or phi0 - phi0 != 0.0:  # no prompt, or a NaN slot
            continue
        a = abs(A)  # weighted by amplitude: a weak instance counts for less in mean and spread
        z += a * cmath.exp(1j * m * ((ang0 - phi0) - cmath.phase(A)))
        w += a
        n += 1
    if n == 0:
        return None
    r = min(abs(z) / w, 1.0)
    frac = (cmath.phase(z) / (TWO_PI * m)) % mod if z else 0.0
    spread = math.sqrt(-2.0 * math.log(max(r, 1e-12))) / (TWO_PI * m)
    return (frac, spread, n)


def _abs_of(per_inst, live):
    """(A, ang0, phi0) of the usable instances whose records carry the slots and their data
    signs (a generator)."""
    return (
        per_inst[i][6:9]
        for i in live
        if len(per_inst[i]) > 8 and not _unsigned(per_inst[i])
    )


def _unsigned(v):
    """A signs fold's record whose replica lacked a data sign (records_of_frame signs)."""
    return len(v) > 11 and not v[11]


def _squared(v):
    """H^2 + T^2 of a full-cycle record tuple (A at 6, H at 9): sign-free and straddle-immune."""
    T = v[6] - v[9]
    return v[9] * v[9] + T * T


def fold_record(
    st,
    hop,
    per_inst,
    hpr,
    hps=HPS,
    max_gap_rec=3,
    min_inst=2,
    grid_hops=GRID_HOPS,
    dark_db=DARK_DB,
    lvl_decay_db_h=LVL_DECAY_DB_H,
    full_cycle=False,
    rate_aid=False,
    clean=True,
):
    """Fold one record hop into `st`.

    rate_aid: unwrap each instance's increment about the one the standing residual rate predicts
    (module note). clean: False for a record that overlaps the skip window; it is folded like any
    other but is not the record a publish reads, takes no grid snapshot and stays out of the rate.

    per_inst: {inst: (dop_hz, trim_inc, S_i, ...)} for the instances that despread this PRN at
    `hop`, S_i the instance's squared prompt as exported (its plain prompt with full_cycle, see the
    module note); slots 6-8, when present, are (A, ang0, phi0) for the absolute fraction.
    Returns True if the record extended the arc, False if it started a new one (or was dropped
    for having too few instances).
    """
    # The prompt must still carry the signal. A record whose prompts have lost the signal is
    # silent, not measuring: their phases are noise, and an increment folded from them walks
    # the arc by up to a quarter cycle per record while the arc key holds (a bright satellite
    # crossing the beam blinds every arc it captures this way). A silent record is treated
    # like an energy-less one, so the arc ends and a new one starts when the signal returns.
    # Silence needs both of: the instances' prompt power down dark_db against their own level
    # (median over instances), and their phase steps disagreeing (R, the mean resultant of the
    # unit steps S_i(k) conj S_i(k-1), below R_MIN; ~1 while the phase is measured, ~0.25 for
    # twelve noise prompts), for SILENT_MIN_REC records in a row, each verdict needing
    # R_MIN_INST instances. Power alone is not enough: a strong satellite's power can swing by
    # more than dark_db with its phase still measured, and a seed re-pin dips every instance
    # for one record. Silence ends when the power is back, or when the steps agree again for
    # SILENT_MIN_REC records. The level is a dB mean over ~LVL_EMA_REC records, learning from
    # every record whose phase is measured or whose power is within the margin, and decaying
    # lvl_decay_db_h under a dip it does not learn from. |S_i| is the prompt normalised by
    # its replica energy (records_of_frame).
    decay_db = lvl_decay_db_h * (hpr / float(hps)) / 3600.0
    # the fold's period: a squared prompt's increment is ambiguous by half a cycle, a plain one's
    # (full_cycle) by a whole cycle; slips are repaired in the same unit
    div, per, db_k = (TWO_PI, 1.0, 20.0) if full_cycle else (FOUR_PI, 0.5, 10.0)
    inst_prev = st.inst_prev
    inst_x = st.inst_x
    lvl = st.lvl
    hop_before = hop - hpr
    prev = st.hop
    contiguous = prev is not None and 0 < hop - prev <= max_gap_rec * hpr
    dt = (hop - prev) / float(hps) if contiguous else 0.0
    x0 = st.res
    # the residual increment the standing rate predicts over this step (rate_aid)
    n_step = (hop - prev) / float(hpr) if contiguous else 0.0
    pred = st.rate * n_step if rate_aid else 0.0
    z = 0j
    n_r = 0
    drops = []
    # (level entry, power dB) of the warm instances below the margin, judged once `coherent` is
    # known
    dips = []
    live = []  # the instances with a prompt
    # Instances present at prev vouch for the step: their Doppler ran the replica from prev,
    # and their cross-product carries the received increment with the constant cancelled. Each
    # voucher advances its own phase. Gathered here, used only if the record is not silent.
    vouch = []
    v_dcmd = []
    v_trim = []
    xs = []
    # each voucher's step period: per, or 0.5 for a squared step (signs fold)
    v_per = []
    for i, v in per_inst.items():
        s = v[2]
        if not s:
            continue
        live.append(i)
        pv = inst_prev.get(i)
        if pv is not None and pv[2]:
            # signs fold: a step with a record that lacked its data signs at either end is taken
            # on the squared prompts (module note)
            sq = full_cycle and (_unsigned(v) or _unsigned(pv[3]))
            if sq:
                d = _squared(v) * _squared(pv[3]).conjugate()
                s_div, s_per = FOUR_PI, 0.5
            else:
                d = s * pv[2].conjugate()
                s_div, s_per = div, per
            if pv[0] == hop_before and d:
                u = d / abs(d)
                # the agreement statistic on the squared step in both folds: a plain step has half
                # the squared one's phase spread, and R_MIN was set on the squared one
                z += u * u if full_cycle and not sq else u
                n_r += 1
            if contiguous and pv[0] == prev:
                vouch.append(i)
                v_dcmd.append(pv[1] * dt)
                v_trim.append(v[1])
                inc = cmath.phase(d) / s_div
                if pred:
                    inc += s_per * round((pred - inc) / s_per)
                xs.append(inst_x.get(i, x0) + inc)
                v_per.append(s_per)
        p_db = db_k * math.log10(abs(s))  # power in dB: |S| is power, |A| (full_cycle) amplitude
        h = lvl.get(i)  # [level dB, records learned]
        if h is None:
            lvl[i] = [p_db, 1]
        elif h[1] < LVL_WARM_REC:
            h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
            h[1] += 1
        else:
            drops.append(p_db - h[0])
            if p_db >= h[0] - dark_db:
                h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
                h[1] += 1
            else:
                dips.append((h, p_db))
    if min_inst == 1:
        # One instance: judge its steps over the last SOLO_POOL_REC records. There is no power
        # verdict either: a noise-only arc learns its level from noise and never drops.
        st.zq.append((z, n_r))
        del st.zq[:-SOLO_POOL_REC]
        zt = sum(q[0] for q in st.zq)
        nt = sum(q[1] for q in st.zq)
        coherent = nt >= R_MIN_INST and abs(zt) >= SOLO_R_MIN * nt
        incoherent = nt >= R_MIN_INST and not coherent
        st.run = st.run + 1 if (coherent if st.silent else incoherent) else 0
        if st.run >= SILENT_MIN_REC:
            st.silent, st.run = not st.silent, 0
    else:
        coherent = n_r >= R_MIN_INST and abs(z) >= R_MIN * n_r
        incoherent = n_r >= R_MIN_INST and not coherent
        down = len(drops) >= R_MIN_INST and sorted(drops)[len(drops) // 2] < -dark_db
        if not st.silent:
            st.run = st.run + 1 if (down and incoherent) else 0
            if st.run >= SILENT_MIN_REC:
                st.silent, st.run = True, 0
        elif not down:
            st.silent, st.run = False, 0
        else:
            st.run = st.run + 1 if coherent else 0
            if st.run >= SILENT_MIN_REC:
                st.silent, st.run = False, 0
    for h, p_db in dips:
        if coherent:
            h[0] += (p_db - h[0]) / min(h[1] + 1, LVL_EMA_REC)
            h[1] += 1
        else:
            h[0] -= decay_db
    st.n_silent = len(live) if st.silent else 0
    if st.silent:
        live = vouch = v_dcmd = v_trim = xs = ()
    n_usable = len(live)
    if n_usable < min_inst:
        # too few usable instances (no prompt, or silent): remember them; the gap is judged
        # when enough return
        st.dark += 1
        if st.silent:
            st.dark_silent += 1
        for i, v in per_inst.items():
            inst_prev[i] = (hop, v[0], v[2], v)
        return False
    n_vouch = len(vouch)
    flip = False
    plain = True
    if n_vouch >= min_inst:
        dcmd = sorted(v_dcmd)[n_vouch // 2]
        trim = sorted(v_trim)[n_vouch // 2]
        # the fleet value is the median of the vouchers' phases
        res = sorted(xs)[n_vouch // 2]
        # A slip is repaired before the final median is taken, not re-seated after. The
        # squared phasor's increment is ambiguous by half a cycle, so a weak instance whose
        # prompt phase moves more than a quarter cycle in one record steps its own sum by
        # exactly +-0.5 (a plain one's, full_cycle, by +-1). Re-seating it to a median taken
        # with the slipped values inside the sorted list moves that median (one rank per
        # slipper, several when a weak satellite's instances slip together), and the re-seated
        # copies then hold those ranks, so the step stays. Undoing each slip by whole periods
        # puts the instance back at its own rank first, so the median never sees it move;
        # re-seating remains only for an excursion that is not a multiple of the period.
        slipped = [k for k, x in enumerate(xs) if abs(x - res) > 0.3]
        if slipped:
            for k in slipped:
                xs[k] -= round((xs[k] - res) / v_per[k]) * v_per[k]
            res = sorted(xs)[n_vouch // 2]
            for k, x in enumerate(xs):
                if abs(x - res) > 0.3:  # not a slip: an excursion, re-seat it
                    xs[k] = res
        # full_cycle: a fleet step past a quarter cycle is every instance's prompt changing
        # sign at once (a deep null, or a replica-side flip the squared fold was immune to).
        # Each instance's +-0.5 is set by noise and the median picks a side, so the step is not
        # accounted for: the arc ends there (the absolute fraction ties the next one on).
        plain = all(p == per for p in v_per)
        flip = full_cycle and plain and abs(res - st.res - pred) > 0.25
    if n_vouch >= min_inst and not flip:
        inst_x.update(zip(vouch, xs))
        if n_vouch != n_usable:
            for i in live:
                if i not in inst_x:  # (re)joining: adopt the fleet's phase
                    inst_x[i] = res
        st.dark = 0
        st.dark_silent = 0
        st.noenergy = 0
        dres = res - st.res
        st.adr += dcmd - dres
        st.res += dres
        st.trim += trim
        st.n += 1
        if rate_aid and n_step == 1.0 and plain:
            if clean and st.pclean:
                # modulo the period: the increment as a plain unwrap sees it, whatever pred was
                u = cmath.exp(2j * math.pi * dres / per)
                st.rq.append(u)
                st.rz += u
                if len(st.rq) > RATE_WIN:
                    st.rz -= st.rq.pop(0)
            nq = len(st.rq)
            if nq >= RATE_MIN:
                r_min = RATE_R_MIN if nq >= RATE_SURE else RATE_R_EARLY
                st.rate = per * cmath.phase(st.rz) / TWO_PI if abs(st.rz) >= r_min * nq else 0.0
        ok = True
    else:
        if st.hop is not None:
            # Say why. Every arc break costs the carrier level of this satellite, and a break
            # on every satellite of every chain in the same second is a broker or node event,
            # not sky. The break records the gap, the records folded with too few usable
            # instances (dark, silent ones counted apart) and the instances' last-seen hops,
            # which say whether the telemetry stopped or the trackers did. A record with no
            # prompt energy on any instance never reaches the fold (records_of_frame leaves it
            # out): it is in the gap, and counted apart as noenergy when its telemetry arrived.
            _gap = (hop - prev) / float(hpr) if prev is not None else float("nan")
            _seen = sorted(inst_prev.get(i, (None,))[0] or 0 for i in per_inst)
            st.last_break = {
                "hop": hop,
                "n_rec": st.n,
                "gap_rec": _gap,
                "dark_rec": st.dark,
                "silent_rec": st.dark_silent,
                "noenergy_rec": st.noenergy,
                "n_usable": n_usable,
                "n_vouch": n_vouch,
                "inst_lag_rec": [(hop - h) / float(hpr) for h in _seen[-3:]],
            }
            if flip:
                st.last_break["flip"] = True
                st.n_flip += 1
        st.dark = 0
        st.dark_silent = 0
        st.noenergy = 0
        st.arc += 1
        st.hop0 = hop
        st.adr = st.trim = st.res = 0.0
        st.inst_x = {i: 0.0 for i in live}
        st.n = 1
        st.abs0 = fleet_abs(_abs_of(per_inst, live), per)
        st.rq = []
        st.rz = 0j
        if prev is None or hop - prev > RATE_KEEP_REC * hpr:
            st.rate = 0.0
        ok = False
    st.hop = hop
    st.n_inst = n_usable
    st.abs_last = (per_inst, live)
    st.pclean = clean
    if clean:
        st.pub = (hop, st.adr, st.trim, st.res, st.n, n_usable, st.n_silent, st.abs_last, st.arc)
    for i, v in per_inst.items():
        inst_prev[i] = (hop, v[0], v[2], v)
    # every usable instance has a phase by now, so only a larger inst_x holds one that left
    if len(st.inst_x) != n_usable:
        here = set(live)
        for i in [i for i in st.inst_x if i not in here]:
            del st.inst_x[i]  # gone: it rejoins at the fleet's phase
    if hop % grid_hops == 0 and clean:
        st.grid.append((hop, st.adr, st.arc, st.n))
        del st.grid[:-GRID_KEEP]
    return ok


def records_of_frame(
    f, want, full_cycle=False, head_scale=False, counts=None, signs=False
):
    """{prn: {r: (dop_hz, trim_inc, S_i, proj_cost, proj_k, proj_src, A, ang0, phi0, H, hf)}} for one
    sender's frame, decoded in one pass. Slots 3-5 are the projection slots (gnssRecord.hpp),
    carried for the published row only; the fold reads the first three; slots 6-8 are the
    absolute fraction's inputs (module note: the prompt as exported, REC_ANG0 and REC_PHI0 in
    radians, the two angles NaN where the producer had none); slots 9-10 the head segment H and
    its share of the record hf (REC_PH_ENERGY / REC_P_ENERGY, 1 without a boundary), for the
    time-code correction.

    S_i = H^2 + T^2 with H the head amplitude and T = A - H, as exported (no phi0 rotation; see
    the module note); with full_cycle, S_i = A. A record with no prompt energy (P_energy <= 0) or
    with a non-finite fold input is left out; non-finite projection slots are published as zeros.

    head_scale: the sender exports the path-B head (module note): H is divided by sqrt(hf) before
    T and S are formed, and a record whose head lane was driven past HEAD_DRIVE_MAX, or whose
    frame lost an earlier record slot or skipped an earlier record of the PRN (the scale may have
    been latched there), is passed on unsplit: hf 1, H = A, S as exported. A frame whose first
    record has no boundary (hf 1) latched the full record's scale, so every later head in it is
    driven below 1 and rescaled. counts, a dict, gets 'scaled' and 'unsplit' added up.

    signs (with full_cycle): a data chain whose replica takes its data signs. Each tuple gets a
    twelfth slot, REC_SIGNS set: a record without it may carry its data sign, and fold_record
    takes its steps on the squared prompts.
    """
    idx = f._index()
    row_bytes = f.row_total * 4
    rows = [(prn, p * row_bytes) for prn, p in idx.items() if prn in want]
    if not rows:
        return {}
    buf = f._buf
    unpack = _ROW.unpack_from
    out = {}
    # head_scale: per PRN, the head share of the frame's first running record (the pack latched the
    # head lane's scale there), or None once a record slot before it did not arrive
    first = {}
    lost = False
    for r in range(f.n_rec):
        if not f.has_record(r):
            lost = True
            continue
        base_r = _HDR_BYTES + r * f.n_prn * row_bytes
        for prn, off in rows:
            (
                dop,
                p_re,
                p_im,
                e,
                h_re,
                h_im,
                h_e,
                trim,
                sgn,
                ang0,
                phi0,
                cost,
                k,
                src,
            ) = unpack(buf, base_r + off)
            if e <= 0.0:
                if head_scale and prn not in first:
                    first[prn] = None  # it may still have run, and the pack latched there
                continue
            # A non-finite input would make the arc's phase NaN, and one NaN arc fails the
            # publish of every satellite on the chain; this sender has no record here instead.
            # x - x is 0.0 only for a finite x.
            x = dop + p_re + p_im + e + h_re + h_im + trim
            if x - x != 0.0:
                if head_scale and prn not in first:
                    first[prn] = None
                continue
            # The projection slots only ride along to the published row.
            x = cost + k + src
            if x - x != 0.0:
                cost, k, src = 0.0, 0.0, 0.0
            A = complex(p_re / e, p_im / e)
            H = complex(h_re / e, h_im / e)
            # the head's share of the record (its replica energy over the record's): 1 = no
            # code-period boundary inside the record (head == prompt, tail 0)
            hf = h_e / e if 0.0 < h_e < e and h_e - h_e == 0.0 else 1.0
            if H == 0:
                H = A  # an unsegmented tracker: head == A, tail 0
                hf = 1.0
            S = None
            if head_scale:
                if prn not in first:
                    first[prn] = None if lost else hf
                h0 = first[prn]
                if hf < 1.0:
                    if h0 is None or hf > h0 * HEAD_DRIVE_MAX * HEAD_DRIVE_MAX:
                        # the head lane clipped, or its scale is unknown: unsplit, S as exported
                        T = A - H
                        S = A if full_cycle else H * H + T * T
                        H, hf = A, 1.0
                        if counts is not None:
                            counts["unsplit"] = counts.get("unsplit", 0) + 1
                    else:
                        H = H / math.sqrt(hf)
                        if counts is not None:
                            counts["scaled"] = counts.get("scaled", 0) + 1
            if S is None:
                if full_cycle:
                    S = A
                else:
                    T = A - H
                    S = H * H + T * T
            v = (dop, trim, S, cost, int(k), int(src), A, ang0, phi0, H, hf)
            out.setdefault(prn, {})[r] = v + (sgn == 1.0,) if signs else v
    return out


class FleetAdr(object):
    """Per-chain state: {prn: SatAdr} plus the newest window already folded."""

    def __init__(
        self,
        hpr=2048,
        max_gap_rec=3,
        min_inst=2,
        log=None,
        hps=HPS,
        grid_s=None,
        wait_win=WAIT_WIN,
        full_cycle=False,
        rate_aid=False,
        skip_ms=None,
        irig=None,
        carrier_hz=0.0,
        head_scale="",
    ):
        """hps: the hop rate (exact). grid_s: None keeps GRID_HOPS, CHORD's; else the grid is the
        whole number of records nearest grid_s seconds, recomputed when the frames' record
        length (which overrides hpr) changes. wait_win: the most windows a window waits for a
        live sender (fold_windows). full_cycle: fold the plain prompt (module note), only for a
        chain whose replica carries every sign change the signal makes. rate_aid: the rate-aided
        unwrap. skip_ms: (start, end, period) in ms of absolute time, the window whose records are
        not published from (module note); it needs set_t0. head_scale: "" (off), "path-b" (every
        sender) or "path-b:cx19,cx27" (those nodes' senders): the senders export the path-B head
        (module note, records_of_frame). full_cycle 2: the plain fold on a data chain, from the
        records whose replica took every data sign only (records_of_frame signs)."""
        self.full_cycle = bool(full_cycle)
        self.signs = full_cycle == 2
        self.rate_aid = bool(rate_aid)
        self.skip = tuple(float(x) for x in skip_ms) if skip_ms else None
        if self.skip is not None and not (
            len(self.skip) == 3 and 0.0 <= self.skip[0] < self.skip[1] <= self.skip[2]
        ):
            raise ValueError("skip_ms is (start, end, period) in ms with 0 <= start < end <= period")
        self.t0 = None  # UTC of the F-engine's frame 0 (s), set_t0
        # the path-B head (module note): None (off), True (every sender) or the node names it applies to
        hs = str(head_scale or "").strip()
        if not hs:
            self.head_scale = None
        elif hs == "path-b":
            self.head_scale = True
        elif hs.startswith("path-b:") and hs[7:].strip():
            self.head_scale = frozenset(x.strip() for x in hs[7:].split(",") if x.strip())
        else:
            raise ValueError('head_scale is "", "path-b" or "path-b:NODE[,NODE...]"')
        self.head_counts = {}  # 'scaled' / 'unsplit' records since the last summary line
        # the time-code correction (module note): an irigcode.IrigModel and the chain's carrier (Hz)
        self.irig = irig
        self.fc = float(carrier_hz)
        # the guard's candidates (module note): the configured model, the same with the generator's
        # date unshifted, and no correction; the one in force is irig_active
        self.irig_models = {}
        self.irig_active = None
        if irig is not None:
            self.irig_models = {"model": irig, "off": None}
            if irig.shift:
                self.irig_models["date0"] = irigcode.IrigModel(
                    irig.delay_s * 1e12, irig.d * 1e3, irig.tau * 1e3, 0
                )
            self.irig_active = "model"
        self._g = {"t0": None, "ss": {}, "n": 0, "cand": None, "streak": 0, "periods": 0}
        self._g_inc = {}  # prn -> (hop, {model: fleet increment}) of its last scored record
        self._exc_prev, self._exc_hop = None, None  # the last hop's excursions per model
        self._irig_err = 0  # hops a model fault left uncorrected (FADR IRIG ERROR)
        self._t0_i, self._t0_f = 0, 0.0
        self._t0_ms = 0.0
        self.log = log
        self.sats = {}
        self.last_win = None
        self.wait_win = int(wait_win)
        # Late senders (fold_windows), per sender, logged as FADR LATE: windows folded without
        # it, and frames of it that arrived after their window was folded.
        # folded window -> the senders it was folded with, when one was absent
        self._short = {}
        self._without = {}  # sender -> windows folded without it
        # sender -> [frames arriving after their window was folded, the most windows behind]
        self._late = {}
        self._late_t = None
        self.hpr = int(hpr)
        self.max_gap_rec = int(max_gap_rec)
        self.min_inst = int(min_inst)
        self.hps = Fraction(hps)
        self.grid_s = grid_s
        self.grid_hops = GRID_HOPS
        self._set_hpr(self.hpr)

    def set_t0(self, t0):
        """The absolute time of hop 0 (UTC seconds; None or 0 while unknown: nothing is skipped)."""
        if t0 and t0 != self.t0 and self.skip is not None:
            self._t0_ms = (t0 % (self.skip[2] * 1e-3)) * 1e3
        self.t0 = t0 or None
        if t0:
            # frame 0 as a whole UTC second and the rest: record times are kept relative to a whole second
            # so that short segments keep their length (irigcode.line_mean)
            self._t0_i = int(math.floor(t0))
            self._t0_f = t0 - self._t0_i

    def _rec_time(self, hop):
        """(whole UTC second, seconds after it) of the record starting at `hop`, at full precision"""
        q = Fraction(hop) / self.hps
        qi = math.floor(q)
        off = self._t0_f + float(q - qi)
        base = self._t0_i + int(qi)
        if off >= 1.0:
            base += 1
            off -= 1.0
        return base, off

    def _irig_rot(self, hop):
        """the phasor that takes the code's excursion out of the whole record starting at `hop` under
        the model in force (None when off or without a frame-0 time)"""
        m = self.irig_models.get(self.irig_active) if self.irig_active else None
        if m is None or self.t0 is None or not self.fc:
            return None
        base, t = self._rec_time(hop)
        dur = float(Fraction(self.hpr) / self.hps)
        return m.phasor(t, t + dur, self.fc, base).conjugate()

    def _irig_correct(self, hop, recs):
        """recs {prn: {inst: record tuple}} of one hop with the model in force taken out: A rotated, S
        rebuilt (squared folds per segment when the record straddles a boundary). Returns recs and, for
        the guard, {model: whole-record excursion in cycles} (None when the correction is not set up)."""
        if not self.irig_models or self.t0 is None or not self.fc:
            return recs, None
        try:
            return self._irig_correct_hop(hop, recs)
        except Exception as e:  # a model fault must never cost the fold: pass the records through
            self._irig_err += 1
            if self.log is not None and (self._irig_err in (1, 10, 100, 1000) or self._irig_err % 10000 == 0):
                self.log("FADR IRIG ERROR (%d so far): %s; this hop folded uncorrected" % (self._irig_err, e))
            return recs, None

    def _irig_correct_hop(self, hop, recs):
        base, t = self._rec_time(hop)
        dur = float(Fraction(self.hpr) / self.hps)
        exc = {}
        for name, m in self.irig_models.items():
            exc[name] = 0.0 if m is None else cmath.phase(m.phasor(t, t + dur, self.fc, base)) / TWO_PI
        m = self.irig_models.get(self.irig_active)
        if m is None:
            return recs, exc
        r_all = cmath.exp(-2j * math.pi * exc[self.irig_active])
        out = {}
        for prn, per_inst in recs.items():
            hfs = sorted(v[10] for v in per_inst.values())
            hf = hfs[len(hfs) // 2]
            if self.full_cycle or not 1e-6 < hf < 1.0 - 1e-6:
                rH = rT = r_all
            else:
                u = t + hf * dur
                rH = m.phasor(t, u, self.fc, base).conjugate()
                rT = m.phasor(u, t + dur, self.fc, base).conjugate()
            q = {}
            for i, v in per_inst.items():
                A, H = v[6], v[9]
                # an instance with no split to trust (an unsplit path-B record, an unsegmented
                # tracker) is rotated as one record, whatever the others' split
                if rH is rT or not 1e-6 < v[10] < 1.0 - 1e-6:
                    A2, H2 = A * r_all, H * r_all
                else:
                    H2 = H * rH
                    A2 = H2 + (A - H) * rT
                T2 = A2 - H2
                S2 = A2 if self.full_cycle else H2 * H2 + T2 * T2
                q[i] = (v[0], v[1], S2, v[3], v[4], v[5], A2, v[7], v[8], H2, v[10]) + v[11:]
            out[prn] = q
        return out, exc

    def _guard_score(self, prn, st, hop, res0, exc, exc_prev):
        """one record of the guard: the fleet increment under every model, second-differenced"""
        if exc is None or exc_prev is None or st.silent or st.n < 50:
            self._g_inc.pop(prn, None)
            return
        dres = st.res - res0
        act = self.irig_active
        inc = {
            k: dres + (exc[act] - exc_prev[act]) - (exc[k] - exc_prev[k]) for k in exc
        }
        last = self._g_inc.get(prn)
        self._g_inc[prn] = (hop, inc)
        if last is None or last[0] != hop - self.hpr:
            return
        d2 = {k: inc[k] - last[1][k] for k in inc}
        if min(abs(x) for x in d2.values()) > 0.06:
            return  # noise, a slip or a re-pin: no model explains it
        g = self._g
        for k, x in d2.items():
            g["ss"][k] = g["ss"].get(k, 0.0) + x * x
        g["n"] += 1

    def _guard_tick(self, chain, now):
        """every GUARD_S: score the models, switch after GUARD_MIN periods in a row (module note)"""
        g = self._g
        if not self.irig_models:
            return
        if g["t0"] is None:
            g["t0"] = now
            return
        if now - g["t0"] < GUARD_S:
            return
        n = g["n"]
        if n >= GUARD_MIN_N:
            rms = {k: math.sqrt(v / n) for k, v in g["ss"].items()}
            act = self.irig_active
            best = min(rms, key=rms.get)
            switched = False
            if best != act and rms[best] <= GUARD_GAIN * rms[act]:
                g["streak"] = g["streak"] + 1 if g["cand"] == best else 1
                g["cand"] = best
            else:
                g["streak"], g["cand"] = 0, None
            line = " ".join("%s %.4f" % (k, rms[k]) for k in sorted(rms))
            if g["streak"] >= GUARD_MIN:
                if self.log is not None:
                    self.log(
                        "FADR IRIG SWITCH %s: the time-code correction now uses '%s' (was '%s'): "
                        "record-to-record scatter, cycles, over the last %d periods of %.0f s: %s (n %d) "
                        "-- the site changed the code, its date or the coupling"
                        % (chain, best, act, GUARD_MIN, GUARD_S, line, n)
                    )
                self.irig_active = best
                g["streak"], g["cand"] = 0, None
                switched = True
            elif best != act and self.log is not None and rms[act] >= rms.get("off", 9.0):
                self.log(
                    "FADR IRIG WARN %s: the correction in force ('%s') scatters no less than none: %s "
                    "(n %d)" % (chain, act, line, n)
                )
            if not switched and g["periods"] % 10 == 0 and self.log is not None:
                head = ""
                if self.head_scale is not None:
                    hc = self.head_counts
                    head = "; path-b head: %d records rescaled, %d unsplit" % (hc.get("scaled", 0), hc.get("unsplit", 0))
                    self.head_counts = {}
                self.log("FADR IRIG %s: in force '%s'; scatter %s (n %d)%s" % (chain, act, line, n, head))
            g["periods"] += 1
        g["ss"], g["n"], g["t0"] = {}, 0, now

    def _clean(self, hop):
        """False for a record [hop, hop + hpr) that overlaps the skip window."""
        if self.skip is None or self.t0 is None:
            return True
        a, b, per = self.skip
        pf = Fraction(per).limit_denominator(10**6)
        s = (self._t0_ms + float((Fraction(hop * 1000) / self.hps) % pf)) % per
        rec = float(Fraction(self.hpr * 1000) / self.hps)
        return not (((s - a) % per) < (b - a) or ((a - s) % per) < rec)

    def _set_hpr(self, hpr):
        self.hpr = int(hpr)
        if self.grid_s is not None:
            self.grid_hops = self.hpr * max(1, round(self.grid_s * self.hps / self.hpr))

    def fold_windows(self, client, chain, prns, now):
        """Fold the windows newer than the last one folded that are ready. Returns the number
        of windows.

        Ready means every live sender has delivered the window, live being a sender whose newest
        window is at most wait_win behind the newest held. Senders are independent processes on
        several machines and their frames arrive up to a second apart; a window folded before a
        sender's frame for it arrived loses that sender's records for good (the frame lands in
        a window already folded), and when every sender but one is late at once the fold has
        fewer than min_inst vouchers and every arc on the chain breaks (12-10 03:55-05:52Z,
        eight times). A sender further behind than wait_win is not waited for, so the wait is
        bounded and a stopped node does not hold the chain. The windows are folded in order:
        the first one not ready holds the rest."""
        want = set(int(p) for p in prns)
        ws = client.windows(chain, lag=0)
        # An F-engine re-base restarts the window counter and the client re-anchors its ring on
        # the new epoch, so the newest window held drops far below the last one folded and no
        # window would pass the filter below until the counter climbed back. Every arc ends
        # there and the fold starts over, as after a broker restart.
        if (
            self.last_win is not None
            and ws
            and ws[-1] < self.last_win - EPOCH_MARGIN_WIN
        ):
            if self.log is not None:
                self.log(
                    "FADR EPOCH RESET %s: newest window %d is far below the last folded %d "
                    "(an F-engine re-base) -- %d arc(s) ended, folding restarts"
                    % (chain, ws[-1], self.last_win, len(self.sats))
                )
            self.last_win = None
            self._clear_sats()
            self._short.clear()
        wins = self._ready(client, chain, ws)
        todo = []
        for w, senders in wins:
            frames = client.frame_set(chain, w)
            absent = senders - set(frames)
            for i in absent:
                self._without[i] = self._without.get(i, 0) + 1
            self.last_win = w
            if absent:
                self._short[w] = set(frames)
            todo.append(frames)
        self._fold(todo, want, now)
        self._log_late(chain, now)
        self._guard_tick(chain, now)
        self._log_breaks(chain)
        return len(wins)

    def _fold(self, todo, want, now):
        """Folds the windows `todo`, [{sender: frame}, ...], in order, and forgets the satellites
        that stopped arriving."""
        for st in self.sats.values():
            st.proj = [0.0, 0, 0, 0]
        # windows the ring already dropped leave a hop gap: the arcs break honestly on it
        for frames in todo:
            by_hop = {}  # hop -> prn -> inst -> the records_of_frame tuple
            for inst, f in frames.items():
                if f.hops_per_record != self.hpr:
                    self._set_hpr(f.hops_per_record)
                hops = {}  # record slot -> hop, for the slots this frame filled
                for r in range(f.n_rec):
                    if f.has_record(r):
                        hops[r] = f.hop(r)
                        by_hop.setdefault(hops[r], {})
                hs = self.head_scale is True or (
                    self.head_scale is not None and inst.split(".", 1)[0] in self.head_scale
                )
                for prn, recs in records_of_frame(
                    f,
                    want,
                    self.full_cycle,
                    head_scale=hs,
                    counts=self.head_counts,
                    signs=self.signs,
                ).items():
                    for r, v in recs.items():
                        by_hop[hops[r]].setdefault(prn, {})[inst] = v
            for hop in sorted(by_hop):
                clean = self._clean(hop)
                by_hop[hop], exc = self._irig_correct(hop, by_hop[hop])
                exc_prev = self._exc_prev if self._exc_hop == hop - self.hpr else None
                self._exc_prev, self._exc_hop = exc, hop
                # Telemetry for this hop arrived without a record of the satellite carrying
                # prompt energy: its rows had none, or GnssTelemPack shipped no row for it (a
                # PRN not despread at the window's first record). The break line counts these
                # apart from the gap, which also covers records that never arrived.
                for prn, st in self.sats.items():
                    if prn in want and prn not in by_hop[hop] and st.hop is not None:
                        st.noenergy += 1
                for prn, per_inst in by_hop[hop].items():
                    st = self.sats.get(prn)
                    if st is None:
                        st = self.sats[prn] = SatAdr()
                    proj = st.proj
                    for v in per_inst.values():
                        if v[3] >= 0.0:
                            proj[0] += v[3]
                            proj[1] += 1
                        if v[4] > proj[2]:
                            proj[2] = v[4]
                        proj[3] |= v[5]
                    res0 = st.res
                    ok = fold_record(
                        st,
                        hop,
                        per_inst,
                        self.hpr,
                        hps=self.hps,
                        max_gap_rec=self.max_gap_rec,
                        min_inst=self.min_inst,
                        grid_hops=self.grid_hops,
                        full_cycle=self.full_cycle,
                        rate_aid=self.rate_aid,
                        clean=clean,
                    )
                    if ok and exc is not None:
                        self._guard_score(prn, st, hop, res0, exc, exc_prev)
                    st.t = now
        # satellites that stopped arriving: forget them after 30 s so a return is a new arc
        for prn in [p for p, s in self.sats.items() if now - s.t > 30.0]:
            del self.sats[prn]

    def _log_breaks(self, chain):
        # One FADR BREAK line per cycle naming every arc that broke and why: a fleet-wide break
        # reads as one line with every PRN and the same gap, which is the signature to look
        # for. A seeded satellite nobody tracks folds noise in short arcs, so only an arc that
        # lived BREAK_LOG_MIN_REC records gets a line.
        broke = [
            (p, s.last_break)
            for p, s in self.sats.items()
            if s.last_break is not None
            and s.last_break.get("logged") is None
            and s.last_break.get("n_rec", BREAK_LOG_MIN_REC) >= BREAK_LOG_MIN_REC
        ]
        if broke and self.log is not None:
            parts = []
            for p, b in sorted(broke):
                b["logged"] = True
                parts.append(
                    "%d:gap%.0f/dark%d/silent%d/noenergy%d/usable%d/vouch%d/lag%s"
                    % (
                        p,
                        b["gap_rec"],
                        b["dark_rec"],
                        b.get("silent_rec", 0),
                        b.get("noenergy_rec", 0),
                        b["n_usable"],
                        b["n_vouch"],
                        ",".join("%.0f" % x for x in b["inst_lag_rec"]),
                    )
                )
            self.log(
                "FADR BREAK %s: %d arc(s) ended -- prn:gap(records)/dark(records with too few "
                "usable instances)/silent(of those, the prompts had lost the signal)/noenergy("
                "records that arrived with no prompt energy)/usable/vouchers/"
                "instance-lag(records) %s" % (chain, len(broke), " ".join(parts))
            )

    def _clear_sats(self):
        self.sats.clear()

    def _ready(self, client, chain, ws):
        """[(window, the senders held for the chain)] to fold now, oldest first (fold_windows).
        Also counts the late frames of windows folded short and still held."""
        if not ws:
            return []
        newest = ws[-1]
        latest = self._sender_windows(client, chain, ws)
        live = [i for i, w in latest.items() if newest - w <= self.wait_win]
        held = set(ws)
        for w in [w for w in self._short if w not in held]:
            del self._short[w]
        for w, had in self._short.items():
            for i in set(client.frame_set(chain, w)) - had:
                rec = self._late.setdefault(i, [0, 0])
                rec[0] += 1
                rec[1] = max(rec[1], newest - w)
                had.add(i)
        out = []
        for w in ws:
            if self.last_win is not None and w <= self.last_win:
                continue
            if any(latest[i] < w for i in live):
                break
            out.append((w, set(latest)))
        return out

    @staticmethod
    def _sender_windows(client, chain, ws):
        """{sender: its newest window held}, from the client's bookkeeping if it has it."""
        fn = getattr(client, "sender_windows", None)
        if fn is not None:
            return fn(chain)
        out = {}
        for w in ws:
            for i in client.frame_set(chain, w):
                out[i] = w
        return out

    def _log_late(self, chain, now):
        """One FADR LATE line per LATE_LOG_S: the senders the fold went without (a lost frame,
        a stopped sender, or one more than wait_win behind), and those whose frames came after
        their window was folded, with how far behind the newest window they were."""
        if self._late_t is None:
            self._late_t = now
        if now - self._late_t < LATE_LOG_S:
            return
        if self.log is not None and (self._without or self._late):
            self.log(
                "FADR LATE %s: in %.0f s, windows folded without a sender: %s; frames that "
                "arrived after their window was folded (wait bound %d windows): %s"
                % (
                    chain,
                    now - self._late_t,
                    " ".join(
                        "%s %d" % kv
                        for kv in sorted(self._without.items(), key=lambda kv: -kv[1])
                    )
                    or "none",
                    self.wait_win,
                    " ".join(
                        "%s %d (up to %d windows behind)" % (i, v[0], v[1])
                        for i, v in sorted(self._late.items(), key=lambda kv: -kv[1][0])
                    )
                    or "none",
                )
            )
        self._late_t = now
        self._without = {}
        self._late = {}

    @staticmethod
    def _abs(abs_last, mod):
        return fleet_abs(_abs_of(*abs_last), mod)

    def publish(self, carrier_hz, now):
        """{prn: fields} for the publisher: the Doppler-only ADR (what the fold accumulates),
        the full ADR with the exact nominal f_c*(hop - hop0)/hps added back, and the hops."""
        out = {}
        fc = Fraction(carrier_hz).limit_denominator(1)
        mod = 1.0 if self.full_cycle else 0.5
        for prn, s in self.sats.items():
            if s.hop is None or s.n < 2:
                continue
            # under skip_ms the row is the state at the last record outside the window, when
            # this arc has one with a step behind it; else the live state
            p = s.pub
            if self.skip is not None and p is not None and p[8] == s.arc and p[4] >= 2:
                hop, adr, trim, res, n, n_inst, n_silent, abs_last = p[:8]
            else:
                hop, adr, trim, res, n = s.hop, s.adr, s.trim, s.res, s.n
                n_inst, n_silent, abs_last = s.n_inst, s.n_silent, s.abs_last
            nominal = Fraction(hop - s.hop0) / self.hps * fc
            out[prn] = {
                "dop_cycles": adr,
                "hop": hop,
                "hop0": s.hop0,
                "arc": s.arc,
                "n_rec": n,
                "n_inst": n_inst,
                "n_silent": n_silent,
                # the bright-satellite projection over this cycle's records: b the mean cost
                # on this satellite where a basis was in force (-1 none), k the largest rank,
                # src the OR of the sources (1 own row, 2 sibling chain, 4 probe stack)
                "proj_b": s.proj[0] / s.proj[1] if s.proj[1] else -1.0,
                "proj_k": s.proj[2],
                "proj_src": s.proj[3],
                "trim_cycles": trim,
                "res_cycles": res,
                # the full received phase, the exact nominal added back to the
                # Doppler-only accumulator (a double holds ~3e13 cycles to 4e-3)
                "cycles": float(Fraction(adr) + nominal),
                "age_s": round(now - s.t, 2),
                # the fold's period, and the absolute fraction (module note) at this hop and at
                # the arc's first record: [frac, spread, n], cycles on the period abs_mod
                "full_cycle": self.full_cycle,
                "abs_mod": mod,
                "abs": list(self._abs(abs_last, mod) or ()) or None,
                "abs0": list(s.abs0) if s.abs0 else None,
                "n_flip": s.n_flip,
            }
            # Only this arc's snapshots: a break resets the accumulator, so an older arc's
            # phase is not continuous with the current one and must never pair against it.
            g = [t for t in s.grid if t[2] == s.arc]
            if g:
                gh, ga, _garc, gn = g[-1]
                out[prn].update(
                    {
                        "g_hop": gh,
                        "g_dop_cycles": ga,
                        "g_n_rec": gn,
                        "g_cycles": float(
                            Fraction(ga) + Fraction(gh - s.hop0) / self.hps * fc
                        ),
                    }
                )
                # g_hist: [hop, dop_cycles, cycles, n_rec] for each retained grid hop of this
                # arc, newest last; the g_* scalars above are its last entry.
                out[prn]["g_hist"] = [
                    [h, a, float(Fraction(a) + Fraction(h - s.hop0) / self.hps * fc), n]
                    for h, a, _arc, n in g
                ]
        return out


def _struct(name, fields):
    """A ctypes structure from "type name[ name...]" lines; type is i, q, Q or d, a trailing *N an array."""
    kinds = {"i": ctypes.c_int32, "q": ctypes.c_int64, "Q": ctypes.c_uint64, "d": ctypes.c_double}
    out = []
    for line in fields.strip().splitlines():
        kind, *names = line.split()
        for n in names:
            n, _, m = n.partition("*")
            out.append((n, kinds[kind] * int(m) if m else kinds[kind]))
    return type(name, (ctypes.Structure,), {"_fields_": out})


# The structures of native/fadr.cpp, field by field.
_Conf = _struct(
    "FadrConf",
    """
    i slots*14 hdr_bytes full_cycle signs rate_aid min_inst max_gap_rec n_model model_on*3
    d delay_s*3 resp_s*3 tau_s*3
    q shift_days*3 hps_num hps_den
    d fc dark_db r_min solo_r_min lvl_decay_db_h head_drive_max
    i r_min_inst silent_min_rec solo_pool_rec lvl_ema_rec lvl_warm_rec
    i rate_win rate_min rate_sure rate_keep_rec pad
    d rate_r_min rate_r_early
    """,
)
_Frame = _struct(
    "FadrFrame",
    """
    q wstart0
    Q present
    q len
    i sender n_rec n_prn row_total hpr fft_len head_scale pad
    """,
)
_Window = _struct("FadrWindow", "q hpr grid_hops\ni n_frame pad")
_Call = _struct(
    "FadrCall",
    """
    d now
    q t0_i
    d t0_f
    i has_t0 active guard_reset clear_sats
    q scaled unsplit guard_n
    d guard_ss*3
    """,
)
_Sat = _struct(
    "FadrSat",
    """
    q hop hop0 arc n n_flip
    d adr trim res t
    i prn n_inst n_silent silent
    d proj_sum
    q proj_n proj_k proj_src
    d abs_frac abs_spread abs0_frac abs0_spread
    i abs_n abs0_n n_grid has_break
    q grid_hop*4 grid_arc*4 grid_n*4
    d grid_adr*4
    q brk_hop brk_n_rec brk_dark brk_silent brk_noenergy brk_usable brk_vouch
    d brk_gap brk_lag*3
    i brk_n_lag brk_flip
    """,
)


class NativeFleetAdr(FleetAdr):
    """FleetAdr with the fold in C++ (native/fadr.cpp): the same windows, bits, rows and log lines.
    self.sats holds what publish() and the log read of each satellite, refilled by every fold.
    A chain with skip_ms, and a host without the library, take FleetAdr (make())."""

    _lib = None

    @classmethod
    def lib(cls):
        """The library, or None without one that fits this source and these structures."""
        if NativeFleetAdr._lib is None:
            lib = native.load()
            if lib is None:
                return None
            sizes = (ctypes.c_int32 * 5)()
            lib.fadr_sizes(sizes)
            if list(sizes) != [ctypes.sizeof(t) for t in (_Conf, _Frame, _Window, _Call, _Sat)]:
                return None
            lib.fadr_new.restype = ctypes.c_void_p
            lib.fadr_new.argtypes = [ctypes.POINTER(_Conf)]
            lib.fadr_free.argtypes = [ctypes.c_void_p]
            lib.fadr_free.restype = None
            lib.fadr_fold.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_Call),
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.POINTER(_Frame),
                ctypes.POINTER(_Window),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
            ]
            lib.fadr_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Sat), ctypes.c_int]
            lib.fadr_probe.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
            ]
            NativeFleetAdr._lib = lib
        return NativeFleetAdr._lib

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        lib = self.lib()
        if lib is None or self.skip is not None:
            raise ValueError("no native fold library, or skip_ms is set")
        c = _Conf()
        c.slots[:] = _ROW_SLOTS
        c.hdr_bytes = _HDR_BYTES
        c.full_cycle, c.signs, c.rate_aid = self.full_cycle, self.signs, self.rate_aid
        c.min_inst, c.max_gap_rec = self.min_inst, self.max_gap_rec
        self._models = list(self.irig_models)
        c.n_model = len(self._models)
        for i, m in enumerate(self.irig_models.values()):
            if m is not None:
                c.model_on[i] = 1
                c.delay_s[i], c.resp_s[i], c.tau_s[i] = m.delay_s, m.d, m.tau
                c.shift_days[i] = m.shift
        c.hps_num, c.hps_den, c.fc = self.hps.numerator, self.hps.denominator, self.fc
        c.dark_db, c.r_min, c.solo_r_min, c.lvl_decay_db_h = DARK_DB, R_MIN, SOLO_R_MIN, LVL_DECAY_DB_H
        c.head_drive_max, c.r_min_inst, c.silent_min_rec = HEAD_DRIVE_MAX, R_MIN_INST, SILENT_MIN_REC
        c.solo_pool_rec, c.lvl_ema_rec, c.lvl_warm_rec = SOLO_POOL_REC, LVL_EMA_REC, LVL_WARM_REC
        c.rate_win, c.rate_min, c.rate_sure, c.rate_keep_rec = RATE_WIN, RATE_MIN, RATE_SURE, RATE_KEEP_REC
        c.rate_r_min, c.rate_r_early = RATE_R_MIN, RATE_R_EARLY
        self._h = ctypes.c_void_p(lib.fadr_new(ctypes.byref(c)))
        self._call = _Call()
        self._ids = {}  # sender -> its index in the library
        self._out = (_Sat * 64)()

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.fadr_free(self._h)

    def _clear_sats(self):
        self.sats.clear()
        self._call.clear_sats = 1

    def _fold(self, todo, want, now):
        lib, call, hs = self._lib, self._call, self.head_scale
        frames = [(i, f) for w in todo for i, f in w.items()]
        bufs = (ctypes.c_char_p * max(1, len(frames)))(*(f._buf for _, f in frames))
        recs = (_Frame * max(1, len(frames)))()
        for q, (i, f) in zip(recs, frames):
            sid = self._ids.get(i)
            if sid is None:
                sid = self._ids[i] = len(self._ids)
            q.wstart0, q.present, q.len, q.sender = f.wstart0, f.present, len(f._buf), sid
            q.n_rec, q.n_prn, q.row_total = f.n_rec, f.n_prn, f.row_total
            q.hpr, q.fft_len = f.hops_per_record, f.fft_len
            q.head_scale = hs is True or (hs is not None and i.split(".", 1)[0] in hs)
        wins = (_Window * max(1, len(todo)))()
        for q, w in zip(wins, todo):
            for f in w.values():
                if f.hops_per_record != self.hpr:
                    self._set_hpr(f.hops_per_record)
            q.hpr, q.grid_hops, q.n_frame = self.hpr, self.grid_hops, len(w)
        call.now, call.has_t0, call.t0_i, call.t0_f = now, self.t0 is not None, self._t0_i, self._t0_f
        call.active = self._models.index(self.irig_active) if self._models else -1
        call.scaled = call.unsplit = 0
        ids = (ctypes.c_int32 * max(1, len(want)))(*want)
        n = lib.fadr_fold(self._h, call, bufs, recs, wins, len(todo), ids, len(want))
        call.clear_sats = call.guard_reset = 0
        for key, m in (("scaled", call.scaled), ("unsplit", call.unsplit)):
            if m:
                self.head_counts[key] = self.head_counts.get(key, 0) + m
        self._g["n"] = call.guard_n
        self._g["ss"] = dict(zip(self._models, call.guard_ss)) if call.guard_n else {}
        if n > len(self._out):
            self._out = (_Sat * (2 * n))()
        lib.fadr_state(self._h, self._out, n)
        self.sats = {o.prn: self._sat(o) for o in self._out[:n]}

    def probe(self, prn, sender):
        """(level dB, records learned, 1 with a phase of its own, that phase, the arc's rate, run,
        dark, noenergy) of one satellite and sender, for the tests; None without them."""
        x = (ctypes.c_double * 8)()
        ok = sender in self._ids and self._lib.fadr_probe(self._h, prn, self._ids[sender], x)
        return tuple(x) if ok else None

    def _sat(self, o):
        s = SatAdr()
        s.hop = o.hop if o.arc else None
        s.hop0, s.arc, s.n, s.n_flip = o.hop0, o.arc, o.n, o.n_flip
        s.adr, s.trim, s.res, s.t = o.adr, o.trim, o.res, o.t
        s.n_inst, s.n_silent, s.silent = o.n_inst, o.n_silent, bool(o.silent)
        s.proj = [o.proj_sum, o.proj_n, o.proj_k, o.proj_src]
        s.abs_last = (o.abs_frac, o.abs_spread, o.abs_n) if o.abs_n else None
        s.abs0 = (o.abs0_frac, o.abs0_spread, o.abs0_n) if o.abs0_n else None
        s.grid = list(zip(o.grid_hop, o.grid_adr, o.grid_arc, o.grid_n))[: o.n_grid]
        if o.has_break:
            s.last_break = {
                "hop": o.brk_hop,
                "n_rec": o.brk_n_rec,
                "gap_rec": o.brk_gap,
                "dark_rec": o.brk_dark,
                "silent_rec": o.brk_silent,
                "noenergy_rec": o.brk_noenergy,
                "n_usable": o.brk_usable,
                "n_vouch": o.brk_vouch,
                "inst_lag_rec": list(o.brk_lag[: o.brk_n_lag]),
            }
            if o.brk_flip:
                s.last_break["flip"] = True
        return s

    @staticmethod
    def _abs(abs_last, mod):
        return abs_last

    def _guard_tick(self, chain, now):
        t0 = self._g["t0"]
        super()._guard_tick(chain, now)
        if t0 is not None and self._g["t0"] != t0:
            self._call.guard_reset = 1  # a period ended: the next one is counted from zero


class ShadowFleetAdr(FleetAdr):
    """The Python fold, with the C++ one run beside it on the same frames; every difference between
    what the two would publish is counted and logged (FADR NATIVE lines, once a minute)."""

    def __init__(self, *a, log=None, **k):
        super().__init__(*a, log=log, **k)
        self.other = NativeFleetAdr(*a, log=self._other_log, **k)
        self._lines, self._other_lines = [], []
        self._cmp = [None, 0, 0, 0, ""]  # since, passes, rows, rows that differ, the first of them
        self._cpu = [0.0, 0.0]

    def _other_log(self, line):
        self._other_lines.append(line)

    def set_t0(self, t0):
        super().set_t0(t0)
        if hasattr(self, "other"):
            self.other.set_t0(t0)

    def _clear_sats(self):
        super()._clear_sats()
        self.other._clear_sats()

    def _fold(self, todo, want, now):
        t = [time.thread_time()]
        super()._fold(todo, want, now)
        t.append(time.thread_time())
        self.other._fold(todo, want, now)
        t.append(time.thread_time())
        self._cpu[0] += t[1] - t[0]
        self._cpu[1] += t[2] - t[1]

    def _guard_tick(self, chain, now):
        self._chain = chain
        super()._guard_tick(chain, now)
        self.other._guard_tick(chain, now)

    def publish(self, carrier_hz, now):
        out = super().publish(carrier_hz, now)
        got = self.other.publish(carrier_hz, now)
        c = self._cmp
        c[0] = now if c[0] is None else c[0]
        c[1] += 1
        c[2] += len(out)
        for p in sorted(set(out) | set(got)):
            if repr(out.get(p)) != repr(got.get(p)):
                c[3] += 1
                if not c[4]:
                    a, b = out.get(p) or {}, got.get(p) or {}
                    c[4] = "; first: prn %d hop %s %s" % (
                        p,
                        a.get("hop"),
                        " ".join(
                            "%s %r/%r" % (k, a.get(k), b.get(k))
                            for k in dict(a, **b)
                            if repr(a.get(k)) != repr(b.get(k))
                        )[:300],
                    )
        if now - c[0] >= 60.0:
            if self.log is not None:
                same = (self.irig_active, self._g) == (self.other.irig_active, self.other._g)
                self.log(
                    "FADR NATIVE %s: %d passes, %d rows, %d differ%s; guard %s; cpu %.2f s Python, %.3f s C++"
                    % (self._chain, c[1], c[2], c[3], c[4], "same" if same else "DIFFERS", self._cpu[0], self._cpu[1])
                )
            self._cmp, self._cpu = [now, 0, 0, 0, ""], [0.0, 0.0]
        return out


_STATE = {}


def _fold_class(ctx, log):
    """The fold --fadr-native asks for: 0 the Python one, 2 the C++ one, 1 the Python one with the
    C++ one compared beside it. The Python one also where the C++ one cannot run."""
    mode = int(getattr(ctx.args, "fadr_native", 0))
    if not mode:
        return FleetAdr
    if str(getattr(ctx.args, "fadr_skip_ms", "") or ""):
        why = "--fadr-skip-ms is set"
    elif NativeFleetAdr.lib() is None:
        why = "no library %s; build it with python3 -m gnss_broker.native" % native.path()
    else:
        log(
            "FADR NATIVE %s: the carrier fold runs in %s"
            % (ctx.chain_id, "C++" if mode == 2 else "Python, with the C++ one compared beside it")
        )
        return NativeFleetAdr if mode == 2 else ShadowFleetAdr
    log("FADR NATIVE %s: the carrier fold runs in Python: %s" % (ctx.chain_id, why))
    return FleetAdr


def stage_fleet_adr(ctx):
    """Fold this cycle's telemetry into the chain's fleet ADRs; {} when telemetry is absent."""
    if ctx.telem_client is None or not ctx.telem_chain:
        return {}
    fa = _STATE.get(ctx.chain_id)
    if fa is None:
        from gnss_broker.transport import _log

        # CHORD's F-engine geometry by default; another receiver's hop rate (--hops-per-sec)
        # with a 1 s grid, and its instance count (--dll-min-instances, 1 for a one-receiver
        # instrument).
        hps = Fraction(ctx.args.hops_per_sec).limit_denominator(1000)
        fa = _STATE[ctx.chain_id] = _fold_class(ctx, _log)(
            log=_log,
            hps=hps,
            grid_s=None if hps == HPS else 1.0,
            min_inst=min(2, int(ctx.args.dll_min_instances)),
            full_cycle=int(getattr(ctx.args, "fadr_full_cycle", 0)),
            rate_aid=bool(getattr(ctx.args, "fadr_rate_aid", 0)),
            skip_ms=[float(x) for x in str(getattr(ctx.args, "fadr_skip_ms", "") or "").split(",") if x]
            or None,
            irig=irigcode.from_spec(getattr(ctx.args, "fadr_irig", "") or ""),
            carrier_hz=float(ctx.args.carrier_hz),
            head_scale=getattr(ctx.args, "fadr_head_scale", "") or "",
        )
        if fa.head_scale is not None:
            _log(
                "FADR HEAD %s: the exported head is read as path-B's (x sqrt(hf), clipped past a drive of %.1f) "
                "on %s; rescaled before the segments are formed, clipped records unsplit"
                % (
                    ctx.chain_id,
                    HEAD_DRIVE_MAX,
                    "every sender" if fa.head_scale is True else "the senders of " + ",".join(sorted(fa.head_scale)),
                )
            )
        if fa.irig is not None:
            _log(
                "FADR IRIG %s: each record's time-code excursion (delay %.1f ps, response %.2f ms + %.2f ms "
                "low-pass, generator date shifted %d days) is taken out at %.3f MHz (%.3f cycle while high)"
                % (
                    ctx.chain_id,
                    fa.irig.delay_s * 1e12,
                    fa.irig.d * 1e3,
                    fa.irig.tau * 1e3,
                    fa.irig.shift,
                    fa.fc / 1e6,
                    fa.fc * fa.irig.delay_s,
                )
            )
    _t0 = getattr(ctx, "utc0_sample0", 0.0)
    if fa.skip is not None and _t0 and _t0 != fa.t0 and fa.log is not None:
        fa.log(
            "FADR SKIP %s: rows and grid snapshots are not taken on records overlapping "
            "%.1f-%.1f ms of every %.0f ms of absolute time (frame0 %.6f)"
            % ((ctx.chain_id,) + fa.skip + (_t0,))
        )
    fa.set_t0(_t0)
    now = ctx.drp.now_w or 0.0
    fa.fold_windows(
        ctx.telem_client,
        ctx.telem_chain,
        set(ctx.seeds) | set(ctx.dllp.fleet or {}),
        now,
    )
    return fa.publish(ctx.args.carrier_hz, now)
