# CHORD GNSS beam-cube archive — raw, L0, and the trim ladder

> ✅ **The cf06 references in this document are correct and deliberate.** When the live GNSS
> stack moved to `gnss` on 2026-09-17 the cube leg deliberately stayed: the archiver, the
> compactor and the static viewer :8877 are offline analysis, and cf06's two now-idle L40S are
> where GPU benchmarking belongs. See [`CHORD_GNSS_RUNBOOK.md`](CHORD_GNSS_RUNBOOK.md) §6.

The beam cube is the (PRN slot × subband bin × element) pair of sums — incoherent |A|² (the
beam) and coherent Σ A·rot (the arc) — over one ~1.007 s window, produced by every
`GnssGpuRecordAssemble` instance in the fleet (15 per node, 14 on cx44 = 89 senders) and
PUSHED to cf06 (`bufferSend` → `bufferRecv:11070` → `rawFileWrite`). This document is the
archive that receives it: where the bytes are, what each level means, how to read it, and how to
tell a hole from a loss. The plan it implements is `fixtures/recording_plan_20260905.md`.

The archiver runs on cx40 and writes its raw files to cx40's own disk; only what the fold makes
of them goes to cs00 (§3a).

```
/var/tmp/kvand-cube/  (cx40)
  raw/gnss_cube_v2_NNNNNNN.raw       GnssCubeWrite bundles, 3600 frames each (~9 s of fleet, 227 MB)
  done/                              folded raw files, the last ~11 h of them, oldest deleted first
/mnt/cs00/data/kvand/gnss_cube/
  raw_v1/                            raw files waiting on cs00: the series gnss_cube_v1 (until the
                                     move to cx40's disk) and what the local disk had no room for
  raw_done/  raw_refused/            files of raw_v1 already folded (3 days); refused files (kept)
  l0/manifest.jsonl                  which raw files have been folded (size, mtime, epoch), a line each
  l0/<pointing>/<sender>/<YYYYMMDD>.h5      L0: every live (window, slot) cell, float32 as shipped
  rung12/<pointing>/<sender>/<YYYYMMDD>.h5  exact 12-window (~12 s) sums
  rung60/<pointing>/<sender>/<YYYYMMDD>.h5  exact 60-window (~60 s) sums
  phase12/<pointing>/<sender>/<YYYYMMDD>.h5 12-window sums steered to each satellite (compact --phase-model)
```

`<sender>` is `cx19_gnss0_bds_b2b_n2assemble` — the node and the stage, i.e. the chain's full
address as it travels in the frame (`cx19_gnss0_b2b_n2assemble`, and `cx19_gnss0_n2assemble` for
GPS L5, in archives written before the stages carried the broker chain key). `<pointing>` comes
from `config/pointings.yaml`, a DECLARED epoch table (a map builder must never sum two pointings
by accident; undeclared time lands under `unknown/`, visibly).

## 1. Sizes, measured 2026-09-05

| level  | logical              | on cs00 (compresses at rest) | ratio to raw |
|--------|----------------------|------------------------------|--------------|
| raw    | 9 MB/s = 780 GB/day  | ~260 GB/day (3.0× at rest)   | 1            |
| L0     | ~190 GB/day          | ~185 GB/day (≈1.03×)         | 0.7 on disk  |
| rung12 | ~16 GB/day           | ~16 GB/day                   | 1/16         |
| rung60 | ~3.3 GB/day          | ~3.3 GB/day                  | 1/80         |

⚠️ THE RAW ARCHIVE IS ALREADY 3× COMPRESSED BY THE FILESYSTEM (the zero pad and the dead
slots), so L0 buys STRUCTURE — per-sender day files, a UTC axis, indexable rows — much more than
it buys space. The space is in the rungs. Retention is a P6 decision (KV); nothing here deletes.
cs00 had 207 TB free on 2026-09-05: raw alone is ~2 years.

L0 keeps 12.3 live slots per window on average (11.8–12.7 per chain), out of 24–32 slots.

## 2. What is in a frame, and what is NOT

`lib/stages/gnss/gnssRecord.hpp` "BEAM-CUBE FRAME" is the layout. Two things worth restating:

- **A slot with `n_rec == 0` is SILENCE, not a zero.** The producer leaves prn = 0 and every
  array zero for a PRN that did not run this window; L0 drops those rows entirely. Reading a
  zero row as "no power" is the one measurement a transport must never manufacture.
- **The frame carries linear SUMS with their term counts.** `incoh/w` is a mean power;
  windows ADD; decibels do not. Nothing in this archive is a dB or a mean.
- **v2 frames (archived 2026-09-05 17:03 → the v3 cycle) carry no UTC.** The time axis is
  F-engine samples (`wstart`, `sample_rate`) and the epoch of sample 0 lived in the node config
  (`frame0_utc`, GPS-week-rollover corrected). **v3** (CUBE_VERSION 3, header +8 bytes: `double
  utc0` at 96, chain string at 104, frame 101 208 B) puts it in the frame. The reader
  (`gnss_cube_read.py`) accepts both; the compactor folds v3 only and refuses a v2 file (§4).

## 3. The tools

All Python here runs with `/home/kvand/gnss/venv/bin/python` (h5py, numpy; venv-ft has no
h5py) **on cf06** with absolute paths — the nodes are production trackers.

- `python/scripts/gnss/gnss_cube_read.py ls|head` — the raw files, frame by frame.
- `python/scripts/gnss/gnss_cube_compact.py`
  - `compact` — raw → L0, idempotent through `l0/manifest.jsonl`; only CLOSED raw files (every
    file but the newest) unless `--include-open`. ~3400 frames/s on cf06 = ~38× real time.
  - `ls [--gaps]` — completeness per L0 file with every hole ATTRIBUTED (§5).
  - `rung --n 12 60` — L0 → exact sums per (absolute block = idx // n, slot, prn), every n from
    one read. A PRN swap inside a block yields two rows (`n_win` < n), never a mixed sum.
    `--skip-done` skips an L0 file whose rungs are newer; `--max-read-mbps` holds the reads to
    an average. ~25 s for both rungs of a 5.2 GB L0 file on corrcal (~200 MB/s).
  - `verify --raw F.raw` — N random live cells re-read from L0 and compared BIT-FOR-BIT.
- `scripts/gnss/site/cube_staging_loop.sh` on cx40 (the only L0 writer; user unit
  `kvand-cube-staging`, run from a pinned copy of the repository): fold the local raw files, set
  them aside, then the backlog in `raw_v1/`, 150 files a step, and with RUNG_MBPS > 0, once a day
  from 00:20 UTC, `cube_rungs.sh` in the background: rungs for every closed day of the last 14
  that lacks them, newest first.
- `scripts/gnss/site/cube_spool.py` on cx40: the local raw files and their limits (§3a).
- `scripts/gnss/site/cubecompact_up.sh` (cf06 stack style, restarts the loop) →
  `cubecompact_loop.sh`: `compact` every 300 s; after 00:20 UTC, rungs for YESTERDAY once.
  Log `/tmp/gnss_cubecompact.log` on cf06. Refusals ("REFUSED") in that log are the epoch gate.

## 3a. The raw files on cx40's disk

`/var/tmp/kvand-cube` is on cx40's root file system, where the broker, the gather, the aggregator
and the site standalone live too. The archiver writes 26 MB/s (93 GB an hour, 2.24 TB a day), so
the disk's 3.4 TB of room must be defended. All limits are constants at the top of
`cube_spool.py`; three things apply them: the loop after each fold, the guard (`cube_spool.py
guard`, cron every 3 min, which needs neither the loop nor cs00) and the archiver's unit file.
The guard's crontab line runs a copy, `/var/tmp/kvand-cube/cube_spool.py`, with `python3 -I` and
`HOME=/var/tmp`, so that a hanging NFS home does not stop it either. After a change of the limits
copy the file there again.

| limit | value | what happens there |
|---|---|---|
| `DONE_MAX_GB` | 1000 | the oldest files of `done/` are deleted (10.7 h of raw at the full rate) |
| `RAW_MAX_GB` | 700 | the oldest unfolded files move to cs00 `raw_v1/` at `OVERFLOW_MBPS` = 40 MB/s |
| `DISK_FLOOR_GB` | 1200 free | `done/` shrinks, down to nothing, to keep it; then `raw/` overflows for it |
| `START_FREE_GB` | 800 free | with less the archiver refuses to start |
| `STOP_FREE_GB` | 600 free | the guard stops the archiver and leaves `ARCHIVER_STOPPED` |

**RAM first, the disk as spill** (the code supports it; on only once the configs are switched).
The NVMe disk is near its rated write endurance, mostly from `raw/`. With the switch the archiver
writes to a 600 GB tmpfs, `/mnt/gnss-ram-cube/kvand-cube/raw`, whose `done/` is on the same tmpfs
(the set-aside stays a rename). Its guard runs with `--limits ram`:

| limit (`RAM_*`) | value | what happens there |
|---|---|---|
| `RAM_DONE_MAX_GB` | 300 | the oldest files of the tmpfs's `done/` are deleted (3.2 h) |
| `RAM_RAW_MAX_GB` | 200 | the oldest unfolded files spill to `/var/tmp/kvand-cube/raw` (2.2 h behind), never to cs00, and only while the disk has `START_FREE_GB` (800) free |
| `RAM_DISK_FLOOR_GB` | 100 free | `done/` shrinks, then `raw/` spills, to keep it; 600 − 300 − 200 = 100 |
| `RAM_START_FREE_GB` | 80 free | with less the archiver refuses to start (below the floor, so a spill always gives it back) |
| `RAM_STOP_FREE_GB` | 40 free | the guard stops the archiver: 26 min before the tmpfs is full |

The disk spool keeps its guard and its limits above (and `--archiver-dir`, the tmpfs's `raw/`, for
the end of `ARCHIVER_STOPPED`): its `raw/` now takes only spill, which still overflows to cs00
past 700 GB. The loop (`SPILL_SPOOL`) folds the tmpfs, then the spill, oldest first and all of it,
under the disk spool's lock, into the disk's `done/`, then the cs00 backlog. A reboot empties the
tmpfs: what was unfolded there is lost. That is at most `RAM_RAW_MAX_GB` (normally under 1.5 h of
files) only while the disk takes spill; with the spill held at the disk's 800 GB floor (cs00 away
for long) the tmpfs fills with unfolded files to its 40 GB stop, ~560 GB, all lost at a reboot.

The archiver would also number from 0000000 again after a reboot, under names the manifest holds.
So `room --stem gnss_cube_v3` (the archiver's ExecStartPre), finding no file of the stem in `raw/`,
puts an empty one there, numbered past the largest of: one number every 4 s since
2026-12-24T00:00Z (`SEED_T0`, `SEED_S`; a stem that starts after it and writes a file every 8.75 s
never gets there); the highest number per stem the tmpfs's guard keeps in
`/var/tmp/kvand-cube/numbering.json` (`--mark`) plus 1000; the disk spool's files plus 1000. The
fold records it as empty (never below 1; with the host clock before `SEED_T0` and no mark or
disk file, `room` fails: the archiver does not start on a wrong clock). Numbers reach 8 digits in 2028-04; `closed()` orders them by number. The
net under it: a manifest entry stands for a file only at its size and its mtime (within 1 s), so
another file of a folded name is never set aside as folded (`SET ASIDE REFUSED ... another file of
this name was folded`; compact says `REUSED NAME`), and the overflow still moves it out of the
tmpfs.

How long a fault takes to get from one to the next, from an empty `raw/` and a full `done/`:

- The loop is dead, cs00 is fine: an alarm after 2 h, 700 GB after 7.5 h, and from then on the
  overflow keeps `raw/` there for as long as cs00 has room. Nothing is lost.
- cs00 hangs or takes no writes (the loop then stands still too), or the loop hangs with the lock
  held: an alarm after 2 h, 700 GB after 7.5 h, `done/` starts to shrink after 13 h and is empty
  after 24 h, and the archiver is stopped after 30 h. Only then is anything lost.
- The NFS home hangs: the loop and `fleet_health.py` stand still, so there is **no alarm**. The
  guard goes on: overflow after 7.5 h, as with a dead loop.
- The guard is dead, the loop is alive: the loop holds `done/` in its budget by itself; an alarm
  after 15 min.
- Both are dead: the disk is full after 26 h. Alarms after 15 min and 2 h; if cron itself is dead
  there are none.

**After a stop by the guard** nothing starts the archiver but a person (or a reboot, when 800 GB
are free): free the disk, then `systemctl --user start gnss-cubevm-arch.service` on cx40. The flag
file goes when raw files appear again.

The rules that keep each raw file in one piece and folded once:

- A raw file moves only when the manifest records it at its present size, and `done/` gives up
  only files listed in `folded.json`, which the set-aside writes from the manifest (again, if it is
  lost; until then the guard reports an error when `done/` is over its budget). The newest and the
  highest-numbered file always stay in `raw/` (§7).
- The loop holds the lock `/var/tmp/kvand-cube/lock` from the start of a fold to the end of its
  set-aside, and the overflow while it moves files, so a fold never meets a file that goes away.
- A file goes to cs00 (overflow and refused files, both at `OVERFLOW_MBPS`) as `*.raw.part`, is
  synced, gets its mtime (the epoch gate reads it, §4), and is renamed; only then does the local
  one go. A kill leaves it whole in one place or in both, and the manifest, keyed by name, keeps the
  second copy from being folded.
- A fold killed after its write of L0 and before its lines in the manifest reads those files again;
  an L0 file takes no rows from a raw file it already lists in `source_files`, so its windows are
  there once. The exception is a kill inside HDF5's own write of one day file (about 1 ms a file, by
  estimate 1 % of the moments a kill can fall on): that one sender's file can then hold the batch
  twice, or not open. `phase12` is written after L0 and may lack the windows of that batch (up to 12
  raw files, 105 s): `wmask` shows it, and the fold's log names the files.
- The files are not synced to the local disk: a crash of cx40 can cut short the last ~30 s.

**What a person has to do**

- *Before a planned reboot of cx40*: `systemctl --user stop kvand-cube-staging`, best in its pause
  (then it returns at once; else after the running pass, about 21 min and at most 32 at the slowest
  rates seen). A reboot by itself gives the fold 5 s (`user@.service`), whatever
  `TimeoutStopSec` = 1 h in the loop's unit says. With the tmpfs spool, first stop the archiver
  and move what it holds unfolded to the disk: `/usr/bin/python3 -I
  /var/tmp/kvand-cube/cube_spool.py overflow --spool /mnt/gnss-ram-cube/kvand-cube --limits ram
  --raw-max-gb 0 --all` (the loop folds it as spill).
- *`cube fold` alarm*: the loop's log says which file the fold stops at or leaves alone (`FOLD FAILED`,
  `cannot be read`, `refusing to mix`). Newer files are folded meanwhile, unless the fault is in the
  current day's L0: then everything waits in `raw/`.
- *After any killed fold*, within about 11 h, while `done/` still holds its raw files: open every L0
  file of that day and look for a repeated `win` at the same `idx`. A file that has one, or does not
  open, is a day file damaged later (below).
- *`cube phase` alarm*: the last fold ran without its phase stage, or the stage dropped rows; the
  loop's log says why. `phase12` can be made again only from raw files still in `done/`.
- *An L0 day file that does not open*, from a fold killed in the first flush of a new day: delete
  that one file. None of its raw files is in the manifest, so the next pass writes it again, and
  the other senders' files take nothing twice.
- *A day file damaged later*: delete it and its `phase12` file, take the lines of the day's raw files
  out of the manifest (loop stopped), and fold the day again. That needs the raw files of the whole
  UTC day, but `done/` and `raw/` together reach back only about 12 h (on cs00 it was 3 days): **after
  about noon UTC a day can no longer be rebuilt from its start.** `DONE_MAX_GB` = 1500 would give
  16 h and 2000 would give 21 h; the floor of 1200 GB free comes first in any case.

A file waits at most 80 min in `raw/` in normal running (96 min at the end of a backlog, 108 at the
slowest fold seen): a pass of 200 files (337 s and 4.6 s a file, 21 min), the 30-min pause, a pass.
The loop keeps up as long as a file takes less than 7 s. `fleet_health.py` (checks `cube fold`,
`guard`, `disk`, `archiver`, `phase`) calls 2 h a fault, also while cs00 hangs. It reports nothing while
`raw/` is empty or missing.

**Regenerating the archiver's config** (in a gnss-broker checkout; `config/generated` is the
production directory):

```bash
KOTEKAN_SRC=/home/kvand/gnss/kotekan /home/kvand/gnss/venv/bin/python config/gen_chord_gnss_config.py \
    --base config/base/live_config_20260831.json --node cx19 --cube-archive-instance \
    --rest-port 12148 --cube-archive-cores 16,17,18,19,24,25,48,49,50,51,56,57 \
    --cube-archive-dir /var/tmp/kvand-cube/raw --cube-archive-file-name gnss_cube_v2 \
    --out config/generated/chord_gnss_cubearch_vm.yaml
```

A raw directory that starts empty needs a stem no directory has used before (used: `gnss_cube`,
`gnss_cube_v1`, `gnss_cube_v2`): numbering starts at 0000000 there, and the manifest would take
the new files for old ones.

## 4. The epoch gate (why a raw file can be REFUSED)

rawFileWrite closes a file within seconds of its last frame — measured `mtime − utc(last
window)` = +1.2 … +2.6 s on 09-05. So `|utc(last window) − mtime| > 60 s` means the epoch does
not describe this file: a stale frame `utc0`, or the F-engine restarted since (new frame0). The
compactor refuses the file rather than dating it wrong. A copy of a raw file must keep its mtime. It also refuses a raw file whose frames
carry more than one `utc0` (an F-engine re-base inside the file: the gate sees only the last
window, and no one epoch dates every frame). An L0 day file accepts a second `utc0`: each
window is dated from its own raw file's epoch, and the `utc0_set` attr lists every epoch seen.

time0 for the 2026-09-05 archive: **1788541059.000002870** s (frame0_nano 1169225859000002870
+ GPS-week rollover; identical on all six nodes, exposed at `/telescope/time0_ns`).

## 5. Holes are three different faults

`ls` never adds them together:

- **sender dropped N** — the frame's cumulative `dropped` rose across the gap: the assembler's
  output buffer was full, the tracker outran the archive. The node's fault; sized exactly.
- **host-wide (node down/restart)** — every OTHER sender file on that host that covers the gap
  has a gap overlapping it by ≥80% of the longer one: a node_up (≈75 windows), a fleet cycle, a
  wedge. Not a recording-chain loss. (The first rule, "same gap ±2 windows", called every one
  of 2354 real host-wide holes DOWNSTREAM on 09-06: GPU 1's instances come up ~5 windows after
  GPU 0's, and a day file that ends before the gap has no vote — only files COVERING [a, b] do.)
- **DOWNSTREAM (transport/archiver)** — one sender, counter flat: `bufferSend drop_frames`, the
  network, or the archiver. The recording chain's fault and the only one worth chasing; `ls`
  prints these even without `--gaps`.

## 6. L0 / rung contents

L0 (`format = gnss_cube_l0`), extensible datasets, one row per LIVE (window, slot):

```
win/   idx i8, utc f8, wstart0 i8, wstart1 i8, dropped i8 (cumulative), n_live i4,
       freq_id_lo/hi i4[n_bin]           -- one row per window received (completeness)
rows/  idx i8, slot i2, prn i2, n_rec i4, n_reanchor i4, phi0 f8,
       w f4[n_bin], energy f4[n_bin], coh c8[n_bin,n_elem], incoh f4[n_bin,n_elem]
attrs  chain, sender, gpu, n_bin, n_elem, bin_width, win_samples, sample_rate, utc0,
       utc0_source (frame|flag), pointing, day, cube_versions, source_files, units
```

Rung (`format = gnss_cube_rung`, `rung_n`, `ref_elem`): per (block, slot, prn) row —
`idx0/idx1`, `utc0/utc1`, `utc_mean`, `n_win`, `n_rec`, `n_reanchor`, `w`, `energy`, `incoh` (sums),
`cohpow = Σ_windows |coh|²`, and `cohref = Σ_windows coh[e]·conj(coh[ref_elem])`. The last
exists because a coherent sum ACROSS windows is meaningless — `phi0` is a per-window reference
— while the cross-element product is blind to that common phase and is exactly the per-element
relative response (amplitude AND phase) the phased-array calibration wants. `blk/n_win_present`
says how many windows each block actually had; `utc_mean` is the mean time of the windows a row
holds, which is the instant to steer an unsteered sum at (`(utc0 + utc1) / 2` is wrong by a few
tenths of a second when windows are missing).

The reference input. `ref_elem` must carry the signal in every window it multiplies, so it is
chosen by coherence, not power (`rung_reference`): `K[r]` = the share of amplitude a block's 12
windows keep when their unit phasors are added against input `r`, over a sample of blocks. An
input with the signal keeps a large share (0.63-0.67 for GPS L5); one without it falls to the
noise floor (`ref_k_floor`, about 0.26 for 12 windows). `ref_k_level` is what the inputs with
the signal keep above the floor (the median of the best quarter of the inputs), and `q` is an
input's `K` above the floor against that level. A dish can lose or gain the signal inside a day,
so the sample is also judged in up to 8 stretches of the file, each against the median of the
inputs still held good and with allowance for the stretch's noise; `q` is the lowest ratio met.
`ref_elem` is the first input held good throughout (`q >= 0.75`): it holds the signal through
the file, and stays the same input from file to file while that input is healthy. Attrs:
`ref_rule`, `ref_k` (the chosen input's), `ref_k_all` and `ref_q_all` (every input's),
`ref_k_floor`, `ref_k_level`, `ref_low` (the inputs not held good: without the signal, or with
little of it, in some stretch), `ref_weak`, `ref_k_blocks`, `ref_k_n_win`. `ref_weak` = 1 when
`ref_k_level` is under 0.10: the signal in one window of one input is then too faint for any
reference to make a good `cohref`. Such a file is still written (its power columns do not use
the reference); its `ref_elem` is the first input near the level over the whole sample and its
`ref_low` is empty, because the stretches are too noisy to judge.

A rung file WITHOUT `ref_rule` was cut by the old rule (largest summed incoh), which from
2026-12-17 chose inputs without the signal. `gnss_cube_compact.py refcheck DAY [--prev DAY]
[--low 1,4,...] [--json FILE]` reads one day's rung attrs and exits 1 with an ATTENTION line
when an old-rule file's `ref_elem` is one of the day's low inputs (re-cut it) or when the low
inputs changed since `--prev` (a dish lost or regained the signal), and also when there is
nothing to say OK on: no rung file for the day, no file that can judge the inputs and no `--low`,
or most new-rule files weak. A file cut by the new rule is never told to re-cut, and one weak
file is counted, not raised. On 2026-12-17, of 27 chains one was weak (qzss_l2c, level 0.03),
the comb and GuoWang sat at 0.05-0.06, and the other 24 between 0.19 and 0.43.

Phase stage (`format = gnss_cube_phase`, `gnss_cube_phase.py`, written by `compact` itself when
`--phase-model` is given, off otherwise): per (F-engine epoch, block, prn) row and flush —
`blk` (= window idx // 12, the rung-12 block), `prn`, `fe_utc0`, `utc0_ms`, `nwin`, `nodir`,
`orbit_src`, `provisional`, `ref_id`, `wmask`, `csum[bin, element]`, `aband[bin, pol]`, `wsum[bin]`,
`asum[bin, 12]`, `phi0[12]`, `esum[bin]`, `nx[12]`, `nre[12]`. Each 1-s window is steered to
its satellite (direction at the window centre), every element is put on the phase of the steered
X-pol array sum of its own bin, and the windows of a block are added. Against `cohref` (windows
added unsteered against one input) the gain in noise is small when the rung's blocks are whole
and its reference input is live: per-element scatter between blocks of one pass 1.5-1.7 mm for
`cohref`, 1.4 mm here (GPS L5, 2026-12). What the stage adds is that it depends on neither: a
block that lacks windows is still steered exactly, and no single input is the reference (the
2.8 mm first measured for `cohref` on 12-17/18 was a reference input without the signal, not
the unsteered sum). The array
sum is formed with one fixed phasor per element (an element model's). The phasors and positions
used are stored under `ref/<ref_id>/` and every row names its `ref_id`: a row's phases are
against that array sum, so the model file should change only when the instrument's phases did
(an F-engine restart), and rows of two references do not add. A block split by a flush or by
midnight is two rows with the same key: the sums add. `wmask` bit k says window
`idx = 12 blk + k` is in the sums; that window starts at
`fe_utc0 + (12 blk + k) * win_samples / sample_rate` exactly, which is the join to 1-s products
(a block often lacks windows: the archiver drops frames under load). A window that does not start
on the window grid (the first after a start) is left out. Chains without an orbit here (GuoWang, the combs) are not
written. A failure in the stage is counted and reported and never stops the fold; the stage has
no manifest, so `--redo` needs the day's phase12 files deleted with its L0. `provisional` = 1
marks rows steered before the day's final broadcast file was archived (a fold hours behind real
time). In the staging loop the stage is switched on by the environment: `PHASE_MODEL`,
`PHASE_POSITIONS`, `PHASE_EL_MIN` (`cube_staging_loop.sh`); directions come from
`gnss_geom_archive.py` (env `GEOM_PIN`: its cache of finished days). Cost, measured on a
replay of real L0: about 0.26 ms of the fold's main thread per (sender, window) frame.

`csum` is blind to the phase that all inputs share; `asum` keeps it (tool_version 2, 2026-12-23).
`asum[bin, k]` is the steered X-pol array sum of window `idx = 12 blk + k`, one value per window
and not a sum over the block, because a window's coherent sums are in the frame of the sender's
carrier NCO, whose phase restarts at a fresh acquisition and steps at a re-pin. `phi0[k]` is that
NCO phase at the window's first record, as the frame ships it; `asum[:, k] * exp(+i phi0[k])` is
the array sum in the replica's own reference at that record (kotekan `gnssRecord.hpp`,
`REC_PHI0`), which is common to all senders. Setting it against another receiver's carrier also
needs the tracker's commanded carrier, from the tracking rows. The phase centre of the sum is the
origin of `ref/<ref_id>/positions_enu_m`. `esum[bin]` is the replica energy summed over the
row's windows: a bin's values are in units of 1/energy of its replica, so bins are combined
with it. `nx[k]` counts the X-pol inputs whose coherent sum is not zero in window k (on the live
array it reads 64 everywhere, because a dark input ships noise and not zeros: it is the mark
that a window has its array sum, not a count of working dishes), and
`nre[k]` the fresh acquisitions inside it (the frame's `n_reanchor`): `phi0` is the phase at the
window's FIRST record, so where `nre` is not zero the window's `asum` mixes two references and
should be left out. A re-pin is carried through by the node and is not counted. Columns of
windows whose `wmask` bit is clear are zero, so these columns add like the others. A window
has its array sum where `nx` is not zero: a file begun by tool_version 1 gets the columns when
rows are next appended, zero for the rows it held, and its attribute `asum_from_row` is their
count (0 in a file begun by version 2). The five columns add about 10 % to a row.

On real frames (two raw files of 2026-12-23 15:1x UT, 339 senders, 45,415 windows): the row sum
of `|asum|` equals `wsum` to 2e-7. In the NCO frame the sum's phase runs smoothly from window to
window, about 19 deg a window on a strong BeiDou satellite, while `phi0` jumps by any amount
between windows (the node re-pins its replica all the time and carries the phase through). So a
sum over the block would have lost the signal, and a re-pin does not break `asum`. Times
`exp(+i phi0)` the values of different senders agree to about 10 deg in the same bin, as they
should in a reference common to all senders, but they jump from window to window with the
replica's pin, which is why the commanded carrier is needed to go further.

`aband` is each bin's array sum against the sum over the sender's bins taken WITHOUT weights.
The bins are in units of 1/energy of their replica, so that reference leans on the bins at the
edge of a signal, where the energy is small and the values are large and noisy. With `asum` and
`esum` a reader can form the weighted reference instead.

## 7. Changing the cube frame (archiver FIRST, then nodes)

`bufferRecv` has one `frame_size`, so senders of two cube versions cannot share one archiver: a
mismatched sender is CLOSED with a frame_size message and delivers nothing. Put the archiver on
the new size first, then cycle the nodes. The archiver's `GnssCubeWrite` numbers on from the
highest number of its stem in its directory, so that file must stay there: from an emptied
directory it starts at 0000000 again, under names the manifest already holds. Offline gate for a
cube-format change: `scripts/gnss/cube_e2e.py --binary <nodpdk binary>` on cf06.

## 8. The map builder (P5): `gnss_beam_cube.py build --source l0`

The healpix builder reads the archive directly — L0 or, ~10× faster and identical in result,
`rung12/` (each 12-window block is one sample). `--archive` is a pointing directory
(`.../rung12/p0_dec40p73`); it refuses to mix two. Per (sender file, 5-min, bin, element) it
takes the **median over all slots** as the pedestal F (11 of 12 slots are noise at any moment,
and the cube frame carries no probe flag), then accumulates `(P − F)/F` — **pedestal units** —
into the (subband, pixel, element) cells. Samples below F are dropped by default (the elem
builder's convention; leaves a ~0.4σ floor), `--unbiased` keeps them signed.

⚠️⚠️ **THE BINS ARE NOT IN A COMMON UNIT.** `incoh` is Σ|G/E_c|², so each bin's scale is
∝ 1/E_c² of its own channel: for a BPSK(10) signal the centre channels sit ~20 dB below the
edge channels *in these units*, at equal sky power. A raw sum over bins is just the edge bins
— it put a 21 dB "peak" at the horizon and made five instances look "per-instance bright"
(they were the 6-bin vs 7-bin channel subsets, not a bug). Normalise per bin FIRST (P/F), sum
after. The same applies to anything downstream that reads `incoh`/`coh` across bins.

Result on 09-05 and 09-06, every chain: peak 4–8° off axis at +15–21 dB over the >15° median;
the far field is real spillover (PRN 28 at 52° off axis is +7 dB in a single centre bin), not
floor. Timing on cf06: ~15 s/chain from rung12, 80 s for a full 13 h day of 8 chains.

Coherence check: `|coh|²/(w·incoh)` has a noise MEDIAN of ln2/w (0.0072 at w = 96) and reaches 1
for a fully coherent window. Each record is rotated by the carrier NCO phase before the window sum
(`rot` in GnssGpuRecordAssemble), so GNSS windows are coherent: GPS L5 near boresight reaches
`|coh|²/incoh` ≈ 88 of 96 records (2026-11-03). **GuoWang (`gw_1202`) windows still WIND**: the
LEO residual carrier against the NCO is 1–13 Hz (broker KCOH, 2026-11-05), 1–13 turns a window, so
a strong signal reads BELOW the noise median. Its `coh` is not usable for phase work; maps use
`incoh`, which winding does not touch.

**The subband axis is the ABSOLUTE F-engine channel — the full band, never an instance's bin
index.** Each cube bin is one channel (0.1953125 MHz; `freq_id_lo == freq_id_hi`). An instance
holds the 6–7 channels its node was dealt, interleaved with the other nodes' (cx19/gnss0: 5972,
5988, …; cx27/gnss1: 5976, 5992, …), and the 12 instances of a chain together record **79 distinct
channels** of the 20 MHz L5/E5/B2 band (5972..6076; 39 for E6, 5 for L2C) — the fleet records
the band, per channel. The first builder keyed cells on the instance-local bin index and so summed
12 different frequencies into 7 fake "subbands", an instance grouping with no physical meaning
(the rule: NOTHING IS PER-INSTANCE). The builder now takes the union of freq_ids over every sender
file of the chain and each file's bins land on their own channel; `export` keeps every channel by
default (`--subbands 0`) and writes ONE .bin per chain (~30 MB at nside 32) that the viewer fetches
only when the chain is selected. Rungs built before 09-06 have no `freq_id` attrs; the builder
reads them from the L0 twin.

Per-channel maps are real: the centre channels (~6023 for L5) peak at 6° at +20 dB; the channels at
the band edges (5972, 6076 = ±10 MHz = the BPSK(10) spectral null) carry almost no signal and their
"peak" is wherever the RFI is (the horizon). Scan the channel axis before summing it.

**Cross-chain offsets** are measured at export, never baked in: per chain, the median pixel level
in the main-lobe annulus (2–12° off boresight, `--offset-annulus`) relative to `--offset-ref`
(gps_l5) ships in the manifest as `offset_db`; the viewer applies it to the linear accumulator
before summing chains and shows it as an editable dB box per chain (defaults / zero buttons).
09-05/06 values are within ±5 dB of gps_l5 (pedestal units already remove the noise-floor scale;
what remains is sky signal per band — b2b −4..−5, l2c +2..+4). The viewer also has per-element
toggles (all / live only / none / invert, remembered per browser). The toggles mask the SUM
only; the element scan has two linked sliders — one over every antenna (so the masked ones can
still be looked at; the enabled-only slider greys while parked on one) and one over the enabled
population — moving either moves the other.

**Several chains at once.** The channel slider walks the UNION of absolute freq_ids over the
selected chains; a chain contributes at a channel only where it covers it (l5/e5a/b2a share
5972..6076 and are averaged there, n-weighted per pixel; e5b/b3i/e6/l2c extend the axis). The
label names the chains covering the current channel. The old slider indexed each chain's local
list position, so one position mixed 5978 (l5) with 6134 (e5b) and clamped E6/L2C to their last
channel.

Viewer: `gnss_beam_cube.py export <masters> --nside 32` → `fixtures/beamcube/web/`, served by
`scripts/gnss/site/beamview_up.sh` on cf06 (http://cf06:8877/, port 877 is privileged). Every day in
one `index.json` must share `units` and `pointing`; the page refuses to sum a day that differs
and names it. The 08-25..09-02 elem-archive export (raw power units) lives in `web_elem/`.
