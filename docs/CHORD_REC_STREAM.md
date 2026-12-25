# The 10-ms record stream: the receiving side on cx40

Every GPU half of every node can send the prompt correlation of each 10.486-ms record, satellite,
channel and dish input to cx40. There one kotekan process turns the records to the satellite, takes
out the carrier and writes 1-s sums. For GuoWang (gw_1202) and CentiSpace (cs_1176) these sums hold
the phase of every dish; the 1-s cube cannot, because these satellites move too far in a second.
The nodes stop at nothing here: they drop what cx40 does not take.

| what | where |
|---|---|
| receiver and sums | `gnss-rec-sum.service`: kotekan with `config/gnss_rec_sum.yaml`, data on port 11080, REST on 127.0.0.1:12149 |
| satellite directions | `gnss-rec-dirs.service`: `gnss_rec_dirs.py`, a new `/var/tmp/gnss-rec/dirs.bin` every 10 s; one table in 5 min is kept in `/var/tmp/gnss-rec/dirs/` (0.1 GB a day without GuoWang; perhaps 0.4 GB with it, not measured) |
| element model | `/var/tmp/gnss-rec/model.json`: the same unit copies `fixtures/cube_phase_ref/current.json` there when it changes |
| the sums | `/var/tmp/gnss-rec/sums/<day>/rec_*.grd`, one file an hour, 0.15 to 0.26 TB a day (estimate) |
| reader | `python/scripts/gnss/gnss_rec_read.py`; its docstring says what the numbers mean |
| second opinion | `python/scripts/gnss/gnss_rec_sky.py`: a made-up sky and a slow numpy version of the sums |
| logs | `/var/tmp/gnss-logs/rec_sum.log`, `rec_dirs.log` |

## Start

1. The binary: on cf05 `~/gnss/builds/rec-stream/nodebuild/build.sh ~/gnss/builds/rec-sum-<commit> kotekan`,
   then, with the unit stopped, `ln -sfn rec-sum-<commit> ~/gnss/builds/rec-sum`. Never build into the
   directory in use: a running process reads its binary from there. It needs no DPDK. Its
   `STREAM_VERSION` (`gnssRecStream.hpp`) must be the nodes'. Run `ldd` on it on cx40 first.
2. The units: `sh scripts/gnss/site/systemd/install_user_units.sh`. This installs all GNSS units and starts none.
3. On cx40: `systemctl --user enable --now gnss-rec-dirs.service gnss-rec-sum.service`.
4. Then the nodes, one first: POST `{"enabled": true, "leave_out": []}` to
   `http://<node>:12048/updatable_config/gnss_rec_stream`. **A node starts with the stream off, so do this
   again after every restart of a node's kotekan** (`rec senders` below says so). The nodes have the stage
   since the cycle of 2026-12-22.

Start the receiver before the nodes. The interrupts of 8 Gbit/s fall on cpus 8-15, where the site receiver
runs: look at their load (`mpstat -P 8-15 5`) and at the drops of the site receiver and the site broker before
and after each node. All steps, with what to compare: `builds/rec-stream/NODE_DEPLOY.md`.

## Look

- `curl -s http://127.0.0.1:12149/gnss_rec_sum/state` on cx40: the halves, the age of their last frame,
  what is missing (element model, directions), the open file, the free disk, all counters.
- `gnss_rec_read.py --show FILE`, also on the open `.grd.part`: records received per half and why others
  are missing, and rows by kind. `gnss_rec_dirs.py --show /var/tmp/gnss-rec/dirs.bin`: the table's sources.
- `fleet_health.py` watches both units while they are enabled, or while a node sends: `rec senders` (a half that
  has sent and stopped, or packs less than 9 of 10 frames), `rec table` (older than 60 s), `rec receiver` (no
  answer, wrong times, no element model, or only power), and for every half that sends `rec frames` (none for
  60 s) and `rec file` (the newest file rests for 5 min, or the stage cannot write). Nodes switched off on
  purpose go into its `--rec-off`.

## Stop, restart, change

- A stop writes the open rows and closes the file. A restart costs the records of its few seconds, and
  leaves its window in two pieces; `gnss_rec_read.add()` puts them together. A crash also loses the open
  rows (1 s) and leaves a `.grd.part`, which the next start renames; the reader takes it as it is. A second
  receiver on the same directory refuses to start.
- For good: switch the nodes off first (`"enabled": false`), then `systemctl --user disable --now` both units.
- Configuration: `config/gnss_rec_sum.yaml` is made by `gen_chord_gnss_config.py --rec-sum-instance` (the
  command is in the file). Do so after a change of the dish positions or of `config/gnss_bad_inputs.json`.
- The eight high chains are listed with `on: false`: the same code makes 12-s sums of them. Turn one on in
  `REC_SUM_CHAINS` of the generator. That adds to the disk rate, and phase12 makes these maps today.
- The element model is read again when it changes. After an F-engine start it is old until dtv replaces it: the
  array sum gets weaker, and the X inputs' D has a phase error, up to 0.01 cycles for a model wrong by 1 rad rms
  and 0.05 at 1.5 rad. `gnss_rec_read.one_reference()` takes it out; the Y inputs have none.

## Where the files go

The 10-ms records are never on a disk: the process on cx40 turns and sums them in memory, and its files are the
products. `scripts/gnss/site/rec_archive.py` is the last step, from cron on cx40:

    */10 * * * * flock -n /var/tmp/gnss-rec/cron.lock nice -n 15 taskset -c 26,27,58,59 /usr/bin/python3 /home/kvand/gnss/gnss-broker/scripts/gnss/site/rec_archive.py >> /var/tmp/gnss-logs/rec_archive.log 2>&1

It copies each finished file, and the direction tables that the rows name, to `/mnt/cs00/data/kvand/gnss_rec` at
25 MB/s, reads the copy back and compares the SHA-256. Only then may the file on cx40 go: after 48 h, or sooner,
oldest first, while the disk has less than 1700 GB free. A file that is not proven on cs00 is never deleted, so
with cs00 away the files stay until the stage's own limit. For older data give `gnss_rec_read.find()` the base
`/mnt/cs00/data/kvand/gnss_rec/sums`. `fleet_health` has a line `rec archive`.

## Reduction

`scripts/gnss/site/rec_reduce.py` reduces every hour of rows to pieces while its files are still on cx40, adds
each day's pieces to one day file and takes that to cs00. It runs from cron on cx40, on the cpus kept for
offline work (`reduce_run.sh`: 26, 27, 58, 59, low priority):

    */10 * * * * /home/kvand/gnss/gnss-broker/scripts/gnss/site/reduce_run.sh rec-reduce /home/kvand/gnss/venv/bin/python -B /home/kvand/gnss/gnss-broker/scripts/gnss/site/rec_reduce.py >> /var/tmp/gnss-logs/reduce_cron.log 2>&1

- **Hours.** An hour is ready 7 min after its end. The newest hour goes first, each product's program once per
  hour; the pieces are `/var/tmp/gnss-reduce/<day>/<product>[_<signal>]_<day>T<hh>.<ext>`. A program that fails
  is tried three times; its last words are in `<piece>.failed`, and deleting that file tries again.
- **Days.** When a day is over and none of its hours waits, the product's program adds the pieces to
  `/var/tmp/gnss-reduce/days/`. The day file is copied once to
  `/mnt/cs00/data/kvand/gnss_beam/v1/<pointing>/<product>/<signal>_<day>.<ext>` at 25 MB/s and read back, while
  `rec_archive.py` waits (they share its lock). Two hours after the copy is proven, the day's pieces and the
  local day file are deleted.
- No program is started while the disk has less than 1600 GB free, so the pieces can never stop the receiver
  (1500 GB); `rec_archive.py` frees space first (1700 GB).
- A second start while one runs is refused, which the cron log shows as "already loaded". `fleet_health` has a
  line `rec reduce`: no recent run, an hour waiting more than 6 h, a piece given up, or the disk floor.

Products (`PRODUCTS` in `rec_reduce.py`), all in `python/scripts/gnss/`:

| product | program | what |
|---|---|---|
| `yield` | `gnss_rec_yield.py` | per half the windows and records that came and every silent stretch; per chain the rows by kind and by the source of their direction; the voltage samples each node lost |
| `cplx` (gw_1202, cs_1176) | `gnss_rec_cplx.py` | per satellite, nside-256 pixel, channel and input: the sums of D and Q and of the replica energy (the complex beam maps' input). Its header says how to read them |
| `power` (gw_1202, cs_1176) | `gnss_rec_power.py` | the noise per 5 min, channel and input from the dark probes; per satellite, pixel, channel and input the signal over that noise, rows whose symbols were not removed kept apart; the 1-s series of the signal summed over channels |

A product is a program that takes `[--signal S] --hour 2026-12-23T16 --out FILE REC_FILE...` and
`--add --out DAYFILE PIECE...`. Channels of D and Q must be combined with the replica energy as weight.

**Before a change that the `abs` product reads through** (`guowang1202_nav.py`, the standalone's `gw_pass_fit.py`
or its row format, any `gnss_abs_*.py`) **and before a deploy that touches it**, run on cx40

    scripts/gnss/site/abs_e2e_check.sh

It runs `gnss_abs_day.py` of the checkout it is in (or of `$ABS_E2E_REPO`) on two real hours kept in
`/var/tmp/gnss-abs-e2e` (2026-12-24 04-06 UT; made by `abs_e2e_fixture.py`), both model scripts included, on cpus
27 and 59 in about two minutes, and compares the sample counts, the levelled share and the position with
`config/abs/e2e_ref_20261224.json`. The unit tests (`test_gnss_abs_day.py`) do not run the model scripts: on
2026-12-24 a change of the nav module passed them and broke the product.

**The `abs` product of the chains the trackers follow** (`gnss_absrows_day.py --day D --signal CHAIN --out F.h5`;
`gw_1202` has `gnss_abs_day.py`, from the stream) is made from the two receivers' tracking rows, not from this
stream: CHORD's steered sum against the standalone antenna for one chain and one whole UTC day, by the steps of
the settled nightly (extract, element pol-0 share, the standalone's clock and its phase breaks once a day for all
chains, the transit-freeze windows, the solve, the record with its sums per HEALPix pixel). It reads the rows
from the local mirror on cx40 (`obs_mirror.py`, the RAM disk `/mnt/gnss-ram/obs`) when a file there has the size of its
source, at full speed, and from the NFS home at 10 MB/s otherwise. Nine chains: GPS L5 and L2C, Galileo E5a, E5b and E6, BeiDou B2a, B2b and B3I, GLONASS L3OC (QZSS has too few
satellites up for a clock per epoch; the standalone's GLONASS L2 phase does not hold). A day file is 0.3-1 MB. The record is the
array beam's phase along each track up to one constant per arc: a map needs arcs levelled over days. Check before
a change: `scripts/gnss/site/absrows_e2e_check.sh` (GPS L5 on two real hours, under a minute).

**The `absmap` product** (`gnss_absmap_day.py --day D --out F.h5`) is one sky map per band (1176, 1207, 1270, 1227 MHz)
from the nine chain files of the day and the six days before it: one clock for all chains, a constant per arc, the map as
phasors. Its mean and tilt are not determined and are taken out. Each run also solves a known sky on the same samples and
writes what it finds as `level_err_mm`, `level_wild` and `levels_trusted` per band: read them before using a level between
two tracks. The carrier is the trackers' sum of both polarisations; it is not the X sum of `gw_1202`, and the two maps
differ by more than the solve's error (12-23 + 12-24), so do not join them. About 6.5 min for two days on two cpus.
**The `plots` product** (`gnss_day_plots.py --day D --pieces DIR --out F.tar`; the last of the list, kind "day") is the
day's plot page, made from the other products' day files by the figure scripts in `python/scripts/gnss/dayplots/`:
the night's satellite projection; CHORD's clock against each constellation's time (from the trackers' rows, `--obs`, by
default the copy in cx40's RAM, which holds today and yesterday; below 1 s from the phase day file); one signal-over-noise
map per band, X and Y, all dishes and rows G-H against A-F; the array's absolute phase against the standalone receiver
(GuoWang in X and Y; the MEO satellites of a band together, for the day and for up to seven days); the inputs against
the array; and for each of the maps a health figure: the rms of single satellites, or single inputs, by distance from the
pointing. The steps reduce first (`band_cache`, `band_solve`, `cplx_solve`, `clock_rows`), then draw. The page is
`/var/tmp/gnss-plots/<day>/index.html` on cx40, served on 127.0.0.1:18090 (`gnss-plots-http.service`); the copy on cs00 is
`plots/all_<day>.tar`. It waits (exit 75) until every day file is there or given up and the night's projection is
over (its `status.json`: done, refused, stopped or failed; or its process is gone; or it has not started 6 h after
the day's end), at most 12 h after the day's end; then it is made with what there is, and what is missing is named
at the end of the page. While it waits the runner keeps the day's pieces and day files on the disk (about 170 GB). To make a
page again: delete `plots_<day>.tar`'s entry in `days.json` and its copy on cs00 only if the day's files are still
here; else run the program by hand with `--pieces` as above (it reads the day files on cs00 at `--mbps`, under the archive lock). Checks:
`python3 -m unittest test_gnss_day_plots`.

## Known limits

- **The stored phase** is the satellite's MINUS the array sum's own, arg(b); and it differs over the channels by
  the replica's code error. For the carrier's phase fit a line over the channels. See `Series.phase()`.
- **Lost voltage packets are invisible.** They look like weaker signal in power, D and Q. Compare with the
  node's `kotekan_processpacketmask_lost_samples_total` (in every hour's yield piece).
- **GuoWang's half cycle is open**: whether the symbols of a stretch were taken out with the right sign is
  not known here (`sign_state` is always 0). The kept signs (`scripts/gnss/site/nav_signs.py`) tell.
- **Records whose symbols the node did not remove** give only power for gw_1202, in rows of their own. This is
  common: about half of the records on 2026-12-22.
- **An F-engine start under a running node** leaves the node with a wrong time. Its rows are marked and hold
  only power until its kotekan is restarted.
- **The second code of a CentiSpace satellite** may carry data in bursts, which weakens its D. Use the first.
- **Noise common to several dishes** (neighbours, bright sky, interference) does not cancel in D and Q.
- The stage stops writing at 1500 GB free, above the 1200 GB that the cube's spool keeps on the same disk, and
  goes on when there is room.
- Not here: C/N0 products, noise statistics, raw recordings, a tool that corrects a direction afterwards
  (every row has what it needs: direction, its rate, table, positions and model).
