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
| the sums | `/var/tmp/gnss-rec/sums/<day>/rec_*.grd`, one file an hour, 0.2 to 0.3 TB a day (estimate) |
| reader | `python/scripts/gnss/gnss_rec_read.py`; its docstring says what the numbers mean |
| second opinion | `python/scripts/gnss/gnss_rec_sky.py`: a made-up sky and a slow numpy version of the sums |
| logs | `/var/tmp/gnss-logs/rec_sum.log`, `rec_dirs.log` |

## Start

1. The binary: `~/gnss/builds/rec-stream/nodebuild/build.sh /home/kvand/gnss/builds/rec-sum kotekan` on
   cf05. It needs no DPDK, and it must come from the same `gnssRecStream.hpp` version as the nodes'. Run
   `ldd` on it on cx40 before the first start.
2. The units: `sh scripts/gnss/site/systemd/install_user_units.sh`. This installs all GNSS units and starts none.
3. On cx40: `systemctl --user enable --now gnss-rec-dirs.service gnss-rec-sum.service`.
4. Then the nodes, one first: POST `{"enabled": true, "leave_out": []}` to
   `http://<node>:12048/updatable_config/gnss_rec_stream`. A node starts with the stream off. The nodes
   need `rec-stream-host` in `config/gnss_fleet_chord.yaml`, new configs and a node cycle before.

Start the receiver before the nodes: without it every half logs a line every 5 s.

## Look

- `curl -s http://127.0.0.1:12149/gnss_rec_sum/state` on cx40: the halves, the age of their last frame,
  what is missing (element model, directions), the open file, the free disk, all counters.
- `gnss_rec_read.py --show FILE`, also on the open `.grd.part`: records received per half and why others
  are missing, and rows by kind. `gnss_rec_dirs.py --show /var/tmp/gnss-rec/dirs.bin`: the table's sources.
- `fleet_health.py` watches both units while they are enabled, or while a node sends: `rec table` (older than 60 s), `rec
  receiver` (no answer), and for every half that sends `rec frames` (none for 60 s) and `rec file` (the
  newest file rests for 5 min, or the stage cannot write).

## Stop, restart, change

- A stop writes the open rows and closes the file. A restart costs the records of its few seconds, and
  leaves its window in two pieces; `gnss_rec_read.add()` puts them together. A crash also loses the open
  rows (1 s) and leaves a `.grd.part`, which the next start renames; the reader takes it as it is.
- For good: switch the nodes off first (`"enabled": false`), then `systemctl --user disable --now` both units.
- Configuration: `config/gnss_rec_sum.yaml` is made by `gen_chord_gnss_config.py --rec-sum-instance` (the
  command is in the file). Do so after a change of the dish positions or of `config/gnss_bad_inputs.json`.
- The eight high chains are listed with `on: false`: the same code makes 12-s sums of them. Turn one on in
  `REC_SUM_CHAINS` of the generator. That adds to the disk rate, and phase12 makes these maps today.
- The element model (`fixtures/cube_phase_ref/current.json`) is read again when it changes. After an
  F-engine start the old one stays good enough to find the array sum until dtv replaces it.

## Known limits

- **Lost voltage packets are invisible.** They look like weaker signal in power, D and Q. Compare with the
  node's `kotekan_dpdk_lost_samples_total`.
- **GuoWang's half cycle is open**: whether the symbols of a stretch were taken out with the right sign is
  not known here (`sign_state` is always 0). The kept signs (`scripts/gnss/site/nav_signs.py`) tell.
- **Records whose symbols the node did not remove** give only power for gw_1202, in rows of their own. This is
  common: about half of the records on 2026-12-22.
- **An F-engine start under a running node** leaves the node with a wrong time. Its rows are marked and hold
  only power until its kotekan is restarted.
- **The second code of a CentiSpace satellite** may carry data in bursts, which weakens its D. Use the first.
- **Noise common to several dishes** (neighbours, bright sky, interference) does not cancel in D and Q.
- **Nothing removes old files.** The stage stops writing at 1000 GB free and goes on when there is room.
- Not here: C/N0 products, noise statistics, raw recordings, a tool that corrects a direction afterwards
  (every row has what it needs: direction, its rate, table, positions and model).
