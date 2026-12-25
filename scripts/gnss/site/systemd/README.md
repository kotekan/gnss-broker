# systemd units for the GNSS infrastructure on `cx40.site.chord-observatory.ca`

The stack ran on the `gnss` VM until 12-15; it runs on cx40's NUMA node 1 (CPUs 16-19, 24-25,
48-51, 56-57 for the processes, the isolated 20-23 and 52-55 for the kotekan stages pinned one
to a cpu, GPU 1), beside the site standalone on node 0.

CPUs 26, 27, 58 and 59 (two physical cores) are for offline data reduction: start such a job
with `../reduce_run.sh NAME COMMAND...`, and pin no unit of the stack there.

**Installed on cx40 as systemd user units** by `install_user_units.sh`, which copies the files
here into `~/.config/systemd/user` and reloads. The copies differ only in the checkout they
name: the installer's own in place of `/home/kvand/gnss/kotekan`. Edit them here, never the
installed copies.

**They carry `ConditionHost=` (cx40 only), and must.** The user copies live in the NFS-shared
home, so cf06, all eight cx nodes, recv1 and choco see them too. Without the condition, any login
on any of those hosts starts the whole stack there, crash-looping until the session closes; on
cf06, a backgrounded cube archiver holds its session open, so the strays loop for as long as the
archiver runs. Keep the condition on every unit, not only the target: a target's failed
condition does not cancel the start jobs its `Wants=` queued. To run the stack on another host,
change the condition there deliberately.

The settings are kept here so they are reviewable: each non-obvious one answers a fault rather
than a preference, and the comments say which.

Install or update (no root; reloads, restarts nothing):

```sh
sh install_user_units.sh
systemctl --user restart gnss-<unit>.service   # to pick up a changed unit
```

The service logs go to `/var/tmp/gnss-logs/` and are rotated by `../logrotate.conf` from cx40's
crontab.

`gnss-obs@.service` is templated on the chain name; `gnss-stack.target` pulls in one instance
per chain. The chains are the rows of the chains table (`config/gnss_fleet_chord.yaml`
`chains:`), the armed authority; this is a mirror, and `python3 config/gnss_chain_table.py
obs-units` lists what it lacks or has extra (`--strict` exits 1 on either).

## The cf06 cube leg: `gnss-cube.target`

`gnss-cubearch.service` (the beam-cube archiver, `cubearch_up.sh --check` as its pre-flight) and
`gnss-cubecompact.service` (the compactor loop, which finishes its in-flight pass on a stop)
carry `ConditionHost=cf06` and hang off `gnss-cube.target`, not the stack target. The install
script copies them with the rest. The condition keeps the target to cf06, where it has been
disabled since 2026-11-03 for the VM leg below.
Enabling it stops nothing started by hand, so stop the by-hand archiver and compactor first:
two compactors on one L0 tree corrupt it.

```sh
systemctl --user daemon-reload && systemctl --user enable --now gnss-cube.target
```

Their logs stay where the launchers put them, `/tmp/gnss_cubearch.log` and
`/tmp/gnss_cubecompact.log` on cf06.

## The cx40 cube leg: `gnss-cubevm.target`

`gnss-cubevm-arch.service`, the archiver on cx40 (the gnss VM before 12-15; the name stayed), hangs
off `gnss-cubevm.target`, which is enabled. It writes to cx40's own disk, `/var/tmp/kvand-cube/raw`
(`../cube_spool.py`: the limits, and the guard cron runs). `gnss-cubevm-compact.service` hangs off
nothing: the staging loop that runs, the one writer of the L0 tree, is `kvand-cube-staging.service`
on cx40, installed by hand from a pinned copy (docs/CHORD_CUBE_ARCHIVE.md, section 3).

## The daily plot pages on cx40: `gnss-plots-http.service`

Serves `/var/tmp/gnss-plots` on 127.0.0.1:18090, for a tunnel (`ssh -L 18090:127.0.0.1:18090 cx40`). The pages come from
`gnss_day_plots.py`, the runner's product `plots`; the server only reads. It is on `default.target`, not in the stack:

    systemctl --user enable --now gnss-plots-http.service

A transient unit of the same name ran from 2026-12-25: stop that one first.

## The record stream on cx40: `gnss-rec-sum.service`, `gnss-rec-dirs.service`

The receiver of the nodes' 10-ms record stream, and the table of satellite directions it steers
with (docs/CHORD_REC_STREAM.md). They belong to no target and start only when enabled themselves,
which is also what makes `../fleet_health.py` watch them:

```sh
systemctl --user enable --now gnss-rec-dirs.service gnss-rec-sum.service
```

## Beside them, not of them

`claude-screen.service` in the same installed directory is the operator console (the Claude Code
sessions in the `claude` screen, resumed with Remote Control at boot). It is installed by hand
from `~/.config/claude-screen`, not by `install_user_units.sh`, and is not part of the stack.
