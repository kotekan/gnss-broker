#!/bin/bash
# Beam-cube staging: the archiver writes its raw files to STAGE and this loop folds them into L0
# and sets them aside. STAGE is <SPOOL>/raw on the archiver host's own disk (cube_spool.py, which
# also holds that disk's limits), or a directory on cs00 when no SPOOL is given. Each pass, with
# one process writing the manifest (l0/manifest.jsonl):
#   1. fold the oldest PASS_FILES closed files of STAGE into L0 on cs00 (READERS read ahead, a
#      manifest save every BATCH files; memory grows with both). A fold ends at a file it cannot
#      add (an L0 day file that does not open, a sender whose windows changed length); the next
#      one then starts at the newest, so that the newer files do not wait for a person;
#   2. set aside what the manifest records (cube_spool.py set-aside): folded files to
#      <SPOOL>/done, whose oldest are deleted to keep it in its budget, or without SPOOL to
#      <ROOT>/raw_done, from which cron deletes a few days after the rename (find -cmin: the mtime
#      stays the archiver's, and the epoch gate of a --redo reads it); refused ones to
#      <ROOT>/raw_refused. The newest file by mtime (still being written) and the
#      highest-numbered one stay: continue_numbering resumes past the highest number in STAGE,
#      and an emptied STAGE would restart at 0000000 under names the manifest already holds;
#   2b. with SPILL_SPOOL (the disk spool when SPOOL is on a tmpfs, cube_spool.py --limits ram)
#      and fewer than PASS_FILES left in STAGE: fold the oldest PASS_FILES files of
#      SPILL_SPOOL/raw, all of them (the tmpfs's overflow moves only whole files there, renamed
#      from .part), and set them aside into SPILL_SPOOL/done, holding that spool's lock (its own
#      guard's overflow moves files from there to cs00 under it); a pass over STAGE between
#      steps, until the spill is empty; not while a file there is under 10 min old (spill keeps
#      the archiver's mtime: a new one is an archiver writing there). SPOOL_LIMITS (e.g. "ram") is the --limits of SPOOL's
#      set-aside, whose trim must use the tmpfs's limits; the spill's uses the disk's;
#   3. with fewer than PASS_FILES left in STAGE, and the spill empty, fold up to BACKLOG files
#      (0 = none) of BACKLOG_DIR on cs00, newest first, and set them aside in raw_done and
#      raw_refused. Its last files go too while an archiver writes to STAGE and nobody has
#      written there for 10 min. When nobody writes to either, its newest may be a silent
#      archiver's open file;
#   4. once a UTC day from 00:20, and when the loop starts, cut the closed days' rungs in the
#      background (cube_rungs.sh, reads held to RUNG_MBPS; 0 = no rung step): a day of L0
#      takes hours to read at a modest cap, and the fold must not wait on it. A cut still
#      running at the next 00:20 delays the next one rather than overlapping it.
# The loop pauses for PAUSE_S only when neither directory has more to fold.
# The archiver's file stem must be one no other raw directory has used
# (gen_chord_gnss_config.py --cube-archive-file-name): the manifest keys by basename.
# Stop = `systemctl --user stop`: TERM is taken between steps, after the running fold. A fold of
# PASS_FILES takes about 21 min (337 s whatever the number of files, 4.6 s for each) and 32 at the
# worst rates seen, inside the unit's TimeoutStopSec, after which systemd would kill it halfway.
#   cube_staging_loop.sh PY TOOL STAGE ROOT [BACKLOG] [PAUSE_S] [READERS] [BATCH] [MAX_READ_MBPS]
#                        [RUNG_MBPS] [BACKLOG_DIR] [SPOOL]
# MAX_READ_MBPS holds each fold's raw reads from cs00 to that average; 0, the default, is unpaced.
# Reads from SPOOL are never paced: they are the host's own NVMe, and the fold's 50 MB/s is
# little to it.
# The phase stage (gnss_cube_phase.py: 12-window sums steered to each satellite, <ROOT>/phase12)
# is on when the environment names an element model: PHASE_MODEL, PHASE_POSITIONS (by-dish
# element positions), PHASE_EL_MIN (deg, 0); GEOM_PIN, read by gnss_geom_archive.py, is the
# cache of finished days' satellite tables. With a path it cannot read the stage is off for
# the pass and the fold runs as without it.
# The power stage (gnss_cube_power.py: each window's incoherent sums to this host's disk, for the
# hourly power maps) is on when POWER_SPOOL names its directory. POWER_SPOOL_SKIP names signals it leaves out
# (comma separated): those whose power maps come from the 10-ms stream.
set -u
PY=$1; TOOL=$2; STAGE=$3; ROOT=$4; BACKLOG=${5:-100}; PAUSE=${6:-30}; READERS=${7:-4}
BATCH=${8:-12}; MBPS=${9:-0}; RUNG_MBPS=${10:-0}; BACKLOG_DIR=${11:-$ROOT/raw}; SPOOL=${12:-}
PASS_FILES=${PASS_FILES:-200}
SPILL=${SPILL_SPOOL:-}
LIMITS=${SPOOL_LIMITS:-}
SELFDIR=$(cd "$(dirname "$0")" && pwd)   # cube_rungs.sh and cube_spool.py are this script's siblings
PHASE=()
if [ -n "${PHASE_MODEL:-}" ]; then
    PHASE=(--phase-model "$PHASE_MODEL" --phase-positions "${PHASE_POSITIONS:-}"
           --phase-el-min "${PHASE_EL_MIN:-0}")
fi
[ -z "${POWER_SPOOL:-}" ] || PHASE+=(--power-spool "$POWER_SPOOL")
[ -z "${POWER_SPOOL:-}" ] || [ -z "${POWER_SPOOL_SKIP:-}" ] || PHASE+=(--power-spool-skip "$POWER_SPOOL_SKIP")
STAGE_MBPS=$MBPS
[ -z "$SPOOL" ] || STAGE_MBPS=0
stopping=0
runger=
rung_day=
# Is this child still running? Asked of the shell's own job table: the host reuses process ids
# within the hour, so an ended child's id may by now be another program's.
running() { [ -n "$1" ] && jobs -rp | grep -qx "$1"; }
trap 'stopping=1; running "$runger" && kill -TERM "$runger"' TERM
mkdir -p "$ROOT/raw_done" "$ROOT/raw_refused"
if [ -n "$SPOOL" ]; then
    mkdir -p "$SPOOL/done"
    exec 9>"$SPOOL/lock"
fi
if [ -n "$SPILL" ]; then
    mkdir -p "$SPILL/raw" "$SPILL/done"
    if [ "$(realpath "$STAGE")" = "$(realpath "$SPILL/raw")" ]; then
        echo "REFUSED: STAGE $STAGE is SPILL_SPOOL's raw/: the archiver writes to the spill" >&2
        exit 2
    fi
    exec 8>"$SPILL/lock"
fi
log() { echo "== $(date -u +%FT%TZ) $*"; }
# A glob of the stage overflows the argument list once a backlog holds ~30k files, and ls then
# counts 0, so the count goes through find.
nraw() { find "$1" -maxdepth 1 -name '*.raw' | wc -l; }
written() { [ -n "$(find "$1" -maxdepth 1 -name '*.raw' -mmin -10 -print -quit)" ]; }

# The spool's lock, held from the start of a fold to the end of its set-aside: the guard's
# overflow moves files out of SPOOL/raw only while it has it. The fold inherits it, so it lasts
# as long as the fold even if this loop is killed. The sleep gives a waiting overflow its turn.
lock() {
    [ -n "$SPOOL" ] || return 0
    until flock -w 5 9; do [ "$stopping" = 0 ] || return 1; done
}
unlock() { [ -z "$SPOOL" ] || { flock -u 9; sleep 1; }; }
lock_spill() { until flock -w 5 8; do [ "$stopping" = 0 ] || return 1; done; }
unlock_spill() { flock -u 8; sleep 1; }

fold() {   # DIR MBPS [more options of compact]
    local dir=$1 mbps=$2
    shift 2
    "$PY" -u "$TOOL" compact --raw "$dir" --out "$ROOT" --batch "$BATCH" --max-read-mbps "$mbps" \
        "$@" ${PHASE[@]+"${PHASE[@]}"} 2>&1
}

# Step 2 for DIR; true when it moved files and N or more are left to fold. SPOOL's limits are
# LIMITS, the spill spool's the disk's.
set_aside() {   # DIR N [--all]
    local spool=$SPOOL limits=$LIMITS
    if [ -n "$SPILL" ] && [ "$1" = "$SPILL/raw" ]; then spool=$SPILL limits=; fi
    "$PY" "$SELFDIR/cube_spool.py" set-aside "$1" --root "$ROOT" ${spool:+--spool "$spool"} \
        ${limits:+--limits "$limits"} --again-at "$2" ${3:+"$3"} 2>&1
    [ $? = 3 ]
}

# Step 4: start the day's rung cut unless one is still running.
rungs() {
    [ "$RUNG_MBPS" -gt 0 ] || return 0
    [ "$(date -u +%H%M)" -ge 20 ] && [ "$rung_day" != "$(date -u +%Y%m%d)" ] || return 0
    if running "$runger"; then
        return 0
    fi
    rung_day=$(date -u +%Y%m%d)
    "$SELFDIR/cube_rungs.sh" "$PY" "$TOOL" "$ROOT" "$RUNG_MBPS" 9>&- 8>&- &
    runger=$!
}

order=   # --newest-first from a fold of STAGE that failed until one that did not
while [ "$stopping" = 0 ]; do
    rungs
    again=0
    lock || break
    if [ "$(nraw "$STAGE")" -ge 2 ]; then
        log "compact $STAGE"
        if fold "$STAGE" "$STAGE_MBPS" --max-files "$PASS_FILES" --readers "$READERS" $order; then
            order=
        elif [ -z "$order" ]; then
            log "FOLD FAILED: the next one starts at the newest file"
            order=--newest-first
            again=1
        fi
    fi
    [ "$stopping" = 0 ] || break
    set_aside "$STAGE" "$PASS_FILES" && again=1
    unlock
    log "$(nraw "$STAGE") raw file(s) in $STAGE," \
        "$(df -BG --output=avail "$STAGE" | tail -1 | tr -d ' G') GB free"
    [ "$stopping" = 0 ] || break
    [ "$again" = 0 ] || continue
    if [ -n "$SPILL" ] && [ "$(nraw "$SPILL/raw")" -gt 0 ] && written "$SPILL/raw"; then
        # Spill keeps the archiver's mtime, hours old: a new file there is an archiver's.
        log "SPILL NOT FOLDED: a file in $SPILL/raw was written within 10 min (an archiver?)"
    elif [ -n "$SPILL" ] && [ "$(nraw "$SPILL/raw")" -gt 0 ]; then
        lock_spill || break
        log "compact spill $SPILL/raw"
        fold "$SPILL/raw" 0 --max-files "$PASS_FILES" --readers "$READERS" --include-open
        [ "$stopping" = 0 ] || break
        set_aside "$SPILL/raw" 1 --all && again=1
        unlock_spill
        log "$(nraw "$SPILL/raw") raw file(s) in $SPILL/raw"
    fi
    [ "$stopping" = 0 ] || break
    [ "$again" = 0 ] || continue
    if [ "$BACKLOG" -gt 0 ] && [ "$(nraw "$BACKLOG_DIR")" -gt 0 ]; then
        lock || break
        gone=   # 1: the archiver writes to STAGE, and nobody here
        if written "$STAGE" && ! written "$BACKLOG_DIR"; then gone=1; fi
        log "compact backlog $BACKLOG_DIR (up to $BACKLOG)"
        fold "$BACKLOG_DIR" "$MBPS" --newest-first --max-files "$BACKLOG" --readers 2 \
            ${gone:+--include-open}
        [ "$stopping" = 0 ] || break
        set_aside "$BACKLOG_DIR" 1 ${gone:+--all} && again=1
        unlock
    fi
    [ "$stopping" = 0 ] || break
    [ "$again" = 0 ] || continue
    log "pause $PAUSE s"
    sleep "$PAUSE" & wait $! || true
done
log "staging loop stopped on SIGTERM after a complete step"
