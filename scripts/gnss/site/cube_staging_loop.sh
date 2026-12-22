#!/bin/bash
# Beam-cube staging: the archiver writes its raw files to STAGE (cf06's local disk, whose
# NFS writes over one 1 GbE link fell behind the fleet's inflow, 2026-10-30; or a directory
# on cs00) and this loop folds them into L0 and sets them aside. Each pass,
# with one process writing the manifest (l0/manifest.jsonl):
#   1. fold every closed STAGE file into L0 on cs00 (READERS read ahead, a manifest save
#      every BATCH files; memory grows with both);
#   2. rename each folded STAGE file into <ROOT>/raw_done, and each refused one into
#      <ROOT>/raw_refused, both on STAGE's file system. Cron deletes from raw_done only, a few
#      days after the rename (find -cmin: the mtime stays the archiver's, and the epoch gate
#      of a --redo reads it). Until 2026-12-22 the files were compressed instead, for 8 % of
#      their size, and the next fold waited hours for that. The newest file by mtime (still
#      being written) and the highest-numbered one stay: continue_numbering resumes past the
#      highest number in STAGE, and an emptied STAGE would restart at 0000000 under names the
#      manifest already holds;
#   3. fold up to BACKLOG files of the cs00 raw backlog (0 = none);
#   4. once a UTC day from 00:20, and when the loop starts, cut the closed days' rungs in the
#      background (cube_rungs.sh, reads held to RUNG_MBPS; 0 = no rung step): a day of L0
#      takes hours to read at a modest cap, and the fold must not wait on it. A cut still
#      running at the next 00:20 delays the next one rather than overlapping it.
# The archiver's file stem must be one no other raw directory has used
# (gen_chord_gnss_config.py --cube-archive-file-name): the manifest keys by basename.
# Stop = `systemctl --user stop`: TERM is taken between steps, after the running fold.
#   cube_staging_loop.sh PY TOOL STAGE ROOT [BACKLOG] [PAUSE_S] [READERS] [BATCH] [MAX_READ_MBPS]
#                        [RUNG_MBPS]
# MAX_READ_MBPS holds each fold's raw reads to that average; 0, the default, is unpaced.
# The phase stage (gnss_cube_phase.py: 12-window sums steered to each satellite, <ROOT>/phase12)
# is on when the environment names an element model: PHASE_MODEL, PHASE_POSITIONS (by-dish
# element positions), PHASE_EL_MIN (deg, 0); GEOM_PIN, read by gnss_geom_archive.py, is the
# cache of finished days' satellite tables. With a path it cannot read the stage is off for
# the pass and the fold runs as without it.
set -u
PY=$1; TOOL=$2; STAGE=$3; ROOT=$4; BACKLOG=${5:-100}; PAUSE=${6:-30}; READERS=${7:-4}
BATCH=${8:-12}; MBPS=${9:-0}; RUNG_MBPS=${10:-0}
SELFDIR=$(cd "$(dirname "$0")" && pwd)   # cube_rungs.sh is this script's sibling
PHASE=()
if [ -n "${PHASE_MODEL:-}" ]; then
    PHASE=(--phase-model "$PHASE_MODEL" --phase-positions "${PHASE_POSITIONS:-}"
           --phase-el-min "${PHASE_EL_MIN:-0}")
fi
DONE=$ROOT/raw_done
REFUSED=$ROOT/raw_refused
LOW_GB=300
stopping=0
runger=
rung_day=
# Is this child still running? Asked of the shell's own job table: the host reuses process ids
# within the hour, so an ended child's id may by now be another program's.
running() { [ -n "$1" ] && jobs -rp | grep -qx "$1"; }
trap 'stopping=1; running "$runger" && kill -TERM "$runger"' TERM
mkdir -p "$DONE" "$REFUSED"
log() { echo "== $(date -u +%FT%TZ) $*"; }
# A glob of the stage overflows the argument list once a backlog holds ~30k files, and ls then
# counts 0, so the count goes through find.
nraw() { find "$STAGE" -maxdepth 1 -name '*.raw' | wc -l; }

# Step 2: rename the STAGE files the manifest records, less the newest by mtime and the
# highest-numbered: folded ones into DONE, refused ones into REFUSED. A file that is not the size
# the manifest records may hold rows that were never folded: it stays, and is named.
set_aside() {
    "$PY" - "$STAGE" "$ROOT/l0" "$DONE" "$REFUSED" <<'EOF'
import glob, json, os, sys
stage, l0, folded, refused = sys.argv[1:]
files = sorted(glob.glob(os.path.join(stage, "*.raw")))
if len(files) < 2:
    sys.exit(0)
keep = {max(files, key=os.path.getmtime), files[-1]}
# gnss_cube_compact.py load_manifest's rules: the last line for a name wins, and the text after
# the last newline may be torn.
log, old = os.path.join(l0, "manifest.jsonl"), os.path.join(l0, "manifest.json")
if os.path.exists(log):
    entries = map(json.loads, open(log).read().split("\n")[:-1])
    done = {entry["file"]: entry for entry in entries}
else:
    done = json.load(open(old)) if os.path.exists(old) else {}
for d in (folded, refused):
    if os.stat(stage).st_dev != os.stat(d).st_dev:
        sys.exit(f"SET ASIDE REFUSED: {d} is not on the file system of {stage}; raw files kept")
n = {folded: 0, refused: 0}
for f in files:
    name = os.path.basename(f)
    if f in keep or name not in done:
        continue
    why, size = done[name].get("refused"), done[name].get("size")
    if size is not None and size != os.path.getsize(f):
        print(f"SET ASIDE REFUSED {name}: {os.path.getsize(f)} B, {size} B when folded; kept")
        continue
    dest = refused if why else folded
    to = os.path.join(dest, name)
    if os.path.exists(to):
        print(f"SET ASIDE REFUSED {name}: {to} exists (a renumbered archiver?); kept")
        continue
    if why:
        print(f"refused file {name} ({why}) kept in {refused}")
    os.rename(f, to)
    n[dest] += 1
print(f"set aside {n[folded]} folded and {n[refused]} refused raw file(s)")
EOF
}

# Step 4: start the day's rung cut unless one is still running.
rungs() {
    [ "$RUNG_MBPS" -gt 0 ] || return 0
    [ "$(date -u +%H%M)" -ge 20 ] && [ "$rung_day" != "$(date -u +%Y%m%d)" ] || return 0
    if running "$runger"; then
        return 0
    fi
    rung_day=$(date -u +%Y%m%d)
    "$SELFDIR/cube_rungs.sh" "$PY" "$TOOL" "$ROOT" "$RUNG_MBPS" &
    runger=$!
}

while [ "$stopping" = 0 ]; do
    rungs
    if [ "$(nraw)" -ge 2 ]; then
        log "compact $STAGE"
        "$PY" -u "$TOOL" compact --raw "$STAGE" --out "$ROOT" --newest-first \
            --readers "$READERS" --batch "$BATCH" --max-read-mbps "$MBPS" \
            ${PHASE[@]+"${PHASE[@]}"} 2>&1
    fi
    [ "$stopping" = 0 ] || break
    set_aside 2>&1
    free_gb=$(df -BG --output=avail "$STAGE" | tail -1 | tr -d ' G')
    if [ "$free_gb" -lt "$LOW_GB" ]; then
        log "LOW DISK: $free_gb GB free in $STAGE"
    fi
    log "$(nraw) raw file(s) in $STAGE, $free_gb GB free"
    [ "$stopping" = 0 ] || break
    if [ "$BACKLOG" -gt 0 ]; then
        log "compact backlog $ROOT/raw (up to $BACKLOG)"
        "$PY" -u "$TOOL" compact --raw "$ROOT/raw" --out "$ROOT" --newest-first \
            --max-files "$BACKLOG" --readers 2 --batch "$BATCH" --max-read-mbps "$MBPS" \
            ${PHASE[@]+"${PHASE[@]}"} 2>&1
    fi
    [ "$stopping" = 0 ] || break
    sleep "$PAUSE" & wait $! || true
done
log "staging loop stopped on SIGTERM after a complete step"
