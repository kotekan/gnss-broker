#!/bin/bash
# Copy this node's projector records (GnssN2Project's projmean_*.raw, an archival product:
# not regenerable, KV 2026-12-15) from the node's local /tmp/gnss/projmean to its cs00 mount,
#   /mnt/cs00/data/kvand/projmean/<node>/epoch_<YYYYMMDD>/
# where the epoch is the UTC date of the record counter's start (the mtime of the instance's
# *_projmean_0000000.raw): the counter restarts when /tmp/gnss is emptied (a reboot), and the
# file names repeat from 0000000, so each counter run gets its own directory.
#
# Runs from the node's crontab as the user (every 30 minutes):
#   */30 * * * * /home/kvand/gnss/gnss-broker/scripts/gnss/site/projmean_sync.sh
# Copies only files closed for MIN_AGE_MIN minutes (the record being written stays). rsync keeps
# mtimes and skips a file already there with the same size and mtime, so it is re-runnable and
# a missed run is caught up by the next. It never deletes anything, here or on the node: /tmp
# is emptied at a reboot, so the copy on cs00 is the record. Log: LOGDIR/<node>.log.
#
# SYNC_PRODUCT names another rawFileWrite product laid out the same way (/tmp/gnss/<product>/
# <node>_gnss<g>_<product>_NNNNNNN.raw), e.g. lanemeas (lanemeas_sync.sh); default projmean.
set -u
P=${SYNC_PRODUCT:-projmean}
case "$P" in *[!a-z0-9_]*|"") echo "bad SYNC_PRODUCT '$P'" >&2; exit 2 ;; esac
SRC=${PROJMEAN_SRC:-/tmp/gnss/$P}
DST=${PROJMEAN_DST:-/mnt/cs00/data/kvand/$P}
LOGDIR=${PROJMEAN_LOGDIR:-/home/kvand/gnss/logs/${P}_sync}
MIN_AGE_MIN=${PROJMEAN_MIN_AGE_MIN:-10}
BWLIMIT_KBPS=${PROJMEAN_BWLIMIT_KBPS:-50000}
NODE=$(hostname -s)
mkdir -p "$LOGDIR" || exit 1
LOG=$LOGDIR/$NODE.log
exec 9>"/tmp/${P}_sync.$(id -un).lock" || exit 1
flock -n 9 || exit 0
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
[ -d "$SRC" ] || { log "no $SRC"; exit 0; }
# the product directory is made on first use; a missing parent means cs00 is not mounted
[ -d "$(dirname "$DST")" ] || { log "no $(dirname "$DST") (cs00 not mounted?)"; exit 1; }
[ -d "$DST" ] || { mkdir -p -m 775 "$DST" && log "made $DST"; } || { log "cannot make $DST"; exit 1; }

# One counter per instance stem (<node>_gnss0_<product>, <node>_gnss1_<product>).
for zero in "$SRC"/*_"$P"_0000000.raw; do
    [ -e "$zero" ] || continue
    stem=$(basename "$zero" _0000000.raw)
    epoch=epoch_$(date -u -d "@$(stat -c %Y "$zero")" +%Y%m%d)
    out=$DST/$NODE/$epoch
    mkdir -p "$out" || { log "$stem: cannot create $out"; continue; }
    list=$(mktemp) || exit 1
    find "$SRC" -maxdepth 1 -type f -name "${stem}_*.raw" -mmin +"$MIN_AGE_MIN" -printf '%f\n' | sort > "$list"
    n=$(wc -l < "$list")
    if nice -n 19 ionice -c3 rsync -a --bwlimit="$BWLIMIT_KBPS" --files-from="$list" \
            --stats "$SRC"/ "$out"/ > "$list.out" 2>&1; then
        sent=$(awk -F': ' '/Number of regular files transferred/ {print $2}' "$list.out")
        log "$stem -> $epoch: $n closed files, ${sent:-?} copied"
    else
        log "$stem -> $epoch: rsync FAILED: $(tail -3 "$list.out" | tr '\n' ' ')"
    fi
    rm -f "$list" "$list.out"
done
# Records with no 0000000 (the counter's first file is gone): reported, not copied, because their
# epoch is unknown.
orph=$(find "$SRC" -maxdepth 1 -type f -name "*_${P}_*.raw" -printf '%f\n' |
    sed -E 's/_[0-9]{7}\.raw$//' | sort -u |
    while read s; do [ -e "$SRC/${s}_0000000.raw" ] || echo "$s"; done)
[ -z "$orph" ] || log "no 0000000 record, not copied: $orph"
