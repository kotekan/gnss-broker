#!/bin/bash
# Copy this node's measured-lane records (GnssN2Project's lanemeas_*.raw, --lane-meas: the raw
# material for the per-dish beam maps; archival like the projector records, KV 2026-12-18) from
# /tmp/gnss/lanemeas to /mnt/cs00/data/kvand/lanemeas/<node>/epoch_<YYYYMMDD>/. projmean_sync.sh
# does the work (same layout, same rules: closed files only, never deletes); log
# ~/gnss/logs/lanemeas_sync/<node>.log. From the node's crontab every 30 minutes.
SYNC_PRODUCT=lanemeas exec "$(dirname "$(readlink -f "$0")")/projmean_sync.sh" "$@"
