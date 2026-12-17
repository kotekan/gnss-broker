#!/bin/bash
# Bring the CHORD GNSS fleet back after F-engine or site work, each step gated on a condition,
# not a clock time. The order is the 12-11 lesson: an aggregator that ran through an F-engine
# re-base stamps its search detections with a stale time base, a broker started before the
# nodes deliver data bootstraps on nothing, and a node whose shared models form under a wrong
# clock pins them on noise until it restarts.
#
#   fleet_bringup.sh [--dry-run] [--repin-max N] [--dtv-saved FILE] BIN [NODE ...]
#
#   NODE ... defaults to the fleet (config/gnss_fleet.py hosts). --dtv-saved names the file dtv touches
#   once its DTV weights are saved (builds/cycle-<id>/DTV_SAVED); it is required while --repin-max > 0.
#
#   1. PREFLIGHT (stops before any change): on every node the binary resolves every library and
#      links the node's newest DPDK ethdev, the stock kotekan.service is not active, port 12048
#      is free or ours, choco has the node in development; cf06 holds a Kerberos ticket; the
#      F-engine controller serves a frame 0; main is clean and equals origin.
#   2. gather + aggregator restart (fresh time base for the new F-engine start).
#   3. node_up every node in parallel (GNSS_AS_USER), with one retry for the lib/dpdk race.
#   4. wait until every node's n2project frame counter advances.
#   5. frame0 sync (builds/gw1202/frame0.json), recv1 stopped (its pipeline not running; an idle
#      recv1 still answers REST), then normal + started.
#   6. broker restart in the first quiet window (transit_windows.py) at least 10 min after the
#      aggregator restart; wait for its gps_l5 clock: a BOOTSTRAP, no re-roll, |bias| <= 50 Hz.
#   7. after ~15 min of node uptime, fleet_health.py; any band whose shared models disagree
#      (R < 0.95) gets every node restarted (re-pin) and is judged again, up to --repin-max. Each
#      re-pin first waits up to 30 min for dtv to touch --dtv-saved, and stops without it.
#
# Runs on fermata (it ssh-es to the nodes, the stack's host cx40, choco and cf06). Log: stdout.
# GNSS_STACK_HOST names another stack host (the gnss VM before 12-15).
set -u
DRY=0; REPIN_MAX=1; DTV_SAVED=
while [ $# -gt 0 ]; do case "$1" in
    --dry-run) DRY=1; shift ;;
    --repin-max) REPIN_MAX=$2; shift 2 ;;
    --dtv-saved) DTV_SAVED=$2; shift 2 ;;
    *) break ;;
esac; done
BIN=${1:?usage: fleet_bringup.sh [--dry-run] [--repin-max N] [--dtv-saved FILE] BIN [NODE ...]}; shift
K=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
PY=/home/kvand/gnss/venv/bin/python3
NODES=$*
[ -n "$NODES" ] || NODES=$($PY "$K/config/gnss_fleet.py" hosts) && [ -n "$NODES" ] ||
    { echo "no fleet host list from $K/config/gnss_fleet.py; name the nodes" >&2; exit 1; }
STACK=${GNSS_STACK_HOST:-cx40}   # gather, aggregator, broker, fleet_health
say() { echo "$(date -u +%T) $*"; }
die() { say "STOP: $*"; exit 1; }
now() { date -u +%s; }

# -- 1. preflight ---------------------------------------------------------------------------
say "preflight: $NODES on $BIN"
[ -x "$BIN" ] || die "no binary $BIN"
[ "$REPIN_MAX" = 0 ] || [ -n "$DTV_SAVED" ] || die "a re-pin restarts every node: name the file dtv touches after its saves (--dtv-saved FILE), or --repin-max 0"
[ -z "$DTV_SAVED" ] || [ -d "$(dirname "$DTV_SAVED")" ] || die "--dtv-saved $DTV_SAVED: no such directory"
cm=$(ssh -o ConnectTimeout=10 choco /usr/local/bin/choco nodes 2>&1) || die "cannot read choco"
for n in $NODES; do
    r=$(ssh -o ConnectTimeout=8 "$n" "
        m=\$(ldd -r $BIN 2>&1 | grep -c 'not found')
        e=\$(ldd $BIN | awk '/librte_ethdev/ {print \$1}')
        h=\$(ls /usr/local/lib/x86_64-linux-gnu/librte_ethdev.so.* 2>/dev/null | sed 's#.*/##' | grep -E '^librte_ethdev\.so\.[0-9]+\$' | sort -t. -k3 -n | tail -1)
        s=\$(systemctl is-active kotekan)
        p=\$(ss -ltn | grep -c ':12048 ')
        u=\$(systemctl --user is-active gnss-node)
        echo \$m \$e \$h \$s \$p \$u") || die "$n unreachable"
    set -- $r
    [ "$1" = 0 ] || die "$n: $1 libraries not found for $BIN"
    [ "$2" = "$3" ] || die "$n: $BIN links $2 but the node's newest DPDK is $3 (build it against the nodes' DPDK)"
    [ "$4" != active ] || die "$n: the stock kotekan.service is active (sudo systemctl stop kotekan.service)"
    [ "$5" = 0 ] || [ "$6" = active ] || die "$n: port 12048 is held by something that is not gnss-node"
    mode=$(echo "$cm" | awk -v k="cx/$n" '$1 == k {print $6}')
    [ "$mode" = development ] || die "$n: choco mode is '${mode:-?}', not development"
done
ssh -o ConnectTimeout=8 cf06 'klist -s' || die "cf06 has no Kerberos ticket (DTV saves)"
f0=$(curl -s -m 5 http://crs-control:54321/get-frame0-time | grep -o '"frame0_nano": [0-9]*') || die "F-engine controller not answering"
[ -n "$f0" ] || die "F-engine controller serves no frame 0 yet"
git -C "$K" fetch -q origin
[ -z "$(git -C "$K" status --short --untracked-files=no)" ] || die "$K is dirty"
[ "$(git -C "$K" rev-parse HEAD)" = "$(git -C "$K" rev-parse refs/remotes/origin/main)" ] || die "$K main differs from origin"
say "preflight PASS ($f0)"
[ $DRY = 1 ] && { say "dry run: nothing changed"; exit 0; }

# -- 2. aggregator + gather -----------------------------------------------------------------
say "gather + aggregator restart"
ssh "$STACK" 'systemctl --user restart gnss-gather && sleep 10 && systemctl --user restart gnss-aggregator && sleep 20; for u in gnss-gather gnss-aggregator; do printf "%s %s | " $u "$(systemctl --user is-active $u)"; done; echo'
t_agg=$(now)

# -- 3. nodes ----------------------------------------------------------------------------------
up() { (cd "$K" && GNSS_START_WAIT_N=600 GNSS_AS_USER=1 GNSS_BIN=$BIN scripts/gnss/site/node_up.sh "$1" restart) > "/tmp/fleet_bringup_$1.log" 2>&1 < /dev/null; }
drops() { ssh "$1" 'L=/tmp/gnss_node.log; a=$(grep -a -c "prefetch service is not ready" $L); sleep 30; b=$(grep -a -c "prefetch service is not ready" $L); echo $((b-a))'; }
all_up() {
    declare -A P; for n in $NODES; do up "$n" & P[$n]=$!; done
    for n in $NODES; do wait "${P[$n]}"; say "node_up $n rc=$? : $(tail -1 /tmp/fleet_bringup_$n.log | cut -c1-100)"; done
    for n in $NODES; do d=$(drops "$n"); [ "$d" = 0 ] || { say "$n dropping ($d in 30 s): retry"; up "$n"; }; done
}
say "node_up $NODES"; all_up

# -- 4. frames flowing ---------------------------------------------------------------------------
# The projection's frame counter, or on a node that does not project (the control, cx19) the packet
# mask's sample counter: either one advancing is frames flowing.
frames() { ssh -o ConnectTimeout=6 "$1" 'm=$(curl -s -m 5 localhost:12048/metrics); l=$(echo "$m" | grep -a "^kotekan_gnss_n2project_frames_total" | head -1); [ -n "$l" ] || l=$(echo "$m" | grep -a "^kotekan_processpacketmask_samples_total" | head -1); echo "$l" | cut -d" " -f2 | cut -d. -f1' 2>/dev/null; }
end=$(( $(now) + 900 ))
for n in $NODES; do
    until a=$(frames "$n"); sleep 10; b=$(frames "$n"); [ -n "$a" ] && [ -n "$b" ] && [ "$b" -gt "$a" ]; do
        [ "$(now)" -lt $end ] || die "$n frames not advancing after 15 min"
    done
done
say "frames advancing on every node"

# -- 5. frame0 + recv1 -----------------------------------------------------------------------------
ssh "$STACK" "timeout 120 $PY /home/kvand/gnss/gnss-broker/scripts/gnss/site/gw_frame0_sync.py 2>&1 | tail -1"
# recv1 after the nodes, as stop, then start once its process is gone: its ConfigTracker remembers
# each sender's config and build, and a sender that reconnects with different content is fatal to
# it (the manifest's n2-send note). A single restart can race the old listening sockets.
ssh -o ConnectTimeout=10 choco '/usr/local/bin/choco stop recv/recv1' >/dev/null 2>&1
end=$(( $(now) + 180 ))
# Stopped means its pipeline is not running: an idle recv1 (maintenance) still answers REST with
# {"running": false}, which this wait used to read as not stopped (12-17 01:29Z).
while curl -s -m 3 http://10.222.0.51:12048/status 2>/dev/null | grep -q '"running": true'; do
    [ "$(now)" -lt $end ] || die "recv1 still running 3 min after choco stop"
    sleep 5
done
sleep 10
ssh -o ConnectTimeout=10 choco '/usr/local/bin/choco mode normal recv/recv1 >/dev/null 2>&1; /usr/local/bin/choco start recv/recv1 >/dev/null 2>&1'
end=$(( $(now) + 300 ))
until curl -s -m 3 http://10.222.0.51:12048/status 2>/dev/null | grep -q '"running": true'; do
    [ "$(now)" -lt $end ] || die "recv1 not running 5 min after choco start"
    sleep 10
done
say "recv1: $(ssh -o ConnectTimeout=10 choco '/usr/local/bin/choco nodes 2>&1 | grep recv/recv1' | cut -c1-90)"

# -- 6. broker ---------------------------------------------------------------------------------
quiet_start() {  # epoch s of the first quiet window >= 5 min starting after $1
    $PY "$K/scripts/gnss/site/transit_windows.py" --start "$(date -u -d @"$1" '+%Y-%m-%d %H:%M')" --hours 2 2>/dev/null |
        awk '/QUIET WINDOWS/ {q=1; next} q && $1 ~ /^[0-9][0-9]:/ && $2+0 >= 5 {split($1, w, "-"); print w[1]; exit}'
}
t_min=$(( t_agg + 600 )); [ "$(now)" -gt $t_min ] && t_min=$(now)
qs=$(quiet_start "$t_min")
if [ -n "$qs" ]; then
    # transit_windows.py starts its list at the minute of $t_min, so a window open at $t_min reads
    # as having begun up to a minute before it: restart now. Only an earlier clock time by hours is
    # tomorrow's (past midnight). (12-12: the restart was moved a day ahead by 4 s.)
    tq=$(date -u -d "$(date -u -d @"$t_min" +%F) $qs" +%s)
    if [ "$tq" -lt "$t_min" ]; then
        if [ $(( t_min - tq )) -lt 3600 ]; then tq=$t_min; else tq=$(( tq + 86400 )); fi
    fi
else tq=$t_min; fi
say "broker restart at $(date -u -d @"$tq" +%T)"
until [ "$(now)" -ge "$tq" ]; do sleep 5; done
ssh "$STACK" 'systemctl --user restart gnss-broker'
# The bootstrap is remembered once seen: fleet_health reads the log's last 30 MB, about 10 min of
# broker log, so it ages out while the bias is still settling. The bias is a float (-2.0), compared
# in whole Hz: bash's -le refuses a decimal, which failed this gate on every run (12-12).
t_b=$(now); ok=""; boot=0
until [ "$(now)" -ge $(( t_b + 600 )) ]; do
    sleep 30
    st=$(ssh "$STACK" "timeout 60 $PY /home/kvand/gnss/gnss-broker/scripts/gnss/site/fleet_health.py --status /tmp/fleet_bringup_health.json --log /dev/null --window-s 240 >/dev/null 2>&1; python3 -c 'import json; c=json.load(open(\"/tmp/fleet_bringup_health.json\"))[\"clock\"]; print(c.get(\"bootstraps\"), c.get(\"rerolls\"), c.get(\"stale_ignored\"), c.get(\"bias_hz\"))'")
    set -- $st
    [ "${1:-0}" != 0 ] && boot=1
    hz=${4%%.*}; hz=${hz#-}
    if [ $boot = 1 ] && [ "${2:-1}" = 0 ] && [ "$4" != None ] && [ "${hz:-999}" -le 50 ] 2>/dev/null; then ok=1; break; fi
done
[ -n "$ok" ] || die "broker gps_l5 clock not good 10 min after its restart (bootstraps/rerolls/stale/bias: $st)"
say "broker clock good (bootstraps/rerolls/stale/bias: $st)"

# -- 7. pins ---------------------------------------------------------------------------------------
judge() {  # waits for the nodes to settle, prints the bad pin bands
    until ssh "$STACK" "timeout 90 $PY /home/kvand/gnss/gnss-broker/scripts/gnss/site/fleet_health.py --status /tmp/fleet_bringup_health.json --log /dev/null >/dev/null 2>&1; python3 -c 'import json,sys; p=json.load(open(\"/tmp/fleet_bringup_health.json\"))[\"pin\"]; sys.exit(1 if any(r.get(\"settling\") for r in p.values()) else 0)'"; do sleep 60; done
    ssh "$STACK" "python3 -c 'import json; p=json.load(open(\"/tmp/fleet_bringup_health.json\"))[\"pin\"]; print(\" \".join(b for b, r in sorted(p.items()) if r.get(\"bad\")))'"
}
for i in $(seq 0 "$REPIN_MAX"); do
    bad=$(judge)
    [ -z "$bad" ] && { say "every band's shared models agree (R >= 0.95)"; break; }
    [ "$i" -lt "$REPIN_MAX" ] || die "models still disagree after $REPIN_MAX re-pin(s): $bad"
    say "models pinned apart on: $bad -- re-pin restart of every node once dtv has saved: touch $DTV_SAVED"
    t_req=$(now); end=$(( t_req + 1800 ))
    until [ -e "$DTV_SAVED" ] && [ "$(stat -c %Y "$DTV_SAVED")" -ge "$t_req" ]; do
        [ "$(now)" -lt $end ] || die "no fresh $DTV_SAVED 30 min after the re-pin was asked: no re-pin (bad: $bad)"
        sleep 5
    done
    say "DTV_SAVED seen; re-pin"; all_up
done
ssh "$STACK" "$PY /home/kvand/gnss/gnss-broker/scripts/gnss/site/fleet_health.py --print --log /dev/null --status /tmp/fleet_bringup_health.json | tail -1"
(cd "$K" && $PY config/gnss_fleet.py combs 2>&1 | tail -9)
say "BRINGUP DONE"
