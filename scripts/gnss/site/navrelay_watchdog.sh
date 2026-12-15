#!/bin/bash
# Restart gnss-navrelay when it is connected to the site's sender but has passed no records for
# two minutes. Cron, every minute, on the relay's host (cx40, beside the site's sender):
#
#     * * * * * flock -n /var/tmp/gnss-logs/.navrelay_watchdog.lock /home/kvand/gnss/gnss-broker/scripts/gnss/site/navrelay_watchdog.sh
#
# The relay serves one sender at a time and has no read timeout, so a connection that goes
# silent without closing (a network fault mid-stream, 12-10 20:43Z) leaves it reading nothing
# while the sender's reconnects wait unread in the listen backlog. A restart drops them all and
# the sender reconnects within seconds.
#
# Stale means: the relay's last two per-minute lines both read "NAVSYM 60s: nothing", and a
# sender is waiting (an established connection, or a queued one on the listen socket). With no
# sender at all (the site is down or restarting) there is nothing a restart would fix. At most
# one restart per 10 minutes. One line per action to NAVRELAY_WATCHDOG_LOG.
#
# env: NAVRELAY_LOG (default: the unit's StandardOutput= file, else
#      /var/tmp/gnss-logs/navrelay.log), NAVRELAY_PORT (12080),
#      NAVRELAY_WATCHDOG_LOG (/var/tmp/gnss-logs/navrelay_watchdog.log), NAVRELAY_WATCHDOG_DRY (1: log only)
set -u
# cron gives no session environment; systemctl --user needs the user's runtime directory.
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
# The file the unit appends to, the last StandardOutput= of the unit and its drop-ins (cx40's
# cx40.conf sends it to /var/tmp/kvand-sa/live/navrelay.log). Reading the wrong file finds no
# fresh "nothing" lines and the watchdog never acts.
unit_log=$(systemctl --user cat gnss-navrelay 2>/dev/null |
    sed -n 's/^StandardOutput=\(append\|file\|truncate\)://p' | tail -n 1)
LOG=${NAVRELAY_LOG:-${unit_log:-/var/tmp/gnss-logs/navrelay.log}}
PORT=${NAVRELAY_PORT:-12080}
OUT=${NAVRELAY_WATCHDOG_LOG:-/var/tmp/gnss-logs/navrelay_watchdog.log}
STAMP=/var/tmp/gnss-logs/.navrelay_watchdog.last
now=$(date -u +%s)
say() { echo "$(date -u +%FT%TZ) navrelay_watchdog: $*" >> "$OUT"; }

[ "$(systemctl --user is-active gnss-navrelay)" = active ] || exit 0
# The two newest per-minute lines, and both must be at least as new as the relay's start.
lines=$(grep -a "NAVSYM 60s:" "$LOG" 2>/dev/null | tail -n 2)
[ "$(printf '%s\n' "$lines" | grep -c "NAVSYM 60s: nothing")" = 2 ] || exit 0
started=$(date -u -d "$(systemctl --user show gnss-navrelay -p ActiveEnterTimestamp --value)" +%s 2>/dev/null) || exit 0
first=$(date -u -d "$(printf '%s\n' "$lines" | head -n 1 | cut -c1-19)" +%s 2>/dev/null) || exit 0
[ "$first" -gt "$started" ] || exit 0
estab=$(ss -tn state established "( sport = :$PORT )" | tail -n +2 | wc -l)
queued=$(ss -ltn "( sport = :$PORT )" | tail -n +2 | awk '{print $2}' | head -n 1)
[ "$estab" -gt 0 ] || [ "${queued:-0}" -gt 0 ] || exit 0
last=$(cat "$STAMP" 2>/dev/null || echo 0)
if [ $((now - last)) -lt 600 ]; then
    say "stale (2 minutes of nothing, $estab connected, ${queued:-0} queued) but restarted $((now - last)) s ago: waiting"
    exit 0
fi
if [ "${NAVRELAY_WATCHDOG_DRY:-0}" = 1 ]; then
    say "DRY: would restart (2 minutes of nothing, $estab connected, ${queued:-0} queued)"
    exit 0
fi
echo "$now" > "$STAMP"
systemctl --user restart gnss-navrelay
say "restarted gnss-navrelay (2 minutes of nothing, $estab connected, ${queued:-0} queued): $(systemctl --user is-active gnss-navrelay)"
