#!/bin/bash
# Run an offline reduction job on cx40's cpus for it: 26,27,58,59, two physical cores of node 1
# that no unit of the realtime stack uses, inside gnss-reduce.slice's memory cap.
#
#     reduce_run.sh NAME COMMAND [ARG...]     # start the unit gnss-reduce-NAME and return
#     systemctl --user status gnss-reduce-NAME; systemctl --user stop gnss-reduce-NAME
#
# Output: /var/tmp/gnss-logs/reduce_NAME.log. A second job of the same name is refused while the
# first runs. GPU jobs see GPU 1 only: GPU 0 is the site standalone's.
set -eu
[ $# -ge 2 ] || { sed -n '2,10s/^# \{0,1\}//p' "$0" >&2; exit 2; }
case $(hostname -s) in cx40) ;; *) echo "reduce_run: for cx40, this is $(hostname -s)" >&2; exit 2 ;; esac
name=$1; shift
# cron has no session: the user manager's socket is still where it always is
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
log=/var/tmp/gnss-logs/reduce_$name.log
exec systemd-run --user --collect --unit "gnss-reduce-$name" --slice gnss-reduce.slice \
    -p CPUAffinity="26 27 58 59" -p Nice=15 -p IOSchedulingClass=idle -p WorkingDirectory="$PWD" \
    -p StandardOutput="append:$log" -p StandardError="append:$log" \
    -E OMP_NUM_THREADS=4 -E OPENBLAS_NUM_THREADS=4 -E MKL_NUM_THREADS=4 -E NUMEXPR_NUM_THREADS=4 \
    -E CUDA_DEVICE_ORDER=PCI_BUS_ID -E CUDA_VISIBLE_DEVICES=1 -- "$@"
