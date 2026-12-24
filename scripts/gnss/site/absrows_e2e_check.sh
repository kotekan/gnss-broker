#!/bin/bash
# absrows_e2e_check.sh [--store]   End-to-end check of the all-chains abs day product on two real hours (GPS L5, 2026-12-24 04-06 UT).
#
# Runs python/scripts/gnss/gnss_absrows_day.py of THIS checkout (or of $ABS_E2E_REPO) on kept rows of both receivers:
# every step of it, with the standalone's gw_pass_fit and the RINEX orbits. Run it on cx40 before a change of
# gnss_absrows_*.py, of gw_pass_fit, of gnss_ephemeris / gnss_beam_cube or of the row format goes live. Under a minute.
#
# PASS needs: exit 0; the samples within 3 % of the reference; arcs and satellites equal; sigma0 within 1 mm; the
# baseline correction within 10 mm in east, north and up. Reference: config/abs/e2e_rows_ref_20261224.json, stored
# with --store in the same commit when a change is MEANT to move the numbers.
#
# Inputs: $ABS_E2E_DIR (default /var/tmp/gnss-abs-e2e on cx40, made by abs_e2e_fixture.py: chord/ and run/obs/).
# cpus: $ABS_E2E_CPUS (default 27,59).
set -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=${ABS_E2E_REPO:-$(cd "$HERE/../../.." && pwd)}
DIR=${ABS_E2E_DIR:-/var/tmp/gnss-abs-e2e}; PY=${PY:-/home/kvand/gnss/venv/bin/python3}; CPUS=${ABS_E2E_CPUS:-27,59}
REF=$HERE/../../../config/abs/e2e_rows_ref_20261224.json
[ -s "$DIR/chord/gps_l5_20261224.jsonl" ] || { echo "absrows_e2e_check: no inputs in $DIR (see abs_e2e_fixture.py)"; exit 2; }
OUT=$(mktemp -d /var/tmp/absrows-e2e-run.XXXXXX) || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ABSROWS_CHORD_DIR=$DIR/chord ABSROWS_SITE_DIR=$DIR/run/obs ABS_PARTIAL=1 taskset -c "$CPUS" nice -n 15 "$PY" -B -W ignore \
    "$REPO/python/scripts/gnss/gnss_absrows_day.py" --day 20261224 --signal gps_l5 --out "$OUT/gps_l5.h5" > "$OUT/log" 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$OUT/gps_l5.h5" ]; then
    echo "absrows_e2e_check: FAIL, gnss_absrows_day.py exit $rc; log $OUT/log, its end:"; tail -15 "$OUT/log"; exit 1
fi
taskset -c "$CPUS" "$PY" -B - "$OUT" "$REF" "${1:-}" <<'PYEOF'
import json, sys
import h5py
out, ref, mode = sys.argv[1:4]
with h5py.File(out + "/gps_l5.h5", "r") as h:
    a = h.attrs
    got = dict(samples=int(a["samples"]), arcs=int(a["arcs"]), satellites=int(a["satellites"]), sigma0_mm=round(1e3 * float(a["sigma0_m"]), 2),
               dENU_m=[round(float(v), 4) for v in a["dENU_m"]], hp_entries=int(len(h["gps_l5/hp/pix"])))
if mode == "--store":
    got["doc"] = "reference of scripts/gnss/site/absrows_e2e_check.sh: gnss_absrows_day.py, gps_l5, 2026-12-24 04-06 UT (inputs cut by abs_e2e_fixture.py)"
    json.dump(got, open(ref, "w"), indent=1); open(ref, "a").write("\n")
    print("absrows_e2e_check: reference stored in", ref); print(json.dumps(got)); sys.exit(0)
want = json.load(open(ref)); bad = []
if abs(got["samples"] - want["samples"]) > 0.03 * want["samples"]:
    bad.append("samples %d, reference %d" % (got["samples"], want["samples"]))
for k in ("arcs", "satellites"):
    if got[k] != want[k]:
        bad.append("%s %d, reference %d" % (k, got[k], want[k]))
if abs(got["sigma0_mm"] - want["sigma0_mm"]) > 1.0:
    bad.append("sigma0 %.2f mm, reference %.2f" % (got["sigma0_mm"], want["sigma0_mm"]))
if max(abs(x - y) for x, y in zip(got["dENU_m"], want["dENU_m"])) > 0.010:
    bad.append("baseline correction %s m, reference %s" % (got["dENU_m"], want["dENU_m"]))
print(json.dumps(got))
print("absrows_e2e_check: " + ("FAIL: " + "; ".join(bad) if bad else "PASS"))
sys.exit(1 if bad else 0)
PYEOF
rc=$?
[ $rc -eq 0 ] && rm -rf "$OUT" || echo "absrows_e2e_check: run kept in $OUT"
exit $rc
