#!/bin/bash
# abs_e2e_check.sh [--store]   End-to-end check of the abs day product on two real hours (2026-12-24 04-06 UT).
#
# Runs python/scripts/gnss/gnss_abs_day.py of THIS checkout, as the runner does, on kept inputs: the phase pieces, the
# standalone's rows and its decoded GuoWang pages. Unlike the unit tests it runs both model scripts
# (gnss_abs_chord_model.py, gnss_abs_sa_model.py), so it sees a change of guowang1202_nav, of gw_pass_fit or of the row
# format. Run it on cx40 before such a change goes live and before a deploy that touches abs. About 4 minutes.
#
# PASS needs: exit 0; the samples with an orbit in each model and the samples with a clock within 3 % of the reference;
# the share of levelled samples within 0.03; the position of the difference within 10 mm in east, north and up.
# The reference is config/abs/e2e_ref_20261224.json. A change that is MEANT to move these (a new decoder rule drops
# samples) is stored with --store after looking at the numbers, in the same commit.
#
# Inputs: $ABS_E2E_DIR (default /var/tmp/gnss-abs-e2e on cx40; made by abs_e2e_fixture.py, 0.7 GB). cpus: $ABS_E2E_CPUS
# (default 27,59, two of the reduction's four). $ABS_E2E_REPO: another checkout to check (default: this one). gw_pass_fit comes from $GW_FEED_DIR (default: the standalone's checkout).
set -o pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=${ABS_E2E_REPO:-$(cd "$HERE/../../.." && pwd)}   # ABS_E2E_REPO: check another checkout
DIR=${ABS_E2E_DIR:-/var/tmp/gnss-abs-e2e}; PY=${PY:-/home/kvand/gnss/venv/bin/python3}; CPUS=${ABS_E2E_CPUS:-27,59}
REF=$HERE/../../../config/abs/e2e_ref_20261224.json   # this script's own reference, also when it checks another checkout
[ -s "$DIR/pieces/phase_gw_1202_20261224T04.h5" ] || { echo "abs_e2e_check: no inputs in $DIR (see abs_e2e_fixture.py)"; exit 2; }
OUT=$(mktemp -d /var/tmp/abs-e2e-run.XXXXXX) || exit 2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
GNSS_STANDALONE_RUN=$DIR/run ABS_PARTIAL=1 taskset -c "$CPUS" nice -n 15 "$PY" -B -W ignore \
    "$REPO/python/scripts/gnss/gnss_abs_day.py" --day 20261224 --pieces "$DIR/pieces" --out "$OUT/abs.h5" > "$OUT/log" 2>&1
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$OUT/abs.h5" ]; then
    echo "abs_e2e_check: FAIL, gnss_abs_day.py exit $rc; log $OUT/log, its end:"; tail -15 "$OUT/log"; exit 1
fi
taskset -c "$CPUS" "$PY" -B - "$OUT" "$REF" "${1:-}" <<'PYEOF'
import json, re, sys
import h5py
out, ref, mode = sys.argv[1:4]
fits = [int(v) for v in re.findall(r"decoded broadcast arc that fits: (\d+) of", open(out + "/log").read())]
with h5py.File(out + "/abs.h5", "r") as h:
    g = h["gw_1202"]
    got = dict(chord_model_samples=fits[0], standalone_model_samples=fits[1], samples_with_clock=int(len(g["t"])),
               levelled_share=round(float((g["level"][:] == 1).mean()), 4), position_enu_m=[round(float(v), 4) for v in g["pos"][:3]],
               solve_cells=str(h.attrs["solve_cells"]))
if mode == "--store":
    got["doc"] = "reference of scripts/gnss/site/abs_e2e_check.sh: gnss_abs_day.py on 2026-12-24 04-06 UT (inputs cut by abs_e2e_fixture.py)"
    json.dump(got, open(ref, "w"), indent=1); open(ref, "a").write("\n")
    print("abs_e2e_check: reference stored in", ref); print(json.dumps(got)); sys.exit(0)
want = json.load(open(ref)); bad = []
for k in ("chord_model_samples", "standalone_model_samples", "samples_with_clock"):
    if abs(got[k] - want[k]) > 0.03 * want[k]:
        bad.append("%s %d, reference %d" % (k, got[k], want[k]))
if abs(got["levelled_share"] - want["levelled_share"]) > 0.03:
    bad.append("levelled_share %.3f, reference %.3f" % (got["levelled_share"], want["levelled_share"]))
if max(abs(a - b) for a, b in zip(got["position_enu_m"], want["position_enu_m"])) > 0.010:
    bad.append("position %s m, reference %s" % (got["position_enu_m"], want["position_enu_m"]))
if got["solve_cells"] != want["solve_cells"]:
    bad.append("solve_cells %r, reference %r" % (got["solve_cells"], want["solve_cells"]))
print(json.dumps(got))
print("abs_e2e_check: " + ("FAIL: " + "; ".join(bad) if bad else "PASS"))
sys.exit(1 if bad else 0)
PYEOF
rc=$?
[ $rc -eq 0 ] && rm -rf "$OUT" || echo "abs_e2e_check: run kept in $OUT"
exit $rc
