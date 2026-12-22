"""The per-element archive's cadence (--element-archive-every-s).

    python3 -m gnss_broker.test_element_archive     (from python/scripts/gnss)

instr_element_poll appends one row per (present satellite, instance) to
elem_<chain>_<YYYYMMDD>.jsonl, at most once per --element-archive-every-s. Of three
polls 20 s apart the default 60 s keeps the first and 0 keeps all three; a satellite
that is not present is never written.

@author Keith Vanderlinde
"""

import glob
import json
import os
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gnss_broker import instruments  # noqa: E402

N_ELEM = 4
TAGS = ("cx19/0", "cx19/1")
_fails = []


def check(ok, what):
    print("  [%s] %s" % ("PASS" if ok else "FAIL", what))
    if not ok:
        _fails.append(what)


def _rows(every_s, polls=3, step_s=20.0):
    """The archive's rows after `polls` polls `step_s` apart."""
    clock = [1000.0]
    hop = [0]

    def poll(endpoints):
        hop[0] += 1
        row = {
            "u": [(1.0, 0.5)] * N_ELEM,
            "p2": [2.0] * N_ELEM,
            "q": [3.0] * N_ELEM,
            "keff": 100.0,
            "hop": hop[0],
        }
        return {t: {7: dict(row), 9: dict(row)} for t in TAGS}, len(TAGS)

    saved = instruments.elemgain.poll_elements, instruments._now
    instruments.elemgain.poll_elements = poll
    instruments._now = lambda: clock[0]
    try:
        with tempfile.TemporaryDirectory() as d:
            ctx = SimpleNamespace(
                args=SimpleNamespace(
                    element_poll=True,
                    element_poll_every_s=20.0,
                    element_archive_dir=d,
                    element_archive_every_s=every_s,
                ),
                dll_combiners=list(TAGS),
                elem_poll_t=[0.0],
                elem_arch_t=[0.0],
                probe_set=set(),
                publisher=None,
                dllp=SimpleNamespace(fleet={7: {"present": True}, 9: {}}),
                chain_id="gw_1202",
            )
            for _ in range(polls):
                instruments.instr_element_poll(ctx)
                clock[0] += step_s
            files = glob.glob(os.path.join(d, "elem_gw_1202_*.jsonl"))
            return [json.loads(line) for f in files for line in open(f)]
    finally:
        instruments.elemgain.poll_elements, instruments._now = saved


def test_cadence():
    rows = _rows(60.0)
    check(
        len(rows) == len(TAGS) and {r["hop"] for r in rows} == {1},
        "60 s: three polls 20 s apart write the first only",
    )
    rows = _rows(0.0)
    check(
        len(rows) == 3 * len(TAGS) and {r["hop"] for r in rows} == {1, 2, 3},
        "0: every poll is written",
    )
    check(
        {r["prn"] for r in rows} == {7} and {r["inst"] for r in rows} == set(TAGS),
        "one row per instance for the present satellite, none for the absent one",
    )
    check(
        len(_rows(60.0, polls=4)) == 2 * len(TAGS),
        "60 s: the fourth poll, 60 s on, is written",
    )


def main():
    test_cadence()
    if _fails:
        print("\nFAILED %d check(s):" % len(_fails))
        for f in _fails:
            print("  " + f)
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
