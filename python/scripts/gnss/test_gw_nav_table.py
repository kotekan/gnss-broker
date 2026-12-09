#!/usr/bin/env python3
"""gw_nav_table: which TLE record sent a decoded GuoWang issue, and on which shell.

Three issues the site receiver decoded on 2026-12-09, each with its sender's TLE positions on
the table's 10 s grid about toe (the element file of 02:43Z, gw_ephem_table.state_grid):

- an 86 deg satellite whose record lies at 7538 km, under the 7540 km that used to stand for
  "the 50 deg shell": the issue is its sender's on shell 86 (0.2 km), and 4259 km off on 50;
- a 50 deg satellite (0.2 km on shell 50);
- a satellite re-sending one old issue under every 5-minute boundary (its words did not change
  over three issues): it lies thousands of km from its record on either shell and gets no arc.

    /home/kvand/gnss/venv/bin/python test_gw_nav_table.py
"""

import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "guowang"))
import guowang1202_nav as gn  # noqa: E402
import gw_nav_table as nt  # noqa: E402

N_BITS = 316
CASES = {
    "shell86": dict(
        prn=556,
        name="DIGUI-85",
        toe=270000,
        pages={
            1: (
                "04b2222bf90022ef80000d42257e40000010628e500a7cc7fece60202b03"
                "afde35ff45cee000000"
            ),
            2: (
                "0ff85f4e2341011100001ee50b8fffb892d000001fa1853805b4c000003b"
                "be7be6b7feedffe41d0"
            ),
            3: (
                "64b5ff4e2340140d1209f7cff4a000003bcd61b00b00593a9c42f5144967"
                "78eca8f76afa2000000"
            ),
            4: (
                "2fcfb0000001203840000003ecad79dc02fa4d8190ec900c7de4034b2d08"
                "3233b2696df18000000"
            ),
        },
        t0_gpst=1480820394.0,
        pos=[
            (-2216263.1, -2560033.5, 6735202.8),
            (-2168377.1, -2516124.5, 6767190.4),
            (-2120227.0, -2472053.6, 6798549.0),
            (-2071817.1, -2427825.2, 6829275.8),
            (-2023151.6, -2383443.8, 6859368.0),
        ],
    ),
    "shell50": dict(
        prn=1611,
        name="DIGUI-87",
        toe=270000,
        pages={
            1: (
                "2142222bfd8022984ffbba82257e440000001dc25801cda00119404d7c20"
                "f0417d38435b0000000"
            ),
            2: (
                "0ff83f692341591100001faeccb3fe97c87000001c215ff8296d0000013b"
                "befc46390001fff2f9c"
            ),
            3: (
                "48b2224e2340140d12090be7ff40000000437c161a26a77ede8173cbe59d"
                "49d058f3db7bb000008"
            ),
            4: (
                "2fcfb0000001203840000003a79a6e6e0097f58203b36ffbab4000a32506"
                "5765e75e161f8000000"
            ),
        },
        t0_gpst=1480820394.0,
        pos=[
            (-3508120.7, -3409726.1, 5711843.9),
            (-3454300.0, -3452816.6, 5718750.8),
            (-3400220.8, -3495664.8, 5725121.8),
            (-3345887.7, -3538267.0, 5730956.2),
            (-3291305.6, -3580619.6, 5736253.4),
        ],
    ),
    "stale": dict(
        prn=1586,
        name="DIGUI-110",
        toe=267600,
        pages={
            1: (
                "23c222256d8029aaf291940225091400000045f26805e46fff857fe20025"
                "d04184f842d68000000"
            ),
            2: (
                "8ff83fce2339e11100000063c94bff6a67d000001c279c2ff7d70000003b"
                "befc484000ffffce418"
            ),
            3: (
                "fcb2225121400e0316050972fda000003c489ab58dd4a49342c21fe11a32"
                "d0e8d4fc55d6d000000"
            ),
            4: (
                "2fcfb0000001203840000003d0bc9d7c01563f8083dfb00e9e6001afb206"
                "4c2a06621ca60000000"
            ),
        },
        t0_gpst=1480817994.0,
        pos=[
            (-3256424.1, -3663083.4, 5703385.3),
            (-3211351.7, -3715097.1, 5695315.8),
            (-3166056.4, -3766831.2, 5686712.4),
            (-3120541.8, -3818281.2, 5677575.9),
            (-3074811.9, -3869442.6, 5667907.2),
        ],
    ),
}


def issue(c):
    """(words, TLE record) of a case."""
    eph = gn.Ephemeris(shell=50)
    for page, hexes in c["pages"].items():
        bits = "".join(format(int(h, 16), "04b") for h in "".join(hexes))[:N_BITS]
        payload = np.array([int(b) for b in bits], dtype=np.uint8)
        eph.add(types.SimpleNamespace(page=page, sow=c["toe"] + 12, payload=payload))
    rec = dict(
        prn=c["prn"],
        name=c["name"],
        t0_gpst=c["t0_gpst"],
        t1_gpst=c["t0_gpst"] + 40.0,
        dt=10.0,
        pos=[list(p) for p in c["pos"]],
        vel=[[0.0, 0.0, 0.0]] * len(c["pos"]),
        clk_s=0.0,
    )
    return eph, eph.words(c["toe"]), rec


class Sender(unittest.TestCase):
    def test_shell_86_under_the_old_radius_cut(self):
        eph, w, rec = issue(CASES["shell86"])
        self.assertLess(np.mean([np.linalg.norm(p) for p in rec["pos"]]), 7.54e6)
        like, shell = nt.sender(w, [rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 86)

    def test_shell_50(self):
        eph, w, rec = issue(CASES["shell50"])
        like, shell = nt.sender(w, [rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 50)

    def test_the_record_of_the_sender_among_a_code_s_satellites(self):
        _, w, rec = issue(CASES["shell86"])
        _, _, other = issue(CASES["shell50"])
        other = dict(other, t0_gpst=rec["t0_gpst"], t1_gpst=rec["t1_gpst"])
        like, shell = nt.sender(w, [other, rec])
        self.assertIs(like, rec)
        self.assertEqual(shell, 86)

    def test_an_old_issue_sent_again_gets_no_arc(self):
        _, w, rec = issue(CASES["stale"])
        self.assertEqual(nt.sender(w, [rec]), (None, None))

    def test_the_arc_is_on_the_matched_shell(self):
        for tag in ("shell86", "shell50"):
            c = CASES[tag]
            eph, w, rec = issue(c)
            like, shell = nt.sender(w, [rec])
            r = nt.nav_record(c["prn"], eph, w, 0.0, 10.0, like, shell)
            k = int(round((rec["t0_gpst"] + 20.0 - r["t0_gpst"]) / r["dt"]))
            d = np.linalg.norm(np.array(r["pos"][k]) - np.array(rec["pos"][2]))
            self.assertLess(d, 1e3, tag)
            self.assertEqual(r["name"], c["name"])
            self.assertEqual(r["source"], "nav")


if __name__ == "__main__":
    unittest.main()
