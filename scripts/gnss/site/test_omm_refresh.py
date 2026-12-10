#!/home/kvand/gnss/venv/bin/python3
"""omm_refresh.py: a changed set writes a dated copy and the latest, an unchanged one writes
nothing, and a bad body or a lost object keeps the latest copy."""
import json
import os
import shutil
import sys
import tempfile
import unittest

TMP = tempfile.mkdtemp(prefix="omm_refresh_test_")
os.environ["OMM_DIR"] = os.path.join(TMP, "omm")
os.environ["OMM_LOG"] = os.path.join(TMP, "log")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omm_refresh as om  # noqa: E402

OMM = {
    "OBJECT_NAME": "CENTISPACE-1 GROUP 05 OBJECT A", "OBJECT_ID": "2026-138A",
    "EPOCH": "2026-12-09T18:36:49.675680", "MEAN_MOTION": 13.80644612, "ECCENTRICITY": 0.0007118,
    "INCLINATION": 55.142, "RA_OF_ASC_NODE": 22.5612, "ARG_OF_PERICENTER": 346.7745,
    "MEAN_ANOMALY": 13.3025, "EPHEMERIS_TYPE": 0, "CLASSIFICATION_TYPE": "U",
    "NORAD_CAT_ID": 69582, "ELEMENT_SET_NO": 999, "REV_AT_EPOCH": 2405, "BSTAR": 0.0001415,
    "MEAN_MOTION_DOT": 9e-08, "MEAN_MOTION_DDOT": 0,
}


def body(*recs):
    return json.dumps(list(recs)).encode()


def rec(norad, epoch):
    return dict(OMM, NORAD_CAT_ID=norad, EPOCH=epoch)


class OmmRefresh(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(om.DIR, ignore_errors=True)
        self.served = None
        om.fetch = lambda url: self.served

    def files(self):
        return sorted(os.listdir(om.DIR)) if os.path.isdir(om.DIR) else []

    def latest(self):
        with open(os.path.join(om.DIR, "cs05_omm_latest.json")) as f:
            return json.load(f)

    def test_changed_set_writes_dated_and_latest_unchanged_writes_nothing(self):
        self.served = body(rec(69582, "2026-12-09T18:36:49.000000"), rec(69583, "2026-12-09T10:06:11.000000"))
        ok, note = om.refresh(1796860000.0)
        self.assertTrue(ok, note)
        self.assertEqual(self.files(), ["cs05_omm_20261209T234640Z.json", "cs05_omm_latest.json"])
        ok, note = om.refresh(1796870000.0)
        self.assertTrue(ok and "unchanged" in note, note)
        self.assertEqual(len(self.files()), 2)
        self.served = body(rec(69582, "2026-12-10T02:00:00.000000"), rec(69583, "2026-12-09T10:06:11.000000"))
        ok, note = om.refresh(1796880000.0)
        self.assertTrue(ok and "updated" in note, note)
        self.assertEqual(len(self.files()), 3)
        self.assertEqual(self.latest()[0]["EPOCH"], "2026-12-10T02:00:00.000000")

    def test_bad_bodies_keep_the_latest(self):
        self.served = body(rec(69582, "2026-12-09T18:36:49.000000"))
        self.assertTrue(om.refresh(1796860000.0)[0])
        for bad in (b"<html>rate limited</html>", b"[]", body({"NORAD_CAT_ID": 1}),
                    body(dict(rec(69582, "2026-12-10T00:00:00.000000"), ECCENTRICITY=1.5))):
            self.served = bad
            ok, note = om.refresh(1796870000.0)
            self.assertFalse(ok, bad)
            self.assertIn("kept the latest copy", note)
        self.assertEqual(self.latest()[0]["EPOCH"], "2026-12-09T18:36:49.000000")

    def test_a_lost_object_keeps_the_latest(self):
        self.served = body(rec(69582, "2026-12-09T18:36:49.000000"), rec(69583, "2026-12-09T10:06:11.000000"))
        self.assertTrue(om.refresh(1796860000.0)[0])
        self.served = body(rec(69582, "2026-12-10T02:00:00.000000"))
        ok, note = om.refresh(1796870000.0)
        self.assertFalse(ok)
        self.assertIn("69583", note)
        self.assertEqual(len(self.latest()), 2)


if __name__ == "__main__":
    try:
        unittest.main(verbosity=1)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
