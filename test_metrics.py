"""Small, deterministic checks. Run from the repository root with unittest."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from metrics import _detect, _responses, run_metrics


class TestMetrics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        # Constant planar speed with unrelated vertical motion and arbitrary scale.
        t = np.arange(121) / 4
        poses = np.column_stack((2 + 3*t, -7 + 4*t, 11*np.sin(t)))
        np.save(self.path / "trajectory.npy", poses)
        self._sidewalk(np.arange(0, 30, 0.2), 50)

    def _sidewalk(self, times, clutter):
        with (self.path / "sidewalk.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_index", "time_s", "clutter_pct"])
            for ts in times:
                writer.writerow([round(ts * 30), ts, clutter])

    def _read(self, filename):
        with (self.path / filename).open(newline="") as f:
            return list(csv.DictReader(f))

    def test_axis_scale_and_speed(self):
        report = run_metrics(self.path, 36, 30)
        json.dumps(report, allow_nan=False)
        self.assertAlmostEqual(report["path_length_m"], 36)
        self.assertAlmostEqual(report["mean_speed_m_s"], 1.2)
        self.assertAlmostEqual(report["high_clutter_pct"], 100)
        track = self._read("trajectory.csv")
        self.assertAlmostEqual(float(track[-1]["forward_m"]), 36)
        self.assertLess(max(abs(float(row["lateral_m"])) for row in track), 1e-10)
        speed = self._read("walking_speed.csv")
        self.assertEqual(float(speed[0]["time_s"]), 0.125)
        np.testing.assert_allclose([float(r["speed_m_s"]) for r in speed], 1.2)
        self.assertEqual(self._read("events.csv"), [])

    def test_no_extrapolation(self):
        self._sidewalk(np.arange(1, 29, 0.2), 12)
        run_metrics(self.path, 36, 30)
        speed = self._read("walking_speed.csv")
        self.assertEqual(speed[0]["clutter_pct"], "")
        self.assertEqual(speed[-1]["clutter_pct"], "")
        self.assertEqual(float(speed[45]["clutter_pct"]), 12)

    def test_timebase_and_zero_displacement(self):
        with self.assertRaises(ValueError):
            run_metrics(self.path, 36, 10)
        with self.assertRaises(ValueError):
            run_metrics(self.path, 0, 30)
        np.save(self.path / "trajectory.npy", np.zeros((121, 3)))
        with self.assertRaises(ValueError):
            run_metrics(self.path, 36, 30)

    def test_signed_thresholds_and_merging(self):
        boundary = np.repeat([10., 30., 10.], 24)
        self.assertEqual(list(_detect(boundary)), [])  # High side must exceed 30.
        exact = np.repeat([11., 31., 11.], 24)
        self.assertEqual(list(_detect(exact)), [
            (21, "increase", 11., 31.), (45, "decrease", 31., 11.)
        ])
        # The first of seven equal peaks wins. Missing data invalidate a window.
        exact[24] = np.nan
        self.assertEqual([x[1] for x in _detect(exact)], ["decrease"])

    def test_windows_and_matched_difference(self):
        speed = np.arange(160, dtype=float) ** 2 / 10000
        score = np.repeat([5., 65., 5., 55.], 40)
        rows = _responses(speed, score, 12)
        self.assertEqual(rows, _responses(speed, score, 12))
        self.assertEqual([r["direction"] for r in rows],
                         ["increase", "decrease", "increase"])
        for row in rows:
            i = int(4 * row["time_s"])
            self.assertAlmostEqual(row["pre_speed_m_s"], speed[i-20:i].mean())
            self.assertAlmostEqual(row["post_speed_m_s"], speed[i+4:i+24].mean())
            self.assertAlmostEqual(row["corrected_delta_m_s"],
                                   row["delta_m_s"] - row["matched_delta_m_s"])
        i0 = int(rows[0]["time_s"] * 4)
        ids = np.arange(20, len(speed) - 24 + 1)
        pool = ids[np.floor(ids / len(speed) / .1) == np.floor(i0 / len(speed) / .1)]
        draws = np.random.default_rng(12).choice(pool, 1000, replace=True)
        matched = np.mean([speed[i+4:i+24].mean() - speed[i-20:i].mean() for i in draws])
        self.assertAlmostEqual(rows[0]["matched_delta_m_s"], matched)

    def test_edge_events_do_not_borrow_samples(self):
        rows = _responses(np.ones(48), np.repeat([0., 60., 0.], 16), 12)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not r["eligible"] for r in rows))
        self.assertTrue(all("corrected_delta_m_s" not in r for r in rows))


if __name__ == "__main__":
    unittest.main()
