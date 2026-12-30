"""Synthetic checks of video sampling, pose geometry and mask scoring."""

import unittest
from unittest.mock import Mock

import numpy as np

from depth import _align, _centers, _chunks, _sample_frames
from sidewalk import fixed_region


class TestVideo(unittest.TestCase):
    def test_four_hz_and_rgb(self):
        capture = Mock()
        bgr = np.array([[[30, 20, 10]]], dtype=np.uint8)
        capture.read.side_effect = [(True, bgr)] * 1800 + [(False, None)]
        samples = list(_sample_frames(capture, 30))
        self.assertEqual([i for i, _ in samples], [int(7.5 * k) for k in range(240)])
        np.testing.assert_array_equal(samples[0][1][0, 0], [10, 20, 30])

    def test_stitched_windows_include_every_pose_once(self):
        path = np.random.default_rng(5).normal(size=(240, 3))
        windows = list(_chunks(enumerate(path), size=16, overlap=10))
        self.assertEqual([len(w) for w in windows], [16] * 38 + [12])
        indices, points = zip(*windows[0])
        track = np.stack(points)
        for window in windows[1:]:
            ids, xyz = zip(*window)
            self.assertEqual(ids[:10], indices[-10:])
            # Each new window uses its own translated, rotated and scaled axes.
            transformed = 2 * np.stack(xyz)[:, [2, 0, 1]] + [3, -2, 1]
            aligned = _align(transformed, track[-10:])
            track = np.vstack([track, aligned[10:]])
            indices += ids[10:]
        self.assertEqual(indices, tuple(range(240)))
        np.testing.assert_allclose(track, path, atol=1e-10)

    def test_world_to_camera_inversion(self):
        pose = np.array([[0, -1, 0, 2], [1, 0, 0, -1], [0, 0, 1, -3]])
        homogeneous = np.vstack([pose, [0, 0, 0, 1]])
        np.testing.assert_allclose(_centers([pose, homogeneous], 2), [[1, 2, 3]] * 2)

    def test_lower_half_only(self):
        union = np.zeros((80, 80), dtype=bool)
        union[40:, :60] = True
        self.assertAlmostEqual(fixed_region(union)[1], 25.0)
        union[:40] = True
        self.assertAlmostEqual(fixed_region(union)[1], 25.0)

    def test_closing_fills_holes_smaller_than_kernel(self):
        union = np.ones((100, 100), dtype=bool)
        union[60:74, 20:34] = False
        union[60:75, 60:75] = False
        closed, score = fixed_region(union)
        self.assertTrue(closed[60:74, 20:34].all())
        self.assertFalse(closed[60:75, 60:75].any())
        self.assertAlmostEqual(score, 100 * 15 * 15 / (50 * 100))


if __name__ == "__main__":
    unittest.main()
