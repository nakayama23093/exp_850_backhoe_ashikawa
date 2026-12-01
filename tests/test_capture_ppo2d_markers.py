"""Device-free checks for the camera-only marker grid mapping."""

import unittest
from pathlib import Path
import tempfile

import numpy as np

from capture_ppo2d_markers import crop_measured_dem, save_marker_capture


class MarkerCropTests(unittest.TestCase):
    def test_crop_matches_state_override_and_observation_indices(self):
        params = {
            "Md": 0.2,
            "MOx": 35,
            "MOy": 35,
            "obs_crop_i": [132, 172],
            "obs_crop_j": [144, 184],
        }
        measured = np.arange(100 * 95, dtype=np.float32).reshape(100, 95)
        full = np.zeros((250, 250), dtype=np.float32)
        full[125:225, 105:200] = measured

        result = crop_measured_dem(measured, params)

        self.assertEqual(result.shape, (40, 40))
        np.testing.assert_array_equal(result, full[144:184, 132:172])

    def test_rejects_different_camera_grid(self):
        params = {
            "Md": 0.2,
            "MOx": 35,
            "MOy": 35,
            "obs_crop_i": [132, 172],
            "obs_crop_j": [144, 184],
        }
        with self.assertRaisesRegex(ValueError, "camera DEM shape"):
            crop_measured_dem(np.zeros((40, 40)), params)

    def test_saved_image_and_array_use_same_local_grid(self):
        baseline = np.zeros((40, 40), dtype=np.float32)
        with_markers = baseline.copy()
        with_markers[11, 7] = 0.5
        with tempfile.TemporaryDirectory() as temporary:
            npz_path, png_path = save_marker_capture(
                Path(temporary) / "markers", "reference.npz", with_markers, baseline
            )
            self.assertTrue(png_path.is_file())
            with np.load(npz_path, allow_pickle=False) as capture:
                self.assertEqual(capture["difference"][11, 7], 0.5)
                self.assertEqual(capture["terrain"].shape, (40, 40))


if __name__ == "__main__":
    unittest.main()
