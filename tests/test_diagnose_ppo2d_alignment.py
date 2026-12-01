"""Device-free coordinate checks for the PPO 2D diagnostic snapshots."""

import ast
import contextlib
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np

from diagnose_ppo2d_alignment import analyze_snapshot, load_snapshot, save_snapshot, write_report


PARAMS = {
    "Md": 0.2,
    "MOx": 35,
    "MOy": 35,
    "Axmin": -8,
    "Axmax": 0,
    "Ays": 2,
    "Aye": -6,
    "obs_crop_i": [132, 172],
    "obs_crop_j": [144, 184],
    "POx": -4,
    "POy": -2,
    "level_scoop_straight_distance": 1.0,
    "constant_z_mode": True,
}
FRAME = {"X_origin": 588, "Y_origin": -100, "Z_origin": 145, "scale": 1 / 36.8}


class AlignmentDiagnosticTests(unittest.TestCase):
    def make_snapshot(self, destination: Path) -> Path:
        state = np.zeros((250, 250), dtype=np.float32)
        # One hypothetical camera shift: a physically central mound appears at
        # nominal DEM (-4.6, -2.2), yet at the center of the current crop.
        state[164, 152] = 1.0
        return save_snapshot(
            destination,
            terrain=state[144:184, 132:172],
            full_state=state,
            peak_info=np.array([20, 20, 1], dtype=np.float32),
            action=np.zeros(2, dtype=np.float32),
            path=[-4, -4, -2, -6, 0, 0],
            params=PARAMS,
            robot_frame=FRAME,
            pile_position=[0, 0],
        )

    def test_crop_compensation_and_z_lookup_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_snapshot(Path(directory) / "before.npz")
            snapshot = load_snapshot(source)
            marker = {
                "camera_i": 20,
                "camera_j": 20,
                "arm_X_mm": 588 - 2 * 1000 / 36.8,
                "arm_Y_mm": -100 + 4 * 1000 / 36.8,
            }
            report, _ = analyze_snapshot(
                snapshot,
                markers=[marker],
                measured_tip_mm=(marker["arm_X_mm"] + 2, marker["arm_Y_mm"] - 3, 149),
            )
            np.testing.assert_allclose(report["start_model_aligned_local_ij"], [20, 20])
            np.testing.assert_allclose(report["start_nominal_dem_local_ij"], [23, 21])
            self.assertEqual(report["z_lookup_full_ij"], [155, 165])
            self.assertEqual(report["z_lookup_current_m"], 0)
            self.assertEqual(report["z_at_model_aligned_start_m"], 1)
            self.assertEqual(report["z_at_nominal_dem_start_m"], 0)
            self.assertAlmostEqual(report["marker_rms_model_aligned_mm"], 0, places=6)
            self.assertGreater(report["marker_rms_nominal_dem_mm"], 15)
            np.testing.assert_allclose(report["commanded_blade_tcp_start_arm_XYZ_mm"],
                                       [533.652173913, 8.695652174, 145], atol=1e-8)
            np.testing.assert_allclose(report["measured_blade_tip"]["measured_minus_command_arm_XYZ_mm"],
                                       [2, -3, 4], atol=1e-8)

    def test_report_and_plot_are_created_without_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.make_snapshot(Path(directory) / "before.npz")
            markers = Path(directory) / "markers.csv"
            markers.write_text(
                "camera_i,camera_j,arm_X_mm,arm_Y_mm\n"
                f"20,20,{588 - 2 * 1000 / 36.8},{-100 + 4 * 1000 / 36.8}\n",
                encoding="utf8",
            )
            json_path, png_path, report = write_report(source, markers_csv=markers)
            self.assertTrue(json_path.is_file())
            self.assertTrue(png_path.is_file())
            self.assertEqual(report["terrain_stats"]["cells_above_3m"], 0)
            self.assertAlmostEqual(report["marker_rms_model_aligned_mm"], 0, places=6)

    def test_evaluator_capture_only_saves_before_any_excavation_call(self):
        # Compile only the two evaluator functions. Importing eval_PPO_2D.py
        # would import hardware SDKs and is intentionally avoided.
        evaluator = Path(__file__).resolve().parents[1] / "eval_PPO_2D.py"
        nodes = ast.parse(evaluator.read_text(encoding="utf8")).body
        functions = [node for node in nodes if isinstance(node, ast.FunctionDef)
                     and node.name in {"gen_obs", "run_evaluation_loop"}]
        self.assertEqual(len(functions), 2)
        module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
        namespace = {
            "np": np, "Path": Path, "datetime": datetime, "timezone": timezone,
            "ZoneInfo": ZoneInfo, "os": os,
            "save_snapshot": save_snapshot, "write_report": write_report,
        }
        exec(compile(module, str(evaluator), "exec"), namespace)

        state = np.zeros((250, 250), dtype=np.float32)
        state[164, 152] = 1.0

        class FakeEnvironment:
            def __init__(self):
                self.unwrapped = self

            def reset(self, **_):
                return {}, {}

            def update_state(self):
                return state.copy()

        class FakeSimulator:
            def __init__(self):
                self.unwrapped = self
                self.params = PARAMS
                self.observation_space = SimpleNamespace(dtype=np.float32)
                self.state = state

            def action2path_cut_xyz(self, _action):
                return [[-4, -4, -2, -6, 0, 0]]

        class FakeRobot:
            X_origin, Y_origin, Z_origin, scale = 588, -100, 145, 1 / 36.8

            def auto_scoop_excavation(self, **_):
                raise AssertionError("excavation must not run in capture-only mode")

        class FakeModel:
            def predict(self, _obs, **_):
                return np.zeros(2, dtype=np.float32), None

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"PPO2D_ALIGNMENT_CAPTURE_ONLY": "1"}):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = namespace["run_evaluation_loop"](
                        FakeEnvironment(), FakeSimulator(), FakeRobot(), FakeModel(),
                        [[0, 0]], directory, "model/best_model.zip",
                        str(Path(directory) / "unused.csv"), "0",
                    )
            self.assertEqual(result, ([], [], []))
            self.assertEqual(len(list(Path(directory).rglob("*_alignment.png"))), 1)
            self.assertEqual(len(list(Path(directory).rglob("*_alignment.json"))), 1)
            self.assertEqual(len(list(Path(directory).rglob("*.npz"))), 1)


if __name__ == "__main__":
    unittest.main()
