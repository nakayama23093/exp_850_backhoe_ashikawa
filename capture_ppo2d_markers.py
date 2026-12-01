"""Capture depth-visible calibration markers without connecting to the robot arm.

Run this after a PPO2D capture-only evaluation has finished and after placing
markers in the unchanged camera/robot workspace. The reference snapshot fixes
the DEM grid and observation crop; its policy action is not recomputed.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from diagnose_ppo2d_alignment import load_snapshot


# Same measurement bounds as BullEnvWrapper.measure() in common/bullenv_wrapper.py.
MEASURE_BOUNDS = (-14.0, 5.0, -10.0, 10.0)  # xmin, xmax, ymin, ymax [sim m]


def crop_measured_dem(
    measured_dem: np.ndarray,
    params: dict,
    bounds: tuple[float, float, float, float] = MEASURE_BOUNDS,
) -> np.ndarray:
    """Apply BullEnvWrapper.state_override's placement and the PPO2D crop."""
    xmin, xmax, ymin, ymax = bounds
    md = float(params["Md"])
    if md <= 0:
        raise ValueError("Md must be positive")
    measured_dem = np.asarray(measured_dem, dtype=np.float32)
    expected_shape = (round((ymax - ymin) / md), round((xmax - xmin) / md))
    if measured_dem.shape != expected_shape:
        raise ValueError(
            f"camera DEM shape {measured_dem.shape} differs from {expected_shape}"
        )

    # Utils.xy2ij(..., return_int=True) uses int(), as state_override does.
    measure_i0 = int((xmin + float(params["MOx"])) / md)
    measure_j0 = int((ymin + float(params["MOy"])) / md)
    crop_i0, crop_i1 = (int(value) for value in params["obs_crop_i"])
    crop_j0, crop_j1 = (int(value) for value in params["obs_crop_j"])
    local_i0, local_i1 = crop_i0 - measure_i0, crop_i1 - measure_i0
    local_j0, local_j1 = crop_j0 - measure_j0, crop_j1 - measure_j0
    if not (0 <= local_i0 < local_i1 <= measured_dem.shape[1]
            and 0 <= local_j0 < local_j1 <= measured_dem.shape[0]):
        raise ValueError("the observation crop is outside the camera measurement")
    return measured_dem[local_j0:local_j1, local_i0:local_i1].copy()


def save_marker_capture(
    output_prefix: str | Path,
    reference_snapshot: str | Path,
    marker_terrain: np.ndarray,
    baseline_terrain: np.ndarray,
) -> tuple[Path, Path]:
    """Save a grid-labelled image and raw camera crop for manual point picking."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    marker_terrain = np.asarray(marker_terrain, dtype=np.float32)
    baseline_terrain = np.asarray(baseline_terrain, dtype=np.float32)
    if marker_terrain.shape != baseline_terrain.shape:
        raise ValueError("marker and baseline crops have different shapes")
    difference = marker_terrain - baseline_terrain

    npz_path = output_prefix.with_suffix(".npz")
    png_path = output_prefix.with_suffix(".png")
    metadata = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_snapshot": str(Path(reference_snapshot).resolve()),
        "note": "Camera-only marker capture; policy action and robot pose are not measured",
    }
    np.savez_compressed(
        npz_path,
        terrain=marker_terrain,
        difference=difference,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )

    figure = Figure(figsize=(12, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    image = axes[0].imshow(marker_terrain, origin="lower", cmap="terrain")
    figure.colorbar(image, ax=axes[0], label="DEM height [simulation m]")
    finite_difference = np.abs(difference[np.isfinite(difference)])
    limit = float(np.percentile(finite_difference, 99)) if finite_difference.size else 0.0
    limit = max(limit, 0.05)
    image = axes[1].imshow(difference, origin="lower", cmap="coolwarm", vmin=-limit, vmax=limit)
    figure.colorbar(image, ax=axes[1], label="marker minus pre-action DEM [simulation m]")
    axes[0].set_title("Camera-only DEM with markers")
    axes[1].set_title("Difference from pre-action snapshot")
    rows, columns = marker_terrain.shape
    for ax in axes:
        ax.set(xlabel="camera_i: local column", ylabel="camera_j: local row")
        ax.set_xticks(np.arange(0, columns, 2))
        ax.set_yticks(np.arange(0, rows, 2))
        ax.set_xticks(np.arange(-0.5, columns, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.25, alpha=0.45)
        ax.set_xlim(-0.5, columns - 0.5)
        ax.set_ylim(-0.5, rows - 0.5)
    figure.savefig(png_path, dpi=170)
    return npz_path, png_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Capture calibration markers using only the Astra2 depth camera; no arm commands"
    )
    parser.add_argument("reference_snapshot", type=Path, help="pre-action episode_...npz from eval_PPO_2D.py")
    parser.add_argument("--output-prefix", type=Path, help="output stem; default is beside the reference snapshot")
    args = parser.parse_args()

    snapshot = load_snapshot(args.reference_snapshot)
    params = snapshot["metadata"]["params"]
    output_prefix = args.output_prefix or args.reference_snapshot.with_name(
        args.reference_snapshot.stem + "_markers_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    # This class accesses the camera only. Do not construct RobotActions here:
    # RobotActions.__init__ initializes the arm controller.
    from common.astra2_functions import Astra2Functions

    sensor = Astra2Functions()
    try:
        measured_dem = sensor.measure_sand_astra2(
            float(params["Md"]), *MEASURE_BOUNDS, shutter_speed=1.0
        )
    finally:
        sensor.stop_pipeline()
    marker_terrain = crop_measured_dem(measured_dem, params)
    npz_path, png_path = save_marker_capture(
        output_prefix, args.reference_snapshot, marker_terrain, snapshot["terrain"]
    )
    print(f"marker DEM: {npz_path}")
    print(f"marker grid: {png_path}")
    print("Read camera_i (column) and camera_j (row) from the grid; pair them with independently measured arm base-frame XY [mm].")


if __name__ == "__main__":
    main()
