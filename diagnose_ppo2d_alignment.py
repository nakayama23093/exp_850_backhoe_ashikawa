"""Inspect a PPO 2D excavation snapshot without importing robot/camera SDKs.

The evaluator calls save_snapshot() immediately before an excavation command.
The CLI compares the model-aligned observation coordinates, the nominal DEM
coordinates used for height lookup, and optional measured arm coordinates.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np


FORMAT_VERSION = 1
PARAMETER_NAMES = (
    "Md", "MOx", "MOy", "Axmin", "Axmax", "Ays", "Aye",
    "obs_crop_i", "obs_crop_j", "POx", "POy",
    "level_scoop_straight_distance", "constant_z_mode",
)
FRAME_NAMES = ("X_origin", "Y_origin", "Z_origin", "scale")


def save_snapshot(
    destination: str | Path,
    *,
    terrain: np.ndarray,
    full_state: np.ndarray,
    peak_info: np.ndarray,
    action: np.ndarray,
    path: list[float] | np.ndarray,
    params: dict[str, Any],
    robot_frame: dict[str, float],
    pile_position: list[float] | tuple[float, float],
) -> Path:
    """Save only numerical pre-excavation data; this performs no device calls."""
    destination = Path(destination)
    terrain = np.asarray(terrain, dtype=np.float32)
    full_state = np.asarray(full_state, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    path = np.asarray(path, dtype=np.float64).reshape(-1)
    peak_info = np.asarray(peak_info, dtype=np.float32).reshape(-1)
    if terrain.ndim != 2 or full_state.ndim != 2:
        raise ValueError("terrain and full_state must be 2D arrays")
    if action.shape != (2,) or path.shape != (6,) or peak_info.shape != (3,):
        raise ValueError("expected action(2), path(6), peak_info(3)")
    missing = [name for name in PARAMETER_NAMES if name not in params]
    missing += [name for name in FRAME_NAMES if name not in robot_frame]
    if missing:
        raise ValueError(f"missing coordinate settings: {missing}")
    crop_i = [int(v) for v in params["obs_crop_i"]]
    crop_j = [int(v) for v in params["obs_crop_j"]]
    if crop_i[1] - crop_i[0] != terrain.shape[1] or crop_j[1] - crop_j[0] != terrain.shape[0]:
        raise ValueError("terrain shape does not match obs_crop_i/obs_crop_j")
    if not np.allclose(terrain, full_state[crop_j[0]:crop_j[1], crop_i[0]:crop_i[1]], equal_nan=True):
        raise ValueError("terrain is not the selected crop of full_state")
    saved_params = {
        name: ([int(v) for v in params[name]] if name in ("obs_crop_i", "obs_crop_j")
               else bool(params[name]) if name == "constant_z_mode"
               else float(params[name]))
        for name in PARAMETER_NAMES
    }
    metadata = {
        "format_version": FORMAT_VERSION,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "params": saved_params,
        "robot_frame": {name: float(robot_frame[name]) for name in FRAME_NAMES},
        "pile_position": [float(v) for v in pile_position],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        terrain=terrain,
        full_state=full_state,
        peak_info=peak_info,
        action=action,
        path=path,
        metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return destination


def load_snapshot(source: str | Path) -> dict[str, Any]:
    """Load numerical arrays without allowing pickled Python objects."""
    with np.load(source, allow_pickle=False) as data:
        required = {"terrain", "full_state", "peak_info", "action", "path", "metadata"}
        if not required.issubset(data.files):
            raise ValueError(f"snapshot is missing: {sorted(required - set(data.files))}")
        snapshot = {key: data[key].copy() for key in required if key != "metadata"}
        metadata = json.loads(data["metadata"].item())
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported snapshot format version")
    snapshot["metadata"] = metadata
    return snapshot


def _arm_xyz(x: float, y: float, z: float, frame: dict[str, float]) -> list[float]:
    multiplier = 1000.0 * frame["scale"]
    return [
        float(frame["X_origin"] + y * multiplier),
        float(frame["Y_origin"] - x * multiplier),
        float(frame["Z_origin"] + z * multiplier),
    ]


def _robot_xy_from_arm(X: float, Y: float, frame: dict[str, float]) -> tuple[float, float]:
    # True inverse of _arm_xyz; exp_base.corrd_XYZ2xyz currently reverses signs.
    multiplier = 1000.0 * frame["scale"]
    return (frame["Y_origin"] - Y) / multiplier, (X - frame["X_origin"]) / multiplier


def _straight_segment(path: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    start = np.asarray([path[0], path[2]], dtype=np.float64)
    fixed_reference = np.asarray([path[1], path[3]], dtype=np.float64)
    delta = fixed_reference - start
    # auto_scoop_excavation uses angle=0 whenever xs==xe, including zero-length paths.
    if np.isclose(start[0], fixed_reference[0], atol=1e-12):
        direction = np.asarray([0.0, -1.0])
    else:
        norm = float(np.linalg.norm(delta))
        if norm == 0:
            raise ValueError("cannot calculate a straight direction")
        direction = delta / norm
    return start, start + float(length) * direction


def _local_xy(xy: np.ndarray, metadata: dict[str, Any], mapping: str) -> np.ndarray:
    params = metadata["params"]
    md = float(params["Md"])
    if mapping == "model_aligned":
        return np.column_stack(((xy[:, 0] - float(params["Axmin"])) / md,
                                (xy[:, 1] - min(float(params["Ays"]), float(params["Aye"]))) / md))
    if mapping == "nominal_dem":
        return np.column_stack(((xy[:, 0] + float(params["MOx"])) / md - int(params["obs_crop_i"][0]),
                                (xy[:, 1] + float(params["MOy"])) / md - int(params["obs_crop_j"][0])))
    raise ValueError(f"unknown mapping: {mapping}")


def _profile(terrain: np.ndarray, pixels: np.ndarray) -> list[float | None]:
    result: list[float | None] = []
    for i_float, j_float in pixels:
        if not (0 <= i_float < terrain.shape[1] and 0 <= j_float < terrain.shape[0]):
            result.append(None)
            continue
        i, j = int(i_float), int(j_float)  # xy2ij uses int() for positive global indices.
        if 0 <= i < terrain.shape[1] and 0 <= j < terrain.shape[0]:
            value = float(terrain[j, i])
            result.append(value if np.isfinite(value) else None)
        else:
            result.append(None)
    return result


def _first_rise(profile: list[float | None], length: float, blade_z: float, threshold: float) -> float | None:
    for index, height in enumerate(profile):
        if height is not None and height > blade_z + threshold:
            return length * index / (len(profile) - 1)
    return None


def _read_markers(path: str | Path | None) -> list[dict[str, float]]:
    if path is None:
        return []
    with Path(path).open(newline="", encoding="utf8") as stream:
        reader = csv.DictReader(stream)
        required = {"camera_i", "camera_j", "arm_X_mm", "arm_Y_mm"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"markers CSV must contain {sorted(required)}")
        return [{key: float(row[key]) for key in required} for row in reader]


def analyze_snapshot(
    snapshot: dict[str, Any],
    *,
    markers: list[dict[str, float]] | None = None,
    measured_tip_mm: tuple[float, float, float] | None = None,
    height_threshold_m: float = 0.1,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compare coordinate interpretations; optional measured points identify physical error."""
    meta = snapshot["metadata"]
    params = meta["params"]
    frame = meta["robot_frame"]
    terrain = snapshot["terrain"]
    full = snapshot["full_state"]
    path = snapshot["path"]
    action = snapshot["action"]
    md = float(params["Md"])
    straight_length = float(params["level_scoop_straight_distance"])
    if straight_length <= 0:
        raise ValueError("the recorded straight distance must be positive")
    start, end = _straight_segment(path, straight_length)
    sample_count = max(51, int(np.ceil(straight_length / (md / 10))) + 1)
    along_m = np.linspace(0.0, straight_length, sample_count)
    track_xy = start[None, :] + (end - start)[None, :] * (along_m / straight_length)[:, None]
    model_pixels = _local_xy(track_xy, meta, "model_aligned")
    nominal_pixels = _local_xy(track_xy, meta, "nominal_dem")
    model_heights = _profile(terrain, model_pixels)
    nominal_heights = _profile(terrain, nominal_pixels)

    lookup_i = int((float(start[0]) + float(params["MOx"])) / md)
    lookup_j = int((float(start[1]) + float(params["MOy"])) / md)
    if not (0 <= lookup_i < full.shape[1] and 0 <= lookup_j < full.shape[0]):
        raise ValueError("action start is outside full_state")
    lookup_z = float(full[lookup_j, lookup_i])
    if not np.isclose(float(path[4]), lookup_z, equal_nan=True):
        raise ValueError("path Z differs from the recorded full_state lookup")
    finite = terrain[np.isfinite(terrain)]
    stats = {
        "finite_fraction": float(finite.size / terrain.size),
        "min_m": float(finite.min()) if finite.size else None,
        "median_m": float(np.median(finite)) if finite.size else None,
        "max_m": float(finite.max()) if finite.size else None,
        "cells_above_3m": int(np.sum(terrain > 3)),
        "cells_below_0m": int(np.sum(terrain < 0)),
    }
    peak_i, peak_j, peak_z = (float(v) for v in snapshot["peak_info"])
    camera_peak_nominal_xy = [
        (float(params["obs_crop_i"][0]) + peak_i) * md - float(params["MOx"]),
        (float(params["obs_crop_j"][0]) + peak_j) * md - float(params["MOy"]),
    ]
    camera_peak_model_xy = [
        float(params["Axmin"]) + peak_i * md,
        min(float(params["Ays"]), float(params["Aye"])) + peak_j * md,
    ]
    marker_results = []
    for marker in markers or []:
        pixel = np.asarray([[marker["camera_i"], marker["camera_j"]]], dtype=np.float64)
        model_xy = [float(params["Axmin"]) + pixel[0, 0] * md,
                    min(float(params["Ays"]), float(params["Aye"])) + pixel[0, 1] * md]
        nominal_xy = [(float(params["obs_crop_i"][0]) + pixel[0, 0]) * md - float(params["MOx"]),
                      (float(params["obs_crop_j"][0]) + pixel[0, 1]) * md - float(params["MOy"])]
        measured_arm = np.asarray([marker["arm_X_mm"], marker["arm_Y_mm"]])
        model_arm = np.asarray(_arm_xyz(*model_xy, 0.0, frame)[:2])
        nominal_arm = np.asarray(_arm_xyz(*nominal_xy, 0.0, frame)[:2])
        true_robot_xy = _robot_xy_from_arm(*measured_arm, frame)
        marker_results.append({
            "camera_local_ij": pixel[0].tolist(),
            "measured_arm_XY_mm": measured_arm.tolist(),
            "measured_robot_xy_m": [float(v) for v in true_robot_xy],
            "model_aligned_residual_arm_mm": (measured_arm - model_arm).tolist(),
            "nominal_dem_residual_arm_mm": (measured_arm - nominal_arm).tolist(),
        })
    def rms(marker_key: str) -> float | None:
        if not marker_results:
            return None
        return float(np.sqrt(np.mean([np.linalg.norm(row[marker_key]) ** 2 for row in marker_results])))

    predicted_arm_start = _arm_xyz(float(start[0]), float(start[1]), float(path[4]), frame)
    measured_tip_result = None
    if measured_tip_mm is not None:
        measured = np.asarray(measured_tip_mm, dtype=np.float64)
        residual = measured - np.asarray(predicted_arm_start)
        measured_tip_result = {
            "measured_arm_XYZ_mm": measured.tolist(),
            "command_minus_measured_arm_XYZ_mm": (-residual).tolist(),
            "measured_minus_command_arm_XYZ_mm": residual.tolist(),
            "position_error_norm_mm": float(np.linalg.norm(residual)),
        }
    report = {
        "captured_at_utc": meta["captured_at_utc"],
        "action": action.tolist(),
        "path_xyz": path.tolist(),
        "configured_pile_center_xy_m": [float(params["POx"]) + meta["pile_position"][0],
                                         float(params["POy"]) + meta["pile_position"][1]],
        "peak_local_ijz": [peak_i, peak_j, peak_z],
        "peak_nominal_dem_xy_m": camera_peak_nominal_xy,
        "peak_model_aligned_xy_m": camera_peak_model_xy,
        "terrain_stats": stats,
        "start_xy_m": start.tolist(),
        "straight_end_xy_m": end.tolist(),
        "straight_distance_m": straight_length,
        "straight_distance_robot_mm": straight_length * 1000.0 * float(frame["scale"]),
        "commanded_blade_tcp_start_arm_XYZ_mm": predicted_arm_start,
        "commanded_blade_tcp_straight_end_arm_XYZ_mm": _arm_xyz(float(end[0]), float(end[1]), float(path[4]), frame),
        "start_model_aligned_local_ij": model_pixels[0].tolist(),
        "start_nominal_dem_local_ij": nominal_pixels[0].tolist(),
        "end_model_aligned_local_ij": model_pixels[-1].tolist(),
        "end_nominal_dem_local_ij": nominal_pixels[-1].tolist(),
        "nominal_minus_model_local_cells": (nominal_pixels[0] - model_pixels[0]).tolist(),
        "z_lookup_full_ij": [lookup_i, lookup_j],
        "z_lookup_current_m": lookup_z,
        "z_at_model_aligned_start_m": model_heights[0],
        "z_at_nominal_dem_start_m": nominal_heights[0],
        "model_line_first_terrain_above_blade_plus_threshold_m": _first_rise(model_heights, straight_length, lookup_z, height_threshold_m),
        "nominal_line_first_terrain_above_blade_plus_threshold_m": _first_rise(nominal_heights, straight_length, lookup_z, height_threshold_m),
        "height_threshold_m": height_threshold_m,
        "markers": marker_results,
        "marker_rms_model_aligned_mm": rms("model_aligned_residual_arm_mm"),
        "marker_rms_nominal_dem_mm": rms("nominal_dem_residual_arm_mm"),
        "measured_blade_tip": measured_tip_result,
        "interpretation_notes": [
            "model_aligned assumes obs_crop compensates a camera translation; it is a hypothesis until checked with measured markers",
            "nominal_dem is the unshifted full-state coordinate convention used for path Z lookup",
            "the terrain profile is along the blade centerline; bucket width, excavation physics, and actual arm motion are not measured",
            "peak coordinate is the highest cell, which need not be the commanded pile placement center",
            "without markers and measured blade TCP, physical alignment cannot be established from the DEM alone",
        ],
    }
    chart = {
        "along_m": along_m,
        "model_pixels": model_pixels,
        "nominal_pixels": nominal_pixels,
        "model_heights": np.asarray([np.nan if v is None else v for v in model_heights]),
        "nominal_heights": np.asarray([np.nan if v is None else v for v in nominal_heights]),
    }
    return report, chart


def render_report(snapshot: dict[str, Any], report: dict[str, Any], chart: dict[str, np.ndarray], destination: str | Path) -> None:
    """Save an offline PNG without changing pyplot's backend used by the evaluator."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    terrain = snapshot["terrain"]
    finite = terrain[np.isfinite(terrain)]
    figure = Figure(figsize=(11, 5.2), layout="constrained")
    FigureCanvasAgg(figure)
    ax, profile_ax = figure.subplots(1, 2)
    if finite.size:
        lower, upper = np.percentile(finite, [5, 95])
        if upper <= lower:
            upper = lower + 1e-6
        image = ax.imshow(terrain, origin="lower", cmap="terrain", vmin=lower, vmax=upper)
        figure.colorbar(image, ax=ax, label="DEM height [simulation m]")
    ax.plot(chart["model_pixels"][:, 0], chart["model_pixels"][:, 1], "c-", linewidth=2,
            label="policy XY (camera-shift hypothesis)")
    ax.plot(chart["nominal_pixels"][:, 0], chart["nominal_pixels"][:, 1], "m--", linewidth=2,
            label="nominal DEM XY / Z lookup")
    ax.scatter(*chart["model_pixels"][0], color="cyan", edgecolor="black", s=60, marker="o")
    ax.scatter(*chart["model_pixels"][-1], color="cyan", s=80, marker="x")
    ax.scatter(*chart["nominal_pixels"][0], color="magenta", edgecolor="black", s=55, marker="s")
    ax.scatter(*chart["nominal_pixels"][-1], color="magenta", s=75, marker="+")
    ax.scatter(*report["peak_local_ijz"][:2], color="yellow", edgecolor="black", s=80, marker="*")
    for number, marker in enumerate(report["markers"], start=1):
        camera_ij = marker["camera_local_ij"]
        measured_robot_xy = np.asarray([marker["measured_robot_xy_m"]])
        arm_ij = _local_xy(measured_robot_xy, snapshot["metadata"], "model_aligned")[0]
        ax.plot([camera_ij[0], arm_ij[0]], [camera_ij[1], arm_ij[1]], "r-", alpha=0.7)
        ax.scatter(*camera_ij, color="white", edgecolor="black", s=50, marker="o",
                   label="known point in camera" if number == 1 else None)
        ax.scatter(*arm_ij, color="red", s=65, marker="x",
                   label="same point from measured arm XY" if number == 1 else None)
        ax.text(camera_ij[0] + 0.3, camera_ij[1] + 0.3, str(number), color="black", fontsize=8)
    ax.set(xlabel="observation column i", ylabel="observation row j",
           title="Before excavation: start (circle), straight end (x), peak (star)",
           xlim=(-0.5, terrain.shape[1] - 0.5), ylim=(-0.5, terrain.shape[0] - 0.5))
    ax.legend(loc="upper left", fontsize=8)
    profile_ax.plot(chart["along_m"] * 1000 * snapshot["metadata"]["robot_frame"]["scale"],
                    chart["model_heights"], color="tab:cyan", label="policy XY / DEM")
    profile_ax.plot(chart["along_m"] * 1000 * snapshot["metadata"]["robot_frame"]["scale"],
                    chart["nominal_heights"], color="tab:purple", linestyle="--", label="nominal DEM XY")
    profile_ax.axhline(report["z_lookup_current_m"], color="black", linestyle=":", label="commanded blade Z")
    profile_ax.set(xlabel="distance from start [robot mm]", ylabel="DEM height [simulation m]",
                   title="Ground height along the straight centerline")
    profile_ax.legend(fontsize=8)
    figure.savefig(destination, dpi=150)


def write_report(
    source: str | Path,
    *,
    markers_csv: str | Path | None = None,
    measured_tip_mm: tuple[float, float, float] | None = None,
    height_threshold_m: float = 0.1,
    output_prefix: str | Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write a JSON and a PNG for an already saved pre-action snapshot."""
    source = Path(source)
    snapshot = load_snapshot(source)
    report, chart = analyze_snapshot(
        snapshot,
        markers=_read_markers(markers_csv),
        measured_tip_mm=measured_tip_mm,
        height_threshold_m=height_threshold_m,
    )
    prefix = Path(output_prefix) if output_prefix is not None else source.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_name(prefix.name + "_alignment.json")
    png_path = prefix.with_name(prefix.name + "_alignment.png")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    render_report(snapshot, report, chart, png_path)
    return json_path, png_path, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline PPO 2D observation/action/arm coordinate comparison")
    parser.add_argument("snapshot", type=Path, help="pre-action .npz written by eval_PPO_2D.py")
    parser.add_argument("--markers-csv", type=Path,
                        help="CSV columns: camera_i,camera_j,arm_X_mm,arm_Y_mm for the same measured points")
    parser.add_argument("--measured-tip-mm", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="measured blade TCP arm XYZ immediately after lowering, before straight motion")
    parser.add_argument("--height-threshold-m", type=float, default=0.1,
                        help="DEM height above blade Z for a centerline crossing (simulation m; default 0.1)")
    parser.add_argument("--output-prefix", type=Path, help="destination stem for JSON/PNG; defaults to snapshot stem")
    args = parser.parse_args()
    if args.height_threshold_m < 0:
        parser.error("--height-threshold-m must be nonnegative")
    json_path, png_path, report = write_report(
        args.snapshot,
        markers_csv=args.markers_csv,
        measured_tip_mm=tuple(args.measured_tip_mm) if args.measured_tip_mm else None,
        height_threshold_m=args.height_threshold_m,
        output_prefix=args.output_prefix,
    )
    print(f"report: {json_path}")
    print(f"plot:   {png_path}")
    print(f"start arm XYZ [mm]: {report['commanded_blade_tcp_start_arm_XYZ_mm']}")
    print(f"model-aligned vs nominal crop delta [cells]: {report['nominal_minus_model_local_cells']}")
    print(f"height from full DEM: {report['z_lookup_current_m']:.4f} m; height at model-aligned start: {report['z_at_model_aligned_start_m']}")
    print(f"line terrain rise under model-aligned mapping [sim m]: {report['model_line_first_terrain_above_blade_plus_threshold_m']}")
    print(f"line terrain rise under nominal DEM mapping [sim m]: {report['nominal_line_first_terrain_above_blade_plus_threshold_m']}")
    if report["markers"]:
        print(f"measured marker RMS [mm], model-aligned/nominal: {report['marker_rms_model_aligned_mm']:.2f} / {report['marker_rms_nominal_dem_mm']:.2f}")
    if report["measured_blade_tip"]:
        print(f"measured blade position difference [mm]: {report['measured_blade_tip']['measured_minus_command_arm_XYZ_mm']}")


if __name__ == "__main__":
    main()
