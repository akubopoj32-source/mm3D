"""Export the MITO 004_sugar_box Exp 2 LOS RGB-D reference in radar coordinates."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

from evaluate_spoon import CameraReader, camera_to_radar, deproject, plt, write_ply

ROOT = Path(__file__).resolve().parent.parent
TRIAL = ROOT / "mmNorm/sample_data/004_sugar_box/robot_collected/0_0_0/exp2"
CAMERA = TRIAL / "los/unprocessed/camera/continuous_experiment_1725070177_camera.pkl"
MASK = TRIAL / "los/processed/camera/camera_masks.pkl"
OUTPUT = Path(__file__).resolve().parent / "004_sugar_box"


def read_camera_file(path):
    with path.open("rb") as stream:
        return CameraReader(stream).load()


def radar_grid_checks(points):
    checks = {}
    keys = ("x_locs", "y_locs", "z_locs")
    for mode in ("los", "nlos"):
        image_path = TRIAL / mode / "processed/radars/77_ghz/processed_image.pkl"
        radar = read_camera_file(image_path)
        bounds = np.array([[radar[key].min(), radar[key].max()] for key in keys])
        inside = ((points >= bounds[:, 0]) & (points <= bounds[:, 1])).all(axis=1)
        peak_index = np.unravel_index(np.abs(radar["image"]).argmax(), radar["image"].shape)
        peak = np.array([radar[key][i] for key, i in zip(keys, peak_index, strict=True)])
        checks[mode] = {
            "radar_grid_bounds_mm": (1000 * bounds).tolist(),
            "reference_points_inside_grid": int(inside.sum()),
            "radar_amplitude_peak_mm": (1000 * peak).tolist(),
        }
        assert inside.all(), f"Reference extends outside the {mode} radar grid"
    return checks


def make_plot(raw_rgb, raw_depth, mask, valid, points, grid_checks):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    rows, cols = np.where(mask)
    crop = (cols.min() - 18, cols.max() + 18, rows.max() + 15, rows.min() - 15)

    axes[0, 0].imshow(raw_rgb)
    axes[0, 0].contour(mask, levels=[0.5], colors=["#00d5ee"], linewidths=1.3)
    axes[0, 0].axis(crop)
    axes[0, 0].set_title("LOS RGB and author-provided mask")
    axes[0, 0].set_axis_off()

    display_depth = np.where(valid, raw_depth, np.nan)
    depth = axes[0, 1].imshow(display_depth, vmin=np.min(raw_depth[valid]), vmax=np.max(raw_depth[valid]))
    axes[0, 1].contour(mask, levels=[0.5], colors=["#536c96"], linewidths=.65)
    missing_y, missing_x = np.where(mask & ~valid)
    axes[0, 1].scatter(missing_x, missing_y, color="#ef5737", s=8, linewidths=0, label="Missing depth")
    axes[0, 1].axis(crop)
    axes[0, 1].set_title("Measured depth inside the mask")
    axes[0, 1].set_axis_off()
    axes[0, 1].legend(loc="lower center", frameon=False, fontsize=8)
    fig.colorbar(depth, ax=axes[0, 1], shrink=0.7, label="Camera depth (mm)")

    xy = axes[1, 0]
    coords = 1000 * points
    xyz = xy.scatter(coords[:, 0], coords[:, 1], c=coords[:, 2], s=2, cmap="viridis", linewidths=0)
    for mode, color in (("los", "#e95445"), ("nlos", "#356ae0")):
        x, y, _ = grid_checks[mode]["radar_amplitude_peak_mm"]
        xy.scatter(x, y, color=color, marker="x", s=52, label=f"{mode.upper()} SAR peak")
    xy.legend(loc="best", frameon=True, fontsize=8)
    xy.set(aspect="equal", xlabel="Radar x (mm)", ylabel="Radar y (mm)", title="Reference in radar coordinates (top)")
    fig.colorbar(xyz, ax=xy, shrink=0.66, label="Radar z (mm)")

    yz = axes[1, 1]
    yz.scatter(coords[:, 1], coords[:, 2], s=2, color="#358176", linewidths=0, alpha=.25)
    yz.set(xlabel="Radar y (mm)", ylabel="Radar z (mm)", title="Reference in radar coordinates (side)")
    yz.grid(alpha=.22)

    fig.savefig(OUTPUT / "depth_reference_check.png", dpi=180)
    plt.close(fig)


def main():
    camera = read_camera_file(CAMERA)
    mask_data = read_camera_file(MASK)
    np.testing.assert_array_equal(camera["pose"], mask_data["pose"])

    raw_depth = np.asarray(camera["depth"], dtype=np.float64)
    mask = np.asarray(mask_data["rgbd_mask"][0], dtype=bool)
    assert raw_depth.shape == mask.shape == (480, 640)
    valid = mask & np.isfinite(raw_depth) & (raw_depth > 0)
    rows, cols = np.where(valid)
    points_camera = deproject(cols, rows, raw_depth[valid] / 1000)
    np.testing.assert_allclose(points_camera, mask_data["masked_xyz"][valid], rtol=0, atol=1e-6)
    points_radar = camera_to_radar(points_camera)

    missing, _ = label(mask & ~valid)
    hole_sizes = np.bincount(missing.ravel())[1:]

    interior = binary_erosion(mask, iterations=5) & valid
    inner_rows, inner_cols = np.where(interior)
    inner_points = deproject(inner_cols, inner_rows, raw_depth[interior] / 1000)
    _, _, basis = np.linalg.svd(inner_points - np.median(inner_points, axis=0), full_matrices=False)
    signed_heights = inner_points @ basis[-1]
    plane_residual = np.abs(signed_heights - np.median(signed_heights))
    grid_checks = radar_grid_checks(points_radar)

    report = {
        "trial": "004_sugar_box / 0_0_0 / exp2",
        "input_camera": CAMERA.relative_to(ROOT).as_posix(),
        "author_mask": MASK.relative_to(ROOT).as_posix(),
        "coordinate_frame": "MITO Experiment 2 radar frame, metres",
        "pose_matches_author_mask": True,
        "mask_pixels": int(mask.sum()),
        "valid_measured_depth_points": int(valid.sum()),
        "valid_depth_fraction_in_mask": float(valid.sum() / mask.sum()),
        "missing_pixels_in_mask": int(mask.sum() - valid.sum()),
        "largest_missing_component_pixels": int(hole_sizes.max()) if hole_sizes.size else 0,
        "valid_depth_min_max_mm": [float(raw_depth[valid].min()), float(raw_depth[valid].max())],
        "interior_plane_abs_residual_median_p95_mm": (1000 * np.percentile(plane_residual, [50, 95])).tolist(),
        "radar_frame_bounds_mm": np.column_stack((1000 * points_radar.min(0), 1000 * points_radar.max(0))).tolist(),
        "radar_grid_check": grid_checks,
        "reference_construction": "Author mask and valid measured depth pixels. No depth inpainting or plane fitting to exported points.",
        "calibration_source": "https://github.com/signalkinetics/MITO_Codebase/blob/main/src/segmentation/evaluate_segmentation.py",
    }

    OUTPUT.mkdir(exist_ok=True)
    write_ply(points_radar, OUTPUT / "sugar_box_optical_reference.ply")
    with Image.open(CAMERA.with_name(CAMERA.stem + "_RGB.png")) as source:
        rgb = np.asarray(source.convert("RGB"))
    make_plot(rgb, raw_depth, mask, valid, points_radar, grid_checks)
    result = json.dumps(report, indent=2)
    (OUTPUT / "depth_reference_check.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
