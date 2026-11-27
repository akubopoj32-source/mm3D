"""Build the mug's independent optical reference from its original LOS RGB-D frame."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

from evaluate_spoon import CameraReader, camera_to_radar, deproject
from evaluate_sar_threshold import write_ply

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "mmNorm/sample_data/025_mug/robot_collected/90_180_230/exp2"
OUTPUT = Path(__file__).resolve().parent / "025_mug"
RGB_ROI = np.s_[209:306, 295:425]
FOAM_ROI = np.s_[180:202, 300:403]
RED_EXCESS = 18
FOAM_CLEARANCE_MM = 12


def main():
    (source,) = (TRIAL / "los/unprocessed/camera").glob("*_camera.pkl")
    with source.open("rb") as stream:
        data = CameraReader(stream).load()
    rgb, depth = data["rgb"], data["depth"]
    if rgb.shape != (480, 640, 3) or depth.shape != (480, 640):
        raise ValueError("Unexpected RGB-D dimensions")

    red, green, blue = np.moveaxis(rgb, -1, 0)
    red_excess = red - np.maximum(green, blue)
    foreground = np.zeros(depth.shape, dtype=bool)
    foreground[RGB_ROI] = red_excess[RGB_ROI] > RED_EXCESS
    components, count = label(foreground)
    if count == 0:
        raise ValueError("No red mug foreground")
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    mask = components == sizes.argmax()
    valid_depth = np.isfinite(depth) & (depth > 0)
    foam_depths = depth[FOAM_ROI][valid_depth[FOAM_ROI]]
    if not len(foam_depths):
        raise ValueError("No valid depth in foam support")
    foam_depth_mm = float(np.median(foam_depths))
    foreground_depth = depth < foam_depth_mm - FOAM_CLEARANCE_MM
    accepted = mask & valid_depth & foreground_depth
    row, column = np.where(accepted)
    if not len(row):
        raise ValueError("No valid 3D mug points")
    optical_points = camera_to_radar(deproject(column, row, depth[accepted] / 1000.0))

    OUTPUT.mkdir(exist_ok=True)
    write_ply(OUTPUT / "mug_optical_reference.ply", optical_points)
    Image.fromarray(rgb.astype(np.uint8)).save(OUTPUT / "los_rgb.png")
    Image.fromarray(255 * accepted.astype(np.uint8)).save(OUTPUT / "los_reference_mask.png")
    report = {
        "trial": "025_mug / 90_180_230 / exp2",
        "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reference_basis": "Measured LOS depth with an independent RGB foreground mask. No author mask was present in the archive for this trial.",
        "mask_method": "Largest 4-connected red-dominant region. Retain valid depth foreground above the foam support; handle hole is not filled.",
        "rgb_roi_xyxy_exclusive": [295, 209, 425, 306],
        "foam_roi_xyxy_exclusive": [300, 180, 403, 202],
        "minimum_red_excess_exclusive": RED_EXCESS,
        "foam_median_depth_mm": foam_depth_mm,
        "foam_clearance_mm": FOAM_CLEARANCE_MM,
        "rgb_mask_pixels": int(mask.sum()),
        "invalid_depth_removed": int((mask & ~valid_depth).sum()),
        "near_foam_depth_removed": int((mask & valid_depth & ~foreground_depth).sum()),
        "reference_points": len(optical_points),
        "bounds_xyz_mm": np.column_stack((optical_points.min(axis=0), optical_points.max(axis=0))).tolist(),
    }
    report["bounds_xyz_mm"] = (np.asarray(report["bounds_xyz_mm"]) * 1000).tolist()
    (OUTPUT / "optical_reference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


