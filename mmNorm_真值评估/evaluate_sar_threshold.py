"""Score thresholded released SAR volumes against the same truth as mmNorm."""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from evaluate_sugar_box import OUTPUT, REFERENCE, ROOT, mesh_diameter, read_points
from evaluate_spoon import THRESHOLD_M, evaluate, plt

TRIAL = ROOT / "mmNorm/sample_data/004_sugar_box/robot_collected/0_0_0/exp2"
MODE = "nlos"
SCORE_THRESHOLDS = tuple(i / 20 for i in range(1, 20))


class RadarImageUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            return np.core.multiarray._reconstruct
        if module == "numpy" and name in {"ndarray", "dtype"}:
            return getattr(np, name)
        raise pickle.UnpicklingError(f"Unexpected radar-volume object {module}.{name}")


def load_radar_volume(path):
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            data = {f"{axis}_locs": archive[f"{axis}_locs"] for axis in "xyz"}
            data["image"] = archive["sum_img"]
    else:
        with path.open("rb") as file:
            data = RadarImageUnpickler(file).load()
    axes = tuple(np.asarray(data[f"{axis}_locs"], dtype=float) for axis in "xyz")
    amplitude = np.abs(data["image"])
    if any(axis.ndim != 1 or not np.isfinite(axis).all() for axis in axes):
        raise ValueError(f"Invalid radar axes in {path}")
    if amplitude.shape != tuple(map(len, axes)) or not np.isfinite(amplitude).all():
        raise ValueError(f"Invalid radar volume shape or values in {path}")
    if amplitude.max() <= 0:
        raise ValueError(f"Empty radar signal in {path}")
    return axes, amplitude / amplitude.max()


def threshold_centers(axes, relative_amplitude, threshold):
    indices = np.nonzero(relative_amplitude >= threshold)
    return np.column_stack([axis[index] for axis, index in zip(axes, indices)])


def write_ply(path, points):
    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write(
            f"ply\nformat ascii 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n"
        )
        np.savetxt(file, points, fmt="%.9f")


def plot_comparison(outputs, point_clouds, labels, figure_tools, title):
    sys.path.insert(0, str(figure_tools))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65,
    })
    point_clouds = [points * 1000 for points in point_clouds]
    bounds = np.concatenate(point_clouds)
    low = bounds.min(axis=0) - 5
    high = bounds.max(axis=0) + 5
    fig, grid = plt.subplots(
        2, len(point_clouds), figsize=(7.15, 4.1), sharex=True, sharey="row",
        height_ratios=(high[1] - low[1], high[2] - low[2]),
    )
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.14, top=0.84, wspace=0.18, hspace=0.28)
    fig.suptitle(title, x=0.09, y=0.973, ha="left", fontsize=11, fontweight="bold")
    for column, (points, title, color) in enumerate(zip(point_clouds, labels, ("#5a6672", "#007782", "#a95b36"))):
        for row, vertical in enumerate((1, 2)):
            ax = grid[row, column]
            ax.scatter(points[:, 0], points[:, vertical], s=0.55, alpha=0.48, color=color,
                       linewidths=0, rasterized=True)
            ax.set(xlim=(low[0], high[0]), ylim=(low[vertical], high[vertical]))
            ax.set_aspect("equal", adjustable="box")
            ax.grid(axis="both", color="#e1e5e9", linewidth=0.45)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(title, loc="left", pad=5, fontweight="bold")
            if row == 1:
                ax.set_xlabel("x (mm)")
            if column == 0:
                ax.set_ylabel("y (mm)" if row == 0 else "z (mm)")
    require_matplotlib_panel_alignment(fig, json_out=outputs / "comparison.alignment.json")
    fig.savefig(outputs / "comparison.pdf", dpi=450)
    fig.savefig(outputs / "comparison.svg", dpi=450)
    fig.savefig(outputs / "comparison.png", dpi=300)
    plt.close(fig)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-tools", required=True, type=Path)
    parser.add_argument("--trial", choices=("sugar_box", "spoon", "mug"), default="sugar_box")
    parser.add_argument("--volume", type=Path, help="SAR volume exported from a server normal_data.npz.")
    parser.add_argument("--output", type=Path, help="Directory for comparison figures, point cloud and scores.")
    args = parser.parse_args()
    if args.trial == "sugar_box":
        trial = "004_sugar_box / 0_0_0 / exp2 / nlos"
        title = "Sugar box under occlusion"
        outputs = OUTPUT / "nlos_sar_threshold_pilot"
        image_path = TRIAL / MODE / "processed/radars/77_ghz/processed_image.pkl"
        mmnorm_path = ROOT / "results/sugar_box" / MODE / "reproduced.ply"
        reference = REFERENCE
        diameter = mesh_diameter()
        method = "Threshold the magnitude of the released precomputed MITO 3D SAR image"
    elif args.trial == "spoon":
        trial = "031_spoon / 180_180_180 / exp2 / nlos"
        title = "Spoon under occlusion"
        outputs = OUTPUT.parent / "031_spoon/nlos_sar_threshold_pilot"
        image_path = ROOT / (
            "mmNorm/sample_data/031_spoon/robot_collected/180_180_180/exp2/nlos/processed/"
            "radars/77_ghz/normals/normal_data.npz"
        )
        mmnorm_path = ROOT / "results/nlos/reproduced.ply"
        reference = OUTPUT.parent / "spoon_optical_ycb_reference.ply"
        spoon_scores = json.loads((OUTPUT.parent / "scores.json").read_text(encoding="utf-8"))
        diameter = spoon_scores["reference_diameter_mm"] / 1000
        method = "Threshold the magnitude of the released pre-normal-estimation SAR image (sum_img)"

    else:
        trial = "025_mug / 90_180_230 / exp2 / nlos"
        title = "Mug under occlusion"
        outputs = OUTPUT.parent / "025_mug/nlos_sar_threshold_pilot"
        if args.volume is None:
            parser.error("--trial mug requires --volume from the server run.")
        image_path = args.volume
        mmnorm_path = ROOT / "results/mug/nlos/reproduced.ply"
        reference = OUTPUT.parent / "025_mug/mug_optical_reference.ply"
        mug_scores = json.loads((reference.parent / "scores_nlos.json").read_text(encoding="utf-8"))
        diameter = mug_scores["object_diameter_mm"] / 1000
        method = "Threshold the magnitude of the pre-normal-estimation SAR image"

    if args.volume is not None:
        image_path = args.volume.resolve()
        method = "Threshold the magnitude of the pre-normal-estimation SAR image (sum_img)"
    if args.output is not None:
        outputs = args.output.resolve()

    outputs.mkdir(parents=True, exist_ok=True)
    axes, relative_amplitude = load_radar_volume(image_path)
    truth = read_points(reference)
    mmnorm = read_points(mmnorm_path)
    display_threshold = 0.50
    threshold_scores = []
    for threshold in SCORE_THRESHOLDS:
        points = threshold_centers(axes, relative_amplitude, threshold)
        threshold_scores.append({
            "relative_amplitude_threshold": threshold,
            **evaluate(points, truth, diameter),
        })
    display_points = threshold_centers(axes, relative_amplitude, display_threshold)
    report = {
        "trial": trial,
        "method": method,
        "scope": "Single-trial pilot. The paper's cross-object backprojection threshold and exact baseline settings were not verified.",
        "voxel_selection": "abs(image) >= threshold * max(abs(image)); voxel center, without additional crop",
        "figure": "The fixed 0.50 amplitude threshold was specified before scoring. Original radar coordinates are plotted.",
        "sources": {
            label: {"file": (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(), "sha256": sha256(path)}
            for label, path in (("sar_volume", image_path), ("mmnorm", mmnorm_path), ("optical_truth", reference))
        },
        "volume_shape_x_y_z": relative_amplitude.shape,
        "voxel_spacing_xyz_mm": [float(np.median(np.diff(axis))) * 1000 for axis in axes],
        "truth_points": len(truth),
        "object_diameter_mm": diameter * 1000,
        "fscore_threshold_mm": THRESHOLD_M * 1000,
        "mmnorm": evaluate(mmnorm, truth, diameter),
        "fixed_threshold_result": next(row for row in threshold_scores if row["relative_amplitude_threshold"] == display_threshold),
        "threshold_sensitivity": threshold_scores,
    }
    write_ply(outputs / "threshold_050.ply", display_points)
    (outputs / "scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    labels = ("Optical reference", "mmNorm", f"SAR threshold ({display_threshold:.0%})")
    plot_comparison(outputs, [truth, mmnorm, display_points], labels, args.figure_tools, title)
    print(json.dumps({
        "mmnorm": report["mmnorm"],
        "fixed_threshold_result": report["fixed_threshold_result"],
        "threshold_range_fscore": [min(row["shape_fscore_15mm"] for row in threshold_scores), max(row["shape_fscore_15mm"] for row in threshold_scores)],
    }, indent=2))


if __name__ == "__main__":
    main()
