"""Compare both mmNorm sugar-box reconstructions with the same LOS RGB-D reference."""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

from evaluate_spoon import THRESHOLD_M, evaluate, plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "004_sugar_box"
REFERENCE = OUTPUT / "sugar_box_optical_reference.ply"
MESH = ROOT / "mmNorm/sample_data/004_sugar_box/uniform_10000.stl"
MODES = ("los", "nlos")
COLORS = {"reference": "#245b92", "reconstruction": "#cf5e2e"}


def read_points(path):
    with path.open(encoding="ascii") as file:
        header = [next(file).strip() for _ in range(7)]
        points = np.loadtxt(file)
    if (
        header[:2] != ["ply", "format ascii 1.0"]
        or not len(points)
        or points.shape != (int(header[2].split()[-1]), 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"Invalid point cloud in {path}")
    return points


def mesh_diameter():
    contents = MESH.read_bytes()
    triangle_type = np.dtype([
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")
    ])
    triangles = np.frombuffer(contents, dtype=triangle_type, offset=84)
    count = int.from_bytes(contents[80:84], "little")
    if len(triangles) != count:
        raise ValueError(f"Invalid binary STL in {MESH}")
    vertices = np.unique(triangles["vertices"].reshape(-1, 3), axis=0)
    hull_points = vertices[ConvexHull(vertices).vertices]
    return float(pdist(hull_points).max())


def plot_results(truth, reconstructions):
    truth_mm = 1000 * truth
    reconstruction_mm = {mode: 1000 * points for mode, points in reconstructions.items()}
    bounds = np.concatenate([truth_mm, *reconstruction_mm.values()])
    low, high = bounds.min(axis=0), bounds.max(axis=0)

    fig, axes = plt.subplots(
        2, 2, figsize=(9, 8.3), layout="constrained", height_ratios=(2.1, 1)
    )
    for column, mode in enumerate(MODES):
        estimate = reconstruction_mm[mode]
        for row, (horizontal, vertical, view) in enumerate(((0, 1, "top"), (1, 2, "side"))):
            ax = axes[row, column]
            ax.scatter(
                truth_mm[:, horizontal], truth_mm[:, vertical],
                s=3.5, color=COLORS["reference"], alpha=0.55, linewidths=0
            )
            ax.scatter(
                estimate[:, horizontal], estimate[:, vertical],
                s=2.7, color=COLORS["reconstruction"], alpha=0.40, linewidths=0
            )
            ax.set(
                xlim=(low[horizontal] - 4, high[horizontal] + 4),
                ylim=(low[vertical] - 4, high[vertical] + 4),
                xlabel=f"Radar {'xyz'[horizontal]} (mm)",
                ylabel=f"Radar {'xyz'[vertical]} (mm)",
                title=f"{mode.upper()} — {view} view",
            )
            if row == 0:
                ax.set_aspect("equal")
            ax.grid(alpha=.18)

    handles = [
        Line2D([], [], marker="o", linestyle="none", color=COLORS["reference"], label="RGB-D reference"),
        Line2D([], [], marker="o", linestyle="none", color=COLORS["reconstruction"], label="mmNorm reconstruction"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(OUTPUT / "sugar_box_comparison.png", dpi=180)
    plt.close(fig)


def main():
    source = {
        mode: ROOT / "results" / "sugar_box" / mode / "reproduced.ply"
        for mode in MODES
    }
    truth = read_points(REFERENCE)
    diameter = mesh_diameter()
    reconstructions = {mode: read_points(path) for mode, path in source.items()}
    report = {
        "trial": "004_sugar_box / 0_0_0 / exp2",
        "reference": REFERENCE.relative_to(ROOT).as_posix(),
        "reference_points": len(truth),
        "reference_basis": "Author-provided object mask and measured LOS depth in the MITO Exp 2 radar frame",
        "object_diameter_mm_from_mito_mesh": 1000 * diameter,
        "fscore_threshold_mm": 1000 * THRESHOLD_M,
        "scoring": "Separate vertical P80 position error, then remove only that signed vertical shift for shape F-score. Point errors and plots use the original coordinates.",
        "paper": "https://laura-dodds.github.io/papers/mmNorm.pdf#page=8",
        "scores": {mode: evaluate(points, truth, diameter) for mode, points in reconstructions.items()},
    }
    plot_results(truth, reconstructions)
    result = json.dumps(report, indent=2)
    (OUTPUT / "scores.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
