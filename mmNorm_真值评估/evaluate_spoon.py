"""Score mmNorm spoon point clouds against an independently fitted YCB upper surface."""
import json
import pickle
from importlib import import_module
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAMERA = (
    ROOT / "mmNorm/sample_data/031_spoon/robot_collected/180_180_180/exp2"
    / "los/unprocessed/camera/continuous_experiment_1724806225_camera.pkl"
)
FX, FY, CX, CY = 618.1739501953125, 617.7586059570312, 321.27392578125, 241.05874633789062
# Manually traced on the RGB image alone, in zero-based (column, row) pixels.
OUTLINE = np.array([
    (273, 234), (275, 230), (280, 228), (336, 227), (377, 228),
    (393, 226), (402, 222), (411, 218), (425, 215), (440, 215),
    (450, 219), (456, 224), (457, 230), (453, 237), (445, 244),
    (432, 249), (420, 252), (409, 254), (404, 250), (399, 243),
    (393, 240), (376, 240), (343, 242), (280, 245), (275, 243),
], dtype=np.int32)
THRESHOLD_M = 0.015


class CameraReader(pickle.Unpickler):
    """Allow the NumPy constructors used by the released camera file."""

    def find_class(self, module, name):
        allowed = {
            "numpy": {"ndarray", "dtype"},
            "numpy.core.multiarray": {"_reconstruct", "scalar"},
            "numpy._core.multiarray": {"_reconstruct", "scalar"},
            "numpy.core.numeric": {"_frombuffer"},
            "numpy._core.numeric": {"_frombuffer"},
        }
        if name not in allowed.get(module, set()):
            raise pickle.UnpicklingError(f"Unexpected class {module}.{name}")
        return getattr(import_module(module), name)


def deproject(x, y, depth_m):
    # Use the one-based pixel convention in the dataset's convert_depth_to_xyz.
    return np.column_stack(((x + 1 - CX) * depth_m / FX, (y + 1 - CY) * depth_m / FY, depth_m))


def camera_data():
    with CAMERA.open("rb") as f:
        camera = CameraReader(f).load()
    depth = camera["depth"].astype(np.float64) / 1000
    rgb = np.asarray(Image.open(CAMERA.with_name(CAMERA.stem + "_RGB.png")).convert("RGB"))
    mask = np.zeros(depth.shape, dtype=np.uint8)
    cv2.fillPoly(mask, [OUTLINE], 1)
    y, x = np.indices(depth.shape)
    reliable_handle = (
        (mask > 0) & (x >= 285) & (x <= 370) & (y >= 231) & (y <= 240)
        & (depth >= 0.645) & (depth <= 0.669)
    )
    foam = (
        (x >= 282) & (x <= 418) & (((y >= 165) & (y <= 208)) | ((y >= 268) & (y <= 307)))
        & (depth > 0.650) & (depth < 0.675)
    )
    foam_points = deproject(x[foam], y[foam], depth[foam])
    center = np.median(foam_points, axis=0)
    _, _, vh = np.linalg.svd(foam_points - center, full_matrices=False)
    normal = vh[-1]
    if normal[2] > 0:
        normal = -normal
    length_axis = np.array([1.0, 0.0, 0.0])
    length_axis -= (length_axis @ normal) * normal
    length_axis /= np.linalg.norm(length_axis)
    across_axis = np.cross(normal, length_axis)
    basis = np.column_stack((length_axis, across_axis, normal))
    return rgb, depth, mask.astype(bool), reliable_handle, center, basis


def load_mesh():
    stl = (HERE / "031_spoon_google_16k.stl").read_bytes()
    dtype = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2")])
    faces = np.frombuffer(stl, dtype=dtype, offset=84)["vertices"].astype(float)
    vertices = np.unique(faces.reshape(-1, 3), axis=0)
    # Orient the long axis from the narrow handle toward the wide bowl.
    _, _, vh = np.linalg.svd(vertices[:, :2] - vertices[:, :2].mean(axis=0), full_matrices=False)
    long_axis = np.r_[-vh[0] if vh[0, 0] > 0 else vh[0], 0.0]
    up = np.array([0.0, 0.0, 1.0])
    rotation = np.column_stack((long_axis, np.cross(up, long_axis), up))
    aligned = faces @ rotation
    flat = aligned.reshape(-1, 3)
    mid = (flat.min(axis=0) + flat.max(axis=0)) / 2
    mid[2] = 0.0
    aligned -= mid
    hull = ConvexHull(vertices)
    diameter_m = float(pdist(vertices[hull.vertices]).max())
    return aligned, diameter_m


def sample_mesh(faces, n, seed):
    rng = np.random.default_rng(seed)
    a, b, c = faces.transpose((1, 0, 2))
    weights = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    idx = rng.choice(len(weights), n, p=weights / weights.sum())
    uv = rng.uniform(size=(n, 2))
    uv[uv.sum(axis=1) > 1] = 1 - uv[uv.sum(axis=1) > 1]
    return a[idx] + uv[:, :1] * (b[idx] - a[idx]) + uv[:, 1:] * (c[idx] - a[idx])


def pose_mesh(points, params, center, basis):
    dx, dy, yaw, dz = params
    s, c = np.sin(yaw), np.cos(yaw)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (points @ rotation.T + [dx, dy, dz]) @ basis.T + center


def project(points, shape):
    x = np.rint(FX * points[:, 0] / points[:, 2] + CX - 1).astype(int)
    y = np.rint(FY * points[:, 1] / points[:, 2] + CY - 1).astype(int)
    valid = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
    depth = np.full(shape, np.inf)
    np.minimum.at(depth, (y[valid], x[valid]), points[valid, 2])
    return depth


def fit_mesh(points, depth, mask, reliable, center, basis):
    pix_y, pix_x = np.nonzero(mask)
    pixel_center = ((pix_x.min() + pix_x.max()) / 2, (pix_y.min() + pix_y.max()) / 2)
    rough_xy = (deproject(*pixel_center, center[2]) - center) @ basis
    start = np.array([*rough_xy[0, :2], 0.0, 0.0])
    bounds = [
        (start[0] - 0.016, start[0] + 0.016),
        (start[1] - 0.014, start[1] + 0.014),
        (-np.deg2rad(9), np.deg2rad(9)),
        (-0.004, 0.004),
    ]
    kernel = np.ones((3, 3), np.uint8)

    def residuals(params):
        raster = project(pose_mesh(points, params, center, basis), mask.shape)
        filled = cv2.morphologyEx(np.isfinite(raster).astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
        union = np.count_nonzero(mask | filled)
        iou = np.count_nonzero(mask & filled) / union
        valid = reliable & np.isfinite(raster)
        handle_error = np.median(np.abs(depth[valid] - raster[valid])) if valid.any() else 0.03
        return iou, handle_error, raster, filled

    def loss(params):
        iou, error, _, _ = residuals(params)
        return 1.0 - iou + 14.0 * error + 12.0 * abs(params[3])

    candidates = []
    for yaw in np.deg2rad([-3, 0, 3]):
        seed = start.copy()
        seed[2] = yaw
        result = minimize(loss, seed, method="Powell", bounds=bounds, options={"maxiter": 18, "xtol": 1e-5})
        candidates.append(result)
    selected = min(candidates, key=lambda result: result.fun)
    iou, error, raster, fitted_mask = residuals(selected.x)
    return selected.x, iou, error, raster, fitted_mask, float(selected.fun)


def camera_to_radar(points):
    # MITO's Experiment 2 transform, including its published XY corrections.
    pose = np.array([
        [0.99948083, -0.00142446, -0.03218756, 0.58516503 - 0.005],
        [-0.0013166, -0.99999345, 0.00337192, -0.00280226 + 0.01],
        [-0.03219215, -0.00332779, -0.99947616, 0.4604748],
    ])
    return points @ pose[:, :3].T + pose[:, 3] - [0.42, -0.23, 0.23]


def upper_surface(points):
    # Retain the highest surface sample in each 1 mm horizontal grid cell.
    xy = np.floor(points[:, :2] / 0.001).astype(int)
    order = np.argsort(-points[:, 2])
    _, unique = np.unique(xy[order], axis=0, return_index=True)
    return points[order[unique]]


def evaluate(points, truth, diameter):
    signed_shift = np.percentile(truth[:, 2], 80) - np.percentile(points[:, 2], 80)
    distances = cKDTree(truth).query(points)[0]
    shifted = points + [0, 0, signed_shift]
    precision = float(np.mean(cKDTree(truth).query(shifted)[0] < THRESHOLD_M))
    recall = float(np.mean(cKDTree(shifted).query(truth)[0] < THRESHOLD_M))
    return {
        "reconstructed_points": len(points),
        "vertical_position_error_mm": float(1000 * abs(signed_shift)),
        "vertical_shape_compensation_mm": float(1000 * signed_shift),
        "shape_precision_15mm": precision, "shape_recall_15mm": recall,
        "shape_fscore_15mm": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "median_point_error_mm_without_correction": float(1000 * np.median(distances)),
        "p90_point_error_mm_without_correction": float(1000 * np.percentile(distances, 90)),
        "points_with_error_under_5_percent_diameter": float(np.mean(distances / diameter < 0.05)),
    }


def save_chart(rgb, mask, fit, depth, raster, handle, truth, reconstructions):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.5), layout="constrained")
    xlo, xhi, ylo, yhi = 255, 480, 197, 276
    axes[0, 0].imshow(rgb)
    axes[0, 0].contour(mask, levels=[0.5], colors=["#55ccff"], linewidths=1)
    axes[0, 0].contour(fit, levels=[0.5], colors=["#f1ab27"], linewidths=1)
    axes[0, 0].set(xlim=(xlo,xhi), ylim=(yhi,ylo), title="Camera RGB and projected mesh")
    axes[0, 0].axis("off")
    data = np.full_like(depth, np.nan)
    valid = handle & np.isfinite(raster)
    data[valid] = 1000 * (raster[valid] - depth[valid])
    im = axes[1, 0].imshow(data, cmap="coolwarm", vmin=-12, vmax=12)
    axes[1, 0].set(xlim=(xlo,xhi), ylim=(yhi,ylo), title="Reliable handle depth residual")
    axes[1, 0].axis("off")
    fig.colorbar(im, ax=axes[1,0], shrink=0.65, label="mesh - camera (mm)")
    for i, (mode, points) in enumerate(reconstructions.items(), 1):
        for row, (other, label) in enumerate(((1,"y"), (2,"z"))):
            ax = axes[row, i]
            ax.scatter(1000 * truth[:,0], 1000 * truth[:,other], s=4, color="#26578c", label="Optical/YCB reference")
            ax.scatter(1000 * points[:,0], 1000 * points[:,other], s=3, color="#e07731", alpha=.45, label="mmNorm")
            ax.set(aspect="equal", xlabel="Radar x (mm)", ylabel=f"Radar {label} (mm)", title=f"{mode.upper()} — {'top' if row == 0 else 'side'} view")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(HERE / "spoon_comparison.png", dpi=200)
    plt.close(fig)


def write_ply(points, path):
    with path.open("w", encoding="ascii") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, points, fmt="%.8g")


def main():
    rgb, depth, mask, handle, center, basis = camera_data()
    canonical_faces, diameter = load_mesh()
    # Canonical YCB 031_spoon STL has its convex bowl back facing +z (upside down).
    # In the paired LOS RGB image the spoon rests concave-side up, which corresponds
    # to mesh_z_down (sign = -1). Fit both orientations for diagnostics, but enforce
    # the physically verified concave-up orientation for the reference point cloud.
    candidates = []
    for name, sign in (("mesh_z_up", 1), ("mesh_z_down", -1)):
        faces = canonical_faces * [1, sign, sign]
        faces[:, :, 2] -= faces[:, :, 2].min()
        fit_samples = sample_mesh(faces, n=120_000, seed=31)
        fit = fit_mesh(fit_samples, depth, mask, handle, center, basis)
        candidates.append((name, faces, fit))
    orientation, faces, fit = next(item for item in candidates if item[0] == "mesh_z_down")
    params, iou, handle_error, raster, fit_mask, _ = fit
    dense = sample_mesh(faces, n=500_000, seed=32)
    truth = upper_surface(camera_to_radar(pose_mesh(dense, params, center, basis)))
    reconstructions = {
        mode: np.loadtxt(ROOT / "results" / mode / "reproduced.ply", skiprows=7)
        for mode in ("los", "nlos")
    }
    assert all(len(p) and np.isfinite(p).all() for p in [truth, *reconstructions.values()])
    scores = {
        "trial": "031_spoon / 180_180_180 / exp2",
        "reference": "YCB Google 16k mesh fitted to paired LOS RGB silhouette, handle depth and support plane",
        "reference_sources": {
            "mesh": "https://ycb-benchmarks.s3.amazonaws.com/data/google/031_spoon_google_16k.tgz",
            "transform": "https://github.com/signalkinetics/MITO_Codebase/blob/main/src/segmentation/evaluate_segmentation.py",
            "metrics": "https://laura-dodds.github.io/papers/mmNorm.pdf#page=8",
        },
        "known_difference_from_paper": "Independent approximate fit. The authors' ICP transform was not present in the local sample.",
        "reference_diameter_mm": 1000 * diameter,
        "reference_points": len(truth),
        "silhouette_iou": iou,
        "median_absolute_handle_depth_residual_mm": 1000 * handle_error,
        "selected_orientation": orientation,
        "orientation_selection_note": (
            "Enforced concave-up (mesh_z_down) verified against the LOS RGB image and "
            "canonical STL geometry (mesh_z_up is inverted with bowl convex-up)."
        ),
        "camera_only_orientation_fit": {
            name: {"silhouette_iou": f[1], "median_handle_depth_residual_mm": 1000 * f[2], "loss": f[-1]}
            for name, _, f in candidates
        },
        "mesh_fit_offset_xy_m_yaw_rad_height_m": params.tolist(),
        "scores": {mode: evaluate(points, truth, diameter) for mode, points in reconstructions.items()},
    }
    write_ply(truth, HERE / "spoon_optical_ycb_reference.ply")
    save_chart(rgb, mask, fit_mask, depth, raster, handle, truth, reconstructions)
    output = json.dumps(scores, indent=2)
    (HERE / "scores.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
