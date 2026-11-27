"""Evaluate complete meshes with the GeRaF paper point counts and F1 thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=(1, 2), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, help="Declared prediction-to-reference rigid 4x4 transform as JSON.")
    parser.add_argument("--crop-bounds", type=float, nargs=6,
                        help="Fixed reference-frame object ROI, xmin xmax ymin ymax zmin zmax, in metres.")
    args = parser.parse_args()
    count, threshold = (5000, 0.01) if args.version == 1 else (10000, 0.015)
    meshes = [trimesh.load_mesh(path, process=False) for path in (args.prediction, args.reference)]
    if any(not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces) for mesh in meshes):
        parser.error("Both inputs must be triangle meshes for uniform surface sampling.")
    transform = np.eye(4)
    if args.alignment:
        transform = np.asarray(json.loads(args.alignment.read_text()), dtype=float)
        np.testing.assert_allclose(transform.shape, (4, 4))
        np.testing.assert_allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
        rotation = transform[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    meshes[0].apply_transform(transform)
    if args.crop_bounds:
        bounds = np.asarray(args.crop_bounds).reshape(3, 2)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0]):
            parser.error("Crop bounds must be finite with min less than max.")
        for index, mesh in enumerate(meshes):
            clipped = mesh
            for dimension, (lower, upper) in enumerate(bounds):
                normal = np.eye(3)[dimension]
                clipped = clipped.slice_plane(normal * lower, normal, cap=False)
                clipped = clipped.slice_plane(normal * upper, -normal, cap=False)
            if not len(clipped.faces):
                parser.error("The fixed object crop leaves an empty mesh.")
            meshes[index] = clipped
    predicted, truth = [trimesh.sample.sample_surface(mesh, count, seed=42)[0] for mesh in meshes]
    forward = cKDTree(truth).query(predicted)[0]
    backward = cKDTree(predicted).query(truth)[0]
    precision, recall = float((forward < threshold).mean()), float((backward < threshold).mean())
    squared_sum = float(np.mean(forward ** 2) + np.mean(backward ** 2))
    report = dict(
        version=args.version, points_per_mesh=count, threshold_m=threshold, seed=42,
        prediction=str(args.prediction.resolve()), reference=str(args.reference.resolve()),
        alignment_transform=transform.tolist(), alignment_supplied=bool(args.alignment),
        fixed_crop_bounds_m=args.crop_bounds, cropped_triangle_count=[len(mesh.faces) for mesh in meshes],
        precision=precision, recall=recall, fscore=2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        chamfer_squared_sum_m2=squared_sum, chamfer_squared_sum_mm2=squared_sum * 1e6,
        chamfer_squared_mean_mm2=squared_sum * 5e5,
        bidirectional_mean_mm=float((forward.mean() + backward.mean()) * 500),
        distance_units="Input coordinates in metres. Squared Chamfer has area units.",
        protocol_scope="Point counts and threshold match the paper. Dataset, crop and alignment require verification.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
