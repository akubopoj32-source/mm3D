"""Measure whether a translated inner sphere remains localizable after matching."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from synthetic_rf_experiment import (
    base_matched_filter, grid_num, lensless_ray_tracer, sphere_directions,
)


def trace_surface(center, radius, weight, directions, tx, rx, radar_cfg):
    device = tx.device
    normals = torch.as_tensor(directions, dtype=torch.float32, device=device)
    points = torch.as_tensor(center + radius * directions, dtype=torch.float32, device=device)
    weights = torch.full((len(tx), len(points)), weight, device=device)
    return lensless_ray_tracer(normals, weights, points, tx, rx, radar_cfg)


def image_components(echoes, tx, rx, voxels, grid_shape, radar_cfg):
    fields = []
    for real, imag in echoes:
        chunks = []
        for points in voxels.split(8192):
            image_r, image_i = base_matched_filter(real, imag, tx, rx, points, radar_cfg)
            chunks.append(torch.complex(image_r, image_i).cpu().numpy())
        fields.append(np.concatenate(chunks).reshape(grid_shape))
    outer, first, moved = fields
    scale = radar_cfg["trans_power"] * radar_cfg["sub_adc"]
    return {key: scale * np.abs(field) for key, field in {
        "outer": outer, "inner_a": first, "inner_b": moved,
        "both_a": outer + first, "both_b": outer + moved,
    }.items()}


def position_metrics(values, coordinates, center, other_center, inner_radius, interior):
    target_region = np.linalg.norm(coordinates - center, axis=-1) <= inner_radius
    other_region = np.linalg.norm(coordinates - other_center, axis=-1) <= inner_radius
    assert target_region.any() and other_region.any() and not (target_region & other_region).any()
    candidates = coordinates[interior]
    intensity = values[interior]
    peak = candidates[intensity.argmax()]
    top = intensity >= np.quantile(intensity, 0.9)
    centroid = np.average(candidates[top], axis=0, weights=intensity[top])
    target_mean = values[target_region].mean()
    other_mean = values[other_region].mean()
    background_mean = values[interior & ~target_region].mean()
    return dict(
        peak_mm=(1000 * peak).tolist(),
        peak_to_true_center_mm=float(1000 * np.linalg.norm(peak - center)),
        peak_in_true_sphere=bool(np.linalg.norm(peak - center) <= inner_radius),
        top10_percent_weighted_center_mm=(1000 * centroid).tolist(),
        top10_percent_center_error_mm=float(1000 * np.linalg.norm(centroid - center)),
        true_region_mean=float(target_mean),
        other_region_mean=float(other_mean),
        true_to_other_ratio=float(target_mean / other_mean),
        true_to_interior_background_ratio=float(target_mean / background_mean),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed GeRaF shell experiment.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--moved-center-mm", type=float, nargs=3, default=[-22, 16, 7])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the GeRaF operators.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory.")
    source = json.loads((args.run / "experiment_report.json").read_text(encoding="utf-8"))
    inner = source["inner_target"]
    center_a = np.asarray(inner["center_m"])
    center_b = np.asarray(args.moved_center_mm) / 1000
    outer_center = np.asarray(source["target_center_m"])
    outer_radius = source["target_radius_m"]
    inner_radius = inner["radius_m"]
    interior_radius = outer_radius - inner["separation_margin_m"]
    if np.linalg.norm(center_a - center_b) <= 2 * inner_radius:
        parser.error("The two inner-sphere positions must not overlap.")
    if any(np.linalg.norm(center - outer_center) + inner_radius >= interior_radius
           for center in (center_a, center_b)):
        parser.error("Both inner spheres must lie in the eroded shell interior.")
    saved = torch.load(args.run / "rf_stage1/checkpoint.pth", map_location="cpu", weights_only=True)
    config = saved["model_cfg"]
    bound = config["sample_cfg"]["bound"]
    resolution = config["sample_cfg"]["mf_res"]
    radar_cfg = config["radar_cfg"]
    axes = [np.linspace(low, high, grid_num(high, low, step), dtype=np.float32)
            for low, high, step in zip(bound[::2], bound[1::2], resolution)]
    coordinates = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    grid_shape = coordinates.shape[:3]
    device = torch.device("cuda")
    voxels = torch.as_tensor(coordinates.reshape(-1, 3), device=device)
    directions = sphere_directions(3072)
    interior = np.linalg.norm(coordinates - outer_center, axis=-1) <= interior_radius
    frames = sorted((args.run / "rf/process/synthetic/mf").iterdir(),
                    key=lambda path: int(path.name.split("_")[0]))
    assert len(frames) == source["radar_views"]
    volumes = {key: [] for key in ("outer", "inner_a", "inner_b", "both_a", "both_b")}
    archive_errors = []
    with torch.no_grad():
        for frame in frames:
            tx = torch.as_tensor(np.load(frame / "tpos.npy", allow_pickle=False), device=device)
            rx = torch.as_tensor(np.load(frame / "rpos.npy", allow_pickle=False), device=device)
            outer = trace_surface(outer_center, outer_radius, inner["outer_echo_weight"],
                                  directions, tx, rx, radar_cfg)
            candidates = [trace_surface(center, inner_radius, inner["inner_echo_weight"],
                                        directions, tx, rx, radar_cfg)
                          for center in (center_a, center_b)]
            data = image_components([outer, *candidates], tx, rx, voxels, grid_shape, radar_cfg)
            for key, volume in data.items():
                assert np.isfinite(volume).all()
                volumes[key].append(volume)
            archived = np.fromfile(frame / "sarimage.bin", dtype=np.float32).reshape(grid_shape)
            relative_error = np.linalg.norm(data["both_a"] - archived) / np.linalg.norm(archived)
            archive_errors.append(float(relative_error))
            print(f"{frame.name}: original combined-volume relative L2 {relative_error:.2e}", flush=True)
    if max(archive_errors) > 5e-4:
        raise RuntimeError("Recreated original combined volumes disagree with the archived experiment.")
    stacks = {key: np.stack(value) for key, value in volumes.items()}
    mean_volume = {key: np.mean(value, axis=0) for key, value in stacks.items()}
    signed = {pos: stacks[f"both_{pos}"] - stacks["outer"] for pos in ("a", "b")}
    difference = {pos: np.mean(np.abs(value), axis=0) for pos, value in signed.items()}
    metrics = {}
    for pos, center, other_center in (("a", center_a, center_b), ("b", center_b, center_a)):
        metrics[pos] = {
            "inner_only": position_metrics(mean_volume[f"inner_{pos}"], coordinates, center,
                                           other_center, inner_radius, interior),
            "combined_magnitude": position_metrics(mean_volume[f"both_{pos}"], coordinates, center,
                                                   other_center, inner_radius, interior),
            "paired_abs_change": position_metrics(difference[pos], coordinates, center,
                                                  other_center, inner_radius, interior),
            "per_view_paired_true_to_other_ratio": [
                position_metrics(np.abs(view), coordinates, center, other_center,
                                 inner_radius, interior)["true_to_other_ratio"]
                for view in signed[pos]
            ],
        }
    center_shift = 1000 * (center_b - center_a)
    shift_metrics = {}
    for key in ("inner_only", "combined_magnitude", "paired_abs_change"):
        first = metrics["a"][key]
        moved = metrics["b"][key]
        estimated = np.asarray(moved["top10_percent_weighted_center_mm"]) - first["top10_percent_weighted_center_mm"]
        shift_metrics[key] = dict(displacement_mm=estimated.tolist(),
                                  displacement_error_mm=float(np.linalg.norm(estimated - center_shift)),
                                  projection_along_true_shift_mm=float(estimated @ center_shift / np.linalg.norm(center_shift)))
    report = dict(
        gpu=torch.cuda.get_device_name(), original_run_gpu=source["gpu"],
        grid_shape=grid_shape, voxel_spacing_mm=[float(1000 * np.diff(axis)[0]) for axis in axes],
        shell_center_mm=(1000 * outer_center).tolist(), shell_radius_mm=1000 * outer_radius,
        interior_radius_mm=1000 * interior_radius, inner_radius_mm=1000 * inner_radius,
        centers_mm={"a": (1000 * center_a).tolist(), "b": (1000 * center_b).tolist()},
        true_displacement_mm=center_shift.tolist(), true_displacement_norm_mm=float(np.linalg.norm(center_shift)),
        original_combined_volume_max_relative_l2=max(archive_errors), relative_l2_by_view=archive_errors,
        view_names=[frame.name for frame in frames], location_metrics=metrics, shift_metrics=shift_metrics,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "matched_filter_volumes.npz", x_m=axes[0], y_m=axes[1], z_m=axes[2],
                        **stacks, paired_abs_a=difference["a"], paired_abs_b=difference["b"])
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "echo_diagnostic.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
