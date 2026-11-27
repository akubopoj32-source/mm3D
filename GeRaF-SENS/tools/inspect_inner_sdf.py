"""Inspect inner-sphere coverage and zero crossings in saved GeRaF experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch

from smoke_test_geraf import DATASETS, load_stages
from synthetic_rf_experiment import sphere_directions


def sampling_coverage(run, config, center, radius, half_width, steps, seed):
    cfg = dict(load_stages()["stage1"]["train_dataloader"]["dataset"],
               data_root=str(run / "rf"), object_name="synthetic",
               radar_cfg=config["radar_cfg"], sample_cfg=config["sample_cfg"])
    dataset = DATASETS.build(cfg)
    np.random.seed(seed)
    counts = np.zeros(5, dtype=np.int64)
    covered_batches = 0
    for i in range(steps):
        batch = dataset[i % len(dataset)]
        positions = batch["tgt_sampled_poses_glb"].numpy()
        near_surface = np.abs(np.linalg.norm(positions - center, axis=-1) - radius) <= half_width
        ray_mask = batch["loss_mask"].numpy()[:, None]
        target_z = batch["tgt_z_vals"].numpy()
        coarse = batch["z_vals"].numpy()
        inbounds = (target_z >= coarse[:, :1]) & (target_z <= coarse[:, -1:])
        used = ray_mask & inbounds
        used_near = near_surface & used
        counts += [near_surface.size, used.sum(), near_surface.sum(),
                   (near_surface & ray_mask).sum(), used_near.sum()]
        covered_batches += bool(used_near.any())
    labels = ("all_target_points", "used_target_points", "inner_band_before_masks",
              "inner_band_after_ray_mask", "inner_band_after_ray_mask_and_interpolation")
    result = {key: int(value) for key, value in zip(labels, counts)}
    result["batches_with_used_inner_band"] = covered_batches
    result["inner_band_half_width_mm"] = 1000 * half_width
    result["batches"] = steps
    return result


def sdf_near_inner(path, sample_cfg, center, inner_radius, half_width):
    sdf = np.load(path, allow_pickle=False)
    center_of_grid = np.asarray(sample_cfg["bound"]).reshape(3, 2).mean(axis=1)
    half_grid = sample_cfg["radius"] / np.sqrt(3.0)
    axes = [np.linspace(origin - half_grid, origin + half_grid, n)
            for origin, n in zip(center_of_grid, sdf.shape)]
    interp = RegularGridInterpolator(axes, sdf)
    directions = sphere_directions(1024)
    distances = np.linspace(inner_radius - half_width, inner_radius + half_width, 15)
    points = center + directions[:, None, :] * distances[None, :, None]
    values = interp(points)
    crosses = (values.min(axis=1) <= 0) & (values.max(axis=1) >= 0)
    truth_surface_sdf = values[:, len(distances) // 2]
    return dict(
        sdf_at_inner_center_mm=float(1000 * interp(center[None])[0]),
        sdf_on_true_inner_surface_mm=[float(1000 * x) for x in
                                      (truth_surface_sdf.min(), np.median(truth_surface_sdf),
                                       truth_surface_sdf.max())],
        radial_directions=len(directions), near_surface_zero_crossing_directions=int(crosses.sum()),
        zero_crossing_fraction=float(crosses.mean()), probe_band_half_width_mm=1000 * half_width,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ablation-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = json.loads((args.run / "experiment_report.json").read_text(encoding="utf-8"))
    ablation = json.loads((args.ablation_run / "ablation_report.json").read_text(encoding="utf-8"))
    center = np.array(original["inner_target"]["center_m"])
    radius = original["inner_target"]["radius_m"]
    ckpt = torch.load(args.run / "rf_stage1/checkpoint.pth", map_location="cpu", weights_only=True)
    cfg = ckpt["model_cfg"]
    stage_files = {
        "original_stage1": args.run / "rf_stage1/sdf_m.npy",
        "original_stage2": args.run / "rf_stage2/sdf_m.npy",
    }
    stage_files.update({key: args.ablation_run / key / "sdf_m.npy" for key in ablation["branches"]})
    report = {
        "sampling_recreated_from_ablation_inputs": sampling_coverage(
            args.run, cfg, center, radius, 0.0035, ablation["updates_per_branch"], ablation["seed"]),
        "sdf_near_inner_sphere": {key: sdf_near_inner(path, cfg["sample_cfg"], center, radius, 0.007)
                                  for key, path in stage_files.items()},
    }
    output = json.dumps(report, indent=2, allow_nan=False)
    args.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
