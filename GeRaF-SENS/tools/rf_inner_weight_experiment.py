"""Compare uniform and inner-surface-weighted radar loss in GeRaF stage 2."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inspect_inner_sdf import sdf_near_inner
from rf_depth_ablation import optimize_branch, parameter_digest
from smoke_test_geraf import DATASETS, MODELS, load_stages, rf_mesh_data, save_rf_surface
from synthetic_rf_experiment import score_scene


class SurfaceBandLoss:
    def __init__(self, center, radius, half_width, multiplier, device):
        self.center = torch.as_tensor(center, dtype=torch.float32, device=device)
        self.radius = radius
        self.half_width = half_width
        self.multiplier = multiplier
        self.band_count = torch.zeros((), dtype=torch.int64, device=device)
        self.total_count = 0

    def __call__(self, point_losses, points, inbounds):
        valid = points[inbounds]
        distance = torch.linalg.vector_norm(valid - self.center, dim=-1)
        in_band = (distance - self.radius).abs() <= self.half_width
        assert in_band.shape == point_losses.shape
        self.band_count += in_band.count_nonzero()
        self.total_count += in_band.numel()
        if self.multiplier == 1.0:
            return point_losses.mean()
        weights = 1 + (self.multiplier - 1) * in_band.to(point_losses.dtype)
        return (weights * point_losses).sum() / weights.sum()

    def statistics(self):
        near = int(self.band_count.item())
        return dict(
            valid_inner_band_points=near,
            valid_target_points=self.total_count,
            unweighted_point_fraction=near / self.total_count,
            weighted_mass_fraction=(self.multiplier * near
                                    / (self.multiplier * near + self.total_count - near)),
        )


def branch_result(config, batches, stage1_path, mesh_batch, mesh_cfg, folder, device,
                  seed, base_steps, center, radius, half_width, multiplier):
    torch.manual_seed(seed)
    model = MODELS.build(config)
    checkpoint = torch.load(stage1_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=False)
    initial_digest = parameter_digest(model)
    model.to(device)
    reducer = SurfaceBandLoss(center, radius, half_width, multiplier, device)
    model._reduce_mf_loss = reducer
    losses = optimize_branch(model, batches, device, folder.name, first_step=1)
    assert "depth_loss" in losses
    surface = save_rf_surface(model, config, mesh_batch, folder, mesh_cfg, device,
                              base_steps + len(batches))
    return dict(
        initial_parameters_sha256=initial_digest, weight=multiplier,
        sampled_points=reducer.statistics(), surface=surface, last_batch_losses=losses,
        geometry=score_scene(folder / "mesh.ply", with_shell=True),
        sdf_near_inner=sdf_near_inner(folder / "sdf_m.npy", mesh_cfg, center, radius, 0.007),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed shell experiment.")
    parser.add_argument("--out", type=Path, required=True, help="New result directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--weight", type=float, default=50.0)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.weight) or args.weight <= 1:
        parser.error("Use a positive step count and a finite weight larger than one.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be a new or empty directory.")
    run = args.run.resolve()
    original = json.loads((run / "experiment_report.json").read_text(encoding="utf-8"))
    center = np.asarray(original["inner_target"]["center_m"])
    radius = original["inner_target"]["radius_m"]
    half_width = 0.0035
    stage1_path = run / "rf_stage1/checkpoint.pth"
    stage1 = torch.load(stage1_path, map_location="cpu", weights_only=True)
    stage2 = torch.load(run / "rf_stage2/checkpoint.pth", map_location="cpu", weights_only=True)
    config = dict(stage2["model_cfg"], tgt_sdf_ckpt_path=str(run / "vision_smoke.pth"))
    assert config["with_depth_regression"] > 0
    sample_cfg = config["sample_cfg"]
    data_cfg = load_stages()["stage1"]
    dataset_cfg = dict(data_cfg["train_dataloader"]["dataset"], data_root=str(run / "rf"),
                       object_name="synthetic", sample_cfg=sample_cfg, radar_cfg=config["radar_cfg"])
    dataset = DATASETS.build(dataset_cfg)
    device = torch.device("cuda")
    torch.set_num_threads(2)
    mesh_cfg = dict(sample_cfg, sdf_offset=0.0)
    mesh_batch = rf_mesh_data(data_cfg, mesh_cfg, run / "rf", device)
    args.out.mkdir(parents=True, exist_ok=True)
    pairs = []
    for seed in args.seeds:
        np.random.seed(seed)
        batches = [dataset[i % len(dataset)] for i in range(args.steps)]
        arms = {}
        for arm, multiplier in (("uniform", 1.0), ("inner_weighted", args.weight)):
            folder = args.out / f"seed_{seed}" / arm
            print(f"Seed {seed}, {arm}, weight {multiplier:g}", flush=True)
            arms[arm] = branch_result(config, batches, stage1_path, mesh_batch, mesh_cfg, folder, device,
                                      seed, stage1["iter"], center, radius, half_width, multiplier)
        base, weighted = arms["uniform"], arms["inner_weighted"]
        assert base["initial_parameters_sha256"] == weighted["initial_parameters_sha256"]
        for count in ("valid_inner_band_points", "valid_target_points"):
            assert base["sampled_points"][count] == weighted["sampled_points"][count]
        pairs.append(dict(seed=seed, **arms))
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, source_run=str(run),
        stage1_steps=stage1["iter"], stage2_updates_per_branch=args.steps,
        optimizer="new Adam at 1e-4 for every branch", rf_loss="weighted mean of pointwise MF losses",
        region="ground-truth inner sphere surface band", half_width_mm=1000 * half_width,
        inner_center_m=center.tolist(), inner_radius_m=radius, weighted_multiplier=args.weight,
        pairs=pairs,
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "inner_weight_report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
