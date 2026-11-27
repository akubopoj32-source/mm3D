"""Compare equal-step RF training branches from one GeRaF stage-1 checkpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from smoke_test_geraf import DATASETS, MODELS, load_stages, rf_mesh_data, save_rf_surface
from synthetic_rf_experiment import score_scene


def parameter_digest(model):
    digest = sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def optimize_branch(model, batches, device, name, first_step):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    final_loss = None
    for i, batch in enumerate(batches):
        inputs = {key: value.to(device) if torch.is_tensor(value) else value
                  for key, value in batch.items()}
        model.update_step(first_step + i)
        optimizer.zero_grad(set_to_none=True)
        losses = model(inputs, mode="loss")
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise RuntimeError(f"{name}, update {i + 1}: non-finite loss.")
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(grad.isfinite().all() for grad in grads):
            raise RuntimeError(f"{name}, update {i + 1}: invalid gradients.")
        optimizer.step()
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(batches):
            print(f"{name} {i + 1}/{len(batches)}: total loss {float(total.detach()):.6f}", flush=True)
        final_loss = losses
    return {key: float(value.detach()) for key, value in final_loss.items()}


def comparisons(report, with_shell):
    rows = []
    for left, right in (("B_stage2_full", "A_stage1_continue"),
                        ("B_stage2_full", "C_stage2_no_depth")):
        left_metrics = report[left]["geometry"]
        right_metrics = report[right]["geometry"]
        if left_metrics is None or right_metrics is None:
            continue
        if with_shell:
            left_metrics, right_metrics = left_metrics["outer"], right_metrics["outer"]
        rows.append(dict(
            comparison=f"{left} minus {right}",
            bidirectional_mean_delta_mm=(left_metrics["bidirectional_mean_mm"]
                                         - right_metrics["bidirectional_mean_mm"]),
            bbox_center_error_delta_mm=(left_metrics["bbox_center_error_mm"]
                                        - right_metrics["bbox_center_error_mm"]),
            fscore_5mm_delta=left_metrics["fscore_5mm"] - right_metrics["fscore_5mm"],
        ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing synthetic experiment directory.")
    parser.add_argument("--out", type=Path, required=True, help="New result directory.")
    parser.add_argument("--steps", type=int, default=200, help="Additional updates per branch.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required.")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be an empty or new directory.")
    run = args.run.resolve()
    original = json.loads((run / "experiment_report.json").read_text(encoding="utf-8"))
    with_shell = "inner_target" in original
    stage1_path = run / "rf_stage1/checkpoint.pth"
    stage2_path = run / "rf_stage2/checkpoint.pth"
    vision_path = run / "vision_smoke.pth"
    if not vision_path.is_file():
        parser.error(f"Missing visual SDF weights: {vision_path}")
    stage1 = torch.load(stage1_path, map_location="cpu", weights_only=True)
    stage2 = torch.load(stage2_path, map_location="cpu", weights_only=True)
    base_steps = stage1["iter"]
    stage1_cfg = stage1["model_cfg"]
    stage2_cfg = dict(stage2["model_cfg"], tgt_sdf_ckpt_path=str(vision_path))
    if stage2_cfg.get("with_depth_regression", 0) <= 0:
        parser.error("The stage-2 checkpoint config must enable depth alignment.")
    sample_cfg = stage1_cfg["sample_cfg"]
    if sample_cfg != stage2_cfg["sample_cfg"]:
        parser.error("Stage-1 and stage-2 sampling configs must match.")

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_num_threads(2)
    stage1_data_cfg = load_stages()["stage1"]
    dataset_cfg = dict(stage1_data_cfg["train_dataloader"]["dataset"], data_root=str(run / "rf"),
                       object_name="synthetic", sample_cfg=sample_cfg, radar_cfg=stage1_cfg["radar_cfg"])
    dataset = DATASETS.build(dataset_cfg)
    np.random.seed(args.seed)
    batches = [dataset[i % len(dataset)] for i in range(args.steps)]
    mesh_cfg = dict(sample_cfg, sdf_offset=0.0)
    mesh_batch = rf_mesh_data(stage1_data_cfg, mesh_cfg, run / "rf", device)
    branches = (
        ("A_stage1_continue", stage1_cfg, base_steps + 1),
        ("B_stage2_full", stage2_cfg, 1),
        ("C_stage2_no_depth", dict(stage2_cfg, with_depth_regression=0.0), 1),
    )
    results = {}
    for name, config, first_step in branches:
        print(f"Starting {name}", flush=True)
        torch.manual_seed(args.seed)
        model = MODELS.build(config)
        # The loader takes ownership of mutable antenna-cache dictionaries.
        start = torch.load(stage1_path, map_location="cpu", weights_only=True)
        model.load_state_dict(start["model"], strict=name == "A_stage1_continue")
        initial_digest = parameter_digest(model)
        if name == "C_stage2_no_depth":
            assert initial_digest == results["B_stage2_full"]["initial_parameters_sha256"]
        model.to(device)
        losses = optimize_branch(model, batches, device, name, first_step)
        assert ("depth_loss" in losses) == (name == "B_stage2_full")
        folder = args.out / name
        mesh = save_rf_surface(model, config, mesh_batch, folder, mesh_cfg, device, base_steps + args.steps)
        results[name] = dict(
            model_schedule_first_step=first_step, initial_parameters_sha256=initial_digest,
            last_batch_losses=losses, surface=mesh, geometry=score_scene(folder / "mesh.ply", with_shell),
        )
    report = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, source_run=str(run),
        scene=original["scene"], seed=args.seed, stage1_checkpoint_steps=base_steps,
        updates_per_branch=args.steps, total_updates_per_branch=base_steps + args.steps,
        optimizer="new Adam at 1e-4 for each branch", shared_ray_batches=len(batches),
        existing_stage1_geometry=original["geometry_metrics"]["stage1"],
        branches=results, comparisons=comparisons(results, with_shell),
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "ablation_report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
