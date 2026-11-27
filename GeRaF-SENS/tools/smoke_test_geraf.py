"""Exercise GeRaF with a small, deterministic synthetic scene."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geraf.datasets
import geraf.datasets.transforms
import geraf.models.networks
import geraf.models.rendering
from geraf.hooks import RFMeshVisualizationHook, RGBMeshVisualizationHook
from geraf.utils.config import load_py_config
from geraf.utils.matched_filter.cuda_tools import grid_num
from geraf.utils.registry import DATASETS, MODELS

SDF_OVERRIDES = dict(d_out=33, d_hidden=64, n_layers=4, skip_in=[], multires=0)


def load_stages():
    pipeline = load_py_config(ROOT / "configs/pipelines/bunnyboxv1.py")["pipeline"]
    stages = {
        stage["id"]: load_py_config(ROOT / stage["config"])
        for stage in pipeline["stages"]
    }
    assert [cfg["model"]["type"] for cfg in stages.values()] == [
        "NeusRendering", "GeRaFStage1", "GeRaFStage2"
    ]
    return stages


def make_rgb(root, center, radius, camera_distance, angles):
    folder = root / "synthetic"
    folder.mkdir(parents=True, exist_ok=True)
    width = height = 32
    focal = 42.0
    cx, cy = width / 2, height / 2
    y, x = np.indices((height, width))
    dirs = np.stack([(x + 0.5 - cx) / focal, -(y + 0.5 - cy) / focal, -np.ones_like(x)], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    frames = []
    for index, angle in enumerate(angles):
        origin = camera_distance * np.array([np.sin(angle), 0.0, np.cos(angle)])
        z_axis = origin / np.linalg.norm(origin)
        y_axis = np.array([0.0, 1.0, 0.0])
        rotation = np.stack([np.cross(y_axis, z_axis), y_axis, z_axis], axis=-1)
        world_dirs = dirs @ rotation.T
        relative_origin = origin - center
        projected = world_dirs @ relative_origin
        discriminant = projected**2 - relative_origin @ relative_origin + radius**2
        hit = discriminant > 0
        surface = origin + world_dirs[hit] * (-projected[hit] - np.sqrt(discriminant[hit]))[:, None]
        image = np.full((height, width, 3), 24, dtype=np.uint8)
        image[hit] = np.clip(100 + 90 * (surface - center) / radius, 0, 255).astype(np.uint8)
        name = f"frame_{index:05d}.png"
        Image.fromarray(image).save(folder / name)
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = origin
        frames.append(dict(file_path=name, transform_matrix=pose.tolist()))
    meta = dict(w=width, h=height, fl_x=focal, fl_y=focal, cx=cx, cy=cy, frames=frames)
    (folder / "transforms.json").write_text(json.dumps(meta), encoding="utf-8")


def train_neus(config, root, device, scene_radius=1.0, target_center=(0.0, 0.0, 0.0),
               target_radius=0.5, steps=3):
    rgb_root = root / "rgb"
    angles = [0.0, np.pi / 3, -np.pi / 3]
    if steps > 3:
        angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    make_rgb(rgb_root, np.asarray(target_center), target_radius, 2 * scene_radius, angles)
    sample_cfg = dict(config["sample_cfg"], bound=[-scene_radius, scene_radius] * 3,
                      radius=scene_radius, sample_res=[0.06 * scene_radius] * 3,
                      n_ray=64, N_samples=24, n_outside=0, n_importance=0,
                      perturb=0, anneal_end=steps)
    data_cfg = dict(data_root=str(rgb_root), object_name="synthetic",
                    radar_cfg=dict(scan2robot=np.eye(4).tolist()), sample_cfg=sample_cfg)
    dataset = DATASETS.build(dict(type="RGBDataset", pipeline=config["train_pipeline"], **data_cfg))
    mesh_data = DATASETS.build(dict(type="MeshDataset", pipeline=config["test_pipeline"], **data_cfg))[0]
    model_cfg = dict(config["model"], sample_cfg=sample_cfg)
    model_cfg["sdf_network"] = dict(model_cfg["sdf_network"], **SDF_OVERRIDES)
    model_cfg["color_network"] = dict(model_cfg["color_network"], d_feature=32, d_hidden=64)
    model = MODELS.build(model_cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    loss_values = []
    for step in range(steps):
        batch = {key: value.to(device) for key, value in dataset[step % len(dataset)].items()}
        assert batch["hit_mask"].any(), "No camera rays hit the sampling sphere."
        model.update_step(step)
        loss = sum(model(batch, mode="loss").values())
        assert torch.isfinite(loss), "NeuS loss is not finite."
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if steps <= 3 or step == 0 or (step + 1) % 50 == 0 or step + 1 == steps:
            loss_values.append(float(loss.detach()))
    model.eval()
    mesh_data["sampled_poses_norm"] = mesh_data["sampled_poses_norm"].to(device)
    grid = model(mesh_data, mode="predict")["sdfs"]
    assert np.isfinite(grid).all() and grid.min() < 0 < grid.max()
    hook = RGBMeshVisualizationHook(draw=True, sample_cfg=sample_cfg, show=False)
    hook.after_test_iter(0, {"sdfs": grid}, root)
    mesh = trimesh.load_mesh(root / "mesh.ply", process=False)
    assert len(mesh.vertices) > 0 and len(mesh.faces) > 0
    if device.type == "cuda":
        torch.save({"model": model.cpu().state_dict()}, root / "vision_smoke.pth")
    return dict(loss=loss_values, steps=steps, grid=list(grid.shape),
                vertices=len(mesh.vertices), faces=len(mesh.faces))


def load_synthetic_rf(config, root):
    sample_cfg = dict(config["sample_cfg"], bound=[-1, 1] * 3, radius=1.0,
                      sample_res=[0.06] * 3, mf_res=[0.1] * 3,
                      N_aperture=4, N_samples=8, N_samples_tgt=16)
    object_dir = root / "rf" / "process" / "synthetic"
    size = grid_num(1.0, -1.0, sample_cfg["mf_res"][0])
    axis = np.linspace(-1.0, 1.0, size)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    volume = np.exp(-((np.sqrt(x*x + y*y + z*z) - 0.5) / 0.16)**2).astype(np.float32)
    antenna = np.array([[-1.5, -0.01, 0], [-1.5, 0.01, 0]], dtype=np.float32)
    for index in range(2):
        frame = object_dir / "mf" / f"{index}_0_0"
        frame.mkdir(parents=True, exist_ok=True)
        volume.tofile(frame / "sarimage.bin")
        np.save(frame / "tpos.npy", antenna)
        np.save(frame / "rpos.npy", antenna)
        np.save(frame / "rotation.npy", np.eye(3, dtype=np.float32))
    np.save(object_dir / "synthetic.npy", 2 * volume)
    dataset = DATASETS.build(dict(type="RFDataset", data_root=str(root / "rf"),
                                  object_name="synthetic", radar_cfg=config["radar"],
                                  sample_cfg=sample_cfg, pipeline=config["train_pipeline"]))
    batch = dataset[0]
    values = batch["mf_sampled_value"]
    assert len(dataset) == 2 and batch["t_pos"].shape == (2, 3)
    assert torch.isfinite(values).all() and values.max() > 0 and batch["loss_mask"].any()
    return sample_cfg, batch, dict(frames=len(dataset), sampled_targets=values.numel())


def rf_mesh_data(config, sample_cfg, rf_root, device, object_name="synthetic"):
    eval_cfg = dict(config["test_dataloader"]["dataset"], data_root=str(rf_root),
                    object_name=object_name, sample_cfg=sample_cfg, radar_cfg=config["radar"])
    sample = DATASETS.build(eval_cfg)[0]
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in sample.items()}


def save_rf_surface(model, model_cfg, batch, folder, sample_cfg, device, step):
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pth"
    probes = torch.linspace(-0.5, 0.5, 5, device=device)
    probes = torch.cartesian_prod(probes, probes, probes)
    with torch.no_grad():
        sdf_before = model.sdf_network.sdf(probes).cpu()
    torch.save({"model": model.state_dict(), "iter": step, "model_cfg": model_cfg}, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        reloaded = MODELS.build(restored["model_cfg"])
    reloaded.load_state_dict(restored["model"], strict=True)
    reloaded.to(device).eval()
    with torch.no_grad():
        sdf_after = reloaded.sdf_network.sdf(probes).cpu()
        torch.testing.assert_close(sdf_after, sdf_before)
        grid = reloaded(batch, mode="predict")["sdfs"]
    assert np.isfinite(grid).all(), f"Non-finite SDF in {folder.name}."
    np.save(folder / "sdf_m.npy", grid)
    result = dict(grid=list(grid.shape), iso_level_m=sample_cfg["sdf_offset"],
                  sdf_range_m=[float(grid.min()), float(grid.max())], vertices=0, faces=0,
                  checkpoint_reload=True)
    if grid.min() < sample_cfg["sdf_offset"] < grid.max():
        hook = RFMeshVisualizationHook(draw=True, sample_cfg=sample_cfg, show=False)
        hook.after_test_iter(0, {"sdfs": grid}, folder)
        mesh = trimesh.load_mesh(folder / "mesh.ply", process=False)
        result.update(vertices=len(mesh.vertices), faces=len(mesh.faces))
    return result


def train_rf(stages, sample_cfg, batch_at, root, device, steps=1):
    # Use the same zero level for all stages, including the initialization.
    mesh_cfg = dict(sample_cfg, sdf_offset=0.0)
    mesh_batch = rf_mesh_data(stages["stage1"], mesh_cfg, root / "rf", device)
    results = {}
    surfaces = {}
    previous_checkpoint = None
    for stage_id in ("stage1", "stage2"):
        model_cfg = dict(stages[stage_id]["model"], sample_cfg=sample_cfg)
        model_cfg["sdf_network"] = dict(model_cfg["sdf_network"], **SDF_OVERRIDES)
        if stage_id == "stage2":
            model_cfg["signal_network"] = dict(model_cfg["signal_network"], feats_dim=32)
            model_cfg["tgt_sdf_ckpt_path"] = str(root / "vision_smoke.pth")
        model = MODELS.build(model_cfg).to(device)
        if previous_checkpoint is None:
            surfaces["initial"] = save_rf_surface(model, model_cfg, mesh_batch, root / "rf_initial",
                                                  mesh_cfg, device, 0)
        else:
            state = torch.load(previous_checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"], strict=False)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        for step in range(1, steps + 1):
            batch = batch_at(step - 1)
            batch = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
            model.update_step(step)
            optimizer.zero_grad(set_to_none=True)
            losses = model(batch, mode="loss")
            loss = sum(losses.values())
            assert torch.isfinite(loss), f"{stage_id} step {step} loss is not finite."
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            assert grads and all(grad.isfinite().all() for grad in grads), (
                f"{stage_id} step {step} has invalid gradients.")
            optimizer.step()
            if steps > 1 and (step == 1 or step % 50 == 0 or step == steps):
                print(f"{stage_id} {step}/{steps}: total loss {float(loss.detach()):.6f}", flush=True)
        results[stage_id] = {key: float(value.detach()) for key, value in losses.items()}
        folder = root / f"rf_{stage_id}"
        surfaces[stage_id] = save_rf_surface(model, model_cfg, mesh_batch, folder, mesh_cfg, device, steps)
        previous_checkpoint = folder / "checkpoint.pth"
    return results, surfaces


def test_cuda(radar_cfg, device):
    from geraf.models.model_utils.matched_filter import base_matched_filter
    from geraf.models.model_utils.ray_tracer import lensless_ray_tracer

    points = torch.tensor([[0.32, 0, 0]], device=device)
    normal = torch.tensor([[-1.0, 0, 0]], device=device)
    antenna = torch.tensor([[0, -0.01, 0], [0, 0.01, 0]], device=device)
    sigmas = torch.ones((2, 1), device=device, requires_grad=True)
    real, imag = lensless_ray_tracer(normal, sigmas, points, antenna, antenna, radar_cfg)
    assert real.shape == imag.shape == (2, radar_cfg["numADCSample"])
    assert torch.isfinite(real).all() and torch.isfinite(imag).all()
    sar_real, sar_imag = base_matched_filter(real, imag, antenna, antenna, points, radar_cfg)
    energy = (sar_real.square() + sar_imag.square()).sum()
    assert torch.isfinite(energy) and energy > 0
    energy.backward()
    torch.cuda.synchronize(device)
    assert sigmas.grad is not None and torch.isfinite(sigmas.grad).all()
    assert sigmas.grad.abs().max() > 0
    return dict(gpu=torch.cuda.get_device_name(device), sar_energy=float(energy.detach()),
                max_sigma_grad=float(sigmas.grad.abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "work_dirs/synthetic_smoke")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but PyTorch cannot access a GPU.")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    stages = load_stages()
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(device=device.type, torch=torch.__version__, pipeline=list(stages))
    report["neus"] = train_neus(stages["neus"], args.out, device)
    sample_cfg, rf_batch, report["rf_data"] = load_synthetic_rf(stages["stage1"], args.out)
    if device.type == "cuda":
        report["cuda_ops"] = test_cuda(stages["stage1"]["radar"], device)
        report["rf_training"], report["rf_surfaces"] = train_rf(
            stages, sample_cfg, lambda _: rf_batch, args.out, device)
        assert all(surface["faces"] > 0 for surface in report["rf_surfaces"].values())
    else:
        report.update(cuda_ops="not run", rf_training="not run")
    output = json.dumps(report, indent=2)
    (args.out / "smoke_report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
