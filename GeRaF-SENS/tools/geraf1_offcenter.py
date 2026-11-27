"""Train a radar-only GeRaF 1.0 adaptation on the archived off-center sphere."""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
import trimesh

from smoke_test_geraf import DATASETS, MODELS, grid_num, load_stages, rf_mesh_data, save_rf_surface
from synthetic_rf_experiment import SCENE_RADIUS
from geraf.models.rendering.rf_rendering import GeRaFStage1

SEED = 42
MF_SPACING = 0.007
HISTORY_HIGH_FRACTION = 0.05
HISTORY_DROP_FRACTION = 0.10


@MODELS.register_module()
class GeRaF1Reflectivity(nn.Module):
    def __init__(self, light_power):
        super().__init__()
        self.reflectivity = nn.Sequential(
            nn.Linear(3, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1), nn.Sigmoid(),
        )
        self.light_power = nn.Parameter(torch.tensor(light_power, dtype=torch.float32))

    def get_refelectivness(self, points, features):
        return self.reflectivity(points.float())

    def forward(self, points, features, transmittance):
        reflectivity = self.get_refelectivness(points, features).squeeze(-1)
        return reflectivity * self.light_power.exp() * transmittance


@MODELS.register_module()
class GeRaF1Radar(GeRaFStage1):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bounds = np.asarray(self.cfg["bound"]).reshape(3, 2)
        self.history_shape = tuple(
            grid_num(hi, lo, spacing) for (lo, hi), spacing in zip(bounds, self.cfg["mf_res"])
        )
        self.history_lo = tuple(bounds[:, 0])
        self.history_hi = tuple(bounds[:, 1])
        self.peak_by_view = {}
        self.mask_count = None

    def loss(self, data_sample):
        if "loss_mask" not in data_sample:
            points = data_sample["sampled_poses_norm"]
            data_sample = dict(data_sample, loss_mask=torch.ones(
                len(points), dtype=torch.bool, device=points.device))
        return super().loss(data_sample)

    def _stage1_mf_loss(self, predicted, observed, frame, inbounds):
        losses = self.compute_mf_loss(predicted, observed)
        with torch.no_grad():
            points = frame["tgt_sampled_poses_glb"][inbounds]
            last_index = points.new_tensor(self.history_shape) - 1
            lower = points.new_tensor(self.history_lo)
            upper = points.new_tensor(self.history_hi)
            locations = ((points - lower) / (upper - lower) * last_index).round()
            ix, iy, iz = torch.minimum(locations.clamp_min(0), last_index).long().unbind(-1)
            _, ny, nz = self.history_shape
            indices = (ix * ny + iy) * nz + iz
            name = frame["data_name"]
            if name not in self.peak_by_view:
                self.peak_by_view[name] = predicted.new_zeros(int(np.prod(self.history_shape)))
            peak = self.peak_by_view[name]
            historical = peak[indices]
            current = predicted.detach().reshape(-1)
            keep = ~((historical > HISTORY_HIGH_FRACTION * observed.max())
                     & (current < HISTORY_DROP_FRACTION * historical))
            peak.scatter_reduce_(0, indices, current, reduce="amax", include_self=True)
            self.mask_count = torch.stack((keep.sum(), keep.new_tensor(keep.numel(), dtype=torch.long)))
        return (losses * keep.to(losses)).sum() / keep.sum().clamp_min(1)


def make_configuration(steps):
    config = load_stages()["stage1"]
    sample = dict(config["sample_cfg"], bound=[-SCENE_RADIUS, SCENE_RADIUS] * 3,
                  radius=SCENE_RADIUS, mf_res=[MF_SPACING] * 3, sample_res=[0.004] * 3,
                  N_aperture=10, N_samples=24, N_samples_tgt=32, anneal_end=steps,
                  freeze_inv_s_step=0, sdf_offset=0.0)
    model = dict(config["model"], type="GeRaF1Radar", sample_cfg=sample, loss_mode="l2",
                 with_grad_regression=0.0, predict_chunk=1024)
    model["sdf_network"] = dict(model["sdf_network"], d_out=1, multires=10)
    model["signal_network"] = dict(type="GeRaF1Reflectivity",
                                   light_power=config["model"]["signal_network"]["cfg"]["light_power"])
    return config, model, sample


def radar_dataset(config, sample, rf_root, object_name="synthetic"):
    cfg = dict(config["train_dataloader"]["dataset"], data_root=str(rf_root),
               object_name=object_name, sample_cfg=sample, radar_cfg=config["radar"],
               pipeline=[stage for stage in config["train_pipeline"]
                         if stage["type"] != "DynamicLossMask"])
    return DATASETS.build(cfg)


def train(config, model_cfg, sample, rf_root, out, steps, device, object_name="synthetic"):
    data = radar_dataset(config, sample, rf_root, object_name)
    mesh_batch = rf_mesh_data(config, sample, rf_root, device, object_name)
    model = MODELS.build(model_cfg).to(device).train()
    optimizer = torch.optim.AdamW([
        dict(params=model.sdf_network.parameters(), lr=1e-4),
        dict(params=model.deviation_network.parameters(), lr=1e-3),
        dict(params=model.signal_network.parameters(), lr=1e-3),
    ])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    history = []
    counts = torch.zeros(2, dtype=torch.long, device=device)
    start = time.perf_counter()
    for step in range(1, steps + 1):
        batch = {key: value.to(device) if torch.is_tensor(value) else value
                 for key, value in data[(step - 1) % len(data)].items()}
        batch["loss_mask"] = torch.ones(len(batch["sampled_poses_norm"]), dtype=torch.bool, device=device)
        model.update_step(step)
        optimizer.zero_grad(set_to_none=True)
        loss = model(batch, mode="loss")["mf_loss"]
        loss.backward()
        if step == 1:
            for name, group in zip(("SDF", "deviation", "reflectivity and power"), optimizer.param_groups):
                if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in group["params"]):
                    raise RuntimeError(f"No training gradient for {name}.")
        optimizer.step()
        schedule.step()
        counts += model.mask_count
        if step == 1 or step % 100 == 0 or step == steps:
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss at step {step}.")
            kept, sampled = counts.tolist()
            value = dict(step=step, loss=loss_value, retained_fraction=kept / sampled)
            history.append(value)
            print(json.dumps(value), flush=True)
    training_seconds = time.perf_counter() - start
    model.eval()
    surface = save_rf_surface(model, model_cfg, mesh_batch, out / "geraf1", sample, device, steps)
    return dict(views=len(data), seconds=training_seconds, samples=history, surface=surface,
                fitted_log_power=float(model.signal_network.light_power.detach()))


def mf_baseline(rf_root, sample, out, object_name="synthetic"):
    import open3d as o3d
    from skimage.filters import threshold_otsu

    object_dir = rf_root / "process" / object_name
    accumulated = np.load(object_dir / f"{object_name}.npy")
    frames = sorted((object_dir / "mf").glob("*/sarimage.bin"))
    replay = np.stack([np.fromfile(p, dtype=np.float32).reshape(accumulated.shape) for p in frames]).sum(0)
    np.testing.assert_allclose(replay, accumulated, rtol=1e-6, atol=1e-6)
    threshold = float(threshold_otsu(accumulated))
    grid_indices = np.argwhere(accumulated >= threshold)
    bounds = np.asarray(sample["bound"]).reshape(3, 2)
    points = bounds[:, 0] + grid_indices * np.asarray(sample["mf_res"])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * min(sample["mf_res"]), max_nn=25))
    cloud.orient_normals_consistent_tangent_plane(20)
    normals = np.asarray(cloud.normals)
    if np.sum(normals * (points - points.mean(0))) < 0:
        normals[:] *= -1
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=6, n_threads=2)
    mesh = mesh.crop(cloud.get_axis_aligned_bounding_box())
    if not len(mesh.triangles):
        raise RuntimeError("Matched-filter baseline mesh export failed.")
    trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles),
                    process=False).export(out / "mf_baseline.ply")
    return dict(frames=len(frames), threshold=threshold, threshold_method="Otsu on summed MF",
                input_points=len(points), poisson_depth=6, vertices=len(mesh.vertices), faces=len(mesh.triangles))


def score(mesh_path, reference_path):
    predicted = trimesh.load_mesh(mesh_path, process=False)
    reference = trimesh.load_mesh(reference_path, process=False)
    estimate, _ = trimesh.sample.sample_surface(predicted, 5000, seed=SEED)
    truth, _ = trimesh.sample.sample_surface(reference, 5000, seed=SEED)
    forward = cKDTree(truth).query(estimate)[0] * 1000
    reverse = cKDTree(estimate).query(truth)[0] * 1000
    precision, recall = float(np.mean(forward <= 10)), float(np.mean(reverse <= 10))
    return dict(
        fscore_10mm=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        precision_10mm=precision, recall_10mm=recall,
        chamfer_squared_mm2=float((np.mean(forward**2) + np.mean(reverse**2)) / 2),
        surface_distance_mm=float((forward.mean() + reverse.mean()) / 2),
        bbox_center_error_mm=float(np.linalg.norm(predicted.bounds.mean(0) - reference.bounds.mean(0)) * 1000),
        bbox_extent_mm=(predicted.extents * 1000).tolist(),
    )


@torch.no_grad()
def export_full_box(out, sample):
    from skimage.measure import marching_cubes

    checkpoint = torch.load(out / "geraf1/checkpoint.pth", map_location="cpu", weights_only=True)
    model = MODELS.build(checkpoint["model_cfg"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to("cuda").eval()
    bounds = np.asarray(sample["bound"]).reshape(3, 2)
    axes = [np.linspace(lo, hi, grid_num(hi, lo, res), dtype=np.float32)
            for (lo, hi), res in zip(bounds, sample["sample_res"])]
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    points = torch.as_tensor((xyz.reshape(-1, 3) - bounds.mean(1)) / sample["radius"],
                             device="cuda", dtype=torch.float32)
    field = torch.cat([model.sdf_network.sdf(chunk).cpu()
                       for chunk in points.split(8192)]).numpy().reshape(xyz.shape[:3])
    field *= sample["radius"]
    if not np.isfinite(field).all():
        raise RuntimeError("Non-finite SDF in the full radar volume.")
    np.save(out / "geraf1/full_box_sdf_m.npy", field)
    vertices, faces = 0, 0
    if field.min() < 0 < field.max():
        spacing = tuple(float((axis[-1] - axis[0]) / (len(axis) - 1)) for axis in axes)
        v, f, _, _ = marching_cubes(field, level=0, spacing=spacing)
        mesh = trimesh.Trimesh(v + bounds[:, 0], f, process=False)
        mesh.export(out / "geraf1/full_box_mesh.ply")
        vertices, faces = len(v), len(f)
    return dict(grid=list(field.shape), bounds_m=sample["bound"], vertices=vertices, faces=faces)


def plot_comparison(out, metrics):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    entries = [("Analytic reference", out / "reference.ply", None),
               ("Matched filter + Poisson", out / "mf_baseline.ply", metrics["mf_baseline"]),
               ("GeRaF 1.0 adaptation", out / "geraf1/full_box_mesh.ply", metrics["geraf1"])]
    reference = trimesh.load_mesh(entries[0][1], process=False)
    center = reference.bounds.mean(0) * 1000
    radius = reference.extents.mean() * 500
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), layout="constrained")
    for column, (title, path, metric) in enumerate(entries):
        points = None
        if path.is_file():
            mesh = trimesh.load_mesh(path, process=False)
            points, _ = trimesh.sample.sample_surface(mesh, 10000, seed=SEED)
            points *= 1000
        subtitle = f"F-score @ 10 mm = {metric['fscore_10mm']:.3f}" if metric else (
            "No zero-level surface" if column else "")
        axes[0, column].set_title("\n".join(filter(None, (title, subtitle))), fontsize=10)
        for row, (dim, label) in enumerate(((1, "y"), (2, "z"))):
            axis = axes[row, column]
            if points is not None:
                axis.scatter(points[:, 0], points[:, dim], s=0.85, alpha=0.27,
                             color="#17648B", linewidths=0)
            if column:
                circle = Circle((center[0], center[dim]), radius, fill=False, linestyle="--",
                                edgecolor="#AA4C23", linewidth=1.15)
                axis.add_patch(circle)
            axis.set(xlim=(-150, 150), ylim=(-150, 150), xlabel="x (mm)", ylabel=f"{label} (mm)")
            axis.set_aspect("equal")
            axis.set_xticks([-140, -70, 0, 70, 140])
            axis.set_yticks([-140, -70, 0, 70, 140])
            axis.tick_params(labelsize=8)
            axis.grid(alpha=0.18)
    fig.savefig(out / "mesh_comparison.png", dpi=175)
    plt.close(fig)


def finish_report(report, run, sample, out):
    if "baseline" not in report:
        report["baseline"] = mf_baseline(run / "rf", sample, out)
    report["full_box_surface"] = export_full_box(out, sample)
    reference = out / "reference.ply"
    shutil.copyfile(run / "reference.ply", reference)
    report["metrics"] = {"mf_baseline": score(out / "mf_baseline.ply", reference)}
    learned_mesh = out / "geraf1/full_box_mesh.ply"
    report["metrics"]["geraf1"] = score(learned_mesh, reference) if learned_mesh.is_file() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Archived off-center scene with rf/ and reference.ply.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2400)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Validate training and mesh export alone.")
    mode.add_argument("--evaluate-only", action="store_true", help="Score an already trained experiment.")
    args = parser.parse_args()
    if args.steps < 1 or not torch.cuda.is_available():
        parser.error("A positive training budget and CUDA are required.")
    if args.out.exists() and any(args.out.iterdir()) and not args.evaluate_only:
        parser.error("Use an empty output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(2)
    run = args.run.resolve()
    report_path = args.out / "geraf1_report.json"
    if args.evaluate_only:
        report = json.loads(report_path.read_text(encoding="utf8"))
        _, _, sample = make_configuration(report["steps"])
    else:
        config, model_cfg, sample = make_configuration(args.steps)
        training = train(config, model_cfg, sample, run / "rf", args.out, args.steps, torch.device("cuda"))
        report = dict(
            gpu=torch.cuda.get_device_name(), torch=torch.__version__, seed=SEED,
            steps=args.steps, scene="archived synthetic off-center sphere",
            dynamic_mask=dict(history="per-view running maximum per nearest MF voxel",
                              high_fraction=HISTORY_HIGH_FRACTION, drop_fraction=HISTORY_DROP_FRACTION),
            ray_sampling={key: sample[key] for key in ("N_aperture", "N_samples", "N_samples_tgt")},
            training=training,
        )
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    if not args.smoke:
        finish_report(report, run, sample, args.out)
    payload = json.dumps(report, indent=2, allow_nan=False)
    report_path.write_text(payload + "\n", encoding="utf8")
    if not args.smoke:
        plot_comparison(args.out, report["metrics"])
    print(payload, flush=True)


if __name__ == "__main__":
    main()
